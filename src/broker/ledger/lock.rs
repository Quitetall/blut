// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `ledger.lock` and the scan of live entries taken under it.

use super::entry::{Entry, entry_alive, io_error, read_entries, remove_entry_files, try_lock_file};
use super::{LEASES, LEDGER_LOCK, TICKETS, is_previous_boot};
use crate::error::Result;
use crate::fslock;
use std::cell::Cell;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Duration;

// ── ledger.lock ────────────────────────────────────────────────────────────

thread_local! {
    /// How deep this thread is inside `ledger.lock`. A lease dropped inside
    /// the critical section (a grant that fails half-way) must not lock it
    /// again: a second flock from the same thread would wait for itself.
    pub(super) static LEDGER_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// `ledger.lock`, held while it lives.
///
/// Not `Send`: the re-entrancy count ([`LEDGER_DEPTH`]) is per thread, so a
/// guard held across an `.await` could be dropped on another thread with a
/// wrong depth. With the marker, a `Send` future that holds one does not
/// compile.
pub(crate) struct LedgerLock {
    _guard: Option<fslock::Guard>,
    _not_send: PhantomData<*const ()>,
}

// LedgerLock is not Send: with a Send LedgerLock both impls below would
// apply and the call would be ambiguous (the `assert_not_impl_any` idiom,
// without a crate).
const _: fn() = || {
    trait AmbiguousIfSend<A> {
        fn some_item() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    #[allow(dead_code)]
    struct Invalid;
    impl<T: ?Sized + Send> AmbiguousIfSend<Invalid> for T {}
    let _ = <LedgerLock as AmbiguousIfSend<_>>::some_item;
};

impl LedgerLock {
    fn held(guard: Option<fslock::Guard>) -> Self {
        Self {
            _guard: guard,
            _not_send: PhantomData,
        }
    }
}

pub(crate) fn lock_ledger(dir: &Path) -> Result<LedgerLock> {
    if LEDGER_DEPTH.get() > 0 {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get() + 1);
        return Ok(LedgerLock::held(None));
    }
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let path = dir.join(LEDGER_LOCK);
    let guard = fslock::lock_path(&path).map_err(|e| io_error(&path, e))?;
    LEDGER_DEPTH.set(1);
    Ok(LedgerLock::held(Some(guard)))
}

/// Run `f` on the admission state directory while holding `ledger.lock`
/// (for the scheduling hooks of a launch, `supersede::mark`).
pub(crate) fn with_ledger_lock<T>(f: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let dir = crate::paths::admission_state_dir()?;
    let _ledger = lock_ledger(&dir)?;
    f(&dir)
}

/// `ledger.lock` if it can be taken within `timeout`, polling: for the
/// presence tick only, which must never wait unbounded ([`lock_ledger`]
/// waits as long as it takes). `Ok(None)` when it stayed held.
#[allow(dead_code)] // read by S2c-tick-freeze
pub(crate) fn try_lock_ledger(dir: &Path, timeout: Duration) -> Result<Option<LedgerLock>> {
    if LEDGER_DEPTH.get() > 0 {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get() + 1);
        return Ok(Some(LedgerLock::held(None)));
    }
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let path = dir.join(LEDGER_LOCK);
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if let Some(guard) = try_lock_file(&path)? {
            LEDGER_DEPTH.set(1);
            return Ok(Some(LedgerLock::held(Some(guard))));
        }
        if std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

impl Drop for LedgerLock {
    fn drop(&mut self) {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get().saturating_sub(1));
    }
}

// ── Scans ──────────────────────────────────────────────────────────────────

/// The ledger's entries, sorted by liveness.
pub(super) struct Scan {
    /// The admission state directory scanned.
    pub(super) dir: PathBuf,
    /// Live tickets of this boot.
    pub(super) tickets: Vec<(PathBuf, Entry)>,
    /// Live leases of this boot.
    pub(super) leases: Vec<(PathBuf, Entry)>,
    /// Dead entries of this boot: (`ticket` or `lease`, path, entry).
    pub(super) dead: Vec<(&'static str, PathBuf, Entry)>,
    /// Entries of an earlier boot, kept for recovery.
    pub(super) previous_boot: usize,
}

impl Scan {
    pub(super) fn read(dir: &Path, boot: Option<&str>) -> Self {
        let mut scan = Scan {
            dir: dir.to_path_buf(),
            tickets: Vec::new(),
            leases: Vec::new(),
            dead: Vec::new(),
            previous_boot: 0,
        };
        for (kind, sub) in [("ticket", TICKETS), ("lease", LEASES)] {
            for (path, entry) in read_entries(&dir.join(sub)) {
                if is_previous_boot(entry.boot_id.as_deref(), boot) {
                    scan.previous_boot += 1;
                } else if entry_alive(&path, &entry) {
                    match kind {
                        "ticket" => scan.tickets.push((path, entry)),
                        _ => scan.leases.push((path, entry)),
                    }
                } else {
                    scan.dead.push((kind, path, entry));
                }
            }
        }
        scan
    }

    /// Remove the dead entries, and the temp files of entry writers that
    /// died between writing the temp file and renaming it (the caller holds
    /// `ledger.lock`). Every entry write holds `ledger.lock` from its temp
    /// file to its rename, so a temp file seen under the lock has no writer
    /// left. Nothing removed them before: a launch killed in that window
    /// left its temp file for good.
    pub(super) fn collect(&self) {
        for (_, path, _) in &self.dead {
            remove_entry_files(path);
        }
        for sub in [TICKETS, LEASES] {
            let Ok(read) = std::fs::read_dir(self.dir.join(sub)) else {
                continue;
            };
            for path in read.flatten().map(|e| e.path()) {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
                if name.is_some_and(|n| n.starts_with('.') && n.ends_with(".tmp")) {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }
}
