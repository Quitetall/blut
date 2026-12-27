// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Exclusive advisory file locks, one implementation per platform.
//!
//! The run ledger appends under [`lock_exclusive`]; the general runner's host
//! admission ledger (#138) takes [`try_lock_exclusive`] and [`lock_path`] on
//! files under `paths::admission_state_dir()`. A [`Guard`] owns the locked
//! file, derefs to it so reads and writes go through the locked handle, and
//! unlocks on drop.

use std::fs::File;
use std::path::Path;

/// An exclusive lock on a file, released when dropped. Derefs to the file.
pub(crate) struct Guard {
    inner: Inner,
}

#[cfg(unix)]
type Inner = nix::fcntl::Flock<File>;
#[cfg(windows)]
type Inner = WindowsFileLock;
#[cfg(not(any(unix, windows)))]
type Inner = File;

impl std::ops::Deref for Guard {
    type Target = File;
    fn deref(&self) -> &File {
        &self.inner
    }
}

impl std::ops::DerefMut for Guard {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.inner
    }
}

/// Take an exclusive advisory lock, waiting until it is free.
///
/// Unix: `nix::fcntl::Flock` OWNS the `File` and already is the RAII guard —
/// it `Deref`s to `File` so writes go through it, and unlocks in `Drop`. An
/// earlier draft of the run ledger hand-rolled a borrow-based guard around the
/// free `nix::fcntl::flock`, which was wrong three ways: that function has been
/// deprecated since nix 0.28 (and this crate lints `-D warnings`), it takes a
/// `RawFd` rather than the `BorrowedFd` that was passed, and the separate guard
/// duplicated what `Flock` already provides.
///
/// Note `Flock::drop` PANICS if the unlock syscall fails and the thread is not
/// already panicking. That is upstream behaviour and it is the right trade here
/// — a ledger append that cannot release its lock has corrupted the invariant
/// every other writer depends on, and failing loudly beats leaving the file
/// wedged for every later process.
#[cfg(unix)]
pub(crate) fn lock_exclusive(file: File) -> std::io::Result<Guard> {
    use nix::fcntl::{Flock, FlockArg};
    Flock::lock(file, FlockArg::LockExclusive)
        .map(|inner| Guard { inner })
        .map_err(|(_file, errno)| std::io::Error::from(errno))
}

/// Take the lock only if it is free right now: `Ok(None)` when another
/// handle holds it.
#[cfg(unix)]
pub(crate) fn try_lock_exclusive(file: File) -> std::io::Result<Option<Guard>> {
    use nix::errno::Errno;
    use nix::fcntl::{Flock, FlockArg};
    match Flock::lock(file, FlockArg::LockExclusiveNonblock) {
        Ok(inner) => Ok(Some(Guard { inner })),
        Err((_file, Errno::EWOULDBLOCK)) => Ok(None),
        Err((_file, errno)) => Err(std::io::Error::from(errno)),
    }
}

/// Take a shared advisory lock, waiting until no exclusive lock is held:
/// any number of shared holders at once, and [`try_lock_exclusive`] fails
/// while one holds it.
#[cfg(unix)]
pub(crate) fn lock_shared(file: File) -> std::io::Result<Guard> {
    use nix::fcntl::{Flock, FlockArg};
    Flock::lock(file, FlockArg::LockShared)
        .map(|inner| Guard { inner })
        .map_err(|(_file, errno)| std::io::Error::from(errno))
}

/// Windows: an exclusive `LockFileEx` lock, held until the guard drops. It
/// is the same cross-process exclusion `flock` gives on Unix, so checked
/// curation works here too.
///
/// Windows byte-range locks are MANDATORY: a locked range refuses reads and
/// writes from every other handle. Locking the data itself would make a
/// concurrent ledger read fail while an append is in flight, so the lock
/// covers one byte at [`LOCK_OFFSET`], far past any real file length. Locking
/// beyond end-of-file is allowed, and no I/O ever touches that byte, so the
/// lock excludes other lockers and nothing else.
#[cfg(windows)]
pub(crate) fn lock_exclusive(file: File) -> std::io::Result<Guard> {
    use windows_sys::Win32::Storage::FileSystem::LOCKFILE_EXCLUSIVE_LOCK;
    match windows_lock(file, LOCKFILE_EXCLUSIVE_LOCK)? {
        Some(guard) => Ok(guard),
        None => Err(std::io::Error::other("lock not acquired")),
    }
}

/// Windows: [`lock_exclusive`] with `LOCKFILE_FAIL_IMMEDIATELY`; `Ok(None)`
/// when another handle holds the lock.
#[cfg(windows)]
pub(crate) fn try_lock_exclusive(file: File) -> std::io::Result<Option<Guard>> {
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY,
    };
    windows_lock(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY)
}

/// Windows: a shared `LockFileEx` lock (no `LOCKFILE_EXCLUSIVE_LOCK`),
/// waiting until no exclusive lock is held.
#[cfg(windows)]
pub(crate) fn lock_shared(file: File) -> std::io::Result<Guard> {
    match windows_lock(file, 0)? {
        Some(guard) => Ok(guard),
        None => Err(std::io::Error::other("lock not acquired")),
    }
}

#[cfg(windows)]
fn windows_lock(
    file: File,
    flags: windows_sys::Win32::Storage::FileSystem::LOCK_FILE_FLAGS,
) -> std::io::Result<Option<Guard>> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::LockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let mut overlapped = lock_overlapped();
    // SAFETY: the handle is live for the call (owned by `file`); `overlapped`
    // is a valid OVERLAPPED that outlives this synchronous call.
    #[allow(unsafe_code)]
    let ok = unsafe {
        LockFileEx(
            file.as_raw_handle() as _,
            flags,
            0,
            1,
            0,
            &mut overlapped as *mut OVERLAPPED,
        )
    } != 0;
    if !ok {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Ok(None);
        }
        return Err(error);
    }
    Ok(Some(Guard {
        inner: WindowsFileLock(file),
    }))
}

/// Where the Windows lock byte lives: 2^62, beyond any real file.
#[cfg(windows)]
const LOCK_OFFSET: u64 = 1 << 62;

#[cfg(windows)]
fn lock_overlapped() -> windows_sys::Win32::System::IO::OVERLAPPED {
    let mut o = windows_sys::Win32::System::IO::OVERLAPPED::default();
    o.Anonymous.Anonymous.Offset = LOCK_OFFSET as u32;
    o.Anonymous.Anonymous.OffsetHigh = (LOCK_OFFSET >> 32) as u32;
    o
}

/// The Windows counterpart of `Flock<File>`: owns the locked file, derefs to
/// it so writes go through the locked handle, and unlocks on drop. (Closing
/// the handle would release the lock as well; the explicit unlock makes the
/// release immediate rather than whenever the OS finishes closing.)
#[cfg(windows)]
pub(crate) struct WindowsFileLock(File);

#[cfg(windows)]
impl Drop for WindowsFileLock {
    fn drop(&mut self) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
        let mut overlapped = lock_overlapped();
        // SAFETY: same live handle and range that `windows_lock` locked.
        #[allow(unsafe_code)]
        unsafe {
            UnlockFileEx(self.0.as_raw_handle() as _, 0, 1, 0, &mut overlapped);
        }
    }
}

#[cfg(windows)]
impl std::ops::Deref for WindowsFileLock {
    type Target = File;
    fn deref(&self) -> &File {
        &self.0
    }
}

#[cfg(windows)]
impl std::ops::DerefMut for WindowsFileLock {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

/// Neither Unix nor Windows: no advisory lock exists, so the guard only owns
/// the file. Callers that need real exclusion refuse this platform first.
#[cfg(not(any(unix, windows)))]
pub(crate) fn lock_exclusive(file: File) -> std::io::Result<Guard> {
    Ok(Guard { inner: file })
}

/// Neither Unix nor Windows: always "acquired" (see [`lock_exclusive`]).
#[cfg(not(any(unix, windows)))]
pub(crate) fn try_lock_exclusive(file: File) -> std::io::Result<Option<Guard>> {
    Ok(Some(Guard { inner: file }))
}

/// Neither Unix nor Windows: always "acquired" (see [`lock_exclusive`]).
#[cfg(not(any(unix, windows)))]
pub(crate) fn lock_shared(file: File) -> std::io::Result<Guard> {
    Ok(Guard { inner: file })
}

/// Open (creating it if needed) the file at `path` and lock it exclusively,
/// waiting until the lock is free.
pub(crate) fn lock_path(path: &Path) -> std::io::Result<Guard> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    lock_exclusive(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(path: &Path) -> File {
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .unwrap()
    }

    #[test]
    fn second_try_lock_waits_for_the_first_guard() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let first = lock_path(&path).unwrap();
        #[cfg(any(unix, windows))]
        assert!(
            try_lock_exclusive(open(&path)).unwrap().is_none(),
            "a held lock is not handed out twice"
        );
        drop(first);
        let again = try_lock_exclusive(open(&path)).unwrap();
        assert!(again.is_some(), "the lock is free after the guard drops");
    }

    #[test]
    fn guard_writes_through_to_the_file() {
        use std::io::{Read, Seek, SeekFrom, Write};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data");
        let mut guard = lock_exclusive(open(&path)).unwrap();
        guard.write_all(b"hello").unwrap();
        guard.seek(SeekFrom::Start(0)).unwrap();
        let mut body = String::new();
        guard.read_to_string(&mut body).unwrap();
        assert_eq!(body, "hello");
    }
}
