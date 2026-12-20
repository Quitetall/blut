// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SCH-FND-2, a follow-up to the 0.4 scheduling foundation
//! (docs/HOST_SCHEDULING.md, S4-nest): a nested entry charges the host
//! ledger only what its parent's lease does not already hold, so a nested
//! node whose stage declares its own cpu or ram is no longer held by
//! capacity behind its own parent.
//!
//! Every case points the admission dir, broker config, XDG dirs, jobs dir
//! and the experiment and registry state at a temp dir and sets
//! `[queue].capacity`, so nothing reads this host.

use std::path::Path;
use std::sync::{Arc, Mutex};

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut_types::admission::{HoldReason, QueueClass};
use blut_types::queue::QueueEntryState;
use blut_types::sched::LeaseParentRef;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every state directory, the broker config
/// and the boot id into a temp dir, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox whose `broker.toml` is `broker`.
    fn new(broker: &str) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for (key, sub) in [
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ("HOME", "home"),
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
            sandbox.set(key, root.join(sub));
        }
        sandbox.set("BLUT_REGISTRY_DB", root.join("registry.db"));
        sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
        sandbox.set("BLUT_BOOT_ID", "boot-1");
        sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
        sandbox.set("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"));
        sandbox.set("CUDA_VISIBLE_DEVICES", "");
        std::fs::write(root.join("broker.toml"), with_admission(broker)).unwrap();
        sandbox
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn set(&mut self, key: &str, value: impl AsRef<std::ffi::OsStr>) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var_os(key)));
        }
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::set_var(key, value) };
    }

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn query(job: &str, needs: &str, class: QueueClass) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(class)
}

fn verdict(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostVerdict {
    ledger.enqueue(q);
    ledger.try_admit(q, &[])
}

fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    match verdict(ledger, q) {
        HostVerdict::Admit(lease) => lease,
        other => panic!("expected {} admitted, got {other:?}", q.job_id),
    }
}

fn holds(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Vec<HoldReason> {
    match verdict(ledger, q) {
        HostVerdict::Hold(holds) => holds,
        other => panic!("expected {} held, got {other:?}", q.job_id),
    }
}

fn rules(holds: &[HoldReason]) -> Vec<&str> {
    holds.iter().map(|h| h.rule.as_str()).collect()
}

/// The parent's lease, as a nested launch under its node 0 names it.
fn parent_ref(job: &str) -> LeaseParentRef {
    let entries = blut::broker::ledger::queue_entries().unwrap();
    let lease = entries
        .iter()
        .find(|e| e.job_id == job && e.state == QueueEntryState::Leased)
        .unwrap_or_else(|| panic!("{job} holds a lease: {entries:?}"));
    LeaseParentRef::new(lease.lease_id.clone().unwrap(), job, 0)
}

const FULL_BOX: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n\
                        [pools.heavy]\nslots = 1\n";

#[test]
fn a_nested_node_with_its_own_cpu_and_ram_is_admitted_under_a_parent_holding_the_box() {
    let sb = Sandbox::new(FULL_BOX);
    let parent = admit(
        &sb.ledger(),
        &query("parent", "cpu=4,ram=16G", QueueClass::Ci),
    );
    let nested = query("child", "cpu=1,ram=1G,pool=heavy", QueueClass::Ci)
        .with_parent(Some(parent_ref("parent")));

    // Before SCH-FND-2 this was Hold(capacity.cpu, current 4, limit 4) and
    // capacity.ram: the child waited for its own parent.
    let child = admit(&sb.ledger(), &nested);
    let grant = child.grant.as_ref().expect("the ledger grants");
    assert_eq!(
        (grant.cpu_millis, grant.ram_bytes),
        (0, 0),
        "the parent's lease already holds the child's cpu and ram"
    );
    assert_eq!(grant.pools.get("heavy"), Some(&1));

    let usage = blut::broker::ledger::pool_usage().unwrap();
    let heavy = usage.iter().find(|p| p.name == "heavy").unwrap();
    assert_eq!((heavy.used, heavy.capacity), (1, 1));
    drop(child);
    drop(parent);
}

#[test]
fn a_nested_node_still_waits_for_a_pool_slot() {
    let sb = Sandbox::new(FULL_BOX);
    let parent = admit(
        &sb.ledger(),
        &query("parent", "cpu=4,ram=16G", QueueClass::Ci),
    );
    let first = admit(
        &sb.ledger(),
        &query("first", "cpu=1,pool=heavy", QueueClass::Ci).with_parent(Some(parent_ref("parent"))),
    );
    let second_ledger = sb.ledger();
    let second = query("second", "cpu=1,ram=1G,pool=heavy", QueueClass::Ci)
        .with_parent(Some(parent_ref("parent")));
    let held = holds(&second_ledger, &second);
    assert_eq!(
        rules(&held),
        ["pool.heavy"],
        "only the pool holds it, never the capacity its parent holds"
    );
    drop(first);
    drop(admit(&second_ledger, &second));
    drop(parent);
}

#[test]
fn a_nested_lease_adds_nothing_to_the_host_totals() {
    let sb = Sandbox::new(FULL_BOX);
    let parent = admit(&sb.ledger(), &query("parent", "cpu=3", QueueClass::Ci));
    let child = admit(
        &sb.ledger(),
        &query("child", "cpu=2,ram=4G,pool=heavy", QueueClass::Ci)
            .with_parent(Some(parent_ref("parent"))),
    );

    // One core is free: the parent's three are counted once and the child's
    // two not at all.
    let top_ledger = sb.ledger();
    let fits = query("fits", "cpu=1", QueueClass::Batch);
    let fits_lease = admit(&top_ledger, &fits);

    // Now the box is full, at 4 of 4, not 6 of 4.
    let over = query("over", "cpu=1", QueueClass::Batch);
    let held = holds(&sb.ledger(), &over);
    let cpu = held
        .iter()
        .find(|h| h.rule == "capacity.cpu")
        .unwrap_or_else(|| panic!("held by capacity.cpu: {held:?}"));
    assert_eq!((cpu.current, cpu.limit), (Some(4.0), Some(4.0)));
    drop(fits_lease);
    drop(child);
    drop(parent);
}

#[test]
fn a_top_level_node_keeps_its_full_needs() {
    let sb = Sandbox::new(FULL_BOX);
    let parent = admit(&sb.ledger(), &query("parent", "cpu=4", QueueClass::Ci));
    // The same needs without a parent wait for the capacity, as before.
    let top_ledger = sb.ledger();
    let top = query("top", "cpu=1,pool=heavy", QueueClass::Ci);
    let held = holds(&top_ledger, &top);
    assert!(rules(&held).contains(&"capacity.cpu"), "{held:?}");
    drop(parent);
    let lease = admit(&top_ledger, &top);
    let grant = lease.grant.as_ref().unwrap();
    assert_eq!(grant.cpu_millis, 1000);
    assert_eq!(grant.pools.get("heavy"), Some(&1));
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
