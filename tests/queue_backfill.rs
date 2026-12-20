// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EASY backfill (S3-easy, docs/HOST_SCHEDULING.md) through the ledger's
//! public API: `broker.toml` sets `[queue] backfill = "easy"`, nodes are
//! admitted by `broker::ledger::admission`, and a backfilled lease that
//! outlives its bound writes `backfill_overrun` to `events.jsonl` when it is
//! released.
//!
//! The properties (oracle bounds keep every reservation, never
//! over-committing for fifo, wspt and critical_path, conservative when every
//! bound is unknown, starving tickets always protected) are unit tests in
//! src/broker/backfill.rs, because the queue policy's types are
//! crate-internal. Every case points the admission dir, the broker config
//! and the XDG, job, experiment and registry dirs at a temp dir, and sets
//! `[queue.capacity]`, so nothing reads this host.

use std::path::Path;
use std::sync::Mutex;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every state directory and the broker
/// config into a temp dir, restoring the environment on drop.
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
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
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
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held (dropped after this body).
            unsafe {
                match value {
                    Some(v) => std::env::set_var(&key, v),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

#[test]
fn easy_is_accepted_where_the_ledger_loads_it() {
    let _sandbox = Sandbox::new("[queue]\nbackfill = \"easy\"\nreserve_depth = 2\n");
    let entries = blut::broker::ledger::queue_entries()
        .unwrap_or_else(|e| panic!("backfill = \"easy\" is refused: {e}"));
    assert!(entries.is_empty(), "{entries:?}");
}

/// Nodes admitted by the ledger in this process. The ledger's liveness is a
/// flock, so Linux only.
#[cfg(target_os = "linux")]
mod ledger {
    use std::sync::Arc;
    use std::time::Duration;

    use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
    use blut_types::admission::{HoldReason, QueueClass};
    use blut_types::queue::Estimate;

    use super::Sandbox;

    /// Four cores, no GPU and one `lic` slot, with `backfill` set to `mode`.
    fn host(mode: &str) -> String {
        format!(
            "[pools.lic]\nslots = 1\n\n[queue]\nlegacy_gpu_lock = false\nbackfill = \"{mode}\"\n\n\
             [queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n"
        )
    }

    fn ledger() -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    fn query(job: &str, needs: &str, class: QueueClass, timeout_ms: u64) -> AdmissionQuery {
        AdmissionQuery::new(job, 0, "stage")
            .with_needs(needs.parse().expect("needs parse"))
            .with_class(class)
            .with_timeout_ms(Some(timeout_ms))
    }

    fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
        ledger.enqueue(q);
        match ledger.try_admit(q, &[]) {
            HostVerdict::Admit(lease) => lease,
            other => panic!("expected {} admitted, got {other:?}", q.job_id),
        }
    }

    fn holds(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Vec<String> {
        ledger.enqueue(q);
        match ledger.try_admit(q, &[]) {
            HostVerdict::Hold(holds) => holds.iter().map(HoldReason::to_string).collect(),
            other => panic!("expected {} held, got {other:?}", q.job_id),
        }
    }

    /// `a` holds the only `lic` slot and two cores for at most a minute (its
    /// timeout). `h` (interactive) waits for the slot and a third core, then
    /// needs three of the four cores for at most a minute: its shadow time
    /// is a minute away, when one core is spare. Two cores are free now.
    fn scene(ledger: &Arc<dyn HostAdmission>) -> HostLease {
        let a = admit(
            ledger,
            &query("a", "cpu=2,pool=lic", QueueClass::Interactive, 60_000),
        );
        let held = holds(
            ledger,
            &query("h", "cpu=3,pool=lic", QueueClass::Interactive, 60_000),
        );
        // Nothing is ahead of it: only its needs hold it.
        assert_eq!(held.len(), 2, "{held:?}");
        assert!(held[0].starts_with("held by capacity.cpu"), "{held:?}");
        assert!(held[1].starts_with("held by pool.lic"), "{held:?}");
        a
    }

    const BEHIND_ONE: &str = "held by queue.order - behind 1 higher-priority node(s)";

    fn events(sandbox: &Sandbox) -> Vec<serde_json::Value> {
        std::fs::read_to_string(sandbox.path().join("admission").join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn overruns(sandbox: &Sandbox) -> Vec<serde_json::Value> {
        events(sandbox)
            .into_iter()
            .filter(|e| e["event"] == "backfill_overrun")
            .collect()
    }

    #[test]
    fn a_node_that_ends_before_the_reservation_starts_now() {
        let sandbox = Sandbox::new(&host("easy"));
        let ledger = ledger();
        let a = scene(&ledger);

        // An hour's timeout runs past h's shadow time, and two cores do not
        // fit in the one spare then: held, although its p80 says 5 ms.
        let long = query("long", "cpu=2", QueueClass::Batch, 3_600_000)
            .with_estimate(Some(Estimate::known(3, 5, 5, None)));
        assert_eq!(holds(&ledger, &long), [BEHIND_ONE]);

        // Five milliseconds end long before it: started now, backfilled.
        // `long` is ahead of it, but beyond reserve_depth (1) and not
        // starving, so it is not protected.
        let short = query("short", "cpu=2", QueueClass::Batch, 5);
        let lease = admit(&ledger, &short);
        let entries = blut::broker::ledger::queue_entries().unwrap();
        let entry = |job: &str| entries.iter().find(|e| e.job_id == job).unwrap();
        assert!(entry("short").backfilled, "{entries:?}");
        assert!(!entry("a").backfilled);

        // It outlives its bound; the release records by how much.
        std::thread::sleep(Duration::from_millis(30));
        drop(lease);
        let got = overruns(&sandbox);
        assert_eq!(got.len(), 1, "{got:?}");
        let event = &got[0];
        assert_eq!(event["job_id"], "short");
        assert_eq!(event["class"], "batch");
        assert_eq!(event["bound"], "timeout");
        assert_eq!(event["bound_ms"], 5);
        let held = event["held_ms"].as_u64().unwrap();
        assert!(held >= 30, "{event}");
        assert_eq!(event["overrun_ms"].as_u64(), Some(held - 5));

        // `a` was not backfilled: its release records no overrun.
        drop(a);
        assert_eq!(overruns(&sandbox).len(), 1);
    }

    #[test]
    fn conservative_holds_the_same_node() {
        let _sandbox = Sandbox::new(&host("conservative"));
        let ledger = ledger();
        let _a = scene(&ledger);
        // Two cores beside a's two and h's three do not fit.
        let short = query("short", "cpu=2", QueueClass::Batch, 5);
        assert_eq!(holds(&ledger, &short), [BEHIND_ONE]);
    }

    #[test]
    fn a_lease_admitted_with_nothing_ahead_records_no_overrun() {
        let sandbox = Sandbox::new(&host("easy"));
        let ledger = ledger();
        let lease = admit(&ledger, &query("solo", "cpu=1", QueueClass::Batch, 1));
        std::thread::sleep(Duration::from_millis(10));
        drop(lease);
        assert!(
            events(&sandbox).iter().any(|e| e["event"] == "release"),
            "the release is recorded"
        );
        assert!(overruns(&sandbox).is_empty());
    }
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
