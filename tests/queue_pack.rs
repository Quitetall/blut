// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `pack` queue policy (S3-pack, docs/HOST_SCHEDULING.md) through the
//! ledger's public API: `broker.toml` names the policy and the host's
//! capacity, each launch is its own `broker::ledger::admission` layer, and
//! `try_admit` answers as the real decision does, against the live leases.
//!
//! The policy's properties (the alignment formula, exactness and overflow at
//! extreme capacities, the reference order, never over-committing,
//! permutation determinism) are unit tests in src/broker/objective/pack.rs,
//! because the queue policy's types are crate-internal. Every case points
//! the admission dir, the broker config and the XDG, job, experiment and
//! registry dirs at a temp dir, and sets `[queue] capacity`, so nothing
//! reads this host.

use std::path::Path;
use std::sync::{Arc, Mutex};

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut_types::admission::{HoldReason, QueueClass};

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

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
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

/// A `broker.toml` with `policy`, backfill off (only the first ticket in
/// queue order may start) and a host of 8 cores and 32 GiB.
fn broker(policy: &str) -> String {
    format!(
        "[queue]\npolicy = \"{policy}\"\nbackfill = \"off\"\n\
         capacity = {{ cpu = 8, ram = \"32G\", gpu = 0 }}\n"
    )
}

fn query(job: &str, needs: &str) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(QueueClass::Batch)
}

/// One launch: its own ledger layer and its query, filed.
struct Launch {
    ledger: Arc<dyn HostAdmission>,
    q: AdmissionQuery,
}

impl Launch {
    fn file(sandbox: &Sandbox, job: &str, needs: &str) -> Self {
        let launch = Self {
            ledger: sandbox.ledger(),
            q: query(job, needs),
        };
        launch.ledger.enqueue(&launch.q);
        launch
    }

    fn admit(&self) -> HostLease {
        match self.ledger.try_admit(&self.q, &[]) {
            HostVerdict::Admit(lease) => lease,
            other => panic!("expected {} admitted, got {other:?}", self.q.job_id),
        }
    }

    /// The rules that hold it.
    fn held_by(&self) -> Vec<String> {
        match self.ledger.try_admit(&self.q, &[]) {
            HostVerdict::Hold(holds) => holds.iter().map(|h: &HoldReason| h.rule.clone()).collect(),
            other => panic!("expected {} held, got {other:?}", self.q.job_id),
        }
    }
}

#[test]
fn pack_is_accepted_where_the_ledger_loads_it() {
    let sandbox = Sandbox::new("[queue]\npolicy = \"pack\"\n");
    let entries = blut::broker::ledger::queue_entries().expect("policy = \"pack\" is accepted");
    assert!(entries.is_empty(), "{entries:?}");
    let _ledger = sandbox.ledger();
}

#[test]
fn beside_a_cpu_heavy_lease_a_ram_heavy_ticket_starts_first() {
    for policy in ["fifo", "pack"] {
        let sandbox = Sandbox::new(&broker(policy));
        // 6 of 8 cores and 2 of 32 GiB leased.
        let _running = Launch::file(&sandbox, "lease", "cpu=6,ram=2G").admit();
        // Filed first: a cpu-heavy ticket; then a ram-heavy one. Both fit.
        let cpu_heavy = Launch::file(&sandbox, "a-cpu", "cpu=2,ram=2G");
        let ram_heavy = Launch::file(&sandbox, "b-ram", "cpu=1,ram=24G");
        if policy == "pack" {
            assert_eq!(cpu_heavy.held_by(), ["queue.order"], "{policy}");
            let _lease = ram_heavy.admit();
        } else {
            assert_eq!(ram_heavy.held_by(), ["queue.order"], "{policy}");
            let _lease = cpu_heavy.admit();
        }
    }
}

#[test]
fn a_ticket_that_fits_starts_ahead_of_one_that_does_not() {
    for policy in ["fifo", "pack"] {
        let sandbox = Sandbox::new(&broker(policy));
        let _running = Launch::file(&sandbox, "lease", "cpu=6").admit();
        // Filed first: a ticket that needs more than the 2 free cores.
        let big = Launch::file(&sandbox, "a-big", "cpu=4");
        let small = Launch::file(&sandbox, "b-small", "cpu=1");
        assert!(
            big.held_by().contains(&"capacity.cpu".to_string()),
            "{policy}"
        );
        if policy == "pack" {
            let _lease = small.admit();
        } else {
            assert_eq!(small.held_by(), ["queue.order"], "{policy}");
        }
    }
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
