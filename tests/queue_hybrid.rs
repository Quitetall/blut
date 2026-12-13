// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `hybrid` queue policy (S3-hybrid, docs/HOST_SCHEDULING.md) through
//! the ledger's public API: `broker.toml` names the policy, its
//! `[queue.hybrid]` weights and the host's capacity; each launch is its own
//! `broker::ledger::admission` layer, and `try_admit` answers as the real
//! decision does.
//!
//! The policy's properties (each term, the exact fractions, the
//! differential against wspt, critical_path, pack and fifo, overflow,
//! never over-committing, permutation determinism) are unit tests in
//! src/broker/objective/hybrid.rs, because the queue policy's types are
//! crate-internal. Every case points the admission dir, the broker config
//! and the XDG, job, experiment and registry dirs at a temp dir, and sets
//! `[queue] capacity`, so nothing reads this host.

use std::path::Path;
use std::sync::{Arc, Mutex};

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut_types::admission::{HoldReason, QueueClass};
use blut_types::queue::Estimate;
use blut_types::sched::TicketMeta;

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
        std::fs::write(root.join("broker.toml"), broker).unwrap();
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

/// A `broker.toml` with `policy = "hybrid"` and these `[queue.hybrid]`
/// weights, backfill off (only the first ticket in queue order may start)
/// and a host of 8 cores and 32 GiB.
fn broker(weights: [u32; 5]) -> String {
    let [time, dependency, pack, age, fair] = weights;
    format!(
        "[queue]\npolicy = \"hybrid\"\nbackfill = \"off\"\n\
         capacity = {{ cpu = 8, ram = \"32G\", gpu = 0 }}\n\
         [queue.hybrid]\ntime = {time}\ndependency = {dependency}\npack = {pack}\n\
         age = {age}\nfair = {fair}\n"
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
    fn file(sandbox: &Sandbox, q: AdmissionQuery) -> Self {
        let launch = Self {
            ledger: sandbox.ledger(),
            q,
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

fn minutes(n: u64) -> Option<Estimate> {
    Some(Estimate::known(3, n * 60_000, n * 60_000, None))
}

#[test]
fn hybrid_is_accepted_where_the_ledger_loads_it() {
    let sandbox = Sandbox::new("[queue]\npolicy = \"hybrid\"\n[queue.hybrid]\ntime = 2\n");
    let entries = blut::broker::ledger::queue_entries().expect("policy = \"hybrid\" is accepted");
    assert!(entries.is_empty(), "{entries:?}");
    let _ledger = sandbox.ledger();
}

#[test]
fn zero_weights_start_tickets_in_fifo_order() {
    let sandbox = Sandbox::new(&broker([0; 5]));
    // Filed first: a long ticket at priority 0; then a short one, then a
    // short one at priority 3.
    let first = Launch::file(
        &sandbox,
        query("a-long", "cpu=8").with_estimate(minutes(60)),
    );
    let second = Launch::file(
        &sandbox,
        query("b-short", "cpu=8").with_estimate(minutes(1)),
    );
    let urgent = Launch::file(
        &sandbox,
        query("c-urgent", "cpu=8")
            .with_estimate(minutes(1))
            .with_meta(TicketMeta::new().with_priority(3).unwrap()),
    );
    assert_eq!(first.held_by(), ["queue.order"]);
    assert_eq!(second.held_by(), ["queue.order"]);
    drop(urgent.admit());
    let _lease = first.admit();
}

#[test]
fn the_time_term_starts_the_shortest_ticket_first() {
    let sandbox = Sandbox::new(&broker([1, 0, 0, 0, 0]));
    let long = Launch::file(
        &sandbox,
        query("a-long", "cpu=8").with_estimate(minutes(60)),
    );
    let short = Launch::file(
        &sandbox,
        query("b-short", "cpu=8").with_estimate(minutes(1)),
    );
    assert_eq!(long.held_by(), ["queue.order"]);
    let _lease = short.admit();
}

#[test]
fn the_dependency_term_starts_the_longest_path_first() {
    let sandbox = Sandbox::new(&broker([0, 1, 0, 0, 0]));
    let leaf = Launch::file(&sandbox, query("a-leaf", "cpu=8").with_cp_ms(Some(60_000)));
    let root = Launch::file(&sandbox, query("b-root", "cpu=8").with_cp_ms(Some(600_000)));
    assert_eq!(leaf.held_by(), ["queue.order"]);
    let _lease = root.admit();
}

#[test]
fn the_pack_term_starts_the_ram_heavy_ticket_beside_a_cpu_heavy_lease() {
    let sandbox = Sandbox::new(&broker([0, 0, 1, 0, 0]));
    // 6 of 8 cores and 2 of 32 GiB leased.
    let _running = Launch::file(&sandbox, query("lease", "cpu=6,ram=2G")).admit();
    // Filed first: a cpu-heavy ticket; then a ram-heavy one. Both fit.
    let cpu_heavy = Launch::file(&sandbox, query("a-cpu", "cpu=2,ram=2G"));
    let ram_heavy = Launch::file(&sandbox, query("b-ram", "cpu=1,ram=24G"));
    assert_eq!(cpu_heavy.held_by(), ["queue.order"]);
    let _lease = ram_heavy.admit();
}

#[test]
fn a_heavier_term_outweighs_a_lighter_one() {
    // The short ticket has the shorter path: time says b first, dependency
    // says a first. Whichever weighs more wins.
    for (weights, first) in [([3, 1, 0, 0, 0], "b-short"), ([1, 3, 0, 0, 0], "a-deep")] {
        let sandbox = Sandbox::new(&broker(weights));
        let deep = Launch::file(
            &sandbox,
            query("a-deep", "cpu=8")
                .with_estimate(minutes(10))
                .with_cp_ms(Some(100 * 60_000)),
        );
        let short = Launch::file(
            &sandbox,
            query("b-short", "cpu=8")
                .with_estimate(minutes(5))
                .with_cp_ms(Some(5 * 60_000)),
        );
        let (winner, loser) = if first == "a-deep" {
            (deep, short)
        } else {
            (short, deep)
        };
        assert_eq!(loser.held_by(), ["queue.order"], "{weights:?}");
        let _lease = winner.admit();
    }
}
