// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Fair share between projects (S3-fair, docs/HOST_SCHEDULING.md) through
//! the ledger's public API: `broker.toml` turns `[queue.fair_share]` on, a
//! lease released by `broker::ledger::admission` records its use in
//! `<admission_dir>/fairshare.json`, and `queue_entries` and `try_admit`
//! read it back.
//!
//! The policy's properties (decay against a reference table, the flood
//! fixture, weights, the cap, never over-committing) are unit tests beside
//! the code in src/broker/fair_share.rs, because the queue policy's types
//! are crate-internal. Every case points the admission dir, the broker
//! config and the XDG, job and registry dirs at a temp dir, and sets
//! `[queue].capacity`, so nothing reads this host.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use blut_types::queue::QueueEntryState;
use blut_types::sched::TicketMeta;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const HOST: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n";
const FAIR: &str = "[queue.fair_share]\nenabled = true\n";
const A: &str = "github.com/o/a";
const B: &str = "github.com/o/b";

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
        let root = sandbox.dir.path().to_path_buf();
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

    fn fairshare(&self) -> PathBuf {
        self.dir.path().join("admission").join("fairshare.json")
    }

    /// `fairshare.json` as JSON, when it exists.
    fn history(&self) -> Option<serde_json::Value> {
        let bytes = std::fs::read(self.fairshare()).ok()?;
        Some(serde_json::from_slice(&bytes).expect("fairshare.json is JSON"))
    }

    /// Write a history in which `project` used `used` (permille × ms) of
    /// batch just now.
    fn seed(&self, project: &str, used: u64) {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let mut batch = serde_json::Map::new();
        batch.insert(project.to_string(), used.into());
        let history = serde_json::json!({
            "schema": "blut.fairshare/v1",
            "as_of_ms": now,
            "half_life_ms": 6 * 3_600_000u64,
            "capacity": {"cpu_millis": 4000, "ram_bytes": 16u64 << 30},
            "usage": {"batch": batch},
        });
        write(
            &self.fairshare(),
            &serde_json::to_vec_pretty(&history).unwrap(),
        );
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

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn query(job: &str, needs: &str, project: &str) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(QueueClass::Batch)
        .with_meta(TicketMeta::new().with_project(project))
}

fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    ledger.enqueue(q);
    match ledger.try_admit(q, &[]) {
        HostVerdict::Admit(lease) => lease,
        other => panic!("expected {} admitted, got {other:?}", q.job_id),
    }
}

fn holds(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Vec<HoldReason> {
    match ledger.try_admit(q, &[]) {
        HostVerdict::Hold(holds) => holds,
        other => panic!("expected {} held, got {other:?}", q.job_id),
    }
}

fn rules(holds: &[HoldReason]) -> Vec<&str> {
    holds.iter().map(|h| h.rule.as_str()).collect()
}

/// The waiting job ids `queue_entries` lists, in queue order.
fn waiting() -> Vec<String> {
    blut::broker::ledger::queue_entries()
        .unwrap()
        .into_iter()
        .filter(|e| e.state == QueueEntryState::Waiting)
        .map(|e| e.job_id)
        .collect()
}

/// Release a lease `project` held for at least 20 ms of the whole cpu.
fn use_the_host(ledger: &Arc<dyn HostAdmission>, job: &str, project: &str) {
    let lease = admit(ledger, &query(job, "cpu=4", project));
    std::thread::sleep(Duration::from_millis(20));
    drop(lease);
}

#[test]
fn a_release_is_recorded_per_project_and_puts_that_project_behind() {
    let sb = Sandbox::new(&format!("{HOST}{FAIR}"));
    let ledger = sb.ledger();
    // Two spellings of one repository are one account.
    use_the_host(&ledger, "a1", "git@github.com:o/a.git");
    let file = sb.history().expect("the release wrote fairshare.json");
    assert_eq!(file["schema"], "blut.fairshare/v1");
    let used = file["usage"]["batch"][A]
        .as_u64()
        .unwrap_or_else(|| panic!("{file}"));
    assert!(used >= 1000 * 20, "1000 permille for 20 ms or more: {file}");
    assert_eq!(file["capacity"]["cpu_millis"], 4000);

    // A's ticket is filed first, yet B's goes ahead of it.
    let a = query("a2", "cpu=4", "https://github.com/o/a");
    let b = query("b1", "cpu=4", B);
    ledger.enqueue(&a);
    ledger.enqueue(&b);
    assert_eq!(waiting(), ["b1", "a2"]);
    assert_eq!(rules(&holds(&ledger, &a)), ["queue.order"]);
    let lease = admit(&ledger, &b);
    std::thread::sleep(Duration::from_millis(20));
    drop(lease);
    ledger.withdraw(&a);
    let file = sb.history().unwrap();
    assert!(file["usage"]["batch"][B].as_u64().unwrap() > 0, "{file}");
    assert!(file["usage"]["batch"][A].as_u64().unwrap() > 0, "{file}");
}

#[test]
fn with_fair_share_off_nothing_is_recorded_and_the_order_is_fifo() {
    let sb = Sandbox::new(HOST);
    let ledger = sb.ledger();
    use_the_host(&ledger, "a1", A);
    assert!(!sb.fairshare().exists(), "fair share is off");
    let a = query("a2", "cpu=4", A);
    let b = query("b1", "cpu=4", B);
    ledger.enqueue(&a);
    ledger.enqueue(&b);
    assert_eq!(waiting(), ["a2", "b1"]);
    ledger.withdraw(&a);
    ledger.withdraw(&b);
}

#[test]
fn a_corrupt_fairshare_json_falls_back_to_the_base_order() {
    let sb = Sandbox::new(&format!("{HOST}{FAIR}"));
    let ledger = sb.ledger();
    let a = query("a2", "cpu=4", A);
    let b = query("b1", "cpu=4", B);
    ledger.enqueue(&a);
    ledger.enqueue(&b);
    assert_eq!(waiting(), ["a2", "b1"], "no history: the base order");
    // A readable history puts A behind, so the fallback is not vacuous.
    sb.seed(A, 1 << 30);
    assert_eq!(waiting(), ["b1", "a2"]);
    for junk in [
        &b"{\"schema\": \"blut.fairshare/v1\", \"usage\": {"[..],
        b"",
        b"null",
        b"{\"schema\": \"blut.fairshare/v0\"}",
    ] {
        write(&sb.fairshare(), junk);
        assert_eq!(waiting(), ["a2", "b1"], "{junk:?}");
    }
    ledger.withdraw(&a);
    ledger.withdraw(&b);
    // The next release replaces the corrupt file.
    use_the_host(&ledger, "b2", B);
    let file = sb.history().unwrap();
    assert!(file["usage"]["batch"][B].as_u64().unwrap() > 0, "{file}");
}

#[test]
fn the_cap_holds_a_project_only_while_another_waits() {
    let sb = Sandbox::new(&format!("{HOST}{FAIR}cap_permille = 500\n"));
    let ledger = sb.ledger();
    // A holds half the cpu in batch.
    let held = admit(&ledger, &query("a1", "cpu=2", A));
    // B waits: 3 cores do not fit beside A's 2.
    let b = query("b1", "cpu=3", B);
    ledger.enqueue(&b);
    assert_eq!(rules(&holds(&ledger, &b)), ["capacity.cpu"]);
    // A's next ticket fits, but A is at its cap while B waits.
    let a = query("a2", "cpu=1", A);
    ledger.enqueue(&a);
    let capped = holds(&ledger, &a);
    assert_eq!(rules(&capped), ["fair.cap"]);
    assert_eq!(capped[0].kind, HoldKind::Queue);
    assert_eq!(capped[0].resource, "cpu");
    // Once B stops waiting, A's ticket starts.
    ledger.withdraw(&b);
    let second = admit(&ledger, &a);
    drop(second);
    drop(held);
}

#[test]
fn a_capped_ticket_reserves_nothing() {
    for (cap, b_admitted) in [("cap_permille = 500\n", true), ("", false)] {
        let sb = Sandbox::new(&format!("{HOST}{FAIR}{cap}"));
        let ledger = sb.ledger();
        // B's history puts its tickets behind A's.
        sb.seed(B, 1 << 40);
        let held = admit(&ledger, &query("a1", "cpu=2", A));
        let a = query("a2", "cpu=2", A);
        let b = query("b1", "cpu=2", B);
        ledger.enqueue(&a);
        ledger.enqueue(&b);
        assert_eq!(waiting(), ["a2", "b1"], "{cap:?}");
        match ledger.try_admit(&b, &[]) {
            // Capped, A's ticket keeps its place but reserves nothing.
            HostVerdict::Admit(lease) if b_admitted => drop(lease),
            // Uncapped, it reserves its 2 cores and B's does not fit beside.
            HostVerdict::Hold(holds) if !b_admitted => {
                assert_eq!(rules(&holds), ["queue.order"]);
            }
            other => panic!("{cap:?}: {other:?}"),
        }
        ledger.withdraw(&a);
        ledger.withdraw(&b);
        drop(held);
    }
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
