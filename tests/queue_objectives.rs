// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `wspt` and `critical_path` queue policies (S3-wspt-cp,
//! docs/HOST_SCHEDULING.md) through the ledger's public API: `broker.toml`
//! names the policy, tickets are files in the admission dir, and
//! `broker::ledger::queue_entries` reads them back in queue order.
//!
//! The policies' properties (Smith's rule against brute force, Hu's bound,
//! never over-committing, permutation determinism, the starvation bound) are
//! unit tests beside the code, in src/broker/objective/, because the queue
//! policy's types are crate-internal. Every case points the admission dir,
//! the broker config and the XDG, job and registry dirs at a temp dir.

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
        std::fs::create_dir_all(root.join("admission").join("tickets")).unwrap();
        sandbox.set("BLUT_REGISTRY_DB", root.join("registry.db"));
        sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
        sandbox.set("BLUT_BOOT_ID", "boot-1");
        sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
        sandbox.set("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"));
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
fn both_policies_are_accepted_where_the_ledger_loads_them() {
    for name in ["wspt", "critical_path"] {
        let _sandbox = Sandbox::new(&format!("[queue]\npolicy = \"{name}\"\n"));
        let entries = blut::broker::ledger::queue_entries()
            .unwrap_or_else(|e| panic!("policy = \"{name}\" is refused: {e}"));
        assert!(entries.is_empty(), "{name}: {entries:?}");
    }
}

/// Tickets filed as files, kept live by holding their locks as the process
/// that filed them would. The ledger's liveness is a flock, so Linux only.
#[cfg(target_os = "linux")]
mod filed {
    use std::fs::File;

    use super::Sandbox;

    /// One ticket of a batch of filed ones.
    struct Ticket {
        job: &'static str,
        class: &'static str,
        priority: i8,
        est_ms: Option<u64>,
        cp_ms: Option<u64>,
    }

    impl Ticket {
        fn new(job: &'static str, class: &'static str, priority: i8) -> Self {
            Self {
                job,
                class,
                priority,
                est_ms: None,
                cp_ms: None,
            }
        }

        fn est(mut self, ms: u64) -> Self {
            self.est_ms = Some(ms);
            self
        }

        fn cp(mut self, ms: u64) -> Self {
            self.cp_ms = Some(ms);
            self
        }
    }

    /// Write `tickets` into the sandbox's ledger, all filed at 0 (long ago,
    /// so ageing has put every class in one band), and lock each one.
    fn file(sandbox: &Sandbox, tickets: &[Ticket]) -> Vec<File> {
        let mut locks = Vec::new();
        for t in tickets {
            let mut entry = serde_json::json!({
                "schema": "blut.ledger.ticket/v1",
                "job_id": t.job,
                "node_idx": 0,
                "stage": "command",
                "class": t.class,
                "needs": {"cpu_millis": 1000},
                "enqueued_ms": 0,
                "pid": std::process::id(),
                "host": "queue-objectives",
            });
            if t.priority != 0 {
                entry["meta"] = serde_json::json!({"priority": t.priority});
            }
            if let Some(ms) = t.est_ms {
                entry["estimate"] = serde_json::json!({
                    "kind": "known",
                    "samples": 3,
                    "median_ms": ms,
                    "p80_ms": ms,
                    "remaining_ms": null,
                });
            }
            if let Some(ms) = t.cp_ms {
                entry["cp_ms"] = serde_json::json!(ms);
            }
            let stem = format!("0-{}-0", t.job);
            let json = sandbox
                .path()
                .join("admission")
                .join("tickets")
                .join(format!("{stem}.json"));
            std::fs::write(&json, serde_json::to_vec_pretty(&entry).unwrap()).unwrap();
            let lock = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(json.with_extension("lock"))
                .unwrap();
            lock.try_lock().expect("the ticket lock is free");
            locks.push(lock);
        }
        locks
    }

    /// The job ids `queue_entries` lists, in order.
    fn queue() -> Vec<String> {
        blut::broker::ledger::queue_entries()
            .unwrap()
            .into_iter()
            .map(|e| e.job_id)
            .collect()
    }

    fn tickets_for_wspt() -> Vec<Ticket> {
        // Class weights are the defaults: interactive 4, ci 2, batch 1.
        vec![
            // 60000 / (1 × 2^8) = 234.4
            Ticket::new("a", "batch", 0).est(60_000),
            // 60000 / (2 × 2^8) = 117.2
            Ticket::new("b", "ci", 0).est(60_000),
            // 100000 / (1 × 2^10) = 97.7
            Ticket::new("c", "batch", 2).est(100_000),
            // 30000 / (4 × 2^7) = 58.6
            Ticket::new("d", "interactive", -1).est(30_000),
            // No estimate: unknown_estimate, 600000 / (1 × 2^8) = 2343.8
            Ticket::new("e", "batch", 0),
        ]
    }

    #[test]
    fn fifo_orders_the_same_tickets_by_priority_then_arrival() {
        let sandbox = Sandbox::new("[queue]\nunknown_estimate = \"10m\"\n");
        let _locks = file(&sandbox, &tickets_for_wspt());
        assert_eq!(queue(), ["c", "a", "b", "e", "d"]);
    }

    #[test]
    fn wspt_orders_filed_tickets_by_estimate_per_weight() {
        let sandbox = Sandbox::new("[queue]\npolicy = \"wspt\"\nunknown_estimate = \"10m\"\n");
        let _locks = file(&sandbox, &tickets_for_wspt());
        assert_eq!(queue(), ["d", "c", "b", "a", "e"]);
    }

    #[test]
    fn critical_path_orders_filed_tickets_by_remaining_path() {
        let sandbox =
            Sandbox::new("[queue]\npolicy = \"critical_path\"\nunknown_estimate = \"10m\"\n");
        let _locks = file(
            &sandbox,
            &[
                Ticket::new("a", "batch", 0).est(10_000).cp(50_000),
                Ticket::new("b", "ci", 0).est(10_000).cp(90_000),
                // The same path as a, at a higher priority.
                Ticket::new("c", "batch", 3).est(10_000).cp(50_000),
                // The same path and priority as a: wspt, 5000 / 4 < 10000 / 1.
                Ticket::new("d", "interactive", 0).est(5_000).cp(50_000),
                // No path: its own estimate.
                Ticket::new("e", "batch", 0).est(200_000),
                // Neither: unknown_estimate, 10 minutes.
                Ticket::new("f", "batch", 0),
            ],
        );
        assert_eq!(queue(), ["f", "e", "b", "c", "d", "a"]);
    }
}
