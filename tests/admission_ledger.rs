// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host admission ledger (#138, docs/GENERAL_RUNNER.md "Ledger") through
//! its public API: `broker::ledger::admission`, `queue_entries`,
//! `pool_usage`, and the `blut queue pools` / `blut queue gc` commands.
//!
//! Cross-process cases (`#[cfg(unix)]`) re-execute this test binary: its
//! ignored `ledger_child` test takes one lease and holds it until told to
//! release it, and `cli_child` runs the CLI so its output can be read. Every
//! case points the admission dir, broker config, XDG dirs and jobs dir at a
//! temp dir and sets `[queue].capacity`, so nothing reads this host.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use blut_types::queue::QueueEntryState;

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
    /// A sandbox whose `broker.toml` is `broker` (`None`: no file).
    fn new(broker: Option<&str>) -> Self {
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
        sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
        sandbox.set("BLUT_BOOT_ID", "boot-1");
        sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
        sandbox.set("CUDA_VISIBLE_DEVICES", "");
        if let Some(text) = broker {
            sandbox.broker(text);
        }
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

    /// Write `broker.toml`; `{root}` stands for the sandbox dir.
    fn broker(&self, text: &str) {
        let text = text.replace("{root}", &self.path().display().to_string());
        std::fs::write(self.path().join("broker.toml"), with_admission(&text)).unwrap();
    }

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    fn admission_dir(&self) -> PathBuf {
        self.path().join("admission")
    }

    fn files(&self, sub: &str) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.admission_dir().join(sub))
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.ends_with(".json"))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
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

fn query(job: &str, node: u32, needs: &str, class: QueueClass) -> AdmissionQuery {
    AdmissionQuery::new(job, node, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(class)
}

fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    ledger.enqueue(q);
    match ledger.try_admit(q, &[]) {
        HostVerdict::Admit(lease) => lease,
        other => panic!(
            "expected {}/{} admitted, got {other:?}",
            q.job_id, q.node_idx
        ),
    }
}

fn holds(
    ledger: &Arc<dyn HostAdmission>,
    q: &AdmissionQuery,
    prior: &[HoldReason],
) -> Vec<HoldReason> {
    ledger.enqueue(q);
    match ledger.try_admit(q, prior) {
        HostVerdict::Hold(holds) => holds,
        other => panic!("expected {}/{} held, got {other:?}", q.job_id, q.node_idx),
    }
}

fn rules(holds: &[HoldReason]) -> Vec<&str> {
    holds.iter().map(|h| h.rule.as_str()).collect()
}

const CPU4: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n";

// ── In-process cases (every platform) ───────────────────────────────────

#[test]
fn without_a_broker_file_there_is_no_ledger() {
    let _sb = Sandbox::new(None);
    let cfg = blut::config::broker::load().unwrap();
    assert!(blut::broker::ledger::admission(&cfg).is_none());
    assert!(blut::broker::ledger::pool_usage().unwrap().is_empty());
}

#[test]
fn a_lease_excludes_what_does_not_fit_until_it_drops() {
    let sb = Sandbox::new(Some(CPU4));
    let first = sb.ledger();
    let second = sb.ledger();
    let lease = admit(&first, &query("a", 0, "cpu=3", QueueClass::Batch));
    assert_eq!(lease.layer, "ledger");
    assert_eq!(lease.grant.as_ref().unwrap().cpu_millis, 3000);
    let q = query("b", 0, "cpu=3", QueueClass::Batch);
    let held = holds(&second, &q, &[]);
    assert_eq!(rules(&held), ["capacity.cpu"]);
    assert_eq!(held[0].kind, HoldKind::Capacity);
    assert_eq!((held[0].current, held[0].limit), (Some(3.0), Some(4.0)));
    assert_eq!(sb.files("leases").len(), 1);
    drop(lease);
    assert!(
        sb.files("leases").is_empty(),
        "the lease file goes with the lease"
    );
    let lease = admit(&second, &q);
    assert!(
        sb.files("tickets").is_empty(),
        "the admitted ticket is gone"
    );
    drop(lease);
}

#[test]
fn needs_beyond_the_capacity_are_refused() {
    let sb = Sandbox::new(Some(CPU4));
    let ledger = sb.ledger();
    let q = query("big", 0, "cpu=8", QueueClass::Batch);
    ledger.enqueue(&q);
    match ledger.try_admit(&q, &[]) {
        HostVerdict::Refuse(message) => assert!(message.contains("cpu"), "{message}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    ledger.withdraw(&q);
    assert!(
        sb.files("tickets").is_empty(),
        "withdraw removes the ticket"
    );
}

/// Memory admission (docs/PARTICIPATION.md P14) through the public API:
/// with the RAM capacity probed, what is in use outside BLUT
/// (`MemTotal - MemAvailable`, read from the `$BLUT_MEMINFO` fixture here)
/// holds a node that declares 2 GiB on `capacity.ram` until it fits; it is
/// never refused for it. A node billed the default (an estimate) runs alone
/// instead, once no BLUT lease holds RAM (M1).
#[test]
fn a_node_waits_for_memory_in_use_and_starts_once_it_is_free() {
    let mut sb = Sandbox::new(Some("[queue]\ncapacity = { cpu = 4, gpu = 0 }\n"));
    let meminfo = sb.path().join("meminfo");
    let reading = |total_kib: u64, available_kib: u64| {
        std::fs::write(
            &meminfo,
            format!(
                "MemTotal:       {total_kib} kB\nMemFree:        1024 kB\n\
                 MemAvailable:   {available_kib} kB\n"
            ),
        )
        .unwrap();
    };
    sb.set("BLUT_MEMINFO", &meminfo);
    const GIB_KIB: u64 = 1 << 20;
    // 10G total, 7G in use: 8G may be committed, 7 + 2 does not fit.
    reading(10 * GIB_KIB, 3 * GIB_KIB);
    let ledger = sb.ledger();
    let q = query("a", 0, "cpu=1,ram=2G", QueueClass::Ci);
    let held = holds(&ledger, &q, &[]);
    assert_eq!(rules(&held), ["capacity.ram"]);
    assert_eq!((held[0].current, held[0].limit), (Some(7.0), Some(8.0)));
    assert!(
        held[0]
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("in use outside BLUT"),
        "{:?}",
        held[0].reason
    );
    // Memory freed: the same ticket starts.
    reading(10 * GIB_KIB, 6 * GIB_KIB);
    let lease = admit(&ledger, &q);
    drop(lease);
    // Billed the default 2G, an estimate: with 7G in use outside and no
    // BLUT lease holding RAM it runs alone rather than waiting for the
    // outside use to drop, which it may never do.
    reading(10 * GIB_KIB, 3 * GIB_KIB);
    let lease = admit(&ledger, &query("u", 0, "cpu=1", QueueClass::Ci));
    drop(lease);
    // A footprint above what may ever be committed is refused at once.
    let big = query("big", 0, "ram=9G", QueueClass::Ci);
    ledger.enqueue(&big);
    match ledger.try_admit(&big, &[]) {
        HostVerdict::Refuse(message) => assert!(message.contains("ram"), "{message}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    ledger.withdraw(&big);
}

#[test]
fn a_ci_ticket_overtakes_a_batch_ticket() {
    let sb = Sandbox::new(Some(CPU4));
    let blocker = admit(
        &sb.ledger(),
        &query("blocker", 0, "cpu=4", QueueClass::Batch),
    );
    let batch_ledger = sb.ledger();
    let ci_ledger = sb.ledger();
    let batch = query("batch", 0, "cpu=4", QueueClass::Batch);
    let ci = query("ci", 0, "cpu=4", QueueClass::Ci);
    assert_eq!(rules(&holds(&batch_ledger, &batch, &[])), ["capacity.cpu"]);
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(rules(&holds(&ci_ledger, &ci, &[])), ["capacity.cpu"]);
    assert_eq!(
        rules(&holds(&batch_ledger, &batch, &[])),
        ["capacity.cpu", "queue.order"],
        "the batch ticket is now behind the CI one"
    );
    drop(blocker);
    let behind = holds(&batch_ledger, &batch, &[]);
    assert_eq!(rules(&behind), ["queue.order"]);
    assert_eq!(
        behind[0].reason.as_deref(),
        Some("behind 1 higher-priority node(s)")
    );
    let lease = admit(&ci_ledger, &ci);
    drop(lease);
    drop(admit(&batch_ledger, &batch));
}

#[test]
fn backfill_admits_a_small_node_only_when_it_does_not_delay_the_head() {
    let sb = Sandbox::new(Some(&format!("{CPU4}[pools.lic]\nslots = 1\n")));
    let _blocker = admit(
        &sb.ledger(),
        &query("blocker", 0, "cpu=1,pool=lic", QueueClass::Batch),
    );
    let head_ledger = sb.ledger();
    let head = query("head", 0, "cpu=1,pool=lic", QueueClass::Interactive);
    let held = holds(&head_ledger, &head, &[]);
    assert_eq!(rules(&held), ["pool.lic"]);
    assert_eq!(held[0].kind, HoldKind::Pool);
    // Three cores would leave the head no core once the pool frees.
    let big = query("big", 0, "cpu=3", QueueClass::Batch);
    assert_eq!(rules(&holds(&sb.ledger(), &big, &[])), ["queue.order"]);
    // One core leaves the head's core free: it starts now.
    let small = admit(&sb.ledger(), &query("small", 0, "cpu=1", QueueClass::Batch));
    drop(small);
}

#[test]
fn an_ambient_held_head_keeps_its_place_but_does_not_block_backfill() {
    let sb = Sandbox::new(Some(CPU4));
    let _blocker = admit(
        &sb.ledger(),
        &query("blocker", 0, "cpu=1", QueueClass::Batch),
    );
    let head_ledger = sb.ledger();
    let head = query("head", 0, "cpu=2", QueueClass::Interactive);
    let ambient = HoldReason::new("load", HoldKind::Ambient)
        .with_resource("load")
        .with_current(9.0)
        .with_limit("<=", 4.0);
    // Held, with no ambient echo and nothing ahead: no `queue.order` hold
    // either (S2a: no hold says "behind 0").
    let held = holds(&head_ledger, &head, std::slice::from_ref(&ambient));
    assert!(held.is_empty(), "no ambient echo, no queue.order: {held:?}");
    let entries = blut::broker::ledger::queue_entries().unwrap();
    let head_entry = entries.iter().find(|e| e.job_id == "head").unwrap();
    assert_eq!(head_entry.state, QueueEntryState::Waiting);
    assert!(head_entry.holds.iter().any(|h| h.rule == "load"));
    let enqueued = head_entry.enqueued_unix_ms;

    // The held head reserves nothing: three cores start behind it.
    let big = admit(&sb.ledger(), &query("big", 0, "cpu=3", QueueClass::Batch));

    // Once the rule clears the head is first again: a later ticket of the
    // same class waits behind it.
    assert_eq!(rules(&holds(&head_ledger, &head, &[])), ["capacity.cpu"]);
    let later = query("later", 0, "cpu=1", QueueClass::Interactive);
    let later_ledger = sb.ledger();
    let behind = holds(&later_ledger, &later, &[]);
    assert!(rules(&behind).contains(&"queue.order"), "{behind:?}");
    let entries = blut::broker::ledger::queue_entries().unwrap();
    let order: Vec<&str> = entries
        .iter()
        .filter(|e| e.state == QueueEntryState::Waiting)
        .map(|e| e.job_id.as_str())
        .collect();
    assert_eq!(order, ["head", "later"]);
    let head_entry = entries.iter().find(|e| e.job_id == "head").unwrap();
    assert_eq!(head_entry.enqueued_unix_ms, enqueued, "kept its place");
    drop(big);
}

#[test]
fn gc_keeps_previous_boot_entries() {
    let mut sb = Sandbox::new(Some(CPU4));
    // A process of boot 1 filed a ticket and went away with the boot.
    let old = sb.ledger();
    old.enqueue(&query("old", 0, "cpu=1", QueueClass::Batch));
    drop(old);
    sb.set("BLUT_BOOT_ID", "boot-2");
    // A process of this boot did the same and died.
    let dead = sb.ledger();
    dead.enqueue(&query("dead", 0, "cpu=1", QueueClass::Batch));
    drop(dead);
    let live = sb.ledger();
    live.enqueue(&query("live", 0, "cpu=1", QueueClass::Batch));
    assert_eq!(sb.files("tickets").len(), 3);

    run_cli(&["queue", "gc", "--dry-run"]);
    assert_eq!(sb.files("tickets").len(), 3, "a dry run removes nothing");
    run_cli(&["queue", "gc"]);
    let left = sb.files("tickets");
    assert_eq!(left.len(), 2, "{left:?}");
    assert!(left.iter().any(|n| n.contains("-old-0")), "{left:?}");
    assert!(left.iter().any(|n| n.contains("-live-0")), "{left:?}");
    // The previous-boot ticket never counts in this boot's queue.
    let waiting: Vec<String> = blut::broker::ledger::queue_entries()
        .unwrap()
        .into_iter()
        .map(|e| e.job_id)
        .collect();
    assert_eq!(waiting, ["live"]);
    live.withdraw(&query("live", 0, "cpu=1", QueueClass::Batch));
}

#[test]
fn a_previous_boot_ticket_is_adopted_with_its_enqueued_ms() {
    let mut sb = Sandbox::new(Some(CPU4));
    let first = sb.ledger();
    let q = query("job-x", 1, "cpu=1", QueueClass::Ci);
    first.enqueue(&q);
    let before = blut::broker::ledger::queue_entries().unwrap();
    assert_eq!(before.len(), 1);
    let enqueued = before[0].enqueued_unix_ms;
    drop(first);
    sb.set("BLUT_BOOT_ID", "boot-2");
    std::thread::sleep(Duration::from_millis(5));
    let second = sb.ledger();
    second.enqueue(&q);
    let after = blut::broker::ledger::queue_entries().unwrap();
    assert_eq!(after.len(), 1, "{after:?}");
    assert_eq!(after[0].enqueued_unix_ms, enqueued);
    assert_eq!(after[0].boot_id.as_deref(), Some("boot-2"));
    assert_eq!(after[0].pid, Some(std::process::id()));
    assert_eq!(sb.files("tickets").len(), 1);
    second.withdraw(&q);
}

#[test]
fn events_record_admit_hold_and_release() {
    let sb = Sandbox::new(Some(CPU4));
    let ledger = sb.ledger();
    let lease = admit(&ledger, &query("a", 0, "cpu=4", QueueClass::Batch));
    let waiting = query("b", 0, "cpu=1", QueueClass::Batch);
    holds(&ledger, &waiting, &[]);
    holds(&ledger, &waiting, &[]);
    drop(lease);
    drop(admit(&ledger, &waiting));
    let text = std::fs::read_to_string(sb.admission_dir().join("events.jsonl")).unwrap();
    let events: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let kinds: Vec<(&str, &str)> = events
        .iter()
        .map(|e| {
            assert!(e["at_ms"].as_u64().is_some(), "{e}");
            (e["event"].as_str().unwrap(), e["job_id"].as_str().unwrap())
        })
        .collect();
    assert_eq!(
        kinds,
        [
            ("file", "a"),
            ("admit", "a"),
            ("file", "b"),
            ("hold", "b"),
            ("release", "a"),
            ("admit", "b"),
            ("release", "b")
        ],
        "one file record per ticket, one hold record per change of the hold set"
    );
    assert_eq!(events[3]["holds"][0]["rule"], "capacity.cpu");
    assert!(
        events[0]["ticket"]
            .as_str()
            .is_some_and(|t| t.ends_with("-a-0")),
        "{events:?}"
    );
    assert_eq!(events[2]["class"], "batch");
}

/// Run the CLI in this process (its output goes to the test's stdout).
fn run_cli(args: &[&str]) {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(blut::cli::run_from(
        blut::framework::cookbook::Catalog::new(),
        argv,
    ))
    .unwrap_or_else(|e| panic!("blut {args:?}: {e:#}"));
}

// ── Cross-process cases ─────────────────────────────────────────────────

#[cfg(unix)]
mod cross_process {
    use super::*;
    use std::process::{Child, Command, Stdio};
    use std::time::Instant;

    /// The `scheduler.lock` directory (`$XDG_DATA_HOME/lamu`).
    #[cfg(target_os = "linux")]
    fn lock_dir(sb: &Sandbox) -> PathBuf {
        sb.path().join("xdg-data").join("lamu")
    }

    const CHILD_ENV: &str = "BLUT_LEDGER_TEST_CHILD";
    const CLI_ENV: &str = "BLUT_LEDGER_TEST_CLI";

    #[derive(serde::Serialize, serde::Deserialize)]
    struct ChildSpec {
        job: String,
        needs: String,
        ready: PathBuf,
        release: PathBuf,
    }

    /// The child: take one lease, report its GPU devices in `ready`, hold
    /// it until `release` exists, then drop it.
    #[test]
    #[ignore = "child-process entry for the cross-process ledger tests"]
    fn ledger_child() {
        let Ok(spec) = std::env::var(CHILD_ENV) else {
            return;
        };
        let spec: ChildSpec = serde_json::from_str(&spec).unwrap();
        let cfg = blut::config::broker::load().unwrap();
        let ledger = blut::broker::ledger::admission(&cfg).unwrap();
        let q = query(&spec.job, 0, &spec.needs, QueueClass::Batch);
        ledger.enqueue(&q);
        let deadline = Instant::now() + Duration::from_secs(60);
        let lease = loop {
            match ledger.try_admit(&q, &[]) {
                HostVerdict::Admit(lease) => break lease,
                HostVerdict::Hold(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25))
                }
                other => panic!("child {}: {other:?}", spec.job),
            }
        };
        let devices = lease
            .grant
            .as_ref()
            .map(|g| g.gpu_devices.clone())
            .unwrap_or_default();
        let tmp = spec.ready.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(&devices).unwrap()).unwrap();
        std::fs::rename(&tmp, &spec.ready).unwrap();
        while !spec.release.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        drop(lease);
    }

    /// The child: run the CLI with the arguments in `CLI_ENV` between two
    /// markers, so the parent can cut its output out of the harness's.
    #[test]
    #[ignore = "child-process entry for the CLI output goldens"]
    fn cli_child() {
        let Ok(args) = std::env::var(CLI_ENV) else {
            return;
        };
        let args: Vec<String> = serde_json::from_str(&args).unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        use std::io::Write;
        println!("<<<cli");
        std::io::stdout().flush().unwrap();
        let result = rt.block_on(blut::cli::run_from(
            blut::framework::cookbook::Catalog::new(),
            args,
        ));
        std::io::stdout().flush().unwrap();
        println!("cli>>>");
        std::io::stdout().flush().unwrap();
        if let Err(e) = result {
            eprintln!("child error: {e:#}");
            std::process::exit(1);
        }
    }

    /// A child process, killed if the test ends without releasing it.
    struct Holder {
        child: Option<Child>,
        ready: PathBuf,
        release: PathBuf,
    }

    impl Holder {
        fn spawn(sb: &Sandbox, job: &str, needs: &str) -> Self {
            let ready = sb.path().join(format!("{job}.ready"));
            let release = sb.path().join(format!("{job}.release"));
            let spec = ChildSpec {
                job: job.into(),
                needs: needs.into(),
                ready: ready.clone(),
                release: release.clone(),
            };
            let log = std::fs::File::create(sb.path().join(format!("{job}.log"))).unwrap();
            let child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "cross_process::ledger_child",
                    "--exact",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ENV, serde_json::to_string(&spec).unwrap())
                .stdin(Stdio::null())
                .stdout(log.try_clone().unwrap())
                .stderr(log)
                .spawn()
                .unwrap();
            Self {
                child: Some(child),
                ready,
                release,
            }
        }

        #[cfg(target_os = "linux")]
        fn pid(&self) -> u32 {
            self.child.as_ref().unwrap().id()
        }

        /// The GPU devices of the child's lease, once it holds one.
        fn wait_ready(&self) -> Vec<u32> {
            assert!(
                wait_for(|| self.ready.exists(), Duration::from_secs(30)),
                "child never admitted ({})",
                self.ready.display()
            );
            serde_json::from_slice(&std::fs::read(&self.ready).unwrap()).unwrap()
        }

        fn is_ready(&self) -> bool {
            self.ready.exists()
        }

        /// Release the lease and wait for the child to exit.
        fn release(mut self) {
            std::fs::write(&self.release, b"").unwrap();
            let status = self.child.take().unwrap().wait().unwrap();
            assert!(status.success(), "child failed: {status}");
        }

        /// SIGKILL the child and reap it.
        fn kill(mut self) {
            let mut child = self.child.take().unwrap();
            child.kill().unwrap();
            child.wait().unwrap();
        }
    }

    impl Drop for Holder {
        fn drop(&mut self) {
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    fn wait_for(mut done: impl FnMut() -> bool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if done() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        done()
    }

    /// The output the CLI printed in a child process.
    fn cli_output(sb: &Sandbox, args: &[&str]) -> String {
        let argv: Vec<String> = std::iter::once("blut")
            .chain(args.iter().copied())
            .map(String::from)
            .collect();
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "cross_process::cli_child",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CLI_ENV, serde_json::to_string(&argv).unwrap())
            .current_dir(sb.path())
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "blut {args:?} failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let start = stdout.find("<<<cli\n").expect("start marker") + "<<<cli\n".len();
        let end = stdout.find("cli>>>").expect("end marker");
        stdout[start..end].to_string()
    }

    #[test]
    fn two_processes_needing_three_of_four_cores_are_never_leased_together() {
        let sb = Sandbox::new(Some(CPU4));
        let first = Holder::spawn(&sb, "first", "cpu=3");
        first.wait_ready();
        let second = Holder::spawn(&sb, "second", "cpu=3");
        // The parent is a third process asking for the same.
        let q = query("parent", 0, "cpu=3", QueueClass::Batch);
        let ledger = sb.ledger();
        assert_eq!(rules(&holds(&ledger, &q, &[])), ["capacity.cpu"]);
        std::thread::sleep(Duration::from_millis(500));
        assert!(!second.is_ready(), "two leases of 3 cores on 4");
        ledger.withdraw(&q);
        first.release();
        second.wait_ready();
        assert_eq!(sb.files("leases").len(), 1);
        second.release();
        assert!(sb.files("leases").is_empty());
    }

    #[test]
    fn sigkill_of_the_holder_frees_the_lease_at_once() {
        let sb = Sandbox::new(Some(CPU4));
        let holder = Holder::spawn(&sb, "victim", "cpu=3");
        holder.wait_ready();
        let ledger = sb.ledger();
        let q = query("next", 0, "cpu=3", QueueClass::Batch);
        assert_eq!(rules(&holds(&ledger, &q, &[])), ["capacity.cpu"]);
        holder.kill();
        let lease = admit(&ledger, &q);
        let leases = sb.files("leases");
        assert_eq!(leases.len(), 1, "the dead lease was collected: {leases:?}");
        drop(lease);
    }

    /// A shim `systemctl` that reports unit `blut-toy-1-1` of `job` in the
    /// state written to `state`.
    #[cfg(target_os = "linux")]
    fn systemctl_shim(sb: &Sandbox, job: &str) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let state = sb.path().join("unit.state");
        std::fs::write(&state, "active").unwrap();
        let shim = sb.path().join("systemctl");
        std::fs::write(
            &shim,
            format!(
                "#!/bin/sh\necho Id=blut-toy-1-1.service\necho \"ActiveState=$(cat {})\"\necho 'Description=blut job {job}'\n",
                state.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
        (shim, state)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_lease_whose_unit_still_runs_outlives_its_driver() {
        let mut sb = Sandbox::new(Some(CPU4));
        let job = "unit-job";
        let job_dir = sb.path().join("jobs").join(job);
        std::fs::create_dir_all(&job_dir).unwrap();
        std::fs::write(job_dir.join("systemd_units_by_node"), "0 blut-toy-1-1\n").unwrap();
        let (shim, state) = systemctl_shim(&sb, job);
        sb.set("BLUT_SYSTEMCTL", &shim);
        let holder = Holder::spawn(&sb, job, "cpu=3");
        holder.wait_ready();
        holder.kill();

        let ledger = sb.ledger();
        let q = query("next", 0, "cpu=3", QueueClass::Batch);
        assert_eq!(
            rules(&holds(&ledger, &q, &[])),
            ["capacity.cpu"],
            "the unit still runs, so its lease stays"
        );
        assert_eq!(sb.files("leases").len(), 1);
        std::fs::write(&state, "inactive").unwrap();
        let lease = admit(&ledger, &q);
        let leases = sb.files("leases");
        assert_eq!(
            leases.len(),
            1,
            "the unit's lease was collected: {leases:?}"
        );
        drop(lease);
    }

    /// Hold the legacy slot file at `path` the way `heavy` does (flock).
    fn hold_slot(path: &Path) -> nix::fcntl::Flock<std::fs::File> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .unwrap();
        nix::fcntl::Flock::lock(file, nix::fcntl::FlockArg::LockExclusiveNonblock)
            .map_err(|(_, e)| e)
            .unwrap()
    }

    fn slot_free(path: &Path) -> bool {
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        nix::fcntl::Flock::lock(file, nix::fcntl::FlockArg::LockExclusiveNonblock).is_ok()
    }

    const LEGACY: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n\
        [pools.4tb]\nslots = 2\nlegacy_flock_dir = \"${XDG_RUNTIME_DIR}/heavy\"\n\
        [pools.licence]\nslots = 3\n";

    #[test]
    fn two_held_legacy_slot_files_hold_the_pool() {
        let sb = Sandbox::new(Some(LEGACY));
        let heavy = sb.path().join("xdg-runtime").join("heavy");
        std::fs::create_dir_all(&heavy).unwrap();
        let slot1 = hold_slot(&heavy.join("4tb-slot1"));
        let _slot2 = hold_slot(&heavy.join("4tb-slot2"));
        let ledger = sb.ledger();
        let q = query("disk", 0, "cpu=1,pool=4tb", QueueClass::Batch);
        let held = holds(&ledger, &q, &[]);
        assert_eq!(rules(&held), ["pool.4tb"]);
        assert_eq!(held[0].kind, HoldKind::Pool);
        assert_eq!((held[0].current, held[0].limit), (Some(2.0), Some(2.0)));
        let usage = blut::broker::ledger::pool_usage().unwrap();
        let disk = usage.iter().find(|p| p.name == "4tb").unwrap();
        assert_eq!((disk.capacity, disk.used, disk.legacy_used), (2, 0, 2));

        drop(slot1);
        let lease = admit(&ledger, &q);
        assert_eq!(
            lease.grant.as_ref().unwrap().pools.get("4tb"),
            Some(&1),
            "{lease:?}"
        );
        assert!(
            !slot_free(&heavy.join("4tb-slot1")),
            "the lease holds the freed slot file, so heavy sees it taken"
        );
        let usage = blut::broker::ledger::pool_usage().unwrap();
        let disk = usage.iter().find(|p| p.name == "4tb").unwrap();
        assert_eq!((disk.used, disk.legacy_used), (1, 1));
        drop(lease);
        assert!(slot_free(&heavy.join("4tb-slot1")));
        assert!(
            heavy.join("4tb-slot1").exists(),
            "slot files are never deleted"
        );
    }

    #[test]
    fn queue_pools_json_and_gc_dry_run_match_their_goldens() {
        let sb = Sandbox::new(Some(LEGACY));
        let heavy = sb.path().join("xdg-runtime").join("heavy");
        std::fs::create_dir_all(&heavy).unwrap();
        let _slot = hold_slot(&heavy.join("4tb-slot2"));
        let ledger = sb.ledger();
        let lease = admit(
            &ledger,
            &query("lic", 0, "cpu=1,pool=licence:2", QueueClass::Batch),
        );
        let pools = cli_output(&sb, &["queue", "pools", "--json"]);
        let golden = include_str!("fixtures/broker/queue_pools.golden.json");
        assert_eq!(pools, golden);

        let dead = sb.ledger();
        let q = AdmissionQuery::new("job-dead", 3, "train")
            .with_needs("cpu=1".parse().unwrap())
            .with_class(QueueClass::Batch);
        dead.enqueue(&q);
        drop(dead);
        let gc = cli_output(&sb, &["queue", "gc", "--dry-run"]);
        let golden = include_str!("fixtures/broker/queue_gc_dry_run.golden.txt");
        assert_eq!(gc, golden);
        drop(lease);
    }

    #[cfg(target_os = "linux")]
    const GPU2: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 2 }\n";

    #[cfg(target_os = "linux")]
    #[test]
    fn gpu_leases_in_two_processes_get_their_own_devices_and_share_the_box_lock() {
        let sb = Sandbox::new(Some(GPU2));
        let box_lock = lock_dir(&sb).join("scheduler.lock");
        let body = || -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(&box_lock).expect("scheduler.lock exists"))
                .unwrap()
        };
        let first = Holder::spawn(&sb, "gpu-a", "gpu=1");
        assert_eq!(first.wait_ready(), [0]);
        let second = Holder::spawn(&sb, "gpu-b", "gpu=1");
        assert_eq!(second.wait_ready(), [1]);
        assert!(lock_dir(&sb).join("scheduler-gpu-0.lock").exists());
        assert!(lock_dir(&sb).join("scheduler-gpu-1.lock").exists());
        assert_eq!(body()["holder"], "blut-ledger");
        assert_eq!(body()["pid"], first.pid());
        let second_pid = second.pid();

        first.release();
        assert_eq!(
            body()["pid"],
            second_pid,
            "the first holder handed the box lock to the live lease"
        );
        assert!(!lock_dir(&sb).join("scheduler-gpu-0.lock").exists());
        // A third GPU lease of this process joins the shared lock.
        let ledger = sb.ledger();
        let lease = admit(&ledger, &query("gpu-c", 0, "gpu=1", QueueClass::Batch));
        assert_eq!(lease.grant.as_ref().unwrap().gpu_devices, [0]);
        assert_eq!(body()["pid"], second_pid);
        second.release();
        assert_eq!(body()["pid"], std::process::id(), "handed to this process");
        drop(lease);
        assert!(!box_lock.exists(), "the last ledger GPU lease removes it");
        assert!(!lock_dir(&sb).join("scheduler-gpu-0.lock").exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_pre_ledger_box_lock_holds_gpu_work() {
        let sb = Sandbox::new(Some(GPU2));
        let old = blut::scheduler_lock::acquire_exclusive(
            "blut-recipe:old-job",
            blut::scheduler_lock::LockKind::Training,
        )
        .unwrap();
        let ledger = sb.ledger();
        let q = query("gpu", 0, "gpu=1", QueueClass::Batch);
        let held = holds(&ledger, &q, &[]);
        assert_eq!(rules(&held), ["capacity.gpu"]);
        assert_eq!(
            held[0].reason.as_deref(),
            Some("held by a pre-ledger blut (scheduler.lock)")
        );
        // CPU-only work is not held by it.
        drop(admit(&ledger, &query("cpu", 0, "cpu=1", QueueClass::Batch)));
        drop(old);
        let lease = admit(&ledger, &q);
        assert!(lock_dir(&sb).join("scheduler.lock").exists());
        drop(lease);
        assert!(!lock_dir(&sb).join("scheduler.lock").exists());
    }
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
