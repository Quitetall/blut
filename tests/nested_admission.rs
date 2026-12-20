// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Nested launches (package S4-nest, docs/HOST_SCHEDULING.md section
//! S4-nest): a blut launch started by a node's command runs under that
//! node's lease.
//!
//! - A real nested launch: `blut run` in this process starts a node whose
//!   command re-executes this test binary (its ignored `blut_child` test),
//!   which runs `blut run` itself with the variables the node was given. It is
//!   admitted although the parent's lease holds the whole `[queue].capacity`,
//!   and nothing is counted twice.
//! - A stale marker (a dead lease, a lease of another boot) gives a
//!   top-level launch and a warning on stderr.
//! - Through the ledger's public API: the presence envelope leaves a nested
//!   lease out, and legacy slot files held outside the ledger still count for
//!   a nested launch.
//! - With a `systemctl` shim (`$BLUT_SYSTEMCTL`): `blut pause` of the parent
//!   freezes its children's units,
//!   and `blut cancel` stops them and records `origin = cascade` in each
//!   child's job directory.
//!
//! Every case points every state directory, the broker config and the boot id
//! into a temp dir, runs with containment off and a `systemctl` that is a
//! shim or absent, and clears any `BLUT_PARENT_*` this process inherited.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut::framework::cookbook::Catalog;
use blut::jobs::JobState;
use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use blut_types::queue::{QueueEntry, QueueEntryState};
use blut_types::sched::{CancelOrigin, LeaseParentRef, TicketMeta};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// The variable naming the JSON file of `blut_child`'s arguments.
const CHILD_ARGS: &str = "NESTED_ADMISSION_CHILD_ARGS";

const BOOT: &str = "nested-admission-boot";

/// The parent's needs, and a capacity of exactly that.
const PARENT_NEEDS: &str = "cpu=2,ram=1G";
const FULL: &str = "[queue]\ncapacity = { cpu = 2, ram = \"1G\", gpu = 0 }\n\
    legacy_gpu_lock = false\n\n[pools.heavy-oneoff]\nslots = 2\n";

/// The environment the sandbox sets (and `env.sh` exports to a nested
/// launch), relative to its root.
const DIRS: &[(&str, &str)] = &[
    ("HOME", "home"),
    ("BLUT_ADMISSION_DIR", "admission"),
    ("BLUT_BROKER_CONFIG", "broker.toml"),
    ("BLUT_ADMISSION_READINGS", "readings.json"),
    ("BLUT_SYSTEMCTL", "no-systemctl"),
    ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
    ("BLUT_REGISTRY_DB", "registry.db"),
    ("BLUT_EXP_STATE_DIR", "exp-state"),
    ("BLUT_EXP_DIR", "exp"),
    ("LAMU_TRAIN_JOBS_DIR", "jobs"),
    ("LAMU_TRAIN_DATA_DIR", "data"),
    ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
    ("XDG_DATA_HOME", "xdg-data"),
    ("XDG_CACHE_HOME", "xdg-cache"),
    ("XDG_CONFIG_HOME", "xdg-config"),
    ("XDG_STATE_HOME", "xdg-state"),
    ("XDG_RUNTIME_DIR", "xdg-runtime"),
];

/// Holds the test lock and points every state directory, the broker config
/// and the boot id into a temp dir, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new(broker: &str) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work", "admission", "xdg-runtime"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), broker).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for (key, sub) in DIRS {
            sandbox.set(key, Some(root.join(sub).into()));
        }
        sandbox.set("BLUT_BOOT_ID", Some(BOOT.into()));
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        for key in [
            "BLUT_REMOTE_CACHE",
            "BLUT_PARENT_LEASE",
            "BLUT_PARENT_JOB",
            "BLUT_PARENT_NODE",
            "BLUT_SHIM_DIR",
        ] {
            sandbox.set(key, None);
        }
        sandbox
    }

    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        if !self.saved.iter().any(|(k, _)| *k == key) {
            self.saved.push((key, std::env::var_os(key)));
        }
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn work(&self, name: &str) -> PathBuf {
        self.path().join("work").join(name)
    }

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    /// The file of the lease of `job`'s node `node`.
    fn lease_file(&self, job: &str, node: u32) -> PathBuf {
        let lease = live_entries()
            .into_iter()
            .find(|e| e.state == QueueEntryState::Leased && e.job_id == job && e.node_idx == node)
            .unwrap_or_else(|| panic!("no lease of {job}/{node}"));
        self.path()
            .join("admission/leases")
            .join(format!("{}.json", lease.lease_id.unwrap()))
    }

    /// `export` lines for the sandbox's environment, for a command whose
    /// environment blut cleared.
    fn env_sh(&self) -> PathBuf {
        let mut text = String::new();
        let keys = DIRS.iter().map(|(key, _)| *key).chain([
            "BLUT_BOOT_ID",
            "BLUT_NO_CONTAIN",
            "CUDA_VISIBLE_DEVICES",
        ]);
        for key in keys {
            let value = std::env::var(key).unwrap();
            assert!(!value.contains('\''), "{key}={value}");
            text.push_str(&format!("export {key}='{value}'\n"));
        }
        let path = self.path().join("env.sh");
        std::fs::write(&path, text).unwrap();
        path
    }

    /// Write `blut <args>` for a `blut_child` process to run.
    fn child_args(&self, name: &str, args: &[&str]) -> PathBuf {
        let argv: Vec<&str> = std::iter::once("blut")
            .chain(args.iter().copied())
            .collect();
        let path = self.work(&format!("{name}.args.json"));
        std::fs::write(&path, serde_json::to_vec(&argv).unwrap()).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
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

/// Run `blut <args>` in this process, on a runtime of its own.
fn blut(args: &[&str]) -> anyhow::Result<()> {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Catalog::new(), argv))
}

/// The child: run `blut` with the arguments in the file `CHILD_ARGS` names,
/// exiting 1 on an error.
#[test]
#[ignore = "child-process entry: a blut launch started by a node's command"]
fn blut_child() {
    let Ok(path) = std::env::var(CHILD_ARGS) else {
        return;
    };
    let argv: Vec<String> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Catalog::new(), argv));
    if let Err(e) = result {
        eprintln!("child error: {e:#}");
        std::process::exit(1);
    }
}

/// The command line that runs `blut_child` (arguments only).
const CHILD_HARNESS: &[&str] = &[
    "blut_child",
    "--exact",
    "--ignored",
    "--nocapture",
    "--test-threads=1",
];

/// A command that marks `started`, then waits (at most a minute) for
/// `release`.
fn hold_until(started: &Path, release: &Path) -> String {
    format!(
        "touch '{}'; i=0; while [ ! -e '{}' ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i+1)); done",
        started.display(),
        release.display()
    )
}

fn wait_for(what: &str, within: Duration, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + within;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Every live ledger entry (`blut queue ls`).
fn live_entries() -> Vec<QueueEntry> {
    blut::broker::ledger::queue_entries().unwrap()
}

fn leases() -> Vec<QueueEntry> {
    live_entries()
        .into_iter()
        .filter(|e| e.state == QueueEntryState::Leased)
        .collect()
}

fn query(job: &str, needs: &str, class: QueueClass) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(class)
}

fn poll(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Result<HostLease, Vec<HoldReason>> {
    ledger.enqueue(q);
    match ledger.try_admit(q, &[]) {
        HostVerdict::Admit(lease) => Ok(lease),
        HostVerdict::Hold(holds) => Err(holds),
        other => panic!("{}: {other:?}", q.job_id),
    }
}

fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    poll(ledger, q).unwrap_or_else(|holds| panic!("{} held: {holds:?}", q.job_id))
}

fn rules(holds: &[HoldReason]) -> Vec<&str> {
    holds.iter().map(|h| h.rule.as_str()).collect()
}

/// The parent reference of node 0 of `job`, from its live lease.
fn parent_ref(job: &str) -> LeaseParentRef {
    let lease = leases()
        .into_iter()
        .find(|e| e.job_id == job && e.node_idx == 0)
        .unwrap_or_else(|| panic!("no lease of {job}"));
    LeaseParentRef::new(lease.lease_id.unwrap(), job, 0)
}

fn launch_json(job: &str) -> serde_json::Value {
    let dir = blut::jobs::job_dir_path(job).unwrap();
    serde_json::from_slice(&std::fs::read(dir.join("launch.json")).unwrap()).unwrap()
}

// ── A real nested launch ───────────────────────────────────────────────────

/// `[queue].capacity` is exactly the parent's needs. The parent's command
/// runs `blut run --pool heavy-oneoff`, which is admitted beside it, in the
/// parent's class, holding only its pool slot.
#[test]
fn a_nested_launch_is_admitted_inside_a_parent_holding_the_whole_capacity() {
    let sb = Sandbox::new(FULL);
    let started = sb.work("child-started");
    let release = sb.work("release");
    let child_log = sb.work("child.log");
    let args = sb.child_args(
        "child",
        &[
            "run",
            "--pool",
            "heavy-oneoff",
            "--wait",
            "60s",
            "--",
            "/bin/sh",
            "-c",
            &hold_until(&started, &release),
        ],
    );
    let exe = std::env::current_exe().unwrap();
    let command = format!(
        ". '{env}'; export {CHILD_ARGS}='{args}'; exec '{exe}' {harness} >'{log}' 2>&1",
        env = sb.env_sh().display(),
        args = args.display(),
        exe = exe.display(),
        harness = CHILD_HARNESS.join(" "),
        log = child_log.display(),
    );
    let parent = std::thread::spawn(move || {
        blut(&[
            "run",
            "--class",
            "ci",
            "--needs",
            PARENT_NEEDS,
            "--wait",
            "60s",
            "--",
            "/bin/sh",
            "-c",
            &command,
        ])
    });
    let log = || std::fs::read_to_string(&child_log).unwrap_or_default();
    wait_for(
        "the nested launch to start",
        Duration::from_secs(180),
        || {
            assert!(
                !parent.is_finished(),
                "the parent ended first; the child said:\n{}",
                log()
            );
            started.exists()
        },
    );

    // Two leases: the parent's whole capacity, and the child's pool slot.
    let live = leases();
    assert_eq!(live.len(), 2, "{live:#?}");
    let (child, top): (Vec<&QueueEntry>, Vec<&QueueEntry>) =
        live.iter().partition(|e| e.parent.is_some());
    let (child, top) = (child[0], top[0]);
    let parent_needs: blut_types::admission::ResourceNeeds = PARENT_NEEDS.parse().unwrap();
    assert_eq!(top.class, QueueClass::Ci);
    assert_eq!(
        (top.needs.cpu_millis, top.needs.ram_bytes),
        (parent_needs.cpu_millis, parent_needs.ram_bytes)
    );
    assert_eq!(
        child.parent,
        Some(LeaseParentRef::new(
            top.lease_id.clone().unwrap(),
            top.job_id.clone(),
            0
        )),
        "the child names the parent's lease"
    );
    assert_eq!(child.class, QueueClass::Ci, "the parent's class");
    assert_eq!(
        (
            child.needs.cpu_millis,
            child.needs.ram_bytes,
            child.needs.gpu.count
        ),
        (0, 0, 0),
        "a nested launch asks only for pools: {child:?}"
    );
    assert_eq!(child.needs.pools.get("heavy-oneoff"), Some(&1));
    let launched = launch_json(&child.job_id);
    assert_eq!(launched["class"], "ci", "{launched}");

    // Nothing is counted twice: the leases and the queue view add up to the
    // parent's needs, and the child holds one pool slot.
    let (cpu, ram) = live.iter().fold((0, 0), |(c, r), e| {
        (c + e.needs.cpu_millis, r + e.needs.ram_bytes)
    });
    assert_eq!(
        (cpu, ram),
        (parent_needs.cpu_millis, parent_needs.ram_bytes)
    );
    let snap = blut::queue::snapshot().unwrap();
    let running: Vec<_> = snap
        .jobs
        .iter()
        .flat_map(|j| &j.nodes)
        .filter(|n| n.state == blut_types::queue::NodeQueueState::Running)
        .collect();
    assert_eq!(running.len(), 2, "{snap:#?}");
    let needs = running.iter().filter_map(|n| n.needs.as_ref());
    let (cpu, ram) = needs.fold((0, 0), |(c, r), n| (c + n.cpu_millis, r + n.ram_bytes));
    assert_eq!(
        (cpu, ram),
        (parent_needs.cpu_millis, parent_needs.ram_bytes)
    );
    let granted = running.iter().filter_map(|n| n.granted.as_ref());
    let (cpu, ram) = granted.fold((0, 0), |(c, r), g| (c + g.cpu_millis, r + g.ram_bytes));
    assert_eq!(
        (cpu, ram),
        (parent_needs.cpu_millis, parent_needs.ram_bytes)
    );
    let pool = snap
        .pools
        .iter()
        .find(|p| p.name == "heavy-oneoff")
        .unwrap();
    assert_eq!((pool.used, pool.capacity), (1, 2));

    std::fs::write(&release, "").unwrap();
    parent
        .join()
        .unwrap()
        .unwrap_or_else(|e| panic!("the parent failed: {e:#}\nthe child said:\n{}", log()));
    assert!(
        !log().contains("BLUT_PARENT_LEASE"),
        "no warning about the marker:\n{}",
        log()
    );
    assert!(leases().is_empty());
}

// ── Stale markers ──────────────────────────────────────────────────────────

/// Run `blut run --class batch --needs cpu=1,pool=heavy-oneoff` in a child
/// process with `marker` as its `BLUT_PARENT_*`; return the ledger's leases
/// while it runs and what it printed.
fn launch_under(sb: &Sandbox, marker: [(&str, String); 3]) -> (Vec<QueueEntry>, String) {
    let started = sb.work("started");
    let release = sb.work("release");
    let log_path = sb.work("stale.log");
    let args = sb.child_args(
        "stale",
        &[
            "run",
            "--class",
            "batch",
            "--needs",
            "cpu=1",
            "--pool",
            "heavy-oneoff",
            "--wait",
            "60s",
            "--",
            "/bin/sh",
            "-c",
            &hold_until(&started, &release),
        ],
    );
    let log = std::fs::File::create(&log_path).unwrap();
    let mut child = Killed(
        Command::new(std::env::current_exe().unwrap())
            .args(CHILD_HARNESS)
            .env(CHILD_ARGS, &args)
            .envs(marker)
            .stdin(Stdio::null())
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap(),
    );
    let read_log = || std::fs::read_to_string(&log_path).unwrap_or_default();
    wait_for("the launch to start", Duration::from_secs(180), || {
        assert!(
            child.0.try_wait().unwrap().is_none(),
            "the child ended first:\n{}",
            read_log()
        );
        started.exists()
    });
    let leases = leases();
    std::fs::write(&release, "").unwrap();
    let status = child.0.wait().unwrap();
    assert!(status.success(), "{status}:\n{}", read_log());
    (leases, read_log())
}

/// A child process, killed if the test ends without reaping it.
struct Killed(Child);

impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn marker(lease: &Path, job: &str) -> [(&'static str, String); 3] {
    [
        ("BLUT_PARENT_LEASE", lease.to_str().unwrap().to_string()),
        ("BLUT_PARENT_JOB", job.to_string()),
        ("BLUT_PARENT_NODE", "0".to_string()),
    ]
}

/// The launch kept its own class and needs, named no parent, and said why.
fn assert_top_level(leases: &[QueueEntry], log: &str, lease: &Path, why: &str) {
    let mine: Vec<&QueueEntry> = leases.iter().filter(|e| e.job_id != "p").collect();
    assert_eq!(mine.len(), 1, "{leases:#?}");
    assert_eq!(mine[0].parent, None, "top-level");
    assert_eq!(mine[0].class, QueueClass::Batch, "its own class");
    assert_eq!(mine[0].needs.cpu_millis, 1000, "its own needs");
    let warning = format!("warning: BLUT_PARENT_LEASE={}: {why}", lease.display());
    assert!(log.contains(&warning), "want {warning:?} in:\n{log}");
    assert!(
        log.contains("this launch is admitted as a top-level launch"),
        "{log}"
    );
    assert_eq!(
        log.matches("warning: BLUT_PARENT_LEASE").count(),
        1,
        "{log}"
    );
}

#[test]
fn a_marker_of_a_dead_lease_gives_a_top_level_launch_and_a_warning() {
    let sb = Sandbox::new(FULL);
    let ledger = sb.ledger();
    let lease = admit(&ledger, &query("p", PARENT_NEEDS, QueueClass::Ci));
    let file = sb.lease_file("p", 0);
    let text = std::fs::read_to_string(&file).unwrap();
    // Its holder died: the file is left, its lock is free.
    drop(lease);
    std::fs::write(&file, text).unwrap();
    let (leases, log) = launch_under(&sb, marker(&file, "p"));
    assert_top_level(&leases, &log, &file, "the lease is dead");
}

#[test]
fn a_marker_of_another_boot_gives_a_top_level_launch_and_a_warning() {
    let sb = Sandbox::new(FULL);
    let ledger = sb.ledger();
    let _lease = admit(&ledger, &query("p", PARENT_NEEDS, QueueClass::Ci));
    let file = sb.lease_file("p", 0);
    // Still locked, but recorded in another boot.
    let mut entry: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    entry["boot_id"] = "boot-before".into();
    std::fs::write(&file, serde_json::to_vec(&entry).unwrap()).unwrap();
    let (leases, log) = launch_under(&sb, marker(&file, "p"));
    assert_top_level(
        &leases,
        &log,
        &file,
        "the lease is from an earlier boot (boot-before)",
    );
}

// ── Through the ledger ─────────────────────────────────────────────────────

/// The present profile caps ci and batch at 3 GPUs (the envelope's only
/// admission cap since PT-CAP). The parent holds 2; its nested lease declares
/// 2 more, which its parent's lease already holds, so a top-level batch node
/// of 1 GPU still fits and one of 2 does not.
#[test]
fn the_presence_envelope_leaves_a_nested_lease_out() {
    let sb = Sandbox::new(
        "[queue]\ncapacity = { cpu = 8, ram = \"16G\", gpu = 8 }\nlegacy_gpu_lock = false\n\n\
         [pools.heavy-oneoff]\nslots = 2\n\n\
         [presence]\ntick_secs = 10\n\n\
         [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ngpu = 3\n",
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    std::fs::write(
        sb.path().join("admission/presence.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema": "blut.presence/v1",
            "state": "present",
            "since_unix_ms": now,
            "tick_unix_ms": now,
            "source": "live",
        }))
        .unwrap(),
    )
    .unwrap();
    // Preemptible (PT-GPU): the profiles cap GPUs while present only.
    let query = |job: &str, needs: &str, class: QueueClass| {
        query(job, needs, class).with_meta(TicketMeta::new().with_preemptible(true))
    };
    let ledger = sb.ledger();
    let _parent = admit(&ledger, &query("p", "gpu=2", QueueClass::Ci));
    let _child = admit(
        &ledger,
        &query("c", "gpu=2,pool=heavy-oneoff", QueueClass::Ci).with_parent(Some(parent_ref("p"))),
    );
    {
        let other = sb.ledger();
        // Held: the verdict carries only the ledger's own holds; the
        // presence hold is on the ticket.
        poll(&other, &query("big", "gpu=2", QueueClass::Batch)).unwrap_err();
        let ticket = live_entries()
            .into_iter()
            .find(|e| e.job_id == "big")
            .unwrap();
        let presence: Vec<&HoldReason> = ticket
            .holds
            .iter()
            .filter(|h| h.kind == HoldKind::Presence)
            .collect();
        assert_eq!(presence.len(), 1, "{ticket:?}");
        assert_eq!(presence[0].rule, "presence.gpu");
        assert_eq!(
            (presence[0].current, presence[0].limit),
            (Some(2.0), Some(3.0)),
            "the parent's 2 GPUs, not the child's: {:?}",
            presence[0]
        );
    }
    drop(admit(&ledger, &query("small", "gpu=1", QueueClass::Batch)));
}

/// `heavy-oneoff` mirrors the legacy `oneoff-slot<i>` files. Slot files
/// flocked outside the ledger hold a nested launch as they hold any other,
/// and the slot a nested lease flocks is not counted again as an outside one.
#[test]
fn legacy_slot_files_held_outside_the_ledger_still_count_for_a_nested_launch() {
    let sb = Sandbox::new(
        "[queue]\ncapacity = { cpu = 2, ram = \"1G\", gpu = 0 }\nlegacy_gpu_lock = false\n\n\
         [pools.heavy-oneoff]\nslots = 2\nlegacy_flock_dir = \"${XDG_RUNTIME_DIR}/heavy\"\n\
         legacy_prefix = \"oneoff-slot\"\n",
    );
    let heavy = sb.path().join("xdg-runtime/heavy");
    std::fs::create_dir_all(&heavy).unwrap();
    let hold_slot = |i: u32| {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(heavy.join(format!("oneoff-slot{i}")))
            .unwrap();
        nix::fcntl::Flock::lock(file, nix::fcntl::FlockArg::LockExclusiveNonblock)
            .map_err(|(_, e)| e)
            .unwrap()
    };
    let slot1 = hold_slot(1);
    let slot2 = hold_slot(2);
    let ledger = sb.ledger();
    let _parent = admit(&ledger, &query("p", PARENT_NEEDS, QueueClass::Ci));
    let nested = |job: &str| {
        query(job, "pool=heavy-oneoff", QueueClass::Ci).with_parent(Some(parent_ref("p")))
    };
    let usage = || {
        let pools = blut::broker::ledger::pool_usage().unwrap();
        let pool = pools.iter().find(|p| p.name == "heavy-oneoff").unwrap();
        (pool.used, pool.legacy_used)
    };

    let c1 = nested("c1");
    let holds = poll(&ledger, &c1).unwrap_err();
    assert_eq!(rules(&holds), ["pool.heavy-oneoff"], "{holds:?}");
    assert_eq!(holds[0].kind, HoldKind::Pool);
    assert_eq!((holds[0].current, holds[0].limit), (Some(2.0), Some(2.0)));
    assert_eq!(usage(), (0, 2));

    drop(slot1);
    let lease = admit(&ledger, &c1);
    assert_eq!(
        lease.grant.as_ref().unwrap().pools.get("heavy-oneoff"),
        Some(&1)
    );
    assert_eq!(
        usage(),
        (1, 1),
        "the nested lease's slot file is not an outside holder"
    );

    let c2 = nested("c2");
    assert_eq!(
        rules(&poll(&ledger, &c2).unwrap_err()),
        ["pool.heavy-oneoff"]
    );
    drop(slot2);
    let _c2 = admit(&ledger, &c2);
    assert_eq!(usage(), (2, 0));
    drop(lease);
}

// ── Cascades ───────────────────────────────────────────────────────────────

/// A `systemctl` stand-in, installed through `$BLUT_SYSTEMCTL`. State lives
/// in `$BLUT_SHIM_DIR`: `argv.log` (one line per call), `desc/<unit>` (the
/// job a unit's Description names), `frozen/<unit>` and `stopped/<unit>`.
const SHIM: &str = r#"#!/bin/sh
set -u
dir="${BLUT_SHIM_DIR:?BLUT_SHIM_DIR is not set}"
mkdir -p "$dir/frozen" "$dir/stopped"
printf '%s\n' "$*" >> "$dir/argv.log"
verb=""
property=""
units=""
for arg in "$@"; do
  case "$arg" in
    --user|--quiet|--no-pager|--) ;;
    --version) echo "systemd 999 (nested shim)"; exit 0 ;;
    --property=*) property="${arg#--property=}" ;;
    -p) property="next" ;;
    *)
      if [ "$property" = "next" ]; then property="$arg"
      elif [ -z "$verb" ]; then verb="$arg"
      else units="$units $arg"
      fi
      ;;
  esac
done
case "$verb" in
  show)
    for unit in $units; do
      if [ "$property" = "FreezerState" ]; then
        if [ -e "$dir/frozen/$unit" ]; then echo "FreezerState=frozen"; else echo "FreezerState=running"; fi
      else
        state=active
        [ -e "$dir/stopped/$unit" ] && state=inactive
        job="$(cat "$dir/desc/$unit" 2>/dev/null || true)"
        printf 'Id=%s\nActiveState=%s\nDescription=blut job %s\n\n' "$unit" "$state" "$job"
      fi
    done
    ;;
  freeze) for unit in $units; do : > "$dir/frozen/$unit"; done ;;
  thaw) for unit in $units; do rm -f "$dir/frozen/$unit"; done ;;
  stop) for unit in $units; do rm -f "$dir/frozen/$unit"; : > "$dir/stopped/$unit"; done ;;
esac
exit 0
"#;

/// A running job whose node 0 runs in `unit`, which the shim describes as
/// the job's.
fn running_job(shim: &Path, unit: &str) -> String {
    let job = blut::jobs::new_job_id();
    blut::jobs::write_state(&job, JobState::Running).unwrap();
    let dir = blut::jobs::job_dir_path(&job).unwrap();
    blut::jobs::record_systemd_unit(&dir, unit).unwrap();
    blut::jobs::record_systemd_unit_for_node(&dir, 0, unit).unwrap();
    std::fs::create_dir_all(shim.join("desc")).unwrap();
    std::fs::write(shim.join("desc").join(format!("{unit}.service")), &job).unwrap();
    job
}

fn job_state(job: &str) -> JobState {
    blut::jobs::list_jobs()
        .unwrap()
        .into_iter()
        .find(|j| j.id == job)
        .unwrap_or_else(|| panic!("no job {job}"))
        .state
}

/// A parent with two nested jobs: one whose driver holds its lease, and one
/// whose driver was killed (its lease file's lock is free) while its unit
/// still runs. An unrelated job runs beside them.
#[test]
fn pausing_and_cancelling_the_parent_reaches_its_nested_jobs() {
    use std::os::unix::fs::PermissionsExt as _;
    let mut sb = Sandbox::new(FULL);
    let shim_dir = sb.path().join("shim");
    std::fs::create_dir_all(&shim_dir).unwrap();
    let shim = sb.path().join("systemctl");
    std::fs::write(&shim, SHIM).unwrap();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    sb.set("BLUT_SYSTEMCTL", Some(shim.into()));
    sb.set("BLUT_SHIM_DIR", Some(shim_dir.clone().into()));

    let units = [
        "blut-nest-p-1-1",
        "blut-nest-c-1-1",
        "blut-nest-k-1-1",
        "blut-nest-x-1-1",
    ];
    let [parent, child, killed, other] = units.map(|unit| running_job(&shim_dir, unit));
    let ledger = sb.ledger();
    let _parent = admit(&ledger, &query(&parent, PARENT_NEEDS, QueueClass::Ci));
    let under_parent = |job: &str| {
        query(job, "pool=heavy-oneoff", QueueClass::Ci).with_parent(Some(parent_ref(&parent)))
    };
    let _child = admit(&ledger, &under_parent(&child));
    let killed_lease = admit(&ledger, &under_parent(&killed));
    let file = sb.lease_file(&killed, 0);
    let text = std::fs::read_to_string(&file).unwrap();
    drop(killed_lease);
    std::fs::write(&file, text).unwrap();
    let other_ledger = sb.ledger();
    let _other = poll(&other_ledger, &query(&other, "cpu=1", QueueClass::Batch));

    let flagged = |state: &str| -> Vec<bool> {
        units
            .iter()
            .map(|u| shim_dir.join(state).join(format!("{u}.service")).exists())
            .collect()
    };

    blut(&["pause", &parent]).expect("pause");
    assert_eq!(flagged("frozen"), [true, true, true, false]);
    for job in [&parent, &child, &killed] {
        assert_eq!(job_state(job), JobState::Paused, "{job}");
    }
    assert_eq!(job_state(&other), JobState::Running);

    blut(&["cancel", &parent]).expect("cancel");
    assert_eq!(flagged("stopped"), [true, true, true, false]);
    assert_eq!(flagged("frozen"), [false, false, false, false]);
    assert!(matches!(
        blut::cancel_origin::read(&parent),
        Some(CancelOrigin::User { .. })
    ));
    for job in [&child, &killed] {
        assert_eq!(
            blut::cancel_origin::read(job),
            Some(CancelOrigin::cascade(parent.as_str())),
            "{job}"
        );
        assert_eq!(job_state(job), JobState::Cancelled, "{job}");
    }
    assert_eq!(job_state(&parent), JobState::Cancelled);
    assert_eq!(job_state(&other), JobState::Running);
    assert!(blut::cancel_origin::read(&other).is_none());
}
