// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `blut pause` / `blut unpause` cascade to nested launches (package
//! SCH-FND-3, docs/HOST_SCHEDULING.md section S4-nest).
//!
//! A parent job holds a ledger lease; two jobs hold nested leases under it
//! (their `parent` names the parent's lease); an unrelated job runs beside
//! them. Each job's node 0 runs in a systemd unit that a `systemctl` shim
//! (`$BLUT_SYSTEMCTL`, the one `tests/nested_admission.rs` uses) freezes,
//! thaws and describes. Every command goes through `blut::cli::run_from`.
//!
//! - `blut pause PARENT` pauses each nested child with origin `cascade`, and
//!   `blut unpause PARENT` resumes it; a child its own user paused first
//!   keeps its own record and stays paused and frozen.
//! - `blut pause PARENT --node 0` and `blut unpause PARENT --node 0` do not
//!   cascade.
//!
//! Every case points every state directory, the broker config and the boot
//! id into a temp dir, with containment off, and clears any `BLUT_PARENT_*`
//! this process inherited.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::path::Path;
use std::sync::{Arc, Mutex};

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut::framework::cookbook::Registry;
use blut::jobs::JobState;
use blut::pause::{PauseOrigin, PauseRecord};
use blut_types::admission::QueueClass;
use blut_types::queue::QueueEntryState;
use blut_types::sched::LeaseParentRef;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const BOOT: &str = "sched-fnd3-boot";

const PARENT_NEEDS: &str = "cpu=2,ram=1G";
const BROKER: &str = "[queue]\ncapacity = { cpu = 4, ram = \"4G\", gpu = 0 }\n\
    legacy_gpu_lock = false\n\n[pools.heavy-oneoff]\nslots = 4\n";

/// The state directories, relative to the sandbox root.
const DIRS: &[(&str, &str)] = &[
    ("HOME", "home"),
    ("BLUT_ADMISSION_DIR", "admission"),
    ("BLUT_BROKER_CONFIG", "broker.toml"),
    ("BLUT_ADMISSION_READINGS", "readings.json"),
    ("BLUT_SYSTEMCTL", "systemctl"),
    ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
    ("BLUT_SHIM_DIR", "shim"),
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

/// A `systemctl` stand-in. State lives in `$BLUT_SHIM_DIR`: `argv.log`,
/// `desc/<unit>` (the job a unit's Description names), `frozen/<unit>` and
/// `stopped/<unit>`. The same shim as `tests/nested_admission.rs`.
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
    --version) echo "systemd 999 (sched-fnd3 shim)"; exit 0 ;;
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

/// Holds the test lock and points every state directory into a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt as _;
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "admission", "xdg-runtime", "shim/desc"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let shim = root.join("systemctl");
        std::fs::write(&shim, SHIM).unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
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

    fn shim(&self) -> std::path::PathBuf {
        self.dir.path().join("shim")
    }

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    /// Whether the shim has `unit` frozen.
    fn frozen(&self, unit: &str) -> bool {
        self.shim()
            .join("frozen")
            .join(format!("{unit}.service"))
            .exists()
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
        .block_on(blut::cli::run_from(Registry::new(), argv))
}

/// A running job whose node 0 runs in `unit`, which the shim describes as
/// the job's.
fn running_job(shim: &Path, unit: &str) -> String {
    let job = blut::jobs::new_job_id();
    blut::jobs::write_state(&job, JobState::Running).unwrap();
    let dir = blut::jobs::job_dir_path(&job).unwrap();
    blut::jobs::record_systemd_unit(&dir, unit).unwrap();
    blut::jobs::record_systemd_unit_for_node(&dir, 0, unit).unwrap();
    std::fs::write(shim.join("desc").join(format!("{unit}.service")), &job).unwrap();
    job
}

fn query(job: &str, needs: &str) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(QueueClass::Ci)
}

fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    ledger.enqueue(q);
    match ledger.try_admit(q, &[]) {
        HostVerdict::Admit(lease) => lease,
        other => panic!("{}: {other:?}", q.job_id),
    }
}

/// The parent reference of node 0 of `job`, from its live lease.
fn parent_ref(job: &str) -> LeaseParentRef {
    let lease = blut::broker::ledger::queue_entries()
        .unwrap()
        .into_iter()
        .find(|e| e.state == QueueEntryState::Leased && e.job_id == job && e.node_idx == 0)
        .unwrap_or_else(|| panic!("no lease of {job}"));
    LeaseParentRef::new(lease.lease_id.unwrap(), job, 0)
}

/// The origin of node 0's pause record of `job`, or `None` when it is not
/// paused.
fn origin(job: &str) -> Option<PauseOrigin> {
    blut::pause::read_pause(job, 0).unwrap().map(|r| r.origin)
}

/// The jobs of one case: a parent, two nested children, an unrelated job,
/// and the leases that keep the nesting live.
struct Family {
    parent: String,
    child: String,
    own: String,
    other: String,
    _leases: Vec<HostLease>,
}

fn family(sb: &Sandbox) -> Family {
    let shim = sb.shim();
    let [parent, child, own, other] = [
        "blut-f3-p-1-1",
        "blut-f3-c-1-1",
        "blut-f3-o-1-1",
        "blut-f3-x-1-1",
    ]
    .map(|unit| running_job(&shim, unit));
    let ledger = sb.ledger();
    let mut leases = vec![admit(&ledger, &query(&parent, PARENT_NEEDS))];
    for job in [&child, &own] {
        let q = query(job, "pool=heavy-oneoff").with_parent(Some(parent_ref(&parent)));
        leases.push(admit(&ledger, &q));
    }
    leases.push(admit(&ledger, &query(&other, "cpu=1")));
    Family {
        parent,
        child,
        own,
        other,
        _leases: leases,
    }
}

#[test]
fn a_cascade_pause_is_resumed_with_its_parent_and_a_users_own_pause_stays() {
    let sb = Sandbox::new();
    let f = family(&sb);

    // The second child's own user pauses it first.
    blut(&["pause", &f.own, "--reason", "mine"]).expect("pause own");
    assert_eq!(origin(&f.own), Some(PauseOrigin::Manual));
    assert!(sb.frozen("blut-f3-o-1-1"));

    blut(&["pause", &f.parent, "--reason", "lunch"]).expect("pause parent");
    assert_eq!(origin(&f.parent), Some(PauseOrigin::Manual));
    let record: PauseRecord = blut::pause::read_pause(&f.child, 0).unwrap().unwrap();
    assert_eq!(record.origin, PauseOrigin::cascade(f.parent.as_str()));
    assert_eq!(record.reason.as_deref(), Some("lunch"));
    assert_eq!(record.units, ["blut-f3-c-1-1.service"]);
    let json = serde_json::to_string(&record).unwrap();
    assert!(
        json.contains(&format!(
            r#""origin":{{"kind":"cascade","parent_job":"{}"}}"#,
            f.parent
        )),
        "{json}"
    );
    assert_eq!(
        origin(&f.own),
        Some(PauseOrigin::Manual),
        "a node paused already keeps its own record"
    );
    assert!(sb.frozen("blut-f3-p-1-1"));
    assert!(sb.frozen("blut-f3-c-1-1"));
    assert!(sb.frozen("blut-f3-o-1-1"));
    assert!(!sb.frozen("blut-f3-x-1-1"));
    assert_eq!(origin(&f.other), None);

    blut(&["unpause", &f.parent]).expect("unpause parent");
    assert_eq!(origin(&f.parent), None);
    assert_eq!(origin(&f.child), None);
    assert!(!sb.frozen("blut-f3-p-1-1"));
    assert!(!sb.frozen("blut-f3-c-1-1"));
    assert_eq!(
        origin(&f.own),
        Some(PauseOrigin::Manual),
        "a child paused by its own user stays paused"
    );
    assert!(sb.frozen("blut-f3-o-1-1"));
    assert!(!sb.frozen("blut-f3-x-1-1"));

    blut(&["unpause", &f.own]).expect("unpause own");
    assert_eq!(origin(&f.own), None);
    assert!(!sb.frozen("blut-f3-o-1-1"));
}

#[test]
fn node_pauses_do_not_cascade() {
    let sb = Sandbox::new();
    let f = family(&sb);

    blut(&["pause", &f.parent, "--node", "0"]).expect("pause node");
    assert_eq!(origin(&f.parent), Some(PauseOrigin::Manual));
    assert!(sb.frozen("blut-f3-p-1-1"));
    for (job, unit) in [(&f.child, "blut-f3-c-1-1"), (&f.own, "blut-f3-o-1-1")] {
        assert_eq!(origin(job), None, "{job}");
        assert!(!sb.frozen(unit), "{unit}");
    }
    blut(&["unpause", &f.parent, "--node", "0"]).expect("unpause node");
    assert_eq!(origin(&f.parent), None);

    // A whole-job pause cascades; a node unpause resumes only that node.
    blut(&["pause", &f.parent]).expect("pause parent");
    assert_eq!(
        origin(&f.child),
        Some(PauseOrigin::cascade(f.parent.as_str()))
    );
    blut(&["unpause", &f.parent, "--node", "0"]).expect("unpause node");
    assert_eq!(origin(&f.parent), None);
    assert_eq!(
        origin(&f.child),
        Some(PauseOrigin::cascade(f.parent.as_str())),
        "a node unpause leaves the cascade in place"
    );
    assert!(sb.frozen("blut-f3-c-1-1"));
    assert_eq!(origin(&f.other), None);
}

/// The TUI's `pause::pause_job` / `unpause_job` cascade the same way.
#[test]
fn the_tui_path_agrees_with_the_cli() {
    let sb = Sandbox::new();
    let f = family(&sb);
    blut(&["pause", &f.own]).expect("pause own");

    blut::pause::pause_job(&f.parent, None, None).expect("pause_job");
    assert_eq!(
        origin(&f.child),
        Some(PauseOrigin::cascade(f.parent.as_str()))
    );
    assert_eq!(origin(&f.own), Some(PauseOrigin::Manual));

    blut::pause::unpause_job(&f.parent, None).expect("unpause_job");
    assert_eq!(origin(&f.parent), None);
    assert_eq!(origin(&f.child), None);
    assert!(!sb.frozen("blut-f3-c-1-1"));
    assert_eq!(origin(&f.own), Some(PauseOrigin::Manual));
    assert!(sb.frozen("blut-f3-o-1-1"));
    assert_eq!(origin(&f.other), None);
}
