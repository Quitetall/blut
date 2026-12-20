// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The shared sandbox of tests/presence_tick.rs and
//! tests/responsiveness_sim.rs (S2c-tick-freeze), included by `#[path]`.
//!
//! Everything lives in one temp dir: every state directory, the broker
//! config, a `loginctl` stand-in written here (`$BLUT_LOGINCTL`), PSI files
//! (`$BLUT_PROC_PRESSURE`) and the `systemctl` stand-in
//! `systemctl-shim.sh` beside this file (`$BLUT_SYSTEMCTL`). Leases are real
//! ledger leases held by this process; their nodes "run" as shim units.
//! `blut queue tick` runs in this process through `blut::cli::run_from`.

#![allow(dead_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut::framework::cookbook::Catalog;
use blut_types::admission::{HoldReason, QueueClass};
use blut_types::sched::TicketMeta;
use serde_json::{Value, json};

/// One test at a time: the cases share the process environment.
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

pub const BOOT: &str = "presence-tick-boot";

/// The variable a child process reads its `blut` arguments from.
pub const CHILD_ARGS: &str = "BLUT_PRESENCE_TICK_CHILD_ARGS";

const DIRS: &[(&str, &str)] = &[
    ("HOME", "home"),
    ("BLUT_ADMISSION_DIR", "admission"),
    ("BLUT_BROKER_CONFIG", "broker.toml"),
    ("BLUT_REGISTRY_DB", "registry.db"),
    ("BLUT_EXP_STATE_DIR", "exp-state"),
    ("BLUT_EXP_DIR", "exp"),
    ("BLUT_SHIM_DIR", "shim"),
    ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
    ("BLUT_LOGINCTL", "loginctl/loginctl"),
    ("BLUT_PROC_PRESSURE", "pressure"),
    ("LAMU_TRAIN_JOBS_DIR", "jobs"),
    ("LAMU_TRAIN_DATA_DIR", "data"),
    ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
    ("XDG_DATA_HOME", "xdg-data"),
    ("XDG_CACHE_HOME", "xdg-cache"),
    ("XDG_CONFIG_HOME", "xdg-config"),
    ("XDG_STATE_HOME", "xdg-state"),
    ("XDG_RUNTIME_DIR", "xdg-runtime"),
];

/// `[queue]`, a pool and a `[presence]` with one-second ticks, every
/// counter at one and freezing of batch work on; `freeze` replaces keys of
/// `[presence.freeze]`, and `extra` (whole tables) is appended.
pub fn broker(freeze: &[(&str, &str)], extra: &str) -> String {
    let mut keys: Vec<(&str, String)> = [
        ("classes", "[\"batch\"]"),
        ("max_frozen", "4"),
        ("cooldown_secs", "0"),
        ("min_run_secs", "0"),
        ("continue_idle_secs", "0"),
        ("max_freeze_secs", "1800"),
    ]
    .into_iter()
    .map(|(k, v)| (k, v.to_string()))
    .collect();
    for (key, value) in freeze {
        let slot = keys
            .iter_mut()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("no [presence.freeze] key {key}"));
        slot.1 = value.to_string();
    }
    let table: String = keys.iter().map(|(k, v)| format!("{k} = {v}\n")).collect();
    format!(
        "[queue]\ncapacity = {{ cpu = 32, ram = \"64G\" }}\n\n\
         [pools.heavy]\nslots = 2\n\n\
         [presence]\ntick_secs = 1\nconfirm_ticks = 1\n\n\
         [presence.pressure]\nsignals = [{{ psi = {{ cgroup = \"/\", resource = \"cpu\" }}, above = 10 }}]\n\
         hot_ticks = 1\ncalm_ticks = 1\n\n\
         [presence.freeze]\n{table}\n{extra}"
    )
}

/// Holds the test lock and points everything into a temp dir; restores the
/// environment on drop.
pub struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox with `broker` as broker.toml, the owner present (unlocked,
    /// active), calm pressure everywhere and a freezer self-test that
    /// passed in this boot.
    pub fn new(broker: &str) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in [
            "home",
            "admission",
            "shim",
            "loginctl",
            "pressure",
            "jobs",
            "xdg-runtime",
            "xdg-config",
            "work",
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), broker).unwrap();
        let mut sb = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for (key, sub) in DIRS {
            sb.set(key, Some(root.join(sub).into()));
        }
        let shim = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/presence_tick/systemctl-shim.sh");
        sb.set("BLUT_SYSTEMCTL", Some(shim.into()));
        sb.set("BLUT_BOOT_ID", Some(BOOT.into()));
        sb.set("BLUT_NO_CONTAIN", Some("1".into()));
        sb.set("BLUT_RULES_POLL_MS", Some("20".into()));
        sb.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        for key in [
            "BLUT_CGROUP_ROOT",
            "BLUT_SYSFS_ROOT",
            "BLUT_ADMISSION_READINGS",
            "BLUT_PARENT_LEASE",
            "BLUT_PARENT_JOB",
            "BLUT_PARENT_NODE",
            "BLUT_REMOTE_CACHE",
        ] {
            sb.set(key, None);
        }
        sb.write_loginctl();
        sb.present();
        for resource in ["cpu", "memory", "io"] {
            sb.pressure(resource, 0.0);
        }
        sb.self_test_passed();
        sb
    }

    pub fn set(&mut self, key: &str, value: Option<OsString>) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var_os(key)));
        }
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn admission(&self) -> PathBuf {
        self.path().join("admission")
    }

    pub fn shim(&self) -> PathBuf {
        self.path().join("shim")
    }

    pub fn work(&self, name: &str) -> PathBuf {
        self.path().join("work").join(name)
    }

    // ── loginctl and PSI ────────────────────────────────────────────────

    /// A `loginctl` that logs each call to `calls.log` and answers from the
    /// files beside it; it sleeps a second first while `slow` exists.
    fn write_loginctl(&self) {
        let dir = self.path().join("loginctl");
        let script = dir.join("loginctl");
        std::fs::write(
            &script,
            "#!/bin/sh\n\
             dir=$(dirname \"$0\")\n\
             printf '%s\\n' \"$*\" >> \"$dir/calls.log\"\n\
             [ -e \"$dir/slow\" ] && sleep 1\n\
             case \"$1\" in\n\
               show-user) exec cat \"$dir/user\" ;;\n\
               show-session) exec cat \"$dir/session-$2\" ;;\n\
             esac\n\
             exit 1\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(dir.join("user"), "Display=2\nSessions=2\n").unwrap();
    }

    fn session(&self, idle_hint: &str, idle_since_us: u64) {
        std::fs::write(
            self.path().join("loginctl/session-2"),
            format!(
                "Remote=no\nState=active\nActive=yes\nIdleHint={idle_hint}\n\
                 IdleSinceHint={idle_since_us}\nLockedHint=no\n"
            ),
        )
        .unwrap();
    }

    /// The owner is at the keyboard: unlocked, not idle.
    pub fn present(&self) {
        self.session("no", 0);
    }

    /// The owner left: idle since the epoch.
    pub fn away(&self) {
        self.session("yes", 1);
    }

    /// Idle for `secs`, unlocked.
    pub fn idle_for(&self, secs: u64) {
        let since_us = now_ms().saturating_sub(secs * 1000) * 1000;
        self.session("yes", since_us);
    }

    /// Remote sessions beside the Display session `2`: `(id, properties)`,
    /// each property a `KEY=value` line of `loginctl show-session`.
    pub fn remote_sessions(&self, sessions: &[(&str, &str)]) {
        let dir = self.path().join("loginctl");
        let ids: Vec<&str> = sessions.iter().map(|(id, _)| *id).collect();
        std::fs::write(
            dir.join("user"),
            format!("Display=2\nSessions=2 {}\n", ids.join(" ")),
        )
        .unwrap();
        for (id, props) in sessions {
            std::fs::write(dir.join(format!("session-{id}")), props).unwrap();
        }
    }

    /// A stand-in TTY device `name` last read (input) `secs_ago` seconds
    /// ago; its path is what `TTY=` names.
    pub fn tty(&self, name: &str, secs_ago: u64) -> PathBuf {
        let path = self.path().join("loginctl").join(name);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .unwrap();
        let at = std::time::SystemTime::now() - Duration::from_secs(secs_ago);
        file.set_times(std::fs::FileTimes::new().set_accessed(at).set_modified(at))
            .unwrap();
        path
    }

    /// Whether the `loginctl` stand-in answers slowly (one second a call).
    pub fn slow_loginctl(&self, slow: bool) {
        let path = self.path().join("loginctl/slow");
        if slow {
            std::fs::write(path, "").unwrap();
        } else {
            let _ = std::fs::remove_file(path);
        }
    }

    /// The `loginctl show-user` calls so far.
    pub fn loginctl_user_calls(&self) -> usize {
        std::fs::read_to_string(self.path().join("loginctl/calls.log"))
            .unwrap_or_default()
            .lines()
            .filter(|l| l.starts_with("show-user"))
            .count()
    }

    /// Every `loginctl` call so far.
    pub fn loginctl_calls(&self) -> usize {
        std::fs::read_to_string(self.path().join("loginctl/calls.log"))
            .unwrap_or_default()
            .lines()
            .count()
    }

    /// Host-wide PSI of `resource` (`some` and `full`, every window).
    pub fn pressure(&self, resource: &str, avg: f64) {
        std::fs::write(
            self.path().join("pressure").join(resource),
            format!(
                "some avg10={avg:.2} avg60={avg:.2} avg300={avg:.2} total=1\n\
                 full avg10={avg:.2} avg60={avg:.2} avg300={avg:.2} total=1\n"
            ),
        )
        .unwrap();
    }

    pub fn self_test_passed(&self) {
        std::fs::write(
            self.admission().join("freezer_selftest.json"),
            format!(
                r#"{{"boot_id":"{BOOT}","systemctl_version":"systemd 999","slice":"s","ok":true,"at_unix_ms":1}}"#
            ),
        )
        .unwrap();
    }

    pub fn no_self_test(&self) {
        let _ = std::fs::remove_file(self.admission().join("freezer_selftest.json"));
    }

    // ── Leases and units ────────────────────────────────────────────────

    /// A fresh ledger layer, as one blut process builds it.
    pub fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    /// The unit node 0 of `job` runs as (without `.service`).
    pub fn unit(job: &str) -> String {
        format!("blut-{job}-0")
    }

    /// Record that node 0 of `job` runs as a systemd unit using `cpu_ns` of
    /// CPU so far.
    pub fn run_as_unit(&self, job: &str, cpu_ns: u64) {
        let unit = Self::unit(job);
        let job_dir = self.path().join("jobs").join(job);
        std::fs::create_dir_all(&job_dir).unwrap();
        std::fs::write(job_dir.join("systemd_units"), format!("{unit}\n")).unwrap();
        std::fs::write(job_dir.join("systemd_units_by_node"), format!("0 {unit}\n")).unwrap();
        for sub in ["units", "cpu"] {
            std::fs::create_dir_all(self.shim().join(sub)).unwrap();
        }
        std::fs::write(
            self.shim().join("units").join(format!("{unit}.service")),
            job,
        )
        .unwrap();
        self.set_cpu(job, cpu_ns);
    }

    pub fn set_cpu(&self, job: &str, cpu_ns: u64) {
        std::fs::write(
            self.shim()
                .join("cpu")
                .join(format!("{}.service", Self::unit(job))),
            cpu_ns.to_string(),
        )
        .unwrap();
    }

    /// Admit node 0 of `job` now, as `class` with `needs`, `--freezable` or
    /// not, and run it as a unit using `cpu_ns`. The lease lives while the
    /// returned value does.
    pub fn lease(
        &self,
        ledger: &Arc<dyn HostAdmission>,
        job: &str,
        class: QueueClass,
        needs: &str,
        freezable: bool,
        cpu_ns: u64,
    ) -> HostLease {
        let q = query(job, class, needs, freezable);
        let lease = admit(ledger, &q);
        self.run_as_unit(job, cpu_ns);
        lease
    }

    /// Whether the shim's unit of `job` is frozen.
    pub fn frozen(&self, job: &str) -> bool {
        self.shim()
            .join("frozen")
            .join(format!("{}.service", Self::unit(job)))
            .exists()
    }

    /// Freeze the shim's unit of `job` as a person's pause would.
    pub fn freeze_unit(&self, job: &str) {
        std::fs::create_dir_all(self.shim().join("frozen")).unwrap();
        std::fs::write(
            self.shim()
                .join("frozen")
                .join(format!("{}.service", Self::unit(job))),
            "",
        )
        .unwrap();
    }

    /// The pause record of node 0 of `job`.
    pub fn pause_record(&self, job: &str) -> Option<Value> {
        let bytes = std::fs::read(self.admission().join("pause").join(job).join("0.json")).ok()?;
        Some(serde_json::from_slice(&bytes).unwrap())
    }

    /// A person's pause of node 0 of `job`, with an expiry in the past.
    pub fn manual_pause(&self, job: &str) {
        let dir = self.admission().join("pause").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("0.json"),
            serde_json::to_vec(&json!({
                "paused_unix_ms": now_ms() - 60_000,
                "by": "owner@host",
                "reason": "mine",
                "units": [format!("{}.service", Self::unit(job))],
                "expires_unix_ms": 1,
            }))
            .unwrap(),
        )
        .unwrap();
        self.freeze_unit(job);
    }

    // ── Reading what happened ───────────────────────────────────────────

    /// Every `systemctl` call: `<verb>[ ledger=held|free]|<args>`.
    pub fn calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.shim().join("calls.log"))
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    /// The `systemctl` calls with `verb`.
    pub fn calls_of(&self, verb: &str) -> Vec<String> {
        self.calls()
            .into_iter()
            .filter(|c| c.split(['|', ' ']).next() == Some(verb))
            .collect()
    }

    /// The `events.jsonl` records of `kind`.
    pub fn events(&self, kind: &str) -> Vec<Value> {
        std::fs::read_to_string(self.admission().join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["event"] == kind)
            .collect()
    }

    /// `presence.json`.
    pub fn presence(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.admission().join("presence.json")).unwrap())
            .unwrap()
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

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

pub fn query(job: &str, class: QueueClass, needs: &str, freezable: bool) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(class)
        .with_meta(TicketMeta::new().with_freezable(freezable))
}

/// One poll: the lease, or the holds.
pub fn poll(
    ledger: &Arc<dyn HostAdmission>,
    q: &AdmissionQuery,
) -> Result<HostLease, Vec<HoldReason>> {
    ledger.enqueue(q);
    match ledger.try_admit(q, &[]) {
        HostVerdict::Admit(lease) => Ok(lease),
        HostVerdict::Hold(holds) => Err(holds),
        other => panic!("{}: {other:?}", q.job_id),
    }
}

pub fn admit(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostLease {
    poll(ledger, q).unwrap_or_else(|holds| panic!("{} held: {holds:?}", q.job_id))
}

/// Run `blut <args>` in this process, on a runtime of its own.
pub fn blut(args: &[&str]) -> anyhow::Result<()> {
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

/// The tick interval of [`broker`] is one second, and a tick less than half
/// a tick after the last one does nothing: wait that out.
pub const TICK_GAP: Duration = Duration::from_millis(600);

/// One `blut queue tick`, after the gap.
pub fn tick() {
    std::thread::sleep(TICK_GAP);
    blut(&["queue", "tick"]).expect("blut queue tick");
}

/// What `blut <args>` printed, run in a child process of this test binary
/// (`entry` is the full name of its child-entry test) with this
/// environment.
pub fn child_output(entry: &str, args: &[&str]) -> std::process::Output {
    let argv: Vec<&str> = std::iter::once("blut")
        .chain(args.iter().copied())
        .collect();
    Command::new(std::env::current_exe().unwrap())
        .args([
            entry,
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ARGS, serde_json::to_string(&argv).unwrap())
        .output()
        .unwrap()
}

/// The child entry's body: run `blut` with the arguments in [`CHILD_ARGS`]
/// between two markers, exiting 1 on an error.
pub fn child_main() {
    let Ok(args) = std::env::var(CHILD_ARGS) else {
        return;
    };
    let argv: Vec<String> = serde_json::from_str(&args).unwrap();
    use std::io::Write as _;
    println!("<<<cli");
    std::io::stdout().flush().unwrap();
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Catalog::new(), argv));
    std::io::stdout().flush().unwrap();
    println!("cli>>>");
    std::io::stdout().flush().unwrap();
    if let Err(e) = result {
        eprintln!("child error: {e:#}");
        std::process::exit(1);
    }
}

/// The part of a child's stdout between the markers.
pub fn cli_text(out: &std::process::Output) -> String {
    let text = String::from_utf8_lossy(&out.stdout);
    let start = text.find("<<<cli\n").map_or(0, |i| i + "<<<cli\n".len());
    let end = text.rfind("cli>>>").unwrap_or(text.len());
    text[start..end.max(start)].to_string()
}
