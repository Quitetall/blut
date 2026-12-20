// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! S2a's live readings (docs/HOST_SCHEDULING.md), end to end:
//!
//! - the logind readings through `blut queue rules`, with a `loginctl` shim:
//!   idle time from `IdleSinceHint`, no Display session is missing, the lock
//!   is timed across polls through the cache, one active remote session;
//! - PSI through `blut queue rules`, with `$BLUT_PROC_PRESSURE` and
//!   `$BLUT_CGROUP_ROOT`;
//! - the seams: a launch never runs the `loginctl` shim, and `blut queue
//!   rules` runs it without touching the shared `readings.json`;
//! - the shared readings cache: 8 threads and 2 processes run a `command`
//!   metric once per interval, and a corrupt cache is ignored;
//! - the example `command` metrics in contrib/metrics.
//!
//! `blut queue rules --json` runs in a child process (this test binary
//! re-executed), whose output is read. Every state directory is a temp dir.
//! Linux only: logind, PSI, flock and `sh` scripts.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use blut::broker::host_admission::{AdmissionQuery, HostVerdict};
use blut::broker::probe;
use blut::broker::rules;
use blut::framework::cookbook::Catalog;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const CHILD_ARGS_ENV: &str = "BLUT_S2A_TEST_CLI_ARGS";
const CHILD_POLLS_ENV: &str = "BLUT_S2A_TEST_POLLS";
const BEGIN: &str = "S2A-CLI-BEGIN";
const END: &str = "S2A-CLI-END";

/// One rule per logind reading; none of them holds.
const LOGIND_RULES: &str = r#"
[[rules]]
name = "idle"
metric = "session_idle_secs"
cmp = ">="
limit = 0
on_missing = "admit"
on_error = "admit"

[[rules]]
name = "locked"
metric = "session_locked_secs"
cmp = ">="
limit = 0
on_missing = "admit"
on_error = "admit"

[[rules]]
name = "remote"
metric = "remote_sessions"
cmp = ">="
limit = 0
on_missing = "admit"
on_error = "admit"

[[rules]]
name = "remote_idle"
metric = "remote_session_idle_secs"
cmp = ">="
limit = 0
on_missing = "admit"
on_error = "admit"
"#;

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/readings")
        .join(rel)
}

fn now_us() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_micros()
}

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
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
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::write(root.join("broker.toml"), broker).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for (key, sub) in [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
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
        ] {
            sandbox.set(key, Some(root.join(sub).into()));
        }
        sandbox.set("BLUT_BOOT_ID", Some("s2a-boot".into()));
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        for key in [
            "BLUT_REMOTE_CACHE",
            rules::READINGS_ENV,
            rules::POLL_MS_ENV,
            probe::LOGINCTL_ENV,
            probe::PROC_PRESSURE_ENV,
            probe::CGROUP_ROOT_ENV,
        ] {
            sandbox.set(key, None);
        }
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        self.saved.push((key, std::env::var_os(key)));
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

    fn admission(&self) -> PathBuf {
        self.path().join("admission")
    }

    /// Install the `loginctl` shim as `$BLUT_LOGINCTL`; its answers and
    /// `calls.log` live in the returned directory.
    fn loginctl_shim(&mut self) -> PathBuf {
        let dir = self.path().join("loginctl");
        std::fs::create_dir_all(&dir).unwrap();
        let shim = dir.join("loginctl");
        std::fs::copy(fixture("loginctl-shim.sh"), &shim).unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
        self.set(probe::LOGINCTL_ENV, Some(shim.into()));
        dir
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

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    println!("\n{BEGIN}");
    let result = blut(&args);
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// The re-executed test binary, running only `test`, with `env` added.
fn child(test: &str, env: (&str, String)) -> std::process::Command {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(env.0, env.1)
        .stdin(std::process::Stdio::null());
    cmd
}

/// `blut queue rules --explain --json --all` in a child process.
fn queue_rules_json() -> serde_json::Value {
    let args = ["queue", "rules", "--explain", "--json", "--all"];
    let out = child(
        "cli_child",
        (CHILD_ARGS_ENV, serde_json::to_string(&args).unwrap()),
    )
    .output()
    .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "blut {args:?} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body)
        .unwrap_or_else(|| panic!("no CLI output between the markers:\n{stdout}"));
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}:\n{body}"))
}

/// The value of reading `key` in a `--json` report, or the panic message
/// naming what it was instead.
fn value_of(report: &serde_json::Value, key: &str) -> f64 {
    report["readings"][key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} is {}", report["readings"][key]))
}

#[test]
fn logind_readings_through_queue_rules() {
    let mut sandbox = Sandbox::new(LOGIND_RULES);
    let shim = sandbox.loginctl_shim();
    // Every call reads again; only the lock's start persists.
    sandbox.set(rules::POLL_MS_ENV, Some("1".into()));
    let display = |idle: bool, locked: bool| {
        let since = now_us() - 600_000_000;
        format!(
            "Remote=no\nState=active\nActive=yes\nIdleHint={}\nIdleSinceHint={since}\nLockedHint={}\n",
            if idle { "yes" } else { "no" },
            if locked { "yes" } else { "no" },
        )
    };
    std::fs::write(shim.join("user"), "Display=2\nSessions=2 5 7\n").unwrap();
    std::fs::write(shim.join("session-2"), display(true, false)).unwrap();
    std::fs::write(
        shim.join("session-5"),
        "Remote=yes\nState=active\nActive=yes\nIdleHint=no\nIdleSinceHint=0\nLockedHint=no\n",
    )
    .unwrap();
    // A remote session that is closing does not count.
    std::fs::write(
        shim.join("session-7"),
        "Remote=yes\nState=closing\nActive=yes\nIdleHint=no\nIdleSinceHint=0\nLockedHint=no\n",
    )
    .unwrap();

    let report = queue_rules_json();
    let idle = value_of(&report, "session_idle_secs");
    assert!(
        (599.0..700.0).contains(&idle),
        "IdleHint=yes: now - IdleSinceHint, got {idle}"
    );
    assert_eq!(value_of(&report, "remote_sessions"), 1.0);
    // Session 5 has no TTY and no IdleSinceHint: it shows no activity.
    assert!(
        report["readings"]["remote_session_idle_secs"]["missing"]
            .as_str()
            .is_some_and(|why| why.contains("no activity")),
        "{}",
        report["readings"]["remote_session_idle_secs"]
    );
    assert_eq!(value_of(&report, "session_locked_secs"), 0.0);
    let calls = std::fs::read_to_string(shim.join("calls.log")).unwrap();
    assert!(calls.starts_with("show-user "), "{calls}");
    assert!(calls.contains("show-session 2 "), "{calls}");

    // Locked: timed from the first poll that saw it, across processes.
    std::fs::write(shim.join("session-2"), display(false, true)).unwrap();
    let report = queue_rules_json();
    assert_eq!(value_of(&report, "session_idle_secs"), 0.0);
    let first = value_of(&report, "session_locked_secs");
    assert!(first < 1.0, "{first}");
    std::thread::sleep(Duration::from_millis(1300));
    let later = value_of(&queue_rules_json(), "session_locked_secs");
    assert!(
        (1.0..60.0).contains(&later),
        "the lock's start persisted through the cache: {later}"
    );
    std::fs::write(shim.join("session-2"), display(false, false)).unwrap();
    assert_eq!(value_of(&queue_rules_json(), "session_locked_secs"), 0.0);
    // The lock's start lived in the seam cache, never the shared one.
    assert!(sandbox.admission().join("readings.seam.json").exists());
    assert!(
        !sandbox
            .admission()
            .join(rules::READINGS_CACHE_FILE)
            .exists()
    );

    // No Display session: the session readings are missing.
    std::fs::write(shim.join("user"), "Display=\nSessions=5\n").unwrap();
    let report = queue_rules_json();
    for key in ["session_idle_secs", "session_locked_secs"] {
        let why = report["readings"][key]["missing"].as_str();
        assert!(
            why.is_some_and(|why| why.contains("no Display session")),
            "{key}: {}",
            report["readings"][key]
        );
    }
    assert_eq!(value_of(&report, "remote_sessions"), 1.0);
}

#[test]
fn psi_through_queue_rules() {
    let mut sandbox = Sandbox::new(
        r#"
[[rules]]
name = "cpu_full"
metric = { psi = { resource = "cpu", kind = "full", window = "avg60" } }
cmp = "<"
limit = 50

[[rules]]
name = "irq_some"
metric = { psi = { resource = "irq" } }
cmp = "<"
limit = 50
on_missing = "admit"

[[rules]]
name = "apps"
metric = { psi = { cgroup = "app.slice/*.scope", resource = "cpu" } }
cmp = "<"
limit = 50
on_missing = "admit"
"#,
    );
    sandbox.set(
        probe::PROC_PRESSURE_ENV,
        Some(fixture("proc-pressure").into()),
    );
    // The cgroup tree: the user manager's cgroup of this process, if it has
    // one, holding two app scopes.
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap();
    let manager = probe::user_manager_cgroup(&own);
    let root = sandbox.path().join("cgroup");
    if let Some(manager) = &manager {
        for (scope, avg10) in [("app-a.scope", "20.00"), ("app-b.scope", "35.50")] {
            let dir = root
                .join(manager.trim_start_matches('/'))
                .join("app.slice")
                .join(scope);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("cpu.pressure"),
                format!("some avg10={avg10} avg60=1.00 avg300=1.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"),
            )
            .unwrap();
        }
    }
    sandbox.set(probe::CGROUP_ROOT_ENV, Some(root.into()));

    let report = queue_rules_json();
    assert_eq!(value_of(&report, "psi:/:cpu:full:avg60"), 0.75);
    let irq = &report["readings"]["psi:/:irq:some:avg10"];
    assert!(
        irq["missing"]
            .as_str()
            .is_some_and(|why| why.contains("no `some` line")),
        "{irq}"
    );
    let apps = &report["readings"]["psi:app.slice/*.scope:cpu:some:avg10"];
    match manager {
        Some(_) => assert_eq!(apps.as_f64(), Some(35.5), "the larger scope: {apps}"),
        None => assert!(
            apps["missing"]
                .as_str()
                .is_some_and(|why| why.contains("user manager")),
            "not under a user manager: {apps}"
        ),
    }
    assert!(
        !sandbox
            .admission()
            .join(rules::READINGS_CACHE_FILE)
            .exists()
    );
}

#[test]
fn a_launch_never_runs_the_loginctl_seam_and_queue_rules_keeps_it_out_of_the_cache() {
    let mut sandbox = Sandbox::new(
        r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0

[[rules]]
name = "idle"
metric = "session_idle_secs"
cmp = ">="
limit = 0
on_missing = "admit"
on_error = "admit"
"#,
    );
    let shim = sandbox.loginctl_shim();
    std::fs::write(shim.join("user"), "Display=2\nSessions=2\n").unwrap();
    std::fs::write(
        shim.join("session-2"),
        "Remote=no\nState=active\nIdleHint=no\nIdleSinceHint=0\nLockedHint=no\n",
    )
    .unwrap();

    blut(&["run", "--wait", "60s", "--", "/bin/sh", "-c", "exit 0"]).expect("the run");
    assert!(
        !shim.join("calls.log").exists(),
        "the launch read logind itself, not through the seam"
    );
    let shared = sandbox.admission().join(rules::READINGS_CACHE_FILE);
    let before = std::fs::read(&shared).expect("the launch shared its reading");
    let doc: serde_json::Value = serde_json::from_slice(&before).unwrap();
    assert!(doc["readings"]["session_idle_secs"].is_object(), "{doc}");
    assert!(doc.get("seams").is_none(), "{doc}");

    let report = queue_rules_json();
    assert_eq!(
        value_of(&report, "session_idle_secs"),
        0.0,
        "read through the seam"
    );
    let calls = std::fs::read_to_string(shim.join("calls.log")).unwrap();
    assert!(calls.contains("show-user"), "{calls}");
    assert_eq!(
        std::fs::read(&shared).unwrap(),
        before,
        "readings.json is byte-identical"
    );
    assert!(sandbox.admission().join("readings.seam.json").exists());
}

/// The child process of the cache test: poll the rules layer
/// `CHILD_POLLS_ENV` times, each through a layer of its own. A no-op in a
/// normal test run.
#[test]
fn poll_child() {
    let Ok(polls) = std::env::var(CHILD_POLLS_ENV) else {
        return;
    };
    poll(polls.parse().unwrap());
}

/// `n` polls of a fresh rules layer, each expected to admit.
fn poll(n: usize) {
    for _ in 0..n {
        let cfg = blut::config::broker::load().unwrap();
        let layer = rules::admission(&cfg).expect("rules configured");
        let verdict = layer.try_admit(&AdmissionQuery::new("job", 0, "stage"), &[]);
        assert!(matches!(verdict, HostVerdict::Admit(_)), "{verdict:?}");
    }
}

fn runs(log: &Path) -> usize {
    std::fs::read_to_string(log).map_or(0, |text| text.lines().count())
}

#[test]
fn the_shared_cache_runs_a_command_once_per_interval() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("runs.log");
    let script = format!("echo x >> '{}'; echo 1", log.display());
    let mut sandbox = Sandbox::new(&format!(
        "[[rules]]\nname = \"count\"\nmetric = {{ command = {{ argv = [\"sh\", \"-c\", {script:?}], timeout_secs = 10 }} }}\ncmp = \"<=\"\nlimit = 10\n"
    ));
    sandbox.set(rules::POLL_MS_ENV, Some("60000".into()));

    let children: Vec<std::process::Child> = (0..2)
        .map(|_| {
            child("poll_child", (CHILD_POLLS_ENV, "4".into()))
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    let threads: Vec<_> = (0..8).map(|_| std::thread::spawn(|| poll(4))).collect();
    for thread in threads {
        thread.join().unwrap();
    }
    for mut child in children {
        assert!(child.wait().unwrap().success(), "a polling child failed");
    }
    assert_eq!(
        runs(&log),
        1,
        "48 polls in one interval ran the command once"
    );

    // A corrupt cache is ignored: probed again, and rewritten.
    let shared = sandbox.admission().join(rules::READINGS_CACHE_FILE);
    std::fs::write(&shared, "{ not json").unwrap();
    poll(3);
    assert_eq!(runs(&log), 2);
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&shared).unwrap()).unwrap();
    assert!(
        doc["readings"]["command:sh -c ".to_string() + &script].is_object(),
        "{doc}"
    );

    // Once the interval has passed, the next poll runs it again.
    sandbox.set(rules::POLL_MS_ENV, Some("300".into()));
    std::thread::sleep(Duration::from_millis(400));
    poll(2);
    assert_eq!(runs(&log), 3);
    std::thread::sleep(Duration::from_millis(400));
    poll(1);
    assert_eq!(runs(&log), 4);
}

/// The example `command` metrics parse as shell and print a number with
/// stand-ins for `busctl` and `nvidia-smi`.
#[test]
fn contrib_metric_scripts_print_a_number() {
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("contrib/metrics");
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let stub = |name: &str, body: &str| {
        let path = bin.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    stub("busctl", "echo 'u 42'\n");
    stub(
        "nvidia-smi",
        "cat <<'OUT'\n# gpu  pid  type  fb  ccpm  command\n# Idx  #  C/G  MB  MB  name\n    \
         0  100  G  350  0  kwin_wayland\n    0  200  C  9800  0  python\n    \
         0  300  G  2100  0  firefox\n    0  -  -  -  -  -\nOUT\n",
    );
    let proc_root = dir.path().join("proc");
    for (pid, cgroup) in [
        (
            100,
            "/user.slice/user-1000.slice/user@1000.service/session.slice/plasma-kwin_wayland.service",
        ),
        (
            200,
            "/user.slice/user-1000.slice/user@1000.service/app.slice/blut-job-1.service",
        ),
        (
            300,
            "/user.slice/user-1000.slice/user@1000.service/app.slice/app-firefox.scope",
        ),
    ] {
        std::fs::create_dir_all(proc_root.join(pid.to_string())).unwrap();
        std::fs::write(
            proc_root.join(format!("{pid}/cgroup")),
            format!("0::{cgroup}\n"),
        )
        .unwrap();
    }
    let path = format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let mut checked = 0;
    for entry in std::fs::read_dir(&scripts).unwrap() {
        let script = entry.unwrap().path();
        if script.extension().is_some() {
            continue;
        }
        let syntax = std::process::Command::new("sh")
            .arg("-n")
            .arg(&script)
            .status()
            .unwrap();
        assert!(syntax.success(), "sh -n {}", script.display());
        let out = std::process::Command::new(&script)
            .env("PATH", &path)
            .env("PROC_ROOT", &proc_root)
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{}: {stdout} {}",
            script.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let value: f64 = stdout
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{} printed {stdout:?}", script.display()));
        match script.file_name().unwrap().to_str().unwrap() {
            "kde-screensaver-active-secs" => assert_eq!(value, 42.0),
            // python is BLUT's own (a blut-* unit); firefox is the largest
            // foreign process.
            "gpu-foreign-mib" => assert_eq!(value, 2100.0),
            other => panic!("no expected value for contrib/metrics/{other}"),
        }
        checked += 1;
    }
    assert_eq!(checked, 2);
}
