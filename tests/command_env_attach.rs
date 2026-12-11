// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut run`'s environment allowlist and output options (0.4 scheduling
//! track, S4-env), through the public CLI only:
//!
//! - `--env-pass-prefix` expands to names, which reach `systemd-run` as
//!   `--setenv=NAME`; credentials and BLUT's own variables never do, and
//!   naming one exits 2;
//! - a variable exported empty reaches the unit set and empty; an unset one
//!   does not reach it;
//! - no passed or refused value is written anywhere in the job directory, and
//!   `plan resume` reads the values again from its own environment;
//! - `--attach` copies the output byte for byte and keeps the command's exit
//!   code, and `--log-max-bytes` caps the log but not the copy;
//! - `usage.json` is written after a success, a failure and an OOM kill.
//!
//! Each `blut` runs in a child process (this test binary re-executed) whose
//! environment is exactly the one the test builds: every state directory in
//! a temp dir. Containment is off (`BLUT_NO_CONTAIN=1`) except where a test
//! puts the `systemd` backend behind a `systemd-run` and a `systemctl` shim
//! on `PATH`; the shim records its arguments and environment, then runs the
//! command with only the variables it was given, as a unit would. Linux only:
//! the shims and commands are `sh` scripts.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::io::{Read as _, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use blut::framework::cookbook::Registry;

const CHILD_ARGS_ENV: &str = "BLUT_S4_ENV_TEST_CLI_ARGS";
const BEGIN: &[u8] = b"<<s4-env-cli-begin>>\n";
const END: &[u8] = b"<<s4-env-cli-end>>";

/// How long one `blut` child may run.
const CHILD_TIMEOUT: Duration = Duration::from_secs(180);

/// The host's queue: room for any one command.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0
"#;

/// A `systemd-run` stand-in. `--version` reports systemd 262. Otherwise it
/// records its arguments (one per line) and its own environment under
/// `$SHIM_RECORD`, keeps only the variables `--setenv` names, runs the command
/// after `--` in `--working-directory`, and reports the unit's result
/// (`$SHIM_RESULT`, default `success`) and a peak on stderr as `systemd-run
/// --wait` does.
const SYSTEMD_RUN_SHIM: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then
    echo "systemd 262 (262.1-1-arch)"
    exit 0
fi
rec=$SHIM_RECORD
result=${SHIM_RESULT:-success}
: > "$rec/argv"
for arg in "$@"; do
    printf '%s\n' "$arg" >> "$rec/argv"
done
env > "$rec/env"
keep=" "
wd=
while [ $# -gt 0 ]; do
    case "$1" in
        --) shift; break ;;
        --setenv=*=*) echo "the shim takes variables by name only: $1" >&2; exit 125 ;;
        --setenv=*) keep="$keep${1#--setenv=} " ;;
        --working-directory=*) wd=${1#--working-directory=} ;;
    esac
    shift
done
for name in $(env | sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p'); do
    case "$keep" in
        *" $name "*) ;;
        *) unset "$name" 2>/dev/null ;;
    esac
done
cd "$wd" || exit 125
"$@"
code=$?
printf 'Finished with result: %s\n' "$result" >&2
printf 'Memory peak: 12M\n' >&2
exit "$code"
"#;

/// A `systemctl` stand-in: every call succeeds and prints nothing.
const SYSTEMCTL_SHIM: &str = "#!/bin/sh\nexit 0\n";

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`
/// between two markers on stdout, then exit with its exit code. A no-op in a
/// normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let argv: Vec<String> = std::iter::once("blut".to_string()).chain(args).collect();
    let mut out = std::io::stdout();
    out.write_all(BEGIN).unwrap();
    out.flush().unwrap();
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Registry::new(), argv));
    let code = result.as_ref().err().map_or(0, blut::cli::exit_code_of);
    if let Err(error) = &result {
        eprintln!("child error: {error:#}");
    }
    let mut out = std::io::stdout();
    out.write_all(END).unwrap();
    out.flush().unwrap();
    std::process::exit(code);
}

/// What one `blut` child did.
struct Ran {
    code: i32,
    /// Everything `blut` wrote to stdout, between the markers.
    stdout: Vec<u8>,
    stderr: String,
}

impl std::fmt::Debug for Ran {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "exit {}; stdout {} bytes:\n{}\nstderr:\n{}",
            self.code,
            self.stdout.len(),
            String::from_utf8_lossy(&self.stdout[..self.stdout.len().min(2000)]),
            self.stderr
        )
    }
}

/// A host for `blut` children: a temp dir holding every state directory, and
/// the exact environment each child gets.
struct Host {
    dir: tempfile::TempDir,
    env: Vec<(String, OsString)>,
}

impl Host {
    /// Containment off, a queue with room, nothing else in the environment.
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work", "tmp", "shim"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let mut host = Self {
            dir,
            env: Vec::new(),
        };
        for (key, sub) in [
            ("HOME", "home"),
            ("TMPDIR", "tmp"),
            ("BLUT_HOME", "blut-home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ] {
            host.set(key, root.join(sub));
        }
        host.set("PATH", std::env::var_os("PATH").unwrap_or_default());
        host.set("BLUT_BOOT_ID", "s4-env-boot");
        host.set("BLUT_NO_CONTAIN", "1");
        host.set("CUDA_VISIBLE_DEVICES", "");
        host
    }

    /// [`Host::new`] with the `systemd` backend behind the shims.
    fn with_systemd_shim() -> Self {
        let mut host = Self::new();
        let bin = host.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        for (name, body) in [
            ("systemd-run", SYSTEMD_RUN_SHIM),
            ("systemctl", SYSTEMCTL_SHIM),
        ] {
            let path = bin.join(name);
            std::fs::write(&path, body).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut path = OsString::from(&bin);
        path.push(":");
        path.push(std::env::var_os("PATH").unwrap_or_default());
        host.set("PATH", path);
        host.set("BLUT_SYSTEMCTL", bin.join("systemctl"));
        host.set("BLUT_SYSTEMD_RUN", bin.join("systemd-run"));
        host.set("SHIM_RECORD", host.path().join("shim"));
        host.unset("BLUT_NO_CONTAIN");
        host.set("BLUT_CONTAINMENT", "systemd");
        host
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Set `key` in every later child's environment.
    fn set(&mut self, key: &str, value: impl Into<OsString>) {
        self.unset(key);
        self.env.push((key.to_string(), value.into()));
    }

    fn unset(&mut self, key: &str) {
        self.env.retain(|(k, _)| k != key);
    }

    /// Write `bytes` into the work directory and return its path.
    fn write(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.path().join("work").join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn jobs(&self) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(self.path().join("jobs")) else {
            return Vec::new();
        };
        let mut jobs: Vec<PathBuf> = entries
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        jobs.sort();
        jobs
    }

    /// Run `blut <args>` in a child process, in the work directory.
    fn blut(&self, args: &[&str]) -> Ran {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env_clear()
            .envs(self.env.iter().map(|(k, v)| (k, v)))
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .current_dir(self.path().join("work"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let out = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stdout.read_to_end(&mut buf).unwrap();
            buf
        });
        let err = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stderr.read_to_end(&mut buf).unwrap();
            buf
        });
        let deadline = Instant::now() + CHILD_TIMEOUT;
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("blut {args:?} ran longer than {CHILD_TIMEOUT:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let out = out.join().unwrap();
        let stderr = String::from_utf8_lossy(&err.join().unwrap()).into_owned();
        let start = find(&out, BEGIN)
            .map(|at| at + BEGIN.len())
            .unwrap_or_else(|| panic!("blut {args:?}: no begin marker; stderr:\n{stderr}"));
        let end = rfind(&out, END)
            .filter(|&end| end >= start)
            .unwrap_or_else(|| panic!("blut {args:?}: no end marker; stderr:\n{stderr}"));
        Ran {
            code: status.code().expect("the child exited"),
            stdout: out[start..end].to_vec(),
            stderr,
        }
    }

    /// [`Host::blut`], and the one job directory it created.
    fn blut_job(&self, args: &[&str]) -> (Ran, PathBuf) {
        let before = self.jobs();
        let ran = self.blut(args);
        let mut new: Vec<PathBuf> = self
            .jobs()
            .into_iter()
            .filter(|job| !before.contains(job))
            .collect();
        assert_eq!(new.len(), 1, "one new job: {new:?}\n{ran:?}");
        (ran, new.pop().unwrap())
    }

    /// The shim's record of its last run: its arguments, and its own
    /// environment as `NAME=value` lines.
    fn shim_record(&self) -> (Vec<String>, Vec<String>) {
        let read = |name: &str| {
            std::fs::read_to_string(self.path().join("shim").join(name))
                .unwrap_or_else(|e| panic!("the shim recorded no {name}: {e}"))
                .lines()
                .map(String::from)
                .collect()
        };
        (read("argv"), read("env"))
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

/// The node's log directory in `job`.
fn logs(job: &Path) -> PathBuf {
    job.join("logs/0-command/attempt-1")
}

fn usage(job: &Path) -> serde_json::Value {
    let path = logs(job).join("usage.json");
    serde_json::from_slice(&std::fs::read(&path).unwrap())
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The names `argv` passes with `--setenv=`.
fn setenv_names(argv: &[String]) -> Vec<&str> {
    argv.iter()
        .filter_map(|arg| arg.strip_prefix("--setenv="))
        .collect()
}

/// Every file under `dir` whose bytes contain `needle`.
fn files_containing(dir: &Path, needle: &str) -> Vec<PathBuf> {
    let mut hits = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if std::fs::read(&path)
                .is_ok_and(|bytes| find(&bytes, needle.as_bytes()).is_some())
            {
                hits.push(path);
            }
        }
    }
    hits
}

/// 1 MiB less one byte of 64-byte lines, some holding a `\r` or a byte that
/// is not UTF-8, the last one partial.
fn megabyte_fixture() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(1 << 20);
    for i in 0..(1 << 14) {
        let mut line = format!("{i:05} ").into_bytes();
        line.resize(63, b'a' + (i % 26) as u8);
        if i % 7 == 3 {
            line[20] = b'\r';
        }
        if i % 11 == 5 {
            line[30] = 0xff;
        }
        line.push(b'\n');
        bytes.extend_from_slice(&line);
    }
    bytes.pop();
    assert_eq!(bytes.len(), (1 << 20) - 1);
    bytes
}

/// The engine's own variables, which it sets for every command (the tracker,
/// a nested launch's parent lease): not part of the allowlist under test.
fn engine_set(name: &str) -> bool {
    name.starts_with("BLUT_") || name == "CUDA_VISIBLE_DEVICES"
}

/// A value no file holds by chance. Made at run time: a token-like literal
/// in the source, even a fake one, trips the secret scan.
fn sentinel(tag: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
    format!("s4-{tag}-{nanos:08x}-{:x}", std::process::id())
}

#[test]
fn a_prefix_reaches_the_unit_by_name_and_the_deny_list_never_does() {
    let mut host = Host::with_systemd_shim();
    let refused: Vec<(&str, String)> = vec![
        ("CARGO_REGISTRY_TOKEN", sentinel("registry")),
        ("X_DSN", sentinel("dsn")),
        ("BLUT_GHA_APP_KEY_B64", sentinel("gha")),
        (
            "X_MIRROR",
            format!("https://ci:{}@mirror.example/", sentinel("url")),
        ),
    ];
    host.set("CARGO_HOME", "/opt/cargo-home");
    host.set("CARGO_TARGET_DIR", "/opt/cargo-target");
    for (name, value) in &refused {
        host.set(name, value);
    }
    let (ran, job) = host.blut_job(&[
        "run",
        "--env-pass-prefix",
        "CARGO_",
        "--env-pass-prefix",
        "X_",
        "--env-pass-prefix",
        "BLUT_",
        "--",
        "env",
    ]);
    assert_eq!(ran.code, 0, "{ran:?}");

    let (argv, _) = host.shim_record();
    let names = setenv_names(&argv);
    assert!(
        names.iter().all(|name| !name.contains('=')),
        "every variable by name only: {argv:?}"
    );
    // PATH and HOME for the manager, then the command's environment: the
    // base variables, then the passed ones.
    let allowlisted: Vec<&str> = names.iter().copied().filter(|n| !engine_set(n)).collect();
    assert_eq!(
        allowlisted,
        [
            "PATH",
            "HOME",
            "PATH",
            "HOME",
            "TMPDIR",
            "CARGO_HOME",
            "CARGO_TARGET_DIR"
        ],
        "{argv:?}"
    );
    for (denied, _) in &refused {
        assert!(!names.contains(denied), "{denied} reached the unit");
    }
    let unit_env = std::fs::read_to_string(logs(&job).join("stdout.log")).unwrap();
    assert!(
        unit_env.lines().any(|l| l == "CARGO_HOME=/opt/cargo-home"),
        "{unit_env}"
    );
    for (name, value) in &refused {
        assert_eq!(
            files_containing(&job, value),
            Vec::<PathBuf>::new(),
            "{name}'s value"
        );
    }
    let spec = std::fs::read_to_string(job.join("planspec.json")).unwrap();
    assert!(spec.contains("CARGO_TARGET_DIR"), "{spec}");
}

#[test]
fn naming_a_denied_variable_exits_2_and_a_blut_prefix_adds_nothing() {
    let mut host = Host::new();
    let lease = sentinel("lease");
    host.set("BLUT_PARENT_LEASE", &lease);
    host.set("BLUT_SURELY_MINE", "x");
    for name in ["BLUT_PARENT_LEASE", "GITHUB_TOKEN", "X_DSN"] {
        let ran = host.blut(&["run", "--env-pass", name, "--", "true"]);
        assert_eq!(ran.code, 2, "{name}: {ran:?}");
        assert!(ran.stderr.contains(name), "{ran:?}");
        assert!(!ran.stderr.contains(&lease), "{ran:?}");
    }
    assert!(host.jobs().is_empty(), "a refused run made a job");

    let ran = host.blut(&[
        "run",
        "--dry-run",
        "--env-pass-prefix",
        "BLUT_",
        "--label",
        "build",
        "--log-max-bytes",
        "16M",
        "--",
        "true",
    ]);
    assert_eq!(ran.code, 0, "{ran:?}");
    let spec: serde_json::Value = serde_json::from_slice(&ran.stdout).unwrap();
    let args = &spec["nodes"][0]["args"];
    assert!(args.get("env_pass").is_none(), "{args}");
    assert_eq!(args["label"], "build");
    assert_eq!(args["log_max_bytes"], 16 << 20);

    let dag = host.write(
        "one.toml",
        b"version = 1\n[[node]]\nid = \"a\"\nsh = \"true\"\n",
    );
    let ran = host.blut(&["run", &dag, "--label", "x"]);
    assert_eq!(ran.code, 2, "a DAG file sets its labels per node: {ran:?}");
}

#[test]
fn an_empty_value_passes_set_and_empty_and_an_unset_name_not_at_all() {
    let mut host = Host::with_systemd_shim();
    host.set("RUSTC_WRAPPER", "");
    let (ran, _job) = host.blut_job(&[
        "run",
        "--env-pass",
        "RUSTC_WRAPPER",
        "--env-pass",
        "S4_SURELY_UNSET",
        "--",
        "sh",
        "-c",
        r#"test "${RUSTC_WRAPPER+set}" = set && test -z "$RUSTC_WRAPPER" && test "${S4_SURELY_UNSET+set}" != set"#,
    ]);
    assert_eq!(
        ran.code, 0,
        "the unit saw RUSTC_WRAPPER set and empty: {ran:?}"
    );
    let (argv, env) = host.shim_record();
    let names = setenv_names(&argv);
    assert!(names.contains(&"RUSTC_WRAPPER"), "{argv:?}");
    assert!(!names.contains(&"S4_SURELY_UNSET"), "{argv:?}");
    assert!(env.iter().any(|line| line == "RUSTC_WRAPPER="), "{env:?}");
    assert!(
        !env.iter().any(|line| line.starts_with("S4_SURELY_UNSET=")),
        "{env:?}"
    );
}

#[test]
fn only_names_are_recorded_and_a_resume_reads_its_own_values() {
    let mut host = Host::new();
    let (first, second) = (sentinel("first"), sentinel("second"));
    host.set("S4_PICK", &first);
    // The value the check wants lives outside the job, not on its command line.
    host.write("expected", second.as_bytes());
    let check = r#"test "$S4_PICK" = "$(cat expected)""#;
    let (ran, job) = host.blut_job(&["run", "--env-pass", "S4_PICK", "--", "sh", "-c", check]);
    assert_eq!(ran.code, 1, "the first value fails the check: {ran:?}");
    let spec = std::fs::read_to_string(job.join("planspec.json")).unwrap();
    assert!(spec.contains("S4_PICK"), "{spec}");
    assert_eq!(files_containing(&job, &first), Vec::<PathBuf>::new());

    host.set("S4_PICK", &second);
    let id = job.file_name().unwrap().to_str().unwrap().to_string();
    let ran = host.blut(&["plan", "resume", &id]);
    assert_eq!(ran.code, 0, "the resume passes its own value: {ran:?}");
    assert_eq!(files_containing(&job, &second), Vec::<PathBuf>::new());
}

#[test]
fn attach_copies_every_byte_and_keeps_the_exit_code() {
    let host = Host::new();
    let fixture = megabyte_fixture();
    let file = host.write("out.bin", &fixture);
    let script = r#"cat "$1"; printf 'to-stderr\n' >&2; exit "$2""#;
    for code in [0, 3, 75] {
        let code_arg = code.to_string();
        let (ran, job) = host.blut_job(&[
            "run", "--attach", "--", "sh", "-c", script, "sh", &file, &code_arg,
        ]);
        assert_eq!(ran.code, code, "{ran:?}");
        let log = std::fs::read(logs(&job).join("stdout.log")).unwrap();
        assert!(log == fixture, "stdout.log is the command's stdout");
        let mut expected = log.clone();
        if code == 0 {
            let id = job.file_name().unwrap().to_str().unwrap();
            expected.extend_from_slice(format!("done {id}\n").as_bytes());
        }
        assert!(
            ran.stdout == expected,
            "exit {code}: the caller got {} bytes, the log holds {}",
            ran.stdout.len(),
            log.len()
        );
        assert_eq!(
            std::fs::read_to_string(logs(&job).join("stderr.log")).unwrap(),
            "to-stderr\n"
        );
        assert!(ran.stderr.contains("to-stderr\n"), "{ran:?}");
        assert_eq!(usage(&job)["exit_code"], code);
    }
}

#[test]
fn the_log_cap_stops_the_log_but_not_the_attached_copy() {
    let host = Host::new();
    let fixture = megabyte_fixture();
    let file = host.write("out.bin", &fixture);
    let (ran, job) = host.blut_job(&[
        "run",
        "--attach",
        "--log-max-bytes",
        "4096",
        "--",
        "cat",
        &file,
    ]);
    assert_eq!(ran.code, 0, "{ran:?}");
    let log = std::fs::read(logs(&job).join("stdout.log")).unwrap();
    let mut expected = fixture[..4096].to_vec();
    expected.extend_from_slice(b"[blut: log truncated at 4096 bytes]\n");
    assert!(
        log == expected,
        "stdout.log:\n{}",
        String::from_utf8_lossy(&log[log.len().saturating_sub(200)..])
    );
    let id = job.file_name().unwrap().to_str().unwrap();
    let mut whole = fixture.clone();
    whole.extend_from_slice(format!("done {id}\n").as_bytes());
    assert!(
        ran.stdout == whole,
        "the caller got {} bytes of {}",
        ran.stdout.len(),
        whole.len()
    );
}

#[test]
fn usage_is_written_after_success_failure_and_an_oom_kill() {
    let mut host = Host::with_systemd_shim();
    let peak = 12u64 << 20;
    for code in [0, 3] {
        let code_arg = code.to_string();
        let (ran, job) = host.blut_job(&["run", "--", "sh", "-c", r#"exit "$1""#, "sh", &code_arg]);
        assert_eq!(ran.code, code, "{ran:?}");
        let usage = usage(&job);
        assert_eq!(usage["exit_code"], code, "{usage}");
        assert_eq!(usage["oom_kills"], 0, "{usage}");
        assert_eq!(usage["peak_ram_bytes"], peak, "{usage}");
        assert!(usage["wall_ms"].is_u64(), "{usage}");
    }

    host.set("SHIM_RESULT", "oom-kill");
    let (ran, job) = host.blut_job(&["run", "--", "sh", "-c", "exit 137"]);
    assert_eq!(ran.code, 137, "the command's own code: {ran:?}");
    let usage = usage(&job);
    assert_eq!(usage["oom_kills"], 1, "{usage}");
    assert_eq!(usage["exit_code"], 137, "{usage}");
    assert_eq!(usage["peak_ram_bytes"], peak, "{usage}");
}
