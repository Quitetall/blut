// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut run` and `blut logs` show (0.4 polish, POL-run-output), through
//! the public CLI only:
//!
//! - `blut run -- COMMAND` copies the command's stdout and stderr to its own
//!   as they arrive, and still writes both logs; with `--json` both go to
//!   stderr and stdout holds only the run result;
//! - BLUT's internal notices (the resource-envelope floor, the lock path,
//!   where the command was placed) are not on stderr by default, and are
//!   with `--verbose`;
//! - `blut logs JOB` prints the stage logs of a job without trainer progress,
//!   `--stage` picks a stage, `--json` prints one object per line, and
//!   `--follow` prints a running job's output until it ends.
//!
//! Each `blut` runs in a child process (this test binary re-executed) whose
//! environment is exactly the one the test builds: every state directory in
//! a temp dir, containment off (`BLUT_NO_CONTAIN=1`). Linux only: the
//! commands are `sh` scripts.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use blut::framework::cookbook::Catalog;

const CHILD_ARGS_ENV: &str = "BLUT_POL_RUN_OUTPUT_CLI_ARGS";
const BEGIN: &[u8] = b"<<run-output-cli-begin>>\n";
const END: &[u8] = b"<<run-output-cli-end>>";

/// How long one `blut` child may run.
const CHILD_TIMEOUT: Duration = Duration::from_secs(180);

/// The host's queue: room for any one command.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0
"#;

/// The notices that are debug output now, as they read before.
const INTERNAL_NOTICES: [&str; 4] = [
    "resource envelope",
    "scheduler.lock",
    "placed by LocalSystemd",
    "lock   ",
];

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
        .block_on(blut::cli::run_from(Catalog::new(), argv));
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
    stdout: String,
    stderr: String,
}

impl std::fmt::Debug for Ran {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "exit {}; stdout:\n{}\nstderr:\n{}",
            self.code, self.stdout, self.stderr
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
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work", "tmp"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let mut env = Vec::new();
        for (key, sub) in [
            ("HOME", "home"),
            ("TMPDIR", "tmp"),
            ("BLUT_HOME", "blut-home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.toml"),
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
            env.push((key.to_string(), root.join(sub).into_os_string()));
        }
        env.push((
            "PATH".to_string(),
            std::env::var_os("PATH").unwrap_or_default(),
        ));
        env.push(("BLUT_BOOT_ID".to_string(), "run-output-boot".into()));
        env.push(("BLUT_NO_CONTAIN".to_string(), "1".into()));
        env.push(("CUDA_VISIBLE_DEVICES".to_string(), "".into()));
        Self { dir, env }
    }

    fn path(&self) -> &Path {
        self.dir.path()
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

    /// Start `blut <args>` in a child process, in the work directory.
    fn spawn(&self, args: &[&str]) -> Child {
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env_clear()
            .envs(self.env.iter().map(|(k, v)| (k, v)))
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .current_dir(self.path().join("work"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    /// Run `blut <args>` in a child process and wait for it.
    fn blut(&self, args: &[&str]) -> Ran {
        finish(self.spawn(args), args)
    }

    /// [`Host::blut`], and the id of the one job it created.
    fn blut_job(&self, args: &[&str]) -> (Ran, String) {
        let before = self.jobs();
        let ran = self.blut(args);
        let mut new: Vec<PathBuf> = self
            .jobs()
            .into_iter()
            .filter(|job| !before.contains(job))
            .collect();
        assert_eq!(new.len(), 1, "one new job: {new:?}\n{ran:?}");
        let job = new.pop().unwrap();
        (ran, job.file_name().unwrap().to_str().unwrap().to_string())
    }

    /// The log file `stream` of the single-command node of `job`.
    fn log(&self, job: &str, stream: &str) -> String {
        std::fs::read_to_string(
            self.path()
                .join("jobs")
                .join(job)
                .join(format!("logs/0-command/attempt-1/{stream}.log")),
        )
        .unwrap()
    }
}

/// Wait for a child started by [`Host::spawn`] and collect what it printed.
fn finish(mut child: Child, args: &[&str]) -> Ran {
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
        stdout: String::from_utf8_lossy(&out[start..end]).into_owned(),
        stderr,
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn assert_no_internal_notices(ran: &Ran) {
    for notice in INTERNAL_NOTICES {
        assert!(
            !ran.stderr.contains(notice),
            "`{notice}` is a debug notice now:\n{ran:?}"
        );
    }
}

/// `blut run -- echo hi` shows `hi`, keeps it in the log, and prints none of
/// BLUT's internal notices.
#[test]
fn a_foreground_run_shows_the_commands_output() {
    let host = Host::new();
    let (ran, job) = host.blut_job(&["run", "--", "sh", "-c", "echo hi; echo oops >&2"]);
    assert_eq!(ran.code, 0, "{ran:?}");
    assert_eq!(ran.stdout, format!("hi\ndone {job}\n"), "{ran:?}");
    assert!(ran.stderr.contains("oops\n"), "{ran:?}");
    assert_eq!(host.log(&job, "stdout"), "hi\n");
    assert_eq!(host.log(&job, "stderr"), "oops\n");
    assert_no_internal_notices(&ran);
}

/// A failing command's output is shown too, and its exit code kept.
#[test]
fn a_failed_runs_output_is_shown() {
    let host = Host::new();
    let (ran, job) = host.blut_job(&["run", "--", "sh", "-c", "echo before; exit 3"]);
    assert_eq!(ran.code, 3, "{ran:?}");
    assert!(ran.stdout.starts_with("before\n"), "{ran:?}");
    assert_eq!(host.log(&job, "stdout"), "before\n");
}

/// With `--json` the command's output goes to stderr, so stdout is only the
/// run result.
#[test]
fn json_keeps_stdout_for_the_run_result() {
    let host = Host::new();
    let (ran, job) = host.blut_job(&["run", "--json", "--", "sh", "-c", "echo hi; echo oops >&2"]);
    assert_eq!(ran.code, 0, "{ran:?}");
    let lines: Vec<&str> = ran.stdout.lines().collect();
    assert_eq!(lines.len(), 1, "{ran:?}");
    let result: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(result["schema"], "blut.run-result/v1");
    assert_eq!(result["job_id"], job.as_str());
    assert!(
        ran.stderr.contains("hi\n") && ran.stderr.contains("oops\n"),
        "{ran:?}"
    );
    assert_eq!(host.log(&job, "stdout"), "hi\n");
}

/// `--verbose` shows the internal notices again, as debug log lines.
#[test]
fn verbose_shows_the_internal_notices() {
    let host = Host::new();
    let (ran, _) = host.blut_job(&["run", "--verbose", "--", "true"]);
    assert_eq!(ran.code, 0, "{ran:?}");
    // The lock line needs the scheduler lock, which this host's queue does
    // not take; the other two are printed by every launch.
    for notice in ["resource envelope", "placed by LocalSystemd"] {
        assert!(ran.stderr.contains(notice), "`{notice}`:\n{ran:?}");
    }
    let (ran, _) = host.blut_job(&["-v", "run", "--", "true"]);
    assert!(ran.stderr.contains("placed by LocalSystemd"), "{ran:?}");
}

/// `blut logs` of a command job prints its output: raw for one log, headed
/// for two; `--stage` picks the node by its id; `--json` is one object per
/// line; `--tail` keeps the last lines.
#[test]
fn log_prints_a_command_jobs_stage_output() {
    let host = Host::new();
    let (_, quiet) = host.blut_job(&["run", "--", "echo", "hi"]);
    let ran = host.blut(&["logs", &quiet]);
    assert_eq!(ran.code, 0, "{ran:?}");
    assert_eq!(ran.stdout, "hi\n", "{ran:?}");

    let (_, both) = host.blut_job(&["run", "--", "sh", "-c", "echo a; echo b; echo oops >&2"]);
    let ran = host.blut(&["logs", &both]);
    assert_eq!(
        ran.stdout,
        "==> 0-command stdout (attempt 1) <==\na\nb\n\n\
         ==> 0-command stderr (attempt 1) <==\noops\n",
        "{ran:?}"
    );
    let ran = host.blut(&["logs", &both, "--stage", "run", "--tail", "1"]);
    assert!(
        ran.stdout.contains("\nb\n") && !ran.stdout.contains("\na\n"),
        "{ran:?}"
    );

    let ran = host.blut(&["logs", &both, "--json"]);
    let lines: Vec<serde_json::Value> = ran
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 3, "{ran:?}");
    assert_eq!(
        lines[2],
        serde_json::json!({"schema": "blut.log-line/v1", "node_idx": 0, "stage": "command", "attempt": 1, "stream": "stderr", "line": "oops"})
    );

    let ran = host.blut(&["logs", &both, "--stage", "nope"]);
    assert_ne!(ran.code, 0, "{ran:?}");
    assert!(ran.stderr.contains("0-command"), "{ran:?}");
}

/// `blut logs --follow` prints a running job's output as it comes and returns
/// when the job ends.
#[test]
fn follow_prints_until_the_job_ends() {
    let host = Host::new();
    let args = ["run", "--", "sh", "-c", "echo first; sleep 2; echo second"];
    let run = host.spawn(&args);
    let deadline = Instant::now() + CHILD_TIMEOUT;
    let job = loop {
        let started = host.jobs().into_iter().find(|job| {
            std::fs::read_to_string(job.join("logs/0-command/attempt-1/stdout.log"))
                .is_ok_and(|log| log.contains("first"))
        });
        if let Some(job) = started {
            break job.file_name().unwrap().to_str().unwrap().to_string();
        }
        assert!(Instant::now() < deadline, "the run never started");
        std::thread::sleep(Duration::from_millis(20));
    };
    let followed = host.blut(&["logs", "--follow", &job]);
    let ran = finish(run, &args);
    assert_eq!(ran.code, 0, "{ran:?}");
    assert_eq!(followed.code, 0, "{followed:?}");
    assert_eq!(followed.stdout, "first\nsecond\n", "{followed:?}");
}
