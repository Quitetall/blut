// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Placing a command DAG node on an SSH host through the public CLI (#144,
//! P144-route).
//!
//! The submitter is `blut::cli::run_from(["blut", "run", FILE.toml])` in this
//! process, its state directories pinned to a temp dir and its `broker.toml`
//! naming one host, `[hosts.fake]`, whose `blut_bin` is a wrapper script. ssh
//! is `tests/fixtures/ssh/fake-ssh.sh` (`BLUT_SSH_PROGRAM`), which drops the
//! ssh options and runs the quoted remote command through `sh` on this
//! machine. The wrapper gives the "remote host" state directories of its own
//! (its own jobs directory and `broker.toml`) and re-executes this test binary
//! as its ignored `node_child` test, which runs `blut node-exec [--probe]`
//! through `blut::cli::run_from`. That child always gets a piped standard
//! input, which blut closes when it is done with it.
#![cfg(unix)]

mod support;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::framework::cookbook::Catalog;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// The `blut` arguments of a `node_child` run, separated by spaces.
const ARGS_ENV: &str = "BLUT_ROUTE_SSH_ARGS";

/// The "remote" process: the CLI with the arguments in `ARGS_ENV`.
#[test]
#[ignore = "child-process entry for the route_ssh tests"]
fn node_child() {
    let Ok(args) = std::env::var(ARGS_ENV) else {
        return;
    };
    let argv: Vec<String> = std::iter::once("blut".to_string())
        .chain(args.split_whitespace().map(str::to_string))
        .collect();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    if let Err(error) = rt.block_on(blut::cli::run_from(Catalog::new(), argv)) {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// A word quoted for a POSIX shell.
fn quote(word: &str) -> String {
    format!("'{}'", word.replace('\'', "'\\''"))
}

/// The submitter's and the remote host's state, each in its own directories,
/// with the submitter's pinned in this process's environment for the test's
/// life.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

/// The state variables both sides pin, each to `<side>/<name lowercased>`.
const STATE_VARS: [&str; 9] = [
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "LAMU_TRAIN_JOBS_DIR",
    "LAMU_TRAIN_DATA_DIR",
    "BLUT_ADMISSION_DIR",
];

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let local = sandbox.side("local");
        for var in STATE_VARS {
            sandbox.set(var, local.join(var.to_ascii_lowercase()));
        }
        std::fs::create_dir_all(local.join("home")).unwrap();
        sandbox.set("BLUT_BROKER_CONFIG", local.join("broker.toml"));
        sandbox.set(
            "BLUT_SSH_PROGRAM",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ssh/fake-ssh.sh"),
        );
        sandbox.set("BLUT_NO_CONTAIN", "1");
        sandbox.set("CUDA_VISIBLE_DEVICES", "");
        sandbox.write_remote_blut();
        std::fs::write(
            local.join("broker.toml"),
            format!(
                "[queue]\ncapacity = {{ cpu = 4, ram = \"8G\" }}\n\n\
                 [hosts.fake]\nssh = \"fakehost\"\nblut_bin = {}\n",
                toml_string(&sandbox.path().join("remote-blut.sh"))
            ),
        )
        .unwrap();
        sandbox
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// The state root of one side: `local` (the submitter) or `remote`.
    fn side(&self, side: &str) -> PathBuf {
        self.path().join(side)
    }

    /// Set `key` for the test's life.
    fn set(&mut self, key: &str, value: impl Into<std::ffi::OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::set_var(key, value.into()) };
    }

    /// The remote host's blut: a wrapper that pins the remote's own state
    /// directories and `broker.toml`, then re-executes this binary as
    /// `node_child` with its arguments.
    fn write_remote_blut(&self) {
        use std::os::unix::fs::PermissionsExt;
        let remote = self.side("remote");
        std::fs::create_dir_all(remote.join("home")).unwrap();
        let mut script = String::from("#!/bin/sh\n");
        for var in STATE_VARS {
            let value = remote.join(var.to_ascii_lowercase());
            script.push_str(&format!(
                "{var}={}; export {var}\n",
                quote(value.to_str().unwrap())
            ));
        }
        for (var, value) in [
            ("BLUT_BROKER_CONFIG", remote.join("broker.toml")),
            ("BLUT_ADMISSION_READINGS", remote.join("readings.json")),
        ] {
            script.push_str(&format!(
                "{var}={}; export {var}\n",
                quote(value.to_str().unwrap())
            ));
        }
        let exe = std::env::current_exe().unwrap();
        script.push_str(&format!(
            "{ARGS_ENV}=\"$*\" exec {} node_child --exact --ignored --nocapture --test-threads=1\n",
            quote(exe.to_str().unwrap())
        ));
        let path = self.path().join("remote-blut.sh");
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// Give the remote host a `broker.toml` whose one rule holds every node:
    /// free RAM reads 4 GiB and the rule wants 12.
    fn remote_holds(&self) {
        let remote = self.side("remote");
        std::fs::write(
            remote.join("broker.toml"),
            "[[rules]]\nname = \"free_ram\"\nmetric = \"ram_available_gib\"\ncmp = \">=\"\n\
             limit = 12\nreason = \"a node must reach its memory cap\"\n",
        )
        .unwrap();
        std::fs::write(remote.join("readings.json"), r#"{"ram_available_gib": 4}"#).unwrap();
    }

    /// A fresh work directory holding `<name>.toml` with `body`.
    fn dag(&self, name: &str, body: &str) -> PathBuf {
        let work = self.path().join(format!("work-{name}"));
        std::fs::create_dir_all(&work).unwrap();
        let file = work.join(format!("{name}.toml"));
        std::fs::write(&file, body).unwrap();
        file
    }

    /// Every job directory under `side`'s jobs directory.
    fn jobs(&self, side: &str) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(self.side(side).join("lamu_train_jobs_dir")) else {
            return Vec::new();
        };
        let mut jobs: Vec<PathBuf> = entries
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        jobs.sort();
        jobs
    }

    /// The one job the submitter ran.
    fn job(&self) -> PathBuf {
        let jobs = self.jobs("local");
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        jobs.into_iter().next().unwrap()
    }

    /// Run `f` with the state variables pointing at `side`'s directories,
    /// then at the submitter's again.
    fn on_side<T>(&self, side: &str, f: impl FnOnce() -> T) -> T {
        let point = |side: &str| {
            let root = self.side(side);
            for var in STATE_VARS {
                // SAFETY: TEST_LOCK, held by the sandbox, serializes every
                // env mutation in this binary.
                unsafe { std::env::set_var(var, root.join(var.to_ascii_lowercase())) };
            }
        };
        point(side);
        let out = f();
        point("local");
        out
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

/// `path` as a TOML basic string.
fn toml_string(path: &Path) -> String {
    toml::Value::String(path.to_str().unwrap().to_string()).to_string()
}

async fn run_file(file: &Path, extra: &[&str]) -> anyhow::Result<()> {
    let mut argv = vec!["blut", "run", file.to_str().unwrap()];
    argv.extend_from_slice(extra);
    tokio::time::timeout(
        std::time::Duration::from_secs(120),
        blut::cli::run_from(Catalog::new(), argv),
    )
    .await
    .expect("blut run ends")
}

/// Every line of the job's status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn of_kind<'a>(lines: &'a [serde_json::Value], kind: &str) -> Vec<&'a serde_json::Value> {
    lines.iter().filter(|line| line["kind"] == kind).collect()
}

const TWO_NODES: &str = r#"version = 1

[[node]]
id = "remote"
sh = "echo remote > remote.txt"
launch = "ssh:fake"

[[node]]
id = "local"
sh = "cat remote.txt > local.txt"
after = ["remote"]
"#;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_launched_on_an_ssh_host_runs_there_and_reports_its_host() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag("two", TWO_NODES);
    // Only an Open launch leaves the box: it reads its work directory and
    // the checkout it is launched from (its project label), both declared
    // open.
    support::custody::declare_open_roots(
        sandbox.path(),
        &[file.parent().unwrap(), support::custody::checkout()],
    );
    // The remote host judges the node by its own stores (R1.2,
    // docs/EXPORT_BOUNDARY.md §4.3): the work directory its command writes
    // in is declared open there too.
    sandbox.on_side("remote", || {
        support::custody::declare_open_roots(sandbox.path(), &[file.parent().unwrap()]);
    });
    let result = run_file(&file, &[]).await;
    let job = sandbox.job();
    assert!(
        result.is_ok(),
        "{result:?}; status: {:?}",
        std::fs::read_to_string(job.join("status.jsonl"))
    );

    // The remote node wrote its file (same filesystem here), and the local
    // node after it read it.
    let work = file.parent().unwrap();
    assert_eq!(
        std::fs::read_to_string(work.join("local.txt")).unwrap(),
        "remote\n"
    );

    // It ran through `node-exec` on the "remote host", in a job directory of
    // its own there.
    let job_id = job.file_name().unwrap().to_str().unwrap().to_string();
    let remote_jobs = sandbox.jobs("remote");
    assert_eq!(
        remote_jobs,
        vec![
            sandbox
                .side("remote")
                .join("lamu_train_jobs_dir")
                .join(format!("{job_id}.n0"))
        ]
    );
    assert!(remote_jobs[0].join("status.jsonl").is_file());

    let lines = status_lines(&job);
    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed.len(), 1, "{placed:?}");
    assert_eq!(placed[0]["node_idx"], 0);
    assert_eq!(placed[0]["target"], "ssh");
    assert_eq!(placed[0]["host"], "fake");

    let graph = blut::framework::graph::graph_snapshot(&job_id).unwrap();
    assert_eq!(graph.nodes[0].host.as_deref(), Some("fake"));
    assert_eq!(graph.nodes[1].host, None, "the local node has no host");
    for node in &graph.nodes {
        assert_eq!(
            node.status,
            blut::framework::graph::NodeStatus::Done,
            "{node:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_its_host_holds_is_held_here_and_not_admitted_within_wait() {
    let sandbox = Sandbox::new();
    sandbox.remote_holds();
    let file = sandbox.dag("held", TWO_NODES);
    // Only an Open launch is placed on another host (see above).
    support::custody::declare_open_roots(
        sandbox.path(),
        &[file.parent().unwrap(), support::custody::checkout()],
    );
    let result = run_file(&file, &["--wait", "0"]).await;
    let err = result.expect_err("not admitted");
    assert_eq!(blut::cli::exit_code_of(&err), 75, "{err:#}");

    let job = sandbox.job();
    let lines = status_lines(&job);
    let held = of_kind(&lines, "stage_held");
    assert_eq!(held.len(), 1, "{lines:?}");
    let hold = &held[0]["hold"][0];
    assert_eq!(hold["kind"], "host");
    assert_eq!(hold["host"], "fake");
    assert_eq!(hold["rule"], "free_ram", "the remote rule");
    assert!(of_kind(&lines, "stage_placed").is_empty());
    assert!(
        sandbox.jobs("remote").is_empty(),
        "nothing ran on the remote host"
    );
    assert!(!file.parent().unwrap().join("remote.txt").exists());
}
