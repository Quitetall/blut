// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-launch (BLUT 0.4): what the launch seams change for a launch
//! started from the command line, through `blut::cli::run_from`.
//!
//! - every launch tells its processes which run they are (`BLUT_RUN_UID`,
//!   `BLUT_JOB_ID`, `BLUT_JOB_DIR`);
//! - `--wait unlimited` is accepted and recorded in `launch.json`, and a
//!   launch without it records what it did before.
//!
//! The trial and preflight seams, which are `pub(crate)`, are tested beside
//! their code (src/exp/unit/launch_seam_tests.rs).
#![cfg(unix)]

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value;

/// One test at a time: the cases share the process environment.
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for name in ["home", "jobs", "data", "work", "xdg-runtime"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("BLUT_NO_CONTAIN", Some(OsStr::new("1")));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some(OsStr::new("")));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox
    }

    fn set(&mut self, key: &'static str, value: Option<&OsStr>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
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

    fn work(&self) -> PathBuf {
        self.path().join("work")
    }

    /// Write a one-node DAG file running `script` and return its path.
    fn dag(&self, name: &str, script: &str) -> PathBuf {
        std::fs::write(self.work().join(format!("{name}.sh")), script).unwrap();
        let dag = self.work().join(format!("{name}.toml"));
        std::fs::write(
            &dag,
            format!("version = 1\n\n[[node]]\nid = \"{name}\"\nrun = [\"sh\", \"{name}.sh\"]\n"),
        )
        .unwrap();
        dag
    }

    /// The ids of the jobs launched so far.
    fn jobs(&self) -> Vec<String> {
        let mut jobs: Vec<String> = std::fs::read_dir(self.path().join("jobs"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_dir())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        jobs.sort();
        jobs
    }

    fn launch_json(&self, job: &str) -> Value {
        let path = self.path().join("jobs").join(job).join("launch.json");
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

async fn blut(args: &[&OsStr]) -> anyhow::Result<()> {
    let argv: Vec<OsString> = std::iter::once(OsString::from("blut"))
        .chain(args.iter().map(|arg| arg.to_os_string()))
        .collect();
    blut::cli::run_from(blut::framework::Registry::new(), argv).await
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn every_launch_tells_its_commands_which_run_they_are() {
    let sandbox = Sandbox::new();
    let dag = sandbox.dag(
        "show",
        "printf '%s|%s|%s' \"${BLUT_RUN_UID-unset}\" \"${BLUT_JOB_ID-unset}\" \
         \"${BLUT_JOB_DIR-unset}\" > show.txt\n",
    );
    blut(&[OsStr::new("run"), dag.as_os_str()]).await.unwrap();
    let jobs = sandbox.jobs();
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let job = &jobs[0];
    let shown = std::fs::read_to_string(sandbox.work().join("show.txt")).unwrap();
    let job_dir = sandbox.path().join("jobs").join(job);
    assert_eq!(shown, format!("{job}|{job}|{}", job_dir.display()));
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn wait_unlimited_is_recorded_and_a_launch_without_it_is_as_before() {
    let sandbox = Sandbox::new();
    let dag = sandbox.dag("ok", "true\n");
    let run = |wait: Option<&'static str>| {
        let mut args = vec![
            OsString::from("run"),
            dag.clone().into_os_string(),
            "--class".into(),
            "batch".into(),
        ];
        if let Some(wait) = wait {
            args.extend(["--wait".into(), wait.into()]);
        }
        async move {
            let args: Vec<&OsStr> = args.iter().map(OsString::as_os_str).collect();
            blut(&args).await
        }
    };

    run(None).await.unwrap();
    run(Some("unlimited")).await.unwrap();
    let jobs = sandbox.jobs();
    assert_eq!(jobs.len(), 2, "{jobs:?}");

    let before = sandbox.launch_json(&jobs[0]);
    assert_eq!(before["wait_secs"], serde_json::json!(21600.0), "{before}");
    assert!(before.get("wait_unlimited").is_none(), "{before}");
    let keys: Vec<&str> = before
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let known = [
        "schema",
        "class",
        "wait_secs",
        "failure_policy",
        "code_identity",
        "binary",
        "boot_id",
        "host",
        "ticket",
    ];
    assert!(
        keys.iter().all(|key| known.contains(key)),
        "only the keys a launch wrote before: {keys:?}"
    );

    let unlimited = sandbox.launch_json(&jobs[1]);
    assert_eq!(
        unlimited["wait_unlimited"],
        serde_json::json!(true),
        "{unlimited}"
    );
    assert!(unlimited.get("wait_secs").is_none(), "{unlimited}");

    let bad = run(Some("forever")).await.unwrap_err();
    assert!(format!("{bad:#}").contains("--wait forever"), "{bad:#}");
}
