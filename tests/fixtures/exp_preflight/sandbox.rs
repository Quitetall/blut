// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The sandbox of the preflight tests (tests/exp_preflight.rs and
//! tests/exp_script_arm.rs include it with `#[path]`).
//!
//! Every store, the jobs folder and the ledgers are in a temporary folder; the
//! project is tests/fixtures/exp_preflight/digits in a git work tree with an
//! empty virtual environment; the current folder is the project. Jobs run
//! without containment (`BLUT_NO_CONTAIN=1`), on no GPU, with no broker.toml.
//! The scripts use the standard library only.

#![allow(dead_code)]

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use blut::framework::Registry;
use blut_types::experiment::{ExpRecord, PreflightRecord};

/// Serializes every change of the environment and the current folder.
pub static ENV_LOCK: Mutex<()> = Mutex::new(());

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp_preflight")
}

pub struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    cwd: PathBuf,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    pub fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut sandbox = Self {
            dir: tempfile::tempdir().unwrap(),
            saved: Vec::new(),
            cwd: std::env::current_dir().unwrap(),
            _lock: lock,
        };
        let root = sandbox.path();
        for name in ["home", "jobs", "data", "xdg-runtime", "global-cache"] {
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
            ("LAMU_MEMORY_DB", "data/datasets.db"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("BLUT_CHECKPOINTS_DIR", "checkpoints"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("BLUT_ACTOR", Some(OsStr::new("tester")));
        sandbox.set("BLUT_NO_CONTAIN", Some(OsStr::new("1")));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some(OsStr::new("")));
        for key in [
            "BLUT_REMOTE_CACHE",
            "BLUT_KILL_ON_NAN",
            "BLUT_PARENT_LEASE",
            "BLUT_PARENT_JOB",
            "BLUT_SMOKE",
        ] {
            sandbox.set(key, None);
        }

        let project = sandbox.project();
        let digits = fixtures().join("digits");
        for rel in [
            "train.py",
            "train_v2.py",
            "score.py",
            "pyproject.toml",
            "data/train.txt",
            "data/test.txt",
        ] {
            copy(&digits.join(rel), &project.join(rel));
        }
        copy(&digits.join("gitignore"), &project.join(".gitignore"));
        let path = std::env::var_os("PATH").unwrap_or_default();
        let git = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&project)
            .env_clear()
            .env("PATH", &path)
            .env("HOME", root.join("home"))
            .status()
            .unwrap();
        assert!(git.success());
        let python3 = which::which("python3").expect("python3 on PATH");
        let venv = Command::new(python3)
            .args(["-m", "venv", "--without-pip"])
            .arg(project.join(".venv"))
            .status()
            .unwrap();
        assert!(venv.success());
        std::env::set_current_dir(&project).unwrap();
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

    pub fn path(&self) -> PathBuf {
        self.dir.path().canonicalize().unwrap()
    }

    pub fn project(&self) -> PathBuf {
        self.path().join("digits")
    }

    /// Replace the project's `rel` with the variant `variant`.
    pub fn use_variant(&self, variant: &str, rel: &str) {
        copy(
            &fixtures().join("variants").join(variant),
            &self.project().join(rel),
        );
    }

    /// The experiment ledger.
    pub fn ledger(&self) -> PathBuf {
        self.path().join("data/exp-ledger.jsonl")
    }

    pub fn records(&self) -> Vec<ExpRecord> {
        blut::exp::ledger::ExpLedger::at(self.ledger())
            .read()
            .unwrap()
            .records
    }

    /// Every preflight on record, oldest first.
    pub fn preflights(&self) -> Vec<PreflightRecord> {
        self.records()
            .into_iter()
            .filter_map(|r| match r {
                ExpRecord::PreflightRecorded(p) => Some(p.record),
                _ => None,
            })
            .collect()
    }

    /// The newest preflight on record.
    pub fn last_preflight(&self) -> PreflightRecord {
        self.preflights().pop().expect("a preflight was recorded")
    }

    /// `exp init NAME --script SCRIPT --score SCORE --metric accuracy:…`.
    pub async fn init(&self, name: &str, script: &str, score: &str) {
        let dir = self.project().join("experiments").join(name);
        let dir_text = dir.display().to_string();
        let (code, error) = blut(&[
            "exp",
            "init",
            name,
            "--dir",
            &dir_text,
            "--script",
            script,
            "--score",
            score,
            "--metric",
            "accuracy:higher:0.002",
        ])
        .await;
        assert_eq!(code, 0, "exp init {name}: {error}");
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.cwd);
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        // The snapshot store is read-only; make it removable.
        let _ = Command::new("chmod")
            .args(["-R", "u+w"])
            .arg(self.dir.path())
            .status();
    }
}

pub fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    std::fs::copy(from, to).unwrap();
}

/// `blut <args>` in this process; the exit code and the error.
pub async fn blut(args: &[&str]) -> (i32, String) {
    let argv: Vec<OsString> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(OsString::from)
        .collect();
    match blut::cli::run_from(Registry::new(), argv).await {
        Ok(()) => (0, String::new()),
        Err(error) => (blut::cli::exit_code_of(&error), format!("{error:#}")),
    }
}

/// The codes of `record`'s findings.
pub fn codes(record: &PreflightRecord) -> Vec<String> {
    record.findings.iter().map(|f| f.code.clone()).collect()
}
