// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Node slices fail closed, through the public API (#138; docs/GENERAL_RUNNER.md
//! section 2): `LocalSystemd::spawn_contained_with` inside `jobs::in_node`
//! refuses a node whose scope carries a slice on every containment backend
//! but `systemd`, before anything is spawned, with an error naming the node,
//! its class and the slice. A node with needs and no slice runs on any
//! backend.
//!
//! The needs-to-caps table itself (`containment::node_caps`, crate-private)
//! is pinned in-crate for every backend kind, `cgroup2` included; this file
//! does not select `cgroup2`, whose probe creates directories in the host's
//! cgroup tree. The `systemd` side (the unit lands in its slice) is the live
//! part of `systemd_containment.rs`.

use std::ffi::OsString;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use blut::config::launcher::{LocalSystemd, SpawnRequest};
use blut::jobs::NodeScope;
use blut_types::admission::QueueClass;

/// One test at a time: the cases set `BLUT_CONTAINMENT`.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock, selects the containment backend `kind` and points every
/// BLUT state directory into a temp dir, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new(kind: &str) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let set: Vec<(&'static str, OsString)> = vec![
            ("BLUT_CONTAINMENT", kind.into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
        ];
        let mut saved: Vec<(&'static str, Option<OsString>)> = set
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        saved.push(("BLUT_NO_CONTAIN", std::env::var_os("BLUT_NO_CONTAIN")));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
        unsafe {
            std::env::remove_var("BLUT_NO_CONTAIN");
            for (key, value) in set {
                std::env::set_var(key, value);
            }
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    /// A job directory for the node to run in.
    fn job(&self) -> std::path::PathBuf {
        let job = self.dir.path().join("20261209-000000-000000001");
        std::fs::create_dir_all(&job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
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

/// Spawn `inner` for the node in `scope` and wait for it; the exit code.
async fn run_in_node(
    job: &Path,
    scope: NodeScope,
    inner: &[String],
) -> blut::error::Result<Option<i32>> {
    let launcher = LocalSystemd::default();
    let spawn =
        launcher.spawn_contained_with(SpawnRequest::new("blut-node-caps-test", inner, job), |_| {});
    let mut child = blut::jobs::in_node(job.to_path_buf(), scope, spawn).await?;
    let status = tokio::time::timeout(Duration::from_secs(60), child.wait())
        .await
        .expect("exited within 60 s")?;
    Ok(status.code())
}

/// A program that does not exist: had the node been spawned, the error would
/// be a missing program, not the refusal.
fn never_spawned() -> Vec<String> {
    vec!["blut-node-caps-no-such-program".to_string()]
}

/// A command that exits 0 on this platform.
fn exits_zero() -> Vec<String> {
    if cfg!(windows) {
        ["cmd", "/C", "exit 0"].map(String::from).to_vec()
    } else {
        ["sh", "-c", "exit 0"].map(String::from).to_vec()
    }
}

async fn assert_refused(kind: &str) {
    let sandbox = Sandbox::new(kind);
    let job = sandbox.job();
    let scope = NodeScope::new(3, QueueClass::Ci)
        .with_slice(Some("ci.slice".into()))
        .with_needs(Some("cpu=1,ram=64M,io=200".parse().unwrap()));
    let err = run_in_node(&job, scope, &never_spawned())
        .await
        .expect_err("a slice-bearing node ran outside systemd");
    assert_eq!(
        err.to_string(),
        format!(
            "node 3: class ci runs in ci.slice, which needs the systemd containment backend; \
             this host selected {kind}. Start a user systemd manager or remove \
             [queue.slices].ci"
        )
    );
    // Batch names its own class.
    let scope = NodeScope::new(0, QueueClass::Batch).with_slice(Some("bulk.slice".into()));
    let err = run_in_node(&job, scope, &never_spawned())
        .await
        .expect_err("a slice-bearing node ran outside systemd")
        .to_string();
    assert!(
        err.starts_with("node 0: class batch runs in bulk.slice")
            && err.ends_with("remove [queue.slices].batch"),
        "{err}"
    );
}

#[tokio::test]
async fn bare_refuses_a_slice_bearing_node() {
    assert_refused("bare").await;
}

#[cfg(unix)]
#[tokio::test]
async fn rlimit_refuses_a_slice_bearing_node() {
    assert_refused("rlimit").await;
}

#[cfg(windows)]
#[tokio::test]
async fn the_job_object_refuses_a_slice_bearing_node() {
    assert_refused("windows-job-object").await;
}

/// No slice: the needs are admission-only on a backend that cannot apply
/// them, and the node runs.
#[tokio::test]
async fn a_node_without_a_slice_runs_on_any_backend() {
    let kinds: &[&str] = if cfg!(unix) {
        &["bare", "rlimit"]
    } else {
        &["bare"]
    };
    for kind in kinds {
        let sandbox = Sandbox::new(kind);
        let job = sandbox.job();
        let scope = NodeScope::new(1, QueueClass::Batch)
            .with_needs(Some("cpu=1,ram=64M,io=200".parse().unwrap()));
        let code = run_in_node(&job, scope, &exits_zero())
            .await
            .unwrap_or_else(|e| panic!("{kind}: {e}"));
        assert_eq!(code, Some(0), "{kind}");
    }
}
