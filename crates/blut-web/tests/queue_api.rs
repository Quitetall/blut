// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `GET /api/queue` (#145, P145-ui) over the engine's queue fixtures
//! (tests/fixtures/queue at the repository root): the fixture jobs, the
//! fixture admission dir and broker.toml, copied into a temp dir. Every state
//! directory is pointed there, and the ledger entries are kept live by holding
//! their `.lock` files, as the engine's own queue tests do.
//!
//! The handler must serve what `blut queue status --json` prints for the same
//! records: the golden tests/fixtures/queue/snapshot.json, up to the time it
//! is read at. A fifth job, a copy of the running one whose tenant is
//! restricted, must never appear (the web is an export surface).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::Value;
use tower::util::ServiceExt;

/// One test at a time: they share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const GOLDEN: &str = include_str!("../../../tests/fixtures/queue/snapshot.json");
const JOB_A: &str = "20261201-100000-000000001";
const JOB_B: &str = "20261201-100500-000000002";
const JOB_C: &str = "20261201-101000-000000003";
const JOB_D: &str = "20261130-090000-000000004";
/// A copy of job B under a restricted tenant, submitted a second after it, so
/// that the two share every id prefix down to `20261201-10050`.
const RESTRICTED: &str = "20261201-100501-000000005";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/queue")
}

/// Holds the test lock and the ledger entries' locks, and points every state
/// directory at a copy of the fixtures, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _entry_locks: Vec<File>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        copy_tree(&fixtures().join("jobs"), &root.join("jobs"));
        copy_tree(&fixtures().join("admission"), &root.join("admission"));
        std::fs::copy(fixtures().join("broker.toml"), root.join("broker.toml")).unwrap();
        let restricted = root.join("jobs").join(RESTRICTED);
        copy_tree(&root.join("jobs").join(JOB_B), &restricted);
        std::fs::write(restricted.join("tenant"), "clinical/prod").unwrap();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("BLUT_BOOT_ID", "boot-1".into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises every test in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        let entry_locks = hold_entry_locks(&root.join("admission"));
        Self {
            dir,
            saved,
            _entry_locks: entry_locks,
            _lock: lock,
        }
    }

    fn jobs(&self) -> PathBuf {
        self.dir.path().join("jobs")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: still under TEST_LOCK.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// Lock every ledger entry's `<stem>.lock`, as the live process that filed it
/// would: the ledger counts an entry alive while its lock is held.
fn hold_entry_locks(admission: &Path) -> Vec<File> {
    let mut held = Vec::new();
    for sub in ["tickets", "leases"] {
        for entry in std::fs::read_dir(admission.join(sub)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|x| x == "json") {
                let file = File::options()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(path.with_extension("lock"))
                    .unwrap();
                file.try_lock().expect("the entry lock is free");
                held.push(file);
            }
        }
    }
    assert_eq!(held.len(), 3, "two tickets and a lease");
    held
}

/// Every path under `dir` with its kind, length, modification time and
/// content.
fn tree(dir: &Path) -> BTreeMap<PathBuf, (bool, u64, Option<SystemTime>, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            let meta = std::fs::metadata(&path).unwrap();
            let body = if meta.is_dir() {
                stack.push(path.clone());
                Vec::new()
            } else {
                std::fs::read(&path).unwrap()
            };
            out.insert(
                path.strip_prefix(dir).unwrap().to_path_buf(),
                (meta.is_dir(), meta.len(), meta.modified().ok(), body),
            );
        }
    }
    out
}

fn router() -> axum::Router {
    blut_web::build_router(blut_web::AppState {
        // Loopback dev mode: reads are open.
        tokens: None,
        lineage_path: None,
        cli: PathBuf::from("/bin/false"),
        audit_path: std::env::temp_dir().join("blut-web-queue-api-audit.jsonl"),
        triggers: Arc::new(blut::trigger::TriggerConfig::default()),
    })
}

async fn get(uri: &str) -> (StatusCode, String) {
    let res = router()
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let body = axum::body::to_bytes(res.into_body(), 1 << 22)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// The states whose elapsed time runs on with the clock.
fn running_clock(state: &str) -> bool {
    matches!(state, "running" | "held" | "paused" | "queued")
}

/// `snap` without what depends on when and where it was read: the host, the
/// time, and the elapsed time of a node whose clock still runs (returned, by
/// job and node, so the caller can compare them).
fn normalize(snap: &mut Value) -> BTreeMap<(String, u64), u64> {
    snap["host"] = Value::Null;
    snap["generated_unix_ms"] = Value::Null;
    let mut running = BTreeMap::new();
    for job in snap["jobs"].as_array_mut().unwrap() {
        let id = job["job_id"].as_str().unwrap().to_string();
        for node in job["nodes"].as_array_mut().unwrap() {
            if running_clock(node["state"].as_str().unwrap())
                && let Some(ms) = node["elapsed_ms"].as_u64()
            {
                running.insert((id.clone(), node["idx"].as_u64().unwrap()), ms);
                node["elapsed_ms"] = Value::Null;
            }
        }
    }
    running
}

fn job_ids(snap: &Value) -> Vec<String> {
    snap["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| job["job_id"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn api_queue_serves_the_fixture_snapshot_without_the_restricted_job() {
    let sb = Sandbox::new();
    // The restricted job is in the engine's snapshot, so leaving it out is
    // the web's doing.
    let engine = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new().with_all(true))
        .expect("the fixture queue reads");
    assert!(
        engine.jobs.iter().any(|job| job.job_id == RESTRICTED),
        "the control: the engine shows the restricted job"
    );

    let (status, body) = get("/api/queue?all=true").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(served["schema"], "blut.queue/v1");
    assert_eq!(job_ids(&served), [JOB_A, JOB_B, JOB_C, JOB_D]);

    let mut golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let then = normalize(&mut golden);
    let now = normalize(&mut served);
    assert_eq!(
        served, golden,
        "the served snapshot is the golden one, up to the read time"
    );
    assert_eq!(
        now.keys().collect::<Vec<_>>(),
        then.keys().collect::<Vec<_>>()
    );
    for (node, ms) in &now {
        assert!(
            *ms >= then[node],
            "{node:?}: elapsed {ms} ms now, {} ms in the golden",
            then[node]
        );
    }
    drop(sb);
}

#[tokio::test]
async fn the_text_form_is_the_queue_view_frame() {
    let _sb = Sandbox::new();
    let (status, body) = get("/api/queue?format=text").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.starts_with("blut queue on "), "{body}");
    for needle in [
        "JOB",
        "HELD BY",
        "RESOURCES",
        "held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)",
        "paused #2",
        blut::queue::render::FOOTER,
        JOB_A,
        JOB_C,
    ] {
        assert!(body.contains(needle), "`{needle}` is in\n{body}");
    }
    assert!(!body.contains(JOB_D), "a finished job needs all=true");
    assert!(!body.contains(RESTRICTED), "{body}");
}

#[tokio::test]
async fn one_job_by_id_or_prefix_and_never_a_restricted_one() {
    let _sb = Sandbox::new();
    let (status, body) = get("/api/queue?job=20261201-1000").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(job_ids(&served), [JOB_A]);

    let (status, body) = get(&format!("/api/queue?job={JOB_D}")).await;
    assert_eq!(status, StatusCode::OK, "a finished job by id: {body}");

    let (status, body) = get(&format!("/api/queue?job={RESTRICTED}")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(!body.contains("nightly"), "nothing of it leaks: {body}");

    // The restricted job is the only one under this prefix, so for the web it
    // names nothing.
    let (status, body) = get("/api/queue?job=20261201-100501").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    // Job B is the only exportable job under this prefix, which the
    // restricted job shares: the prefix names job B.
    let (status, body) = get("/api/queue?job=20261201-1005").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(job_ids(&served), [JOB_B]);

    let (status, body) = get("/api/queue?job=20991231").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    let (status, body) = get("/api/queue?job=20261201").await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a prefix of several jobs: {body}"
    );
    assert!(
        !body.contains(RESTRICTED) && !body.contains(JOB_A),
        "an ambiguous prefix lists no ids: {body}"
    );
}

#[tokio::test]
async fn reading_leaves_the_jobs_tree_unchanged() {
    let sb = Sandbox::new();
    let before = tree(&sb.jobs());
    for uri in [
        "/api/queue",
        "/api/queue?all=true",
        "/api/queue?format=text",
        "/api/queue?job=20261201-1005",
        "/queue",
    ] {
        let (status, body) = get(uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {body}");
    }
    assert!(tree(&sb.jobs()) == before, "a GET changed the jobs tree");
}
