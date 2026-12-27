// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `GET /api/queue` (#145, P145-ui) over the engine's queue fixtures
//! (tests/fixtures/queue at the repository root): the fixture jobs, the
//! fixture admission dir and broker.toml, copied into a temp dir. Every state
//! directory is pointed there, and the ledger entries are kept live by holding
//! their `.lock` files, as the engine's own queue tests do.
//!
//! The handler serves the queue as an export shows it
//! (docs/EXPORT_BOUNDARY.md §8, `QueueCloud`): the admitted jobs, typed. A
//! fifth job, a copy of the running one whose tenant is restricted, holds a
//! pool slot and waits ahead of every other node; job A's ticket is also
//! held by a fair cap that names a restricted project and by dependencies on
//! the restricted job and on job B. None of the restricted job, its slot,
//! its place in the order, the project or the rules' text may appear.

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

const JOB_A: &str = "20261201-100000-000000001";
const JOB_B: &str = "20261201-100500-000000002";
const JOB_C: &str = "20261201-101000-000000003";
const JOB_D: &str = "20261130-090000-000000004";
/// A copy of job B under a restricted tenant, submitted a second after it, so
/// that the two share every id prefix down to `20261201-10050`.
const RESTRICTED: &str = "20261201-100501-000000005";
/// A copy of the finished job D under a restricted tenant: one more past
/// run of D's workload in the duration history.
const RESTRICTED_DONE: &str = "20261130-090001-000000006";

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
    /// World A: the fixtures and everything [`plant`] adds.
    fn new() -> Self {
        Self::world(true)
    }

    /// The fixtures with job A's planted holds, and with `restricted` the
    /// restricted jobs, their lease and their ticket too (world A); without
    /// it, the open-only world Ø.
    fn world(restricted: bool) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        copy_tree(&fixtures().join("jobs"), &root.join("jobs"));
        copy_tree(&fixtures().join("admission"), &root.join("admission"));
        std::fs::copy(fixtures().join("broker.toml"), root.join("broker.toml")).unwrap();
        if restricted {
            for (job, copy) in [(JOB_B, RESTRICTED), (JOB_D, RESTRICTED_DONE)] {
                let to = root.join("jobs").join(copy);
                copy_tree(&root.join("jobs").join(job), &to);
                std::fs::write(to.join("tenant"), "clinical/prod").unwrap();
            }
            plant_restricted(root);
        }
        // The open jobs' launches wrote their v2 custody records
        // (docs/EXPORT_BOUNDARY.md §6.2); the restricted copies have none.
        std::fs::create_dir_all(root.join("data")).unwrap();
        let lineage = blut::lineage_db::LineageDb::open_at(root.join("data/lineage.db")).unwrap();
        for job in [JOB_A, JOB_B, JOB_C, JOB_D] {
            lineage
                .record_open_custody(&root.join("jobs").join(job))
                .unwrap();
        }
        plant_holds(root);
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
        let entry_locks = hold_entry_locks(&root.join("admission"), if restricted { 5 } else { 3 });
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
fn hold_entry_locks(admission: &Path, entries: usize) -> Vec<File> {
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
    assert_eq!(held.len(), entries, "the tickets and leases planted");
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

/// Plant what an export must not show: the restricted job's lease on the
/// licence pool and its ticket ahead of every waiting node.
fn plant_restricted(root: &Path) {
    let admission = root.join("admission");
    let lease = admission.join("leases").join("1796119501500-4243-0.json");
    let mut restricted: Value = serde_json::from_slice(&std::fs::read(&lease).unwrap()).unwrap();
    restricted["job_id"] = RESTRICTED.into();
    restricted["pid"] = 4244.into();
    restricted["lease_id"] = "1796119501600-4244-0".into();
    restricted["label"] = "ward 7 sweep".into();
    std::fs::write(
        admission.join("leases").join("1796119501600-4244-0.json"),
        serde_json::to_vec_pretty(&restricted).unwrap(),
    )
    .unwrap();

    let tickets = admission.join("tickets");
    let ticket_a = tickets.join("1796119205000-20261201-100000-000000001-1.json");
    let mut ahead: Value = serde_json::from_slice(&std::fs::read(&ticket_a).unwrap()).unwrap();
    ahead["job_id"] = RESTRICTED.into();
    ahead["pid"] = 4244.into();
    ahead["enqueued_ms"] = 1796119200000u64.into();
    ahead["holds"] = Value::Array(Vec::new());
    std::fs::write(
        tickets.join(format!("1796119200000-{RESTRICTED}-1.json")),
        serde_json::to_vec_pretty(&ahead).unwrap(),
    )
    .unwrap();
}

/// Job A's holds, in its status stream, beside the fixture's rule over the
/// largest GPU process (an older line that states no number as the host's
/// own): a fair cap that names a restricted project, dependencies on the
/// restricted job and on job B, a capacity and a presence cap whose
/// readings sum every live lease (the restricted job's included), a remote
/// host's fair cap relabelled `host`, this host's free RAM, and a p2p
/// worker's free RAM, which keeps its kind.
fn plant_holds(root: &Path) {
    // Job A's node 1 is held, by its status stream's `stage_held` line.
    let status = root.join("jobs").join(JOB_A).join("status.jsonl");
    let text = std::fs::read_to_string(&status).unwrap();
    let mut lines = Vec::new();
    for line in text.lines() {
        let mut value: Value = serde_json::from_str(line).unwrap();
        if value["kind"] == "stage_held" {
            let holds = value["hold"].as_array_mut().unwrap();
            holds.push(serde_json::json!({
                "rule": "fair.cap",
                "kind": "queue",
                "resource": "gpu",
                "current": 75.0,
                "limit": 50.0,
                "cmp": "<",
                "unit": "%",
                "reason": "project clinical-ward7 holds 75% of gpu in class ci; this project waits",
            }));
            for job in [RESTRICTED, JOB_B] {
                holds.push(serde_json::json!({
                    "rule": format!("after:{job}"),
                    "kind": "dependency",
                    "resource": "job",
                    "cmp": "",
                    "unit": "",
                    "reason": format!("waits for job {job} (running)"),
                }));
            }
            holds.push(serde_json::json!({
                "rule": "capacity.gpu",
                "kind": "capacity",
                "resource": "gpu",
                "current": 2.0,
                "limit": 2.0,
                "cmp": "<=",
                "unit": "",
                "reason": "needs 1",
                "numbers": "cap",
            }));
            holds.push(serde_json::json!({
                "rule": "presence.gpu",
                "kind": "presence",
                "resource": "gpu",
                "current": 3.0,
                "limit": 4.0,
                "cmp": "<=",
                "unit": "",
                "reason": "needs 2; present (live): the desk profile caps batch",
                "numbers": "cap",
            }));
            holds.push(serde_json::json!({
                "rule": "fair.cap",
                "kind": "host",
                "resource": "gpu",
                "current": 75.0,
                "limit": 50.0,
                "cmp": "<",
                "unit": "%",
                "host": "builder-1",
                "reason": "project clinical-ward7 holds 75% of gpu in class ci; this project waits",
                "numbers": "sensor",
            }));
            for host in [None, Some("builder-1")] {
                let mut ram = serde_json::json!({
                    "rule": "free_ram",
                    "kind": "ambient",
                    "resource": "ram",
                    "current": 3.5,
                    "limit": 9.0,
                    "cmp": ">=",
                    "unit": "G",
                    "numbers": "sensor",
                });
                if let Some(host) = host {
                    ram["host"] = host.into();
                }
                holds.push(ram);
            }
        }
        lines.push(serde_json::to_string(&value).unwrap());
    }
    std::fs::write(&status, lines.join("\n") + "\n").unwrap();
}

/// What no answer may hold: the restricted job, the restricted project, a
/// rule's or a reason's text, the names, labels and host of the fixture.
const NEVER: &[&str] = &[
    RESTRICTED,
    "clinical",
    "ward",
    "fair.cap",
    "after:",
    "waits for job",
    "gpu_trainer_resident",
    "train fold",
    "make test",
    "nightly",
    "builder-1",
    "partial",
    "withheld",
];

fn assert_never(body: &str) {
    for needle in NEVER {
        assert!(!body.contains(needle), "`{needle}` leaked:\n{body}");
    }
}

fn job_ids(queue: &Value) -> Vec<String> {
    queue["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|job| job["job"].as_str().unwrap().to_string())
        .collect()
}

fn node<'a>(queue: &'a Value, job: &str, idx: u64) -> &'a Value {
    queue["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["job"] == job)
        .and_then(|j| {
            j["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .find(|n| n["idx"] == idx)
        })
        .unwrap_or_else(|| panic!("{job} node {idx} in {queue}"))
}

#[tokio::test]
async fn the_queue_is_the_admitted_jobs_typed() {
    let _sb = Sandbox::new();
    // The control: the engine's own snapshot has the restricted job.
    #[allow(clippy::disallowed_methods)] // the control reads the local view
    let engine = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new().with_all(true))
        .expect("the fixture queue reads");
    assert!(engine.jobs.iter().any(|job| job.job_id == RESTRICTED));

    let (status, body) = get("/api/queue?all=true").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(served["schema"], "blut.queue-cloud/v1");
    assert_eq!(job_ids(&served), [JOB_A, JOB_B, JOB_C, JOB_D]);
    assert_never(&body);
    let b0 = node(&served, JOB_B, 0);
    assert_eq!(b0["state"], "running");
    assert_eq!(b0["needs"]["cpu_millis"], 2000, "{b0}");
}

/// EMIT-2: the finished jobs `all=true` adds are the last ones the boundary
/// admits. The engine windowed the last 20 finished jobs first and the web
/// dropped the withheld ones after: 20 restricted jobs finishing after job
/// D pushed it out of the answer, and how many fewer than 20 finished jobs
/// were shown counted the withheld ones among the recent. A withheld job
/// now takes no place in the window: the answer is world Ø's.
#[tokio::test]
async fn the_finished_jobs_shown_are_the_last_admitted_ones() {
    let sb = Sandbox::new();
    // 20 restricted copies of the finished job D, each finished after it:
    // copied from the fixture, so with no custody record of their own.
    for n in 0..blut::queue::FINISHED_JOBS_SHOWN {
        let to = sb.jobs().join(format!("20261130-0902{n:02}-0000002{n:02}"));
        copy_tree(&fixtures().join("jobs").join(JOB_D), &to);
        std::fs::write(to.join("tenant"), "clinical/prod").unwrap();
    }
    // The control: the host's own window of the last 20 finished jobs holds
    // only the restricted copies.
    #[allow(clippy::disallowed_methods)] // the control reads the local view
    let engine = blut::queue::snapshot_with(
        blut::queue::SnapshotOptions::new()
            .with_all(true)
            .without_history_ingest(),
    )
    .expect("the fixture queue reads");
    assert!(
        !engine.jobs.iter().any(|job| job.job_id == JOB_D),
        "the control: job D is out of the host's window"
    );

    let (status, body) = get("/api/queue?all=true").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_never(&body);
    assert!(!body.contains("20261130-0902"), "{body}");
    let served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(job_ids(&served), [JOB_A, JOB_B, JOB_C, JOB_D]);
    let (status, text) = get("/api/queue?all=true&format=text").await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(text.contains(JOB_D), "{text}");
}

/// X18, E1, X21: a fair cap that names a restricted project and a
/// dependency on a withheld job leave as their kind and resource only; a
/// dependency on a shown job names it; the text frame is drawn from that
/// value. AL-W1, AL-W2: a number leaves only when its hold states it is
/// this host's own: a rule over the largest GPU process (perhaps a withheld
/// job's) states none and leaves neither, a capacity or presence cap
/// leaves neither its reading, a sum over every live lease, nor its limit,
/// which beside the jobs shown counts the withheld ones' use (R2.7), this
/// host's free RAM leaves both, and a hold another host took (relabelled
/// `host`, or a p2p worker's that keeps its kind) leaves neither, whatever
/// it states.
#[tokio::test]
async fn queue_holds_are_typed_and_name_no_rival_project() {
    let _sb = Sandbox::new();
    let (status, body) = get("/api/queue").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_never(&body);
    let served: Value = serde_json::from_str(&body).unwrap();
    let held = node(&served, JOB_A, 1)["held_by"].clone();
    assert_eq!(
        held,
        serde_json::json!([
            {"kind": "ambient", "unit": "MiB"},
            {"kind": "queue", "resource": "gpu", "unit": "%"},
            {"kind": "dependency", "resource": "job", "waits": "waits for an earlier job"},
            {"kind": "dependency", "resource": "job", "after": JOB_B},
            {"kind": "capacity", "resource": "gpu"},
            {"kind": "presence", "resource": "gpu"},
            {"kind": "host", "resource": "gpu", "unit": "%"},
            {"kind": "ambient", "resource": "ram", "current": 3.5, "cmp": ">=", "limit": 9.0, "unit": "G"},
            {"kind": "ambient", "resource": "ram", "unit": "G"},
        ]),
        "{body}"
    );

    let (status, text) = get("/api/queue?format=text").await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_never(&text);
    assert!(text.starts_with("blut queue\n"), "{text}");
    for needle in [
        "HELD BY",
        "ambient; queue gpu; dependency job (waits for an earlier job); dependency job after",
        blut::queue::render::FOOTER,
        JOB_A,
        JOB_C,
    ] {
        assert!(text.contains(needle), "`{needle}` is in\n{text}");
    }
    assert!(!text.contains(JOB_D), "a finished job needs all=true");
}

/// G11: a pool's `used` counts the slots of the jobs shown, a position
/// ranks among the waiting nodes shown, and no list says what was left
/// out. R2.7: its capacity does not leave, since beside `used` and a pool
/// hold it counts the slots withheld jobs hold.
#[tokio::test]
async fn pool_used_counts_shown_jobs_only() {
    let _sb = Sandbox::new();
    // The control: the host's own count holds the restricted job's slot.
    #[allow(clippy::disallowed_methods)]
    let engine = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new())
        .expect("the fixture queue reads");
    let licence = engine.pools.iter().find(|p| p.name == "licence").unwrap();
    assert_eq!(licence.used, 2, "the control: two leases hold the licence");

    let (status, body) = get("/api/queue").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_never(&body);
    let served: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        served["pools"],
        serde_json::json!([{"name": "licence", "used": 1}])
    );
    assert_eq!(node(&served, JOB_A, 1)["position"], 1, "{body}");
    assert_eq!(node(&served, JOB_C, 1)["position"], 2, "{body}");
    let keys: Vec<&String> = served.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["jobs", "pools", "schema"], "{body}");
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
    assert_eq!(body, r#"{"error":"no such job"}"#);

    // The restricted job is the only one under this prefix, so for the web it
    // names nothing.
    let (status, body) = get("/api/queue?job=20261201-100501").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    // Job B is the only admitted job under this prefix, which the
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

/// `value` without its `elapsed_ms` members, which read the clock.
fn without_elapsed(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("elapsed_ms");
            map.values_mut().for_each(without_elapsed);
        }
        Value::Array(items) => items.iter_mut().for_each(without_elapsed),
        _ => {}
    }
}

/// `text`, a queue's text frame, without the elapsed time that ends a row
/// (`12s`, `3m04s`, `2h05m`, `23d02h`), which reads the clock.
fn text_without_elapsed(text: &str) -> String {
    let elapsed = |token: &str| {
        let digits = token.trim_start_matches(|c: char| c.is_ascii_digit());
        digits.len() < token.len()
            && ["s", "m", "h", "d"].iter().any(|unit| {
                digits.strip_prefix(unit).is_some_and(|rest| {
                    rest.is_empty() || rest.chars().all(|c| c.is_ascii_alphanumeric())
                })
            })
    };
    text.lines()
        .map(|line| match line.rsplit_once(' ') {
            Some((row, last)) if elapsed(last) => row.trim_end().to_string(),
            _ => line.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// G11: the queue answers world A (a restricted job running ahead,
/// holding a pool slot and a lease, and a restricted job that finished,
/// one more past run of a shown workload) as it answers the open-only
/// world Ø: no estimate, count or reading draws on what is withheld. The
/// clock's own `elapsed_ms` aside, the two answers are the same bytes, as
/// JSON and as the text frame.
#[tokio::test]
async fn the_queue_answers_as_if_the_withheld_jobs_were_not_there() {
    let answer = |restricted: bool| async move {
        let sb = Sandbox::world(restricted);
        let (status, body) = get("/api/queue?all=true").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, text) = get("/api/queue?all=true&format=text").await;
        assert_eq!(status, StatusCode::OK, "{text}");
        drop(sb);
        let mut served: Value = serde_json::from_str(&body).unwrap();
        without_elapsed(&mut served);
        (served, body, text)
    };
    let (empty, _, empty_text) = answer(false).await;
    let (a, body, text) = answer(true).await;
    assert_never(&body);
    assert_never(&text);
    assert!(!body.contains("estimate"), "{body}");
    assert_eq!(
        serde_json::to_string(&a).unwrap(),
        serde_json::to_string(&empty).unwrap(),
        "world A differs from world Ø"
    );
    assert_eq!(
        text_without_elapsed(&text),
        text_without_elapsed(&empty_text),
        "world A's text frame differs from world Ø's"
    );
    assert!(empty_text.contains("JOB"), "{empty_text}");
}
