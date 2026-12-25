// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running a plan from the GUI (docs/GUI.md §4, package gui-run), against a
//! fake CLI: `POST /api/plan/run` copies the checked version to a snapshot
//! and runs `<cli> plan run SNAPSHOT --json --tenant default` detached (or
//! `--dry-run`, waited for), and `GET /api/plan/runs/{launch}` reports the
//! job id the CLI printed and the exit code its waiter recorded.
//!
//! The CLI is resolved once, at start-up, to its canonical path outside the
//! workspace (docs/GUI.md §2, item 8): a run started from the workspace never
//! picks a `blut` there, whether `--cli` is a relative path, a bare name
//! found through a relative `PATH` entry or a symlink chain retargeted later,
//! and the binary refuses a `--cli` it cannot resolve or that lies in the
//! workspace before it binds anything. The exec bridge starts the same file
//! (without the GUI it starts `--cli` by the name given, as in 0.4).
//! A run finds nothing through a relative search-list entry either, and is
//! handed its snapshot by an absolute path, whatever `--audit` is.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::workspace::sha256_hex;
use blut_web::gui::{GuiConfig, GuiState};
use serde_json::{Value, json};
use tower::util::ServiceExt;

const HEX: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
const HOST: &str = "127.0.0.1:7838";
const PLAN: &str =
    "{\n  \"name\": \"p\",\n  \"nodes\": [],\n  \"edges\": [],\n  \"version\": 1\n}\n";
const JOB: &str = "20261222-000000-7";

/// The fake CLI. It works in the fixture dir, the parent of its working
/// directory (the workspace is `<fixture>/ws`):
///
/// - it writes its argv (one per line) to `argv`, its working directory to
///   `cwd`, its environment to `env`, and its pid and process group to `pid`
///   and `pgid`;
/// - `plan run SNAPSHOT --dry-run` prints what a dry run prints, waits while
///   `dry-hold` is there (20 s at most), and exits with the code in
///   `dry-exit` (default 0);
/// - `plan run SNAPSHOT --json` refuses as the CLI refuses a launch that is
///   not Open (its `custody: restricted` line, exit 77) when `refuse` is
///   there; else it prints `custody: open` and `job    <id>` on stderr,
///   waits for `release` (20 s at most), copies the snapshot it was given
///   to `snapshot-seen`, prints the `blut.run-result/v1` line and exits
///   with the code in `exit-code` (default 0).
const FAKE_CLI: &str = r#"#!/bin/sh
fx=$(cd .. && pwd)
for a in "$@"; do printf '%s\n' "$a"; done > "$fx/argv.tmp"
mv "$fx/argv.tmp" "$fx/argv"
pwd > "$fx/cwd"
env > "$fx/env"
echo $$ > "$fx/pid"
if [ -r /proc/$$/stat ]; then cut -d' ' -f5 /proc/$$/stat > "$fx/pgid"; fi
if [ "$4" = "--dry-run" ]; then
  echo "would launch p  (0 node(s), fingerprint abc)  — nothing was run"
  i=0
  while [ -e "$fx/dry-hold" ] && [ "$i" -lt 400 ]; do sleep 0.05; i=$((i+1)); done
  exit "$(cat "$fx/dry-exit" 2>/dev/null || echo 0)"
fi
if [ -e "$fx/refuse" ]; then
  echo "custody: restricted (unknown-path; blut export why 20261222-000000-7)" >&2
  exit 77
fi
echo "custody: open" >&2
echo "recipe p" >&2
echo "job    20261222-000000-7" >&2
i=0
while [ ! -e "$fx/release" ] && [ "$i" -lt 400 ]; do sleep 0.05; i=$((i+1)); done
cp "$3" "$fx/snapshot-seen"
echo '{"schema":"blut.run-result/v1","job_id":"20261222-000000-7","state":"done"}'
exit "$(cat "$fx/exit-code" 2>/dev/null || echo 0)"
"#;

/// Write `text` to `path` as an executable (0755), into place by a rename:
/// an executable written while another thread forks can fail to start
/// (ETXTBSY).
fn executable(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, text).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::rename(&tmp, path).unwrap();
}

/// A job of [`stores`] that ran in a clinical tenant: the export boundary
/// withholds it.
const CLINICAL_JOB: &str = "20261222-000000-000000008";

/// The stores the export boundary reads in this test binary: a data
/// directory of its own (a run's launch and status are judged on the
/// boundary over this host's stores), set before any test starts a GUI.
/// Its jobs carry the tenant marker every launch writes: [`JOB`] and the
/// one an earlier server's launch names in `default`, [`CLINICAL_JOB`] in a
/// clinical tenant. Its dataset registry holds one clinical record, at
/// [`clinical_path`].
fn stores() -> &'static Path {
    static STORES: OnceLock<PathBuf> = OnceLock::new();
    STORES.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gui-run-stores-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (job, tenant) in [
            (JOB, "default"),
            ("20261222-000000-9", "default"),
            (CLINICAL_JOB, "clinical/icu"),
        ] {
            let job_dir = dir.join("train-jobs").join(job);
            std::fs::create_dir_all(&job_dir).unwrap();
            std::fs::write(job_dir.join("tenant"), tenant).unwrap();
        }
        // The `default` jobs' launches wrote their v2 custody records
        // (docs/EXPORT_BOUNDARY.md §6.2); the clinical one is withheld by
        // its tenant.
        let lineage = blut::lineage_db::LineageDb::open_at(dir.join("lineage.db")).unwrap();
        for job in [JOB, "20261222-000000-9"] {
            lineage
                .record_open_custody(&dir.join("train-jobs").join(job))
                .unwrap();
        }
        let registry = blut::datasets_db::open_at(&dir.join("conversations.db")).unwrap();
        let ward = dir.join("sources").join("ward.edf");
        blut::datasets_db::add(
            &registry,
            &blut::datasets_db::DatasetRecord {
                id: "id-ward".into(),
                name: "ward".into(),
                kind: "edf".into(),
                source_path: ward,
                sha256: "f".repeat(64),
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(r#"{"clinical":true}"#.into()),
            },
        )
        .unwrap();
        for (key, value) in [
            ("BLUT_TRAIN_DATA_DIR", dir.clone()),
            ("BLUT_TRAIN_JOBS_DIR", dir.join("train-jobs")),
            ("BLUT_REGISTRY_DB", dir.join("registry.db")),
            ("BLUT_MEMORY_DB", dir.join("conversations.db")),
        ] {
            // SAFETY: set once, from the first fixture, before any test of
            // this binary builds a GUI or reads these.
            unsafe { std::env::set_var(key, value) };
        }
        dir
    })
}

/// The path of [`stores`]'s clinical record.
fn clinical_path() -> PathBuf {
    stores().join("sources").join("ward.edf")
}

/// The fake CLI's path. It is written once per test binary, before any test
/// starts a process, and renamed into place: an executable written while
/// another thread forks can fail to start (ETXTBSY).
fn fake_cli() -> &'static Path {
    static CLI: OnceLock<PathBuf> = OnceLock::new();
    CLI.get_or_init(|| {
        stores();
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-run-fake-cli.sh");
        let tmp = dir.join(format!("gui-run-fake-cli.{}.tmp", std::process::id()));
        std::fs::write(&tmp, FAKE_CLI).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::rename(&tmp, &path).unwrap();
        path
    })
}

struct Fixture {
    _dir: tempfile::TempDir,
    /// The audit log's own directory, when it is not in the fixture dir.
    _audit_dir: Option<tempfile::TempDir>,
    /// The fixture dir: the fake CLI's files.
    root: PathBuf,
    workspace: PathBuf,
    audit: PathBuf,
    app: axum::Router,
    /// The editor's slots, which a test can take to fill.
    capacity: blut_web::gui::editor::slots::Capacity,
}

impl Fixture {
    fn file(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.root.join(name)).ok()
    }

    fn spawned(&self) -> bool {
        self.root.join("argv").exists()
    }

    fn runs(&self) -> PathBuf {
        self.audit.parent().unwrap().join("web-gui").join("runs")
    }

    fn audit_rows(&self) -> Vec<Value> {
        std::fs::read_to_string(&self.audit)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

/// A store with a viewer and an operator token.
fn store() -> blut::rbac::TokenStore {
    blut::rbac::TokenStore::parse(&format!(
        "[[token]]\nid=\"viewer\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"default\"\n\
         [[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
        blut::rbac::hash_token("viewer-secret"),
        blut::rbac::hash_token("op-secret"),
    ))
    .unwrap()
}

fn fixture_with(cli: Option<&Path>, tokens: Option<blut::rbac::TokenStore>) -> Fixture {
    fixture_audit(cli, tokens, None)
}

/// [`fixture_with`], with the audit log at `audit` (its directory, and the
/// path to give) instead of `<fixture>/state/audit.jsonl`.
fn fixture_audit(
    cli: Option<&Path>,
    tokens: Option<blut::rbac::TokenStore>,
    audit: Option<(tempfile::TempDir, PathBuf)>,
) -> Fixture {
    let fake = fake_cli();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let workspace = root.join("ws");
    std::fs::create_dir_all(workspace.join("plans")).unwrap();
    std::fs::write(workspace.join("plans/p.json"), PLAN).unwrap();
    let (audit_dir, audit) = match audit {
        Some((dir, path)) => (Some(dir), path),
        None => (None, root.join("state").join("audit.jsonl")),
    };
    let state = blut_web::AppState {
        tokens: tokens.map(std::sync::Arc::new),
        lineage_path: None,
        cli: cli.unwrap_or(fake).to_path_buf(),
        audit_path: audit.clone(),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace: workspace.clone(),
            bind: HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    let capacity = gui.editor.clone();
    let app = blut_web::build_app(state, Some(gui));
    Fixture {
        _dir: dir,
        _audit_dir: audit_dir,
        root,
        workspace,
        audit,
        app,
        capacity,
    }
}

fn fixture() -> Fixture {
    fixture_with(None, None)
}

async fn call(
    fx: &Fixture,
    method: &str,
    uri: &str,
    body: Option<Value>,
    bearer: &str,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {bearer}"));
    let req = match body {
        Some(b) => req
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(b.to_string())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let res = fx.app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(!text.contains(HEX), "an answer carries the launch token");
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

async fn run(fx: &Fixture, body: Value) -> (StatusCode, Value) {
    call(fx, "POST", "/api/plan/run", Some(body), HEX).await
}

async fn status_of(fx: &Fixture, launch: &str) -> (StatusCode, Value) {
    call(fx, "GET", &format!("/api/plan/runs/{launch}"), None, HEX).await
}

/// Poll the launch's status until `done` holds (20 s at most).
async fn wait_for(fx: &Fixture, launch: &str, done: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let (status, body) = status_of(fx, launch).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        if done(&body) {
            return body;
        }
        assert!(Instant::now() < deadline, "launch {launch} stuck at {body}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

fn plan_sha() -> String {
    sha256_hex(PLAN.as_bytes())
}

#[cfg(unix)]
fn mode(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_answers_202_then_reports_its_job_and_its_exit_code() {
    let fx = fixture();
    std::fs::write(fx.root.join("exit-code"), "3").unwrap();
    let (status, accepted) = run(&fx, json!({"path": "plans/p.json", "sha256": plan_sha()})).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    let launch = accepted["launch"].as_str().unwrap().to_string();
    assert!(blut_web::gui::run::valid_launch_id(&launch), "{launch}");
    assert_eq!(
        accepted.as_object().unwrap().len(),
        1,
        "the launch id only: {accepted}"
    );

    // The CLI named its job and waits: the launch is running.
    let running = wait_for(&fx, &launch, |s| s["job"] == JOB).await;
    assert_eq!(running["state"], "running", "{running}");
    assert_eq!(running["launch"], launch.as_str());
    assert!(running["exit_code"].is_null(), "{running}");

    // Edit the file while it runs: the run keeps the version that was
    // checked.
    std::fs::write(fx.workspace.join("plans/p.json"), "{\"edited\": true}\n").unwrap();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let exited = wait_for(&fx, &launch, |s| s["state"] == "exited").await;
    assert_eq!(exited["exit_code"], 3, "{exited}");
    assert_eq!(exited["job"], JOB);
    // No line of the CLI's output is in a status (X9).
    assert_eq!(
        exited.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["exit_code", "job", "launch", "state"],
        "{exited}"
    );

    // The CLI ran `plan run` on the snapshot, which holds the checked bytes.
    let snapshot = fx.runs().join(format!("{launch}.planspec.json"));
    assert_eq!(
        fx.file("argv").unwrap(),
        format!(
            "plan\nrun\n{}\n--json\n--tenant\ndefault\n--require-open\n",
            snapshot.display()
        )
    );
    assert_eq!(std::fs::read_to_string(&snapshot).unwrap(), PLAN);
    assert_eq!(fx.file("snapshot-seen").unwrap(), PLAN);
    assert!(!snapshot.starts_with(&fx.workspace));
    // From the workspace, detached in its own process group, and without
    // the launch token anywhere in its environment.
    assert_eq!(
        fx.file("cwd").unwrap().trim(),
        fx.workspace.display().to_string()
    );
    let pid = fx.file("pid").unwrap();
    if cfg!(target_os = "linux") {
        assert_eq!(
            fx.file("pgid").unwrap().trim(),
            pid.trim(),
            "the run leads its own process group"
        );
    }
    assert!(!fx.file("env").unwrap().contains(HEX));
    #[cfg(unix)]
    {
        assert_eq!(mode(&fx.runs()), 0o700);
        assert_eq!(mode(&snapshot), 0o600);
        assert_eq!(mode(&fx.runs().join(format!("{launch}.log"))), 0o600);
    }

    // Authorized and audited as the launch principal, token-free.
    let rows = fx.audit_rows();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["allowed"], true);
    assert_eq!(rows[0]["action"], "run");
    assert_eq!(rows[0]["actor"], "gui-launch");
    assert_eq!(rows[0]["tenant"], "default");
    assert!(!std::fs::read_to_string(&fx.audit).unwrap().contains(HEX));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_sha_is_409_and_nothing_is_spawned() {
    let fx = fixture();
    let stale = sha256_hex(b"what the editor read before someone else saved");
    let (status, body) = run(&fx, json!({"path": "plans/p.json", "sha256": stale})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    let message = body["error"].as_str().unwrap();
    assert!(
        !message.contains(&plan_sha()) && !message.contains("p.json"),
        "fixed text, naming nothing: {message}"
    );
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a stale run started the CLI");
    let snapshots = std::fs::read_dir(fx.runs()).map(|d| d.count()).unwrap_or(0);
    assert_eq!(snapshots, 0, "a stale run left files");
    // The decision was still audited, before the file was read.
    assert_eq!(fx.audit_rows().len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_sha_is_compared_case_blind_and_must_be_one() {
    let fx = fixture();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let too_long = format!("{}0", plan_sha());
    for bad in ["", "00", "zz", too_long.as_str()] {
        let (status, body) = run(&fx, json!({"path": "plans/p.json", "sha256": bad})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {body}");
    }
    assert!(!fx.spawned());
    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha().to_uppercase()}),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dry_run_calls_plan_run_dry_run_and_answers_with_its_end() {
    let fx = fixture();
    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha(), "dry_run": true}),
    )
    .await;
    // Waited for: the answer is the finished launch.
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["state"], "exited");
    assert_eq!(body["exit_code"], 0);
    assert!(body.get("job").is_none(), "a dry run starts no job");
    assert!(body.get("log_tail").is_none(), "no output: {body}");
    let launch = body["launch"].as_str().unwrap();
    let snapshot = fx.runs().join(format!("{launch}.planspec.json"));
    assert_eq!(
        fx.file("argv").unwrap(),
        format!(
            "plan\nrun\n{}\n--dry-run\n--tenant\ndefault\n--require-open\n",
            snapshot.display()
        )
    );
    assert_eq!(std::fs::read_to_string(&snapshot).unwrap(), PLAN);
    // The status route reports the same launch.
    let (status, again) = status_of(&fx, launch).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again, body);

    // A plan the CLI refuses is still an answered dry run, with its code.
    std::fs::write(fx.root.join("dry-exit"), "2").unwrap();
    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha(), "dry_run": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["exit_code"], 2);
}

/// Judging a launch parses its plan, which can cost about 60 times its
/// text, so it is done in one of the editor's `work` slots, as every plan
/// parsed in process is. With every one taken, a run is refused (503)
/// before anything is copied or started, a status is refused (503; the page
/// asks again), and a dry run that has run waits for one to answer. Before,
/// each status parsed the launch's plan, with no bound on how many at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_launch_is_judged_only_in_a_work_slot() {
    use blut_web::gui::editor::slots::CONCURRENT_WORK;
    let fx = fixture();
    let dry = json!({"path": "plans/p.json", "sha256": plan_sha(), "dry_run": true});
    let (status, done) = run(&fx, dry.clone()).await;
    assert_eq!(status, StatusCode::OK, "{done}");
    let launch = done["launch"].as_str().unwrap().to_string();
    std::fs::remove_file(fx.root.join("argv")).unwrap();
    let take_all = || -> Vec<_> {
        (0..CONCURRENT_WORK)
            .map(|_| fx.capacity.work.take().unwrap())
            .collect()
    };

    let held = take_all();
    let (status, why) = status_of(&fx, &launch).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
    assert!(why["error"].as_str().unwrap().contains("busy"), "{why}");
    for body in [
        json!({"path": "plans/p.json", "sha256": plan_sha()}),
        dry.clone(),
    ] {
        let (status, why) = run(&fx, body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a run started with no slot to judge it in");
    drop(held);
    let (status, again) = status_of(&fx, &launch).await;
    assert_eq!(status, StatusCode::OK, "{again}");
    assert_eq!(again, done);

    // A dry run judged in a free slot runs; its answer then waits for one.
    std::fs::write(fx.root.join("dry-hold"), "").unwrap();
    let answered = std::sync::atomic::AtomicBool::new(false);
    let ask = async {
        let answer = run(&fx, dry.clone()).await;
        answered.store(true, std::sync::atomic::Ordering::SeqCst);
        answer
    };
    let hold_then_free = async {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !fx.spawned() {
            assert!(Instant::now() < deadline, "the dry run did not start");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let held = take_all();
        std::fs::remove_file(fx.root.join("dry-hold")).unwrap();
        // Its exit is recorded once it ran, before it is answered.
        let exits = || {
            std::fs::read_dir(fx.runs())
                .unwrap()
                .filter(|e| {
                    e.as_ref()
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .ends_with(".exit")
                })
                .count()
        };
        while exits() < 2 {
            assert!(Instant::now() < deadline, "the dry run did not end");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !answered.load(std::sync::atomic::Ordering::SeqCst),
            "answered with every work slot taken"
        );
        drop(held);
    };
    let ((status, body), ()) = tokio::join!(ask, hold_then_free);
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["state"], "exited", "{body}");
    assert_eq!(fx.capacity.work.free(), CONCURRENT_WORK);
}

/// A request that is not a run request is refused (400) in a few bytes:
/// serde quotes a string it did not expect whole, each U+007F as `\u{7f}`,
/// and the answer escaped that again, so a 2 MB body gave a 14 MB answer
/// before. The run route is an export, so its refusal is fixed text with
/// none of serde's message in it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_that_is_not_a_run_request_is_refused_in_a_few_bytes() {
    let fx = fixture();
    let fill = 1_999_000;
    let body = format!(
        r#"{{"path":"plans/p.json","sha256":"{}","dry_run":"{}"}}"#,
        plan_sha(),
        "\u{7f}".repeat(fill)
    );
    let req = Request::builder()
        .method("POST")
        .uri("/api/plan/run")
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let res = fx.app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), 64 << 20)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(bytes.len() < 4096, "{}", bytes.len());
    let why: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(why["error"], "not a run request", "{why}");
    assert!(!fx.spawned());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_viewer_token_is_refused_and_the_denial_is_audited() {
    let fx = fixture_with(None, Some(store()));
    std::fs::write(fx.root.join("release"), "").unwrap();
    let body = json!({"path": "plans/p.json", "sha256": plan_sha()});
    let (status, answer) = call(
        &fx,
        "POST",
        "/api/plan/run",
        Some(body.clone()),
        "viewer-secret",
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{answer}");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a viewer started the CLI");
    let rows = fx.audit_rows();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["allowed"], false);
    assert_eq!(rows[0]["actor"], "viewer");
    assert_eq!(rows[0]["action"], "run");
    // Even a body that is not a run request is audited first.
    let (status, _) = call(
        &fx,
        "POST",
        "/api/plan/run",
        Some(json!({"cli": "/bin/sh"})),
        "viewer-secret",
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(fx.audit_rows().len(), 2);

    // A viewer may still read a launch's status; an operator may run.
    let (status, answer) = call(&fx, "POST", "/api/plan/run", Some(body), "op-secret").await;
    assert_eq!(status, StatusCode::ACCEPTED, "{answer}");
    let rows = fx.audit_rows();
    assert_eq!(rows[2]["allowed"], true);
    assert_eq!(rows[2]["actor"], "op");
    let launch = answer["launch"].as_str().unwrap();
    let (status, _) = call(
        &fx,
        "GET",
        &format!("/api/plan/runs/{launch}"),
        None,
        "viewer-secret",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_a_json_plan_runs() {
    let fx = fixture();
    std::fs::write(fx.workspace.join("plans/s.star"), "plan()\n").unwrap();
    let star = sha256_hex(b"plan()\n");
    let (status, body) = run(&fx, json!({"path": "plans/s.star", "sha256": star})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = run(
        &fx,
        json!({"path": "plans/gone.json", "sha256": plan_sha()}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    // The request's own fields only: no CLI, argv or tenant from a client.
    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha(), "tenant": "restricted:x"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    // A body that does not say it is JSON.
    let req = Request::post("/api/plan/run")
        .header("host", HOST)
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "text/plain")
        .body(Body::from(
            json!({"path": "plans/p.json", "sha256": plan_sha()}).to_string(),
        ))
        .unwrap();
    let res = fx.app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cli_that_cannot_start_is_a_502_and_recorded() {
    // A CLI that was there at start-up and is gone by the run (a CLI that
    // is not there at start-up is refused: see
    // `a_cli_that_does_not_resolve_is_refused`).
    let gone = tempfile::tempdir().unwrap();
    let cli = gone.path().join("blut");
    executable(&cli, "#!/bin/sh\nexit 0\n");
    let fx = fixture_with(Some(&cli), None);
    std::fs::remove_file(&cli).unwrap();
    let (status, body) = run(&fx, json!({"path": "plans/p.json", "sha256": plan_sha()})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    // The launch is on record as never started.
    let logs: Vec<PathBuf> = std::fs::read_dir(fx.runs())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "log"))
        .collect();
    assert_eq!(logs.len(), 1);
    let launch = logs[0].file_stem().unwrap().to_str().unwrap().to_string();
    let (status, body) = status_of(&fx, &launch).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "exited");
    assert_eq!(body["exit_code"], 127);
    assert!(body.get("log_tail").is_none(), "{body}");
    // The reason is in the launch's own log, on this host.
    assert!(
        std::fs::read_to_string(&logs[0])
            .unwrap()
            .contains("could not start"),
        "{body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_launch_whose_waiter_is_gone_ends_with_its_result_line() {
    // A launch started by an earlier server: its files, no waiter here.
    let fx = fixture();
    let launch = "1766400000-0123456789abcdef";
    std::fs::create_dir_all(fx.runs()).unwrap();
    std::fs::write(fx.runs().join(format!("{launch}.planspec.json")), PLAN).unwrap();
    let log = fx.runs().join(format!("{launch}.log"));
    std::fs::write(&log, "recipe p\njob    20261222-000000-9\nstage ok\n").unwrap();
    let (status, body) = status_of(&fx, launch).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "running", "{body}");
    assert_eq!(body["job"], "20261222-000000-9");
    std::fs::write(
        &log,
        "recipe p\njob    20261222-000000-9\nstage ok\n\
         {\"schema\":\"blut.run-result/v1\",\"job_id\":\"20261222-000000-9\",\"state\":\"failed\",\"error\":\"x\"}\n",
    )
    .unwrap();
    let (_, body) = status_of(&fx, launch).await;
    assert_eq!(body["state"], "exited", "{body}");
    assert!(body["exit_code"].is_null(), "nobody recorded one: {body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_status_names_only_launches_that_exist() {
    let fx = fixture();
    let (status, _) = status_of(&fx, "1766400000-0123456789abcdef").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    for bad in ["launch-1", "..", "1766400000-0123456789ABCDEF", "x.log"] {
        let (status, body) = status_of(&fx, bad).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {body}");
    }
}

/// A plan with one open node and an expansion template whose node has
/// `args`.
fn template_plan(args: Value) -> String {
    json!({
        "name": "p",
        "nodes": [{"stage": "s", "args": {"lr": 1}}],
        "expansions": [{
            "parent": 0,
            "template": {"name": "t", "nodes": [{"stage": "s", "args": args}]},
        }],
    })
    .to_string()
}

/// The refusal of a launch that reads restricted data (the exec bridge's).
const LAUNCH_REFUSED: &str = "this launch reads restricted data; run it on this host's CLI";

/// E13: a launch is judged on the export boundary before anything is copied
/// or started, its whole PlanSpec, expansion templates included: one that
/// carries a restriction marker or names a clinical record's path is
/// refused (403) as the exec bridge refuses it, a dry run too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_launch_that_reads_restricted_data_is_refused_before_anything_starts() {
    let fx = fixture();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let path = clinical_path().display().to_string();
    for (name, args) in [
        ("marked.json", json!({"cfg": {"data_class": "clinical"}})),
        ("ward.json", json!({"data": path})),
        ("ward-flag.json", json!({"extra": format!("--data={path}")})),
    ] {
        let text = template_plan(args);
        std::fs::write(fx.workspace.join("plans").join(name), &text).unwrap();
        for dry_run in [false, true] {
            let body = json!({
                "path": format!("plans/{name}"),
                "sha256": sha256_hex(text.as_bytes()),
                "dry_run": dry_run,
            });
            let (status, answer) = run(&fx, body).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{name} {dry_run}: {answer}");
            assert_eq!(answer["error"], LAUNCH_REFUSED);
        }
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a refused launch started the CLI");
    let left = std::fs::read_dir(fx.runs()).map(|d| d.count()).unwrap_or(0);
    assert_eq!(left, 0, "a refused launch left files");
    // A file that is not JSON cannot be judged: refused, nothing starts.
    std::fs::write(fx.workspace.join("plans/broken.json"), "{").unwrap();
    let (status, _) = run(
        &fx,
        json!({"path": "plans/broken.json", "sha256": sha256_hex(b"{")}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(!fx.spawned());
    // The control: the same plan with an open template runs.
    let open = template_plan(json!({"lr": 2}));
    std::fs::write(fx.workspace.join("plans/open.json"), &open).unwrap();
    let body =
        json!({"path": "plans/open.json", "sha256": sha256_hex(open.as_bytes()), "dry_run": true});
    let (status, answer) = run(&fx, body).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(fx.spawned());
}

/// E12, X9: a launch's status is an export, `{launch, state, job,
/// exit_code}` and never a line of the CLI's output. A launch whose job, or
/// whose plan, the boundary withholds reads as a launch that does not
/// exist; no job is shown before the CLI names one the boundary admits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plan_run_status_has_no_log_tail() {
    let fx = fixture();
    std::fs::create_dir_all(fx.runs()).unwrap();
    let leave = |launch: &str, plan: &str, log: &str, exit: Option<i32>| {
        std::fs::write(fx.runs().join(format!("{launch}.planspec.json")), plan).unwrap();
        std::fs::write(fx.runs().join(format!("{launch}.log")), log).unwrap();
        if let Some(code) = exit {
            std::fs::write(
                fx.runs().join(format!("{launch}.exit")),
                format!("{code}\n"),
            )
            .unwrap();
        }
    };
    let path = clinical_path().display().to_string();
    let (_, unknown) = status_of(&fx, "1766400000-00000000000000c9").await;
    assert_eq!(unknown, json!({"error": "no such launch"}));
    // Its job is withheld.
    leave(
        "1766400000-00000000000000c1",
        PLAN,
        &format!("recipe p\njob    {CLINICAL_JOB}\n"),
        Some(0),
    );
    let (status, body) = status_of(&fx, "1766400000-00000000000000c1").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body, unknown, "a withheld launch reads as an unknown one");
    // Its plan reads restricted data, though it named no job (a dry run).
    leave(
        "1766400000-00000000000000c2",
        &template_plan(json!({"data": path})),
        "would launch p  (1 node(s), fingerprint abc)  — nothing was run\n",
        Some(0),
    );
    let (status, body) = status_of(&fx, "1766400000-00000000000000c2").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body, unknown);
    // An admitted job: named, with the exit code, and no line.
    leave(
        "1766400000-00000000000000c3",
        PLAN,
        &format!("recipe p\njob    {JOB}\nstage waits for job {CLINICAL_JOB}\nreading {path}\n"),
        Some(0),
    );
    let (status, body) = status_of(&fx, "1766400000-00000000000000c3").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body,
        json!({
            "launch": "1766400000-00000000000000c3",
            "state": "exited",
            "job": JOB,
            "exit_code": 0,
        })
    );
    // No job named yet: the state, no job, no line.
    leave(
        "1766400000-00000000000000c4",
        PLAN,
        &format!("recipe p\nresolving {path}\n"),
        None,
    );
    let (status, body) = status_of(&fx, "1766400000-00000000000000c4").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body,
        json!({"launch": "1766400000-00000000000000c4", "state": "starting", "exit_code": null})
    );
    // A launch whose snapshot is gone cannot be judged: withheld.
    std::fs::write(
        fx.runs().join("1766400000-00000000000000c5.log"),
        "recipe p\n",
    )
    .unwrap();
    let (status, _) = status_of(&fx, "1766400000-00000000000000c5").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

/// `to`, named relative to `from` (both absolute): up through `..` to the
/// folder they share, then down. Read from any other folder it names
/// another file.
fn relative_to(from: &Path, to: &Path) -> PathBuf {
    let shared = from
        .components()
        .zip(to.components())
        .take_while(|(a, b)| a == b)
        .count();
    let up: PathBuf = from.components().skip(shared).map(|_| "..").collect();
    up.join(to.components().skip(shared).collect::<PathBuf>())
}

/// E13, X8: a plan is judged with the workspace as the base its relative
/// paths name files under: a `../` path that leads to a clinical record,
/// and a workspace symlink to one, are refused (403) before anything is
/// copied or started, as the absolute path is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plan_run_is_judged_in_the_workspace() {
    let fx = fixture();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let ward = clinical_path();
    std::fs::create_dir_all(ward.parent().unwrap()).unwrap();
    std::fs::write(&ward, "0").unwrap();
    std::fs::create_dir_all(fx.workspace.join("data")).unwrap();
    std::os::unix::fs::symlink(&ward, fx.workspace.join("data/ward.edf")).unwrap();
    let dotted = relative_to(&fx.workspace, &ward).display().to_string();
    assert!(dotted.starts_with("../"), "{dotted}");
    for (name, args) in [
        ("dotted.json", json!({"data": dotted})),
        ("linked.json", json!({"data": "data/ward.edf"})),
    ] {
        let text = template_plan(args);
        std::fs::write(fx.workspace.join("plans").join(name), &text).unwrap();
        for dry_run in [false, true] {
            let body = json!({
                "path": format!("plans/{name}"),
                "sha256": sha256_hex(text.as_bytes()),
                "dry_run": dry_run,
            });
            let (status, answer) = run(&fx, body).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{name} {dry_run}: {answer}");
            assert_eq!(answer, json!({"error": LAUNCH_REFUSED}));
        }
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a refused launch started the CLI");
    let left = std::fs::read_dir(fx.runs()).map(|d| d.count()).unwrap_or(0);
    assert_eq!(left, 0, "a refused launch left files");
}

/// AL-W3: a plan with a key twice in one object has no one reading. The
/// judge's parser keeps the last value (here a number), while the first
/// names a clinical record, so the plan is refused (403) before anything
/// is copied or started.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plan_run_refuses_a_plan_with_a_key_twice() {
    let fx = fixture();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let ward = clinical_path();
    std::fs::create_dir_all(ward.parent().unwrap()).unwrap();
    std::fs::write(&ward, "0").unwrap();
    let text = template_plan(json!({"data": ward.display().to_string(), "datb": 1}))
        .replace("\"datb\"", "\"data\"");
    assert!(text.contains("\"data\":1"), "{text}");
    std::fs::write(fx.workspace.join("plans").join("twice.json"), &text).unwrap();
    for dry_run in [false, true] {
        let body = json!({
            "path": "plans/twice.json",
            "sha256": sha256_hex(text.as_bytes()),
            "dry_run": dry_run,
        });
        let (status, answer) = run(&fx, body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{dry_run}: {answer}");
        assert_eq!(answer, json!({"error": LAUNCH_REFUSED}));
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.spawned(), "a refused launch started the CLI");
    let left = std::fs::read_dir(fx.runs()).map(|d| d.count()).unwrap_or(0);
    assert_eq!(left, 0, "a refused launch left files");
}

/// The exec bridge's fake CLI: its argv to `argv`, then by the recipe it
/// is asked for: `refused` is the CLI's own refusal of a launch that is not
/// Open (exit 77), `slow-refused` the same refusal after 6 s (a judgement
/// that takes its time: the judge's deadline is 30 s), `fails` fails at
/// once, anything else says `custody: open` and runs on.
fn bridge_fake(dir: &Path) -> PathBuf {
    let cli = dir.join("bridge-cli.sh");
    executable(
        &cli,
        &format!(
            "#!/bin/sh\nfor a in \"$@\"; do printf '%s\\n' \"$a\"; done > '{argv}'\n\
             echo \"SECRET-OUTPUT {ward}\"\necho \"SECRET-ERROR {clinical}\" >&2\n\
             case \"$3\" in\n  refused) exit 77 ;;\n  slow-refused) sleep 6; exit 77 ;;\n  \
             fails) exit 1 ;;\n  *) echo 'custody: open' >&2; sleep 30 ;;\nesac\n",
            argv = dir.join("argv").display(),
            ward = clinical_path().display(),
            clinical = CLINICAL_JOB,
        ),
    );
    cli
}

/// `POST /api/jobs` judges the launch first (in the folder the CLI runs
/// in), then runs `recipe run … --require-open`: the CLI's refusal (exit
/// 77) is a 403 with fixed text, a failure a 502 with fixed text, and no
/// answer relays a line of the CLI's output.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn post_jobs_passes_require_open_and_maps_the_refusal_to_403() {
    stores();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let app = blut_web::build_router(blut_web::AppState {
        tokens: Some(std::sync::Arc::new(store())),
        lineage_path: None,
        cli: bridge_fake(&root),
        audit_path: root.join("state").join("audit.jsonl"),
        triggers: Default::default(),
    });
    let launch = |recipe: &str, args: Value| {
        let app = app.clone();
        let body = json!({"recipe": recipe, "args": args}).to_string();
        async move {
            let res = app
                .oneshot(
                    Request::post("/api/jobs")
                        .header("authorization", "Bearer op-secret")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = res.status();
            let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&bytes).into_owned())
        }
    };
    let argv = || std::fs::read_to_string(root.join("argv")).ok();

    // Judged first: an argument naming a clinical record is refused
    // before the CLI starts.
    let (status, body) = launch(
        "anything",
        json!({"data": clinical_path().display().to_string()}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body, json!({"error": LAUNCH_REFUSED}).to_string());
    assert_eq!(argv(), None, "a refused launch started the CLI");

    // The CLI's own refusal.
    let (status, body) = launch("refused", json!({"lr": 1})).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body, json!({"error": LAUNCH_REFUSED}).to_string());
    assert_eq!(
        argv().unwrap(),
        "recipe\nrun\nrefused\n--args\n{\"lr\":1}\n--require-open\n"
    );

    // A refusal that takes longer than a glance (the CLI's judgement may
    // take up to its 30 s deadline) is still the refusal, never `started`.
    let (status, body) = launch("slow-refused", json!({})).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body, json!({"error": LAUNCH_REFUSED}).to_string());

    let (status, body) = launch("fails", json!({})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(
        body,
        json!({"error": "the launch failed; its log is on this host"}).to_string()
    );

    let (status, body) = launch("runs", json!({})).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    assert_eq!(body, r#"{"launch":"started"}"#);
    assert!(argv().unwrap().ends_with("--require-open\n"));
}

/// A launch the CLI itself refuses (its `--require-open` judgement, exit
/// 77) is answered as the refusal it is: 403 with fixed text, for a dry run
/// and for a real run alike, never a dry run's 200 or a run's 202. Its
/// status, read later, names no job.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_launch_the_cli_refuses_is_403() {
    let fx = fixture();
    std::fs::write(fx.root.join("dry-exit"), "77").unwrap();
    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha(), "dry_run": true}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body, json!({"error": LAUNCH_REFUSED}));

    std::fs::write(fx.root.join("refuse"), "").unwrap();
    let (status, body) = run(&fx, json!({"path": "plans/p.json", "sha256": plan_sha()})).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body, json!({"error": LAUNCH_REFUSED}));
    assert!(fx.spawned(), "the CLI judged it");
}

/// `path`, absolute, named from this process's working directory: below
/// it when it is, else through `..` up to the root.
fn relative_from_here(path: &Path) -> PathBuf {
    let here = std::env::current_dir().unwrap().canonicalize().unwrap();
    if let Ok(below) = path.strip_prefix(&here) {
        return below.to_path_buf();
    }
    let up: PathBuf = here.components().skip(1).map(|_| "..").collect();
    up.join(path.strip_prefix("/").unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_relative_audit_path_still_hands_the_cli_the_snapshot_by_its_absolute_path() {
    // The audit log, and so the state dir, named relative to this process's
    // directory (under the target dir, which is below it, when it is). The
    // CLI runs in the workspace: a relative snapshot path would be looked
    // for there.
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&tmp).unwrap();
    let audit_dir = tempfile::tempdir_in(&tmp).unwrap();
    let state = audit_dir.path().canonicalize().unwrap().join("state");
    let audit = relative_from_here(&state.join("audit.jsonl"));
    assert!(audit.is_relative(), "{}", audit.display());
    let fx = fixture_audit(None, None, Some((audit_dir, audit)));
    let snapshot_of = |launch: &str| {
        state
            .join("web-gui/runs")
            .join(format!("{launch}.planspec.json"))
    };

    let (status, body) = run(
        &fx,
        json!({"path": "plans/p.json", "sha256": plan_sha(), "dry_run": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let launch = body["launch"].as_str().unwrap();
    assert_eq!(
        fx.file("argv").unwrap(),
        format!(
            "plan\nrun\n{}\n--dry-run\n--tenant\ndefault\n--require-open\n",
            snapshot_of(launch).display()
        )
    );

    // A real run reads the snapshot it was handed, from the workspace.
    std::fs::write(fx.root.join("release"), "").unwrap();
    let (status, body) = run(&fx, json!({"path": "plans/p.json", "sha256": plan_sha()})).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let launch = body["launch"].as_str().unwrap().to_string();
    let end = wait_for(&fx, &launch, |b| !b["exit_code"].is_null()).await;
    assert_eq!(end["exit_code"], 0, "{end}");
    assert_eq!(
        fx.file("argv").unwrap().lines().nth(2).unwrap(),
        snapshot_of(&launch).to_str().unwrap()
    );
    assert_eq!(fx.file("snapshot-seen").unwrap(), PLAN);
}

// ── the CLI and blut-dsl are resolved at start-up ──────────────────────

/// A GUI on `fx`'s workspace with `cli` and `dsl`, or why it refused.
fn gui_with(fx: &Fixture, cli: &Path, dsl: &Path) -> Result<GuiState, String> {
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: cli.to_path_buf(),
        audit_path: fx.audit.clone(),
        triggers: Default::default(),
    };
    GuiState::new(
        &state,
        GuiConfig {
            workspace: fx.workspace.clone(),
            bind: HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: dsl.to_path_buf(),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
}

#[cfg(unix)]
#[test]
fn a_cli_or_dsl_inside_the_workspace_is_refused() {
    let fx = fixture();
    let dsl = PathBuf::from("blut-web-test-no-such-dsl");
    let planted = fx.workspace.join("bin/blut");
    executable(&planted, "#!/bin/sh\necho WORKSPACE\n");
    let why = gui_with(&fx, &planted, &dsl).unwrap_err();
    assert!(why.contains("--cli"), "{why}");
    assert!(why.contains("inside the workspace"), "{why}");
    // Named from outside, through a symlink that leads into it.
    let link = fx.root.join("outside-bin/blut");
    std::fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&planted, &link).unwrap();
    let why = gui_with(&fx, &link, &dsl).unwrap_err();
    assert!(why.contains("inside the workspace"), "{why}");
    // Or a directory outside that is a symlink to one inside.
    std::os::unix::fs::symlink(fx.workspace.join("bin"), fx.root.join("ws-bin")).unwrap();
    let why = gui_with(&fx, &fx.root.join("ws-bin/blut"), &dsl).unwrap_err();
    assert!(why.contains("inside the workspace"), "{why}");
    // blut-dsl, likewise.
    let why = gui_with(&fx, fake_cli(), &planted).unwrap_err();
    assert!(why.contains("--dsl"), "{why}");
    assert!(why.contains("inside the workspace"), "{why}");

    // The control: the same GUI with both outside starts, with the CLI as
    // an absolute path.
    let gui = gui_with(&fx, fake_cli(), &dsl).unwrap();
    assert_eq!(gui.cli, fake_cli().canonicalize().unwrap());
}

#[cfg(unix)]
#[test]
fn a_cli_that_does_not_resolve_is_refused() {
    let fx = fixture();
    let dsl = PathBuf::from("blut-web-test-no-such-dsl");
    for cli in [
        PathBuf::from("/nonexistent/blut-web-test/blut"),
        PathBuf::from("blut-web-test-no-such-program"),
        PathBuf::new(),
    ] {
        let why = gui_with(&fx, &cli, &dsl).unwrap_err();
        assert!(why.starts_with("--cli"), "{}: {why}", cli.display());
    }
    // A file that is not executable.
    let plain = fx.root.join("plain/blut");
    std::fs::create_dir_all(plain.parent().unwrap()).unwrap();
    std::fs::write(&plain, "#!/bin/sh\n").unwrap();
    let why = gui_with(&fx, &plain, &dsl).unwrap_err();
    assert!(why.contains("not executable"), "{why}");

    // blut-dsl is installed separately: a bare name that is not found only
    // leaves `.star` off, and is kept as a name nothing starts. A path that
    // does not resolve is a mistake, and refused.
    let gui = gui_with(&fx, fake_cli(), &dsl).unwrap();
    assert_eq!(gui.dsl, dsl);
    let why = gui_with(&fx, fake_cli(), Path::new("/nonexistent/blut-dsl")).unwrap_err();
    assert!(why.starts_with("--dsl"), "{why}");
}

/// The real `blut-web`, started in `start` with `args`, with its own
/// config, state and data dirs under `home` (nothing of the user's is read
/// or written) and its audit log, and so its state dir, in `home/state`
/// unless `args` gives an `--audit`.
fn binary(home: &Path, start: &Path, args: &[&std::ffi::OsStr]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_blut-web"));
    cmd.current_dir(start).args(args);
    if !args.iter().any(|a| *a == "--audit") {
        cmd.arg("--audit").arg(home.join("state/audit.jsonl"));
    }
    cmd.env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_STATE_HOME", home.join("xdg-state"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env("LAMU_TRAIN_DATA_DIR", home.join("data"))
        .env("BLUT_REGISTRY_DB", home.join("registry.db"))
        // This binary's own stores ([`stores`]) are not the server's.
        .env_remove("BLUT_TRAIN_DATA_DIR")
        .env_remove("BLUT_TRAIN_JOBS_DIR")
        .env_remove("BLUT_MEMORY_DB")
        .env_remove("BLUT_TRIGGERS")
        .env("RUST_LOG", "info")
        .stdin(Stdio::null());
    cmd
}

/// Kills the server when the test ends, pass or fail.
struct Server(std::process::Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A home for the binary: `start` (where it is started), `ws` (the
/// workspace, with `plan.json`) and `abs`, each holding a `blut` that says
/// which one it is, the workspace's at the same relative path, `bin/blut`,
/// as the start directory's. `tokens.toml` holds the operator token
/// [`OPERATOR`], for the exec bridge.
struct Home {
    _dir: tempfile::TempDir,
    root: PathBuf,
}

/// The operator token in every [`Home`]'s `tokens.toml`.
const OPERATOR: &str = "home-operator-secret";

impl Home {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("ws")).unwrap();
        std::fs::write(root.join("ws/plan.json"), PLAN).unwrap();
        executable(&root.join("start/bin/blut"), &fake_blut(&root, "RAN-START"));
        executable(
            &root.join("ws/bin/blut"),
            &fake_blut(&root, "RAN-WORKSPACE"),
        );
        executable(&root.join("abs/blut"), &fake_blut(&root, "RAN-ABSOLUTE"));
        std::fs::write(
            root.join("tokens.toml"),
            format!(
                "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
                blut::rbac::hash_token(OPERATOR)
            ),
        )
        .unwrap();
        Self { _dir: dir, root }
    }

    /// `blut-web --workspace ws --bind 127.0.0.1:0` plus `args`, started
    /// in `start` with `PATH` set to `path` (or this process's).
    fn serve(&self, args: &[&str], path: Option<&std::ffi::OsStr>) -> (Server, u16, String) {
        let env: Vec<(&str, &std::ffi::OsStr)> = path.map(|p| ("PATH", p)).into_iter().collect();
        self.serve_with(args, &env, &self.root.join("state/web-gui"))
    }

    /// [`Home::serve`], with `env` set for the server and its state dir at
    /// `gui_dir` (where the launch URL is written).
    fn serve_with(
        &self,
        args: &[&str],
        env: &[(&str, &std::ffi::OsStr)],
        gui_dir: &Path,
    ) -> (Server, u16, String) {
        self.serve_in(&self.root.join("start"), args, env, gui_dir)
    }

    /// [`Home::serve_with`], started in `start`.
    fn serve_in(
        &self,
        start: &Path,
        args: &[&str],
        env: &[(&str, &std::ffi::OsStr)],
        gui_dir: &Path,
    ) -> (Server, u16, String) {
        let ws = self.root.join("ws");
        let mut argv: Vec<&std::ffi::OsStr> = vec![
            "--workspace".as_ref(),
            ws.as_os_str(),
            "--bind".as_ref(),
            "127.0.0.1:0".as_ref(),
        ];
        argv.extend(args.iter().map(|a| std::ffi::OsStr::new(*a)));
        let mut cmd = binary(&self.root, start, &argv);
        cmd.envs(env.iter().copied());
        let stderr = self.root.join("stderr");
        let server = Server(
            cmd.stdout(Stdio::null())
                .stderr(std::fs::File::create(&stderr).unwrap())
                .spawn()
                .unwrap(),
        );
        // stderr is not a terminal: the launch URL is only in its file.
        let deadline = Instant::now() + Duration::from_secs(60);
        let url = loop {
            let found = gui_dir.read_dir().ok().and_then(|d| {
                d.map(|e| e.unwrap().path())
                    .find(|p| p.extension().is_some_and(|e| e == "url"))
            });
            if let Some(text) = found.and_then(|p| std::fs::read_to_string(p).ok())
                && text.ends_with('\n')
            {
                break text;
            }
            assert!(
                Instant::now() < deadline,
                "no launch URL: {}",
                std::fs::read_to_string(&stderr).unwrap_or_default()
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        let rest = url.trim().strip_prefix("http://127.0.0.1:").unwrap();
        let (port, token) = rest.split_once("/plan#token=").unwrap();
        (server, port.parse().unwrap(), token.to_string())
    }

    /// Start with `args` in `start` and expect a refusal before anything
    /// is bound: `port` is held, so a start that got as far as binding
    /// fails with "address in use" instead. Returns stderr.
    fn refused(&self, port: u16, args: &[&std::ffi::OsStr]) -> String {
        self.refused_in(&self.root.join("start"), port, args, &[])
    }

    /// [`Home::refused`], started in `start` with `env` set.
    fn refused_in(
        &self,
        start: &Path,
        port: u16,
        args: &[&std::ffi::OsStr],
        env: &[(&str, &std::ffi::OsStr)],
    ) -> String {
        let bind = format!("127.0.0.1:{port}");
        let mut argv: Vec<&std::ffi::OsStr> = vec!["--bind".as_ref(), bind.as_ref()];
        argv.extend_from_slice(args);
        let out = binary(&self.root, start, &argv)
            .envs(env.iter().copied())
            .output()
            .expect("run the blut-web binary");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{args:?} started: {stderr}");
        stderr
    }
}

impl Home {
    /// `blut-web --bind 127.0.0.1:0 --cli CLI --tokens tokens.toml`, the
    /// exec bridge without the GUI, started in `start` with `env` set.
    fn serve_bridge(
        &self,
        start: &Path,
        cli: &std::ffi::OsStr,
        env: &[(&str, &std::ffi::OsStr)],
    ) -> (Server, u16) {
        let root = &self.root;
        let tokens = root.join("tokens.toml");
        // The server logs on stdout.
        let log = root.join("stdout");
        let server = Server(
            binary(
                root,
                start,
                &[
                    "--bind".as_ref(),
                    "127.0.0.1:0".as_ref(),
                    "--cli".as_ref(),
                    cli,
                    "--tokens".as_ref(),
                    tokens.as_os_str(),
                ],
            )
            .envs(env.iter().copied())
            .stdout(std::fs::File::create(&log).unwrap())
            .stderr(std::fs::File::create(root.join("stderr")).unwrap())
            .spawn()
            .unwrap(),
        );
        // No launch URL without the GUI: the port is in the serving line.
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            let port = text
                .split_once("serving on http://127.0.0.1:")
                .and_then(|(_, rest)| {
                    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                    digits.parse().ok()
                });
            if let Some(port) = port {
                return (server, port);
            }
            assert!(
                Instant::now() < deadline,
                "not serving: {text}{}",
                std::fs::read_to_string(root.join("stderr")).unwrap_or_default()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// `POST path` with the JSON `body` on the server at `port`, over a real
/// socket, as `token`: the status line's code and the JSON answer.
fn post(port: u16, path: &str, token: &str, body: &Value) -> (u16, Value) {
    send(port, "POST", path, token, Some(body))
}

/// `GET path` on the server at `port`, as [`post`] does.
fn get(port: u16, path: &str, token: &str) -> (u16, Value) {
    send(port, "GET", path, token, None)
}

/// `method path`, with the JSON `body` if any, on the server at `port`,
/// over a real socket, as `token`: the status line's code and the JSON
/// answer.
fn send(port: u16, method: &str, path: &str, token: &str, body: Option<&Value>) -> (u16, Value) {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    let body = match body {
        Some(body) => {
            let body = body.to_string();
            format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        }
        None => "\r\n".to_string(),
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {token}\r\nConnection: close\r\n{body}"
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let code = answer
        .strip_prefix("HTTP/1.1 ")
        .and_then(|rest| rest.get(..3))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("{answer}"));
    let (_, json) = answer.split_once("\r\n\r\n").unwrap();
    (code, serde_json::from_str(json).unwrap_or(Value::Null))
}

/// A dry run of `plan.json` on the server at `port` of `home`, over a real
/// socket: the lines the CLI printed, read from the launch's log on this
/// host (no answer carries them).
fn dry_run_output(home: &Home, port: u16, token: &str) -> Vec<String> {
    let body = json!({"path": "plan.json", "sha256": sha256_hex(PLAN.as_bytes()), "dry_run": true});
    let (code, status) = post(port, "/api/plan/run", token, &body);
    assert_eq!(code, 200, "{status}");
    assert_eq!(status["exit_code"], 0, "{status}");
    assert!(status.get("log_tail").is_none(), "{status}");
    let log = format!("{}.log", status["launch"].as_str().unwrap());
    let mut pending = vec![home.root.clone()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() && !path.is_symlink() {
                pending.push(path);
            } else if path.file_name().is_some_and(|n| n == log.as_str()) {
                let text = std::fs::read_to_string(&path).unwrap();
                return text.lines().map(str::to_string).collect();
            }
        }
    }
    panic!("no {log} under {}", home.root.display());
}

#[cfg(unix)]
#[test]
fn a_relative_cli_is_the_start_directorys_never_the_workspaces() {
    // `--cli bin/blut`: the start directory and the workspace both have
    // one. A run starts from the workspace, and still runs the start
    // directory's.
    let home = Home::new();
    let (server, port, token) = home.serve(&["--cli", "bin/blut"], None);
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(printed, ["RAN-START"], "{printed:?}");
    drop(server);

    // With the start directory's gone, the workspace's is still never
    // taken: blut-web refuses to start, before it binds anything.
    std::fs::remove_file(home.root.join("start/bin/blut")).unwrap();
    let (_held, port) = held_port();
    let why = home.refused(
        port,
        &[
            "--workspace".as_ref(),
            home.root.join("ws").as_os_str(),
            "--cli".as_ref(),
            "bin/blut".as_ref(),
        ],
    );
    assert!(why.contains("--cli bin/blut"), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
}

#[cfg(unix)]
#[test]
fn a_bare_cli_is_never_found_through_a_relative_path_entry() {
    // `--cli blut` with `PATH=bin:<abs>:/usr/bin:/bin`: `bin` is relative,
    // and both the start directory and the workspace have a `bin/blut`.
    let home = Home::new();
    let path = std::env::join_paths([
        PathBuf::from("bin"),
        home.root.join("abs"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let (_server, port, token) = home.serve(&["--cli", "blut"], Some(path.as_os_str()));
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(printed, ["RAN-ABSOLUTE"], "{printed:?}");
}

/// `dirs` as a launcher passes a search list: each the canonical path it
/// leads to, a repeat dropped, joined with `:`.
fn canonical_list(dirs: &[&str]) -> String {
    let mut kept: Vec<String> = Vec::new();
    for dir in dirs {
        let real = Path::new(dir).canonicalize().unwrap().display().to_string();
        if !kept.contains(&real) {
            kept.push(real);
        }
    }
    kept.join(":")
}

/// A CLI, outside the workspace, that starts a bare `helper` and prints its
/// library and module search lists. The workspace has a `bin/helper` and
/// `abs` a `helper` and a `lib` directory.
#[cfg(unix)]
fn search_list_home() -> (Home, PathBuf) {
    let home = Home::new();
    let root = &home.root;
    executable(
        &root.join("ws/bin/helper"),
        "#!/bin/sh\necho RAN-WORKSPACE-HELPER\n",
    );
    executable(
        &root.join("abs/helper"),
        "#!/bin/sh\necho RAN-ABSOLUTE-HELPER\n",
    );
    std::fs::create_dir_all(root.join("abs/lib")).unwrap();
    let cli = root.join("cli/blut");
    executable(
        &cli,
        "#!/bin/sh\nhelper\necho \"LD=${LD_LIBRARY_PATH-unset}\"\necho \"PY=${PYTHONPATH-unset}\"\n",
    );
    (home, cli)
}

#[cfg(unix)]
#[test]
fn a_run_finds_no_program_library_or_module_through_a_relative_search_entry() {
    // The server's PATH, LD_LIBRARY_PATH and PYTHONPATH each hold a relative
    // or an empty entry, and the workspace, where a run starts, has a
    // `bin/helper`. The dynamic loader splits LD_LIBRARY_PATH at `;` as
    // well as `:`: `<abs>/lib;lib` is two entries to it, one relative.
    let (home, cli) = search_list_home();
    let root = &home.root;
    let path = std::env::join_paths([
        PathBuf::from("bin"),
        PathBuf::new(),
        root.join("abs"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let lib = std::ffi::OsString::from(format!("lib::{};lib;", root.join("abs/lib").display()));
    let py = std::ffi::OsString::from("py:.");
    let (_server, port, token) = home.serve_with(
        &["--cli", cli.to_str().unwrap()],
        &[
            ("PATH", path.as_os_str()),
            ("LD_LIBRARY_PATH", lib.as_os_str()),
            ("PYTHONPATH", py.as_os_str()),
        ],
        &root.join("state/web-gui"),
    );
    // Each list keeps its absolute entries; one with none is not set.
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(
        printed,
        [
            "RAN-ABSOLUTE-HELPER".to_string(),
            format!("LD={}", root.join("abs/lib").display()),
            "PY=unset".to_string(),
        ],
        "{printed:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_run_finds_nothing_through_a_search_entry_in_the_workspace() {
    // The same lists, every entry absolute, but the first of each leads
    // into the workspace: the server's own environment names it.
    let (home, cli) = search_list_home();
    let root = &home.root;
    std::fs::create_dir_all(root.join("ws/lib")).unwrap();
    std::fs::create_dir_all(root.join("ws/py")).unwrap();
    let path = std::env::join_paths([
        root.join("ws/bin"),
        root.join("abs"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let lib = std::env::join_paths([root.join("ws/lib"), root.join("abs/lib")]).unwrap();
    let py = root.join("ws/py").into_os_string();
    let (_server, port, token) = home.serve_with(
        &["--cli", cli.to_str().unwrap()],
        &[
            ("PATH", path.as_os_str()),
            ("LD_LIBRARY_PATH", lib.as_os_str()),
            ("PYTHONPATH", py.as_os_str()),
        ],
        &root.join("state/web-gui"),
    );
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(
        printed,
        [
            "RAN-ABSOLUTE-HELPER".to_string(),
            format!("LD={}", root.join("abs/lib").display()),
            "PY=unset".to_string(),
        ],
        "{printed:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_search_entry_is_the_directory_it_led_to_at_start_up() {
    use std::os::unix::fs::symlink;
    // `PATH=<ws>/tools/bin:…`, where the workspace's `tools` is a link to a
    // toolchain vendored outside it, with a `bin/helper`.
    let (home, cli) = search_list_home();
    let root = &home.root;
    executable(
        &root.join("vendored/bin/helper"),
        "#!/bin/sh\necho RAN-VENDORED-HELPER\n",
    );
    symlink(root.join("vendored"), root.join("ws/tools")).unwrap();
    let path = std::env::join_paths([
        root.join("ws/tools/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let (_server, port, token) = home.serve_with(
        &["--cli", cli.to_str().unwrap()],
        &[("PATH", path.as_os_str())],
        &root.join("state/web-gui"),
    );
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(printed[0], "RAN-VENDORED-HELPER", "{printed:?}");
    // A checkout then makes `tools` a real directory in the workspace, with
    // a `bin/helper` of its own. A run still searches the directory the
    // entry led to at start-up.
    std::fs::remove_file(root.join("ws/tools")).unwrap();
    executable(
        &root.join("ws/tools/bin/helper"),
        "#!/bin/sh\necho RAN-WORKSPACE-HELPER\n",
    );
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(printed[0], "RAN-VENDORED-HELPER", "{printed:?}");
}

/// A CLI, outside the workspace, that prints the variables a run must not
/// take from its working directory, one per line.
#[cfg(unix)]
const SHOW_ENV_CLI: &str = r#"#!/bin/sh
echo "CWD=$(pwd)"
for v in LD_PRELOAD LD_AUDIT BLUT_SYSTEMCTL BLUT_TRAIN_PYTHON BLUT_USER_RECIPES_DIR \
    XDG_CACHE_HOME BLUT_MODEL_GATE_CMD BASH_ENV GCONV_PATH; do
  eval "echo \"$v=\${$v-unset}\""
done
"#;

#[cfg(unix)]
#[test]
fn a_run_gets_no_relative_path_or_loader_entry_from_the_environment() {
    // The server, started in `start`, has relative values in variables a
    // program reads one file, directory or program from, relative library
    // lists the loader loads into every program, and a command line. A run
    // starts in the workspace, where each would name something else.
    let home = Home::new();
    let root = &home.root;
    let cli = root.join("cli/blut");
    executable(&cli, &bridge_cli(root, SHOW_ENV_CLI));
    let start = root.join("start");
    let tokens = root.join("tokens.toml");
    let env: Vec<(&str, std::ffi::OsString)> = vec![
        ("LD_PRELOAD", "lib/preload.so".into()),
        ("LD_AUDIT", "lib/audit.so".into()),
        ("BLUT_SYSTEMCTL", "bin/systemctl".into()),
        ("BLUT_TRAIN_PYTHON", "venv/bin/python".into()),
        ("BLUT_USER_RECIPES_DIR", "recipes".into()),
        ("XDG_CACHE_HOME", "cache".into()),
        ("BLUT_MODEL_GATE_CMD", "python gate.py".into()),
        ("BASH_ENV", "lib/env.sh".into()),
        ("GCONV_PATH", "gconv".into()),
    ];
    let env: Vec<(&str, &std::ffi::OsStr)> = env.iter().map(|(k, v)| (*k, v.as_os_str())).collect();
    let (_server, port, token) = home.serve_with(
        &[
            "--cli",
            cli.to_str().unwrap(),
            "--tokens",
            tokens.to_str().unwrap(),
        ],
        &env,
        &root.join("state/web-gui"),
    );
    // A relative path is the start directory's, as blut-web reads it, and
    // so is the file bash sources; the loader lists, the relative XDG
    // directory, the relative module path `iconv` searches and the command
    // line are not passed.
    let at_start = |rel: &str| start.join(rel).display().to_string();
    let expected = |cwd: &Path, gate: &str| {
        vec![
            format!("CWD={}", cwd.display()),
            "LD_PRELOAD=unset".to_string(),
            "LD_AUDIT=unset".to_string(),
            format!("BLUT_SYSTEMCTL={}", at_start("bin/systemctl")),
            format!("BLUT_TRAIN_PYTHON={}", at_start("venv/bin/python")),
            format!("BLUT_USER_RECIPES_DIR={}", at_start("recipes")),
            "XDG_CACHE_HOME=unset".to_string(),
            format!("BLUT_MODEL_GATE_CMD={gate}"),
            format!("BASH_ENV={}", at_start("lib/env.sh")),
            "GCONV_PATH=unset".to_string(),
        ]
    };
    assert_eq!(
        dry_run_output(&home, port, &token),
        expected(&root.join("ws"), "unset")
    );
    // The exec bridge runs in the start directory, where the command line
    // means what it meant, and gets it.
    let printed: Vec<String> = bridge_cancel(root, port)
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(printed, expected(&start, "python gate.py"));
}

#[cfg(unix)]
#[test]
fn with_the_gui_the_exec_bridge_runs_outside_the_workspace_with_the_runs_environment() {
    // blut-web is started inside the workspace, with relative PATH and
    // PYTHONPATH entries, and the workspace has a `bin/helper`. The CLI is
    // outside, and prints what it finds and where it runs.
    let home = Home::new();
    let root = &home.root;
    let ws = root.join("ws");
    executable(
        &ws.join("bin/helper"),
        "#!/bin/sh\necho RAN-WORKSPACE-HELPER\n",
    );
    // One printf: a launch's log is read as soon as it ends a line.
    let cli = root.join("cli/blut");
    executable(
        &cli,
        &bridge_cli(
            root,
            "#!/bin/sh\nfound=$(helper 2>/dev/null || echo NO-HELPER)\n\
             printf '%s\\nCWD=%s\\nPATH=%s\\nPY=%s\\n' \"$found\" \"$(pwd)\" \"$PATH\" \
             \"${PYTHONPATH-unset}\"\n",
        ),
    );
    let path = std::ffi::OsString::from("bin:/usr/bin:/bin");
    let py = std::ffi::OsString::from("py:.");
    let env = [("PATH", path.as_os_str()), ("PYTHONPATH", py.as_os_str())];
    let tokens = root.join("tokens.toml");
    let state = root.join("state/web-gui");
    let (server, port, token) = home.serve_in(
        &ws,
        &[
            "--cli",
            cli.to_str().unwrap(),
            "--tokens",
            tokens.to_str().unwrap(),
        ],
        &env,
        &state,
    );
    let printed = |cwd: &Path| {
        format!(
            "NO-HELPER\nCWD={}\nPATH={}\nPY=unset\n",
            cwd.display(),
            canonical_list(&["/usr/bin", "/bin"])
        )
    };
    // A run starts in the workspace; the bridge, with no directory of its
    // own outside the workspace, in the state dir. Neither finds the
    // workspace's helper.
    assert_eq!(
        dry_run_output(&home, port, &token).join("\n") + "\n",
        printed(&ws)
    );
    assert_eq!(bridge_cancel(root, port), printed(&state));
    assert_eq!(bridge_launch(root, port), printed(&state));
    drop(server);

    // Without the GUI there is no workspace to keep it out of: the bridge
    // runs in blut-web's directory with its environment, as in 0.4.
    let (_server, port) = home.serve_bridge(&ws, cli.as_os_str(), &env);
    assert_eq!(
        bridge_cancel(root, port),
        format!(
            "RAN-WORKSPACE-HELPER\nCWD={}\nPATH=bin:/usr/bin:/bin\nPY=py:.\n",
            ws.display()
        )
    );
}

#[cfg(unix)]
#[test]
fn a_relative_audit_path_still_hands_the_cli_a_snapshot_it_can_read() {
    // `--audit state/audit.jsonl`, from the start directory: the state dir,
    // and the snapshot in it, are there, not in the workspace the CLI runs
    // in.
    let home = Home::new();
    let cli = home.root.join("cli/blut");
    executable(
        &cli,
        "#!/bin/sh\ncase \"$3\" in /*) echo ABSOLUTE ;; *) echo RELATIVE ;; esac\n\
         if [ -r \"$3\" ]; then echo SNAPSHOT-READ; else echo SNAPSHOT-MISSING; fi\n",
    );
    let (_server, port, token) = home.serve_with(
        &[
            "--cli",
            cli.to_str().unwrap(),
            "--audit",
            "state/audit.jsonl",
        ],
        &[],
        &home.root.join("start/state/web-gui"),
    );
    let printed = dry_run_output(&home, port, &token);
    assert_eq!(printed, ["ABSOLUTE", "SNAPSHOT-READ"], "{printed:?}");
}

/// `script`, a `#!/bin/sh` CLI, which started as `blut cancel` prints to
/// `<root>/cancelled` instead: the exec bridge relays nothing the CLI
/// prints (docs/EXPORT_BOUNDARY.md), so [`bridge_cancel`] reads it there.
fn bridge_cli(root: &Path, script: &str) -> String {
    let body = script
        .strip_prefix("#!/bin/sh\n")
        .expect("a #!/bin/sh script");
    format!(
        "#!/bin/sh\nif [ \"$1\" = cancel ]; then exec > '{}'; fi\n{body}",
        root.join("cancelled").display()
    )
}

/// A fake `blut` that prints `name` ([`bridge_cli`]).
fn fake_blut(root: &Path, name: &str) -> String {
    bridge_cli(root, &format!("#!/bin/sh\necho {name}\n"))
}

/// `POST /api/jobs/j1/cancel` through the exec bridge, as [`OPERATOR`],
/// for a job `j1` of `default` that the export boundary allows: what the
/// CLI, a [`bridge_cli`], printed. Cancel runs the CLI and waits for it, and
/// relays none of its output.
fn bridge_cancel(root: &Path, port: u16) -> String {
    let job = root.join("data/train-jobs/j1");
    std::fs::create_dir_all(&job).unwrap();
    std::fs::write(job.join("tenant"), "default\n").unwrap();
    // Its launch wrote its v2 custody record (docs/EXPORT_BOUNDARY.md §6.2).
    if !job.join("custody.json").exists() {
        blut::lineage_db::LineageDb::open_at(root.join("data/lineage.db"))
            .unwrap()
            .record_open_custody(&job)
            .unwrap();
    }
    let cancelled = root.join("cancelled");
    let _ = std::fs::remove_file(&cancelled);
    let (code, answer) = post(port, "/api/jobs/j1/cancel", OPERATOR, &json!({}));
    assert_eq!(code, 200, "{answer}");
    assert_eq!(answer["job"], "j1", "{answer}");
    assert!(answer.get("stdout").is_none(), "relayed: {answer}");
    std::fs::read_to_string(&cancelled).unwrap()
}

/// `POST /api/jobs {"recipe": "r"}` through the exec bridge, as
/// [`OPERATOR`]: what the CLI, started detached, wrote to its log in
/// `state/web-launches` (the answer does not name the log).
fn bridge_launch(root: &Path, port: u16) -> String {
    let (code, answer) = post(port, "/api/jobs", OPERATOR, &json!({"recipe": "r"}));
    assert_eq!(code, 202, "{answer}");
    let dir = root.join("state/web-launches");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let text = dir
            .read_dir()
            .ok()
            .and_then(|d| {
                d.map(|e| e.unwrap().path())
                    .find(|p| p.to_string_lossy().ends_with("-r.log"))
            })
            .and_then(|log| std::fs::read_to_string(log).ok())
            .unwrap_or_default();
        if text.ends_with('\n') {
            return text;
        }
        assert!(
            Instant::now() < deadline,
            "no finished launch log in {}",
            dir.display()
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(unix)]
#[test]
fn a_symlink_retargeted_after_start_up_changes_nothing_that_runs() {
    use std::os::unix::fs::symlink;
    // `--cli opt-bin/blut`, a link to a link in the workspace, which leads
    // out again to `abs/blut`.
    let home = Home::new();
    let root = &home.root;
    std::fs::create_dir_all(root.join("ws/tools")).unwrap();
    std::fs::create_dir_all(root.join("opt-bin")).unwrap();
    symlink(root.join("abs/blut"), root.join("ws/tools/blut")).unwrap();
    symlink(root.join("ws/tools/blut"), root.join("opt-bin/blut")).unwrap();
    let cli = root.join("opt-bin/blut");
    let tokens = root.join("tokens.toml");
    let (_server, port, token) = home.serve(
        &[
            "--cli",
            cli.to_str().unwrap(),
            "--tokens",
            tokens.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(dry_run_output(&home, port, &token), ["RAN-ABSOLUTE"]);
    // The link in the workspace is pointed at the workspace's own `blut`.
    // A run, and the exec bridge, still start the file found at start-up.
    std::fs::remove_file(root.join("ws/tools/blut")).unwrap();
    symlink(root.join("ws/bin/blut"), root.join("ws/tools/blut")).unwrap();
    assert_eq!(dry_run_output(&home, port, &token), ["RAN-ABSOLUTE"]);
    assert_eq!(bridge_cancel(root, port), "RAN-ABSOLUTE\n");
}

#[cfg(unix)]
#[test]
fn the_exec_bridge_starts_the_cli_resolved_at_start_up() {
    // `--cli blut` with `PATH=bin:<abs>:/usr/bin:/bin` resolves to
    // `<abs>/blut` at start-up. Started by the name given, the bridge (no
    // working directory of its own) would find the start directory's
    // `bin/blut` through the relative entry instead.
    let home = Home::new();
    let path = std::env::join_paths([
        PathBuf::from("bin"),
        home.root.join("abs"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let tokens = home.root.join("tokens.toml");
    let (_server, port, token) = home.serve(
        &["--cli", "blut", "--tokens", tokens.to_str().unwrap()],
        Some(path.as_os_str()),
    );
    // The GUI, a cancel and a recipe launch: one file.
    assert_eq!(dry_run_output(&home, port, &token), ["RAN-ABSOLUTE"]);
    assert_eq!(bridge_cancel(&home.root, port), "RAN-ABSOLUTE\n");
    assert_eq!(bridge_launch(&home.root, port), "RAN-ABSOLUTE\n");
}

#[cfg(unix)]
#[test]
fn without_the_gui_the_exec_bridge_starts_the_cli_by_the_name_given() {
    use std::os::unix::fs::symlink;
    // No --workspace: `--cli opt/blut`, a link an upgrade points at a new
    // version while the server runs. There is no workspace to protect, so
    // the bridge looks the name up each time, as in 0.4, and follows it.
    let home = Home::new();
    let root = &home.root;
    executable(&root.join("v1/blut"), &fake_blut(root, "V1"));
    executable(&root.join("v2/blut"), &fake_blut(root, "V2"));
    std::fs::create_dir_all(root.join("opt")).unwrap();
    let link = root.join("opt/blut");
    symlink(root.join("v1/blut"), &link).unwrap();
    let (_server, port) = home.serve_bridge(&root.join("start"), link.as_os_str(), &[]);
    assert_eq!(bridge_cancel(root, port), "V1\n");
    std::fs::remove_file(&link).unwrap();
    symlink(root.join("v2/blut"), &link).unwrap();
    assert_eq!(bridge_cancel(root, port), "V2\n");
    assert_eq!(bridge_launch(root, port), "V2\n");
}

/// A port held by this test on loopback for as long as the listener lives.
fn held_port() -> (std::net::TcpListener, u16) {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

#[cfg(unix)]
#[test]
fn the_binary_refuses_a_cli_or_dsl_it_cannot_resolve_or_in_the_workspace_before_binding() {
    let home = Home::new();
    let ws = home.root.join("ws");
    let in_ws = ws.join("bin/blut");
    let (_held, port) = held_port();
    let gui = |extra: &[&std::ffi::OsStr]| {
        let mut args: Vec<&std::ffi::OsStr> = vec!["--workspace".as_ref(), ws.as_os_str()];
        args.extend_from_slice(extra);
        home.refused(port, &args)
    };
    for (args, expect) in [
        (
            vec!["--cli".as_ref(), in_ws.as_os_str()],
            "inside the workspace",
        ),
        (
            vec!["--cli".as_ref(), "/nonexistent/blut-web-test/blut".as_ref()],
            "--cli",
        ),
        (
            vec!["--cli".as_ref(), "blut-web-test-no-such-program".as_ref()],
            "PATH",
        ),
        (
            vec![
                "--cli".as_ref(),
                "/bin/false".as_ref(),
                "--dsl".as_ref(),
                in_ws.as_os_str(),
            ],
            "inside the workspace",
        ),
        (
            vec![
                "--cli".as_ref(),
                "/bin/false".as_ref(),
                "--dsl".as_ref(),
                "/nonexistent/blut-dsl".as_ref(),
            ],
            "--dsl",
        ),
    ] {
        let why = gui(&args);
        assert!(why.contains(expect), "{args:?}: {why}");
        assert!(!why.contains("in use"), "{args:?} bound first: {why}");
    }
    // The controls, on the same held port, get as far as the bind: a CLI
    // outside with blut-dsl missing (a warning only), and, without the
    // GUI, a CLI that is not found (a warning only, as in 0.4).
    let why = gui(&[
        "--cli".as_ref(),
        "/bin/false".as_ref(),
        "--dsl".as_ref(),
        "blut-web-test-no-such-dsl".as_ref(),
    ]);
    assert!(why.contains("bind"), "{why}");
    let why = home.refused(
        port,
        &["--cli".as_ref(), "blut-web-test-no-such-program".as_ref()],
    );
    assert!(why.contains("bind"), "{why}");
}

#[cfg(unix)]
#[test]
fn started_in_the_workspace_a_run_uses_the_files_blut_web_reads() {
    // `cd ws && blut-web --workspace ws`, with relative BLUT settings: to
    // blut-web each names a file in the workspace, and so it does to a run
    // and to the exec bridge, which run elsewhere.
    let home = Home::new();
    let root = &home.root;
    let ws = root.join("ws");
    let cli = root.join("cli/blut");
    executable(
        &cli,
        &bridge_cli(
            root,
            "#!/bin/sh\nprintf 'RECIPES=%s\\nLEDGER=%s\\n' \"${BLUT_USER_RECIPES_DIR-unset}\" \
             \"${BLUT_COST_LEDGER-unset}\"\n",
        ),
    );
    let tokens = root.join("tokens.toml");
    let env: [(&str, &std::ffi::OsStr); 2] = [
        ("BLUT_USER_RECIPES_DIR", "recipes".as_ref()),
        ("BLUT_COST_LEDGER", "ledger.jsonl".as_ref()),
    ];
    let (_server, port, token) = home.serve_in(
        &ws,
        &[
            "--cli",
            cli.to_str().unwrap(),
            "--tokens",
            tokens.to_str().unwrap(),
        ],
        &env,
        &root.join("state/web-gui"),
    );
    let expected = format!(
        "RECIPES={}\nLEDGER={}\n",
        ws.join("recipes").display(),
        ws.join("ledger.jsonl").display()
    );
    assert_eq!(
        dry_run_output(&home, port, &token).join("\n") + "\n",
        expected
    );
    assert_eq!(bridge_cancel(root, port), expected);
}

#[cfg(unix)]
#[test]
fn the_binary_refuses_a_blut_program_or_script_in_the_workspace_before_binding() {
    let home = Home::new();
    let root = &home.root;
    let ws = root.join("ws");
    let python = ws.join("venv/bin/python");
    executable(&python, "#!/bin/sh\n");
    let cli = root.join("abs/blut");
    let args: [&std::ffi::OsStr; 4] = [
        "--workspace".as_ref(),
        ws.as_os_str(),
        "--cli".as_ref(),
        cli.as_os_str(),
    ];
    let (_held, port) = held_port();
    // An interpreter in the workspace, named by its absolute path, as a
    // `--cli` there would be.
    let why = home.refused_in(
        &root.join("start"),
        port,
        &args,
        &[("BLUT_TRAIN_PYTHON", python.as_os_str())],
    );
    let expect = format!(
        "BLUT_TRAIN_PYTHON: {} leads into the workspace",
        python.display()
    );
    assert!(why.contains(&expect), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
    // A relative program, from blut-web started in the workspace.
    let why = home.refused_in(
        &ws,
        port,
        &args,
        &[("BLUT_SYSTEMCTL", "bin/systemctl".as_ref())],
    );
    let expect = format!(
        "BLUT_SYSTEMCTL: {} leads into the workspace",
        ws.join("bin/systemctl").display()
    );
    assert!(why.contains(&expect), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
    // The llama.cpp checkout BLUT runs tools from, the home directory
    // (Python's user site) and Git's configuration directory, there.
    for (name, value) in [
        ("BLUT_LLAMACPP_DIR", ws.join("llama.cpp")),
        ("HOME", ws.clone()),
        ("XDG_CONFIG_HOME", ws.join(".config")),
    ] {
        let why = home.refused_in(
            &root.join("start"),
            port,
            &args,
            &[(name, value.as_os_str())],
        );
        let expect = format!("{name}: {} leads into the workspace", value.display());
        assert!(why.contains(&expect), "{why}");
        assert!(!why.contains("in use"), "it bound first: {why}");
    }
    // The control: a bare name gets as far as the bind.
    let why = home.refused_in(
        &ws,
        port,
        &args,
        &[("BLUT_SYSTEMCTL", "systemctl".as_ref())],
    );
    assert!(why.contains("bind"), "{why}");
}

/// This user's home directory in the user database (`getent passwd`), which
/// a program takes when `HOME` is unset; `None` when it cannot be read.
#[cfg(unix)]
fn user_database_home() -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt as _;
    let uid = std::fs::metadata("/proc/self").ok()?.uid();
    let out = Command::new("getent")
        .args(["passwd", &uid.to_string()])
        .stdin(Stdio::null())
        .output()
        .ok()?;
    let line = String::from_utf8(out.stdout).ok()?;
    let home = PathBuf::from(line.trim_end().split(':').nth(5)?);
    (out.status.success() && home.is_absolute() && home.is_dir()).then_some(home)
}

/// `Launcher::from_env` checks the user database's home directory when
/// `HOME` is unset: the real binary, with no `HOME`, is given that
/// directory as its workspace and refuses it before it binds. Nothing is
/// written there: the refusal comes before the state dir, the audit log
/// (in the fixture) or anything else is made.
#[cfg(unix)]
#[test]
fn the_binary_with_home_unset_refuses_the_user_databases_home_as_the_workspace() {
    let Some(passwd_home) = user_database_home() else {
        eprintln!("skipped: this user's home directory is not in the user database");
        return;
    };
    let home = Home::new();
    let root = &home.root;
    let cli = root.join("abs/blut");
    if cli.starts_with(&passwd_home) || root.starts_with(&passwd_home) {
        eprintln!(
            "skipped: the fixture lies in {}, which the test gives as the workspace",
            passwd_home.display()
        );
        return;
    }
    let (_held, port) = held_port();
    let bind = format!("127.0.0.1:{port}");
    // `--dsl` named outside it, so blut-dsl in `~/.cargo/bin` is not what
    // is refused first.
    let args: [&std::ffi::OsStr; 8] = [
        "--bind".as_ref(),
        bind.as_ref(),
        "--workspace".as_ref(),
        passwd_home.as_os_str(),
        "--cli".as_ref(),
        cli.as_os_str(),
        "--dsl".as_ref(),
        cli.as_os_str(),
    ];
    let out = binary(root, &root.join("start"), &args)
        .env_remove("HOME")
        .output()
        .expect("run the blut-web binary");
    let why = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "it started: {why}");
    let expect = format!(
        "HOME: unset or empty, so a program takes the user database's home directory, \
         and {} leads into the workspace; set HOME",
        passwd_home.display()
    );
    assert!(why.contains(&expect), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
}

/// The editor's tools, faked: the CLI's `plan check` and `catalog export`
/// and `blut-dsl` each write their working directory and the variables a
/// launcher changes to `@REC@/<plan|catalog|dsl>`, then print an answer.
#[cfg(unix)]
const TOOL_CLI: &str = r#"#!/bin/sh
case "$1" in plan|catalog) name=$1 ;; *) name=dsl ;; esac
{
  echo "CWD=$(pwd)"
  echo "PATH=$PATH"
  echo "LD_PRELOAD=${LD_PRELOAD-unset}"
  echo "BLUT_SYSTEMCTL=${BLUT_SYSTEMCTL-unset}"
} > "@REC@/$name"
case "$name" in
  plan) echo '{"accepted":true}' ;;
  catalog) echo '{"schema":"blut.catalog/v1","manifest_version":1,"stages":[],"recipes":[]}' ;;
  dsl) printf '%s' '{"name":"s","nodes":[],"edges":[]}' ;;
esac
"#;

#[cfg(unix)]
#[test]
fn the_editors_tools_start_through_the_launcher_outside_the_workspace() {
    // `plan check`, `catalog export` and `blut-dsl` are what a viewer's
    // token can start. The server's PATH has a relative entry, LD_PRELOAD
    // a relative library and BLUT_SYSTEMCTL a relative program.
    let home = Home::new();
    let root = &home.root;
    let ws = root.join("ws");
    let rec = root.join("rec");
    std::fs::create_dir_all(&rec).unwrap();
    let tool = TOOL_CLI.replace("@REC@", rec.to_str().unwrap());
    let cli = root.join("cli/blut");
    let dsl = root.join("cli/blut-dsl");
    executable(&cli, &tool);
    executable(&dsl, &tool);
    std::fs::write(ws.join("s.star"), "def build(args):\n    pass\n").unwrap();
    let path = std::env::join_paths([
        PathBuf::from("bin"),
        root.join("abs"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let args = [
        "--cli",
        cli.to_str().unwrap(),
        "--dsl",
        dsl.to_str().unwrap(),
    ];
    // Each tool, through the editor's routes: what it recorded.
    let tools = |port: u16, token: &str| -> Vec<String> {
        let (code, answer) = post(port, "/api/plan/check", token, &json!({"text": PLAN}));
        assert_eq!(code, 200, "{answer}");
        let (code, answer) = get(port, "/api/plan/catalog", token);
        assert_eq!(code, 200, "{answer}");
        let (code, answer) = post(port, "/api/plan/star", token, &json!({"path": "s.star"}));
        assert_eq!(code, 200, "{answer}");
        ["plan", "catalog", "dsl"]
            .map(|name| std::fs::read_to_string(rec.join(name)).unwrap())
            .to_vec()
    };
    let cut = canonical_list(&[root.join("abs").to_str().unwrap(), "/usr/bin", "/bin"]);
    let expected = |cwd: &Path, systemctl: &str| {
        format!(
            "CWD={}\nPATH={cut}\nLD_PRELOAD=unset\nBLUT_SYSTEMCTL={systemctl}\n",
            cwd.display()
        )
    };

    // Started outside the workspace: each tool runs in the start directory,
    // with the run's environment.
    let start = root.join("start");
    let (server, port, token) = home.serve_with(
        &args,
        &[
            ("PATH", path.as_os_str()),
            ("LD_PRELOAD", "lib/x.so".as_ref()),
            ("BLUT_SYSTEMCTL", "bin/systemctl".as_ref()),
        ],
        &root.join("state/web-gui"),
    );
    let systemctl = start.join("bin/systemctl").display().to_string();
    for seen in tools(port, &token) {
        assert_eq!(seen, expected(&start, &systemctl));
    }
    drop(server);

    // Started in the workspace (a state dir of its own, so its launch URL
    // is the only one there): each tool runs in the state dir.
    let audit = root.join("state2/audit.jsonl");
    let mut args = args.to_vec();
    args.extend(["--audit", audit.to_str().unwrap()]);
    let state = root.join("state2/web-gui");
    let (_server, port, token) = home.serve_in(
        &ws,
        &args,
        &[
            ("PATH", path.as_os_str()),
            ("LD_PRELOAD", "lib/x.so".as_ref()),
        ],
        &state,
    );
    for seen in tools(port, &token) {
        assert_eq!(seen, expected(&state, "unset"));
    }
}
