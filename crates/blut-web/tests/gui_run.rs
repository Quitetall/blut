// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running a plan from the GUI (docs/GUI.md §4, package gui-run), against a
//! fake CLI: `POST /api/plan/run` copies the checked version to a snapshot
//! and runs `<cli> plan run SNAPSHOT --json --tenant default` detached (or
//! `--dry-run`, waited for), and `GET /api/plan/runs/{launch}` reports the
//! job id the CLI printed and the exit code its waiter recorded.

use std::path::{Path, PathBuf};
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
/// - `plan run SNAPSHOT --dry-run` prints what a dry run prints and exits
///   with the code in `dry-exit` (default 0);
/// - `plan run SNAPSHOT --json` prints `job    <id>` on stderr, waits for
///   `release` (20 s at most), copies the snapshot it was given to
///   `snapshot-seen`, prints the `blut.run-result/v1` line and exits with the
///   code in `exit-code` (default 0).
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
  exit "$(cat "$fx/dry-exit" 2>/dev/null || echo 0)"
fi
echo "recipe p" >&2
echo "job    20261222-000000-7" >&2
i=0
while [ ! -e "$fx/release" ] && [ "$i" -lt 400 ]; do sleep 0.05; i=$((i+1)); done
cp "$3" "$fx/snapshot-seen"
echo '{"schema":"blut.run-result/v1","job_id":"20261222-000000-7","state":"done"}'
exit "$(cat "$fx/exit-code" 2>/dev/null || echo 0)"
"#;

/// The fake CLI's path. It is written once per test binary, before any test
/// starts a process, and renamed into place: an executable written while
/// another thread forks can fail to start (ETXTBSY).
fn fake_cli() -> &'static Path {
    static CLI: OnceLock<PathBuf> = OnceLock::new();
    CLI.get_or_init(|| {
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
    /// The fixture dir: the fake CLI's files.
    root: PathBuf,
    workspace: PathBuf,
    audit: PathBuf,
    app: axum::Router,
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
    let fake = fake_cli();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let workspace = root.join("ws");
    std::fs::create_dir_all(workspace.join("plans")).unwrap();
    std::fs::write(workspace.join("plans/p.json"), PLAN).unwrap();
    let audit = root.join("state").join("audit.jsonl");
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
    let app = blut_web::build_app(state, Some(gui));
    Fixture {
        _dir: dir,
        root,
        workspace,
        audit,
        app,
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
    let launch = accepted["launch_id"].as_str().unwrap().to_string();
    assert!(blut_web::gui::run::valid_launch_id(&launch), "{launch}");
    let pid = accepted["pid"].as_u64().expect("the CLI's pid");

    // The CLI named its job and waits: the launch is running.
    let running = wait_for(&fx, &launch, |s| s["job_id"] == JOB).await;
    assert_eq!(running["state"], "running", "{running}");
    assert_eq!(running["launch_id"], launch.as_str());
    assert!(running.get("exit_code").is_none(), "{running}");

    // Edit the file while it runs: the run keeps the version that was
    // checked.
    std::fs::write(fx.workspace.join("plans/p.json"), "{\"edited\": true}\n").unwrap();
    std::fs::write(fx.root.join("release"), "").unwrap();
    let exited = wait_for(&fx, &launch, |s| s["state"] == "exited").await;
    assert_eq!(exited["exit_code"], 3, "{exited}");
    assert_eq!(exited["job_id"], JOB);
    let tail: Vec<&str> = exited["log_tail"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap())
        .collect();
    assert!(tail.contains(&"job    20261222-000000-7"), "{tail:?}");
    assert!(
        tail.last().unwrap().contains("blut.run-result/v1"),
        "{tail:?}"
    );

    // The CLI ran `plan run` on the snapshot, which holds the checked bytes.
    let snapshot = fx.runs().join(format!("{launch}.planspec.json"));
    assert_eq!(
        fx.file("argv").unwrap(),
        format!(
            "plan\nrun\n{}\n--json\n--tenant\ndefault\n",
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
    assert_eq!(fx.file("pid").unwrap().trim(), pid.to_string());
    if cfg!(target_os = "linux") {
        assert_eq!(
            fx.file("pgid").unwrap().trim(),
            pid.to_string(),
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
        message.contains(&plan_sha()),
        "names the version now: {message}"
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
    assert!(body.get("job_id").is_none(), "a dry run starts no job");
    assert!(
        body["log_tail"][0]
            .as_str()
            .unwrap()
            .starts_with("would launch p"),
        "{body}"
    );
    let launch = body["launch_id"].as_str().unwrap();
    let snapshot = fx.runs().join(format!("{launch}.planspec.json"));
    assert_eq!(
        fx.file("argv").unwrap(),
        format!(
            "plan\nrun\n{}\n--dry-run\n--tenant\ndefault\n",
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
    let launch = answer["launch_id"].as_str().unwrap();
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
    let missing = PathBuf::from("/nonexistent/blut-web-test/blut");
    let fx = fixture_with(Some(&missing), None);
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
    assert!(
        body["log_tail"][0]
            .as_str()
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
    let log = fx.runs().join(format!("{launch}.log"));
    std::fs::write(&log, "recipe p\njob    20261222-000000-9\nstage ok\n").unwrap();
    let (status, body) = status_of(&fx, launch).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["state"], "running", "{body}");
    assert_eq!(body["job_id"], "20261222-000000-9");
    std::fs::write(
        &log,
        "recipe p\njob    20261222-000000-9\nstage ok\n\
         {\"schema\":\"blut.run-result/v1\",\"job_id\":\"20261222-000000-9\",\"state\":\"failed\",\"error\":\"x\"}\n",
    )
    .unwrap();
    let (_, body) = status_of(&fx, launch).await;
    assert_eq!(body["state"], "exited", "{body}");
    assert!(body.get("exit_code").is_none(), "nobody recorded one");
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
