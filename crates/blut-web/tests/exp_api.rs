// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The experiment pages (EX-web, docs/EXPERIMENTS.md §9 "EX-web") over the
//! engine's experiment fixtures (tests/fixtures/exp at the repository root):
//! its ledger and job directories copied into a temp dir, a registry whose
//! `@champion` and arm aliases point where the ledger says, and a lineage
//! index of the ended jobs, as EX-view's own tests build them. Every state
//! directory is pointed there.
//!
//! The fixture is experiment `digits` with arms `conv` (the champion's,
//! with one live trial), `ctrl` (a control) and `wide` (killed);
//! experiment `ward` is in the restricted tenant `clinical/icu` and `odd` in
//! a tenant that does not parse.
//!
//! The routes must serve what `blut::exp::view` returns, as the engine's
//! goldens record it, and never an experiment of a tenant the web does not
//! show. tests/goldens/exp_curves.svg is the drawing of `ctrl`'s curves:
//! regenerate it with `cargo test --test exp_api -- --ignored regenerate`,
//! and only for an intended change.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use blut::exp::ledger::ExpLedger;
use blut::exp::view::{self, Sources, ViewOptions};
use blut_types::experiment::{
    ArmCreated, ArmDisposition, ArmState, Author, AuthorKind, CHAMPION_ALIAS, Direction, ExpRecord,
    ExperimentDeclared, MetricPolicy, MetricRole, MetricSet, ParentRef, ResolvedArm,
    ResolvedTarget, TrackerLinked, TrialEnded, TrialKeys, TrialOutcome, TrialPurpose, TrialQueued,
    TrialRole, TrialStarted,
};
use serde_json::{Value, json};
use tower::util::ServiceExt;

/// One test at a time: they share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const BOARD_GOLDEN: &str = include_str!("../../../tests/fixtures/exp/board.json");
const CURVES_GOLDEN: &str = "tests/goldens/exp_curves.svg";

/// The fixture's time base, 2026-12-01T10:00:00Z, in Unix seconds.
const T: i64 = 1_796_119_200;
const TENANT: &str = "default";
const EXP: &str = "digits";
const MODEL: &str = "digits";
/// The ended train jobs of `conv` and `ctrl`.
const J1: &str = "20261201-100100-000000001";
const J3: &str = "20261201-100200-000000003";
/// The live train job of `conv`.
const J7: &str = "20261201-103000-000000007";

const SECRET: &str = "exp-viewer-secret";

/// Text that is markup if it is not escaped.
const HOSTILE: &str = "<script>alert(1)</script>\" onerror=\"alert(2)";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/exp")
}

fn content_id(byte: &str) -> String {
    format!("sha256:{}", byte.repeat(64 / byte.len()))
}

/// Holds the test lock and points every state directory at a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// The engine's experiment fixture, with its registry and lineage index.
    fn fixture() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for sub in ["data", "jobs", "admission/history", "home"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let vars: Vec<(&'static str, OsString)> = vec![
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("experiments").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", root.join("no-systemd-run").into()),
            ("BLUT_BOOT_ID", "boot-1".into()),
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
        let sb = Self {
            dir,
            saved,
            _lock: lock,
        };
        copy_tree(&fixtures().join("jobs"), &sb.root().join("jobs"));
        // Each job carries its tenant, as every launch writes it: the export
        // boundary withholds a job no record gives a tenant.
        for job in [J1, J3, J7] {
            std::fs::write(sb.root().join("jobs").join(job).join("tenant"), TENANT).unwrap();
        }
        std::fs::copy(
            fixtures().join("exp-ledger.jsonl"),
            sb.root().join("data").join("exp-ledger.jsonl"),
        )
        .unwrap();
        // The registry: `@champion` is conv's checkpoint, and each scored
        // arm's alias points at its own, as the ledger records.
        let registry = blut::model_registry::open_at(&sb.root().join("registry.db")).unwrap();
        for (alias, hash) in [
            (CHAMPION_ALIAS.to_string(), content_id("a0")),
            ("arm.conv".to_string(), content_id("a0")),
            ("arm.ctrl".to_string(), content_id("b0")),
        ] {
            registry
                .execute_batch(&format!(
                    "INSERT OR REPLACE INTO model_pointers \
                     (tenant, name, alias, model_hash, updated_at) \
                     VALUES ('{TENANT}', '{MODEL}', '{alias}', '{hash}', {});",
                    T + 1100
                ))
                .unwrap();
        }
        drop(registry);
        // A duration history, which the queue's estimates read.
        let sample = blut_types::history::DurationSample::new(
            "20261130-090000-000000009",
            0,
            "make lint",
            blut_types::history::SampleOutcome::Done,
            60_000,
            (T as u64 + 3600) * 1000 - 86_400_000,
        );
        std::fs::write(
            sb.root().join("admission/history/durations.jsonl"),
            format!("{}\n", serde_json::to_string(&sample).unwrap()),
        )
        .unwrap();
        // The lineage index of the ended train jobs.
        let lineage =
            blut::lineage_db::LineageDb::open_at(sb.root().join("data").join("lineage.db"))
                .unwrap();
        for job in [J1, J3] {
            let rows = blut::framework::lineage::fold_metrics_at(&sb.root().join("jobs").join(job))
                .unwrap();
            lineage.record_metrics(&rows).unwrap();
        }
        // The export boundary names a job, and shows what it measured, only
        // when an Open custody record vouches for it: the jobs that kept
        // their directories carry one there, and the rest (the trial jobs
        // whose directories are gone, and the eval job of the first
        // champion's scorecard) in the index alone.
        for job in [J1, J3, J7] {
            lineage
                .record_run(&blut::lineage_db::RunRow {
                    job_id: job.into(),
                    recipe: "train_digits".into(),
                    tenant: TENANT.into(),
                    ..Default::default()
                })
                .unwrap();
            lineage
                .record_open_custody(&sb.root().join("jobs").join(job))
                .unwrap();
        }
        // Each checkpoint was computed by an open run whose file list is
        // known: the boundary withholds a hash it cannot trace.
        let producer = "20261130-000000-000000901";
        lineage
            .record_run(&blut::lineage_db::RunRow {
                job_id: producer.into(),
                recipe: "train_digits".into(),
                tenant: TENANT.into(),
                ..Default::default()
            })
            .unwrap();
        lineage.mirror_open_custody(producer).unwrap();
        for (i, model) in ["c0", "a0", "b0"].into_iter().enumerate() {
            let hash = model.repeat(32);
            lineage
                .record_artifact(&blut::lineage_db::ArtifactRow {
                    job_id: producer.into(),
                    stage_idx: i as i64,
                    stage_name: "train".into(),
                    content_hash: hash.clone(),
                    kind: "ckpt".into(),
                    schema_ver: 1,
                    sidecar_path: None,
                    produced_unix: Some(1),
                })
                .unwrap();
            lineage.record_artifact_digests(&hash, &[]).unwrap();
        }
        for job in [
            "20261201-100300-000000005",
            "20261201-100400-000000006",
            "20261201-101100-000000002",
            "20261201-101200-000000004",
            "20261201-100900-000000008",
        ] {
            lineage
                .record_run(&blut::lineage_db::RunRow {
                    job_id: job.into(),
                    recipe: "train_digits".into(),
                    tenant: TENANT.into(),
                    ..Default::default()
                })
                .unwrap();
            lineage.mirror_open_custody(job).unwrap();
        }
        sb
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        ExpLedger::at(self.root().join("data").join("exp-ledger.jsonl"))
            .append(&record.into())
            .unwrap();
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

/// A router in loopback dev mode (no token store), or with one viewer token
/// whose secret is [`SECRET`].
fn router(with_tokens: bool) -> axum::Router {
    let tokens = with_tokens.then(|| {
        let store = blut::rbac::TokenStore::parse(&format!(
            "[[token]]\nid=\"v\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"shared\"\n",
            blut::rbac::hash_token(SECRET)
        ))
        .expect("a valid token store");
        Arc::new(store)
    });
    blut_web::build_router(blut_web::AppState {
        tokens,
        lineage_path: None,
        cli: PathBuf::from("/bin/false"),
        audit_path: std::env::temp_dir().join("blut-web-exp-api-audit.jsonl"),
        triggers: Arc::new(blut::trigger::TriggerConfig::default()),
    })
}

/// A response's status, content type, headers we check and body.
struct Reply {
    status: StatusCode,
    kind: String,
    csp: Option<String>,
    body: String,
}

async fn send(app: axum::Router, method: Method, uri: &str, token: Option<&str>) -> Reply {
    let mut req = Request::builder().method(method).uri(uri);
    if let Some(token) = token {
        req = req.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let res = app.oneshot(req.body(Body::empty()).unwrap()).await.unwrap();
    let text = |name| {
        res.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let (status, kind, csp) = (
        res.status(),
        text(header::CONTENT_TYPE).unwrap_or_default(),
        text(header::CONTENT_SECURITY_POLICY),
    );
    let body = axum::body::to_bytes(res.into_body(), 1 << 22)
        .await
        .unwrap();
    Reply {
        status,
        kind,
        csp,
        body: String::from_utf8_lossy(&body).into_owned(),
    }
}

/// `GET uri` in loopback dev mode.
async fn get(uri: &str) -> Reply {
    send(router(false), Method::GET, uri, None).await
}

/// `GET uri` that must answer 200; its body.
async fn get_ok(uri: &str) -> String {
    let reply = get(uri).await;
    assert_eq!(reply.status, StatusCode::OK, "{uri}: {}", reply.body);
    reply.body
}

async fn get_json(uri: &str) -> Value {
    serde_json::from_str(&get_ok(uri).await).unwrap()
}

/// A board's JSON without its read time and the elapsed time of each trial
/// whose clock still runs, which are returned by trial id.
fn normalize(board: &mut Value) -> BTreeMap<String, u64> {
    board["generated_unix_ms"] = Value::Null;
    let mut running = BTreeMap::new();
    for arm in board["arms"].as_array_mut().unwrap() {
        normalize_trials(arm, &mut running);
    }
    running
}

fn normalize_trials(arm: &mut Value, running: &mut BTreeMap<String, u64>) {
    let Some(trials) = arm["trials"].as_array_mut() else {
        return;
    };
    for trial in trials {
        let live = matches!(
            trial["state"].as_str(),
            Some("running" | "held" | "paused" | "queued")
        );
        if live && let Some(ms) = trial["elapsed_ms"].as_u64() {
            running.insert(trial["trial_id"].as_str().unwrap().to_string(), ms);
            trial["elapsed_ms"] = Value::Null;
        }
    }
}

#[tokio::test]
async fn the_json_is_the_engine_view_and_its_golden() {
    let sb = Sandbox::fixture();
    let src = Sources::from_env().unwrap();
    let export = ViewOptions::export();

    // The board: the engine's golden, up to the time it is read at, and the
    // engine's view at exactly that time.
    let mut served = get_json("/api/exp/digits").await;
    assert_eq!(served["schema"], "blut.exp-board/v1");
    let at = served["generated_unix_ms"].as_u64().unwrap();
    let engine = view::board(&src, EXP, &export.clone().at_unix_ms(at))
        .unwrap()
        .unwrap();
    assert_eq!(served, serde_json::to_value(&engine).unwrap());
    let mut golden: Value = serde_json::from_str(BOARD_GOLDEN).unwrap();
    let then = normalize(&mut golden);
    let now = normalize(&mut served);
    assert_eq!(served, golden, "the served board is the engine's golden");
    assert_eq!(then.keys().collect::<Vec<_>>(), ["digits.conv.s2"]);
    assert_eq!(now.keys().collect::<Vec<_>>(), ["digits.conv.s2"]);
    assert!(now["digits.conv.s2"] >= then["digits.conv.s2"]);

    // The runs: the board's arms.
    let mut runs = get_json("/api/exp/digits/runs").await;
    let mut running = BTreeMap::new();
    for arm in runs.as_array_mut().unwrap() {
        normalize_trials(arm, &mut running);
    }
    assert_eq!(runs, golden["arms"]);

    // The list, the curves, the scorecard diff and the verdicts, which no
    // clock changes: the engine's views as they are.
    let list = get_json("/api/exp").await;
    let mut engine_list = view::list(&src, &export).unwrap();
    assert_eq!(engine_list.withheld_restricted, 2, "ward and odd");
    // No count of what was withheld leaves the box.
    engine_list.withheld_restricted = 0;
    assert_eq!(list, serde_json::to_value(&engine_list).unwrap());
    let names: Vec<&str> = list["experiments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["experiment"].as_str().unwrap())
        .collect();
    assert_eq!(names, [EXP]);
    assert_eq!(list["withheld_restricted"], 0, "no count leaves the box");

    let curves = get_json("/api/exp/digits/arms/ctrl/curves").await;
    let engine = view::curves(&src, EXP, "ctrl", None, &export)
        .unwrap()
        .unwrap();
    assert_eq!(curves, serde_json::to_value(&engine).unwrap());
    assert_eq!(curves["schema"], "blut.exp-curves/v1");
    assert_eq!(curves["champion_arm"], "conv");
    let sides: Vec<(&str, &str)> = curves["series"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["job_id"].as_str().unwrap(), s["source"].as_str().unwrap()))
        .collect();
    assert_eq!(
        sides,
        [(J1, "lineage"), (J7, "status_log"), (J3, "lineage")],
        "conv's ended and live train jobs, then ctrl's"
    );
    let lr = get_json("/api/exp/digits/arms/conv/curves?metric=lr").await;
    assert_eq!(
        lr,
        serde_json::to_value(
            view::curves(&src, EXP, "conv", Some("lr"), &export)
                .unwrap()
                .unwrap()
        )
        .unwrap()
    );
    assert_eq!(lr["metrics"], json!(["lr"]));

    for arm in ["conv", "ctrl", "wide"] {
        let diff = get_json(&format!("/api/exp/digits/arms/{arm}/scorecard")).await;
        let engine = view::scorecard_diff(&src, EXP, arm, &export)
            .unwrap()
            .unwrap();
        assert_eq!(diff, serde_json::to_value(&engine).unwrap(), "{arm}");
    }
    let verdicts = get_json("/api/exp/digits/verdicts").await;
    let engine = view::verdicts(&src, EXP, &export).unwrap().unwrap();
    assert_eq!(verdicts, serde_json::to_value(&engine).unwrap());
    assert_eq!(verdicts["verdicts"].as_array().unwrap().len(), 2);

    // tenant= keeps one tenant: the experiment's own shows the same board,
    // another one shows none of it.
    let mut scoped = get_json("/api/exp/digits?tenant=default").await;
    normalize(&mut scoped);
    assert_eq!(scoped, golden);
    let other = get("/api/exp/digits?tenant=lab").await;
    assert_eq!(other.status, StatusCode::NOT_FOUND, "{}", other.body);
    drop(sb);
}

#[tokio::test]
async fn the_fragments_escape_every_string_and_drop_javascript_links() {
    let sb = Sandbox::fixture();
    // Experiment `xss`: a metric, a hypothesis and a reason that are markup,
    // and a trial whose tracker links are `javascript:` and https.
    let job = "20261201-120000-000000010";
    // Its job carries an Open v2 custody record, as a launch writes it: the
    // export shows no trial of a job no record vouches for.
    let job_dir = sb.root().join("jobs").join(job);
    std::fs::create_dir_all(&job_dir).unwrap();
    let lineage =
        blut::lineage_db::LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
    lineage
        .record_run(&blut::lineage_db::RunRow {
            job_id: job.into(),
            recipe: "train_digits".into(),
            tenant: TENANT.into(),
            ..Default::default()
        })
        .unwrap();
    lineage.record_open_custody(&job_dir).unwrap();
    drop(lineage);
    let fp = content_id("ee");
    let metrics = MetricSet::new(vec![MetricPolicy::new(
        HOSTILE,
        Direction::Maximize,
        MetricRole::Target,
    )]);
    sb.append(ExperimentDeclared::new(
        TENANT,
        "xss",
        T + 3000,
        "train_digits",
        "xssmodel",
        "train",
        metrics,
    ));
    let resolved = ResolvedArm::new(
        "xss",
        "evil",
        "recipe:train_digits",
        json!({}),
        fp.clone(),
        ParentRef::new("@champion"),
    )
    .with_target(ResolvedTarget::new(
        "train_digits",
        "train",
        TrialKeys::new("seed"),
    ));
    sb.append(ArmCreated::new(
        TENANT,
        T + 3001,
        HOSTILE,
        Author::new(AuthorKind::User, "ana"),
        resolved,
    ));
    sb.append(
        TrialQueued::new(
            TENANT,
            "xss",
            T + 3002,
            "evil",
            0,
            0,
            TrialPurpose::Challenger,
        )
        .with_config_fingerprint(fp),
    );
    let started = TrialStarted::new(
        TENANT,
        "xss",
        T + 3003,
        "xss.evil.s0",
        TrialRole::Train,
        1,
        job,
    );
    sb.append(started.clone());
    sb.append(TrialEnded::new(&started, T + 3004, TrialOutcome::Failed));
    sb.append(ArmDisposition::new(
        TENANT,
        "xss",
        T + 3005,
        "evil",
        ArmState::Parked,
        HOSTILE,
        "ana",
    ));
    sb.append(
        TrackerLinked::new(TENANT, T + 3006, job, "lab", "mlflow", "run-x")
            .with_experiment("xss".to_string())
            .with_url("javascript:alert(3)".to_string()),
    );
    sb.append(
        TrackerLinked::new(TENANT, T + 3007, job, "lab2", "mlflow", "run-y")
            .with_experiment("xss".to_string())
            .with_url("https://ok.example/run?a=1&b=\"2\"".to_string()),
    );

    // The JSON carries the text as it is.
    let board = get_json("/api/exp/xss").await;
    assert_eq!(board["arms"][0]["reason"], HOSTILE);
    assert_eq!(board["policy"][0]["metric"], HOSTILE);

    for uri in ["/api/exp/xss?format=html", "/api/exp/xss/runs?format=html"] {
        let reply = get(uri).await;
        assert_eq!(reply.status, StatusCode::OK, "{uri}: {}", reply.body);
        assert_eq!(reply.kind, "text/html; charset=utf-8");
        assert!(
            reply.csp.as_deref().is_some_and(|c| c.contains("sandbox")),
            "a fragment opened directly runs nothing: {:?}",
            reply.csp
        );
        let html = reply.body;
        assert!(!html.contains("<script"), "{uri}: {html}");
        assert!(!html.contains("\" onerror="), "{uri}: {html}");
        assert!(!html.contains("javascript:"), "{uri}: {html}");
        assert!(
            html.contains("&lt;script&gt;alert(1)&lt;/script&gt;&quot; onerror=&quot;alert(2)"),
            "{uri}: {html}"
        );
        assert!(html.contains("lab run-x"), "the dropped link's text stays");
        assert!(
            html.contains(
                "<a href=\"https://ok.example/run?a=1&amp;b=&quot;2&quot;\" \
                 rel=\"noopener noreferrer\" target=\"_blank\">lab2 run-y</a>"
            ),
            "{uri}: {html}"
        );
        assert_eq!(html.matches("<a href=").count(), 1, "{uri}: {html}");
        assert!(
            html.contains("<a data-nav href=\"/exp?e=xss&amp;tenant=default&amp;arm=evil\">"),
            "{uri}: {html}"
        );
    }
    let board = get_ok("/api/exp/xss?format=html").await;
    assert!(
        board.contains(
            "&lt;script&gt;alert(1)&lt;/script&gt;&quot; onerror=&quot;alert(2) target maximize"
        ),
        "{board}"
    );
    drop(sb);
}

#[tokio::test]
async fn the_fragments_show_the_fixture() {
    let sb = Sandbox::fixture();
    let list = get_ok("/api/exp?format=html").await;
    assert!(
        list.contains("<a data-nav href=\"/exp?e=digits&amp;tenant=default\">digits</a>"),
        "{list}"
    );
    // No count of what is withheld leaves the box.
    assert!(!list.contains("withheld"), "{list}");

    let board = get_ok("/api/exp/digits?format=html").await;
    for needle in [
        "<dt>champion</dt><dd>a0a0a0a0a0a0, arm conv seed 0",
        "<dt>policy</dt><dd>promotion approve, level auto</dd>",
        "<tr class=\"arm promoted\"><td><a data-nav href=\"/exp?e=digits&amp;tenant=default&amp;arm=conv\">conv</a></td>",
        "<tr class=\"trial running\">",
        "<td class=\"verdict stale\">REPORTED (stale)</td>",
        "<a href=\"https://mlflow.example.org/#/runs/run-17\" rel=\"noopener noreferrer\" target=\"_blank\">lab run-17</a>",
        J7,
    ] {
        assert!(board.contains(needle), "`{needle}` in\n{board}");
    }
    let runs = get_ok("/api/exp/digits/runs?format=html").await;
    assert!(runs.starts_with("<table class=\"runs\">"), "{runs}");
    assert!(board.contains(&runs), "the board holds the runs table");

    let diff = get_ok("/api/exp/digits/arms/ctrl/scorecard?format=html").await;
    assert!(!diff.contains("NOT COMPARABLE"), "{diff}");
    assert!(diff.contains("<tr class=\"worse\"><td>accuracy</td><td>0.9375</td><td>0.8125</td><td class=\"delta\">-0.125</td></tr>"), "{diff}");
    assert!(diff.contains("<td>14ms</td><td>12.5ms</td>"), "{diff}");
    let wide = get_ok("/api/exp/digits/arms/wide/scorecard?format=html").await;
    assert!(wide.contains("NOT COMPARABLE"), "{wide}");
    assert!(wide.contains("<td>\u{2014}</td>"), "missing values: {wide}");

    let history = get_ok("/api/exp/digits/verdicts?format=html").await;
    let first = |needle: &str| {
        history
            .find(needle)
            .unwrap_or_else(|| panic!("{needle}: {history}"))
    };
    assert!(
        first("<tr class=\"move\">") < first("<tr class=\"verdict\">")
            && first("<tr class=\"verdict\">") < first("<tr class=\"verdict stale\">")
            && first("<tr class=\"verdict stale\">") < first("<tr class=\"move external\">"),
        "newest first: {history}"
    );
    drop(sb);
}

/// Write the curves golden. Run by hand, and only for an intended change.
#[tokio::test]
#[ignore = "writes tests/goldens/exp_curves.svg"]
async fn regenerate_curves_golden() {
    let sb = Sandbox::fixture();
    let svg = get_ok("/api/exp/digits/arms/ctrl/curves?format=html").await;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(CURVES_GOLDEN);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, svg).unwrap();
    drop(sb);
}

#[tokio::test]
async fn the_curves_drawing_is_its_golden() {
    let sb = Sandbox::fixture();
    let svg = get_ok("/api/exp/digits/arms/ctrl/curves?format=html").await;
    let golden = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(CURVES_GOLDEN))
        .expect("the golden exists")
        .replace("\r\n", "\n");
    assert!(
        svg == golden,
        "the drawing differs from {CURVES_GOLDEN}; regenerate it only if the change is \
         intended.\n--- golden ---\n{golden}--- served ---\n{svg}--- end ---"
    );
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("viewBox=\"0 0 720 300\" width=\"100%\""));
    assert_eq!(
        svg.matches("<polyline").count(),
        3,
        "conv s0, conv s2, ctrl s0"
    );
    assert_eq!(
        svg.matches("stroke-dasharray").count(),
        3,
        "two champion curves and its key"
    );
    // An arm whose train job left no curve shows the champion's alone.
    let wide = get_ok("/api/exp/digits/arms/wide/curves?format=html").await;
    assert_eq!(wide.matches("<polyline").count(), 2, "{wide}");
    assert!(!wide.contains("wide s0"), "{wide}");
    drop(sb);
}

#[tokio::test]
async fn a_hidden_tenant_reads_as_absent_and_bad_names_are_refused() {
    let sb = Sandbox::fixture();
    let absent = get("/api/exp/nosuch").await;
    assert_eq!(absent.status, StatusCode::NOT_FOUND);
    for uri in [
        "/api/exp/ward",
        "/api/exp/odd",
        "/api/exp/ward/runs",
        "/api/exp/ward/verdicts?format=html",
        "/api/exp/ward?tenant=clinical/icu",
        "/api/exp/digits?tenant=clinical/icu",
        "/api/exp/digits?tenant=bad/ten/ant",
    ] {
        let reply = get(uri).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{uri}");
        assert_eq!(
            reply.body, absent.body,
            "{uri}: the same 404 as an absent one"
        );
    }
    let absent_arm = get("/api/exp/nosuch/arms/conv/curves").await;
    assert_eq!(absent_arm.status, StatusCode::NOT_FOUND);
    for uri in [
        "/api/exp/digits/arms/nosuch/curves",
        "/api/exp/ward/arms/conv/curves",
        "/api/exp/odd/arms/conv/scorecard?format=html",
        "/api/exp/digits/arms/conv/scorecard?tenant=clinical/icu",
    ] {
        let reply = get(uri).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{uri}");
        assert_eq!(reply.body, absent_arm.body, "{uri}");
    }
    let hidden_list = get("/api/exp?tenant=clinical/icu").await;
    assert_eq!(hidden_list.status, StatusCode::NOT_FOUND);
    assert_eq!(hidden_list.body, absent.body);
    for list in [
        get_ok("/api/exp").await,
        get_ok("/api/exp?format=html").await,
    ] {
        assert!(list.contains(EXP), "{list}");
        assert!(
            !list.contains("ward") && !list.contains("clinical"),
            "{list}"
        );
        assert!(
            !list.contains("\"odd\"") && !list.contains(">odd<"),
            "{list}"
        );
    }

    let long = "x".repeat(65);
    for uri in [
        "/api/exp/..%2Fx",
        "/api/exp/a%20b",
        "/api/exp/a%2Fb/runs",
        "/api/exp/a.b/verdicts",
        &format!("/api/exp/{long}"),
        "/api/exp/digits/arms/a%20b/curves",
        "/api/exp/digits/arms/..%2F..%2Fetc/scorecard",
        "/api/exp/digits?format=xml",
        "/api/exp?format=text",
        "/api/exp/digits/arms/conv/curves?metric=%0Aloss",
        "/api/exp/digits/arms/conv/curves?metric=",
    ] {
        let reply = get(uri).await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{uri}: {}",
            reply.body
        );
    }
    drop(sb);
}

#[tokio::test]
async fn only_get_with_a_bearer_and_the_page_names_nothing() {
    let sb = Sandbox::fixture();
    let app = router(true);
    for uri in [
        "/api/exp",
        "/api/exp/digits",
        "/api/exp/digits/runs?format=html",
        "/api/exp/digits/arms/conv/curves",
        "/api/exp/digits/arms/conv/scorecard",
        "/api/exp/digits/verdicts",
    ] {
        let reply = send(app.clone(), Method::GET, uri, None).await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{uri}");
        let reply = send(app.clone(), Method::GET, uri, Some("not-the-secret")).await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{uri}");
        let reply = send(app.clone(), Method::GET, uri, Some(SECRET)).await;
        assert_eq!(reply.status, StatusCode::OK, "{uri}: {}", reply.body);
        for method in [Method::POST, Method::PUT, Method::DELETE, Method::PATCH] {
            let reply = send(app.clone(), method.clone(), uri, Some(SECRET)).await;
            assert_eq!(
                reply.status,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {uri}"
            );
        }
    }

    // The page: no token needed, and no data in it, whatever it is asked
    // for.
    for uri in [
        "/exp",
        "/exp?e=digits",
        "/exp?e=digits&arm=conv&tenant=default",
    ] {
        let reply = send(app.clone(), Method::GET, uri, None).await;
        assert_eq!(reply.status, StatusCode::OK, "{uri}");
        assert_eq!(reply.kind, "text/html; charset=utf-8");
        for name in [EXP, "conv", "ward", J1, J7] {
            assert!(!reply.body.contains(name), "{uri}: the page names `{name}`");
        }
        let csp = reply.csp.expect("the page has a content security policy");
        assert!(
            csp.starts_with("default-src 'none'; script-src 'sha256-"),
            "{csp}"
        );
        assert!(!csp.contains("unsafe"), "{csp}");
        assert!(reply.body.contains("/api/exp"), "it reads the API");
        assert!(reply.body.contains("Bearer "), "with the token typed in");
        assert!(
            !reply.body.contains("localStorage") && !reply.body.contains("sessionStorage"),
            "the token stays in memory"
        );
    }
    let reply = send(app.clone(), Method::POST, "/exp", None).await;
    assert_eq!(reply.status, StatusCode::METHOD_NOT_ALLOWED);
    drop(sb);
}

// ── read only ───────────────────────────────────────────────────────

type Tree = BTreeMap<PathBuf, (u64, Option<SystemTime>, Vec<u8>)>;

/// Every file of the stores (the ledger and lineage index in `data`, the
/// jobs, the admission state and the registry) but SQLite's `-wal` and
/// `-shm`, with its length, modification time and content.
fn stores(root: &Path) -> Tree {
    let mut out = Tree::new();
    let mut stack: Vec<PathBuf> = ["data", "jobs", "admission"]
        .iter()
        .map(|dir| root.join(dir))
        .collect();
    let mut files = vec![root.join("registry.db")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                files.push(path);
            }
        }
    }
    for path in files {
        let name = path.to_string_lossy().into_owned();
        if name.ends_with("-wal") || name.ends_with("-shm") {
            continue;
        }
        let meta = std::fs::metadata(&path).unwrap();
        out.insert(
            path.strip_prefix(root).unwrap().to_path_buf(),
            (
                meta.len(),
                meta.modified().ok(),
                std::fs::read(&path).unwrap(),
            ),
        );
    }
    out
}

#[tokio::test]
async fn reading_changes_no_store() {
    let sb = Sandbox::fixture();
    let before = stores(sb.root());
    for watched in [
        "data/exp-ledger.jsonl",
        "data/lineage.db",
        "registry.db",
        "admission/history/durations.jsonl",
    ] {
        assert!(
            before.contains_key(Path::new(watched)),
            "{watched} is watched"
        );
    }
    for path in [
        "/api/exp",
        "/api/exp/digits",
        "/api/exp/digits/runs",
        "/api/exp/digits/arms/ctrl/curves",
        "/api/exp/digits/arms/conv/curves",
        "/api/exp/digits/arms/conv/scorecard",
        "/api/exp/digits/verdicts",
        "/api/exp/ward",
        "/api/exp/nosuch/arms/conv/curves",
    ] {
        for query in ["", "?format=html", "?format=json&tenant=default"] {
            let reply = get(&format!("{path}{query}")).await;
            assert!(
                reply.status == StatusCode::OK || reply.status == StatusCode::NOT_FOUND,
                "{path}{query}: {}",
                reply.body
            );
        }
    }
    assert_eq!(get("/exp?e=digits").await.status, StatusCode::OK);
    let after = stores(sb.root());
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>(),
        "no file created or removed"
    );
    for (path, was) in &before {
        assert!(after.get(path) == Some(was), "{} changed", path.display());
    }
    drop(sb);
}
