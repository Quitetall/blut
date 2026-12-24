// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut model list|show`, `--json` on `resolve` and `history`, and the
//! reserved-alias refusals (EX-model-cli), through the CLI in a child process:
//!
//! - `model list --json` matches `tests/goldens/model_list_v1.json` (times
//!   masked), and the text table has the brief's columns; a champion moved
//!   outside `blut exp` shows status `external`;
//! - `model show` lists a checkpoint's origins, pointers, card hash and the
//!   verdicts that cite it;
//! - promoting onto `@champion` or an arm alias is refused, naming
//!   `blut exp promote`, before any governance gate runs;
//! - `$BLUT_ACTOR` reaches `model history --json` through `blut exp promote`;
//! - resolving an arm alias at an unverified checkpoint warns on stderr.
//!
//! Every test points each state directory into its own temp dir, under one
//! lock. GOLD's `model_resolve_history_v1.txt` and `help_model.txt` are
//! checked by their own tests.
// The env lock is a std Mutex held across the awaited calls, as in the other
// env-pinning tests; no other task contends for it.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::exp::champion::{self, Sources};
use blut::exp::ledger::ExpLedger;
use blut::lineage_db::{ArtifactRow, LineageDb, RunRow};
use blut::model_registry::{self as mr, GateVerdict, ModelOrigin};
use blut_types::experiment::{
    Aggregate, ArmCreated, Author, AuthorKind, Decision, ExpRecord, ExpVerdict, ExperimentDeclared,
    MetricScore, MetricSet, ParentRef, PromotionPolicy, ResolvedArm, ResolvedTarget,
    ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, StatsLevel, TrialKeys,
    VerdictAction, VerdictRecorded, trial_id,
};
use serde_json::{Value, json};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const T: &str = "default";
const EXP: &str = "digits";
const MODEL: &str = "digits";
const LEGACY: &str = "legacy";
const SUITE: &str = "sha256:suite-1";
const POLICY: &str = "sha256:policy-1";
const ACTOR: &str = "agent-mc7";
const GOLDEN: &str = "tests/goldens/model_list_v1.json";
const REGEN_ENV: &str = "BLUT_REGEN_MODEL_LIST_GOLDEN";
const CHILD_ARGS_ENV: &str = "BLUT_MODEL_CLI_TEST_ARGS";
const BEGIN: &str = "MODEL-CLI-BEGIN";
const END: &str = "MODEL-CLI-END";

/// A checkpoint hash made of one repeated hex digit.
fn h(c: char) -> String {
    std::iter::repeat_n(c, 64).collect()
}

fn fp(arm: &str) -> String {
    format!("sha256:fp-{arm}")
}

fn run<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

// ── the sandbox ─────────────────────────────────────────────────────

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for sub in ["data", "jobs", "admission", "exp", "cache", "code"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let vars: Vec<(&'static str, OsString)> = vec![
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_CACHE_DIR", root.join("cache").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("experiments").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", root.join("no-systemd-run").into()),
            ("BLUT_ACTOR", ACTOR.into()),
            ("BLUT_MODEL_GOVERNED_ALIASES", "".into()),
            ("BLUT_MODEL_GATE_CMD", "".into()),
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
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn src(&self) -> Sources {
        let root = self.root();
        Sources::new(
            root.join("data").join("exp-ledger.jsonl"),
            root.join("registry.db"),
            root.join("data").join("lineage.db"),
            root.join("jobs"),
        )
    }

    fn ledger(&self) -> ExpLedger {
        self.src().ledger()
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        self.ledger().append(&record.into()).unwrap();
    }

    fn registry(&self) -> rusqlite::Connection {
        mr::open_at(&self.root().join("registry.db")).unwrap()
    }

    fn lineage_db(&self) -> PathBuf {
        self.root().join("data").join("lineage.db")
    }

    /// Set one of the sandbox's variables for the next CLI calls.
    fn set_env(&self, key: &'static str, value: &str) {
        assert!(
            self.saved.iter().any(|(k, _)| *k == key),
            "{key} is restored"
        );
        // SAFETY: TEST_LOCK is held; Drop restores the variable.
        unsafe { std::env::set_var(key, value) };
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

// ── the experiment ──────────────────────────────────────────────────

fn declared() -> ExperimentDeclared {
    ExperimentDeclared::new(
        T,
        EXP,
        1,
        "train",
        MODEL,
        "train",
        MetricSet::new(Vec::new()),
    )
    .with_suite_hash(SUITE.to_string())
    .with_policy_hash(POLICY.to_string())
    .with_promotion(PromotionPolicy::Approve)
    .with_by("tester".to_string())
}

fn arm(sb: &Sandbox, name: &str, code: Option<&str>) {
    let target = ResolvedTarget::new("train", "train", TrialKeys::new("seed"))
        .with_code(code.map(str::to_string));
    let resolved = ResolvedArm::new(
        EXP,
        name,
        "train",
        json!({}),
        fp(name),
        ParentRef::new("@champion"),
    )
    .with_target(Some(target));
    sb.append(ArmCreated::new(
        T,
        2,
        format!("{name} is better"),
        Author::new(AuthorKind::User, "tester"),
        resolved,
    ));
}

/// Seed `seed` (number `index`) of `arm`, trained as `hash` by its own job
/// and registered under its arm aliases, not scored.
fn registered(sb: &Sandbox, name: &str, seed: u64, index: u32, hash: &str) {
    let job = format!("job-{name}-s{seed}");
    let origin = ModelOrigin::new(hash, T, MODEL, &job)
        .with_trial(EXP, name, seed, index)
        .with_config_fingerprint(Some(fp(name)));
    mr::register_arm_model(&mut sb.registry(), &origin, 3).unwrap();
}

/// [`registered`], then scored. Returns the scorecard id.
fn trained(sb: &Sandbox, name: &str, seed: u64, index: u32, hash: &str) -> String {
    registered(sb, name, seed, index, hash);
    let subject = ScoredSubject::Trial {
        arm: name.to_string(),
        trial_id: trial_id(EXP, name, seed),
        seed,
        seed_index: index,
        run_uid: format!("job-{name}-s{seed}"),
        model_id: hash.to_string(),
        config_fingerprint: fp(name),
    };
    let id = format!("sha256:card-{name}-s{seed}");
    let metrics = BTreeMap::from([(
        "accuracy".to_string(),
        MetricScore::measured(0.9, 10, Aggregate::Mean),
    )]);
    let card = Scorecard::new(
        EXP,
        T,
        subject,
        SUITE,
        metrics,
        ScoreProvenance::new("job-eval", Vec::new()),
    );
    sb.append(ScorecardRecorded::new(4, &id, card));
    id
}

/// A promote verdict on `name` against the champion, awaiting approval.
fn verdict(sb: &Sandbox, name: &str, champion: (&str, &str), challenger_card: &str) -> String {
    let (champion_hash, champion_card) = champion;
    let v = ExpVerdict::new(
        EXP,
        T,
        name,
        fp(name),
        StatsLevel::Checkpoint,
        champion_hash,
        Decision::Promote,
    )
    .with_suite_hash(SUITE.to_string())
    .with_policy_hash(POLICY.to_string())
    .with_champion_scorecards(vec![champion_card.to_string()])
    .with_challenger_scorecards(vec![challenger_card.to_string()])
    .with_evidence_digest(format!("evidence-{name}"));
    let id = format!("sha256:verdict-{name}");
    sb.append(VerdictRecorded::new(
        5,
        &id,
        v,
        VerdictAction::AwaitingApproval,
        "driver",
    ));
    id
}

/// The checkpoint of the lineage index for `hash`, so it has a model card.
fn indexed(sb: &Sandbox, hash: &str, job: &str) {
    let db = LineageDb::open_at(sb.lineage_db()).unwrap();
    db.record_run(&RunRow {
        job_id: job.to_string(),
        recipe: "train".into(),
        tenant: T.to_string(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&ArtifactRow {
        job_id: job.to_string(),
        stage_idx: 0,
        stage_name: "train".into(),
        content_hash: hash.to_string(),
        kind: "test.checkpoint".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(10),
    })
    .unwrap();
    // Scanned at ingest, with a known file list: the export boundary judges
    // the run clean and the checkpoint exportable.
    db.record_run_scan(job, true, &[]).unwrap();
    db.record_artifact_digests(hash, &[]).unwrap();
}

/// The registry every test starts from:
///
/// - model `digits`, owned by experiment `digits`: champion `a` (arm `base`,
///   seed 0, set by bootstrap), arm `conv` seed 7 at `b` with a promote
///   verdict awaiting approval, arm `wide` seed 0 at `c`, never scored;
/// - model `legacy`, no experiment: `e` at `@candidate`, `@prod` and
///   `@champion`, the last written as a 0.3 binary would, with no evidence.
struct World {
    a: String,
    b: String,
    c: String,
    e: String,
    conv_verdict: String,
}

fn world(sb: &Sandbox) -> World {
    let (a, b, c, e) = (h('a'), h('b'), h('c'), h('e'));
    sb.append(declared());
    arm(sb, "base", Some("sha256:code-base"));
    mr::claim_name(&sb.registry(), T, MODEL, EXP, 1).unwrap();
    let a_card = trained(sb, "base", 0, 0, &a);
    run(champion::bootstrap(
        &sb.src(),
        None,
        EXP,
        &a,
        &a_card,
        "tester",
        "the first one",
    ))
    .unwrap();
    arm(sb, "conv", None);
    let b_card = trained(sb, "conv", 7, 0, &b);
    let conv_verdict = verdict(sb, "conv", (&a, &a_card), &b_card);
    indexed(sb, &b, "job-conv-s7");
    arm(sb, "wide", None);
    registered(sb, "wide", 0, 0, &c);

    let mut reg = sb.registry();
    mr::register(&reg, &e, LEGACY, T, Some("by hand"), 1).unwrap();
    mr::promote(&mut reg, &e, T, LEGACY, "candidate", 2).unwrap();
    mr::promote_governed(
        &mut reg,
        &e,
        T,
        LEGACY,
        "prod",
        &["prod"],
        Some(&GateVerdict::Pass),
        3,
    )
    .unwrap();
    // A 0.3 binary's `model promote … @champion`: a pointer and a trail row
    // with no actor, reason or evidence.
    reg.execute(
        "INSERT INTO model_pointers (tenant, name, alias, model_hash, updated_at) \
         VALUES (?1, ?2, 'champion', ?3, 4)",
        rusqlite::params![T, LEGACY, e],
    )
    .unwrap();
    reg.execute(
        "INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at) \
         VALUES (?1, ?2, 'champion', ?3, 4)",
        rusqlite::params![T, LEGACY, e],
    )
    .unwrap();
    World {
        a,
        b,
        c,
        e,
        conv_verdict,
    }
}

// ── the CLI in a child process ──────────────────────────────────────

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    println!("\n{BEGIN}");
    let result = run(blut::cli::run_from(
        blut::framework::cookbook::Catalog::new(),
        args,
    ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `blut <args>` in a child process: its exit code, what it printed
/// between the markers, and its stderr.
fn cli(args: &[&str]) -> (i32, String, String) {
    let mut argv = vec!["blut"];
    argv.extend_from_slice(args);
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().unwrap_or(-1), body, stderr)
}

/// `blut <args>`, which must succeed; its JSON output.
fn cli_json(args: &[&str]) -> Value {
    let (code, out, err) = cli(args);
    assert_eq!(code, 0, "blut {args:?}: {err}");
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("blut {args:?}: {e}\n{out}"))
}

/// The list with its clock readings masked: every `updated_at` and
/// `updated` of a pointer that `bootstrap` moved at the wall clock.
fn masked(mut list: Value) -> Value {
    for row in list["pointers"].as_array_mut().unwrap() {
        row["updated_at"] = json!(0);
        row["updated"] = json!("<TIME>");
    }
    list
}

// ── 1. model list ───────────────────────────────────────────────────

#[test]
fn model_list_json_matches_the_golden_and_the_text_has_the_columns() {
    let sb = Sandbox::new();
    let w = world(&sb);
    let list = masked(cli_json(&["model", "list", "--json"]));
    let rendered = serde_json::to_string_pretty(&list).unwrap() + "\n";
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(GOLDEN);
    if std::env::var_os(REGEN_ENV).is_some() {
        std::fs::write(&golden, &rendered).unwrap();
    }
    let expected = std::fs::read_to_string(&golden)
        .unwrap_or_else(|e| panic!("read {GOLDEN}: {e} (set {REGEN_ENV}=1 to write it)"))
        .replace("\r\n", "\n");
    assert_eq!(rendered, expected, "{GOLDEN} differs");

    // The facts the golden pins, spelled out.
    let rows = list["pointers"].as_array().unwrap();
    let row = |name: &str, alias: &str| -> &Value {
        rows.iter()
            .find(|r| r["name"] == name && r["alias"] == alias)
            .unwrap_or_else(|| panic!("no row {name}@{alias}"))
    };
    let facts = |r: &Value| {
        (
            r["class"].as_str().unwrap().to_string(),
            r["status"].as_str().unwrap().to_string(),
        )
    };
    assert_eq!(rows.len(), 10, "{list:#}");
    assert_eq!(row(MODEL, "champion")["model_hash"], w.a);
    assert_eq!(
        facts(row(MODEL, "champion")),
        ("champion".into(), "champion".into())
    );
    assert_eq!(
        facts(row(MODEL, "arm.conv.s7")),
        ("arm".into(), "verdict:promote".into())
    );
    assert_eq!(
        facts(row(MODEL, "arm.wide")),
        ("arm".into(), "unverified".into())
    );
    assert_eq!(row(MODEL, "arm.wide")["model_hash"], w.c);
    assert_eq!(row(MODEL, "arm.conv")["origin"], "digits:conv.s7");
    assert_eq!(row(MODEL, "arm.conv")["experiment"], EXP);
    assert_eq!(
        facts(row(LEGACY, "champion")),
        ("champion".into(), "external".into())
    );
    assert_eq!(
        facts(row(LEGACY, "prod")),
        ("governed".into(), "external".into())
    );
    assert_eq!(
        facts(row(LEGACY, "candidate")),
        ("open".into(), "external".into())
    );
    assert!(row(LEGACY, "candidate").get("origin").is_none());
    assert!(row(LEGACY, "candidate").get("experiment").is_none());

    // Filters.
    let only = |args: &[&str]| -> Vec<String> {
        let mut argv = vec!["model", "list", "--json"];
        argv.extend_from_slice(args);
        cli_json(&argv)["pointers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                format!(
                    "{}@{}",
                    r["name"].as_str().unwrap(),
                    r["alias"].as_str().unwrap()
                )
            })
            .collect()
    };
    assert_eq!(
        only(&["--name", LEGACY]),
        ["legacy@candidate", "legacy@champion", "legacy@prod"]
    );
    assert_eq!(only(&["--experiment", EXP]).len(), 7);
    assert!(only(&["--experiment", "other"]).is_empty());
    assert!(only(&["--tenant", "t2"]).is_empty());

    // The text table: a header with the columns, then one row per pointer.
    let (code, out, err) = cli(&["model", "list"]);
    assert_eq!(code, 0, "{err}");
    let lines: Vec<&str> = out.lines().collect();
    let header: Vec<&str> = lines[0].split_whitespace().collect();
    assert_eq!(
        header,
        [
            "NAME", "ALIAS", "HASH", "UPDATED", "CLASS", "STATUS", "ORIGIN"
        ]
    );
    assert_eq!(lines.len(), 11, "{out}");
    let legacy_champion: Vec<&str> = lines
        .iter()
        .find(|l| l.starts_with("legacy ") && l.contains(" champion "))
        .unwrap()
        .split_whitespace()
        .collect();
    assert_eq!(
        legacy_champion,
        [
            LEGACY,
            "champion",
            &w.e[..12],
            "1970-01-01T00:00:04Z",
            "champion",
            "external",
            "-"
        ]
    );
    let conv: Vec<&str> = lines
        .iter()
        .find(|l| l.contains(" arm.conv.s7 "))
        .unwrap()
        .split_whitespace()
        .collect();
    assert_eq!(conv[0], MODEL);
    assert_eq!(conv[2], &w.b[..12]);
    assert_eq!(&conv[4..], ["arm", "verdict:promote", "digits:conv.s7"]);
}

// ── 2. model show ───────────────────────────────────────────────────

#[test]
fn model_show_lists_origins_pointers_and_verdicts() {
    let sb = Sandbox::new();
    let w = world(&sb);
    let shown = cli_json(&["model", "show", "model://digits@arm.conv.s7", "--json"]);
    assert_eq!(shown["model_hash"], w.b);
    assert_eq!(shown["name"], MODEL);
    assert_eq!(shown["status"], "verdict:promote");
    let origins = shown["origins"].as_array().unwrap();
    assert_eq!(origins.len(), 1, "{shown:#}");
    assert_eq!(origins[0]["job_id"], "job-conv-s7");
    assert_eq!(
        (
            &origins[0]["experiment"],
            &origins[0]["arm"],
            &origins[0]["seed"]
        ),
        (&json!(EXP), &json!("conv"), &json!(7))
    );
    let aliases: Vec<&str> = shown["pointers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["alias"].as_str().unwrap())
        .collect();
    assert_eq!(aliases, ["arm.conv", "arm.conv.s7"]);
    assert_eq!(shown["pointers"][0]["pointer"], "model://digits@arm.conv");
    assert_eq!(shown["pointers"][0]["class"], "arm");
    let verdicts = shown["verdicts"].as_array().unwrap();
    assert_eq!(verdicts.len(), 1, "{shown:#}");
    assert_eq!(verdicts[0]["verdict_id"], w.conv_verdict.as_str());
    assert_eq!(verdicts[0]["role"], "challenger");
    assert_eq!(verdicts[0]["decision"], "promote");
    assert_eq!(verdicts[0]["arm"], "conv");
    // The card hash is the exported card's own.
    let db = LineageDb::open_at(sb.lineage_db()).unwrap();
    let stores = blut::export::Stores::from_env().unwrap();
    let boundary = blut::export::ExportBoundary::open(&db, &stores).unwrap();
    let card = match boundary.card(&w.b).unwrap() {
        blut::export::Found::Shown(card) => card,
        other => panic!("{other:?}"),
    };
    assert_eq!(shown["card_hash"], card.card_hash.as_str());
    // Nothing of it is left out: the exported card's hash is the local one.
    let local = db
        .model_card(blut::lineage_db::LocalOnly::box_owner(), &w.b)
        .unwrap()
        .unwrap();
    assert_eq!(local.card_hash, card.card_hash.as_str());

    // The champion, by bare hash: the same verdict cites it as the champion.
    let champion = cli_json(&["model", "show", &w.a, "--json"]);
    assert_eq!(champion["status"], "champion");
    assert_eq!(champion["verdicts"][0]["role"], "champion");
    let aliases: Vec<&str> = champion["pointers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["alias"].as_str().unwrap())
        .collect();
    assert_eq!(aliases, ["arm.base", "arm.base.s0", "champion"]);
    assert!(champion.get("card_hash").is_none(), "not indexed");

    // A hand-registered checkpoint: no origin, no verdict.
    let legacy = cli_json(&["model", "show", &w.e, "--json"]);
    assert_eq!(legacy["status"], "external");
    assert_eq!(legacy["source"], "by hand");
    assert_eq!(legacy["origins"], json!([]));
    assert_eq!(legacy["verdicts"], json!([]));

    // The text form names each section.
    let (code, out, err) = cli(&["model", "show", "model://digits@arm.conv"]);
    assert_eq!(code, 0, "{err}");
    for needle in [
        &format!("model       {}", w.b),
        "status      verdict:promote",
        "pointers:",
        "  model://digits@arm.conv.s7  (arm)",
        "origins:",
        "  job job-conv-s7  digits:conv.s7",
        "verdicts:",
        &format!(
            "  {}  digits/conv  challenger  promote  look 1",
            w.conv_verdict
        ),
    ] {
        assert!(out.contains(needle), "{needle:?} missing from\n{out}");
    }

    // An unknown checkpoint is an error.
    let (code, _, err) = cli(&["model", "show", &h('f')]);
    assert_ne!(code, 0);
    assert!(err.contains("no model"), "{err}");
}

/// `model show` is a local view (G19): where the export boundary refuses to
/// judge the card (D6: an indexed run whose job directory resolved a dataset
/// pin, and no dataset registry), it answers without the card hash instead
/// of failing with `export refused`.
#[test]
fn model_show_is_local_and_card_hash_is_none_on_refusal() {
    let sb = Sandbox::new();
    let _w = world(&sb);
    let hash = h('9');
    mr::register(&sb.registry(), &hash, "pinned", T, Some("by hand"), 1).unwrap();
    let job = "job-pinned";
    let db = LineageDb::open_at(sb.lineage_db()).unwrap();
    db.record_run(&RunRow {
        job_id: job.to_string(),
        recipe: "train".into(),
        tenant: T.to_string(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&ArtifactRow {
        job_id: job.to_string(),
        stage_idx: 0,
        stage_name: "train".into(),
        content_hash: hash.clone(),
        kind: "test.checkpoint".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(10),
    })
    .unwrap();
    // Never scanned: the boundary reads the job directory, whose recipe
    // resolved a dataset pin no registry can judge.
    let dir = sb.root().join("jobs").join(job);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tenant"), T).unwrap();
    std::fs::write(
        dir.join("recipe.json"),
        json!({ "resolved_handles": { "datasets": [{ "manifest_sha256": h('8') }] } }).to_string(),
    )
    .unwrap();
    let stores = blut::export::Stores::from_env().unwrap();
    assert!(!stores.datasets.exists(), "no dataset registry");
    let boundary = blut::export::ExportBoundary::open(&db, &stores).unwrap();
    let refusal = boundary.card(&hash).expect_err("the export is refused");
    assert_eq!(refusal.to_string(), blut::export::EXPORT_REFUSED);

    let shown = cli_json(&["model", "show", &hash, "--json"]);
    assert_eq!(shown["model_hash"], hash.as_str());
    assert_eq!(shown["name"], "pinned");
    assert!(shown.get("card_hash").is_none(), "{shown:#}");
    let (code, out, err) = cli(&["model", "show", &hash]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("card_hash   -"), "{out}");
}

// ── 3. reserved aliases ─────────────────────────────────────────────

#[test]
fn promoting_a_reserved_alias_names_blut_exp_before_any_gate() {
    let sb = Sandbox::new();
    let w = world(&sb);
    // With `champion` governed, the gate would run first if the alias were
    // checked only by the registry: it must never run.
    let marker = sb.root().join("gate-ran");
    sb.set_env("BLUT_MODEL_GOVERNED_ALIASES", "champion");
    let gate = format!("touch {}", marker.display());
    for (hash, pointer) in [
        (&w.b, "model://digits@champion"),
        (&w.b, "model://digits@arm.conv"),
        (&w.c, "model://digits@arm.wide.s0"),
    ] {
        let (code, _, err) = cli(&[
            "model",
            "promote",
            hash,
            pointer,
            "--gate-cmd",
            &gate,
            "--change-id",
            "CR-1",
        ]);
        assert_eq!(code, 1, "{pointer}: {err}");
        assert!(
            err.contains("`blut exp promote|rollback`"),
            "{pointer}: {err}"
        );
    }
    assert!(!marker.exists(), "a governance gate ran");
    let (code, _, err) = cli(&["model", "rollback", "model://digits@champion"]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("blut exp promote"), "{err}");
    // Nothing moved.
    assert_eq!(
        mr::resolve_pointer(&sb.registry(), T, MODEL, "champion").unwrap(),
        Some(w.a.clone())
    );
    // An open alias still promotes.
    let (code, out, err) = cli(&["model", "promote", &w.b, "model://digits@candidate"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("model://digits@candidate"), "{out}");
}

// ── 4. history ──────────────────────────────────────────────────────

#[test]
fn blut_actor_shows_in_history_json_and_not_in_the_text() {
    let sb = Sandbox::new();
    let w = world(&sb);
    let (code, _, err) = cli(&["exp", "promote", EXP, "conv", "--reason", "clear win"]);
    assert_eq!(code, 0, "{err}");

    let history = cli_json(&["model", "history", "model://digits@champion", "--json"]);
    assert_eq!(
        (&history["name"], &history["alias"], &history["tenant"]),
        (&json!(MODEL), &json!("champion"), &json!(T))
    );
    let moves = history["moves"].as_array().unwrap();
    assert_eq!(moves.len(), 2, "{history:#}");
    assert_eq!(moves[0]["model_hash"], w.a);
    assert_eq!(moves[0]["actor"], "tester");
    assert_eq!(moves[0]["current"], false);
    assert_eq!(moves[0]["evidence"]["decided_by"], "bootstrap");
    let last = &moves[1];
    assert_eq!(last["model_hash"], w.b);
    assert_eq!(last["kind"], "promote");
    assert_eq!(last["current"], true);
    assert_eq!(last["actor"], ACTOR);
    assert_eq!(last["reason"], "clear win");
    assert_eq!(
        last["evidence"],
        json!({
            "experiment": EXP,
            "arm": "conv",
            "seed": 7,
            "verdict_id": w.conv_verdict,
            "decision": "promote",
            "decided_by": "approved",
            "suite_hash": SUITE,
        })
    );
    assert!(last["at"].as_str().unwrap().ends_with('Z'));

    // An arm alias's evidence is its status and job.
    let arm = cli_json(&["model", "history", "model://digits@arm.wide", "--json"]);
    assert_eq!(
        arm["moves"][0]["evidence"],
        json!({"status": "unverified", "job_id": "job-wide-s0"})
    );
    // A 0.3 move has none of the three.
    let legacy = cli_json(&["model", "history", "model://legacy@champion", "--json"]);
    let row = legacy["moves"][0].as_object().unwrap();
    for key in ["actor", "reason", "evidence"] {
        assert!(!row.contains_key(key), "{key} in {row:?}");
    }

    // The text keeps its three columns.
    let (code, out, err) = cli(&["model", "history", "model://digits@champion"]);
    assert_eq!(code, 0, "{err}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2, "{out}");
    assert!(
        lines[1].ends_with(&format!("  {}  promote  (current)", w.b)),
        "{out}"
    );
    assert!(!out.contains(ACTOR), "{out}");
}

// ── 5. resolve ──────────────────────────────────────────────────────

#[test]
fn resolving_an_unverified_arm_warns_on_stderr() {
    let sb = Sandbox::new();
    let w = world(&sb);
    let (code, out, err) = cli(&["model", "resolve", "model://digits@arm.wide"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(out, format!("{}\n", w.c));
    assert!(
        err.contains("warning: model://digits@arm.wide is unverified"),
        "{err}"
    );

    // A judged arm, the champion and an open alias resolve silently.
    for (pointer, hash) in [
        ("model://digits@arm.conv", &w.b),
        ("model://digits@champion", &w.a),
        ("model://legacy@candidate", &w.e),
    ] {
        let (code, out, err) = cli(&["model", "resolve", pointer]);
        assert_eq!(code, 0, "{err}");
        assert_eq!(out, format!("{hash}\n"));
        assert!(!err.contains("warning"), "{pointer}: {err}");
    }

    let resolved = cli_json(&["model", "resolve", "model://digits@arm.wide", "--json"]);
    assert_eq!(
        resolved,
        json!({
            "schema": "blut.model-resolve/v1",
            "tenant": T,
            "name": MODEL,
            "alias": "arm.wide",
            "model_hash": w.c,
            "class": "arm",
            "status": "unverified",
        })
    );
    let legacy = cli_json(&["model", "resolve", "model://legacy@champion", "--json"]);
    assert_eq!(
        (&legacy["class"], &legacy["status"]),
        (&json!("champion"), &json!("external"))
    );
}

// ── 6. visible verbs and flags ──────────────────────────────────

/// `model list` and `model show` are listed, and so is the `--json` of
/// `resolve` and `history`, among each verb's own flags.
#[test]
fn list_and_show_are_listed_and_the_json_flags_are_visible() {
    let _sb = Sandbox::new();
    let (code, out, err) = cli(&["model", "--help"]);
    assert_eq!(code, 0, "{err}");
    for listed in ["list", "show"] {
        assert!(
            out.lines().any(|l| l.trim_start().starts_with(listed)),
            "{listed} is not listed:\n{out}"
        );
    }
    for verb in ["resolve", "history"] {
        let (code, out, err) = cli(&["model", verb, "--help"]);
        assert_eq!(code, 0, "{err}");
        // The shared `--json` is listed under "Global options"; the verb's
        // own flags are above it.
        let own = out.split("Global options:").next().unwrap_or(&out);
        assert!(own.contains("--json"), "{verb}:\n{out}");
    }
}
