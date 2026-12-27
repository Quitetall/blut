// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EX-view: the board, list, curves, scorecard diff and verdict history over
//! tests/fixtures/exp (docs/EXPERIMENTS.md §9 "EX-view").
//!
//! The fixture is experiment `digits` (tenant `default`) with three arms:
//!
//! - `conv`: promoted by verdict 1; seed 0 scored, seed 1 stopped early,
//!   seed 2 the one live job (`20261201-103000-000000007`, running on gpu-1);
//! - `ctrl`: a control arm, scored and reported (verdict 2, recorded before
//!   the champion moved, so stale);
//! - `wide`: killed after seed 0 diverged; seed 1 awaits approval.
//!
//! The champion was first recorded with cause `External` (a move outside
//! `blut exp`), then promoted to `conv`. Experiment `ward` is in the
//! restricted tenant `clinical/icu`, and `odd` in a tenant that does not
//! parse. The ledger ends with one malformed line and one of a later version.
//!
//! `exp-ledger.jsonl` is what [`fixture_ledger`] writes; the job directories
//! are written by hand. `board.json` and `board.md` are goldens: regenerate
//! them with `cargo test --test exp_view -- --ignored regenerate`, and only
//! for an intended change. The registry and the lineage index are made by
//! each test, since they are SQLite files.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use blut::exp::ledger::ExpLedger;
use blut::exp::render;
use blut::exp::view::{self, Sources, ViewOptions};
use blut_types::admission::{HoldKind, HoldReason};
use blut_types::experiment::view::{
    ArmStatus, CurvePoint, CurveSide, CurveSource, EXP_BOARD_SCHEMA, EXP_CURVES_SCHEMA,
    EXP_LIST_SCHEMA, ExpBoard, TrialState,
};
use blut_types::experiment::{
    Aggregate, ApprovalState, ArgDelta, ArmCreated, ArmDisposition, ArmState, Author, AuthorKind,
    BudgetSpec, ChampionChanged, ChampionPins, ChampionRef, ChangeCause, Decision, DeltaOrigin,
    Direction, ExpRecord, ExpVerdict, ExperimentDeclared, Method, MetricOutcome, MetricPolicy,
    MetricRole, MetricScore, MetricSet, MetricVerdict, ModelClaimed, ParentRef, PreflightOutcome,
    PreflightRecord, PreflightRecorded, PromotionPolicy, ResolvedArm, ResolvedTarget,
    ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, StatsLevel, StatsPolicy,
    TrackerLinked, TrialEnded, TrialKeys, TrialOutcome, TrialPurpose, TrialQueued, TrialRole,
    TrialStarted, VerdictAction, VerdictRecorded,
};
use blut_types::queue::{JobQueueState, NodeQueueState};
use serde_json::json;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURES: &str = "tests/fixtures/exp";
const CHILD_ARGS_ENV: &str = "BLUT_EXP_VIEW_TEST_CLI_ARGS";
const BEGIN: &str = "EXP-VIEW-CLI-BEGIN";
const END: &str = "EXP-VIEW-CLI-END";

/// The fixture's time base, 2026-12-01T10:00:00Z, in Unix seconds.
const T: i64 = 1_796_119_200;
/// The time the views are read at.
const NOW_MS: u64 = (T as u64 + 3600) * 1000;

const TENANT: &str = "default";
const EXP: &str = "digits";
const MODEL: &str = "digits";
const J1: &str = "20261201-100100-000000001";
const J2: &str = "20261201-101100-000000002";
const J3: &str = "20261201-100200-000000003";
const J4: &str = "20261201-101200-000000004";
const J5: &str = "20261201-100300-000000005";
const J6: &str = "20261201-100400-000000006";
const J7: &str = "20261201-103000-000000007";

fn id(byte: &str) -> String {
    format!("sha256:{}", byte.repeat(64 / byte.len()))
}

fn suite() -> String {
    id("5a")
}
fn fp(arm: &str) -> String {
    id(match arm {
        "conv" => "f1",
        "ctrl" => "f2",
        _ => "f3",
    })
}
fn champion_0() -> String {
    id("c0")
}
fn model_of(arm: &str) -> String {
    id(if arm == "conv" { "a0" } else { "b0" })
}

// ── the fixture ─────────────────────────────────────────────────────

fn declared(tenant: &str, exp: &str, at: i64) -> ExperimentDeclared {
    let metrics = MetricSet::new(vec![
        MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
            .with_min_effect(0.01),
        MetricPolicy::new("latency", Direction::Minimize, MetricRole::Guardrail)
            .with_margin(5.0)
            .with_unit("ms".to_string()),
    ])
    .with_stats(StatsPolicy::new().with_level(StatsLevel::Auto));
    ExperimentDeclared::new(tenant, exp, at, "train_digits", exp, "train", metrics)
        .with_suite_hash(suite())
        .with_promotion(PromotionPolicy::Approve)
        .with_budget(
            BudgetSpec::new()
                .with_gpu_hours(10.0)
                .with_wall_secs(86_400u64),
        )
        .with_display_curves(vec!["loss".to_string()])
        .with_project("vision".to_string())
        .with_priority(2i8)
        .with_by("ana")
}

fn arm(arm: &str, at: i64, hypothesis: &str) -> ArmCreated {
    let mut target = ResolvedTarget::new("train_digits", "train", TrialKeys::new("seed"));
    let mut resolved = ResolvedArm::new(
        EXP,
        arm,
        "recipe:train_digits",
        json!({}),
        fp(arm),
        ParentRef::new("@champion"),
    );
    if arm == "conv" {
        target = target.with_code(id("c0de"));
        resolved = resolved.with_deltas(vec![
            ArgDelta::new("optimizer.lr", DeltaOrigin::Set)
                .with_parent(json!(0.001))
                .with_arm(json!(0.003)),
        ]);
    }
    ArmCreated::new(
        TENANT,
        at,
        hypothesis,
        Author::new(AuthorKind::User, "ana"),
        resolved.with_target(target),
    )
    .with_control(arm == "ctrl")
}

fn queued(arm: &str, seed: u64, at: i64) -> TrialQueued {
    TrialQueued::new(
        TENANT,
        EXP,
        at,
        arm,
        seed,
        seed as u32,
        TrialPurpose::Challenger,
    )
    .with_config_fingerprint(fp(arm))
    .with_suite_hash(suite())
    .with_projected_gpu_ms(600_000u64)
}

fn started(arm: &str, seed: u64, role: TrialRole, job: &str, at: i64) -> TrialStarted {
    TrialStarted::new(
        TENANT,
        EXP,
        at,
        format!("{EXP}.{arm}.s{seed}"),
        role,
        1,
        job,
    )
    .with_host("gpu-1")
    .with_reserved_gpu_ms(3_600_000u64)
}

fn ended(start: &TrialStarted, at: i64, outcome: TrialOutcome, ms: u64) -> TrialEnded {
    TrialEnded::new(start, at, outcome)
        .with_gpu_ms(ms)
        .with_wall_ms(ms)
}

// Every metric value is a binary fraction, so the ledger reads back exactly
// what was built: serde_json's float parser is not exact for every value.
fn scorecard(subject: ScoredSubject, accuracy: f64, latency: f64, job: &str) -> Scorecard {
    let metrics = BTreeMap::from([
        (
            "accuracy".to_string(),
            MetricScore::measured(accuracy, 1000, Aggregate::Mean),
        ),
        (
            "latency".to_string(),
            MetricScore::measured(latency, 1000, Aggregate::Mean),
        ),
    ]);
    Scorecard::new(
        EXP,
        TENANT,
        subject,
        suite(),
        metrics,
        ScoreProvenance::new(job, vec![]).with_restricted(false),
    )
}

fn trial_subject(arm: &str, train_job: &str) -> ScoredSubject {
    ScoredSubject::Trial {
        arm: arm.to_string(),
        trial_id: format!("{EXP}.{arm}.s0"),
        seed: 0,
        seed_index: 0,
        run_uid: train_job.to_string(),
        model_id: model_of(arm),
        config_fingerprint: fp(arm),
    }
}

fn verdict(arm: &str, decision: Decision, challenger: f64) -> ExpVerdict {
    let role_metric = MetricVerdict::new(
        "accuracy",
        MetricRole::Target,
        Direction::Maximize,
        Method::PairedSignFlip {
            exact: false,
            units: 1000,
            clustered: false,
        },
        if decision == Decision::Promote {
            MetricOutcome::Win
        } else {
            MetricOutcome::Reported
        },
    )
    .with_values(0.875, challenger)
    .with_n_units(1000u64);
    ExpVerdict::new(
        EXP,
        TENANT,
        arm,
        fp(arm),
        StatsLevel::Checkpoint,
        champion_0(),
        decision,
    )
    .with_suite_hash(suite())
    .with_champion_scorecards(vec![id("e0")])
    .with_challenger_scorecards(vec![id(if arm == "conv" { "e1" } else { "e2" })])
    .with_metrics(vec![role_metric])
    .with_look(1u32)
    .with_settle_seeds(5u32)
}

/// Every record of the fixture ledger, oldest first.
fn fixture_records() -> Vec<ExpRecord> {
    let conv0 = started("conv", 0, TrialRole::Train, J1, T + 60);
    let ctrl0 = started("ctrl", 0, TrialRole::Train, J3, T + 120);
    let wide0 = started("wide", 0, TrialRole::Train, J5, T + 180);
    let conv1 = started("conv", 1, TrialRole::Train, J6, T + 240);
    let conv0_eval = started("conv", 0, TrialRole::Eval, J2, T + 660);
    let ctrl0_eval = started("ctrl", 0, TrialRole::Eval, J4, T + 720);
    let conv2 = started("conv", 2, TrialRole::Train, J7, T + 1800);
    let external = ChampionChanged::new(
        TENANT,
        EXP,
        T + 2,
        MODEL,
        ChangeCause::External,
        ChampionRef::new(champion_0()),
        1,
    )
    .with_pins(ChampionPins::new(suite(), ""));
    let promoted = ChampionChanged::new(
        TENANT,
        EXP,
        T + 1100,
        MODEL,
        ChangeCause::Promote,
        ChampionRef::new(model_of("conv"))
            .with_arm("conv".to_string())
            .with_seed(0u64),
        2,
    )
    .with_from(ChampionRef::new(champion_0()))
    .with_pins(ChampionPins::new(suite(), fp("conv")).with_arm("conv".to_string()))
    .with_verdict_id(id("d1"));
    let champion_card = scorecard(
        ScoredSubject::Champion {
            model_id: champion_0(),
            config_fingerprint: String::new(),
        },
        0.875,
        12.0,
        "20261201-100900-000000008",
    );
    vec![
        declared(TENANT, EXP, T).into(),
        ModelClaimed::new(TENANT, EXP, T + 1, MODEL, "ana").into(),
        external.into(),
        arm("conv", T + 10, "a convolution sees the strokes").into(),
        arm("ctrl", T + 11, "the champion's config again").into(),
        arm("wide", T + 12, "twice the width").into(),
        PreflightRecorded::new(
            TENANT,
            EXP,
            T + 20,
            "ana",
            PreflightRecord::new(
                "conv",
                fp("conv"),
                suite(),
                "gpu-1",
                PreflightOutcome::Passed,
            ),
        )
        .into(),
        queued("conv", 0, T + 30).into(),
        queued("conv", 1, T + 30).into(),
        queued("conv", 2, T + 30).into(),
        queued("ctrl", 0, T + 31).into(),
        queued("wide", 0, T + 32).into(),
        queued("wide", 1, T + 32)
            .with_approval(ApprovalState::Pending)
            .into(),
        conv0.clone().into(),
        ctrl0.clone().into(),
        wide0.clone().into(),
        conv1.clone().into(),
        ended(&wide0, T + 400, TrialOutcome::Diverged, 200_000).into(),
        ArmDisposition::new(
            TENANT,
            EXP,
            T + 410,
            "wide",
            ArmState::Killed,
            "diverged at seed 0",
            "ana",
        )
        .into(),
        ended(&conv0, T + 600, TrialOutcome::Completed, 540_000).into(),
        conv0_eval.clone().into(),
        ended(&ctrl0, T + 700, TrialOutcome::Completed, 600_000).into(),
        ctrl0_eval.clone().into(),
        ended(&conv1, T + 800, TrialOutcome::EarlyStopped, 300_000).into(),
        ScorecardRecorded::new(T + 900, id("e0"), champion_card).into(),
        ScorecardRecorded::new(
            T + 910,
            id("e1"),
            scorecard(trial_subject("conv", J1), 0.9375, 14.0, J2),
        )
        .into(),
        ended(&conv0_eval, T + 911, TrialOutcome::Completed, 60_000)
            .with_scorecard_id(id("e1"))
            .into(),
        ScorecardRecorded::new(
            T + 920,
            id("e2"),
            scorecard(trial_subject("ctrl", J3), 0.8125, 12.5, J4),
        )
        .into(),
        ended(&ctrl0_eval, T + 921, TrialOutcome::Completed, 60_000)
            .with_scorecard_id(id("e2"))
            .into(),
        VerdictRecorded::new(
            T + 1000,
            id("d2"),
            verdict("ctrl", Decision::Reported, 0.8125),
            VerdictAction::None,
            "blut",
        )
        .into(),
        VerdictRecorded::new(
            T + 1010,
            id("d1"),
            verdict("conv", Decision::Promote, 0.9375),
            VerdictAction::AwaitingApproval,
            "blut",
        )
        .into(),
        promoted.into(),
        TrackerLinked::new(TENANT, T + 1200, J1, "lab", "mlflow", "run-17")
            .with_experiment(EXP.to_string())
            .with_url("https://mlflow.example.org/#/runs/run-17".to_string())
            .into(),
        conv2.into(),
        declared("clinical/icu", "ward", T + 5).into(),
        declared("bad/ten/ant", "odd", T + 6).into(),
    ]
}

/// A line the reader cannot read, and one of a kind a later version wrote.
const MALFORMED: &str =
    r#"{"kind":"trial_queued","schema":"blut.exp-ledger/v1","tenant":"default"}"#;
const LATER_KIND: &str = r#"{"kind":"arm_teleported","schema":"blut.exp-ledger/v1","tenant":"default","experiment":"digits","at_unix":1796122800}"#;

/// The text of the fixture's `exp-ledger.jsonl`.
fn fixture_ledger() -> String {
    let mut text = String::new();
    for record in fixture_records() {
        text.push_str(&serde_json::to_string(&record).unwrap());
        text.push('\n');
    }
    for line in [MALFORMED, LATER_KIND] {
        text.push_str(line);
        text.push('\n');
    }
    text
}

// ── the sandbox ─────────────────────────────────────────────────────

/// Holds the test lock and points every state directory at a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// An empty one: nothing exists yet.
    fn empty() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("data")).unwrap();
        std::fs::create_dir_all(root.join("jobs")).unwrap();
        std::fs::create_dir_all(root.join("admission")).unwrap();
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
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    /// The fixture: its ledger and jobs, a registry whose `@champion` and
    /// arm aliases point where the ledger says, and a duration history.
    fn fixture() -> Self {
        let sb = Self::empty();
        copy_tree(&fixtures().join("jobs"), &sb.root().join("jobs"));
        std::fs::write(sb.sources().exp_ledger, fixture_ledger()).unwrap();
        sb.set_pointer(blut_types::experiment::CHAMPION_ALIAS, &model_of("conv"));
        sb.set_pointer("arm.conv", &model_of("conv"));
        sb.set_pointer("arm.ctrl", &model_of("ctrl"));
        let history = sb.root().join("admission").join("history");
        std::fs::create_dir_all(&history).unwrap();
        let sample = blut_types::history::DurationSample::new(
            "20261130-090000-000000009",
            0,
            "make lint",
            blut_types::history::SampleOutcome::Done,
            60_000,
            NOW_MS - 86_400_000,
        );
        std::fs::write(
            history.join("durations.jsonl"),
            format!("{}\n", serde_json::to_string(&sample).unwrap()),
        )
        .unwrap();
        sb
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn sources(&self) -> Sources {
        Sources::new(
            self.root().join("data").join("exp-ledger.jsonl"),
            self.root().join("data").join("lineage.db"),
            self.root().join("registry.db"),
            self.root().join("jobs"),
        )
    }

    /// Point `alias` of the fixture's model at `hash` in the registry, as a
    /// move outside `blut exp` would.
    fn set_pointer(&self, alias: &str, hash: &str) {
        let conn = blut::model_registry::open_at(&self.sources().registry_db).unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO model_pointers (tenant, name, alias, model_hash, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![TENANT, MODEL, alias, hash, T + 1100],
        )
        .unwrap();
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        ExpLedger::at(self.sources().exp_ledger)
            .append(&record.into())
            .unwrap();
    }

    /// A lineage index of the ended jobs J1 and J3, folded from their logs.
    fn index_lineage(&self) {
        let db = blut::lineage_db::LineageDb::open_at(self.sources().lineage_db).unwrap();
        for job in [J1, J3] {
            let rows =
                blut::framework::lineage::fold_metrics_at(&self.root().join("jobs").join(job))
                    .unwrap();
            db.record_metrics(&rows).unwrap();
        }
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

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES)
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

fn at_now() -> ViewOptions {
    ViewOptions::new().at_unix_ms(NOW_MS)
}

fn fixture_board(sb: &Sandbox, opts: &ViewOptions) -> ExpBoard {
    view::board(&sb.sources(), EXP, opts)
        .expect("the fixture reads")
        .expect("digits is shown")
}

fn read_golden(name: &str) -> String {
    std::fs::read_to_string(fixtures().join(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .replace("\r\n", "\n")
}

fn golden_eq(name: &str, actual: &str) {
    let golden = read_golden(name);
    assert!(
        golden == actual,
        "{name} differs from its golden in {FIXTURES}; regenerate it only if the change is \
         intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

fn pretty(board: &ExpBoard) -> String {
    format!("{}\n", serde_json::to_string_pretty(board).unwrap())
}

/// Write the fixture ledger and the goldens. Run by hand, and only for an
/// intended change.
#[test]
#[ignore = "writes the fixture ledger and the goldens"]
fn regenerate_fixtures() {
    std::fs::write(fixtures().join("exp-ledger.jsonl"), fixture_ledger()).unwrap();
    let sb = Sandbox::fixture();
    let board = fixture_board(&sb, &at_now());
    std::fs::write(fixtures().join("board.json"), pretty(&board)).unwrap();
    std::fs::write(fixtures().join("board.md"), render::markdown(&board)).unwrap();
}

#[test]
fn the_committed_ledger_is_the_fixture() {
    let committed = std::fs::read_to_string(fixtures().join("exp-ledger.jsonl"))
        .unwrap()
        .replace("\r\n", "\n");
    assert_eq!(committed, fixture_ledger(), "regenerate the fixtures");
    let read = ExpLedger::at(fixtures().join("exp-ledger.jsonl"))
        .read()
        .unwrap();
    assert_eq!((read.malformed, read.unknown), (1, 1));
    let built = fixture_records();
    assert_eq!(read.records.len(), built.len());
    for (i, (read, built)) in read.records.iter().zip(&built).enumerate() {
        assert_eq!(read, built, "record {i} reads back as it was built");
    }
}

// ── the board ───────────────────────────────────────────────────────

#[test]
fn the_board_matches_its_goldens() {
    let sb = Sandbox::fixture();
    let board = fixture_board(&sb, &at_now());
    golden_eq("board.json", &pretty(&board));
    golden_eq("board.md", &render::markdown(&board));
    let back: ExpBoard = serde_json::from_str(&pretty(&board)).unwrap();
    assert_eq!(back, board, "the board round-trips");
    assert_eq!(board.schema, EXP_BOARD_SCHEMA);
}

#[test]
fn the_board_shows_states_verdicts_and_the_live_job() {
    let sb = Sandbox::fixture();
    let board = fixture_board(&sb, &at_now());
    let states: Vec<(&str, ArmStatus)> = board
        .arms
        .iter()
        .map(|a| (a.arm.as_str(), a.state))
        .collect();
    assert_eq!(
        states,
        [
            ("conv", ArmStatus::Promoted),
            ("ctrl", ArmStatus::Scored),
            ("wide", ArmStatus::Killed),
        ]
    );
    let trials: Vec<(&str, TrialState)> = board
        .arms
        .iter()
        .flat_map(|a| a.trials.iter().map(|t| (t.trial_id.as_str(), t.state)))
        .collect();
    assert_eq!(
        trials,
        [
            ("digits.conv.s0", TrialState::Scored),
            ("digits.conv.s1", TrialState::Stopped),
            ("digits.conv.s2", TrialState::Running),
            ("digits.ctrl.s0", TrialState::Scored),
            ("digits.wide.s0", TrialState::Failed),
            ("digits.wide.s1", TrialState::AwaitingApproval),
        ]
    );
    let conv = &board.arms[0];
    assert!(conv.trials.len() == 3 && !conv.control && board.arms[1].control);
    assert_eq!(conv.code.as_deref(), Some("c0dec0dec0de"));
    assert_eq!(conv.alias, Some(model_of("conv")));
    assert_eq!(conv.preflight, Some(PreflightOutcome::Passed));
    let verdict = conv.verdict.as_ref().expect("conv has a verdict");
    assert_eq!(
        verdict.label, "WIN, 1 seed",
        "the word, and one seed beside it"
    );
    assert!(!verdict.stale, "the champion moved because of this verdict");
    assert!(
        conv.headline
            .as_ref()
            .unwrap()
            .line
            .starts_with("WIN, 1 seed  ")
    );
    assert!(board.arms[1].verdict.as_ref().unwrap().stale);
    assert_eq!(board.arms[2].reason.as_deref(), Some("diverged at seed 0"));

    let live = &conv.trials[2];
    assert_eq!(live.job_id.as_deref(), Some(J7));
    assert_eq!(live.phase.as_deref(), Some("train"));
    assert_eq!(live.host.as_deref(), Some("gpu-1"));
    assert_eq!(
        (live.priority, live.project.as_deref()),
        (Some(2), Some("vision"))
    );
    assert_eq!(live.elapsed_ms, Some(NOW_MS - (T as u64 + 1801) * 1000));
    assert_eq!(live.outcome, None);
    let scored = &conv.trials[0];
    assert_eq!(scored.scored, Some(id("e1")));
    assert_eq!(scored.headline.as_ref().and_then(|h| h.value), Some(0.9375));
    assert_eq!(scored.tracker_links.len(), 1);
    assert_eq!(scored.elapsed_ms, Some(60_000), "the eval job's wall time");

    let summary = &board.experiment;
    assert_eq!((summary.arms, summary.live), (3, 2));
    let champion = summary.champion.as_ref().unwrap();
    assert!(champion.consistent && !champion.external);
    assert_eq!(champion.arm.as_deref(), Some("conv"));
    assert_eq!(summary.last_verdict.as_ref().unwrap().arm, "conv");
    assert_eq!(board.budget.gpu_ms_spent, 1_760_000);
    assert_eq!(board.budget.gpu_ms_reserved, 3_600_000);
    assert_eq!(board.budget.gpu_ms_limit, Some(36_000_000));
    assert_eq!((board.ledger_malformed, board.ledger_unknown), (1, 1));
    assert_eq!(board.queue_error, None);
}

#[test]
fn a_queue_error_leaves_live_trials_unknown() {
    let sb = Sandbox::fixture();
    std::fs::write(sb.root().join("broker.toml"), "this is [not toml").unwrap();
    let board = fixture_board(&sb, &at_now());
    assert!(
        board
            .queue_error
            .as_deref()
            .is_some_and(|e| e.contains("broker config"))
    );
    let live = &board.arms[0].trials[2];
    assert_eq!(live.state, TrialState::Unknown);
    assert_eq!(live.elapsed_ms, None, "never 0");
    assert_eq!(
        board.arms[0].trials[0].state,
        TrialState::Scored,
        "ended ones still read"
    );
    let without = fixture_board(&sb, &at_now().without_queue());
    assert_eq!(without.queue_error, None, "not asked for, so no error");
    assert_eq!(without.arms[0].trials[2].state, TrialState::Unknown);
}

#[test]
fn trials_of_an_earlier_revision_are_hidden_unless_asked_for() {
    let sb = Sandbox::fixture();
    let mut second = arm("wide", T + 2000, "twice the width, with dropout");
    second.revision = 2;
    second.config_fingerprint = id("f4");
    second.resolved.fingerprint = id("f4");
    sb.append(second);
    sb.append(
        TrialQueued::new(
            TENANT,
            EXP,
            T + 2001,
            "wide",
            0,
            0,
            TrialPurpose::Challenger,
        )
        .with_config_fingerprint(id("f4")),
    );
    let board = fixture_board(&sb, &at_now());
    let wide = &board.arms[2];
    assert_eq!((wide.revision, wide.hidden_trials), (2, 2));
    assert_eq!(wide.trials.len(), 1);
    assert_eq!(wide.trials[0].revision, Some(2));
    assert_eq!(wide.trials[0].state, TrialState::Queued);
    let all = fixture_board(&sb, &at_now().with_all_revisions(true));
    assert_eq!(all.arms[2].trials.len(), 3);
    assert_eq!(all.arms[2].hidden_trials, 0);
}

// ── the champion ────────────────────────────────────────────────────

#[test]
fn promote_then_rollback_leaves_the_arm_scored() {
    let sb = Sandbox::fixture();
    sb.append(
        ChampionChanged::new(
            TENANT,
            EXP,
            T + 3000,
            MODEL,
            ChangeCause::Rollback,
            ChampionRef::new(champion_0()),
            3,
        )
        .with_from(ChampionRef::new(model_of("conv"))),
    );
    sb.set_pointer(blut_types::experiment::CHAMPION_ALIAS, &champion_0());
    let board = fixture_board(&sb, &at_now());
    assert_eq!(board.arms[0].state, ArmStatus::Scored);
    let verdict = board.arms[0].verdict.as_ref().unwrap();
    assert!(verdict.stale, "the champion moved again after it");
    let champion = board.experiment.champion.as_ref().unwrap();
    assert_eq!(champion.model_hash, Some(champion_0()));
    assert_eq!(champion.cause, Some(ChangeCause::Rollback));
    assert!(champion.consistent);
}

#[test]
fn a_move_outside_exp_is_inconsistent_and_an_external_record_says_so() {
    let sb = Sandbox::fixture();
    sb.set_pointer(blut_types::experiment::CHAMPION_ALIAS, &id("99"));
    let board = fixture_board(&sb, &at_now());
    let champion = board.experiment.champion.as_ref().unwrap();
    assert!(!champion.consistent);
    assert_eq!(champion.pointer, Some(id("99")));
    assert_eq!(champion.model_hash, Some(model_of("conv")));
    assert!(render::table(&board).contains("run `blut exp reconcile`"));

    // Reconcile records the move with cause External.
    sb.append(
        ChampionChanged::new(
            TENANT,
            EXP,
            T + 3000,
            MODEL,
            ChangeCause::External,
            ChampionRef::new(id("99")),
            3,
        )
        .with_from(ChampionRef::new(model_of("conv"))),
    );
    let board = fixture_board(&sb, &at_now());
    let champion = board.experiment.champion.as_ref().unwrap();
    assert!(champion.consistent && champion.external);
    assert_eq!(
        board.arms[0].state,
        ArmStatus::Scored,
        "conv is no longer champion"
    );
    let list = view::list(&sb.sources(), &ViewOptions::new()).unwrap();
    let digits = list
        .experiments
        .iter()
        .find(|e| e.experiment == EXP)
        .unwrap();
    let cell = render::list_row(digits)[3].clone();
    assert!(cell.ends_with(" ext"), "{cell}");

    let history = view::verdicts(&sb.sources(), EXP, &ViewOptions::new())
        .unwrap()
        .unwrap();
    let external: Vec<bool> = history
        .champion_changes
        .iter()
        .map(|c| c.external)
        .collect();
    assert_eq!(external, [true, false, true]);
    let stale: Vec<(&str, bool)> = history
        .verdicts
        .iter()
        .map(|v| (v.verdict.arm.as_str(), v.verdict.stale))
        .collect();
    assert_eq!(stale, [("ctrl", true), ("conv", true)]);
}

#[test]
fn a_pointer_with_no_recorded_move_is_inconsistent() {
    let sb = Sandbox::empty();
    std::fs::write(
        sb.sources().exp_ledger,
        format!(
            "{}\n",
            serde_json::to_string(&ExpRecord::from(declared(TENANT, EXP, T))).unwrap()
        ),
    )
    .unwrap();
    sb.set_pointer(blut_types::experiment::CHAMPION_ALIAS, &id("77"));
    let board = fixture_board(&sb, &at_now());
    let champion = board.experiment.champion.unwrap();
    assert_eq!(
        (champion.pointer, champion.model_hash),
        (Some(id("77")), None)
    );
    assert!(!champion.consistent);
    assert!(board.arms.is_empty());
}

// ── export ──────────────────────────────────────────────────────────

#[test]
fn an_export_withholds_restricted_and_unparseable_tenants() {
    let sb = Sandbox::fixture();
    let src = sb.sources();
    let names = |opts: &ViewOptions| -> Vec<String> {
        view::list(&src, opts)
            .unwrap()
            .experiments
            .into_iter()
            .map(|e| e.experiment)
            .collect()
    };
    assert_eq!(names(&ViewOptions::new()), ["odd", "ward", "digits"]);
    let export = view::list(&src, &ViewOptions::export()).unwrap();
    assert_eq!(export.schema, EXP_LIST_SCHEMA);
    let shown: Vec<&str> = export
        .experiments
        .iter()
        .map(|e| e.experiment.as_str())
        .collect();
    assert_eq!(shown, ["digits"]);
    assert_eq!(export.withheld_restricted, 2);
    for exp in ["ward", "odd"] {
        assert!(
            view::board(&src, exp, &ViewOptions::export())
                .unwrap()
                .is_none(),
            "{exp}"
        );
        assert!(
            view::verdicts(&src, exp, &ViewOptions::export())
                .unwrap()
                .is_none(),
            "{exp}"
        );
        assert!(
            view::board(&src, exp, &at_now()).unwrap().is_some(),
            "{exp}"
        );
    }
    let ward = view::list(&src, &ViewOptions::new().for_tenant("clinical/icu")).unwrap();
    assert_eq!(ward.experiments.len(), 1);
    assert_eq!(ward.withheld_restricted, 0);
    assert!(
        view::board(&src, "digits", &ViewOptions::new().for_tenant("other"))
            .unwrap()
            .is_none()
    );
}

// ── the cells ───────────────────────────────────────────────────────

#[test]
fn every_queue_state_maps_to_a_trial_state() {
    use JobQueueState as J;
    use NodeQueueState as N;
    use TrialState as S;
    let cases = [
        (J::Queued, None, TrialRole::Train, S::Queued),
        (J::Queued, Some(N::Pending), TrialRole::Train, S::Queued),
        (J::Queued, Some(N::Queued), TrialRole::Train, S::Queued),
        (J::Queued, Some(N::Held), TrialRole::Train, S::Held),
        (J::Queued, Some(N::Paused), TrialRole::Train, S::Paused),
        (J::Running, Some(N::Running), TrialRole::Train, S::Running),
        (J::Running, Some(N::Running), TrialRole::Eval, S::Scoring),
        (
            J::Running,
            Some(N::Running),
            TrialRole::ChampionEval,
            S::Scoring,
        ),
        (J::Running, Some(N::Held), TrialRole::Eval, S::Held),
        (J::Running, Some(N::Queued), TrialRole::Train, S::Queued),
        (J::Running, None, TrialRole::Train, S::Running),
        (J::Running, Some(N::Done), TrialRole::Train, S::Running),
        (J::Paused, Some(N::Running), TrialRole::Train, S::Paused),
        (J::Done, None, TrialRole::Train, S::Scoring),
        (J::Done, None, TrialRole::Eval, S::Scoring),
        (J::Failed, None, TrialRole::Train, S::Failed),
        (J::Cancelled, None, TrialRole::Train, S::Cancelled),
        (J::Unknown, None, TrialRole::Train, S::Unknown),
    ];
    for (job, node, role, want) in cases {
        assert_eq!(
            view::trial_state_from_queue(job, node, role),
            want,
            "{job:?} {node:?} {role:?}"
        );
    }
}

#[test]
fn every_outcome_maps_to_a_trial_state() {
    use TrialOutcome as O;
    use TrialState as S;
    let cases = [
        (O::Completed, TrialRole::Train, S::Scoring),
        (O::Completed, TrialRole::ChampionEval, S::Scoring),
        (O::Completed, TrialRole::Eval, S::Failed),
        (O::EarlyStopped, TrialRole::Train, S::Stopped),
        (O::Preempted, TrialRole::Train, S::Stopped),
        (O::BudgetExhausted, TrialRole::Train, S::Stopped),
        (O::NotAdmitted, TrialRole::Train, S::Stopped),
        (O::Diverged, TrialRole::Train, S::Failed),
        (O::Oom, TrialRole::Train, S::Failed),
        (O::Failed, TrialRole::Eval, S::Failed),
        (O::Lost, TrialRole::Train, S::Failed),
        (O::TimedOut, TrialRole::Train, S::Failed),
        (O::Cancelled, TrialRole::Train, S::Cancelled),
        (O::Refused, TrialRole::Train, S::Refused),
    ];
    for (outcome, role, want) in cases {
        assert_eq!(
            view::trial_state_from_outcome(outcome, role, false),
            want,
            "{outcome:?} {role:?}"
        );
        assert_eq!(
            view::trial_state_from_outcome(outcome, role, true),
            S::Scored,
            "a scored trial is scored: {outcome:?} {role:?}"
        );
    }
}

#[test]
fn holds_show_by_name_with_their_priority_and_project() {
    let sb = Sandbox::empty();
    let holds: [(&str, Vec<HoldReason>); 4] = [
        (
            "20261201-110000-000000011",
            vec![HoldReason::new("presence.cpu", HoldKind::Presence).with_reason("owner present")],
        ),
        (
            "20261201-110100-000000012",
            vec![HoldReason::new("fair.cap", HoldKind::Queue).with_reason("vision at its cap")],
        ),
        (
            "20261201-110200-000000013",
            vec![
                HoldReason::new("after", HoldKind::Dependency).with_reason("waits for job x"),
                HoldReason::new("capacity.cpu", HoldKind::Capacity).with_resource("cpu"),
                HoldReason::new("pool.licence", HoldKind::Pool).with_resource("licence"),
            ],
        ),
        (
            "20261201-110300-000000014",
            vec![HoldReason::new("gpu-host", HoldKind::Host).with_reason("box2 is down")],
        ),
    ];
    let mut records: Vec<ExpRecord> = vec![
        declared(TENANT, EXP, T).into(),
        arm("conv", T + 10, "h").into(),
    ];
    for (seed, (job, held)) in holds.iter().enumerate() {
        let seed = seed as u64;
        records.push(queued("conv", seed, T + 20).into());
        records.push(started("conv", seed, TrialRole::Train, job, T + 30).into());
        let dir = sb.root().join("jobs").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("state"), "queued").unwrap();
        std::fs::write(
            dir.join("plan.json"),
            json!({"name": "train_digits", "nodes": [
                {"idx": 0, "stage_name": "command", "args_summary": "", "label": "train"}],
                "edges": []})
            .to_string(),
        )
        .unwrap();
        let priority = -(seed as i64);
        std::fs::write(
            dir.join("launch.json"),
            json!({"schema": "blut.launch/v1", "class": "batch",
                   "ticket": {"project": format!("p{seed}"), "priority": priority}})
            .to_string(),
        )
        .unwrap();
        let lines = [
            json!({"kind": "stage_begin", "node_idx": 0, "stage_name": "command",
                   "input_hash": "h", "at_ms": (T as u64 + 40) * 1000}),
            json!({"kind": "stage_held", "node_idx": 0, "stage_name": "command",
                   "hold": held, "at_ms": (T as u64 + 41) * 1000}),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(dir.join("status.jsonl"), text).unwrap();
    }
    let ledger: String = records
        .iter()
        .map(|r| format!("{}\n", serde_json::to_string(r).unwrap()))
        .collect();
    std::fs::write(sb.sources().exp_ledger, ledger).unwrap();

    let board = fixture_board(&sb, &at_now());
    type Row = (TrialState, Vec<String>, Option<i8>, Option<String>);
    let rows: Vec<Row> = board.arms[0]
        .trials
        .iter()
        .map(|t| (t.state, t.held_by.clone(), t.priority, t.project.clone()))
        .collect();
    let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        rows,
        [
            (
                TrialState::Held,
                s(&["presence.cpu"]),
                Some(0),
                Some("p0".into())
            ),
            (
                TrialState::Held,
                s(&["fair.cap"]),
                Some(-1),
                Some("p1".into())
            ),
            (
                TrialState::Held,
                s(&["dependency", "capacity", "pool"]),
                Some(-2),
                Some("p2".into())
            ),
            (
                TrialState::Held,
                s(&["held by gpu-host - box2 is down"]),
                Some(-3),
                Some("p3".into())
            ),
        ]
    );
    let table = render::table(&board);
    assert!(
        table.contains("presence.cpu") && table.contains("project p1"),
        "{table}"
    );
    assert!(table.contains("priority -2"), "{table}");
}

#[test]
fn hold_names() {
    let named = [
        (
            HoldReason::new("capacity.ram", HoldKind::Capacity),
            "capacity",
        ),
        (HoldReason::new("pool.gpu", HoldKind::Pool), "pool"),
        (HoldReason::new("paused", HoldKind::Paused), "paused"),
        (
            HoldReason::new("presence.ram", HoldKind::Presence),
            "presence.ram",
        ),
        (
            HoldReason::new("presence.gpu", HoldKind::Presence),
            "presence.gpu",
        ),
        (HoldReason::new("owner", HoldKind::Presence), "presence"),
        (HoldReason::new("fair.cap", HoldKind::Queue), "fair.cap"),
        (HoldReason::new("after", HoldKind::Dependency), "dependency"),
    ];
    for (hold, name) in named {
        assert_eq!(view::hold_name(&hold), name, "{hold:?}");
    }
    // A hold the view has no name for prints its whole text, as a kind a
    // later version adds would.
    for hold in [
        HoldReason::new("queue.order", HoldKind::Queue).with_reason("behind 3"),
        HoldReason::new("ram-free", HoldKind::Ambient)
            .with_current(10.0)
            .with_limit(">=", 16.0)
            .with_unit("G"),
    ] {
        assert_eq!(view::hold_name(&hold), hold.to_string());
    }
}

// ── curves ──────────────────────────────────────────────────────────

fn points(series: &[blut_types::experiment::view::CurveSeries], job: &str) -> Vec<(i64, f64)> {
    series
        .iter()
        .find(|s| s.job_id == job)
        .unwrap_or_else(|| panic!("a series of {job}"))
        .points
        .iter()
        .map(|p| (p.step, p.value))
        .collect()
}

#[test]
fn curves_from_the_index_and_from_the_log_are_equal_and_never_mix_nodes() {
    let sb = Sandbox::fixture();
    let src = sb.sources();
    let from_log = view::curves(&src, EXP, "ctrl", None, &at_now())
        .unwrap()
        .unwrap();
    assert_eq!(from_log.schema, EXP_CURVES_SCHEMA);
    assert_eq!(
        from_log.metrics,
        ["loss"],
        "the experiment's display curves"
    );
    assert_eq!(from_log.champion_arm.as_deref(), Some("conv"));
    let seen: Vec<(CurveSide, &str, CurveSource, bool)> = from_log
        .series
        .iter()
        .map(|s| (s.side, s.job_id.as_str(), s.source, s.live))
        .collect();
    assert_eq!(
        seen,
        [
            (CurveSide::Champion, J1, CurveSource::StatusLog, false),
            (CurveSide::Champion, J7, CurveSource::StatusLog, true),
            (CurveSide::Challenger, J3, CurveSource::StatusLog, false),
        ],
        "conv's seed 1 has no job directory, so no curve"
    );
    // The train node only, one point per step, the later value of step 500.
    assert_eq!(
        points(&from_log.series, J1),
        [
            (0, 2.0),
            (100, 1.6),
            (200, 1.3),
            (300, 1.1),
            (400, 0.95),
            (500, 0.85),
            (600, 0.8),
            (700, 0.76),
            (800, 0.73),
            (900, 0.71),
        ]
    );

    sb.index_lineage();
    // A value that is no number is dropped.
    let db = blut::lineage_db::LineageDb::open_at(&src.lineage_db).unwrap();
    let row = blut::lineage_db::MetricRow {
        job_id: J1.to_string(),
        node_idx: 0,
        step: 1000,
        metric: "loss".to_string(),
        value: f64::INFINITY,
        wall_unix: None,
        restricted: false,
    };
    db.record_metrics(&[row]).unwrap();
    drop(db);
    let from_index = view::curves(&src, EXP, "ctrl", None, &at_now())
        .unwrap()
        .unwrap();
    let sources: Vec<CurveSource> = from_index.series.iter().map(|s| s.source).collect();
    assert_eq!(
        sources,
        [
            CurveSource::Lineage,
            CurveSource::StatusLog,
            CurveSource::Lineage
        ],
        "the live job is always read from its log"
    );
    for job in [J1, J3] {
        assert_eq!(
            points(&from_index.series, job),
            points(&from_log.series, job),
            "{job}"
        );
    }

    let lr = view::curves(&src, EXP, "conv", Some("lr"), &at_now())
        .unwrap()
        .unwrap();
    assert_eq!(lr.champion_arm, None, "conv is the champion's arm");
    assert!(
        lr.series
            .iter()
            .all(|s| s.metric == "lr" && s.side == CurveSide::Challenger)
    );
    assert_eq!(lr.series.len(), 2);
    assert!(
        view::curves(&src, EXP, "nope", None, &at_now())
            .unwrap()
            .is_none()
    );
}

#[test]
fn downsampling_keeps_the_ends_and_the_extremes() {
    let n = 10_000;
    let mut pts: Vec<CurvePoint> = (0..n)
        .map(|i| CurvePoint::new(i, ((i * 7919) % 1000) as f64 / 1000.0))
        .collect();
    pts[4321].value = -5.0;
    pts[8765].value = 9.0;
    pts[0].value = 0.123;
    pts[n as usize - 1].value = 0.456;
    let kept = view::downsample(&pts, view::CURVE_POINTS);
    assert!(kept.len() <= view::CURVE_POINTS, "{}", kept.len());
    assert!(kept.len() > view::CURVE_POINTS / 2, "{}", kept.len());
    assert_eq!(kept.first(), pts.first());
    assert_eq!(kept.last(), pts.last());
    assert!(kept.contains(&pts[4321]) && kept.contains(&pts[8765]));
    assert!(
        kept.windows(2).all(|w| w[0].step < w[1].step),
        "in step order"
    );
    assert_eq!(view::downsample(&pts[..10], 500), pts[..10].to_vec());
}

// ── scorecards and verdicts ─────────────────────────────────────────

#[test]
fn the_scorecard_diff_and_the_verdict_history() {
    let sb = Sandbox::fixture();
    let src = sb.sources();
    let diff = view::scorecard_diff(&src, EXP, "ctrl", &ViewOptions::new())
        .unwrap()
        .unwrap();
    assert!(diff.comparable, "{:?}", diff.mismatches);
    assert_eq!(diff.champion_model, Some(model_of("conv")));
    assert_eq!(
        diff.champion_scorecard,
        Some(id("e1")),
        "conv's scorecard is the champion's now"
    );
    assert_eq!(diff.challenger_scorecard, Some(id("e2")));
    let rows: Vec<(&str, Option<f64>, Option<f64>)> = diff
        .rows
        .iter()
        .map(|r| (r.metric.as_str(), r.champion, r.challenger))
        .collect();
    assert_eq!(
        rows,
        [
            ("accuracy", Some(0.9375), Some(0.8125)),
            ("latency", Some(14.0), Some(12.5))
        ]
    );
    assert_eq!(diff.rows[1].unit.as_deref(), Some("ms"));
    let wide = view::scorecard_diff(&src, EXP, "wide", &ViewOptions::new())
        .unwrap()
        .unwrap();
    assert!(!wide.comparable && wide.challenger_scorecard.is_none());
    assert!(
        wide.rows
            .iter()
            .all(|r| r.challenger.is_none() && r.delta.is_none())
    );

    let history = view::verdicts(&src, EXP, &ViewOptions::new())
        .unwrap()
        .unwrap();
    let rows = render::verdict_rows(&history);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][1], "ctrl");
    assert_eq!(rows[0][2], "REPORTED (stale)");
    assert_eq!(rows[1][2], "WIN, 1 seed");
    assert_eq!(history.verdicts[1].verdict.seeds_needed, Some(5));
}

// ── read only ───────────────────────────────────────────────────────

type Tree = BTreeMap<PathBuf, (u64, Option<SystemTime>, Vec<u8>)>;

/// Every file of the stores in `root` (the ledger and lineage index in
/// `data`, the jobs, the admission state with the duration history, and the
/// registry) but SQLite's `-wal` and `-shm`, with its length, modification
/// time and content.
fn stores(root: &Path) -> Tree {
    let mut out = Tree::new();
    for dir in ["data", "jobs", "admission"] {
        tree(root, &root.join(dir), &mut out);
    }
    let registry = root.join("registry.db");
    if let Ok(meta) = std::fs::metadata(&registry) {
        out.insert(
            PathBuf::from("registry.db"),
            (
                meta.len(),
                meta.modified().ok(),
                std::fs::read(&registry).unwrap(),
            ),
        );
    }
    out
}

fn tree(root: &Path, dir: &Path, out: &mut Tree) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            let name = path.to_string_lossy().into_owned();
            if name.ends_with("-wal") || name.ends_with("-shm") {
                continue;
            }
            let meta = std::fs::metadata(&path).unwrap();
            if meta.is_dir() {
                stack.push(path);
                continue;
            }
            out.insert(
                path.strip_prefix(root).unwrap().to_path_buf(),
                (
                    meta.len(),
                    meta.modified().ok(),
                    std::fs::read(&path).unwrap(),
                ),
            );
        }
    }
}

/// Every view and every CLI verb of this package, once.
fn read_everything(sb: &Sandbox) {
    let src = sb.sources();
    for opts in [
        at_now(),
        ViewOptions::export(),
        at_now().with_all_revisions(true),
    ] {
        view::list(&src, &opts).unwrap();
        view::board(&src, EXP, &opts).unwrap();
        view::curves(&src, EXP, "ctrl", None, &opts).unwrap();
        view::curves(&src, EXP, "conv", Some("lr"), &opts).unwrap();
        view::scorecard_diff(&src, EXP, "conv", &opts).unwrap();
        view::verdicts(&src, EXP, &opts).unwrap();
    }
    run_cli(&["blut", "exp", "board", EXP]);
    run_cli(&["blut", "exp", "list", "--json"]);
    run_cli(&["blut", "exp", "curves", EXP, "ctrl"]);
}

#[test]
fn reading_changes_no_store() {
    let sb = Sandbox::fixture();
    sb.index_lineage();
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
    read_everything(&sb);
    let after = stores(sb.root());
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>(),
        "no file created or removed"
    );
    for (path, was) in &before {
        assert!(after.get(path) == Some(was), "{} changed", path.display());
    }
}

#[test]
fn reading_creates_no_store_that_is_absent() {
    let sb = Sandbox::empty();
    let src = sb.sources();
    assert!(view::list(&src, &at_now()).unwrap().experiments.is_empty());
    assert!(view::board(&src, EXP, &at_now()).unwrap().is_none());
    run_cli(&["blut", "exp", "list"]);
    copy_tree(&fixtures().join("jobs"), &sb.root().join("jobs"));
    std::fs::write(&src.exp_ledger, fixture_ledger()).unwrap();
    read_everything(&sb);
    for absent in [
        src.lineage_db.clone(),
        src.registry_db.clone(),
        sb.root().join("admission").join("history"),
        sb.root().join("exp"),
    ] {
        assert!(!absent.exists(), "{} was created", absent.display());
    }
    let board = fixture_board(&sb, &at_now());
    let champion = board.experiment.champion.unwrap();
    assert_eq!(champion.pointer, None);
    assert!(!champion.consistent, "no registry, so no pointer to agree");
}

#[test]
fn a_wal_database_opens_without_its_shm_file() {
    let sb = Sandbox::fixture();
    sb.index_lineage();
    for db in [sb.sources().registry_db, sb.sources().lineage_db] {
        let mut shm = db.clone().into_os_string();
        shm.push("-shm");
        let _ = std::fs::remove_file(PathBuf::from(&shm));
        assert!(!Path::new(&shm).exists());
    }
    let board = fixture_board(&sb, &at_now());
    assert!(
        board.experiment.champion.unwrap().consistent,
        "the registry was read"
    );
    let curves = view::curves(&sb.sources(), EXP, "ctrl", None, &at_now())
        .unwrap()
        .unwrap();
    assert_eq!(
        curves.series[0].source,
        CurveSource::Lineage,
        "the index was read"
    );
}

// ── the CLI ─────────────────────────────────────────────────────────

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(
        blut::framework::cookbook::Catalog::new(),
        args,
    ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `args` in a child process: its exit code and what it printed.
fn cli(args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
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

fn run_cli(args: &[&str]) -> String {
    let (code, body, stderr) = cli(args);
    assert_eq!(code, 0, "blut {args:?} failed:\n{body}\n{stderr}");
    body
}

/// The markdown board with the live trial's elapsed time blanked: the CLI
/// reads the clock.
fn without_live_elapsed(md: &str) -> String {
    md.lines()
        .map(|line| {
            if line.contains(J7) {
                let mut cells: Vec<&str> = line.split(" | ").collect();
                cells[5] = "<elapsed>";
                cells.join(" | ")
            } else {
                line.to_string()
            }
        })
        .map(|line| format!("{line}\n"))
        .collect()
}

#[test]
fn the_cli_prints_the_board_the_list_and_the_curves() {
    let sb = Sandbox::fixture();
    let json = run_cli(&["blut", "exp", "board", EXP, "--json"]);
    let board: ExpBoard = serde_json::from_str(&json).unwrap();
    assert_eq!(board.schema, EXP_BOARD_SCHEMA);
    assert_eq!((board.ledger_malformed, board.ledger_unknown), (1, 1));
    let expected = fixture_board(&sb, &ViewOptions::new().at_unix_ms(board.generated_unix_ms));
    assert_eq!(board, expected, "the CLI prints the view");

    let md = run_cli(&["blut", "exp", "board", EXP, "--format", "md"]);
    assert_eq!(
        without_live_elapsed(&md),
        without_live_elapsed(&read_golden("board.md"))
    );
    assert!(
        md.contains("1 malformed line, 1 line of a later version"),
        "{md}"
    );

    let text = run_cli(&["blut", "exp", "board", EXP]);
    assert!(
        text.starts_with("experiment  digits (tenant default)\n"),
        "{text}"
    );
    assert!(text.contains("WIN, 1 seed"), "{text}");

    let list = run_cli(&["blut", "exp", "list"]);
    assert!(list.starts_with("EXPERIMENT "), "{list}");
    assert!(
        list.contains("ledger: 1 malformed line, 1 line of a later version skipped"),
        "{list}"
    );
    let list: serde_json::Value =
        serde_json::from_str(&run_cli(&["blut", "exp", "list", "--json"])).unwrap();
    assert_eq!(list["schema"], EXP_LIST_SCHEMA);
    assert_eq!(list["ledger_unknown"], 1);

    let curves: serde_json::Value =
        serde_json::from_str(&run_cli(&["blut", "exp", "curves", EXP, "ctrl", "--json"])).unwrap();
    assert_eq!(curves["schema"], EXP_CURVES_SCHEMA);
    let table = run_cli(&["blut", "exp", "curves", EXP, "ctrl", "--metric", "lr"]);
    assert!(table.starts_with("SIDE "), "{table}");

    let (code, _, stderr) = cli(&["blut", "exp", "board", "nope"]);
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("no experiment 'nope'"), "{stderr}");
    let (code, _, _) = cli(&["blut", "exp", "curves", EXP, "nope"]);
    assert_eq!(code, 2);
    let (code, _, _) = cli(&["blut", "exp", "board", EXP, "--tenant", "a/b/c"]);
    assert_eq!(code, 2);
}
