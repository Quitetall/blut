// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Champion policy flows, reconcile, the `exp` alias verbs, cache protection
//! and model-card verdicts (EX-champion-ops), through the public API and the
//! CLI in a child process:
//!
//! - `auto` moves `@champion` once per verdict, refuses a stale verdict and
//!   never moves it for a control arm;
//! - `approve` waits for `exp promote`, which records who approved; an
//!   override promotes over a reject verdict and never over one that is not
//!   comparable;
//! - rollback, reconcile, reject, bootstrap from another model name;
//! - `blut cache prune` keeps what experiments need, end to end;
//! - the experiment section of a model card.
//!
//! Every test points each state directory into its own temp dir, under one
//! lock.
// The env lock is a std Mutex held across the awaited calls, as in the other
// env-pinning tests; no other task contends for it.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use blut::exp::champion::{self, PolicyOutcome, Sources};
use blut::exp::ledger::ExpLedger;
use blut::exp::{reconcile, retention};
use blut::framework::artifact::{Artifact, ContentHash, InvocationKey};
use blut::framework::cache::CacheHandle;
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedArtifact, Stage, StageContext};
use blut::lineage_db::{ArtifactRow, LineageDb, MetricRow, RunRow};
use blut::model_registry::{self as mr, ChampionEvidence, ModelOrigin};
use blut_types::cookbook::{InstalledCookbook, InstalledCookbooks};
use blut_types::experiment::{
    Aggregate, ArmCreated, ArmDisposition, ArmState, Author, AuthorKind, ChampionChanged,
    ChangeCause, Decider, Decision, ExpRecord, ExpVerdict, ExperimentDeclared, MetricScore,
    MetricSet, Mismatch, ParentRef, PromotionPolicy, RejectReason, ResolvedArm, ResolvedTarget,
    ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, StatsLevel, SuitePins,
    TrialEnded, TrialKeys, TrialMarker, TrialOutcome, TrialPurpose, TrialQueued, TrialRole,
    TrialStarted, VerdictAction, VerdictRecorded, trial_id,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const T: &str = "default";
const EXP: &str = "digits";
const MODEL: &str = "digits";
const SUITE: &str = "sha256:5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";
const POLICY: &str = "sha256:policy-1";
const CHILD_ARGS_ENV: &str = "BLUT_EXP_CHAMPION_TEST_CLI_ARGS";
const BEGIN: &str = "EXP-CHAMPION-CLI-BEGIN";
const END: &str = "EXP-CHAMPION-CLI-END";

/// A checkpoint hash made of one repeated hex digit.
fn h(c: char) -> String {
    std::iter::repeat_n(c, 64).collect()
}

/// A content id of `label`: `sha256:` and the label's bytes in hex,
/// padded to 64 digits.
fn content_id(label: &str) -> String {
    let hex: String = label.bytes().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex:0<64}")
}

/// A content id as an export names it: its hex.
fn hex(id: &str) -> String {
    id.trim_start_matches("sha256:").to_string()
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
            ("BLUT_ACTOR", "tester".into()),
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

    fn records(&self) -> Vec<ExpRecord> {
        self.ledger().read().unwrap().records
    }

    fn changes(&self) -> Vec<ChampionChanged> {
        self.records()
            .into_iter()
            .filter_map(|r| match r {
                ExpRecord::ChampionChanged(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    fn registry(&self) -> rusqlite::Connection {
        mr::open_at(&self.root().join("registry.db")).unwrap()
    }

    fn champion(&self) -> Option<String> {
        mr::resolve_pointer(&self.registry(), T, MODEL, "champion").unwrap()
    }

    fn trail(&self) -> Vec<mr::MoveRecord> {
        mr::history_records(&self.registry(), T, MODEL, "champion").unwrap()
    }

    /// The decider of the champion's newest move, from its evidence.
    fn last_decider(&self) -> Decider {
        let row = self.trail().pop().unwrap();
        let ev: ChampionEvidence = serde_json::from_value(row.evidence.unwrap()).unwrap();
        ev.decided_by
    }

    /// No policy appends `Record::Promoted` (D11): the run ledger holds none.
    fn assert_no_promoted_record(&self) {
        let path = self.root().join("data").join("run-ledger.jsonl");
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(!text.contains("\"promoted\""), "{text}");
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

fn declared(policy: PromotionPolicy, suite: &str) -> ExperimentDeclared {
    ExperimentDeclared::new(
        T,
        EXP,
        1,
        "train",
        MODEL,
        "train",
        MetricSet::new(Vec::new()),
    )
    .with_suite_hash(suite.to_string())
    .with_policy_hash(POLICY.to_string())
    .with_promotion(policy)
    .with_by("tester".to_string())
}

/// Arm `name` with the code snapshot `code`.
fn arm(sb: &Sandbox, name: &str, control: bool, code: Option<&str>) {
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
    let created = ArmCreated::new(
        T,
        2,
        format!("{name} is better"),
        Author::new(AuthorKind::User, "tester"),
        resolved,
    )
    .with_control(control);
    sb.append(created);
}

fn dispose(sb: &Sandbox, name: &str, state: ArmState) {
    sb.append(ArmDisposition::new(
        T, EXP, 3, name, state, "test", "tester",
    ));
}

fn metrics() -> BTreeMap<String, MetricScore> {
    BTreeMap::from([(
        "accuracy".to_string(),
        MetricScore::measured(0.9, 10, Aggregate::Mean),
    )])
}

/// Seed `seed` (number `index`) of `arm`, trained as `hash` by its own job,
/// registered under its arm aliases and scored. Returns the scorecard id.
fn trained(sb: &Sandbox, name: &str, seed: u64, index: u32, hash: &str) -> String {
    let job = format!("job-{name}-s{seed}");
    let origin = ModelOrigin::new(hash, T, MODEL, &job)
        .with_trial(EXP, name, seed, index)
        .with_config_fingerprint(Some(fp(name)));
    mr::register_arm_model(&mut sb.registry(), &origin, 3).unwrap();
    let subject = ScoredSubject::Trial {
        arm: name.to_string(),
        trial_id: trial_id(EXP, name, seed),
        seed,
        seed_index: index,
        run_uid: job,
        model_id: hash.to_string(),
        config_fingerprint: fp(name),
    };
    scored(sb, subject, &content_id(&format!("card-{name}-s{seed}")))
}

fn scored(sb: &Sandbox, subject: ScoredSubject, id: &str) -> String {
    let card = Scorecard::new(
        EXP,
        T,
        subject,
        SUITE,
        metrics(),
        ScoreProvenance::new("job-eval", Vec::new()).with_restricted(false),
    );
    sb.append(ScorecardRecorded::new(4, id, card));
    id.to_string()
}

/// A verdict on `arm` against the champion `champion`, recorded.
fn verdict(
    sb: &Sandbox,
    name: &str,
    champion: (&str, &str),
    challenger_card: &str,
    decision: Decision,
    action: VerdictAction,
) -> VerdictRecorded {
    let (champion_hash, champion_card) = champion;
    let v = ExpVerdict::new(
        EXP,
        T,
        name,
        fp(name),
        StatsLevel::Checkpoint,
        champion_hash,
        decision,
    )
    .with_suite_hash(SUITE.to_string())
    .with_policy_hash(POLICY.to_string())
    .with_champion_scorecards(vec![champion_card.to_string()])
    .with_challenger_scorecards(vec![challenger_card.to_string()])
    .with_evidence_digest(format!("evidence-{name}-{champion_hash}"));
    let id = content_id(&format!("verdict-{name}-{}", &champion_hash[..4]));
    let recorded = VerdictRecorded::new(5, id, v, action, "driver");
    sb.append(recorded.clone());
    recorded
}

fn reject() -> Decision {
    Decision::Reject {
        reasons: vec![RejectReason::NoMeaningfulImprovement],
    }
}

/// Claim the model name and make seed 0 of arm `base` (checkpoint `hash`)
/// the first champion. Returns its scorecard id.
fn bootstrap_base(sb: &Sandbox, hash: &str) -> String {
    arm(sb, "base", false, Some("sha256:code-base"));
    mr::claim_name(&sb.registry(), T, MODEL, EXP, 1).unwrap();
    let card = trained(sb, "base", 0, 0, hash);
    run(champion::bootstrap(
        &sb.src(),
        None,
        EXP,
        hash,
        &card,
        "tester",
        "the first one",
    ))
    .unwrap();
    card
}

fn promoted(outcome: PolicyOutcome) -> mr::ChampionMove {
    match outcome {
        PolicyOutcome::Promoted(moved) => moved,
        other => panic!("not promoted: {other:?}"),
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
/// between the markers, and its errors.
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

// ── 1. the policy ───────────────────────────────────────────────────

#[test]
fn auto_promotes_once_and_never_on_a_stale_or_control_verdict() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Auto, SUITE));
    let (a, b, c, d) = (h('a'), h('b'), h('c'), h('d'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    trained(&sb, "conv", 8, 1, &h('9'));
    arm(&sb, "wide", false, None);
    let c_card = trained(&sb, "wide", 0, 0, &c);
    // Both are judged against A.
    let wide = verdict(
        &sb,
        "wide",
        (&a, &a_card),
        &c_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    let conv = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    let src = sb.src();

    let moved = promoted(run(champion::apply_policy(&src, &conv)).unwrap());
    assert_eq!(
        (moved.from.as_deref(), moved.to.as_str()),
        (Some(a.as_str()), b.as_str())
    );
    assert_eq!(sb.champion(), Some(b.clone()), "seed 0, never another seed");
    let changes = sb.changes();
    assert_eq!(changes.len(), 2, "the bootstrap and this move");
    let change = changes.last().unwrap();
    assert_eq!(change.registry_seq, moved.seq);
    assert_eq!(change.cause, ChangeCause::Promote);
    assert_eq!(change.verdict_id.as_deref(), Some(conv.verdict_id.as_str()));
    assert_eq!(
        (change.to.arm.as_deref(), change.to.seed),
        (Some("conv"), Some(7))
    );
    assert!(matches!(change.decider, Some(Decider::Auto { .. })));

    // Again: nothing changes.
    let (lines, rows) = (sb.records().len(), sb.trail().len());
    let again = promoted(run(champion::apply_policy(&src, &conv)).unwrap());
    assert_eq!(again, moved);
    assert_eq!((sb.records().len(), sb.trail().len()), (lines, rows));

    // The champion moved since wide was judged.
    let stale = run(champion::apply_policy(&src, &wide)).unwrap();
    assert!(
        matches!(stale, PolicyOutcome::StaleVerdict(ref m) if m.contains("recompute")),
        "{stale:?}"
    );
    assert_eq!(sb.champion(), Some(b.clone()));

    // A control arm never moves it.
    arm(&sb, "ctl", true, None);
    let d_card = trained(&sb, "ctl", 0, 0, &d);
    let ctl = verdict(
        &sb,
        "ctl",
        (&b, &b_card),
        &d_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    assert_eq!(
        run(champion::apply_policy(&src, &ctl)).unwrap(),
        PolicyOutcome::NoAction
    );
    // Neither does a verdict that is not promote.
    let lose = verdict(
        &sb,
        "wide",
        (&b, &b_card),
        &c_card,
        reject(),
        VerdictAction::None,
    );
    assert_eq!(
        run(champion::apply_policy(&src, &lose)).unwrap(),
        PolicyOutcome::NoAction
    );
    assert_eq!(sb.champion(), Some(b));
    assert_eq!(sb.changes().len(), 2);
    sb.assert_no_promoted_record();
}

#[test]
fn approve_waits_for_a_person_and_override_never_passes_not_comparable() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b, e, f) = (h('a'), h('b'), h('e'), h('f'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    let conv = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::AwaitingApproval,
    );
    assert_eq!(
        run(champion::apply_policy(&sb.src(), &conv)).unwrap(),
        PolicyOutcome::AwaitingApproval
    );
    assert_eq!(sb.champion(), Some(a.clone()));

    let (code, out, err) = cli(&["exp", "promote", EXP, "conv", "--reason", "clear win"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("digits@champion: base.s0 -> conv.s7"), "{out}");
    assert_eq!(sb.champion(), Some(b.clone()));
    let approved = Decider::Approved {
        actor: "tester".into(),
        reason: "clear win".into(),
    };
    assert_eq!(sb.last_decider(), approved);
    let change = sb.changes().pop().unwrap();
    assert_eq!(
        (change.cause, change.decider),
        (ChangeCause::Promote, Some(approved))
    );

    // A reject verdict promotes only with --override.
    arm(&sb, "lose", false, None);
    let e_card = trained(&sb, "lose", 0, 0, &e);
    verdict(
        &sb,
        "lose",
        (&b, &b_card),
        &e_card,
        reject(),
        VerdictAction::None,
    );
    let (code, _, err) = cli(&["exp", "promote", EXP, "lose", "--reason", "hm"]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("--override"), "{err}");
    assert_eq!(sb.champion(), Some(b.clone()));
    let (code, _, err) = cli(&[
        "exp",
        "promote",
        EXP,
        "lose",
        "--override",
        "--reason",
        "ship it anyway",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(sb.champion(), Some(e.clone()));
    assert_eq!(
        sb.last_decider(),
        Decider::Override {
            actor: "tester".into(),
            reason: "ship it anyway".into(),
        }
    );
    assert_eq!(sb.changes().pop().unwrap().cause, ChangeCause::Override);

    // Not comparable: never, --override included (exit 3).
    arm(&sb, "nc", false, None);
    let f_card = trained(&sb, "nc", 0, 0, &f);
    let nc = Decision::NotComparable {
        reasons: vec![Mismatch::new("suite")],
    };
    verdict(&sb, "nc", (&e, &e_card), &f_card, nc, VerdictAction::None);
    let (code, _, err) = cli(&["exp", "promote", EXP, "nc", "--override", "--reason", "x"]);
    assert_eq!(code, 3, "{err}");
    assert_eq!(sb.champion(), Some(e));
    sb.assert_no_promoted_record();
}

// ── 2. rollback ─────────────────────────────────────────────────────

#[test]
fn rolling_back_twice_restores_the_first_champion_and_its_pins() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Auto, SUITE));
    let (a, b, c) = (h('a'), h('b'), h('c'));
    let a_card = bootstrap_base(&sb, &a);
    let a_pins = mr::current_champion(&sb.registry(), T, MODEL)
        .unwrap()
        .unwrap()
        .pins;
    assert!(a_pins.is_some());
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 0, 0, &b);
    let conv = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    promoted(run(champion::apply_policy(&sb.src(), &conv)).unwrap());
    arm(&sb, "wide", false, None);
    let c_card = trained(&sb, "wide", 0, 0, &c);
    let wide = verdict(
        &sb,
        "wide",
        (&b, &b_card),
        &c_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    promoted(run(champion::apply_policy(&sb.src(), &wide)).unwrap());
    assert_eq!(sb.champion(), Some(c.clone()));

    let (code, out, err) = cli(&["exp", "rollback", EXP, "--reason", "c regressed"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("wide.s0 -> conv.s0"), "{out}");
    assert!(!err.contains("warning"), "{err}");
    assert_eq!(sb.champion(), Some(b));

    // The experiment moved to another suite since A was scored.
    sb.append(declared(PromotionPolicy::Auto, "sha256:suite-2"));
    let done = champion::rollback(&sb.src(), None, EXP, "tester", "b too").unwrap();
    assert_eq!(done.moved.to, a);
    assert_eq!(sb.champion(), Some(a.clone()));
    assert_eq!(done.pins, a_pins);
    assert!(
        done.warning.as_deref().is_some_and(|w| w.contains(SUITE)),
        "{:?}",
        done.warning
    );
    let state = mr::current_champion(&sb.registry(), T, MODEL)
        .unwrap()
        .unwrap();
    assert_eq!(state.pins, a_pins);

    let rollbacks: Vec<i64> = sb
        .trail()
        .iter()
        .filter(|row| row.kind == "rollback")
        .map(|row| row.seq)
        .collect();
    assert_eq!(rollbacks.len(), 2);
    let changes = sb.changes();
    for seq in &rollbacks {
        let change = changes.iter().find(|c| c.registry_seq == *seq).unwrap();
        assert_eq!(change.cause, ChangeCause::Rollback);
        assert!(
            matches!(&change.decider, Some(Decider::Rollback { actor, .. }) if actor == "tester")
        );
    }
    let last = changes.last().unwrap();
    assert_eq!((last.registry_seq, &last.pins), (rollbacks[1], &a_pins));
    sb.assert_no_promoted_record();
}

// ── 3. reconcile ────────────────────────────────────────────────────

#[test]
fn reconcile_records_missing_and_outside_moves_once() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Auto, SUITE));
    let (a, b, d) = (h('a'), h('b'), h('d'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 0, 0, &b);
    let conv = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::Auto,
    );
    let moved = promoted(run(champion::apply_policy(&sb.src(), &conv)).unwrap());

    // The ledger line of the move is lost.
    let path = sb.src().exp_ledger;
    let text = std::fs::read_to_string(&path).unwrap();
    let kept: String = text
        .lines()
        .filter(|line| {
            !(line.contains("champion_changed")
                && line.contains(&format!("\"registry_seq\":{}", moved.seq)))
        })
        .map(|line| format!("{line}\n"))
        .collect();
    assert_ne!(kept, text);
    std::fs::write(&path, kept).unwrap();
    let report = reconcile::reconcile(&sb.src(), None, Some(EXP)).unwrap();
    assert_eq!(report.recorded.len(), 1);
    assert_eq!(report.recorded[0].registry_seq, moved.seq);
    assert_eq!(report.recorded[0].cause, ChangeCause::Promote);
    let again = reconcile::reconcile(&sb.src(), None, Some(EXP)).unwrap();
    assert!(again.recorded.is_empty());

    // What a 0.3 binary's `blut model promote … @champion` writes.
    mr::register(&sb.registry(), &d, MODEL, T, None, 6).unwrap();
    sb.registry()
        .execute_batch(&format!(
            "UPDATE model_pointers SET model_hash = '{d}', updated_at = 6 \
               WHERE tenant = '{T}' AND name = '{MODEL}' AND alias = 'champion'; \
             INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at, kind) \
               VALUES ('{T}', '{MODEL}', 'champion', '{d}', 6, 'promote');"
        ))
        .unwrap();
    let report = reconcile::reconcile(&sb.src(), None, None).unwrap();
    assert_eq!(report.recorded.len(), 1);
    let outside = &report.recorded[0];
    assert_eq!(outside.cause, ChangeCause::External);
    assert_eq!(outside.decider, None);
    assert_eq!(outside.pins, None);
    assert_eq!(outside.to.model_id, d);
    assert_eq!(
        outside.from.as_ref().map(|f| f.model_id.as_str()),
        Some(b.as_str())
    );
    let lines = sb.records().len();
    assert!(
        reconcile::reconcile(&sb.src(), None, None)
            .unwrap()
            .recorded
            .is_empty()
    );
    assert_eq!(sb.records().len(), lines);

    // `exp champion show` reconciles too, and says the champion is external.
    let (code, out, err) = cli(&["exp", "champion", "show", EXP]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("outside `blut exp`"), "{out}");
}

#[test]
fn reconcile_registers_a_finished_train_job_its_driver_lost() {
    use blut::framework::{ArtifactContentId, ArtifactMetadata};
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Auto, SUITE));
    mr::claim_name(&sb.registry(), T, MODEL, EXP, 1).unwrap();
    arm(&sb, "x", false, None);
    let job = "job-x-s10";
    let dir = sb.root().join("jobs").join(job);
    let stage = dir.join("stages").join("2-train");
    std::fs::create_dir_all(&stage).unwrap();
    let id = ArtifactContentId::from_digest(ContentHash::of_bytes(b"weights"));
    ArtifactMetadata::new("test.checkpoint", 1, id)
        .write_to(&stage.join("output.metadata.json"))
        .unwrap();
    let marker = TrialMarker::new(
        EXP,
        T,
        "x",
        10,
        0,
        TrialRole::Train,
        TrialPurpose::Challenger,
    )
    .with_model_node(Some(2u32))
    .with_config_fingerprint(fp("x"));
    blut::exp::marker::write_trial_marker(&dir, &marker).unwrap();
    let started = TrialStarted::new(T, EXP, 4, trial_id(EXP, "x", 10), TrialRole::Train, 1, job);
    sb.append(started.clone());
    sb.append(TrialEnded::new(&started, 5, TrialOutcome::Completed));

    let report = reconcile::reconcile(&sb.src(), None, Some(EXP)).unwrap();
    assert_eq!(report.registered, ["arm.x.s10"], "{:?}", report.problems);
    let pointer = mr::resolve_pointer(&sb.registry(), T, MODEL, "arm.x").unwrap();
    assert_eq!(pointer, Some(id.to_hex()));
    let again = reconcile::reconcile(&sb.src(), None, Some(EXP)).unwrap();
    assert!(
        again.registered.is_empty() && again.problems.is_empty(),
        "{again:?}"
    );
}

// ── 4. reject ───────────────────────────────────────────────────────

#[test]
fn reject_needs_a_submitted_arm_and_keeps_its_aliases() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, e) = (h('a'), h('e'));
    let a_card = bootstrap_base(&sb, &a);

    let (code, _, err) = cli(&["exp", "reject", EXP, "never", "--reason", "no"]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("never submitted: use `blut exp arm kill"),
        "{err}"
    );

    arm(&sb, "lose", false, None);
    let e_card = trained(&sb, "lose", 0, 0, &e);
    let lose = verdict(
        &sb,
        "lose",
        (&a, &a_card),
        &e_card,
        reject(),
        VerdictAction::None,
    );
    let (code, out, err) = cli(&["exp", "reject", EXP, "lose", "--reason", "agreed"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains(&lose.verdict_id), "{out}");
    let dispositions: Vec<ArmDisposition> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ArmDisposition(d) => Some(d),
            _ => None,
        })
        .collect();
    assert_eq!(dispositions.len(), 1);
    assert_eq!(dispositions[0].state, ArmState::Rejected);
    assert_eq!(dispositions[0].reference, lose.verdict_id);
    assert_eq!(dispositions[0].by, "tester");
    // Its aliases stay (D5).
    let pointer = mr::resolve_pointer(&sb.registry(), T, MODEL, "arm.lose").unwrap();
    assert_eq!(pointer, Some(e));

    let (code, out, _) = cli(&["exp", "reject", EXP, "lose", "--reason", "agreed"]);
    assert_eq!(code, 0);
    assert!(out.contains("already"), "{out}");
    let count = sb
        .records()
        .iter()
        .filter(|r| matches!(r, ExpRecord::ArmDisposition(_)))
        .count();
    assert_eq!(count, 1);
    sb.assert_no_promoted_record();
}

// ── 5. bootstrap ────────────────────────────────────────────────────

/// A checkpoint `hash` of model `other`, made by job `job` (none: no
/// origin), at `other@alias`.
fn other_model(sb: &Sandbox, hash: &str, job: Option<&str>, alias: &str) {
    let mut reg = sb.registry();
    mr::register(&reg, hash, "other", T, None, 1).unwrap();
    if let Some(job) = job {
        mr::record_origin(&reg, &ModelOrigin::new(hash, T, "other", job), 1).unwrap();
    }
    mr::promote(&mut reg, hash, T, "other", alias, 1).unwrap();
}

/// Index each run of `runs` in its tenant, scanned at ingest with no reads.
fn indexed_runs(sb: &Sandbox, runs: &[(&str, &str)]) {
    let db = LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
    for (job, tenant) in runs {
        db.record_run(&RunRow {
            job_id: (*job).to_string(),
            recipe: "train".into(),
            tenant: (*tenant).to_string(),
            ..Default::default()
        })
        .unwrap();
        db.mirror_open_custody(job).unwrap();
    }
}

fn lineage_artifact(sb: &Sandbox, job: &str, hash: &str) {
    let db = LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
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
    // An Open v2 custody record and a known file list: the export boundary
    // allows the run and the checkpoint.
    db.mirror_open_custody(job).unwrap();
    db.record_artifact_digests(hash, &[]).unwrap();
}

#[test]
fn bootstrap_from_another_model_name_goes_through_its_origin_job() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let src = sb.src();

    // Its job's lineage id is the same hash: it belongs to `other`.
    let o = h('0');
    other_model(&sb, &o, Some("job-o"), "x");
    lineage_artifact(&sb, "job-o", &o);
    let err = champion::resolve_model_ref(&src, None, EXP, "model://other@x").unwrap_err();
    assert!(
        err.to_string()
            .contains("register under digits by passing job:job-o"),
        "{err}"
    );
    let card = scored(
        &sb,
        ScoredSubject::Champion {
            model_id: o.clone(),
            config_fingerprint: String::new(),
        },
        "sha256:card-o",
    );
    let refused = run(champion::bootstrap(
        &src,
        None,
        EXP,
        "model://other@x",
        &card,
        "tester",
        "o",
    ));
    assert!(refused.is_err());
    assert_eq!(sb.champion(), None);

    // No origin job: refused.
    let q = h('3');
    other_model(&sb, &q, None, "z");
    let err = champion::resolve_model_ref(&src, None, EXP, "model://other@z").unwrap_err();
    assert!(err.to_string().contains("no origin job"), "{err}");

    // Its job's lineage id is another hash: that one becomes the champion.
    let (o2, p) = (h('1'), h('2'));
    other_model(&sb, &o2, Some("job-p"), "y");
    lineage_artifact(&sb, "job-p", &p);
    let resolved = champion::resolve_model_ref(&src, None, EXP, "model://other@y").unwrap();
    assert_eq!(
        (resolved.hash.as_str(), resolved.job.as_deref()),
        (p.as_str(), Some("job-p"))
    );
    let card = scored(
        &sb,
        ScoredSubject::Champion {
            model_id: p.clone(),
            config_fingerprint: String::new(),
        },
        "sha256:card-p",
    );
    let moved = run(champion::bootstrap(
        &src,
        None,
        EXP,
        "model://other@y",
        &card,
        "tester",
        "start from other's run",
    ))
    .unwrap();
    assert_eq!(moved.to, p);
    assert_eq!(sb.champion(), Some(p.clone()));
    let origins = mr::origins(&sb.registry(), &p).unwrap();
    assert!(origins.iter().any(|o| o.job_id == "job-p"), "{origins:?}");
    assert_eq!(
        mr::get_model(&sb.registry(), &p).unwrap().unwrap().name,
        MODEL
    );
    assert_eq!(sb.changes().pop().unwrap().cause, ChangeCause::Set);
    let claims = sb
        .records()
        .iter()
        .filter(|r| matches!(r, ExpRecord::ModelClaimed(_)))
        .count();
    assert_eq!(claims, 1);

    assert_eq!(sb.trail().len(), 1);

    // It has an origin job, so it can be replicated.
    let (code, out, err) = cli(&["exp", "champion", "show", EXP]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("origin    job job-p"), "{out}");
    assert!(!out.contains("cannot be replicated"), "{out}");
}

#[test]
fn a_champion_set_by_bare_hash_cannot_be_replicated() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let a = h('a');
    let card = scored(
        &sb,
        ScoredSubject::Champion {
            model_id: a.clone(),
            config_fingerprint: String::new(),
        },
        "sha256:card-a",
    );
    run(champion::bootstrap(
        &sb.src(),
        None,
        EXP,
        &a,
        &card,
        "tester",
        "by hash",
    ))
    .unwrap();
    assert_eq!(sb.champion(), Some(a));
    let (code, out, err) = cli(&["exp", "champion", "show", EXP]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("cannot be replicated"), "{out}");
    let (code, out, err) = cli(&["exp", "champion", "show", EXP, "--json"]);
    assert_eq!(code, 0, "{err}");
    let shown: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(shown["replicable"], json!(false));
}

// ── 6. what the cache keeps ─────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Blob(String);

impl Artifact for Blob {
    const KIND: &'static str = "exp-champion.blob";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.0.as_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct MakeArgs {}

struct Make;

#[async_trait]
impl Stage for Make {
    const NAME: &'static str = "exp_champion_make";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Blob;
    type Args = MakeArgs;
    async fn run(&self, _: &StageContext, _: (), _: &MakeArgs) -> Result<Blob, StageError> {
        Ok(Blob(String::new()))
    }
}

/// Put checkpoint `n` into the global cache. Returns its entry and hash.
fn cached(sb: &Sandbox, n: u8) -> (InvocationKey, String) {
    let cache = CacheHandle::job_local(sb.root().join("cache"));
    let blob = Blob(format!("checkpoint {n} {}", "w".repeat(8192)));
    let key = InvocationKey::from_digest(ContentHash::of_bytes(format!("entry-{n}").as_bytes()));
    let producer = sb.root().join(format!("producer-{n}"));
    std::fs::create_dir_all(&producer).unwrap();
    let id = cache
        .insert(
            key,
            &Make,
            &ErasedArtifact::from_typed(&blob).unwrap(),
            &producer,
        )
        .unwrap();
    // `accessed` orders the prune; give each entry its own.
    std::thread::sleep(std::time::Duration::from_millis(20));
    (key, id.to_hex())
}

fn still_cached(sb: &Sandbox, key: InvocationKey) -> bool {
    static CHECKS: AtomicU32 = AtomicU32::new(0);
    let into = sb
        .root()
        .join(format!("check-{}", CHECKS.fetch_add(1, Ordering::SeqCst)));
    CacheHandle::job_local(sb.root().join("cache"))
        .lookup(key, &Make, &into)
        .is_some()
}

#[test]
fn cache_prune_keeps_champions_and_open_arms_first_seeds() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (champion_key, c) = cached(&sb, 0);
    let (x0_key, x0) = cached(&sb, 1);
    let (x1_key, x1) = cached(&sb, 2);
    let (k0_key, k0) = cached(&sb, 3);
    bootstrap_base(&sb, &c);
    arm(&sb, "x", false, None);
    trained(&sb, "x", 0, 0, &x0);
    trained(&sb, "x", 1, 1, &x1);
    arm(&sb, "k", false, None);
    trained(&sb, "k", 0, 0, &k0);
    dispose(&sb, "k", ArmState::Killed);

    let protected = retention::protected_content_ids_in(&sb.src()).unwrap();
    let hexes: std::collections::BTreeSet<String> =
        protected.iter().map(|id| id.to_hex()).collect();
    assert_eq!(hexes, [c.clone(), x0.clone()].into_iter().collect());

    let (code, out, err) = cli(&["cache", "prune", "--max-gb", "0"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("kept 2 protected checkpoints"), "{out}");
    assert!(out.contains("cap not met"), "{out}");
    assert!(still_cached(&sb, champion_key), "the champion");
    assert!(still_cached(&sb, x0_key), "an open arm's first seed");
    assert!(!still_cached(&sb, x1_key), "another seed");
    assert!(!still_cached(&sb, k0_key), "a killed arm's first seed");
}

#[test]
fn snapshot_protection_follows_champions_open_arms_trials_suites_and_cookbooks() {
    let sb = Sandbox::new();
    let pins = SuitePins::new("score.py:score").with_code(Some("sha256:code-suite".into()));
    sb.append(declared(PromotionPolicy::Approve, SUITE).with_suite_pins(Some(pins)));
    bootstrap_base(&sb, &h('a'));
    // The champion's arm is closed: its code is kept for the champion.
    dispose(&sb, "base", ArmState::Killed);
    arm(&sb, "x", false, Some("sha256:code-x"));
    arm(&sb, "r", false, Some("sha256:code-r"));
    dispose(&sb, "r", ArmState::Rejected);
    // A closed arm with a queued trial: its code is kept for the trial.
    arm(&sb, "q", false, Some("sha256:code-q"));
    dispose(&sb, "q", ArmState::Parked);
    sb.append(
        TrialQueued::new(T, EXP, 6, "q", 0, 0, TrialPurpose::Challenger)
            .with_config_fingerprint(fp("q"))
            .with_suite_hash(Some(SUITE.to_string())),
    );
    let installed = InstalledCookbooks::new(vec![InstalledCookbook::new(
        "tinyclf",
        "/src/tinyclf",
        "sha256:code-cb",
        "11",
        1,
    )]);
    let ids = retention::protected_snapshot_ids_in(&sb.src(), &installed).unwrap();
    for kept in [
        "sha256:code-base",
        "sha256:code-x",
        "sha256:code-q",
        "sha256:code-suite",
        "sha256:code-cb",
    ] {
        assert!(ids.contains(kept), "{kept} in {ids:?}");
    }
    assert!(!ids.contains("sha256:code-r"), "{ids:?}");

    // A cookbooks.json that cannot be read stops the prune: nothing goes.
    let snapshot = sb.root().join("code").join("snapshot-1");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(snapshot.join("train.py"), "print(1)\n").unwrap();
    std::fs::write(sb.root().join("cookbooks.json"), "{not json").unwrap();
    let (key, _) = cached(&sb, 9);
    let (code, _, err) = cli(&["cache", "prune", "--max-gb", "0"]);
    assert_ne!(code, 0, "{err}");
    assert!(err.contains("cookbooks.json"), "{err}");
    assert!(snapshot.join("train.py").exists());
    assert!(still_cached(&sb, key));
}

// ── 7. model cards and `exp use` ────────────────────────────────────

#[test]
fn the_experiment_section_changes_the_card_hash_and_pointers_do_not() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b) = (h('a'), h('b'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    let conv = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::AwaitingApproval,
    );
    lineage_artifact(&sb, "job-conv-s7", &b);
    // The jobs that trained and measured the champion's and the arm's
    // scorecards ran in the experiment's tenant: the export shows them.
    indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);

    let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
    assert!(card.verify());
    assert_eq!(
        card.job_id.as_ref().map(|j| j.as_str()),
        Some("job-conv-s7")
    );
    assert_eq!(card.recipe.as_ref().map(|r| r.as_str()), Some("train"));
    let section = card.experiment.clone().unwrap();
    assert_eq!((section.arm.as_str(), section.seed.get()), ("conv", 7));
    assert_eq!(
        section
            .scorecard_id
            .as_ref()
            .map(|d| d.as_str().to_string()),
        Some(hex(&b_card))
    );
    assert_eq!(
        section.suite_hash.as_ref().map(|d| d.as_str().to_string()),
        Some(hex(SUITE))
    );
    assert_eq!(section.verdicts.len(), 1);
    assert_eq!(
        section.verdicts[0].verdict_id.as_str(),
        hex(&conv.verdict_id)
    );
    assert_eq!(section.verdicts[0].champion_hash.as_str(), a);
    let mut without = card.clone();
    without.experiment = None;
    assert!(!without.verify(), "the experiment section is hashed");
    let mut unpointed = card.clone();
    unpointed.pointers.clear();
    assert!(unpointed.verify(), "the pointers are not");
    assert!(
        !card
            .pointers
            .iter()
            .any(|p| p.as_str().ends_with("@champion"))
    );

    run(champion::promote_manual(
        &sb.src(),
        None,
        EXP,
        "conv",
        "win",
        "tester",
        false,
    ))
    .unwrap();
    let after = champion::card(&sb.src(), None, EXP, "champion").unwrap();
    assert_eq!(after.card_hash, card.card_hash);
    assert!(
        after
            .pointers
            .iter()
            .any(|p| p.as_str() == "model://digits@champion"),
        "{:?}",
        after.pointers
    );

    let (code, out, err) = cli(&["exp", "card", EXP, "--json"]);
    assert_eq!(code, 0, "{err}");
    let printed: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(printed["card_hash"], json!(card.card_hash.as_str()));
    assert_eq!(printed["experiment"]["arm"], json!("conv"));
}

/// G1: an arm whose name holds the spelling of a record the export boundary
/// withholds (`conv`, here a clinical record's name) is no name a card
/// shows, as an experiment so named is none: the card has no experiment
/// section, and no pointer (`model://digits@arm.conv`) names it. Before the
/// record is registered, both are shown.
#[test]
fn a_card_names_no_arm_or_pointer_spelling_a_withheld_record() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b) = (h('a'), h('b'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Promote,
        VerdictAction::AwaitingApproval,
    );
    lineage_artifact(&sb, "job-conv-s7", &b);
    indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
    // The job's own id (`job-conv-s7`) is an admitted job, not a name.
    let named = |card: &blut::export::cloud::Card| {
        card.pointers.iter().any(|p| p.as_str().contains("conv"))
            || card
                .experiment
                .as_ref()
                .is_some_and(|section| section.arm.as_str() == "conv")
    };
    let open = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
    assert!(open.experiment.is_some());
    assert!(named(&open));

    let conn =
        blut::datasets_db::open_at(&blut::datasets_db::registry_location().unwrap()).unwrap();
    blut::datasets_db::add(
        &conn,
        &blut::datasets_db::DatasetRecord {
            id: "id-conv".into(),
            name: "conv".into(),
            kind: "jsonl".into(),
            source_path: sb.dir.path().join("conv.jsonl"),
            sha256: "ab".repeat(32),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: Some(r#"{"clinical":true}"#.into()),
        },
    )
    .unwrap();
    drop(conn);
    let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
    assert!(card.verify());
    assert!(card.experiment.is_none());
    assert!(!named(&card), "{:?}", card.pointers);
}

/// A card's experiment section leaves out what an export of the experiment
/// leaves out for a job it was drawn from: a scorecard of the checkpoint
/// that a job the export boundary withholds measured, and a verdict computed
/// from it. With that job open, both are shown.
#[test]
fn a_card_shows_no_scorecard_or_verdict_a_withheld_job_measured() {
    for (tenant, shown) in [(T, true), ("clinical/icu", false)] {
        let sb = Sandbox::new();
        sb.append(declared(PromotionPolicy::Approve, SUITE));
        let (a, b) = (h('a'), h('b'));
        let a_card = bootstrap_base(&sb, &a);
        arm(&sb, "conv", false, None);
        let b_card = trained(&sb, "conv", 7, 0, &b);
        let first = verdict(
            &sb,
            "conv",
            (&a, &a_card),
            &b_card,
            Decision::Reported,
            VerdictAction::None,
        );
        lineage_artifact(&sb, "job-conv-s7", &b);
        indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
        // The checkpoint measured again, newer, by an eval job of `tenant`,
        // and a verdict computed from that scorecard.
        let again = content_id("card-conv-s7-again");
        let subject = ScoredSubject::Trial {
            arm: "conv".to_string(),
            trial_id: trial_id(EXP, "conv", 7),
            seed: 7,
            seed_index: 0,
            run_uid: "job-conv-s7".to_string(),
            model_id: b.clone(),
            config_fingerprint: fp("conv"),
        };
        let card = Scorecard::new(
            EXP,
            T,
            subject,
            SUITE,
            metrics(),
            ScoreProvenance::new("job-eval-again", Vec::new()).with_restricted(false),
        );
        sb.append(ScorecardRecorded::new(6, &again, card));
        indexed_runs(&sb, &[("job-eval-again", tenant)]);
        let v = ExpVerdict::new(
            EXP,
            T,
            "conv",
            fp("conv"),
            StatsLevel::Checkpoint,
            &a,
            Decision::Promote,
        )
        .with_suite_hash(SUITE.to_string())
        .with_policy_hash(POLICY.to_string())
        .with_champion_scorecards(vec![a_card.clone()])
        .with_challenger_scorecards(vec![again.clone()]);
        let second = content_id("verdict-conv-again");
        sb.append(VerdictRecorded::new(
            7,
            &second,
            v,
            VerdictAction::None,
            "driver",
        ));

        let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        assert!(card.verify(), "{tenant}");
        let section = card.experiment.clone().unwrap();
        let ids: Vec<String> = section
            .verdicts
            .iter()
            .map(|v| v.verdict_id.as_str().to_string())
            .collect();
        let scorecard = section
            .scorecard_id
            .as_ref()
            .map(|d| d.as_str().to_string());
        if shown {
            assert_eq!(scorecard, Some(hex(&again)), "the newest");
            assert_eq!(ids, [hex(&first.verdict_id), hex(&second)], "{tenant}");
        } else {
            assert_eq!(scorecard, Some(hex(&b_card)), "{tenant}");
            assert_eq!(ids, [hex(&first.verdict_id)], "{tenant}");
            let printed = blut_types::cloud::gatekeeper::to_string(&card).unwrap()
                + card.render().unwrap().as_str();
            assert!(
                !printed.contains(&hex(&again))
                    && !printed.contains(&hex(&second))
                    && !printed.contains("clinical"),
                "{printed}"
            );
        }
    }
}

/// A card's experiment section leaves out a scorecard drawn from a status
/// line or track record marked restricted (docs/EXPORT_BOUNDARY.md §9), and
/// one whose record carries no mark (not judged: fail closed), with the
/// verdict computed from it, though its eval job is open. With the mark
/// cleared (`restricted: false`), both are shown.
#[test]
fn a_card_shows_no_scorecard_or_verdict_drawn_from_a_marked_line() {
    for (mark, shown) in [(Some(false), true), (Some(true), false), (None, false)] {
        let sb = Sandbox::new();
        sb.append(declared(PromotionPolicy::Approve, SUITE));
        let (a, b) = (h('a'), h('b'));
        let a_card = bootstrap_base(&sb, &a);
        arm(&sb, "conv", false, None);
        let b_card = trained(&sb, "conv", 7, 0, &b);
        let first = verdict(
            &sb,
            "conv",
            (&a, &a_card),
            &b_card,
            Decision::Reported,
            VerdictAction::None,
        );
        lineage_artifact(&sb, "job-conv-s7", &b);
        indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
        // The checkpoint measured again, newer, by an open eval job, from
        // lines marked `mark`.
        let again = content_id("card-conv-s7-again");
        let subject = ScoredSubject::Trial {
            arm: "conv".to_string(),
            trial_id: trial_id(EXP, "conv", 7),
            seed: 7,
            seed_index: 0,
            run_uid: "job-conv-s7".to_string(),
            model_id: b.clone(),
            config_fingerprint: fp("conv"),
        };
        let card = Scorecard::new(
            EXP,
            T,
            subject,
            SUITE,
            metrics(),
            ScoreProvenance::new("job-eval-again", Vec::new()),
        );
        let mut value = serde_json::to_value(&card).unwrap();
        let provenance = value["provenance"].as_object_mut().unwrap();
        match mark {
            Some(m) => provenance.insert("restricted".into(), m.into()),
            None => provenance.remove("restricted"),
        };
        let card: Scorecard = serde_json::from_value(value).unwrap();
        sb.append(ScorecardRecorded::new(6, &again, card));
        indexed_runs(&sb, &[("job-eval-again", T)]);
        let v = ExpVerdict::new(
            EXP,
            T,
            "conv",
            fp("conv"),
            StatsLevel::Checkpoint,
            &a,
            Decision::Promote,
        )
        .with_suite_hash(SUITE.to_string())
        .with_policy_hash(POLICY.to_string())
        .with_champion_scorecards(vec![a_card.clone()])
        .with_challenger_scorecards(vec![again.clone()]);
        let second = content_id("verdict-conv-again");
        sb.append(VerdictRecorded::new(
            7,
            &second,
            v,
            VerdictAction::None,
            "driver",
        ));

        let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        assert!(card.verify(), "{mark:?}");
        let section = card.experiment.clone().unwrap();
        let ids: Vec<String> = section
            .verdicts
            .iter()
            .map(|v| v.verdict_id.as_str().to_string())
            .collect();
        let scorecard = section
            .scorecard_id
            .as_ref()
            .map(|d| d.as_str().to_string());
        if shown {
            assert_eq!(scorecard, Some(hex(&again)), "the newest");
            assert_eq!(ids, [hex(&first.verdict_id), hex(&second)], "{mark:?}");
        } else {
            assert_eq!(scorecard, Some(hex(&b_card)), "{mark:?}");
            assert_eq!(ids, [hex(&first.verdict_id)], "{mark:?}");
            let printed = blut_types::cloud::gatekeeper::to_string(&card).unwrap()
                + card.render().unwrap().as_str();
            assert!(
                !printed.contains(&hex(&again)) && !printed.contains(&hex(&second)),
                "{printed}"
            );
        }
    }
}

/// EXP-1: `@champion` moved to a checkpoint by a promotion resting on a
/// verdict the export withholds (computed from a scorecard drawn from lines
/// marked restricted, or with no mark) is that verdict's outcome: the card
/// of `@champion` points at nothing, and the checkpoint's card lists no
/// `@champion` pointer. Marked open, both show it.
#[test]
fn a_card_shows_no_champion_a_withheld_verdict_promoted() {
    for (mark, shown) in [(Some(false), true), (Some(true), false), (None, false)] {
        let sb = Sandbox::new();
        sb.append(declared(PromotionPolicy::Approve, SUITE));
        let (a, b) = (h('a'), h('b'));
        let a_card = bootstrap_base(&sb, &a);
        arm(&sb, "conv", false, None);
        let _ = trained(&sb, "conv", 7, 0, &b);
        lineage_artifact(&sb, "job-conv-s7", &b);
        indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
        let again = content_id("card-conv-s7-again");
        let subject = ScoredSubject::Trial {
            arm: "conv".to_string(),
            trial_id: trial_id(EXP, "conv", 7),
            seed: 7,
            seed_index: 0,
            run_uid: "job-conv-s7".to_string(),
            model_id: b.clone(),
            config_fingerprint: fp("conv"),
        };
        let card = Scorecard::new(
            EXP,
            T,
            subject,
            SUITE,
            metrics(),
            ScoreProvenance::new("job-eval-again", Vec::new()),
        );
        let mut value = serde_json::to_value(&card).unwrap();
        let provenance = value["provenance"].as_object_mut().unwrap();
        match mark {
            Some(m) => provenance.insert("restricted".into(), m.into()),
            None => provenance.remove("restricted"),
        };
        let card: Scorecard = serde_json::from_value(value).unwrap();
        sb.append(ScorecardRecorded::new(6, &again, card));
        indexed_runs(&sb, &[("job-eval-again", T)]);
        let v = ExpVerdict::new(
            EXP,
            T,
            "conv",
            fp("conv"),
            StatsLevel::Checkpoint,
            &a,
            Decision::Promote,
        )
        .with_suite_hash(SUITE.to_string())
        .with_policy_hash(POLICY.to_string())
        .with_champion_scorecards(vec![a_card.clone()])
        .with_challenger_scorecards(vec![again.clone()]);
        sb.append(VerdictRecorded::new(
            7,
            content_id("verdict-conv-again"),
            v,
            VerdictAction::None,
            "driver",
        ));
        run(champion::promote_manual(
            &sb.src(),
            None,
            EXP,
            "conv",
            "win",
            "tester",
            false,
        ))
        .unwrap();

        let champion = champion::card(&sb.src(), None, EXP, "champion");
        let arm_card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        let lists_champion = arm_card
            .pointers
            .iter()
            .any(|p| p.as_str() == "model://digits@champion");
        if shown {
            assert!(champion.is_ok(), "{mark:?}");
            assert!(lists_champion, "{mark:?}: {:?}", arm_card.pointers);
        } else {
            let err = format!("{:#}", champion.unwrap_err());
            assert!(err.contains("points at nothing"), "{mark:?}: {err}");
            assert!(!lists_champion, "{mark:?}: {:?}", arm_card.pointers);
        }
    }
}

/// `@champion` is shown only at the checkpoint the newest move the export
/// shows moved to (an allowlist): with the promote line missing from the
/// ledger, or cut short so it does not parse, no move accounts for the
/// registry's pointer, so the card of `@champion` points at nothing and
/// the checkpoint's card lists no `@champion` pointer.
#[test]
fn a_card_shows_no_champion_no_move_shown_accounts_for() {
    for cut in [false, true] {
        let sb = Sandbox::new();
        sb.append(declared(PromotionPolicy::Approve, SUITE));
        let (a, b) = (h('a'), h('b'));
        let a_card = bootstrap_base(&sb, &a);
        arm(&sb, "conv", false, None);
        let b_card = trained(&sb, "conv", 7, 0, &b);
        verdict(
            &sb,
            "conv",
            (&a, &a_card),
            &b_card,
            Decision::Promote,
            VerdictAction::AwaitingApproval,
        );
        lineage_artifact(&sb, "job-conv-s7", &b);
        indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
        run(champion::promote_manual(
            &sb.src(),
            None,
            EXP,
            "conv",
            "win",
            "tester",
            false,
        ))
        .unwrap();
        let lists_champion = |card: &blut::export::cloud::Card| {
            card.pointers
                .iter()
                .any(|p| p.as_str() == "model://digits@champion")
        };
        assert!(champion::card(&sb.src(), None, EXP, "champion").is_ok());
        let before = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        assert!(lists_champion(&before), "{:?}", before.pointers);

        let path = sb.src().exp_ledger;
        let ledger = std::fs::read_to_string(&path).unwrap();
        let promote = |l: &str| l.contains("\"cause\":\"promote\"");
        assert_eq!(ledger.lines().filter(|l| promote(l)).count(), 1);
        let edited: String = ledger
            .lines()
            .filter_map(|l| match (promote(l), cut) {
                (false, _) => Some(format!("{l}\n")),
                (true, true) => Some(format!("{}\n", &l[..l.len() / 2])),
                (true, false) => None,
            })
            .collect();
        std::fs::write(&path, edited).unwrap();

        let err = format!(
            "{:#}",
            champion::card(&sb.src(), None, EXP, "champion").unwrap_err()
        );
        assert!(err.contains("points at nothing"), "cut {cut}: {err}");
        let after = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        assert!(!lists_champion(&after), "cut {cut}: {:?}", after.pointers);
    }
}

/// A card shows a verdict only when an export of the experiment shows it
/// (AL-V2): not one computed from the scorecard of a checkpoint the export
/// boundary withholds (seed 8's, which a clinical job also produced), and
/// not one citing a scorecard id the ledger holds no record of. A verdict
/// drawn from what is shown stays.
#[test]
fn a_card_shows_only_the_verdicts_an_export_of_the_experiment_shows() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b, c) = (h('a'), h('b'), h('c'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    let c_card = trained(&sb, "conv", 8, 1, &c);
    lineage_artifact(&sb, "job-conv-s7", &b);
    lineage_artifact(&sb, "job-conv-s8", &c);
    indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
    // A clinical job produced seed 8's checkpoint too.
    let db = LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
    db.record_run(&RunRow {
        job_id: "job-ward".to_string(),
        recipe: "train".into(),
        tenant: "clinical/icu".to_string(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&ArtifactRow {
        job_id: "job-ward".to_string(),
        stage_idx: 0,
        stage_name: "train".into(),
        content_hash: c.clone(),
        kind: "test.checkpoint".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(11),
    })
    .unwrap();
    // Its record is mirrored in its tenant, which the export withholds.
    db.mirror_open_custody("job-ward").unwrap();
    drop(db);
    let shown = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Reported,
        VerdictAction::None,
    );
    let mut ids = Vec::new();
    for (label, challenger) in [
        ("verdict-conv-both", vec![b_card.clone(), c_card.clone()]),
        (
            "verdict-conv-unrecorded",
            vec![b_card.clone(), content_id("card-never-recorded")],
        ),
    ] {
        let v = ExpVerdict::new(
            EXP,
            T,
            "conv",
            fp("conv"),
            StatsLevel::Checkpoint,
            &a,
            Decision::Promote,
        )
        .with_suite_hash(SUITE.to_string())
        .with_policy_hash(POLICY.to_string())
        .with_champion_scorecards(vec![a_card.clone()])
        .with_challenger_scorecards(challenger);
        let id = content_id(label);
        sb.append(VerdictRecorded::new(
            7,
            &id,
            v,
            VerdictAction::None,
            "driver",
        ));
        ids.push(id);
    }

    let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
    assert!(card.verify());
    let section = card.experiment.clone().unwrap();
    let verdicts: Vec<String> = section
        .verdicts
        .iter()
        .map(|v| v.verdict_id.as_str().to_string())
        .collect();
    assert_eq!(verdicts, [hex(&shown.verdict_id)]);
    let printed =
        blut_types::cloud::gatekeeper::to_string(&card).unwrap() + card.render().unwrap().as_str();
    for id in &ids {
        assert!(!printed.contains(&hex(id)), "{id} in {printed}");
    }
    assert!(!printed.contains("promote"), "{printed}");
}

/// AL-V2: the card keeps the records an export of the experiment shows,
/// not every record of an id it shows. A second verdict record under the
/// id of a shown one, computed from the scorecard of a checkpoint the
/// export boundary withholds (seed 8's), is not on the card: neither its
/// decision nor a second copy of the id.
#[test]
fn a_card_keeps_no_withheld_record_under_the_id_of_a_shown_one() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b, c) = (h('a'), h('b'), h('c'));
    let a_card = bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    let b_card = trained(&sb, "conv", 7, 0, &b);
    let c_card = trained(&sb, "conv", 8, 1, &c);
    lineage_artifact(&sb, "job-conv-s7", &b);
    lineage_artifact(&sb, "job-conv-s8", &c);
    indexed_runs(&sb, &[("job-base-s0", T), ("job-eval", T)]);
    // A clinical job produced seed 8's checkpoint too.
    let db = LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
    db.record_run(&RunRow {
        job_id: "job-ward".to_string(),
        recipe: "train".into(),
        tenant: "clinical/icu".to_string(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&ArtifactRow {
        job_id: "job-ward".to_string(),
        stage_idx: 0,
        stage_name: "train".into(),
        content_hash: c.clone(),
        kind: "test.checkpoint".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(11),
    })
    .unwrap();
    db.mirror_open_custody("job-ward").unwrap();
    drop(db);
    let shown = verdict(
        &sb,
        "conv",
        (&a, &a_card),
        &b_card,
        Decision::Reported,
        VerdictAction::None,
    );
    let v = ExpVerdict::new(
        EXP,
        T,
        "conv",
        fp("conv"),
        StatsLevel::Checkpoint,
        &a,
        Decision::Promote,
    )
    .with_suite_hash(SUITE.to_string())
    .with_policy_hash(POLICY.to_string())
    .with_champion_scorecards(vec![a_card.clone()])
    .with_challenger_scorecards(vec![b_card.clone(), c_card.clone()]);
    sb.append(VerdictRecorded::new(
        7,
        &shown.verdict_id,
        v,
        VerdictAction::None,
        "driver",
    ));

    let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
    assert!(card.verify());
    let section = card.experiment.clone().unwrap();
    let verdicts: Vec<(String, String)> = section
        .verdicts
        .iter()
        .map(|v| {
            (
                v.verdict_id.as_str().to_string(),
                v.decision.as_str().to_string(),
            )
        })
        .collect();
    assert_eq!(
        verdicts,
        [(hex(&shown.verdict_id), "reported".to_string())],
        "{verdicts:?}"
    );
    let printed =
        blut_types::cloud::gatekeeper::to_string(&card).unwrap() + card.render().unwrap().as_str();
    assert!(!printed.contains("promote"), "{printed}");
}

/// When the index has no card for a checkpoint, its card falls back to the
/// checkpoint's origin job from the model registry. Nothing checked that
/// job's run was in the experiment's tenant, so a clinical run's recipe,
/// config, gate outcome and metrics went into an exported card. The origin
/// job now counts only when the export boundary allows it and the index
/// holds its run in the experiment's tenant; otherwise the card leaves out
/// the job and its run. With no index at all nothing shows the job's tenant,
/// so the card leaves it out too. A checkpoint the boundary withholds has no
/// exported card at all: its alias reads as pointing at nothing.
#[test]
fn a_card_takes_its_origin_job_only_from_the_experiments_tenant() {
    // (the origin job's run tenant, whether it holds the checkpoint's
    // artifact row, whether a lineage index exists, whether the card shows
    // that run)
    for (tenant, artifact, index, shown) in [
        // (A restricted run that produced the checkpoint withholds the card:
        // below.)
        (Some("clinical/prod"), false, true, false),
        (Some("research/other"), false, true, false),
        (Some("a/b/c"), false, true, false),
        // An index without the job's run.
        (None, false, true, false),
        // No index at all.
        (None, false, false, false),
        (Some(T), false, true, true),
    ] {
        let case = format!("{tenant:?} artifact={artifact} index={index}");
        let sb = Sandbox::new();
        sb.append(declared(PromotionPolicy::Approve, SUITE));
        let (a, b) = (h('a'), h('b'));
        bootstrap_base(&sb, &a);
        arm(&sb, "conv", false, None);
        trained(&sb, "conv", 7, 0, &b); // origin job `job-conv-s7`
        let lineage_db = sb.root().join("data").join("lineage.db");
        let db = index.then(|| LineageDb::open_at(&lineage_db).unwrap());
        if let (Some(db), Some(tenant)) = (&db, tenant) {
            db.record_run(&RunRow {
                job_id: "job-conv-s7".into(),
                recipe: "secret-recipe".into(),
                config_fingerprint: Some("sha256:secret-config".into()),
                outcome: Some("secret-outcome".into()),
                tenant: tenant.into(),
                ..Default::default()
            })
            .unwrap();
            db.record_metrics(&[MetricRow {
                job_id: "job-conv-s7".into(),
                node_idx: 0,
                step: -1,
                metric: "secret_metric".into(),
                value: 0.5,
                wall_unix: None,
                restricted: false,
            }])
            .unwrap();
            db.mirror_open_custody("job-conv-s7").unwrap();
        }
        if let (Some(db), true) = (&db, artifact) {
            db.record_artifact(&ArtifactRow {
                job_id: "job-conv-s7".into(),
                stage_idx: 0,
                stage_name: "train".into(),
                content_hash: b.clone(),
                kind: "test.checkpoint".into(),
                schema_ver: 1,
                sidecar_path: None,
                produced_unix: Some(10),
            })
            .unwrap();
        }
        drop(db);
        assert_eq!(lineage_db.exists(), index, "{case}");

        let card = champion::card(&sb.src(), None, EXP, "arm.conv").unwrap();
        assert!(card.verify(), "{case}");
        let printed = blut_types::cloud::gatekeeper::to_string(&card).unwrap()
            + card.render().unwrap().as_str();
        if shown {
            assert_eq!(
                card.job_id.as_ref().map(|j| j.as_str()),
                Some("job-conv-s7"),
                "{case}"
            );
            assert_eq!(
                card.recipe.as_ref().map(|r| r.as_str()),
                Some("secret-recipe"),
                "{case}"
            );
            assert!(printed.contains("secret_metric"), "{case}: {printed}");
        } else {
            assert!(!printed.contains("secret"), "{case}: {printed}");
            assert_eq!(card.job_id, None, "{case}");
        }
        // The experiment section does not come from the run.
        assert_eq!(
            card.experiment
                .map(|e| (e.arm.as_str().to_string(), e.seed.get())),
            Some(("conv".to_string(), 7)),
            "{case}"
        );
    }

    // A restricted run produced the checkpoint: no card, and the refusal
    // reads as for an alias that points at nothing.
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let (a, b) = (h('a'), h('b'));
    bootstrap_base(&sb, &a);
    arm(&sb, "conv", false, None);
    trained(&sb, "conv", 7, 0, &b);
    let db = LineageDb::open_at(sb.root().join("data").join("lineage.db")).unwrap();
    db.record_run(&RunRow {
        job_id: "job-conv-s7".into(),
        recipe: "secret-recipe".into(),
        tenant: "clinical/prod".into(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&ArtifactRow {
        job_id: "job-conv-s7".into(),
        stage_idx: 0,
        stage_name: "train".into(),
        content_hash: b.clone(),
        kind: "test.checkpoint".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(10),
    })
    .unwrap();
    drop(db);
    let error = champion::card(&sb.src(), None, EXP, "arm.conv")
        .unwrap_err()
        .to_string();
    assert!(error.contains("points at nothing"), "{error}");
    assert!(
        !error.contains("secret") && !error.contains("clinical"),
        "{error}"
    );
}

#[test]
fn exp_use_names_the_uris_status_and_location() {
    let sb = Sandbox::new();
    sb.append(declared(PromotionPolicy::Approve, SUITE));
    let a = h('a');
    mr::claim_name(&sb.registry(), T, MODEL, EXP, 1).unwrap();
    let location = sb
        .root()
        .join("jobs")
        .join("job-x")
        .join("stages")
        .join("0-train");
    std::fs::create_dir_all(&location).unwrap();
    let origin = ModelOrigin::new(&a, T, MODEL, "job-x")
        .with_trial(EXP, "x", 3, 0)
        .with_location(Some(location.display().to_string()))
        .with_host(Some(blut::host_identity::hostname()));
    mr::register_arm_model(&mut sb.registry(), &origin, 2).unwrap();

    let (code, out, err) = cli(&["exp", "use", EXP, "x", "--json"]);
    assert_eq!(code, 0, "{err}");
    let used: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(used["model_uri"], json!("model://digits@arm.x"));
    assert_eq!(used["path_uri"], json!("model-path://digits@arm.x"));
    assert_eq!(used["hash"], json!(a));
    assert_eq!(used["status"], json!("unverified"));
    assert_eq!(used["path"], json!(location.display().to_string()));

    let (code, out, err) = cli(&["exp", "use", EXP, "x", "--seed", "3", "--path"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(out.trim(), location.display().to_string());

    // No arm is the champion, and there is none.
    let (code, _, err) = cli(&["exp", "use", EXP]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("model://digits@champion points at nothing"),
        "{err}"
    );
}
