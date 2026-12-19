// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The trial driver and the promotion policy (docs/EXPERIMENTS.md §9
//! "EX-driver", bookkeeping): a verdict a killed driver recorded and never
//! applied, and a verdict the champion moved under (`StaleVerdict`).
//!
//! The policy is reached through its seam, `exp::driver::Promoter`: each test
//! drives a trial with `exp::driver::run_trial_with` and a promoter that
//! fails (a driver killed between the two steps), holds a verdict, or moves
//! the champion before it applies the real policy.
//!
//! The project is tests/fixtures/exp_preflight/digits with a suite whose
//! accuracy grows with the model's `width`: `train.py` is 128 wide, `--set
//! width=192` is wider, `train_v2.py` is 256 wide, so a wider arm earns a
//! promote verdict against a narrower champion. The policy is `auto`. Jobs
//! run on the CPU, without containment and without broker.toml.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use std::cell::Cell;
use std::path::PathBuf;

use anyhow::{Result, anyhow};
use blut::exp::arms::{self, ArmContext, ResolveOptions};
use blut::exp::champion::{self, PolicyOutcome, Sources};
use blut::exp::driver::{HostPromoter, Promoter, run_trial_with};
use blut::exp::ledger::ExpLedger;
use blut::framework::Registry;
use blut::model_registry::{self as mr, ChampionEvidence, ChampionExpectation};
use blut_types::experiment::{
    ArmCreated, ChampionChanged, ChampionPins, Decider, Decision, ExpRecord, ExperimentDeclared,
    Needs, ScorecardRecorded, TrialOutcome, TrialPurpose, TrialQueued, TrialRole, TrialStarted,
    VerdictAction, VerdictRecorded,
};
use sandbox::{Sandbox, blut};

const EXP: &str = "digits";

/// The driver's rounds of rescoring a new champion after a stale verdict
/// (`STALE_ROUNDS` in src/exp/driver.rs).
const STALE_ROUNDS: u32 = 3;

/// The registry `run_from` builds: the built-in `commands` cookbook runs
/// script nodes.
fn registry() -> Registry {
    let mut reg = Registry::new();
    blut::commands::register(&mut reg);
    reg
}

// ── the project ─────────────────────────────────────────────────────

/// A file whose presence makes the suite fail, so a checkpoint can be left
/// without a scorecard.
fn no_score_flag(sb: &Sandbox) -> PathBuf {
    sb.path().join("no-score")
}

/// The suite: accuracy on item `i` is 1 when the item's difficulty is below
/// the model's quality, `width / 300`.
fn write_width_suite(sb: &Sandbox) {
    let flag = no_score_flag(sb);
    let text = format!(
        r#""""Score the toy model by its width. Alone: python score_width.py out"""
import random
import sys
from pathlib import Path

NO_SCORE = Path({flag:?})


def score(model, device):
    """Yield (item id, {{metric: value}}) for every test row."""
    if NO_SCORE.exists():
        raise RuntimeError("scoring is switched off for this test")
    quality = min(model["width"] / 300.0, 1.0)
    rows = Path("data/test.txt").read_text().split()
    for i, _row in enumerate(rows):
        difficulty = random.Random(i).random()
        yield f"test-{{i:05d}}", {{"accuracy": float(difficulty < quality)}}


if __name__ == "__main__":
    from train import load_model

    rows = [m["accuracy"] for _, m in score(load_model(sys.argv[1]), "cpu")]
    print(f"accuracy {{sum(rows) / len(rows):.4f}}")
"#,
        flag = flag.display().to_string()
    );
    std::fs::write(sb.project().join("score_width.py"), text).unwrap();
}

fn exp_dir(sb: &Sandbox) -> PathBuf {
    sb.project().join("experiments").join(EXP)
}

/// `exp init` with the width suite, the policy switched to `auto` and
/// declared again, then the first champion (train.py, 128 wide) trained
/// and scored in the foreground.
async fn with_auto_champion(sb: &Sandbox) {
    write_width_suite(sb);
    sb.init(EXP, "train.py", "score_width.py:score").await;
    let path = exp_dir(sb).join("experiment.toml");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("promotion = \"approve\""), "{text}");
    std::fs::write(
        &path,
        text.replace("promotion = \"approve\"", "promotion = \"auto\""),
    )
    .unwrap();
    let before = declared(sb);
    let spec = blut::exp::spec::load_experiment(&exp_dir(sb)).unwrap();
    let again = blut::exp::spec::declared(&spec, &exp_dir(sb), &registry(), false).unwrap();
    assert_eq!(again.suite_hash, before.suite_hash, "the suite is the same");
    append(sb, again);
    assert_eq!(
        declared(sb).promotion,
        blut_types::experiment::PromotionPolicy::Auto
    );

    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        "--train",
        "--seeds",
        "1",
        "--foreground",
        "--reason",
        "the first champion",
    ])
    .await;
    assert_eq!(code, 0, "champion set --train: {error}");
    assert!(champion_now(sb).is_some(), "the first champion is set");
}

/// `exp arm new <name> --script <script> MORE…`, then the arm registered as
/// `exp submit` would at its first enqueue. Returns its `arm_created` line.
async fn new_arm(sb: &Sandbox, name: &str, script: &str, more: &[&str]) -> ArmCreated {
    let mut args = vec![
        "exp",
        "arm",
        "new",
        EXP,
        name,
        "--hypothesis",
        "a wider layer helps",
        "--from",
        "defaults",
        "--script",
        script,
        "--seeds",
        "1",
    ];
    args.extend_from_slice(more);
    let (code, error) = blut(&args).await;
    assert_eq!(code, 0, "exp arm new {name}: {error}");
    let dir = exp_dir(sb);
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let (arm, resolved) =
        arms::resolve_named(&Registry::new(), &ctx, name, &ResolveOptions::new()).unwrap();
    let text = std::fs::read(blut::exp::spec::arm_path(&ctx.dir, name).unwrap()).unwrap();
    let created = arms::created_record(&ctx, &arm, &resolved, &arms::sha256_hex(&text), 10)
        .unwrap()
        .expect("a first revision");
    append(sb, created.clone());
    created
}

fn append(sb: &Sandbox, record: impl Into<ExpRecord>) {
    ExpLedger::at(sb.ledger()).append(&record.into()).unwrap();
}

/// Queue seed `seed` (index `seed`) of `arm` as a challenger; its trial id.
fn queue(sb: &Sandbox, arm: &ArmCreated, seed: u64) -> String {
    let queued = TrialQueued::new(
        &arm.tenant,
        EXP,
        arm.at_unix + 1,
        &arm.arm,
        seed,
        u32::try_from(seed).unwrap(),
        TrialPurpose::Challenger,
    )
    .with_config_fingerprint(arm.config_fingerprint.clone());
    let id = queued.trial_id.clone();
    append(sb, queued);
    id
}

/// Drive `trial` in this process with `promoter`.
async fn drive(trial: &str, promoter: &dyn Promoter) -> Result<TrialOutcome> {
    // Boxed: the driver's future is too large for a test thread's stack.
    Box::pin(run_trial_with(&registry(), EXP, trial, promoter)).await
}

// ── reading what happened ───────────────────────────────────────────

fn declared(sb: &Sandbox) -> ExperimentDeclared {
    sb.records()
        .into_iter()
        .rev()
        .find_map(|r| match r {
            ExpRecord::ExperimentDeclared(d) if d.experiment == EXP => Some(d),
            _ => None,
        })
        .expect("the experiment is declared")
}

/// The champion's checkpoint in the registry now.
fn champion_now(sb: &Sandbox) -> Option<String> {
    let d = declared(sb);
    let conn = mr::open_at(&Sources::from_env().unwrap().registry_db).unwrap();
    mr::current_champion(&conn, &d.tenant, &d.model)
        .unwrap()
        .map(|s| s.model_hash)
}

/// The checkpoint seed `seed` of `arm` trained (`arm.<arm>.s<seed>`).
fn model_of(sb: &Sandbox, arm: &str, seed: u64) -> String {
    let d = declared(sb);
    let conn = mr::open_at(&Sources::from_env().unwrap().registry_db).unwrap();
    mr::resolve_pointer(&conn, &d.tenant, &d.model, &format!("arm.{arm}.s{seed}"))
        .unwrap()
        .unwrap_or_else(|| panic!("arm {arm} seed {seed} registered no checkpoint"))
}

/// The verdicts on `arm`, oldest first.
fn verdicts_on(sb: &Sandbox, arm: &str) -> Vec<VerdictRecorded> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::VerdictRecorded(v) if v.verdict.arm == arm => Some(v),
            _ => None,
        })
        .collect()
}

fn changes(sb: &Sandbox) -> Vec<ChampionChanged> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ChampionChanged(c) => Some(c),
            _ => None,
        })
        .collect()
}

/// The jobs `trial` started in `role`, in order.
fn started_of(sb: &Sandbox, trial: &str, role: TrialRole) -> Vec<TrialStarted> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialStarted(s) if s.trial_id == trial && s.role == role => Some(s),
            _ => None,
        })
        .collect()
}

/// The checkpoint eval job `job` scored, from its `trial.json`.
fn subject_of(sb: &Sandbox, job: &str) -> String {
    let marker = blut::exp::marker::read_trial_marker(&sb.path().join("jobs").join(job))
        .unwrap()
        .expect("the eval job's trial.json");
    marker
        .subject
        .expect("the eval job names its subject")
        .model_id()
        .to_string()
}

/// The scorecard of `model` on record, if any.
fn card_of(sb: &Sandbox, model: &str) -> Option<ScorecardRecorded> {
    sb.records().into_iter().find_map(|r| match r {
        ExpRecord::ScorecardRecorded(s) if s.scorecard.subject.model_id() == model => Some(s),
        _ => None,
    })
}

/// Move `@champion` to `model` (seed `seed` of `arm`, pinned to `pins`) the
/// way a person's override does, and record the move in the ledger. The
/// move names a verdict id of its own, `forced-<n>`.
fn force_champion(sb: &Sandbox, model: &str, arm: &str, seed: u64, pins: ChampionPins, n: u32) {
    let src = Sources::from_env().unwrap();
    let d = declared(sb);
    let mut conn = mr::open_at(&src.registry_db).unwrap();
    let current = mr::current_champion(&conn, &d.tenant, &d.model).unwrap();
    let decider = Decider::Override {
        actor: "tester".into(),
        reason: "the test moves the champion".into(),
    };
    let ev = ChampionEvidence::new(EXP, pins, decider).with_verdict(
        arm,
        seed,
        format!("forced-{n}"),
        Decision::Indeterminate {
            needs: Needs::new(),
        },
    );
    mr::promote_champion(
        &mut conn,
        model,
        &d.tenant,
        &d.model,
        &ev,
        d.promotion,
        &ChampionExpectation::of(current.as_ref()),
        &[],
        None,
        now_unix(),
    )
    .unwrap();
    drop(conn);
    blut::exp::reconcile::reconcile(&src, None, Some(EXP)).unwrap();
    assert_eq!(champion_now(sb).as_deref(), Some(model));
}

/// The pins of seed `seed` of `arm` on the experiment's suite: with its
/// scorecard when it has one, else none.
fn pins_of(sb: &Sandbox, arm: &ArmCreated, seed: u64, model: &str) -> ChampionPins {
    let d = declared(sb);
    let pins = ChampionPins::new(&d.suite_hash, &arm.config_fingerprint)
        .with_arm(Some(arm.arm.clone()))
        .with_seed(Some(seed));
    match card_of(sb, model) {
        Some(card) => pins
            .with_scorecard_ids(vec![card.scorecard_id.clone()])
            .with_comparability(card.scorecard.comparability.clone()),
        None => pins,
    }
}

// ── the promoters ───────────────────────────────────────────────────

/// A driver killed after it recorded the verdict and before the policy ran.
struct Killed;

#[async_trait::async_trait(?Send)]
impl Promoter for Killed {
    async fn apply(&self, _: &Sources, _: &VerdictRecorded) -> Result<PolicyOutcome> {
        Err(anyhow!("killed between the verdict and the policy"))
    }
}

/// Leaves every verdict pending.
struct Hold;

#[async_trait::async_trait(?Send)]
impl Promoter for Hold {
    async fn apply(&self, _: &Sources, _: &VerdictRecorded) -> Result<PolicyOutcome> {
        Ok(PolicyOutcome::NoAction)
    }
}

/// The real policy, counting the verdicts it was given.
#[derive(Default)]
struct Counting {
    calls: Cell<u32>,
}

#[async_trait::async_trait(?Send)]
impl Promoter for Counting {
    async fn apply(&self, src: &Sources, recorded: &VerdictRecorded) -> Result<PolicyOutcome> {
        self.calls.set(self.calls.get() + 1);
        HostPromoter.apply(src, recorded).await
    }
}

/// Before the real policy runs on call `n` (from 1), `before(n)` may move
/// the champion.
struct MoveFirst<F: Fn(u32)> {
    calls: Cell<u32>,
    before: F,
}

impl<F: Fn(u32)> MoveFirst<F> {
    fn new(before: F) -> Self {
        Self {
            calls: Cell::new(0),
            before,
        }
    }
}

#[async_trait::async_trait(?Send)]
impl<F: Fn(u32)> Promoter for MoveFirst<F> {
    async fn apply(&self, src: &Sources, recorded: &VerdictRecorded) -> Result<PolicyOutcome> {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        (self.before)(n);
        HostPromoter.apply(src, recorded).await
    }
}

/// On its first call, applies the real policy to `first` (another arm's
/// pending verdict), then to the verdict it was given.
struct PromoteFirst {
    calls: Cell<u32>,
    first: VerdictRecorded,
}

#[async_trait::async_trait(?Send)]
impl Promoter for PromoteFirst {
    async fn apply(&self, src: &Sources, recorded: &VerdictRecorded) -> Result<PolicyOutcome> {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        if n == 1 {
            let moved = champion::apply_policy(src, &self.first).await?;
            assert!(matches!(moved, PolicyOutcome::Promoted(_)), "{moved:?}");
        }
        HostPromoter.apply(src, recorded).await
    }
}

// ── the tests ───────────────────────────────────────────────────────

/// A driver killed between recording a promote verdict and applying the
/// `auto` policy leaves the verdict pending. The next driver of the trial
/// runs no job, finds the verdict on record and applies the policy: the
/// champion moves to the arm's checkpoint, once. A third driver changes
/// nothing.
#[tokio::test]
async fn a_rerun_applies_the_policy_a_killed_driver_left_once() {
    let sb = Sandbox::new();
    with_auto_champion(&sb).await;
    let first = champion_now(&sb).unwrap();
    let wide = new_arm(&sb, "wide", "train_v2.py", &[]).await;
    let trial = queue(&sb, &wide, 0);

    let error = drive(&trial, &Killed)
        .await
        .expect_err("the killed driver fails");
    assert!(format!("{error:#}").contains("killed"), "{error:#}");
    let verdicts = verdicts_on(&sb, "wide");
    assert_eq!(verdicts.len(), 1, "{verdicts:#?}");
    assert_eq!(verdicts[0].verdict.decision, Decision::Promote);
    assert_eq!(verdicts[0].action, VerdictAction::Auto);
    assert_eq!(verdicts[0].verdict.champion_model_id, first);
    assert_eq!(champion_now(&sb).as_deref(), Some(first.as_str()));
    let moves = changes(&sb).len();

    let before = sb.records().len();
    let policy = Counting::default();
    let outcome = drive(&trial, &policy).await.unwrap();
    assert_eq!(outcome, TrialOutcome::Completed);
    assert_eq!(policy.calls.get(), 1, "the pending verdict got the policy");
    let wide_model = model_of(&sb, "wide", 0);
    assert_eq!(champion_now(&sb).as_deref(), Some(wide_model.as_str()));
    let new: Vec<ExpRecord> = sb.records().into_iter().skip(before).collect();
    assert!(
        !new.iter().any(|r| matches!(r, ExpRecord::TrialStarted(_))),
        "the rerun ran a job: {new:#?}"
    );
    assert!(
        !new.iter()
            .any(|r| matches!(r, ExpRecord::VerdictRecorded(_))),
        "the rerun recorded another verdict"
    );
    let moved = changes(&sb);
    assert_eq!(moved.len(), moves + 1, "one move: {moved:#?}");
    assert_eq!(moved.last().unwrap().to.model_id, wide_model);

    // Once: a third driver applies the same verdict, and nothing moves.
    let again = Counting::default();
    assert_eq!(
        drive(&trial, &again).await.unwrap(),
        TrialOutcome::Completed
    );
    assert_eq!(changes(&sb).len(), moves + 1, "the champion moved twice");
    assert_eq!(champion_now(&sb).as_deref(), Some(wide_model.as_str()));
    let d = declared(&sb);
    let conn = mr::open_at(&Sources::from_env().unwrap().registry_db).unwrap();
    let rows = mr::history_records(&conn, &d.tenant, &d.model, "champion").unwrap();
    let by_verdict = rows
        .iter()
        .filter(|row| {
            row.evidence
                .as_ref()
                .and_then(|e| e.get("verdict_id"))
                .and_then(|id| id.as_str())
                == Some(verdicts[0].verdict_id.as_str())
        })
        .count();
    assert_eq!(by_verdict, 1, "one trail row for the verdict: {rows:#?}");
}

/// The champion moves (to `mid`, by its own pending promote verdict) between
/// `wide`'s verdict and its policy. The policy finds the verdict stale; the
/// new champion has a scorecard under the challenger's suite and digest, so
/// no job runs: `wide` is judged again on that scorecard, still wins, and is
/// promoted.
#[tokio::test]
async fn a_stale_verdict_is_judged_again_on_the_new_champions_scorecard() {
    let sb = Sandbox::new();
    with_auto_champion(&sb).await;
    let first = champion_now(&sb).unwrap();
    let mid = new_arm(&sb, "mid", "train.py", &["--set", "width=192"]).await;
    let mid_trial = queue(&sb, &mid, 0);
    assert_eq!(
        drive(&mid_trial, &Hold).await.unwrap(),
        TrialOutcome::Completed
    );
    let mid_verdict = verdicts_on(&sb, "mid").pop().expect("a verdict on mid");
    assert_eq!(mid_verdict.verdict.decision, Decision::Promote);
    assert_eq!(champion_now(&sb).as_deref(), Some(first.as_str()));
    let mid_model = model_of(&sb, "mid", 0);
    let mid_card = card_of(&sb, &mid_model).expect("mid was scored");

    let wide = new_arm(&sb, "wide", "train_v2.py", &[]).await;
    let trial = queue(&sb, &wide, 0);
    // The first call promotes mid on its own verdict, through the real
    // policy, before wide's verdict is applied.
    let policy = PromoteFirst {
        calls: Cell::new(0),
        first: mid_verdict.clone(),
    };
    let outcome = drive(&trial, &policy).await.unwrap();
    assert_eq!(outcome, TrialOutcome::Completed);
    assert_eq!(policy.calls.get(), 2, "stale once, then promoted");

    let verdicts = verdicts_on(&sb, "wide");
    assert_eq!(verdicts.len(), 2, "{verdicts:#?}");
    assert_eq!(verdicts[0].verdict.champion_model_id, first);
    let again = &verdicts[1].verdict;
    assert_eq!(
        again.champion_model_id, mid_model,
        "judged on the new champion"
    );
    assert_eq!(
        again.champion_scorecards,
        vec![mid_card.scorecard_id.clone()],
        "on the new champion's own scorecard"
    );
    assert_eq!(again.decision, Decision::Promote);
    assert!(
        !started_of(&sb, &trial, TrialRole::ChampionEval)
            .iter()
            .any(|s| subject_of(&sb, &s.job_id) == mid_model),
        "the new champion was scored again"
    );
    let wide_model = model_of(&sb, "wide", 0);
    assert_eq!(champion_now(&sb).as_deref(), Some(wide_model.as_str()));
}

/// The champion moves to a checkpoint that has no scorecard between `wide`'s
/// verdict and its policy. The stale verdict makes the driver run one
/// champion eval job for the new champion, under wide's trial, judge again
/// on its scorecard and promote.
#[tokio::test]
async fn a_stale_verdict_scores_a_new_champion_without_a_scorecard_once() {
    let sb = Sandbox::new();
    with_auto_champion(&sb).await;
    let mid = new_arm(&sb, "mid", "train.py", &["--set", "width=192"]).await;
    let mid_trial = queue(&sb, &mid, 0);
    // mid trains, and its scoring fails: its checkpoint has no scorecard.
    std::fs::write(no_score_flag(&sb), "").unwrap();
    let _ = drive(&mid_trial, &Hold).await.unwrap();
    std::fs::remove_file(no_score_flag(&sb)).unwrap();
    let mid_model = model_of(&sb, "mid", 0);
    assert!(card_of(&sb, &mid_model).is_none(), "mid was scored");
    let mid_pins = pins_of(&sb, &mid, 0, &mid_model);

    let wide = new_arm(&sb, "wide", "train_v2.py", &[]).await;
    let trial = queue(&sb, &wide, 0);
    let policy = MoveFirst::new(|n| {
        if n == 1 {
            force_champion(&sb, &mid_model, "mid", 0, mid_pins.clone(), n);
        }
    });
    let outcome = drive(&trial, &policy).await.unwrap();
    assert_eq!(outcome, TrialOutcome::Completed);
    assert_eq!(policy.calls.get(), 2, "stale once, then promoted");

    let evals = started_of(&sb, &trial, TrialRole::ChampionEval);
    let of_mid: Vec<&TrialStarted> = evals
        .iter()
        .filter(|s| subject_of(&sb, &s.job_id) == mid_model)
        .collect();
    assert_eq!(of_mid.len(), 1, "one champion eval of the new champion");
    let card = card_of(&sb, &mid_model).expect("the champion eval scored it");
    let verdicts = verdicts_on(&sb, "wide");
    let again = &verdicts.last().unwrap().verdict;
    assert_eq!(again.champion_model_id, mid_model);
    assert_eq!(again.champion_scorecards, vec![card.scorecard_id.clone()]);
    assert_eq!(again.decision, Decision::Promote);
    let wide_model = model_of(&sb, "wide", 0);
    assert_eq!(champion_now(&sb).as_deref(), Some(wide_model.as_str()));
}

/// A champion that moves again every time the policy runs: the driver
/// judges again after each stale verdict, at most `STALE_ROUNDS` times, then
/// records `indeterminate` "champion moved" and stops. It never promotes on a
/// stale verdict.
#[tokio::test]
async fn a_champion_that_keeps_moving_bounds_the_retry() {
    let sb = Sandbox::new();
    with_auto_champion(&sb).await;
    let mid = new_arm(&sb, "mid", "train.py", &["--set", "width=192"]).await;
    let seeds: Vec<u64> = (0..=u64::from(STALE_ROUNDS)).collect();
    for &seed in &seeds {
        let trial = queue(&sb, &mid, seed);
        assert_eq!(
            drive(&trial, &Hold).await.unwrap(),
            TrialOutcome::Completed,
            "mid seed {seed}"
        );
    }
    let movers: Vec<(String, ChampionPins)> = seeds
        .iter()
        .map(|&seed| {
            let model = model_of(&sb, "mid", seed);
            assert!(card_of(&sb, &model).is_some(), "mid seed {seed} was scored");
            let pins = pins_of(&sb, &mid, seed, &model);
            (model, pins)
        })
        .collect();

    let wide = new_arm(&sb, "wide", "train_v2.py", &[]).await;
    let trial = queue(&sb, &wide, 0);
    let policy = MoveFirst::new(|n| {
        let i = usize::try_from(n - 1).unwrap();
        let (model, pins) = &movers[i];
        force_champion(&sb, model, "mid", seeds[i], pins.clone(), n);
    });
    let outcome = drive(&trial, &policy).await.unwrap();
    assert_eq!(outcome, TrialOutcome::Completed);
    assert_eq!(
        policy.calls.get(),
        STALE_ROUNDS + 1,
        "the first verdict and one per round"
    );
    // The trial's own champion eval scores the champion it started under;
    // none scores a champion that moved in.
    let evals = started_of(&sb, &trial, TrialRole::ChampionEval);
    assert!(
        !evals
            .iter()
            .any(|s| movers.iter().any(|(m, _)| *m == subject_of(&sb, &s.job_id))),
        "every new champion had a scorecard"
    );
    let verdicts = verdicts_on(&sb, "wide");
    assert_eq!(
        verdicts.len(),
        usize::try_from(STALE_ROUNDS).unwrap() + 2,
        "the first, one per new champion judged, the indeterminate one: {verdicts:#?}"
    );
    let last = &verdicts.last().unwrap().verdict;
    match &last.decision {
        Decision::Indeterminate { needs } => {
            assert_eq!(needs.note.as_deref(), Some("champion moved"), "{needs:?}");
        }
        other => panic!("the last verdict is {other:?}"),
    }
    let last_mover = &movers.last().unwrap().0;
    assert_eq!(champion_now(&sb).as_deref(), Some(last_mover.as_str()));
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        })
}
