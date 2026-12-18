// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-driver (BLUT 0.4): `blut exp trial run`, the trial driver
//! (docs/EXPERIMENTS.md §9 "EX-driver"). Only the public API and `run_from`
//! are used.
//!
//! Each test makes the project of tests/fixtures/exp_preflight/digits (stdlib
//! scripts, an empty virtual environment), registers a script arm through
//! `exp arm new` (which runs its preflight for real), queues trials by
//! appending `trial_queued` lines (`exp submit` is EX-submit's), and drives
//! them in the foreground. Jobs run on the CPU, without containment and
//! without broker.toml. Wall-clock times are never asserted.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use blut::exp::arms::{self, ArmContext, ResolveOptions};
use blut::exp::champion::Sources;
use blut::exp::ledger::ExpLedger;
use blut::framework::Registry;
use blut_types::experiment::{
    ArmCreated, ChampionChanged, ChampionRef, ChangeCause, ExpRecord, ExperimentState, StateChange,
    TrialEnded, TrialOutcome, TrialPurpose, TrialQueued, TrialRefusal, TrialRole,
};
use sandbox::{Sandbox, blut};

const EXP: &str = "digits";

/// `exp init`, then `exp arm new conv --script train_v2.py` (preflight
/// passes). Returns conv's `arm_created` line.
async fn with_arm(sb: &Sandbox) -> ArmCreated {
    sb.init(EXP, "train.py", "score.py:score").await;
    let (code, error) = blut(&[
        "exp",
        "arm",
        "new",
        EXP,
        "conv",
        "--hypothesis",
        "a wider layer helps",
        "--from",
        "defaults",
        "--script",
        "train_v2.py",
        "--seeds",
        "1",
    ])
    .await;
    assert_eq!(code, 0, "exp arm new: {error}");
    // `exp submit` (EX-submit) registers an arm at its first enqueue; here
    // the test does.
    let dir = sb.project().join("experiments").join(EXP);
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let (arm, resolved) =
        arms::resolve_named(&Registry::new(), &ctx, "conv", &ResolveOptions::new()).unwrap();
    let text = std::fs::read(blut::exp::spec::arm_path(&ctx.dir, "conv").unwrap()).unwrap();
    let created = arms::created_record(&ctx, &arm, &resolved, &arms::sha256_hex(&text), 10)
        .unwrap()
        .expect("a first revision");
    append(sb, created.clone());
    created
}

fn append(sb: &Sandbox, record: impl Into<ExpRecord>) {
    ExpLedger::at(sb.ledger()).append(&record.into()).unwrap();
}

/// Queue seed 0 of `arm` (fingerprint `fp`) for `purpose`; its trial id.
fn queue(sb: &Sandbox, arm: &ArmCreated, purpose: TrialPurpose) -> String {
    let queued = TrialQueued::new(&arm.tenant, EXP, arm.at_unix + 1, &arm.arm, 0, 0, purpose)
        .with_config_fingerprint(arm.config_fingerprint.clone());
    let id = queued.trial_id.clone();
    append(sb, queued);
    id
}

/// `exp trial run digits <trial> --foreground`.
async fn run(trial: &str) -> (i32, String) {
    blut(&["exp", "trial", "run", EXP, trial, "--foreground"]).await
}

fn kinds(sb: &Sandbox, since: usize) -> Vec<String> {
    sb.records()
        .iter()
        .skip(since)
        .map(|r| r.kind_name().to_string())
        .collect()
}

/// Queue champion-0's bootstrap trial (seed 0 of a copy of conv).
fn queue_bootstrap(sb: &Sandbox, conv: &ArmCreated) -> String {
    let mut zero = conv.clone();
    zero.arm = "champion-0".to_string();
    zero.control = true;
    append(sb, zero.clone());
    queue(sb, &zero, TrialPurpose::ChampionBootstrap)
}

/// The ends of `trial`'s jobs, in order.
fn ends_of(sb: &Sandbox, trial: &str) -> Vec<TrialEnded> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialEnded(e) if e.trial_id == trial => Some(e),
            _ => None,
        })
        .collect()
}

/// The first champion's trial trains once, under the trial ticket, and
/// registers its checkpoint (the experiment claims its model name first);
/// then one eval job scores it. The eval job has a `trial.json` naming its
/// subject and wrote no run-ledger line; the train job did. A second run of
/// the driver starts nothing: every phase is on record.
#[tokio::test]
async fn a_bootstrap_trial_trains_once_then_runs_one_eval_job() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue_bootstrap(&sb, &conv);
    let run_ledger = sb.path().join("data/run-ledger.jsonl");

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");

    let ends = ends_of(&sb, &trial);
    assert_eq!(ends.len(), 2, "a train and an eval job: {ends:#?}");
    assert_eq!(ends[0].role, TrialRole::Train);
    assert_eq!(ends[0].outcome, TrialOutcome::Completed, "{:#?}", ends[0]);
    assert_eq!(ends[1].role, TrialRole::Eval);
    let records = sb.records();
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ModelClaimed(m) if m.experiment == EXP)),
        "the bootstrap claimed the model name"
    );
    let started: Vec<_> = records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialStarted(s) if s.trial_id == trial => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(started.len(), 2);
    assert!(started.iter().all(|s| s.attempt == 1));

    let train_job = sb.path().join("jobs").join(&ends[0].job_id);
    let train = blut::exp::marker::read_trial_marker(&train_job)
        .unwrap()
        .expect("the train job's trial.json");
    assert_eq!(train.purpose, TrialPurpose::ChampionBootstrap);
    let eval_job = sb.path().join("jobs").join(&ends[1].job_id);
    let eval = blut::exp::marker::read_trial_marker(&eval_job)
        .unwrap()
        .expect("the eval job's trial.json");
    assert_eq!(eval.role, TrialRole::Eval);
    assert!(eval.subject.is_some(), "the driver named what it scored");
    let runs = std::fs::read_to_string(&run_ledger).unwrap_or_default();
    assert!(
        !runs.contains(&ends[1].job_id),
        "the eval job wrote a run-ledger line"
    );
    assert!(runs.contains(&ends[0].job_id), "the train job wrote none");

    // Driving it again resumes by phase: nothing is left to run.
    let before = sb.records().len();
    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let new = kinds(&sb, before);
    assert!(
        !new.iter().any(|k| k == "trial_started"),
        "a finished trial ran again: {new:?}"
    );
}

/// The whole first-champion flow: the eval job's scorecard is recorded and
/// named on its end, and the champion is that model.
///
/// Ignored: a script suite's `eval_report.json` (SA-node's
/// `node_to_eval_report`) nests the scorecard block under `metrics`, while
/// `scorecard::from_eval_job` (EX-score) reads it at the top level, so the
/// eval job of a script suite yields no scorecard. See the EX-driver PR.
#[tokio::test]
#[ignore = "blocked on the scorecard block seam between SA-node and EX-score"]
async fn a_bootstrap_trial_scores_and_sets_the_first_champion() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue_bootstrap(&sb, &conv);
    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let ends = ends_of(&sb, &trial);
    assert_eq!(ends.len(), 2, "{ends:#?}");
    assert_eq!(ends[1].outcome, TrialOutcome::Completed, "{:#?}", ends[1]);
    let card = ends[1]
        .scorecard_id
        .clone()
        .expect("the eval end names its scorecard");
    let records = sb.records();
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ScorecardRecorded(s) if s.scorecard_id == card))
    );
    let moved: Vec<_> = records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::ChampionChanged(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(moved.len(), 1, "one first champion");
}

/// A trial whose driver is held by another process exits 0 and records
/// nothing.
#[tokio::test]
async fn a_held_trial_lock_exits_zero_and_records_nothing() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    let dir = sb.path().join("exp").join(EXP).join("trials");
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::File::create(dir.join(format!("{trial}.lock"))).unwrap();
    // flock(2) locks are per open file description: a second open in this
    // process is refused like another process would be.
    let held = file.try_lock();
    assert!(held.is_ok(), "{held:?}");
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    assert_eq!(kinds(&sb, before), Vec::<String>::new());
    drop(file);
}

/// A paused experiment starts nothing and refuses nothing: the trial waits.
#[tokio::test]
async fn a_paused_experiment_starts_no_job() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    append(
        &sb,
        ExperimentState::new(
            &conv.tenant,
            EXP,
            conv.at_unix + 2,
            StateChange::Paused,
            "tester",
        ),
    );
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let new = kinds(&sb, before);
    assert!(
        !new.iter()
            .any(|k| k == "trial_started" || k == "trial_refused"),
        "{new:?}"
    );
}

/// A champion moved outside `blut exp` refuses the trial before it starts:
/// no job, no attempt.
#[tokio::test]
async fn an_external_champion_refuses_the_trial() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    append(
        &sb,
        ChampionChanged::new(
            &conv.tenant,
            EXP,
            conv.at_unix + 2,
            EXP,
            ChangeCause::External,
            ChampionRef::new("sha256:0000"),
            1,
        ),
    );
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let records = sb.records();
    let new = &records[before..];
    assert!(
        !new.iter().any(|r| r.kind_name() == "trial_started"),
        "a job started"
    );
    let refused = new
        .iter()
        .find_map(|r| match r {
            ExpRecord::TrialRefused(r) if r.trial_id == trial => Some(r.reason.clone()),
            _ => None,
        })
        .expect("a trial_refused line");
    assert_eq!(refused, TrialRefusal::ChampionExternal);
}

/// A champion-0 control seed with no champion yet and no bootstrap trial
/// is refused `champion_missing`.
#[tokio::test]
async fn a_control_seed_of_champion_zero_needs_a_champion() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let mut zero = conv.clone();
    zero.arm = "champion-0".to_string();
    zero.control = true;
    append(&sb, zero.clone());
    let trial = queue(&sb, &zero, TrialPurpose::Control);

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let refused = sb
        .records()
        .into_iter()
        .find_map(|r| match r {
            ExpRecord::TrialRefused(r) if r.trial_id == trial => Some(r.reason),
            _ => None,
        })
        .expect("a trial_refused line");
    assert_eq!(refused, TrialRefusal::ChampionMissing);
}

/// A trial nobody queued is an error: the unit exits non-zero.
#[tokio::test]
async fn an_unknown_trial_is_an_error() {
    let sb = Sandbox::new();
    let _conv = with_arm(&sb).await;
    let (code, error) = run("digits.nope.s0").await;
    assert_ne!(code, 0);
    assert!(error.contains("no trial"), "{error}");
}
