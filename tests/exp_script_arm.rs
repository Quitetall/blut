// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package SA-preflight (BLUT 0.4): a script arm from `exp init --script` to a
//! passing preflight, through the commands a person types
//! (docs/EXPERIMENTS.md §9 "SA-preflight").
//!
//! Each test makes the project of tests/fixtures/exp_preflight/digits (stdlib
//! scripts, an empty virtual environment) and runs the smoke run's two jobs
//! for real, on the CPU, without containment and without broker.toml.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use std::path::Path;

use blut::exp::arms::{self, ArmContext, ResolveOptions};
use blut::exp::champion::Sources;
use blut::framework::Registry;
use blut_types::experiment::PreflightOutcome;
use sandbox::{Sandbox, blut, codes};

/// Every file under `dir`, recursively.
fn files_under(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(files_under(&path));
        } else {
            out.push(path);
        }
    }
    out
}

/// `exp init --script`, then `exp arm new --script`: the preflight passes,
/// the smoke run trained the arm's own snapshot, and nothing of a trial, a
/// run record, the cache or the duration history was written. Its record
/// holds no score.
#[tokio::test]
async fn a_new_script_arm_passes_its_preflight_and_leaves_no_trace() {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    let run_ledger = sb.path().join("data/run-ledger.jsonl");
    let run_ledger_before = std::fs::read(&run_ledger).ok();
    let cache_before = files_under(&sb.path().join("global-cache")).len();

    let (code, error) = blut(&[
        "exp",
        "arm",
        "new",
        "digits",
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
    assert_eq!(code, 0, "{error}");

    let records = sb.records();
    let count = |kind: &str| records.iter().filter(|r| r.kind_name() == kind).count();
    assert_eq!(count("preflight_recorded"), 1);
    for kind in [
        "trial_started",
        "trial_ended",
        "scorecard_recorded",
        "verdict_recorded",
    ] {
        assert_eq!(count(kind), 0, "a preflight wrote {kind}");
    }
    let record = sb.last_preflight();
    assert_eq!(
        record.outcome,
        PreflightOutcome::Passed,
        "{:#?}",
        record.findings
    );
    assert!(!codes(&record).contains(&"preflight.again".to_string()));
    assert_eq!(record.job_ids.len(), 2, "a train and a scoring job");
    let estimate = record.estimate.as_ref().expect("an estimate");
    assert_eq!(estimate.steps, 3000, "50 smoke steps, scaled by 3000 / 50");
    let ledger = std::fs::read_to_string(sb.ledger()).unwrap();
    assert!(
        !ledger.contains("0.123456"),
        "the ledger holds a score: {ledger}"
    );

    // The smoke run trained the arm's snapshot: its plan names that code.
    let dir = sb.project().join("experiments/digits");
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let (_, resolved) =
        arms::resolve_named(&Registry::new(), &ctx, "conv", &ResolveOptions::new()).unwrap();
    assert_eq!(resolved.fingerprint, record.config_fingerprint);
    let code_id = resolved.target.as_ref().unwrap().code.clone().unwrap();
    assert_eq!(resolved.args["code"], code_id.as_str());
    let train_job = sb.path().join("jobs").join(&record.job_ids[0]);
    let named = files_under(&train_job)
        .iter()
        .filter_map(|f| std::fs::read_to_string(f).ok())
        .any(|text| text.contains(&code_id));
    assert!(named, "the train job does not name the snapshot {code_id}");

    // Its stage directories are gone, its logs kept.
    for job in &record.job_ids {
        let job = sb.path().join("jobs").join(job);
        assert!(job.is_dir(), "{} was removed", job.display());
        assert!(
            !job.join("stages").exists(),
            "{} kept its stages",
            job.display()
        );
    }
    assert_eq!(std::fs::read(&run_ledger).ok(), run_ledger_before);
    assert_eq!(
        files_under(&sb.path().join("global-cache")).len(),
        cache_before,
        "a smoke run entered the cache"
    );
    let durations = sb.path().join("admission/history/durations.jsonl");
    if let Ok(text) = std::fs::read_to_string(&durations) {
        for line in text.lines().filter(|l| l.contains("train")) {
            assert!(line.contains("(preflight)"), "a real-run sample: {line}");
        }
    }
}

/// The scoring job uses the suite frozen at `exp init`, not `score.py` as it
/// is now; and a script that saves to a fixed path (`saves`), with no `--out`,
/// passes too.
#[tokio::test]
async fn the_pinned_scorer_is_used_and_a_saves_script_passes() {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    // A score.py that would fail the preflight if it were used.
    sb.use_variant("score_nometric.py", "score.py");
    sb.use_variant("train_saves.py", "train_saves.py");
    let (code, error) = blut(&[
        "exp",
        "arm",
        "new",
        "digits",
        "fixed",
        "--hypothesis",
        "saving to a fixed path is the same model",
        "--from",
        "defaults",
        "--script",
        "train_saves.py",
        "--seeds",
        "1",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let record = sb.last_preflight();
    assert_eq!(
        record.outcome,
        PreflightOutcome::Passed,
        "{:#?}",
        record.findings
    );
}
