// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package SA-preflight (BLUT 0.4): each failing check gives its code and its
//! fix, and the smoke run's cap gives a partial check, never a failure
//! (docs/EXPERIMENTS.md §9 "SA-preflight").
//!
//! Each test makes the project of tests/fixtures/exp_preflight/digits, puts a
//! variant from tests/fixtures/exp_preflight/variants in place of one of its
//! files, and runs `exp arm new` through the CLI. The smoke runs are real,
//! on the CPU, without containment and without broker.toml.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use blut_types::experiment::{
    ChampionChanged, ChampionPins, ChampionRef, ChangeCause, ExpRecord, PreflightOutcome,
    PreflightRecord,
};
use sandbox::{Sandbox, blut, codes};

/// `exp arm new digits v --from defaults --set lr=0.002`, with `extra`.
async fn new_arm(extra: &[&str]) -> (i32, String) {
    let mut args = vec![
        "exp",
        "arm",
        "new",
        "digits",
        "v",
        "--hypothesis",
        "a smaller step helps",
        "--from",
        "defaults",
        "--set",
        "lr=0.002",
    ];
    args.extend_from_slice(extra);
    blut(&args).await
}

/// The preflight failed with `code`, which has a fix, and the report ends
/// with the command that checks again.
fn assert_failed_with(record: &PreflightRecord, code: &str) {
    assert_eq!(
        record.outcome,
        PreflightOutcome::Failed,
        "{:#?}",
        record.findings
    );
    let found = record
        .findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("no {code} in {:?}", codes(record)));
    assert!(found.fix.is_some(), "{code} has no fix: {found:?}");
    let last = record.findings.last().unwrap();
    assert_eq!(last.code, "preflight.again");
    assert_eq!(last.title, "then: blut exp arm check digits v");
}

/// Init `digits` with the project as it is, then put `variant` in place of
/// `rel`, then make arm `v`: its preflight fails with `code`.
async fn fails_after_edit(variant: &str, rel: &str, code: &str) {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    sb.use_variant(variant, rel);
    let (exit, error) = new_arm(&["--seeds", "1"]).await;
    assert_ne!(exit, 0, "the preflight of {variant} passed");
    assert!(error.contains("blut exp arm check digits v"), "{error}");
    assert_failed_with(&sb.last_preflight(), code);
}

#[tokio::test]
async fn no_loader() {
    fails_after_edit("train_noloader.py", "train.py", "script.no_loader").await;
}

#[tokio::test]
async fn no_main_guard() {
    fails_after_edit("train_noguard.py", "train.py", "script.main_guard").await;
}

#[tokio::test]
async fn a_syntax_error() {
    fails_after_edit("train_syntax.py", "train.py", "script.parse").await;
}

#[tokio::test]
async fn exit_zero_with_no_output() {
    fails_after_edit("train_nooutput.py", "train.py", "run.no_output").await;
}

#[tokio::test]
async fn missing_data() {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    std::fs::remove_file(sb.project().join("data/test.txt")).unwrap();
    let (exit, _) = new_arm(&["--seeds", "1"]).await;
    assert_ne!(exit, 0);
    assert_failed_with(&sb.last_preflight(), "data.missing");
}

#[tokio::test]
async fn a_score_without_the_target_metric() {
    let sb = Sandbox::new();
    sb.use_variant("score_nometric.py", "score.py");
    sb.init("digits", "train.py", "score.py:score").await;
    let (exit, _) = new_arm(&["--seeds", "1"]).await;
    assert_ne!(exit, 0);
    let record = sb.last_preflight();
    assert_failed_with(&record, "score.no_target_metric");
    let ledger = std::fs::read_to_string(sb.ledger()).unwrap();
    assert!(!ledger.contains("0.123456"), "a score was recorded");
}

#[tokio::test]
async fn a_module_resolving_to_the_live_tree() {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    // helpers.py is ignored by git, so it is not in the copy; an editable
    // install puts the live project on the path.
    sb.use_variant("helpers.py", "helpers.py");
    let lib = sb.project().join(".venv/lib");
    let site = std::fs::read_dir(&lib)
        .unwrap()
        .flatten()
        .map(|e| e.path().join("site-packages"))
        .find(|p| p.is_dir())
        .expect("a site-packages folder");
    std::fs::write(
        site.join("digits_editable.pth"),
        format!("{}\n", sb.project().display()),
    )
    .unwrap();
    let (exit, _) = new_arm(&["--seeds", "1"]).await;
    assert_ne!(exit, 0);
    assert_failed_with(&sb.last_preflight(), "import.live_tree");
}

#[tokio::test]
async fn a_changed_suite() {
    let sb = Sandbox::new();
    sb.init("digits", "train.py", "score.py:score").await;
    let champion = ChampionChanged::new(
        "default",
        "digits",
        1,
        "digits",
        ChangeCause::Set,
        ChampionRef::new("sha256:model"),
        1,
    )
    .with_pins(Some(ChampionPins::new("sha256:another-suite", "")));
    blut::exp::ledger::ExpLedger::at(sb.ledger())
        .append(&ExpRecord::from(champion))
        .unwrap();
    let (exit, _) = new_arm(&["--seeds", "1"]).await;
    assert_ne!(exit, 0);
    let record = sb.last_preflight();
    assert_failed_with(&record, "suite.changed");
    let changed = record
        .findings
        .iter()
        .find(|f| f.code == "suite.changed")
        .unwrap();
    assert!(
        changed
            .fix
            .as_deref()
            .unwrap()
            .contains("blut exp champion rescore digits")
    );
}

#[tokio::test]
async fn five_seeds_of_a_script_without_a_seed() {
    let sb = Sandbox::new();
    sb.use_variant("train_noseed.py", "train.py");
    sb.init("digits", "train.py", "score.py:score").await;
    let (exit, _) = new_arm(&[]).await;
    assert_ne!(exit, 0);
    let record = sb.last_preflight();
    assert_failed_with(&record, "seed.unused");
    let seeds = record
        .findings
        .iter()
        .find(|f| f.code == "seed.unused")
        .unwrap();
    assert!(seeds.title.starts_with("5 seeds"), "{}", seeds.title);
}

// ── the cap ─────────────────────────────────────────────────────────

/// Processes whose command line names `marker`.
fn processes_naming(marker: &str) -> Vec<String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Ok(bytes) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let line = String::from_utf8_lossy(&bytes).replace('\0', " ");
        if line.contains(marker) && line.contains("python") {
            found.push(line);
        }
    }
    found
}

/// A partial preflight that names `unchecked`, blocks nothing and leaves no
/// process behind.
async fn partial_after_edit(
    variant: &str,
    rel: &str,
    before_init: bool,
    unchecked: &str,
) -> PreflightRecord {
    let sb = Sandbox::new();
    if before_init {
        sb.use_variant(variant, rel);
    }
    sb.init("digits", "train.py", "score.py:score").await;
    if !before_init {
        sb.use_variant(variant, rel);
    }
    let started = std::time::Instant::now();
    let (exit, error) = new_arm(&["--seeds", "1", "--run-secs", "10"]).await;
    assert_eq!(exit, 0, "a partial preflight blocks nothing: {error}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "the cap was not kept"
    );
    let record = sb.last_preflight();
    match &record.outcome {
        PreflightOutcome::Partial { unchecked: list } => {
            assert!(
                list.iter().any(|u| u == unchecked),
                "{list:?} does not name {unchecked}"
            );
        }
        other => panic!("{other:?}: {:#?}", record.findings),
    }
    let left = processes_naming(&sb.path().display().to_string());
    assert!(left.is_empty(), "left running: {left:?}");
    record
}

#[tokio::test]
async fn a_script_that_sleeps_forever_is_ended_at_the_cap() {
    partial_after_edit(
        "train_sleep.py",
        "train.py",
        false,
        "saving, loading and scoring",
    )
    .await;
}

#[tokio::test]
async fn a_script_that_steps_past_the_cap_gives_an_estimate() {
    let record = partial_after_edit(
        "train_long.py",
        "train.py",
        false,
        "saving, loading and scoring",
    )
    .await;
    let estimate = record.estimate.expect("an estimate from the steps it made");
    assert!(estimate.steps > 0 && estimate.wall_ms > 0, "{estimate:?}");
}

#[tokio::test]
async fn a_slow_score_is_ended_at_the_cap() {
    partial_after_edit("score_slow.py", "score.py", true, "the rest of scoring").await;
}
