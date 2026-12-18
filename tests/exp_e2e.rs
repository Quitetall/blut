// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The whole experiment loop on the CPU, through the CLI only (package
//! EX-submit, docs/EXPERIMENTS.md §9): `exp init` from a script and a scoring
//! function, `exp champion set --train`, `exp arm new`, `exp submit
//! --foreground`, a verdict, `exp champion replicate`. It prints its wall
//! time; no time is asserted.
//!
//! The detached form of this loop needs a real user systemd manager with
//! lingering on; it is a host check, not a test (see the PR).

#![cfg(unix)]
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use std::time::Instant;

use blut_types::experiment::{ExpRecord, TrialPurpose};
use sandbox::{Sandbox, blut};

const EXP: &str = "digits";

#[tokio::test]
async fn the_experiment_loop_on_the_cpu() {
    let started = Instant::now();
    let sb = Sandbox::new();
    sb.init(EXP, "train.py", "score.py:score").await;

    let ok = |step: &str, (code, error): (i32, String)| {
        assert_eq!(code, 0, "{step}: {error}");
    };
    ok(
        "champion set --train",
        blut(&[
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
        .await,
    );
    ok(
        "arm new",
        blut(&[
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
        ])
        .await,
    );
    ok(
        "submit",
        blut(&[
            "exp",
            "submit",
            EXP,
            "conv",
            "--seeds",
            "2",
            "--foreground",
            "--no-follow",
        ])
        .await,
    );
    ok(
        "replicate",
        blut(&[
            "exp",
            "champion",
            "replicate",
            EXP,
            "--seeds",
            "1",
            "--foreground",
        ])
        .await,
    );

    let records = sb.records();
    let count = |f: &dyn Fn(&ExpRecord) -> bool| records.iter().filter(|r| f(r)).count();
    assert_eq!(count(&|r| matches!(r, ExpRecord::ChampionChanged(_))), 1);
    assert!(count(&|r| matches!(r, ExpRecord::VerdictRecorded(v) if v.verdict.arm == "conv")) >= 1);
    assert!(
        count(&|r| matches!(r,
            ExpRecord::TrialQueued(q) if q.purpose == TrialPurpose::Control
                && q.arm.starts_with("champion-r-")))
            >= 1
    );
    assert_eq!(
        count(&|r| matches!(r, ExpRecord::TrialRefused(_))),
        0,
        "a trial was refused"
    );
    println!(
        "exp e2e (CPU, foreground): {:.1} s",
        started.elapsed().as_secs_f64()
    );
}
