// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-stop (BLUT 0.4): early stopping of a challenger against the
//! champion's curve (docs/EXPERIMENTS.md §9 "EX-stop"). Only the public API is
//! used; the lineage store is a file in a tempdir.
use std::sync::Arc;

use blut::exp::stop::{ChampionStop, ReferenceCurve, disabled_reason};
use blut::framework::control::{CompositePolicy, Control, ControlPolicy, KillOnNaN, StepMetrics};
use blut::lineage_db::{LineageDb, MetricRow};
use blut_types::cookbook::NODE_STAGE;
use blut_types::experiment::*;
use serde_json::{Value, json};

const TRAIN: u32 = 2;

fn step(stop: &dyn ControlPolicy, node: u32, update: Value) -> Control {
    stop.on_step(&StepMetrics {
        node_idx: node,
        stage_name: "fit",
        update: &update,
    })
}

/// Feed `(epoch, acc)` observations to node TRAIN; the decision of each.
fn feed(stop: &dyn ControlPolicy, points: &[(u64, f64)]) -> Vec<Control> {
    points
        .iter()
        .map(|&(e, acc)| step(stop, TRAIN, json!({"epoch": e, "acc": acc})))
        .collect()
}

/// The first observation (1-based) that killed, if any.
fn first_kill(decisions: &[Control]) -> Option<usize> {
    decisions
        .iter()
        .position(|d| *d == Control::KillBranch)
        .map(|i| i + 1)
}

/// Champion seeds reporting `acc` every epoch 0..=20: 0.5 + 0.02·e, ±0.01.
fn champion() -> ReferenceCurve {
    ReferenceCurve::from_series([-1.0, 0.0, 1.0].map(|off| {
        (0..=20)
            .map(move |e| (e, 0.5 + 0.02 * e as f64 + 0.01 * off))
            .collect::<Vec<_>>()
    }))
}

fn margin(margin: f64, patience: u32) -> EarlyStopSpec {
    EarlyStopSpec::new("acc", StopRule::Margin { margin, patience })
}

fn stop(spec: &EarlyStopSpec, curve: ReferenceCurve) -> ChampionStop {
    ChampionStop::new(spec, Direction::Maximize, curve, [TRAIN])
}

#[test]
fn margin_fires_after_patience_consecutive_deficits_never_in_grace() {
    let spec = margin(0.05, 3).with_grace(5u64);
    let policy = stop(&spec, champion());
    let cell = policy.decision_cell();
    // Far behind from epoch 0: nothing before grace (epochs 0-4), then three
    // deficits in a row at 5, 6, 7.
    let behind: Vec<(u64, f64)> = (0..=10).map(|e| (e, 0.1)).collect();
    let decisions = feed(&policy, &behind);
    assert_eq!(first_kill(&decisions), Some(8), "{decisions:?}");
    let d = cell.get().expect("decision recorded");
    assert_eq!(
        (d.metric.as_str(), d.step, d.rule.as_str()),
        ("acc", 7, "margin")
    );
    assert_eq!(d.score, 0.1);
    assert!((d.reference - (0.5 + 0.14 - 0.01)).abs() < 1e-12, "{d:?}");
    // Once stopped, the node stays stopped.
    assert_eq!(feed(&policy, &[(11, 0.99)]), vec![Control::KillBranch]);

    // A recovery breaks the run: deficits at 5, 6, a good epoch 7, then 8, 9.
    let policy = stop(&spec, champion());
    let mixed = [(5, 0.1), (6, 0.1), (7, 0.9), (8, 0.1), (9, 0.1), (10, 0.1)];
    assert_eq!(first_kill(&feed(&policy, &mixed)), Some(6));

    // Within the margin is no deficit.
    let policy = stop(&spec, champion());
    let close: Vec<(u64, f64)> = (5..=20)
        .map(|e| (e, 0.5 + 0.02 * e as f64 - 0.05))
        .collect();
    assert_eq!(first_kill(&feed(&policy, &close)), None);
    assert!(policy.decision_cell().get().is_none());
}

#[test]
fn minimize_flips_worse() {
    let spec = EarlyStopSpec::new(
        "loss",
        StopRule::Margin {
            margin: 0.1,
            patience: 1,
        },
    );
    let curve = ReferenceCurve::from_series([vec![(0, 1.0), (1, 0.8)], vec![(0, 1.2), (1, 0.9)]]);
    let policy = ChampionStop::new(&spec, Direction::Minimize, curve.clone(), [TRAIN]);
    // 0.95 is worse than the worst seed (0.9) by 0.05: kept. A low loss is kept.
    assert_eq!(
        step(&policy, TRAIN, json!({"epoch": 1, "loss": 0.95})),
        Control::Continue
    );
    assert_eq!(
        step(&policy, TRAIN, json!({"epoch": 1, "loss": 0.1})),
        Control::Continue
    );
    assert_eq!(
        step(&policy, TRAIN, json!({"epoch": 1, "loss": 1.5})),
        Control::KillBranch
    );
    let d = policy.decision_cell().get().unwrap();
    assert_eq!(d.reference, 0.9);
}

#[test]
fn sparse_reference_and_missing_reference_give_no_decision() {
    // One seed reports every 10 epochs and stops at 30.
    let curve = ReferenceCurve::from_series([vec![(10, 0.6), (20, 0.7), (30, 0.8)]]);
    assert_eq!(curve.at(5), Vec::<f64>::new(), "before the first point");
    assert_eq!(curve.at(25), vec![0.7], "step function between points");
    assert_eq!(curve.at(40), vec![0.8], "one interval past the end");
    assert_eq!(
        curve.at(41),
        Vec::<f64>::new(),
        "more than one interval past the end"
    );

    let policy = stop(&margin(0.0, 1), curve);
    // No reference before epoch 10 or after epoch 40: never stopped there.
    assert_eq!(
        feed(&policy, &[(5, 0.0), (41, 0.0), (90, 0.0)]),
        vec![Control::Continue, Control::Continue, Control::Continue]
    );
    // Between sparse points the step function decides.
    assert_eq!(feed(&policy, &[(25, 0.5)]), vec![Control::KillBranch]);

    // A missing reference neither extends nor breaks a run of deficits.
    let curve = ReferenceCurve::from_series([vec![(0, 0.5), (1, 0.5), (2, 0.5), (9, 0.5)]]);
    let policy = stop(&margin(0.0, 2), curve);
    assert_eq!(
        feed(&policy, &[(1, 0.1), (5, 0.1), (9, 0.1)]),
        vec![Control::Continue, Control::Continue, Control::KillBranch]
    );
    // An update without the metric, or a non-train node, decides nothing.
    assert_eq!(
        step(&policy, TRAIN, json!({"epoch": 9})),
        Control::KillBranch
    );
    let fresh = stop(&margin(0.0, 1), champion());
    assert_eq!(step(&fresh, TRAIN, json!({"epoch": 9})), Control::Continue);
    assert_eq!(
        step(&fresh, 7, json!({"epoch": 9, "acc": 0.0})),
        Control::Continue
    );
}

#[test]
fn reference_curve_reads_the_lineage_store() {
    let dir = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
    let row = |job: &str, node: i64, step: i64, metric: &str, value: f64| MetricRow {
        job_id: job.to_string(),
        node_idx: node,
        step,
        metric: metric.to_string(),
        value,
        wall_unix: None,
        restricted: false,
    };
    db.record_metrics(&[
        row("champ-1", 2, 1, "acc", 0.6),
        row("champ-1", 2, 2, "acc", 0.7),
        row("champ-1", 2, -1, "acc", 0.7),
        row("champ-1", 3, 1, "acc", 0.1),
        row("champ-2", 2, 1, "acc", 0.65),
        row("champ-2", 2, 1, "tokens", 100.0),
        row("champ-2", 2, 2, "acc", 0.75),
        row("champ-2", 2, 2, "tokens", 200.0),
    ])
    .unwrap();
    let jobs = [("champ-1".to_string(), 2), ("champ-2".to_string(), 2)];
    let curve = ReferenceCurve::from_jobs(&db, &jobs, "acc", "epoch").unwrap();
    assert_eq!(curve.seeds(), 2);
    assert_eq!(
        curve.at(2),
        vec![0.7, 0.75],
        "node 3 and the final value are not read"
    );

    // A budget key that is a metric of its own maps each step to its value.
    let curve = ReferenceCurve::from_jobs(&db, &jobs[1..], "acc", "tokens").unwrap();
    assert_eq!(curve.at(200), vec![0.75]);
    assert_eq!(curve.at(2), Vec::<f64>::new());

    let none = ReferenceCurve::from_jobs(&db, &[("other", 2)], "acc", "epoch").unwrap();
    assert!(none.is_empty());
}

#[test]
fn asha_judges_a_skipped_rung_at_the_next_point() {
    let spec = EarlyStopSpec::new(
        "acc",
        StopRule::Asha {
            min: 2,
            max: 20,
            eta: 2,
        },
    );
    // Rungs 2, 4, 8, 16. The trial is level with the middle seed: in the top
    // half it continues; once behind it, it is stopped.
    let policy = stop(&spec, champion());
    let mid = |e: u64| 0.5 + 0.02 * e as f64;
    // Epoch 1 is below the first rung; epoch 3 judges rung 2 (skipped) and
    // passes; epochs 5 and 6 judge rung 4 at 5 only.
    assert_eq!(
        feed(
            &policy,
            &[(1, 0.0), (3, mid(3) + 0.001), (5, mid(5) + 0.001)]
        ),
        vec![Control::Continue, Control::Continue, Control::Continue]
    );
    // Behind at 6, between rungs: no judgement.
    assert_eq!(feed(&policy, &[(6, 0.0)]), vec![Control::Continue]);
    // Rung 8 is skipped; epoch 9 judges it.
    assert_eq!(feed(&policy, &[(9, 0.0)]), vec![Control::KillBranch]);
    let d = policy.decision_cell().get().unwrap();
    assert_eq!((d.step, d.rule.as_str()), (9, "asha"));

    // A rung with no reference is judged at the next point that has one.
    let curve = ReferenceCurve::from_series([vec![(0, 0.5), (1, 0.5), (5, 0.5), (6, 0.5)]]);
    let policy = stop(&spec, curve);
    assert_eq!(
        feed(&policy, &[(3, 0.0), (5, 0.0)]),
        vec![Control::Continue, Control::KillBranch]
    );
}

#[test]
fn percentile_needs_three_seeds() {
    let spec = EarlyStopSpec::new("acc", StopRule::Percentile { p: 50.0 });
    let two = ReferenceCurve::from_series([vec![(1, 0.6)], vec![(1, 0.7)]]);
    let policy = stop(&spec, two);
    assert_eq!(feed(&policy, &[(1, 0.0)]), vec![Control::Continue]);

    let policy = stop(&spec, champion());
    let median = 0.5 + 0.02 * 4.0;
    assert_eq!(
        feed(&policy, &[(4, median)]),
        vec![Control::Continue],
        "at the median"
    );
    assert_eq!(
        feed(&policy, &[(4, median - 0.001)]),
        vec![Control::KillBranch]
    );
    let d = policy.decision_cell().get().unwrap();
    assert_eq!(d.rule, "percentile");
    assert_eq!(d.reference, median);
}

fn trial(model_stage: &str, early: Option<EarlyStopSpec>) -> TrialSpec {
    let marker = TrialMarker::new(
        "digits",
        "lab",
        "wide",
        7,
        0,
        TrialRole::Train,
        TrialPurpose::Challenger,
    );
    TrialSpec::new(
        &marker,
        "toy_train",
        json!({"opt": {"lr": 0.1}, "width": 64}),
        TrialKeys::new("seed"),
        model_stage,
        SuiteSpec::named("quick"),
    )
    .with_early_stop(early)
}

#[test]
fn disabled_reasons() {
    let early = margin(0.05, 3).with_invariant_keys(vec!["opt.lr".to_string()]);
    let curve = champion();
    let width = ArgDelta::new("width", DeltaOrigin::Set);

    let spec = trial("fit", Some(early.clone()));
    assert_eq!(
        disabled_reason(&spec, std::slice::from_ref(&width), Some(&curve)),
        None
    );

    // Nothing asked for, nothing to disable.
    assert_eq!(disabled_reason(&trial("fit", None), &[], None), None);

    let reason = disabled_reason(&spec, &[], None).unwrap();
    assert!(reason.contains("no `acc` curve"), "{reason}");
    let empty = ReferenceCurve::from_series(Vec::<Vec<(i64, f64)>>::new());
    assert!(disabled_reason(&spec, &[], Some(&empty)).is_some());

    // An invariant key changed, by itself, above or below it.
    for path in ["opt.lr", "opt", "opt.lr.warmup"] {
        let delta = ArgDelta::new(path, DeltaOrigin::Override);
        let reason = disabled_reason(&spec, &[width.clone(), delta], Some(&curve)).unwrap();
        assert!(reason.contains(&format!("`{path}`")), "{reason}");
        assert!(reason.contains("invariant key `opt.lr`"), "{reason}");
    }
    let near = ArgDelta::new("opt.lr_decay", DeltaOrigin::Set);
    assert_eq!(disabled_reason(&spec, &[near], Some(&curve)), None);

    // A command trainer reports no steps.
    let reason = disabled_reason(&trial(NODE_STAGE, Some(early)), &[], Some(&curve)).unwrap();
    assert!(reason.contains("reports no training steps"), "{reason}");
}

#[test]
fn nan_kills_through_the_safety_layer() {
    // The trial is far ahead, so the stop policy alone would continue.
    let policy = Arc::new(stop(&margin(0.0, 1), champion()));
    let cell = policy.decision_cell();
    let composed = CompositePolicy::new(vec![Arc::new(KillOnNaN), policy.clone()]);
    assert_eq!(
        step(&composed, TRAIN, json!({"epoch": 3, "acc": 0.99})),
        Control::Continue
    );
    assert_eq!(
        step(&*policy, TRAIN, json!({"epoch": 4, "acc": "nan"})),
        Control::Continue
    );
    assert_eq!(
        step(&composed, TRAIN, json!({"epoch": 4, "acc": "nan"})),
        Control::KillBranch
    );
    assert!(cell.get().is_none(), "a NaN kill is not an early stop");
}

#[test]
fn budget_key_and_axis() {
    // A custom budget key is read with a dotted path.
    let curve = ReferenceCurve::from_series([vec![(100, 0.5), (200, 0.6)]]);
    let spec = margin(0.0, 1).with_budget_key("progress.tokens".to_string());
    let policy = stop(&spec, curve);
    assert_eq!(
        step(
            &policy,
            TRAIN,
            json!({"progress": {"tokens": 150}, "acc": 0.1})
        ),
        Control::KillBranch
    );

    // An epoch budget on an update that also has a step is on another axis.
    let policy = stop(&margin(0.0, 1), champion());
    assert_eq!(
        step(&policy, TRAIN, json!({"step": 500, "epoch": 3, "acc": 0.0})),
        Control::Continue
    );
    // With neither key, the count of updates is the budget, as in the store.
    let policy = stop(&margin(0.0, 1).with_grace(3u64), champion());
    let counted: Vec<Control> = (0..3)
        .map(|_| step(&policy, TRAIN, json!({"acc": 0.0})))
        .collect();
    assert_eq!(
        counted,
        vec![Control::Continue, Control::Continue, Control::KillBranch]
    );
    assert_eq!(policy.decision_cell().get().unwrap().step, 3);
    // Gauges are not updates.
    let policy = stop(&margin(0.0, 1).with_grace(2u64), champion());
    step(
        &policy,
        TRAIN,
        json!({"kind": "gpu_gauge", "gpu_util": 0.5}),
    );
    assert_eq!(step(&policy, TRAIN, json!({"acc": 0.0})), Control::Continue);
}

#[test]
fn pure_identical_inputs_give_identical_decisions() {
    let rules = [
        margin(0.02, 2).with_grace(1u64),
        EarlyStopSpec::new("acc", StopRule::Percentile { p: 60.0 }),
        EarlyStopSpec::new(
            "acc",
            StopRule::Asha {
                min: 1,
                max: 16,
                eta: 3,
            },
        ),
    ];
    let points: Vec<(u64, f64)> = (0..=20)
        .map(|e| {
            (
                e,
                0.5 + 0.015 * e as f64 + 0.03 * ((e * 7 % 5) as f64 - 2.0),
            )
        })
        .collect();
    for spec in &rules {
        let a = stop(spec, champion());
        let b = stop(spec, champion());
        let da = feed(&a, &points);
        assert_eq!(da, feed(&b, &points), "{spec:?}");
        assert_eq!(a.decision_cell().get(), b.decision_cell().get());
    }
}
