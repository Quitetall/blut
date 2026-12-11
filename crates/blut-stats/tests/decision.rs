// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `evaluate` through the public API: the precedence of the decision rules,
//! which verdicts use a look, how the level is chosen, and the pairing checks.

mod common;

use std::collections::BTreeMap;

use blut_stats::decide::{LOOKS_USED, NO_ITEMS};
use blut_stats::paired::pair;
use blut_stats::{
    ArmEvidence, ChampionEvidence, Evaluation, ItemTable, SeedEvidence, SeedOutcome, StatsError,
    evaluate,
};
use blut_types::experiment::{
    Aggregate, Decision, Direction, Method, MetricOutcome, MetricPolicy, MetricRole, MetricSet,
    RejectReason, Replication, StatsLevel, StatsPolicy, TargetRule,
};
use common::*;

const N: usize = 40;

/// The champion's checkpoint: accuracy around 0.5 over N items.
fn champion() -> SeedEvidence {
    checkpoint(
        0,
        "m-champion",
        "fp-champion",
        &[Column::mean("acc", around(0.5, N, 0))],
        &Layout::default(),
    )
}

/// An arm checkpoint whose accuracy is the champion's plus `gain` on every
/// item, with a little noise of its own.
fn arm_checkpoint(seed: u64, model: &str, gain: f64) -> SeedEvidence {
    let champion = around(0.5, N, 0);
    let scores = champion
        .iter()
        .enumerate()
        .map(|(i, x)| x + gain + 0.02 * common::wobble(i, seed as usize + 1))
        .collect();
    checkpoint(
        seed,
        model,
        "fp-arm",
        &[Column::mean("acc", scores)],
        &Layout::default(),
    )
}

fn acc_set(stats: StatsPolicy) -> MetricSet {
    set(vec![target("acc", 0.05)], stats)
}

fn run(set: &MetricSet, champion: SeedEvidence, arm: ArmEvidence, look: u32) -> Evaluation {
    evaluate(set, &ChampionEvidence::new(champion), &arm, &[], look).expect("evaluates")
}

fn needs_note(e: &Evaluation) -> String {
    match &e.decision {
        Decision::Indeterminate { needs } => needs.note.clone().unwrap_or_default(),
        other => panic!("not indeterminate: {other:?}"),
    }
}

fn mismatch_keys(e: &Evaluation) -> Vec<String> {
    match &e.decision {
        Decision::NotComparable { reasons } => reasons.iter().map(|r| r.key.clone()).collect(),
        other => panic!("comparable: {other:?}"),
    }
}

// ── the outcomes of a tested target ─────────────────────────────────

#[test]
fn a_clear_gain_wins_and_a_clear_loss_loses() {
    let set = acc_set(fast());
    let win = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]),
        1,
    );
    assert_eq!(win.decision, Decision::Promote);
    assert_eq!(win.level, StatsLevel::Checkpoint);
    assert_eq!(win.metrics[0].outcome, MetricOutcome::Win);
    assert!(win.consumes_look);
    assert!(matches!(
        win.metrics[0].method,
        Method::PairedSignFlip {
            exact: false,
            units: 40,
            clustered: false
        }
    ));
    let loss = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", -0.2)]),
        1,
    );
    assert_eq!(
        loss.decision,
        Decision::Reject {
            reasons: vec![RejectReason::TargetLoss {
                metric: "acc".into()
            }]
        }
    );
    assert!(loss.consumes_look);
}

#[test]
fn a_gain_shown_smaller_than_min_effect_is_trivial_and_an_equal_arm_ties() {
    let set = acc_set(fast());
    let trivial = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.02)]),
        1,
    );
    assert_eq!(trivial.metrics[0].outcome, MetricOutcome::Trivial);
    let tie = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.0)]),
        1,
    );
    assert_eq!(tie.metrics[0].outcome, MetricOutcome::Tie);
    for e in [trivial, tie] {
        assert_eq!(
            e.decision,
            Decision::Reject {
                reasons: vec![RejectReason::NoMeaningfulImprovement]
            }
        );
    }
}

#[test]
fn a_guardrail_that_breaks_its_margin_fails() {
    let champion = checkpoint(
        0,
        "m-champion",
        "fp-champion",
        &[
            Column::mean("acc", around(0.5, N, 0)),
            Column::mean("safe", around(0.9, N, 1)),
        ],
        &Layout::default(),
    );
    let arm = checkpoint(
        1,
        "m-1",
        "fp-arm",
        &[
            Column::mean("acc", around(0.8, N, 0)),
            Column::mean("safe", around(0.5, N, 1)),
        ],
        &Layout::default(),
    );
    let set = set(vec![target("acc", 0.05), guardrail("safe", 0.1)], fast());
    let e = run(&set, champion, ArmEvidence::new(vec![arm]), 1);
    assert_eq!(e.metrics[0].outcome, MetricOutcome::Win);
    assert_eq!(e.metrics[1].outcome, MetricOutcome::Fail);
    assert_eq!(
        e.decision,
        Decision::Reject {
            reasons: vec![RejectReason::GuardrailFail {
                metric: "safe".into()
            }]
        }
    );
}

#[test]
fn the_policy_fields_are_copied_into_the_verdict() {
    let policy = target("acc", 0.05).with_unit(Some("points".to_string()));
    let set = set(vec![policy], fast());
    let e = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]),
        1,
    );
    let m = &e.metrics[0];
    assert_eq!(
        (m.min_effect, m.unit.as_deref()),
        (Some(0.05), Some("points"))
    );
    assert_eq!(m.n_units, Some(40));
    let ci = m.ci.expect("an interval");
    assert!(ci.lo > 0.15 && ci.hi < 0.25 && ci.level == 0.9, "{ci:?}");
}

// ── decision precedence, one test per rule ──────────────────────────

#[test]
fn rule_1_a_declared_key_missing_on_one_side_is_not_comparable() {
    let with_key = Layout {
        comparability: BTreeMap::from([("tokenizer".to_string(), "t1".to_string())]),
        ..Layout::default()
    };
    let champion = checkpoint(
        0,
        "m-champion",
        "fp-champion",
        &[Column::mean("acc", around(0.5, N, 0))],
        &with_key,
    );
    let e = evaluate(
        &acc_set(fast()),
        &ChampionEvidence::new(champion),
        &ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]),
        &["tokenizer".to_string()],
        1,
    )
    .unwrap();
    assert_eq!(mismatch_keys(&e), ["tokenizer"]);
    assert!(!e.consumes_look);
}

#[test]
fn rule_1_a_shared_key_that_differs_or_another_suite_is_not_comparable() {
    let layout = |suite: &str, version: &str| Layout {
        suite: Some(suite.into()),
        comparability: BTreeMap::from([("task_version".to_string(), version.to_string())]),
        ..Layout::default()
    };
    let column = || [Column::mean("acc", around(0.5, N, 0))];
    let c = checkpoint(0, "m-c", "fp-c", &column(), &layout("suite-1", "1"));
    let a = checkpoint(1, "m-a", "fp-a", &column(), &layout("suite-2", "2"));
    let e = run(&acc_set(fast()), c, ArmEvidence::new(vec![a]), 1);
    assert_eq!(mismatch_keys(&e), ["suite_hash", "task_version"]);
}

#[test]
fn rule_1_mixed_digests_on_one_side_are_not_comparable() {
    let layout = |v: &str| Layout {
        comparability: BTreeMap::from([("judge".to_string(), v.to_string())]),
        ..Layout::default()
    };
    let column = |k| [Column::mean("acc", around(0.5, N, k))];
    let champion: Vec<SeedEvidence> = (0..4)
        .map(|s| {
            checkpoint(
                s,
                &format!("c{s}"),
                "fp-c",
                &column(s as usize),
                &layout("j1"),
            )
        })
        .collect();
    let arm: Vec<SeedEvidence> = (0..4)
        .map(|s| {
            let v = if s == 3 { "j2" } else { "j1" };
            checkpoint(
                s,
                &format!("a{s}"),
                "fp-a",
                &column(s as usize + 9),
                &layout(v),
            )
        })
        .collect();
    let set = acc_set(fast().with_level(StatsLevel::Config));
    let e = evaluate(
        &set,
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(numbered(arm)),
        &[],
        1,
    )
    .unwrap();
    assert_eq!(e.level, StatsLevel::Config);
    match &e.decision {
        Decision::NotComparable { reasons } => {
            assert_eq!(reasons[0].key, "mixed_comparability");
            assert_eq!(reasons[0].challenger.as_deref(), Some("2 digests"));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn rule_1_a_missing_target_or_a_null_item_is_not_comparable() {
    let set = set(vec![target("acc", 0.05), target("f1", 0.05)], fast());
    let e = run(
        &set,
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]),
        1,
    );
    assert_eq!(mismatch_keys(&e), ["missing:f1"]);

    let mut scores: Vec<Option<f64>> = around(0.7, N, 0).into_iter().map(Some).collect();
    scores[3] = None;
    let arm = checkpoint(
        1,
        "m-1",
        "fp-arm",
        &[Column {
            metric: "acc",
            scores,
            aggregate: Aggregate::Mean,
        }],
        &Layout::default(),
    );
    let e = run(&acc_set(fast()), champion(), ArmEvidence::new(vec![arm]), 1);
    assert_eq!(mismatch_keys(&e), ["null_item:acc"]);
}

#[test]
fn rule_1_other_item_ids_are_not_comparable() {
    let arm = {
        let champion = around(0.5, N, 0);
        let scores = champion.iter().map(|x| x + 0.2).collect();
        let layout = Layout {
            ids_sha256: Some("other-ids".into()),
            ..Layout::default()
        };
        checkpoint(1, "m-1", "fp-arm", &[Column::mean("acc", scores)], &layout)
    };
    let e = run(&acc_set(fast()), champion(), ArmEvidence::new(vec![arm]), 1);
    assert_eq!(mismatch_keys(&e), ["ids_sha256"]);
}

#[test]
fn rule_2_past_the_last_look_is_indeterminate_even_for_a_win() {
    let set = acc_set(fast().with_max_looks(3u32));
    let arm = || ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]);
    assert_eq!(run(&set, champion(), arm(), 3).decision, Decision::Promote);
    let late = run(&set, champion(), arm(), 4);
    assert_eq!(needs_note(&late), LOOKS_USED);
    assert!(!late.consumes_look);
    assert!(
        late.metrics
            .iter()
            .all(|m| matches!(m.method, Method::NotTested { .. }))
    );
}

#[test]
fn rule_3_a_control_arm_is_reported() {
    let e = run(
        &acc_set(fast()),
        champion(),
        ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]).with_control(true),
        1,
    );
    assert_eq!(e.decision, Decision::Reported);
    assert!(!e.consumes_look);
    // Evidence only: the test still ran.
    assert_eq!(e.metrics[0].outcome, MetricOutcome::Win);
}

#[test]
fn rule_4_the_champions_own_checkpoint_is_rejected_as_identical() {
    let mut same = champion();
    same.seed = 1;
    let e = run(
        &acc_set(fast()),
        champion(),
        ArmEvidence::new(vec![same]),
        1,
    );
    assert_eq!(
        e.decision,
        Decision::Reject {
            reasons: vec![RejectReason::IdenticalToChampion]
        }
    );
    assert!(!e.consumes_look);
}

#[test]
fn rule_4_the_champions_config_is_rejected_as_identical_at_config_level() {
    let champion: Vec<SeedEvidence> = (0..3)
        .map(|s| {
            let c = [Column::mean("acc", around(0.5, N, s as usize))];
            checkpoint(s, &format!("c{s}"), "fp-same", &c, &Layout::default())
        })
        .collect();
    let arm: Vec<SeedEvidence> = (10..13)
        .map(|s| {
            let c = [Column::mean("acc", around(0.9, N, s as usize))];
            checkpoint(s, &format!("a{s}"), "fp-same", &c, &Layout::default())
        })
        .collect();
    let set = acc_set(fast().with_level(StatsLevel::Config));
    let e = evaluate(
        &set,
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(numbered(arm)),
        &[],
        1,
    )
    .unwrap();
    assert_eq!(
        e.decision,
        Decision::Reject {
            reasons: vec![RejectReason::IdenticalToChampion]
        }
    );
}

#[test]
fn rule_5_an_early_stopped_seed_0_rejects_even_when_the_others_win() {
    let seeds = numbered(vec![
        unscored(7, "", "fp-arm", SeedOutcome::EarlyStopped),
        arm_checkpoint(8, "m-8", 0.3),
        arm_checkpoint(9, "m-9", 0.3),
    ]);
    let e = run(&acc_set(fast()), champion(), ArmEvidence::new(seeds), 1);
    assert_eq!(
        e.decision,
        Decision::Reject {
            reasons: vec![RejectReason::EarlyStopped { seed: 7 }]
        }
    );
    assert!(e.consumes_look);
    assert_eq!(
        e.seeds[0].outcome,
        blut_types::experiment::TrialOutcome::EarlyStopped
    );
}

#[test]
fn rule_5_counts_only_seed_0_at_checkpoint_level_with_first_seed() {
    let seeds = numbered(vec![
        arm_checkpoint(7, "m-7", 0.3),
        unscored(8, "", "fp-arm", SeedOutcome::Diverged),
    ]);
    let e = run(
        &acc_set(fast()),
        champion(),
        ArmEvidence::new(seeds.clone()),
        1,
    );
    assert_eq!(e.decision, Decision::Promote);
    let each = acc_set(fast().with_replication(Replication::EachSeed));
    let e = run(&each, champion(), ArmEvidence::new(seeds), 1);
    assert_eq!(
        e.decision,
        Decision::Reject {
            reasons: vec![RejectReason::Diverged { seed: 8 }]
        }
    );
    assert!(e.consumes_look);
}

#[test]
fn rule_6_missing_evidence_asks_for_a_rerun() {
    let seeds = vec![unscored(7, "", "fp-arm", SeedOutcome::Missing)];
    let e = run(&acc_set(fast()), champion(), ArmEvidence::new(seeds), 1);
    assert_eq!(needs_note(&e), "rerun seed 7");
    assert!(!e.consumes_look);
}

#[test]
fn rule_10_an_opaque_metric_at_checkpoint_level_cannot_be_tested() {
    let column = |v| [Column::opaque("ppl", v)];
    let c = checkpoint(0, "m-c", "fp-c", &column(10.0), &Layout::default());
    let a = checkpoint(1, "m-a", "fp-a", &column(9.0), &Layout::default());
    let set = set(
        vec![MetricPolicy::new(
            "ppl",
            Direction::Minimize,
            MetricRole::Target,
        )],
        fast(),
    );
    let e = run(&set, c, ArmEvidence::new(vec![a]), 1);
    assert_eq!(needs_note(&e), NO_ITEMS);
    assert_eq!(
        e.metrics[0].method,
        Method::NotTested {
            reason: NO_ITEMS.into()
        }
    );
    assert_eq!(
        (e.metrics[0].champion, e.metrics[0].challenger),
        (Some(10.0), Some(9.0))
    );
    assert!(!e.consumes_look);
}

#[test]
fn duplicate_champion_config_seeds_are_refused() {
    let c = champion();
    let mut twin = champion();
    twin.model_id = "m-other".into();
    let err = evaluate(
        &acc_set(fast()),
        &ChampionEvidence::new(c.clone()).with_config_seeds(vec![c, twin]),
        &ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]),
        &[],
        1,
    )
    .unwrap_err();
    assert!(matches!(err, StatsError::Evidence(ref s) if s.contains("pseudo-replication")));
}

// ── consumes_look ───────────────────────────────────────────────────

#[test]
fn only_a_test_or_a_failed_seed_uses_a_look() {
    let set = acc_set(fast().with_max_looks(2u32));
    let arm = |gain| ArmEvidence::new(vec![arm_checkpoint(1, "m-1", gain)]);
    // A tested indeterminate: noise around a gain of min_effect over few items.
    let noisy = {
        let champion = around(0.5, N, 0);
        let scores = champion
            .iter()
            .enumerate()
            .map(|(i, x)| x + 0.03 + common::wobble(i, 5))
            .collect();
        checkpoint(
            1,
            "m-1",
            "fp-arm",
            &[Column::mean("acc", scores)],
            &Layout::default(),
        )
    };
    let other_suite = {
        let layout = Layout {
            suite: Some("suite-2".into()),
            ..Layout::default()
        };
        let scores = around(0.7, N, 0);
        checkpoint(1, "m-1", "fp-arm", &[Column::mean("acc", scores)], &layout)
    };
    let cases: Vec<(&str, ArmEvidence, u32, bool)> = vec![
        ("win", arm(0.2), 1, true),
        ("loss", arm(-0.2), 1, true),
        (
            "tested indeterminate",
            ArmEvidence::new(vec![noisy]),
            1,
            true,
        ),
        (
            "diverged",
            ArmEvidence::new(vec![unscored(1, "", "fp-arm", SeedOutcome::Diverged)]),
            1,
            true,
        ),
        (
            "not comparable",
            ArmEvidence::new(vec![other_suite]),
            1,
            false,
        ),
        (
            "missing evidence",
            ArmEvidence::new(vec![unscored(1, "", "fp-arm", SeedOutcome::Missing)]),
            1,
            false,
        ),
        ("looks used up", arm(0.2), 3, false),
        ("identical", ArmEvidence::new(vec![champion()]), 1, false),
        ("control", arm(0.2).with_control(true), 1, false),
    ];
    for (name, arm, look, uses) in cases {
        let e = run(&set, champion(), arm, look);
        assert_eq!(e.consumes_look, uses, "{name}: {:?}", e.decision);
        if name == "tested indeterminate" {
            assert!(
                matches!(e.decision, Decision::Indeterminate { .. }),
                "{:?}",
                e.decision
            );
        }
    }
}

// ── the level ───────────────────────────────────────────────────────

fn seeds(side: &str, n: u64, level: f64) -> Vec<SeedEvidence> {
    numbered(
        (0..n)
            .map(|s| {
                let c = [Column::mean("acc", around(level, N, s as usize))];
                checkpoint(
                    s,
                    &format!("{side}{s}"),
                    &format!("fp-{side}"),
                    &c,
                    &Layout::default(),
                )
            })
            .collect(),
    )
}

fn auto(champion_seeds: u64, arm: Vec<SeedEvidence>, max_looks: u32) -> Evaluation {
    let set = acc_set(
        fast()
            .with_level(StatsLevel::Auto)
            .with_max_looks(max_looks),
    );
    let champion = seeds("c", champion_seeds, 0.5);
    evaluate(
        &set,
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(arm),
        &[],
        1,
    )
    .unwrap()
}

#[test]
fn auto_uses_config_level_only_when_it_can_decide() {
    let five = auto(5, seeds("a", 5, 0.6), 1);
    assert_eq!(five.level, StatsLevel::Config);
    assert!(matches!(
        five.metrics[0].method,
        Method::SeedPermutation {
            exact: true,
            n_champion: 5,
            n_challenger: 5
        }
    ));
    assert_eq!(auto(5, seeds("a", 1, 0.6), 1).level, StatsLevel::Checkpoint);
    // At alpha' = 0.025, 3 against 3 cannot reach the level: 1/20 > 0.025.
    let three = auto(3, seeds("a", 3, 0.6), 2);
    assert_eq!(
        (three.level, three.alpha_effective),
        (StatsLevel::Checkpoint, 0.025)
    );
    // 4 against 4 can: 1/70.
    assert_eq!(auto(4, seeds("a", 4, 0.6), 2).level, StatsLevel::Config);
}

#[test]
fn two_seeds_with_one_model_count_once() {
    let mut arm = seeds("a", 2, 0.6);
    arm[1].model_id = arm[0].model_id.clone();
    let e = auto(5, arm, 1);
    assert_eq!(e.level, StatsLevel::Checkpoint);
    assert!(
        e.notes
            .iter()
            .any(|n| n.contains("ignored its seed") && n.contains("seeds 0 and 1")),
        "{:?}",
        e.notes
    );
}

#[test]
fn a_config_level_test_without_enough_seeds_says_how_many() {
    let set = acc_set(fast().with_level(StatsLevel::Config));
    let champion = seeds("c", 1, 0.5);
    let e = evaluate(
        &set,
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(seeds("a", 3, 0.6)),
        &[],
        1,
    )
    .unwrap();
    match &e.decision {
        Decision::Indeterminate { needs } => {
            assert_eq!(needs.champion_seeds, Some(2));
            assert!(needs.note.as_deref().unwrap().contains("at least 2 seeds"));
        }
        other => panic!("{other:?}"),
    }
    assert!(!e.consumes_look);
}

#[test]
fn under_all_every_target_must_win() {
    let column = |acc: f64, f1: f64| {
        [
            Column::mean("acc", around(acc, N, 0)),
            Column::mean("f1", around(f1, N, 1)),
        ]
    };
    let c = checkpoint(0, "m-c", "fp-c", &column(0.5, 0.5), &Layout::default());
    let a = checkpoint(1, "m-a", "fp-a", &column(0.8, 0.5), &Layout::default());
    let metrics = vec![target("acc", 0.05), target("f1", 0.05)];
    let any = set(metrics.clone(), fast());
    let all = set(metrics, fast().with_target_rule(TargetRule::All));
    let e = run(&any, c.clone(), ArmEvidence::new(vec![a.clone()]), 1);
    assert_eq!(e.decision, Decision::Promote);
    // Holm doubles the smallest p under any, and leaves it under all.
    let p_any = e.metrics[0].p_better_adj.unwrap();
    let e = run(&all, c, ArmEvidence::new(vec![a]), 1);
    assert_ne!(e.decision, Decision::Promote);
    assert_eq!(e.metrics[0].p_better_adj, e.metrics[0].p_better_raw);
    assert_eq!(p_any, 2.0 * e.metrics[0].p_better_raw.unwrap());
}

// ── pairing ─────────────────────────────────────────────────────────

fn table(lines: &[&str]) -> ItemTable {
    let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
    ItemTable::parse_jsonl(text.as_bytes()).unwrap()
}

#[test]
fn clusters_reduce_to_their_weighted_means() {
    let champion = table(&[
        r#"{"cluster":"a","id":"1","scores":{"m":0.0}}"#,
        r#"{"cluster":"a","id":"2","scores":{"m":0.0}}"#,
        r#"{"cluster":"b","id":"3","scores":{"m":0.0}}"#,
    ]);
    let arm = table(&[
        r#"{"cluster":"a","id":"1","scores":{"m":1.0}}"#,
        r#"{"cluster":"a","id":"2","scores":{"m":0.0}}"#,
        r#"{"cluster":"b","id":"3","scores":{"m":0.25}}"#,
    ]);
    let units = pair(&champion, &arm, "m", Direction::Maximize, Aggregate::Mean).unwrap();
    assert!(units.clustered());
    assert_eq!(units.values(), [0.5, 0.25]);
    assert_eq!(units.weights(), [2.0, 1.0]);
    assert_eq!(units.n_items(), 3);
    // The weighted mean of the clusters is the mean over items.
    assert_eq!(units.mean(), 1.25 / 3.0);
    let lower = pair(&champion, &arm, "m", Direction::Minimize, Aggregate::Mean).unwrap();
    assert_eq!(lower.values(), [-0.5, -0.25]);
}

#[test]
fn a_cluster_on_one_side_only_is_not_comparable() {
    let champion = table(&[r#"{"cluster":"a","id":"1","scores":{"m":0.0}}"#]);
    let arm = table(&[r#"{"id":"1","scores":{"m":1.0}}"#]);
    let err = pair(&champion, &arm, "m", Direction::Maximize, Aggregate::Mean).unwrap_err();
    assert_eq!(err.key, "cluster_mismatch");
    assert_eq!(
        (err.champion.as_deref(), err.challenger.as_deref()),
        (Some("a"), Some("none"))
    );
}

#[test]
fn unequal_weights_of_a_weighted_mean_are_not_comparable() {
    // Two tokenizers counted different numbers of predicted tokens.
    let champion = table(&[r#"{"id":"1","scores":{"m":0.5},"weight":10.0}"#]);
    let arm = table(&[r#"{"id":"1","scores":{"m":0.6},"weight":12.0}"#]);
    let err = pair(
        &champion,
        &arm,
        "m",
        Direction::Maximize,
        Aggregate::WeightedMean,
    )
    .unwrap_err();
    assert_eq!(err.key, "weights_differ");
    // A plain mean ignores weights.
    assert!(pair(&champion, &arm, "m", Direction::Maximize, Aggregate::Mean).is_ok());
}

#[test]
fn unequal_weights_stop_a_verdict() {
    let weights = |w: f64| Layout {
        weights: Some(vec![w; N]),
        ..Layout::default()
    };
    let c = checkpoint(
        0,
        "m-c",
        "fp-c",
        &[Column::weighted("nll", around(2.0, N, 0))],
        &weights(10.0),
    );
    let a = checkpoint(
        1,
        "m-a",
        "fp-a",
        &[Column::weighted("nll", around(1.8, N, 0))],
        &weights(11.0),
    );
    let set = set(
        vec![MetricPolicy::new(
            "nll",
            Direction::Minimize,
            MetricRole::Target,
        )],
        fast(),
    );
    let e = run(&set, c, ArmEvidence::new(vec![a]), 1);
    assert_eq!(mismatch_keys(&e), ["weights_differ"]);
}

#[test]
fn bad_policies_are_refused() {
    let arm = || ArmEvidence::new(vec![arm_checkpoint(1, "m-1", 0.2)]);
    let refuse = |set: MetricSet| {
        evaluate(&set, &ChampionEvidence::new(champion()), &arm(), &[], 1).unwrap_err()
    };
    assert!(matches!(
        refuse(acc_set(fast().with_alpha(0.0))),
        StatsError::Policy(_)
    ));
    assert!(matches!(
        refuse(acc_set(fast().with_max_looks(0u32))),
        StatsError::Policy(_)
    ));
    let only_cost = set(
        vec![MetricPolicy::new(
            "t",
            Direction::Minimize,
            MetricRole::Cost,
        )],
        fast(),
    );
    assert!(matches!(refuse(only_cost), StatsError::Policy(_)));
    let err = evaluate(
        &acc_set(fast()),
        &ChampionEvidence::new(champion()),
        &arm(),
        &[],
        0,
    );
    assert!(matches!(err, Err(StatsError::Evidence(_))));
}
