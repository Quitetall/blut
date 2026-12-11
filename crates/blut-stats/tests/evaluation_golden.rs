// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `tests/goldens/evaluation_v1.json` is reproduced byte for byte.
//!
//! It records `ALGO` and a set of evaluations that exercise every test path:
//! exact and Monte Carlo, clusters, weights, both levels, guardrails, costs,
//! intervals, sample sizes and a mismatch. Both build-test-lint (Linux) and
//! windows-build run it, so equal bytes on both prove the numbers do not depend
//! on the platform.
//!
//! Changing any number here changes `ALGO`, in a pull request of its own that
//! regenerates this file and EX-score's `exp_verdict_v1.json` (conflict rule
//! 17). Regenerate with `BLUT_STATS_BLESS=1 cargo test -p blut-stats --test
//! evaluation_golden`.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use blut_stats::{ALGO, ArmEvidence, ChampionEvidence, Evaluation, SeedEvidence, evaluate};
use blut_types::experiment::{
    Direction, MetricPolicy, MetricRole, MetricSet, Replication, StatsLevel, StatsPolicy,
};
use common::*;

fn cost(metric: &str) -> MetricPolicy {
    MetricPolicy::new(metric, Direction::Minimize, MetricRole::Cost)
}

/// Accuracy (a target), safety (a guardrail) and time (a cost) on `n` items,
/// shifted by the given gains.
fn three(
    seed: u64,
    model: &str,
    fp: &str,
    n: usize,
    gains: [f64; 3],
    layout: &Layout,
) -> SeedEvidence {
    let k = seed as usize;
    checkpoint(
        seed,
        model,
        fp,
        &[
            Column::mean("acc", around(0.5 + gains[0], n, k)),
            Column::mean("safe", around(0.9 + gains[1], n, k + 1)),
            Column::mean("time", around(3.0 + gains[2], n, k + 2)),
        ],
        layout,
    )
}

fn three_set(stats: StatsPolicy) -> MetricSet {
    set(
        vec![
            target("acc", 0.02).with_unit(Some("points".to_string())),
            guardrail("safe", 0.05),
            cost("time"),
        ],
        stats,
    )
}

fn checkpoint_case(n: usize, gains: [f64; 3], layout: &Layout, stats: StatsPolicy) -> Evaluation {
    let champion = three(0, "m-c", "fp-c", n, [0.0; 3], layout);
    let arm = three(1, "m-a", "fp-a", n, gains, layout);
    evaluate(
        &three_set(stats),
        &ChampionEvidence::new(champion),
        &ArmEvidence::new(vec![arm]),
        &[],
        1,
    )
    .expect("evaluates")
}

fn config_case(n_champion: u64, n_arm: u64, gain: f64, stats: StatsPolicy) -> Evaluation {
    let side = |side: &str, n: u64, gain: f64, offset: u64| -> Vec<SeedEvidence> {
        numbered(
            (0..n)
                .map(|s| {
                    let wobble = 0.03 * common::wobble(s as usize, offset as usize);
                    three(
                        s + offset,
                        &format!("{side}{s}"),
                        &format!("fp-{side}"),
                        10,
                        [gain + wobble, wobble, wobble],
                        &Layout::default(),
                    )
                })
                .collect(),
        )
    };
    let champion = side("c", n_champion, 0.0, 0);
    let arm = side("a", n_arm, gain, 100);
    evaluate(
        &three_set(stats.with_level(StatsLevel::Config)),
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(arm),
        &[],
        1,
    )
    .expect("evaluates")
}

fn cases() -> Vec<(&'static str, Evaluation)> {
    let plain = Layout::default();
    let clustered = Layout {
        clusters: Some((0..80).map(|i| format!("doc-{:02}", i / 2)).collect()),
        ..Layout::default()
    };
    let small_gain = |i: usize| 0.01 + 0.2 * common::wobble(i, 7);
    let weighted = {
        let n = 24;
        let layout = Layout {
            weights: Some((0..n).map(|i| 1.0 + (i % 5) as f64).collect()),
            ..Layout::default()
        };
        let column = |level: f64, k: usize| [Column::weighted("nll", around(level, n, k))];
        let c = checkpoint(0, "m-c", "fp-c", &column(2.0, 0), &layout);
        let a = checkpoint(1, "m-a", "fp-a", &column(1.9, 0), &layout);
        let set = set(
            vec![MetricPolicy::new(
                "nll",
                Direction::Minimize,
                MetricRole::Target,
            )],
            fast(),
        );
        evaluate(
            &set,
            &ChampionEvidence::new(c),
            &ArmEvidence::new(vec![a]),
            &[],
            1,
        )
        .expect("evaluates")
    };
    let noisy = {
        let n = 60;
        let c = checkpoint(
            0,
            "m-c",
            "fp-c",
            &[Column::mean("acc", around(0.5, n, 0))],
            &plain,
        );
        let base = around(0.5, n, 0);
        let scores = base
            .iter()
            .enumerate()
            .map(|(i, x)| x + small_gain(i))
            .collect();
        let a = checkpoint(1, "m-a", "fp-a", &[Column::mean("acc", scores)], &plain);
        let set = set(vec![target("acc", 0.02)], fast());
        evaluate(
            &set,
            &ChampionEvidence::new(c),
            &ArmEvidence::new(vec![a]),
            &[],
            1,
        )
        .expect("evaluates")
    };
    let each_seed = {
        let champion = three(0, "m-c", "fp-c", 40, [0.0; 3], &plain);
        let arm = numbered(vec![
            three(1, "m-a1", "fp-a", 40, [0.1, 0.0, 0.2], &plain),
            three(2, "m-a2", "fp-a", 40, [0.1, 0.0, 0.2], &plain),
        ]);
        evaluate(
            &three_set(fast().with_replication(Replication::EachSeed)),
            &ChampionEvidence::new(champion),
            &ArmEvidence::new(arm).with_family_size(4u32),
            &[],
            1,
        )
        .expect("evaluates")
    };
    let other_suite = {
        let layout = Layout {
            suite: Some("suite-2".into()),
            comparability: BTreeMap::from([("judge".to_string(), "j2".to_string())]),
            ..Layout::default()
        };
        let champion = three(0, "m-c", "fp-c", 12, [0.0; 3], &plain);
        let arm = three(1, "m-a", "fp-a", 12, [0.1, 0.0, 0.0], &layout);
        evaluate(
            &three_set(fast()),
            &ChampionEvidence::new(champion),
            &ArmEvidence::new(vec![arm]),
            &["judge".to_string()],
            1,
        )
        .expect("evaluates")
    };
    vec![
        (
            "checkpoint_exact_12_items",
            checkpoint_case(
                12,
                [0.1, 0.0, -0.5],
                &plain,
                fast().with_min_units_shifted(10u32),
            ),
        ),
        (
            "checkpoint_monte_carlo_production_resamples",
            checkpoint_case(50, [0.1, -0.01, 0.4], &plain, StatsPolicy::new()),
        ),
        (
            "checkpoint_clustered",
            checkpoint_case(80, [0.05, 0.0, 0.0], &clustered, fast()),
        ),
        ("checkpoint_weighted_mean", weighted),
        ("checkpoint_indeterminate_needs_items", noisy),
        ("checkpoint_each_seed_family_of_4", each_seed),
        ("config_exact_4_against_4", config_case(4, 4, 0.2, fast())),
        (
            "config_monte_carlo_13_against_13_with_interval",
            config_case(13, 13, 0.05, fast()),
        ),
        (
            "config_replicate_the_champion",
            config_case(2, 3, 0.01, fast()),
        ),
        ("not_comparable_suite_and_key", other_suite),
    ]
}

fn render() -> String {
    let cases: Vec<serde_json::Value> = cases()
        .into_iter()
        .map(|(name, evaluation)| serde_json::json!({ "case": name, "evaluation": evaluation }))
        .collect();
    let doc = serde_json::json!({ "algo": ALGO, "cases": cases });
    let mut text = serde_json::to_string_pretty(&doc).expect("json");
    text.push('\n');
    text
}

#[test]
fn evaluations_match_the_golden_byte_for_byte() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/evaluation_v1.json");
    let actual = render();
    if std::env::var_os("BLUT_STATS_BLESS").is_some() {
        std::fs::write(&path, &actual).expect("write golden");
    }
    let golden = std::fs::read_to_string(&path)
        .expect("tests/goldens/evaluation_v1.json")
        .replace("\r\n", "\n");
    assert!(
        golden == actual,
        "evaluation_v1.json differs. A change to any number blut-stats returns needs an ALGO \
         bump in its own pull request (conflict rule 17).\n--- actual ---\n{actual}"
    );
}

#[test]
fn the_golden_records_the_algorithm() {
    let doc: serde_json::Value = serde_json::from_str(&render()).unwrap();
    assert_eq!(doc["algo"], ALGO);
    assert_eq!(doc["cases"].as_array().unwrap().len(), 10);
    // Read back: an evaluation is plain data.
    let first: Evaluation = serde_json::from_value(doc["cases"][0]["evaluation"].clone()).unwrap();
    assert_eq!(first.resamples, 999);
}
