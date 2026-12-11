// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Fixtures shared by the integration tests: checkpoints with per-item scores,
//! built through the public API and the items-file parser.

#![allow(dead_code)]

use std::collections::BTreeMap;

use blut_stats::{ItemTable, SeedEvidence, SeedOutcome};
use blut_types::experiment::{
    Aggregate, Direction, ItemScoresRef, MetricPolicy, MetricRole, MetricScore, MetricSet,
    ScoreProvenance, Scorecard, ScoredSubject, StatsPolicy,
};

/// One metric's item scores, and how the metric aggregates them.
pub struct Column {
    pub metric: &'static str,
    pub scores: Vec<Option<f64>>,
    pub aggregate: Aggregate,
}

impl Column {
    pub fn mean(metric: &'static str, scores: Vec<f64>) -> Self {
        Self {
            metric,
            scores: scores.into_iter().map(Some).collect(),
            aggregate: Aggregate::Mean,
        }
    }

    pub fn weighted(metric: &'static str, scores: Vec<f64>) -> Self {
        Self {
            aggregate: Aggregate::WeightedMean,
            ..Self::mean(metric, scores)
        }
    }

    /// A metric with one value and no items.
    pub fn opaque(metric: &'static str, value: f64) -> Self {
        Self {
            metric,
            scores: vec![Some(value)],
            aggregate: Aggregate::Opaque,
        }
    }
}

/// How the items of a checkpoint are laid out.
#[derive(Clone, Default)]
pub struct Layout {
    pub clusters: Option<Vec<String>>,
    pub weights: Option<Vec<f64>>,
    pub comparability: BTreeMap<String, String>,
    pub suite: Option<String>,
    pub ids_sha256: Option<String>,
}

/// A deterministic wobble in [-0.5, 0.5) for item `i` of stream `k`.
pub fn wobble(i: usize, k: usize) -> f64 {
    (((i * 37 + k * 101 + 13) % 97) as f64 / 97.0) - 0.5
}

/// `n` scores around `level`.
pub fn around(level: f64, n: usize, k: usize) -> Vec<f64> {
    (0..n).map(|i| level + wobble(i, k)).collect()
}

/// A scored checkpoint of `model`, trained by config `fingerprint` with
/// `seed`, with these columns. The items file goes through
/// `ItemTable::parse_jsonl`.
pub fn checkpoint(
    seed: u64,
    model: &str,
    fingerprint: &str,
    columns: &[Column],
    layout: &Layout,
) -> SeedEvidence {
    let n = columns
        .iter()
        .filter(|c| c.aggregate != Aggregate::Opaque)
        .map(|c| c.scores.len())
        .max()
        .unwrap_or(0);
    let ids: Vec<String> = (0..n).map(|i| format!("item-{i:04}")).collect();
    let mut text = String::new();
    for (i, id) in ids.iter().enumerate() {
        let mut line = serde_json::Map::new();
        if let Some(c) = &layout.clusters {
            line.insert("cluster".into(), c[i].clone().into());
        }
        line.insert("id".into(), id.clone().into());
        let scores: serde_json::Map<String, serde_json::Value> = columns
            .iter()
            .filter(|c| c.aggregate != Aggregate::Opaque)
            .map(|c| (c.metric.to_string(), serde_json::json!(c.scores[i])))
            .collect();
        line.insert("scores".into(), scores.into());
        if let Some(w) = &layout.weights {
            line.insert("weight".into(), serde_json::json!(w[i]));
        }
        text.push_str(&serde_json::Value::Object(line).to_string());
        text.push('\n');
    }
    let table = ItemTable::parse_jsonl(text.as_bytes()).expect("items parse");
    let ids_sha = layout
        .ids_sha256
        .clone()
        .unwrap_or_else(|| format!("ids-{n}"));
    let metrics: BTreeMap<String, MetricScore> = columns
        .iter()
        .map(|c| {
            let present: Vec<(f64, f64)> = c
                .scores
                .iter()
                .enumerate()
                .filter_map(|(i, s)| {
                    let w = match (c.aggregate, &layout.weights) {
                        (Aggregate::WeightedMean, Some(w)) => w[i],
                        _ => 1.0,
                    };
                    s.map(|s| (s, w))
                })
                .collect();
            let sw: f64 = present.iter().map(|(_, w)| w).sum();
            let value = present.iter().map(|(s, w)| s * w).sum::<f64>() / sw;
            let mut score = MetricScore::measured(value, present.len() as u64, c.aggregate);
            if c.aggregate != Aggregate::Opaque {
                score = score.with_items(Some(ItemScoresRef::new(
                    format!("sha-{model}"),
                    n as u64,
                    ids_sha.clone(),
                )));
            }
            (c.metric.to_string(), score)
        })
        .collect();
    let subject = ScoredSubject::Trial {
        arm: "arm".into(),
        trial_id: format!("exp.{model}"),
        seed,
        seed_index: 0,
        run_uid: format!("job-{model}"),
        model_id: model.into(),
        config_fingerprint: fingerprint.into(),
    };
    let card = Scorecard::new(
        "exp",
        "default",
        subject,
        layout.suite.clone().unwrap_or_else(|| "suite-1".into()),
        metrics,
        ScoreProvenance::new(format!("eval-{model}"), Vec::new()),
    )
    .with_comparability(layout.comparability.clone());
    let mut e = SeedEvidence::scored(seed, 0, card);
    for c in columns.iter().filter(|c| c.aggregate != Aggregate::Opaque) {
        e = e.with_item_table(c.metric, table.clone());
    }
    e
}

/// A seed with no scorecard, ended as `outcome`.
pub fn unscored(seed: u64, model: &str, fingerprint: &str, outcome: SeedOutcome) -> SeedEvidence {
    SeedEvidence::new(seed, 0, model, fingerprint, outcome)
}

/// Number the seeds of an arm in order.
pub fn numbered(mut seeds: Vec<SeedEvidence>) -> Vec<SeedEvidence> {
    for (i, s) in seeds.iter_mut().enumerate() {
        s.seed_index = i as u32;
    }
    seeds
}

pub fn target(metric: &str, min_effect: f64) -> MetricPolicy {
    MetricPolicy::new(metric, Direction::Maximize, MetricRole::Target)
        .with_min_effect(Some(min_effect))
}

pub fn guardrail(metric: &str, margin: f64) -> MetricPolicy {
    MetricPolicy::new(metric, Direction::Maximize, MetricRole::Guardrail).with_margin(Some(margin))
}

pub fn set(metrics: Vec<MetricPolicy>, stats: StatsPolicy) -> MetricSet {
    MetricSet::new(metrics).with_stats(stats)
}

/// The test settings with 999 resamples.
pub fn fast() -> StatsPolicy {
    StatsPolicy::new().with_resamples(999u32)
}
