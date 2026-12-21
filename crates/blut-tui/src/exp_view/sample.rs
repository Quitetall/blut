// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The built-in sample behind [`super::ExpView::sample`].

use serde_json::{Value, json};

/// 2026-12-01T10:00:00Z.
const T: i64 = 1_796_119_200;

fn id(byte: &str) -> String {
    format!("sha256:{}", byte.repeat(32))
}

struct Verdict<'a> {
    id: &'a str,
    arm: &'a str,
    after: i64,
    decision: &'a str,
    action: &'a str,
    word: &'a str,
    label: &'a str,
}

const BASE: Verdict<'static> = Verdict {
    id: "d0",
    arm: "base",
    after: 500,
    decision: "reported",
    action: "none",
    word: "reported",
    label: "REPORTED",
};

const CONV: Verdict<'static> = Verdict {
    id: "d1",
    arm: "conv",
    after: 600,
    decision: "promote",
    action: "awaiting_approval",
    word: "win",
    label: "WIN, 1 seed",
};

fn verdict(v: &Verdict<'_>) -> Value {
    json!({
        "verdict_id": id(v.id),
        "arm": v.arm,
        "at_unix": T + v.after,
        "level": "checkpoint",
        "decision": v.decision,
        "action": v.action,
        "look": 1,
        "word": v.word,
        "label": v.label,
        "seeds_needed": 5
    })
}

fn summary() -> Value {
    json!({
        "experiment": "digits",
        "tenant": "default",
        "model": "digits",
        "recipe": "train_digits",
        "declared_unix": T,
        "promotion": "approve",
        "level": "auto",
        "arms": 3,
        "live": 2,
        "champion": {
            "pointer": id("a0"),
            "model_hash": id("a0"),
            "arm": "base",
            "seed": 0,
            "since_unix": T + 300,
            "suite_hash": id("5a"),
            "cause": "set",
            "consistent": true
        },
        "last_verdict": verdict(&CONV)
    })
}

pub(super) fn list() -> Value {
    json!({
        "schema": "blut.exp-list/v1",
        "experiments": [
            summary(),
            {
                "experiment": "speech",
                "tenant": "lab",
                "model": "speech",
                "recipe": "train_speech",
                "declared_unix": T - 86_400,
                "promotion": "auto",
                "level": "config",
                "arms": 1,
                "live": 0,
                "paused": true,
                "champion": {
                    "pointer": id("ff"),
                    "model_hash": id("c0"),
                    "cause": "external",
                    "consistent": false,
                    "external": true
                }
            }
        ],
        "withheld_restricted": 0,
        "ledger_malformed": 0,
        "ledger_unknown": 0
    })
}

fn trial(arm: &str, seed: u64, state: &str, job: &str, extra: Value) -> Value {
    let mut t = json!({
        "trial_id": format!("digits.{arm}.s{seed}"),
        "seed": seed,
        "seed_index": seed,
        "revision": 1,
        "job_id": job,
        "state": state
    });
    if let (Some(t), Value::Object(extra)) = (t.as_object_mut(), extra) {
        t.extend(extra);
    }
    t
}

pub(super) fn board() -> Value {
    let scored = |value: f64, elapsed: u64| {
        json!({"role": "eval", "outcome": "completed", "elapsed_ms": elapsed,
               "headline": {"metric": "accuracy", "value": value}})
    };
    json!({
        "schema": "blut.exp-board/v1",
        "generated_unix_ms": (T + 3600) * 1000,
        "experiment": summary(),
        "policy": [
            {"metric": "accuracy", "role": "target", "direction": "maximize", "min_effect": 0.01},
            {"metric": "loss", "role": "guardrail", "direction": "minimize", "margin": 0.05}
        ],
        "arms": [
            {
                "arm": "base",
                "revision": 1,
                "control": true,
                "hypothesis": "the champion's config again",
                "parent": "@champion",
                "config_fingerprint": id("f0"),
                "state": "scored",
                "trials": [
                    trial("base", 0, "scored", "20261201-100100-000000001", scored(0.875, 60_000)),
                    trial("base", 1, "scored", "20261201-100200-000000002", scored(0.8711, 61_000))
                ],
                "verdict": verdict(&BASE)
            },
            {
                "arm": "conv",
                "revision": 1,
                "hypothesis": "a convolution sees the strokes",
                "parent": "@champion",
                "config_fingerprint": id("f1"),
                "state": "running",
                "trials": [
                    trial("conv", 0, "scored", "20261201-100300-000000003", scored(0.9375, 60_000)),
                    trial("conv", 1, "running", "20261201-103000-000000007",
                        json!({"role": "train", "phase": "train", "elapsed_ms": 1_799_000,
                               "host": "gpu-1", "priority": 2, "project": "vision"})),
                    trial("conv", 2, "held", "20261201-103100-000000008",
                        json!({"role": "train", "queue_position": 2, "priority": 2,
                               "held_by": ["presence.cpu", "fair.cap"]}))
                ],
                "verdict": verdict(&CONV),
                "headline": {
                    "word": "win",
                    "line": "WIN, 1 seed  this conv checkpoint beats the champion's: accuracy 0.9375 against 0.8750\nOne seed does not settle the idea.",
                    "next": ["blut exp submit digits conv --seeds 5"]
                }
            },
            {
                "arm": "wide",
                "revision": 1,
                "hypothesis": "twice the width",
                "parent": "@champion",
                "config_fingerprint": id("f2"),
                "state": "killed",
                "trials": [
                    trial("wide", 0, "failed", "20261201-100400-000000004",
                        json!({"role": "train", "outcome": "diverged", "elapsed_ms": 200_000})),
                    trial("wide", 1, "stopped", "20261201-100500-000000005",
                        json!({"role": "train", "outcome": "early_stopped", "elapsed_ms": 90_000}))
                ],
                "reason": "diverged at seed 0"
            }
        ],
        "budget": {
            "gpu_ms_limit": 36_000_000,
            "gpu_ms_spent": 1_760_000,
            "gpu_ms_reserved": 3_600_000,
            "wall_ms_limit": 86_400_000,
            "wall_ms_spent": 1_760_000
        },
        "ledger_malformed": 0,
        "ledger_unknown": 0
    })
}

pub(super) fn verdicts() -> Value {
    let entry = |v: &Verdict<'_>, line: &str| {
        json!({
            "verdict": verdict(v),
            "headline": {"word": v.word, "line": line},
            "champion_model_id": id("a0"),
            "by": "ana"
        })
    };
    json!({
        "schema": "blut.exp-verdicts/v1",
        "experiment": "digits",
        "verdicts": [
            entry(&BASE, "REPORTED  base is a control arm"),
            entry(&CONV, "WIN, 1 seed  this conv checkpoint beats the champion's")
        ],
        "champion_changes": [
            {"at_unix": T + 300, "cause": "set", "to": id("a0"), "arm": "base"}
        ]
    })
}

/// A falling loss and a rising accuracy for one seed; conv's seed 1 is
/// live and halfway.
fn series(side: &str, arm: &str, seed: u64, metric: &str) -> Value {
    let live = arm == "conv" && seed == 1;
    let last = if live { 60 } else { 120 };
    let rate = if arm == "conv" { 0.035 } else { 0.025 } + seed as f64 * 0.002;
    let points: Vec<Value> = (0..=last)
        .step_by(4)
        .map(|step| {
            let decay = (-rate * f64::from(step)).exp();
            let value = if metric == "loss" {
                0.2 + 2.0 * decay
            } else {
                0.95 - 0.85 * decay
            };
            json!({"step": step, "value": value})
        })
        .collect();
    let job = if live {
        "20261201-103000-000000007".to_string()
    } else {
        format!("20261201-0900{seed}0-00000002{seed}")
    };
    let mut s = json!({
        "arm": arm,
        "side": side,
        "trial_id": format!("digits.{arm}.s{seed}"),
        "seed": seed,
        "job_id": job,
        "node": 0,
        "metric": metric,
        "source": if live { "status_log" } else { "lineage" },
        "total_points": points.len(),
        "points": points
    });
    if live {
        s["live"] = json!(true);
    }
    s
}

pub(super) fn curves() -> Value {
    let mut all = Vec::new();
    for metric in ["loss", "accuracy"] {
        for (side, arm) in [("champion", "base"), ("challenger", "conv")] {
            for seed in [0, 1] {
                all.push(series(side, arm, seed, metric));
            }
        }
    }
    json!({
        "schema": "blut.exp-curves/v1",
        "experiment": "digits",
        "arm": "conv",
        "champion_arm": "base",
        "metrics": ["loss", "accuracy"],
        "series": all
    })
}
