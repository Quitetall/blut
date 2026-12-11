// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-FND (BLUT 0.4): the foundation types, ledger and seams of the
//! experiments work (docs/EXPERIMENTS.md §9). Only the public API is used here;
//! seams that are `pub(crate)` are tested beside their code.
//!
//! The goldens pin what later packages and older files rely on: the ledger's
//! lines, the content ids, the arguments of a pinned node, the cache keys of
//! command nodes and the wording of verdicts. There is no bless switch; a
//! mismatch prints the actual text.
//!
//! No test here asserts what a stub returns: the package that writes it
//! replaces it without touching this file.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::exp::{fingerprint::arm_fingerprint, ids, ledger::ExpLedger, marker};
use blut_types::cookbook::{CodeFile, CodeOrigin, CodeSnapshot, NodeArgs};
use blut_types::experiment::*;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel))
        .unwrap_or_else(|e| panic!("read {rel}: {e}"))
        .replace("\r\n", "\n")
}

/// `actual` equals `tests/goldens/<name>`.
fn assert_golden(name: &str, actual: &str) {
    let golden = read(&format!("tests/goldens/{name}"));
    assert!(
        golden == actual,
        "golden {name} differs; fix the change, or update tests/goldens/{name} only if the \
         change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

// ── a hermetic environment ──────────────────────────────────────────

/// One test that reads or changes the process environment at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock and points every BLUT state directory into a temp dir for the
/// test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for name in ["home", "jobs", "data", "work"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("BLUT_NO_CONTAIN", Some(OsStr::new("1")));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some(OsStr::new("")));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &'static str, value: Option<&OsStr>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// `blut <args>` in this process.
async fn blut(args: &[&OsStr]) -> anyhow::Result<()> {
    let argv: Vec<OsString> = std::iter::once(OsString::from("blut"))
        .chain(args.iter().map(|arg| arg.to_os_string()))
        .collect();
    blut::cli::run_from(blut::framework::Registry::new(), argv).await
}

// ── the experiment ledger's lines ───────────────────────────────────

const AT: i64 = 1_796_900_000;

/// The arguments of the node in the appendix of the script-arm design.
fn node_args_json() -> Value {
    json!({
        "v": 1,
        "id": "exp-digits.train",
        "code": "sha256:b7d2e5510c9e",
        "env": "sha256:5e0d7719c3aa",
        "run": ["python", "train_v2.py", "{args}", "--seed", "{seed}", "--out", "{out}"],
        "pythonpath": ["."],
        "args": {"lr": 0.001, "steps": 3000, "width": 128},
        "seed": 0,
        "outputs": {"model": {
            "kind": "exp-digits.model", "path": ".", "loader": "train_v2.py:load_model",
        }},
        "data": [{"path": "data/train.npz", "sha256": "sha256:1f3c88d0e2b4", "bytes": 47_080_930}],
        "gpus": 1,
    })
}

fn champion_ref() -> Value {
    json!({"model_id": "m0", "arm": "champion-0", "seed": 0})
}

fn scorecard_json() -> Value {
    json!({
        "schema": "blut.scorecard/v2", "experiment": "digits", "tenant": "lab/dev",
        "subject": {"trial": {
            "arm": "conv", "trial_id": "digits.conv.s0", "seed": 0, "seed_index": 0,
            "run_uid": "20261210-120000-1", "model_id": "m1", "config_fingerprint": "fp-conv",
        }},
        "suite_hash": "suite-1",
        "comparability": {"blut.eval_code": "code-1", "task_version": "3"},
        "metrics": {
            "accuracy": {
                "value": 0.75, "status": "measured", "n": 4, "aggregate": "mean",
                "items": {
                    "sha256": "items-1", "format": "blut.items/v1", "n_items": 4,
                    "ids_sha256": "ids-1", "cluster_field": "document",
                },
            },
            "perplexity": {"value": 1.5, "status": "measured", "n": 4, "aggregate": "opaque"},
            "loss": {"status": {"non_finite": {"token": "nan"}}, "n": 4, "aggregate": "opaque"},
        },
        "provenance": {"eval_job_id": "20261210-121000-1", "eval_report_hashes": ["r1"]},
    })
}

fn metric_set_json() -> Value {
    json!({
        "metrics": [
            {"metric": "accuracy", "direction": "maximize", "role": "target", "min_effect": 0.002},
            {"metric": "latency", "source": "latency_p95", "direction": "minimize",
             "role": "guardrail", "margin": 0.5, "unit": "ms", "requires": ["host_class"]},
        ],
        "stats": {
            "alpha": 0.05, "guardrail_alpha": 0.05, "power": 0.8, "resamples": 9999,
            "rng_seed": 4_777_287_125_162_283_057_u64, "target_rule": "any", "max_looks": 2,
            "level": "auto", "replication": "first_seed", "generated_family": "cap",
            "min_units_shifted": 30,
        },
    })
}

fn verdict_json() -> Value {
    json!({
        "schema": "blut.exp-verdict/v1", "experiment": "digits", "tenant": "lab/dev",
        "arm": "conv", "config_fingerprint": "fp-conv", "level": "config",
        "champion_model_id": "m0", "champion_scorecards": ["c0", "c1"],
        "challenger_scorecards": ["d0", "d1"], "suite_hash": "suite-1",
        "policy_hash": "policy-1", "algo": "blut.exp.stats/v1",
        "rng_seed": 4_777_287_125_162_283_057_u64, "resamples": 9999, "look": 1,
        "consumes_look": true, "evidence_digest": "evidence-1", "family_size": 1,
        "alpha_effective": 0.025,
        "metrics": [{
            "metric": "accuracy", "role": "target", "direction": "maximize",
            "champion": 0.5, "challenger": 0.75, "delta": 0.25, "improvement": 0.25,
            "ci": {"lo": 0.125, "hi": 0.375, "level": 0.95},
            "p_better_raw": 0.004, "p_better_adj": 0.004, "p_worse_adj": 1.0,
            "p_within_upper": 0.9, "p_within_lower": 0.004, "min_achievable_p": 0.004,
            "method": {"seed_permutation": {"exact": true, "n_champion": 5, "n_challenger": 5}},
            "n_units": 10_000, "outcome": "win", "min_effect": 0.002,
        }],
        "seeds": [
            {"seed": 0, "seed_index": 0, "outcome": "completed", "scorecard_id": "d0"},
            {"seed": 1, "seed_index": 1, "outcome": "completed", "scorecard_id": "d1"},
        ],
        "decision": "promote", "looks_left": 1, "arms_tried": 2,
        "changed": ["data/train.npz"],
    })
}

/// One line per kind, and the arms a script and a second revision make.
fn ledger_json() -> Vec<Value> {
    let line = |kind: &str, body: Value| {
        let mut line = json!({
            "kind": kind, "schema": "blut.exp-ledger/v1", "tenant": "lab/dev",
            "experiment": "digits", "at_unix": AT,
        });
        let fields = line.as_object_mut().unwrap();
        fields.extend(body.as_object().unwrap().clone());
        line
    };
    let mut node_args = node_args_json();
    node_args.as_object_mut().unwrap().remove("seed");
    let me = json!({"kind": "user", "id": "me"});
    vec![
        line(
            "experiment_declared",
            json!({
                "spec_sha256": "spec-1", "spec_dir": "/work/experiments/digits", "recipe": "node",
                "model": "digits", "model_stage": "exp-digits.train", "suite_hash": "suite-1",
                "policy_hash": "policy-1", "metrics": metric_set_json(), "promotion": "approve",
                "approval": "on_enqueue",
                "budget": {"gpu_hours": 12.5, "timeout_factor": 3.0},
                "comparability": ["blut.eval_code"], "project": "digits", "priority": -2,
                "display_curves": ["loss"],
                "suite_pins": {
                    "entry": "score.py:score", "code": "sha256:aa", "pythonpath": ["."],
                    "data": [{"path": "data/test.npz", "sha256": "sha256:bb", "bytes": 1024}],
                    "helper": "cc", "args": {"split": "test"},
                },
                "by": "me",
            }),
        ),
        line("model_claimed", json!({"model": "digits", "by": "me"})),
        line(
            "arm_created",
            json!({
                "arm": "lr-low", "parent": {
                    "reference": "@champion", "model": "m0", "job": "20261210-110000-1",
                    "fingerprint": "fp-0", "champion_seq": 1,
                },
                "overrides": ["+train.warmup=100"], "set": {"train": {"lr": 0.0003}},
                "config_fingerprint": "fp-lr-low", "hypothesis": "a lower rate is steadier",
                "author": {"kind": "agent", "id": "claude", "on_behalf_of": "me"},
                "tags": ["lr"], "seeds": {"list": [0, 1]},
                "generator": {
                    "algo": "tpe", "space_sha": "space-1", "seed": 7, "index": 0,
                    "batch_id": "b1", "batch_size": 4, "history_digest": "h1",
                },
                "spec_sha256": "arm-1",
                "resolved": {
                    "schema": "blut.arm-resolved/v1", "exp": "digits", "arm": "lr-low",
                    "target_id": "train_toy", "args": {"train": {"lr": 0.0003, "warmup": 100}},
                    "fingerprint": "fp-lr-low", "parent": {"reference": "@champion"},
                    "deltas": [
                        {"path": "train.lr", "parent": 0.001, "arm": 0.0003, "origin": "set"},
                        {"path": "train.warmup", "arm": 100, "origin": "override"},
                    ],
                    "unchecked": ["train.extra"], "recipe_schema_sha": "schema-1",
                    "warnings": ["the champion has moved since"],
                },
            }),
        ),
        line(
            "arm_created",
            json!({
                "arm": "conv", "parent": {"reference": "@champion"},
                "config_fingerprint": "fp-conv", "hypothesis": "two conv layers beat one hidden layer",
                "author": me,
                "resolved": {
                    "schema": "blut.arm-resolved/v1", "exp": "digits", "arm": "conv",
                    "target_id": "node", "args": node_args, "fingerprint": "fp-conv",
                    "parent": {"reference": "@champion"},
                    "target": {
                        "recipe": "node", "model_stage": "exp-digits.train",
                        "trial": {"seed_arg": "seed"},
                        "needs": {
                            "cpu_millis": 0, "ram_bytes": 0,
                            "gpu": {"count": 1, "min_vram_mib": 1024}, "io": null, "pools": {},
                        },
                        "code": "sha256:b7d2e5510c9e", "env": "sha256:5e0d7719c3aa",
                        "loader": "train_v2.py:load_model",
                        "decl": {
                            "id": "train",
                            "run": ["python", "train_v2.py", "{args}", "--out", "{out}"],
                            "args": {"lr": {"type": "float", "default": 0.001}},
                            "out": {"model": {"kind": "exp-digits.model", "path": "."}},
                            "needs": "gpu=1,vram=1G",
                        },
                        "uses_seed": false,
                    },
                },
            }),
        ),
        line(
            "arm_created",
            json!({
                "arm": "conv", "revision": 2, "control": true, "parent": {"reference": "defaults"},
                "config_fingerprint": "fp-conv-2", "hypothesis": "the same, without the crash",
                "author": me,
                "resolved": {
                    "schema": "blut.arm-resolved/v1", "exp": "digits", "arm": "conv",
                    "target_id": "node", "args": {}, "fingerprint": "fp-conv-2",
                    "parent": {"reference": "defaults"},
                },
            }),
        ),
        line(
            "arm_disposition",
            json!({
                "arm": "lr-low", "state": "rejected", "reason": "no gain", "by": "me",
                "reference": "verdict-1",
            }),
        ),
        line(
            "trial_queued",
            json!({
                "arm": "conv", "trial_id": "digits.conv.s0", "seed": 0, "seed_index": 0,
                "purpose": "challenger", "champion": champion_ref(), "pins_digest": "pins-1",
                "config_fingerprint": "fp-conv", "projected_gpu_ms": 18_000, "approval": "pending",
                "rerun_reason": "the disk was full", "suite_hash": "suite-1",
                "preflight_skipped": "me",
            }),
        ),
        line(
            "trial_approved",
            json!({"trial_id": "digits.conv.s0", "by": "me"}),
        ),
        line(
            "trial_started",
            json!({
                "trial_id": "digits.conv.s0", "attempt": 1, "job_id": "20261210-120000-1",
                "role": "train", "unit": "blut-trial-digits-conv.s0.service", "host": "box",
                "reserved_gpu_ms": 18_000, "ceiling_ms": 3_600_000,
                "early_stop_disabled": "the champion has no curve",
            }),
        ),
        line(
            "trial_ended",
            json!({
                "trial_id": "digits.conv.s0", "attempt": 1, "job_id": "20261210-120000-1",
                "role": "train", "outcome": "early_stopped", "gpu_ms": 9_000, "wall_ms": 9_500,
                "stop": {"metric": "loss", "step": 1200, "score": 0.5, "reference": 0.25,
                         "rule": "margin"},
                "scorecard_id": "d0",
                "findings": [{
                    "code": "run.gpu_idle", "level": "warn", "title": "GPU use stayed under 25%",
                    "detail": "mean 18%", "fix": "check the data loader",
                }],
                "measured": {
                    "vram_peak_mib": 704, "ram_peak_mib": 1800, "first_step_ms": 5900,
                    "step_ms_p50": 2.5, "steps_seen": 1200, "gpu_util_mean": 18.0, "wall_ms": 9_500,
                },
            }),
        ),
        line(
            "trial_refused",
            json!({
                "trial_id": "digits.conv.s1",
                "reason": {"budget": {"projected_gpu_ms": 18_000, "remaining_gpu_ms": 5_000}},
            }),
        ),
        line(
            "scorecard_recorded",
            json!({
                "scorecard_id": "d0", "scorecard": scorecard_json(),
            }),
        ),
        line(
            "verdict_recorded",
            json!({
                "verdict_id": "verdict-2", "verdict": verdict_json(),
                "action": "awaiting_approval", "by": "blut",
            }),
        ),
        line(
            "champion_changed",
            json!({
                "model": "digits", "alias": "champion", "cause": "promote", "from": champion_ref(),
                "to": {"model_id": "m1", "arm": "conv", "seed": 0},
                "pins": {
                    "suite_hash": "suite-1", "policy_hash": "policy-1", "scorecard_ids": ["d0"],
                    "config_fingerprint": "fp-conv", "arm": "conv", "seed": 0,
                    "comparability": {"blut.eval_code": "code-1"},
                },
                "verdict_id": "verdict-2", "policy": "approve",
                "decider": {"approved": {"actor": "me", "reason": "clear win"}},
                "registry_seq": 12,
            }),
        ),
        line(
            "experiment_state",
            json!({"state": "paused", "arm": "conv", "by": "me"}),
        ),
        line(
            "tracker_linked",
            json!({
                "run_uid": "20261210-120000-1~a2", "root_run_uid": "20261210-120000-1",
                "sink": "lab", "sink_kind": "mlflow", "external_id": "abc",
                "url": "https://mlflow.example/abc",
            }),
        ),
        line(
            "preflight_recorded",
            json!({
                "by": "me", "arm": "conv", "config_fingerprint": "fp-conv", "suite_hash": "suite-1",
                "outcome": {"partial": {"unchecked": ["scoring"]}},
                "findings": [{"code": "smoke.cap", "level": "note", "title": "stopped at the cap"}],
                "measured": {"wall_ms": 8_900},
                "estimate": {"wall_ms": 16_000, "steps": 3000, "basis": "first step + steps x time"},
                "vram_mib_filled": 810, "job_ids": ["20261210-115900-1"], "host": "box",
                "gpu_ms": 8_900,
            }),
        ),
    ]
}

#[test]
fn every_ledger_kind_matches_the_golden_and_reads_back() {
    let records: Vec<ExpRecord> = ledger_json()
        .into_iter()
        .map(|value| {
            serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{e}: {value}"))
        })
        .collect();
    // Nothing of a fixture is dropped on the way in.
    for (record, value) in records.iter().zip(ledger_json()) {
        assert_eq!(serde_json::to_value(record).unwrap(), value);
    }

    let kinds: BTreeSet<&str> = records.iter().map(ExpRecord::kind_name).collect();
    let known: BTreeSet<&str> = ExpRecord::KNOWN_KINDS.iter().copied().collect();
    assert_eq!(kinds, known, "the golden has a line for every kind");
    for (record, value) in records.iter().zip(ledger_json()) {
        assert_eq!(value["kind"], record.kind_name());
        assert_eq!((record.tenant(), record.at_unix()), ("lab/dev", AT));
        assert_eq!(record.experiment(), Some("digits"));
    }

    let lines: String = records
        .iter()
        .map(|record| serde_json::to_string(record).unwrap() + "\n")
        .collect();
    assert_golden("exp_ledger_v1.jsonl", &lines);

    let dir = tempfile::tempdir().unwrap();
    let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
    for record in &records {
        ledger.append(record).unwrap();
    }
    assert_eq!(std::fs::read_to_string(ledger.path()).unwrap(), lines);
    let read = ledger.read().unwrap();
    assert_eq!(read.records, records);
    assert_eq!((read.malformed, read.unknown), (0, 0));
}

#[test]
fn a_tracker_link_may_belong_to_no_experiment() {
    let link = TrackerLinked::new("default", AT, "job-1", "lab", "mlflow", "abc");
    assert_eq!(link.root_run_uid, "job-1");
    let record = ExpRecord::from(link);
    assert_eq!(record.experiment(), None);
    let line = serde_json::to_string(&record).unwrap();
    assert!(!line.contains("\"experiment\""), "{line}");
}

#[test]
fn a_later_kind_is_unknown_and_a_cut_line_is_malformed() {
    let dir = tempfile::tempdir().unwrap();
    let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
    ledger
        .append(&ModelClaimed::new("default", "digits", AT, "digits", "me").into())
        .unwrap();
    let mut text = std::fs::read_to_string(ledger.path()).unwrap();
    let cut = text[..text.len() / 2].to_string();
    text.push_str("{\"kind\":\"from_the_future\",\"tenant\":\"default\"}\n");
    text.push_str(&cut);
    text.push('\n');
    std::fs::write(ledger.path(), text).unwrap();
    let read = ledger.read().unwrap();
    assert_eq!(
        (read.records.len(), read.unknown, read.malformed),
        (1, 1, 1)
    );
}

// ── the run ledger, as an older binary reads it ─────────────────────

/// The fields of `run_started` in 0.3.0. Like every record, it ignores fields
/// it does not know.
#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Record03 {
    RunStarted {
        schema: String,
        run_uid: String,
        recipe: String,
        #[serde(default)]
        tenant: String,
        #[serde(default)]
        experiment: Option<String>,
        #[serde(default)]
        seed: Option<i64>,
        identity: blut::run_ledger::RunIdentity,
    },
}

#[test]
fn a_run_started_with_every_new_field_still_reads_as_0_3() {
    use blut::run_ledger::{DatasetPin, Intent, Record, RunIdentity};
    let identity = RunIdentity {
        blut_job_id: "job-1".into(),
        ..RunIdentity::default()
    };
    let mut record =
        Record::run_started("job-1~a2", "toy", Intent::Campaign, AT, "lab/dev", identity);
    let bare = serde_json::to_value(&record).unwrap();
    let new_fields = [
        "arm",
        "trial",
        "parent_run_uid",
        "attempt",
        "datasets",
        "code_identity",
        "host",
        "track",
    ];
    for field in new_fields {
        assert!(bare.get(field).is_none(), "{field} is left out when unset");
    }
    if let Record::RunStarted {
        experiment,
        seed,
        arm,
        trial,
        parent_run_uid,
        attempt,
        datasets,
        code_identity,
        host,
        track,
        ..
    } = &mut record
    {
        *experiment = Some("digits".into());
        *seed = Some(3);
        *arm = Some("conv".into());
        *trial = Some("digits.conv.s3".into());
        *parent_run_uid = Some("job-1".into());
        *attempt = Some(2);
        *datasets = vec![DatasetPin::new("dataset://d@v1", "d", "v1", "aa")];
        *code_identity = Some("bb".into());
        *host = Some("box".into());
        *track = Some(TrackHints::new().with_project("p".to_string()));
    }
    let line = serde_json::to_string(&record).unwrap();
    for field in new_fields {
        assert!(line.contains(&format!("\"{field}\":")), "{field}: {line}");
    }
    let Record03::RunStarted {
        schema,
        run_uid,
        recipe,
        tenant,
        experiment,
        seed,
        identity,
    } = serde_json::from_str(&line).expect("0.3 reads the line");
    assert_eq!(schema, "blut.run-ledger/v1");
    assert_eq!((run_uid.as_str(), recipe.as_str()), ("job-1~a2", "toy"));
    assert_eq!(
        (tenant.as_str(), experiment.as_deref()),
        ("lab/dev", Some("digits"))
    );
    assert_eq!((seed, identity.blut_job_id.as_str()), (Some(3), "job-1"));
    assert_eq!(serde_json::from_str::<Record>(&line).unwrap(), record);
}

// ── content ids and fingerprints ────────────────────────────────────

fn scorecard() -> Scorecard {
    serde_json::from_value(scorecard_json()).unwrap()
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(ToString::to_string).collect()
}

#[test]
fn content_ids_match_golden() {
    let card = scorecard();
    let key = ids::scorecard_key(&card);
    assert_eq!(
        (key.experiment.as_str(), key.tenant.as_str()),
        ("digits", "lab/dev")
    );
    assert_eq!(
        (key.suite_hash.as_str(), key.model_id.as_str()),
        ("suite-1", "m1")
    );
    let metrics: MetricSet = serde_json::from_value(metric_set_json()).unwrap();
    let verdict: ExpVerdict = serde_json::from_value(verdict_json()).unwrap();
    let pins = ChampionPins::new("suite-1", "fp-0").with_seed(0u64);
    let seeds = [(0, TrialOutcome::Completed), (1, TrialOutcome::Diverged)];
    let node_args = node_args_json();
    let mut actual = String::new();
    for (name, id) in [
        (
            "arm_fingerprint",
            arm_fingerprint(
                "train_toy",
                &json!({"train": {"lr": 0.001, "seed": 3}, "run": "a-s3"}),
                &strings(&["train.seed", "run"]),
            ),
        ),
        (
            "arm_fingerprint_node",
            arm_fingerprint("node", &node_args, &strings(&["seed"])),
        ),
        ("scorecard_id", ids::scorecard_id(&card)),
        ("verdict_id", ids::verdict_id(&verdict)),
        (
            "evidence_digest",
            ids::evidence_digest(&strings(&["c0", "c1"]), &strings(&["d0", "d1"]), &seeds),
        ),
        (
            "suite_hash",
            ids::suite_hash(&json!({"recipe": "eval_toy", "args": {"n": 4}})),
        ),
        ("policy_hash", ids::policy_hash(&metrics)),
        ("pins_digest", ids::pins_digest(&pins)),
        ("comparability_digest", key.comparability_digest.clone()),
    ] {
        assert!(
            id.len() == 64
                && id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "{name}: {id}"
        );
        writeln!(actual, "{name} {id}").unwrap();
    }
    assert_golden("exp_ids_v1.txt", &actual);
}

#[test]
fn a_fingerprint_ignores_key_order_and_the_trial_keys() {
    let keys = strings(&["train.seed", "run_name"]);
    let print =
        |text: &str| arm_fingerprint("toy", &serde_json::from_str::<Value>(text).unwrap(), &keys);
    let base = print(r#"{"train": {"lr": 0.1, "seed": 0}, "run_name": "a-s0", "n": 2}"#);
    let replicate = print(r#"{"n": 2, "run_name": "a-s1", "train": {"seed": 1, "lr": 0.1}}"#);
    assert_eq!(base, replicate);
    for other in [
        r#"{"train": {"lr": 0.2, "seed": 0}, "run_name": "a-s0", "n": 2}"#,
        r#"{"train": {"lr": 0.1, "seed": 0}, "run_name": "a-s0", "n": 2, "seed": 0}"#,
        r#"{"train": {"lr": 0.1, "seed": 0}, "run_name": "a-s0"}"#,
    ] {
        assert_ne!(base, print(other), "{other}");
    }
    let args = json!({"train": {"lr": 0.1}, "n": 2});
    assert_ne!(
        arm_fingerprint("toy", &args, &keys),
        arm_fingerprint("toy2", &args, &keys)
    );
}

/// D13: an id names a measurement, not the job or the trial that made it.
#[test]
fn a_scorecard_id_covers_the_measurement_and_nothing_else() {
    let base = scorecard();
    let id = ids::scorecard_id(&base);
    let changed = |pointer: &str, value: Value| {
        let mut card = scorecard_json();
        *card.pointer_mut(pointer).expect(pointer) = value;
        ids::scorecard_id(&serde_json::from_value(card).unwrap())
    };
    for (pointer, value) in [
        ("/provenance/eval_job_id", json!("another")),
        ("/provenance/eval_report_hashes", json!(["r2"])),
        ("/subject/trial/arm", json!("other")),
        ("/subject/trial/trial_id", json!("digits.other.s9")),
        ("/subject/trial/seed", json!(9)),
        ("/subject/trial/run_uid", json!("another")),
    ] {
        assert_eq!(changed(pointer, value), id, "{pointer} is not covered");
    }
    let as_champion: Scorecard = {
        let mut card = scorecard_json();
        card["subject"] = json!({"champion": {"model_id": "m1"}});
        serde_json::from_value(card).unwrap()
    };
    assert_eq!(ids::scorecard_id(&as_champion), id, "whoever asked for it");
    for (pointer, value) in [
        ("/experiment", json!("other")),
        ("/tenant", json!("other")),
        ("/subject/trial/model_id", json!("m2")),
        ("/suite_hash", json!("suite-2")),
        ("/comparability/task_version", json!("4")),
        ("/metrics/accuracy/value", json!(0.5)),
        ("/metrics/accuracy/items/sha256", json!("items-2")),
    ] {
        assert_ne!(changed(pointer, value), id, "{pointer} is covered");
    }
}

#[test]
fn an_evidence_digest_ignores_the_order_of_its_parts() {
    use TrialOutcome::{Completed, Diverged};
    let digest = |champion: &[&str], challenger: &[&str], seeds: &[(u64, TrialOutcome)]| {
        ids::evidence_digest(&strings(champion), &strings(challenger), seeds)
    };
    let base = digest(&["a", "b"], &["c", "d"], &[(0, Completed), (1, Diverged)]);
    assert_eq!(
        base,
        digest(&["b", "a"], &["d", "c"], &[(1, Diverged), (0, Completed)])
    );
    for other in [
        digest(&["c", "d"], &["a", "b"], &[(0, Completed), (1, Diverged)]),
        digest(&["a", "b"], &["c", "d"], &[(0, Diverged), (1, Completed)]),
        digest(&["a", "b"], &["c", "d"], &[(0, Completed)]),
        digest(&["a"], &["b", "c", "d"], &[(0, Completed), (1, Diverged)]),
    ] {
        assert_ne!(base, other);
    }
}

// ── a pinned node ───────────────────────────────────────────────────

/// Every plan stores these arguments and every cache key covers them, so their
/// JSON is frozen.
#[test]
fn node_args_match_golden_and_their_fingerprint_covers_the_config() {
    let args: NodeArgs = serde_json::from_value(node_args_json()).unwrap();
    let text = serde_json::to_string(&args).unwrap() + "\n";
    assert_golden("node_args_v1.json", &text);
    let back: NodeArgs = serde_json::from_str(&read("tests/goldens/node_args_v1.json")).unwrap();
    assert_eq!(serde_json::to_string(&back).unwrap() + "\n", text);

    let print = |args: &Value| arm_fingerprint("node", args, &strings(&["seed"]));
    let base = print(&node_args_json());
    let changed = |pointer: &str, value: Value| {
        let mut args = node_args_json();
        *args.pointer_mut(pointer).expect(pointer) = value;
        print(&args)
    };
    assert_eq!(
        changed("/seed", json!(4)),
        base,
        "the seed is not the config"
    );
    for (pointer, value) in [
        ("/code", json!("sha256:00")),
        ("/env", json!("sha256:00")),
        ("/data/0/sha256", json!("sha256:00")),
        ("/args/lr", json!(0.002)),
        ("/pythonpath", json!([".", "src"])),
        ("/run/1", json!("train.py")),
        ("/gpus", json!(2)),
    ] {
        assert_ne!(changed(pointer, value), base, "{pointer}");
    }
}

/// The snapshot ids use the canonical JSON that the cache keys use.
#[test]
fn a_code_snapshot_id_is_the_digest_of_the_engine_s_canonical_json() {
    use sha2::Digest as _;
    let files = vec![
        CodeFile::new("a.py", 0o644, 3, "aa"),
        CodeFile::new("b/é.py", 0o755, 5, "bb").with_link("a.py".to_string()),
    ];
    let canonical = blut::framework::cache::CacheHandle::canonical_json_bytes(&json!(files));
    let digest = sha2::Sha256::digest(canonical);
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let snapshot = CodeSnapshot::new(files).with_origin(CodeOrigin::new("/somewhere"));
    assert_eq!(snapshot.id, format!("sha256:{hex}"));
}

#[test]
fn the_model_is_where_blut_node_json_says() {
    use blut::commands::node::output::{model_path, read_output_file};
    let dir = tempfile::tempdir().unwrap();
    let location = dir.path();
    assert!(read_output_file(location).unwrap().is_none());
    assert_eq!(
        model_path(location).unwrap(),
        location,
        "a recipe's checkpoint"
    );
    let file = location.join("model.gguf");
    std::fs::write(&file, b"gguf").unwrap();
    assert_eq!(
        model_path(&file).unwrap(),
        file,
        "a checkpoint that is a file"
    );

    let describe = |primary: Value, path: &str| {
        let body = json!({
            "schema": "blut.node-output/v1", "node": "exp-digits.train", "code": "sha256:00",
            "pythonpath": ["."], "primary": primary,
            "outputs": {"model": {
                "kind": "exp-digits.model", "path": path, "loader": "train.py:load_model",
            }},
        });
        std::fs::write(location.join("blut-node.json"), body.to_string()).unwrap();
        model_path(location)
    };
    assert_eq!(describe(json!("model"), ".").unwrap(), location);
    assert_eq!(
        describe(json!("model"), "out/best.pt").unwrap(),
        location.join("out").join("best.pt")
    );
    assert!(describe(json!("model"), "../elsewhere").is_err());
    assert!(describe(json!("model"), "/etc").is_err());
    assert!(describe(json!("other"), ".").is_err(), "no such output");
    assert!(describe(json!(null), ".").is_err(), "none is the model");
    std::fs::write(location.join("blut-node.json"), "{").unwrap();
    assert!(model_path(location).is_err(), "an unreadable description");
}

#[test]
fn the_installed_cookbooks_are_read_from_the_configured_file() {
    let sandbox = Sandbox::new();
    let file = sandbox.path().join("cookbooks.json");
    let installed = blut::cookbooks::install::read_installed;
    assert!(installed().unwrap().entries.is_empty());
    std::fs::write(&file, "not json").unwrap();
    assert!(installed().is_err());
}

// ── the trial marker ────────────────────────────────────────────────

#[test]
fn a_trial_marker_round_trips_and_a_foreign_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(marker::read_trial_marker(dir.path()).unwrap(), None);
    let subject = ScoredSubject::Trial {
        arm: "conv".into(),
        trial_id: "digits.conv.s3".into(),
        seed: 3,
        seed_index: 1,
        run_uid: "job-1".into(),
        model_id: "m1".into(),
        config_fingerprint: "fp".into(),
    };
    let written = TrialMarker::new(
        "digits",
        "lab/dev",
        "conv",
        3,
        1,
        TrialRole::Eval,
        TrialPurpose::Challenger,
    )
    .with_trial_attempt(2u32)
    .with_subject(subject)
    .with_champion(ChampionRef::new("m0"))
    .with_config_fingerprint("fp")
    .with_model_node(1);
    assert_eq!(written.trial_id, "digits.conv.s3");
    marker::write_trial_marker(dir.path(), &written).unwrap();
    assert_eq!(
        marker::read_trial_marker(dir.path()).unwrap(),
        Some(written.clone())
    );
    // Overwriting is atomic and leaves nothing beside the file.
    marker::write_trial_marker(dir.path(), &written).unwrap();
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

    let file = dir.path().join(marker::TRIAL_MARKER_FILE);
    let foreign = std::fs::read_to_string(&file)
        .unwrap()
        .replace("blut.exp.trial/v1", "blut.exp.trial/v9");
    std::fs::write(&file, foreign).unwrap();
    assert!(marker::read_trial_marker(dir.path()).is_err());
}

// ── read-only stores ────────────────────────────────────────────────

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// A store loaded from one of GOLD's 0.3 dumps.
fn store(dir: &Path, dump: &str) -> PathBuf {
    let path = dir.join("store.db");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch(&read(&format!("tests/fixtures/stores/{dump}")))
        .unwrap();
    path
}

#[test]
fn opening_a_store_for_reading_neither_creates_nor_migrates_it() {
    use blut::lineage_db::LineageDb;
    use blut::model_registry;
    let dir = tempfile::tempdir().unwrap();
    let absent = dir.path().join("absent.db");
    assert!(LineageDb::open_read_only_at(&absent).unwrap().is_none());
    assert!(model_registry::open_read_only(&absent).unwrap().is_none());
    assert_eq!(names(dir.path()), Vec::<String>::new());

    let lineage = store(dir.path(), "lineage_v5.sql");
    let before = std::fs::read(&lineage).unwrap();
    let db = LineageDb::open_read_only_at(&lineage).unwrap().unwrap();
    assert_eq!(db.run_count().unwrap(), 1);
    assert_eq!(
        db.metric_series_node("gold-job", 1, "loss").unwrap(),
        [(1, 1.25)]
    );
    drop(db);
    assert_eq!(std::fs::read(&lineage).unwrap(), before);

    let conn = rusqlite::Connection::open(&lineage).unwrap();
    conn.pragma_update(None, "user_version", 99).unwrap();
    drop(conn);
    let error = LineageDb::open_read_only_at(&lineage).err().expect("newer");
    assert!(
        error.to_string().contains("newer than this binary"),
        "{error}"
    );

    std::fs::remove_file(&lineage).unwrap();
    let registry = store(dir.path(), "registry_v03.sql");
    let before = std::fs::read(&registry).unwrap();
    let conn = model_registry::open_read_only(&registry).unwrap().unwrap();
    let pointer =
        model_registry::resolve_pointer(&conn, "default", "gold-model", "candidate").unwrap();
    assert_eq!(pointer.as_deref(), Some("1".repeat(64).as_str()));
    assert!(
        conn.execute("DELETE FROM model_pointer_history", [])
            .is_err(),
        "it cannot be written to"
    );
    drop(conn);
    assert_eq!(std::fs::read(&registry).unwrap(), before);
}

#[test]
fn a_metric_series_can_be_read_per_node() {
    use blut::lineage_db::{LineageDb, MetricRow};
    let dir = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
    let row = |node_idx: i64, step: i64, value: f64| MetricRow {
        job_id: "job-1".into(),
        node_idx,
        step,
        metric: "loss".into(),
        value,
        wall_unix: None,
    };
    db.record_metrics(&[
        row(0, 1, 5.0),
        row(1, 1, 1.0),
        row(1, 2, 0.5),
        row(1, -1, 0.5),
    ])
    .unwrap();
    let series = |node| db.metric_series_node("job-1", node, "loss").unwrap();
    assert_eq!(series(0), [(1, 5.0)]);
    assert_eq!(series(1), [(1, 1.0), (2, 0.5)], "without the headline row");
    assert_eq!(series(2), []);
    assert_eq!(db.metric_series("job-1", "loss").unwrap().len(), 3);
}

#[test]
fn metrics_fold_from_a_job_directory_as_from_a_job_id() {
    use blut::framework::lineage::{fold_metrics, fold_metrics_at};
    let sandbox = Sandbox::new();
    let jobs = sandbox.path().join("jobs");
    let job = jobs.join("20261210-120000-000000001");
    assert!(fold_metrics_at(&job).unwrap().is_empty());
    assert!(!job.exists(), "looking creates nothing");

    std::fs::create_dir(&job).unwrap();
    let step = |node: u32, update: Value| {
        json!({"kind": "stage_step", "node_idx": node, "stage_name": "train", "update": update})
            .to_string()
            + "\n"
    };
    let log: String = [
        step(
            0,
            json!({"step": 10, "total": 3000, "loss": 0.5, "epoch": 1}),
        ),
        step(0, json!({"epoch": 2, "loss": 0.25})),
        step(1, json!({"loss": 4.0})),
        step(1, json!({"loss": 3.0, "note": "text"})),
        step(0, json!({"kind": "gpu_gauge", "gpu_util": 80.0})),
    ]
    .concat();
    std::fs::write(job.join("status.jsonl"), log).unwrap();
    let key = |rows: Vec<blut::lineage_db::MetricRow>| -> Vec<(String, i64, i64, String, f64)> {
        rows.into_iter()
            .map(|r| (r.job_id, r.node_idx, r.step, r.metric, r.value))
            .collect()
    };
    let rows = key(fold_metrics_at(&job).unwrap());
    let id = "20261210-120000-000000001".to_string();
    let loss = |node, step, value| (id.clone(), node, step, "loss".to_string(), value);
    assert_eq!(
        rows,
        [
            loss(0, 10, 0.5),
            loss(0, 2, 0.25),
            loss(1, 1, 4.0),
            loss(1, 2, 3.0),
            loss(0, -1, 0.25),
            loss(1, -1, 3.0),
        ],
        "`step`, `epoch` and `total` are coordinates"
    );
    assert_eq!(key(fold_metrics(&id).unwrap()), rows);
}

#[test]
fn a_queue_snapshot_can_leave_the_duration_history_alone() {
    use blut::broker::history;
    use blut::queue::{SnapshotOptions, snapshot_with};
    fn copy_tree(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), &target).unwrap();
            }
        }
    }
    let sandbox = Sandbox::new();
    let fixtures = root().join("tests/fixtures/queue");
    copy_tree(&fixtures.join("jobs"), &sandbox.path().join("jobs"));
    let dir = sandbox.path().join("admission").join(history::HISTORY_DIR);
    let file = dir.join(history::DURATIONS_FILE);
    let options = || SnapshotOptions::new().with_all(true);

    // With no history at all, none is made.
    let snap = snapshot_with(options().without_history_ingest()).unwrap();
    assert!(!snap.jobs.is_empty());
    assert!(!dir.exists(), "{}", dir.display());

    // An existing one is read and not added to.
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&file, "{\"not\":\"a sample\"}\n").unwrap();
    let state = |file: &Path| {
        let modified = std::fs::metadata(file).unwrap().modified().unwrap();
        (std::fs::read(file).unwrap(), modified)
    };
    let before = state(&file);
    snapshot_with(options().without_history_ingest()).unwrap();
    assert_eq!(state(&file), before);
    assert_eq!(names(&dir), [history::DURATIONS_FILE]);

    // The same snapshot without the option does add the finished jobs, so the
    // fixture has something to add.
    snapshot_with(options()).unwrap();
    assert!(state(&file).0.len() > before.0.len());
}

// ── command nodes ───────────────────────────────────────────────────

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_node_that_asks_gets_a_checkpoint_directory() {
    let sandbox = Sandbox::new();
    let work = sandbox.path().join("work");
    let script = work.join("show.sh");
    std::fs::write(
        &script,
        "printf '%s %s' \"${BLUT_CHECKPOINT_DIR-unset}\" \"${BLUT_RESUME-unset}\" > \"$1\"\n",
    )
    .unwrap();
    let dag = work.join("dag.toml");
    std::fs::write(
        &dag,
        r#"
version = 1

[defaults]
checkpoint = true

[[node]]
id = "with"
run = ["sh", "show.sh", "with.txt"]

[[node]]
id = "without"
checkpoint = false
run = ["sh", "show.sh", "without.txt"]
"#,
    )
    .unwrap();
    blut(&[OsStr::new("run"), dag.as_os_str()]).await.unwrap();
    let shown = |name: &str| std::fs::read_to_string(work.join(name)).unwrap();
    let with = shown("with.txt");
    let (slot, resume) = with.rsplit_once(' ').unwrap();
    assert!(Path::new(slot).is_absolute(), "{with}");
    assert_eq!(resume, "0", "a first attempt starts fresh");
    assert_eq!(shown("without.txt"), "unset unset");
}

#[cfg(unix)]
#[test]
fn a_node_without_the_checkpoint_key_serializes_as_before() {
    let lower = |line: &str| {
        let text = format!("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n{line}");
        blut::commands::dag_file::lower_toml(&text, Path::new("/w"))
            .unwrap()
            .nodes[0]
            .args
            .to_string()
    };
    let before = r#"{"argv":["true"],"cwd":"/w","node_id":"a"}"#;
    assert_eq!(lower(""), before);
    assert_eq!(lower("checkpoint = false"), before);
    assert!(lower("checkpoint = true").contains("\"checkpoint\":true"));
}

/// The engine says which run a process belongs to. A plan cannot say otherwise.
#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn a_spec_cannot_replace_the_engine_s_run_variables() {
    use blut::commands::spec::CommandSpec;
    use blut::commands::stage::CommandStage;
    use blut::framework::{CompiledPlan, ExecCtx, StageDyn, execute_plan};
    let pairs =
        |pairs: [(&str, &str); 2]| pairs.map(|(name, value)| (name.to_string(), value.to_string()));
    let sandbox = Sandbox::new();
    let work = sandbox.path().join("work");
    let spec = CommandSpec::from_shell(
        "a",
        "printf '%s %s %s' \"$BLUT_RUN_UID\" \"$BLUT_JOB_ID\" \"$MINE\" > env.txt",
        &work,
    )
    .with_env(pairs([("BLUT_RUN_UID", "spec"), ("MINE", "spec")]).into());
    let stage: std::sync::Arc<dyn StageDyn> = std::sync::Arc::new(CommandStage);
    let node = (stage, serde_json::to_value(&spec).unwrap());
    let plan = CompiledPlan::from_erased_graph("env", Value::Null, vec![node], vec![]).unwrap();
    let job = sandbox.path().join("jobs").join("job-1");
    std::fs::create_dir(&job).unwrap();
    let engine = pairs([("BLUT_RUN_UID", "engine"), ("BLUT_JOB_ID", "job-1")]);
    execute_plan(plan, ExecCtx::new(job).with_run_env(engine.into()))
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(work.join("env.txt")).unwrap(),
        "engine job-1 spec"
    );
}

// ── what a cookbook supplies ────────────────────────────────────────

struct Suites(&'static str);

impl blut::framework::Cookbook for Suites {
    fn name(&self) -> &'static str {
        self.0
    }
    fn recipes(&self) -> &'static [&'static blut::recipes::recipe::RecipeDef] {
        &[]
    }
    fn eval_suites(&self) -> Vec<SuiteDef> {
        let suite = SuiteSpec::from_recipe(format!("{}_eval", self.0), "model");
        vec![SuiteDef::new("quick", suite)]
    }
    fn metric_defs(&self) -> Vec<MetricDef> {
        vec![MetricDef::new(self.0, Direction::Minimize)]
    }
    fn experiment_hints(&self, recipe: &str) -> Option<ExperimentHints> {
        let hints = ExperimentHints::new().with_seed_arg("seed".to_string());
        (recipe == format!("{}_train", self.0)).then_some(hints)
    }
}

#[test]
fn a_registry_finds_what_its_cookbooks_offer() {
    let mut reg = blut::framework::Registry::new();
    assert!(reg.suite("quick").is_none() && reg.metric_def("a").is_none());
    reg.register(Box::new(Suites("a")));
    reg.register(Box::new(Suites("b")));
    let recipe = reg.suite("quick").and_then(|found| found.suite.recipe);
    assert_eq!(recipe.as_deref(), Some("a_eval"), "the first match wins");
    assert_eq!(reg.eval_suites().len(), 2);
    assert_eq!(reg.metric_defs().len(), 2);
    let direction = reg.metric_def("b").map(|metric| metric.direction);
    assert_eq!(direction, Some(Direction::Minimize));
    let hints = reg.experiment_hints("b_train").expect("b knows its recipe");
    assert_eq!(hints.seed_arg.as_deref(), Some("seed"));
    assert!(reg.experiment_hints("c_train").is_none());
}

// ── the hidden commands ─────────────────────────────────────────────

/// Every verb this package registered. Each is hidden until 0.4 is released.
const HIDDEN: &[&[&str]] = &[
    &["init"],
    &["arm", "new"],
    &["arm", "list"],
    &["arm", "show"],
    &["arm", "diff"],
    &["arm", "check"],
    &["arm", "kill"],
    &["arm", "park"],
    &["arm", "revive"],
    &["arm", "rebase"],
    &["arm", "sweep"],
    &["arm", "import"],
    &["submit"],
    &["approve"],
    &["cancel"],
    &["pause"],
    &["unpause"],
    &["resume"],
    &["trial", "plan"],
    &["trial", "run"],
    &["champion", "set"],
    &["champion", "rescore"],
    &["champion", "replicate"],
    &["champion", "show"],
    &["use"],
    &["promote"],
    &["reject"],
    &["rollback"],
    &["reconcile"],
    &["card"],
    &["verdict"],
    &["score"],
    &["board"],
    &["list"],
    &["curves"],
    &["link"],
    &["watch"],
    &["try"],
];

/// Every verb exists, and run with nothing to work on it ends with one of the
/// documented exit codes. What it prints is its package's business.
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn every_hidden_verb_parses_and_exits_cleanly() {
    let _sandbox = Sandbox::new();
    let verbs: Vec<Vec<&str>> = HIDDEN
        .iter()
        .map(|verb| ["exp"].iter().chain(verb.iter()).copied().collect())
        .chain([vec!["cookbook"]])
        .collect();
    for verb in verbs {
        let mut args: Vec<&OsStr> = verb.iter().map(OsStr::new).collect();
        let code = match blut(&args).await {
            Ok(()) => 0,
            Err(error) => blut::cli::exit_code_of(&error),
        };
        assert!((0..=3).contains(&code), "{verb:?} exits with {code}");
        args.push(OsStr::new("--help"));
        blut(&args)
            .await
            .unwrap_or_else(|e| panic!("{verb:?} --help: {e:#}"));
    }
}

// ── docs/SCORECARD.md ───────────────────────────────────────────────

/// The two example files agree with each other and with what the document says
/// about them.
#[test]
fn the_scorecard_examples_follow_the_document() {
    use sha2::{Digest as _, Sha256};
    let hex = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let block: ScorecardBlock =
        serde_json::from_str(&read("tests/contract/scorecard_block_v1.example.json")).unwrap();
    let text = read("tests/contract/items_v1.example.jsonl");
    let items: Vec<ItemLine> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    assert_eq!(block.schema, SCORECARD_BLOCK_SCHEMA);
    let file = block.items.as_ref().expect("the example has items");
    assert_eq!(file.format, ITEMS_FORMAT);
    assert_eq!(file.n_items, items.len() as u64);
    assert_eq!(file.sha256, hex(text.as_bytes()));
    let ids: String = items.iter().map(|item| format!("{}\n", item.id)).collect();
    assert_eq!(file.ids_sha256, hex(ids.as_bytes()));
    assert!(
        items.windows(2).all(|pair| pair[0].id < pair[1].id),
        "sorted"
    );
    // `json.dumps(sort_keys=True, separators=(',', ':'))` is how serde_json
    // writes a parsed value.
    for line in text.lines() {
        let value: Value = serde_json::from_str(line).unwrap();
        assert_eq!(value.to_string(), line);
    }

    let mut aggregates = BTreeSet::new();
    for (name, metric) in &block.metrics {
        let scored: Vec<(f64, f64)> = items
            .iter()
            .filter_map(|item| {
                let score = (*item.scores.get(name)?)?;
                let weight = match metric.aggregate {
                    Aggregate::WeightedMean => item.weight.expect("a weight"),
                    _ => 1.0,
                };
                Some((score, weight))
            })
            .collect();
        aggregates.insert(format!("{:?}", metric.aggregate));
        if metric.aggregate == Aggregate::Opaque || metric.status != ScoreStatus::Measured {
            assert!(scored.is_empty(), "{name} has no item scores");
            continue;
        }
        assert_eq!(metric.n, scored.len() as u64, "{name}");
        let weights: f64 = scored.iter().map(|(_, weight)| weight).sum();
        let mean = scored.iter().map(|(s, w)| s * w).sum::<f64>() / weights;
        assert_eq!(metric.value, Some(mean), "{name}");
    }
    assert_eq!(
        aggregates.into_iter().collect::<Vec<_>>(),
        ["Mean", "Opaque", "WeightedMean"]
    );
}

// ── the wording of a verdict ────────────────────────────────────────

/// `accuracy`, compared over `champion_seeds` and `challenger_seeds`.
fn over_seeds(
    outcome: MetricOutcome,
    (champion, challenger): (f64, f64),
    (n_champion, n_challenger): (u32, u32),
) -> MetricVerdict {
    let method = Method::SeedPermutation {
        exact: true,
        n_champion,
        n_challenger,
    };
    MetricVerdict::new(
        "accuracy",
        MetricRole::Target,
        Direction::Maximize,
        method,
        outcome,
    )
    .with_values(champion, challenger)
    .with_min_effect(0.002)
}

/// `accuracy` of two checkpoints, compared over 10000 items in `units` pairs.
fn over_items(outcome: MetricOutcome, values: (f64, f64), units: u64) -> MetricVerdict {
    let mut metric = over_seeds(outcome, values, (1, 1)).with_n_units(10_000);
    metric.method = Method::PairedSignFlip {
        exact: false,
        units,
        clustered: units < 10_000,
    };
    metric
}

fn verdict(
    arm: &str,
    level: StatsLevel,
    decision: Decision,
    metrics: Vec<MetricVerdict>,
) -> ExpVerdict {
    ExpVerdict::new("digits", "default", arm, "fp", level, "m0", decision)
        .with_metrics(metrics)
        .with_consumes_look(true)
        .with_looks_left(1u32)
}

fn rejected(reasons: Vec<RejectReason>) -> Decision {
    Decision::Reject { reasons }
}

fn unsettled(needs: Needs) -> Decision {
    Decision::Indeterminate { needs }
}

/// One verdict per decision, reject reason and level, and one per thing that
/// can be added to the sentence.
fn verdicts() -> Vec<(&'static str, ExpVerdict)> {
    use MetricOutcome::{Fail, Indeterminate, Loss, Pass, Reported, Tie, Win};
    use StatsLevel::{Checkpoint, Config};
    const FIVE: (u32, u32) = (5, 5);
    const ALL: u64 = 10_000;
    let loses = || {
        rejected(vec![RejectReason::TargetLoss {
            metric: "accuracy".into(),
        }])
    };
    let no_gain = || rejected(vec![RejectReason::NoMeaningfulImprovement]);
    let win = || over_seeds(Win, (0.9788, 0.9868), FIVE).with_n_units(ALL);
    let doubt = || over_seeds(Indeterminate, (0.9788, 0.9801), FIVE);
    let guardrail = |outcome, values| {
        let mut metric = over_seeds(outcome, values, FIVE).with_unit("ms".to_string());
        metric.metric = "latency".into();
        metric.role = MetricRole::Guardrail;
        metric.direction = Direction::Minimize;
        metric
    };
    let one_number = || {
        let mut metric = doubt();
        metric.method = Method::NotTested {
            reason: "no per-item scores".into(),
        };
        metric
    };
    vec![
        (
            "promote, config",
            verdict("conv", Config, Decision::Promote, vec![win()]),
        ),
        (
            "promote, checkpoint, several seeds would settle the idea",
            verdict(
                "big",
                Checkpoint,
                Decision::Promote,
                vec![
                    over_items(Win, (0.9793, 0.9871), ALL)
                        .with_ci(Interval::new(0.0049, 0.0107, 0.95)),
                ],
            )
            .with_settle_seeds(5),
        ),
        (
            "promote, checkpoint, no second test",
            verdict(
                "big",
                Checkpoint,
                Decision::Promote,
                vec![over_items(Win, (0.9793, 0.9871), ALL)],
            ),
        ),
        (
            "promote, three metrics, the winner is named",
            verdict(
                "conv",
                Config,
                Decision::Promote,
                vec![guardrail(Pass, (10.0, 10.0)), doubt(), win()],
            ),
        ),
        (
            "reject, a target is worse, config",
            verdict(
                "deeper",
                Config,
                loses(),
                vec![over_seeds(Loss, (0.9788, 0.9741), FIVE).with_n_units(ALL)],
            ),
        ),
        (
            "reject, a target is worse, checkpoint, clusters",
            verdict(
                "deeper",
                Checkpoint,
                loses(),
                vec![over_items(Loss, (0.9788, 0.9741), 120)],
            )
            .with_settle_seeds(5),
        ),
        (
            "reject, a guardrail and a target",
            verdict(
                "slow",
                Config,
                rejected(vec![
                    RejectReason::GuardrailFail {
                        metric: "latency".into(),
                    },
                    RejectReason::TargetLoss {
                        metric: "accuracy".into(),
                    },
                ]),
                vec![
                    over_seeds(Loss, (0.9788, 0.9741), FIVE),
                    guardrail(Fail, (10.0, 12.5)).with_ci(Interval::new(-4.0, -1.0, 0.95)),
                ],
            ),
        ),
        (
            "reject, no gain, config",
            verdict(
                "wide",
                Config,
                no_gain(),
                vec![over_seeds(Tie, (0.9788, 0.9789), FIVE)],
            ),
        ),
        (
            "reject, no gain, checkpoint",
            verdict(
                "wide",
                Checkpoint,
                no_gain(),
                vec![over_items(Tie, (0.9788, 0.9789), ALL)],
            ),
        ),
        (
            "reject, the same model",
            verdict(
                "copy",
                Checkpoint,
                rejected(vec![RejectReason::IdenticalToChampion]),
                vec![],
            ),
        ),
        (
            "reject, stopped early",
            verdict(
                "slow",
                Config,
                rejected(vec![RejectReason::EarlyStopped { seed: 3 }]),
                vec![],
            ),
        ),
        (
            "reject, diverged",
            verdict(
                "hot",
                Checkpoint,
                rejected(vec![RejectReason::Diverged { seed: 0 }]),
                vec![],
            ),
        ),
        (
            "indeterminate, config, more seeds would settle it",
            verdict("dropout", Config, unsettled(Needs::new()), vec![doubt()])
                .with_settle_seeds(17),
        ),
        (
            "indeterminate, checkpoint, no smallest difference declared",
            verdict(
                "dropout",
                Checkpoint,
                unsettled(Needs::new()),
                vec![over_items(Indeterminate, (0.9788, 0.9801), ALL).with_min_effect(None)],
            )
            .with_settle_seeds(5),
        ),
        (
            "indeterminate, more items would settle it",
            verdict(
                "dropout",
                Checkpoint,
                unsettled(
                    Needs::new()
                        .with_items(37_000)
                        .with_note("or compare configs over several seeds".to_string()),
                ),
                vec![over_items(Indeterminate, (0.9788, 0.9801), ALL)],
            ),
        ),
        (
            "indeterminate, no test left",
            verdict(
                "dropout",
                Config,
                unsettled(Needs::new()),
                vec![over_seeds(Indeterminate, (0.9788, 0.9797), (17, 17))],
            )
            .with_looks_left(0u32)
            .with_look(2u32),
        ),
        (
            "indeterminate, every test was used before",
            verdict("dropout", Config, unsettled(Needs::new()), vec![])
                .with_looks_left(0u32)
                .with_look(3u32)
                .with_consumes_look(false),
        ),
        (
            "indeterminate, one number and one seed",
            verdict(
                "conv",
                Checkpoint,
                unsettled(Needs::new()),
                vec![one_number()],
            )
            .with_settle_seeds(5),
        ),
        (
            "not comparable",
            verdict(
                "conv",
                Config,
                Decision::NotComparable {
                    reasons: vec![
                        Mismatch::new("suite_hash")
                            .with_champion("ab".repeat(32))
                            .with_challenger("cd".repeat(32)),
                        Mismatch::new("task_version").with_champion("3".to_string()),
                        Mismatch::new("weights_differ"),
                    ],
                },
                vec![],
            ),
        ),
        (
            "control arm",
            verdict(
                "champion-r-0a1b2c3d4e5f",
                Config,
                Decision::Reported,
                vec![over_seeds(Reported, (0.9788, 0.9785), (5, 3))],
            ),
        ),
        (
            "other inputs changed, a caution, and many arms",
            verdict("conv", Config, Decision::Promote, vec![win()])
                .with_arms_tried(14u32)
                .with_changed(vec![
                    "data/train.npz".into(),
                    "torch 2.9.0 -> 2.10.0".into(),
                ])
                .with_cautions(vec![
                    "data/all.npz was given to training and to scoring.".into(),
                ]),
        ),
    ]
}

/// The sentence and its commands, as `blut exp verdict` prints them.
fn printed(verdict: &ExpVerdict) -> String {
    let headline = headline(verdict);
    let mut text = format!("[{}]\n{}\n", headline.word.as_str(), headline.line);
    for command in &headline.next {
        writeln!(text, "next: {command}").unwrap();
    }
    text
}

#[test]
fn verdict_sentences_match_golden() {
    let sections: Vec<String> = verdicts()
        .iter()
        .map(|(name, verdict)| format!("# {name}\n{}", printed(verdict)))
        .collect();
    assert_golden("exp/headlines.txt", &sections.join("\n"));
}

/// The planted mistake: a sentence that mixes up the two sides. Every verdict
/// that shows a value of both must come out different.
#[test]
fn a_verdict_with_its_sides_swapped_fails_the_golden() {
    let mut compared = 0;
    for (name, right) in verdicts() {
        let mut wrong = right.clone();
        for metric in &mut wrong.metrics {
            std::mem::swap(&mut metric.champion, &mut metric.challenger);
            metric.delta = metric.delta.map(|delta| -delta);
            metric.improvement = metric.improvement.map(|better| -better);
        }
        if let Decision::NotComparable { reasons } = &mut wrong.decision {
            for reason in reasons {
                std::mem::swap(&mut reason.champion, &mut reason.challenger);
            }
        }
        if wrong != right {
            assert_ne!(printed(&wrong), printed(&right), "{name}");
            compared += 1;
        }
    }
    assert_eq!(compared, 17, "verdicts that show a value of both sides");
}

// ── command-node cache keys ─────────────────────────────────────────

/// Three command nodes as a person writes them. None uses `checkpoint`, so
/// their args, and therefore their cache keys, are those of 0.3.
#[cfg(unix)]
const COMMAND_DAG: &str = r#"
version = 1

[[node]]
id = "argv"
run = ["cargo", "build", "--release"]
inputs = ["Cargo.toml"]
outputs = ["target/release/app"]

[[node]]
id = "shell"
sh = "cargo test 2>&1 | tee test.log"
after = ["argv"]
env = { RUST_LOG = "info" }
outputs = ["test.log"]

[[node]]
id = "env_pass"
run = ["./upload.sh"]
after = ["shell"]
env_pass = ["GITHUB_TOKEN"]
"#;

/// The cache key of every command node of [`COMMAND_DAG`], from fixed input
/// and code digests. The key covers the node's args JSON, so a field
/// serialized without `skip_serializing_if` moves all three.
#[cfg(unix)]
#[test]
fn command_node_cache_keys_match_golden() {
    use blut::framework::artifact::ContentHash;
    use blut::framework::cache::CacheHandle;

    let spec = blut::commands::dag_file::lower_toml(COMMAND_DAG, std::path::Path::new("/golden"))
        .expect("the DAG lowers");
    assert_eq!(spec.nodes.len(), 3);
    let mut actual = String::new();
    for node in &spec.nodes {
        let key = CacheHandle::key_for_partitioned(
            &node.stage,
            1,
            ContentHash::of_bytes(b"golden command input"),
            &node.args,
            b"golden-code-sha",
            None,
        );
        let id = node.args["node_id"].as_str().expect("node_id");
        writeln!(actual, "{id} {}", key.to_hex()).unwrap();
    }
    assert_golden("command_cache_keys_v1.txt", &actual);
}
