// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EX-score: scorecards from eval jobs and verdicts from scorecards
//! (docs/EXPERIMENTS.md §9 "EX-score").
//!
//! The scorecard tests read the eval jobs in tests/fixtures/exp_score/jobs:
//! `…101` reports the docs/SCORECARD.md example block with its items file, and
//! `…102` reports no block, only metrics on its status stream. Each test
//! copies them into a sandbox and edits the copy.
//!
//! The verdict tests write an experiment `digits` into a fresh ledger: the
//! champion's arm `base`, challengers, and scorecards whose items are 40
//! accuracy scores of 0 or 1. Two goldens freeze the bytes:
//! `tests/goldens/exp_scorecard_v1.json` and `exp_verdict_v1.json`. Regenerate
//! them with `cargo test --test exp_score -- --ignored regenerate_goldens`,
//! and only for an intended change (an `ALGO` bump regenerates the verdict,
//! conflict rule 17).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::exp::ids;
use blut::exp::items_store;
use blut::exp::ledger::ExpLedger;
use blut::exp::scorecard::{self, RecordResult};
use blut::exp::verdict::{self, Side, Sources, VerdictRecord};
use blut_types::experiment::{
    Aggregate, ArmCreated, Author, AuthorKind, ChampionChanged, ChampionPins, ChampionRef,
    ChangeCause, Decision, Direction, EVAL_CODE_KEY, ExpRecord, ExpVerdict, ExperimentDeclared,
    ItemScoresRef, Method, MetricPolicy, MetricRole, MetricScore, MetricSet, ParentRef,
    RejectReason, ResolvedArm, ScoreProvenance, ScoreStatus, Scorecard, ScoredSubject, StatsLevel,
    StatsPolicy, TrialEnded, TrialOutcome, TrialPurpose, TrialQueued, TrialRole, TrialStarted,
    headline, replicate_arm_name, trial_id,
};
use serde_json::{Value, json};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const TENANT: &str = "default";
const EXP: &str = "digits";
const MODEL: &str = "digits";
/// The fixture's time base, 2026-12-01T10:00:00Z.
const T: i64 = 1_796_119_200;
const ITEMS: usize = 40;
const CHILD_ARGS_ENV: &str = "BLUT_EXP_SCORE_TEST_CLI_ARGS";
const BEGIN: &str = "EXP-SCORE-CLI-BEGIN";
const END: &str = "EXP-SCORE-CLI-END";

/// The eval job with the example scorecard block, and the one without.
const BLOCK_JOB: &str = "20261201-120000-000000101";
const PLAIN_JOB: &str = "20261201-120500-000000102";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sha(text: &str) -> String {
    items_store::sha256_hex(text.as_bytes())
}

fn suite() -> String {
    format!("sha256:{}", sha("suite quick"))
}

fn fp(arm: &str) -> String {
    format!("sha256:{}", sha(&format!("config {arm}")))
}

fn read_golden(name: &str) -> String {
    std::fs::read_to_string(root().join("tests/goldens").join(name))
        .unwrap_or_else(|e| panic!("read golden {name}: {e}"))
        .replace("\r\n", "\n")
}

fn pretty(value: &impl serde::Serialize) -> String {
    serde_json::to_string_pretty(value).unwrap() + "\n"
}

// ── the sandbox ─────────────────────────────────────────────────────

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for sub in ["data", "jobs", "admission", "exp"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let vars: Vec<(&'static str, OsString)> = vec![
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("experiments").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", root.join("no-systemd-run").into()),
            ("BLUT_ACTOR", "tester".into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises every test in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn ledger(&self) -> ExpLedger {
        ExpLedger::at(self.root().join("data").join("exp-ledger.jsonl"))
    }

    fn state(&self) -> PathBuf {
        self.root().join("exp")
    }

    fn src(&self) -> Sources {
        Sources::new(
            self.ledger().path(),
            self.root().join("registry.db"),
            self.state(),
        )
    }

    fn records(&self) -> Vec<ExpRecord> {
        self.ledger().read().unwrap().records
    }

    fn verdicts(&self) -> usize {
        self.records()
            .iter()
            .filter(|r| matches!(r, ExpRecord::VerdictRecorded(_)))
            .count()
    }

    /// Copy fixture job `job` into the jobs folder as `as_id`, with line ends
    /// as committed on any checkout.
    fn copy_job(&self, job: &str, as_id: &str) -> PathBuf {
        let from = root().join("tests/fixtures/exp_score/jobs").join(job);
        let to = self.root().join("jobs").join(as_id);
        copy_tree(&from, &to);
        to
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            std::fs::write(target, text.replace("\r\n", "\n")).unwrap();
        }
    }
}

// ── scorecards ──────────────────────────────────────────────────────

/// The ledger an eval job of trial `digits.conv.s0` is read against: the
/// experiment and the trial's queue line, which names the suite.
fn eval_ledger(sb: &Sandbox) {
    let ledger = sb.ledger();
    ledger
        .append(&declared(StatsPolicy::new(), Path::new("/nowhere"), "").into())
        .unwrap();
    let queued = TrialQueued::new(TENANT, EXP, T + 1, "conv", 0, 0, TrialPurpose::Challenger)
        .with_config_fingerprint(fp("conv"))
        .with_suite_hash(Some(suite()));
    ledger.append(&queued.into()).unwrap();
}

fn golden_scorecard(sb: &Sandbox) -> Scorecard {
    sb.copy_job(BLOCK_JOB, BLOCK_JOB);
    eval_ledger(sb);
    scorecard::from_eval_job(BLOCK_JOB).unwrap()
}

/// The code identity digest of the fixture's `provenance.json`, computed
/// here from the engine's own type.
fn fixture_eval_code() -> String {
    let text = std::fs::read_to_string(
        root()
            .join("tests/fixtures/exp_score/jobs")
            .join(BLOCK_JOB)
            .join("provenance.json"),
    )
    .unwrap();
    let value: Value = serde_json::from_str(&text).unwrap();
    let identity: blut::framework::code_identity::CodeIdentity =
        serde_json::from_value(value["code_identity"].clone()).unwrap();
    identity
        .digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn a_fixture_eval_job_gives_the_golden_scorecard() {
    let sb = Sandbox::new();
    let card = golden_scorecard(&sb);
    assert_eq!(pretty(&card), read_golden("exp_scorecard_v1.json"));

    assert_eq!(card.comparability[EVAL_CODE_KEY], fixture_eval_code());
    assert_eq!(card.comparability["task_version"], "3");
    assert_eq!(card.suite_hash, suite());
    assert_eq!(card.provenance.eval_job_id, BLOCK_JOB);
    assert_eq!(card.provenance.eval_report_hashes.len(), 1);

    // The items were copied and their digest checked.
    let items = std::fs::read(
        sb.root()
            .join("jobs")
            .join(BLOCK_JOB)
            .join("stages/0-eval_digits/items.jsonl"),
    )
    .unwrap();
    let digest = items_store::sha256_hex(&items);
    for name in ["accuracy", "judge", "nll"] {
        let refs = card.metrics[name].items.as_ref().unwrap();
        assert_eq!(refs.sha256, digest, "{name}");
        assert_eq!(refs.cluster_field.as_deref(), Some("document"));
    }
    for name in ["perplexity", "toxicity"] {
        assert!(card.metrics[name].items.is_none(), "{name}");
    }
    assert!(matches!(
        card.metrics["toxicity"].status,
        ScoreStatus::Skipped { .. }
    ));
    assert_eq!(
        items_store::read(&sb.state(), TENANT, &digest).unwrap(),
        items
    );

    // Recorded once; scoring the same job again links it.
    let id = ids::scorecard_id(&card);
    let ledger = sb.ledger();
    assert_eq!(
        scorecard::record(&ledger, &card).unwrap(),
        RecordResult::Recorded { id: id.clone() }
    );
    let again = scorecard::from_eval_job(BLOCK_JOB).unwrap();
    assert_eq!(
        scorecard::record(&ledger, &again).unwrap(),
        RecordResult::Existing { id: id.clone() }
    );

    // Another measurement of the same checkpoint under the same key is
    // never stored.
    let lines = sb.records().len();
    edit_report(&sb, BLOCK_JOB, "0-eval_digits", |report, _| {
        report["blut.scorecard"]["metrics"]["perplexity"]["value"] = json!(1.75);
    });
    let other = scorecard::from_eval_job(BLOCK_JOB).unwrap();
    assert_ne!(ids::scorecard_id(&other), id);
    let result = scorecard::record(&ledger, &other).unwrap();
    assert_eq!(
        result,
        RecordResult::Conflict {
            existing_id: id.clone()
        }
    );
    assert_eq!(result.scorecard_id(), id);
    assert_eq!(sb.records().len(), lines, "nothing was appended");
}

/// Change the report of `stage` in job `job` and its items, then write the
/// items file and the block's description of it again.
fn edit_report(
    sb: &Sandbox,
    job: &str,
    stage: &str,
    edit: impl FnOnce(&mut Value, &mut Vec<Value>),
) {
    let dir = sb.root().join("jobs").join(job).join("stages").join(stage);
    let report_path = dir.join("eval_report.json");
    let mut report: Value =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    let items_path = dir.join("items.jsonl");
    let mut items: Vec<Value> = std::fs::read_to_string(&items_path)
        .map(|text| {
            text.lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        })
        .unwrap_or_default();
    edit(&mut report, &mut items);
    let text: String = items
        .iter()
        .map(|item| serde_json::to_string(item).unwrap() + "\n")
        .collect();
    std::fs::write(&items_path, &text).unwrap();
    let ids: String = items
        .iter()
        .map(|item| format!("{}\n", item["id"].as_str().unwrap()))
        .collect();
    if let Some(block_items) = report["blut.scorecard"].get_mut("items") {
        block_items["sha256"] = json!(sha(&text));
        block_items["n_items"] = json!(items.len());
        block_items["ids_sha256"] = json!(sha(&ids));
    }
    std::fs::write(&report_path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
}

/// Rewrite `trial.json` of `job`.
fn edit_marker(sb: &Sandbox, job: &str, edit: impl FnOnce(&mut Value)) {
    let path = sb.root().join("jobs").join(job).join("trial.json");
    let mut marker: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    edit(&mut marker);
    std::fs::write(&path, serde_json::to_string_pretty(&marker).unwrap()).unwrap();
}

#[test]
fn champion_evals_judge_reruns_and_reruns_have_their_own_keys() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let ledger = sb.ledger();
    let champion = sha("model base.s0");
    let as_champion = |marker: &mut Value| {
        marker["role"] = json!("champion_eval");
        marker["subject"] =
            json!({"champion": {"model_id": champion, "config_fingerprint": fp("base")}});
    };
    // Two ChampionEval jobs of the same champion under the same code.
    let (a, b) = ("20261201-130000-000000201", "20261201-130100-000000202");
    for job in [a, b] {
        sb.copy_job(BLOCK_JOB, job);
        edit_marker(&sb, job, as_champion);
    }
    let first = scorecard::record(&ledger, &scorecard::from_eval_job(a).unwrap()).unwrap();
    let second = scorecard::record(&ledger, &scorecard::from_eval_job(b).unwrap()).unwrap();
    let RecordResult::Recorded { id } = &first else {
        panic!("{first:?}");
    };
    assert_eq!(second, RecordResult::Existing { id: id.clone() });

    // A judge asked again gives another score: the first one counts.
    let c = "20261201-130200-000000203";
    sb.copy_job(BLOCK_JOB, c);
    edit_marker(&sb, c, as_champion);
    edit_report(&sb, c, "0-eval_digits", |report, items| {
        items[3]["scores"]["judge"] = json!(0.5);
        report["blut.scorecard"]["metrics"]["judge"]["value"] = json!((0.75 + 0.5 + 0.5) / 3.0);
    });
    let judged = scorecard::from_eval_job(c).unwrap();
    assert_eq!(
        scorecard::record(&ledger, &judged).unwrap(),
        RecordResult::Conflict {
            existing_id: id.clone()
        }
    );

    // A `--rerun` trains a new model of the same trial: its own key.
    let d = "20261201-130300-000000204";
    sb.copy_job(BLOCK_JOB, d);
    edit_marker(&sb, d, |marker| {
        marker["subject"]["trial"]["run_uid"] = json!("20261201-125900-000000199");
        marker["subject"]["trial"]["model_id"] = json!(sha("model conv.s0 rerun"));
    });
    let rerun = scorecard::from_eval_job(d).unwrap();
    assert!(matches!(
        scorecard::record(&ledger, &rerun).unwrap(),
        RecordResult::Recorded { .. }
    ));
    let cards = sb
        .records()
        .iter()
        .filter(|r| matches!(r, ExpRecord::ScorecardRecorded(_)))
        .count();
    assert_eq!(cards, 2);
}

#[test]
fn bad_reports_are_refused_and_float32_sums_pass() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let mut n = 300;
    let mut job = |edit: &dyn Fn(&mut Value, &mut Vec<Value>)| {
        n += 1;
        let id = format!("20261201-140000-000000{n}");
        sb.copy_job(BLOCK_JOB, &id);
        edit_report(&sb, &id, "0-eval_digits", |r, i| edit(r, i));
        id
    };
    let refused = |job: &str| format!("{:#}", scorecard::from_eval_job(job).unwrap_err());

    // A mean 3e-6 away from the mean of its items.
    let off = job(&|report, _| {
        report["blut.scorecard"]["metrics"]["accuracy"]["value"] = json!(0.750_003);
    });
    assert!(
        refused(&off).contains("mean of its items"),
        "{}",
        refused(&off)
    );

    // Item scores of an opaque metric.
    let opaque = job(&|_, items| {
        for item in items.iter_mut() {
            item["scores"]["perplexity"] = json!(1.5);
        }
    });
    assert!(refused(&opaque).contains("opaque"), "{}", refused(&opaque));

    // Ids out of order.
    let unsorted = job(&|_, items| items.swap(0, 1));
    assert!(
        refused(&unsorted).contains("sorted"),
        "{}",
        refused(&unsorted)
    );

    // Two reports that disagree on a comparability key.
    let conflicting = job(&|_, _| {});
    let extra = sb
        .root()
        .join("jobs")
        .join(&conflicting)
        .join("stages/1-eval_extra");
    std::fs::create_dir_all(&extra).unwrap();
    std::fs::write(
        extra.join("output.metadata.json"),
        json!({"kind": "eval.report", "schema": 2, "produced_by_stage": "eval_extra",
               "produced_at_unix_secs": 1})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        extra.join("eval_report.json"),
        json!({"blut.scorecard": {"schema": "blut.scorecard-block/v1",
               "metrics": {"extra": {"status": "measured", "value": 1.0, "n": 1,
                                     "aggregate": "opaque"}},
               "comparability": {"task_version": "4"}}})
        .to_string(),
    )
    .unwrap();
    assert!(
        refused(&conflicting).contains("comparability key 'task_version'"),
        "{}",
        refused(&conflicting)
    );

    // The same evaluator twice: its prefixed names still collide.
    let twice = job(&|_, _| {});
    let dir = sb.root().join("jobs").join(&twice).join("stages");
    copy_tree(&dir.join("0-eval_digits"), &dir.join("1-eval_digits"));
    assert!(
        refused(&twice).contains("reported twice"),
        "{}",
        refused(&twice)
    );

    // A weighted mean summed in 32-bit floats is within the tolerance.
    let float32 = job(&|report, items| {
        for item in items.iter_mut() {
            item["scores"]["nll"] = json!(0.1);
        }
        report["blut.scorecard"]["metrics"]["nll"]["value"] = json!(f64::from(0.1f32));
    });
    let card = scorecard::from_eval_job(&float32).unwrap();
    assert_eq!(card.metrics["nll"].value, Some(f64::from(0.1f32)));
    assert_eq!(card.metrics["nll"].aggregate, Aggregate::WeightedMean);
}

#[test]
fn two_evaluators_with_one_metric_name_are_prefixed() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let job = "20261201-150000-000000401";
    sb.copy_job(BLOCK_JOB, job);
    let dir = sb.root().join("jobs").join(job).join("stages");
    copy_tree(&dir.join("0-eval_digits"), &dir.join("1-eval_other"));
    let meta = dir.join("1-eval_other/output.metadata.json");
    let text = std::fs::read_to_string(&meta).unwrap();
    std::fs::write(&meta, text.replace("eval_digits", "eval_other")).unwrap();
    let card = scorecard::from_eval_job(job).unwrap();
    let names: Vec<&str> = card.metrics.keys().map(String::as_str).collect();
    assert!(names.contains(&"eval_digits.accuracy"), "{names:?}");
    assert!(names.contains(&"eval_other.accuracy"), "{names:?}");
    assert!(!names.contains(&"accuracy"), "{names:?}");
    // The stored items name the metric as the scorecard does.
    let refs = card.metrics["eval_other.accuracy"].items.as_ref().unwrap();
    let stored = items_store::read(&sb.state(), TENANT, &refs.sha256).unwrap();
    let first_line = String::from_utf8(stored).unwrap();
    assert!(
        first_line.contains("\"eval_other.accuracy\":1.0"),
        "{first_line}"
    );
}

/// Lay job `job` out as a cache hit restores it: the report alone, under
/// `.artifact-import/<content id>/`.
fn as_cache_hit(sb: &Sandbox, job: &str) {
    let stage = sb
        .root()
        .join("jobs")
        .join(job)
        .join("stages/0-eval_digits");
    let content_id = sha("eval report output");
    let restored = stage.join(".artifact-import").join(&content_id);
    std::fs::create_dir_all(&restored).unwrap();
    std::fs::rename(
        stage.join("eval_report.json"),
        restored.join("eval_report.json"),
    )
    .unwrap();
    std::fs::remove_file(stage.join("items.jsonl")).unwrap();
    std::fs::write(
        stage.join("output.metadata.json"),
        json!({"kind": "eval.report", "schema": 2, "content_id": content_id,
               "identity_scheme": "abir-content-id-v1", "produced_by_stage": "eval_digits",
               "produced_at_unix_secs": 1})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn a_cache_hit_finds_its_items_in_the_store() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    // Never scored before: the items are nowhere.
    let cold = "20261201-160000-000000501";
    sb.copy_job(BLOCK_JOB, cold);
    as_cache_hit(&sb, cold);
    let err = format!("{:#}", scorecard::from_eval_job(cold).unwrap_err());
    assert!(err.contains("items store"), "{err}");

    // Scored once from a fresh run, then hit in the cache.
    sb.copy_job(BLOCK_JOB, BLOCK_JOB);
    let fresh = scorecard::from_eval_job(BLOCK_JOB).unwrap();
    let hit = scorecard::from_eval_job(cold).unwrap();
    assert_eq!(hit.metrics, fresh.metrics);
    assert_eq!(ids::scorecard_id(&hit), ids::scorecard_id(&fresh));
}

#[test]
fn without_a_block_the_final_metrics_are_opaque() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    sb.copy_job(PLAIN_JOB, PLAIN_JOB);
    let card = scorecard::from_eval_job(PLAIN_JOB).unwrap();
    let expected = BTreeMap::from([
        (
            "loss".to_string(),
            MetricScore::measured(0.5, 1, Aggregate::Opaque),
        ),
        (
            "ppl".to_string(),
            MetricScore::measured(1.648_721_270_700_128_2, 1, Aggregate::Opaque),
        ),
    ]);
    assert_eq!(card.metrics, expected);
    assert_eq!(
        card.comparability.keys().collect::<Vec<_>>(),
        [EVAL_CODE_KEY]
    );
    assert!(card.provenance.eval_report_hashes.is_empty());
}

/// A scorecard computed from the job's final metric values, for an eval job
/// without a scorecard block, carries the restricted mark when any status
/// line it folds is marked restricted (docs/EXPORT_BOUNDARY.md §9): the last
/// one, an earlier one, or one whose mark does not read. A job whose lines
/// carry no mark gives a scorecard marked open; so does one computed from a
/// block, whose values are its reports'.
#[test]
fn a_scorecard_from_marked_final_metrics_carries_the_mark() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let mark = |card: &blut_types::experiment::Scorecard| {
        serde_json::to_value(card).unwrap()["provenance"]["restricted"].clone()
    };
    sb.copy_job(PLAIN_JOB, PLAIN_JOB);
    let open = scorecard::from_eval_job(PLAIN_JOB).unwrap();
    assert_eq!(mark(&open), json!(false), "unmarked lines");
    sb.copy_job(BLOCK_JOB, BLOCK_JOB);
    let block = scorecard::from_eval_job(BLOCK_JOB).unwrap();
    assert_eq!(mark(&block), json!(false), "a block's values");

    let marks: [(&str, usize, Value); 4] = [
        ("20261201-120500-000000901", 2, json!("restricted")),
        ("20261201-120500-000000902", 1, json!("restricted")),
        ("20261201-120500-000000903", 2, json!(null)),
        ("20261201-120500-000000904", 1, json!("Restricted")),
    ];
    for (as_id, line, class) in marks {
        let dir = sb.copy_job(PLAIN_JOB, as_id);
        let status = dir.join("status.jsonl");
        let text = std::fs::read_to_string(&status).unwrap();
        let lines: Vec<String> = text
            .lines()
            .enumerate()
            .map(|(i, l)| {
                let mut v: Value = serde_json::from_str(l).unwrap();
                if i == line {
                    v["update"]["data_class"] = class.clone();
                }
                v.to_string()
            })
            .collect();
        std::fs::write(&status, lines.join("\n") + "\n").unwrap();
        let card = scorecard::from_eval_job(as_id).unwrap();
        assert_eq!(card.metrics, open.metrics, "{as_id}");
        assert_eq!(mark(&card), json!(true), "{as_id}: line {line} {class}");
        assert_eq!(ids::scorecard_id(&card), ids::scorecard_id(&open));
    }
}

/// EXP-2: a scorecard computed from a block carries the restricted mark
/// when any metric line of its eval job is marked restricted: the trainer's
/// own word that the evaluation touched restricted data, which the same
/// numbers without a block would carry. Lines with no mark leave it open, a
/// job with no lines too; lines that cannot be read mark it (fail closed).
#[test]
fn a_scorecard_from_a_block_carries_the_mark_of_its_jobs_lines() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let mark = |card: &blut_types::experiment::Scorecard| {
        serde_json::to_value(card).unwrap()["provenance"]["restricted"].clone()
    };
    sb.copy_job(BLOCK_JOB, BLOCK_JOB);
    let open = scorecard::from_eval_job(BLOCK_JOB).unwrap();
    assert_eq!(mark(&open), json!(false), "no lines");
    let step = |class: Option<&str>| {
        let mut update = json!({"step": 1, "loss": 0.5});
        if let Some(class) = class {
            update["data_class"] = json!(class);
        }
        json!({"kind": "stage_step", "node_idx": 0, "stage_name": "eval_digits", "update": update})
            .to_string()
    };
    let cases: [(&str, Option<&str>, bool); 3] = [
        ("20261201-120000-000000911", None, false),
        ("20261201-120000-000000912", Some("internal"), false),
        ("20261201-120000-000000913", Some("restricted"), true),
    ];
    for (as_id, class, marked) in cases {
        let dir = sb.copy_job(BLOCK_JOB, as_id);
        let lines = [step(None), step(class)].join("\n") + "\n";
        std::fs::write(dir.join("status.jsonl"), lines).unwrap();
        let card = scorecard::from_eval_job(as_id).unwrap();
        assert_eq!(card.metrics, open.metrics, "{as_id}: the block's values");
        assert_eq!(mark(&card), json!(marked), "{as_id}: {class:?}");
        assert_eq!(ids::scorecard_id(&card), ids::scorecard_id(&open));
    }
    // Lines that cannot be read: their marks are not known.
    let unread = "20261201-120000-000000914";
    let dir = sb.copy_job(BLOCK_JOB, unread);
    std::fs::create_dir(dir.join("status.jsonl")).unwrap();
    let card = scorecard::from_eval_job(unread).unwrap();
    assert_eq!(mark(&card), json!(true), "unreadable lines");
}

/// The mark is an allowlist over the eval job's raw records, on both paths
/// (a block's reports, or the final values its lines report): a scorecard
/// is open only when every status line and track record is read, parses
/// and is positively unmarked. Each record here is one that folding the
/// job's metrics never sees, and each marks the scorecard: a marked line
/// with no numeric value, a line that does not parse, a `StepGap`, a
/// marked summary, parameters or identity record, a track record of no
/// mark, a gap record, a track line that does not parse, and a track file
/// that cannot be read. The same records marked open leave it open.
#[test]
fn a_scorecard_is_open_only_when_every_record_of_its_job_is_open() {
    use blut_types::track::{
        IdentityRecord, MetricValue, ParamOrigin, ParamRecord, SummaryRecord, TrackIdentity,
        TrackLine,
    };
    let sb = Sandbox::new();
    eval_ledger(&sb);
    let mark = |card: &blut_types::experiment::Scorecard| {
        serde_json::to_value(card).unwrap()["provenance"]["restricted"].clone()
    };
    let line = |track: TrackLine| serde_json::to_string(&track).unwrap();
    let summary = |restricted: bool| {
        let values = BTreeMap::from([("acc".to_string(), MetricValue::Number(0.5))]);
        let mut record = SummaryRecord::new(1, 0, "eval_digits", values);
        record.restricted = restricted;
        line(TrackLine::Summary(record))
    };
    let params = |restricted: bool| {
        let values = BTreeMap::from([("lr".to_string(), json!(0.1))]);
        let mut record = ParamRecord::new(1, ParamOrigin::Trainer, values);
        record.restricted = restricted;
        line(TrackLine::Params(record))
    };
    let identity = |restricted: bool| {
        let mut record = IdentityRecord::new(1, 0, "eval_digits", TrackIdentity::new());
        record.restricted = restricted;
        line(TrackLine::Identity(record))
    };
    let unmarked_summary = {
        let mut value: Value = serde_json::from_str(&summary(false)).unwrap();
        value.as_object_mut().unwrap().remove("restricted");
        value.to_string()
    };
    let step = |update: Value| {
        json!({"kind": "stage_step", "node_idx": 0, "stage_name": "eval_digits", "update": update})
            .to_string()
    };
    // (what, status lines added, track/metrics.jsonl lines, track/params.jsonl
    // lines, whether the scorecard stays open)
    type Case = (&'static str, Vec<String>, Vec<String>, Vec<String>, bool);
    let cases: Vec<Case> = vec![
        (
            "open records",
            vec![step(json!({"note": "x"}))],
            vec![summary(false), identity(false)],
            vec![params(false)],
            true,
        ),
        (
            "a marked line with no number",
            vec![step(json!({"note": "x", "data_class": "restricted"}))],
            vec![],
            vec![],
            false,
        ),
        (
            "a line that does not parse",
            vec!["{not json".into()],
            vec![],
            vec![],
            false,
        ),
        (
            "a line of no kind this build knows",
            vec![json!({"kind": "later_kind"}).to_string()],
            vec![],
            vec![],
            false,
        ),
        (
            "a StepGap",
            vec![json!({"kind": "step_gap", "dropped": 3}).to_string()],
            vec![],
            vec![],
            false,
        ),
        (
            "a marked summary",
            vec![],
            vec![summary(true)],
            vec![],
            false,
        ),
        (
            "a summary of no mark",
            vec![],
            vec![unmarked_summary],
            vec![],
            false,
        ),
        (
            "marked parameters",
            vec![],
            vec![],
            vec![params(true)],
            false,
        ),
        (
            "a marked identity",
            vec![],
            vec![identity(true)],
            vec![],
            false,
        ),
        (
            "a gap",
            vec![],
            vec![json!({"kind": "gap", "at_ms": 1, "dropped": 2, "reason": "full"}).to_string()],
            vec![],
            false,
        ),
        (
            "a track line that does not parse",
            vec![],
            vec!["{".into()],
            vec![],
            false,
        ),
    ];
    for (base, block) in [(BLOCK_JOB, true), (PLAIN_JOB, false)] {
        sb.copy_job(base, base);
        let plain = scorecard::from_eval_job(base).unwrap();
        assert_eq!(mark(&plain), json!(false), "{base}");
        for (i, (what, status, metrics, params, open)) in cases.iter().enumerate() {
            let as_id = format!("20261201-130000-000009{}{i:02}", u8::from(block));
            let dir = sb.copy_job(base, &as_id);
            let mut lines = std::fs::read_to_string(dir.join("status.jsonl")).unwrap_or_default();
            for l in status {
                lines.push_str(l);
                lines.push('\n');
            }
            std::fs::write(dir.join("status.jsonl"), lines).unwrap();
            let track = dir.join("track");
            std::fs::create_dir_all(&track).unwrap();
            for (file, body) in [("metrics.jsonl", metrics), ("params.jsonl", params)] {
                if !body.is_empty() {
                    std::fs::write(track.join(file), body.join("\n") + "\n").unwrap();
                }
            }
            let card = scorecard::from_eval_job(&as_id).unwrap();
            assert_eq!(card.metrics, plain.metrics, "{what}, block {block}");
            assert_eq!(mark(&card), json!(!open), "{what}, block {block}");
        }
        // A track file that cannot be read.
        let as_id = format!("20261201-130000-000009{}99", u8::from(block));
        let dir = sb.copy_job(base, &as_id);
        std::fs::create_dir_all(dir.join("track/metrics.jsonl")).unwrap();
        let card = scorecard::from_eval_job(&as_id).unwrap();
        assert_eq!(
            mark(&card),
            json!(true),
            "unreadable track file, block {block}"
        );
    }
}

// ── the experiment ──────────────────────────────────────────────────

/// What `experiment.toml` declares beyond the ledger: five seeds, and eight
/// generated arms at most.
const SPEC: &str = r#"schema = "blut.experiment/v1"
name = "digits"

[target]
kind = "recipe"
recipe = "train_digits"
model_stage = "train"

[trial]
seed_arg = "seed"

[seeds]
list = [0, 1, 2, 3, 4]

[suite]
name = "quick"

[[metric]]
metric = "accuracy"
direction = "maximize"
role = "target"
min_effect = 0.01

[arms]
max_generated = 8
"#;

fn declared(stats: StatsPolicy, spec_dir: &Path, spec_sha: &str) -> ExperimentDeclared {
    let metrics = MetricSet::new(vec![
        MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
            .with_min_effect(0.01),
    ])
    .with_stats(stats);
    ExperimentDeclared::new(TENANT, EXP, T, "train_digits", MODEL, "train", metrics)
        .with_suite_hash(suite())
        .with_comparability(vec![EVAL_CODE_KEY.to_string()])
        .with_spec_dir(spec_dir.display().to_string())
        .with_spec_sha256(spec_sha.to_string())
        .with_by("ana".to_string())
}

/// 40 accuracy scores, the first `k` right.
fn first(k: usize) -> Vec<f64> {
    (0..ITEMS).map(|i| if i < k { 1.0 } else { 0.0 }).collect()
}

/// Right on every even item: 0.5.
fn weak() -> Vec<f64> {
    (0..ITEMS)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect()
}

/// Right where `weak` is, and on 16 more: 0.9.
fn strong() -> Vec<f64> {
    (0..ITEMS)
        .map(|i| if i % 10 == 9 { 0.0 } else { 1.0 })
        .collect()
}

/// An experiment written record by record.
struct World {
    sb: Sandbox,
    at: i64,
    jobs: u32,
}

impl World {
    fn new(stats: StatsPolicy) -> Self {
        let sb = Sandbox::new();
        let dir = sb.root().join("experiments").join(EXP);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("experiment.toml"), SPEC).unwrap();
        let world = Self { sb, at: T, jobs: 0 };
        world.append(declared(stats, &dir, &sha(SPEC)));
        world
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        self.sb.ledger().append(&record.into()).unwrap();
    }

    fn tick(&mut self) -> i64 {
        self.at += 1;
        self.at
    }

    fn job(&mut self) -> String {
        self.jobs += 1;
        format!("20261201-10{:04}-{:09}", self.jobs, self.jobs)
    }

    fn arm(&mut self, arm: &str, config: &str, control: bool) {
        let resolved = ResolvedArm::new(
            EXP,
            arm,
            "train_digits",
            json!({"config": config}),
            config,
            ParentRef::new("@champion"),
        );
        let at = self.tick();
        let created = ArmCreated::new(
            TENANT,
            at,
            format!("{arm} is better"),
            Author::new(AuthorKind::User, "ana"),
            resolved,
        )
        .with_control(control);
        self.append(created);
    }

    fn queue(&mut self, arm: &str, config: &str, seed: u64, index: u32, suite: &str) {
        let at = self.tick();
        let queued = TrialQueued::new(TENANT, EXP, at, arm, seed, index, TrialPurpose::Challenger)
            .with_config_fingerprint(config.to_string())
            .with_suite_hash(Some(suite.to_string()));
        self.append(queued);
    }

    fn start(&mut self, arm: &str, seed: u64, role: TrialRole) -> TrialStarted {
        let (job, at) = (self.job(), self.tick());
        let started = TrialStarted::new(TENANT, EXP, at, trial_id(EXP, arm, seed), role, 1, job);
        self.append(started.clone());
        started
    }

    /// A train job of `arm`'s seed that ended as `outcome`: its job id and
    /// the id of its model.
    fn train(&mut self, arm: &str, seed: u64, outcome: TrialOutcome) -> (String, String) {
        let started = self.start(arm, seed, TrialRole::Train);
        let at = self.tick();
        self.append(TrialEnded::new(&started, at, outcome));
        let model = sha(&format!("model {arm}.s{seed} {}", started.job_id));
        (started.job_id, model)
    }

    /// A scorecard of `subject` on `suite` with the items `scores`, under
    /// eval code `code`, recorded by an eval job of `arm`'s trial.
    fn score_as(
        &mut self,
        arm: &str,
        seed: u64,
        subject: ScoredSubject,
        scores: &[f64],
        code: &str,
        suite: &str,
    ) -> String {
        let text: String = scores
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{{\"id\":\"item-{i:03}\",\"scores\":{{\"accuracy\":{s:?}}}}}\n"))
            .collect();
        let ids_text: String = (0..scores.len())
            .map(|i| format!("item-{i:03}\n"))
            .collect();
        let digest = sha(&text);
        items_store::store(&self.sb.state(), TENANT, &digest, text.as_bytes()).unwrap();
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let refs = ItemScoresRef::new(digest, scores.len() as u64, sha(&ids_text));
        let metric = MetricScore::measured(mean, scores.len() as u64, Aggregate::Mean)
            .with_items(Some(refs));
        let eval = self.start(arm, seed, TrialRole::Eval);
        let card = Scorecard::new(
            EXP,
            TENANT,
            subject,
            suite,
            BTreeMap::from([("accuracy".to_string(), metric)]),
            ScoreProvenance::new(&eval.job_id, Vec::new()),
        )
        .with_comparability(BTreeMap::from([(
            EVAL_CODE_KEY.to_string(),
            code.to_string(),
        )]));
        let at = self.tick();
        let id = scorecard::record_at(&self.sb.ledger(), &card, at)
            .unwrap()
            .scorecard_id()
            .to_string();
        let at = self.tick();
        self.append(
            TrialEnded::new(&eval, at, TrialOutcome::Completed).with_scorecard_id(Some(id.clone())),
        );
        id
    }

    /// Score the model `job` trained for `arm`'s seed.
    #[allow(clippy::too_many_arguments)]
    fn score(
        &mut self,
        arm: &str,
        config: &str,
        seed: u64,
        index: u32,
        job: &str,
        model: &str,
        scores: &[f64],
        code: &str,
    ) -> String {
        let subject = ScoredSubject::Trial {
            arm: arm.to_string(),
            trial_id: trial_id(EXP, arm, seed),
            seed,
            seed_index: index,
            run_uid: job.to_string(),
            model_id: model.to_string(),
            config_fingerprint: config.to_string(),
        };
        self.score_as(arm, seed, subject, scores, code, &suite())
    }

    /// Queue, train and score one seed of `arm`: its model and scorecard.
    fn trial(&mut self, arm: &str, seed: u64, index: u32, scores: &[f64]) -> (String, String) {
        let config = fp(arm);
        self.queue(arm, &config, seed, index, &suite());
        let (job, model) = self.train(arm, seed, TrialOutcome::Completed);
        let card = self.score(arm, &config, seed, index, &job, &model, scores, "code-1");
        (model, card)
    }

    fn champion(&mut self, model: &str, arm: &str, seed: u64, cause: ChangeCause, seq: i64) {
        let pins = ChampionPins::new(suite(), fp(arm))
            .with_arm(Some(arm.to_string()))
            .with_seed(Some(seed));
        let to = ChampionRef::new(model)
            .with_arm(Some(arm.to_string()))
            .with_seed(Some(seed));
        let at = self.tick();
        self.append(
            ChampionChanged::new(TENANT, EXP, at, MODEL, cause, to, seq).with_pins(Some(pins)),
        );
    }

    /// The champion: seed 0 of arm `base`, right on half the items.
    fn with_champion(mut self) -> Self {
        self.arm("base", &fp("base"), false);
        let (model, _) = self.trial("base", 0, 0, &weak());
        self.champion(&model, "base", 0, ChangeCause::Set, 1);
        self
    }

    fn src(&self) -> Sources {
        self.sb.src()
    }

    fn record(&self, arm: &str) -> VerdictRecord {
        verdict::record_if_complete(&self.src(), None, EXP, arm).unwrap()
    }

    fn recorded(&self, arm: &str) -> ExpVerdict {
        match self.record(arm) {
            VerdictRecord::Recorded { verdict, .. } => *verdict,
            other => panic!("arm {arm}: {other:?}"),
        }
    }
}

/// The world behind the verdict golden: champion `base` (0.5) and the
/// challenger `conv` (0.9), one seed each, under level auto with two looks.
fn golden_world() -> (World, ExpVerdict) {
    let stats = StatsPolicy::new()
        .with_level(StatsLevel::Auto)
        .with_max_looks(2u32);
    let mut w = World::new(stats).with_champion();
    w.arm("conv", &fp("conv"), false);
    w.trial("conv", 0, 0, &strong());
    let v = w.recorded("conv");
    (w, v)
}

#[test]
fn the_verdict_is_golden_and_recomputes_to_the_same_bytes() {
    let (w, v) = golden_world();
    assert_eq!(pretty(&v), read_golden("exp_verdict_v1.json"));
    assert_eq!(v.decision, Decision::Promote);
    assert_eq!(v.level, StatsLevel::Checkpoint);
    assert_eq!((v.look, v.consumes_look), (1, true));
    assert_eq!((v.looks_left, v.settle_seeds), (1, Some(5)));
    assert_eq!(v.arms_tried, 1);
    assert_eq!(v.algo, blut_stats::ALGO);
    assert!(
        v.seeds[0].scorecard_id.is_some(),
        "the seed row names its scorecard"
    );
    assert_eq!(v.challenger_scorecards.len(), 1);
    assert_eq!(v.champion_scorecards.len(), 1);

    // The same evidence is the same verdict.
    assert_eq!(verdict::evaluate(&w.src(), None, EXP, "conv").unwrap(), v);
    assert!(matches!(w.record("conv"), VerdictRecord::Existing { .. }));
    let again = verdict::recompute(&w.src(), None, EXP, "conv").unwrap();
    assert!(again.equal, "{:?}", again.differences);
    assert!(!again.algo_changed);
    assert_eq!(again.verdict, v);

    // The CLI prints it.
    let (code, json_out, err) = cli(&["blut", "exp", "verdict", EXP, "conv", "--json"]);
    assert_eq!(code, 0, "{err}");
    let mut printed: Value = serde_json::from_str(&json_out).unwrap();
    let head = printed.as_object_mut().unwrap().remove("headline").unwrap();
    assert_eq!(head, serde_json::to_value(headline(&v)).unwrap());
    assert_eq!(printed, serde_json::to_value(&v).unwrap());
    let (code, text, err) = cli(&["blut", "exp", "verdict", EXP, "conv"]);
    assert_eq!(code, 0, "{err}");
    let h = headline(&v);
    assert!(text.starts_with(&h.line), "{text}");
    assert!(text.contains(&format!("next: {}", h.next[0])), "{text}");
    assert!(text.contains("accuracy"), "{text}");
    let (code, text, err) = cli(&["blut", "exp", "verdict", EXP, "conv", "--recompute"]);
    assert_eq!(code, 0, "{err}");
    assert!(text.contains("the same bytes"), "{text}");
    let (code, text, _) = cli(&[
        "blut",
        "exp",
        "verdict",
        EXP,
        "conv",
        "--recompute",
        "--changed-only",
    ]);
    assert_eq!((code, text.as_str()), (0, ""));
    let (code, md, _) = cli(&["blut", "exp", "verdict", EXP, "conv", "--md"]);
    assert_eq!(code, 0);
    assert!(md.contains("| METRIC |"), "{md}");

    // Usage errors exit 2.
    for args in [
        &["blut", "exp", "verdict", EXP, "nosuch"][..],
        &["blut", "exp", "verdict", "nosuch", "conv"],
        &["blut", "exp", "verdict", EXP, "conv", "--changed-only"],
        &["blut", "exp", "verdict", EXP, "conv", "--tenant", "../x"],
    ] {
        assert_eq!(cli(args).0, 2, "{args:?}");
    }

    // A changed item file makes the recomputation fail.
    let digest =
        w.sb.records()
            .iter()
            .find_map(|r| match r {
                ExpRecord::ScorecardRecorded(s)
                    if v.challenger_scorecards.contains(&s.scorecard_id) =>
                {
                    Some(
                        s.scorecard.metrics["accuracy"]
                            .items
                            .clone()
                            .unwrap()
                            .sha256,
                    )
                }
                _ => None,
            })
            .unwrap();
    let file = items_store::path(&w.sb.state(), TENANT, &digest).unwrap();
    let mut permissions = std::fs::metadata(&file).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    std::fs::set_permissions(&file, permissions).unwrap();
    std::fs::write(
        &file,
        "{\"id\":\"item-000\",\"scores\":{\"accuracy\":1.0}}\n",
    )
    .unwrap();
    let (code, _, err) = cli(&["blut", "exp", "verdict", EXP, "conv", "--recompute"]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("was changed"), "{err}");
}

#[test]
fn a_champion_on_another_suite_is_not_comparable() {
    let stats = StatsPolicy::new().with_level(StatsLevel::Checkpoint);
    let mut w = World::new(stats).with_champion();
    let config = fp("wide");
    let other = format!("sha256:{}", sha("suite full"));
    w.arm("wide", &config, false);
    w.queue("wide", &config, 0, 0, &other);
    let (job, model) = w.train("wide", 0, TrialOutcome::Completed);
    let subject = ScoredSubject::Trial {
        arm: "wide".into(),
        trial_id: trial_id(EXP, "wide", 0),
        seed: 0,
        seed_index: 0,
        run_uid: job,
        model_id: model,
        config_fingerprint: config,
    };
    w.score_as("wide", 0, subject, &strong(), "code-1", &other);

    let v = verdict::evaluate(&w.src(), None, EXP, "wide").unwrap();
    let Decision::NotComparable { reasons } = &v.decision else {
        panic!("{:?}", v.decision);
    };
    assert_eq!(reasons[0].key, "suite_hash");
    assert_eq!(reasons[0].champion.as_deref(), Some(suite().as_str()));
    assert!(!v.consumes_look);
    assert!(
        verdict::missing(&w.src(), None, EXP, "wide")
            .unwrap()
            .is_empty()
    );
    let (code, _, err) = cli(&["blut", "exp", "verdict", EXP, "wide"]);
    assert_eq!(code, 3, "{err}");
    assert!(err.contains("not comparable"), "{err}");
}

#[test]
fn a_promoted_challengers_scorecard_is_the_new_champions_evidence() {
    let (mut w, v) = golden_world();
    let conv_card = v.challenger_scorecards[0].clone();
    let conv_model =
        w.sb.records()
            .iter()
            .find_map(|r| match r {
                ExpRecord::ScorecardRecorded(s) if s.scorecard_id == conv_card => {
                    Some(s.scorecard.subject.model_id().to_string())
                }
                _ => None,
            })
            .unwrap();
    w.champion(&conv_model, "conv", 0, ChangeCause::Promote, 2);
    w.arm("deep", &fp("deep"), false);
    w.trial("deep", 0, 0, &first(ITEMS));

    assert!(
        verdict::missing(&w.src(), None, EXP, "deep")
            .unwrap()
            .is_empty()
    );
    let deep = verdict::evaluate(&w.src(), None, EXP, "deep").unwrap();
    assert_eq!(deep.champion_model_id, conv_model);
    assert_eq!(deep.champion_scorecards, [conv_card]);
    assert!(
        !matches!(deep.decision, Decision::NotComparable { .. }),
        "{:?}",
        deep.decision
    );
    assert!(
        deep.metrics[0].champion.is_some(),
        "the champion was tested"
    );
    assert_eq!(deep.look, 1, "a new champion starts the count again");
}

#[test]
fn config_level_rescores_every_champion_seed_after_the_eval_code_changes() {
    let stats = StatsPolicy::new().with_level(StatsLevel::Config);
    let mut w = World::new(stats);
    let base = fp("base");
    w.arm("base", &base, false);
    let mut models = Vec::new();
    for (seed, k) in [(0u64, 20usize), (1, 21), (2, 19), (3, 22)] {
        let (model, _) = w.trial("base", seed, seed as u32, &first(k));
        models.push((seed, model, k));
    }
    w.champion(&models[0].1, "base", 0, ChangeCause::Set, 1);
    // A second model of (base config, seed 1), from the replicate arm.
    let replicate = replicate_arm_name(&base);
    w.arm(&replicate, &base, true);
    w.queue(&replicate, &base, 1, 0, &suite());
    let (rjob, rmodel) = w.train(&replicate, 1, TrialOutcome::Completed);
    w.score(
        &replicate,
        &base,
        1,
        0,
        &rjob,
        &rmodel,
        &first(25),
        "code-1",
    );
    // The arm, scored after the eval code changed.
    let conv = fp("conv");
    w.arm("conv", &conv, false);
    for (seed, k) in [(0u64, 30usize), (1, 31), (2, 29), (3, 32)] {
        w.queue("conv", &conv, seed, seed as u32, &suite());
        let (job, model) = w.train("conv", seed, TrialOutcome::Completed);
        w.score(
            "conv",
            &conv,
            seed,
            seed as u32,
            &job,
            &model,
            &first(k),
            "code-2",
        );
    }

    let needs = verdict::missing(&w.src(), None, EXP, "conv").unwrap();
    let mut listed: Vec<(u64, String)> = needs
        .iter()
        .map(|n| {
            assert_eq!(n.side, Side::Champion);
            (n.seed, n.model_id.clone())
        })
        .collect();
    listed.sort();
    let expected: Vec<(u64, String)> = models.iter().map(|(s, m, _)| (*s, m.clone())).collect();
    assert_eq!(listed, expected, "every champion-config seed, once");
    assert!(matches!(w.record("conv"), VerdictRecord::NotReady { .. }));

    // Rescore them under the new code; the replicate's model too.
    for need in &needs {
        let k = models.iter().find(|(s, ..)| *s == need.seed).unwrap().2;
        w.score_as(
            "conv",
            0,
            need.subject.clone(),
            &first(k),
            "code-2",
            &suite(),
        );
    }
    let subject = ScoredSubject::Trial {
        arm: replicate.clone(),
        trial_id: trial_id(EXP, &replicate, 1),
        seed: 1,
        seed_index: 0,
        run_uid: rjob,
        model_id: rmodel,
        config_fingerprint: base.clone(),
    };
    w.score_as("conv", 0, subject, &first(25), "code-2", &suite());

    assert!(
        verdict::missing(&w.src(), None, EXP, "conv")
            .unwrap()
            .is_empty()
    );
    let v = w.recorded("conv");
    assert_eq!(v.level, StatsLevel::Config);
    assert_eq!(v.decision, Decision::Promote);
    assert_eq!(
        v.metrics[0].method,
        Method::SeedPermutation {
            exact: true,
            n_champion: 4,
            n_challenger: 4
        },
        "two models of one (config, seed) count once"
    );
    assert_eq!(v.champion_scorecards.len(), 4);
}

#[test]
fn looks_are_counted_once_per_evidence_and_per_fingerprint() {
    let stats = StatsPolicy::new().with_level(StatsLevel::Checkpoint);
    let mut w = World::new(stats).with_champion();
    let conv = fp("conv");
    w.arm("conv", &conv, false);

    // The seed failed: indeterminate, and no look is used.
    w.queue("conv", &conv, 0, 0, &suite());
    w.train("conv", 0, TrialOutcome::Failed);
    let first_v = w.recorded("conv");
    let Decision::Indeterminate { needs } = &first_v.decision else {
        panic!("{:?}", first_v.decision);
    };
    assert!(
        needs.note.as_deref().unwrap().contains("rerun seed 0"),
        "{needs:?}"
    );
    assert_eq!((first_v.look, first_v.consumes_look), (1, false));

    // The rerun is still the first look.
    w.queue("conv", &conv, 0, 0, &suite());
    let (job, model) = w.train("conv", 0, TrialOutcome::Completed);
    w.score("conv", &conv, 0, 0, &job, &model, &strong(), "code-1");
    let second = w.recorded("conv");
    assert_eq!(second.decision, Decision::Promote);
    assert_eq!((second.look, second.consumes_look), (1, true));
    assert_eq!(second.looks_left, 0);
    assert_eq!(second.settle_seeds, None);

    // The same evidence again appends nothing.
    let before = w.sb.verdicts();
    assert!(matches!(w.record("conv"), VerdictRecord::Existing { .. }));
    assert_eq!(w.sb.verdicts(), before);

    // A `--rerun` after the one planned look: no look is left.
    w.queue("conv", &conv, 0, 0, &suite());
    let (job, model) = w.train("conv", 0, TrialOutcome::Completed);
    w.score("conv", &conv, 0, 0, &job, &model, &strong(), "code-1");
    let third = w.recorded("conv");
    assert_eq!(third.look, 2);
    assert!(!third.consumes_look);
    let Decision::Indeterminate { needs } = &third.decision else {
        panic!("{:?}", third.decision);
    };
    assert_eq!(
        needs.note.as_deref(),
        Some("this config has used its looks against this champion and suite")
    );

    // An arm with the same config inherits the count.
    w.arm("conv-copy", &conv, false);
    w.queue("conv-copy", &conv, 0, 0, &suite());
    let (job, model) = w.train("conv-copy", 0, TrialOutcome::Completed);
    w.score("conv-copy", &conv, 0, 0, &job, &model, &first(30), "code-1");
    let copy = w.recorded("conv-copy");
    assert_eq!(copy.look, 2);
    assert!(matches!(copy.decision, Decision::Indeterminate { .. }));

    // Another config has its own count.
    w.arm("wide", &fp("wide"), false);
    w.trial("wide", 0, 0, &strong());
    let wide = w.recorded("wide");
    assert_eq!((wide.look, wide.consumes_look), (1, true));
    assert_eq!(wide.decision, Decision::Promote);
}

#[test]
fn an_early_stopped_seed_rejects_once_under_concurrency() {
    let stats = StatsPolicy::new()
        .with_level(StatsLevel::Checkpoint)
        .with_max_looks(2u32);
    let mut w = World::new(stats).with_champion();
    let conv = fp("conv");
    w.arm("conv", &conv, false);
    w.queue("conv", &conv, 0, 0, &suite());
    w.train("conv", 0, TrialOutcome::EarlyStopped);

    let src = w.src();
    let barrier = std::sync::Barrier::new(2);
    let results: Vec<VerdictRecord> = std::thread::scope(|scope| {
        let run = || {
            barrier.wait();
            verdict::record_if_complete(&src, None, EXP, "conv").unwrap()
        };
        let threads = [scope.spawn(run), scope.spawn(run)];
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let recorded: Vec<&ExpVerdict> = results
        .iter()
        .filter_map(|r| match r {
            VerdictRecord::Recorded { verdict, .. } => Some(verdict.as_ref()),
            _ => None,
        })
        .collect();
    assert_eq!(recorded.len(), 1, "{results:?}");
    assert!(
        results
            .iter()
            .any(|r| matches!(r, VerdictRecord::Existing { .. }))
    );
    assert_eq!(w.sb.verdicts(), 1);
    let v = recorded[0];
    assert_eq!(
        v.decision,
        Decision::Reject {
            reasons: vec![RejectReason::EarlyStopped { seed: 0 }]
        }
    );
    assert!(v.consumes_look);
    assert_eq!(v.seeds[0].outcome, TrialOutcome::EarlyStopped);
}

#[test]
fn auto_level_settles_with_more_seeds_and_counts_arms() {
    let stats = StatsPolicy::new()
        .with_level(StatsLevel::Auto)
        .with_max_looks(2u32);
    let mut w = World::new(stats).with_champion();
    let conv = fp("conv");
    w.arm("conv", &conv, false);
    w.trial("conv", 0, 0, &strong());

    // One seed: a checkpoint-level look, and five seeds a side to settle it.
    let one = w.recorded("conv");
    assert_eq!(one.level, StatsLevel::Checkpoint);
    assert_eq!(
        (one.look, one.looks_left, one.settle_seeds),
        (1, 1, Some(5))
    );

    // `submit --seeds 5`: four more seeds a side.
    for seed in 1..5u64 {
        w.trial("conv", seed, seed as u32, &first(29 + seed as usize));
    }
    let base = fp("base");
    let replicate = replicate_arm_name(&base);
    w.arm(&replicate, &base, true);
    for seed in 1..4u64 {
        w.queue(&replicate, &base, seed, seed as u32 - 1, &suite());
        let (job, model) = w.train(&replicate, seed, TrialOutcome::Completed);
        let scores = first(19 + seed as usize);
        w.score(
            &replicate,
            &base,
            seed,
            seed as u32 - 1,
            &job,
            &model,
            &scores,
            "code-1",
        );
    }
    // The champion's fifth seed is still training: no verdict yet.
    w.queue(&replicate, &base, 4, 3, &suite());
    let live = w.start(&replicate, 4, TrialRole::Train);
    match w.record("conv") {
        VerdictRecord::NotReady { reason } => {
            assert!(reason.contains("champion's config"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let at = w.tick();
    w.append(TrialEnded::new(&live, at, TrialOutcome::Completed));
    let model = sha(&format!("model {replicate}.s4 {}", live.job_id));
    w.score(
        &replicate,
        &base,
        4,
        3,
        &live.job_id,
        &model,
        &first(20),
        "code-1",
    );

    let five = w.recorded("conv");
    assert_eq!(five.level, StatsLevel::Config);
    assert_eq!(five.decision, Decision::Promote);
    assert_eq!(
        (five.look, five.looks_left, five.settle_seeds),
        (2, 0, None)
    );
    assert_eq!(five.arms_tried, 1);

    // Two more configs tested against the same champion.
    for arm in ["a2", "a3"] {
        w.arm(arm, &fp(arm), false);
        w.trial(arm, 0, 0, &strong());
    }
    assert_eq!(w.recorded("a2").arms_tried, 2);
    let third = w.recorded("a3");
    assert_eq!(third.arms_tried, 3);
    // A fourth changes nothing about the third.
    w.arm("a4", &fp("a4"), false);
    w.trial("a4", 0, 0, &strong());
    assert_eq!(w.recorded("a4").arms_tried, 4);
    let again = verdict::recompute(&w.src(), None, EXP, "a3").unwrap();
    assert!(again.equal, "{:?}", again.differences);
    assert_eq!(again.verdict, third);
}

#[test]
fn exp_score_records_an_eval_job() {
    let sb = Sandbox::new();
    eval_ledger(&sb);
    sb.copy_job(BLOCK_JOB, BLOCK_JOB);
    let (code, out, err) = cli(&["blut", "exp", "score", EXP, "--job", BLOCK_JOB, "--json"]);
    assert_eq!(code, 0, "{err}");
    let out: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(out["result"], "recorded");
    let (code, out, _) = cli(&["blut", "exp", "score", EXP, "--job", BLOCK_JOB]);
    assert_eq!(code, 0);
    assert!(out.contains("recorded already"), "{out}");
    assert_eq!(
        cli(&["blut", "exp", "score", "other", "--job", BLOCK_JOB]).0,
        2
    );
    assert_eq!(
        cli(&["blut", "exp", "score", EXP, "--job", "no-such-job"]).0,
        2
    );
}

#[test]
fn compare_refuses_non_finite_values() {
    use blut::run_ledger::{Arm, Verdict, compare};
    let arm = |label: &str, values: &[f64]| Arm {
        label: label.into(),
        values: values.to_vec(),
    };
    for bad in [f64::NAN, f64::INFINITY] {
        let c = compare(
            "m",
            &arm("a", &[0.1, 0.2, 0.3, 0.4]),
            &arm("b", &[0.9, bad, 0.95, 0.85]),
            0.05,
        );
        let Verdict::Indeterminate { reason, .. } = &c.verdict else {
            panic!("{bad}: {:?}", c.verdict);
        };
        assert!(reason.contains("not finite"), "{reason}");
    }
    // Finite input is decided as before: a clean split of 4 a side.
    let c = compare(
        "m",
        &arm("a", &[0.1, 0.2, 0.3, 0.4]),
        &arm("b", &[0.9, 0.8, 0.95, 0.85]),
        0.05,
    );
    assert_eq!(
        c.verdict,
        Verdict::Decided {
            p_value: 2.0 / 70.0,
            significant: true
        }
    );
}

// ── the CLI ─────────────────────────────────────────────────────────

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(
        blut::framework::cookbook::Catalog::new(),
        args,
    ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `args` in a child process: its exit code, what it printed and its
/// errors.
fn cli(args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().unwrap_or(-1), body, stderr)
}

// ── goldens ─────────────────────────────────────────────────────────

#[test]
#[ignore = "writes the goldens; run only for an intended change"]
fn regenerate_goldens() {
    let card = {
        let sb = Sandbox::new();
        pretty(&golden_scorecard(&sb))
    };
    let (_w, v) = golden_world();
    let dir = root().join("tests/goldens");
    std::fs::write(dir.join("exp_scorecard_v1.json"), card).unwrap();
    std::fs::write(dir.join("exp_verdict_v1.json"), pretty(&v)).unwrap();
}
