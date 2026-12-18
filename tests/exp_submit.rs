// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-submit (BLUT 0.4): `blut exp submit`, `approve`, `cancel`,
//! `pause`, `unpause`, `resume` and `exp champion set|rescore|replicate`
//! (docs/EXPERIMENTS.md §9 "EX-submit"). Only the public API and `run_from`
//! are used.
//!
//! Each test makes the project of tests/fixtures/exp_preflight/digits
//! (stdlib scripts, an empty virtual environment) in a sandbox. Trials run in
//! the foreground on the CPU, without containment and without broker.toml;
//! detached starts go to the systemd-run stand-in
//! tests/fixtures/exp/systemd-run-shim.sh, which starts nothing. No test
//! launches a GPU job: the budget test queues GPU trials and starts none.
//! Wall-clock times are never asserted.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use std::collections::BTreeSet;
use std::path::PathBuf;

use blut::exp::submit::{Start, SubmitRequest};
use blut::framework::Registry;
use blut_types::experiment::{
    ArmCreated, ExpRecord, TrialPurpose, TrialQueued, TrialRefusal, TrialRole,
};
use sandbox::{Sandbox, blut};

const EXP: &str = "digits";

fn spec_path(sb: &Sandbox, exp: &str) -> PathBuf {
    sb.project()
        .join("experiments")
        .join(exp)
        .join("experiment.toml")
}

/// Rewrite `exp`'s experiment.toml with `edit`.
fn edit_spec(sb: &Sandbox, exp: &str, edit: impl FnOnce(String) -> String) {
    let path = spec_path(sb, exp);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, edit(text)).unwrap();
}

/// Put top-level `line` (`key = value`) first in `exp`'s experiment.toml.
fn top_level(sb: &Sandbox, exp: &str, line: &str) {
    edit_spec(sb, exp, |text| format!("{line}\n{text}"));
}

/// Add table `[table]` with `body` to `exp`'s experiment.toml.
fn table(sb: &Sandbox, exp: &str, table: &str, body: &str) {
    edit_spec(sb, exp, |text| format!("{text}\n[{table}]\n{body}\n"));
}

/// `exp arm new <EXP> <name> --script <script>` (its preflight runs).
async fn arm(name: &str, script: &str) {
    arm_with(name, script, &[]).await;
}

/// [`arm`] with more flags (`--set width=64`).
async fn arm_with(name: &str, script: &str, more: &[&str]) {
    let mut args = vec![
        "exp",
        "arm",
        "new",
        EXP,
        name,
        "--hypothesis",
        "a change helps",
        "--from",
        "defaults",
        "--script",
        script,
    ];
    args.extend_from_slice(more);
    let (code, error) = blut(&args).await;
    assert_eq!(code, 0, "exp arm new {name}: {error}");
}

/// Arm `wide`: train.py at width 64, a config of its own.
async fn wide() {
    arm_with("wide", "train.py", &["--set", "width=64"]).await;
}

/// `exp champion set <EXP> --train --seeds 1 --foreground`.
async fn first_champion() {
    let (code, error) = blut(&[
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
    .await;
    assert_eq!(code, 0, "champion set --train: {error}");
}

/// `exp init`, the first champion trained in the foreground, then arm
/// `conv` (train_v2.py).
async fn with_champion_and_conv(sb: &Sandbox) {
    sb.init(EXP, "train.py", "score.py:score").await;
    first_champion().await;
    arm("conv", "train_v2.py").await;
}

/// The registry `run_from` builds: the built-in `commands` cookbook runs
/// script nodes.
fn registry() -> Registry {
    let mut reg = Registry::new();
    blut::commands::register(&mut reg);
    reg
}

async fn submit(req: SubmitRequest) -> anyhow::Result<blut_types::experiment::SubmitReport> {
    Box::pin(blut::exp::submit::submit(&registry(), &req)).await
}

fn queued_of(sb: &Sandbox, arm: &str) -> Vec<TrialQueued> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q) if q.arm == arm => Some(q),
            _ => None,
        })
        .collect()
}

fn created_of(sb: &Sandbox, arm: &str) -> Vec<ArmCreated> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ArmCreated(a) if a.arm == arm => Some(a),
            _ => None,
        })
        .collect()
}

fn kinds(sb: &Sandbox, since: usize) -> Vec<String> {
    sb.records()
        .iter()
        .skip(since)
        .map(|r| r.kind_name().to_string())
        .collect()
}

fn exit_code(error: &anyhow::Error) -> i32 {
    blut::cli::exit_code_of(error)
}

/// Point systemd-run and systemctl at the stand-in; its folder.
fn use_shim(sb: &Sandbox) -> PathBuf {
    let shim =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp/systemd-run-shim.sh");
    let dir = sb.path().join("shim");
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: the sandbox holds the environment lock; it restores the two
    // BLUT_ variables when dropped.
    unsafe {
        std::env::set_var("BLUT_SYSTEMD_RUN", &shim);
        std::env::set_var("BLUT_SYSTEMCTL", &shim);
        std::env::set_var("SHIM_DIR", &dir);
    }
    dir
}

/// The units the stand-in started, in order.
fn shim_units(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("calls"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.strip_prefix("--unit=").map(str::to_string))
        .collect()
}

/// Foreground, two arms × three seeds: everything is registered before the
/// first trial line, the trials are queued in seed order, each arm gets one
/// verdict, and a second submit queues nothing.
#[tokio::test]
async fn foreground_two_arms_three_seeds() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    wide().await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    let before = sb.records().len();

    let (code, error) = blut(&[
        "exp",
        "submit",
        EXP,
        "conv",
        "wide",
        "--seeds",
        "3",
        "--foreground",
        "--no-follow",
    ])
    .await;
    assert_eq!(code, 0, "{error}");

    let new = kinds(&sb, before);
    let first_queued = new.iter().position(|k| k == "trial_queued").unwrap();
    let last_created = new.iter().rposition(|k| k == "arm_created").unwrap();
    assert!(
        last_created < first_queued,
        "an arm was registered after its trials: {new:?}"
    );
    assert_eq!(new.iter().filter(|k| *k == "trial_queued").count(), 6);
    for name in ["conv", "wide"] {
        let q = queued_of(&sb, name);
        let seeds: Vec<u64> = q.iter().map(|q| q.seed).collect();
        assert_eq!(seeds, vec![0, 1, 2], "{name}");
        assert!(q.iter().all(|q| q.champion.is_some()));
    }
    let records = sb.records();
    let ends_ok = records
        .iter()
        .filter(|r| matches!(r, ExpRecord::TrialEnded(e) if e.role == TrialRole::Eval))
        .count();
    assert!(ends_ok >= 6, "every trial was scored: {ends_ok}");
    for name in ["conv", "wide"] {
        let verdicts = records
            .iter()
            .filter(|r| matches!(r, ExpRecord::VerdictRecorded(v) if v.verdict.arm == name))
            .count();
        assert_eq!(verdicts, 1, "one verdict for {name}");
    }

    // Idempotent: the same submit queues nothing and starts nothing.
    let before = sb.records().len();
    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into(), "wide".into()])
            .with_seeds(Some(3))
            .with_start(Start::Foreground),
    )
    .await
    .unwrap();
    assert!(report.queued.is_empty(), "{report:?}");
    assert_eq!(report.skipped_done.len(), 6, "{report:?}");
    assert_eq!(kinds(&sb, before), Vec::<String>::new());
}

/// A budget that holds six one-hour GPU trials refuses the seventh at
/// submit, recording `trial_queued` then `trial_refused`. Nothing starts.
#[tokio::test]
async fn the_seventh_trial_is_refused_over_budget() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    wide().await;
    arm_with("deep", "train_v2.py", &["--set", "width=512"]).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
            .replace("gpu_hours = \"unlimited\"", "gpu_hours = 6.5")
    });
    table(&sb, EXP, "trial", "needs = \"gpu=1\"");
    // Each trains in 50 min by its preflight: 60 GPU-min projected with the
    // margin, so 6.5 GPU-hours hold six of them.
    for name in ["conv", "wide", "deep"] {
        fake_estimate(&sb, name, 3_000_000);
    }
    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into(), "wide".into()])
            .with_seeds(Some(3))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    assert_eq!(report.queued.len(), 6, "{report:?}");
    assert!(report.refused.is_empty(), "{report:?}");
    let projected: BTreeSet<u64> = queued_of(&sb, "conv")
        .iter()
        .map(|q| q.projected_gpu_ms)
        .collect();
    assert_eq!(projected, BTreeSet::from([3_600_000]));

    let report = submit(
        SubmitRequest::new(EXP, vec!["deep".into()])
            .with_seeds(Some(1))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    assert!(report.queued.is_empty(), "{report:?}");
    assert_eq!(report.refused.len(), 1, "{report:?}");
    assert!(matches!(report.refused[0].1, TrialRefusal::Budget { .. }));
    let tail = kinds(&sb, sb.records().len() - 2);
    assert_eq!(tail, vec!["trial_queued", "trial_refused"]);
    assert!(
        !sb.records().iter().any(
            |r| matches!(r, ExpRecord::TrialStarted(s) if s.trial_id.contains(".conv.")
                || s.trial_id.contains(".wide.") || s.trial_id.contains(".deep."))
        ),
        "a GPU trial started"
    );

    // Through the CLI a refusal exits 1.
    let (code, _) = blut(&["exp", "submit", EXP, "deep", "--seeds", "1", "--no-follow"]).await;
    // Detached needs a user manager; there is none here.
    assert_eq!(code, 2);
}

/// Detached, through the systemd-run stand-in: drivers start round-robin
/// across arms, at most `max_parallel` of them.
#[tokio::test]
async fn detached_spawns_round_robin_up_to_max_parallel() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    wide().await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    top_level(&sb, EXP, "max_parallel = 3");
    let shim = use_shim(&sb);

    let (code, error) = blut(&[
        "exp",
        "submit",
        EXP,
        "conv",
        "wide",
        "--seeds",
        "2",
        "--no-follow",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let units = shim_units(&shim);
    let expected: Vec<String> = [("conv", 0), ("wide", 0), ("conv", 1)]
        .iter()
        .map(|(arm, seed)| blut::exp::unit::driver_unit_name(EXP, &format!("{EXP}.{arm}.s{seed}")))
        .collect();
    assert_eq!(units, expected);

    // Again: the three live units hold their places; nothing more starts.
    let (code, error) = blut(&["exp", "resume", EXP]).await;
    assert_eq!(code, 0, "{error}");
    assert_eq!(shim_units(&shim).len(), 3);
}

/// `approval = "each_launch"`: submit starts nothing; approving one trial
/// starts exactly that one.
#[tokio::test]
async fn each_launch_waits_for_approve() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
            .replace(
                "promotion = \"approve\"",
                "promotion = \"approve\"\napproval = \"each_launch\"",
            )
    });
    let shim = use_shim(&sb);

    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(2))
            .with_start(Start::Detached),
    )
    .await
    .unwrap();
    assert_eq!(report.awaiting_approval.len(), 2, "{report:?}");
    assert!(
        shim_units(&shim).is_empty(),
        "a unit started before approval"
    );

    let trial = format!("{EXP}.conv.s0");
    let (code, error) = blut(&["exp", "approve", EXP, &trial]).await;
    assert_eq!(code, 0, "{error}");
    assert_eq!(
        shim_units(&shim),
        vec![blut::exp::unit::driver_unit_name(EXP, &trial)]
    );
    assert!(
        sb.records()
            .iter()
            .any(|r| matches!(r, ExpRecord::TrialApproved(a) if a.trial_id == trial))
    );
}

/// Interactive and ci classes are refused when the spec is read; with no
/// user systemd manager a detached submit says to use --foreground, and
/// writes nothing.
#[tokio::test]
async fn classes_and_a_missing_user_bus_are_refused() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    let before = sb.records().len();
    let (code, error) = blut(&["exp", "submit", EXP, "conv", "--no-follow"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("--foreground"), "{error}");
    assert_eq!(sb.records().len(), before);

    for class in ["interactive", "ci"] {
        let saved = std::fs::read_to_string(spec_path(&sb, EXP)).unwrap();
        top_level(&sb, EXP, &format!("class = \"{class}\""));
        let (code, error) = blut(&["exp", "submit", EXP, "conv", "--foreground"]).await;
        assert_eq!(code, 2, "class {class}: {error}");
        assert_eq!(sb.records().len(), before, "class {class} wrote");
        std::fs::write(spec_path(&sb, EXP), saved).unwrap();
    }
}

/// `--rerun` needs `--reason`; with one, the finished trial is queued again
/// and its `trial_queued` carries the reason.
#[tokio::test]
async fn rerun_needs_a_reason_and_records_it() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    let (code, error) = blut(&["exp", "submit", EXP, "conv", "--seeds", "1", "--foreground"]).await;
    assert_eq!(code, 0, "{error}");

    let before = sb.records().len();
    let (code, error) = blut(&[
        "exp",
        "submit",
        EXP,
        "conv",
        "--seeds",
        "1",
        "--foreground",
        "--rerun",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("--reason"), "{error}");
    assert_eq!(sb.records().len(), before);

    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(1))
            .with_rerun(true, Some("flaky disk".into()))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    assert_eq!(report.queued, vec![format!("{EXP}.conv.s0")]);
    let last = queued_of(&sb, "conv").pop().unwrap();
    assert_eq!(last.rerun_reason.as_deref(), Some("flaky disk"));
}

/// Append a copy of the newest preflight of `arm` with an estimate of
/// `wall_ms`, for the config the arm's files give now.
fn fake_estimate(sb: &Sandbox, arm: &str, wall_ms: u64) {
    let fp = sb
        .preflights()
        .into_iter()
        .rev()
        .find(|p| p.arm == arm)
        .expect("a preflight of the arm")
        .config_fingerprint;
    let text = std::fs::read_to_string(sb.ledger()).unwrap();
    let mut value: serde_json::Value = text
        .lines()
        .rev()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|v| {
            v.get("config_fingerprint").and_then(|f| f.as_str()) == Some(fp.as_str())
                && v.get("estimate").is_some_and(|e| !e.is_null())
        })
        .expect("a preflight with an estimate");
    value["estimate"]["wall_ms"] = serde_json::json!(wall_ms);
    value["config_fingerprint"] = serde_json::json!(fingerprint_now(sb, arm));
    let mut out = serde_json::to_string(&value).unwrap();
    out.push('\n');
    use std::io::Write as _;
    std::fs::OpenOptions::new()
        .append(true)
        .open(sb.ledger())
        .unwrap()
        .write_all(out.as_bytes())
        .unwrap();
}

/// The config fingerprint of `arm` as its files and the experiment give it
/// now.
fn fingerprint_now(sb: &Sandbox, arm: &str) -> String {
    use blut::exp::arms::{self, ArmContext, ResolveOptions};
    let dir = sb.project().join("experiments").join(EXP);
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = blut::exp::champion::Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let (_, resolved) =
        arms::resolve_named(&registry(), &ctx, arm, &ResolveOptions::new()).unwrap();
    resolved.fingerprint
}

/// The default seed count follows the preflight estimate: 14 s → every
/// listed seed (five), 3 h → one; no estimate → one.
#[tokio::test]
async fn seed_count_follows_the_estimate() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    wide().await;
    // The arms must be registered for their fingerprints.
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    fake_estimate(&sb, "conv", 14_000);
    let report = submit(SubmitRequest::new(EXP, vec!["conv".into()]).with_start(Start::Queued))
        .await
        .unwrap();
    assert_eq!(report.queued.len(), 5, "{report:?}");

    fake_estimate(&sb, "wide", 3 * 3_600_000);
    let report = submit(SubmitRequest::new(EXP, vec!["wide".into()]).with_start(Start::Queued))
        .await
        .unwrap();
    assert_eq!(report.queued.len(), 1, "{report:?}");
}

/// An arm with no preflight has no estimate: one seed.
#[tokio::test]
async fn no_estimate_queues_one_seed() {
    let sb = Sandbox::new();
    sb.init(EXP, "train.py", "score.py:score").await;
    first_champion().await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    arm_with("conv", "train_v2.py", &["--no-preflight"]).await;
    let report = submit(SubmitRequest::new(EXP, vec!["conv".into()]).with_start(Start::Queued))
        .await
        .unwrap();
    assert_eq!(report.queued.len(), 1, "{report:?}");
}

/// Under a config-level policy, `--seeds 8` against a champion whose config
/// has five seeds queues three replicates of it, with seeds it never used.
#[tokio::test]
async fn seeds_eight_against_five_queues_three_replicates() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"config\"")
    });
    let (code, error) = blut(&[
        "exp",
        "champion",
        "replicate",
        EXP,
        "--seeds",
        "4",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(8))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    let replicate: Vec<TrialQueued> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q) if q.arm.starts_with("champion-r-") => Some(q),
            _ => None,
        })
        .collect();
    let seeds: Vec<u64> = replicate.iter().map(|q| q.seed).collect();
    // Four from `replicate` (1..=4), then three more (5, 6, 7).
    assert_eq!(seeds, vec![1, 2, 3, 4, 5, 6, 7], "{report:?}");
    let unique: BTreeSet<u64> = seeds.iter().copied().collect();
    assert_eq!(unique.len(), seeds.len());
}

/// A script that ignores its seed refuses `--seeds 2`.
#[tokio::test]
async fn a_script_without_a_seed_refuses_two_seeds() {
    let sb = Sandbox::new();
    sb.use_variant("train_noseed.py", "train_noseed.py");
    with_champion_and_conv(&sb).await;
    // Its preflight would refuse it already; submit must too.
    arm_with("noseed", "train_noseed.py", &["--no-preflight"]).await;
    let before = sb.records().len();
    let error = submit(
        SubmitRequest::new(EXP, vec!["noseed".into()])
            .with_seeds(Some(2))
            .with_start(Start::Queued),
    )
    .await
    .unwrap_err();
    assert_eq!(exit_code(&error), 2, "{error:#}");
    assert!(format!("{error:#}").contains("seed"), "{error:#}");
    assert_eq!(sb.records().len(), before);
}

/// Editing the script after submit changes no queued trial's code: the
/// arm's revision is the one submitted.
#[tokio::test]
async fn editing_the_script_after_submit_keeps_the_code() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(2))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    let code = created_of(&sb, "conv")[0]
        .resolved
        .target
        .clone()
        .unwrap()
        .code;
    let script = sb.project().join("train_v2.py");
    let text = std::fs::read_to_string(&script).unwrap();
    std::fs::write(&script, format!("{text}\n# changed\n")).unwrap();

    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(2))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    assert_eq!(report.skipped_live.len(), 2, "{report:?}");
    let created = created_of(&sb, "conv");
    assert_eq!(created.len(), 1, "a second revision");
    assert_eq!(created[0].resolved.target.clone().unwrap().code, code);
}

/// A changed score.py refuses submit with the rescore hint and appends
/// nothing; after `champion rescore` the submit goes through.
#[tokio::test]
async fn a_changed_scorer_needs_a_rescore() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    let score = sb.project().join("score.py");
    let text = std::fs::read_to_string(&score).unwrap();
    std::fs::write(&score, format!("{text}\n# changed\n")).unwrap();
    let before = sb.records().len();

    let (code, error) = blut(&["exp", "submit", EXP, "conv", "--foreground"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("champion rescore"), "{error}");
    assert_eq!(sb.records().len(), before, "a refused submit wrote");

    let (code, error) = blut(&["exp", "champion", "rescore", EXP, "--foreground"]).await;
    assert_eq!(code, 0, "{error}");
    assert!(sb.records().iter().any(|r| matches!(r,
        ExpRecord::TrialQueued(q) if q.purpose == TrialPurpose::ChampionRescore)));
    let report = submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(1))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    assert_eq!(report.queued.len(), 1, "{report:?}");
}

/// `champion set --train` ends with a champion that has an origin and can
/// be replicated; a second call is refused.
#[tokio::test]
async fn champion_set_train_then_replicate() {
    let sb = Sandbox::new();
    sb.init(EXP, "train.py", "score.py:score").await;
    first_champion().await;
    let records = sb.records();
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ChampionChanged(_)))
    );
    let zero = created_of(&sb, "champion-0");
    assert_eq!(zero.len(), 1);

    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        "--train",
        "--foreground",
        "--reason",
        "again",
    ])
    .await;
    assert_eq!(code, 2, "{error}");

    let (code, error) = blut(&[
        "exp",
        "champion",
        "replicate",
        EXP,
        "--seeds",
        "2",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let replicate: Vec<TrialQueued> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q) if q.arm.starts_with("champion-r-") => Some(q),
            _ => None,
        })
        .collect();
    assert_eq!(replicate.len(), 2);
    assert!(
        replicate.iter().all(|q| q.seed != 0),
        "seed 0 trained already"
    );
    assert!(
        replicate
            .iter()
            .all(|q| q.config_fingerprint == zero[0].config_fingerprint)
    );
    let arms: BTreeSet<&str> = replicate.iter().map(|q| q.arm.as_str()).collect();
    assert_eq!(arms.len(), 1, "one arm per champion fingerprint");

    // Again: new seeds on the same arm.
    let (code, error) = blut(&[
        "exp",
        "champion",
        "replicate",
        EXP,
        "--seeds",
        "1",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let seeds: Vec<u64> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q) if q.arm.starts_with("champion-r-") => Some(q.seed),
            _ => None,
        })
        .collect();
    let unique: BTreeSet<u64> = seeds.iter().copied().collect();
    assert_eq!(unique.len(), seeds.len(), "a seed repeated: {seeds:?}");
}

/// When champion-0 fails in training, the same command after an edit
/// succeeds with revision 2.
#[tokio::test]
async fn a_failed_champion_zero_trains_again_as_revision_two() {
    let sb = Sandbox::new();
    sb.init(EXP, "train.py", "score.py:score").await;
    table(&sb, EXP, "preflight", "enabled = false");
    let script = sb.project().join("train.py");
    let good = std::fs::read_to_string(&script).unwrap();
    let broken = good.replacen(
        "    rng = random.Random(a.seed)",
        "    raise SystemExit(\"broken\")\n    rng = random.Random(a.seed)",
        1,
    );
    assert_ne!(broken, good);
    std::fs::write(&script, &broken).unwrap();
    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        "--train",
        "--seeds",
        "1",
        "--foreground",
        "--reason",
        "first",
    ])
    .await;
    assert_eq!(code, 0, "the driver records the failure: {error}");
    assert!(
        !sb.records()
            .iter()
            .any(|r| matches!(r, ExpRecord::ChampionChanged(_)))
    );

    std::fs::write(&script, &good).unwrap();
    first_champion().await;
    let zero = created_of(&sb, "champion-0");
    assert_eq!(zero.last().unwrap().revision, 2, "{zero:#?}");
    assert!(
        sb.records()
            .iter()
            .any(|r| matches!(r, ExpRecord::ChampionChanged(_)))
    );
}

/// A plain job, not a trial: champion-0's train plan run with `blut recipe
/// run`. Its id.
async fn plain_job(sb: &Sandbox) -> String {
    use blut::exp::arms::{self, ArmContext};
    use blut_types::experiment::TrialMarker;
    let reg = registry();
    let dir = sb.project().join("experiments").join(EXP);
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = blut::exp::champion::Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let engine = arms::resolve_bootstrap(&reg, &ctx).unwrap();
    let marker = TrialMarker::new(
        EXP,
        &ctx.tenant,
        "champion-0",
        0,
        0,
        TrialRole::Train,
        TrialPurpose::ChampionBootstrap,
    );
    let tspec = blut::exp::trial::trial_spec(&ctx.spec, &engine.resolved, &marker, None);
    let args = blut::exp::trial::trial_args(&tspec).unwrap().to_string();
    let jobs = sb.path().join("jobs");
    let before: BTreeSet<_> = std::fs::read_dir(&jobs)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    let (code, error) = blut(&["recipe", "run", &tspec.recipe, "--args", &args]).await;
    assert_eq!(code, 0, "recipe run: {error}");
    let after: Vec<_> = std::fs::read_dir(&jobs)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| !before.contains(n))
        .collect();
    assert_eq!(after.len(), 1, "{after:?}");
    after[0].to_string_lossy().into_owned()
}

/// `champion set job:<id>` adopts a job that exists: a bootstrap trial of
/// `champion-0` scores its checkpoint without training, and the driver sets
/// the champion. A second set is refused; a bare hash with no scorecard and
/// no origin is refused.
#[tokio::test]
async fn champion_set_adopts_a_job() {
    let sb = Sandbox::new();
    sb.init(EXP, "train.py", "score.py:score").await;
    let job = plain_job(&sb).await;

    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        "sha256:00000000",
        "--reason",
        "no origin",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 2, "{error}");

    let reference = format!("job:{job}");
    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        &reference,
        "--reason",
        "adopt",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let records = sb.records();
    let queued: Vec<&TrialQueued> = records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q) => Some(q),
            _ => None,
        })
        .collect();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0].purpose, TrialPurpose::ChampionBootstrap);
    assert_eq!(queued[0].arm, "champion-0");
    let trained = records.iter().any(|r| {
        matches!(r,
        ExpRecord::TrialStarted(s) if s.job_id != job && s.role == TrialRole::Train)
    });
    assert!(!trained, "an adopted job was trained again");
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ChampionChanged(_)))
    );

    let (code, error) = blut(&[
        "exp",
        "champion",
        "set",
        EXP,
        &reference,
        "--reason",
        "again",
        "--foreground",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
}

/// cancel stops queued trials from starting; pause and unpause record
/// their state.
#[tokio::test]
async fn cancel_pause_unpause() {
    let sb = Sandbox::new();
    with_champion_and_conv(&sb).await;
    edit_spec(&sb, EXP, |t| {
        t.replace("level = \"auto\"", "level = \"checkpoint\"")
    });
    submit(
        SubmitRequest::new(EXP, vec!["conv".into()])
            .with_seeds(Some(2))
            .with_start(Start::Queued),
    )
    .await
    .unwrap();
    for verb in ["pause", "unpause", "cancel"] {
        let (code, error) = blut(&["exp", verb, EXP]).await;
        assert_eq!(code, 0, "{verb}: {error}");
    }
    let states: Vec<String> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ExperimentState(s) => Some(format!("{:?}", s.state)),
            _ => None,
        })
        .collect();
    assert_eq!(states, vec!["Paused", "Resumed", "Cancelled"]);
    // Nothing is left to start.
    let (code, error) = blut(&["exp", "resume", EXP, "--foreground"]).await;
    assert_eq!(code, 0, "{error}");
    assert!(
        !sb.records().iter().any(|r| matches!(r,
            ExpRecord::TrialStarted(s) if s.trial_id.contains(".conv."))),
        "a cancelled trial started"
    );
}
