// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The owner's path from a plain script to a verdict, end to end (package
//! CF-examples, docs/EXPERIMENTS.md §9 "CF-examples").
//!
//! The project is tests/fixtures/script_arm: the standard-library twin of
//! examples/script-arm (CI has no torch). Its accuracy is `GAIN` above a base
//! plus `SPREAD` of seed noise, so each arm is made the way a person makes
//! one, by copying `train.py` and editing a line. Every command runs in this
//! process with `--foreground`, except where its printed output is the thing
//! checked: those run the CLI in a child process (`cli_child`). Trials run on
//! the CPU without containment, with no broker.toml and no GPU; detached
//! starts go to tests/fixtures/exp/systemd-run-shim.sh, which starts nothing.
//! Each test prints its wall time; no time is asserted.
//!
//! Goldens: tests/goldens/exp/script_e2e_headlines.txt, and the command
//! blocks of docs/FIRST_EXPERIMENT.md. Rewrite both with
//! `BLUT_EXP_E2E_REGENERATE=1 cargo test --test exp_script_e2e`, and only for
//! an intended change.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use std::path::{Path, PathBuf};
use std::time::Instant;

use blut_types::experiment::{
    ArmCreated, ExpRecord, ExpVerdict, HeadlineWord, TrialOutcome, TrialRole, headline,
};
use sandbox::{Sandbox, blut};
use serde_json::Value;

const EXP: &str = "digits";
const REGENERATE: &str = "BLUT_EXP_E2E_REGENERATE";
const HEADLINES: &str = "tests/goldens/exp/script_e2e_headlines.txt";
const GUIDE: &str = "docs/FIRST_EXPERIMENT.md";
const CHILD_ARGS_ENV: &str = "BLUT_EXP_SCRIPT_E2E_CLI_ARGS";
const BEGIN: &str = "EXP-SCRIPT-E2E-CLI-BEGIN";
const END: &str = "EXP-SCRIPT-E2E-CLI-END";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn twin() -> PathBuf {
    repo().join("tests/fixtures/script_arm")
}

fn regenerate() -> bool {
    std::env::var_os(REGENERATE).is_some_and(|v| v == "1")
}

/// A sandbox whose project is the twin.
fn project() -> Sandbox {
    let sb = Sandbox::new();
    for rel in [
        "train.py",
        "train_v2.py",
        "score.py",
        "data/train.txt",
        "data/test.txt",
    ] {
        sandbox::copy(&twin().join(rel), &sb.project().join(rel));
    }
    sb
}

/// Write `name` in the project: `train.py` with each `(from, to)` replaced
/// once. A replacement that finds nothing fails the test.
fn variant(sb: &Sandbox, name: &str, edits: &[(&str, String)]) {
    let mut text = std::fs::read_to_string(sb.project().join("train.py")).unwrap();
    for (from, to) in edits {
        assert!(text.contains(from), "train.py has no `{from}`");
        text = text.replacen(from, to.as_str(), 1);
    }
    std::fs::write(sb.project().join(name), text).unwrap();
}

/// The edit `from` to `to`.
fn edit<'a>(from: &'a str, to: &str) -> (&'a str, String) {
    (from, to.to_string())
}

fn gain(value: &str) -> (&'static str, String) {
    ("GAIN = 0.0\n", format!("GAIN = {value}\n"))
}

fn ok(step: &str, (code, error): (i32, String)) {
    assert_eq!(code, 0, "{step}: {error}");
}

/// `blut exp try FILE --foreground --no-follow MORE…`.
async fn try_file(file: &str, more: &[&str]) {
    let mut args = vec!["exp", "try", file, "--foreground", "--no-follow"];
    args.extend_from_slice(more);
    ok(&format!("exp try {file}"), blut(&args).await);
}

/// `blut exp init EXP --script train.py …`, then the first champion over
/// `seeds` seeds.
async fn first_champion(sb: &Sandbox, exp: &str, script: &str, seeds: &str) {
    sb.init(exp, script, "score.py:score").await;
    ok(
        "exp champion set --train",
        blut(&[
            "exp",
            "champion",
            "set",
            exp,
            "--train",
            "--seeds",
            seeds,
            "--foreground",
            "--reason",
            "first baseline",
        ])
        .await,
    );
}

fn created_of(sb: &Sandbox, exp: &str, arm: &str) -> Vec<ArmCreated> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ArmCreated(a) if a.experiment == exp && a.arm == arm => Some(a),
            _ => None,
        })
        .collect()
}

fn verdict_of(sb: &Sandbox, arm: &str) -> ExpVerdict {
    sb.records()
        .into_iter()
        .rev()
        .find_map(|r| match r {
            ExpRecord::VerdictRecorded(v) if v.verdict.arm == arm => Some(v.verdict),
            _ => None,
        })
        .unwrap_or_else(|| panic!("arm {arm} has no verdict"))
}

/// The outcomes of `trial`'s train jobs, oldest first.
fn train_outcomes(sb: &Sandbox, trial: &str) -> Vec<TrialOutcome> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialEnded(e) if e.trial_id == trial && e.role == TrialRole::Train => {
                Some(e.outcome)
            }
            _ => None,
        })
        .collect()
}

/// The model.json the newest train job of `trial` wrote.
fn trained_model(sb: &Sandbox, trial: &str) -> Value {
    let job = sb
        .records()
        .into_iter()
        .rev()
        .find_map(|r| match r {
            ExpRecord::TrialStarted(s) if s.trial_id == trial && s.role == TrialRole::Train => {
                Some(s.job_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("{trial} has no train job"));
    let stages = sb.path().join("jobs").join(&job).join("stages");
    let found = std::fs::read_dir(&stages)
        .unwrap()
        .map(|e| e.unwrap().path().join("out/model.json"))
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("{} holds no out/model.json", stages.display()));
    serde_json::from_slice(&std::fs::read(found).unwrap()).unwrap()
}

/// The code snapshot an arm's newest revision trains.
fn code_of(created: &ArmCreated) -> String {
    created
        .resolved
        .target
        .as_ref()
        .and_then(|t| t.code.clone())
        .unwrap_or_else(|| panic!("arm {} has no code snapshot", created.arm))
}

fn golden(rel: &str, actual: &str) {
    let path = repo().join(rel);
    if regenerate() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; run with {REGENERATE}=1", path.display()));
    assert_eq!(
        expected, actual,
        "{rel} differs; if the change is intended, run with {REGENERATE}=1"
    );
}

/// Point systemd-run and systemctl at the stand-in, which starts nothing.
fn use_shim(sb: &Sandbox) {
    let shim = repo().join("tests/fixtures/exp/systemd-run-shim.sh");
    let dir = sb.path().join("shim");
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: the sandbox holds the environment lock and restores the two
    // BLUT_ variables when dropped. SHIM_DIR is only read by the stand-in.
    unsafe {
        std::env::set_var("BLUT_SYSTEMD_RUN", &shim);
        std::env::set_var("BLUT_SYSTEMCTL", &shim);
        std::env::set_var("SHIM_DIR", &dir);
    }
}

// ── the CLI in a child process ──────────────────────────────────────

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let mut args: Vec<String> = serde_json::from_str(&args).unwrap();
    args.insert(0, "blut".to_string());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(blut::framework::Registry::new(), args));
    if let Err(error) = &result {
        eprintln!("Error: {error:#}");
    }
    println!("{END}");
    if let Err(error) = result {
        std::process::exit(blut::cli::exit_code_of(&error).max(1));
    }
}

/// What a child printed, stdout and stderr in one stream, in order.
struct Printed {
    code: i32,
    text: String,
}

/// `blut ARGS…` in a child process in the project, with this process's
/// environment (the sandbox's).
fn child(sb: &Sandbox, args: &[&str]) -> Printed {
    let (mut reader, writer) = std::io::pipe().unwrap();
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .current_dir(sb.project())
        // `exp init` without --dir writes experiments/ in the project.
        .env_remove("BLUT_EXP_DIR")
        .stdin(std::process::Stdio::null())
        .stdout(writer.try_clone().unwrap())
        .stderr(writer);
    let mut process = cmd.spawn().unwrap();
    drop(cmd);
    let mut all = String::new();
    std::io::Read::read_to_string(&mut reader, &mut all).unwrap();
    let status = process.wait().unwrap();
    let text = all
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_else(|| panic!("no output markers in:\n{all}"));
    Printed {
        code: status.code().unwrap_or(-1),
        text,
    }
}

// ── 1 to 7, 9, 11 to 13: one project ────────────────────────────────

#[tokio::test]
async fn the_owners_path_from_a_script_to_a_verdict() {
    let started = Instant::now();
    let sb = project();

    // 1. exp init --script; the first champion over five seeds.
    first_champion(&sb, EXP, "train.py", "5").await;
    let champion0 = created_of(&sb, EXP, "champion-0");
    assert_eq!(champion0.len(), 1);
    for seed in 0..5 {
        assert_eq!(
            train_outcomes(&sb, &format!("{EXP}.champion-0.s{seed}")),
            [TrialOutcome::Completed]
        );
    }

    // 3. Arms built to give each ending, five seeds a side, and one seed.
    variant(&sb, "train_win.py", &[gain("0.02")]);
    variant(&sb, "train_loss.py", &[gain("-0.02")]);
    // The same numbers from another program: no gain.
    variant(
        &sb,
        "train_same.py",
        &[edit("import json\n", "import json  # the same model\n")],
    );
    // Seed noise of its own, larger than the effect worth having.
    variant(
        &sb,
        "train_unsure.py",
        &[
            gain("0.002"),
            edit("SPREAD = 0.0003\n", "SPREAD = 0.002\n"),
            edit("random.Random(a.seed)", "random.Random(a.seed + 119)"),
        ],
    );
    variant(&sb, "train_one.py", &[gain("0.05")]);
    for file in [
        "train_win.py",
        "train_loss.py",
        "train_same.py",
        "train_unsure.py",
    ] {
        try_file(file, &[]).await;
    }
    try_file("train_one.py", &["--seeds", "1"]).await;
    let mut lines = String::new();
    let mut words = Vec::new();
    for arm in [
        "train-win",
        "train-loss",
        "train-same",
        "train-unsure",
        "train-one",
    ] {
        let h = headline(&verdict_of(&sb, arm));
        words.push(h.word);
        lines.push_str(&h.line);
        for next in &h.next {
            lines.push_str(&format!("\nnext: {next}"));
        }
        lines.push_str("\n\n");
    }
    assert_eq!(
        words,
        [
            HeadlineWord::Win,
            HeadlineWord::Loss,
            HeadlineWord::NoGain,
            HeadlineWord::CantTell,
            HeadlineWord::Win,
        ]
    );
    assert!(
        lines.contains("WIN, 1 seed  this train-one checkpoint"),
        "{lines}"
    );
    golden(HEADLINES, &lines);

    // 4. From CAN'T TELL YET, the printed command settles it.
    let unsure = headline(&verdict_of(&sb, "train-unsure"));
    let next = unsure
        .next
        .first()
        .expect("CAN'T TELL YET prints a command");
    let mut argv: Vec<&str> = next.split_whitespace().collect();
    assert_eq!(argv[..3], ["blut", "exp", "submit"], "{next}");
    argv.remove(0);
    argv.extend(["--foreground", "--no-follow"]);
    ok(next, blut(&argv).await);
    let settled = verdict_of(&sb, "train-unsure");
    let h = headline(&settled);
    assert!(
        matches!(h.word, HeadlineWord::Win | HeadlineWord::Loss)
            || h.line.contains("no test is left"),
        "{}",
        h.line
    );
    assert!(
        !serde_json::to_string(&settled)
            .unwrap()
            .contains(blut_stats::decide::LOOKS_USED),
        "the printed command ran out of looks: {}",
        h.line
    );

    // 5. An edited argparse default reaches the program and the delta row.
    variant(
        &sb,
        "train_lr.py",
        &[edit("default=0.001)", "default=0.002)")],
    );
    ok(
        "arm new lr",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "lr",
            "--hypothesis",
            "a larger step",
            "--script",
            "train_lr.py",
            "--seeds",
            "1",
        ])
        .await,
    );
    ok(
        "submit lr",
        blut(&["exp", "submit", EXP, "lr", "--foreground", "--no-follow"]).await,
    );
    let lr = created_of(&sb, EXP, "lr").pop().unwrap();
    let row = lr
        .resolved
        .deltas
        .iter()
        .find(|d| d.path == "lr")
        .unwrap_or_else(|| panic!("no lr row in {:?}", lr.resolved.deltas));
    assert_eq!(row.parent, Some(serde_json::json!(0.001)));
    assert_eq!(row.arm, Some(serde_json::json!(0.002)));
    let argv = trained_model(&sb, "digits.lr.s0")["argv"].clone();
    let argv: Vec<String> = serde_json::from_value(argv).unwrap();
    let at = argv.iter().position(|w| w == "--lr").expect("--lr in argv");
    assert_eq!(argv[at + 1], "0.002", "{argv:?}");

    // 9. The script against an identical copy never wins or loses, over
    //    seed sets fixed before the run.
    for (copy, seeds) in [
        ("copy_a", "10,11,12,13,14"),
        ("copy_b", "15,16,17,18,19"),
        ("copy_c", "20,21,22,23,24"),
    ] {
        let file = format!("train_{copy}.py");
        variant(&sb, &file, &[]);
        let arm = copy.replace('_', "-");
        ok(
            &format!("arm new {arm}"),
            blut(&[
                "exp",
                "arm",
                "new",
                EXP,
                &arm,
                "--hypothesis",
                "the same script",
                "--script",
                &file,
                "--seed-list",
                seeds,
            ])
            .await,
        );
        ok(
            "submit copy",
            blut(&["exp", "submit", EXP, &arm, "--foreground", "--no-follow"]).await,
        );
        let h = headline(&verdict_of(&sb, &arm));
        assert!(
            !matches!(h.word, HeadlineWord::Win | HeadlineWord::Loss),
            "an identical copy: {}",
            h.line
        );
    }

    // 2. arm new --script; submit; a config-level verdict; promote; use.
    ok(
        "arm new conv",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "conv",
            "--hypothesis",
            "a better program",
            "--script",
            "train_v2.py",
        ])
        .await,
    );
    ok(
        "submit conv",
        blut(&["exp", "submit", EXP, "conv", "--foreground", "--no-follow"]).await,
    );
    let conv = verdict_of(&sb, "conv");
    assert_eq!(headline(&conv).word, HeadlineWord::Win);
    assert_eq!(conv.level, blut_types::experiment::StatsLevel::Config);
    ok(
        "promote conv",
        blut(&["exp", "promote", EXP, "conv", "--reason", "clear win"]).await,
    );

    // 12. `exp use` prints a path, and the printed load line runs in a
    //     plain shell.
    let used = child(&sb, &["exp", "use", EXP]);
    assert_eq!(used.code, 0, "{}", used.text);
    let field = |name: &str| {
        used.text
            .lines()
            .find_map(|l| l.strip_prefix(name).map(str::trim))
            .unwrap_or_else(|| panic!("no `{name}` line in:\n{}", used.text))
            .to_string()
    };
    assert!(Path::new(&field("location")).join("model.json").is_file());
    let load = field("load");
    let shell = std::process::Command::new("env")
        .args(["-i", "PATH=/usr/bin:/bin"])
        .arg(format!("HOME={}", sb.path().join("home").display()))
        .args(["sh", "-c"])
        .arg(format!(
            "{}; print(round(model[\"quality\"], 2))'",
            load.strip_suffix('\'')
                .expect("the load line ends in a quote")
        ))
        .current_dir("/")
        .output()
        .unwrap();
    assert!(
        shell.status.success(),
        "{load}\n{}",
        String::from_utf8_lossy(&shell.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&shell.stdout).trim(), "0.71");

    // 6. After promote, an arm with only --set, then replicates: all carry
    //    the champion's code although every project file but the suite was
    //    edited.
    let champion_code = code_of(created_of(&sb, EXP, "conv").last().unwrap());
    for rel in ["train.py", "train_v2.py", "pyproject.toml", ".gitignore"] {
        let path = sb.project().join(rel);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str("# edited after the promote\n");
        std::fs::write(&path, text).unwrap();
    }
    std::fs::write(sb.project().join("notes.txt"), "a new file\n").unwrap();
    ok(
        "arm new wide",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "wide",
            "--hypothesis",
            "wider is better",
            "--set",
            "width=64",
            "--seeds",
            "1",
        ])
        .await,
    );
    ok(
        "submit wide",
        blut(&["exp", "submit", EXP, "wide", "--foreground", "--no-follow"]).await,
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
    let replicates: Vec<ArmCreated> = sb
        .records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::ArmCreated(a) if a.arm.starts_with("champion-r-") => Some(a),
            _ => None,
        })
        .collect();
    let replicate = replicates
        .iter()
        .rev()
        .find(|a| a.resolved.parent.model.as_deref() == conv_model(&sb).as_deref())
        .expect("a replicate of conv");
    assert_eq!(
        code_of(created_of(&sb, EXP, "wide").last().unwrap()),
        champion_code
    );
    assert_eq!(code_of(replicate), champion_code);
    let wide = trained_model(&sb, "digits.wide.s0");
    assert!(wide["argv"].to_string().contains("\"64\""), "{wide}");
    for rel in ["train.py", "train_v2.py", "pyproject.toml", ".gitignore"] {
        let path = sb.project().join(rel);
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("# edited after the promote\n", "")).unwrap();
    }
    std::fs::remove_file(sb.project().join("notes.txt")).unwrap();

    // 7. An arm whose script is edited while its trial is queued runs the
    //    submitted code.
    use_shim(&sb);
    variant(&sb, "train_queued.py", &[gain("0.05")]);
    ok(
        "arm new queued",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "queued",
            "--hypothesis",
            "edited while it waits",
            "--script",
            "train_queued.py",
            "--seeds",
            "1",
        ])
        .await,
    );
    ok(
        "submit queued, detached",
        blut(&["exp", "submit", EXP, "queued", "--no-follow"]).await,
    );
    assert!(train_outcomes(&sb, "digits.queued.s0").is_empty());
    variant(&sb, "train_queued.py", &[gain("-0.05")]);
    ok(
        "trial run queued",
        blut(&[
            "exp",
            "trial",
            "run",
            EXP,
            "digits.queued.s0",
            "--foreground",
        ])
        .await,
    );
    assert_eq!(
        train_outcomes(&sb, "digits.queued.s0"),
        [TrialOutcome::Completed]
    );
    let quality = trained_model(&sb, "digits.queued.s0")["quality"]
        .as_f64()
        .unwrap();
    assert!(quality > 0.74, "the edited script ran: quality {quality}");

    // 11. A package added to the environment while a trial waits: it runs,
    //     with a warning.
    variant(&sb, "train_pkg.py", &[gain("0.04")]);
    ok(
        "arm new pkg",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "pkg",
            "--hypothesis",
            "a package arrives",
            "--script",
            "train_pkg.py",
            "--seeds",
            "1",
        ])
        .await,
    );
    ok(
        "submit pkg, detached",
        blut(&["exp", "submit", EXP, "pkg", "--no-follow"]).await,
    );
    let site = std::fs::read_dir(sb.project().join(".venv/lib"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
        .join("site-packages/extra-1.0.dist-info");
    std::fs::create_dir_all(&site).unwrap();
    std::fs::write(
        site.join("METADATA"),
        "Metadata-Version: 2.1\nName: extra\nVersion: 1.0\n",
    )
    .unwrap();
    let ran = child(
        &sb,
        &["exp", "trial", "run", EXP, "digits.pkg.s0", "--foreground"],
    );
    assert_eq!(ran.code, 0, "{}", ran.text);
    assert!(
        ran.text.contains(
            "packages were added to the environment since this run was submitted: extra 1.0"
        ),
        "{}",
        ran.text
    );
    assert_eq!(
        train_outcomes(&sb, "digits.pkg.s0"),
        [TrialOutcome::Completed]
    );
    std::fs::remove_dir_all(&site).unwrap();

    // 13. `exp try` gives the same arm file and ledger lines as arm new plus
    //     submit.
    variant(&sb, "train_t1.py", &[gain("0.03")]);
    variant(&sb, "train_t2.py", &[gain("0.03")]);
    let before = sb.records().len();
    try_file("train_t1.py", &["--seeds", "1"]).await;
    let middle = sb.records().len();
    ok(
        "arm new t2",
        blut(&[
            "exp",
            "arm",
            "new",
            EXP,
            "train-t2",
            "--hypothesis",
            "tried train_t2.py",
            "--script",
            "train_t2.py",
        ])
        .await,
    );
    ok(
        "submit t2",
        blut(&[
            "exp",
            "submit",
            EXP,
            "train-t2",
            "--seeds",
            "1",
            "--foreground",
            "--no-follow",
        ])
        .await,
    );
    let records = sb.records();
    let kinds = |from: usize, to: usize| -> Vec<String> {
        records[from..to]
            .iter()
            .map(|r| r.kind_name().to_string())
            .collect()
    };
    assert_eq!(kinds(before, middle), kinds(middle, records.len()));
    let arm_file = |name: &str| {
        let text = std::fs::read_to_string(
            sb.project()
                .join("experiments/digits/arms")
                .join(format!("{name}.toml")),
        )
        .unwrap();
        text.lines()
            .filter(|l| !l.starts_with("created = "))
            .collect::<Vec<_>>()
            .join("\n")
            .replace(name, "ARM")
            .replace(&name.replace('-', "_"), "ARM")
    };
    assert_eq!(arm_file("train-t1"), arm_file("train-t2"));

    println!(
        "exp script e2e, the owner's path (CPU, foreground): {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

/// The model of conv's first seed, which the promote made the champion.
fn conv_model(sb: &Sandbox) -> Option<String> {
    sb.records().into_iter().rev().find_map(|r| match r {
        ExpRecord::ScorecardRecorded(s) => match &s.scorecard.subject {
            blut_types::experiment::ScoredSubject::Trial {
                arm,
                seed: 0,
                model_id,
                ..
            } if arm == "conv" => Some(model_id.clone()),
            _ => None,
        },
        _ => None,
    })
}

// ── 8: a crash late in training is fixed under the same name ────────

#[tokio::test]
async fn a_late_crash_is_fixed_under_the_same_name() {
    let started = Instant::now();
    let sb = project();
    let crash = || {
        edit(
            "        if step % 10 == 0:\n",
            "        if step == 200:\n            raise RuntimeError(\"late crash\")\n        if step % 10 == 0:\n",
        )
    };

    // The first champion: the preflight's 50 steps pass, the run fails.
    variant(&sb, "train_crash.py", &[crash()]);
    sb.init("crash", "train_crash.py", "score.py:score").await;
    let set = [
        "exp",
        "champion",
        "set",
        "crash",
        "--train",
        "--seeds",
        "1",
        "--foreground",
        "--reason",
        "first baseline",
    ];
    let _ = blut(&set).await;
    assert_eq!(
        train_outcomes(&sb, "crash.champion-0.s0"),
        [TrialOutcome::Failed]
    );
    variant(&sb, "train_crash.py", &[]);
    ok("champion set again", blut(&set).await);
    let revisions: Vec<u32> = created_of(&sb, "crash", "champion-0")
        .iter()
        .map(|a| a.revision)
        .collect();
    assert_eq!(revisions, [1, 2]);
    assert_eq!(
        train_outcomes(&sb, "crash.champion-0.s0"),
        [TrialOutcome::Failed, TrialOutcome::Completed]
    );

    // An arm, through `exp try`: the same command after the fix.
    variant(&sb, "train_boom.py", &[gain("0.02"), crash()]);
    let again = [
        "exp",
        "try",
        "train_boom.py",
        "--exp",
        "crash",
        "--seeds",
        "1",
        "--foreground",
        "--no-follow",
    ];
    let _ = blut(&again).await;
    assert_eq!(
        train_outcomes(&sb, "crash.train-boom.s0"),
        [TrialOutcome::Failed]
    );
    variant(&sb, "train_boom.py", &[gain("0.02")]);
    ok("exp try again", blut(&again).await);
    let revisions: Vec<u32> = created_of(&sb, "crash", "train-boom")
        .iter()
        .map(|a| a.revision)
        .collect();
    assert_eq!(revisions, [1, 2]);
    assert_eq!(
        train_outcomes(&sb, "crash.train-boom.s0"),
        [TrialOutcome::Failed, TrialOutcome::Completed]
    );
    assert_eq!(
        headline(&verdict_of(&sb, "train-boom")).word,
        HeadlineWord::Win
    );

    // Once it has a score, the same command after another edit makes a new
    // arm.
    variant(&sb, "train_boom.py", &[gain("0.03")]);
    ok("exp try a third time", blut(&again).await);
    assert_eq!(created_of(&sb, "crash", "train-boom-2").len(), 1);

    println!(
        "exp script e2e, a late crash (CPU, foreground): {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

// ── docs/FIRST_EXPERIMENT.md ────────────────────────────────────────

/// The machine's name, which the guide shows as `myhost`.
fn host_name() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .or_else(|_| std::fs::read_to_string("/etc/hostname"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// The words of a command line in the guide; double quotes group.
fn words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    let mut any = false;
    for c in line.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            ' ' if !quoted => {
                if any {
                    out.push(std::mem::take(&mut word));
                    any = false;
                }
            }
            c => {
                word.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(word);
    }
    out
}

/// What the guide shows of a command's output: log lines and the five lines
/// printed per job left out, paths under the sandbox as if the project were
/// /home/you/digits, the host named `myhost`.
fn shown(sb: &Sandbox, text: &str) -> String {
    let root = sb.path().display().to_string();
    let host = host_name();
    let per_job = ["recipe ", "job ", "dir ", "lock ", "done — "];
    let mut out = String::new();
    for line in text.lines() {
        if line.contains('\u{1b}')
            || line.starts_with("warning: no stage in ")
            || per_job.iter().any(|p| line.starts_with(p))
        {
            continue;
        }
        let mut line = line
            .replace(&format!("{root}/digits"), "/home/you/digits")
            .replace(
                &format!("{root}/jobs"),
                "/home/you/.local/share/lamu/train-jobs",
            )
            .replace(
                &format!("{root}/code"),
                "/home/you/.local/share/lamu/train-data/code",
            )
            .replace(&root, "/home/you/.local/share/blut");
        if !host.is_empty() {
            line = line.replace(&host, "myhost");
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// `text` with what changes from run to run replaced: job ids, hex ids of 8
/// or more characters, and durations.
fn steady(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let starts_word = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
        if starts_word && c.is_ascii_hexdigit() {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_hexdigit() || chars[j] == '-') {
                j += 1;
            }
            let run: String = chars[i..j].iter().collect();
            let job = run.len() == 25
                && run.split('-').map(str::len).eq([8, 6, 9])
                && run.chars().all(|c| c.is_ascii_digit() || c == '-');
            let hex = run.len() >= 8
                && !run.contains('-')
                && run
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
                && run.chars().any(|c| c.is_ascii_digit());
            let ends_word = j == chars.len() || !chars[j].is_ascii_alphanumeric();
            if ends_word && (job || hex) {
                out.push_str(if job { "<job>" } else { "<id>" });
                i = j;
                continue;
            }
        }
        if starts_word && c.is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_digit() || chars[j] == '.') {
                j += 1;
            }
            let rest: String = chars[j..chars.len().min(j + 4)].iter().collect();
            let unit = ["ms", " ms", " s", "s", " min"].into_iter().find(|u| {
                rest.starts_with(u)
                    && rest[u.len()..]
                        .chars()
                        .next()
                        .is_none_or(|n| !n.is_ascii_alphanumeric())
            });
            if let Some(unit) = unit {
                out.push_str("<n>");
                out.push_str(unit.trim_start());
                i = j + unit.len();
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// The guide's command blocks: each fenced block whose first line starts
/// with `$ blut `, as (line index of the command, command, output).
fn guide_blocks(guide: &str) -> Vec<(usize, String, String)> {
    let lines: Vec<&str> = guide.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i + 1 < lines.len() {
        if lines[i].starts_with("```") && lines[i + 1].starts_with("$ blut ") {
            let mut j = i + 2;
            let mut output = String::new();
            while !lines[j].starts_with("```") {
                output.push_str(lines[j]);
                output.push('\n');
                j += 1;
            }
            blocks.push((i + 1, lines[i + 1][2..].to_string(), output));
            i = j;
        }
        i += 1;
    }
    blocks
}

#[tokio::test]
async fn the_first_experiment_guide_shows_a_real_run() {
    let started = Instant::now();
    let sb = project();
    let path = repo().join(GUIDE);
    let guide = std::fs::read_to_string(&path).unwrap();
    let blocks = guide_blocks(&guide);
    let commands: Vec<&str> = blocks.iter().map(|(_, c, _)| c.as_str()).collect();
    assert_eq!(
        commands,
        [
            "blut exp init digits --script train.py --score score.py:score --metric accuracy:higher:0.002",
            "blut exp champion set digits --train --reason \"first baseline\" --foreground",
            "blut exp try train_v2.py --foreground",
            "blut exp verdict digits train-v2",
            "blut exp promote digits train-v2 --reason \"clear win\"",
            "blut exp use digits",
        ]
    );
    let mut printed = Vec::new();
    for (_, command, _) in &blocks {
        let argv = words(command);
        let args: Vec<&str> = argv[1..].iter().map(String::as_str).collect();
        let run = child(&sb, &args);
        assert_eq!(run.code, 0, "{command}:\n{}", run.text);
        printed.push(shown(&sb, &run.text));
    }
    assert!(
        printed[3].starts_with("WIN  train-v2 beats the champion"),
        "{}",
        printed[3]
    );

    if regenerate() {
        let mut lines: Vec<String> = guide.lines().map(str::to_string).collect();
        for ((at, _, old), new) in blocks.iter().zip(&printed).rev() {
            let old_len = old.lines().count();
            let new_lines: Vec<String> = new.lines().map(str::to_string).collect();
            lines.splice(at + 1..at + 1 + old_len, new_lines);
        }
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    } else {
        for ((_, command, old), new) in blocks.iter().zip(&printed) {
            assert_eq!(
                steady(old),
                steady(new),
                "the output of `{command}` in {GUIDE} differs from a run; if the change is \
                 intended, run with {REGENERATE}=1"
            );
        }
    }
    println!(
        "exp script e2e, the first-experiment guide (CPU, foreground): {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

// ── 10: a script against a champion a compiled recipe trained ──────

/// The weights a toy recipe wrote: inline, hashed by value.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct ToyWeights(String);

impl blut::framework::artifact::Artifact for ToyWeights {
    const KIND: &'static str = "toyrec.weights";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> blut::framework::artifact::ContentHash {
        blut::framework::artifact::ContentHash::of_bytes(self.0.as_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<blut::framework::artifact::ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct ToyArgs {
    /// The accuracy the toy model gets.
    #[serde(default = "toy_quality")]
    quality: f64,
    /// The trial's seed; the toy model ignores it.
    #[serde(default)]
    seed: u64,
}

fn toy_quality() -> f64 {
    0.7
}

/// Writes `weights.json` in its stage directory, in a layout no script uses:
/// only the suite's loader reads it.
struct ToyTrain;

#[async_trait::async_trait]
impl blut::framework::stage::Stage for ToyTrain {
    const NAME: &'static str = "toyrec_train";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [blut::framework::resource::Resource] = &[];
    type Input = ();
    type Output = ToyWeights;
    type Args = ToyArgs;
    async fn run(
        &self,
        ctx: &blut::framework::stage::StageContext,
        _: (),
        args: &ToyArgs,
    ) -> Result<ToyWeights, blut::framework::error::StageError> {
        let body = serde_json::json!({ "q": args.quality }).to_string();
        std::fs::write(ctx.stage_dir.join("weights.json"), &body)
            .map_err(|e| blut::framework::error::StageError::BadInput(e.to_string()))?;
        Ok(ToyWeights(body))
    }
}

fn compile_toy(args: Value) -> Result<blut::framework::CompiledPlan, blut::framework::RecipeError> {
    let stage: std::sync::Arc<dyn blut::framework::stage::StageDyn> = std::sync::Arc::new(ToyTrain);
    blut::framework::CompiledPlan::from_erased_graph(
        "toyrec_train",
        args.clone(),
        vec![(stage, args)],
        Vec::new(),
    )
    .map_err(|e| blut::framework::RecipeError::CompileFailed(e.to_string()))
}

fn toy_schema() -> Value {
    blut::recipes::recipe::schema_of::<ToyArgs>()
}

static TOY_RECIPE: blut::recipes::recipe::RecipeDef = blut::recipes::recipe::RecipeDef {
    name: "toyrec_train",
    description: "a toy recipe of tests/exp_script_e2e.rs",
    backend_id: "toyrec",
    category: blut::recipes::recipe::Course::Train,
    input_kinds: &[],
    output_kind: "toyrec.weights",
    schedule: None,
    args_schema_fn: toy_schema,
    compile_fn: compile_toy,
};

struct ToyCookbook;

impl blut::framework::Cookbook for ToyCookbook {
    fn name(&self) -> &'static str {
        "toyrec"
    }
    fn recipes(&self) -> &'static [&'static blut::recipes::recipe::RecipeDef] {
        static RECIPES: &[&blut::recipes::recipe::RecipeDef] = &[&TOY_RECIPE];
        RECIPES
    }
    fn stages_erased(&self) -> &'static [(&'static str, blut::framework::stage::ErasedStageCtor)] {
        static STAGES: &[(&str, blut::framework::stage::ErasedStageCtor)] =
            &[("toyrec_train", || std::sync::Arc::new(ToyTrain))];
        STAGES
    }
}

/// `blut ARGS…` in this process, with the toy recipe compiled in.
async fn blut_with_toy(args: &[&str]) -> (i32, String) {
    let mut reg = blut::framework::Registry::new();
    reg.register(Box::new(ToyCookbook));
    let argv: Vec<std::ffi::OsString> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(std::ffi::OsString::from)
        .collect();
    match blut::cli::run_from(reg, argv).await {
        Ok(()) => (0, String::new()),
        Err(error) => (blut::cli::exit_code_of(&error), format!("{error:#}")),
    }
}

#[tokio::test]
async fn a_script_arm_against_a_champion_a_compiled_recipe_trained() {
    let started = Instant::now();
    let sb = project();
    let score = sb.project().join("score.py");
    let mut text = std::fs::read_to_string(&score).unwrap();
    text.push_str(
        "\n\ndef load_checkpoint(path):\n    \"\"\"Load what the toyrec recipe saved.\"\"\"\n    \
         import json\n\n    return {\"quality\": json.loads((Path(path) / \"weights.json\").read_text())[\"q\"]}\n",
    );
    std::fs::write(&score, text).unwrap();
    let dir = sb.project().join("experiments/toy");
    let dir_text = dir.display().to_string();
    ok(
        "exp init --recipe",
        blut_with_toy(&[
            "exp",
            "init",
            "toy",
            "--dir",
            &dir_text,
            "--recipe",
            "toyrec_train",
            "--model",
            "toy",
            "--model-stage",
            "toyrec_train",
            "--score",
            "score.py:score",
            "--metric",
            "accuracy:higher:0.002",
        ])
        .await,
    );
    let spec = dir.join("experiment.toml");
    let text = std::fs::read_to_string(&spec).unwrap();
    assert!(text.contains("[suite]\n"), "{text}");
    std::fs::write(
        &spec,
        text.replace(
            "[suite]\n",
            "[suite]\nloader = \"score.py:load_checkpoint\"\npython = \".venv/bin/python\"\n",
        ),
    )
    .unwrap();
    ok(
        "champion set --train (the recipe)",
        blut_with_toy(&[
            "exp",
            "champion",
            "set",
            "toy",
            "--train",
            "--seeds",
            "1",
            "--foreground",
            "--reason",
            "the recipe's model",
        ])
        .await,
    );
    assert_eq!(
        train_outcomes(&sb, "toy.champion-0.s0"),
        [TrialOutcome::Completed]
    );

    variant(&sb, "train_script.py", &[gain("0.05")]);
    ok(
        "arm new --script against the recipe",
        blut_with_toy(&[
            "exp",
            "arm",
            "new",
            "toy",
            "script",
            "--hypothesis",
            "a script beats the recipe",
            "--script",
            "train_script.py",
            "--seeds",
            "1",
        ])
        .await,
    );
    ok(
        "submit the script arm",
        blut_with_toy(&[
            "exp",
            "submit",
            "toy",
            "script",
            "--foreground",
            "--no-follow",
        ])
        .await,
    );
    let v = verdict_of(&sb, "script");
    let h = headline(&v);
    assert_eq!(h.word, HeadlineWord::Win, "{}", h.line);
    // Both checkpoints went through the same suite, item by item.
    assert!(h.line.contains("2000 items"), "{}", h.line);
    println!(
        "exp script e2e, a script against a recipe champion (CPU, foreground): {:.1} s",
        started.elapsed().as_secs_f64()
    );
}
