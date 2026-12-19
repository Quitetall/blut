// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.4 polish of the run comparisons and metric defaults (POL-compare).
//!
//! - `blut compare <A> <B>` is the one comparison of two runs by job id: the
//!   provenance diff that was `blut runs diff`, then the final metrics with
//!   deltas, then GPU saturation.
//! - `blut runs diff` is a hidden alias: one deprecation line on stderr, then
//!   the same stdout and exit code as `blut compare`.
//! - `blut results` and `blut hpo run` name no metric of their own: the metric
//!   is `--metric`, else the recipe's declared primary metric
//!   (`Cookbook::primary_metric`), and its direction comes from the cookbook's
//!   `metric_defs` before any name heuristic.
//!
//! Each CLI call runs in a child process (this test binary, re-entered through
//! `cli_child`) so its stderr can be read, with every store on a tempdir.

use std::path::Path;

use blut::framework::cookbook::{Catalog, Cookbook};
use blut::lineage_db::{GaugeRow, LineageDb, MetricRow, RunRow};
use blut::recipes::recipe::RecipeDef;
use blut_types::experiment::{Direction, MetricDef};
use serde_json::{Value, json};

const CHILD_ARGS_ENV: &str = "BLUT_POL_COMPARE_TEST_CLI_ARGS";
/// Set in the child: register [`MetricCookbook`].
const CHILD_COOKBOOK_ENV: &str = "BLUT_POL_COMPARE_TEST_COOKBOOK";
const BEGIN: &str = "POL-COMPARE-CLI-BEGIN";
const END: &str = "POL-COMPARE-CLI-END";
const DEPRECATION: &str =
    "warning: `blut runs diff` is deprecated and will be removed in 0.5; use `blut compare`";

/// A cookbook that declares `demo`'s primary metric as `wer`, lower is
/// better. The name heuristic would call `wer` higher-is-better, so a result
/// that minimizes it shows the declaration won.
struct MetricCookbook;

impl Cookbook for MetricCookbook {
    fn name(&self) -> &'static str {
        "metrics"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn metric_defs(&self) -> Vec<MetricDef> {
        vec![MetricDef::new("wer", Direction::Minimize)]
    }
    fn primary_metric(&self, recipe: &str) -> Option<String> {
        (recipe == "demo").then(|| "wer".to_string())
    }
}

fn write_job(root: &Path, id: &str, args: Value) {
    let dir = root.join("jobs").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("state"), "done").unwrap();
    std::fs::write(
        dir.join("recipe.json"),
        json!({ "name": "demo", "args": args }).to_string(),
    )
    .unwrap();
}

fn metric(job: &str, step: i64, name: &str, value: f64) -> MetricRow {
    MetricRow {
        job_id: job.into(),
        node_idx: 0,
        step,
        metric: name.into(),
        value,
        wall_unix: None,
    }
}

/// Two finished `demo` jobs that differ in `lr`, each with final metrics and
/// GPU gauges in the lineage db.
fn sandbox() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for sub in ["data", "jobs", "home", "exp"] {
        std::fs::create_dir_all(dir.path().join(sub)).unwrap();
    }
    write_job(dir.path(), "job-a", json!({ "lr": 0.01, "epochs": 3 }));
    write_job(dir.path(), "job-b", json!({ "lr": 0.02, "epochs": 3 }));
    let db = LineageDb::open_at(dir.path().join("data/lineage.db")).unwrap();
    for (job, wer, gpu) in [("job-a", 0.30, 80.0), ("job-b", 0.25, 90.0)] {
        db.record_run(&RunRow {
            job_id: job.into(),
            recipe: "demo".into(),
            outcome: Some("done".into()),
            git_sha: Some("0123456789abcdef".into()),
            tenant: "default".into(),
            ..RunRow::default()
        })
        .unwrap();
        db.record_metrics(&[
            metric(job, 1, "wer", wer + 0.1),
            metric(job, 2, "wer", wer),
            metric(job, 3, "wer", wer + 0.05),
            metric(job, -1, "wer", wer),
        ])
        .unwrap();
        db.record_gauges(&[GaugeRow {
            job_id: job.into(),
            node_idx: 0,
            wall_unix: 1,
            gpu_util: Some(gpu),
            ..GaugeRow::default()
        }])
        .unwrap();
    }
    dir
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let mut reg = Catalog::new();
    if std::env::var_os(CHILD_COOKBOOK_ENV).is_some() {
        reg.register(Box::new(MetricCookbook));
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(reg, args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `args` in a child process with every store under `root`: its exit
/// code, what it printed between the markers, and its stderr.
fn cli_with(root: &Path, cookbook: bool, args: &[&str]) -> (i32, String, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .env_remove(CHILD_COOKBOOK_ENV)
        .env("LAMU_TRAIN_DATA_DIR", root.join("data"))
        .env("LAMU_TRAIN_JOBS_DIR", root.join("jobs"))
        .env("BLUT_REGISTRY_DB", root.join("registry.db"))
        .env("BLUT_ADMISSION_DIR", root.join("admission"))
        .env("BLUT_BROKER_CONFIG", root.join("broker.toml"))
        .env("BLUT_EXP_STATE_DIR", root.join("exp"))
        .env("BLUT_EXP_DIR", root.join("experiments"))
        .env("BLUT_CODE_DIR", root.join("code"))
        .env("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json"))
        .env("BLUT_SYSTEMCTL", root.join("no-systemctl"))
        .env("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"))
        .env("HOME", root.join("home"))
        .env("XDG_DATA_HOME", root.join("xdg-data"))
        .env("XDG_CACHE_HOME", root.join("xdg-cache"))
        .env("XDG_CONFIG_HOME", root.join("xdg-config"))
        .env("XDG_STATE_HOME", root.join("xdg-state"))
        .env("XDG_RUNTIME_DIR", root.join("xdg-runtime"))
        .stdin(std::process::Stdio::null());
    if cookbook {
        cmd.env(CHILD_COOKBOOK_ENV, "1");
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n");
    (out.status.code().unwrap_or(-1), body, stderr)
}

fn cli(root: &Path, args: &[&str]) -> (i32, String, String) {
    cli_with(root, false, args)
}

/// The lines of the child's stderr that warn about a deprecation.
fn deprecation_lines(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.contains("deprecated"))
        .collect()
}

#[test]
fn compare_shows_provenance_metrics_and_saturation() {
    let sb = sandbox();
    let (code, out, err) = cli(sb.path(), &["blut", "compare", "job-a", "job-b"]);
    assert_eq!(code, 0, "{err}");
    assert!(deprecation_lines(&err).is_empty(), "{err}");
    // Provenance: the recipe, the arg that changed, the identical one elided.
    assert!(out.contains("A  job-a  git=01234567\n"), "{out}");
    assert!(out.contains("recipe   demo == demo\n"), "{out}");
    assert!(out.contains("0.01  →  0.02"), "{out}");
    assert!(!out.contains("epochs"), "{out}");
    assert!(
        out.contains("(1 identical key(s) elided; --all to show)"),
        "{out}"
    );
    // The outcome of each, then the final metrics with Δ(B−A).
    assert!(out.contains("─ outcome ─\n"), "{out}");
    assert!(out.contains("-0.0500"), "{out}");
    assert!(out.contains("GPU saturation   A 80.0%"), "{out}");

    let (code, all, _) = cli(sb.path(), &["blut", "compare", "job-a", "job-b", "--all"]);
    assert_eq!(code, 0);
    assert!(all.contains("epochs"), "{all}");
}

#[test]
fn compare_json_keeps_the_runs_diff_fields_and_adds_metrics() {
    let sb = sandbox();
    let (code, out, err) = cli(sb.path(), &["blut", "compare", "job-a", "job-b", "--json"]);
    assert_eq!(code, 0, "{err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    // `runs diff --json`'s fields, unchanged.
    assert_eq!(v["left"]["job"], "job-a");
    assert_eq!(v["right"]["recipe"], "demo");
    assert_eq!(v["right"]["outcome"], "done");
    let diff = v["diff"].as_array().unwrap();
    assert_eq!(diff.len(), 1, "{v}");
    assert_eq!(diff[0]["key"], "lr");
    // The metric panel and saturation.
    let metrics = v["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 1, "{v}");
    assert_eq!(metrics[0]["metric"], "wer");
    let delta = metrics[0]["delta"].as_f64().unwrap();
    assert!((delta + 0.05).abs() < 1e-9, "{delta}");
    assert_eq!(v["gpu_saturation"]["b"]["saturation"], 90.0);
}

#[test]
fn runs_diff_is_a_deprecated_alias_of_compare() {
    let sb = sandbox();
    for extra in [&[][..], &["--json"][..], &["--all"][..]] {
        let mut new = vec!["blut", "compare", "job-a", "job-b"];
        new.extend_from_slice(extra);
        let mut old = vec!["blut", "runs", "diff", "job-a", "job-b"];
        old.extend_from_slice(extra);
        let (new_code, new_out, new_err) = cli(sb.path(), &new);
        let (old_code, old_out, old_err) = cli(sb.path(), &old);
        assert_eq!(new_code, 0, "{new_err}");
        assert_eq!(old_code, new_code, "{extra:?}: {old_err}");
        assert_eq!(old_out, new_out, "{extra:?}");
        assert!(deprecation_lines(&new_err).is_empty(), "{new_err}");
        assert_eq!(deprecation_lines(&old_err), vec![DEPRECATION], "{extra:?}");
    }
    // A job that does not exist fails the same way through both spellings.
    let (new_code, _, _) = cli(sb.path(), &["blut", "compare", "job-a", "nosuch"]);
    let (old_code, _, _) = cli(sb.path(), &["blut", "runs", "diff", "job-a", "nosuch"]);
    assert_ne!(new_code, 0);
    assert_eq!(old_code, new_code);
}

#[test]
fn runs_help_hides_diff() {
    let sb = sandbox();
    let (code, out, _) = cli(sb.path(), &["blut", "runs", "--help"]);
    assert_eq!(code, 0);
    assert!(!out.contains("diff"), "{out}");
    assert!(out.contains("`blut compare`"), "{out}");
}

#[test]
fn results_without_a_metric_or_a_declaration_names_what_was_recorded() {
    let sb = sandbox();
    let (code, _, err) = cli(sb.path(), &["blut", "results", "job-a"]);
    assert_ne!(code, 0);
    assert!(err.contains("needs --metric NAME"), "{err}");
    assert!(
        err.contains("recipe 'demo' declares no primary metric"),
        "{err}"
    );
    assert!(err.contains("this run recorded: wer"), "{err}");
    assert!(!err.contains("val_r"), "{err}");
}

#[test]
fn results_with_metric_uses_the_name_heuristic_without_a_declaration() {
    let sb = sandbox();
    let (code, out, err) = cli(
        sb.path(),
        &["blut", "results", "job-a", "--metric", "wer", "--json"],
    );
    assert_eq!(code, 0, "{err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["metric"], "wer");
    // No cookbook describes `wer`; the heuristic calls it higher-is-better.
    assert_eq!(v["maximize"], true);
}

#[test]
fn results_uses_the_declared_primary_metric_and_its_direction() {
    let sb = sandbox();
    let (code, out, err) = cli_with(sb.path(), true, &["blut", "results", "job-a", "--json"]);
    assert_eq!(code, 0, "{err}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["metric"], "wer");
    assert_eq!(v["maximize"], false, "the declared direction wins");
    assert_eq!(v["best"]["step"], 2, "{v}");
    // An explicit flag still wins over the declaration.
    let (code, out, _) = cli_with(
        sb.path(),
        true,
        &["blut", "results", "job-a", "--json", "--maximize"],
    );
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["maximize"], true);
}

#[test]
fn hpo_run_without_a_metric_or_a_declaration_is_refused() {
    let sb = sandbox();
    let (code, _, err) = cli(
        sb.path(),
        &[
            "blut",
            "hpo",
            "run",
            "demo",
            "--param",
            "x=uniform(0,1)",
            "--algo",
            "random",
            "--max-trials",
            "1",
        ],
    );
    assert_ne!(code, 0);
    assert!(err.contains("blut hpo run needs --metric NAME"), "{err}");
    assert!(
        err.contains("recipe 'demo' declares no primary metric"),
        "{err}"
    );
    // Nothing ran.
    let jobs: Vec<_> = std::fs::read_dir(sb.path().join("jobs"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(jobs.len(), 2, "{jobs:?}");
}

/// `Catalog::primary_metric` and `metric_maximizes` read what a cookbook
/// declares and say nothing when none does.
#[test]
fn the_catalog_reports_declared_metrics() {
    let mut reg = Catalog::new();
    assert_eq!(reg.primary_metric("demo"), None);
    assert_eq!(reg.metric_maximizes("wer"), None);
    reg.register(Box::new(MetricCookbook));
    assert_eq!(reg.primary_metric("demo").as_deref(), Some("wer"));
    assert_eq!(reg.primary_metric("other"), None);
    assert_eq!(reg.metric_maximizes("wer"), Some(false));
}
