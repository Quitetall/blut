// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.4 moves of the lineage run views: `blut exp compare` and `blut runs
//! compare` are `blut compare --by recipe`, `blut exp resolve` and `blut runs
//! resolve` are `blut lineage resolve`, and the handle scheme moved from
//! `experiment://` to `run://`.
//!
//! The new forms work; the old verbs are refused with exit 2 naming the new
//! command; the old scheme still resolves on read, through the CLI and
//! through recipe-arg resolution.
//!
//! Each CLI call runs in a child process (this test binary, re-entered through
//! `cli_child`) so its stderr can be read, with every store on a tempdir.

use std::path::Path;

use blut::lineage_db::{LineageDb, RunRow};
use blut::tenant::Tenant;
use serde_json::json;

const CHILD_ARGS_ENV: &str = "BLUT_RUN_URI_RENAME_TEST_CLI_ARGS";
const BEGIN: &str = "RUN-URI-RENAME-CLI-BEGIN";
const END: &str = "RUN-URI-RENAME-CLI-END";
const TENANT: &str = "research/dev";

fn run(job: &str, started: i64, lr: f64) -> RunRow {
    RunRow {
        job_id: job.into(),
        recipe: "codec-train".into(),
        config_fingerprint: Some(format!("fp-{job}")),
        started_unix: Some(started),
        outcome: Some("done".into()),
        tenant: TENANT.into(),
        experiment: Some("campaign-a".into()),
        args_json: Some(json!({ "lr": lr }).to_string()),
        ..RunRow::default()
    }
}

/// A sandbox with two runs of `campaign-a` in the lineage db.
fn sandbox() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for sub in ["data", "jobs", "home", "exp"] {
        std::fs::create_dir_all(dir.path().join(sub)).unwrap();
    }
    let db = LineageDb::open_at(dir.path().join("data/lineage.db")).unwrap();
    db.record_run(&run("run-a", 10, 0.01)).unwrap();
    db.record_run(&run("run-b", 20, 0.02)).unwrap();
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

/// Run `args` in a child process with every store under `root`: its exit
/// code, what it printed between the markers, and its stderr.
fn cli(root: &Path, args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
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
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n");
    (out.status.code().unwrap_or(-1), body, stderr)
}

/// The lines of the child's stderr that warn about a deprecation.
fn deprecation_lines(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.contains("deprecated"))
        .collect()
}

#[test]
fn lineage_resolve_takes_both_schemes_without_a_warning() {
    let sb = sandbox();
    for uri in ["run://campaign-a/run-b", "experiment://campaign-a/run-b"] {
        let (code, out, err) = cli(
            sb.path(),
            &["blut", "lineage", "resolve", uri, "--tenant", TENANT],
        );
        assert_eq!(code, 0, "{uri}: {err}");
        assert_eq!(out, "run-b\n", "{uri}");
        assert!(deprecation_lines(&err).is_empty(), "{uri}: {err}");
    }
    // The tenant still scopes the handle.
    let (code, _, _) = cli(
        sb.path(),
        &[
            "blut",
            "lineage",
            "resolve",
            "run://campaign-a/run-b",
            "--tenant",
            "other",
        ],
    );
    assert_ne!(code, 0, "a run handle may not cross its run's tenant");
}

#[test]
fn compare_by_recipe_names_the_new_scheme() {
    let sb = sandbox();
    let (code, out, err) = cli(
        sb.path(),
        &[
            "blut",
            "compare",
            "--by",
            "recipe",
            "campaign-a",
            "--tenant",
            TENANT,
        ],
    );
    assert_eq!(code, 0, "{err}");
    assert!(
        out.starts_with("run://campaign-a  tenant=research/dev\n"),
        "{out}"
    );
    assert!(out.contains("baseline  : run-a"), "{out}");
    assert!(out.contains("candidate : run-b"), "{out}");
    assert!(deprecation_lines(&err).is_empty(), "{err}");

    let (code, out, err) = cli(
        sb.path(),
        &[
            "blut",
            "compare",
            "--by",
            "recipe",
            "campaign-a",
            "--tenant",
            TENANT,
            "--json",
        ],
    );
    assert_eq!(code, 0, "{err}");
    let value: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value["run_a"], "run-a");
    assert_eq!(value["run_b"], "run-b");
}

/// The old verbs are refused with exit 2, naming the new command.
#[test]
fn old_verbs_are_refused_naming_the_new_command() {
    let sb = sandbox();
    for (old, new) in [
        (&["exp", "resolve"][..], "blut lineage resolve"),
        (&["runs", "resolve"][..], "blut lineage resolve"),
        (&["exp", "compare"][..], "blut compare --by recipe"),
        (&["runs", "compare"][..], "blut compare --by recipe"),
    ] {
        let mut argv = vec!["blut"];
        argv.extend(old);
        argv.extend(["campaign-a", "--tenant", TENANT]);
        let (code, _, err) = cli(sb.path(), &argv);
        assert_eq!(code, 2, "{old:?}: {err}");
        assert!(
            err.contains(&format!("`blut {}` is now `{new}`", old.join(" "))),
            "{old:?}: {err}"
        );
    }
}

/// Recipe args resolve either scheme to the run id.
#[test]
fn recipe_args_resolve_both_schemes() {
    let sb = sandbox();
    let lineage = LineageDb::open_at(sb.path().join("data/lineage.db")).unwrap();
    let datasets = blut::datasets_db::open_at(&sb.path().join("datasets.db")).unwrap();
    let models = blut::model_registry::open_at(&sb.path().join("registry.db")).unwrap();
    let tenant = Tenant::parse(TENANT).unwrap();
    let resolved = blut::registry_args::resolve_with(
        json!({
            "new": "run://campaign-a/run-a",
            "old": "experiment://campaign-a/run-b",
            "plain": "runs are not handles",
        }),
        &tenant,
        blut::config::launcher::LaunchTarget::Local,
        &datasets,
        &models,
        &lineage,
    )
    .unwrap();
    assert_eq!(resolved["new"], "run-a");
    assert_eq!(resolved["old"], "run-b");
    assert_eq!(resolved["plain"], "runs are not handles");
}

#[test]
fn run_uri_writes_the_new_scheme_and_parses_both() {
    use blut::experiment_registry::{is_run_uri, parse_run_uri, run_uri};
    assert_eq!(run_uri("campaign-a", "run-b"), "run://campaign-a/run-b");
    assert_eq!(
        parse_run_uri(&run_uri("campaign-a", "run-b")),
        Some(("campaign-a", "run-b"))
    );
    assert_eq!(
        parse_run_uri("experiment://campaign-a/run-b"),
        Some(("campaign-a", "run-b"))
    );
    assert!(is_run_uri("run://x/y") && is_run_uri("experiment://x/y"));
    assert!(!is_run_uri("runs://x/y") && !is_run_uri("model://x@y"));
    assert_eq!(parse_run_uri("run://../etc"), None);
    assert_eq!(parse_run_uri("run://a/b/c"), None);
}
