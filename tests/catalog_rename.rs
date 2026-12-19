// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.4 rename of the cookbook catalog (POL-rename-catalog): `blut registry
//! export|check` moved to `blut catalog export|check`, and the Rust type
//! `framework::Registry` to `framework::Catalog`. The model registry
//! (`blut model`) keeps its name.
//!
//! The new command works and prints no warning; the old one still works, with
//! the same stdout (blut-sdk reads `blut registry export`'s stdout), and prints
//! exactly one deprecation line on stderr naming the new command. The old Rust
//! names still compile as deprecated aliases.
//!
//! Each CLI call runs in a child process (this test binary, re-entered through
//! `cli_child`) so its stderr can be read, with every store on a tempdir.

use std::path::Path;

const CHILD_ARGS_ENV: &str = "BLUT_CATALOG_RENAME_TEST_CLI_ARGS";
const BEGIN: &str = "CATALOG-RENAME-CLI-BEGIN";
const END: &str = "CATALOG-RENAME-CLI-END";

/// A catalog with the engine's own cookbooks, as `cli::run_from` builds.
fn catalog() -> blut::framework::Catalog {
    let mut reg = blut::framework::Catalog::new();
    blut::checks::register(&mut reg);
    blut::connectors::register(&mut reg);
    blut::commands::register(&mut reg);
    reg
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
    let result = rt.block_on(blut::cli::run_from(blut::framework::Catalog::new(), args));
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

fn sandbox() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for sub in ["data", "jobs", "home", "exp"] {
        std::fs::create_dir_all(dir.path().join(sub)).unwrap();
    }
    dir
}

/// The lines of the child's stderr that warn about a deprecation.
fn deprecation_lines(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.contains("deprecated"))
        .collect()
}

#[test]
fn catalog_export_and_check_work_without_a_warning() {
    let sb = sandbox();
    let (code, out, err) = cli(sb.path(), &["blut", "catalog", "export"]);
    assert_eq!(code, 0, "{err}");
    let manifest: serde_json::Value = serde_json::from_str(out.trim()).expect("JSON export");
    assert_eq!(manifest["manifest_version"], 1);
    assert!(
        !manifest["stages"].as_array().unwrap().is_empty(),
        "the engine cookbooks register stages"
    );
    assert!(deprecation_lines(&err).is_empty(), "{err}");

    let (code, out, err) = cli(sb.path(), &["blut", "catalog", "check"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("catalog check: no findings"), "{out}");
    assert!(deprecation_lines(&err).is_empty(), "{err}");
}

#[test]
fn the_registry_spelling_warns_once_and_prints_the_same() {
    let sb = sandbox();
    for args in [
        &["export"][..],
        &["export", "--json"][..],
        &["export", "--pretty"][..],
        &["check"][..],
        &["check", "--json"][..],
    ] {
        let new: Vec<&str> = ["blut", "catalog"].iter().chain(args).copied().collect();
        let old: Vec<&str> = ["blut", "registry"].iter().chain(args).copied().collect();
        let (new_code, new_out, _) = cli(sb.path(), &new);
        let (old_code, old_out, old_err) = cli(sb.path(), &old);
        assert_eq!(old_code, new_code, "{old:?}: {old_err}");
        assert_eq!(old_out, new_out, "{old:?}: stdout must not change");
        let warnings = deprecation_lines(&old_err);
        assert_eq!(
            warnings,
            vec![format!(
                "warning: `blut registry {verb}` is deprecated and will be removed in 0.5; \
                 use `blut catalog {verb}`",
                verb = args[0]
            )],
            "{old:?}: {old_err}"
        );
    }
}

#[test]
fn top_level_help_lists_catalog_and_hides_registry() {
    let sb = sandbox();
    let (code, out, err) = cli(sb.path(), &["blut", "--help"]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.lines().any(|l| l.trim_start().starts_with("catalog ")),
        "{out}"
    );
    assert!(
        !out.lines().any(|l| l.trim_start().starts_with("registry ")),
        "{out}"
    );
}

#[test]
fn a_dataset_verb_under_catalog_points_at_the_dataset_catalog() {
    let sb = sandbox();
    let (code, _, err) = cli(sb.path(), &["blut", "catalog", "search", "modality:eeg"]);
    assert_ne!(code, 0);
    assert!(
        err.contains("use `blut dataset catalog search modality:eeg`"),
        "{err}"
    );
}

/// The 0.3 Rust names still compile, as deprecated aliases of the new ones.
#[test]
#[allow(deprecated)]
fn the_old_rust_names_are_aliases() {
    let reg: blut::framework::Registry = catalog();
    let _: &blut::framework::Catalog = &reg;
    let report = blut::cli::check_registry(&reg);
    let new = blut::cli::check_catalog(&reg);
    assert_eq!(report.failed(), new.failed());
    assert_eq!(report.findings.len(), new.findings.len());
    let err: Option<blut::framework::cookbook::RegistryError> = reg.validate().err();
    let _: Option<blut::framework::cookbook::CatalogError> = err;
}
