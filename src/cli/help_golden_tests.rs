// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! G0 CLI help goldens (blut#146): the rendered `--help` of the top level and
//! of `plan run`, recorded from unmodified behaviour so a new flag or
//! subcommand cannot appear in the visible surface unnoticed. In-crate
//! because `Cli` is private.
//!
//! clap is built without `wrap_help`, so the render does not depend on the
//! terminal width. The goldens live in `tests/goldens/`; there is no bless
//! switch, and a mismatch prints the actual text.

use clap::CommandFactory;

use super::Cli;

fn assert_golden(name: &str, golden: &str, actual: &str) {
    let golden = golden.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "golden {name} differs from the rendered help; fix the change, or update \
         tests/goldens/{name} only if the change is intended.\n--- golden ---\n{golden}\
         --- actual ---\n{actual}--- end ---"
    );
}

/// The top level lists the `p2p` and `cloud` subcommands only when those
/// off-by-default features are on, so this golden is the default-feature
/// surface (`cloud` implies `p2p`).
#[cfg(not(feature = "p2p"))]
#[test]
fn top_level_help_golden() {
    let actual = Cli::command().render_help().to_string();
    assert_golden(
        "help_top.txt",
        include_str!("../../tests/goldens/help_top.txt"),
        &actual,
    );
}

#[test]
fn plan_run_help_golden() {
    let mut cli = Cli::command();
    // Building the tree first gives the subcommand its full `blut plan run`
    // usage line, as `blut plan run --help` prints it.
    cli.build();
    let mut run = cli
        .find_subcommand("plan")
        .expect("`plan` subcommand")
        .find_subcommand("run")
        .expect("`plan run` subcommand")
        .clone();
    let actual = run.render_help().to_string();
    assert_golden(
        "help_plan_run.txt",
        include_str!("../../tests/goldens/help_plan_run.txt"),
        &actual,
    );
}

// ---- 0.4 experiments goldens (package GOLD) ------------------------------
// The rendered help of `exp`, `model` and `ledger`, recorded from the 0.3
// tree, so a 0.4 change to any of them shows up as a reviewed golden diff.

fn subcommand_help(name: &str) -> String {
    let mut cli = Cli::command();
    cli.build();
    let mut sub = cli
        .find_subcommand(name)
        .unwrap_or_else(|| panic!("`{name}` subcommand"))
        .clone();
    sub.render_help().to_string()
}

#[test]
fn exp_help_golden() {
    assert_golden(
        "help_exp.txt",
        include_str!("../../tests/goldens/help_exp.txt"),
        &subcommand_help("exp"),
    );
}

/// `runs` took the lineage views `exp compare|resolve` in 0.4
/// (POL-rename-exp).
#[test]
fn runs_help_golden() {
    assert_golden(
        "help_runs.txt",
        include_str!("../../tests/goldens/help_runs.txt"),
        &subcommand_help("runs"),
    );
}

#[test]
fn model_help_golden() {
    assert_golden(
        "help_model.txt",
        include_str!("../../tests/goldens/help_model.txt"),
        &subcommand_help("model"),
    );
}

#[test]
fn ledger_help_golden() {
    assert_golden(
        "help_ledger.txt",
        include_str!("../../tests/goldens/help_ledger.txt"),
        &subcommand_help("ledger"),
    );
}

/// The comparator must fail on a reworded help line (a planted drift).
#[test]
#[should_panic(expected = "differs from the rendered help")]
fn help_golden_comparator_rejects_a_reworded_line() {
    let actual = subcommand_help("ledger");
    let reworded = actual.replacen(
        "Compare two configurations",
        "Contrast two configurations",
        1,
    );
    assert_ne!(reworded, actual, "the planted drift must change the text");
    assert_golden("help_ledger.txt", &reworded, &actual);
}

/// `registry check` (#175), the one command NS-kinds adds.
#[test]
fn registry_check_help_golden() {
    let mut cli = Cli::command();
    cli.build();
    let mut check = cli
        .find_subcommand("registry")
        .expect("`registry` subcommand")
        .find_subcommand("check")
        .expect("`registry check` subcommand")
        .clone();
    assert_golden(
        "help_registry_check.txt",
        include_str!("../../tests/goldens/help_registry_check.txt"),
        &check.render_help().to_string(),
    );
}
