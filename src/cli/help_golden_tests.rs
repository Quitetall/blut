// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! CLI help goldens: the rendered `--help` of the top level and of a few
//! subcommands, recorded from unmodified behaviour so a new flag or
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

// ---- experiments goldens -------------------------------------------------
// The rendered help of `exp`, `model`, `compare` and `exp ledger`, so a
// change to any of them shows up as a reviewed golden diff.

/// The rendered `--help` of the command at `path` (space-separated words).
fn subcommand_help(path: &str) -> String {
    let mut cli = Cli::command();
    cli.build();
    let mut cmd = &cli;
    for word in path.split(' ') {
        cmd = cmd
            .find_subcommand(word)
            .unwrap_or_else(|| panic!("`{path}` subcommand"));
    }
    cmd.clone().render_help().to_string()
}

#[test]
fn exp_help_golden() {
    assert_golden(
        "help_exp.txt",
        include_str!("../../tests/goldens/help_exp.txt"),
        &subcommand_help("exp"),
    );
}

/// `compare` took `runs`, `runs diff`, `exp compare` and `lineage diff`.
#[test]
fn compare_help_golden() {
    assert_golden(
        "help_compare.txt",
        include_str!("../../tests/goldens/help_compare.txt"),
        &subcommand_help("compare"),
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
        "help_exp_ledger.txt",
        include_str!("../../tests/goldens/help_exp_ledger.txt"),
        &subcommand_help("exp ledger"),
    );
}

/// The comparator must fail on a reworded help line (a planted drift).
#[test]
#[should_panic(expected = "differs from the rendered help")]
fn help_golden_comparator_rejects_a_reworded_line() {
    let actual = subcommand_help("exp ledger");
    let reworded = actual.replacen(
        "Compare two configurations",
        "Contrast two configurations",
        1,
    );
    assert_ne!(reworded, actual, "the planted drift must change the text");
    assert_golden("help_exp_ledger.txt", &reworded, &actual);
}

/// `catalog check` (`registry check` before 0.4).
#[test]
fn catalog_check_help_golden() {
    let mut cli = Cli::command();
    cli.build();
    let mut check = cli
        .find_subcommand("catalog")
        .expect("`catalog` subcommand")
        .find_subcommand("check")
        .expect("`catalog check` subcommand")
        .clone();
    assert_golden(
        "help_catalog_check.txt",
        include_str!("../../tests/goldens/help_catalog_check.txt"),
        &check.render_help().to_string(),
    );
}
