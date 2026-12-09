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
