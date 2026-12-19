// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-compare: how `blut hpo run` picks its objective when `--metric` or
//! `--mode` is left out. The engine names no metric of its own; the recipe's
//! cookbook declares one, or the run is refused before anything launches.
//! The CLI paths are in `tests/compare_command.rs`.

use blut_types::experiment::{Direction, MetricDef};

use super::hpo::hpo_objective;
use crate::framework::Catalog;
use crate::framework::cookbook::Cookbook;
use crate::recipes::recipe::RecipeDef;

struct Declares;

impl Cookbook for Declares {
    fn name(&self) -> &'static str {
        "declares"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn metric_defs(&self) -> Vec<MetricDef> {
        vec![
            MetricDef::new("eval.wer", Direction::Minimize),
            MetricDef::new("eval.acc", Direction::Maximize),
        ]
    }
    fn primary_metric(&self, recipe: &str) -> Option<String> {
        (recipe == "asr").then(|| "eval.wer".to_string())
    }
}

fn catalog() -> Catalog {
    let mut reg = Catalog::new();
    reg.register(Box::new(Declares));
    reg
}

fn objective(recipe: &str, metric: Option<&str>, mode: Option<&str>) -> (String, String) {
    hpo_objective(
        &catalog(),
        recipe,
        metric.map(String::from),
        mode.map(String::from),
    )
    .expect("an objective")
}

#[test]
fn the_declared_primary_metric_and_direction_fill_in() {
    assert_eq!(
        objective("asr", None, None),
        ("eval.wer".into(), "min".into())
    );
}

#[test]
fn explicit_flags_win() {
    assert_eq!(
        objective("asr", Some("eval.acc"), None),
        ("eval.acc".into(), "max".into())
    );
    assert_eq!(
        objective("asr", None, Some("max")),
        ("eval.wer".into(), "max".into())
    );
    // A metric no cookbook describes keeps `hpo run`'s old default direction.
    assert_eq!(
        objective("other", Some("score"), None),
        ("score".into(), "max".into())
    );
}

#[test]
fn no_metric_and_no_declaration_is_refused() {
    let err = hpo_objective(&catalog(), "other", None, None)
        .expect_err("refused")
        .to_string();
    assert!(err.contains("blut hpo run needs --metric NAME"), "{err}");
    assert!(
        err.contains("recipe 'other' declares no primary metric"),
        "{err}"
    );
    let empty = Catalog::new();
    assert!(hpo_objective(&empty, "asr", None, None).is_err());
}

#[test]
fn hpo_run_parses_without_metric_or_mode() {
    use clap::Parser as _;
    let cli = super::Cli::try_parse_from(["blut", "hpo", "run", "demo"]).expect("parse");
    match cli.command {
        Some(super::Command::Hpo {
            cmd: super::hpo::HpoCommand::Run { metric, mode, .. },
        }) => {
            assert_eq!(metric, None);
            assert_eq!(mode, None);
        }
        other => panic!("expected hpo run, got {other:?}"),
    }
}
