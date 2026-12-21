// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue rules`: the ambient admission rules and their current readings (general runner, #139).
//!
//! Without flags it lists the `[[rules]]` of `broker.toml`. `--explain`
//! reads every rule's metric and prints the reading, the effective limit and
//! the verdict; `--eval` exits 0 when a node of `--class` would be admitted
//! now and 1 when a rule holds it, so a script can ask before starting work.
//! The hidden `--pool NAME` and `--gpu` describe that node's needs, for the
//! rules' `pools` and `needs` filters.
//!
//! Live readings go through the host-wide readings cache. This is one of the
//! read-only entries that honour the test seams (`$BLUT_LOGINCTL`,
//! `$BLUT_PROC_PRESSURE`, `$BLUT_CGROUP_ROOT`); readings taken through them
//! never reach the shared `readings.json`.

use std::path::PathBuf;

use anyhow::Context as _;
use blut_types::admission::{QueueClass, ResourceNeeds};

use crate::broker::rules::{self, FixedReadings, LiveReadings, Readings, Rule, RuleTarget};
use crate::cli::exit::CliExit;

/// Arguments of `blut queue rules`.
#[derive(clap::Args, Debug)]
pub(crate) struct RulesArgs {
    /// Print each rule's reading, effective limit and verdict.
    #[arg(long)]
    explain: bool,
    /// Exit 0 when a node of `--class` would be admitted now, 1 when a rule
    /// holds it.
    #[arg(long)]
    eval: bool,
    /// Also show the rules that do not apply to `--class`.
    #[arg(long)]
    all: bool,
    /// The queue class to check: interactive, ci or batch.
    #[arg(long, default_value_t = QueueClass::Interactive)]
    class: QueueClass,
    /// Print JSON instead of a table.
    #[arg(long)]
    json: bool,
    /// Take readings from this JSON file instead of the host (default:
    /// `$BLUT_ADMISSION_READINGS` when set).
    #[arg(long, value_name = "FILE")]
    readings: Option<PathBuf>,
    /// Check a node that needs a slot of this pool (repeatable), for the
    /// rules' `pools` filter.
    #[arg(long = "pool", value_name = "NAME", hide = true)]
    pools: Vec<String>,
    /// Check a node that needs a GPU, for the rules' `needs` filter.
    #[arg(long, hide = true)]
    gpu: bool,
}

impl RulesArgs {
    /// The node `--class`, `--pool` and `--gpu` describe.
    fn target(&self) -> RuleTarget {
        let mut needs = ResourceNeeds::new();
        for pool in &self.pools {
            needs = needs.with_pool(pool.clone(), 1);
        }
        if self.gpu {
            needs = needs.with_gpu(1, 0);
        }
        RuleTarget::new(self.class).with_needs(needs)
    }
}

/// Run `blut queue rules`.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: RulesArgs) -> anyhow::Result<()> {
    let cfg = crate::config::broker::load()?;
    let rules = cfg.rules.checked().map_err(anyhow::Error::msg)?.to_vec();
    if !args.explain && !args.eval {
        print_list(&rules, cfg.source.as_deref(), args.json)?;
        return Ok(());
    }
    let file = args.readings.clone().or_else(|| {
        std::env::var_os(rules::READINGS_ENV)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
    });
    // A read-only entry: the test seams apply while it reads.
    let _seams = crate::broker::probe::allow_seams();
    let readings: Box<dyn Readings> = match file {
        Some(path) => Box::new(FixedReadings::from_file(&path)?),
        None => Box::new(LiveReadings::shared()),
    };
    let target = args.target();
    let report =
        tokio::task::spawn_blocking(move || rules::explain_for(&rules, readings.as_ref(), &target))
            .await
            .context("reading the rules")?;
    if args.json {
        let mut out = serde_json::json!({
            "class": report.class,
            "admitted": report.admitted(),
            "holds": report.holds(),
            "checks": report.checks,
            "readings": report.readings,
        });
        if !args.pools.is_empty() {
            out["pools"] = serde_json::json!(args.pools);
        }
        if args.gpu {
            out["gpu"] = serde_json::Value::Bool(true);
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else if args.explain {
        print!("{}", report.render(args.all));
    }
    if args.eval && !report.admitted() {
        let holds: Vec<String> = report.holds().iter().map(ToString::to_string).collect();
        return Err(CliExit::new(
            crate::cli::exit::EXIT_FAILED,
            holds.join("; "),
        ));
    }
    Ok(())
}

/// Print the configured rules.
fn print_list(rules: &[Rule], source: Option<&std::path::Path>, json: bool) -> anyhow::Result<()> {
    if json {
        let out = serde_json::json!({ "source": source, "rules": rules });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }
    if rules.is_empty() {
        match source {
            Some(path) => println!("no [[rules]] in {}", path.display()),
            None => println!("no broker config: host admission is off"),
        }
        return Ok(());
    }
    for rule in rules {
        let classes = if rule.classes.is_empty() {
            "all classes".to_string()
        } else {
            rule.classes
                .iter()
                .map(|c| c.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!("{}", rule.name);
        println!("  metric   {}", rule.metric.describe());
        println!("  admit    while {}", rule.describe_limit());
        for credit in &rule.credits {
            println!("  credit   + {}", credit.describe());
        }
        println!("  classes  {classes}");
        if let Some(filters) = rule.describe_filters() {
            println!("  nodes    {filters}");
        }
        println!("  policy   {}", rule.describe_policies());
        if let Some(reason) = &rule.reason {
            println!("  reason   {reason}");
        }
    }
    Ok(())
}
