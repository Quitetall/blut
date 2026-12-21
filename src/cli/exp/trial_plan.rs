// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp trial plan`: prints the plans of a trial. Written by package
//! EX-trial.
//!
//! The trial is read from the experiment ledger as a driver reads it: its
//! newest `trial_queued` line, the `arm_created` line of its config
//! fingerprint, and the suite pins of the `experiment_declared` line of its
//! suite hash. Nothing is launched and nothing is written. Exit 2 for a trial,
//! arm or checkpoint that is not there.

use anyhow::{Result, anyhow};
use blut_types::experiment::{
    ArmCreated, CHAMPION_ALIAS, EvalSubject, ExpRecord, ExperimentDeclared, TrialMarker,
    TrialQueued, TrialRole, arm_seed_alias,
};
use serde_json::json;

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::ledger::{ExpLedger, ExpLedgerRead};
use crate::exp::spec::{self, SpecSearch};
use crate::exp::trial::{self, PlanView};
use crate::framework::Catalog;

/// Which plan to print.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoleArg {
    /// The plan that trains the arm.
    Train,
    /// The plan that scores the arm's checkpoint for this seed.
    Eval,
    /// The plan that scores the champion.
    ChampionEval,
}

/// Arguments of `exp trial plan`.
#[derive(clap::Args, Debug)]
pub(crate) struct TrialPlanArgs {
    /// The experiment.
    pub exp: String,
    /// The trial, `<exp>.<arm>.s<seed>`.
    pub trial: String,
    /// Which plan.
    #[arg(long, value_enum, default_value = "train")]
    pub role: RoleArg,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// The experiment's spec directory.
    #[arg(long)]
    pub dir: Option<std::path::PathBuf>,
    /// Print the plan as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run(reg: &Catalog, args: TrialPlanArgs) -> Result<()> {
    let ledger = ExpLedger::at(ExpLedger::default_path()?);
    let read = ledger
        .read()
        .map_err(|e| anyhow!("read {}: {e}", ledger.path().display()))?;
    let tenant = args.tenant.as_deref().map(spec::tenant_key);
    let queued = latest_queued(&read, &args.exp, &args.trial, tenant.as_deref())?;
    let arm = arm_of(&read, queued)?;
    let declared = declared_of(&read, queued);
    let search = SpecSearch::from_env(args.dir.clone())?;
    let found = spec::find_spec_dir(&args.exp, &queued.tenant, &search)
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    let spec = spec::load_experiment(&found.dir)?;
    let role = match args.role {
        RoleArg::Train => TrialRole::Train,
        RoleArg::Eval => TrialRole::Eval,
        RoleArg::ChampionEval => TrialRole::ChampionEval,
    };
    let marker = TrialMarker::new(
        &queued.experiment,
        &queued.tenant,
        &queued.arm,
        queued.seed,
        queued.seed_index,
        role,
        queued.purpose,
    )
    .with_config_fingerprint(queued.config_fingerprint.clone());
    let pins = declared.and_then(|d| d.suite_pins.clone());
    let tspec = trial::trial_spec(&spec, &arm.resolved, &marker, pins.clone());
    let (mut out, view) = if role == TrialRole::Train {
        let built = trial::build_train_plan(reg, &tspec)?;
        let view = trial::plan_view(&built.plan)?;
        let out = json!({
            "trial": queued.trial_id,
            "role": "train",
            "model_node": built.model_node,
            "workloads": built.workloads,
        });
        (out, view)
    } else {
        let subject = subject_of(&tspec.tenant, &spec.model, queued, role)?;
        let plan = trial::build_eval_plan(reg, &spec, pins.as_ref(), &subject, None)?;
        let out = json!({
            "trial": queued.trial_id,
            "role": if role == TrialRole::Eval { "eval" } else { "champion_eval" },
            "subject": subject,
        });
        (out, trial::plan_view(&plan)?)
    };
    if args.json {
        out["plan"] = serde_json::to_value(&view)?;
        crate::cli::json_out::emit("blut.exp-trial-plan/v1", &out)?;
    } else {
        print_text(&out, &view);
    }
    Ok(())
}

fn print_text(out: &serde_json::Value, view: &PlanView) {
    println!(
        "trial {}  role {}",
        out["trial"].as_str().unwrap_or(""),
        out["role"].as_str().unwrap_or("")
    );
    if let Some(node) = out["model_node"].as_u64() {
        println!("model node {node}");
    }
    if let Some(subject) = out.get("subject") {
        println!(
            "subject {} at {}",
            subject["label"].as_str().unwrap_or(""),
            subject["location"].as_str().unwrap_or("")
        );
    }
    println!("plan {}", view.name);
    for node in &view.nodes {
        let mut line = format!("  {} {}", node.idx, node.stage);
        if let Some(label) = &node.label {
            line.push_str(&format!(" [{label}]"));
        }
        if let Some(needs) = &node.needs {
            line.push_str(&format!(" needs {needs}"));
        }
        if let Some(secs) = node.timeout_secs {
            line.push_str(&format!(" timeout {secs}s"));
        }
        println!("{line}");
        println!("    args {}", node.args);
    }
    for (from, to) in &view.edges {
        println!("  {from} -> {to}");
    }
}

/// The newest `trial_queued` line of `trial`.
fn latest_queued<'a>(
    read: &'a ExpLedgerRead,
    exp: &str,
    trial: &str,
    tenant: Option<&str>,
) -> Result<&'a TrialQueued> {
    read.records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::TrialQueued(q)
                if q.experiment == exp
                    && q.trial_id == trial
                    && tenant.is_none_or(|t| spec::tenant_key(&q.tenant) == t) =>
            {
                Some(q)
            }
            _ => None,
        })
        .ok_or_else(|| {
            CliExit::new(
                EXIT_USAGE,
                format!("experiment `{exp}` has queued no trial `{trial}`"),
            )
        })
}

/// The `arm_created` line of the trial's config.
fn arm_of<'a>(read: &'a ExpLedgerRead, queued: &TrialQueued) -> Result<&'a ArmCreated> {
    read.records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ArmCreated(a)
                if a.experiment == queued.experiment
                    && a.tenant == queued.tenant
                    && a.arm == queued.arm
                    && a.config_fingerprint == queued.config_fingerprint =>
            {
                Some(a)
            }
            _ => None,
        })
        .ok_or_else(|| {
            CliExit::new(
                EXIT_USAGE,
                format!(
                    "arm `{}` of `{}` has no config {}",
                    queued.arm, queued.experiment, queued.config_fingerprint
                ),
            )
        })
}

/// The declaration whose suite hash the trial was queued with, else the
/// newest one.
fn declared_of<'a>(
    read: &'a ExpLedgerRead,
    queued: &TrialQueued,
) -> Option<&'a ExperimentDeclared> {
    let declared = || {
        read.records.iter().rev().filter_map(|record| match record {
            ExpRecord::ExperimentDeclared(d)
                if d.experiment == queued.experiment && d.tenant == queued.tenant =>
            {
                Some(d)
            }
            _ => None,
        })
    };
    match &queued.suite_hash {
        Some(hash) => declared().find(|d| d.suite_hash == *hash),
        None => declared().next(),
    }
}

/// The checkpoint an eval plan of `role` scores: the trial's own, or the
/// champion.
fn subject_of(
    tenant: &str,
    spec_model: &str,
    queued: &TrialQueued,
    role: TrialRole,
) -> Result<EvalSubject> {
    let path = crate::registry_db::registry_db_path().map_err(|e| anyhow!("{e}"))?;
    let conn = crate::model_registry::open_read_only(&path)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| {
            CliExit::new(
                EXIT_USAGE,
                format!("no model registry at {}", path.display()),
            )
        })?;
    let name =
        crate::model_registry::claimed_name(&conn, &spec::tenant_key(tenant), &queued.experiment)
            .map_err(|e| anyhow!("{e}"))?
            .unwrap_or_else(|| spec_model.to_string());
    let (alias, label) = if role == TrialRole::Eval {
        (
            arm_seed_alias(&queued.arm, queued.seed),
            format!("{}.s{}", queued.arm, queued.seed),
        )
    } else {
        (CHAMPION_ALIAS.to_string(), CHAMPION_ALIAS.to_string())
    };
    trial::registry_subject(&conn, tenant, &name, &alias, &label)?.ok_or_else(|| {
        CliExit::new(
            EXIT_USAGE,
            format!("`{name}@{alias}` points at no checkpoint with a known location"),
        )
    })
}
