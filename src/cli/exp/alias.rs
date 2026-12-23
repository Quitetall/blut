// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The verbs that use or move a model alias. Written by package
//! EX-champion-ops.
//!
//! `exp use` and `exp card` read; `exp promote`, `reject` and `rollback` move
//! or close, through [`crate::exp::champion`]. `promote` and `rollback`
//! reconcile first ([`crate::exp::reconcile`]), so a move made outside
//! `blut exp` is on record before the next one. Exit codes (D7): 2 for a usage
//! error or something that does not exist, 3 for a verdict that is not
//! comparable, 1 for anything else that is refused.

use std::path::Path;

use anyhow::{Result, anyhow};
use blut_types::experiment::{ChampionRef, Decision, ExpRecord};
use serde::Serialize;

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::champion::{self, OpError, Sources};
use crate::framework::Catalog;
use crate::model_registry::{self as mr, ChampionMove};
use crate::tenant::Tenant;

use crate::cli::exit::EXIT_NOT_COMPARABLE;

/// The exit code an operation's error asks for.
pub(super) fn classified(error: anyhow::Error) -> anyhow::Error {
    match error.chain().find_map(|c| c.downcast_ref::<OpError>()) {
        Some(OpError::NotFound(_)) => CliExit::wrap(EXIT_USAGE, error),
        Some(OpError::NotComparable(_)) => CliExit::wrap(EXIT_NOT_COMPARABLE, error),
        _ => error,
    }
}

/// A valid `--tenant`, or a usage error.
pub(super) fn tenant(raw: Option<&str>) -> Result<Option<&str>> {
    match raw {
        Some(t) if Tenant::parse(t).is_none() => {
            Err(CliExit::new(EXIT_USAGE, format!("invalid --tenant '{t}'")))
        }
        other => Ok(other),
    }
}

/// A champion in a line: `<arm>.s<seed>`, else the start of its hash.
fn label(champion: Option<&ChampionRef>, hash: Option<&str>) -> String {
    match champion {
        Some(ChampionRef {
            arm: Some(arm),
            seed: Some(seed),
            ..
        }) => format!("{arm}.s{seed}"),
        _ => hash.map_or_else(
            || "(none)".to_string(),
            |h| h.get(..12).unwrap_or(h).to_string(),
        ),
    }
}

/// Print a champion move: `<model>@champion: <from> -> <to>`, with the arm
/// and seed the ledger's record of it names.
fn print_move(src: &Sources, model: &str, moved: &ChampionMove, tail: &str) -> Result<()> {
    let read = src.ledger().read()?;
    let change = read.records.iter().rev().find_map(|r| match r {
        ExpRecord::ChampionChanged(c) if c.model == model && c.registry_seq == moved.seq => Some(c),
        _ => None,
    });
    let from = label(change.and_then(|c| c.from.as_ref()), moved.from.as_deref());
    let to = label(change.map(|c| &c.to), Some(moved.to.as_str()));
    println!("{model}@champion: {from} -> {to}{tail}");
    Ok(())
}

/// The model name of `exp`.
fn model_of(src: &Sources, tenant: Option<&str>, exp: &str) -> Result<String> {
    let read = champion::read_ledger(src)?;
    Ok(champion::find(&read, tenant, exp)?.model.clone())
}

#[derive(Serialize)]
struct MoveOut<'a> {
    experiment: &'a str,
    #[serde(flatten)]
    moved: &'a ChampionMove,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning: Option<&'a str>,
}

// ── exp use ─────────────────────────────────────────────────────────

/// Arguments of `exp use`.
#[derive(clap::Args, Debug)]
pub(crate) struct UseArgs {
    /// The experiment.
    pub exp: String,
    /// The arm. Without one, the champion.
    pub arm: Option<String>,
    /// That seed of the arm, instead of its first.
    #[arg(long, requires = "arm")]
    pub seed: Option<u64>,
    /// Print only the path of the model on this host.
    #[arg(long, conflicts_with = "json")]
    pub path: bool,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print it as JSON.
    #[arg(long)]
    pub json: bool,
}

/// How to use one checkpoint.
#[derive(Serialize)]
struct ModelUse {
    experiment: String,
    alias: String,
    model_uri: String,
    path_uri: String,
    hash: String,
    status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host: Option<String>,
    /// The model's file or folder, when it is on this host.
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    script: Option<ScriptUse>,
}

/// What a script's model needs to load without BLUT.
#[derive(Serialize)]
struct ScriptUse {
    /// The code snapshot.
    code: String,
    /// Its files, when the snapshot store has them.
    #[serde(skip_serializing_if = "Option::is_none")]
    tree: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    python: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loader: Option<String>,
    /// One shell line that loads the model with its loader.
    #[serde(skip_serializing_if = "Option::is_none")]
    load: Option<String>,
    /// What could not be found.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    notes: Vec<String>,
}

/// `text` in single quotes, for a POSIX shell.
fn sh(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// The shell line that loads the model at `path` with `loader`
/// (`file.py:function`) from the code in `tree`, with `python`.
fn load_line(
    tree: &str,
    python: &str,
    pythonpath: &[String],
    loader: &str,
    path: &Path,
) -> Option<String> {
    let (file, function) = loader.split_once(':')?;
    let mut module = file.strip_suffix(".py")?;
    if let Some(rest) = pythonpath.iter().find_map(|root| {
        module
            .strip_prefix(root.trim_end_matches('/'))
            .and_then(|m| m.strip_prefix('/'))
    }) {
        module = rest;
    }
    let module = module.replace('/', ".");
    let path = serde_json::to_string(&path.to_string_lossy()).ok()?;
    let code = format!("from {module} import {function}; model = {function}({path})");
    let env = if pythonpath.is_empty() {
        String::new()
    } else {
        format!("PYTHONPATH={} ", sh(&pythonpath.join(":")))
    };
    Some(format!(
        "cd {} && {env}{} -c {}",
        sh(tree),
        sh(python),
        sh(&code)
    ))
}

/// What a node's `blut-node.json` beside the model says about loading it.
fn script_use(location: &Path, path: &Path) -> Result<Option<ScriptUse>> {
    let Some(file) = crate::commands::node::output::read_output_file(location)? else {
        return Ok(None);
    };
    let mut notes = Vec::new();
    let tree = match crate::snapshot::code::open(&file.code) {
        Ok((_, dir)) => Some(dir.display().to_string()),
        Err(e) => {
            notes.push(format!("code {}: {e}", file.code));
            None
        }
    };
    let python = match &file.env {
        Some(env) => match crate::snapshot::env::interpreter(env) {
            Ok(python) => Some(python.display().to_string()),
            Err(e) => {
                notes.push(format!("python of {env}: {e}"));
                None
            }
        },
        None => None,
    };
    let loader = file
        .primary
        .as_ref()
        .and_then(|name| file.outputs.get(name))
        .and_then(|out| out.loader.clone());
    let load = loader.as_deref().and_then(|loader| {
        load_line(
            tree.as_deref().unwrap_or("<code>"),
            python.as_deref().unwrap_or("python3"),
            &file.pythonpath,
            loader,
            path,
        )
    });
    Ok(Some(ScriptUse {
        code: file.code,
        tree,
        env: file.env,
        python,
        loader,
        load,
        notes,
    }))
}

fn model_use(src: &Sources, args: &UseArgs) -> Result<ModelUse> {
    let tenant = tenant(args.tenant.as_deref())?;
    let read = champion::read_ledger(src)?;
    let declared = champion::find(&read, tenant, &args.exp)?;
    let registry = mr::open_read_only(&src.registry_db)?.ok_or_else(|| {
        OpError::NotFound(format!(
            "there is no registry at {}",
            src.registry_db.display()
        ))
    })?;
    let (t, model) = (declared.tenant.as_str(), declared.model.as_str());
    let alias = champion::alias_of(args.arm.as_deref(), args.seed);
    let hash = mr::resolve_pointer(&registry, t, model, &alias)?
        .ok_or_else(|| OpError::NotFound(format!("model://{model}@{alias} points at nothing")))?;
    let status = crate::exp::aliases::model_status(&registry, &read, &hash)?;
    let here = crate::host_identity::hostname();
    let origins = mr::origins(&registry, &hash)?;
    let on_this_host = |o: &&mr::ModelOrigin| {
        o.host.as_deref().is_none_or(|h| h == here)
            && o.location.as_deref().is_some_and(|l| Path::new(l).exists())
    };
    let origin = origins
        .iter()
        .rev()
        .find(on_this_host)
        .or_else(|| origins.iter().rev().find(|o| o.location.is_some()));
    let (location, host) = match origin {
        Some(o) => (o.location.clone(), o.host.clone()),
        None => (None, None),
    };
    let mut path = None;
    let mut script = None;
    if let Some(o) = origin.filter(on_this_host)
        && let Some(location) = &o.location
    {
        let location = Path::new(location);
        let file = crate::commands::node::output::model_path(location)?;
        script = script_use(location, &file)?;
        path = Some(file.display().to_string());
    }
    Ok(ModelUse {
        experiment: declared.experiment.clone(),
        model_uri: format!("model://{model}@{alias}"),
        path_uri: format!("model-path://{model}@{alias}"),
        alias,
        hash,
        status: status.to_string(),
        location,
        host,
        path,
        script,
    })
}

pub(crate) async fn run_use(_reg: &Catalog, args: UseArgs) -> Result<()> {
    let src = Sources::from_env()?;
    let used = model_use(&src, &args).map_err(classified)?;
    if args.path {
        let path = used.path.ok_or_else(|| {
            anyhow!(
                "{} is not on this host{}",
                used.model_uri,
                used.host
                    .map(|h| format!(": it is on {h}"))
                    .unwrap_or_default()
            )
        })?;
        println!("{path}");
        return Ok(());
    }
    if args.json {
        return crate::cli::json_out::emit("blut.exp-use/v1", &used);
    }
    let rows = [
        ("model", Some(used.model_uri.as_str())),
        ("path", Some(used.path_uri.as_str())),
        ("hash", Some(used.hash.as_str())),
        ("status", Some(used.status.as_str())),
        ("location", used.location.as_deref()),
        ("host", used.host.as_deref()),
        ("file", used.path.as_deref()),
    ];
    for (key, value) in rows {
        if let Some(value) = value {
            println!("{key:<9}{value}");
        }
    }
    if let Some(script) = &used.script {
        println!(
            "{:<9}{}",
            "code",
            script.tree.as_deref().unwrap_or(&script.code)
        );
        if let Some(python) = &script.python {
            println!("{:<9}{python}", "python");
        }
        if let Some(load) = &script.load {
            println!("{:<9}{load}", "load");
        }
        for note in &script.notes {
            eprintln!("note: {note}");
        }
    }
    Ok(())
}

// ── exp promote ─────────────────────────────────────────────────────

/// Arguments of `exp promote`.
#[derive(clap::Args, Debug)]
pub(crate) struct PromoteArgs {
    /// The experiment.
    pub exp: String,
    /// The arm whose first seed becomes the champion.
    pub arm: String,
    /// Why, for the record.
    #[arg(long)]
    pub reason: String,
    /// Promote although the verdict is reject or indeterminate.
    #[arg(long = "override")]
    pub override_: bool,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the move as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_promote(_reg: &Catalog, args: PromoteArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let actor = crate::exp::actor::acting_user();
    // Boxed: the promotion's future (with the operator's gate) is large, and
    // every `blut` command's future would otherwise carry its size.
    let moved = Box::pin(async {
        crate::exp::reconcile::reconcile(&src, tenant, Some(&args.exp))?;
        champion::promote_manual(
            &src,
            tenant,
            &args.exp,
            &args.arm,
            &args.reason,
            &actor,
            args.override_,
        )
        .await
    })
    .await
    .map_err(classified)?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-promote-result/v1",
            MoveOut {
                experiment: &args.exp,
                moved: &moved,
                warning: None,
            },
        );
    }
    let model = model_of(&src, tenant, &args.exp)?;
    let undo = format!("     undo: blut exp rollback {} --reason WHY", args.exp);
    print_move(&src, &model, &moved, &undo)
}

// ── exp reject ──────────────────────────────────────────────────────

/// Arguments of `exp reject`.
#[derive(clap::Args, Debug)]
pub(crate) struct RejectArgs {
    /// The experiment.
    pub exp: String,
    /// The arm.
    pub arm: String,
    /// Why, for the record.
    #[arg(long)]
    pub reason: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_reject(_reg: &Catalog, args: RejectArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let actor = crate::exp::actor::acting_user();
    let done = champion::reject(&src, tenant, &args.exp, &args.arm, &args.reason, &actor)
        .map_err(classified)?;
    if args.json {
        #[derive(Serialize)]
        struct Out<'a> {
            experiment: &'a str,
            arm: &'a str,
            verdict_id: &'a str,
            appended: bool,
        }
        return crate::cli::json_out::emit(
            "blut.exp-reject-result/v1",
            Out {
                experiment: &args.exp,
                arm: &args.arm,
                verdict_id: &done.verdict_id,
                appended: done.appended,
            },
        );
    }
    if done.appended {
        println!("rejected arm {} on verdict {}", args.arm, done.verdict_id);
    } else {
        println!(
            "arm {} was rejected on verdict {} already",
            args.arm, done.verdict_id
        );
    }
    Ok(())
}

// ── exp rollback ────────────────────────────────────────────────────

/// Arguments of `exp rollback`.
#[derive(clap::Args, Debug)]
pub(crate) struct RollbackArgs {
    /// The experiment.
    pub exp: String,
    /// Why, for the record.
    #[arg(long)]
    pub reason: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the move as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_rollback(_reg: &Catalog, args: RollbackArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let actor = crate::exp::actor::acting_user();
    let done = crate::exp::reconcile::reconcile(&src, tenant, Some(&args.exp))
        .and_then(|_| champion::rollback(&src, tenant, &args.exp, &actor, &args.reason))
        .map_err(classified)?;
    if let Some(warning) = &done.warning {
        eprintln!("warning: {warning}");
    }
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-rollback-result/v1",
            MoveOut {
                experiment: &args.exp,
                moved: &done.moved,
                warning: done.warning.as_deref(),
            },
        );
    }
    let model = model_of(&src, tenant, &args.exp)?;
    print_move(&src, &model, &done.moved, "  (rolled back)")
}

// ── exp reconcile ───────────────────────────────────────────────────

/// Arguments of `exp reconcile`.
#[derive(clap::Args, Debug)]
pub(crate) struct ReconcileArgs {
    /// The experiment. Without one, every experiment.
    pub exp: Option<String>,
    /// Only the experiments of this tenant.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print what it did as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_reconcile(_reg: &Catalog, args: ReconcileArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let report =
        crate::exp::reconcile::reconcile(&src, tenant, args.exp.as_deref()).map_err(classified)?;
    for problem in &report.problems {
        eprintln!("warning: {problem}");
    }
    if args.json {
        return crate::cli::json_out::emit("blut.exp-reconcile/v1", &report);
    }
    println!(
        "reconciled {} experiment(s): {} champion move(s) recorded, {} checkpoint(s) registered",
        report.experiments.len(),
        report.recorded.len(),
        report.registered.len()
    );
    for change in &report.recorded {
        println!(
            "  {}@champion row {}: {:?} -> {}",
            change.model,
            change.registry_seq,
            change.cause,
            label(Some(&change.to), Some(change.to.model_id.as_str()))
        );
    }
    for alias in &report.registered {
        println!("  registered @{alias}");
    }
    Ok(())
}

// ── exp card ────────────────────────────────────────────────────────

/// Arguments of `exp card`.
#[derive(clap::Args, Debug)]
pub(crate) struct CardArgs {
    /// The experiment.
    pub exp: String,
    /// The arm. Without one, the champion.
    pub arm: Option<String>,
    /// That seed of the arm, instead of its first.
    #[arg(long, requires = "arm")]
    pub seed: Option<u64>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the card as JSON.
    #[arg(long)]
    pub json: bool,
}

/// A decision in one word.
fn decision_word(decision: &Decision) -> &'static str {
    match decision {
        Decision::Promote => "promote",
        Decision::Reject { .. } => "reject",
        Decision::Indeterminate { .. } => "indeterminate",
        Decision::NotComparable { .. } => "not comparable",
        Decision::Reported => "reported",
        _ => "unknown",
    }
}

/// The text of an experiment's model card: the lineage card, then the
/// experiment's part and the pointers.
fn render_card(card: &crate::lineage_report::ModelCard) -> String {
    let mut text = card.render();
    if let Some(e) = &card.content.experiment {
        text.push_str(&format!(
            "experiment: {} arm {} seed {}\n",
            e.experiment, e.arm, e.seed
        ));
        if !e.scorecard_id.is_empty() {
            text.push_str(&format!(
                "  scorecard {} on suite {}\n",
                e.scorecard_id, e.suite_hash
            ));
        }
        for v in &e.verdicts {
            let against = v.champion_hash.get(..12).unwrap_or(&v.champion_hash);
            text.push_str(&format!(
                "  verdict {}: {} against {against}\n",
                v.verdict_id,
                decision_word(&v.decision)
            ));
        }
    }
    if !card.pointers.is_empty() {
        text.push_str("pointers:\n");
        for pointer in &card.pointers {
            text.push_str(&format!("  {pointer}\n"));
        }
    }
    text
}

pub(crate) async fn run_card(_reg: &Catalog, args: CardArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let alias = champion::alias_of(args.arm.as_deref(), args.seed);
    // An export: the card is printed through the boundary that judged it,
    // its JSON redacted and its text scrubbed.
    champion::card_with(&src, tenant, &args.exp, &alias, |boundary, card| {
        if args.json {
            return crate::cli::json_out::emit_export(boundary, "blut.model-card/v1", &card);
        }
        let text = boundary
            .export_rendered(&card, render_card)
            .map_err(|e| anyhow!("{e}"))?;
        print!("{text}");
        Ok(())
    })
    .map_err(classified)
}
