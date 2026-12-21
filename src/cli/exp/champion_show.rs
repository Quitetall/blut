// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp champion show`. Written by package EX-champion-ops.
//!
//! It reconciles first, so a move made outside `blut exp` is on record, then
//! prints the champion: its checkpoint, pins, origin and trail. A champion
//! set by bare hash has no origin job, so its config is unknown and it cannot
//! be replicated; the command says so.

use anyhow::Result;
use blut_types::experiment::CHAMPION_ALIAS;
use serde::Serialize;

use super::alias::{classified, tenant};
use crate::exp::champion::{self, Sources};
use crate::framework::Catalog;
use crate::model_registry::{self as mr, ChampionState, ModelOrigin, MoveRecord};

/// Arguments of `exp champion show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// The experiment.
    pub exp: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print it as JSON.
    #[arg(long)]
    pub json: bool,
}

/// What `exp champion show` prints.
#[derive(Serialize)]
struct Shown {
    experiment: String,
    tenant: String,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    champion: Option<ChampionState>,
    /// The jobs that produced it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    origins: Vec<ModelOrigin>,
    /// Whether more seeds of its config can be trained: it has an origin job.
    replicable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
    /// Its trail, oldest first.
    history: Vec<MoveRecord>,
}

fn shown(src: &Sources, tenant: Option<&str>, exp: &str) -> Result<Shown> {
    crate::exp::reconcile::reconcile(src, tenant, Some(exp))?;
    let read = champion::read_ledger(src)?;
    let declared = champion::find(&read, tenant, exp)?;
    let (t, model) = (declared.tenant.clone(), declared.model.clone());
    let registry = mr::open_read_only(&src.registry_db)?;
    let (state, origins, history) = match &registry {
        Some(registry) => {
            let state = mr::current_champion(registry, &t, &model)?;
            let origins = match &state {
                Some(s) => mr::origins(registry, &s.model_hash)?,
                None => Vec::new(),
            };
            let history = mr::history_records(registry, &t, &model, CHAMPION_ALIAS)?;
            (state, origins, history)
        }
        None => (None, Vec::new(), Vec::new()),
    };
    let replicable = !origins.is_empty();
    let note = match &state {
        None => Some(format!(
            "experiment '{exp}' has no champion yet: `blut exp champion set {exp}`"
        )),
        Some(s) if s.external => Some(format!(
            "moved outside `blut exp`: it has no pins, so rescore it (`blut exp champion \
             rescore {exp}`) or roll it back before submitting"
        )),
        Some(_) if !replicable => Some(
            "set by bare hash: it has no origin job, so its config is unknown and it cannot be \
             replicated; set it with job:<id> to replicate it"
                .to_string(),
        ),
        Some(_) => None,
    };
    Ok(Shown {
        experiment: declared.experiment.clone(),
        tenant: t,
        model,
        champion: state,
        origins,
        replicable,
        note,
        history,
    })
}

pub(crate) async fn run(_reg: &Catalog, args: ShowArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    let s = shown(&src, tenant, &args.exp).map_err(classified)?;
    if args.json {
        return crate::cli::json_out::emit("blut.exp-champion/v1", &s);
    }
    println!("champion  model://{}@{CHAMPION_ALIAS}", s.model);
    let Some(state) = &s.champion else {
        if let Some(note) = &s.note {
            println!("{note}");
        }
        return Ok(());
    };
    println!("hash      {}", state.model_hash);
    if let Some(pins) = &state.pins {
        if let (Some(arm), Some(seed)) = (&pins.arm, pins.seed) {
            println!("arm       {arm} seed {seed}");
        }
        println!("suite     {}", pins.suite_hash);
        if !pins.config_fingerprint.is_empty() {
            println!("config    {}", pins.config_fingerprint);
        }
        for id in &pins.scorecard_ids {
            println!("scorecard {id}");
        }
    }
    println!(
        "since     {} by {} (registry row {})",
        state.since,
        state.actor.as_deref().unwrap_or("-"),
        state.generation
    );
    for origin in &s.origins {
        println!(
            "origin    job {} on {}",
            origin.job_id,
            origin.host.as_deref().unwrap_or("-")
        );
    }
    if let Some(note) = &s.note {
        println!("note      {note}");
    }
    println!("history:");
    for row in &s.history {
        let hash = row.model_hash.get(..12).unwrap_or(&row.model_hash);
        println!(
            "  {:>4}  {:<8} {hash}  {}  {}",
            row.seq,
            row.kind,
            row.actor.as_deref().unwrap_or("-"),
            row.reason.as_deref().unwrap_or("")
        );
    }
    Ok(())
}
