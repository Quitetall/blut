// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Adds the ledger records of champion moves made outside `blut exp`.
//! Written by package EX-champion-ops.
//!
//! The model registry is the record of truth for `@champion` (D2); a
//! `ChampionChanged` in `exp-ledger.jsonl` is the projection of one of its
//! trail rows, keyed by `registry_seq`. [`reconcile`] makes the ledger whole
//! again, and may run any number of times:
//!
//! - (a) every champion trail row without its `ChampionChanged` gets one. A
//!   row with no evidence was written by an older binary or a plain
//!   `blut model promote`: its cause is `External` and its decider `None`;
//! - (b) every train job of a trial that finished, but whose checkpoint has no
//!   origin, is registered as its driver would have done
//!   ([`crate::exp::aliases::on_train_end_in`]).
//!
//! `blut exp reconcile` runs it, and `exp promote`, `exp rollback` and
//! `exp champion show` run it first; so does the trial driver when it starts.
//! `exp board` never does: it only reads.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use blut_types::experiment::{
    CHAMPION_ALIAS, ChampionChanged, ChampionRef, ChangeCause, Decider, ExpRecord,
    ExperimentDeclared, TrialOutcome, TrialRole, arm_seed_alias, parse_trial_id,
};
use rusqlite::Connection;
use serde::Serialize;

use crate::error::TrainError;
use crate::exp::champion::{Folded, Sources, declarations, find, now_unix, read_ledger};
use crate::exp::ledger::ExpLedger;
use crate::model_registry::{self as mr, ChampionEvidence, MoveRecord};

/// What [`reconcile`] did.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ReconcileReport {
    /// The experiments it looked at.
    pub experiments: Vec<String>,
    /// The champion moves it recorded, oldest first.
    pub recorded: Vec<ChampionChanged>,
    /// The arm aliases it pointed at checkpoints it registered.
    pub registered: Vec<String>,
    /// Train jobs it could not register, and why.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
}

/// Reconcile `exp`, or every experiment (of `tenant`, when given). Without a
/// registry there is nothing to reconcile and nothing is created.
pub fn reconcile(
    src: &Sources,
    tenant: Option<&str>,
    exp: Option<&str>,
) -> Result<ReconcileReport> {
    let read = read_ledger(src)?;
    let wanted: Vec<&ExperimentDeclared> = match exp {
        Some(exp) => vec![find(&read, tenant, exp)?],
        None => {
            let tenant = tenant.map(crate::exp::spec::tenant_key);
            declarations(&read)
                .into_iter()
                .filter(|d| tenant.as_ref().is_none_or(|t| *t == d.tenant))
                .collect()
        }
    };
    let mut report = ReconcileReport::default();
    if !src.registry_db.try_exists()? {
        return Ok(report);
    }
    let mut registry = mr::open_at(&src.registry_db)?;
    let ledger = src.ledger();
    for declared in wanted {
        report.experiments.push(declared.experiment.clone());
        report
            .recorded
            .extend(record_moves(&ledger, &registry, declared)?);
        let f = Folded::of(&read, declared);
        register_trained(src, &mut registry, &f, &mut report)?;
    }
    Ok(report)
}

/// Append a `ChampionChanged` for every champion trail row of `declared`'s
/// model that has none, oldest first, under the ledger's lock: once per
/// `(tenant, model, registry_seq)`. Returns what it appended. A model name
/// that another experiment owns is left to that one.
pub(crate) fn record_moves(
    ledger: &ExpLedger,
    registry: &Connection,
    declared: &ExperimentDeclared,
) -> Result<Vec<ChampionChanged>> {
    let (tenant, model) = (declared.tenant.as_str(), declared.model.as_str());
    if mr::name_owner(registry, tenant, model)?.is_some_and(|owner| owner != declared.experiment) {
        return Ok(Vec::new());
    }
    let rows = mr::history_records(registry, tenant, model, CHAMPION_ALIAS)?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let appended = ledger.update(|read| {
        let held: BTreeSet<i64> = read
            .records
            .iter()
            .filter_map(|record| match record {
                ExpRecord::ChampionChanged(c)
                    if c.tenant == tenant && c.model == model && c.alias == CHAMPION_ALIAS =>
                {
                    Some(c.registry_seq)
                }
                _ => None,
            })
            .collect();
        let mut out = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            if !held.contains(&row.seq) {
                out.push(projection(
                    declared,
                    row,
                    i.checked_sub(1).map(|j| &rows[j]),
                )?);
            }
        }
        let records = out.iter().cloned().map(ExpRecord::from).collect();
        Ok((records, out))
    })?;
    Ok(appended)
}

/// The evidence of a trail row. Evidence this binary cannot read is an
/// error, never an outside move.
fn evidence(row: &MoveRecord) -> crate::error::Result<Option<ChampionEvidence>> {
    row.evidence
        .clone()
        .map(serde_json::from_value::<ChampionEvidence>)
        .transpose()
        .map_err(|e| {
            TrainError::other(format!(
                "champion trail row {} has evidence this binary cannot read: {e}",
                row.seq
            ))
        })
}

/// The champion a row made, with the arm and seed its evidence names.
fn champion_ref(row: &MoveRecord, ev: Option<&ChampionEvidence>) -> ChampionRef {
    ChampionRef::new(&row.model_hash)
        .with_arm(ev.and_then(|e| e.arm.clone()))
        .with_seed(ev.and_then(|e| e.seed))
}

/// The `ChampionChanged` of trail row `row`, which followed `prev`.
///
/// A rollback by `blut exp rollback` copies the evidence of the step it
/// restores and names its own actor: its cause is `Rollback`. A row with no
/// evidence otherwise is `External` (D2).
fn projection(
    declared: &ExperimentDeclared,
    row: &MoveRecord,
    prev: Option<&MoveRecord>,
) -> crate::error::Result<ChampionChanged> {
    let ev = evidence(row)?;
    let rollback = row.kind == "rollback" && row.actor.is_some();
    let (cause, decider) = if rollback {
        let decider = Decider::Rollback {
            actor: row.actor.clone().unwrap_or_default(),
            reason: row.reason.clone().unwrap_or_default(),
        };
        (ChangeCause::Rollback, Some(decider))
    } else {
        match &ev {
            None => (ChangeCause::External, None),
            Some(ev) => {
                let cause = match &ev.decided_by {
                    Decider::Bootstrap { .. } => ChangeCause::Set,
                    Decider::Repin { .. } => ChangeCause::Repin,
                    Decider::Override { .. } => ChangeCause::Override,
                    Decider::Rollback { .. } => ChangeCause::Rollback,
                    _ => ChangeCause::Promote,
                };
                (cause, Some(ev.decided_by.clone()))
            }
        }
    };
    let from = match prev {
        Some(prev) => Some(champion_ref(prev, evidence(prev)?.as_ref())),
        None => None,
    };
    Ok(ChampionChanged::new(
        &declared.tenant,
        &declared.experiment,
        row.moved_at,
        &declared.model,
        cause,
        champion_ref(row, ev.as_ref()),
        row.seq,
    )
    .with_from(from)
    .with_pins(ev.as_ref().map(|e| e.pins.clone()))
    .with_verdict_id(ev.as_ref().and_then(|e| e.verdict_id.clone()))
    .with_policy(declared.promotion)
    .with_decider(decider))
}

/// Register the checkpoint of each trial's newest train job that finished
/// but has no origin: the driver that should have done it was lost. Only the
/// newest job of a trial counts, so an older checkpoint never takes its
/// alias back.
fn register_trained(
    src: &Sources,
    registry: &mut Connection,
    f: &Folded<'_>,
    report: &mut ReconcileReport,
) -> Result<()> {
    let mut newest: BTreeMap<&str, &str> = BTreeMap::new();
    for (_, s) in &f.starts {
        if s.role == TrialRole::Train {
            newest.insert(&s.trial_id, &s.job_id);
        }
    }
    let d = f.declared;
    for (trial, job) in newest {
        let finished = f
            .ends
            .iter()
            .any(|e| e.job_id == job && e.outcome == TrialOutcome::Completed);
        let Some((_, arm, seed)) = parse_trial_id(trial) else {
            continue;
        };
        if !finished {
            continue;
        }
        let alias = arm_seed_alias(arm, seed);
        let has_origin = match mr::resolve_pointer(registry, &d.tenant, &d.model, &alias)? {
            Some(hash) => mr::origins(registry, &hash)?
                .iter()
                .any(|o| o.job_id == job),
            None => false,
        };
        if has_origin {
            continue;
        }
        let job_dir = src.jobs_dir.join(job);
        if !job_dir.is_dir() {
            report
                .problems
                .push(format!("train job {job} of trial {trial} is gone"));
            continue;
        }
        match crate::exp::aliases::on_train_end_in(registry, &job_dir, now_unix()) {
            Ok(Some(registered)) => report.registered.push(registered.seed_alias),
            Ok(None) => {}
            Err(e) => report.problems.push(format!("train job {job}: {e}")),
        }
    }
    Ok(())
}
