// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp compare` and `resolve`: views of `experiment://<recipe>/<run>`
//! over lineage, from before experiments had records of their own.

use anyhow::{Result, anyhow};

use crate::cli::emit_json;
use crate::lineage_db::LineageDb;
use crate::tenant::Tenant;

fn open(tenant: &str) -> Result<(LineageDb, Tenant)> {
    let db = LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let tenant = Tenant::parse(tenant).ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
    Ok((db, tenant))
}

pub(super) fn compare(name: &str, tenant: &str, json: bool) -> Result<()> {
    let (db, tenant) = open(tenant)?;
    let comparison = crate::experiment_registry::compare_latest(&db, name, &tenant)
        .map_err(|e| anyhow!("{e}"))?;
    // An HPO search is compared through its best completed trial: say
    // which, since the metrics are that trial's and not the job's.
    let headline = |run: &str| crate::hpo::results::job_headline_trial(run).map(|(trial, _)| trial);
    let (trial_a, trial_b) = (headline(&comparison.run_a), headline(&comparison.run_b));
    if json {
        let mut value = serde_json::to_value(&comparison)?;
        if let Some(obj) = value.as_object_mut()
            && (trial_a.is_some() || trial_b.is_some())
        {
            obj.insert(
                "hpo_headline_trials".into(),
                serde_json::json!({ "run_a": trial_a, "run_b": trial_b }),
            );
        }
        emit_json(&value)?;
    } else {
        let note = |trial: Option<u32>| {
            trial
                .map(|t| format!("  (HPO: metrics of best completed trial {t})"))
                .unwrap_or_default()
        };
        println!(
            "experiment://{}  tenant={}",
            comparison.experiment, comparison.tenant
        );
        println!("baseline  : {}{}", comparison.run_a, note(trial_a));
        println!("candidate : {}{}", comparison.run_b, note(trial_b));
        println!(
            "{}",
            serde_json::to_string_pretty(&comparison.diff)
                .unwrap_or_else(|e| format!("serialize error: {e}"))
        );
    }
    Ok(())
}

pub(super) fn resolve(uri: &str, tenant: &str, json: bool) -> Result<()> {
    let (db, tenant) = open(tenant)?;
    let run =
        crate::experiment_registry::resolve_uri(&db, uri, &tenant).map_err(|e| anyhow!("{e}"))?;
    if json {
        emit_json(&run)?;
    } else {
        println!("{}", run.job_id);
    }
    Ok(())
}
