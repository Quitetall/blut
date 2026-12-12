// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut cache prune` must keep for experiments: the checkpoints of
//! champions, rollback targets and open arms, and the code they need.
//! Written by package EX-champion-ops.
//!
//! Checkpoints ([`protected_content_ids`]): every hash on a champion's
//! promotion stack (`model_registry::champion_stack_hashes`), and the
//! `arm.<arm>` checkpoint (the first seed) of every open arm. An arm is open
//! when it has no Killed, Parked, Rejected or Withdrawn disposition after its
//! last Revived, and no Reject verdict since. Other seeds stay prunable until
//! `exp gc` (0.5), so protected arms cannot fill a disk.
//!
//! Code snapshots ([`protected_snapshot_ids`]): the code of every champion
//! and rollback target (through the arm its checkpoint came from), of every
//! open arm and of every queued or live trial; the suite's code, as the
//! newest declaration and every queued or live trial pin it; and every
//! installed cookbook's. A champion whose code was pruned could not be
//! replicated or scored again. A `cookbooks.json` that cannot be read stops
//! the prune.

use std::collections::{BTreeSet, HashSet};

use blut_types::cookbook::InstalledCookbooks;
use blut_types::experiment::{ExperimentDeclared, ResolvedArm, arm_alias};

use crate::exp::champion::{Folded, Sources, declarations, read_ledger};
use crate::framework::artifact::{ArtifactContentId, ContentHash};
use crate::model_registry as mr;

/// The artifacts the cache must keep. An error stops the prune.
pub(crate) fn protected_content_ids() -> anyhow::Result<HashSet<ArtifactContentId>> {
    protected_content_ids_in(&Sources::from_env()?)
}

/// The code snapshots the snapshot store must keep. An error stops the prune.
pub(crate) fn protected_snapshot_ids() -> anyhow::Result<HashSet<String>> {
    let installed = crate::cookbooks::install::read_installed()?;
    protected_snapshot_ids_in(&Sources::from_env()?, &installed)
}

/// [`protected_content_ids`], from the files `src` names. The registry is
/// opened read-only; without one nothing is protected.
pub fn protected_content_ids_in(src: &Sources) -> anyhow::Result<HashSet<ArtifactContentId>> {
    let Some(registry) = mr::open_read_only(&src.registry_db)? else {
        return Ok(HashSet::new());
    };
    let read = read_ledger(src)?;
    let mut hashes = mr::champion_stack_hashes(&registry)?;
    for declared in declarations(&read) {
        let f = Folded::of(&read, declared);
        for arm in f.open_arms() {
            let alias = arm_alias(arm);
            if let Some(hash) =
                mr::resolve_pointer(&registry, &declared.tenant, &declared.model, &alias)?
            {
                hashes.insert(hash);
            }
        }
    }
    Ok(hashes
        .iter()
        .filter_map(|hash| ContentHash::from_hex(hash).ok())
        .map(ArtifactContentId::from_digest)
        .collect())
}

/// [`protected_snapshot_ids`], from the files `src` names and the cookbooks
/// `installed`.
pub fn protected_snapshot_ids_in(
    src: &Sources,
    installed: &InstalledCookbooks,
) -> anyhow::Result<HashSet<String>> {
    let mut ids: BTreeSet<String> = installed.entries.iter().map(|c| c.code.clone()).collect();
    let read = read_ledger(src)?;
    let all = declarations(&read);
    for declared in &all {
        let f = Folded::of(&read, declared);
        ids.extend(suite_code(declared));
        for arm in f.open_arms() {
            ids.extend(
                f.arm(arm)
                    .map(|a| code_ids(&a.resolved))
                    .unwrap_or_default(),
            );
        }
        for trial in f.live_trials() {
            let fp = Some(trial.config_fingerprint.as_str()).filter(|fp| !fp.is_empty());
            if let Some(arm) = f.revision(&trial.arm, fp) {
                ids.extend(code_ids(&arm.resolved));
            }
            let suite = trial.suite_hash.as_deref();
            let pinned = f
                .declarations
                .iter()
                .rev()
                .find(|d| suite.is_none_or(|s| d.suite_hash == s));
            ids.extend(pinned.and_then(|d| suite_code(d)));
        }
    }
    if let Some(registry) = mr::open_read_only(&src.registry_db)? {
        for hash in mr::champion_stack_hashes(&registry)? {
            for origin in mr::origins(&registry, &hash)? {
                let (Some(exp), Some(arm)) = (&origin.experiment, &origin.arm) else {
                    continue;
                };
                let Some(declared) = all
                    .iter()
                    .find(|d| d.tenant == origin.tenant && d.experiment == *exp)
                else {
                    continue;
                };
                let f = Folded::of(&read, declared);
                if let Some(revision) = f.revision(arm, origin.config_fingerprint.as_deref()) {
                    ids.extend(code_ids(&revision.resolved));
                }
            }
        }
    }
    Ok(ids.into_iter().collect())
}

/// The suite's code snapshot, as `declared` pins it.
fn suite_code(declared: &ExperimentDeclared) -> Option<String> {
    declared.suite_pins.as_ref().and_then(|p| p.code.clone())
}

/// The code snapshots an arm's settled arguments name: its target's, its
/// node's (`NodeArgs.code`) and the code that rebuilds its model.
fn code_ids(resolved: &ResolvedArm) -> Vec<String> {
    let text = |value: Option<&serde_json::Value>| value.and_then(|v| v.as_str()).map(String::from);
    let args = &resolved.args;
    [
        resolved.target.as_ref().and_then(|t| t.code.clone()),
        text(args.get("code")),
        text(args.get("model").and_then(|m| m.get("code"))),
    ]
    .into_iter()
    .flatten()
    .filter(|id| !id.is_empty())
    .collect()
}
