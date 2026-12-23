// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut recipe sweep`: one launch per configuration, with completion
//! records so a rerun skips finished points.

use super::*;

/// Best-effort: record a finished sweep combo into the global sweep-completion
/// index (fingerprint → final-stage output hash + sidecar), so a later sweep
/// re-run skips it. The final stage is the last `output.metadata.json` sidecar
/// (lineage scans stage dirs in order). A failure here must NOT fail the run —
/// the index is a skip optimization, never a correctness gate.
pub(in crate::cli) fn record_sweep_completion(fp: crate::framework::ContentHash, job_id: &str) {
    let recs = match crate::framework::lineage::scan_artifacts(job_id) {
        Ok(recs) => recs,
        Err(e) => {
            tracing::warn!("sweep completion {job_id}: scan artifacts: {e}");
            return;
        }
    };
    // Pick the TERMINAL stage by numeric node-idx. scan_artifacts sorts
    // sidecar paths LEXICALLY, so `.last()` would pick stage "9" over "10" for
    // a ≥10-stage plan — anchor liveness on the real final stage instead.
    let Some(rec) = recs.iter().max_by_key(|r| stage_idx_of(&r.sidecar_path)) else {
        tracing::warn!("sweep completion {job_id}: no artifacts to anchor liveness");
        return;
    };
    let Some(content_id) = rec.meta.content_id() else {
        tracing::warn!(
            "sweep completion {job_id}: terminal artifact has no portable ArtifactContentId"
        );
        return;
    };
    if let Err(e) = crate::config::sweep_index::record_completion(
        fp,
        job_id,
        content_id.digest(),
        rec.sidecar_path.clone(),
    ) {
        tracing::warn!("sweep completion {job_id}: record: {e}");
    }
}

/// Numeric stage index from a sidecar path whose parent dir is
/// `<idx>-<stage_name>`. Returns 0 if unparseable (so a malformed dir never
/// wins the terminal-stage `max_by_key`).
pub(in crate::cli) fn stage_idx_of(sidecar: &std::path::Path) -> u32 {
    sidecar
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .and_then(|n| n.split('-').next())
        .and_then(|d| d.parse::<u32>().ok())
        .unwrap_or(0)
}

/// Config-driven recipe run: compose a base config from `--config-dir` /
/// `--config-name` + `--set` overrides, cartesian-expand `--sweep` axes into
/// combos, then run each through [`run_one_recipe`] (admission-gated, scheduler-
/// lock serialized). Combos already complete in the sweep-index are skipped;
/// a failed combo is tallied and reported, never aborting the rest.
#[allow(clippy::too_many_arguments)]
pub(in crate::cli) async fn run_recipe_sweep(
    reg: &crate::framework::Catalog,
    name: &str,
    config_dir: Option<String>,
    config_name: Option<String>,
    config_key: Option<String>,
    set: &[String],
    sweep: &[String],
    dry_run: bool,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    // INC D (S4): force-recompute — threaded into every combo's run_one_recipe.
    no_cache: bool,
    // ADR 0103: force every combo onto Inline I/O.
    sync_io: bool,
    // ADR 0096: the tenant namespace for every combo's shared cache.
    tenant: crate::tenant::Tenant,
    // ADR 0090: one campaign key shared by every sweep combo.
    experiment: Option<String>,
    // EX-runrec: why each combo's run was launched (`--intent`).
    intent: crate::run_ledger::Intent,
    // `--require-open`: refuse each combo whose custody is not Open.
    require_open: bool,
) -> Result<()> {
    // Fail on a bad recipe name before composing anything.
    lookup_recipe(reg, name)?;
    let dir = config_dir.ok_or_else(|| anyhow!("--config-dir is required in config/sweep mode"))?;
    let cfg_name =
        config_name.ok_or_else(|| anyhow!("--config-name is required in config/sweep mode"))?;
    // Args subtree key (default = recipe name). When the config nests the
    // Args under it, overrides must be dotted paths into that subtree.
    let key = config_key.unwrap_or_else(|| name.to_string());

    let entries = crate::config::expand_and_fingerprint(&dir, &cfg_name, set, sweep)
        .map_err(|e| anyhow!("config compose/expand: {e}"))?;
    if entries.is_empty() {
        return Err(anyhow!("sweep expanded to 0 combos"));
    }
    if let Some(first) = entries.first() {
        warn_overrides_outside_args(&first.config.json, &key, set, sweep);
    }
    // Two combos that hand the recipe the same args are one run, launched
    // twice under different labels: an override did not reach the args.
    let projected: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| project_args(e.config.json.clone(), &key))
        .collect();
    if let Some((i, j)) = first_duplicate(&projected) {
        return Err(anyhow!(
            "sweep combos {:?} and {:?} give the recipe identical args, so an override \
             does not reach them; when the config nests the args under '{key}:', \
             address them as '{key}.<field>=…'",
            entries[i].overrides,
            entries[j].overrides
        ));
    }
    let total = entries.len();
    eprintln!("sweep: {total} combo(s) for recipe '{name}'");

    if dry_run {
        eprintln!("args subtree key: '{key}'");
        let def = reg
            .find(name)
            .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
        let mut invalid = 0usize;
        for (i, e) in entries.iter().enumerate() {
            let verdict = match check_sweep_combo(
                def,
                project_args(e.config.json.clone(), &key),
                &tenant,
                launch_target,
            ) {
                Ok(()) => "ok".to_string(),
                Err(error) => {
                    invalid += 1;
                    format!("INVALID: {error}")
                }
            };
            eprintln!(
                "[{i}] fp={} skip={} overrides={:?} {verdict}",
                e.fingerprint.to_hex(),
                e.cache_skip,
                e.overrides,
            );
        }
        // A dry run that lists combos without compiling them reported a sweep
        // as fine when every combo would fail at launch (e.g. a misspelled
        // `--sweep` key). It now compiles each, as the single-run dry run does.
        if invalid > 0 {
            return Err(anyhow!(
                "{invalid} of {total} sweep combo(s) would fail to compile; nothing was run"
            ));
        }
        return Ok(());
    }

    let (mut ran, mut skipped, mut failed) = (0usize, 0usize, 0usize);
    for (i, entry) in entries.into_iter().enumerate() {
        let fp = entry.fingerprint;
        if entry.cache_skip {
            eprintln!(
                "[{}/{total}] skip — already complete (fp={})",
                i + 1,
                fp.to_hex()
            );
            skipped += 1;
            continue;
        }
        eprintln!("[{}/{total}] run (fp={})", i + 1, fp.to_hex());
        let args = project_args(entry.config.json, &key);
        match run_one_recipe(
            reg,
            name,
            args,
            Some(fp),
            shared_cache,
            launch_target,
            None,
            no_cache,
            sync_io,
            tenant.clone(),
            experiment.clone(),
            intent,
            require_open,
        )
        .await
        {
            Ok(_job_id) => ran += 1,
            Err(e) => {
                eprintln!("[{}/{total}] FAILED: {e}", i + 1);
                failed += 1;
            }
        }
    }
    eprintln!("sweep done — ran {ran}, skipped {skipped}, failed {failed}");
    if failed > 0 {
        return Err(anyhow!("{failed}/{total} sweep combo(s) failed"));
    }
    Ok(())
}

/// Project the recipe's flat Args out of a composed config: when the config
/// nests them under `key` (the recipe name by default) as an object, return
/// that subtree — so `--set`/`--sweep` dotted paths `<key>.field=v` reach the
/// Args. Otherwise (a flat config with no such subtree) return the whole config
/// as-is; it feeds the Args directly and dot-less overrides reach it.
/// Resolve and compile one sweep combo's args without running anything (the
/// check `recipe run --dry-run` applies to a single invocation).
pub(super) fn check_sweep_combo(
    def: &crate::recipes::recipe::RecipeDef,
    args: serde_json::Value,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let args = crate::registry_args::resolve_recipe_args(args, tenant, launch_target)
        .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    (def.compile_fn)(args)
        .map(|_| ())
        .map_err(|e| anyhow!("{e}"))
}

pub(in crate::cli) fn project_args(mut config: serde_json::Value, key: &str) -> serde_json::Value {
    if let serde_json::Value::Object(map) = &mut config
        && let Some(sub) = map.get_mut(key)
        && sub.is_object()
    {
        return sub.take();
    }
    config
}

/// The first pair of equal values, by index.
pub(super) fn first_duplicate(values: &[serde_json::Value]) -> Option<(usize, usize)> {
    for (i, a) in values.iter().enumerate() {
        if let Some(offset) = values[i + 1..].iter().position(|b| b == a) {
            return Some((i, i + 1 + offset));
        }
    }
    None
}

/// Warn about a dot-less `key=val` override when the composed config nests the
/// recipe's Args under `subtree_key`: the override sets a top-level value the
/// recipe never reads. (On a flat config, dot-less keys are value overrides
/// and reach the Args directly.)
pub(in crate::cli) fn warn_overrides_outside_args(
    composed: &serde_json::Value,
    subtree_key: &str,
    set: &[String],
    sweep: &[String],
) {
    if !composed.get(subtree_key).is_some_and(|v| v.is_object()) {
        return;
    }
    for (flag, items) in [("--set", set), ("--sweep", sweep)] {
        for it in items {
            let key = it.split_once('=').map_or(it.as_str(), |(k, _)| k);
            let key = key.trim_start_matches(['+', '~']);
            if !key.contains('.') && key != subtree_key && composed.get(key).is_some() {
                eprintln!(
                    "warning: {flag} '{it}' sets top-level '{key}', but the recipe args are \
                     read from the '{subtree_key}:' subtree; use '{subtree_key}.{key}=…'."
                );
            }
        }
    }
}
