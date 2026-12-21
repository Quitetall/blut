// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut hpo show` and `blut hpo best`: read a finished search's manifest
//! and report its trials, its outcome and how to reproduce the best one.

use super::*;

/// Resolve the HPO job to inspect: an explicit id (via `jobs::resolve_job_id`,
/// so a prefix works) or — when omitted — the most recent job carrying an
/// `hpo.json` manifest (job ids are timestamp-monotonic, sorted ascending).
pub(in crate::cli) fn resolve_hpo_job(
    job: Option<String>,
) -> Result<(String, crate::hpo::HpoManifest)> {
    let load = |id: &str| -> Option<crate::hpo::HpoManifest> {
        let dir = crate::paths::job_dir(id).ok()?;
        crate::hpo::HpoManifest::read_from(&dir)
    };
    let id = match job {
        Some(q) => crate::jobs::resolve_job_id(&q).map_err(|e| anyhow!("{e}"))?,
        None => crate::jobs::list_jobs()
            .map_err(|e| anyhow!("list jobs: {e}"))?
            .into_iter()
            .rev()
            .map(|s| s.id)
            .find(|id| load(id).is_some())
            .ok_or_else(|| anyhow!("no HPO jobs found (run `blut hpo run ...` first)"))?,
    };
    let manifest =
        load(&id).ok_or_else(|| anyhow!("job '{id}' has no hpo.json (not an HPO run?)"))?;
    Ok((id, manifest))
}

/// `blut hpo show [job] [--json]` — the trial leaderboard.
pub(in crate::cli) fn run_hpo_show(job: Option<String>, json: bool) -> Result<()> {
    let (id, manifest) = resolve_hpo_job(job)?;
    let lines = crate::jobs::read_status_lines(&id).map_err(|e| anyhow!("read status: {e}"))?;
    let board = crate::hpo::leaderboard(&manifest, &lines);
    let errors = failed_trial_errors(&manifest, &lines);
    if json {
        let arr: Vec<_> = board
            .iter()
            .map(|o| {
                let mut row = serde_json::json!({
                    "trial_id": o.trial_id,
                    "objective": o.objective,
                    "status": o.status,
                    "overlay": serde_json::Map::from_iter(
                        o.overlay.iter().map(|(k, v)| (k.clone(), v.clone())),
                    ),
                });
                if let Some(err) = errors.get(&o.trial_id) {
                    row["error"] = serde_json::Value::String(err.clone());
                }
                row
            })
            .collect();
        json_out::emit(
            "blut.hpo-study/v1",
            serde_json::json!({
                "job": id,
                "recipe": manifest.recipe,
                "algo": manifest.algo,
                "metric": manifest.metric,
                "mode": manifest.mode,
                "trials": arr,
            }),
        )?;
        return Ok(());
    }
    println!(
        "hpo {} (job {id}) — {} {} ({} trials)",
        manifest.recipe,
        manifest.metric,
        manifest.mode,
        board.len()
    );
    println!(
        "{:<6} {:<10} {:<10} overlay",
        "trial", manifest.metric, "status"
    );
    for o in &board {
        let obj = match o.objective {
            Some(x) => format!("{x:.4}"),
            None => "—".to_string(),
        };
        let overlay = o
            .overlay
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{:<6} {:<10} {:<10} {}", o.trial_id, obj, o.status, overlay);
    }
    for o in &board {
        if let Some(err) = errors.get(&o.trial_id) {
            println!("trial {} failed: {err}", o.trial_id);
        }
    }
    Ok(())
}

/// `blut hpo best [job] [--json]` — the winning trial's overlay.
pub(in crate::cli) fn run_hpo_best(job: Option<String>, json: bool) -> Result<()> {
    let (id, manifest) = resolve_hpo_job(job)?;
    let lines = crate::jobs::read_status_lines(&id).map_err(|e| anyhow!("read status: {e}"))?;
    let board = crate::hpo::leaderboard(&manifest, &lines);
    // A completed trial's objective is its result. A stopped, failed or
    // still-running trial's best is a partial reading at a smaller budget, so
    // it wins only when nothing has completed yet, and is labelled as such.
    let best = board
        .iter()
        .find(|o| o.objective.is_some() && o.status == "done")
        .or_else(|| board.iter().find(|o| o.objective.is_some()))
        .ok_or_else(|| anyhow!("no trial reported metric '{}' yet", manifest.metric))?;
    if best.status != "done" {
        eprintln!(
            "note: no trial has completed yet; trial {} is {} and its {} is a partial reading",
            best.trial_id, best.status, manifest.metric
        );
    }
    let overlay_obj =
        serde_json::Map::from_iter(best.overlay.iter().map(|(k, v)| (k.clone(), v.clone())));
    // The overlay alone is not the trial: it lands on the job's base args
    // (`args.json`, written by the executor). Printing only the overlay told
    // the user to re-run with the recipe defaults in place of their `--args`,
    // and a dotted dim (`optimizer.lr`) came out as a literal top-level key.
    let base = crate::jobs::job_dir_path(&id)
        .ok()
        .and_then(|dir| std::fs::read_to_string(dir.join("args.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let full = reproduce_args(base, &best.overlay);
    if json {
        // `overlay` is what the trial changed; `args` is the trial's full
        // arguments, the overlay over the job's base args.
        return json_out::emit(
            "blut.hpo-best/v1",
            serde_json::json!({
                "job": id,
                "recipe": manifest.recipe,
                "metric": manifest.metric,
                "trial_id": best.trial_id,
                "status": best.status,
                "objective": best.objective,
                "overlay": overlay_obj,
                "args": full,
            }),
        );
    }
    let best_obj = best
        .objective
        .expect("find() above guarantees objective.is_some()");
    println!(
        "best trial {} — {}={best_obj:.4} (job {id})",
        best.trial_id, manifest.metric,
    );
    for (k, v) in &best.overlay {
        println!("  {k} = {v}");
    }
    println!(
        "\nreproduce: {} recipe run {} --args {}",
        invoked_binary_name(),
        manifest.recipe,
        super::update::shell_join(&[serde_json::to_string(&full).unwrap_or_else(|_| "{}".into())])
    );
    Ok(())
}

/// A trial's full recipe args: its overlay deep-merged over the job's base
/// args (an absent or unreadable base is the empty object).
pub(super) fn reproduce_args(
    base: Option<serde_json::Value>,
    overlay: &[(String, serde_json::Value)],
) -> serde_json::Value {
    let mut full = base.unwrap_or_else(|| serde_json::json!({}));
    crate::hpo::apply_overlay(&mut full, &overlay.to_vec());
    full
}

/// The name this binary was invoked as (`blut`, or a cookbook binary such as
/// `blut-standard`), so a printed command can be pasted as-is.
pub(super) fn invoked_binary_name() -> String {
    std::env::args_os()
        .next()
        .and_then(|arg0| {
            std::path::Path::new(&arg0)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "blut".to_string())
}
