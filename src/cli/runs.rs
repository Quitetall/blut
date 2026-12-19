// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut runs`/`jobs`/`log`/`cancel`/`dag`/`compare`/`results` — job
//! inspection and control. `runs compare` and `runs resolve` are the views of
//! `run://<recipe>/<run>` over lineage; before 0.4 they were `exp compare` and
//! `exp resolve`, and the URI was `experiment://`.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

#[derive(Subcommand, Debug)]
pub(super) enum RunsCommand {
    /// Deprecated alias of `blut compare` (removed in 0.5).
    #[command(hide = true)]
    Diff {
        /// First job id (or unique prefix).
        id1: String,
        /// Second job id (or unique prefix).
        id2: String,
        /// Show identical keys too (default elides them).
        #[arg(long)]
        all: bool,
        /// Emit the comparison as JSON (for scripts/agents).
        #[arg(long)]
        json: bool,
    },
    /// Compare the two newest runs of a recipe in one tenant.
    ///
    /// For two runs you name by job id, use `blut compare <jobA> <jobB>`. For
    /// arms of an experiment, use `blut exp verdict`.
    Compare {
        name: String,
        #[arg(long, default_value = "default")]
        tenant: String,
        #[arg(long)]
        json: bool,
    },
    /// Resolve `run://<recipe>/<run>` to its tenant-scoped lineage row.
    Resolve {
        uri: String,
        #[arg(long, default_value = "default")]
        tenant: String,
        #[arg(long)]
        json: bool,
    },
}

/// The one stderr line `blut runs diff` prints before it runs `blut compare`.
pub(super) fn runs_diff_deprecation_line() -> &'static str {
    "warning: `blut runs diff` is deprecated and will be removed in 0.5; use `blut compare`"
}

/// `blut compare <A> <B>`: two jobs side by side. The launch provenance (recipe
/// and the args that differ, then each outcome), the final metrics with Δ
/// (B − A) from the queryable metric store, and GPU saturation when both runs
/// recorded it. Before 0.4 the provenance half was `blut runs diff`.
///
/// The metric store is a derived index: when it cannot be opened, the
/// provenance still prints and the panel says why it is missing.
pub(super) fn run_compare(a: &str, b: &str, all: bool, json: bool) -> Result<()> {
    use std::collections::BTreeMap;
    let ja = crate::jobs::resolve_job_id(a).map_err(|e| anyhow!("{e}"))?;
    let jb = crate::jobs::resolve_job_id(b).map_err(|e| anyhow!("{e}"))?;
    let provenance = crate::runs::ProvenanceDiff::load(&ja, &jb).map_err(|e| anyhow!("{e}"))?;
    let db = crate::lineage_db::LineageDb::open().map_err(|e| format!("open lineage.db: {e}"));

    let finals = |id: &str| -> Result<BTreeMap<String, f64>> {
        match &db {
            Ok(db) => Ok(db
                .final_metrics(id)
                .map_err(|e| anyhow!("{e}"))?
                .into_iter()
                .collect()),
            Err(_) => Ok(BTreeMap::new()),
        }
    };
    let (ma, mb) = (finals(&ja)?, finals(&jb)?);
    let keys: std::collections::BTreeSet<&String> = ma.keys().chain(mb.keys()).collect();
    let sat = |id: &str| {
        db.as_ref()
            .ok()
            .and_then(|db| db.gpu_saturation(id, 50.0).ok().flatten())
    };
    let (sa, sb) = (sat(&ja), sat(&jb));

    if json {
        let mut out = provenance.to_json(all);
        let metrics: Vec<serde_json::Value> = keys
            .iter()
            .map(|k| {
                let (x, y) = (ma.get(*k).copied(), mb.get(*k).copied());
                serde_json::json!({
                    "metric": k,
                    "a": x,
                    "b": y,
                    "delta": x.zip(y).map(|(x, y)| y - x),
                })
            })
            .collect();
        let sat_json = |s: &Option<crate::lineage_db::GpuSaturation>| {
            s.as_ref()
                .map(|s| serde_json::json!({ "saturation": s.saturation, "wasted": s.wasted }))
        };
        if let Some(obj) = out.as_object_mut() {
            obj.insert("metrics".into(), serde_json::json!(metrics));
            obj.insert(
                "gpu_saturation".into(),
                serde_json::json!({ "a": sat_json(&sa), "b": sat_json(&sb) }),
            );
            if let Err(e) = &db {
                obj.insert("metric_store_error".into(), serde_json::json!(e));
            }
        }
        return emit_json(&out);
    }

    let git = |id: &str| {
        db.as_ref()
            .ok()
            .and_then(|db| db.get_run(id).ok().flatten())
            .and_then(|r| r.git_sha)
            .map(|s| s[..s.len().min(8)].to_string())
            .unwrap_or_else(|| "?".into())
    };
    println!("A  {ja}  git={}", git(&ja));
    println!("B  {jb}  git={}", git(&jb));
    print!("{}", provenance.render(all));

    println!("─ final metrics ─");
    if let Err(e) = &db {
        println!("  (metric store unavailable: {e})");
    } else if keys.is_empty() {
        println!("  (no metrics recorded for either run)");
    } else {
        println!(
            "  {:<18} {:>12} {:>12} {:>12}",
            "metric", "A", "B", "Δ(B−A)"
        );
        for k in keys {
            let fmt = |v: Option<&f64>| v.map(|x| format!("{x:.4}")).unwrap_or_else(|| "—".into());
            let delta = match (ma.get(k), mb.get(k)) {
                (Some(x), Some(y)) => format!("{:+.4}", y - x),
                _ => "—".into(),
            };
            println!(
                "  {:<18} {:>12} {:>12} {:>12}",
                k,
                fmt(ma.get(k)),
                fmt(mb.get(k)),
                delta
            );
        }
    }
    if let (Some(sa), Some(sb)) = (sa, sb) {
        println!(
            "\nGPU saturation   A {:.1}% (wasted {:.0}%)   B {:.1}% (wasted {:.0}%)",
            sa.saturation,
            sa.wasted * 100.0,
            sb.saturation,
            sb.wasted * 100.0
        );
    }
    Ok(())
}

/// `blut results <job> [--json] [--metric M]` — one run's results from the
/// metric store (ADR 0156 A3): best (peak) value + per-step trajectory of one
/// metric + the produced output's sidecar path (and, when the run reports
/// them, per-band `*prd` finals). Replaces grepping `BLUT_METRIC` out of raw
/// logs and `ls -t`-hunting the run CSV. The metric store is a derived,
/// rebuildable index (ADR 0156 §3) — an un-flushed/just-started job has no rows
/// yet, so we say "no data yet" rather than erroring.
///
/// The metric is `metric`, else the primary metric the job's recipe declares
/// ([`crate::framework::Cookbook::primary_metric`]). The engine names none of
/// its own: with neither, this fails and lists the metrics the job recorded.
pub(super) fn run_results(
    reg: &crate::framework::Catalog,
    job: &str,
    json: bool,
    metric: Option<&str>,
    force_maximize: Option<bool>,
) -> Result<()> {
    let job_id = crate::jobs::resolve_job_id(job).map_err(|e| anyhow!("{e}"))?;
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("open lineage.db: {e}"))?;
    let metric = match metric {
        Some(m) => m.to_string(),
        None => results_metric(reg, &db, &job_id)?,
    };
    let metric = metric.as_str();

    // Direction: explicit --maximize/--minimize wins; then the direction a
    // cookbook declares for the metric; else the name heuristic (a
    // loss/error-shaped name minimizes, anything else maximizes).
    let maximize = force_maximize
        .or_else(|| reg.metric_maximizes(metric))
        .unwrap_or_else(|| {
            let lower = metric.to_ascii_lowercase();
            !(lower.contains("prd")
                || lower.contains("loss")
                || lower.contains("err")
                || lower.contains("mae")
                || lower.contains("rmse")
                || lower.contains("nrmse"))
        });

    let best = db
        .best_metric(&job_id, metric, maximize)
        .map_err(|e| anyhow!("{e}"))?;
    let series = db
        .metric_series(&job_id, metric)
        .map_err(|e| anyhow!("{e}"))?;
    let finals = db.final_metrics(&job_id).map_err(|e| anyhow!("{e}"))?;
    // per-band PRD: final metrics whose name carries a band prefix + "prd"
    // (delta_prd / theta_prd / … — emitted by --detail-bands).
    let per_band: Vec<(String, f64)> = finals
        .iter()
        .filter(|(k, _)| {
            let kl = k.to_ascii_lowercase();
            kl.contains("prd") && kl != "prd" && kl != metric.to_ascii_lowercase()
        })
        .cloned()
        .collect();
    let ckpt = db
        .terminal_artifact(&job_id)
        .map_err(|e| anyhow!("{e}"))?
        .and_then(|a| a.sidecar_path);

    let has_data = best.is_some() || !series.is_empty() || !finals.is_empty() || ckpt.is_some();

    if json {
        let traj: Vec<serde_json::Value> = series
            .iter()
            .map(|(s, v)| serde_json::json!({ "step": s, "value": v }))
            .collect();
        let band_obj: serde_json::Map<String, serde_json::Value> = per_band
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::json!(v)))
            .collect();
        let out = serde_json::json!({
            "job": job_id,
            "metric": metric,
            "maximize": maximize,
            "has_data": has_data,
            "best": best.map(|(step, value)| serde_json::json!({ "step": step, "value": value })),
            "trajectory": traj,
            "per_band_prd": band_obj,
            "ckpt_path": ckpt,
        });
        emit_json(&out)?;
        return Ok(());
    }

    println!("job  {job_id}");
    if !has_data {
        println!("(no data yet — the run hasn't flushed any metrics to the store)");
        return Ok(());
    }
    match best {
        Some((step, value)) => println!(
            "best {metric}  {value:.4}  @ step {step}  ({} of {} samples)",
            if maximize { "max" } else { "min" },
            series.len()
        ),
        None => println!("best {metric}  — (no per-step samples recorded)"),
    }
    if let Some(p) = &ckpt {
        // The final stage's artifact sidecar; `blut artifact inspect` reads it.
        println!("output sidecar {p}");
    }
    if !per_band.is_empty() {
        println!("\nper-band PRD (final):");
        for (k, v) in &per_band {
            println!("  {k:<16} {v:>8.3}");
        }
    }
    if !series.is_empty() {
        // A compact sparkline-free trajectory tail (last up to 8 points) so the
        // shape is legible without a plotting dep.
        let tail: Vec<&(i64, f64)> = series.iter().rev().take(8).collect();
        print!("\n{metric} trajectory (last {}):", tail.len());
        for (s, v) in tail.into_iter().rev() {
            print!("  {s}:{v:.4}");
        }
        println!();
    }
    Ok(())
}

/// The metric `blut results` reports when no `--metric` is given: the
/// primary metric the job's recipe declares. Without one, an error that names
/// the metrics the job did record, so the next command is a copy away.
fn results_metric(
    reg: &crate::framework::Catalog,
    db: &crate::lineage_db::LineageDb,
    job_id: &str,
) -> Result<String> {
    let recipe = db
        .get_run(job_id)
        .map_err(|e| anyhow!("{e}"))?
        .map(|run| run.recipe);
    if let Some(metric) = recipe.as_deref().and_then(|r| reg.primary_metric(r)) {
        return Ok(metric);
    }
    let recorded: Vec<String> = db
        .final_metrics(job_id)
        .map_err(|e| anyhow!("{e}"))?
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    Err(anyhow!(
        "{}",
        no_metric_message("blut results", recipe.as_deref(), &recorded)
    ))
}

/// Why a command that needs a metric has none: no `--metric`, and `recipe`
/// (when known) declares no primary metric. `recorded` lists what the run
/// reported, when the caller knows.
pub(super) fn no_metric_message(
    command: &str,
    recipe: Option<&str>,
    recorded: &[String],
) -> String {
    let why = match recipe {
        Some(r) => format!("recipe '{r}' declares no primary metric"),
        None => "the run has no recipe in the lineage index".to_string(),
    };
    let mut msg = format!("{command} needs --metric NAME: {why}");
    if !recorded.is_empty() {
        msg.push_str(&format!("; this run recorded: {}", recorded.join(", ")));
    }
    msg
}

/// `blut dag <job> [--json]` — render a job's DAG: per-node status + edges,
/// built from the persisted `plan.json` + the live `status.jsonl` (+ HPO trial
/// attribution when present). No daemon; re-run to refresh.
pub(super) fn run_dag(job: Option<String>, json: bool) -> Result<()> {
    let job_id = match job {
        Some(q) => crate::jobs::resolve_job_id(&q).map_err(|e| anyhow!("{e}"))?,
        // `list_jobs` sorts ascending by timestamp-monotonic id; prefer the most
        // recent job that ACTUALLY has a `plan.json` (a pre-v0.20 run has none,
        // so blindly taking the last job would error on a stale job).
        None => crate::jobs::list_jobs()
            .map_err(|e| anyhow!("list jobs: {e}"))?
            .into_iter()
            .rev()
            .map(|s| s.id)
            .find(|id| {
                crate::paths::job_dir(id)
                    .ok()
                    .and_then(|d| crate::framework::graph::PlanGraph::read_from(&d))
                    .is_some()
            })
            .ok_or_else(|| anyhow!("no jobs with a plan.json (run a recipe first)"))?,
    };
    let snap = crate::framework::graph_snapshot(&job_id).map_err(|e| anyhow!("{e}"))?;
    if json {
        emit_json(&snap)?;
        return Ok(());
    }
    // Tally per-status for a one-line header.
    let mut counts: std::collections::BTreeMap<&'static str, u32> =
        std::collections::BTreeMap::new();
    for n in &snap.nodes {
        *counts.entry(n.status.as_str()).or_default() += 1;
    }
    let tally = counts
        .iter()
        .map(|(s, c)| format!("{c} {s}"))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "dag {} (job {}) — {} nodes, {} edges [{tally}]",
        snap.name,
        snap.job,
        snap.nodes.len(),
        snap.edges.len()
    );
    println!(
        "{:<4} {:<22} {:<8} {:<8} {:<6} preds  detail",
        "idx", "ingredient", "status", "elapsed", "trial"
    );
    for n in &snap.nodes {
        let preds = snap
            .edges
            .iter()
            .filter(|e| e.to == n.idx)
            .map(|e| e.from.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let preds = if preds.is_empty() {
            "─".to_string()
        } else {
            preds
        };
        let elapsed = n
            .elapsed_secs
            .map(|s| format!("{s:.1}s"))
            .unwrap_or_else(|| "─".into());
        let trial = n
            .hpo
            .as_ref()
            .map(|h| format!("t{}", h.trial_id))
            .unwrap_or_else(|| "─".into());
        // For an HPO node the overlay (the diff that defines the trial) is the
        // useful detail; otherwise fall back to the args summary.
        let detail = match &n.hpo {
            Some(h) => h
                .overlay
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" "),
            None => n.args_summary.clone(),
        };
        println!(
            "{:<4} {:<22} {:<8} {:<8} {:<6} {:<6} {}",
            n.idx,
            n.stage_name,
            n.status.as_str(),
            elapsed,
            trial,
            preds,
            detail
        );
    }
    Ok(())
}

/// What a job ran: its recipe (from the resume marker a registry recipe
/// writes, else the plan graph every plan launch writes, which is also what
/// the lineage index records), else a legacy single-trainer job's output name.
/// The `jobs` column showed only that output name, which no plan launch has,
/// so it read `-` for every job a recipe ran.
fn job_recipe(job: &jobs::JobSummary) -> Option<String> {
    let dir = crate::paths::job_dir(&job.id).ok();
    dir.as_deref()
        .and_then(|dir| RecipeMarker::read_from(dir).ok().map(|marker| marker.name))
        .or_else(|| {
            dir.as_deref()
                .and_then(crate::framework::PlanGraph::read_from)
                .map(|graph| graph.name)
        })
        .or_else(|| job.output_name.clone())
}

/// One job in `blut jobs --json` (`blut.jobs/v1`) and `blut jobs --id
/// <ID> --json` (`blut.job/v1`). The training fields are absent for a job
/// that reports none, such as a shell command.
#[derive(serde::Serialize)]
pub(super) struct JobRow {
    id: String,
    state: JobState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recipe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_step: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    final_loss: Option<f32>,
}

/// The schema tag of `blut jobs --json`.
pub(super) const JOBS_SCHEMA: &str = "blut.jobs/v1";
/// The schema tag of `blut jobs --id <ID> --json`.
pub(super) const JOB_SCHEMA: &str = "blut.job/v1";

impl JobRow {
    pub(super) fn of(job: &jobs::JobSummary) -> Self {
        Self::with(job, job_pid(job), job_recipe(job))
    }

    /// `job`'s row, with the pid and recipe already looked up.
    pub(super) fn with(job: &jobs::JobSummary, pid: Option<u32>, recipe: Option<String>) -> Self {
        Self {
            id: job.id.clone(),
            state: job.state,
            pid,
            recipe,
            output_name: job.output_name.clone(),
            last_step: job.last_step,
            last_loss: job.last_loss,
            final_loss: job.final_loss,
        }
    }
}

/// The pid `blut cancel` signals: the trainer's, else, for a live job whose
/// stages run in-process, the `blut` process driving it.
fn job_pid(job: &jobs::JobSummary) -> Option<u32> {
    job.pid.or_else(|| {
        job.state
            .is_live()
            .then(|| jobs::live_driver(&job.id))
            .flatten()
    })
}

pub(super) fn run_jobs(id: Option<&str>, json: bool) -> Result<()> {
    let mut jobs = jobs::list_jobs()?;
    if let Some(query) = id {
        let id = jobs::resolve_job_id(query)?;
        jobs.retain(|job| job.id == id);
        if json {
            let job = jobs
                .first()
                .ok_or_else(|| anyhow!("job {id} is no longer listed"))?;
            return super::json_out::emit(JOB_SCHEMA, JobRow::of(job));
        }
    }
    if json {
        let rows: Vec<JobRow> = jobs.iter().map(JobRow::of).collect();
        return super::json_out::emit(JOBS_SCHEMA, serde_json::json!({ "jobs": rows }));
    }
    if jobs.is_empty() {
        println!("no jobs.");
        return Ok(());
    }
    println!(
        "{:<25} {:<10} {:<8} {:<24} last",
        "id", "state", "pid", "recipe"
    );
    for j in jobs {
        let last = match (j.last_step, j.last_loss, j.final_loss) {
            (_, _, Some(fl)) => format!("final_loss={fl:.4}"),
            (Some(step), Some(loss), _) => format!("step={step} loss={loss:.4}"),
            _ => "-".into(),
        };
        let pid = job_pid(&j)
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        let recipe = job_recipe(&j).unwrap_or_else(|| "-".into());
        println!(
            "{:<25} {:<10} {:<8} {:<24} {}",
            j.id,
            j.state.as_str(),
            pid,
            recipe,
            last
        );
    }
    Ok(())
}

pub(super) fn run_runs_cmd(cmd: RunsCommand) -> Result<()> {
    match cmd {
        RunsCommand::Diff {
            id1,
            id2,
            all,
            json,
        } => {
            eprintln!("{}", runs_diff_deprecation_line());
            run_compare(&id1, &id2, all, json)
        }
        RunsCommand::Compare { name, tenant, json } => compare_latest_runs(&name, &tenant, json),
        RunsCommand::Resolve { uri, tenant, json } => resolve_run_uri(&uri, &tenant, json),
    }
}

fn open_lineage_for(tenant: &str) -> Result<(crate::lineage_db::LineageDb, crate::tenant::Tenant)> {
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let tenant = crate::tenant::Tenant::parse(tenant)
        .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
    Ok((db, tenant))
}

/// `blut runs compare <recipe>`: the two newest runs of a recipe in a tenant.
pub(super) fn compare_latest_runs(name: &str, tenant: &str, json: bool) -> Result<()> {
    let (db, tenant) = open_lineage_for(tenant)?;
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
            "{}{}  tenant={}",
            crate::experiment_registry::RUN_SCHEME,
            comparison.experiment,
            comparison.tenant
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

/// `blut runs resolve <uri>`: `run://` (or the older `experiment://`) to the
/// job id of its lineage row.
pub(super) fn resolve_run_uri(uri: &str, tenant: &str, json: bool) -> Result<()> {
    let (db, tenant) = open_lineage_for(tenant)?;
    let run =
        crate::experiment_registry::resolve_uri(&db, uri, &tenant).map_err(|e| anyhow!("{e}"))?;
    if json {
        emit_json(&run)?;
    } else {
        println!("{}", run.job_id);
    }
    Ok(())
}

pub(super) async fn run_cancel(id_query: &str, grace: Duration) -> Result<()> {
    let id = jobs::resolve_job_id(id_query)?;
    let state = jobs::read_state(&id).ok();
    if let Some(state @ (JobState::Done | JobState::Failed | JobState::Cancelled)) = state
        && jobs::live_driver(&id).is_none()
    {
        // A Slurm job or a systemd unit one of its stages started can still
        // run (its BLUT process was killed after recording the state); this
        // stops and reports those, and leaves the state as it is.
        jobs::cancel_job(&id, grace).await?;
        eprintln!(
            "{id} already finished ({}); nothing else to cancel.",
            state.as_str()
        );
        return Ok(());
    }
    eprintln!("cancelling {id} (grace {grace:?})...");
    // Says who cancelled before anything is stopped.
    crate::cancel_origin::cancel_by_user(&id, grace).await?;
    eprintln!("cancelled.");
    Ok(())
}

/// What `blut log` says when it has nothing to print: no trainer progress and
/// no stage output (`stage`: of the stage `--stage` named). A job whose
/// stages run in-process records stage events only, and the log printed
/// nothing at all with exit 0, as if the job had never run. The hint goes to
/// stderr so `--json` stays clean.
fn empty_log_hint(id: &str, stage: bool) -> Result<String> {
    if stage {
        return Ok(format!("that stage of {id} has written no output yet."));
    }
    let n = jobs::read_status_lines(id)?.len();
    Ok(if n == 0 {
        format!("no log entries recorded for {id} yet.")
    } else {
        format!(
            "no output in {id}'s log: no trainer progress and no stage output; its {n} \
             stage event(s) are shown by `blut dag {id}` (and `blut lineage show {id}`)."
        )
    })
}

/// The trainer progress of a job as `blut log` prints it: [`jobs::render_log`]
/// lines, each prefixed with the stage that forwarded it when more than one
/// stage did (the trials of an HPO run, say), so interleaved progress stays
/// attributable. `notes[i]`, when present, is appended to update `i`'s lines.
fn render_progress(progress: &[jobs::Progress], notes: &[Option<String>]) -> String {
    let sources: std::collections::BTreeSet<_> =
        progress.iter().filter_map(|p| p.source.as_ref()).collect();
    let attributed = sources.len() >= 2;
    let mut out = String::new();
    for (i, p) in progress.iter().enumerate() {
        let prefix = match (&p.source, attributed) {
            (Some((idx, stage)), true) => format!("[{idx} {stage}] "),
            _ => String::new(),
        };
        let note = notes.get(i).and_then(Option::as_deref);
        for line in jobs::render_log(std::slice::from_ref(&p.update)).lines() {
            out.push_str(&prefix);
            out.push_str(line);
            if let Some(note) = note {
                out.push_str("  (");
                out.push_str(note);
                out.push(')');
            }
            out.push('\n');
        }
    }
    out
}

/// Where a path a trainer reported lives now. A stage runs in a private
/// attempt directory, `<job>/stages/.tmp-<idx>-<stage>-<key>`, which is renamed
/// to `<job>/stages/<idx>-<stage>` when the stage commits, so the `saved` and
/// `done` paths a trainer prints name a directory that no longer exists.
#[derive(Debug, PartialEq)]
enum AttemptPath {
    /// The attempt committed: the same file under the committed directory.
    Committed(std::path::PathBuf),
    /// The path is still in an attempt directory (the stage is running, or
    /// that attempt did not commit); `stages/<idx>-<stage>` is where it moves
    /// on commit.
    Uncommitted { committed_dir: String },
    /// Not inside one of this job's attempt directories.
    Other,
}

fn attempt_path(job_id: &str, path: &std::path::Path) -> AttemptPath {
    use std::path::{Component, PathBuf};
    let comps: Vec<Component<'_>> = path.components().collect();
    let found = comps.windows(3).position(|w| {
        w[0].as_os_str() == job_id
            && w[1].as_os_str() == "stages"
            && w[2].as_os_str().to_string_lossy().starts_with(".tmp-")
    });
    let Some(at) = found else {
        return AttemptPath::Other;
    };
    let tmp_name = comps[at + 2].as_os_str().to_string_lossy().into_owned();
    // `.tmp-<idx>-<stage>-<key hex>` → `<idx>-<stage>`.
    let Some((committed_name, key)) = tmp_name[".tmp-".len()..].rsplit_once('-') else {
        return AttemptPath::Other;
    };
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return AttemptPath::Other;
    }
    let stages: PathBuf = comps[..at + 2].iter().collect();
    let tmp_dir = stages.join(&tmp_name);
    let committed_dir = stages.join(committed_name);
    if committed_dir.is_dir() && !tmp_dir.exists() {
        let rest: PathBuf = comps[at + 3..].iter().collect();
        AttemptPath::Committed(committed_dir.join(rest))
    } else {
        AttemptPath::Uncommitted {
            committed_dir: format!("stages/{committed_name}"),
        }
    }
}

/// [`attempt_path`] applied to the paths in a job's progress: a committed
/// attempt's `saved` / `done` path is rewritten to the committed directory;
/// one still in an attempt directory is kept and gets a note saying so.
fn commit_attempt_paths(
    job_id: &str,
    progress: Vec<jobs::Progress>,
) -> (Vec<jobs::Progress>, Vec<Option<String>>) {
    let mut notes = Vec::with_capacity(progress.len());
    let progress = progress
        .into_iter()
        .map(|mut p| {
            let path = match &mut p.update {
                crate::protocol::StatusUpdate::Saved { path } => Some(path),
                crate::protocol::StatusUpdate::Done { checkpoint_dir, .. } => Some(checkpoint_dir),
                _ => None,
            };
            let mut note = None;
            if let Some(path) = path {
                match attempt_path(job_id, path) {
                    AttemptPath::Committed(committed) => *path = committed,
                    AttemptPath::Uncommitted { committed_dir } => {
                        note = Some(format!(
                            "attempt directory; it becomes {committed_dir} when the stage commits"
                        ));
                    }
                    AttemptPath::Other => {}
                }
            }
            notes.push(note);
            p
        })
        .collect();
    (progress, notes)
}

/// `blut log`: a job's trainer progress when it has some, else what its
/// stages wrote ([`stage_logs`]). `--stage` and `--follow` show the stage
/// logs of any job.
pub(super) async fn run_log(
    id_query: &str,
    tail: usize,
    json: bool,
    stage: Option<&str>,
    follow: bool,
) -> Result<()> {
    let id = jobs::resolve_job_id(id_query)?;
    let job_dir = jobs::job_dir_path(&id)?;
    if follow {
        return stage_logs::follow(&id, &job_dir, stage, tail, json).await;
    }
    let progress = if stage.is_some() {
        Vec::new()
    } else {
        jobs::read_progress(&id)?
    };
    if progress.is_empty() {
        let all = stage_logs::stage_logs(&job_dir)?;
        let logs = stage_logs::select(&job_dir, all.clone(), stage);
        if let Some(wanted) = stage
            && logs.is_empty()
        {
            return Err(stage_logs::no_such_stage(&id, wanted, &all));
        }
        if !stage_logs::print(&logs, tail, json)? {
            eprintln!("{}", empty_log_hint(&id, stage.is_some())?);
        }
        return Ok(());
    }
    let (progress, notes) = commit_attempt_paths(&id, progress);
    if json {
        // Status stream as JSON lines (one StatusUpdate per line), tail-trimmed
        // like the rendered view. An update a stage forwarded also names it
        // (`node_idx`, `stage_name`).
        let start = if tail == 0 {
            0
        } else {
            progress.len().saturating_sub(tail)
        };
        for p in &progress[start..] {
            let mut line =
                serde_json::to_value(&p.update).map_err(|e| anyhow!("serialize status: {e}"))?;
            if let (Some((idx, stage)), Some(object)) = (&p.source, line.as_object_mut()) {
                object.insert("node_idx".into(), serde_json::json!(idx));
                object.insert("stage_name".into(), serde_json::json!(stage));
            }
            println!("{line}");
        }
        return Ok(());
    }
    let rendered = render_progress(&progress, &notes);
    if tail == 0 {
        print!("{rendered}");
    } else {
        let lines: Vec<&str> = rendered.lines().collect();
        let start = lines.len().saturating_sub(tail);
        for l in &lines[start..] {
            println!("{l}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod progress_render_tests {
    use super::{job_recipe, render_progress};
    use crate::jobs::{JobState, JobSummary, Progress};
    use crate::protocol::StatusUpdate;

    fn step(source: Option<(u32, &str)>, step: u32, loss: f32) -> Progress {
        Progress {
            source: source.map(|(idx, stage)| (idx, stage.to_string())),
            update: StatusUpdate::Step {
                step,
                total: 2,
                loss,
                lr: 0.001,
                vram_mb: 0,
            },
        }
    }

    /// One trainer stage renders as before; the interleaved progress of two
    /// (the trials of an HPO run) says which stage each line came from.
    #[test]
    fn interleaved_progress_names_its_stage() {
        let one = render_progress(&[step(Some((0, "train")), 1, 2.0), step(None, 2, 1.0)], &[]);
        assert_eq!(
            one,
            "step 1/2  loss=2.0000  lr=1.00e-3  vram=0MB\nstep 2/2  loss=1.0000  lr=1.00e-3  vram=0MB\n"
        );
        let two = render_progress(
            &[
                step(Some((1, "train")), 1, 2.0),
                step(Some((2, "train")), 1, 3.0),
            ],
            &[],
        );
        assert_eq!(
            two,
            "[1 train] step 1/2  loss=2.0000  lr=1.00e-3  vram=0MB\n\
             [2 train] step 1/2  loss=3.0000  lr=1.00e-3  vram=0MB\n"
        );
    }

    /// E2E follow-up: `blut log` showed the `.tmp-…` attempt directory a
    /// trainer saved into, which is renamed when the stage commits. A
    /// committed attempt's paths name the committed directory; a path still
    /// in an attempt directory says so.
    #[test]
    fn saved_paths_follow_the_committed_stage_directory() {
        use crate::protocol::StatusUpdate;
        use std::path::PathBuf;
        let td = tempfile::tempdir().unwrap();
        let id = "20261030-000000-000000002";
        let stages = td.path().join(id).join("stages");
        let tmp = stages.join(".tmp-1-train-0a1b2c");
        let saved = |p: PathBuf| Progress {
            source: Some((1, "train".into())),
            update: StatusUpdate::Saved { path: p },
        };
        let done = |p: PathBuf| Progress {
            source: Some((1, "train".into())),
            update: StatusUpdate::Done {
                final_loss: 0.5,
                checkpoint_dir: p,
            },
        };
        let elsewhere = PathBuf::from("/data/ckpt");
        let progress = || {
            vec![
                saved(tmp.join("ckpt/step-10")),
                done(tmp.join("ckpt")),
                saved(elsewhere.clone()),
            ]
        };

        // Running: the attempt directory exists; the path is kept and noted.
        std::fs::create_dir_all(tmp.join("ckpt")).unwrap();
        let (running, notes) = super::commit_attempt_paths(id, progress());
        assert_eq!(running, progress());
        let rendered = render_progress(&running, &notes);
        assert!(
            rendered
                .lines()
                .next()
                .unwrap()
                .ends_with("(attempt directory; it becomes stages/1-train when the stage commits)"),
            "{rendered}"
        );
        assert_eq!(notes[2], None, "a path outside the job is left alone");

        // Committed: the attempt directory was renamed.
        std::fs::rename(&tmp, stages.join("1-train")).unwrap();
        let (committed, notes) = super::commit_attempt_paths(id, progress());
        assert_eq!(
            committed,
            vec![
                saved(stages.join("1-train/ckpt/step-10")),
                done(stages.join("1-train/ckpt")),
                saved(elsewhere.clone()),
            ]
        );
        assert!(notes.iter().all(Option::is_none), "{notes:?}");
        assert!(!render_progress(&committed, &notes).contains(".tmp-"));

        // Another job's attempt directory is not this job's.
        assert_eq!(
            super::attempt_path("other-job", &stages.join(".tmp-1-train-0a1b2c/x")),
            super::AttemptPath::Other
        );
    }

    /// The `jobs` column showed only a legacy single-trainer output name, so
    /// it read `-` for every job a recipe ran.
    #[test]
    fn a_jobs_row_names_the_recipe_the_job_ran() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var_os("LAMU_TRAIN_JOBS_DIR");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path()) };
        let summary = |id: &str, output_name: Option<&str>| JobSummary {
            id: id.into(),
            state: JobState::Done,
            pid: None,
            output_name: output_name.map(str::to_string),
            last_loss: None,
            last_step: None,
            final_loss: None,
        };
        let marked = td.path().join("20261030-000000-000000001");
        std::fs::create_dir_all(&marked).unwrap();
        super::RecipeMarker {
            name: "registry_recipe".into(),
            args: serde_json::json!({}),
            source_args: None,
            resolved_handles: Default::default(),
            launcher: None,
        }
        .write_to(&marked)
        .unwrap();
        let planned = td.path().join("20261030-000000-000000002");
        std::fs::create_dir_all(&planned).unwrap();
        crate::framework::PlanGraph {
            name: "registry://plan@prod".into(),
            nodes: vec![],
            edges: vec![],
            condition_gates: vec![],
        }
        .write_to(&planned)
        .unwrap();
        let got = [
            job_recipe(&summary("20261030-000000-000000001", None)),
            job_recipe(&summary("20261030-000000-000000002", None)),
            job_recipe(&summary("20261030-000000-000000003", Some("legacy-out"))),
            job_recipe(&summary("20261030-000000-000000004", None)),
        ];
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        assert_eq!(
            got,
            [
                Some("registry_recipe".to_string()),
                Some("registry://plan@prod".to_string()),
                Some("legacy-out".to_string()),
                None,
            ]
        );
    }
}

#[cfg(test)]
mod empty_log_hint_tests {
    use super::empty_log_hint;

    /// A job with only stage events printed an empty log; the hint must point
    /// at the command that shows them.
    #[test]
    fn a_stage_event_only_log_points_at_dag() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var_os("LAMU_TRAIN_JOBS_DIR");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path()) };
        let id = "20261020-000000-000000010";
        let dir = td.path().join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let empty = empty_log_hint(id, false).unwrap();
        std::fs::write(
            dir.join("status.jsonl"),
            "{\"kind\":\"stage_begin\",\"node_idx\":0,\"stage_name\":\"s\",\"input_hash\":\"x\"}\n",
        )
        .unwrap();
        let events = empty_log_hint(id, false).unwrap();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        assert!(empty.contains("no log entries"), "{empty}");
        assert!(
            events.contains("1 stage event") && events.contains("blut dag"),
            "{events}"
        );
    }
}
