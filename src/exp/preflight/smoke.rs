// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Step 2: the smoke run, and scoring it.

use super::*;

// ── step 2: the smoke run ───────────────────────────────────────────

/// Ends a run once its model node has reported `steps` training steps.
pub(super) struct StopAfter {
    steps: u64,
    node_idx: u32,
    seen: AtomicU64,
    pub(super) fired: AtomicBool,
}

impl StopAfter {
    pub(super) fn new(steps: u64, node_idx: u32) -> Self {
        Self {
            steps,
            node_idx,
            seen: AtomicU64::new(0),
            fired: AtomicBool::new(false),
        }
    }
}

impl ControlPolicy for StopAfter {
    fn on_step(&self, metrics: &StepMetrics) -> Control {
        if metrics.node_idx != self.node_idx {
            return Control::Continue;
        }
        let seen = self.seen.fetch_add(1, Ordering::SeqCst) + 1;
        let step = metrics
            .update
            .get("step")
            .and_then(Value::as_u64)
            .unwrap_or(seen);
        if step >= self.steps {
            self.fired.store(true, Ordering::SeqCst);
            Control::KillBranch
        } else {
            Control::Continue
        }
    }
}

/// How one launch ended.
enum Launched {
    /// It ran, well or not, as job `job_id`.
    Ran {
        job_id: String,
        result: anyhow::Result<()>,
    },
    /// The host had no room within the wait.
    Busy(String),
}

/// The smoke run's running time: `--run-secs`, else `[preflight] run_secs`,
/// within 10 to 600 s, split 3:1 between training and scoring.
pub(super) fn run_secs(req: &PreflightRequest, spec: &ExperimentSpec) -> (u64, u64) {
    let secs = u64::from(
        req.run_secs
            .unwrap_or(spec.preflight.run_secs)
            .clamp(RUN_SECS_RANGE.0, RUN_SECS_RANGE.1),
    );
    let train = secs * 3 / 4;
    (train, secs - train)
}

/// Step 2. Training with the `smoke` arguments, then scoring 64 items.
pub(super) async fn smoke_run(
    reg: &Catalog,
    ctx: &ArmContext,
    subject: &Subject,
    script: &Script,
    req: &PreflightRequest,
    wait: GpuWait,
    report: &mut Report,
) -> Smoke {
    let mut smoke = Smoke::default();
    let (train_secs, eval_secs) = run_secs(req, &ctx.spec);
    let deadline = match wait {
        GpuWait::Secs(secs) => Some(Instant::now() + Duration::from_secs(secs)),
        _ => None,
    };
    let Some(tenant) = crate::tenant::Tenant::parse(&ctx.tenant) else {
        report.error(
            "tenant",
            format!("tenant `{}` is not valid", ctx.tenant),
            None,
        );
        return smoke;
    };

    // Training.
    let mut node = script.node.clone();
    for (name, value) in &script.decl.smoke {
        node.args.insert(name.clone(), value.clone());
    }
    node.smoke = Some(SmokeSpec::new(train_secs as u32));
    let mut arm = subject.resolved.clone();
    arm.args = serde_json::to_value(&node).unwrap_or(Value::Null);
    let mut tspec = trial_spec(ctx, subject, &arm);
    tspec.timeout_secs = Some(train_secs);
    let inputs = TrainInputs::new();
    let model_idx = match super::trial::build_train_plan_with(reg, &tspec, &inputs) {
        Ok(built) => built.model_node,
        Err(e) => {
            report.error(
                "plan.compile",
                format!("the smoke run does not compile: {e:#}"),
                None,
            );
            return smoke;
        }
    };
    let stop = script.decl.smoke.is_empty().then(|| {
        Arc::new(StopAfter::new(
            u64::from(ctx.spec.preflight.smoke_steps.max(1)),
            model_idx,
        ))
    });
    let started = Instant::now();
    let train = launch_waiting(
        reg,
        ctx,
        &tspec.recipe,
        || super::trial::build_train_plan_with(reg, &tspec, &inputs).map(|built| built.plan),
        &tenant,
        stop.clone().map(|s| s as Arc<dyn ControlPolicy>),
        deadline,
    )
    .await;
    let (train_job, train_result) = match train {
        Launched::Busy(why) => {
            smoke.skipped = Some(busy_reason(&ctx.spec.name, subject.arm(), &why));
            return smoke;
        }
        Launched::Ran { job_id, result } => (job_id, result),
    };
    let train_dir = job_dir(&train_job);
    smoke.job_ids.push(train_job);
    let progress = super::diagnose::progress(&train_dir, model_idx);
    smoke.measured = super::diagnose::measured(&train_dir, model_idx)
        .or_else(|| Some(Measured::new(started.elapsed().as_millis() as u64)));
    let stopped = stop
        .as_ref()
        .is_some_and(|s| s.fired.load(Ordering::SeqCst));
    let trained = match &train_result {
        _ if stopped => {
            report.unchecked.push(NOT_SAVED.to_string());
            report.note(
                "smoke.stopped",
                format!(
                    "training was stopped after {} steps: the arm has no `smoke` arguments, so \
                     the real ones ran. Add `smoke = {{ steps = 50 }}` to check saving and \
                     scoring too",
                    ctx.spec.preflight.smoke_steps
                ),
            );
            false
        }
        Ok(()) => true,
        Err(e) if timed_out(e) => {
            report.unchecked.push(NOT_SAVED.to_string());
            report.note(
                "smoke.cap",
                format!(
                    "training reached the cap of {train_secs} s before it saved. Give the \
                     script a steps argument in `smoke`, stop early when BLUT_SMOKE is set, or \
                     pass --run-secs"
                ),
            );
            false
        }
        Err(e) if format!("{e:#}").contains("did not write output") => {
            report.error(
                "run.no_output",
                format!(
                    "the program exited 0 and wrote no model: {}",
                    last_line(&format!("{e:#}"))
                ),
                Some(
                    "write the model into the folder `--out` names ($BLUT_OUT_DIR), or declare \
                     where it saves with `saves = \"<path>\"`"
                        .to_string(),
                ),
            );
            false
        }
        Err(e) => {
            report.error(
                "run.failed",
                format!("the smoke run failed: {}", last_line(&format!("{e:#}"))),
                Some("fix the script, then check again".to_string()),
            );
            report
                .findings
                .extend(super::diagnose::findings(&train_dir));
            false
        }
    };
    opens_checks(&train_dir, model_idx, &script.node, ctx, report);
    needs_and_estimate(
        &mut smoke,
        &script.target,
        &script.decl,
        &script.node,
        progress,
        report,
    );

    // Scoring.
    if trained {
        match &subject.pins {
            None => report
                .unchecked
                .push("scoring: a suite given by `name` or `recipe` has no short form".to_string()),
            Some(pins) => {
                score_smoke(
                    reg, ctx, subject, pins, &train_dir, model_idx, eval_secs, &tenant, deadline,
                    &mut smoke, report,
                )
                .await;
            }
        }
    }

    // Keep the logs, drop the stage directories.
    for job in &smoke.job_ids {
        let dir = job_dir(job);
        smoke.gpu_ms += super::budget::gpu_ms_of_job(&dir).unwrap_or(0);
        remove_tree(&dir.join("stages"));
    }
    smoke
}

/// The scoring job of the smoke run: 64 items of the model it trained.
#[allow(clippy::too_many_arguments)]
async fn score_smoke(
    reg: &Catalog,
    ctx: &ArmContext,
    subject: &Subject,
    pins: &SuitePins,
    train_dir: &Path,
    model_idx: u32,
    eval_secs: u64,
    tenant: &crate::tenant::Tenant,
    deadline: Option<Instant>,
    smoke: &mut Smoke,
    report: &mut Report,
) {
    let location = stage_dir(train_dir, model_idx)
        .map(|dir| dir.join("out"))
        .unwrap_or_default();
    let model = EvalSubject::new("the smoke run's model", "", location.display().to_string());
    let limits = SmokeSpec::new(eval_secs as u32).with_max_items(Some(SMOKE_ITEMS));
    let eval_plan = || -> anyhow::Result<CompiledPlan> {
        let mut plan =
            super::trial::build_eval_plan(reg, &ctx.spec, Some(pins), &model, Some(&limits))?;
        for node in &mut plan.nodes {
            node.timeout = Some(StageTimeout {
                soft: None,
                hard: Some(Duration::from_secs(eval_secs)),
            });
        }
        Ok(plan)
    };
    if let Err(e) = eval_plan() {
        report.error(
            "score.plan",
            format!("the model cannot be scored: {e:#}"),
            None,
        );
        return;
    }
    let (job_id, result) =
        match launch_waiting(reg, ctx, NODE_RECIPE, eval_plan, tenant, None, deadline).await {
            Launched::Busy(why) => {
                smoke.skipped = Some(busy_reason(&ctx.spec.name, subject.arm(), &why));
                return;
            }
            Launched::Ran { job_id, result } => (job_id, result),
        };
    let eval_dir = job_dir(&job_id);
    smoke.job_ids.push(job_id);
    match result {
        Ok(()) => items_checks(&eval_dir, &ctx.spec, report),
        Err(e) if timed_out(&e) => {
            report.unchecked.push(NOT_SCORED.to_string());
            report.note(
                "smoke.score_cap",
                format!(
                    "scoring reached the cap of {eval_secs} s. Let score() stop early when \
                     BLUT_SMOKE is set, or pass --run-secs"
                ),
            );
        }
        Err(e) => {
            report.error(
                "score.failed",
                format!(
                    "scoring the smoke run's model failed: {}",
                    last_line(&format!("{e:#}"))
                ),
                Some("fix the loader or score(), then check again".to_string()),
            );
            report.findings.extend(super::diagnose::findings(&eval_dir));
        }
    }
}

/// The directory of job `id`.
fn job_dir(id: &str) -> PathBuf {
    crate::paths::jobs_dir()
        .map(|jobs| jobs.join(id))
        .unwrap_or_default()
}

/// The reason of a skipped preflight.
fn busy_reason(exp: &str, arm: &str, why: &str) -> String {
    format!(
        "gpu_busy: {why}. The trial's driver runs it before the first trial; or check again \
         later: blut exp arm check {exp} {arm}"
    )
}

/// Launch the plan `plan` makes, asking again every 2 s while the host has
/// no room, until `deadline` (`None`: wait in the queue as long as it takes).
async fn launch_waiting(
    reg: &Catalog,
    ctx: &ArmContext,
    name: &str,
    plan: impl Fn() -> anyhow::Result<CompiledPlan>,
    tenant: &crate::tenant::Tenant,
    control: Option<Arc<dyn ControlPolicy>>,
    deadline: Option<Instant>,
) -> Launched {
    loop {
        let job_id = crate::jobs::new_job_id();
        let flags = LaunchFlags {
            wait: Some(if deadline.is_some() { "0" } else { "unlimited" }.to_string()),
            sched: Box::new(SchedLaunchFlags {
                priority: ctx.spec.priority,
                project: ctx.spec.project.clone(),
                ..SchedLaunchFlags::default()
            }),
            ..LaunchFlags::default()
        };
        let launch = LaunchOptions::from_flags(&flags).map(|launch| {
            let mut launch = launch.with_preset_job_id(&job_id);
            if let Some(class) = ctx.spec.class {
                launch = launch.with_class(class);
            }
            if let Some(control) = &control {
                launch = launch.with_control(control.clone());
            }
            launch
        });
        let (launch, plan) = match (launch, plan()) {
            (Ok(launch), Ok(plan)) => (launch, plan),
            (Err(e), _) | (_, Err(e)) => {
                return Launched::Ran {
                    job_id,
                    result: Err(e),
                };
            }
        };
        match launch_preflight_plan(reg, name, plan, tenant.clone(), launch).await {
            Ok(job_id) => {
                return Launched::Ran {
                    job_id,
                    result: Ok(()),
                };
            }
            Err(PreflightLaunchError::Busy { why }) => {
                remove_tree(&job_dir(&job_id));
                match deadline {
                    Some(deadline) if Instant::now() + BUSY_RETRY >= deadline => {
                        return Launched::Busy(why);
                    }
                    _ => tokio::time::sleep(BUSY_RETRY).await,
                }
            }
            Err(PreflightLaunchError::Failed(e)) => {
                return Launched::Ran {
                    job_id,
                    result: Err(e),
                };
            }
        }
    }
}

/// Whether `err` is a hard stage timeout.
fn timed_out(err: &anyhow::Error) -> bool {
    use crate::framework::error::{PlanError, StageError};
    err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<StageError>(),
            Some(StageError::Timeout { .. })
        ) || matches!(
            cause.downcast_ref::<PlanError>(),
            Some(PlanError::StageFailed {
                source: StageError::Timeout { .. },
                ..
            })
        )
    }) || format!("{err:#}").contains("stage timed out after")
}

/// The stage directory of node `idx` of the job at `job_dir`, a finished one
/// before an unfinished one.
pub(super) fn stage_dir(job_dir: &Path, idx: u32) -> Option<PathBuf> {
    let done = format!("{idx}-");
    let open = format!(".tmp-{idx}-");
    let mut found: Vec<PathBuf> = std::fs::read_dir(job_dir.join("stages"))
        .ok()?
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with(&done) || name.starts_with(&open)
        })
        .map(|e| e.path())
        .collect();
    found.sort_by_key(|p| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'))
    });
    found.into_iter().next()
}

/// Remove `dir` and everything in it; snapshot copies are read-only.
fn remove_tree(dir: &Path) {
    if std::fs::symlink_metadata(dir).is_err() {
        return;
    }
    make_writable(dir);
    if let Err(e) = std::fs::remove_dir_all(dir) {
        tracing::warn!("preflight: remove {}: {e}", dir.display());
    }
}

fn make_writable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let Ok(meta) = std::fs::symlink_metadata(path) else {
            return;
        };
        if meta.file_type().is_symlink() {
            return;
        }
        let mut perms = meta.permissions();
        perms.set_mode(perms.mode() | 0o700);
        let _ = std::fs::set_permissions(path, perms);
        if meta.is_dir()
            && let Ok(entries) = std::fs::read_dir(path)
        {
            for entry in entries.flatten() {
                make_writable(&entry.path());
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}
