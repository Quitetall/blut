// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Checks an arm before its first trial: static checks, then a short run that
//! goes through the normal queue. It never records a score. Written by package
//! SA-preflight (docs/EXPERIMENTS.md §9 "SA-preflight").
//!
//! 1. **Checks.** Seconds, on the CPU, and no user code runs: the files parse
//!    (read from the arm's copy, never the live tree), the loader, the scorer
//!    and the `__main__` guards exist, the program has a place to write, its
//!    data is there and declared, every project module resolves to the copy,
//!    the suite is the champion's and the champion can be loaded, the disk has
//!    room and the seeds are not copies of one run. Every stage of the train
//!    plan has its `preflight` hook called, recipes included.
//! 2. **The smoke run.** Script targets only, and only when step 1 found no
//!    error: the trial's own two jobs in small, built by `exp::trial`, each an
//!    ordinary launch through `launch_preflight_plan` with a hard timeout.
//!    Reaching the cap is never a failure: the outcome is `Partial` and says
//!    what was not reached.
//!
//! Scores are read only to check that the target metric is present and
//! finite and that the ids are unique. Their values are never printed, stored
//! or returned.
//!
//! With `PreflightRequest::frozen` set (the trial driver) the submitted arm and
//! suite pins are checked and nothing is read from the project's files: a
//! file edited while the trial waited must neither be checked in place of the
//! submitted one nor refuse it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow};
use blut_types::cookbook::{NODE_RECIPE, NodeArgs, NodeDecl, SmokeSpec};
use blut_types::experiment::{
    ApprovalRule, CHAMPION_ALIAS, ChampionPins, EvalSubject, ExpRecord, ExperimentDeclared,
    ExperimentSpec, Finding, FindingLevel, Measured, MetricRole, PreflightOutcome, PreflightRecord,
    PreflightRecorded, ResolvedArm, ResolvedTarget, SeedSpec, SuitePins, TrainEstimate,
    TrialMarker, TrialPurpose, TrialRole, TrialSpec,
};
use serde_json::{Map, Value};

use super::arms::{self, ArmContext, ResolveOptions};
use super::champion::Sources;
use super::diagnose::Progress;
use super::ledger::ExpLedgerRead;
use super::spec::{self, SpecSearch};
use super::trial::TrainInputs;
use crate::cli::launch_options::{LaunchFlags, LaunchOptions, SchedLaunchFlags};
use crate::cli::{PreflightLaunchError, launch_preflight_plan};
use crate::framework::Registry;
use crate::framework::control::{Control, ControlPolicy, StepMetrics};
use crate::framework::plan::CompiledPlan;
use crate::framework::retry::StageTimeout;
use crate::snapshot::script::ScriptFacts;

/// The fewest and most seconds a smoke run may take.
const RUN_SECS_RANGE: (u32, u32) = (10, 600);
/// Items the smoke run scores.
const SMOKE_ITEMS: u32 = 64;
/// How often a busy host is asked again.
const BUSY_RETRY: Duration = Duration::from_secs(2);
/// Below this much free space where jobs write, a run is refused.
const MIN_FREE_GIB: f64 = 1.0;
/// A filled GPU memory need is the peak times this, rounded up to
/// [`VRAM_STEP_MIB`].
const VRAM_HEADROOM: f64 = 1.15;
const VRAM_STEP_MIB: u64 = 256;
/// How long the module check may run.
const MODULE_CHECK_TIMEOUT: Duration = Duration::from_secs(30);
/// What step 2 did not reach when training stopped before it saved.
const NOT_SAVED: &str = "saving, loading and scoring";
/// What step 2 did not reach when scoring was stopped.
const NOT_SCORED: &str = "the rest of scoring";

/// Lists, in the run's interpreter, where each top-level module of the
/// copy's import folders (and of the live project's, when given) resolves,
/// with the copy's folders first on the path, as in the run. Standard library
/// only (Python 3.10+). It imports nothing of the project: `find_spec` of a
/// top-level name only searches.
const MODULE_CHECK: &str = r#"
import importlib.util, json, os, sys
copy, roots, live = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
sys.path[:0] = [os.path.join(copy, r) for r in roots]
names = set()
for base in [copy] + ([live] if live else []):
    for r in roots:
        d = os.path.join(base, r)
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        for e in entries:
            p = os.path.join(d, e)
            if e.endswith(".py") and os.path.isfile(p):
                names.add(e[:-3])
            elif os.path.isfile(os.path.join(p, "__init__.py")):
                names.add(e)
out = {}
for n in sorted(names):
    if not n.isidentifier() or n in sys.builtin_module_names or n in sys.stdlib_module_names:
        continue
    try:
        s = importlib.util.find_spec(n)
    except Exception:
        continue
    if s is None:
        continue
    if s.origin and s.has_location:
        out[n] = [os.path.realpath(s.origin)]
    else:
        out[n] = [os.path.realpath(p) for p in (s.submodule_search_locations or [])]
print(json.dumps(out))
"#;

/// How long the smoke run waits for a GPU.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms, EX-driver
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuWait {
    /// So many seconds, then the preflight is skipped.
    Secs(u64),
    /// Until there is one.
    Unlimited,
    /// Not at all: the checks run and the smoke run does not.
    NoGpu,
}

/// An arm as it was submitted. With it, nothing is read from the project: the
/// files there may hold the next idea.
#[allow(dead_code)] // read by EX-driver
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FrozenArm {
    /// The arm.
    pub(crate) resolved: ResolvedArm,
    /// The suite its trials are scored with.
    pub(crate) suite_pins: Option<SuitePins>,
}

/// How to run a preflight.
#[allow(dead_code)] // read by EX-arms, EX-driver
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreflightRequest {
    /// How long to wait for a GPU.
    pub(crate) wait: GpuWait,
    /// Run it although a pass is on record.
    pub(crate) force: bool,
    /// Running time of the smoke run, instead of the experiment's.
    pub(crate) run_secs: Option<u32>,
    /// The submitted arm, instead of the files on disk.
    pub(crate) frozen: Option<FrozenArm>,
}

/// Check `arm` of `exp` and record what was found.
///
/// The newest record of the same config, suite and host is returned again
/// when it passed, fully or in part, unless `req.force` is set: every seed
/// runs the same code, so one record stands for all of them. An arm that
/// does not resolve gives a failed record that is not written, since it has
/// no config to be filed under.
#[allow(dead_code)] // read by EX-arms, EX-driver, EX-submit
pub(crate) async fn run(
    reg: &Registry,
    exp: &str,
    arm: &str,
    req: PreflightRequest,
) -> anyhow::Result<PreflightRecord> {
    let sources = Sources::from_env()?;
    let read = sources.ledger().read()?;
    let tenant = super::champion::find(&read, None, exp)
        .map(|declared| declared.tenant.clone())
        .unwrap_or_else(|_| spec::tenant_key(""));
    let ctx = ArmContext::load(sources, exp, &tenant, &SpecSearch::from_env(None)?)?;
    run_in(reg, &ctx, arm, &req).await
}

/// [`run`] against a loaded experiment.
async fn run_in(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &str,
    req: &PreflightRequest,
) -> anyhow::Result<PreflightRecord> {
    let exp = ctx.spec.name.as_str();
    let host = crate::host_identity::hostname();
    let subject = match Subject::of(reg, ctx, arm, req) {
        Ok(subject) => subject,
        Err(findings) => {
            let mut report = Report {
                findings,
                ..Report::default()
            };
            report.again(exp, arm);
            return Ok(
                PreflightRecord::new(arm, "", "", host, PreflightOutcome::Failed)
                    .with_findings(report.findings),
            );
        }
    };
    if !req.force
        && let Some(found) = latest(
            &ctx.read,
            exp,
            &subject.resolved.fingerprint,
            &subject.suite_hash,
            &host,
        )
        && reusable(&found.outcome)
    {
        return Ok(found.clone());
    }

    let mut report = Report::default();
    let script = check(reg, ctx, &subject, &mut report).await;
    let mut smoke = Smoke::default();
    if !report.has_error() {
        match &script {
            None => report
                .unchecked
                .push("a smoke run: a recipe arm has none".to_string()),
            Some(script) => {
                let approval_first =
                    subject.frozen.is_none() && ctx.spec.approval == ApprovalRule::EachLaunch;
                match req.wait {
                    GpuWait::NoGpu => report.unchecked.push(format!(
                        "training, {NOT_SAVED} (--no-gpu: there was no smoke run)"
                    )),
                    _ if approval_first => report.unchecked.push(format!(
                        "training, {NOT_SAVED} (each launch is approved first, so the trial's \
                         driver runs the smoke run after the approval)"
                    )),
                    wait => {
                        smoke = smoke_run(reg, ctx, &subject, script, req, wait, &mut report).await;
                    }
                }
            }
        }
    }

    let outcome = match &smoke.skipped {
        Some(reason) => PreflightOutcome::Skipped {
            reason: reason.clone(),
        },
        None if report.has_error() => PreflightOutcome::Failed,
        None if !report.unchecked.is_empty() => PreflightOutcome::Partial {
            unchecked: report.unchecked.clone(),
        },
        None => PreflightOutcome::Passed,
    };
    if matches!(outcome, PreflightOutcome::Failed) {
        report.again(exp, arm);
    }
    let record = PreflightRecord::new(
        arm,
        &subject.resolved.fingerprint,
        &subject.suite_hash,
        host,
        outcome,
    )
    .with_findings(report.findings)
    .with_measured(smoke.measured)
    .with_estimate(smoke.estimate)
    .with_vram_mib_filled(smoke.vram_mib_filled)
    .with_job_ids(smoke.job_ids)
    .with_gpu_ms(smoke.gpu_ms);
    let line = PreflightRecorded::new(
        &ctx.tenant,
        exp,
        super::champion::now_unix(),
        super::actor::acting_user(),
        record.clone(),
    );
    ctx.sources
        .ledger()
        .append(&ExpRecord::from(line))
        .with_context(|| format!("record the preflight of arm `{arm}`"))?;
    Ok(record)
}

/// Whether a record on file is used again instead of a new preflight. A
/// skipped one never is, and neither is a failed one: what failed (missing
/// data, a full disk) may be fixed without a new config.
fn reusable(outcome: &PreflightOutcome) -> bool {
    matches!(
        outcome,
        PreflightOutcome::Passed | PreflightOutcome::Partial { .. }
    )
}

/// The newest preflight on record for a config, a suite and a host.
#[allow(dead_code)] // read by EX-driver, EX-submit
pub(crate) fn latest<'a>(
    read: &'a ExpLedgerRead,
    exp: &str,
    fingerprint: &str,
    suite_hash: &str,
    host: &str,
) -> Option<&'a PreflightRecord> {
    read.records.iter().rev().find_map(|record| match record {
        ExpRecord::PreflightRecorded(found)
            if found.experiment == exp
                && found.record.config_fingerprint == fingerprint
                && found.record.suite_hash == suite_hash
                && found.record.host == host =>
        {
            Some(&found.record)
        }
        _ => None,
    })
}

// ── what is checked ─────────────────────────────────────────────────

/// The arm and the suite a preflight checks.
struct Subject {
    resolved: ResolvedArm,
    /// How many seeds its trials would use.
    seeds: usize,
    pins: Option<SuitePins>,
    suite_hash: String,
    /// Set for the driver's preflight of a submitted arm.
    frozen: Option<FrozenArm>,
}

impl Subject {
    /// The submitted arm, else arm `arm` as its file says now, resolved with
    /// snapshots. The suite is the submitted one, else the declared one.
    fn of(
        reg: &Registry,
        ctx: &ArmContext,
        arm: &str,
        req: &PreflightRequest,
    ) -> Result<Self, Vec<Finding>> {
        let declared = declared(ctx);
        let policy = &ctx.spec.seeds;
        let default_seeds = policy
            .per_arm
            .map_or(policy.list.len(), |n| n as usize)
            .max(1);
        if let Some(frozen) = &req.frozen {
            let suite_hash = match &frozen.suite_pins {
                Some(pins) => pins_hash(pins),
                None => declared.map(|d| d.suite_hash.clone()).unwrap_or_default(),
            };
            return Ok(Self {
                resolved: frozen.resolved.clone(),
                seeds: default_seeds,
                pins: frozen.suite_pins.clone(),
                suite_hash,
                frozen: Some(frozen.clone()),
            });
        }
        let (spec_arm, resolved) = arms::resolve_named(reg, ctx, arm, &ResolveOptions::new())
            .map_err(|errors| {
                errors
                    .errors
                    .into_iter()
                    .map(|e| {
                        finding(
                            "arm.resolve",
                            FindingLevel::Error,
                            e,
                            Some(format!(
                                "fix the file of arm `{arm}` in {}",
                                ctx.dir.display()
                            )),
                        )
                    })
                    .collect::<Vec<_>>()
            })?;
        let seeds = match &spec_arm.seeds {
            Some(SeedSpec::Count(n)) => *n as usize,
            Some(SeedSpec::List(list)) => list.len(),
            _ => default_seeds,
        };
        let pins = declared.and_then(|d| d.suite_pins.clone());
        let suite_hash = match (&pins, declared) {
            (Some(pins), _) => pins_hash(pins),
            (None, Some(d)) => d.suite_hash.clone(),
            (None, None) => String::new(),
        };
        Ok(Self {
            resolved,
            seeds,
            pins,
            suite_hash,
            frozen: None,
        })
    }

    fn arm(&self) -> &str {
        &self.resolved.arm
    }

    /// The arm's own target when it is a script.
    fn script_target(&self) -> Option<&ResolvedTarget> {
        self.resolved
            .target
            .as_ref()
            .filter(|target| target.recipe == NODE_RECIPE)
    }
}

/// The hash of a `score` suite's pins: [`spec::suite_hash`] covers exactly
/// them.
fn pins_hash(pins: &SuitePins) -> String {
    super::ids::suite_hash(&serde_json::to_value(pins).unwrap_or(Value::Null))
}

/// The newest declaration of the experiment.
fn declared(ctx: &ArmContext) -> Option<&ExperimentDeclared> {
    ctx.read
        .records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ExperimentDeclared(d)
                if d.experiment == ctx.spec.name && spec::tenant_key(&d.tenant) == ctx.tenant =>
            {
                Some(d)
            }
            _ => None,
        })
}

/// What step 2 needs of a script arm that step 1 found.
struct Script {
    node: NodeArgs,
    decl: NodeDecl,
    target: ResolvedTarget,
}

/// What was found, and what was not reached.
#[derive(Default)]
struct Report {
    findings: Vec<Finding>,
    unchecked: Vec<String>,
}

impl Report {
    fn add(
        &mut self,
        code: &str,
        level: FindingLevel,
        title: impl Into<String>,
        fix: Option<String>,
    ) {
        self.findings.push(finding(code, level, title, fix));
    }

    fn error(&mut self, code: &str, title: impl Into<String>, fix: Option<String>) {
        self.add(code, FindingLevel::Error, title, fix);
    }

    fn warn(&mut self, code: &str, title: impl Into<String>, fix: Option<String>) {
        self.add(code, FindingLevel::Warn, title, fix);
    }

    fn note(&mut self, code: &str, title: impl Into<String>) {
        self.add(code, FindingLevel::Note, title, None);
    }

    fn has_error(&self) -> bool {
        self.findings.iter().any(|f| f.level == FindingLevel::Error)
    }

    /// End a failed report with the command that checks again.
    fn again(&mut self, exp: &str, arm: &str) {
        self.note(
            "preflight.again",
            format!("then: blut exp arm check {exp} {arm}"),
        );
    }
}

fn finding(
    code: &str,
    level: FindingLevel,
    title: impl Into<String>,
    fix: Option<String>,
) -> Finding {
    Finding::new(code, level, title).with_fix(fix)
}

/// Step 1. Returns the script for step 2, `None` for a recipe arm.
async fn check(
    reg: &Registry,
    ctx: &ArmContext,
    subject: &Subject,
    report: &mut Report,
) -> Option<Script> {
    stage_hooks(reg, ctx, subject, report).await;
    let target = subject.script_target()?.clone();
    let node: NodeArgs = match serde_json::from_value(subject.resolved.args.clone()) {
        Ok(node) => node,
        Err(e) => {
            report.error(
                "arm.args",
                format!("the arm's node arguments do not read back: {e}"),
                None,
            );
            return None;
        }
    };
    let decl = target.decl.clone().unwrap_or_default();
    script_checks(ctx, subject, &target, &node, &decl, report).await;
    suite_checks(ctx, subject, &target, report);
    Some(Script { node, decl, target })
}

/// Call each stage's own `preflight` hook on the train plan. It starts no
/// process.
async fn stage_hooks(reg: &Registry, ctx: &ArmContext, subject: &Subject, report: &mut Report) {
    let tspec = trial_spec(ctx, subject, &subject.resolved);
    let plan = match super::trial::build_train_plan_with(reg, &tspec, &TrainInputs::new()) {
        Ok(built) => built.plan,
        Err(e) => {
            report.error(
                "plan.compile",
                format!(
                    "the train plan of arm `{}` does not compile: {e:#}",
                    subject.arm()
                ),
                None,
            );
            return;
        }
    };
    for node in &plan.nodes {
        if let Err(e) = node.stage.preflight_erased(&node.args).await {
            report.error(
                "stage.preflight",
                format!("stage `{}` refuses its arguments: {e}", node.stage.name()),
                None,
            );
        }
    }
}

/// The trial spec of a preflight: the first seed, as its first trial would
/// have, with the arm's config fingerprint.
fn trial_spec(ctx: &ArmContext, subject: &Subject, arm: &ResolvedArm) -> TrialSpec {
    let seed = ctx.spec.seeds.list.first().copied().unwrap_or(0);
    let marker = TrialMarker::new(
        &ctx.spec.name,
        &ctx.tenant,
        subject.arm(),
        seed,
        0,
        TrialRole::Train,
        TrialPurpose::Challenger,
    )
    .with_config_fingerprint(subject.resolved.fingerprint.clone());
    super::trial::trial_spec(&ctx.spec, arm, &marker, subject.pins.clone())
}

/// A copy of a code snapshot in a temporary folder.
fn copy_of(id: &str) -> anyhow::Result<(tempfile::TempDir, PathBuf)> {
    let dir = tempfile::tempdir().context("create a folder for the copy")?;
    let tree = dir.path().join("copy");
    crate::snapshot::code::materialize(id, &tree)?;
    let tree = tree.canonicalize().unwrap_or(tree);
    Ok((dir, tree))
}

/// `file.py:function` as its two parts.
fn split_ref(text: &str) -> Option<(&str, &str)> {
    text.rsplit_once(':')
        .filter(|(file, func)| file.ends_with(".py") && !func.is_empty())
}

/// The checks of a script arm's own files, in its copy.
async fn script_checks(
    ctx: &ArmContext,
    subject: &Subject,
    target: &ResolvedTarget,
    node: &NodeArgs,
    decl: &NodeDecl,
    report: &mut Report,
) {
    let frozen = subject.frozen.is_some();
    let root = spec::project_root(&ctx.spec, &ctx.dir).ok();

    // Where it writes.
    let writes = decl.run.iter().any(|word| word.contains("{out"))
        || decl.outputs.values().any(|out| out.from.is_some());
    if !writes && decl.call.is_none() {
        report.error(
            "script.no_output",
            "the program has no place to write that BLUT collects",
            Some(
                "add \"--out\", \"{out}\" to `run`, or say where it saves the model with \
                 `saves = \"<path>\"`"
                    .to_string(),
            ),
        );
    }

    // The data.
    if let Some(root) = &root {
        for pin in &node.data {
            if let Err(e) = crate::snapshot::data::locate(root, pin) {
                report.error(
                    "data.missing",
                    format!("data `{}` is not there as it was pinned: {e:#}", pin.path),
                    Some("put the file back, or make a new arm with the new data".to_string()),
                );
            }
        }
    }

    // Room to write.
    if let Ok(jobs) = crate::paths::jobs_dir()
        && let crate::broker::rules::Reading::Value(gib) =
            crate::broker::probe::disk_free_gib(nearest_existing(&jobs))
        && gib < MIN_FREE_GIB
    {
        report.error(
            "disk.full",
            format!(
                "{} has {gib:.2} GiB free, less than the {MIN_FREE_GIB} GiB a run needs",
                jobs.display()
            ),
            Some("free some space there, or set LAMU_TRAIN_JOBS_DIR to a larger disk".to_string()),
        );
    }

    // Seeds.
    if subject.seeds > 1 && !target.uses_seed {
        report.error(
            "seed.unused",
            format!(
                "{} seeds of a script that does not use its seed would be copies of one run",
                subject.seeds
            ),
            Some(
                "add a `--seed` argument and pass it to the random generators, or give the arm \
                 one seed (--seeds 1)"
                    .to_string(),
            ),
        );
    }

    // The interpreter and the copy.
    let Some(env) = &node.env else {
        report.note(
            "script.no_env",
            "not a Python environment: the files were not read",
        );
        return;
    };
    let python = match crate::snapshot::env::interpreter(env) {
        Ok(python) => python,
        Err(e) => {
            report.error("env.missing", format!("{e:#}"), None);
            return;
        }
    };
    let (_keep, copy) = match copy_of(&node.code) {
        Ok(copy) => copy,
        Err(e) => {
            report.error(
                "code.missing",
                format!("the arm's code snapshot cannot be read: {e:#}"),
                Some(format!(
                    "make the arm again: blut exp arm new {} {} --script FILE",
                    ctx.spec.name,
                    subject.arm()
                )),
            );
            return;
        }
    };

    // The program's file, its guard and its loader, from the copy.
    let file = arms::script_file(decl).filter(|f| f.ends_with(".py"));
    let mut facts: BTreeMap<String, ScriptFacts> = BTreeMap::new();
    if let Some(file) = &file
        && let Some(found) = read_facts(&python, &copy, file, &mut facts, report)
        && !decl.run.is_empty()
        && !found.main_guard
    {
        report.error(
            "script.main_guard",
            format!(
                "{file} has no `if __name__ == \"__main__\":` guard; scoring imports the file \
                 and would train again"
            ),
            Some(guard_fix(file)),
        );
    }
    match target.loader.as_deref() {
        Some(loader) => {
            if let Some((loader_file, func)) = split_ref(loader)
                && let Some(found) = read_facts(&python, &copy, loader_file, &mut facts, report)
                && !found.functions.iter().any(|f| f == func)
            {
                report.error(
                    "script.no_loader",
                    format!("{loader_file} has no function `{func}`, the loader {loader}"),
                    Some(format!(
                        "add `def {func}(path):` to {loader_file}: it rebuilds the model from \
                         the folder the program saved"
                    )),
                );
            }
        }
        None if subject.pins.is_some() && ctx.spec.suite.loader.is_none() => report.error(
            "script.no_loader",
            "nothing loads the model this script saves, so it cannot be scored",
            Some(
                "add `def load_model(path):` to the script and `loader = \
                 \"train.py:load_model\"` to its [target] or [script]"
                    .to_string(),
            ),
        ),
        None => {}
    }

    // Paths and downloads, from the live file: its defaults name the files a
    // person has. A frozen arm reads nothing there.
    if !frozen && let (Some(root), Some(file)) = (&root, &file) {
        match crate::snapshot::script::read(&python, &root.join(file)) {
            Ok(live) => {
                path_checks(root, file, &live, node, &copy, report);
                if let Some(first) = live.fetches.first() {
                    report.warn(
                        "script.fetches",
                        format!(
                            "{file} downloads by name ({first}{}): what it fetches is not pinned",
                            if live.fetches.len() > 1 { ", …" } else { "" }
                        ),
                        Some(
                            "download it once into the project and declare it in `data`"
                                .to_string(),
                        ),
                    );
                }
            }
            Err(e) => report.warn(
                "script.live",
                format!(
                    "{file} in the project could not be read: {}",
                    last_line(&format!("{e:#}"))
                ),
                None,
            ),
        }
    }

    // The environment.
    if frozen {
        if let Ok(check) = crate::snapshot::env::verify(env)
            && !check.changed.is_empty()
        {
            report.warn(
                "env.changed",
                format!(
                    "the environment changed since the arm was submitted: {}",
                    check.changed.join(", ")
                ),
                None,
            );
        }
    } else if let (Some(root), Some(lock)) = (
        &root,
        ctx.spec.target.as_ref().and_then(|t| t.lock.as_deref()),
    ) && let Ok(snapshot) = crate::snapshot::env::probe(&python, root, &[])
        && let Ok(diffs) = crate::snapshot::env::lock_differences(&snapshot, &root.join(lock))
        && !diffs.is_empty()
    {
        report.warn(
            "env.lock",
            format!("the environment differs from {lock}: {}", diffs.join("; ")),
            Some(format!("`uv sync` makes it match {lock}")),
        );
    }

    // Project modules resolve to the copy.
    let live = if frozen { None } else { root.as_deref() };
    match module_origins(&python, &copy, &node.pythonpath, live).await {
        Ok(origins) => {
            for (module, places) in origins {
                if let Some(outside) = places.iter().find(|p| !Path::new(p).starts_with(&copy)) {
                    report.error(
                        "import.live_tree",
                        format!(
                            "module `{module}` resolves to {outside}, not to the arm's copy: the \
                             run would import files nobody hashed"
                        ),
                        Some(format!(
                            "put `{module}` into the copy (`include` in [target]), or remove the \
                             editable install that points at the project"
                        )),
                    );
                }
            }
        }
        Err(e) => report.warn(
            "import.unchecked",
            format!("could not check where project modules resolve: {e:#}"),
            None,
        ),
    }
}

/// The facts of `rel` in the copy, read once. A file that does not parse is
/// an error.
fn read_facts<'a>(
    python: &Path,
    copy: &Path,
    rel: &str,
    facts: &'a mut BTreeMap<String, ScriptFacts>,
    report: &mut Report,
) -> Option<&'a ScriptFacts> {
    if !facts.contains_key(rel) {
        match crate::snapshot::script::read(python, &copy.join(rel)) {
            Ok(found) => {
                facts.insert(rel.to_string(), found);
            }
            Err(e) => {
                report.error(
                    "script.parse",
                    format!("{rel} does not parse: {}", last_line(&format!("{e:#}"))),
                    Some(format!("fix {rel}, then check again")),
                );
                return None;
            }
        }
    }
    facts.get(rel)
}

/// The two lines a file without a `__main__` guard needs.
fn guard_fix(file: &str) -> String {
    format!(
        "put its top-level work under these two lines at the end of {file}:\n    if __name__ == \
         \"__main__\":\n        main()"
    )
}

/// `path`, else its nearest ancestor that exists.
fn nearest_existing(path: &Path) -> &Path {
    path.ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| Path::new("/"))
}

/// The last line of `text`: a traceback's message.
fn last_line(text: &str) -> &str {
    text.lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or(text)
        .trim()
}

/// Every existing path a default or a literal of `file` names must be
/// declared data or in the copy.
fn path_checks(
    root: &Path,
    file: &str,
    facts: &ScriptFacts,
    node: &NodeArgs,
    copy: &Path,
    report: &mut Report,
) {
    let script = root.join(file);
    let base = script.parent().unwrap_or(root);
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut seen = BTreeSet::new();
    for named in facts.path_args.values().chain(facts.path_literals.iter()) {
        let Ok(full) = expand(base, named).canonicalize() else {
            continue;
        };
        let shown = match full.strip_prefix(&root) {
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => full.display().to_string(),
        };
        if !seen.insert(shown.clone()) {
            continue;
        }
        let declared = node.data.iter().any(|pin| {
            let pinned = expand(&root, &pin.path);
            full.starts_with(pinned.canonicalize().unwrap_or(pinned))
        });
        let copied = full.starts_with(&root) && copy.join(&shown).exists();
        if !declared && !copied {
            report.warn(
                "data.undeclared",
                format!("{file} names {shown}, which is neither declared data nor in the copy"),
                Some(format!("data = [\"{shown}\"]")),
            );
        }
    }
}

/// `named` as a path: `~/` expanded, relative to `base`.
fn expand(base: &Path, named: &str) -> PathBuf {
    let path = match named.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(named),
    };
    if path.is_absolute() {
        path
    } else {
        base.join(path)
    }
}

/// Where each project module resolves in `python`, with the copy's import
/// folders first, as in the run.
async fn module_origins(
    python: &Path,
    copy: &Path,
    pythonpath: &[String],
    live: Option<&Path>,
) -> anyhow::Result<BTreeMap<String, Vec<String>>> {
    let roots: Vec<String> = if pythonpath.is_empty() {
        vec![".".to_string()]
    } else {
        pythonpath.to_vec()
    };
    let cwd = tempfile::tempdir().context("create an empty folder for the module check")?;
    let mut cmd = tokio::process::Command::new(python);
    cmd.arg("-I")
        .arg("-c")
        .arg(MODULE_CHECK)
        .arg(copy)
        .arg(serde_json::to_string(&roots)?)
        .arg(live.map(Path::as_os_str).unwrap_or_default())
        .env_clear()
        .current_dir(cwd.path())
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null());
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    let out = tokio::time::timeout(MODULE_CHECK_TIMEOUT, cmd.output())
        .await
        .map_err(|_| anyhow!("{} did not answer within 30 s", python.display()))??;
    if !out.status.success() {
        anyhow::bail!(
            "{} failed: {}",
            python.display(),
            last_line(&String::from_utf8_lossy(&out.stderr))
        );
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

/// The suite's own checks: its scorer and guard, the champion's suite and
/// loader.
fn suite_checks(ctx: &ArmContext, subject: &Subject, target: &ResolvedTarget, report: &mut Report) {
    let exp = &ctx.spec.name;
    if let Some(pins) = &subject.pins {
        score_file_checks(ctx, pins, target, report);
    }
    let Some(champion) = champion_pins(ctx) else {
        report.note(
            "suite.no_champion",
            "no champion yet: the suite is not compared with one",
        );
        return;
    };
    if !subject.suite_hash.is_empty() && champion.suite_hash != subject.suite_hash {
        report.error(
            "suite.changed",
            format!(
                "the suite ({}) is not the one the champion was scored with ({})",
                super::parent::short(&subject.suite_hash),
                super::parent::short(&champion.suite_hash)
            ),
            Some(format!(
                "score the champion with this suite first: blut exp champion rescore {exp}"
            )),
        );
    }
    let loader = champion
        .arm
        .as_deref()
        .and_then(|arm| arm_record(ctx, arm))
        .and_then(|resolved| resolved.target.as_ref()?.loader.clone());
    if subject.pins.is_some() && loader.is_none() && ctx.spec.suite.loader.is_none() {
        report.error(
            "champion.no_loader",
            "nothing loads the champion's model, so the suite cannot score it",
            Some(
                "set `[suite] loader = \"score.py:load_checkpoint\"`, a function that loads the \
                 champion's checkpoint"
                    .to_string(),
            ),
        );
    }
}

/// `score.py` from the suite's copy: the scorer exists and the file has a
/// guard. The suite's file list is shown.
fn score_file_checks(
    ctx: &ArmContext,
    pins: &SuitePins,
    target: &ResolvedTarget,
    report: &mut Report,
) {
    let Some(code) = &pins.code else {
        report.error(
            "suite.unfrozen",
            "the suite was frozen without its code",
            Some(format!("declare it again: blut exp init {}", ctx.spec.name)),
        );
        return;
    };
    if let Ok(files) = super::script_suite::files_of(code) {
        report.note("suite.files", format!("suite files: {}", files.join(", ")));
    }
    if let Ok(root) = spec::project_root(&ctx.spec, &ctx.dir) {
        for pin in &pins.data {
            if let Err(e) = crate::snapshot::data::locate(&root, pin) {
                report.error(
                    "data.missing",
                    format!(
                        "the suite's data `{}` is not there as it was frozen: {e:#}",
                        pin.path
                    ),
                    Some(format!(
                        "put the file back, or declare the new data with `blut exp champion \
                         rescore {}`",
                        ctx.spec.name
                    )),
                );
            }
        }
    }
    let Some((file, func)) = split_ref(&pins.entry) else {
        return;
    };
    let Some(python) = target
        .env
        .as_deref()
        .and_then(|env| crate::snapshot::env::interpreter(env).ok())
    else {
        return;
    };
    let read = copy_of(code)
        .and_then(|(_keep, copy)| crate::snapshot::script::read(&python, &copy.join(file)));
    match read {
        Ok(facts) => {
            if !facts.functions.iter().any(|f| f == func) {
                report.error(
                    "suite.no_scorer",
                    format!("{file} has no function `{func}`, the scorer {}", pins.entry),
                    Some(format!(
                        "add `def {func}(model, device):` to {file}, yielding (item id, \
                         {{metric: value}})"
                    )),
                );
            }
            if !facts.main_guard {
                report.error(
                    "suite.main_guard",
                    format!("{file} has no `if __name__ == \"__main__\":` guard"),
                    Some(guard_fix(file)),
                );
            }
        }
        Err(e) => report.error(
            "suite.parse",
            format!("{file} does not parse: {}", last_line(&format!("{e:#}"))),
            Some(format!(
                "fix {file}, then: blut exp champion rescore {}",
                ctx.spec.name
            )),
        ),
    }
}

/// The pins of the experiment's current champion.
fn champion_pins(ctx: &ArmContext) -> Option<ChampionPins> {
    ctx.read
        .records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ChampionChanged(c)
                if c.model == ctx.spec.model
                    && c.alias == CHAMPION_ALIAS
                    && spec::tenant_key(&c.tenant) == ctx.tenant =>
            {
                Some(c.pins.clone())
            }
            _ => None,
        })
        .flatten()
}

/// The newest registration of arm `arm`.
fn arm_record<'a>(ctx: &'a ArmContext, arm: &str) -> Option<&'a ResolvedArm> {
    arms::revisions(ctx, arm).last().map(|a| &a.resolved)
}

// ── step 2: the smoke run ───────────────────────────────────────────

/// What the smoke run measured.
#[derive(Default)]
struct Smoke {
    measured: Option<Measured>,
    estimate: Option<TrainEstimate>,
    vram_mib_filled: Option<u64>,
    job_ids: Vec<String>,
    gpu_ms: u64,
    /// Why it did not run.
    skipped: Option<String>,
}

/// Ends a run once its model node has reported `steps` training steps.
struct StopAfter {
    steps: u64,
    node_idx: u32,
    seen: AtomicU64,
    fired: AtomicBool,
}

impl StopAfter {
    fn new(steps: u64, node_idx: u32) -> Self {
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
fn run_secs(req: &PreflightRequest, spec: &ExperimentSpec) -> (u64, u64) {
    let secs = u64::from(
        req.run_secs
            .unwrap_or(spec.preflight.run_secs)
            .clamp(RUN_SECS_RANGE.0, RUN_SECS_RANGE.1),
    );
    let train = secs * 3 / 4;
    (train, secs - train)
}

/// Step 2. Training with the `smoke` arguments, then scoring 64 items.
async fn smoke_run(
    reg: &Registry,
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
    reg: &Registry,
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
    reg: &Registry,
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
fn stage_dir(job_dir: &Path, idx: u32) -> Option<PathBuf> {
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

/// What the program opened, from `<stage_dir>/opens`: a `.py` or `.pyc`
/// outside the copy and the interpreter's folders is code from the live tree;
/// other files give one warning per folder, with the `data` line to add.
fn opens_checks(job_dir: &Path, idx: u32, node: &NodeArgs, ctx: &ArmContext, report: &mut Report) {
    let Some(dir) = stage_dir(job_dir, idx) else {
        return;
    };
    let Ok(bytes) = std::fs::read(dir.join(crate::commands::node::stage::OPENS_FILE)) else {
        return;
    };
    let root = spec::project_root(&ctx.spec, &ctx.dir)
        .ok()
        .map(|r| r.canonicalize().unwrap_or(r));
    let mut skip: Vec<PathBuf> = vec![job_dir.canonicalize().unwrap_or(job_dir.to_path_buf())];
    if let Some(env) = &node.env
        && let Ok(python) = crate::snapshot::env::interpreter(env)
    {
        // The environment, and the installation it was made from.
        let real = python.canonicalize().unwrap_or_else(|_| python.clone());
        for p in [python, real] {
            if let Some(prefix) = p.parent().and_then(Path::parent) {
                skip.push(prefix.to_path_buf());
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        skip.push(home.join(".local/lib"));
    }
    let base = root.clone().unwrap_or_default();
    for pin in &node.data {
        let full = expand(&base, &pin.path);
        skip.push(full.canonicalize().unwrap_or(full));
    }
    let opened = classify_opens(&bytes, &skip, root.as_deref());
    for path in &opened.code {
        report.error(
            "code.live",
            format!("the run read {path}, code outside the arm's copy"),
            Some(
                "put the file into the copy (`include` in [target]), or remove what imports it \
                 from the live tree"
                    .to_string(),
            ),
        );
    }
    for folder in &opened.folders {
        report.warn(
            "data.undeclared",
            format!("the run read files in {folder}, which is not declared data"),
            Some(format!("data = [\"{folder}\"]")),
        );
    }
}

/// Opened files, after the skipped and the system's folders are dropped.
#[derive(Debug, Default, PartialEq)]
struct Opened {
    /// Python files.
    code: Vec<String>,
    /// Folders of other files, relative to the project when inside it.
    folders: Vec<String>,
}

/// Folders a program reads that are never data.
const SYSTEM_DIRS: [&str; 9] = [
    "/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev", "/opt", "/nix",
];

fn classify_opens(bytes: &[u8], skip: &[PathBuf], root: Option<&Path>) -> Opened {
    let mut code = BTreeSet::new();
    let mut folders = BTreeSet::new();
    let shown = |p: &Path| match root.and_then(|r| p.strip_prefix(r).ok()) {
        Some(rel) => rel.to_string_lossy().into_owned(),
        None => p.display().to_string(),
    };
    for raw in bytes.split(|b| *b == 0) {
        let Ok(text) = std::str::from_utf8(raw) else {
            continue;
        };
        let path = Path::new(text);
        if text.is_empty()
            || skip.iter().any(|s| path.starts_with(s))
            || SYSTEM_DIRS.iter().any(|s| path.starts_with(s))
            || path.is_dir()
        {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("py" | "pyc")) {
            code.insert(shown(path));
        } else if let Some(parent) = path.parent() {
            folders.insert(shown(parent));
        }
    }
    Opened {
        code: code.into_iter().collect(),
        folders: folders.into_iter().collect(),
    }
}

/// The GPU memory need to fill in, the RAM line to show, and the time
/// estimate.
fn needs_and_estimate(
    smoke: &mut Smoke,
    target: &ResolvedTarget,
    decl: &NodeDecl,
    node: &NodeArgs,
    progress: Option<Progress>,
    report: &mut Report,
) {
    let Some(measured) = &smoke.measured else {
        return;
    };
    let declared = target
        .needs
        .as_ref()
        .map(|n| n.gpu.min_vram_mib)
        .filter(|v| *v > 0);
    match (measured.vram_peak_mib, declared) {
        (Some(peak), Some(declared)) if peak > declared => report.error(
            "needs.vram",
            format!(
                "the smoke run used {peak} MiB of GPU memory, more than the {declared} MiB \
                 declared"
            ),
            Some(format!("declare vram={}M in `needs`", fill_vram(peak))),
        ),
        (Some(peak), None) if peak > 0 => {
            let filled = fill_vram(peak);
            smoke.vram_mib_filled = Some(filled);
            report.note(
                "needs.vram_filled",
                format!("found {peak} MiB of GPU memory at the peak; trials ask for {filled} MiB"),
            );
        }
        _ => {}
    }
    if let Some(ram) = measured.ram_peak_mib {
        report.note(
            "needs.ram",
            format!(
                "found {ram} MiB of RAM at the peak; to reserve it, add ram={ram}M to `needs`. \
                 It is never filled in: a RAM need is also the run's memory limit"
            ),
        );
    }
    let progress = progress.filter(|p| !p.epoch_bar);
    if let Some(estimate) = estimate(measured, progress.as_ref(), decl, node) {
        report.note(
            "estimate",
            format!(
                "{} steps take about {} ({})",
                estimate.steps,
                super::diagnose::duration(estimate.wall_ms),
                estimate.basis
            ),
        );
        smoke.estimate = Some(estimate);
    }
}

/// `peak` × 1.15, rounded up to 256 MiB.
fn fill_vram(peak: u64) -> u64 {
    let raised = (peak as f64 * VRAM_HEADROOM).ceil() as u64;
    raised.div_ceil(VRAM_STEP_MIB) * VRAM_STEP_MIB
}

/// `first step + steps × step time`, for the real run's step count: the
/// reported total, scaled when `smoke` changes exactly one number. Two or
/// more changes, an epoch bar or no total give none.
fn estimate(
    measured: &Measured,
    progress: Option<&Progress>,
    decl: &NodeDecl,
    node: &NodeArgs,
) -> Option<TrainEstimate> {
    let progress = progress?;
    let step_ms = measured.step_ms_p50.or(progress.step_ms_p50)?;
    let first = measured
        .first_step_ms
        .or(progress.first_step_ms)
        .unwrap_or(0);
    let total = u64::try_from(progress.total?).ok()?;
    let (steps, basis) = match decl.smoke.len() {
        0 => (total, "the steps the run reported".to_string()),
        1 => {
            let (name, small) = decl.smoke.iter().next()?;
            let small = small.as_f64().filter(|v| *v > 0.0)?;
            let real = node.args.get(name).and_then(Value::as_f64)?;
            let factor = real / small;
            (
                (total as f64 * factor).round() as u64,
                format!("{total} smoke steps × {factor}: {name} is {real}, not {small}"),
            )
        }
        _ => return None,
    };
    let wall = first as f64 + steps as f64 * step_ms;
    Some(TrainEstimate::new(wall.round() as u64, steps, basis))
}

/// The scores of the eval job: the target metric is present and finite and
/// the ids are unique. The values go nowhere.
fn items_checks(eval_dir: &Path, spec: &ExperimentSpec, report: &mut Report) {
    let text = stage_dir(eval_dir, 0)
        .map(|dir| dir.join("out").join(super::script_suite::ITEMS_FILE))
        .and_then(|file| std::fs::read_to_string(file).ok())
        .unwrap_or_default();
    let target = spec
        .metrics
        .metrics
        .iter()
        .find(|m| m.role == MetricRole::Target)
        .map(|m| m.metric.as_str());
    for (code, title, fix) in item_problems(&text, target) {
        report.error(code, title, fix);
    }
}

/// What is wrong with the items in `text`, as (code, title, fix).
fn item_problems(text: &str, target: Option<&str>) -> Vec<(&'static str, String, Option<String>)> {
    let mut problems = Vec::new();
    let mut ids = BTreeSet::new();
    let (mut lines, mut missing, mut non_finite, mut duplicates) = (0, 0, 0, 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        lines += 1;
        let Ok(item) = serde_json::from_str::<Map<String, Value>>(line) else {
            // NaN is not JSON.
            non_finite += 1;
            continue;
        };
        if let Some(id) = item.get("id")
            && !ids.insert(id.to_string())
        {
            duplicates += 1;
        }
        if let Some(target) = target {
            match item
                .get("scores")
                .and_then(Value::as_object)
                .and_then(|s| s.get(target))
            {
                Some(value) if value.as_f64().is_some_and(f64::is_finite) => {}
                Some(_) => non_finite += 1,
                None => missing += 1,
            }
        }
    }
    let metric = target.unwrap_or("the target metric");
    if lines == 0 {
        problems.push((
            "score.no_items",
            "score() gave no items".to_string(),
            Some("yield (item id, {metric: value}) for each item".to_string()),
        ));
    }
    if missing > 0 {
        problems.push((
            "score.no_target_metric",
            format!("{missing} of {lines} items have no `{metric}`, the target metric"),
            Some(format!("give `{metric}` for every item in score()")),
        ));
    }
    if non_finite > 0 {
        problems.push((
            "score.non_finite",
            format!("{non_finite} of {lines} items have a `{metric}` that is not a finite number"),
            None,
        ));
    }
    if duplicates > 0 {
        problems.push((
            "score.duplicate_ids",
            format!("{duplicates} item ids occur more than once"),
            Some("give each item its own id".to_string()),
        ));
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_filled_vram_need_has_headroom_and_is_rounded_to_256() {
        assert_eq!(fill_vram(612), 768);
        assert_eq!(fill_vram(1), 256);
        assert_eq!(fill_vram(1000), 1280);
    }

    #[test]
    fn the_cap_is_split_three_to_one_and_clamped() {
        let spec = ExperimentSpec::new(
            "e",
            "r",
            "m",
            "s",
            blut_types::experiment::TrialKeys::new("seed"),
            blut_types::experiment::SuiteSpec::default(),
            blut_types::experiment::MetricSet::new(vec![]),
        );
        let req = |secs| PreflightRequest {
            wait: GpuWait::NoGpu,
            force: false,
            run_secs: secs,
            frozen: None,
        };
        assert_eq!(run_secs(&req(None), &spec), (90, 30));
        assert_eq!(run_secs(&req(Some(10)), &spec), (7, 3));
        assert_eq!(run_secs(&req(Some(1)), &spec), (7, 3));
        assert_eq!(run_secs(&req(Some(9000)), &spec), (450, 150));
    }

    fn progress(total: i64, step_ms: f64) -> Progress {
        Progress {
            step: total,
            total: Some(total),
            epoch_bar: false,
            epoch: None,
            step_ms_p50: Some(step_ms),
            first_step_ms: Some(5_900),
            eta_ms: None,
            last_step_at_ms: None,
            loss: None,
        }
    }

    #[test]
    fn one_smoke_value_scales_the_steps_and_two_give_no_estimate() {
        let measured = Measured::new(8_000)
            .with_first_step_ms(Some(5_900))
            .with_step_ms_p50(Some(2.0));
        let one = NodeDecl::default().with_smoke(BTreeMap::from([("steps".into(), json!(50))]));
        let node = NodeArgs::new("n", "c").with_args(
            json!({"steps": 3000, "lr": 0.001})
                .as_object()
                .unwrap()
                .clone(),
        );
        let found = estimate(&measured, Some(&progress(50, 2.0)), &one, &node).unwrap();
        assert_eq!(found.steps, 3000, "50 smoke steps × 60");
        assert_eq!(found.wall_ms, 5_900 + 6_000);
        assert!(found.basis.contains("× 60"), "{}", found.basis);

        let two = NodeDecl::default().with_smoke(BTreeMap::from([
            ("steps".into(), json!(50)),
            ("width".into(), json!(8)),
        ]));
        assert_eq!(
            estimate(&measured, Some(&progress(50, 2.0)), &two, &node),
            None
        );

        let none = NodeDecl::default();
        let real = estimate(&measured, Some(&progress(3000, 2.0)), &none, &node).unwrap();
        assert_eq!(real.steps, 3000);
        assert_eq!(estimate(&measured, None, &one, &node), None);
    }

    #[test]
    fn items_need_the_target_metric_finite_values_and_unique_ids() {
        let good = "{\"id\":\"a\",\"scores\":{\"accuracy\":1.0}}\n\
                    {\"id\":\"b\",\"scores\":{\"accuracy\":0.0}}\n";
        assert!(item_problems(good, Some("accuracy")).is_empty());
        let codes = |text: &str| -> Vec<&'static str> {
            item_problems(text, Some("accuracy"))
                .into_iter()
                .map(|p| p.0)
                .collect()
        };
        assert_eq!(codes(""), ["score.no_items"]);
        assert_eq!(
            codes("{\"id\":\"a\",\"scores\":{\"loss\":1.0}}\n"),
            ["score.no_target_metric"]
        );
        assert_eq!(
            codes("{\"id\":\"a\",\"scores\":{\"accuracy\":NaN}}\n"),
            ["score.non_finite"]
        );
        assert_eq!(
            codes(
                "{\"id\":\"a\",\"scores\":{\"accuracy\":1}}\n\
                 {\"id\":\"a\",\"scores\":{\"accuracy\":1}}\n"
            ),
            ["score.duplicate_ids"]
        );
    }

    #[test]
    fn opens_outside_the_copy_are_code_or_folders_and_the_rest_is_dropped() {
        let root = Path::new("/home/p/digits");
        let skip = vec![
            PathBuf::from("/jobs/j"),
            PathBuf::from("/home/p/digits/.venv"),
            PathBuf::from("/home/p/digits/data/train.npz"),
        ];
        let opens = [
            "/jobs/j/stages/.tmp-0-node-ab/work/train.py",
            "/home/p/digits/.venv/lib/python3.12/site-packages/numpy/__init__.py",
            "/usr/lib/python3.12/json/__init__.py",
            "/home/p/digits/data/train.npz",
            "/home/p/digits/helpers.py",
            "/home/p/digits/extra/labels.csv",
            "/home/p/digits/extra/more.csv",
            "/srv/shared/weights.bin",
        ]
        .join("\0");
        let opened = classify_opens(opens.as_bytes(), &skip, Some(root));
        assert_eq!(opened.code, ["helpers.py"]);
        assert_eq!(opened.folders, ["/srv/shared", "extra"]);
    }

    #[test]
    fn the_newest_record_of_a_config_suite_and_host_is_found() {
        let mk = |fp: &str, host: &str, outcome: PreflightOutcome| {
            ExpRecord::from(PreflightRecorded::new(
                "default",
                "digits",
                1,
                "tester",
                PreflightRecord::new("conv", fp, "suite", host, outcome),
            ))
        };
        let read = ExpLedgerRead {
            records: vec![
                mk("fp", "here", PreflightOutcome::Passed),
                mk("fp", "there", PreflightOutcome::Failed),
                mk(
                    "fp",
                    "here",
                    PreflightOutcome::Skipped {
                        reason: "gpu_busy".into(),
                    },
                ),
                mk("other", "here", PreflightOutcome::Passed),
            ],
            ..ExpLedgerRead::default()
        };
        let found = latest(&read, "digits", "fp", "suite", "here").unwrap();
        assert!(matches!(found.outcome, PreflightOutcome::Skipped { .. }));
        assert!(!reusable(&found.outcome));
        assert!(latest(&read, "digits", "fp", "other-suite", "here").is_none());
        assert!(latest(&read, "other", "fp", "suite", "here").is_none());
        assert!(reusable(&PreflightOutcome::Partial { unchecked: vec![] }));
        assert!(!reusable(&PreflightOutcome::Failed));
    }

    #[test]
    fn a_policy_stops_the_model_node_after_its_steps() {
        let stop = StopAfter::new(3, 1);
        let other = json!({"step": 10});
        let at = |idx: u32, update: &Value| {
            stop.on_step(&StepMetrics {
                node_idx: idx,
                stage_name: "node",
                update,
            })
        };
        assert_eq!(at(0, &other), Control::Continue);
        assert_eq!(at(1, &json!({"step": 2, "total": 3000})), Control::Continue);
        assert!(!stop.fired.load(Ordering::SeqCst));
        assert_eq!(
            at(1, &json!({"step": 3, "total": 3000})),
            Control::KillBranch
        );
        assert!(stop.fired.load(Ordering::SeqCst));
    }

    // Runs python3, and Windows runners may have only the store stub of it.
    #[cfg(unix)]
    #[test]
    fn the_module_check_lists_project_modules_and_where_they_resolve() {
        let Ok(python) = which::which("python3") else {
            eprintln!("no python3: the module check is not run");
            return;
        };
        let copy = tempfile::tempdir().unwrap();
        std::fs::write(copy.path().join("helpers.py"), "X = 1\n").unwrap();
        std::fs::create_dir_all(copy.path().join("pkg")).unwrap();
        std::fs::write(copy.path().join("pkg/__init__.py"), "raise SystemExit(9)\n").unwrap();
        std::fs::write(copy.path().join("json.py"), "").unwrap();
        let live = tempfile::tempdir().unwrap();
        std::fs::write(live.path().join("only_live.py"), "").unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let copy_path = copy.path().canonicalize().unwrap();
        let found = rt
            .block_on(module_origins(
                &python,
                &copy_path,
                &[".".into()],
                Some(live.path()),
            ))
            .unwrap();
        // json is the standard library's; only_live is on no path; pkg was
        // not imported, or the check would have exited 9.
        assert_eq!(found.keys().collect::<Vec<_>>(), ["helpers", "pkg"]);
        assert!(found["helpers"][0].starts_with(copy_path.to_str().unwrap()));
    }
}
