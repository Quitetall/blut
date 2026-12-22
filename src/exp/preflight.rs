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
use crate::framework::Catalog;
use crate::framework::control::{Control, ControlPolicy, StepMetrics};
use crate::framework::plan::CompiledPlan;
use crate::framework::retry::StageTimeout;
use crate::snapshot::script::ScriptFacts;

// The submodules name these as `super::<module>`.
use super::{budget, diagnose, parent, script_suite, trial};
mod checks;
mod smoke;
mod smoke_checks;
use checks::{check, expand, last_line, trial_spec};
use smoke::{smoke_run, stage_dir};
use smoke_checks::{items_checks, needs_and_estimate, opens_checks};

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
    reg: &Catalog,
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
    reg: &Catalog,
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
        reg: &Catalog,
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

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::checks::module_origins;
    use super::smoke::{StopAfter, run_secs};
    use super::smoke_checks::{classify_opens, estimate, fill_vram, item_problems};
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
