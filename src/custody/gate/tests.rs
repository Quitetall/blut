// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch gate's runtime checks (docs/EXPORT_BOUNDARY.md §4.2, §4.3):
//! what an HPO study is judged by, spawned sub-plans, the node-start gate,
//! a stage's working directory and a resume.

use super::testing::RuleJudge;
use super::*;
use crate::custody::LogEntry;
use crate::framework::plan::CompiledPlan;
use blut_types::trust::VerdictWord;
use serde_json::json;

/// A job `id` under `root`, judged by `judge` over `inputs` and recorded.
fn launched(
    judge: Arc<RuleJudge>,
    root: &Path,
    id: &str,
    inputs: LaunchInputs,
    plan: Option<&CompiledPlan>,
) -> (JudgedLaunch, Arc<RunCustody>) {
    let judged =
        JudgedLaunch::judge_by(judge, id, &root.join(id), &Tenant::default(), inputs, plan);
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let run = judged.run_custody();
    (judged, run)
}

fn plan(nodes: Vec<serde_json::Value>) -> CompiledPlan {
    CompiledPlan::args_only_for_test(json!({}), nodes, Vec::new())
}

fn log(run: &RunCustody, root: &Path) -> Vec<LogEntry> {
    record::read_log(&root.join(run.job_id())).unwrap()
}

/// X30, X6: an HPO study was judged by its base args and raw space, so a
/// choice that becomes a marker or a clinical path only in the shape a
/// trial runs with (a dotted key, a class word, `restricted = true`) left
/// it Open. Each choice is judged applied singly to the base, as a trial
/// that draws it runs.
#[test]
fn hpo_choices_are_judged_in_trial_shape() {
    use crate::hpo::{Dist, SearchSpace};
    let ward = "/srv/ward/rec.edf";
    let base = json!({ "data": { "path": "/srv/open/rec.edf" }, "lr": 1 });
    let choice = |dim: &str, choices: Vec<serde_json::Value>| SearchSpace {
        dims: [(dim.to_string(), Dist::Choice { choices })].into(),
    };
    let td = tempfile::tempdir().unwrap();
    let mut n = 0;
    let mut judge_space = |space: SearchSpace| {
        let judge = RuleJudge::new();
        judge.restrict("/srv/ward");
        let mut inputs = LaunchInputs::default();
        inputs.add_hpo(&base, &space, &[]).unwrap();
        n += 1;
        let judged = JudgedLaunch::judge_by(
            judge,
            &format!("hpo-{n}"),
            &td.path().join(format!("hpo-{n}")),
            &Tenant::default(),
            inputs,
            None,
        );
        judged
            .verdict()
            .reasons()
            .iter()
            .filter_map(|reason| reason.origin.clone())
            .filter(|origin| matches!(origin, Origin::HpoChoice { .. }))
            .collect::<Vec<_>>()
    };
    for (space, dim) in [
        (
            choice("data_class", vec![json!("internal"), json!("clinical")]),
            "data_class",
        ),
        (
            choice("data.data_class", vec![json!("internal"), json!("phi")]),
            "data.data_class",
        ),
        (
            choice("restricted", vec![json!(false), json!(true)]),
            "restricted",
        ),
        (
            choice("data.path", vec![json!("/srv/open/b.edf"), json!(ward)]),
            "data.path",
        ),
    ] {
        let by = judge_space(space);
        assert_eq!(
            by,
            vec![Origin::HpoChoice {
                dim: dim.into(),
                i: 1
            }],
            "{dim}: the trial that draws the second choice is Restricted"
        );
    }
    let open = judge_space(choice("lr", vec![json!(0.1), json!(0.2)]));
    assert!(open.is_empty(), "{open:?}");
}

/// X30: a spawning policy injected sub-plans no one judged, and the job
/// stayed Open while one named a clinical path. Each is judged before it
/// is injected and recorded as `spawn-N`; one that is not Open tightens the
/// job (`Tightened{spawn}`), so nothing of it leaves the box from then on
/// and the shared remote cache tier stops.
#[test]
fn a_spawned_subplan_naming_a_clinical_path_tightens_the_job() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let (_, run) = launched(
        judge,
        td.path(),
        "spawning",
        LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })])),
        None,
    );
    assert!(run.is_open());
    let tenant = Tenant::default();
    let custody = crate::framework::stage::LaunchCustody::recorded(run.clone());
    assert!(custody.allows_off_box(&tenant));

    run.admit_spawn(&plan(vec![json!({ "lr": 2 })]));
    assert!(run.is_open(), "an open sub-plan keeps it Open");
    run.admit_spawn(&plan(vec![json!({ "data": "/srv/ward/rec.edf" })]));
    assert!(!run.is_open());
    assert!(
        !custody.allows_off_box(&tenant),
        "no off-box dispatch follows"
    );
    // The shared cache tiers follow `is_open` (`framework::cache`): the
    // remote tier is neither read nor written from now on
    // (`the_remote_tier_uses_the_custody_v2_prefix`).
    let spawns: Vec<_> = record::read_runtime_inputs(&td.path().join("spawning"))
        .unwrap()
        .into_iter()
        .map(|(kind, seq, _)| (kind, seq))
        .collect();
    assert_eq!(
        spawns,
        vec![(RuntimeInputs::Spawn, 1), (RuntimeInputs::Spawn, 2)]
    );
    assert!(
        log(&run, td.path()).iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened {
                cause: Cause::Spawn { seq: 2 },
                ..
            }
        )),
        "{:?}",
        log(&run, td.path())
    );
    assert_eq!(
        record::effective_in(&td.path().join("spawning")).unwrap(),
        VerdictWord::Restricted
    );
}

/// The node-start gate: an argument the optimizer rewrote after the launch
/// was judged (a leaf no launch input had) is judged now, as a delta, and
/// recorded; a read whose record turned clinical before the node started
/// tightens the job (`Tightened{node}`), and the node gets no cache salt,
/// so it reads no Open entry.
#[test]
fn node_start_gate() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let launch_args = json!({ "data": "/srv/site/rec.edf" });
    let (_, run) = launched(
        judge.clone(),
        td.path(),
        "gated",
        LaunchInputs::of_plan(&plan(vec![launch_args.clone()])),
        None,
    );
    let dir = td.path().join("gated");
    // As launched: judged again, no delta.
    let salt = run.gate_node("0", &launch_args).expect("Open");
    assert!(record::read_runtime_inputs(&dir).unwrap().is_empty());
    // Rewritten: a delta, judged and recorded, still Open.
    let rewritten = json!({ "data": "/srv/site/rec.edf", "shard": "/srv/site/part-0" });
    let delta_salt = run.gate_node("0", &rewritten).expect("Open");
    assert_ne!(salt, delta_salt, "the salt covers the node's reads");
    let recorded = record::read_runtime_inputs(&dir).unwrap();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, RuntimeInputs::Delta);
    assert!(
        recorded[0]
            .2
            .inputs
            .iter()
            .any(|entry| entry.origin == Origin::Delta { node: "0".into() })
    );
    assert!(
        judge
            .judged()
            .iter()
            .any(|(origin, _)| *origin == Origin::Delta { node: "0".into() })
    );
    // Judged once: the same args again add no delta.
    run.gate_node("0", &rewritten).expect("Open");
    assert_eq!(record::read_runtime_inputs(&dir).unwrap().len(), 1);
    // Drift: the record the node reads is clinical now.
    judge.restrict("/srv/site");
    assert_eq!(run.gate_node("0", &launch_args), None);
    assert!(!run.is_open());
    assert!(
        log(&run, td.path()).iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened { cause: Cause::Node { node }, .. } if node == "0"
        )),
        "{:?}",
        log(&run, td.path())
    );
    // A tightened job is gated no more: every node runs with no salt.
    assert_eq!(run.gate_node("1", &json!({ "lr": 1 })), None);
}

/// Under Open custody a stage process may start only in a folder the
/// custody was judged in: the launch's working directory, a node's own
/// `cwd`, or the job's own directory. Elsewhere a relative path names
/// bytes no one judged.
#[test]
fn a_stage_cwd_is_one_the_custody_was_judged_in() {
    let td = tempfile::tempdir().unwrap();
    let elsewhere = td.path().join("elsewhere");
    let node_cwd = td.path().join("node-cwd");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::create_dir_all(&node_cwd).unwrap();
    let plan = plan(vec![json!({ "cwd": node_cwd })]);
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let (_, run) = launched(
        judge,
        td.path(),
        "cwds",
        LaunchInputs::of_plan(&plan),
        Some(&plan),
    );
    let job_dir = td.path().join("cwds");
    std::fs::create_dir_all(job_dir.join("stages").join("0-s")).unwrap();
    assert!(run.allows_cwd(&node_cwd));
    assert!(run.allows_cwd(&std::env::current_dir().unwrap()));
    assert!(run.allows_cwd(&job_dir.join("stages").join("0-s")));
    assert!(!run.allows_cwd(&elsewhere));
    assert!(!run.allows_cwd(&td.path().join("missing")));
    // A Restricted job stays here anyway: no folder is refused.
    run.tighten(Cause::Node { node: "0".into() }, Vec::new());
    assert!(run.allows_cwd(&elsewhere));
}

/// A resume is judged by what its plan gives its stages now, recorded as
/// `resume-N` and logged; the job's custody is the stricter of its record
/// and the resume. A job with no v2 record (legacy) is Restricted while it
/// runs, and gets no record.
#[test]
fn a_resume_is_the_stricter_verdict() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let args = json!({ "data": "/srv/site/rec.edf" });
    let (_, launched_run) = launched(
        judge.clone(),
        td.path(),
        "resumed",
        LaunchInputs::of_plan(&plan(vec![args.clone()])),
        None,
    );
    assert!(launched_run.is_open());
    let dir = td.path().join("resumed");
    let (verdict, run) = RunCustody::resume_by(
        judge.clone(),
        "resumed",
        &dir,
        &Tenant::default(),
        &plan(vec![args.clone()]),
    );
    assert_eq!(verdict, Verdict::Open);
    assert!(run.is_open());
    judge.restrict("/srv/site");
    let (verdict, run) = RunCustody::resume_by(
        judge.clone(),
        "resumed",
        &dir,
        &Tenant::default(),
        &plan(vec![args.clone()]),
    );
    assert!(matches!(verdict, Verdict::Restricted(_)));
    assert!(!run.is_open());
    assert_eq!(record::effective_in(&dir).unwrap(), VerdictWord::Restricted);
    let resumes: Vec<_> = log(&run, td.path())
        .into_iter()
        .filter_map(|entry| match entry {
            LogEntry::Resumed { seq, verdict, .. } => Some((seq, verdict)),
            _ => None,
        })
        .collect();
    assert_eq!(
        resumes,
        vec![(1, VerdictWord::Open), (2, VerdictWord::Restricted)]
    );
    // Legacy: no record to judge against.
    let legacy = td.path().join("legacy");
    std::fs::create_dir_all(&legacy).unwrap();
    let (verdict, run) = RunCustody::resume_by(
        judge,
        "legacy",
        &legacy,
        &Tenant::default(),
        &plan(vec![args]),
    );
    assert!(matches!(
        verdict.reasons(),
        [Reason {
            code: ReasonCode::Unjudgeable,
            ..
        }]
    ));
    assert!(!run.is_open());
    assert!(record::read_record(&legacy).unwrap().is_none());
}

/// `--require-open` refuses only a launch that is not Open, naming its
/// verdict line.
#[test]
fn require_open_names_the_verdict() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let judged = |id: &str, data: &str| {
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, json!({ "data": data }));
        JudgedLaunch::judge_by(
            judge.clone(),
            id,
            &td.path().join(id),
            &Tenant::default(),
            inputs,
            None,
        )
    };
    let open = judged("open", "/srv/site");
    open.require_open(true, "'r'").unwrap();
    let restricted = judged("restricted", "/srv/ward/x");
    restricted.require_open(false, "'r'").unwrap();
    let refused = restricted
        .require_open(true, "'r'")
        .unwrap_err()
        .to_string();
    assert!(
        refused.starts_with("'r': --require-open refuses")
            && refused
                .contains("custody: restricted (restricted-record; blut export why restricted)")
            && refused.contains("Nothing ran"),
        "{refused}"
    );
    assert!(
        !td.path().join("restricted").exists(),
        "judging writes nothing"
    );
    // Every target that runs the whole plan off the box refuses it too.
    use crate::config::launcher::LaunchTarget;
    for target in [
        LaunchTarget::Slurm,
        LaunchTarget::Ray,
        LaunchTarget::K8s,
        LaunchTarget::Cloud,
    ] {
        assert!(
            restricted.require_placeable(target, "'r'").is_err(),
            "{target:?}"
        );
        assert!(open.require_placeable(target, "'r'").is_ok(), "{target:?}");
    }
    for target in [LaunchTarget::Local, LaunchTarget::P2P] {
        assert!(
            restricted.require_placeable(target, "'r'").is_ok(),
            "{target:?}"
        );
    }
}

/// X41: a value handed to a stage by `env_pass` (an API token) was
/// recorded in plaintext in world-readable custody files. A launch's
/// environment values are judged, and its record keeps only their digest:
/// no byte of the value is anywhere under the job directory, which is 0700
/// with its record files 0400.
#[cfg(unix)]
#[test]
fn an_env_pass_secret_never_reaches_the_job_directory() {
    use std::os::unix::fs::PermissionsExt;
    let td = tempfile::tempdir().unwrap();
    let secret = format!("s3cr3t-{}", uuid::Uuid::new_v4().simple());
    let plan = plan(vec![json!({ "env_pass": ["TOKEN"] })]);
    let mut inputs = LaunchInputs::of_plan(&plan);
    inputs.add_env(super::super::inputs::env_pass_names(&plan), |name| {
        (name == "TOKEN").then(|| secret.clone())
    });
    let (judged, _) = launched(RuleJudge::new(), td.path(), "env-job", inputs, Some(&plan));
    assert_eq!(judged.verdict(), &Verdict::Open);
    let dir = td.path().join("env-job");
    assert_eq!(
        std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
    let mut stack = vec![dir];
    let mut files = 0;
    while let Some(path) = stack.pop() {
        if path.is_dir() {
            stack.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            continue;
        }
        files += 1;
        let bytes = std::fs::read(&path).unwrap();
        assert!(
            !bytes.windows(secret.len()).any(|w| w == secret.as_bytes()),
            "{} holds the value",
            path.display()
        );
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name == blut_types::trust::CUSTODY_RECORD || name == blut_types::trust::CUSTODY_INPUTS {
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o400,
                "{name}"
            );
        }
    }
    assert!(files >= 2, "the record and its inputs were written");
}
