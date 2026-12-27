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
    let judged = JudgedLaunch::judge_by(
        judge,
        id,
        &root.join(id),
        &Tenant::default(),
        inputs,
        plan,
        &[],
    );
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
            &[],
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

    run.admit_spawn(&plan(vec![json!({ "lr": 2 })])).unwrap();
    assert!(run.is_open(), "an open sub-plan keeps it Open");
    run.admit_spawn(&plan(vec![json!({ "data": "/srv/ward/rec.edf" })]))
        .unwrap();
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
    let salt = run.gate_node("0", &launch_args).unwrap().expect("Open");
    assert!(record::read_runtime_inputs(&dir).unwrap().is_empty());
    // Rewritten: a delta, judged and recorded, still Open.
    let rewritten = json!({ "data": "/srv/site/rec.edf", "shard": "/srv/site/part-0" });
    let delta_salt = run.gate_node("0", &rewritten).unwrap().expect("Open");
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
    run.gate_node("0", &rewritten).unwrap().expect("Open");
    assert_eq!(record::read_runtime_inputs(&dir).unwrap().len(), 1);
    // Drift: the record the node reads is clinical now.
    judge.restrict("/srv/site");
    assert_eq!(run.gate_node("0", &launch_args).unwrap(), None);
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
    assert_eq!(run.gate_node("1", &json!({ "lr": 1 })).unwrap(), None);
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
    run.tighten(Cause::Node { node: "0".into() }, Vec::new())
        .unwrap();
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
        &[],
        LaunchInputs::default(),
    )
    .unwrap();
    assert_eq!(verdict, Verdict::Open);
    assert!(run.is_open());
    judge.restrict("/srv/site");
    let (verdict, run) = RunCustody::resume_by(
        judge.clone(),
        "resumed",
        &dir,
        &Tenant::default(),
        &plan(vec![args.clone()]),
        &[],
        LaunchInputs::default(),
    )
    .unwrap();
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
        &[],
        LaunchInputs::default(),
    )
    .unwrap();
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
            &[],
        )
    };
    let mut open = judged("open", "/srv/site");
    open.require_open(true, "'r'").unwrap();
    let mut restricted = judged("restricted", "/srv/ward/x");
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

/// Stores that know two registry records, one restricted and one open,
/// and one withheld job; nothing else is known.
struct KnownStores;

impl KnownStores {
    const RESTRICTED: &'static str = "tuh_eeg";
    const OPEN: &'static str = "open_set";
    const WITHHELD_JOB: &'static str = "20261201-101010-123456789";
}

impl crate::custody::Authorities for KnownStores {
    fn path(&self, _: &Path, _: &JobScope) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(ReasonCode::UnknownPath))
    }
    fn write_target(&self, _: &Path, _: &str, _: &JobScope) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(ReasonCode::UnknownPath))
    }
    fn job(&self, id: &str, _: &JobScope) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(
            if id == Self::WITHHELD_JOB {
                ReasonCode::WithheldJob
            } else {
                ReasonCode::UnknownJob
            },
        ))
    }
    fn hash(&self, _: &str) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(ReasonCode::UnknownHash))
    }
    fn record(&self, id: &str) -> Result<crate::custody::Answer> {
        Ok(match id {
            Self::OPEN => crate::custody::Answer::Open(crate::custody::Grant::Record {
                id: id.to_string(),
                sha256: "0".repeat(64),
            }),
            Self::RESTRICTED => crate::custody::Answer::Withheld(ReasonCode::RestrictedRecord),
            _ => crate::custody::Answer::Withheld(ReasonCode::Unresolvable),
        })
    }
    fn model(&self, _: &Tenant, _: &str) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(ReasonCode::UnknownHash))
    }
    fn url(&self, _: &str) -> Result<crate::custody::Answer> {
        Ok(crate::custody::Answer::Withheld(ReasonCode::UnknownRemote))
    }
    fn handle(&self, _: &str, _: &str, _: &Tenant) -> Result<Option<crate::custody::HandleMatch>> {
        Ok(None)
    }
    fn hashes_known_with_prefix(&self, _: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn jobs_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        Ok([Self::WITHHELD_JOB]
            .into_iter()
            .filter(|id| id.starts_with(prefix))
            .map(str::to_string)
            .collect())
    }
    fn names_in(&self, text: &str) -> Result<Vec<crate::custody::NameMatch>> {
        let lower = text.to_ascii_lowercase();
        Ok([Self::RESTRICTED, Self::OPEN]
            .into_iter()
            .filter_map(|name| {
                lower.find(name).map(|start| crate::custody::NameMatch {
                    start,
                    end: start + name.len(),
                    record_id: name.to_string(),
                })
            })
            .collect())
    }
}

/// Stores none of which can be read.
struct NoStores;

impl crate::custody::Authorities for NoStores {
    fn path(&self, _: &Path, _: &JobScope) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn write_target(&self, _: &Path, _: &str, _: &JobScope) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn job(&self, _: &str, _: &JobScope) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn hash(&self, _: &str) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn record(&self, _: &str) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn model(&self, _: &Tenant, _: &str) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn url(&self, _: &str) -> Result<crate::custody::Answer> {
        Err(TrainError::other("unreadable"))
    }
    fn handle(&self, _: &str, _: &str, _: &Tenant) -> Result<Option<crate::custody::HandleMatch>> {
        Err(TrainError::other("unreadable"))
    }
    fn hashes_known_with_prefix(&self, _: &str) -> Result<Vec<String>> {
        Err(TrainError::other("unreadable"))
    }
    fn jobs_with_prefix(&self, _: &str) -> Result<Vec<String>> {
        Err(TrainError::other("unreadable"))
    }
    fn names_in(&self, _: &str) -> Result<Vec<crate::custody::NameMatch>> {
        Err(TrainError::other("unreadable"))
    }
}

/// Launch-review leak: the launch judge called a bare token inert without
/// asking the stores, so `{"dataset": "tuh_eeg"}` (a restricted registry
/// record by name) and `{"resume_from": "<job id>"}` (a withheld job) were
/// judged Open. Each word's job ids and registry names are asked about
/// now: a withheld answer makes the launch Restricted with the stores'
/// code, and an open one is recorded as the leaf's reads.
#[test]
fn the_judge_asks_the_stores_about_every_bare_word() {
    use crate::custody::judge::{JudgeBase, judge_launch};
    let td = tempfile::tempdir().unwrap();
    let base = LaunchBase {
        cwd: td.path().to_path_buf(),
        home: None,
        workspace: None,
        node_cwds: Vec::new(),
        env_names: Vec::new(),
        env_digest: String::new(),
        host_id: "test".into(),
    };
    let env = crate::custody::StageEnv::default();
    let scope = JobScope {
        job_id: "judged".into(),
        job_dir: td.path().join("judged"),
    };
    let judge = |value: serde_json::Value| {
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, value);
        judge_launch(
            &JudgeBase {
                launch: &base,
                env: &env,
                scope: &scope,
                bounds: Default::default(),
            },
            &inputs,
            &Tenant::default(),
            &KnownStores,
        )
    };
    let codes = |judgement: &Judgement| -> Vec<ReasonCode> {
        judgement
            .verdict
            .reasons()
            .iter()
            .map(|reason| reason.code)
            .collect()
    };
    let restricted = judge(json!({ "dataset": "tuh_eeg" }));
    assert_eq!(codes(&restricted), [ReasonCode::RestrictedRecord]);
    let spelled = judge(json!({ "dataset": "TUH_EEG-v2" }));
    assert_eq!(codes(&spelled), [ReasonCode::RestrictedRecord]);
    let resumed = judge(json!({ "resume_from": KnownStores::WITHHELD_JOB }));
    assert_eq!(codes(&resumed), [ReasonCode::WithheldJob]);
    let unknown_job = judge(json!({ "from": "run-20261202-101010-123456789" }));
    assert_eq!(codes(&unknown_job), [ReasonCode::UnknownJob]);
    let open = judge(json!({ "dataset": "open_set", "split": "train" }));
    assert_eq!(open.verdict, Verdict::Open, "{:?}", open.verdict);
    assert_eq!(
        open.reads,
        [Read::Record {
            value: "open_set".into()
        }]
    );
    assert_eq!(
        open.leaves.get("/0/dataset"),
        Some(&crate::custody::LeafClass::Reads {
            reads: vec![Read::Record {
                value: "open_set".into()
            }]
        })
    );
    // Stores that cannot answer leave nothing Open.
    let unreadable = judge_launch(
        &JudgeBase {
            launch: &base,
            env: &env,
            scope: &scope,
            bounds: Default::default(),
        },
        &{
            let mut inputs = LaunchInputs::default();
            inputs.push(Origin::RecipeArgs, json!({ "split": "train" }));
            inputs
        },
        &Tenant::default(),
        &NoStores,
    );
    assert!(
        matches!(unreadable.verdict, Verdict::Restricted(_)),
        "{:?}",
        unreadable.verdict
    );
}

/// Launch-review leak: a tightening whose log line could not be written
/// was logged at `error` and the job ran on, Open to every reader off this
/// process (the export judge, the sidecars, another job's cache lookup).
/// Now the run is cancelled and the gate is `Err`: the spawn is not
/// injected, the node does not start, and a resume is refused.
#[cfg(unix)]
#[test]
fn a_tightening_the_log_cannot_record_stops_the_run() {
    use std::os::unix::fs::PermissionsExt;
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    // The job's log, readable and not writable.
    let seal = |id: &str| -> bool {
        let path = td.path().join(id).join(crate::custody::CUSTODY_LOG);
        if !path.exists() {
            std::fs::write(&path, b"").unwrap();
        }
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).unwrap();
        // Root writes it anyway: nothing to check then.
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .is_err()
    };
    let launch = |id: &str| {
        let (_, run) = launched(
            judge.clone(),
            td.path(),
            id,
            LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })])),
            None,
        );
        let token = tokio_util::sync::CancellationToken::new();
        run.bind_cancel(token.clone());
        (run, token)
    };

    let (run, token) = launch("spawning");
    if !seal("spawning") {
        eprintln!("the log stays writable (root): skipped");
        return;
    }
    run.admit_spawn(&plan(vec![json!({ "lr": 2 })])).unwrap();
    assert!(!token.is_cancelled(), "an Open sub-plan logs nothing");
    let refused = run
        .admit_spawn(&plan(vec![json!({ "data": "/srv/ward/rec.edf" })]))
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("its log cannot record it") && refused.contains("nothing more"),
        "{refused}"
    );
    assert!(token.is_cancelled(), "the run is cancelled");
    assert!(!run.is_open());

    let (run, token) = launch("gated");
    assert!(seal("gated"));
    let refused = run
        .gate_node("0", &json!({ "data": "/srv/ward/rec.edf" }))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("its log cannot record it"), "{refused}");
    assert!(token.is_cancelled());

    let (_, _) = launch("resumed");
    assert!(seal("resumed"));
    let refused = RunCustody::resume_by(
        judge.clone(),
        "resumed",
        &td.path().join("resumed"),
        &Tenant::default(),
        &plan(vec![json!({ "lr": 1 })]),
        &[],
        LaunchInputs::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        refused.contains("cannot record its resume") && refused.contains("Nothing ran"),
        "{refused}"
    );
}

/// Launch-review leak: the launch was judged with this process's
/// environment only, so `$BLUT_JOB_DIR`, `$BLUT_TRIAL_DIR` and the other
/// run-facts variables every stage is handed expanded to nothing, and an
/// `env_pass` of one was judged as unset. The stage environment (this
/// process's, then the run's facts, which win) is what the launch, a node
/// gate and a resume judge with, and the record names its variables.
#[test]
fn the_stage_environment_has_the_run_facts() {
    let td = tempfile::tempdir().unwrap();
    let dir = td.path().join("facts");
    let judge = RuleJudge::new();
    judge.restrict("/srv/trial");
    let run_env = vec![
        ("BLUT_JOB_DIR".to_string(), dir.display().to_string()),
        (
            "BLUT_TRIAL_DIR".to_string(),
            "/srv/site/trial-0".to_string(),
        ),
    ];
    let node = json!({ "env_pass": ["BLUT_TRIAL_DIR"] });
    let plan = plan(vec![node.clone()]);
    let judged = JudgedLaunch::judge_by(
        judge.clone(),
        "facts",
        &dir,
        &Tenant::default(),
        LaunchInputs::of_plan(&plan),
        Some(&plan),
        &run_env,
    );
    assert_eq!(judged.verdict(), &Verdict::Open);
    let seen = judge.envs();
    assert_eq!(
        seen[0].get("BLUT_JOB_DIR"),
        Some(&dir.display().to_string())
    );
    assert!(
        judge.judged().contains(&(
            Origin::Env {
                name: "BLUT_TRIAL_DIR".into()
            },
            json!("/srv/site/trial-0")
        )),
        "an env_pass of a run fact is judged with its value: {:?}",
        judge.judged()
    );
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let record = record::read_record(&dir).unwrap().unwrap();
    assert!(
        record
            .base
            .env_names
            .iter()
            .any(|name| name == "BLUT_JOB_DIR"),
        "the record names the stage environment"
    );
    // A node gate judges in it too.
    let run = judged.run_custody();
    run.gate_node("0", &node).unwrap().expect("Open");
    assert_eq!(
        judge.envs().last().unwrap().get("BLUT_TRIAL_DIR"),
        Some(&"/srv/site/trial-0".to_string())
    );
    // A run fact that names a restricted folder is judged as one.
    let restricted_env = vec![("BLUT_TRIAL_DIR".to_string(), "/srv/trial/0".to_string())];
    let judged = JudgedLaunch::judge_by(
        judge,
        "facts-2",
        &td.path().join("facts-2"),
        &Tenant::default(),
        LaunchInputs::of_plan(&plan),
        Some(&plan),
        &restricted_env,
    );
    assert!(matches!(judged.verdict(), Verdict::Restricted(_)));
}

/// Launch-review leak: the restriction epoch a record names was read after
/// the launch was judged, and the record reached the lineage index only
/// after the launch held the scheduler lock. A restriction that committed
/// while the launch was judged was recorded as seen, and one that
/// committed while it waited for the lock was in no sweep's reach: the
/// job ran Open. The epoch is read before judging, and once the record is
/// in the index an epoch that moved judges the launch again: one no longer
/// Open is revoked (`Revoked{epoch}`) before anything of it runs.
#[test]
fn a_restriction_that_commits_before_the_record_revokes_the_launch() {
    let td = tempfile::tempdir().unwrap();
    let args = json!({ "data": "/srv/site/rec.edf" });
    let record_of = |judged: &JudgedLaunch, id: &str| {
        judged
            .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
            .unwrap();
        let dir = td.path().join(id);
        (
            record::read_record(&dir).unwrap().unwrap(),
            record::read_log(&dir).unwrap(),
            record::effective_in(&dir).unwrap(),
        )
    };
    let judge_one = |judge: &Arc<RuleJudge>, id: &str| {
        JudgedLaunch::judge_by(
            judge.clone(),
            id,
            &td.path().join(id),
            &Tenant::default(),
            LaunchInputs::of_plan(&plan(vec![args.clone()])),
            None,
            &[],
        )
    };

    // Committed while the launch was judged, after the judge saw the
    // registry.
    let judge = RuleJudge::new();
    judge.restrict_while_judging("/srv/site");
    let judged = judge_one(&judge, "while-judged");
    assert_eq!(judged.verdict(), &Verdict::Open, "the judge saw it open");
    let (record, log, effective) = record_of(&judged, "while-judged");
    assert_eq!(record.restriction_epoch, 1, "the epoch read before judging");
    assert!(
        log.iter()
            .any(|entry| matches!(entry, LogEntry::Revoked { epoch: 2, .. })),
        "{log:?}"
    );
    assert_eq!(effective, VerdictWord::Restricted);
    assert!(!judged.run_custody().is_open());

    // Committed while the launch waited for the scheduler lock.
    let judge = RuleJudge::new();
    let judged = judge_one(&judge, "while-waiting");
    judge.restrict("/srv/site");
    judge.bump_epoch();
    let (_, log, effective) = record_of(&judged, "while-waiting");
    assert!(
        log.iter()
            .any(|entry| matches!(entry, LogEntry::Revoked { epoch: 2, .. })),
        "{log:?}"
    );
    assert_eq!(effective, VerdictWord::Restricted);

    // An epoch that moved for another record leaves it Open, and the
    // run's gates judge from the new epoch on.
    let judge = RuleJudge::new();
    let judged = judge_one(&judge, "unrelated");
    judge.restrict("/srv/elsewhere");
    judge.bump_epoch();
    let (_, log, effective) = record_of(&judged, "unrelated");
    assert!(log.is_empty(), "{log:?}");
    assert_eq!(effective, VerdictWord::Open);
}

/// Launch-review leak: at node start only the node's args were judged
/// again; launch options, the HPO space, marker and environment values
/// were judged once, before the run, so a registry restriction that
/// committed during a long run never reached them. When the epoch moved,
/// the node gate judges everything judged so far again.
#[test]
fn the_node_gate_judges_every_input_again_when_the_registry_moved() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let node = json!({ "lr": 1 });
    let mut inputs = LaunchInputs::of_plan(&plan(vec![node.clone()]));
    inputs.push(Origin::LaunchOptions, json!({ "data_root": "/srv/opts" }));
    inputs.push(Origin::HpoSpace, json!({ "data": ["/srv/space/a"] }));
    let (_, run) = launched(judge.clone(), td.path(), "rejudged", inputs, None);
    assert!(run.is_open());
    // A restriction without an epoch (no registry change) is not seen.
    judge.restrict("/srv/space");
    assert!(run.gate_node("0", &node).unwrap().is_some());
    assert!(run.is_open());
    // The registry moves: the HPO space is judged again.
    judge.bump_epoch();
    assert_eq!(run.gate_node("0", &node).unwrap(), None);
    assert!(!run.is_open());
    let log = log(&run, td.path());
    assert!(
        log.iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened { cause: Cause::Node { node }, reasons, .. }
                if node == "0"
                    && reasons.iter().any(|reason| reason.origin == Some(Origin::HpoSpace))
        )),
        "{log:?}"
    );
    // An epoch that moved for another record leaves the job Open.
    let (_, run) = launched(
        judge.clone(),
        td.path(),
        "unmoved",
        {
            let mut inputs = LaunchInputs::of_plan(&plan(vec![node.clone()]));
            inputs.push(Origin::LaunchOptions, json!({ "data_root": "/srv/opts" }));
            inputs
        },
        None,
    );
    judge.bump_epoch();
    assert!(run.gate_node("0", &node).unwrap().is_some());
    assert!(run.is_open());
}

/// Launch-review leak: a node's `env_pass` values were judged once, at
/// launch. A value that changed before the node started (here, this
/// process's variable now names a restricted folder) is judged at node
/// start, as the stage is handed it, and tightens the job.
#[test]
fn a_node_env_pass_value_is_judged_as_the_node_starts() {
    let _env = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let name = format!("BLUT_GATE_TEST_DATA_{}", uuid::Uuid::new_v4().simple());
    // SAFETY: TEST_ENV_LOCK serializes env mutation; removed below.
    unsafe { std::env::set_var(&name, "/srv/site/a") };
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let node = json!({ "env_pass": [name] });
    let plan = plan(vec![node.clone()]);
    let (judged, run) = launched(
        judge.clone(),
        td.path(),
        "env-node",
        LaunchInputs::of_plan(&plan),
        Some(&plan),
    );
    assert_eq!(judged.verdict(), &Verdict::Open);
    assert!(run.gate_node("0", &node).unwrap().is_some());
    // SAFETY: as above.
    unsafe { std::env::set_var(&name, "/srv/ward/b") };
    let gated = run.gate_node("0", &node);
    // SAFETY: as above.
    unsafe { std::env::remove_var(&name) };
    assert_eq!(gated.unwrap(), None);
    assert!(!run.is_open());
    let log = log(&run, td.path());
    assert!(
        log.iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened { reasons, .. }
                if reasons.iter().any(|reason| reason.origin == Some(Origin::Env { name: name.clone() }))
        )),
        "{log:?}"
    );
}

/// AL-L2: a spawned sub-plan was judged by its args alone: the values of
/// the environment variables its command nodes are handed by name
/// (`env_pass`) were never judged at admission, so a sub-plan whose node
/// is handed a variable naming a restricted folder was admitted Open. Its
/// environment values are judged with it, and recorded as digests.
#[test]
fn a_spawned_subplans_env_pass_values_are_judged() {
    let _env = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let name = format!("BLUT_SPAWN_TEST_DATA_{}", uuid::Uuid::new_v4().simple());
    // SAFETY: TEST_ENV_LOCK serializes env mutation; removed below.
    unsafe { std::env::set_var(&name, "/srv/ward/b") };
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let (_, run) = launched(
        judge,
        td.path(),
        "spawn-env",
        LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })])),
        None,
    );
    let admitted = run.admit_spawn(&plan(vec![json!({ "env_pass": [name.clone()] })]));
    // SAFETY: as above.
    unsafe { std::env::remove_var(&name) };
    admitted.unwrap();
    assert!(!run.is_open(), "the value names a restricted folder");
    let log = log(&run, td.path());
    assert!(
        log.iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened { cause: Cause::Spawn { seq: 1 }, reasons, .. }
                if reasons.iter().any(|reason| reason.origin == Some(Origin::Env { name: name.clone() }))
        )),
        "{log:?}"
    );
    let spawn = &record::read_runtime_inputs(&td.path().join("spawn-env")).unwrap()[0].2;
    let env = spawn
        .inputs
        .iter()
        .find(|entry| entry.origin == Origin::Env { name: name.clone() })
        .expect("the environment value is recorded");
    assert_eq!(env.value, serde_json::Value::Null, "as its digest only");
    assert!(env.digest.is_some());
}

/// AL-L2, second half (closed before this round, pinned here): a node whose
/// args an optimizer rewrote to hand it one more variable by name is judged
/// with that variable's value as it starts.
#[test]
fn a_delta_that_adds_an_env_pass_name_is_judged() {
    let _env = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let name = format!("BLUT_DELTA_TEST_DATA_{}", uuid::Uuid::new_v4().simple());
    // SAFETY: TEST_ENV_LOCK serializes env mutation; removed below.
    unsafe { std::env::set_var(&name, "/srv/ward/c") };
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    judge.restrict("/srv/ward");
    let launch = json!({ "lr": 1 });
    let (_, run) = launched(
        judge,
        td.path(),
        "delta-env",
        LaunchInputs::of_plan(&plan(vec![launch])),
        None,
    );
    let gated = run.gate_node("0", &json!({ "lr": 1, "env_pass": [name.clone()] }));
    // SAFETY: as above.
    unsafe { std::env::remove_var(&name) };
    assert_eq!(gated.unwrap(), None);
    assert!(!run.is_open());
}

/// AL-L5, AL-L6: a restriction that committed while a launch waited
/// between its judgement and its record revoked the launch at record time,
/// printed Restricted, and returned the receipt all the same, so a k8s
/// launch went on to create its plan in the cluster and a `--require-open`
/// launch (the GUI's) ran Restricted. A launch admitted only because it was
/// Open is refused when its record no longer is: nothing more of it is
/// written and nothing runs. A launch that asked for neither runs on,
/// Restricted.
#[test]
fn a_launch_admitted_open_is_refused_when_its_record_is_not() {
    use crate::config::launcher::LaunchTarget;
    let td = tempfile::tempdir().unwrap();
    let args = json!({ "data": "/srv/site/rec.edf" });
    let judged_in = |judge: &Arc<RuleJudge>, id: &str| {
        JudgedLaunch::judge_by(
            judge.clone(),
            id,
            &td.path().join(id),
            &Tenant::default(),
            LaunchInputs::of_plan(&plan(vec![args.clone()])),
            None,
            &[],
        )
    };
    let index = crate::lineage_db::LineageDb::empty().unwrap();
    let restrict = |judge: &Arc<RuleJudge>| {
        judge.restrict("/srv/site");
        judge.bump_epoch();
    };
    for target in [LaunchTarget::K8s, LaunchTarget::Slurm, LaunchTarget::Cloud] {
        let judge = RuleJudge::new();
        let id = format!("placed-{}", target.as_str());
        let mut judged = judged_in(&judge, &id);
        judged.require_placeable(target, "'r'").unwrap();
        restrict(&judge);
        let refused = judged.record_in(&index).unwrap_err().to_string();
        assert!(
            refused.contains(&format!("--launcher {} cannot place 'r'", target.as_str()))
                && refused.contains("Nothing ran"),
            "{target:?}: {refused}"
        );
        assert_eq!(
            record::effective_in(&td.path().join(&id)).unwrap(),
            VerdictWord::Restricted
        );
    }
    let judge = RuleJudge::new();
    let mut judged = judged_in(&judge, "required");
    judged.require_open(true, "'r'").unwrap();
    restrict(&judge);
    let refused = judged.record_in(&index).unwrap_err().to_string();
    assert!(
        refused.starts_with("'r': --require-open refuses")
            && refused
                .contains("custody: restricted (restricted-record; blut export why required)"),
        "{refused}"
    );
    // Neither asked for: it runs on, Restricted.
    let judge = RuleJudge::new();
    let mut judged = judged_in(&judge, "local");
    judged.require_open(false, "'r'").unwrap();
    judged
        .require_placeable(LaunchTarget::Local, "'r'")
        .unwrap();
    restrict(&judge);
    judged.record_in(&index).unwrap();
    assert!(!judged.run_custody().is_open());
}

/// AL-L7: a resume judged only the resumed plan, and its gates started from
/// that alone: what the job's record holds beyond the plan (its launch
/// options, HPO space, marker, spawns and deltas) was never judged again,
/// though a restriction committed since. The resume judges everything the
/// job recorded with the resumed plan, and its gates start from all of it.
#[test]
fn a_resume_judges_what_the_job_recorded_again() {
    let td = tempfile::tempdir().unwrap();
    let node = json!({ "lr": 1 });
    let inputs = || {
        let mut inputs = LaunchInputs::of_plan(&plan(vec![node.clone()]));
        inputs.push(Origin::LaunchOptions, json!({ "data_root": "/srv/opts" }));
        inputs
    };
    let resume = |judge: &Arc<RuleJudge>, id: &str| {
        RunCustody::resume_by(
            judge.clone(),
            id,
            &td.path().join(id),
            &Tenant::default(),
            &plan(vec![node.clone()]),
            &[],
            LaunchInputs::default(),
        )
        .unwrap()
    };
    // Restricted since the launch: the resume is Restricted.
    let judge = RuleJudge::new();
    let (_, launched_run) = launched(judge.clone(), td.path(), "since", inputs(), None);
    assert!(launched_run.is_open());
    judge.restrict("/srv/opts");
    judge.bump_epoch();
    let (verdict, run) = resume(&judge, "since");
    assert!(
        verdict
            .reasons()
            .iter()
            .any(|reason| reason.origin == Some(Origin::LaunchOptions)),
        "{verdict:?}"
    );
    assert!(!run.is_open());
    // Restricted while the resumed run runs: its gates judge the launch
    // options again.
    let judge = RuleJudge::new();
    launched(judge.clone(), td.path(), "during", inputs(), None);
    let (verdict, run) = resume(&judge, "during");
    assert_eq!(verdict, Verdict::Open);
    judge.restrict("/srv/opts");
    judge.bump_epoch();
    assert_eq!(run.gate_node("0", &node).unwrap(), None);
    assert!(!run.is_open());
}

/// AL-L8: the node-start gate read the registry's epoch before it judged
/// the node, and added what it judged without asking again, so a
/// restriction that committed while the node was judged (here, of one of
/// the launch's options) let the node start Open, and no later gate judged
/// the options again. The gate asks again as it commits, and judges
/// everything again when the epoch moved.
#[test]
fn a_restriction_that_commits_while_a_node_is_judged_is_seen_before_it_starts() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let mut inputs = LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })]));
    inputs.push(Origin::LaunchOptions, json!({ "data_root": "/srv/opts" }));
    let (_, run) = launched(judge.clone(), td.path(), "racing", inputs, None);
    assert!(run.is_open());
    judge.restrict_while_judging("/srv/opts");
    assert_eq!(run.gate_node("0", &json!({ "lr": 2 })).unwrap(), None);
    assert!(!run.is_open());
    let log = log(&run, td.path());
    assert!(
        log.iter().any(|entry| matches!(
            entry,
            LogEntry::Tightened { reasons, .. }
                if reasons.iter().any(|reason| reason.origin == Some(Origin::LaunchOptions))
        )),
        "{log:?}"
    );
}

/// AL-L10: a resume judged what the job recorded with the record's bases
/// as well as its own, but its gates kept only the resume's bases: once the
/// registry moved, a node gate judged everything again where the resume
/// runs only, so a relative path the launch resolved in its own folder
/// (here a node's `cwd`), restricted while the resumed run ran, was not
/// found and the job stayed Open. The gates judge what the job recorded
/// with the record's bases too.
#[test]
fn a_resumed_run_judges_what_the_job_recorded_with_the_records_bases() {
    let td = tempfile::tempdir().unwrap();
    let root = td.path().canonicalize().unwrap();
    let first = root.join("first");
    let second = root.join("second");
    std::fs::create_dir_all(first.join("site")).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    std::fs::write(first.join("site/rec.edf"), b"eeg").unwrap();
    let judge = RuleJudge::new();
    let launched_plan = plan(vec![json!({
        "cwd": first.display().to_string(),
        "data": "site/rec.edf",
    })]);
    let (_, launched_run) = launched(
        judge.clone(),
        &root,
        "moved",
        LaunchInputs::of_plan(&launched_plan),
        Some(&launched_plan),
    );
    assert!(launched_run.is_open());
    // Resumed with its nodes in another folder.
    let node = json!({ "cwd": second.display().to_string(), "lr": 1 });
    let (verdict, run) = RunCustody::resume_by(
        judge.clone(),
        "moved",
        &root.join("moved"),
        &Tenant::default(),
        &plan(vec![node.clone()]),
        &[],
        LaunchInputs::default(),
    )
    .unwrap();
    assert_eq!(verdict, Verdict::Open);
    // The launch's folder is restricted while the resumed run runs.
    judge.restrict(first.join("site").display().to_string());
    judge.bump_epoch();
    assert_eq!(run.gate_node("0", &node).unwrap(), None);
    assert!(!run.is_open());
    assert!(
        log(&run, &root)
            .iter()
            .any(|entry| matches!(entry, LogEntry::Tightened { .. })),
        "the gate tightened the job"
    );
}

/// AL-L11: a resume judged the environment values the job recorded by
/// name, as the stage environment holds them now, and never compared them
/// with the digests recorded: a variable unset or changed since meant the
/// value the job was judged with (and the reads it named) was not judged
/// again, and the resume could be Open. A value the stage environment does
/// not hold now with its recorded digest makes the resume Restricted
/// (`drifted`, naming the variable).
#[test]
fn a_resume_whose_recorded_environment_value_drifted_is_restricted() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let node = json!({ "env_pass": ["L11_DATA"] });
    let launch_plan = plan(vec![node.clone()]);
    let env = |value: &str| vec![("L11_DATA".to_string(), value.to_string())];
    let judged = JudgedLaunch::judge_by(
        judge.clone(),
        "drift",
        &td.path().join("drift"),
        &Tenant::default(),
        LaunchInputs::of_plan(&launch_plan),
        Some(&launch_plan),
        &env("/srv/l11/a"),
    );
    assert_eq!(judged.verdict(), &Verdict::Open);
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let resume = |run_env: &[(String, String)]| {
        RunCustody::resume_by(
            judge.clone(),
            "drift",
            &td.path().join("drift"),
            &Tenant::default(),
            &plan(vec![node.clone()]),
            run_env,
            LaunchInputs::default(),
        )
        .unwrap()
        .0
    };
    let drifted = |verdict: &Verdict| {
        verdict.reasons().iter().any(|reason| {
            reason.code == ReasonCode::Drifted
                && reason.origin
                    == Some(Origin::Env {
                        name: "L11_DATA".into(),
                    })
        })
    };
    // The same value: Open.
    assert_eq!(resume(&env("/srv/l11/a")), Verdict::Open);
    // A changed value: the recorded one cannot be judged again.
    let changed = resume(&env("/srv/l11/b"));
    assert!(drifted(&changed), "{changed:?}");
    // An unset one neither.
    let unset = resume(&[]);
    assert!(drifted(&unset), "{unset:?}");
}

/// G11: a resumed trial job is handed the trial's scratch again, so the
/// trial's other jobs (the resume's `options`) are judged with it: one not
/// Open makes the resume Restricted.
#[test]
fn a_resume_is_judged_with_what_it_is_handed_beside_its_plan() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let node = json!({ "lr": 1 });
    launched(
        judge.clone(),
        td.path(),
        "trial-job",
        LaunchInputs::of_plan(&plan(vec![node.clone()])),
        None,
    );
    judge.restrict("20270101-000000-000000001");
    let resume = |trial_jobs: serde_json::Value| {
        let mut options = LaunchInputs::default();
        options.add_launch_options(json!({ "run_facts": { "trial_jobs": trial_jobs } }));
        RunCustody::resume_by(
            judge.clone(),
            "trial-job",
            &td.path().join("trial-job"),
            &Tenant::default(),
            &plan(vec![node.clone()]),
            &[],
            options,
        )
        .unwrap()
        .0
    };
    assert_eq!(resume(json!(["20270101-000000-000000002"])), Verdict::Open);
    let restricted = resume(json!(["20270101-000000-000000001"]));
    assert!(
        restricted
            .reasons()
            .iter()
            .any(|reason| reason.origin == Some(Origin::LaunchOptions)),
        "{restricted:?}"
    );
}

/// LAUNCH-1, CACHE-1: what sends a job's bytes off this machine asked
/// `is_open` alone, which reads the job's log and never the registry: a
/// restriction that committed while a dispatch waited for a peer (or a
/// sweep that never ran) left the job Open there. `check_before_leaving`
/// settles the restriction epoch first: a job no longer Open is revoked,
/// and nothing of it leaves.
#[test]
fn a_check_before_leaving_settles_a_restriction_the_log_never_saw() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let mut inputs = LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })]));
    inputs.push(
        Origin::LaunchOptions,
        json!({ "data": "/srv/site/rec.edf" }),
    );
    let (_, run) = launched(judge.clone(), td.path(), "leaving", inputs, None);
    assert!(
        run.check_before_leaving(),
        "Open, and the epoch has not moved"
    );

    // A restriction with no epoch (no registry change) is not seen.
    judge.restrict("/srv/site");
    assert!(run.check_before_leaving());

    // The registry moves. The log has no word of it, so `is_open` still
    // says Open; the check before leaving judges the job again.
    judge.bump_epoch();
    assert!(run.is_open(), "the log alone has not seen the restriction");
    assert!(!run.check_before_leaving());
    assert!(!run.is_open(), "revoked");
    let log = log(&run, td.path());
    assert!(
        log.iter()
            .any(|entry| matches!(entry, LogEntry::Revoked { epoch: 2, .. })),
        "{log:?}"
    );

    // An epoch that moved for another record leaves the job Open.
    let judge = RuleJudge::new();
    let mut inputs = LaunchInputs::of_plan(&plan(vec![json!({ "lr": 1 })]));
    inputs.push(
        Origin::LaunchOptions,
        json!({ "data": "/srv/open/rec.edf" }),
    );
    let (_, run) = launched(judge.clone(), td.path(), "unrelated", inputs, None);
    judge.restrict("/srv/site");
    judge.bump_epoch();
    assert!(run.check_before_leaving());
    assert!(run.is_open());
}

/// A node another host sends runs its command in its `cwd`, so a relative
/// path it names is read there: the host resolves it against that folder
/// too, as a launch's own nodes are, not only against `node-exec`'s own
/// folder and the node's job directory. A restricted file the node names
/// relative to its `cwd` makes it Restricted.
#[test]
fn a_remote_node_is_judged_in_its_own_cwd() {
    let td = tempfile::tempdir().unwrap();
    let cwd = td.path().canonicalize().unwrap().join("work");
    std::fs::create_dir_all(cwd.join("ward")).unwrap();
    std::fs::write(cwd.join("ward/rec.edf"), b"x").unwrap();
    let scope = JobScope {
        job_id: "remote.n0".into(),
        job_dir: td.path().join("jobs/remote.n0"),
    };
    let judge = RuleJudge::new();
    judge.restrict(cwd.join("ward").to_string_lossy().into_owned());
    let args = json!({
        "node_id": "n",
        "argv": ["cat", "ward/rec.edf"],
        "cwd": cwd.to_string_lossy(),
    });
    let verdict = judge_remote_node(&*judge, "command", &args, &Tenant::default(), &scope);
    assert!(
        verdict
            .reasons()
            .iter()
            .any(|reason| reason.code == ReasonCode::RestrictedRecord),
        "{verdict:?}"
    );
    // The same node naming an open file there is Open.
    let args = json!({
        "node_id": "n",
        "argv": ["cat", "notes.txt"],
        "cwd": cwd.to_string_lossy(),
    });
    std::fs::write(cwd.join("notes.txt"), b"x").unwrap();
    let verdict = judge_remote_node(&*judge, "command", &args, &Tenant::default(), &scope);
    assert_eq!(verdict, Verdict::Open);
}

/// LAUNCH-2, LAUNCH-3: a host judged another host's node (or a file its
/// command line names) once, then sent its output back with no judgement
/// again. A `HostJudged` judges again before each send when the epoch
/// moved since, and once not Open stays so.
#[test]
fn a_host_judgement_is_judged_again_when_the_registry_moves() {
    let td = tempfile::tempdir().unwrap();
    let scope = JobScope {
        job_id: "remote".into(),
        job_dir: td.path().join("remote"),
    };
    let args = json!({ "data": "/srv/site/rec.edf" });

    // A restriction that commits as the first judgement ends.
    let judge = RuleJudge::new();
    judge.restrict_while_judging("/srv/site");
    let judged = HostJudged::remote_node(judge.clone(), "n", &args, &Tenant::default(), &scope);
    assert_eq!(judged.verdict(), Verdict::Open, "the judge saw it open");
    assert!(!judged.check_before_leaving(), "judged again: restricted");
    assert!(matches!(judged.verdict(), Verdict::Restricted(_)));

    // An epoch that does not move is not judged again.
    let judge = RuleJudge::new();
    let judged = HostJudged::remote_node(judge.clone(), "n", &args, &Tenant::default(), &scope);
    let seen = judge.judged().len();
    judge.restrict("/srv/site");
    assert!(judged.check_before_leaving());
    assert_eq!(judge.judged().len(), seen, "nothing judged again");
    // It moves for another record: judged again, still Open.
    judge.bump_epoch();
    let unrelated = HostJudged::remote_node(
        judge.clone(),
        "n",
        &json!({ "data": "/srv/open/rec.edf" }),
        &Tenant::default(),
        &scope,
    );
    judge.bump_epoch();
    assert!(unrelated.check_before_leaving());
    // And once restricted it stays so, whatever the epoch does next.
    assert!(!judged.check_before_leaving());
    judge.bump_epoch();
    assert!(!judged.check_before_leaving());

    // A launch option is judged as a read of what it names.
    let judge = RuleJudge::new();
    let open = HostJudged::launch_option(
        judge.clone(),
        &json!("/srv/open/in.txt"),
        &Tenant::default(),
        &scope,
    );
    assert_eq!(open.verdict(), Verdict::Open);
    assert!(
        judge
            .judged()
            .iter()
            .any(|(origin, value)| *origin == Origin::LaunchOptions
                && *value == json!("/srv/open/in.txt"))
    );
    judge.restrict("/srv/site");
    let restricted = HostJudged::launch_option(
        judge.clone(),
        &json!("/srv/site/in.txt"),
        &Tenant::default(),
        &scope,
    );
    assert!(matches!(restricted.verdict(), Verdict::Restricted(_)));
    assert!(!restricted.check_before_leaving());
}

/// CACHE-1: `connector_store` and every dispatch asked whether a stage may
/// leave by the job's log alone, never the registry. Asked right before a
/// send, a recorded custody is settled at the restriction epoch first.
#[test]
fn a_stage_asked_right_before_it_sends_sees_a_restriction_the_log_never_saw() {
    let td = tempfile::tempdir().unwrap();
    let judge = RuleJudge::new();
    let run = |id: &str| {
        let mut inputs = LaunchInputs::default();
        inputs.push(
            Origin::LaunchOptions,
            json!({ "data": "/srv/site/rec.edf" }),
        );
        launched(judge.clone(), td.path(), id, inputs, None).1
    };
    let tenant = Tenant::default();
    let custody = crate::framework::stage::LaunchCustody::recorded(run("asks"));
    let mut ctx = crate::framework::stage::StageContext::for_test(
        td.path().join("in-stage"),
        td.path().join("in-stage").join("stage"),
    );
    ctx.custody = crate::framework::stage::LaunchCustody::recorded(run("in-stage"));
    assert!(custody.allows_leaving_now(&tenant));
    assert!(ctx.may_leave_box());

    judge.restrict("/srv/site");
    judge.bump_epoch();
    assert!(custody.allows_off_box(&tenant), "the log alone says Open");
    assert!(!custody.allows_leaving_now(&tenant));
    assert!(!custody.allows_off_box(&tenant), "revoked");
    // As `connector_store` asks before its put.
    assert!(
        ctx.custody.allows_off_box(&tenant),
        "the log alone says Open"
    );
    assert!(!ctx.may_leave_box());
}
