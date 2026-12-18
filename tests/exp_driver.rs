// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-driver (BLUT 0.4): `blut exp trial run`, the trial driver
//! (docs/EXPERIMENTS.md §9 "EX-driver"). Only the public API and `run_from`
//! are used.
//!
//! Each test makes the project of tests/fixtures/exp_preflight/digits (stdlib
//! scripts, an empty virtual environment), registers a script arm through
//! `exp arm new` (which runs its preflight for real), queues trials by
//! appending `trial_queued` lines (`exp submit` is EX-submit's), and drives
//! them in the foreground. Jobs run on the CPU, without containment and
//! without broker.toml. Wall-clock times are never asserted.

#![cfg(unix)]
// The environment lock must span the awaited commands: they read it.
#![allow(clippy::await_holding_lock)]

#[path = "fixtures/exp_preflight/sandbox.rs"]
mod sandbox;

use blut::exp::arms::{self, ArmContext, ResolveOptions};
use blut::exp::champion::Sources;
use blut::exp::ledger::ExpLedger;
use blut::framework::Registry;
use blut_types::experiment::{
    ArmCreated, ChampionChanged, ChampionRef, ChangeCause, ExpRecord, ExperimentState, StateChange,
    TrialEnded, TrialOutcome, TrialPurpose, TrialQueued, TrialRefusal, TrialRole, TrialStarted,
};
use sandbox::{Sandbox, blut};

const EXP: &str = "digits";

/// `exp init`, then `exp arm new conv --script train_v2.py` (preflight
/// passes). Returns conv's `arm_created` line.
async fn with_arm(sb: &Sandbox) -> ArmCreated {
    with_arm_using(sb, "train_v2.py", "score.py:score").await
}

/// [`with_arm`] with conv trained by `script` and the suite scoring with
/// `score`.
async fn with_arm_using(sb: &Sandbox, script: &str, score: &str) -> ArmCreated {
    sb.init(EXP, "train.py", score).await;
    let (code, error) = blut(&[
        "exp",
        "arm",
        "new",
        EXP,
        "conv",
        "--hypothesis",
        "a wider layer helps",
        "--from",
        "defaults",
        "--script",
        script,
        "--seeds",
        "1",
    ])
    .await;
    assert_eq!(code, 0, "exp arm new: {error}");
    // `exp submit` (EX-submit) registers an arm at its first enqueue; here
    // the test does.
    let dir = sb.project().join("experiments").join(EXP);
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let sources = Sources::from_env().unwrap();
    let read = sources.ledger().read().unwrap();
    let ctx = ArmContext::new(spec, dir, read, sources);
    let (arm, resolved) =
        arms::resolve_named(&Registry::new(), &ctx, "conv", &ResolveOptions::new()).unwrap();
    let text = std::fs::read(blut::exp::spec::arm_path(&ctx.dir, "conv").unwrap()).unwrap();
    let created = arms::created_record(&ctx, &arm, &resolved, &arms::sha256_hex(&text), 10)
        .unwrap()
        .expect("a first revision");
    append(sb, created.clone());
    created
}

fn append(sb: &Sandbox, record: impl Into<ExpRecord>) {
    ExpLedger::at(sb.ledger()).append(&record.into()).unwrap();
}

/// Queue seed 0 of `arm` (fingerprint `fp`) for `purpose`; its trial id.
fn queue(sb: &Sandbox, arm: &ArmCreated, purpose: TrialPurpose) -> String {
    let queued = TrialQueued::new(&arm.tenant, EXP, arm.at_unix + 1, &arm.arm, 0, 0, purpose)
        .with_config_fingerprint(arm.config_fingerprint.clone());
    let id = queued.trial_id.clone();
    append(sb, queued);
    id
}

/// `exp trial run digits <trial> --foreground`.
async fn run(trial: &str) -> (i32, String) {
    blut(&["exp", "trial", "run", EXP, trial, "--foreground"]).await
}

fn kinds(sb: &Sandbox, since: usize) -> Vec<String> {
    sb.records()
        .iter()
        .skip(since)
        .map(|r| r.kind_name().to_string())
        .collect()
}

/// Queue champion-0's bootstrap trial (seed 0 of a copy of conv).
fn queue_bootstrap(sb: &Sandbox, conv: &ArmCreated) -> String {
    let mut zero = conv.clone();
    zero.arm = "champion-0".to_string();
    zero.control = true;
    append(sb, zero.clone());
    queue(sb, &zero, TrialPurpose::ChampionBootstrap)
}

/// The ends of `trial`'s jobs, in order.
fn ends_of(sb: &Sandbox, trial: &str) -> Vec<TrialEnded> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialEnded(e) if e.trial_id == trial => Some(e),
            _ => None,
        })
        .collect()
}

/// The first champion's trial trains once, under the trial ticket, and
/// registers its checkpoint (the experiment claims its model name first);
/// then one eval job scores it. The eval job has a `trial.json` naming its
/// subject and wrote no run-ledger line; the train job did. A second run of
/// the driver starts nothing: every phase is on record.
#[tokio::test]
async fn a_bootstrap_trial_trains_once_then_runs_one_eval_job() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue_bootstrap(&sb, &conv);
    let run_ledger = sb.path().join("data/run-ledger.jsonl");

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");

    let ends = ends_of(&sb, &trial);
    assert_eq!(ends.len(), 2, "a train and an eval job: {ends:#?}");
    assert_eq!(ends[0].role, TrialRole::Train);
    assert_eq!(ends[0].outcome, TrialOutcome::Completed, "{:#?}", ends[0]);
    assert_eq!(ends[1].role, TrialRole::Eval);
    let records = sb.records();
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ModelClaimed(m) if m.experiment == EXP)),
        "the bootstrap claimed the model name"
    );
    let started: Vec<_> = records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialStarted(s) if s.trial_id == trial => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(started.len(), 2);
    assert!(started.iter().all(|s| s.attempt == 1));

    let train_job = sb.path().join("jobs").join(&ends[0].job_id);
    let train = blut::exp::marker::read_trial_marker(&train_job)
        .unwrap()
        .expect("the train job's trial.json");
    assert_eq!(train.purpose, TrialPurpose::ChampionBootstrap);
    let eval_job = sb.path().join("jobs").join(&ends[1].job_id);
    let eval = blut::exp::marker::read_trial_marker(&eval_job)
        .unwrap()
        .expect("the eval job's trial.json");
    assert_eq!(eval.role, TrialRole::Eval);
    assert!(eval.subject.is_some(), "the driver named what it scored");
    let runs = std::fs::read_to_string(&run_ledger).unwrap_or_default();
    assert!(
        !runs.contains(&ends[1].job_id),
        "the eval job wrote a run-ledger line"
    );
    assert!(runs.contains(&ends[0].job_id), "the train job wrote none");

    // Driving it again resumes by phase: nothing is left to run.
    let before = sb.records().len();
    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let new = kinds(&sb, before);
    assert!(
        !new.iter().any(|k| k == "trial_started"),
        "a finished trial ran again: {new:?}"
    );
}

/// The whole first-champion flow: the eval job's scorecard is recorded and
/// named on its end, and the champion is that model.
#[tokio::test]
async fn a_bootstrap_trial_scores_and_sets_the_first_champion() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue_bootstrap(&sb, &conv);
    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let ends = ends_of(&sb, &trial);
    assert_eq!(ends.len(), 2, "{ends:#?}");
    assert_eq!(ends[1].outcome, TrialOutcome::Completed, "{:#?}", ends[1]);
    let card = ends[1]
        .scorecard_id
        .clone()
        .expect("the eval end names its scorecard");
    let records = sb.records();
    assert!(
        records
            .iter()
            .any(|r| matches!(r, ExpRecord::ScorecardRecorded(s) if s.scorecard_id == card))
    );
    let moved: Vec<_> = records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::ChampionChanged(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(moved.len(), 1, "one first champion");
}

/// A trial whose driver is held by another process exits 0 and records
/// nothing.
#[tokio::test]
async fn a_held_trial_lock_exits_zero_and_records_nothing() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    let dir = sb.path().join("exp").join(EXP).join("trials");
    std::fs::create_dir_all(&dir).unwrap();
    let file = std::fs::File::create(dir.join(format!("{trial}.lock"))).unwrap();
    // flock(2) locks are per open file description: a second open in this
    // process is refused like another process would be.
    let held = file.try_lock();
    assert!(held.is_ok(), "{held:?}");
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    assert_eq!(kinds(&sb, before), Vec::<String>::new());
    drop(file);
}

/// A paused experiment starts nothing and refuses nothing: the trial waits.
#[tokio::test]
async fn a_paused_experiment_starts_no_job() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    append(
        &sb,
        ExperimentState::new(
            &conv.tenant,
            EXP,
            conv.at_unix + 2,
            StateChange::Paused,
            "tester",
        ),
    );
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let new = kinds(&sb, before);
    assert!(
        !new.iter()
            .any(|k| k == "trial_started" || k == "trial_refused"),
        "{new:?}"
    );
}

/// A champion moved outside `blut exp` refuses the trial before it starts:
/// no job, no attempt.
#[tokio::test]
async fn an_external_champion_refuses_the_trial() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    append(
        &sb,
        ChampionChanged::new(
            &conv.tenant,
            EXP,
            conv.at_unix + 2,
            EXP,
            ChangeCause::External,
            ChampionRef::new("sha256:0000"),
            1,
        ),
    );
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let records = sb.records();
    let new = &records[before..];
    assert!(
        !new.iter().any(|r| r.kind_name() == "trial_started"),
        "a job started"
    );
    let refused = new
        .iter()
        .find_map(|r| match r {
            ExpRecord::TrialRefused(r) if r.trial_id == trial => Some(r.reason.clone()),
            _ => None,
        })
        .expect("a trial_refused line");
    assert_eq!(refused, TrialRefusal::ChampionExternal);
}

/// A champion-0 control seed with no champion yet and no bootstrap trial
/// is refused `champion_missing`.
#[tokio::test]
async fn a_control_seed_of_champion_zero_needs_a_champion() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let mut zero = conv.clone();
    zero.arm = "champion-0".to_string();
    zero.control = true;
    append(&sb, zero.clone());
    let trial = queue(&sb, &zero, TrialPurpose::Control);

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let refused = sb
        .records()
        .into_iter()
        .find_map(|r| match r {
            ExpRecord::TrialRefused(r) if r.trial_id == trial => Some(r.reason),
            _ => None,
        })
        .expect("a trial_refused line");
    assert_eq!(refused, TrialRefusal::ChampionMissing);
}

/// A trial nobody queued is an error: the unit exits non-zero.
#[tokio::test]
async fn an_unknown_trial_is_an_error() {
    let sb = Sandbox::new();
    let _conv = with_arm(&sb).await;
    let (code, error) = run("digits.nope.s0").await;
    assert_ne!(code, 0);
    assert!(error.contains("no trial"), "{error}");
}

/// A GPU budget that is spent refuses the trial `budget` before any job
/// starts: no `trial_started`, so no attempt.
#[tokio::test]
async fn a_spent_budget_refuses_the_trial() {
    let sb = Sandbox::new();
    let conv = with_arm(&sb).await;
    let trial = queue(&sb, &conv, TrialPurpose::Challenger);
    // The newest declaration is the one whose budget counts: zero GPU hours.
    let mut declared = sb
        .records()
        .into_iter()
        .rev()
        .find_map(|r| match r {
            ExpRecord::ExperimentDeclared(d) if d.experiment == EXP => Some(d),
            _ => None,
        })
        .expect("a declaration");
    declared.budget.gpu_hours = Some(0.0);
    declared.at_unix += 1;
    append(&sb, declared);
    let before = sb.records().len();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let records = sb.records();
    let new = &records[before..];
    assert!(
        !new.iter().any(|r| r.kind_name() == "trial_started"),
        "a job started"
    );
    let refused = new
        .iter()
        .find_map(|r| match r {
            ExpRecord::TrialRefused(r) if r.trial_id == trial => Some(r.reason.clone()),
            _ => None,
        })
        .expect("a trial_refused line");
    assert!(
        matches!(
            refused,
            TrialRefusal::Budget {
                remaining_gpu_ms: 0,
                ..
            }
        ),
        "{refused:?}"
    );
}

// ── a driver killed mid-phase ───────────────────────────────────────

const CHILD_ARGS_ENV: &str = "BLUT_EXP_DRIVER_TEST_CLI_ARGS";

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`.
/// A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    if let Err(error) = runtime.block_on(blut::cli::run_from(Registry::new(), args)) {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// `exp trial run digits <trial> --foreground` in a child process, which
/// inherits the sandbox's environment and folder. Its output goes to
/// `child.log` in the sandbox.
fn spawn_driver(sb: &Sandbox, trial: &str) -> std::process::Child {
    let argv = ["blut", "exp", "trial", "run", EXP, trial, "--foreground"];
    let log = std::fs::File::create(sb.path().join("child.log")).unwrap();
    std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .unwrap()
}

/// Wait up to three minutes for `ok`.
fn wait_for(sb: &Sandbox, what: &str, mut ok: impl FnMut() -> bool) {
    let end = std::time::Instant::now() + std::time::Duration::from_secs(180);
    while !ok() {
        let log = std::fs::read_to_string(sb.path().join("child.log")).unwrap_or_default();
        assert!(
            std::time::Instant::now() < end,
            "timed out waiting for {what}; the driver said:\n{log}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// The jobs `trial` started in `role`, in order.
fn started_of(sb: &Sandbox, trial: &str, role: TrialRole) -> Vec<TrialStarted> {
    sb.records()
        .into_iter()
        .filter_map(|r| match r {
            ExpRecord::TrialStarted(s) if s.trial_id == trial && s.role == role => Some(s),
            _ => None,
        })
        .collect()
}

/// A Python string literal of `path`.
fn py_path(path: &std::path::Path) -> String {
    serde_json::to_string(path.to_str().unwrap()).unwrap()
}

/// Python that, when `hold` exists, removes it and sleeps for good: the
/// first job to get there hangs, every later one goes on.
fn hold_block(hold: &std::path::Path, indent: &str) -> String {
    format!(
        "{indent}import time as _time\n\
         {indent}_hold = Path({})\n\
         {indent}if _hold.exists():\n\
         {indent}    _hold.unlink()\n\
         {indent}    while True:\n\
         {indent}        _time.sleep(1)\n",
        py_path(hold)
    )
}

/// `train_hold.py`: `train.py`, hanging once at `hold`.
fn write_train_hold(sb: &Sandbox, hold: &std::path::Path) {
    let text = std::fs::read_to_string(sb.project().join("train.py")).unwrap();
    let at = "    a = p.parse_args()\n";
    assert!(text.contains(at));
    let text = text.replace(at, &format!("{at}{}", hold_block(hold, "    ")));
    std::fs::write(sb.project().join("train_hold.py"), text).unwrap();
}

/// `score_hold.py`: `score.py`, hanging once at `hold`.
fn write_score_hold(sb: &Sandbox, hold: &std::path::Path) {
    let text = std::fs::read_to_string(sb.project().join("score.py")).unwrap();
    let at = "    rows = Path(\"data/test.txt\").read_text().split()\n";
    assert!(text.contains(at));
    let text = text.replace(at, &format!("{}{at}", hold_block(hold, "    ")));
    std::fs::write(sb.project().join("score_hold.py"), text).unwrap();
}

/// A `systemctl` that logs its arguments to `systemctl.log` and shows every
/// unit asked about as an active unit of the job named in `shim-job`, until
/// a `stop`.
fn install_systemctl_shim(sb: &Sandbox) {
    use std::os::unix::fs::PermissionsExt;
    let dir = sb.path();
    let shim = dir.join("systemctl-shim");
    let body = format!(
        "#!/bin/sh\n\
         dir='{}'\n\
         echo \"$*\" >> \"$dir/systemctl.log\"\n\
         case \" $* \" in\n\
         *' show '*)\n\
         \x20 [ -e \"$dir/units-stopped\" ] && exit 0\n\
         \x20 job=$(cat \"$dir/shim-job\" 2>/dev/null)\n\
         \x20 for a in \"$@\"; do case \"$a\" in *.service) \
         printf 'Id=%s\\nActiveState=active\\nDescription=blut job %s\\n\\n' \"$a\" \"$job\";; \
         esac; done ;;\n\
         *' stop '*) : > \"$dir/units-stopped\" ;;\n\
         esac\n\
         exit 0\n",
        dir.display()
    );
    std::fs::write(&shim, body).unwrap();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    // SAFETY: the sandbox holds ENV_LOCK and restores BLUT_SYSTEMCTL.
    unsafe { std::env::set_var("BLUT_SYSTEMCTL", &shim) };
}

/// The processes whose command line names a path under `root`: what the
/// jobs of a sandbox run.
fn processes_under(root: &std::path::Path) -> Vec<i32> {
    let root = root.to_string_lossy().into_owned();
    let me = std::process::id() as i32;
    std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok())
        .filter(|pid| *pid != me)
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/cmdline"))
                .is_ok_and(|cmd| String::from_utf8_lossy(&cmd).contains(&root))
        })
        .collect()
}

/// Kills, when dropped, the child driver and every process of the sandbox
/// at `root` that is left: a job a killed driver orphaned outlives it when
/// it runs without containment (`BLUT_NO_CONTAIN`).
struct Reaper {
    root: std::path::PathBuf,
    child: Option<std::process::Child>,
}

impl Drop for Reaper {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
        for pid in processes_under(&self.root) {
            let _ = nix::sys::signal::kill(
                nix::unistd::Pid::from_raw(pid),
                nix::sys::signal::Signal::SIGKILL,
            );
        }
    }
}

/// Run `trial` in a child driver until its first `role` job hangs at
/// `hold`, then SIGKILL the driver. The hung job's id.
fn kill_driver_in(
    sb: &Sandbox,
    reaper: &mut Reaper,
    trial: &str,
    role: TrialRole,
    hold: &std::path::Path,
) -> String {
    std::fs::write(hold, "").unwrap();
    reaper.child = Some(spawn_driver(sb, trial));
    wait_for(sb, "the job to hang", || {
        !hold.exists() && !started_of(sb, trial, role).is_empty()
    });
    let job = started_of(sb, trial, role)[0].job_id.clone();
    let mut child = reaper.child.take().unwrap();
    child.kill().unwrap();
    child.wait().unwrap();
    job
}

/// SIGKILL of the driver mid-train: the rerun stops the unit the lost job
/// recorded (through the `systemctl` shim), records the job `lost`, and
/// trains again as attempt 2.
#[tokio::test]
async fn a_driver_killed_mid_train_is_lost_and_trains_again() {
    let sb = Sandbox::new();
    let hold = sb.path().join("hold-train");
    write_train_hold(&sb, &hold);
    let conv = with_arm_using(&sb, "train_hold.py", "score.py:score").await;
    let trial = queue_bootstrap(&sb, &conv);
    install_systemctl_shim(&sb);
    let mut reaper = Reaper {
        root: sb.path(),
        child: None,
    };

    let job = kill_driver_in(&sb, &mut reaper, &trial, TrialRole::Train, &hold);
    let unit = "blut-stage-test-1";
    std::fs::write(sb.path().join("shim-job"), &job).unwrap();
    std::fs::write(
        sb.path().join("jobs").join(&job).join("systemd_units"),
        format!("{unit}\n"),
    )
    .unwrap();

    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");
    let log = std::fs::read_to_string(sb.path().join("systemctl.log")).unwrap_or_default();
    assert!(
        log.lines().any(|l| l.contains("stop") && l.contains(unit)),
        "its unit was not stopped: {log}"
    );

    let ends = ends_of(&sb, &trial);
    assert_eq!(ends[0].job_id, job);
    assert_eq!(ends[0].role, TrialRole::Train);
    assert_eq!(ends[0].outcome, TrialOutcome::Lost, "{:#?}", ends[0]);
    let trains = started_of(&sb, &trial, TrialRole::Train);
    assert_eq!(trains.len(), 2, "{trains:#?}");
    assert_eq!(trains[1].attempt, 2, "the lost job was an attempt");
    let train_ends: Vec<_> = ends.iter().filter(|e| e.role == TrialRole::Train).collect();
    assert_eq!(train_ends[1].outcome, TrialOutcome::Completed);
    let evals: Vec<_> = ends.iter().filter(|e| e.role == TrialRole::Eval).collect();
    assert_eq!(evals.len(), 1, "{ends:#?}");
    assert!(evals[0].scorecard_id.is_some(), "{:#?}", evals[0]);
}

/// SIGKILL of the driver during the eval job: the rerun records the eval
/// job `lost`, runs only a new eval job, and never trains again.
#[tokio::test]
async fn a_driver_killed_mid_eval_scores_again_without_training() {
    let sb = Sandbox::new();
    let hold = sb.path().join("hold-score");
    write_score_hold(&sb, &hold);
    let conv = with_arm_using(&sb, "train_v2.py", "score_hold.py:score").await;
    let trial = queue_bootstrap(&sb, &conv);

    let mut reaper = Reaper {
        root: sb.path(),
        child: None,
    };

    let job = kill_driver_in(&sb, &mut reaper, &trial, TrialRole::Eval, &hold);
    let (code, error) = run(&trial).await;
    assert_eq!(code, 0, "{error}");

    let trains = started_of(&sb, &trial, TrialRole::Train);
    assert_eq!(trains.len(), 1, "it trained again: {trains:#?}");
    assert_eq!(trains[0].attempt, 1);
    let ends = ends_of(&sb, &trial);
    let evals: Vec<_> = ends.iter().filter(|e| e.role == TrialRole::Eval).collect();
    assert_eq!(evals.len(), 2, "{ends:#?}");
    assert_eq!(evals[0].job_id, job);
    assert_eq!(evals[0].outcome, TrialOutcome::Lost, "{:#?}", evals[0]);
    assert_eq!(evals[1].outcome, TrialOutcome::Completed, "{:#?}", evals[1]);
    assert!(evals[1].scorecard_id.is_some());
    assert!(
        sb.records()
            .iter()
            .any(|r| matches!(r, ExpRecord::ChampionChanged(_))),
        "the bootstrap set the first champion"
    );
}
