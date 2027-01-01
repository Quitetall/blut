// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! GPU release modes (docs/PARTICIPATION.md P12, PT-REL), end to end through
//! `blut run FILE.toml`, the host ledger, `blut host presence set` and `blut
//! queue tick`.
//!
//! No GPU is touched: `BLUT_GPU_INVENTORY=1` is a fake device, `nvidia-smi`
//! on `PATH` is a stand-in that fails, and the "trainer" is a POSIX shell
//! script that counts steps on the CPU. It writes a scheduled checkpoint
//! every few steps (CONTRACT.md §8), reports it in `BLUT_CHECKPOINT_STATUS`
//! and, as asked, stops at it when `BLUT_DRAIN_FILE` exists (§13), or
//! checkpoints on SIGTERM, or ignores both. Presence is set with `blut host
//! presence set`, so no reading decides it. Shares
//! tests/fixtures/presence_tick/. Linux only.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blut_types::admission::HoldKind;
use blut_types::queue::QueueEntryState;
use harness::{Sandbox, blut, tick};
use serde_json::Value;

#[test]
#[ignore = "child-process entry for the CLI cases"]
fn cli_child() {
    harness::child_main();
}

const CHILD: &str = "cli_child";

/// Batch work may hold no GPU while the owner is present, or under the
/// `game` profile, and any number while they are away. A drain asked is
/// `next-checkpoint` unless something says otherwise; `game` takes the GPU
/// `now`. A `process` trigger that never fires selects `game`, which a
/// named profile needs; `--profile game` selects it by hand.
const BROKER: &str = "[queue]\nlegacy_gpu_lock = false\n\
     capacity = { cpu = 8, ram = \"16G\", gpu = 1 }\n\n\
     [presence]\ntick_secs = 1\nconfirm_ticks = 1\npreempt_grace_secs = 60\n\
     drain_max_secs = 60\nrelease = \"next-checkpoint\"\n\n\
     [presence.profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n\n\
     [presence.profiles.game]\nclasses = [\"batch\"]\ngpu = 0\nrelease = \"now\"\n\n\
     [[presence.triggers]]\nsource = \"process\"\nnames = [\"blut-gpu-release-never-runs\"]\n\
     profile = \"game\"\n";

/// Counts to `$1` steps of 0.1 s, one line per step in `$2`, and writes a
/// scheduled checkpoint every `$3` steps. `$4` says how it behaves:
///
/// - `drain`: after each scheduled checkpoint it exits 75 when
///   `BLUT_DRAIN_FILE` exists, keeping a copy of it in `$2.drain`; on
///   SIGTERM it checkpoints and exits 75, first waiting while `$2.hold`
///   exists, so a test can read what the node was asked while its attempt
///   still runs;
/// - `ignore`: it ignores SIGTERM and the drain file.
///
/// It writes its checkpoint status (`BLUT_CHECKPOINT_STATUS`) at the start
/// and after each checkpoint, with `BLUT_RESUME=1` starts from the step it
/// checkpointed, and finishes early once `$2.finish` exists.
const TRAINER: &str = r#"#!/bin/sh
total=$1
log=$2
every=$3
mode=$4
dir=$BLUT_CHECKPOINT_DIR
step=0
resumed=null
last=null
last_ms=null
now_ms() { echo $(( $(date +%s%N) / 1000000 )); }
if [ "$BLUT_RESUME" = 1 ] && [ -f "$dir/ckpt" ]; then
  step=$(cat "$dir/ckpt")
  resumed=$step
fi
echo "start step=$step resume=$BLUT_RESUME drain_file=${BLUT_DRAIN_FILE:-none}" >> "$log"
marker() {
  printf '{"status":"%s","run_id":"%s","pid":%s,"heartbeat_unix":%s,"step":%s,"attempt_id":"%s","resumed_from_step":%s}\n' \
    "$1" "$BLUT_RUN_ID" $$ "$(date +%s)" "$step" "$BLUT_ATTEMPT_ID" "$resumed" > "$dir/state.json.tmp"
  mv "$dir/state.json.tmp" "$dir/state.json"
}
status() {
  [ -n "$BLUT_CHECKPOINT_STATUS" ] || return 0
  next=$(( (step / every + 1) * every ))
  eta=$(( $(now_ms) + (next - step) * 100 ))
  printf '{"schema":"blut.checkpoint-status/v1","step":%s,"last_checkpoint_step":%s,"last_checkpoint_unix_ms":%s,"next_checkpoint_step":%s,"next_checkpoint_eta_unix_ms":%s,"updated_unix_ms":%s}\n' \
    "$step" "$last" "$last_ms" "$next" "$eta" "$(now_ms)" > "$BLUT_CHECKPOINT_STATUS.tmp"
  mv "$BLUT_CHECKPOINT_STATUS.tmp" "$BLUT_CHECKPOINT_STATUS"
}
checkpoint() {
  echo "$step" > "$dir/ckpt.tmp"
  mv "$dir/ckpt.tmp" "$dir/ckpt"
  marker running
  last=$step
  last_ms=$(now_ms)
  echo "checkpoint step=$step why=$1" >> "$log"
  status
}
term=0
if [ "$mode" = ignore ]; then trap '' TERM; else trap 'term=1' TERM; fi
status
while [ "$step" -lt "$total" ]; do
  if [ -f "$log.finish" ]; then
    break
  fi
  if [ "$term" = 1 ]; then
    while [ -f "$log.hold" ]; do sleep 0.05; done
    checkpoint sigterm
    exit 75
  fi
  step=$((step + 1))
  echo "step $step" >> "$log"
  sleep 0.1
  if [ $((step % every)) = 0 ] && [ "$step" -lt "$total" ]; then
    checkpoint scheduled
    if [ "$mode" = drain ] && [ -n "$BLUT_DRAIN_FILE" ] && [ -f "$BLUT_DRAIN_FILE" ]; then
      cp "$BLUT_DRAIN_FILE" "$log.drain"
      echo "drained step=$step" >> "$log"
      exit 75
    fi
  fi
done
marker finished
echo "done step=$step" >> "$log"
"#;

/// How a test's node behaves.
struct Node {
    steps: usize,
    every: usize,
    mode: &'static str,
    drain: bool,
}

fn wait_for(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < limit, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(String::from)
        .collect()
}

fn count(log: &Path, prefix: &str) -> usize {
    lines(log).iter().filter(|l| l.starts_with(prefix)).count()
}

/// A sandbox with `broker`, one fake GPU and a failing `nvidia-smi`, and
/// the owner set away for ten minutes.
fn sandbox(broker: &str) -> Sandbox {
    let mut sb = Sandbox::new(broker);
    let bin = sb.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    write_script(&bin.join("nvidia-smi"), "#!/bin/sh\nexit 1\n");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![bin];
    dirs.extend(std::env::split_paths(&path));
    sb.set("PATH", Some(std::env::join_paths(dirs).unwrap()));
    sb.set("BLUT_GPU_INVENTORY", Some("1".into()));
    presence(&["away"]);
    sb
}

/// `blut host presence set <args> --for 10m`.
fn presence(args: &[&str]) {
    let mut argv = vec!["host", "presence", "set"];
    argv.extend_from_slice(args);
    argv.extend_from_slice(&["--for", "10m"]);
    blut(&argv).expect("presence set");
}

fn write_script(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A DAG of one preemptible GPU node running the trainer.
fn dag(sb: &Sandbox, node: &Node) -> (PathBuf, PathBuf) {
    let trainer = sb.work("trainer.sh");
    write_script(&trainer, TRAINER);
    let log = sb.work("trainer.log");
    let file = sb.work("dag.toml");
    std::fs::write(
        &file,
        format!(
            "version = 1\n\n[[node]]\nid = \"train\"\n\
             run = [\"/bin/sh\", \"{}\", \"{}\", \"{}\", \"{}\", \"{}\"]\n\
             needs = \"cpu=1,gpu=1\"\ncheckpoint = true\npreemptible = true\ndrain = {}\n",
            trainer.display(),
            node.steps,
            log.display(),
            node.every,
            node.mode,
            node.drain,
        ),
    )
    .unwrap();
    (file, log)
}

fn run(file: &Path) -> std::thread::JoinHandle<anyhow::Result<()>> {
    let file = file.display().to_string();
    std::thread::spawn(move || blut(&["run", &file, "--class", "batch", "--wait", "180s"]))
}

/// Tick until `kind` has at least `n` events.
fn tick_until(sb: &Sandbox, kind: &str, n: usize) {
    wait_for(
        &format!("{n} {kind} event(s)"),
        Duration::from_secs(30),
        || {
            tick();
            sb.events(kind).len() >= n
        },
    );
}

/// Tick until the `presence_release` events of `step` number at least `n`.
fn tick_until_step(sb: &Sandbox, step: &str, n: usize) {
    wait_for(
        &format!("{n} {step} step(s)"),
        Duration::from_secs(30),
        || {
            tick();
            release_steps(sb, step).len() >= n
        },
    );
}

/// The `presence_release` events of one step.
fn release_steps(sb: &Sandbox, step: &str) -> Vec<Value> {
    sb.events("presence_release")
        .into_iter()
        .filter(|e| e["step"] == step)
        .collect()
}

/// The node's handoff directory, once its job directory exists.
fn handoff(sb: &Sandbox) -> PathBuf {
    let mut found = None;
    wait_for("the handoff directory", Duration::from_secs(30), || {
        found = std::fs::read_dir(sb.path().join("jobs"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().join("gpu-handoff/0"))
            .find(|p| p.is_dir());
        found.is_some()
    });
    found.unwrap()
}

/// The release request of the one job, as written.
fn request(sb: &Sandbox) -> Option<(PathBuf, Value)> {
    let jobs = std::fs::read_dir(sb.admission().join("preempt")).ok()?;
    for job in jobs.flatten() {
        let path = job.path().join("0.json");
        if let Ok(bytes) = std::fs::read(&path) {
            return Some((path, serde_json::from_slice(&bytes).unwrap()));
        }
    }
    None
}

/// `blut host presence show --json`, from a child process.
fn show() -> Value {
    let out = harness::child_output(CHILD, &["host", "presence", "show", "--json"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_str(&harness::cli_text(&out)).unwrap()
}

/// The run is held for the GPU: a new ticket, held by presence on the GPU,
/// and no lease.
fn wait_requeued() {
    wait_for("the requeued ticket", Duration::from_secs(30), || {
        let entries = blut::broker::ledger::queue_entries().unwrap();
        entries.iter().any(|e| {
            e.state == QueueEntryState::Waiting
                && e.holds
                    .iter()
                    .any(|h| h.kind == HoldKind::Presence && h.resource == "gpu")
        }) && !entries.iter().any(|e| e.state == QueueEntryState::Leased)
    });
}

/// The run finished: its last line is `done`, and the queue is empty.
fn assert_done(launch: std::thread::JoinHandle<anyhow::Result<()>>, log: &Path, steps: usize) {
    launch.join().unwrap().expect("the run succeeds");
    let all = lines(log);
    assert_eq!(
        all.last().unwrap(),
        &format!("done step={steps}"),
        "{all:?}"
    );
    assert!(
        blut::broker::ledger::queue_entries().unwrap().is_empty(),
        "nothing left in the queue"
    );
}

/// Each step ran exactly once.
fn assert_each_step_once(log: &Path, steps: usize) {
    let all = lines(log);
    for n in 1..=steps {
        let times = all.iter().filter(|l| **l == format!("step {n}")).count();
        assert_eq!(times, 1, "step {n} ran {times} times: {all:?}");
    }
}

// ── next-checkpoint ─────────────────────────────────────────────────────

/// The owner sits down with `release = "next-checkpoint"`: BLUT creates the
/// node's drain file, the command runs to its next scheduled checkpoint and
/// exits 75, and the node is requeued without a signal. The control panel
/// saw it draining, what `now` would lose and when the checkpoint was due.
/// When the owner leaves it resumes from that checkpoint, every step once.
#[test]
fn next_checkpoint_drains_at_the_next_checkpoint_and_loses_nothing() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 60,
        every: 15,
        mode: "drain",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    let dir = handoff(&sb);
    let drain_file = dir.join("drain.json");
    assert!(
        lines(&log)[0].ends_with(&format!("drain_file={}", drain_file.display())),
        "the command is told where its drain file is: {:?}",
        lines(&log)
    );
    assert!(!drain_file.exists(), "no drain file at launch");

    let before = show();
    let jobs = before["gpu_jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 1, "{before:#}");
    assert_eq!(jobs[0]["state"], "running", "{before:#}");
    assert_eq!(jobs[0]["drain"], true, "{before:#}");
    assert_eq!(jobs[0]["release"], Value::Null, "{before:#}");
    assert_eq!(before["release"]["mode"], "next-checkpoint", "{before:#}");
    assert_eq!(before["release"]["source"], "default", "{before:#}");

    presence(&["present"]);
    tick_until(&sb, "presence_preempt", 1);
    let preempt = &sb.events("presence_preempt")[0];
    assert_eq!(preempt["release"], "next-checkpoint", "{preempt}");
    assert_eq!(preempt["source"], "default", "{preempt}");
    assert_eq!(preempt["fallback"], Value::Null, "{preempt}");
    // The drain file lives only while the node runs. The run's own presence
    // ticker may ask before this test's tick does, and the node may stop at
    // its checkpoint, and its attempt remove the file, before the file is
    // looked for: the trainer keeps a copy of the one it stopped on.
    let kept = PathBuf::from(format!("{}.drain", log.display()));
    let mut seen = None;
    wait_for("the drain file", Duration::from_secs(10), || {
        seen = std::fs::read(&drain_file)
            .or_else(|_| std::fs::read(&kept))
            .ok();
        seen.is_some()
    });
    let drain: Value = serde_json::from_slice(&seen.unwrap()).unwrap();
    assert_eq!(drain["schema"], "blut.drain-request/v1", "{drain}");
    assert_eq!(drain["profile"], "present", "{drain}");

    // What the control panel reads while the node drains. A drain asked
    // before the first checkpoint ends at it.
    let draining = show();
    println!(
        "presence show --json while draining:\n{}",
        serde_json::to_string_pretty(&draining).unwrap()
    );
    let job = &draining["gpu_jobs"][0];
    if count(&log, "drained") == 0 {
        assert_eq!(job["state"], "draining", "{draining:#}");
        assert_eq!(job["release"], "next-checkpoint", "{draining:#}");
        assert!(job["lose_if_now_secs"].is_u64(), "{draining:#}");
        assert!(job["next_checkpoint_in_secs"].is_u64(), "{draining:#}");
        assert!(job["release_deadline_unix_ms"].is_u64(), "{draining:#}");
        assert_eq!(job["checkpoint"]["schema"], "blut.checkpoint-status/v1");
    }

    wait_for("the drained exit", Duration::from_secs(30), || {
        count(&log, "drained step=") == 1
    });
    wait_requeued();
    assert_eq!(
        count(&log, "checkpoint step="),
        lines(&log)
            .iter()
            .filter(|l| l.ends_with("why=scheduled"))
            .count(),
        "no checkpoint but the scheduled ones: no signal was sent: {:?}",
        lines(&log)
    );
    assert!(release_steps(&sb, "sigterm").is_empty());
    assert!(release_steps(&sb, "sigkill").is_empty());
    assert_eq!(release_steps(&sb, "drain").len(), 1);
    let stopped = release_steps(&sb, "stopped");
    assert_eq!(stopped.len(), 1, "{stopped:?}");
    assert!(
        stopped[0]["how"]
            .as_str()
            .is_some_and(|how| how.contains("stopped at a checkpoint and exited 75")),
        "{stopped:?}"
    );
    assert!(!drain_file.exists(), "the drain file goes with the attempt");
    let waiting = show();
    assert_eq!(
        waiting["gpu_jobs"][0]["state"], "waiting_for_gpu",
        "{waiting:#}"
    );

    presence(&["away"]);
    assert_done(launch, &log, node.steps);
    assert_each_step_once(&log, node.steps);
    let drained: usize = lines(&log)
        .iter()
        .find_map(|l| l.strip_prefix("drained step="))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(
        drained % node.every,
        0,
        "it stopped at a scheduled checkpoint"
    );
    assert!(
        lines(&log).contains(&format!(
            "start step={drained} resume=1 drain_file={}",
            drain_file.display()
        )),
        "{:?}",
        lines(&log)
    );
    assert_eq!(sb.events("presence_preempt").len(), 1, "asked once");
}

// ── graceful ────────────────────────────────────────────────────────────

/// `--release graceful` wins over `[presence] release`: SIGTERM, the
/// command checkpoints at once and exits 75, and it resumes from there.
#[test]
fn graceful_sends_sigterm_and_the_node_checkpoints_at_once() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 40,
        every: 1000,
        mode: "drain",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("five steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 5
    });
    presence(&["present", "--release", "graceful"]);
    tick_until(&sb, "presence_preempt", 1);
    let preempt = &sb.events("presence_preempt")[0];
    assert_eq!(preempt["release"], "graceful", "{preempt}");
    assert_eq!(preempt["source"], "request", "{preempt}");
    wait_for("the SIGTERM checkpoint", Duration::from_secs(30), || {
        count(&log, "checkpoint step=") == 1
    });
    assert!(lines(&log).iter().any(|l| l.ends_with("why=sigterm")));
    wait_requeued();
    assert_eq!(release_steps(&sb, "sigterm").len(), 1);
    assert!(release_steps(&sb, "drain").is_empty(), "no drain was asked");

    presence(&["away"]);
    assert_done(launch, &log, node.steps);
    assert_each_step_once(&log, node.steps);
}

// ── now ─────────────────────────────────────────────────────────────────

/// `--profile game` selects the profile that takes the GPU `now`: the node
/// is killed at once, long before its 60 s grace, though it ignores SIGTERM,
/// and it redoes the steps since its last checkpoint.
#[test]
fn now_kills_at_once_and_the_steps_since_the_checkpoint_are_redone() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 40,
        every: 10,
        mode: "ignore",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for(
        "a checkpoint and three steps more",
        Duration::from_secs(60),
        || count(&log, "step ") >= 13,
    );
    presence(&["present", "--profile", "game"]);
    let asked = Instant::now();
    tick_until(&sb, "presence_preempt", 1);
    let preempt = &sb.events("presence_preempt")[0];
    assert_eq!(preempt["release"], "now", "{preempt}");
    assert_eq!(preempt["source"], "profile", "{preempt}");
    assert_eq!(preempt["profile"], "game", "{preempt}");
    wait_requeued();
    assert!(
        asked.elapsed() < Duration::from_secs(30),
        "killed at once, not after the 60 s grace: {:?}",
        asked.elapsed()
    );
    assert_eq!(release_steps(&sb, "sigkill").len(), 1);
    assert!(release_steps(&sb, "sigterm").is_empty(), "no SIGTERM first");
    let killed_at = count(&log, "step ");

    presence(&["away"]);
    assert_done(launch, &log, node.steps);
    let all = lines(&log);
    let resumed: usize = all
        .iter()
        .filter_map(|l| l.strip_prefix("start step="))
        .nth(1)
        .and_then(|l| l.split(' ').next())
        .and_then(|s| s.parse().ok())
        .expect("a second start");
    assert_eq!(
        resumed % node.every,
        0,
        "it resumed from a checkpoint: {all:?}"
    );
    assert!(resumed >= 10, "{all:?}");
    let redone = (resumed + 1..=killed_at)
        .filter(|n| all.iter().filter(|l| **l == format!("step {n}")).count() == 2)
        .count();
    assert_eq!(
        redone,
        killed_at - resumed,
        "the steps after the checkpoint ran twice: {all:?}"
    );
}

// ── escalation ──────────────────────────────────────────────────────────

/// A drain under way is raised to `graceful` when that is asked, a milder
/// mode asked after it changes nothing, and `now` then kills the node,
/// which ignores both the drain file and SIGTERM.
#[test]
fn a_stronger_mode_escalates_a_release_and_a_milder_one_never_lowers_it() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 3000,
        every: 50,
        mode: "ignore",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    let drain_file = handoff(&sb).join("drain.json");
    presence(&["present"]);
    tick_until(&sb, "presence_preempt", 1);
    wait_for("the drain file", Duration::from_secs(10), || {
        drain_file.exists()
    });

    presence(&["present", "--release", "graceful"]);
    tick_until_step(&sb, "escalated", 1);
    let escalated = release_steps(&sb, "escalated");
    assert_eq!(escalated.len(), 1, "{escalated:?}");
    assert_eq!(escalated[0]["from"], "next-checkpoint");
    assert_eq!(escalated[0]["to"], "graceful");
    wait_for("the SIGTERM", Duration::from_secs(10), || {
        release_steps(&sb, "sigterm").len() == 1
    });

    presence(&["present", "--release", "next-checkpoint"]);
    tick();
    tick();
    assert_eq!(release_steps(&sb, "escalated").len(), 1, "never lowered");
    assert_eq!(request(&sb).unwrap().1["release"], "graceful");
    assert!(
        count(&log, "done") == 0,
        "it still runs: it ignores SIGTERM"
    );

    presence(&["present", "--release", "now"]);
    tick_until_step(&sb, "escalated", 2);
    assert_eq!(release_steps(&sb, "escalated")[1]["to"], "now");
    wait_requeued();
    assert_eq!(release_steps(&sb, "sigkill").len(), 1);
    assert_eq!(
        sb.events("presence_preempt").len(),
        1,
        "asked once, raised twice"
    );

    std::fs::write(format!("{}.finish", log.display()), "").unwrap();
    presence(&["away"]);
    launch
        .join()
        .unwrap()
        .expect("the run resumes and finishes");
    assert!(
        lines(&log).last().unwrap().starts_with("done step="),
        "{:?}",
        lines(&log)
    );
}

/// A drain still pending after `drain_max_secs` becomes `graceful`: the
/// request is backdated past the limit, the next tick raises it, and the
/// node checkpoints on SIGTERM.
#[test]
fn a_drain_past_drain_max_secs_becomes_graceful() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 60,
        every: 1000,
        mode: "drain",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    presence(&["present"]);
    tick_until(&sb, "presence_preempt", 1);
    let (path, mut req) = request(&sb).expect("the request");
    assert_eq!(req["release"], "next-checkpoint");
    let at = req["requested_unix_ms"].as_u64().unwrap();
    req["requested_unix_ms"] = (at - 61_000).into();
    std::fs::write(&path, serde_json::to_vec(&req).unwrap()).unwrap();

    tick_until_step(&sb, "escalated", 1);
    let escalated = release_steps(&sb, "escalated");
    assert_eq!(escalated.len(), 1, "{escalated:?}");
    assert_eq!(escalated[0]["to"], "graceful");
    assert!(
        escalated[0]["why"]
            .as_str()
            .unwrap()
            .contains("drain_max_secs"),
        "{escalated:?}"
    );
    wait_for("the SIGTERM checkpoint", Duration::from_secs(30), || {
        lines(&log).iter().any(|l| l.ends_with("why=sigterm"))
    });
    wait_requeued();
    presence(&["away"]);
    assert_done(launch, &log, node.steps);
    assert_each_step_once(&log, node.steps);
}

// ── cancel ──────────────────────────────────────────────────────────────

/// The owner sits down and leaves again before the node reached its
/// checkpoint: the drain is withdrawn, the drain file removed, and the job
/// runs on to the end in its first attempt.
#[test]
fn giving_the_gpu_back_cancels_a_pending_drain_and_the_job_runs_on() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 100,
        every: 1000,
        mode: "drain",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    let drain_file = handoff(&sb).join("drain.json");
    presence(&["present"]);
    tick_until(&sb, "presence_preempt", 1);
    wait_for("the drain file", Duration::from_secs(10), || {
        drain_file.exists()
    });

    presence(&["away"]);
    tick_until_step(&sb, "cancelled", 1);
    let cancelled = release_steps(&sb, "cancelled");
    assert_eq!(cancelled.len(), 1, "{:?}", sb.events("presence_release"));
    wait_for("the drain withdrawn", Duration::from_secs(10), || {
        !drain_file.exists()
    });
    wait_for("the withdrawn event", Duration::from_secs(10), || {
        release_steps(&sb, "drain_withdrawn").len() == 1
    });
    assert!(request(&sb).is_none(), "the request is gone");
    assert_done(launch, &log, node.steps);
    assert_eq!(count(&log, "start "), 1, "one attempt: {:?}", lines(&log));
    assert_each_step_once(&log, node.steps);
}

// ── fallback ────────────────────────────────────────────────────────────

/// A node without `drain = true` cannot stop at its next checkpoint: it is
/// given no drain file, and `next-checkpoint` falls back to `graceful`,
/// which the request, the event and the view say.
#[test]
fn a_node_without_drain_gets_graceful_and_the_reports_say_why() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 40,
        every: 1000,
        mode: "drain",
        drain: false,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    assert!(
        lines(&log)[0].ends_with("drain_file=none"),
        "{:?}",
        lines(&log)
    );
    // A release request lasts only as long as the attempt it was written
    // for: once the node has stopped and given its lease back, the next
    // tick removes it as left over. The `blut run` under test ticks the
    // host every second as well, so its tick may write the request, and
    // the node stop on SIGTERM, before this test's own tick returns; the
    // request was then gone when this test read it. The trainer holds its
    // SIGTERM checkpoint until the request has been read.
    let hold = PathBuf::from(format!("{}.hold", log.display()));
    std::fs::write(&hold, b"").unwrap();
    presence(&["present"]);
    tick_until(&sb, "presence_preempt", 1);
    let preempt = &sb.events("presence_preempt")[0];
    assert_eq!(preempt["release"], "graceful", "{preempt}");
    assert_eq!(preempt["asked"], "next-checkpoint", "{preempt}");
    assert!(
        preempt["fallback"]
            .as_str()
            .unwrap()
            .contains("drain = true"),
        "{preempt}"
    );
    let req = request(&sb)
        .expect("the request, while the node holds its SIGTERM checkpoint")
        .1;
    assert_eq!(req["asked"], "next-checkpoint", "{req}");
    assert_eq!(req["release"], "graceful", "{req}");
    std::fs::remove_file(&hold).unwrap();
    wait_for("the SIGTERM checkpoint", Duration::from_secs(30), || {
        lines(&log).iter().any(|l| l.ends_with("why=sigterm"))
    });
    wait_requeued();
    presence(&["away"]);
    assert_done(launch, &log, node.steps);
    assert_each_step_once(&log, node.steps);
}

// ── the status file ─────────────────────────────────────────────────────

/// A status file that is too big, holds no numbers, or is a symlink shows
/// as no checkpoint: `presence show` still answers, and invents nothing.
#[test]
fn a_malicious_checkpoint_status_shows_as_no_checkpoint() {
    let sb = sandbox(BROKER);
    let node = Node {
        steps: 60,
        every: 1000,
        mode: "drain",
        drain: true,
    };
    let (file, log) = dag(&sb, &node);
    let launch = run(&file);
    wait_for("three steps", Duration::from_secs(60), || {
        count(&log, "step ") >= 3
    });
    let status = handoff(&sb).join("checkpoint-status.json");
    wait_for("the first status", Duration::from_secs(10), || {
        status.exists()
    });
    let good = show();
    assert_eq!(
        good["gpu_jobs"][0]["checkpoint"]["schema"], "blut.checkpoint-status/v1",
        "{good:#}"
    );

    let mut huge = br#"{"schema":"blut.checkpoint-status/v1","step":1,"pad":""#.to_vec();
    huge.extend(std::iter::repeat_n(b'x', 70 * 1024));
    huge.extend(br#""}"#);
    let outside = sb.work("elsewhere.json");
    std::fs::write(
        &outside,
        br#"{"schema":"blut.checkpoint-status/v1","step":7,"last_checkpoint_unix_ms":1}"#,
    )
    .unwrap();
    for name in ["huge", "non-numeric", "symlink"] {
        match name {
            "huge" => std::fs::write(&status, &huge).unwrap(),
            "non-numeric" => std::fs::write(
                &status,
                br#"{"schema":"blut.checkpoint-status/v1","step":"12abc","last_checkpoint_unix_ms":-1,"next_checkpoint_eta_unix_ms":1.5,"updated_unix_ms":[1]}"#,
            )
            .unwrap(),
            _ => {
                std::fs::remove_file(&status).unwrap();
                std::os::unix::fs::symlink(&outside, &status).unwrap();
            }
        }
        let view = show();
        let job = &view["gpu_jobs"][0];
        match name {
            "non-numeric" => {
                let ckpt = &job["checkpoint"];
                assert_eq!(ckpt["schema"], "blut.checkpoint-status/v1", "{view:#}");
                for key in [
                    "step",
                    "last_checkpoint_unix_ms",
                    "next_checkpoint_eta_unix_ms",
                    "updated_unix_ms",
                ] {
                    assert_eq!(ckpt[key], Value::Null, "{name}: {key}: {view:#}");
                }
                assert_eq!(
                    job["next_checkpoint_in_secs"],
                    Value::Null,
                    "{name}: {view:#}"
                );
            }
            _ => {
                assert_eq!(job["checkpoint"], Value::Null, "{name}: {view:#}");
                assert_eq!(
                    job["next_checkpoint_in_secs"],
                    Value::Null,
                    "{name}: {view:#}"
                );
            }
        }
        if status.is_symlink() {
            std::fs::remove_file(&status).unwrap();
        }
    }
    assert_done(launch, &log, node.steps);
}

// ── the override ────────────────────────────────────────────────────────

/// `--profile` must name a profile of the config: anything else is refused
/// with the list, and no override is written. A good one is reported with
/// its release mode.
#[test]
fn presence_set_refuses_a_profile_that_does_not_exist() {
    let sb = sandbox(BROKER);
    blut(&["host", "presence", "clear"]).unwrap();
    let err = blut(&[
        "host",
        "presence",
        "set",
        "present",
        "--for",
        "1h",
        "--profile",
        "gamez",
    ])
    .expect_err("refused");
    let text = format!("{err:#}");
    assert!(
        // With BLUT's own `background` (docs/PARTICIPATION.md P16).
        text.contains("--profile gamez") && text.contains("present, away, background, game"),
        "{text}"
    );
    assert!(
        !sb.admission().join("presence_override.json").exists(),
        "nothing written"
    );
    assert!(
        blut(&[
            "host",
            "presence",
            "set",
            "present",
            "--for",
            "1h",
            "--release",
            "later",
        ])
        .is_err(),
        "an unknown mode is refused"
    );

    let out = harness::child_output(
        CHILD,
        &[
            "host",
            "presence",
            "set",
            "present",
            "--for",
            "1h",
            "--profile",
            "game",
            "--release",
            "graceful",
            "--json",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let set: Value = serde_json::from_str(&harness::cli_text(&out)).unwrap();
    assert_eq!(set["schema"], "blut.presence-set-result/v1", "{set:#}");
    assert_eq!(set["profile"], "game", "{set:#}");
    assert_eq!(set["release"], "graceful", "{set:#}");
    let view = show();
    assert_eq!(view["profile"], "game", "{view:#}");
    assert_eq!(view["override"]["profile"], "game", "{view:#}");
    assert_eq!(view["release"]["mode"], "graceful", "{view:#}");
    assert_eq!(view["release"]["source"], "request", "{view:#}");
    let names: Vec<&str> = view["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["present", "away", "background", "game"], "{view:#}");
    assert_eq!(view["gpu_jobs"], serde_json::json!([]), "{view:#}");
}
