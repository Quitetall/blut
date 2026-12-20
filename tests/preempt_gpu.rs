// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! GPU release by checkpoint-and-exit (docs/PARTICIPATION.md P7, PT-GPU),
//! end to end through `blut run FILE.toml`, the host ledger and `blut queue
//! tick`.
//!
//! No GPU is touched: `BLUT_GPU_INVENTORY=1` is a fake device, `nvidia-smi`
//! on `PATH` is a stand-in that fails, and the "trainer" is a POSIX shell
//! script that counts steps on the CPU, checkpoints its step on SIGTERM
//! (CONTRACT.md §8: the slot, `BLUT_RESUME`, the `state.json` marker) and
//! resumes from it. Presence is set with `blut host presence set`, so no
//! reading decides it. Shares tests/fixtures/presence_tick/. Linux only.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blut_types::admission::HoldKind;
use blut_types::queue::QueueEntryState;
use harness::{Sandbox, blut, tick};

/// Batch work may hold no GPU while the owner is present and any number
/// while they are away; a preempted node gets ten seconds.
const BROKER: &str = "[queue]\nlegacy_gpu_lock = false\n\
     capacity = { cpu = 8, ram = \"16G\", gpu = 1 }\n\n\
     [presence]\ntick_secs = 1\nconfirm_ticks = 1\npreempt_grace_secs = 10\n\n\
     [presence.profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n";

/// Counts to `$1` steps of 0.1 s, one line per step in `$2`. On SIGTERM it
/// writes its step and a `running` marker to the slot and exits 143; with
/// `BLUT_RESUME=1` it starts from the step it wrote.
const TRAINER: &str = r#"#!/bin/sh
total=$1
log=$2
dir=$BLUT_CHECKPOINT_DIR
step=0
resumed=null
if [ "$BLUT_RESUME" = 1 ] && [ -f "$dir/ckpt" ]; then
  step=$(cat "$dir/ckpt")
  resumed=$step
fi
echo "start step=$step resume=$BLUT_RESUME" >> "$log"
marker() {
  printf '{"status":"%s","run_id":"%s","pid":%s,"heartbeat_unix":%s,"step":%s,"attempt_id":"%s","resumed_from_step":%s}\n' \
    "$1" "$BLUT_RUN_ID" $$ "$(date +%s)" "$step" "$BLUT_ATTEMPT_ID" "$resumed" > "$dir/state.json.tmp"
  mv "$dir/state.json.tmp" "$dir/state.json"
}
term=0
trap 'term=1' TERM
while [ "$step" -lt "$total" ]; do
  if [ "$term" = 1 ]; then
    echo "$step" > "$dir/ckpt.tmp"
    mv "$dir/ckpt.tmp" "$dir/ckpt"
    marker running
    echo "checkpoint step=$step" >> "$log"
    exit 143
  fi
  step=$((step + 1))
  echo "step $step" >> "$log"
  sleep 0.1
done
marker finished
echo "done step=$step" >> "$log"
"#;

const STEPS: usize = 40;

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

/// A sandbox with [`BROKER`], one fake GPU and a failing `nvidia-smi`, and
/// the owner set away for ten minutes.
fn sandbox() -> Sandbox {
    let mut sb = Sandbox::new(BROKER);
    let bin = sb.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    write_script(&bin.join("nvidia-smi"), "#!/bin/sh\nexit 1\n");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![bin];
    dirs.extend(std::env::split_paths(&path));
    sb.set("PATH", Some(std::env::join_paths(dirs).unwrap()));
    sb.set("BLUT_GPU_INVENTORY", Some("1".into()));
    set_presence("away");
    sb
}

fn set_presence(state: &str) {
    blut(&["host", "presence", "set", state, "--for", "10m"]).expect("presence set");
}

fn write_script(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A DAG of one GPU node running the trainer; `preemptible` as given.
fn dag(sb: &Sandbox, preemptible: bool) -> (PathBuf, PathBuf) {
    let trainer = sb.work("trainer.sh");
    write_script(&trainer, TRAINER);
    let log = sb.work("trainer.log");
    let file = sb.work("dag.toml");
    std::fs::write(
        &file,
        format!(
            "version = 1\n\n[[node]]\nid = \"train\"\nrun = [\"/bin/sh\", \"{}\", \"{STEPS}\", \"{}\"]\n\
             needs = \"cpu=1,gpu=1\"\ncheckpoint = true\npreemptible = {preemptible}\n",
            trainer.display(),
            log.display()
        ),
    )
    .unwrap();
    (file, log)
}

fn run(file: &Path) -> std::thread::JoinHandle<anyhow::Result<()>> {
    let file = file.display().to_string();
    std::thread::spawn(move || blut(&["run", &file, "--class", "batch", "--wait", "120s"]))
}

/// The owner comes back while a preemptible GPU node trains: the tick asks
/// it to give the GPU back, it checkpoints and exits, BLUT requeues it, the
/// queue holds it for presence, and when the owner leaves again it resumes
/// from the step it checkpointed and finishes. Every step runs exactly once.
#[test]
fn a_profile_that_takes_the_gpu_preempts_requeues_and_resumes_a_preemptible_node() {
    let sb = sandbox();
    let (file, log) = dag(&sb, true);
    let launch = run(&file);
    wait_for("five steps", Duration::from_secs(60), || {
        lines(&log)
            .iter()
            .filter(|l| l.starts_with("step "))
            .count()
            >= 5
    });

    set_presence("present");
    // A tick can be skipped while the launch's own ticker holds the lock.
    wait_for("the preemption", Duration::from_secs(30), || {
        tick();
        !sb.events("presence_preempt").is_empty()
    });
    let preempts = sb.events("presence_preempt");
    assert_eq!(preempts.len(), 1, "{preempts:?}");
    assert_eq!(preempts[0]["profile"], "present", "{preempts:?}");
    assert_eq!(preempts[0]["grace_ms"], 10_000, "{preempts:?}");

    wait_for("the checkpoint", Duration::from_secs(30), || {
        lines(&log)
            .iter()
            .any(|l| l.starts_with("checkpoint step="))
    });
    // Requeued: a new ticket, held by presence on the GPU, and no lease.
    wait_for("the requeued ticket", Duration::from_secs(30), || {
        let entries = blut::broker::ledger::queue_entries().unwrap();
        entries.iter().any(|e| {
            e.state == QueueEntryState::Waiting
                && e.holds
                    .iter()
                    .any(|h| h.kind == HoldKind::Presence && h.resource == "gpu")
        }) && !entries.iter().any(|e| e.state == QueueEntryState::Leased)
    });
    let paused_at = lines(&log).len();
    std::thread::sleep(Duration::from_millis(800));
    assert_eq!(
        lines(&log).len(),
        paused_at,
        "nothing runs while the GPU is taken: {:?}",
        lines(&log)
    );

    set_presence("away");
    launch
        .join()
        .unwrap()
        .expect("the run resumes and succeeds");

    let log = lines(&log);
    let checkpoint: usize = log
        .iter()
        .find_map(|l| l.strip_prefix("checkpoint step="))
        .expect("checkpointed")
        .parse()
        .unwrap();
    assert!(checkpoint >= 5, "{log:?}");
    assert_eq!(log[0], "start step=0 resume=0", "{log:?}");
    assert!(
        log.contains(&format!("start step={checkpoint} resume=1")),
        "the second attempt resumes from the checkpoint: {log:?}"
    );
    assert_eq!(
        log.last().unwrap(),
        &format!("done step={STEPS}"),
        "{log:?}"
    );
    let steps: Vec<&String> = log.iter().filter(|l| l.starts_with("step ")).collect();
    assert_eq!(steps.len(), STEPS, "each step exactly once: {log:?}");
    assert!(
        blut::broker::ledger::queue_entries().unwrap().is_empty(),
        "nothing left in the queue"
    );
}

/// A GPU node that is not preemptible is never started where a profile
/// switch can take the GPU: the ledger refuses it and says how to fix it.
#[test]
fn a_gpu_node_that_is_not_preemptible_is_refused_with_the_reason() {
    let sb = sandbox();
    let (file, log) = dag(&sb, false);
    let err = run(&file)
        .join()
        .unwrap()
        .expect_err("refused while a profile can take the GPU");
    let text = format!("{err:#}");
    assert!(
        text.contains("not preemptible") && text.contains("preemptible = true"),
        "{text}"
    );
    assert!(lines(&log).is_empty(), "never started: {:?}", lines(&log));
    assert!(
        blut::broker::ledger::queue_entries().unwrap().is_empty(),
        "the refused ticket is gone"
    );
}

/// Away is not the only cure: with profiles that never differ on the GPU,
/// the same node runs without declaring anything.
#[test]
fn a_gpu_node_runs_unannounced_where_no_profile_can_take_the_gpu() {
    let sb = sandbox();
    std::fs::write(
        sb.path().join("broker.toml"),
        BROKER.replace("gpu = 0\n", "cpu = 4\n"),
    )
    .unwrap();
    let (file, log) = dag(&sb, false);
    run(&file).join().unwrap().expect("runs");
    assert_eq!(
        lines(&log).last().unwrap(),
        &format!("done step={STEPS}"),
        "{:?}",
        lines(&log)
    );
}
