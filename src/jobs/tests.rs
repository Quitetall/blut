// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of job persistence.

use super::*;
use std::io::Write;
use std::path::PathBuf;

#[test]
fn rotate_rolls_over_at_cap_and_preserves_history() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("status.jsonl");

    // Under cap: no rotation.
    std::fs::write(&path, b"a\nb\n").unwrap();
    assert!(!rotate_status_with_cap(&path, 1024));
    assert!(!path.with_extension("jsonl.1").exists());

    // At/over cap: rotate to .1, original gone.
    assert!(rotate_status_with_cap(&path, 4));
    assert!(path.with_extension("jsonl.1").exists());
    assert!(!path.exists());
    assert_eq!(
        std::fs::read_to_string(path.with_extension("jsonl.1")).unwrap(),
        "a\nb\n"
    );

    // Fresh writes land in a new current file; both generations readable.
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap();
    writeln!(f, "c").unwrap();
    // read_status order = .1 (older) then current (newer).
    let combined = {
        let mut out = String::new();
        for p in [path.with_extension("jsonl.1"), path.clone()] {
            out.push_str(&std::fs::read_to_string(&p).unwrap());
        }
        out
    };
    assert_eq!(combined, "a\nb\nc\n");
}

#[test]
fn rotate_cap_zero_disables() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("status.jsonl");
    std::fs::write(&path, vec![0u8; 1_000_000]).unwrap();
    assert!(!rotate_status_with_cap(&path, 0));
    assert!(path.exists());
}

fn with_jobs_dir<F: FnOnce()>(f: F) {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
    unsafe {
        std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    unsafe {
        match prev {
            Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
            None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
        }
    }
    if let Err(panic) = r {
        std::panic::resume_unwind(panic);
    }
}

fn sample_spec() -> TrainSpec {
    TrainSpec {
        base_model: "Qwen/Qwen3-7B".into(),
        output_name: "test-out".into(),
        output_dir: PathBuf::from("/tmp/lamu-train-test"),
        method: crate::spec::Method::QLora {
            rank: 16,
            alpha: 32,
        },
        dataset: crate::spec::DatasetSource::JsonlPath {
            path: PathBuf::from("/tmp/x.jsonl"),
        },
        optimizer: crate::spec::Optim::AdamW,
        lr: 2e-4,
        epochs: 1,
        batch_size: 1,
        grad_accum: 1,
        seq_len: 512,
        seed: 42,
        quant: "Q4_K_M".into(),
        skip_convert: false,
        dpo_beta: None,
        nproc_per_node: 1,
        nnodes: 1,
    }
}

#[test]
fn job_id_format_is_sortable() {
    let a = new_job_id();
    std::thread::sleep(std::time::Duration::from_millis(5));
    let b = new_job_id();
    assert_ne!(a, b);
    // Lexicographic order matches chronological order — both
    // the timestamp prefix and the nanosecond suffix are
    // fixed-width zero-padded decimal.
    assert!(a < b, "a={a} b={b}");
    // Shape: YYYYMMDD-HHMMSS-NNNNNNNNN = 25 chars.
    assert_eq!(a.len(), 25, "id={a}");
}

#[test]
fn write_then_read_spec_roundtrip() {
    with_jobs_dir(|| {
        let id = "test-spec-rt";
        let spec = sample_spec();
        write_spec(id, &spec).unwrap();
        let back = read_spec(id).unwrap();
        assert_eq!(back.base_model, spec.base_model);
        assert_eq!(back.output_name, spec.output_name);
    });
}

#[test]
fn append_then_read_status() {
    with_jobs_dir(|| {
        let id = "test-status";
        for s in 1..=3 {
            append_status(
                id,
                &StatusUpdate::Step {
                    step: s,
                    total: 3,
                    loss: 1.0 / s as f32,
                    lr: 0.0001,
                    vram_mb: 1234,
                },
            )
            .unwrap();
        }
        append_status(
            id,
            &StatusUpdate::Done {
                final_loss: 0.123,
                checkpoint_dir: PathBuf::from("/tmp/x"),
            },
        )
        .unwrap();
        let back = read_status(id).unwrap();
        assert_eq!(back.len(), 4);
        assert!(matches!(back[3], StatusUpdate::Done { .. }));
    });
}

/// A plan launch writes trainer progress only as `stage_step` events (the
/// trainer stage forwards each `StatusUpdate`), and `read_status` parsed
/// only bare update lines: `blut logs` printed nothing and `blut jobs` had
/// no step, loss or final loss for any job a recipe ran.
#[test]
fn read_status_includes_updates_a_stage_forwarded() {
    use crate::framework::status::{HostedEvent, StageEvent};
    with_jobs_dir(|| {
        let id = "20261030-000000-000000001";
        let dir = paths::job_dir(id).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let step = |update: serde_json::Value| {
            serde_json::to_string(&HostedEvent::wrap(
                &None,
                StageEvent::StageStep {
                    node_idx: 2,
                    stage_name: "train".into(),
                    update,
                },
            ))
            .unwrap()
        };
        let as_value = |u: &StatusUpdate| serde_json::to_value(u).unwrap();
        let lines = [
                "{\"kind\":\"stage_begin\",\"node_idx\":2,\"stage_name\":\"train\",\"input_hash\":\"x\"}"
                    .to_string(),
                step(as_value(&StatusUpdate::Heartbeat {
                    phase: Some("load".into()),
                    vram_mb: None,
                })),
                step(as_value(&StatusUpdate::Step {
                    step: 1,
                    total: 2,
                    loss: 2.0,
                    lr: 0.001,
                    vram_mb: 0,
                })),
                // Not trainer protocol: metrics, gauges, a cookbook's own kind.
                step(serde_json::json!({"step": 1, "val_r": 0.4})),
                step(serde_json::json!({"kind": "gpu_gauge", "gpu_util": 90.0})),
                step(serde_json::json!({"kind": "hf_step", "step": 1, "loss": 1.0})),
                // A forwarded peer's line carries a `host` tag.
                format!(
                    "{{\"host\":\"ab12\",{}",
                    &step(as_value(&StatusUpdate::Step {
                        step: 2,
                        total: 2,
                        loss: 1.0,
                        lr: 0.001,
                        vram_mb: 0,
                    }))[1..]
                ),
                step(as_value(&StatusUpdate::Done {
                    final_loss: 0.5,
                    checkpoint_dir: PathBuf::from("/ckpt"),
                })),
                "{\"kind\":\"stage_end\",\"node_idx\":2,\"stage_name\":\"train\"}".to_string(),
            ];
        std::fs::write(dir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();
        // A bare update line (the single-trainer launch's format) still reads.
        append_status(
            id,
            &StatusUpdate::Eval {
                step: 2,
                eval_loss: 0.7,
            },
        )
        .unwrap();

        let progress = read_progress(id).unwrap();
        let kinds: Vec<(&str, Option<u32>)> = progress
            .iter()
            .map(|p| {
                let kind = match p.update {
                    StatusUpdate::Heartbeat { .. } => "heartbeat",
                    StatusUpdate::Step { .. } => "step",
                    StatusUpdate::Done { .. } => "done",
                    StatusUpdate::Eval { .. } => "eval",
                    _ => "other",
                };
                (kind, p.source.as_ref().map(|(idx, _)| *idx))
            })
            .collect();
        assert_eq!(
            kinds,
            [
                ("heartbeat", Some(2)),
                ("step", Some(2)),
                ("step", Some(2)),
                ("done", Some(2)),
                ("eval", None),
            ]
        );
        assert_eq!(read_status(id).unwrap().len(), 5);
        write_state(id, JobState::Done).unwrap();
        let summary = list_jobs().unwrap().pop().unwrap();
        assert_eq!(summary.last_step, Some(2));
        assert_eq!(summary.last_loss, Some(1.0));
        assert_eq!(summary.final_loss, Some(0.5));
    });
}

#[test]
fn pid_round_trip() {
    with_jobs_dir(|| {
        let id = "test-pid";
        assert!(read_pid(id).unwrap().is_none());
        write_pid(id, 12345).unwrap();
        assert_eq!(read_pid(id).unwrap(), Some(12345));
    });
}

/// Sets `dir`'s modification time `age` into the past.
#[cfg(unix)]
fn age_dir(dir: &Path, age: std::time::Duration) {
    let when = std::time::SystemTime::now() - age;
    std::fs::File::open(dir)
        .unwrap()
        .set_modified(when)
        .unwrap();
}

/// #193: a job directory without a state file (empty, or holding only a
/// lock file) is not a running job once it is older than the grace.
#[cfg(unix)]
#[test]
fn an_old_job_dir_without_a_state_file_is_failed() {
    with_jobs_dir(|| {
        let dir = paths::jobs_dir().unwrap();
        for (id, files) in [
            ("20260618-070000-000000001", &[][..]),
            ("20260618-070000-000000002", &[".state.lock"][..]),
        ] {
            std::fs::create_dir_all(dir.join(id)).unwrap();
            for file in files {
                std::fs::write(dir.join(id).join(file), "").unwrap();
            }
            age_dir(&dir.join(id), STATELESS_GRACE * 2);
        }
        let states: Vec<_> = list_jobs().unwrap().iter().map(|j| j.state).collect();
        assert_eq!(states, [JobState::Failed, JobState::Failed]);
    });
}

/// A launch writes its state right after it makes the directory: within
/// the grace a directory without one still reads as running.
#[test]
fn a_fresh_job_dir_without_a_state_file_is_running() {
    with_jobs_dir(|| {
        std::fs::create_dir_all(paths::jobs_dir().unwrap().join("fresh")).unwrap();
        assert_eq!(list_jobs().unwrap()[0].state, JobState::Running);
    });
}

/// An old directory without a state file whose recorded driver still
/// lives is not orphaned.
#[cfg(unix)]
#[test]
fn an_old_stateless_job_dir_with_a_live_driver_is_running() {
    with_jobs_dir(|| {
        let id = "stateless-driver";
        let _driver = record_driver(id);
        age_dir(&paths::jobs_dir().unwrap().join(id), STATELESS_GRACE * 2);
        assert_eq!(list_jobs().unwrap()[0].state, JobState::Running);
    });
}

#[test]
fn state_round_trip() {
    with_jobs_dir(|| {
        let id = "test-state";
        write_state(id, JobState::Running).unwrap();
        assert_eq!(read_state(id).unwrap(), JobState::Running);
        write_state(id, JobState::Done).unwrap();
        assert_eq!(read_state(id).unwrap(), JobState::Done);
    });
}

#[test]
fn list_jobs_returns_sorted() {
    with_jobs_dir(|| {
        for id in [
            "20260510-100000-100000000",
            "20260510-110000-200000000",
            "20260510-090000-300000000",
        ] {
            write_state(id, JobState::Done).unwrap();
        }
        let listed = list_jobs().unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].id, "20260510-090000-300000000");
        assert_eq!(listed[2].id, "20260510-110000-200000000");
    });
}

#[test]
fn list_jobs_handles_missing_dir() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
    unsafe {
        std::env::set_var(
            "LAMU_TRAIN_JOBS_DIR",
            "/tmp/lamu-jobs-truly-nonexistent-xyz",
        );
    }
    let r = list_jobs().unwrap();
    assert!(r.is_empty());
    unsafe {
        match prev {
            Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
            None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
        }
    }
}

#[test]
fn resolve_job_id_by_prefix() {
    with_jobs_dir(|| {
        for id in ["20260510-100000-000000001", "20260510-110000-000000002"] {
            write_state(id, JobState::Done).unwrap();
        }
        assert_eq!(
            resolve_job_id("20260510-1100").unwrap(),
            "20260510-110000-000000002"
        );
        assert!(resolve_job_id("20260510-1").is_err()); // too short
        assert!(resolve_job_id("nope").is_err()); // no match
    });
}

/// R2.3: a prefix shorter than `YYYYMMDD-HHMM` names no job, even one
/// it begins alone, since the launch judge reads no shorter text as a job
/// (docs/EXPORT_BOUNDARY.md §3.3 item 3); a 13-character prefix and the
/// whole id do.
#[test]
fn a_job_prefix_shorter_than_the_minutes_names_no_job() {
    with_jobs_dir(|| {
        let id = "20260510-100000-000000001";
        write_state(id, JobState::Done).unwrap();
        for short in ["2026", "20260510", "20260510-100", "c0ffee"] {
            assert!(resolve_job_id(short).is_err(), "{short}");
        }
        assert_eq!(resolve_job_id("20260510-1000").unwrap(), id);
        assert_eq!(resolve_job_id("20260510-100000-00000000").unwrap(), id);
        assert_eq!(resolve_job_id(id).unwrap(), id);
    });
}

#[test]
fn render_log_renders_each_kind() {
    let updates = vec![
        StatusUpdate::Step {
            step: 1,
            total: 10,
            loss: 1.5,
            lr: 0.0002,
            vram_mb: 8000,
        },
        StatusUpdate::Eval {
            step: 5,
            eval_loss: 0.9,
        },
        StatusUpdate::Saved {
            path: PathBuf::from("/tmp/ckpt"),
        },
        StatusUpdate::Done {
            final_loss: 0.5,
            checkpoint_dir: PathBuf::from("/tmp/ckpt"),
        },
    ];
    let r = render_log(&updates);
    assert!(r.contains("step 1/10"));
    assert!(r.contains("eval @5"));
    assert!(r.contains("saved /tmp/ckpt"));
    assert!(r.contains("done"));
}

#[test]
fn unix_to_ymdhms_known_dates() {
    // 1970-01-01 00:00:00 UTC
    assert_eq!(unix_to_ymdhms(0), (1970, 1, 1, 0, 0, 0));
    // 2024-01-01 00:00:00 UTC
    assert_eq!(unix_to_ymdhms(1_704_067_200), (2024, 1, 1, 0, 0, 0));
    // 2026-05-10 12:34:56 UTC = 1_778_412_896
    let (y, m, _d, h, mi, se) = unix_to_ymdhms(1_778_761_896);
    assert_eq!((y, m), (2026, 5));
    assert_eq!((h, mi, se), (12, 31, 36));
}

// ── MONITOR-2: JobState liveness reconciliation ─────────────────

/// The conservative guards on `reconcile_liveness`, exercised
/// directly (no process needed): terminal states pass through
/// untouched, and a Running job with no recorded pid stays Running.
#[test]
fn reconcile_liveness_is_conservative() {
    // Terminal states are authoritative — never second-guessed even
    // with a definitely-dead pid (pid 1 is init; we pass None to keep
    // it deterministic, and also a clearly-dead-shaped pid below).
    assert_eq!(
        reconcile_liveness(JobState::Done, Some(999_999_999)),
        JobState::Done
    );
    assert_eq!(reconcile_liveness(JobState::Failed, None), JobState::Failed);
    assert_eq!(
        reconcile_liveness(JobState::Cancelled, Some(999_999_999)),
        JobState::Cancelled
    );
    // Running with NO recorded pid → left Running (don't false-fail a
    // just-spawned job that hasn't published its pid yet).
    assert_eq!(
        reconcile_liveness(JobState::Running, None),
        JobState::Running
    );
}

/// MONITOR-2 core: a job left in `Running` on disk whose recorded pid
/// is definitively dead must be REPORTED as `Failed` by the listing
/// path (`list_jobs`/`summarize`). We get a guaranteed-dead pid by
/// spawning a trivial process, reaping it, and polling until the
/// kernel reports it gone.
#[cfg(unix)]
#[test]
fn dead_pid_running_job_reconciled_to_failed() {
    use crate::python_kill::{PidStatus, pid_alive};
    use std::process::Command;
    use std::time::{Duration, Instant};

    // Spawn + reap a short-lived process so its pid is definitively
    // gone (and reaped → no zombie keeping it "alive").
    let mut child = Command::new("true").spawn().expect("spawn `true`");
    let dead_pid = child.id();
    child.wait().expect("reap `true`");
    // Poll until the kernel reports the pid gone (ESRCH). If it never
    // goes (pid reused by an unrelated process within the window),
    // skip rather than assert a flaky result.
    let deadline = Instant::now() + Duration::from_secs(2);
    while pid_alive(dead_pid) != PidStatus::Gone && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if pid_alive(dead_pid) != PidStatus::Gone {
        eprintln!("skipping: pid {dead_pid} did not become Gone (reused?)");
        return;
    }

    with_jobs_dir(|| {
        let id = "20260528-120000-000000001";
        // On-disk state says Running, but the recorded pid is dead.
        write_state(id, JobState::Running).unwrap();
        write_pid(id, dead_pid).unwrap();

        let listed = list_jobs().unwrap();
        let job = listed.iter().find(|j| j.id == id).expect("job listed");
        assert_eq!(
            job.state,
            JobState::Failed,
            "dead-pid Running job must be reported Failed (MONITOR-2)"
        );
        // The on-disk `state` file is left untouched (reconciliation
        // is report-only here) — the pid is still surfaced.
        assert_eq!(read_state(id).unwrap(), JobState::Running);
        assert_eq!(job.pid, Some(dead_pid));
    });
}

/// A Running job whose recorded pid is a *live* process must stay
/// Running — the reconciliation must not false-positive a healthy
/// job.
#[cfg(unix)]
#[test]
fn live_pid_running_job_stays_running() {
    use std::process::Command;

    // A real, live child that outlives the assertion.
    let mut child = Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn `sleep 30`");
    let live_pid = child.id();

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_jobs_dir(|| {
            let id = "20260528-120000-000000002";
            write_state(id, JobState::Running).unwrap();
            write_pid(id, live_pid).unwrap();

            let listed = list_jobs().unwrap();
            let job = listed.iter().find(|j| j.id == id).expect("job listed");
            assert_eq!(
                job.state,
                JobState::Running,
                "live-pid Running job must stay Running (no false Failed)"
            );
        });
    }));

    // Always clean up the live child, even if the assertion panicked.
    let _ = child.kill();
    let _ = child.wait();
    if let Err(p) = result {
        std::panic::resume_unwind(p);
    }
}

// ── Job driver: cancel / liveness for in-process jobs ───────────

/// Spawn `sleep 30` as a stand-in driver and reap it on a thread, so its
/// exit is observable (an unreaped child would linger as a zombie).
#[cfg(target_os = "linux")]
fn spawn_driver_stand_in() -> (
    crate::python_kill::ChildIdentity,
    std::sync::mpsc::Receiver<()>,
) {
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn `sleep 30`");
    let identity = crate::python_kill::capture_identity(child.id());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = child.wait();
        let _ = tx.send(());
    });
    (identity, rx)
}

#[cfg(target_os = "linux")]
fn write_driver_file(id: &str, d: &crate::python_kill::ChildIdentity) {
    let body = format!("{} {}", d.pid, d.start_time.expect("linux start time"));
    std::fs::write(paths::job_dir(id).unwrap().join(DRIVER_FILE), body).unwrap();
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(f)
}

/// `blut cancel` on a job whose stages run in-process (no trainer child,
/// so no `pid` file) used to print "cancelled." and exit 0 while the job
/// ran on to `done`. It must stop the driving process.
#[cfg(target_os = "linux")]
#[test]
fn cancel_stops_the_driver_of_an_in_process_job() {
    let (driver, exited) = spawn_driver_stand_in();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_jobs_dir(|| {
            let id = "20261020-000000-000000001";
            write_state(id, JobState::Running).unwrap();
            write_driver_file(id, &driver);
            block_on(cancel_job(id, std::time::Duration::from_secs(5))).unwrap();
            assert!(
                exited
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .is_ok(),
                "the driver must have been stopped"
            );
            assert_eq!(read_state(id).unwrap(), JobState::Cancelled);
            assert!(read_driver(id).unwrap().is_none());
        })
    }));
    let _ = nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(driver.pid as i32),
        nix::sys::signal::Signal::SIGKILL,
    );
    if let Err(p) = result {
        std::panic::resume_unwind(p);
    }
}

/// A driver that runs several jobs (a sweep or backfill) is not stopped to
/// cancel one of them; the refusal says how to stop the batch.
#[cfg(target_os = "linux")]
#[test]
fn cancel_refuses_a_driver_shared_with_other_running_jobs() {
    let (driver, exited) = spawn_driver_stand_in();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_jobs_dir(|| {
            for id in ["20261020-000000-000000002", "20261020-000000-000000003"] {
                write_state(id, JobState::Running).unwrap();
                write_driver_file(id, &driver);
            }
            let err = block_on(cancel_job(
                "20261020-000000-000000002",
                std::time::Duration::from_secs(1),
            ))
            .expect_err("must refuse");
            assert!(err.to_string().contains("kill -TERM"), "{err}");
            assert!(
                exited
                    .recv_timeout(std::time::Duration::from_millis(300))
                    .is_err(),
                "the shared driver must not be signalled"
            );
            assert_eq!(
                read_state("20261020-000000-000000002").unwrap(),
                JobState::Running
            );
        })
    }));
    let _ = nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(driver.pid as i32),
        nix::sys::signal::Signal::SIGKILL,
    );
    if let Err(p) = result {
        std::panic::resume_unwind(p);
    }
}

/// Cancelling a job that already finished must not rewrite its state:
/// `done` used to become `cancelled`.
#[test]
fn cancel_leaves_a_finished_job_alone() {
    with_jobs_dir(|| {
        let id = "20261020-000000-000000004";
        write_state(id, JobState::Done).unwrap();
        block_on(cancel_job(id, std::time::Duration::from_secs(1))).unwrap();
        assert_eq!(read_state(id).unwrap(), JobState::Done);
    });
}

/// A job whose driver was SIGKILLed (no trainer child, so no `pid` file)
/// used to stay `running` forever in `blut jobs`.
#[cfg(target_os = "linux")]
#[test]
fn a_job_whose_driver_died_is_reported_failed() {
    let (driver, exited) = spawn_driver_stand_in();
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(driver.pid as i32),
        nix::sys::signal::Signal::SIGKILL,
    )
    .unwrap();
    exited
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("driver stand-in exits");
    with_jobs_dir(|| {
        let id = "20261020-000000-000000005";
        write_state(id, JobState::Running).unwrap();
        write_driver_file(id, &driver);
        let job = list_jobs()
            .unwrap()
            .into_iter()
            .find(|j| j.id == id)
            .unwrap();
        assert_eq!(job.state, JobState::Failed);
        assert_eq!(live_driver(id), None);
    });
}

/// The record names this process while the guard lives and is removed
/// when it drops (the normal-exit path).
#[cfg(target_os = "linux")]
#[test]
fn driver_record_names_this_process_until_dropped() {
    with_jobs_dir(|| {
        let id = "20261020-000000-000000006";
        let guard = record_driver(id);
        assert_eq!(live_driver(id), Some(std::process::id()));
        drop(guard);
        assert!(read_driver(id).unwrap().is_none());
    });
}

/// A run that could not write its final state (full disk) left the job
/// `running` with no trace of its process, so it looked live forever.
#[test]
fn driver_record_outlives_a_run_that_never_left_running() {
    with_jobs_dir(|| {
        let id = "20261020-000000-000000007";
        write_state(id, JobState::Running).unwrap();
        drop(record_driver(id));
        assert!(read_driver(id).unwrap().is_some());
        write_state(id, JobState::Done).unwrap();
        drop(record_driver(id));
        assert!(read_driver(id).unwrap().is_none());
    });
}

// ── systemd units a job's stages were placed in ─────────────────

/// The record mirrors the Slurm one: one name per line, recorded once,
/// `.service` optional on the way in; a line that is not a unit name BLUT
/// gives a stage is never handed to `systemctl`.
#[test]
fn systemd_units_are_recorded_once_and_read_back() {
    with_jobs_dir(|| {
        let id = "20261030-000000-000000001";
        let dir = paths::job_dir(id).unwrap();
        assert!(systemd_unit_names(id).unwrap().is_empty());
        record_systemd_unit(&dir, "blut-train-12-1").unwrap();
        record_systemd_unit(&dir, "blut-train-12-1.service").unwrap();
        record_systemd_unit(&dir, "blut-eval-12-2").unwrap();
        assert!(record_systemd_unit(&dir, "x; rm -rf /").is_err());
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(SYSTEMD_UNITS_FILE))
            .unwrap();
        use std::io::Write;
        writeln!(f, "planted unit.service\n").unwrap();
        assert_eq!(
            systemd_unit_names(id).unwrap(),
            vec!["blut-train-12-1".to_string(), "blut-eval-12-2".to_string()]
        );
    });
}

#[test]
fn systemctl_show_blocks_parse_and_only_the_jobs_running_unit_counts() {
    let out = "Id=blut-a-1-1.service\nDescription=blut job J\nActiveState=active\n\n\
                   Id=blut-b-1-2.service\nDescription=blut-b-1-2.service\nActiveState=inactive\n\n\
                   Id=blut-c-1-3.service\nActiveState=deactivating\nDescription=blut job J\n\
                   \nId=blut-d-1-4.service\nDescription=blut job other\nActiveState=active\n";
    let units = parse_systemctl_show(out);
    assert_eq!(units.len(), 4);
    assert_eq!(
        units[2],
        ShownUnit {
            id: "blut-c-1-3.service".into(),
            active_state: "deactivating".into(),
            description: "blut job J".into(),
        }
    );
    let running: Vec<&str> = units
        .iter()
        .filter(|u| u.runs_for("blut job J"))
        .map(|u| u.id.as_str())
        .collect();
    // b is gone; d has the name pattern but belongs to another job.
    assert_eq!(running, ["blut-a-1-1.service", "blut-c-1-3.service"]);
    for state in ["inactive", "failed", "maintenance", ""] {
        let u = ShownUnit {
            id: "x.service".into(),
            active_state: state.into(),
            description: "blut job J".into(),
        };
        assert!(!u.runs_for("blut job J"), "{state}");
    }
}

#[test]
fn the_unit_description_names_the_job() {
    assert_eq!(
        systemd_unit_description(Path::new("/jobs/20261030-000000-000000001")),
        "blut job 20261030-000000-000000001"
    );
}

/// No record, no `systemctl` call, nothing to block or stop.
#[test]
fn a_job_without_units_has_none_live_and_no_blocker() {
    with_jobs_dir(|| {
        let id = "20261030-000000-000000002";
        write_state(id, JobState::Running).unwrap();
        // A job whose driver is gone: this process wrote its state.
        clear_driver(id).unwrap();
        assert!(live_systemd_units(id).unwrap().is_empty());
        assert_eq!(systemd_resume_blocker(id).unwrap(), None);
        assert!(cancel_systemd_units(id).unwrap().is_empty());
        assert_eq!(resume_blocker(id), None);
    });
}

// ── cgroup-v2 leaves a job's stages were placed in ─────────────

/// A process standing in for a stage left running in a leaf: reaped by a
/// thread as soon as it exits, so its pid stops existing then.
#[cfg(unix)]
fn orphan_in_fake_leaf(leaf: &Path) -> (u32, std::thread::JoinHandle<Option<i32>>) {
    let mut child = std::process::Command::new("sleep")
        .arg("60")
        .spawn()
        .expect("spawn sleep");
    let pid = child.id();
    std::fs::create_dir_all(leaf).unwrap();
    std::fs::write(leaf.join("cgroup.procs"), format!("{pid}\n")).unwrap();
    let reaper = std::thread::spawn(move || {
        use std::os::unix::process::ExitStatusExt as _;
        child.wait().ok().and_then(|s| s.signal())
    });
    (pid, reaper)
}

/// E2E follow-up: a stage contained in a cgroup-v2 leaf (no systemd user
/// bus) was not recorded, so a SIGKILLed driver left its trainer running
/// where `blut cancel` and `plan resume` could not see it. A plain
/// directory stands in for the leaf (`cgroup.procs` lists the process);
/// the live test in `containment::cgroup2` uses a real leaf.
#[cfg(unix)]
#[test]
fn a_recorded_cgroup_leaf_blocks_resume_until_cancel_stops_it() {
    with_jobs_dir(|| {
        let id = "20261030-000000-000000003";
        let dir = paths::job_dir(id).unwrap();
        write_state(id, JobState::Running).unwrap();
        // A job whose driver is gone: this process wrote its state.
        clear_driver(id).unwrap();
        let cg = tempfile::tempdir().unwrap();
        let leaf = cg.path().join("blut-train-77-1");
        let (pid, reaper) = orphan_in_fake_leaf(&leaf);
        record_cgroup_leaf(&dir, &leaf).unwrap();
        record_cgroup_leaf(&dir, &leaf).unwrap();
        assert_eq!(
            cgroup_leaf_paths(id).unwrap(),
            vec![leaf.clone()],
            "recorded once"
        );
        assert_eq!(live_cgroup_leaves(id).unwrap(), vec![leaf.clone()]);

        let why = resume_blocker(id).expect("a populated leaf blocks the resume");
        assert!(why.contains(&leaf.display().to_string()), "{why}");
        assert!(why.contains(&format!("blut cancel {id}")), "{why}");

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(cancel_job(id, std::time::Duration::from_secs(1)))
            .unwrap();
        assert_eq!(
            reaper.join().unwrap(),
            Some(nix::sys::signal::Signal::SIGTERM as i32),
            "the orphan was stopped with SIGTERM (pid {pid})"
        );
        assert!(live_cgroup_leaves(id).unwrap().is_empty());
        assert_eq!(resume_blocker(id), None);
        assert_eq!(read_state(id).unwrap(), JobState::Cancelled);
    });
}

/// Only the leaf recorded counts: a record that is not a leaf path BLUT
/// makes is refused or skipped, and a leaf recreated under the same name
/// (another inode) is not the job's.
#[cfg(unix)]
#[test]
fn only_the_recorded_cgroup_leaf_counts() {
    let job = tempfile::tempdir().unwrap();
    let cg = tempfile::tempdir().unwrap();
    assert!(record_cgroup_leaf(job.path(), Path::new("relative/blut-x-1-1")).is_err());
    assert!(record_cgroup_leaf(job.path(), &cg.path().join("bad name")).is_err());
    assert!(
        record_cgroup_leaf(job.path(), &cg.path().join("missing-1-1")).is_err(),
        "a leaf that does not exist has no inode to record"
    );
    let leaf = cg.path().join("blut-eval-9-2");
    let (pid, reaper) = orphan_in_fake_leaf(&leaf);
    let wrong_inode = leaf_inode(&leaf).unwrap() + 1;
    std::fs::write(
        job.path().join(CGROUP_LEAVES_FILE),
        format!(
            "{wrong_inode} {}\nnot-a-number {}\n7 ../escape/blut-x-1-1\n",
            leaf.display(),
            leaf.display()
        ),
    )
    .unwrap();
    assert!(live_cgroup_leaves_at(job.path()).unwrap().is_empty());
    assert_eq!(cgroup_resume_blocker_at("j", job.path()).unwrap(), None);
    assert!(
        cancel_cgroup_leaves_at(job.path(), std::time::Duration::from_secs(1))
            .unwrap()
            .is_empty(),
        "nothing recorded as this job's is signalled"
    );
    signal_pids(&[pid], true);
    assert!(reaper.join().unwrap().is_some());
}

/// The job directory reaches code running on the task `in_job` scopes,    /// The job directory reaches code running on the task `in_job` scopes,
/// and only there: not outside it, not on a task spawned from it.
#[cfg(target_os = "linux")]
#[test]
fn in_job_scopes_the_job_dir_to_its_task() {
    block_on(async {
        assert_eq!(current_job_dir(), None);
        let dir = PathBuf::from("/jobs/20261030-000000-000000003");
        let seen = in_job(dir.clone(), async {
            tokio::task::yield_now().await;
            let here = current_job_dir();
            let spawned = tokio::spawn(async { current_job_dir() }).await.unwrap();
            (here, spawned)
        })
        .await;
        assert_eq!(seen, (Some(dir), None));
        assert_eq!(current_job_dir(), None);
    });
}

/// The source of `text` without its test items: each `#[cfg(test)]` item,
/// a block (brace-matched) or one line, is left out.
fn without_test_items(text: &str) -> String {
    let mut out = String::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim() != "#[cfg(test)]" {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let mut depth = 0i64;
        for item in lines.by_ref() {
            depth += item.matches('{').count() as i64 - item.matches('}').count() as i64;
            let trimmed = item.trim();
            if trimmed.starts_with("#[") && depth == 0 {
                continue;
            }
            if depth <= 0 && (trimmed.ends_with(';') || trimmed.ends_with('}')) {
                break;
            }
        }
    }
    out
}

/// Every non-test source file under `src`, by its path relative to `src`.
fn engine_sources() -> Vec<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    let mut pending = vec![root.clone()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.is_dir() {
                if name != "tests" {
                    pending.push(path);
                }
                continue;
            }
            let test_file = name == "tests.rs"
                || name.starts_with("tests_")
                || name.ends_with("_tests.rs")
                || name.contains("_tests_");
            if !name.ends_with(".rs") || test_file {
                continue;
            }
            let rel = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let text = without_test_items(&std::fs::read_to_string(&path).unwrap());
            out.push((rel, text));
        }
    }
    out.sort();
    out
}

/// The body of `fn name(` in `text`, up to the next item at the same
/// indentation (empty when there is none).
fn body_of<'a>(text: &'a str, name: &str) -> &'a str {
    text.split(&format!("fn {name}("))
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .unwrap_or_default()
}

/// E6: every path that mints a job records its v2 custody
/// (`custody.json`, its inputs, the tenant marker:
/// docs/EXPORT_BOUNDARY.md §4.1) before anything else of it, and before
/// the run ledger records its start: `run_record::start_run` takes the
/// record's [`crate::custody::CustodyReceipt`], so a run start without a
/// record does not compile. Each non-test file that mints a job id is
/// listed with the file and call that record its custody, and each
/// surface that launches is listed with the route it takes (recipe, plan,
/// cookbook, exp trial and try, study, partition backfill, sweep,
/// schedule (a `recipe run` of its own), exp driver, smoke, hpo, k8s,
/// `blut run`, and both resumes, which judge into `resume-N`). A new
/// minting path or route fails here until it is listed; nothing but the
/// custody record writes either job marker. What each launch judges is
/// held by behaviour tests (`cli::launch_custody_tests`,
/// `k8s_run::custody_tests`, `custody::gate::tests`).
#[test]
fn every_path_that_mints_a_job_writes_a_v2_record() {
    // (the file that mints, the file that records its custody, the call)
    const MINTING: &[(&str, &str, &str)] = &[
        // `prepare_compiled_plan_launch`: every recipe, plan, GUI plan,
        // trial and preflight launch; it judges, and
        // `persist_launch_records` records first.
        (
            "cli/recipe/launch.rs",
            "cli/recipe/launch.rs",
            "judge_launch(",
        ),
        // `record_custody`: the record, and the refusal of a launch let
        // through only because it was Open that no longer is.
        (
            "cli/hpo.rs",
            "cli/hpo.rs",
            "recipe::record_custody(&custody, &job_id)",
        ),
        (
            "cli/k8s_run.rs",
            "cli/k8s_run.rs",
            "recipe::record_custody(&custody, &job_id)",
        ),
        // A trial and a smoke run mint the id, then launch through
        // `prepare_compiled_plan_launch` with it as a preset job id.
        (
            "exp/driver/run.rs",
            "exp/driver/gates.rs",
            "with_preset_job_id(",
        ),
        (
            "exp/preflight/smoke.rs",
            "exp/preflight/smoke.rs",
            "with_preset_job_id(",
        ),
    ];
    // (the surface, the route it launches by)
    const ROUTES: &[(&str, &str)] = &[
        ("cli/recipe/compile.rs", "prepare_compiled_plan_launch("),
        ("cli/recipe/compile.rs", "launch_compiled_plan("),
        ("cli/recipe.rs", "launch_compiled_plan("),
        ("cli/recipe.rs", "run_one_recipe("),
        ("cli/recipe/sweep.rs", "run_one_recipe("),
        ("cli/cookbook.rs", "launch_compiled_plan("),
        ("cli/run_cmd.rs", "launch_compiled_plan("),
        ("cli/recipe/ticket.rs", "launch_compiled_plan("),
        ("exp/driver/run.rs", "launch_trial_plan("),
        ("exp/preflight/smoke.rs", "launch_preflight_plan("),
        ("cli/study.rs", "hpo::run_hpo("),
        ("cli/mod.rs", "recipe::judge_resume("),
        ("cli/plan_resume_spec.rs", "recipe::judge_resume("),
    ];
    let sources = engine_sources();
    let text_of = |rel: &str| {
        sources
            .iter()
            .find(|(path, _)| path == rel)
            .map(|(_, text)| text.as_str())
            .unwrap_or_else(|| panic!("{rel} is not an engine source"))
    };
    let minting: Vec<&str> = sources
        .iter()
        .filter(|(rel, text)| rel != "jobs.rs" && text.contains("new_job_id()"))
        .map(|(rel, _)| rel.as_str())
        .collect();
    let mut listed: Vec<&str> = MINTING.iter().map(|(rel, _, _)| *rel).collect();
    listed.sort();
    assert_eq!(
        minting, listed,
        "a file mints job ids; list how it records the custody"
    );
    for (rel, recorder, call) in MINTING {
        assert!(
            text_of(recorder).contains(call),
            "{rel}: {recorder} has no `{call}`"
        );
    }
    for (rel, route) in ROUTES {
        assert!(
            text_of(rel).contains(route),
            "{rel} no longer calls {route}"
        );
    }
    // Every route ends in the one judged launch: each named entry hands
    // the plan on, `prepare_compiled_plan_launch` judges it before
    // writing anything, and `persist_launch_records` records first.
    let launch = text_of("cli/recipe/launch.rs");
    let ticket = text_of("cli/recipe/ticket.rs");
    let compile = text_of("cli/recipe/compile.rs");
    for (text, entry, next) in [
        (
            launch,
            "launch_compiled_plan",
            "prepare_compiled_plan_launch(",
        ),
        (ticket, "launch_trial_plan", "launch_compiled_plan("),
        (ticket, "launch_preflight_plan", "launch_compiled_plan("),
        (compile, "run_one_recipe", "run_one_recipe_resolved("),
        (compile, "run_one_recipe_resolved", "launch_compiled_plan("),
        (launch, "prepare_compiled_plan_launch", "judge_launch("),
    ] {
        assert!(
            body_of(text, entry).contains(next),
            "{entry} no longer reaches {next}"
        );
    }
    // The custody is recorded by `JudgedLaunch::record`, directly or
    // through `cli::recipe::record_custody`, which also refuses a launch
    // let through only because it was Open that no longer is.
    let recorded_at = |text: &str| {
        [".record()", "record_custody("]
            .iter()
            .filter_map(|call| text.find(call))
            .min()
    };
    let persist = body_of(text_of("cli/recipe.rs"), "persist_launch_records");
    match (recorded_at(persist), persist.find("start_run(")) {
        (Some(record), Some(start))
            if record < persist.find("write_").unwrap_or(usize::MAX) && record < start => {}
        _ => panic!("persist_launch_records does not record the custody first"),
    }
    // A run starts only where the custody was recorded first.
    for (rel, text) in &sources {
        if rel == "run_record.rs" || !text.contains("run_record::start_run(") {
            continue;
        }
        let record = recorded_at(text);
        let start = text.find("run_record::start_run(");
        assert!(
            matches!((record, start), (Some(r), Some(s)) if r < s),
            "{rel} starts a run before recording its custody"
        );
    }
    for (rel, text) in &sources {
        if rel == "jobs.rs" {
            continue;
        }
        for call in [
            "write_tenant(",
            "write_custody(",
            "write_launch_markers(",
            "write_markers_in(",
        ] {
            assert!(
                !text.contains(call),
                "{rel} calls `{call}`; a launch records its custody (custody::gate)"
            );
        }
    }
}

#[test]
fn test_items_are_left_out_of_a_source() {
    let text = "a\n#[cfg(test)]\nmod t;\nb\n#[cfg(test)]\n#[allow(x)]\nmod u {\n    fn f() {}\n}\nc\n#[cfg(test)]\nuse z::y;\nd\n";
    assert_eq!(without_test_items(text), "a\nb\nc\nd\n");
}

/// A launch's provenance records the folder it was launched from and its
/// home: what a relative or `~/` path in its arguments names, which the
/// export boundary resolves them against.
#[test]
fn launch_provenance_records_the_launch_folder_and_home() {
    let sandbox = crate::run_record::test_support::Sandbox::new();
    let job = "20270101-000000-000000901";
    crate::paths::job_dir(job).unwrap();
    write_provenance(job, None).unwrap();
    let recorded = read_provenance(job).unwrap().expect("written");
    let here = std::env::current_dir().unwrap();
    assert_eq!(recorded.cwd.as_deref(), here.to_str());
    assert_eq!(
        recorded.home.as_deref(),
        sandbox.root().join("home").to_str()
    );
}

/// G2: the numbers an export shows of a job (the web's `/api/jobs`) are
/// drawn from no line an export withholds. A step line marked restricted,
/// bare or forwarded inside a `stage_step` update, or a mark that is not a
/// string, counts for nothing there; the local summary still reads it.
#[test]
fn open_progress_draws_nothing_from_a_restricted_line() {
    with_jobs_dir(|| {
        let id = "test-open-progress";
        let dir = paths::job_dir(id).unwrap();
        let lines = [
            r#"{"kind":"step","step":10,"total":500,"loss":0.5,"lr":0.0001,"vram_mb":0}"#,
            r#"{"kind":"step","step":411,"total":500,"loss":0.07,"lr":0.0001,"vram_mb":0,"data_class":"restricted"}"#,
            r#"{"kind":"stage_step","node_idx":0,"stage_name":"train","update":{"kind":"step","step":412,"total":500,"loss":0.0831,"lr":0.0001,"vram_mb":0,"data_class":"restricted"}}"#,
            r#"{"kind":"stage_step","node_idx":0,"stage_name":"train","data_class":"restricted","update":{"kind":"step","step":413,"total":500,"loss":0.0832,"lr":0.0001,"vram_mb":0}}"#,
            r#"{"kind":"step","step":414,"total":500,"loss":0.0833,"lr":0.0001,"vram_mb":0,"data_class":7}"#,
            r#"{"kind":"done","final_loss":0.0812,"checkpoint_dir":"/x","data_class":"restricted"}"#,
        ];
        std::fs::write(dir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();
        write_state(id, JobState::Done).unwrap();
        let local = list_jobs().unwrap().pop().unwrap();
        assert_eq!(local.last_step, Some(414));
        assert_eq!(local.final_loss, Some(0.0812));
        assert_eq!(
            open_progress(id),
            ProgressNumbers {
                last_loss: Some(0.5),
                last_step: Some(10),
                final_loss: None,
            }
        );
        // An open mark counts.
        std::fs::write(
            dir.join("status.jsonl"),
            r#"{"kind":"stage_step","node_idx":0,"stage_name":"train","data_class":"internal","update":{"kind":"step","step":7,"total":9,"loss":0.25,"lr":0.0001,"vram_mb":0}}"#
                .to_string()
                + "\n",
        )
        .unwrap();
        assert_eq!(open_progress(id).last_step, Some(7));
        assert_eq!(
            open_progress("test-no-such-job"),
            ProgressNumbers::default()
        );
        assert!(!paths::jobs_dir().unwrap().join("test-no-such-job").exists());
        assert_eq!(
            open_progress(&format!(
                "../{}/{id}",
                dir.parent().unwrap().file_name().unwrap().to_str().unwrap()
            )),
            ProgressNumbers::default()
        );
    });
}
