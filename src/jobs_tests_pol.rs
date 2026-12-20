// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! #243: a launch killed between writing `state = running` and recording its
//! driver read `running` forever. Writing `running` now records the writer as
//! the job's driver, so a launch killed at any later point has a dead driver
//! on record and reads `failed` at once.

use super::*;

const CHILD_ENV: &str = "BLUT_TEST_POL_LEDGER_CHILD_JOB";

#[cfg(unix)]
fn with_jobs_dir<F: FnOnce(&Path)>(f: F) {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let prev = std::env::var_os("LAMU_TRAIN_JOBS_DIR");
    // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
    unsafe { std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path()) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(td.path())));
    // SAFETY: TEST_ENV_LOCK is still held.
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

/// The launch half of the test below, run in a child process: write the
/// job's state as a launch does, then die before anything else runs.
#[test]
fn launch_killed_after_its_state_write_child() {
    let Some(job) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    write_state(&job.to_string_lossy(), JobState::Running).unwrap();
    std::process::exit(0);
}

/// A launch that wrote `state = running` and died before `record_driver`
/// (#243) reads failed at once, not running forever.
#[cfg(unix)]
#[test]
fn a_launch_killed_before_recording_its_driver_reads_failed() {
    with_jobs_dir(|jobs| {
        let id = "20261213-171340-997726488";
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "jobs::tests_pol::launch_killed_after_its_state_write_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, id)
            .env("LAMU_TRAIN_JOBS_DIR", jobs)
            .status()
            .unwrap();
        assert!(status.success(), "{status}");
        assert_eq!(read_state(id).unwrap(), JobState::Running);
        assert!(!jobs.join(id).join("pid").exists());
        let listed: Vec<_> = list_jobs()
            .unwrap()
            .into_iter()
            .map(|j| (j.id, j.state))
            .collect();
        assert_eq!(listed, [(id.to_string(), JobState::Failed)]);
    });
}

/// The writer of `running` is on record as the driver while it lives, so
/// the job reads running and `record_driver`'s guard then takes over.
#[cfg(unix)]
#[test]
fn writing_running_records_the_writer_as_driver() {
    with_jobs_dir(|_| {
        let id = "running-records-driver";
        write_state(id, JobState::Running).unwrap();
        let driver = read_driver(id).unwrap().expect("a driver on record");
        assert_eq!(driver.pid, std::process::id());
        assert_eq!(list_jobs().unwrap()[0].state, JobState::Running);
        let guard = record_driver(id);
        write_state(id, JobState::Done).unwrap();
        drop(guard);
        assert_eq!(read_driver(id).unwrap(), None, "the guard clears it");
        assert_eq!(list_jobs().unwrap()[0].state, JobState::Done);
    });
}
