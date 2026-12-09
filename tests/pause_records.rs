// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut pause`, `blut unpause` and their records (#142, P142-pause), through
//! the public CLI with a `systemctl` shim ($BLUT_SYSTEMCTL,
//! tests/fixtures/pause/systemctl-shim.sh): the records, which units are
//! frozen and thawed, the thaw before `blut cancel` stops a paused job, the
//! self-test refusal, the `paused` job state and the `plan resume` message.
//!
//! The live freezer self-test runs only with BLUT_REQUIRE_FREEZER_LIVE set.
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::framework::cookbook::Registry;
use blut::jobs::JobState;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const UNIT0: &str = "blut-pausetest-1-1";
const UNIT1: &str = "blut-pausetest-1-2";

/// Holds the test lock and points every BLUT state directory and the
/// `systemctl` program into a temp dir, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let shim = root.join("systemctl-shim.sh");
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pause/systemctl-shim.sh"),
            &shim,
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::create_dir_all(root.join("shim")).unwrap();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("BLUT_SYSTEMCTL", shim.into()),
            ("BLUT_SHIM_DIR", root.join("shim").into()),
            ("BLUT_BOOT_ID", "pause-records-boot".into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn shim(&self, name: &str) -> PathBuf {
        self.dir.path().join("shim").join(name)
    }

    /// Every `systemctl` call so far, one per line.
    fn argv(&self) -> Vec<String> {
        std::fs::read_to_string(self.shim("argv.log"))
            .unwrap_or_default()
            .lines()
            .map(String::from)
            .collect()
    }

    /// The calls that name one of the job's units (not the self-test's).
    fn job_calls(&self) -> Vec<String> {
        self.argv()
            .into_iter()
            .filter(|line| line.contains(UNIT0) || line.contains(UNIT1))
            .collect()
    }

    /// A running job whose node 0 and node 1 each run in one recorded unit.
    fn running_job(&self) -> String {
        let job = blut::jobs::new_job_id();
        blut::jobs::write_state(&job, JobState::Running).unwrap();
        let job_dir = blut::jobs::job_dir_path(&job).unwrap();
        for (node, unit) in [(0, UNIT0), (1, UNIT1)] {
            blut::jobs::record_systemd_unit(&job_dir, unit).unwrap();
            blut::jobs::record_systemd_unit_for_node(&job_dir, node, unit).unwrap();
        }
        // The shim describes every unit as this job's
        // (`jobs::systemd_unit_description`: `blut job <job dir name>`).
        std::fs::write(self.shim("job"), &job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

async fn blut(args: &[&str]) -> anyhow::Result<()> {
    let mut argv = vec!["blut"];
    argv.extend_from_slice(args);
    blut::cli::run_from(Registry::new(), argv).await
}

fn position(lines: &[String], needle: &str) -> usize {
    lines
        .iter()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("no call with {needle:?} in {lines:#?}"))
}

fn job_state(job: &str) -> JobState {
    blut::jobs::list_jobs()
        .unwrap()
        .into_iter()
        .find(|j| j.id == job)
        .expect("job listed")
        .state
}

#[tokio::test]
async fn pause_writes_records_and_freezes_every_unit() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    blut(&["pause", &job, "--reason", "maintenance"])
        .await
        .expect("pause");

    assert_eq!(blut::pause::paused_nodes(&job).unwrap(), vec![0, 1]);
    assert!(
        sandbox
            .dir
            .path()
            .join(format!("admission/pause/{job}/0.json"))
            .is_file(),
        "records live under the admission state dir"
    );
    for (node, unit) in [(0, UNIT0), (1, UNIT1)] {
        let record = blut::pause::read_pause(&job, node)
            .unwrap()
            .expect("record");
        assert_eq!(record.reason.as_deref(), Some("maintenance"));
        assert_eq!(record.units, vec![format!("{unit}.service")]);
        assert!(record.by.contains('@'), "{}", record.by);
        assert!(record.paused_unix_ms > 0);
        assert!(
            sandbox.shim(&format!("frozen/{unit}.service")).exists(),
            "{unit} frozen"
        );
    }
    let calls = sandbox.argv();
    position(&calls, "freeze -- blut-freezer-selftest-");
    let freeze0 = position(&calls, &format!("freeze -- {UNIT0}.service"));
    let freeze1 = position(&calls, &format!("freeze -- {UNIT1}.service"));
    assert!(
        position(&calls, "freeze -- blut-freezer-selftest-") < freeze0.min(freeze1),
        "the self-test runs before any job unit is frozen: {calls:#?}"
    );
    assert_eq!(
        blut::pause::list_all().unwrap().len(),
        2,
        "list_all sees both nodes"
    );
}

#[tokio::test]
async fn pause_node_freezes_only_that_nodes_unit() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    blut(&["pause", &job, "--node", "1"]).await.expect("pause");
    assert_eq!(blut::pause::paused_nodes(&job).unwrap(), vec![1]);
    let freezes: Vec<String> = sandbox
        .job_calls()
        .into_iter()
        .filter(|line| line.contains(" freeze "))
        .collect();
    assert_eq!(
        freezes,
        vec![format!("--user freeze -- {UNIT1}.service")],
        "only node 1's unit is frozen"
    );
    assert!(!sandbox.shim(&format!("frozen/{UNIT0}.service")).exists());
}

#[tokio::test]
async fn unpause_thaws_and_clears() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    blut(&["pause", &job]).await.expect("pause");
    blut(&["unpause", &job]).await.expect("unpause");
    assert!(blut::pause::paused_nodes(&job).unwrap().is_empty());
    assert!(
        !sandbox
            .dir
            .path()
            .join(format!("admission/pause/{job}"))
            .exists()
    );
    let calls = sandbox.job_calls();
    for unit in [UNIT0, UNIT1] {
        let froze = position(&calls, &format!("freeze -- {unit}.service"));
        let thawed = position(&calls, &format!("thaw -- {unit}.service"));
        assert!(froze < thawed, "{calls:#?}");
        assert!(!sandbox.shim(&format!("frozen/{unit}.service")).exists());
    }
    let err = blut(&["unpause", &job])
        .await
        .expect_err("nothing left to unpause");
    assert!(err.to_string().contains("is not paused"), "{err:#}");
}

#[tokio::test]
async fn unpause_node_leaves_the_other_nodes_paused() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    blut(&["pause", &job]).await.expect("pause");
    blut(&["unpause", &job, "--node", "0"])
        .await
        .expect("unpause node 0");
    assert_eq!(blut::pause::paused_nodes(&job).unwrap(), vec![1]);
    assert!(!sandbox.shim(&format!("frozen/{UNIT0}.service")).exists());
    assert!(sandbox.shim(&format!("frozen/{UNIT1}.service")).exists());
}

#[tokio::test]
async fn cancel_of_a_paused_job_thaws_before_it_stops() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    blut(&["pause", &job]).await.expect("pause");
    blut(&["cancel", &job]).await.expect("cancel");

    let calls = sandbox.job_calls();
    let thaw = position(&calls, " thaw -- ");
    let stop = position(&calls, " stop -- ");
    assert!(
        thaw < stop,
        "the units are thawed before they are stopped: {calls:#?}"
    );
    for unit in [UNIT0, UNIT1] {
        assert!(
            calls[thaw].contains(&format!("{unit}.service")),
            "{calls:#?}"
        );
        assert!(
            calls[stop].contains(&format!("{unit}.service")),
            "{calls:#?}"
        );
    }
    assert!(
        blut::pause::paused_nodes(&job).unwrap().is_empty(),
        "cancel removes the pause records"
    );
    assert_eq!(blut::jobs::read_state(&job).unwrap(), JobState::Cancelled);
}

#[tokio::test]
async fn a_failed_self_test_refuses_pause() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    std::fs::write(sandbox.shim("freeze_broken"), "").unwrap();
    let err = blut(&["pause", &job])
        .await
        .expect_err("no working freezer, no pause");
    let message = format!("{err:#}");
    assert!(message.contains("self-test"), "{message}");
    assert!(blut::pause::paused_nodes(&job).unwrap().is_empty());
    assert!(
        !sandbox
            .job_calls()
            .iter()
            .any(|line| line.contains(" freeze ")),
        "no job unit was touched"
    );
    // The failure is cached for this boot: no second self-test.
    let selftests = |calls: &[String]| {
        calls
            .iter()
            .filter(|l| l.contains("freeze -- blut-freezer-selftest-"))
            .count()
    };
    let before = selftests(&sandbox.argv());
    blut(&["pause", &job]).await.expect_err("still refused");
    assert_eq!(selftests(&sandbox.argv()), before);
}

#[tokio::test]
async fn paused_nodes_drive_the_paused_job_state() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    assert_eq!(job_state(&job), JobState::Running);
    blut(&["pause", &job, "--node", "0"]).await.expect("pause");
    assert_eq!(job_state(&job), JobState::Paused);
    let summary = blut::jobs::list_jobs()
        .unwrap()
        .into_iter()
        .find(|j| j.id == job)
        .unwrap();
    // `blut jobs --json` prints these rows.
    assert_eq!(serde_json::to_value(&summary).unwrap()["state"], "paused");
    blut(&["jobs", "--json"]).await.expect("blut jobs --json");
    blut(&["unpause", &job]).await.expect("unpause");
    assert_eq!(job_state(&job), JobState::Running);
}

#[tokio::test]
async fn plan_resume_of_a_paused_live_job_says_unpause() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    // This test process stands in for the job's live driver.
    let _driver = blut::jobs::record_driver(&job);
    blut(&["pause", &job]).await.expect("pause");
    let err = blut(&["plan", "resume", &job])
        .await
        .expect_err("a paused live job is not resumed");
    assert!(
        format!("{err:#}").contains(&format!("job {job} is paused; run blut unpause {job}")),
        "{err:#}"
    );
}

#[tokio::test]
async fn pause_and_unpause_need_no_identity() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    let saved: Vec<_> = ["USER", "USERNAME", "LOGNAME"]
        .iter()
        .map(|key| (*key, std::env::var_os(key)))
        .collect();
    for (key, _) in &saved {
        // SAFETY: TEST_LOCK (held by the sandbox) serializes env mutation.
        unsafe { std::env::remove_var(key) };
    }
    let paused = blut(&["pause", &job]).await;
    let record = blut::pause::read_pause(&job, 0);
    let unpaused = blut(&["unpause", &job]).await;
    for (key, value) in saved {
        if let Some(value) = value {
            // SAFETY: as above.
            unsafe { std::env::set_var(key, value) };
        }
    }
    paused.expect("pause needs no user or RBAC identity");
    assert!(record.unwrap().unwrap().by.starts_with("unknown@"));
    unpaused.expect("unpause needs none either");
}

#[tokio::test]
async fn pause_refuses_unknown_and_finished_jobs() {
    let sandbox = Sandbox::new();
    let job = sandbox.running_job();
    let err = blut(&["pause", "no-such-job"])
        .await
        .expect_err("unknown job");
    assert!(format!("{err:#}").contains("no-such-job"), "{err:#}");
    blut::jobs::write_state(&job, JobState::Done).unwrap();
    let err = blut(&["pause", &job]).await.expect_err("finished job");
    assert!(format!("{err:#}").contains("already finished"), "{err:#}");
    assert!(blut::pause::paused_nodes(&job).unwrap().is_empty());
}

/// The live self-test on this host's user systemd: a transient `sleep` unit
/// in `blut-selftest.slice` is frozen, thawed and stopped.
#[test]
fn live_freezer_self_test() {
    if std::env::var_os("BLUT_REQUIRE_FREEZER_LIVE").is_none() {
        eprintln!("skipped: set BLUT_REQUIRE_FREEZER_LIVE=1 to run the live freezer self-test");
        return;
    }
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let shim = std::env::var_os("BLUT_SYSTEMCTL");
    // SAFETY: TEST_LOCK serializes env mutation; restored below.
    unsafe { std::env::remove_var("BLUT_SYSTEMCTL") };
    let outcome =
        blut::containment::freezer::self_test(blut::containment::freezer::DEFAULT_SELFTEST_SLICE);
    if let Some(shim) = shim {
        // SAFETY: as above.
        unsafe { std::env::set_var("BLUT_SYSTEMCTL", shim) };
    }
    outcome.expect("BLUT_REQUIRE_FREEZER_LIVE is set, so the freezer must work here");
}
