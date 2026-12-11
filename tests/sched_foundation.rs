// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.4 scheduling foundation (SCH-FND, docs/HOST_SCHEDULING.md) through
//! the public API and the CLI (`blut::cli::run_from`, in-process).
//!
//! The parsing and serde cases are portable. The CLI cases are Unix only (the
//! commands are `sh` and the state directories are pinned through XDG
//! variables); the ones with flocks, shims or signals are Linux only. Every
//! CLI case pins every state directory into a temp dir and runs with
//! containment off and a `systemctl` that is a shim or absent.

use blut::config::broker::BrokerConfig;
use blut::config::broker::classes::CpuWeight;
use blut_types::admission::QueueClass;
use blut_types::queue::{QueueEntry, QueueSnapshot};
use blut_types::sched::{
    BackfillMode, CancelOrigin, QueuePolicyName, SupersedeTag, TicketMeta, normalize_project,
    supersede_key,
};

fn parse(text: &str) -> Result<BrokerConfig, String> {
    toml::from_str::<BrokerConfig>(text).map_err(|e| e.to_string())
}

// ── Config ──────────────────────────────────────────────────────────────────

#[test]
fn every_scheduling_key_parses() {
    let cfg = parse(
        r#"
[queue]
policy = "wspt"
backfill = "easy"
unknown_estimate = "45m"
reserve_depth = 2
freezer_selftest_slice = "selftest.slice"

[queue.max_wait]
batch = "12h"

[queue.weights]
batch = 2

[queue.hybrid]
time = 3

[queue.fair_share]
enabled = true
half_life = "2h"
weights = { "github.com/o/r" = 4 }
cap_permille = 500

[queue.default_needs]
batch = "cpu=1,ram=2G"

[queue.supersede]
mode = "enforce"
protect = ["refs/heads/main"]

[queue.class.batch]
cpu_weight = "idle"
oom_score_adjust = 1000
cpu_quota_from_needs = false
"#,
    )
    .unwrap();
    let queue = &cfg.queue;
    assert_eq!(
        queue.policy(),
        QueuePolicyName::Wspt,
        "wspt parses; using it is refused"
    );
    assert_eq!(queue.backfill_mode(), BackfillMode::Easy);
    assert_eq!(
        queue.max_wait(QueueClass::Batch),
        Some(std::time::Duration::from_secs(12 * 3600))
    );
    assert_eq!(queue.class_weight(QueueClass::Batch), 2);
    assert_eq!(queue.fair_share().cap_permille, Some(500));
    assert_eq!(queue.supersede().protect(), ["refs/heads/main".to_string()]);
    let batch = queue.class_settings(QueueClass::Batch).unwrap();
    assert_eq!(batch.cpu_weight, Some(CpuWeight::Idle));
    assert!(!batch.cpu_quota_from_needs);
    assert!(
        queue
            .class_settings(QueueClass::Ci)
            .is_none_or(|ci| ci.cpu_quota_from_needs),
        "cpu_quota_from_needs defaults on"
    );
}

#[test]
fn backfill_still_takes_bools() {
    for (text, mode) in [
        ("true", BackfillMode::Conservative),
        ("false", BackfillMode::Off),
    ] {
        let cfg = parse(&format!("[queue]\nbackfill = {text}\n")).unwrap();
        assert_eq!(cfg.queue.backfill_mode(), mode);
        assert_eq!(cfg.queue.backfill(), text == "true");
    }
}

#[test]
fn config_refusals_name_what_is_wrong() {
    for (text, want) in [
        ("[queue]\npolcy = \"wspt\"\n", "did you mean `policy`"),
        (
            "[queue.supersede]\nmode = \"enforce\"\n",
            "needs an explicit `protect` key",
        ),
        (
            "[presence]\nprofile = \"desk\"\n",
            "[presence] is not implemented in this build (S2b)",
        ),
        (
            "[protect]\nunits = []\n",
            "[protect] is not implemented in this build (S1c)",
        ),
        (
            "[queue.class.batch]\noom_score_adjust = -1\n",
            "cannot lower",
        ),
        ("[queue.class.batch]\noom_score_adjust = 1001\n", "0..=1000"),
        (
            "[queue.default_needs]\nbatch = \"cpu=1,gpu=1\"\n",
            "must not inject gpu",
        ),
        (
            "[queue.default_needs]\nci = \"vram=8G\"\n",
            "must not inject gpu",
        ),
    ] {
        let err = parse(text).unwrap_err();
        assert!(err.contains(want), "{text}: {err}");
    }
    // An unknown policy lists the five there are.
    let err = parse("[queue]\npolicy = \"lifo\"\n").unwrap_err();
    for name in QueuePolicyName::ALL {
        assert!(err.contains(name.as_str()), "{name}: {err}");
    }
    // The one key another unit reads stays accepted.
    let cfg = parse("[queue]\nfreezer_selftest_slice = \"s.slice\"\n").unwrap();
    assert_eq!(cfg.queue.policy(), QueuePolicyName::Fifo);
}

// ── Ticket metadata and legacy records ──────────────────────────────────────

#[test]
fn ticket_metadata_round_trips_and_refuses_priority_9() {
    let meta = TicketMeta::new()
        .with_project("p")
        .with_priority(5)
        .unwrap()
        .with_supersede(SupersedeTag::new("k", 3).with_ref_name("refs/heads/x"))
        .with_freezable(true)
        .with_after(vec!["J".into()]);
    let json = serde_json::to_string(&meta).unwrap();
    assert_eq!(serde_json::from_str::<TicketMeta>(&json).unwrap(), meta);
    assert!(TicketMeta::new().with_priority(9).is_err());
    assert!(serde_json::from_str::<TicketMeta>(r#"{"priority":9}"#).is_err());
    assert_eq!(serde_json::to_string(&TicketMeta::new()).unwrap(), "{}");
}

#[test]
fn legacy_queue_records_parse_with_defaults() {
    let entry: QueueEntry = serde_json::from_str(
        r#"{"job_id":"j","node_idx":0,"class":"batch","needs":{"cpu_millis":1000,"ram_bytes":0,
            "gpu":{"count":0,"min_vram_mib":0},"io":null,"pools":{}},"enqueued_unix_ms":5,
            "state":"waiting","holds":[],"lease_id":null,"pid":1,"boot_id":null,"host":"h"}"#,
    )
    .unwrap();
    assert!(entry.meta.is_none() && entry.estimate.is_none() && entry.engine.is_none());
    assert!(!entry.backfilled && entry.parent.is_none() && entry.timeout_ms.is_none());
    let snapshot: QueueSnapshot = serde_json::from_str(
        r#"{"schema":"blut.queue/v1","generated_unix_ms":1,"host":"h","jobs":[],"pools":[]}"#,
    )
    .unwrap();
    assert!(snapshot.presence.is_none());
    assert_eq!(
        serde_json::to_string(&snapshot).unwrap(),
        r#"{"schema":"blut.queue/v1","generated_unix_ms":1,"host":"h","jobs":[],"pools":[]}"#,
        "byte-identical without the new fields"
    );
}

#[test]
fn projects_and_supersede_keys() {
    for url in [
        "https://github.com/o/r.git",
        "ssh://git@github.com/o/r",
        "git@github.com:o/r.git",
    ] {
        assert_eq!(normalize_project(url), "github.com/o/r", "{url}");
    }
    assert_ne!(
        normalize_project("local:/home/a/Projects/X/code"),
        normalize_project("local:/home/a/Projects/Y/code")
    );
    assert_ne!(
        supersede_key("p", "ci", Some("refs/heads/a")),
        supersede_key("p", "ci", Some("refs/heads/b"))
    );
}

#[test]
fn cancel_origins_name_no_signal() {
    for origin in [
        CancelOrigin::user("me@box"),
        CancelOrigin::supersede("job-2"),
        CancelOrigin::cascade("job-0"),
    ] {
        let json = serde_json::to_string(&origin).unwrap();
        assert_eq!(serde_json::from_str::<CancelOrigin>(&json).unwrap(), origin);
    }
    assert!(serde_json::from_str::<CancelOrigin>(r#"{"origin":"sigterm"}"#).is_err());
}

// ── The CLI ─────────────────────────────────────────────────────────────────

#[cfg(unix)]
mod cli {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use blut::framework::cookbook::Registry;

    /// One test at a time: each mutates the process environment, and the
    /// signal case must not cancel anyone else's run.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(super) struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        /// A sandbox with `broker` as its broker.toml (none for `None`).
        pub(super) fn new(broker: Option<&str>) -> Self {
            let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().to_path_buf();
            for sub in ["home", "work"] {
                std::fs::create_dir_all(root.join(sub)).unwrap();
            }
            if let Some(broker) = broker {
                std::fs::write(root.join("broker.toml"), broker).unwrap();
            }
            let mut sandbox = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            for (key, sub) in [
                ("HOME", "home"),
                ("BLUT_ADMISSION_DIR", "admission"),
                ("BLUT_BROKER_CONFIG", "broker.toml"),
                ("BLUT_ADMISSION_READINGS", "readings.json"),
                ("BLUT_SYSTEMCTL", "no-systemctl"),
                ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
                ("BLUT_REGISTRY_DB", "registry.db"),
                ("BLUT_EXP_STATE_DIR", "exp-state"),
                ("BLUT_EXP_DIR", "exp"),
                ("LAMU_TRAIN_JOBS_DIR", "jobs"),
                ("LAMU_TRAIN_DATA_DIR", "data"),
                ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
                ("XDG_DATA_HOME", "xdg-data"),
                ("XDG_CACHE_HOME", "xdg-cache"),
                ("XDG_CONFIG_HOME", "xdg-config"),
                ("XDG_STATE_HOME", "xdg-state"),
                ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ] {
                sandbox.set(key, Some(root.join(sub).into()));
            }
            sandbox.set("BLUT_BOOT_ID", Some("sched-foundation-boot".into()));
            sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
            sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
            sandbox.set("BLUT_REMOTE_CACHE", None);
            sandbox
        }

        pub(super) fn set(&mut self, key: &'static str, value: Option<OsString>) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }

        pub(super) fn path(&self) -> &Path {
            self.dir.path()
        }

        pub(super) fn jobs(&self) -> Vec<PathBuf> {
            let Ok(entries) = std::fs::read_dir(self.path().join("jobs")) else {
                return Vec::new();
            };
            let mut jobs: Vec<PathBuf> = entries
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_dir())
                .collect();
            jobs.sort();
            jobs
        }

        pub(super) fn job(&self) -> PathBuf {
            let jobs = self.jobs();
            assert_eq!(jobs.len(), 1, "{jobs:?}");
            jobs.into_iter().next().unwrap()
        }

        /// Every `*.json` under `admission/<sub>`, parsed.
        pub(super) fn entries(&self, sub: &str) -> Vec<serde_json::Value> {
            let Ok(read) = std::fs::read_dir(self.path().join("admission").join(sub)) else {
                return Vec::new();
            };
            read.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.extension().is_some_and(|x| x == "json")
                        && !p.file_name().unwrap().to_string_lossy().starts_with('.')
                })
                .filter_map(|p| serde_json::from_slice(&std::fs::read(p).ok()?).ok())
                .collect()
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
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

    /// Run `blut <args>` on a runtime of its own.
    pub(super) fn blut(args: &[&str]) -> anyhow::Result<()> {
        let mut argv = vec!["blut".to_string()];
        argv.extend(args.iter().map(|a| a.to_string()));
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
            .block_on(blut::cli::run_from(Registry::new(), argv))
    }

    pub(super) fn wait_for(what: &str, within: Duration, mut cond: impl FnMut() -> bool) {
        let deadline = Instant::now() + within;
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn launch_json(job: &Path) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(job.join("launch.json")).unwrap()).unwrap()
    }

    #[test]
    fn every_stub_command_says_it_is_not_implemented_and_who_implements_it() {
        let _sandbox = Sandbox::new(None);
        for (args, package) in [
            (&["host", "show"][..], "S1b-host-show"),
            (&["host", "show", "--json"][..], "S1b-host-show"),
            (&["host", "setup"][..], "S1c-host-setup"),
            (&["host", "setup", "--apply"][..], "S1c-host-setup"),
            (&["host", "presence", "show"][..], "S2b-presence-state"),
            (
                &["host", "presence", "set", "away", "--for", "1h"][..],
                "S2b-presence-state",
            ),
            (&["host", "presence", "clear"][..], "S2b-presence-state"),
            (
                &["queue", "tick", "--dry-run", "--json"][..],
                "S2c-tick-freeze",
            ),
            (&["queue", "install-tick"][..], "S2c-tick-freeze"),
            (&["queue", "simulate", "--policy", "wspt"][..], "S3-sim"),
            (&["queue", "trace", "export"][..], "S3-sim"),
            (&["queue", "prune-jobs", "--dry-run"][..], "S5-retention"),
        ] {
            let err = blut(args).expect_err("a stub fails");
            assert_eq!(
                err.to_string(),
                format!("not implemented in this build ({package})"),
                "{args:?}"
            );
            assert_ne!(blut::cli::exit_code_of(&err), 0);
        }
    }

    #[test]
    fn freezable_is_refused_outside_plain_batch_work() {
        let _sandbox = Sandbox::new(None);
        for (args, why) in [
            (&["--class", "ci"][..], "class ci"),
            (&["--class", "interactive"][..], "class interactive"),
            (
                &["--class", "batch", "--pool", "licence"][..],
                "pool licence",
            ),
            (&["--class", "batch", "--needs", "gpu=1"][..], "a GPU"),
        ] {
            let mut argv = vec!["run", "--freezable"];
            argv.extend_from_slice(args);
            argv.extend_from_slice(&["--", "/bin/sh", "-c", "exit 0"]);
            let err = blut(&argv).expect_err("refused");
            assert_eq!(blut::cli::exit_code_of(&err), 2, "{args:?}: {err:#}");
            let text = format!("{err:#}");
            assert!(
                text.contains("--freezable") && text.contains(why),
                "{args:?}: {text}"
            );
        }
        let _ = _sandbox;
    }

    #[test]
    fn freezable_batch_work_runs_and_is_recorded() {
        let sandbox = Sandbox::new(None);
        blut(&[
            "run",
            "--freezable",
            "--class",
            "batch",
            "--retain",
            "2d",
            "--",
            "/bin/sh",
            "-c",
            "exit 0",
        ])
        .expect("accepted");
        let launch = launch_json(&sandbox.job());
        assert_eq!(launch["class"], "batch");
        assert_eq!(launch["ticket"]["freezable"], true, "{launch}");
        assert_eq!(launch["retain_secs"], 2 * 86_400);
    }

    #[test]
    fn queue_default_needs_fill_a_launch_that_declares_none() {
        let sandbox = Sandbox::new(Some(
            "[queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n\n\
             [queue.default_needs]\nbatch = \"cpu=1,ram=64M\"\n",
        ));
        blut(&["run", "--class", "batch", "--", "/bin/sh", "-c", "exit 0"]).expect("runs");
        let launch = launch_json(&sandbox.job());
        assert_eq!(launch["default_needs"]["cpu_millis"], 1000, "{launch}");
        assert_eq!(launch["default_needs"]["ram_bytes"], 64 << 20);
    }

    /// The ticket's metadata reaches the ticket, the lease, `launch.json` and
    /// the queue snapshot `blut queue status --json` prints.
    #[test]
    fn ticket_metadata_reaches_ticket_lease_launch_and_queue_view() {
        let sandbox = Sandbox::new(Some(
            "[queue]\nlegacy_gpu_lock = false\n\n[queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n\n\
             [[rules]]\nname = \"gate\"\nmetric = \"load1\"\ncmp = \"<=\"\nlimit = 1\n",
        ));
        let readings = sandbox.path().join("readings.json");
        std::fs::write(&readings, r#"{"load1": 9}"#).unwrap();
        let started = sandbox.path().join("work/started");
        let release = sandbox.path().join("work/release");
        let script = format!(
            "touch '{}'; while [ ! -e '{}' ]; do sleep 0.05; done",
            started.display(),
            release.display()
        );
        let run = std::thread::spawn(move || {
            blut(&[
                "run",
                "--priority",
                "5",
                "--project",
                "p",
                "--supersede",
                "k",
                "--supersede-ref",
                "refs/heads/x",
                "--generation",
                "3",
                "--freezable",
                "--class",
                "batch",
                "--after",
                "J",
                "--retain",
                "2d",
                "--wait",
                "120s",
                "--",
                "/bin/sh",
                "-c",
                &script,
            ])
        });
        let want = serde_json::json!({
            "project": "p",
            "priority": 5,
            "supersede": {"key": "k", "generation": 3, "ref_name": "refs/heads/x"},
            "freezable": true,
            "after": ["J"],
        });
        wait_for("the held ticket", Duration::from_secs(60), || {
            !sandbox.entries("tickets").is_empty()
        });
        let tickets = sandbox.entries("tickets");
        assert_eq!(tickets[0]["meta"], want, "{tickets:?}");
        let snapshot = serde_json::to_value(blut::queue::snapshot().unwrap()).unwrap();
        assert_eq!(snapshot["jobs"][0]["nodes"][0]["meta"], want, "{snapshot}");
        let launch = launch_json(&sandbox.job());
        assert_eq!(launch["ticket"], want, "{launch}");
        assert_eq!(launch["retain_secs"], 2 * 86_400);

        std::fs::write(&readings, r#"{"load1": 0}"#).unwrap();
        wait_for("the node to start", Duration::from_secs(60), || {
            started.exists()
        });
        let leases = sandbox.entries("leases");
        assert_eq!(leases.len(), 1, "{leases:?}");
        assert_eq!(leases[0]["meta"], want, "{leases:?}");
        assert!(
            leases[0]["engine"]
                .as_str()
                .is_some_and(|e| e.starts_with("0.4")),
            "{leases:?}"
        );
        let snapshot = serde_json::to_value(blut::queue::snapshot().unwrap()).unwrap();
        assert_eq!(snapshot["jobs"][0]["nodes"][0]["meta"], want, "{snapshot}");
        std::fs::write(&release, "").unwrap();
        run.join().unwrap().expect("the run ends");
    }

    /// A `systemctl` shim that logs each call with whether the job's
    /// `cancel_origin.json` existed, then answers like
    /// tests/fixtures/pause/systemctl-shim.sh.
    #[cfg(target_os = "linux")]
    fn order_shim(sandbox: &mut Sandbox, job_dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let shim_dir = sandbox.path().join("shim");
        std::fs::create_dir_all(&shim_dir).unwrap();
        let job = job_dir.file_name().unwrap().to_string_lossy().into_owned();
        std::fs::write(shim_dir.join("job"), &job).unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pause/systemctl-shim.sh");
        let log = shim_dir.join("order.log");
        let script = shim_dir.join("systemctl");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nif [ -e '{origin}' ]; then o=yes; else o=no; fi\n\
                 echo \"origin=$o $*\" >> '{log}'\nexec sh '{fixture}' \"$@\"\n",
                origin = job_dir
                    .join(blut_types::sched::CANCEL_ORIGIN_FILE)
                    .display(),
                log = log.display(),
                fixture = fixture.display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        sandbox.set("BLUT_SYSTEMCTL", Some(script.into()));
        sandbox.set("BLUT_SHIM_DIR", Some(shim_dir.into()));
        log
    }

    /// A job that reads as running, with one recorded unit.
    #[cfg(target_os = "linux")]
    fn running_job(id: &str) -> PathBuf {
        blut::jobs::write_state(id, blut::jobs::JobState::Running).unwrap();
        let dir = blut::jobs::job_dir_path(id).unwrap();
        blut::jobs::record_systemd_unit(&dir, "blut-sched-cancel-1-1").unwrap();
        dir
    }

    #[cfg(target_os = "linux")]
    fn origin_of(job_dir: &Path) -> Option<serde_json::Value> {
        let bytes = std::fs::read(job_dir.join(blut_types::sched::CANCEL_ORIGIN_FILE)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn blut_cancel_records_the_user_before_anything_is_stopped() {
        let mut sandbox = Sandbox::new(None);
        let id = "20261211-120000-000000001";
        let job_dir = running_job(id);
        let log = order_shim(&mut sandbox, &job_dir);
        blut(&["cancel", id]).expect("cancel");
        let origin = origin_of(&job_dir).expect("a record");
        assert_eq!(origin["origin"], "user", "{origin}");
        assert!(origin["by"].as_str().unwrap().contains('@'));
        let calls = std::fs::read_to_string(&log).unwrap();
        assert!(!calls.is_empty(), "the unit was stopped through the shim");
        assert!(
            calls.lines().all(|l| l.starts_with("origin=yes")),
            "recorded before the first systemctl call:\n{calls}"
        );
        assert_eq!(
            blut::jobs::read_state(id).unwrap(),
            blut::jobs::JobState::Cancelled
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_tui_cancel_records_the_user_first_too() {
        // blut-tui's Queue view cancels through cancel_by_user.
        let mut sandbox = Sandbox::new(None);
        let id = "20261211-120000-000000002";
        let job_dir = running_job(id);
        let log = order_shim(&mut sandbox, &job_dir);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(blut::cancel_origin::cancel_by_user(
                id,
                Duration::from_secs(1),
            ))
            .unwrap();
        assert_eq!(origin_of(&job_dir).unwrap()["origin"], "user");
        let calls = std::fs::read_to_string(&log).unwrap();
        assert!(
            !calls.is_empty() && calls.lines().all(|l| l.starts_with("origin=yes")),
            "{calls}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_first_record_wins_and_a_finished_job_gets_none() {
        let _sandbox = Sandbox::new(None);
        let id = "20261211-120000-000000003";
        let job_dir = running_job(id);
        assert!(
            blut::cancel_origin::record(id, &blut_types::sched::CancelOrigin::user("a@h")).unwrap()
        );
        assert!(
            !blut::cancel_origin::record(id, &blut_types::sched::CancelOrigin::cascade("p"))
                .unwrap()
        );
        assert_eq!(
            blut::cancel_origin::read(id),
            Some(blut_types::sched::CancelOrigin::user("a@h"))
        );
        assert_eq!(origin_of(&job_dir).unwrap()["by"], "a@h");

        let done = "20261211-120000-000000004";
        blut::jobs::write_state(done, blut::jobs::JobState::Done).unwrap();
        blut(&["cancel", done]).expect("cleans up a finished job");
        assert!(blut::cancel_origin::read(done).is_none());
        assert!(
            !blut::jobs::job_dir_path(done)
                .unwrap()
                .join(blut_types::sched::CANCEL_ORIGIN_FILE)
                .exists()
        );
    }

    /// A driver ended by SIGTERM finishes cancelled and writes no record.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_sigterm_cancel_writes_no_record() {
        let sandbox = Sandbox::new(None);
        let started = sandbox.path().join("work/started");
        let script = format!("touch '{}'; sleep 30", started.display());
        let run = std::thread::spawn(move || {
            blut(&["run", "--class", "batch", "--", "/bin/sh", "-c", &script])
        });
        wait_for("the command to start", Duration::from_secs(60), || {
            started.exists()
        });
        let status = std::process::Command::new("kill")
            .args(["-TERM", &std::process::id().to_string()])
            .status()
            .unwrap();
        assert!(status.success());
        let result = run.join().unwrap();
        assert!(result.is_err(), "a cancelled run fails");
        let job = sandbox.job();
        let id = job.file_name().unwrap().to_str().unwrap();
        assert_eq!(
            blut::jobs::read_state(id).unwrap(),
            blut::jobs::JobState::Cancelled
        );
        assert!(
            !job.join(blut_types::sched::CANCEL_ORIGIN_FILE).exists(),
            "signals never write a cancel origin"
        );
    }
}
