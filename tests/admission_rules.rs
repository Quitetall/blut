// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Ambient admission rules (#139) through the public API and CLI, on every
//! platform: readings come from files (`FixedReadings`), never the host.
//!
//! The fixtures in tests/fixtures/admission/ are a CI host's interlock gates
//! as `[[rules]]` (free RAM, a resident trainer on the GPU, load with a credit
//! for the host's own CI jobs, free disk on two paths) plus one batch-only
//! rule.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use blut::broker::host_admission::{AdmissionQuery, HostVerdict};
use blut::broker::rules::{self, FixedReadings, Rule, RuleVerdict};
use blut::framework::cookbook::Registry;
use blut_types::admission::{HoldKind, HoldReason, QueueClass};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/admission")
        .join(name)
}

/// Holds the test lock and points every BLUT state directory, and
/// `$BLUT_BROKER_CONFIG`, into a temp dir for the test's life.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox whose broker config is `broker` (written to the temp dir).
    fn with_config(broker: &str) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("broker.toml"), broker).unwrap();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
        ];
        let mut saved: Vec<(&'static str, Option<std::ffi::OsString>)> = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        saved.push((rules::READINGS_ENV, std::env::var_os(rules::READINGS_ENV)));
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        // SAFETY: as above.
        unsafe { std::env::remove_var(rules::READINGS_ENV) };
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    /// A sandbox with the fixture broker.toml.
    fn interlock() -> Self {
        Self::with_config(&std::fs::read_to_string(fixture("broker.toml")).unwrap())
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// The rules of the sandbox's broker config.
    fn rules(&self) -> Vec<Rule> {
        let cfg = blut::config::broker::load().expect("broker.toml loads");
        cfg.rules.checked().expect("rules are complete").to_vec()
    }

    /// Write a readings file into the sandbox and return its path.
    fn readings_file(&self, json: &str) -> PathBuf {
        let path = self.path().join("readings.json");
        std::fs::write(&path, json).unwrap();
        path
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

fn readings(json: &str) -> FixedReadings {
    FixedReadings::from_json(json).expect("readings parse")
}

/// The fixture readings with some keys replaced.
fn trainer_readings_with(overrides: &[(&str, serde_json::Value)]) -> FixedReadings {
    let text = std::fs::read_to_string(fixture("readings-trainer.json")).unwrap();
    let mut object: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&text).unwrap();
    for (key, value) in overrides {
        object.insert((*key).to_string(), value.clone());
    }
    readings(&serde_json::Value::Object(object).to_string())
}

fn hold_named<'a>(holds: &'a [HoldReason], rule: &str) -> Option<&'a HoldReason> {
    holds.iter().find(|hold| hold.rule == rule)
}

// ── the GPU rule ───────────────────────────────────────────────────────

#[test]
fn a_resident_trainer_holds_naming_the_rule_and_its_reading() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    let holds = rules::evaluate(&rules, &trainer_readings_with(&[]), QueueClass::Ci);
    let gpu = hold_named(&holds, "gpu_trainer_resident").expect("the GPU rule holds");
    assert!(
        gpu.to_string()
            .starts_with("held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)"),
        "{gpu}"
    );
    assert_eq!(gpu.kind, HoldKind::Ambient);
    assert_eq!(gpu.resource, "gpu_largest_proc_mib");
    assert_eq!(gpu.current, Some(9800.0));
    assert_eq!(gpu.limit, Some(6144.0));
    assert_eq!(gpu.cmp, "<=");
    assert_eq!(gpu.unit, "MiB");
    assert!(
        gpu.to_string()
            .ends_with(" - a training process holds the GPU"),
        "{gpu}"
    );
}

#[test]
fn no_compute_process_admits() {
    let sandbox = Sandbox::interlock();
    let holds = rules::evaluate(
        &sandbox.rules(),
        &trainer_readings_with(&[("gpu_largest_proc_mib", 0.into())]),
        QueueClass::Ci,
    );
    assert!(
        hold_named(&holds, "gpu_trainer_resident").is_none(),
        "{holds:?}"
    );
}

#[test]
fn a_missing_gpu_admits_and_an_unreadable_one_holds() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    let missing = trainer_readings_with(&[(
        "gpu_largest_proc_mib",
        serde_json::json!({"missing": "nvidia-smi: not found"}),
    )]);
    let holds = rules::evaluate(&rules, &missing, QueueClass::Ci);
    assert!(
        hold_named(&holds, "gpu_trainer_resident").is_none(),
        "{holds:?}"
    );

    let error = trainer_readings_with(&[(
        "gpu_largest_proc_mib",
        serde_json::json!({"error": "nvidia-smi: exit status: 9"}),
    )]);
    let holds = rules::evaluate(&rules, &error, QueueClass::Ci);
    let gpu = hold_named(&holds, "gpu_trainer_resident").expect("an unreadable GPU holds");
    assert_eq!(gpu.current, None);
    assert_eq!(
        gpu.to_string(),
        "held by gpu_trainer_resident: unreadable (limit <= 6144MiB) - \
         nvidia-smi: exit status: 9; a training process holds the GPU"
    );
}

// ── the load rule and its credit ───────────────────────────────────────

#[test]
fn a_command_credit_raises_the_load_limit() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    // 4 cpus x 3 = 12; two CI jobs credit 2 x 6 = 12 more.
    let busy = trainer_readings_with(&[("cpu_count", 4.into()), ("load1", 20.into())]);
    let report = rules::explain(&rules, &busy, QueueClass::Ci);
    let load = report.checks.iter().find(|c| c.rule == "load").unwrap();
    assert_eq!(load.limit, Some(24.0));
    assert_eq!(load.verdict, RuleVerdict::Admit);

    let no_ci = trainer_readings_with(&[
        ("cpu_count", 4.into()),
        ("load1", 20.into()),
        ("command:sh -c echo 2", 0.into()),
    ]);
    let holds = rules::evaluate(&rules, &no_ci, QueueClass::Ci);
    let load = hold_named(&holds, "load").expect("without the credit, 20 > 12 holds");
    assert_eq!(load.limit, Some(12.0));
}

#[test]
fn a_credit_command_that_timed_out_reads_as_zero_under_on_unknown_zero() {
    let sandbox = Sandbox::interlock();
    let timed_out = trainer_readings_with(&[
        ("cpu_count", 4.into()),
        ("load1", 20.into()),
        (
            "command:sh -c echo 2",
            serde_json::json!({"error": "sh: timed out after 5s"}),
        ),
    ]);
    let report = rules::explain(&sandbox.rules(), &timed_out, QueueClass::Ci);
    let load = report.checks.iter().find(|c| c.rule == "load").unwrap();
    assert_eq!(load.limit, Some(12.0), "the credit counts as zero");
    assert_eq!(load.verdict, RuleVerdict::Hold);
    assert!(
        load.note
            .as_deref()
            .is_some_and(|note| note.contains("counted as 0: sh: timed out after 5s")),
        "{load:?}"
    );
}

/// A credit command run for real (Unix: it needs `sh`).
#[cfg(unix)]
mod live_command {
    use super::*;
    use blut::broker::rules::{LiveReadings, Metric, Reading, Readings};

    /// Fixed readings, except that `command` metrics run for real.
    struct LiveCommands(FixedReadings, LiveReadings);

    impl Readings for LiveCommands {
        fn read(&self, metric: &Metric) -> Reading {
            match metric {
                Metric::Command { .. } => self.1.read(metric),
                other => self.0.read(other),
            }
        }

        fn cpu_count(&self) -> Reading {
            self.0.cpu_count()
        }
    }

    #[test]
    fn a_live_credit_command_that_overruns_is_killed_and_counts_as_zero() {
        let _sandbox = Sandbox::with_config("");
        let rule = Rule::new(
            "load",
            Metric::Load1,
            rules::Cmp::Le,
            rules::Limit::PerCore(3.0),
        )
        .with_credit(
            rules::Credit::new(
                Metric::command(vec!["sh".into(), "-c".into(), "sleep 30".into()], 1),
                6.0,
            )
            .with_on_unknown(rules::OnUnknown::Zero),
        );
        let fixed = readings(r#"{"cpu_count": 4, "load1": 20}"#);
        let live = LiveCommands(fixed, LiveReadings::new(std::time::Duration::ZERO));
        let started = std::time::Instant::now();
        let report = rules::explain(&[rule], &live, QueueClass::Ci);
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        assert_eq!(report.checks[0].limit, Some(12.0));
        assert!(!report.admitted());
        let recorded = &report.readings["command:sh -c sleep 30"];
        assert!(
            matches!(recorded, Reading::Error(why) if why.contains("timed out after 1s")),
            "{recorded:?}"
        );
    }
}

// ── disk ───────────────────────────────────────────────────────────────

#[test]
fn a_missing_disk_path_is_skipped_and_an_unreadable_one_holds() {
    let sandbox = Sandbox::interlock();
    let holds = rules::evaluate(
        &sandbox.rules(),
        &trainer_readings_with(&[]),
        QueueClass::Ci,
    );
    assert!(hold_named(&holds, "disk_containers").is_none(), "{holds:?}");
    let runner = hold_named(&holds, "disk_runner").expect("an unreadable disk holds");
    assert_eq!(runner.current, None);
    assert_eq!(runner.resource, "disk_free_gib:/srv/ci/runner");
}

#[test]
fn too_little_free_disk_holds() {
    let sandbox = Sandbox::interlock();
    let holds = rules::evaluate(
        &sandbox.rules(),
        &trainer_readings_with(&[("disk_free_gib:/srv/ci/containers", 12.5.into())]),
        QueueClass::Ci,
    );
    let disk = hold_named(&holds, "disk_containers").expect("12.5 < 30 holds");
    assert!(
        disk.to_string()
            .starts_with("held by disk_containers: 12.5GiB (limit >= 30GiB)"),
        "{disk}"
    );
}

// ── classes ────────────────────────────────────────────────────────────

#[test]
fn a_rule_applies_only_to_its_classes() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    let busy = readings(r#"{"load1": 20, "cpu_count": 32}"#);
    // load1_per_core = 0.625, over the batch-only limit of 0.5.
    let batch = rules::evaluate(&rules, &busy, QueueClass::Batch);
    assert!(hold_named(&batch, "nightly_quiet").is_some(), "{batch:?}");
    for class in [QueueClass::Ci, QueueClass::Interactive] {
        let holds = rules::evaluate(&rules, &busy, class);
        assert!(
            hold_named(&holds, "nightly_quiet").is_none(),
            "{class}: {holds:?}"
        );
    }
}

// ── the admission layer ────────────────────────────────────────────────

#[test]
fn the_rules_layer_holds_until_the_readings_change() {
    let sandbox = Sandbox::interlock();
    let file =
        sandbox.readings_file(&std::fs::read_to_string(fixture("readings-trainer.json")).unwrap());
    // SAFETY: the sandbox holds TEST_LOCK and restores the variable.
    unsafe { std::env::set_var(rules::READINGS_ENV, &file) };
    let cfg = blut::config::broker::load().unwrap();
    let layer = rules::admission(&cfg).expect("rules configured");
    assert_eq!(layer.name(), "rules");
    assert_eq!(layer.poll_interval(), rules::POLL_INTERVAL);
    let query = AdmissionQuery::new("job", 0, "stage").with_class(QueueClass::Ci);
    match layer.try_admit(&query, &[]) {
        HostVerdict::Hold(holds) => {
            let rules: Vec<&str> = holds.iter().map(|h| h.rule.as_str()).collect();
            assert_eq!(rules, ["gpu_trainer_resident", "disk_runner"]);
            assert!(holds.iter().all(|h| h.observed_unix_ms.is_some()));
        }
        other => panic!("expected a hold, got {other:?}"),
    }
    std::fs::copy(fixture("readings-idle.json"), &file).unwrap();
    match layer.try_admit(&query, &[]) {
        HostVerdict::Admit(lease) => assert_eq!(lease.layer, "rules"),
        other => panic!("expected admission, got {other:?}"),
    }
}

#[test]
fn an_unreadable_readings_file_holds_by_default() {
    let sandbox = Sandbox::with_config(
        "[[rules]]\nname = \"ram\"\nmetric = \"ram_available_gib\"\ncmp = \">=\"\nlimit = 1\n",
    );
    let file = sandbox.readings_file("not json");
    // SAFETY: the sandbox holds TEST_LOCK and restores the variable.
    unsafe { std::env::set_var(rules::READINGS_ENV, &file) };
    let layer = rules::admission(&blut::config::broker::load().unwrap()).unwrap();
    let verdict = layer.try_admit(&AdmissionQuery::new("job", 0, "stage"), &[]);
    assert!(matches!(verdict, HostVerdict::Hold(_)), "{verdict:?}");
}

#[test]
fn no_rules_means_no_layer() {
    let _sandbox = Sandbox::with_config("[queue]\n");
    assert!(rules::admission(&blut::config::broker::load().unwrap()).is_none());
}

#[test]
fn an_incomplete_rule_refuses_every_node_naming_it() {
    let _sandbox = Sandbox::with_config("[[rules]]\nname = \"load\"\nmetric = \"load1\"\n");
    let cfg = blut::config::broker::load().unwrap();
    let layer = rules::admission(&cfg).expect("an incomplete rule still makes a layer");
    match layer.try_admit(&AdmissionQuery::new("job", 0, "stage"), &[]) {
        HostVerdict::Refuse(message) => {
            assert!(message.contains("rule `load` is incomplete"), "{message}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_unknown_metric_fails_to_load_naming_the_rule() {
    let _sandbox = Sandbox::with_config(
        "[[rules]]\nname = \"heat\"\nmetric = \"cpu_temperature\"\ncmp = \"<\"\nlimit = 80\n",
    );
    let err = blut::config::broker::load().expect_err("unknown metric");
    let message = err.to_string();
    assert!(message.contains("rule `heat`"), "{message}");
    assert!(message.contains("cpu_temperature"), "{message}");
}

// ── the CLI ────────────────────────────────────────────────────────────

async fn queue_rules(args: &[&str]) -> anyhow::Result<()> {
    let mut argv = vec!["blut", "queue", "rules"];
    argv.extend_from_slice(args);
    blut::cli::run_from(Registry::new(), argv).await
}

#[tokio::test]
async fn queue_rules_eval_exits_0_when_admitted_and_1_when_held() {
    let _sandbox = Sandbox::interlock();
    let idle = fixture("readings-idle.json");
    let trainer = fixture("readings-trainer.json");
    queue_rules(&[
        "--eval",
        "--class",
        "ci",
        "--readings",
        idle.to_str().unwrap(),
    ])
    .await
    .expect("an idle host admits");
    let err = queue_rules(&[
        "--eval",
        "--class",
        "ci",
        "--readings",
        trainer.to_str().unwrap(),
    ])
    .await
    .expect_err("a resident trainer holds");
    assert_eq!(blut::cli::exit_code_of(&err), 1);
    assert!(
        err.to_string()
            .contains("held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)"),
        "{err}"
    );
}

#[tokio::test]
async fn queue_rules_reads_blut_admission_readings_and_lists() {
    let _sandbox = Sandbox::interlock();
    // SAFETY: the sandbox holds TEST_LOCK and restores the variable.
    unsafe { std::env::set_var(rules::READINGS_ENV, fixture("readings-trainer.json")) };
    let err = queue_rules(&["--eval", "--class", "ci"])
        .await
        .expect_err("the readings file holds");
    assert_eq!(blut::cli::exit_code_of(&err), 1);
    queue_rules(&[]).await.expect("listing succeeds");
    queue_rules(&["--json"])
        .await
        .expect("json listing succeeds");
    queue_rules(&["--explain", "--all", "--json", "--class", "batch"])
        .await
        .expect("explain without --eval succeeds even when held");
}

#[tokio::test]
async fn queue_rules_fails_on_an_incomplete_rule() {
    let _sandbox = Sandbox::with_config("[[rules]]\nname = \"load\"\n");
    let err = queue_rules(&[]).await.expect_err("incomplete");
    assert!(
        err.to_string().contains("rule `load` is incomplete"),
        "{err}"
    );
}

// ── the --explain golden ───────────────────────────────────────────────

fn assert_golden(name: &str, actual: &str) {
    let golden = std::fs::read_to_string(fixture(name))
        .unwrap()
        .replace("\r\n", "\n");
    assert!(
        golden == actual,
        "golden {name} differs from the rendered explain; fix the change, or update \
         tests/fixtures/admission/{name} only if the change is intended.\n--- golden ---\n\
         {golden}--- actual ---\n{actual}--- end ---"
    );
}

#[test]
fn explain_matches_the_golden() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    let trainer = FixedReadings::from_file(&fixture("readings-trainer.json")).unwrap();
    let report = rules::explain(&rules, &trainer, QueueClass::Ci);
    assert_golden("explain-trainer-ci-all.txt", &report.render(true));
    let idle = FixedReadings::from_file(&fixture("readings-idle.json")).unwrap();
    let report = rules::explain(&rules, &idle, QueueClass::Ci);
    assert_golden("explain-idle-ci.txt", &report.render(false));
}

#[test]
fn explain_readings_replay_as_a_readings_file() {
    let sandbox = Sandbox::interlock();
    let rules = sandbox.rules();
    let trainer = FixedReadings::from_file(&fixture("readings-trainer.json")).unwrap();
    let report = rules::explain(&rules, &trainer, QueueClass::Ci);
    let saved = serde_json::to_string(&report.readings).unwrap();
    let replay = rules::explain(&rules, &readings(&saved), QueueClass::Ci);
    assert_eq!(replay.render(true), report.render(true));
}
