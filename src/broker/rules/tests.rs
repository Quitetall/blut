// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
use super::*;
use std::sync::Mutex;
use std::time::Instant;

use blut_types::admission::{HoldKind, HoldNumbers};

use super::command::read_command;
use super::readings::{ProbeState, SharedCache, time_lock};

fn fixed(pairs: &[(&str, Reading)]) -> FixedReadings {
    FixedReadings::new(
        pairs
            .iter()
            .map(|(key, reading)| (key.to_string(), reading.clone()))
            .collect(),
    )
}

fn gpu_rule() -> Rule {
    Rule::new(
        "gpu",
        Metric::GpuLargestProcMib,
        Cmp::Le,
        Limit::Value(6144.0),
    )
}

#[test]
fn cmp_admits_on_the_right_side() {
    assert!(Cmp::Le.admits(1.0, 1.0));
    assert!(!Cmp::Lt.admits(1.0, 1.0));
    assert!(Cmp::Ge.admits(1.0, 1.0));
    assert!(!Cmp::Gt.admits(1.0, 1.0));
    assert!(Cmp::Gt.admits(2.0, 1.0));
}

#[test]
fn a_value_over_the_limit_holds_with_the_rule_reading_and_limit() {
    let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
    let holds = evaluate(&[gpu_rule()], &readings, QueueClass::Ci);
    assert_eq!(holds.len(), 1);
    assert_eq!(
        holds[0].to_string(),
        "held by gpu: 9800MiB (limit <= 6144MiB)"
    );
    assert_eq!(holds[0].kind, HoldKind::Ambient);
    assert_eq!(holds[0].resource, "gpu_largest_proc_mib");
}

/// AL-W1: a rule's hold states its numbers as the host's own only when its
/// reading and every credit in its limit probe the whole host. One
/// process's GPU memory (perhaps one withheld job's), a process count (of
/// jobs, too), a job cgroup's pressure and a command's output state none,
/// so an export shows neither number of such a hold.
#[test]
fn a_rule_hold_states_numbers_only_for_host_sensors() {
    let held = |rule: Rule, key: &str| {
        let readings = fixed(&[
            (key, Reading::Value(99_999.0)),
            ("cpu_count", Reading::Value(4.0)),
        ]);
        let holds = evaluate(&[rule], &readings, QueueClass::Batch);
        assert_eq!(holds.len(), 1, "{key}");
        holds[0].numbers
    };
    let over = |metric: Metric| Rule::new("r", metric, Cmp::Le, Limit::Value(1.0));
    assert_eq!(
        held(over(Metric::RamAvailableGib), "ram_available_gib"),
        HoldNumbers::Sensor
    );
    assert_eq!(held(over(Metric::Load1), "load1"), HoldNumbers::Sensor);
    assert_eq!(
        held(over(Metric::GpuUsedMib), "gpu_used_mib"),
        HoldNumbers::Sensor
    );
    let host_psi = Metric::psi("/", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg10);
    let key = host_psi.key();
    assert_eq!(held(over(host_psi), &key), HoldNumbers::Sensor);

    assert_eq!(
        held(gpu_rule(), "gpu_largest_proc_mib"),
        HoldNumbers::Unstated
    );
    let count = Metric::ProcessCount {
        names: vec!["python".into()],
    };
    let key = count.key();
    assert_eq!(held(over(count), &key), HoldNumbers::Unstated);
    let command = Metric::command(vec!["count-clinical-jobs".into()], 5);
    let key = command.key();
    assert_eq!(held(over(command), &key), HoldNumbers::Unstated);
    let job_psi = Metric::psi(
        "blut-job.slice",
        PsiResource::Memory,
        PsiKind::Full,
        PsiWindow::Avg10,
    );
    let key = job_psi.key();
    assert_eq!(held(over(job_psi), &key), HoldNumbers::Unstated);
    let foreign = Metric::GpuForeignMib { ignore: Vec::new() };
    let key = foreign.key();
    assert_eq!(held(over(foreign), &key), HoldNumbers::Unstated);

    // A sensor reading whose limit adds a command's output: the limit is
    // not the host's own, so neither number is.
    let credited = Rule::new("load", Metric::Load1, Cmp::Le, Limit::PerCore(0.1))
        .with_credit(Credit::new(Metric::command(vec!["ci".into()], 5), 0.0));
    let readings = fixed(&[
        ("cpu_count", Reading::Value(4.0)),
        ("load1", Reading::Value(20.0)),
        ("command:ci", Reading::Value(2.0)),
    ]);
    let holds = evaluate(&[credited], &readings, QueueClass::Batch);
    assert_eq!(holds[0].numbers, HoldNumbers::Unstated, "{}", holds[0]);
}

#[test]
fn non_finite_values_are_errors() {
    let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(f64::NAN))]);
    let rule = gpu_rule().with_on_error(OnUnreadable::Admit);
    assert!(evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci).is_empty());
    let rule = rule.with_on_error(OnUnreadable::Hold);
    let holds = evaluate(&[rule], &readings, QueueClass::Ci);
    assert!(holds[0].to_string().contains("unreadable"), "{}", holds[0]);
}

#[test]
fn per_core_limits_multiply_and_credits_add() {
    let rule = Rule::new("load", Metric::Load1, Cmp::Le, Limit::PerCore(3.0))
        .with_credit(Credit::new(Metric::command(vec!["ci".into()], 5), 6.0));
    let readings = fixed(&[
        ("cpu_count", Reading::Value(4.0)),
        ("load1", Reading::Value(20.0)),
        ("command:ci", Reading::Value(2.0)),
    ]);
    let report = explain(std::slice::from_ref(&rule), &readings, QueueClass::Batch);
    assert_eq!(report.checks[0].limit, Some(24.0));
    assert!(report.admitted());
    assert_eq!(
        report.checks[0].note.as_deref(),
        Some("limit 24 = 4 cpus x 3 + 2 x 6 (command)")
    );
    assert_eq!(report.readings.len(), 3, "{:?}", report.readings);
}

#[test]
fn an_unreadable_credit_holds_or_counts_zero() {
    let credit = Credit::new(Metric::command(vec!["ci".into()], 5), 6.0);
    let base = Rule::new("load", Metric::Load1, Cmp::Le, Limit::Value(12.0));
    let readings = fixed(&[
        ("load1", Reading::Value(13.0)),
        ("command:ci", Reading::error("timed out after 5s")),
    ]);
    let hold = base.clone().with_credit(credit.clone());
    let holds = evaluate(&[hold], &readings, QueueClass::Ci);
    assert_eq!(holds.len(), 1);
    assert_eq!(holds[0].current, Some(13.0));
    assert_eq!(holds[0].limit, None);
    assert!(
        holds[0].to_string().contains("credit command unreadable"),
        "{}",
        holds[0]
    );

    let zero = base.with_credit(credit.with_on_unknown(OnUnknown::Zero));
    let holds = evaluate(&[zero], &readings, QueueClass::Ci);
    assert_eq!(holds[0].limit, Some(12.0), "the credit counted as zero");
}

#[test]
fn a_missing_cpu_count_applies_on_missing() {
    let rule = Rule::new("load", Metric::Load1, Cmp::Le, Limit::PerCore(3.0));
    let readings = fixed(&[("load1", Reading::Value(1.0))]);
    let holds = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci);
    assert_eq!(holds.len(), 1);
    let rule = rule.with_on_missing(OnUnreadable::Admit);
    assert!(evaluate(&[rule], &readings, QueueClass::Ci).is_empty());
}

#[test]
fn load1_per_core_derives_from_load1_and_cpu_count() {
    let readings = fixed(&[
        ("load1", Reading::Value(8.0)),
        ("cpu_count", Reading::Value(4.0)),
    ]);
    assert_eq!(readings.read(&Metric::Load1PerCore), Reading::Value(2.0));
    let given = fixed(&[("load1_per_core", Reading::Value(0.5))]);
    assert_eq!(given.read(&Metric::Load1PerCore), Reading::Value(0.5));
    assert!(matches!(
        FixedReadings::default().read(&Metric::Load1PerCore),
        Reading::Missing(_)
    ));
}

#[test]
fn rules_for_other_classes_are_skipped() {
    let rule = gpu_rule().with_classes(vec![QueueClass::Batch]);
    let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
    let ci = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci);
    assert!(ci.is_empty());
    let batch = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Batch);
    assert_eq!(batch.len(), 1);
    let report = explain(&[rule], &readings, QueueClass::Ci);
    assert_eq!(report.checks[0].verdict, RuleVerdict::NotForClass);
    assert!(report.admitted());
}

#[test]
fn readings_json_round_trips() {
    let text = r#"{"load1": 2.5, "cpu_count": 8, "gpu_used_mib": {"missing": "no tool"},
            "ram_available_gib": {"error": "boom"}}"#;
    let readings = FixedReadings::from_json(text).unwrap();
    assert_eq!(readings.read(&Metric::Load1), Reading::Value(2.5));
    assert_eq!(readings.cpu_count(), Reading::Value(8.0));
    assert_eq!(
        readings.read(&Metric::GpuUsedMib),
        Reading::missing("no tool")
    );
    let back = serde_json::to_value(&readings.values).unwrap();
    assert_eq!(
        back["ram_available_gib"],
        serde_json::json!({"error": "boom"})
    );
    assert!(FixedReadings::from_json(r#"{"load1": "high"}"#).is_err());
    assert!(FixedReadings::from_json(r#"{"load1": {"missing": 1}}"#).is_err());
}

#[test]
fn metric_keys_name_their_parameters() {
    assert_eq!(Metric::disk_free_gib("/srv").key(), "disk_free_gib:/srv");
    let cmd = Metric::command(vec!["sh".into(), "-c".into(), "echo 1".into()], 5);
    assert_eq!(cmd.key(), "command:sh -c echo 1");
    assert_eq!(cmd.label(), "command");
    assert_eq!(cmd.describe(), "command sh -c 'echo 1' (timeout 5s)");
}

#[test]
fn validate_rejects_empty_commands_and_zero_timeouts() {
    let empty = Rule::new(
        "c",
        Metric::command(Vec::new(), 5),
        Cmp::Le,
        Limit::Value(1.0),
    );
    assert!(empty.validate().is_err());
    let zero = Rule::new(
        "c",
        Metric::command(vec!["true".into()], 0),
        Cmp::Le,
        Limit::Value(1.0),
    );
    assert!(zero.validate().unwrap_err().contains("timeout_secs"));
    let nan = Rule::new("n", Metric::Load1, Cmp::Le, Limit::Value(f64::NAN));
    assert!(nan.validate().is_err());
}

#[test]
fn a_missing_program_reads_missing() {
    let reading = read_command(
        &["blut-no-such-program-139".to_string()],
        Duration::from_secs(5),
    );
    assert!(matches!(reading, Reading::Missing(_)), "{reading:?}");
}

#[cfg(unix)]
mod unix {
    use super::*;

    fn sh(script: &str, timeout_secs: u64) -> Reading {
        read_command(
            &["sh".to_string(), "-c".to_string(), script.to_string()],
            Duration::from_secs(timeout_secs),
        )
    }

    #[test]
    fn a_command_metric_reads_its_trimmed_stdout() {
        assert_eq!(sh("echo 3", 5), Reading::Value(3.0));
        assert_eq!(sh("printf ' 2.5\\n\\n'", 5), Reading::Value(2.5));
    }

    #[test]
    fn a_command_metric_that_overruns_is_killed_and_errors() {
        let started = Instant::now();
        let reading = sh("sleep 30", 1);
        assert!(
            matches!(&reading, Reading::Error(why) if why.contains("timed out after 1s")),
            "{reading:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "killed promptly"
        );
    }

    #[test]
    fn a_failing_or_wordy_command_errors() {
        let failed = sh("echo nope >&2; exit 3", 5);
        assert!(
            matches!(&failed, Reading::Error(why) if why.contains("nope")),
            "{failed:?}"
        );
        let wordy = sh("echo three", 5);
        assert!(
            matches!(&wordy, Reading::Error(why) if why.contains("not a number")),
            "{wordy:?}"
        );
    }

    #[test]
    fn live_readings_reuse_a_value_for_the_ttl() {
        let dir = tempfile::tempdir().unwrap();
        let counter = dir.path().join("n");
        let script = format!("echo x >> '{0}'; wc -l < '{0}'", counter.display());
        let metric = Metric::command(vec!["sh".into(), "-c".into(), script], 5);
        let cached = LiveReadings::new(Duration::from_secs(3600));
        assert_eq!(cached.read(&metric), Reading::Value(1.0));
        assert_eq!(cached.read(&metric), Reading::Value(1.0), "reused");
        let fresh = LiveReadings::new(Duration::ZERO);
        assert_eq!(fresh.read(&metric), Reading::Value(2.0));
        assert_eq!(fresh.read(&metric), Reading::Value(3.0), "read again");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn live_host_readings_on_linux() {
    let live = LiveReadings::new(Duration::ZERO);
    assert!(live.read(&Metric::Load1).value().is_some_and(|v| v >= 0.0));
    assert!(live.cpu_count().value().is_some_and(|v| v >= 1.0));
    assert!(live.read(&Metric::Load1PerCore).value().is_some());
    let ram = live.read(&Metric::RamAvailableGib);
    assert!(ram.value().is_some_and(|v| v > 0.0), "{ram:?}");
}
#[test]
fn fixed_readings_serve_the_scheduling_metrics() {
    let psi = Metric::psi("/", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg10);
    assert_eq!(psi.key(), "psi:/:cpu:some:avg10");
    assert_eq!(psi.unit(), "%");
    let readings = FixedReadings::from_json(
        r#"{"session_idle_secs": 120, "session_locked_secs": 0, "remote_sessions": 1,
                "remote_session_idle_secs": 30, "psi:/:cpu:some:avg10": 37.5}"#,
    )
    .unwrap();
    for (metric, value) in [
        (Metric::SessionIdleSecs, 120.0),
        (Metric::SessionLockedSecs, 0.0),
        (Metric::RemoteSessions, 1.0),
        (Metric::RemoteSessionIdleSecs, 30.0),
        (psi, 37.5),
    ] {
        assert_eq!(readings.read(&metric), Reading::Value(value), "{metric:?}");
    }
}

fn node(class: QueueClass, needs: &str) -> RuleTarget {
    RuleTarget::new(class).with_needs(needs.parse().unwrap())
}

#[test]
fn needs_and_pools_choose_the_nodes_a_rule_holds() {
    let busy = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
    let gpu_only = gpu_rule().with_needs(Some(RuleNeeds::Gpu));
    let cpu_only = gpu_rule().with_needs(Some(RuleNeeds::CpuOnly));
    let pooled = gpu_rule().with_pools(vec!["gha-lamquant".into()]);
    let held = |rule: &Rule, target: &RuleTarget| {
        !evaluate_for(std::slice::from_ref(rule), &busy, target).is_empty()
    };
    let cpu_node = node(QueueClass::Ci, "cpu=1");
    let gpu_node = node(QueueClass::Ci, "cpu=1,gpu=1");
    let vram_node = node(QueueClass::Ci, "vram=4G");
    assert!(!held(&gpu_only, &cpu_node));
    assert!(held(&gpu_only, &gpu_node));
    assert!(held(&gpu_only, &vram_node), "a VRAM ask is a GPU ask");
    assert!(held(&cpu_only, &cpu_node));
    assert!(!held(&cpu_only, &gpu_node));
    assert!(held(&pooled, &node(QueueClass::Ci, "pool=gha-lamquant")));
    assert!(!held(&pooled, &node(QueueClass::Ci, "pool=heavy-wd")));
    assert!(!held(&pooled, &cpu_node));
    // No filter: every node, as in 0.3.
    assert!(held(&gpu_rule(), &cpu_node) && held(&gpu_rule(), &gpu_node));

    let report = explain_for(&[gpu_only.clone(), pooled], &busy, &cpu_node);
    assert_eq!(report.checks[0].verdict, RuleVerdict::NotForNode);
    assert_eq!(
        report.checks[0].note.as_deref(),
        Some("only for nodes that need a GPU")
    );
    assert_eq!(
        report.checks[1].note.as_deref(),
        Some("only for nodes that need pool gha-lamquant")
    );
    assert!(report.admitted());
    assert!(report.render(false).contains("no rules for class ci"));
    let report = explain_for(&[gpu_only], &busy, &gpu_node);
    assert!(
        report.render(false).ends_with(
            "verdict: held (class ci, needs a GPU)\n  held by gpu: 9800MiB (limit <= 6144MiB)\n"
        ),
        "{}",
        report.render(false)
    );
}

/// Readings that count every metric they are asked for.
struct Counting(Mutex<Vec<String>>);

impl Readings for Counting {
    fn read(&self, metric: &Metric) -> Reading {
        self.0.lock().unwrap().push(metric.key());
        Reading::Value(9800.0)
    }
    fn cpu_count(&self) -> Reading {
        Reading::Value(1.0)
    }
}

#[test]
fn a_filtered_rule_is_never_read() {
    let counting = Counting(Mutex::new(Vec::new()));
    let rule = gpu_rule().with_needs(Some(RuleNeeds::Gpu));
    let holds = evaluate_for(&[rule], &counting, &node(QueueClass::Ci, "cpu=1"));
    assert!(holds.is_empty());
    assert!(
        counting.0.lock().unwrap().is_empty(),
        "the GPU metric was never read"
    );
}

#[test]
fn filters_are_listed_only_when_set() {
    assert_eq!(gpu_rule().describe_filters(), None);
    let rule = gpu_rule()
        .with_needs(Some(RuleNeeds::Gpu))
        .with_pools(vec!["a".into(), "b".into()]);
    assert_eq!(
        rule.describe_filters().as_deref(),
        Some("needs gpu; pools a, b")
    );
    let json = serde_json::to_value(gpu_rule()).unwrap();
    assert!(
        json.get("pools").is_none() && json.get("needs").is_none(),
        "{json}"
    );
}

#[test]
fn the_poll_interval_defaults_to_five_seconds() {
    // The variable is unset in unit tests; a value is checked end to end.
    if std::env::var_os(POLL_MS_ENV).is_none() {
        assert_eq!(poll_interval(), POLL_INTERVAL);
    }
}

fn counting_probe(
    runs: &std::sync::atomic::AtomicUsize,
    value: f64,
) -> impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)> + '_ {
    move |_, _| {
        runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        vec![("k".to_string(), Reading::Value(value))]
    }
}

#[test]
fn the_shared_cache_reuses_a_reading_until_it_is_stale() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let cache = SharedCache::new(dir.path(), None);
    let runs = AtomicUsize::new(0);
    let hour = Duration::from_secs(3600);
    let bound = Duration::from_secs(2);
    let first = cache.read_through("k", hour, bound, counting_probe(&runs, 1.0));
    assert_eq!(first, [("k".to_string(), Reading::Value(1.0))]);
    let again = cache.read_through("k", hour, bound, counting_probe(&runs, 2.0));
    assert_eq!(again, [("k".to_string(), Reading::Value(1.0))], "reused");
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let stale = cache.read_through("k", Duration::ZERO, bound, counting_probe(&runs, 3.0));
    assert_eq!(stale, [("k".to_string(), Reading::Value(3.0))]);
    assert_eq!(runs.load(Ordering::SeqCst), 2);

    std::fs::write(&cache.file, b"{ not json").unwrap();
    let repaired = cache.read_through("k", hour, bound, counting_probe(&runs, 4.0));
    assert_eq!(
        repaired,
        [("k".to_string(), Reading::Value(4.0))],
        "corrupt is ignored"
    );
    assert!(cache.load().is_some(), "and rewritten");
}

#[test]
fn a_held_cache_lock_is_waited_for_then_probed_alone() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let cache = SharedCache::new(dir.path(), None);
    let guard = cache.try_lock().unwrap().expect("free");
    let runs = AtomicUsize::new(0);
    let started = Instant::now();
    let got = cache.read_through(
        "k",
        Duration::from_secs(3600),
        Duration::from_millis(200),
        counting_probe(&runs, 5.0),
    );
    assert_eq!(got, [("k".to_string(), Reading::Value(5.0))]);
    assert!(started.elapsed() >= Duration::from_millis(200));
    assert!(
        cache.load().is_none(),
        "a reader without the lock writes nothing"
    );
    drop(guard);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[test]
fn seam_readings_never_reach_the_shared_file() {
    let dir = tempfile::tempdir().unwrap();
    let seams = super::super::probe::Seams {
        loginctl: Some("/fake/loginctl".into()),
        ..Default::default()
    };
    let cache = SharedCache::new(dir.path(), Some(seams));
    assert!(cache.file.ends_with("readings.seam.json"));
    let runs = std::sync::atomic::AtomicUsize::new(0);
    cache.read_through(
        "k",
        Duration::from_secs(60),
        Duration::from_secs(1),
        counting_probe(&runs, 1.0),
    );
    assert!(!dir.path().join(READINGS_CACHE_FILE).exists());
    // A file written under other seams is not read.
    let other = SharedCache::new(
        dir.path(),
        Some(super::super::probe::Seams {
            loginctl: Some("/other".into()),
            ..Default::default()
        }),
    );
    assert!(other.load().is_none());
}

#[test]
fn the_lock_is_timed_from_the_first_poll_that_saw_it() {
    let mut state = ProbeState::default();
    let mut at = |now: u64, locked| time_lock(locked, &mut state, now);
    assert_eq!(at(10_000, Ok(true)), Reading::Value(0.0));
    assert_eq!(at(25_000, Ok(true)), Reading::Value(15.0));
    // A failed call keeps the timer; an unlock or no session resets it.
    assert!(matches!(
        at(26_000, Err(Reading::error("dbus"))),
        Reading::Error(_)
    ));
    assert_eq!(at(27_000, Ok(true)), Reading::Value(17.0));
    assert_eq!(at(28_000, Ok(false)), Reading::Value(0.0));
    assert_eq!(at(30_000, Ok(true)), Reading::Value(0.0));
    assert!(matches!(
        at(31_000, Err(Reading::missing("none"))),
        Reading::Missing(_)
    ));
    assert_eq!(at(40_000, Ok(true)), Reading::Value(0.0));
}
