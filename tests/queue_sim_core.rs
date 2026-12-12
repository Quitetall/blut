// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The queue simulator (docs/HOST_SCHEDULING.md, section S3-sim) through
//! `blut queue simulate` and `blut queue trace export`, run in this process
//! with every state directory in a temp dir.
//!
//! - The six fixtures under tests/fixtures/queue_sim are what
//!   `support::trace_synth` generates from its seed, and replay under fifo to
//!   the digests in `goldens.json`, whatever the order of the trace's lines
//!   and nodes, run after run. `BLUT_UPDATE_QUEUE_SIM=1` rewrites both.
//! - Fidelity: a recorded trace whose admissions an independent FIFO model
//!   fixed replays to exactly those admissions.
//! - Causal estimates never read a sample that ended after the decision.
//! - The cost bound: events plus `decide` calls stay within
//!   `COST_C · N · log2 N` at N = 1,000 nodes (debug build).
//! - `--json` emits `blut.queue-sim/v1`, and `queue trace export` over
//!   tests/fixtures/queue emits a `blut.trace/v1` the simulator replays.

mod support;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::framework::Registry;
use blut_types::trace::{SIM_SCHEMA, SimReport, TRACE_SCHEMA, Trace};
use support::trace_synth::{self, FIXTURE_SEED, FIXTURES, Rng};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// The constant of the cost bound `events + decide calls <= C · N · log2 N`.
const COST_C: f64 = 2.0;

const UPDATE_ENV: &str = "BLUT_UPDATE_QUEUE_SIM";

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/queue_sim")
}

/// Holds the test lock and points every state directory at a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.dir.path().to_path_buf();
        for (key, sub) in [
            ("HOME", "home"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
        ] {
            sandbox.set(key, Some(root.join(sub).into()));
        }
        sandbox
    }

    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: as in `set`.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn blut(args: &[&str]) -> anyhow::Result<()> {
    let mut argv = vec!["blut".to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Registry::new(), argv))
}

/// `blut queue simulate --trace TRACE --json ARGS...`, parsed.
fn simulate(sb: &Sandbox, trace: &Path, args: &[&str]) -> SimReport {
    let out = sb.path().join("report.json");
    let mut argv = vec![
        "queue",
        "simulate",
        "--trace",
        trace.to_str().unwrap(),
        "--json",
        "--out",
        out.to_str().unwrap(),
    ];
    argv.extend_from_slice(args);
    blut(&argv).unwrap_or_else(|e| panic!("queue simulate {args:?}: {e:#}"));
    let report: SimReport = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(report.schema, SIM_SCHEMA);
    report
}

fn write_trace(sb: &Sandbox, name: &str, trace: &Trace) -> PathBuf {
    let path = sb.path().join(format!("{name}.trace.jsonl"));
    std::fs::write(&path, trace.to_jsonl().unwrap()).unwrap();
    path
}

/// `text` with its job lines shuffled and each job's nodes reordered.
fn permuted(text: &str, rng: &mut Rng) -> String {
    let mut lines = text.lines();
    let header = lines.next().unwrap().to_string();
    let mut jobs: Vec<String> = lines
        .map(|line| {
            let mut job: serde_json::Value = serde_json::from_str(line).unwrap();
            let nodes = job["nodes"].as_array_mut().unwrap();
            rng.shuffle(nodes);
            job.to_string()
        })
        .collect();
    rng.shuffle(&mut jobs);
    let mut out = header;
    for job in jobs {
        out.push('\n');
        out.push_str(&job);
    }
    out.push('\n');
    out
}

fn goldens() -> BTreeMap<String, String> {
    serde_json::from_slice(&std::fs::read(fixtures_dir().join("goldens.json")).unwrap()).unwrap()
}

#[test]
fn fixtures_are_what_the_generator_makes() {
    let update = std::env::var_os(UPDATE_ENV).is_some();
    for name in FIXTURES {
        let text = trace_synth::fixture(name, FIXTURE_SEED).to_jsonl().unwrap();
        let path = fixtures_dir().join(format!("{name}.trace.jsonl"));
        if update {
            std::fs::create_dir_all(fixtures_dir()).unwrap();
            std::fs::write(&path, &text).unwrap();
        }
        let committed = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .replace("\r\n", "\n");
        assert!(committed == text, "{name}: regenerate with {UPDATE_ENV}=1");
        let trace = Trace::from_jsonl(&committed).unwrap();
        assert!(trace.jobs.len() >= 6, "{name}");
    }
}

#[test]
fn fifo_digests_match_the_goldens_in_any_order_and_on_every_run() {
    let sb = Sandbox::new();
    let update = std::env::var_os(UPDATE_ENV).is_some();
    let mut digests = BTreeMap::new();
    let mut rng = Rng::new(7);
    for name in FIXTURES {
        let path = fixtures_dir().join(format!("{name}.trace.jsonl"));
        let first = simulate(&sb, &path, &["--policy", "fifo"]);
        assert_eq!(first.runs.len(), 1);
        let run = &first.runs[0];
        assert_eq!(run.policy, "fifo");
        assert!(run.admitted > 0, "{name}");
        assert_eq!(run.ops.causal_violations, 0, "{name}");
        let again = simulate(&sb, &path, &["--policy", "fifo"]);
        assert_eq!(again.runs[0], *run, "{name}: a second run differs");
        let text = std::fs::read_to_string(&path).unwrap();
        for k in 0..3 {
            let shuffled = sb.path().join(format!("{name}-{k}.trace.jsonl"));
            std::fs::write(&shuffled, permuted(&text, &mut rng)).unwrap();
            let report = simulate(&sb, &shuffled, &["--policy", "fifo"]);
            assert_eq!(
                report.runs[0].digest, run.digest,
                "{name}: permutation {k} changed the schedule"
            );
        }
        digests.insert(name.to_string(), run.digest.clone());
    }
    if update {
        let mut body = serde_json::to_string_pretty(&digests).unwrap();
        body.push('\n');
        std::fs::write(fixtures_dir().join("goldens.json"), body).unwrap();
    }
    assert_eq!(digests, goldens());
}

#[test]
fn the_fixtures_exercise_what_they_are_named_for() {
    let sb = Sandbox::new();
    let run = |name: &str, args: &[&str]| {
        let path = fixtures_dir().join(format!("{name}.trace.jsonl"));
        simulate(&sb, &path, args).runs.remove(0)
    };
    let pushes = run("supersede-pushes", &["--policy", "fifo"]);
    assert!(pushes.supersede.victims > 0, "{pushes:?}");
    assert!(pushes.supersede.saved_ms > 0);
    // Per ref: a push to one branch never supersedes the other's.
    let trace = Trace::from_jsonl(
        &std::fs::read_to_string(fixtures_dir().join("supersede-pushes.trace.jsonl")).unwrap(),
    )
    .unwrap();
    let refs: std::collections::BTreeSet<_> = trace
        .jobs
        .iter()
        .filter_map(|j| j.meta.supersede.as_ref()?.ref_name.clone())
        .collect();
    assert_eq!(refs.len(), 2, "{refs:?}");
    let pushes_per_ref = trace.jobs.len() as u64 - refs.len() as u64;
    assert!(pushes.supersede.victims <= pushes_per_ref);

    let starve = run("adversarial-starve", &["--policy", "fifo"]);
    let batch = starve
        .starvation
        .iter()
        .find(|c| c.class == blut_types::admission::QueueClass::Batch)
        .unwrap();
    assert_eq!(batch.bound_ms, Some(30 * 60 * 1000));

    let mixed = run("mixed-shape", &["--policy", "fifo"]);
    let gpu = mixed.resources.iter().find(|d| d.dim == "gpu").unwrap();
    assert!(gpu.resource_hours > 0.0);
    let trace = Trace::from_jsonl(
        &std::fs::read_to_string(fixtures_dir().join("mixed-shape.trace.jsonl")).unwrap(),
    )
    .unwrap();
    let trials: Vec<_> = trace
        .jobs
        .iter()
        .filter(|j| j.meta.project.as_deref() == Some("exp/sweep"))
        .collect();
    assert!(trials.len() >= 4);
    assert!(trials.iter().all(|j| !j.meta.freezable
        && j.class == blut_types::admission::QueueClass::Batch
        && j.nodes.iter().all(|n| n.timeout_ms.is_some())));

    let flood = run("flood", &["--policy", "fifo"]);
    assert!(
        flood
            .waits
            .iter()
            .any(|g| g.by == "project" && g.name == "small/a")
    );
    let ci = run("ci13-burst", &["--policy", "fifo"]);
    assert!(ci.waits.iter().any(|g| g.by == "class" && g.name == "ci"));
    let dag = run("dag-heavy", &["--policy", "fifo"]);
    assert!(dag.nodes >= 150);
}

#[test]
fn a_recorded_fifo_trace_replays_to_its_recorded_admissions() {
    let sb = Sandbox::new();
    let trace = trace_synth::recorded_fifo(80, 3, 41);
    let nodes: u64 = trace.jobs.iter().map(|j| j.nodes.len() as u64).sum();
    assert!(
        trace
            .jobs
            .iter()
            .flat_map(|j| &j.nodes)
            .any(|n| n.wait_ms.is_some_and(|w| w > 0)),
        "the record queues"
    );
    let path = write_trace(&sb, "recorded", &trace);
    let report = simulate(&sb, &path, &["--policy", "fifo"]);
    let run = &report.runs[0];
    let error = run.admit_error.expect("the trace records admissions");
    assert_eq!(error.count, nodes);
    assert_eq!(error.max_ms, 0, "{error:?}");
    assert_eq!(run.admit_unmatched, 0);
}

#[test]
fn causal_estimates_never_read_a_sample_from_after_the_decision() {
    let sb = Sandbox::new();
    for (name, trace) in [
        ("steady", trace_synth::steady(300, 3)),
        ("ci13", trace_synth::fixture("ci13-burst", FIXTURE_SEED)),
    ] {
        let path = write_trace(&sb, name, &trace);
        for policy in ["wspt", "critical_path"] {
            let report = simulate(&sb, &path, &["--policy", policy, "--estimates", "causal"]);
            let ops = report.runs[0].ops;
            assert!(ops.causal_reads > 0, "{name} {policy}: nothing was read");
            assert_eq!(ops.causal_violations, 0, "{name} {policy}");
        }
        let oracle = simulate(&sb, &path, &["--policy", "wspt", "--estimates", "oracle"]);
        assert_eq!(oracle.estimates, "oracle");
        assert_eq!(oracle.runs[0].ops.causal_reads, 0);
    }
}

fn cost_bound(nodes: u64) -> f64 {
    COST_C * nodes as f64 * (nodes as f64).log2()
}

#[test]
fn the_cost_stays_within_n_log_n_at_a_thousand_nodes() {
    let sb = Sandbox::new();
    let trace = trace_synth::steady(1000, 11);
    let path = write_trace(&sb, "steady-1000", &trace);
    for policy in ["fifo", "wspt"] {
        let report = simulate(&sb, &path, &["--policy", policy]);
        let run = &report.runs[0];
        assert!(run.nodes >= 1000, "{}", run.nodes);
        let cost = (run.ops.events + run.ops.decide_calls) as f64;
        let bound = cost_bound(run.nodes);
        eprintln!(
            "{policy}: {} nodes, {} events, {} passes, {} decide calls; bound {bound:.0}",
            run.nodes, run.ops.events, run.ops.passes, run.ops.decide_calls
        );
        assert!(cost <= bound, "{policy}: {cost} > {bound}");
        assert_eq!(run.admitted + run.refused, run.nodes);
    }
}

#[test]
fn simulate_prints_its_schema_and_compares_policies() {
    let sb = Sandbox::new();
    let path = fixtures_dir().join("ci13-burst.trace.jsonl");
    let report = simulate(&sb, &path, &["--compare", "fifo,wspt,critical_path"]);
    let names: Vec<&str> = report.runs.iter().map(|r| r.policy.as_str()).collect();
    assert_eq!(names, ["fifo", "wspt", "critical_path"]);
    assert_eq!(report.host, "synth-host");
    assert_eq!(report.estimates, "causal");
    // The text form.
    let text = sb.path().join("report.txt");
    blut(&[
        "queue",
        "simulate",
        "--trace",
        path.to_str().unwrap(),
        "--out",
        text.to_str().unwrap(),
    ])
    .unwrap();
    let text = std::fs::read_to_string(text).unwrap();
    assert!(
        text.contains("policy fifo (backfill conservative)"),
        "{text}"
    );
    // The schedule, one line per node and run.
    let schedule = sb.path().join("schedule.jsonl");
    let one = simulate(
        &sb,
        &path,
        &["--policy", "wspt", "--schedule", schedule.to_str().unwrap()],
    );
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&schedule)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len() as u64, one.runs[0].nodes);
    assert!(
        lines
            .iter()
            .all(|l| l["policy"] == "wspt" && l["job_id"].is_string())
    );
    // A broker.toml's [queue] table.
    let broker = sb.path().join("easy.toml");
    std::fs::write(&broker, "[queue]\nbackfill = \"easy\"\n").unwrap();
    let easy = simulate(&sb, &path, &["--config", broker.to_str().unwrap()]);
    assert_eq!(easy.runs[0].backfill, "easy");
    // No trace, an unknown policy: refused.
    assert!(blut(&["queue", "simulate"]).is_err());
    assert!(
        blut(&[
            "queue",
            "simulate",
            "--trace",
            path.to_str().unwrap(),
            "--policy",
            "psychic"
        ])
        .is_err()
    );
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn trace_export_over_the_queue_fixture_is_a_valid_trace() {
    let mut sb = Sandbox::new();
    let record = sb.path().join("record");
    copy_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/queue"),
        &record,
    );
    sb.set("LAMU_TRAIN_JOBS_DIR", Some(record.join("jobs").into()));
    sb.set("BLUT_ADMISSION_DIR", Some(record.join("admission").into()));
    sb.set(
        "BLUT_BROKER_CONFIG",
        Some(record.join("broker.toml").into()),
    );
    let out = sb.path().join("exported.trace.jsonl");
    blut(&[
        "queue",
        "trace",
        "export",
        "--capacity",
        "cpu=8,ram=32G,gpu=1,pool=licence:2",
        "--out",
        out.to_str().unwrap(),
    ])
    .unwrap();
    let text = std::fs::read_to_string(&out).unwrap();
    let header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(header["schema"], TRACE_SCHEMA);
    let trace = Trace::from_jsonl(&text).unwrap();
    assert_eq!(trace.jobs.len(), 4);
    assert_eq!(trace.header.capacity.cpu_millis, 8000);
    let ids: Vec<&str> = trace.jobs.iter().map(|j| j.job_id.as_str()).collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids.len(), sorted.len());
    let first = trace
        .jobs
        .iter()
        .find(|j| j.job_id == "20261201-100000-000000001")
        .unwrap();
    assert_eq!(first.class, blut_types::admission::QueueClass::Ci);
    assert_eq!(first.nodes.len(), 3);
    assert_eq!(first.nodes[1].preds, [0]);
    assert_eq!(
        first.repo.as_deref(),
        Some("https://example.org/acme/models.git")
    );
    // The window: nothing arrived after 2026-12-02.
    let later = sb.path().join("later.trace.jsonl");
    blut(&[
        "queue",
        "trace",
        "export",
        "--capacity",
        "cpu=8",
        "--since",
        "2026-12-02T00:00:00Z",
        "--out",
        later.to_str().unwrap(),
    ])
    .unwrap();
    let later = Trace::from_jsonl(&std::fs::read_to_string(&later).unwrap()).unwrap();
    assert!(later.jobs.is_empty());
    // The simulator replays it.
    let report = simulate(&sb, &out, &[]);
    assert_eq!(report.runs[0].jobs, 4);
}

/// Host check (release build): `cargo test --release --test queue_sim_core
/// -- --ignored sim_10k`. Ten thousand nodes, the cost bound, and under a
/// second of wall clock.
#[test]
#[ignore = "host check: release build, wall clock"]
fn sim_10k_nodes_within_the_bound_and_a_second() {
    let sb = Sandbox::new();
    let trace = trace_synth::steady(10_000, 13);
    let path = write_trace(&sb, "steady-10k", &trace);
    let started = std::time::Instant::now();
    let report = simulate(&sb, &path, &["--policy", "fifo"]);
    let elapsed = started.elapsed();
    let run = &report.runs[0];
    let cost = (run.ops.events + run.ops.decide_calls) as f64;
    eprintln!(
        "{} nodes: {} events, {} decide calls, bound {:.0}, {elapsed:?}",
        run.nodes,
        run.ops.events,
        run.ops.decide_calls,
        cost_bound(run.nodes)
    );
    assert!(cost <= cost_bound(run.nodes));
    assert!(elapsed < std::time::Duration::from_secs(1), "{elapsed:?}");
}
