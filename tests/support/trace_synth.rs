// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Seeded synthetic queue traces (`blut_types::trace`) for the simulator's
//! tests (docs/HOST_SCHEDULING.md, section S3-sim). The same shape and seed
//! always give the same trace, byte for byte, on every platform: the
//! generator is splitmix64 and every number is an integer.

use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::sched::{SupersedeTag, TicketMeta};
use blut_types::trace::{OnFailure, Trace, TraceHeader, TraceJob, TraceNode, TraceOutcome};

/// 2026-12-01T12:00:00Z, where every synthetic trace starts.
pub const T0: u64 = 1_796_126_400_000;

const SEC: u64 = 1000;
const MIN: u64 = 60 * SEC;
const GIB: u64 = 1 << 30;

/// The six committed fixtures, by file stem.
pub const FIXTURES: [&str; 6] = [
    "ci13-burst",
    "dag-heavy",
    "mixed-shape",
    "flood",
    "supersede-pushes",
    "adversarial-starve",
];

/// The seed every fixture is generated with.
pub const FIXTURE_SEED: u64 = 0x5133_5349_4d00_0001;

/// splitmix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next_u64() % (hi - lo + 1)
    }

    /// True with probability `pct`%.
    pub fn chance(&mut self, pct: u64) -> bool {
        self.next_u64() % 100 < pct
    }

    /// Shuffle in place (Fisher-Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

fn cpu(cores: u64) -> ResourceNeeds {
    ResourceNeeds::new().with_cpu_millis((cores * 1000) as u32)
}

fn needs(cores: u64, ram_gib: u64) -> ResourceNeeds {
    cpu(cores).with_ram_bytes(ram_gib * GIB)
}

/// A 16-core, 64 GiB host with one GPU and a two-slot `build` pool.
fn host() -> ResourceNeeds {
    needs(16, 64).with_gpu(1, 24_576).with_pool("build", 2)
}

/// The header of a synthetic trace: `policy` as its `[queue]` table, with cpu
/// and ram admission on. The fixtures were made to exercise capacity holds,
/// which are off by default since 2026-12-19, on declared needs: a node is
/// billed only the ram= it declares (`default_ram = 0`; P14 bills 2 GiB).
fn header(policy: serde_json::Value) -> TraceHeader {
    let mut table = match policy {
        serde_json::Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    table.insert(
        "admission".into(),
        serde_json::json!({ "cpu": true, "ram": true, "default_ram": 0 }),
    );
    TraceHeader::new("synth-host", host(), T0, T0 + 24 * 60 * MIN)
        .with_policy(serde_json::Value::Object(table))
}

/// Past runs of the workloads the generators use, ended before `T0`.
fn seed_history(rng: &mut Rng, repo: &str, workloads: &[(&str, u64)]) -> Vec<DurationSample> {
    let mut out = Vec::new();
    for (w, (workload, typical)) in workloads.iter().enumerate() {
        for k in 0..5u64 {
            let ms = typical / 2 + rng.range(0, *typical);
            out.push(
                DurationSample::new(
                    format!("seed-{w}-{k}"),
                    0,
                    *workload,
                    SampleOutcome::Done,
                    ms,
                    T0 - 3_600_000 + (w as u64) * 1000 + k,
                )
                .with_repo(repo),
            );
        }
    }
    out
}

fn job_id(n: usize) -> String {
    format!("job-{n:05}")
}

/// A CI pipeline: fetch, build (a `build` slot), unit, lint and doc beside
/// each other, then report. Some nodes are cache hits.
fn ci_pipeline(rng: &mut Rng, id: String, submit: u64, repo: &str) -> TraceJob {
    let mut job = TraceJob::new(id, submit, QueueClass::Ci)
        .with_repo(repo)
        .with_meta(TicketMeta::new().with_project(repo.trim_start_matches("https://")));
    let cached = |rng: &mut Rng, node: TraceNode| {
        if rng.chance(15) {
            node.with_outcome(TraceOutcome::Cached)
        } else {
            node
        }
    };
    job = job.with_node(TraceNode::new(
        0,
        "fetch",
        needs(1, 1),
        rng.range(5, 20) * SEC,
    ));
    let build = TraceNode::new(
        1,
        "build",
        needs(4, 8).with_pool("build", 1),
        rng.range(3, 7) * MIN,
    )
    .with_preds(vec![0]);
    job = job.with_node(cached(rng, build));
    for (idx, (workload, lo, hi, cores)) in [("unit", 1, 4, 2), ("lint", 1, 2, 1), ("doc", 1, 3, 1)]
        .into_iter()
        .enumerate()
    {
        let node = TraceNode::new(
            idx as u32 + 2,
            workload,
            needs(cores, 2),
            rng.range(lo, hi) * MIN,
        )
        .with_preds(vec![1]);
        job = job.with_node(cached(rng, node));
    }
    let failed = rng.chance(10);
    let mut report =
        TraceNode::new(5, "report", needs(1, 1), rng.range(2, 10) * SEC).with_preds(vec![2, 3, 4]);
    if failed {
        report = report.with_outcome(TraceOutcome::Failed);
    }
    job.with_node(report)
}

/// Thirteen CI pipelines pushed within half a minute, over a background
/// batch job.
fn ci13_burst(rng: &mut Rng) -> Trace {
    let repo = "https://example.org/acme/app.git";
    let mut jobs = vec![
        TraceJob::new(job_id(0), T0, QueueClass::Batch).with_node(TraceNode::new(
            0,
            "nightly",
            needs(8, 16),
            90 * MIN,
        )),
    ];
    for i in 1..=13 {
        let submit = T0 + MIN + rng.range(0, 30) * SEC;
        jobs.push(ci_pipeline(rng, job_id(i), submit, repo));
    }
    let seed = seed_history(
        rng,
        repo,
        &[("fetch", 10 * SEC), ("build", 5 * MIN), ("unit", 2 * MIN)],
    );
    Trace::new(
        header(serde_json::Value::Null).with_history_seed(seed),
        jobs,
    )
}

/// A layered random DAG of `n` nodes: each node after the first layer waits
/// for one to three nodes of the layer before.
fn layered_dag(rng: &mut Rng, job: TraceJob, n: u32, width: u32) -> TraceJob {
    layered_dag_upto(rng, job, n, width, 600)
}

/// [`layered_dag`] with node durations of 20 s to `max_secs`.
fn layered_dag_upto(
    rng: &mut Rng,
    mut job: TraceJob,
    n: u32,
    width: u32,
    max_secs: u64,
) -> TraceJob {
    let mut layers: Vec<Vec<u32>> = Vec::new();
    let mut idx = 0u32;
    while idx < n {
        let size = (rng.range(1, u64::from(width)) as u32).min(n - idx);
        let layer: Vec<u32> = (idx..idx + size).collect();
        for &i in &layer {
            let mut preds = Vec::new();
            if let Some(prev) = layers.last() {
                for _ in 0..rng.range(1, 3) {
                    preds.push(prev[rng.range(0, prev.len() as u64 - 1) as usize]);
                }
                preds.sort_unstable();
                preds.dedup();
            }
            let cores = rng.range(1, 4);
            let node = TraceNode::new(
                i,
                format!("step-{}", i % 7),
                needs(cores, cores * 2),
                rng.range(20, max_secs) * SEC,
            )
            .with_preds(preds);
            job = job.with_node(node);
        }
        idx += size;
        layers.push(layer);
    }
    job
}

/// Six wide DAG jobs, CI and batch, keep-going and fail-fast.
fn dag_heavy(rng: &mut Rng) -> Trace {
    let jobs = (0..6)
        .map(|i| {
            let class = if i % 2 == 0 {
                QueueClass::Ci
            } else {
                QueueClass::Batch
            };
            let job = TraceJob::new(job_id(i), T0 + (i as u64) * 2 * MIN, class)
                .with_repo("https://example.org/acme/pipelines.git")
                .with_on_failure(if i % 3 == 0 {
                    OnFailure::KeepGoing
                } else {
                    OnFailure::FailFast
                });
            layered_dag(rng, job, 30, 6)
        })
        .collect();
    Trace::new(header(serde_json::Value::Null), jobs)
}

/// Interactive, CI and GPU batch work, plus a batch trial set: long CPU
/// nodes with hard timeouts, never freezable.
fn mixed_shape(rng: &mut Rng) -> Trace {
    let mut jobs = Vec::new();
    let mut n = 0;
    for i in 0..8u64 {
        let trial = TraceJob::new(job_id(n), T0 + i * 15 * SEC, QueueClass::Batch)
            .with_meta(TicketMeta::new().with_project("exp/sweep"))
            .with_node(
                TraceNode::new(0, "trial", needs(4, 8), rng.range(20, 40) * MIN)
                    .with_timeout_ms(45 * MIN),
            );
        jobs.push(trial);
        n += 1;
    }
    for _ in 0..6 {
        let gpu = TraceJob::new(job_id(n), T0 + rng.range(0, 60) * MIN, QueueClass::Batch)
            .with_meta(TicketMeta::new().with_project("ml/train"))
            .with_node(TraceNode::new(
                0,
                "train",
                needs(4, 16).with_gpu(1, 8192),
                rng.range(10, 30) * MIN,
            ));
        jobs.push(gpu);
        n += 1;
    }
    for _ in 0..10 {
        let submit = T0 + rng.range(0, 90) * MIN;
        jobs.push(ci_pipeline(
            rng,
            job_id(n),
            submit,
            "https://example.org/acme/app.git",
        ));
        n += 1;
    }
    for _ in 0..20 {
        let job = TraceJob::new(
            job_id(n),
            T0 + rng.range(0, 120) * MIN,
            QueueClass::Interactive,
        )
        .with_node(TraceNode::new(
            0,
            "shell",
            needs(rng.range(1, 2), 1),
            rng.range(5, 120) * SEC,
        ));
        jobs.push(job);
        n += 1;
    }
    Trace::new(header(serde_json::Value::Null), jobs)
}

/// One project files 150 batch jobs at once; two others file a few after.
fn flood(rng: &mut Rng) -> Trace {
    let mut jobs = Vec::new();
    for i in 0..150 {
        jobs.push(
            TraceJob::new(job_id(i), T0, QueueClass::Batch)
                .with_meta(TicketMeta::new().with_project("big/flood"))
                .with_node(TraceNode::new(
                    0,
                    "chunk",
                    needs(2, 2),
                    rng.range(1, 5) * MIN,
                )),
        );
    }
    for i in 0..10 {
        let project = if i % 2 == 0 { "small/a" } else { "small/b" };
        jobs.push(
            TraceJob::new(
                job_id(150 + i),
                T0 + (i as u64 + 1) * MIN,
                QueueClass::Batch,
            )
            .with_meta(TicketMeta::new().with_project(project))
            .with_node(TraceNode::new(
                0,
                "chunk",
                needs(2, 2),
                rng.range(1, 5) * MIN,
            )),
        );
    }
    Trace::new(header(serde_json::Value::Null), jobs)
}

/// Pushes to two branches, each push a CI pipeline tagged with its branch's
/// supersede key; supersede enforced for CI.
fn supersede_pushes(rng: &mut Rng) -> Trace {
    let policy = serde_json::json!({
        "supersede": {"mode": "enforce", "classes": ["ci"], "protect": []}
    });
    let repo = "https://example.org/acme/app.git";
    let mut jobs = Vec::new();
    let mut generation = [0u64; 2];
    let mut at = T0;
    for i in 0..24 {
        at += rng.range(20, 180) * SEC;
        let branch = usize::from(rng.chance(40));
        let name = ["main", "topic"][branch];
        generation[branch] += 1;
        let tag = SupersedeTag::new(
            format!("example.org/acme/app:ci@{name}"),
            generation[branch],
        )
        .with_ref_name(name);
        let mut job = ci_pipeline(rng, job_id(i), at, repo);
        job.meta = job.meta.clone().with_supersede(tag);
        jobs.push(job);
    }
    Trace::new(header(policy), jobs)
}

/// A wide batch job that needs the whole host, behind a steady stream of
/// small CI jobs; batch has a 30-minute starvation bound.
fn adversarial_starve(rng: &mut Rng) -> Trace {
    let policy = serde_json::json!({"max_wait": {"batch": "30m"}});
    let mut jobs = vec![
        TraceJob::new(job_id(0), T0 + 30 * SEC, QueueClass::Batch).with_node(TraceNode::new(
            0,
            "whole-host",
            needs(16, 32),
            20 * MIN,
        )),
    ];
    let mut at = T0;
    for i in 1..=120 {
        at += rng.range(10, 40) * SEC;
        jobs.push(
            TraceJob::new(job_id(i), at, QueueClass::Ci).with_node(TraceNode::new(
                0,
                "check",
                needs(rng.range(2, 6), 2),
                rng.range(1, 3) * MIN,
            )),
        );
    }
    Trace::new(header(policy), jobs)
}

/// The fixture `name` (one of [`FIXTURES`]) with `seed`.
pub fn fixture(name: &str, seed: u64) -> Trace {
    let mut rng = Rng::new(seed);
    match name {
        "ci13-burst" => ci13_burst(&mut rng),
        "dag-heavy" => dag_heavy(&mut rng),
        "mixed-shape" => mixed_shape(&mut rng),
        "flood" => flood(&mut rng),
        "supersede-pushes" => supersede_pushes(&mut rng),
        "adversarial-starve" => adversarial_starve(&mut rng),
        other => panic!("no fixture {other}"),
    }
}

/// A steady mixed load of about `nodes` nodes (single nodes and small
/// DAGs, all classes) at about 80% of the host's cores: about 480
/// core-seconds of work every 37 s on 16 cores.
pub fn steady(nodes: usize, seed: u64) -> Trace {
    let mut rng = Rng::new(seed);
    let mut jobs = Vec::new();
    let mut total = 0usize;
    let mut at = T0;
    while total < nodes {
        at += rng.range(10, 64) * SEC;
        let id = job_id(jobs.len());
        let job = match rng.range(0, 9) {
            0..=4 => TraceJob::new(id, at, QueueClass::Batch).with_node(TraceNode::new(
                0,
                "unit",
                needs(rng.range(1, 4), 2),
                rng.range(30, 180) * SEC,
            )),
            5..=7 => {
                let n = (rng.range(2, 5) as usize).min(nodes - total) as u32;
                layered_dag_upto(&mut rng, TraceJob::new(id, at, QueueClass::Ci), n, 3, 240)
            }
            _ => TraceJob::new(id, at, QueueClass::Interactive).with_node(TraceNode::new(
                0,
                "shell",
                needs(1, 1),
                rng.range(5, 60) * SEC,
            )),
        };
        total += job.nodes.len();
        jobs.push(job);
    }
    Trace::new(header(serde_json::Value::Null), jobs)
}

/// A recorded trace whose admissions an independent model fixes: `jobs`
/// jobs of one to four nodes in a chain or a fan, every node one core of a
/// `slots`-core host, one class and no priority, so the ledger's order is
/// first come, first served by (filing time, job, node) and conservative
/// backfill admits exactly the head. The model is a `slots`-server FIFO
/// queue; it writes each node's admission and wait into the trace.
pub fn recorded_fifo(jobs: usize, slots: u32, seed: u64) -> Trace {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    let mut at = T0;
    for i in 0..jobs {
        at += rng.range(0, 30) * SEC;
        let mut job = TraceJob::new(job_id(i), at, QueueClass::Batch);
        let n = rng.range(1, 4) as u32;
        let fan = rng.chance(50);
        for idx in 0..n {
            let preds = match idx {
                0 => vec![],
                _ if fan => vec![0],
                _ => vec![idx - 1],
            };
            job = job.with_node(
                TraceNode::new(idx, "work", cpu(1), rng.range(10, 300) * SEC).with_preds(preds),
            );
        }
        out.push(job);
    }
    // A host that gated cpu, as the model's `slots` servers assume, and
    // billed a node only the ram= it declares.
    let header = TraceHeader::new("recorded-host", cpu(u64::from(slots)), T0, T0 + 86_400_000)
        .with_policy(
            serde_json::json!({ "admission": { "cpu": true, "ram": true, "default_ram": 0 } }),
        );
    let mut trace = Trace::new(header, out);
    fifo_model(&mut trace, slots as usize);
    trace
}

/// The independent model: a FIFO queue on `slots` identical servers.
fn fifo_model(trace: &mut Trace, slots: usize) {
    use std::collections::BTreeSet;
    // (job, node) → its admission and end once known.
    let mut end: Vec<Vec<Option<u64>>> = trace
        .jobs
        .iter()
        .map(|j| vec![None; j.nodes.len()])
        .collect();
    // Waiting: (filed, job index, node index).
    let mut waiting: BTreeSet<(u64, usize, usize)> = BTreeSet::new();
    let mut running: Vec<(u64, usize, usize)> = Vec::new();
    let mut next_job = 0;
    let mut t = trace.jobs.first().map_or(0, |j| j.submit_ms);
    loop {
        // Ends at t: successors whose predecessors have all ended file at t.
        let (done, still): (Vec<_>, Vec<_>) = running.into_iter().partition(|r| r.0 <= t);
        running = still;
        for (_, j, n) in done {
            let job = &trace.jobs[j];
            let idx = job.nodes[n].idx;
            for (m, node) in job.nodes.iter().enumerate() {
                if node.preds.contains(&idx)
                    && node.preds.iter().all(|p| {
                        end[j][job.nodes.iter().position(|x| x.idx == *p).unwrap()]
                            .is_some_and(|e| e <= t)
                    })
                {
                    waiting.insert((t, j, m));
                }
            }
        }
        while next_job < trace.jobs.len() && trace.jobs[next_job].submit_ms <= t {
            for (m, node) in trace.jobs[next_job].nodes.iter().enumerate() {
                if node.preds.is_empty() {
                    waiting.insert((t, next_job, m));
                }
            }
            next_job += 1;
        }
        while running.len() < slots {
            let Some(head) = waiting.pop_first() else {
                break;
            };
            let (filed, j, m) = head;
            let node = &mut trace.jobs[j].nodes[m];
            node.admit_ms = Some(t);
            node.wait_ms = Some(t - filed);
            let e = t + node.duration_ms;
            end[j][m] = Some(e);
            running.push((e, j, m));
        }
        let next_end = running.iter().map(|r| r.0).min();
        let next_arrival = trace.jobs.get(next_job).map(|j| j.submit_ms);
        t = match (next_end, next_arrival) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => break,
        };
    }
}
