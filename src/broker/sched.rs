// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-node scheduling facts of a plan (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md, section S3-sched): each node's duration estimate
//! and its remaining critical path. The executor computes them once per plan
//! and puts them on every host-admission query of the node, so its ticket and
//! lease carry figures frozen at filing, and every process that reads the
//! queue decides from the same numbers.
//!
//! - **Estimate.** The node's [`Estimate`] from the duration history
//!   ([`HistorySource`]; on disk, `history::estimate_node`), keyed by
//!   [`EstimateKey`]: the launch repository (`history::launch_repo`, what
//!   `provenance.json` records) and the workload (the node's label, else its
//!   stage name). Fewer than `DEFAULT_MIN_SAMPLES` done samples stay
//!   [`Estimate::NoHistory`]; the deciders substitute `[queue]
//!   unknown_estimate` themselves.
//! - **Critical path.** `cp(n) = d(n) + max over the successors s of cp(s)`
//!   (nothing for a node without successors), over plan edges and condition
//!   gates, in saturating `u64` milliseconds. `d(n)` is the median of a known
//!   estimate, else `[queue] unknown_estimate`. This is the node's upward
//!   rank: from its admission, how long until the last node that depends on
//!   it could finish, given unlimited parallelism.
//!
//! Facts are indexed by topological position, the executor's `node_idx`
//! (`CompiledPlan::graph_structure`). Nodes added while the plan runs (map
//! expansions, spawns) have none. The hard timeout is not a fact here: the
//! executor passes the node's `task.timeout.hard`.

use std::collections::BTreeMap;

use blut_types::queue::Estimate;

use super::estimate::HistorySource;
use super::history::EstimateKey;
use crate::config::broker::BrokerConfig;
use crate::framework::graph::PlanGraph;
use crate::framework::plan::CompiledPlan;

/// One node's facts: its estimate and its remaining critical path (ms).
pub(crate) type NodeFacts = (Option<Estimate>, Option<u64>);

/// For each node of `plan`, by topological position: its estimate and its
/// remaining critical path (ms). A plan that does not order (empty or
/// cyclic, so it never runs) gets `(None, None)` for every node.
pub(crate) fn plan_facts(
    plan: &CompiledPlan,
    history: &dyn HistorySource,
    cfg: &BrokerConfig,
) -> Vec<NodeFacts> {
    // A unit test that runs the executor with a host layer but leaves the
    // admission directory unset would otherwise ingest the real job history
    // into the real state directory.
    #[cfg(test)]
    if std::env::var_os("BLUT_ADMISSION_DIR").is_none() {
        let no_history: Vec<blut_types::history::DurationSample> = Vec::new();
        return facts_in_repo(plan, None, &no_history, cfg);
    }
    facts_in_repo(plan, super::history::launch_repo(), history, cfg)
}

/// [`plan_facts`] for work launched from `repo`.
fn facts_in_repo(
    plan: &CompiledPlan,
    repo: Option<String>,
    history: &dyn HistorySource,
    cfg: &BrokerConfig,
) -> Vec<NodeFacts> {
    match plan.graph_structure() {
        Ok(graph) => graph_facts(
            &graph,
            repo.as_deref(),
            history,
            saturating_ms(cfg.queue.unknown_estimate()),
        ),
        Err(_) => vec![(None, None); plan.n_nodes()],
    }
}

/// The facts of every node of `graph` (indexed by `idx`, its topological
/// position), with `unknown_ms` as the duration of a node without a known
/// estimate. Nodes of one workload share one history lookup.
fn graph_facts(
    graph: &PlanGraph,
    repo: Option<&str>,
    history: &dyn HistorySource,
    unknown_ms: u64,
) -> Vec<NodeFacts> {
    let n = graph.nodes.len();
    let mut by_workload: BTreeMap<&str, Estimate> = BTreeMap::new();
    let mut estimates: Vec<Option<Estimate>> = vec![None; n];
    for node in &graph.nodes {
        let Some(slot) = estimates.get_mut(node.idx) else {
            continue;
        };
        let workload = node.label.as_deref().unwrap_or(&node.stage_name);
        let estimate = by_workload.entry(workload).or_insert_with(|| {
            history.estimate(&EstimateKey::new(repo.map(str::to_string), workload))
        });
        *slot = Some(estimate.clone());
    }
    let durations: Vec<u64> = estimates
        .iter()
        .map(|estimate| duration_ms(estimate.as_ref(), unknown_ms))
        .collect();
    let arcs = graph.edges.iter().map(|edge| (edge.from, edge.to)).chain(
        graph
            .condition_gates
            .iter()
            .map(|gate| (gate.condition, gate.target)),
    );
    let paths = critical_paths(&durations, arcs);
    estimates
        .into_iter()
        .enumerate()
        .map(|(i, estimate)| (estimate, paths.as_ref().map(|cp| cp[i])))
        .collect()
}

/// The duration a node is planned with: the median of a known estimate,
/// else `unknown_ms`.
fn duration_ms(estimate: Option<&Estimate>, unknown_ms: u64) -> u64 {
    match estimate {
        Some(Estimate::Known { median_ms, .. }) => *median_ms,
        _ => unknown_ms,
    }
}

/// The upward rank of every node: `durations[n]` plus the largest rank among
/// its successors along `arcs` (`(from, to)` node indices), saturating.
/// Sinks are ranked first, so the order of the nodes and of the arcs does not
/// matter. `None` when an arc names a node out of range or the arcs form a
/// cycle.
fn critical_paths(
    durations: &[u64],
    arcs: impl IntoIterator<Item = (usize, usize)>,
) -> Option<Vec<u64>> {
    let n = durations.len();
    let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); n];
    // How many successors of each node are not ranked yet.
    let mut unranked = vec![0usize; n];
    for (from, to) in arcs {
        if from >= n || to >= n {
            return None;
        }
        predecessors[to].push(from);
        unranked[from] += 1;
    }
    let mut longest_successor = vec![0u64; n];
    let mut rank = vec![0u64; n];
    let mut ready: Vec<usize> = (0..n).filter(|&i| unranked[i] == 0).collect();
    let mut ranked = 0;
    while let Some(node) = ready.pop() {
        rank[node] = durations[node].saturating_add(longest_successor[node]);
        ranked += 1;
        for &p in &predecessors[node] {
            longest_successor[p] = longest_successor[p].max(rank[node]);
            unranked[p] -= 1;
            if unranked[p] == 0 {
                ready.push(p);
            }
        }
    }
    (ranked == n).then_some(rank)
}

/// `d` in whole milliseconds, `u64::MAX` when it does not fit.
fn saturating_ms(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use blut_types::history::{DurationSample, SampleOutcome};

    use super::*;
    use crate::framework::graph::{PlanGraphConditionGate, PlanGraphEdge, PlanGraphNode};

    /// `[queue] unknown_estimate` in these tests: ten minutes.
    const UNKNOWN_MS: u64 = 600_000;

    /// The chain-plus-fan DAG: fetch, then build, then unit and lint side by
    /// side, then report after unit.
    const DAG: &str = r#"
version = 1

[[node]]
id = "fetch"
label = "fetch"
run = ["true"]

[[node]]
id = "build"
label = "build"
run = ["true"]
after = ["fetch"]

[[node]]
id = "unit"
label = "unit"
run = ["true"]
after = ["build"]

[[node]]
id = "lint"
label = "lint"
run = ["true"]
after = ["build"]

[[node]]
id = "report"
label = "report"
run = ["true"]
after = ["unit"]
"#;

    /// The same DAG, its nodes written in the opposite order.
    const DAG_REVERSED: &str = r#"
version = 1

[[node]]
id = "report"
label = "report"
run = ["true"]
after = ["unit"]

[[node]]
id = "lint"
label = "lint"
run = ["true"]
after = ["build"]

[[node]]
id = "unit"
label = "unit"
run = ["true"]
after = ["build"]

[[node]]
id = "build"
label = "build"
run = ["true"]
after = ["fetch"]

[[node]]
id = "fetch"
label = "fetch"
run = ["true"]
"#;

    /// The same DAG with lint written before unit, so lint takes the lower
    /// position.
    const DAG_LINT_FIRST: &str = r#"
version = 1

[[node]]
id = "build"
label = "build"
run = ["true"]
after = ["fetch"]

[[node]]
id = "lint"
label = "lint"
run = ["true"]
after = ["build"]

[[node]]
id = "fetch"
label = "fetch"
run = ["true"]

[[node]]
id = "report"
label = "report"
run = ["true"]
after = ["unit"]

[[node]]
id = "unit"
label = "unit"
run = ["true"]
after = ["build"]
"#;

    /// Done samples of `workload`, one per duration, ending in that order.
    fn done(workload: &str, durations_ms: &[u64]) -> Vec<DurationSample> {
        durations_ms
            .iter()
            .zip(0u64..)
            .map(|(&ms, i)| {
                DurationSample::new(
                    format!("job-{workload}-{i}"),
                    0,
                    "command",
                    SampleOutcome::Done,
                    ms,
                    1_000 + i,
                )
                .with_label(workload)
            })
            .collect()
    }

    /// The history of the chain-plus-fan DAG: fetch has exactly three done
    /// samples, build five, unit three, lint two (and one failed) and report
    /// none.
    fn history() -> Vec<DurationSample> {
        let mut samples = Vec::new();
        samples.extend(done("fetch", &[3_000, 1_000, 2_000]));
        samples.extend(done("build", &[8_000, 4_000, 6_000, 7_000, 5_000]));
        samples.extend(done("unit", &[30_000, 20_000, 25_000]));
        samples.extend(done("lint", &[100, 200]));
        samples.push(
            DurationSample::new("job-lint-f", 0, "command", SampleOutcome::Failed, 50, 9_000)
                .with_label("lint"),
        );
        samples
    }

    /// The hand-computed facts of the chain-plus-fan DAG over [`history`],
    /// by label. Nearest rank: of n sorted samples, the median is the
    /// ceil(n/2)-th and the p80 the ceil(4n/5)-th.
    fn hand_computed() -> BTreeMap<String, NodeFacts> {
        let report = UNKNOWN_MS;
        let unit = 25_000 + report;
        let lint = UNKNOWN_MS;
        let build = 6_000 + unit.max(lint);
        let fetch = 2_000 + build;
        [
            ("fetch", Estimate::known(3, 2_000, 3_000, None), fetch),
            ("build", Estimate::known(5, 6_000, 7_000, None), build),
            ("unit", Estimate::known(3, 25_000, 30_000, None), unit),
            ("lint", Estimate::no_history(2, 3), lint),
            ("report", Estimate::no_history(0, 3), report),
        ]
        .into_iter()
        .map(|(label, estimate, cp)| (label.to_string(), (Some(estimate), Some(cp))))
        .collect()
    }

    fn config(unknown: &str) -> BrokerConfig {
        toml::from_str(&format!("[queue]\nunknown_estimate = \"{unknown}\"\n")).unwrap()
    }

    /// `dag` lowered and compiled as `blut run FILE.toml` does.
    fn compile(dag: &str) -> CompiledPlan {
        let spec = crate::commands::dag_file::lower_toml(dag, &std::env::temp_dir()).unwrap();
        let mut reg = crate::framework::Registry::new();
        crate::commands::register(&mut reg);
        spec.compile(&reg).unwrap()
    }

    /// The labels of `plan`'s nodes, by topological position.
    fn labels(plan: &CompiledPlan) -> Vec<String> {
        plan.graph_structure()
            .unwrap()
            .nodes
            .into_iter()
            .map(|node| node.label.unwrap())
            .collect()
    }

    /// `facts` of `plan` by node label.
    fn by_label(plan: &CompiledPlan, facts: Vec<NodeFacts>) -> BTreeMap<String, NodeFacts> {
        let labels = labels(plan);
        assert_eq!(facts.len(), labels.len());
        labels.into_iter().zip(facts).collect()
    }

    /// A plan graph of `(stage, label)` nodes and `edges`.
    fn graph(nodes: &[(&str, Option<&str>)], edges: &[(usize, usize)]) -> PlanGraph {
        PlanGraph {
            name: "sched-test".into(),
            nodes: nodes
                .iter()
                .enumerate()
                .map(|(idx, (stage, label))| PlanGraphNode {
                    idx,
                    stage_name: stage.to_string(),
                    args_summary: String::new(),
                    label: label.map(str::to_string),
                    needs: None,
                })
                .collect(),
            edges: edges
                .iter()
                .map(|&(from, to)| PlanGraphEdge { from, to })
                .collect(),
            condition_gates: Vec::new(),
        }
    }

    #[test]
    fn chain_plus_fan_ranks_are_the_hand_computed_upward_ranks() {
        let plan = compile(DAG);
        let facts = facts_in_repo(&plan, None, &history(), &config("10m"));
        assert_eq!(by_label(&plan, facts), hand_computed());
    }

    #[test]
    fn too_little_history_is_no_history_and_its_path_uses_unknown_estimate() {
        let plan = compile(DAG);
        let facts = by_label(
            &plan,
            facts_in_repo(&plan, None, &history(), &config("10m")),
        );
        // Two done samples (the failed one does not count), and none.
        assert_eq!(facts["lint"].0, Some(Estimate::no_history(2, 3)));
        assert_eq!(facts["report"].0, Some(Estimate::no_history(0, 3)));
        assert_eq!(facts["report"].1, Some(UNKNOWN_MS));
        // Another unknown_estimate moves every path through them.
        let facts = by_label(&plan, facts_in_repo(&plan, None, &history(), &config("1m")));
        assert_eq!(facts["report"].1, Some(60_000));
        assert_eq!(facts["unit"].1, Some(25_000 + 60_000));
        assert_eq!(facts["fetch"].1, Some(2_000 + 6_000 + 25_000 + 60_000));
    }

    #[test]
    fn three_samples_give_the_nearest_rank_median_and_p80() {
        let one = graph(&[("command", Some("w"))], &[]);
        let estimate = |samples: Vec<DurationSample>| {
            graph_facts(&one, None, &samples, UNKNOWN_MS)
                .remove(0)
                .0
                .unwrap()
        };
        assert_eq!(estimate(done("w", &[])), Estimate::no_history(0, 3));
        assert_eq!(estimate(done("w", &[5, 9])), Estimate::no_history(2, 3));
        assert_eq!(
            estimate(done("w", &[9_000, 1_000, 4_000])),
            Estimate::known(3, 4_000, 9_000, None)
        );
        assert_eq!(
            estimate(done("w", &[40, 10, 30, 20])),
            Estimate::known(4, 20, 40, None)
        );
        assert_eq!(
            estimate(done("w", &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
            Estimate::known(10, 5, 8, None)
        );
    }

    #[test]
    fn facts_do_not_depend_on_the_run_or_the_order_of_the_nodes() {
        let cfg = config("10m");
        let plans = [compile(DAG), compile(DAG_REVERSED), compile(DAG_LINT_FIRST)];
        let positions: Vec<Vec<String>> = plans.iter().map(labels).collect();
        assert_ne!(positions[0], positions[2], "lint moved: {positions:?}");
        for plan in &plans {
            let first = facts_in_repo(plan, None, &history(), &cfg);
            let again = facts_in_repo(plan, None, &history(), &cfg);
            assert_eq!(first, again);
            assert_eq!(by_label(plan, first), hand_computed());
        }
        // The ranks do not depend on the order of the arcs either.
        let durations: [u64; 4] = [5, 7, 11, 13];
        let arcs = [(0, 1), (0, 2), (2, 3), (1, 3)];
        let forward = critical_paths(&durations, arcs).unwrap();
        let mut reversed = arcs;
        reversed.reverse();
        assert_eq!(critical_paths(&durations, reversed).unwrap(), forward);
        assert_eq!(forward, vec![5 + 11 + 13, 7 + 13, 11 + 13, 13]);
    }

    #[test]
    fn condition_gates_count_as_successors() {
        // 0 -> 1 by an edge, 0 -> 2 by a condition gate only.
        let mut gated = graph(
            &[("decide", None), ("cheap", None), ("costly", None)],
            &[(0, 1)],
        );
        gated.condition_gates.push(PlanGraphConditionGate {
            condition: 0,
            target: 2,
            when: true,
        });
        let mut samples = done("decide", &[10, 10, 10]);
        samples.extend(done("cheap", &[20, 20, 20]));
        samples.extend(done("costly", &[900, 900, 900]));
        let paths: Vec<Option<u64>> = graph_facts(&gated, None, &samples, UNKNOWN_MS)
            .into_iter()
            .map(|facts| facts.1)
            .collect();
        assert_eq!(paths, vec![Some(910), Some(20), Some(900)]);
    }

    #[test]
    fn the_workload_is_the_label_else_the_stage_name() {
        let two = graph(&[("fit", None), ("fit", Some("fit fold 1"))], &[(0, 1)]);
        let mut samples = done("fit", &[100, 100, 100]);
        samples.extend(done("fit fold 1", &[7, 7, 7]));
        let facts = graph_facts(&two, None, &samples, UNKNOWN_MS);
        assert_eq!(facts[0].0, Some(Estimate::known(3, 100, 100, None)));
        assert_eq!(facts[1].0, Some(Estimate::known(3, 7, 7, None)));
        assert_eq!(facts[0].1, Some(107));
    }

    #[test]
    fn the_repository_keys_the_estimate_with_the_unkeyed_fallback() {
        let one = graph(&[("command", Some("w"))], &[]);
        let mut samples = done("w", &[1, 1, 1]);
        samples.extend(
            done("w", &[50, 50, 50])
                .into_iter()
                .map(|s| s.with_repo("github.com/o/r")),
        );
        let estimate = |repo| graph_facts(&one, repo, &samples, UNKNOWN_MS).remove(0).0;
        assert_eq!(
            estimate(Some("github.com/o/r")),
            Some(Estimate::known(3, 50, 50, None))
        );
        assert_eq!(
            estimate(Some("github.com/o/other")),
            Some(Estimate::known(3, 1, 1, None)),
            "a repository without samples of the workload uses the unkeyed ones"
        );
        assert_eq!(estimate(None), Some(Estimate::known(3, 1, 1, None)));
    }

    #[test]
    fn extreme_values_saturate_without_a_panic() {
        assert_eq!(
            critical_paths(&[u64::MAX, u64::MAX, 1], [(0, 1), (1, 2)]),
            Some(vec![u64::MAX, u64::MAX, 1])
        );
        assert_eq!(
            critical_paths(&[1, u64::MAX - 1, 5], [(0, 1), (1, 2)]),
            Some(vec![u64::MAX, u64::MAX, 5])
        );
        assert_eq!(saturating_ms(Duration::MAX), u64::MAX);
        // Through the whole computation: the longest recorded durations and
        // the longest unknown estimate.
        let chain = graph(&[("a", None), ("b", None), ("c", None)], &[(0, 1), (1, 2)]);
        let samples = done("a", &[u64::MAX, u64::MAX, u64::MAX]);
        let facts = graph_facts(&chain, None, &samples, u64::MAX);
        assert_eq!(
            facts[0].0,
            Some(Estimate::known(3, u64::MAX, u64::MAX, None))
        );
        assert!(facts.iter().all(|f| f.1 == Some(u64::MAX)), "{facts:?}");
    }

    #[test]
    fn a_graph_that_does_not_order_has_no_paths() {
        assert_eq!(critical_paths(&[1, 2], [(0, 1), (1, 0)]), None);
        assert_eq!(critical_paths(&[1], [(0, 0)]), None);
        assert_eq!(critical_paths(&[1], [(0, 3)]), None);
        assert_eq!(critical_paths(&[], std::iter::empty()), Some(Vec::new()));
        // Its estimates stay.
        let cyclic = graph(&[("a", None), ("b", None)], &[(0, 1), (1, 0)]);
        let facts = graph_facts(&cyclic, None, &Vec::<DurationSample>::new(), UNKNOWN_MS);
        assert!(facts.iter().all(|f| f.0.is_some() && f.1.is_none()));
    }

    /// Points the admission and jobs directories at a temp dir while
    /// holding TEST_ENV_LOCK.
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let mut saved = Vec::new();
            for (key, sub) in [
                ("BLUT_ADMISSION_DIR", "admission"),
                ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ] {
                let path = dir.path().join(sub);
                std::fs::create_dir_all(&path).unwrap();
                saved.push((key, std::env::var_os(key)));
                // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
                unsafe { std::env::set_var(key, path) };
            }
            Self {
                dir,
                saved,
                _lock: lock,
            }
        }

        /// Write `samples` as the duration history on disk.
        fn write_history(&self, samples: &[DurationSample]) {
            let dir = self.dir.path().join("admission").join("history");
            std::fs::create_dir_all(&dir).unwrap();
            let lines: String = samples
                .iter()
                .map(|s| serde_json::to_string(s).unwrap() + "\n")
                .collect();
            std::fs::write(dir.join("durations.jsonl"), lines).unwrap();
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is still held.
                unsafe {
                    match value {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    /// What the executor computes: [`plan_facts`] over the history on disk,
    /// for work launched from this checkout (whose repository has no samples
    /// of its own, so the unkeyed ones count).
    #[test]
    fn plan_facts_reads_the_history_on_disk() {
        let sandbox = Sandbox::new();
        sandbox.write_history(&history());
        let plan = compile(DAG);
        let facts = plan_facts(
            &plan,
            &crate::broker::estimate::DiskHistory::new(),
            &config("10m"),
        );
        assert_eq!(by_label(&plan, facts), hand_computed());
    }
}
