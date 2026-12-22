// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue estimate --place WORKLOAD` (0.4 participation, P8 and P9,
//! PT-PLACE): which node of the cluster a job of
//! WORKLOAD would be placed on, and why.
//!
//! The nodes are this machine and, with `--nodes FILE` (what `blut cluster
//! status --json` prints, schema `blut.cluster-status/v1`) or, when this
//! machine joined a cluster, the live adverts of its nodes (`p2p` builds).
//! Each node's run estimate comes from the run history by node and by the
//! profile in force there (PT-EST): this machine's from its `[presence]`, a
//! peer's from its advert;
//! [`crate::broker::cluster_place::choose`] picks the earliest estimated
//! finish under each node's profile in force and says why. The table marks
//! the choice, lists every node's finish, run, stretch, input move and
//! estimate basis, and names every node passed over with the reason.
//! `--json` prints `blut.place/v1`. Read-only, except that the first
//! per-node estimate on a machine records its node identity.

use anyhow::{anyhow, bail};
use blut_types::admission::QueueClass;
use serde::Serialize;

use crate::broker::cluster_place::{
    self, Choice, HistoryEstimator, NodeView, PLACE_SCHEMA, PassedOver, PlaceNeeds, RunEstimator,
    Work,
};

use super::estimate::EstimateArgs;

/// `blut queue estimate --place --json`.
#[derive(Debug, Serialize)]
struct PlaceView<'a> {
    work: &'a Work,
    #[serde(flatten)]
    choice: &'a Choice,
}

/// What `--place` was asked to place.
fn work_of(args: &EstimateArgs, workload: &str) -> anyhow::Result<Work> {
    let workload = workload.trim();
    if workload.is_empty() {
        bail!("--place needs a workload: a node label or stage name");
    }
    let cpu = args.cpu.unwrap_or(1.0);
    if !cpu.is_finite() || cpu <= 0.0 {
        bail!("--cpu {cpu}: write a number of cores above 0");
    }
    let ram_gib = args.ram_gib.unwrap_or(0.0);
    if !ram_gib.is_finite() || ram_gib < 0.0 {
        bail!("--ram-gib {ram_gib}: write a size of 0 or more");
    }
    Ok(Work {
        workload: workload.to_string(),
        class: args.class.unwrap_or(QueueClass::Batch),
        needs: PlaceNeeds {
            cpu_cores: cpu,
            ram_bytes: (ram_gib * (1u64 << 30) as f64) as u64,
            gpus: args.gpus.unwrap_or(0),
        },
        input_bytes: args.input_bytes.unwrap_or(0),
    })
}

/// Run `blut queue estimate --place WORKLOAD`.
pub(crate) async fn run(args: &EstimateArgs, workload: &str) -> anyhow::Result<()> {
    let work = work_of(args, workload)?;
    let estimator = tokio::task::spawn_blocking(|| {
        HistoryEstimator::read(crate::broker::history::launch_repo())
    })
    .await?;
    let local = local_view(&estimator);
    let (others, unreachable) = match &args.nodes {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| anyhow!("--nodes {}: {e}", path.display()))?;
            nodes_from_status(&text, &local.id)
                .map_err(|e| anyhow!("--nodes {}: {e}", path.display()))?
        }
        None => live_nodes(&local.id).await?,
    };
    let choice = decide(
        &work,
        local,
        others,
        unreachable,
        &args.input_on,
        &estimator,
    );
    if args.json {
        return crate::cli::json_out::emit(
            PLACE_SCHEMA,
            PlaceView {
                work: &work,
                choice: &choice,
            },
        );
    }
    print!("{}", cluster_place::choice_text(&work, &choice));
    Ok(())
}

/// Give each node its run estimate under its profile in force and whether
/// it holds the input, then choose. `unreachable` nodes are listed as
/// passed over.
fn decide(
    work: &Work,
    local: NodeView,
    others: Vec<NodeView>,
    unreachable: Vec<PassedOver>,
    input_on: &[String],
    estimator: &dyn RunEstimator,
) -> Choice {
    let mut nodes = Vec::with_capacity(others.len() + 1);
    nodes.push(local);
    nodes.extend(others);
    for node in &mut nodes {
        node.run = estimator.run_ms(&work.workload, &node.id, node.profile.as_deref());
        node.holds_input |= input_on
            .iter()
            .any(|name| *name == node.id || node.label.starts_with(name.as_str()));
    }
    let mut choice = cluster_place::choose(work, &nodes, &cluster_place::Policy::default());
    choice.passed_over.extend(unreachable);
    choice
}

/// This machine as placement sees it.
fn local_view(estimator: &HistoryEstimator) -> NodeView {
    let id = estimator.local_id().unwrap_or("local").to_string();
    let snapshot = crate::broker::probe::ResourceSnapshot::probe();
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mut view = NodeView::new(id.clone());
    view.local = true;
    view.label = format!("{} (this machine)", crate::host_identity::hostname());
    view.speed = estimator.speed(&id);
    view.cpus = cpus;
    view.ram_bytes = (snapshot.mem_total_gb * (1u64 << 30) as f64) as u64;
    view.gpus = snapshot.gpu_count();
    if let crate::broker::rules::Reading::Value(load) = crate::broker::probe::load1() {
        view.load1 = Some(load);
    }
    if let (Ok(cfg), Ok(dir)) = (
        crate::config::broker::load(),
        crate::paths::locate_admission_state_dir(),
    ) {
        let (profile, caps) = cluster_place::local_profile_caps(&cfg, &dir, cpus);
        view.profile = profile;
        view.caps = caps;
    }
    view
}

/// The other nodes of a `blut.cluster-status/v1` document, and the ones that
/// did not answer. The row of this machine (`local`, or `local_id`) is
/// skipped: this machine is probed here. A node known only by gossip
/// (`indirect`) is passed over: placement takes a node's own answer
/// (PARTICIPATION.md P9).
#[cfg(feature = "p2p")]
fn nodes_from_status(
    text: &str,
    local_id: &str,
) -> anyhow::Result<(Vec<NodeView>, Vec<PassedOver>)> {
    let doc: serde_json::Value = serde_json::from_str(text)?;
    if let Some(schema) = doc.get("schema").and_then(|s| s.as_str())
        && schema != crate::cli::cluster::STATUS_SCHEMA
    {
        bail!(
            "schema {schema}, not {}",
            crate::cli::cluster::STATUS_SCHEMA
        );
    }
    let rows = doc.get("nodes").and_then(|n| n.as_array()).ok_or_else(|| {
        anyhow!("no `nodes` list (write what `blut cluster status --json` prints)")
    })?;
    let mut nodes = Vec::new();
    let mut unreachable = Vec::new();
    for row in rows {
        if row.get("local").and_then(|l| l.as_bool()) == Some(true) {
            continue;
        }
        let peer = row
            .get("peer_id")
            .and_then(|p| p.as_str())
            .unwrap_or("?")
            .to_string();
        if row.get("indirect").and_then(|i| i.as_bool()) == Some(true) {
            unreachable.push(PassedOver {
                node: peer.clone(),
                label: peer.chars().take(12).collect(),
                why: "known only by gossip: placement takes a node's own answer".into(),
            });
            continue;
        }
        match row.get("advert") {
            Some(advert) => {
                let advert: crate::p2p::cluster::NodeAdvert =
                    serde_json::from_value(advert.clone())
                        .map_err(|e| anyhow!("node {peer}: {e}"))?;
                if advert.withheld {
                    unreachable.push(PassedOver {
                        node: peer.clone(),
                        label: peer.chars().take(12).collect(),
                        why: "withholds its advert: it does not trust this machine".into(),
                    });
                    continue;
                }
                if advert.node == local_id {
                    continue;
                }
                nodes.push(advert.node_view());
            }
            None => unreachable.push(PassedOver {
                node: peer.clone(),
                label: peer.chars().take(12).collect(),
                why: format!(
                    "unreachable: {}",
                    row.get("error")
                        .and_then(|e| e.as_str())
                        .unwrap_or("no advert")
                ),
            }),
        }
    }
    Ok((nodes, unreachable))
}

#[cfg(not(feature = "p2p"))]
fn nodes_from_status(
    _text: &str,
    _local_id: &str,
) -> anyhow::Result<(Vec<NodeView>, Vec<PassedOver>)> {
    bail!("reading cluster nodes needs a build with the `p2p` feature")
}

/// The live adverts of the cluster this machine joined; none when it joined
/// none (or the build has no `p2p`).
#[cfg(feature = "p2p")]
async fn live_nodes(local_id: &str) -> anyhow::Result<(Vec<NodeView>, Vec<PassedOver>)> {
    let Some(rows) = crate::cli::cluster::live_rows(std::time::Duration::from_secs(5)).await?
    else {
        return Ok((Vec::new(), Vec::new()));
    };
    let doc = serde_json::json!({ "nodes": rows });
    nodes_from_status(&doc.to_string(), local_id)
}

#[cfg(not(feature = "p2p"))]
async fn live_nodes(_local_id: &str) -> anyhow::Result<(Vec<NodeView>, Vec<PassedOver>)> {
    Ok((Vec::new(), Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixed run estimates by node.
    struct Runs(Vec<(&'static str, u64)>);

    impl RunEstimator for Runs {
        fn run_ms(&self, _workload: &str, node: &str, _: Option<&str>) -> Option<(u64, String)> {
            self.0
                .iter()
                .find(|(n, _)| *n == node)
                .map(|(_, ms)| (*ms, "node".to_string()))
        }
    }

    fn work(cpu: f64) -> Work {
        Work {
            workload: "compile".into(),
            class: QueueClass::Ci,
            needs: PlaceNeeds {
                cpu_cores: cpu,
                ram_bytes: 0,
                gpus: 0,
            },
            input_bytes: 50 << 20,
        }
    }

    fn here() -> NodeView {
        let mut view = NodeView::new("host-here");
        view.local = true;
        view.label = "desk (this machine)".into();
        view.cpus = 16;
        view
    }

    #[test]
    fn history_by_node_decides_and_the_input_holder_wins_ties() {
        let mut a = NodeView::new("peer-a");
        a.cpus = 16;
        let mut b = NodeView::new("peer-b");
        b.cpus = 16;
        // `peer-b` is fastest by its own history.
        let runs = Runs(vec![
            ("host-here", 30_000),
            ("peer-a", 30_000),
            ("peer-b", 10_000),
        ]);
        let choice = decide(
            &work(1.0),
            here(),
            vec![a.clone(), b.clone()],
            vec![],
            &[],
            &runs,
        );
        assert_eq!(choice.chosen.as_deref(), Some("peer-b"));
        // Equal history: this machine holds the input, so it wins the tie
        // against a peer that would need 0.5 s to receive it.
        let runs = Runs(vec![("host-here", 30_000), ("peer-a", 30_000)]);
        let choice = decide(&work(1.0), here(), vec![a.clone()], vec![], &[], &runs);
        assert_eq!(choice.chosen.as_deref(), Some("host-here"));
        // ... unless the peer holds it too and this machine is busier.
        let mut busy = here();
        busy.running = 20;
        let choice = decide(
            &work(1.0),
            busy,
            vec![a],
            vec![],
            &["peer-a".to_string()],
            &runs,
        );
        assert_eq!(choice.chosen.as_deref(), Some("peer-a"));
    }

    /// PT-EST by profile, through placement: this machine runs `compile`
    /// in 10 s while away and 90 s under its `present` caps; the laptop
    /// (no `[presence]`) takes 30 s. Each node is estimated under its
    /// profile in force, so this machine wins while away and loses while
    /// present. Its runs under both profiles together give a median of
    /// 10 s, which would pick it in both.
    #[test]
    fn placement_estimates_each_node_under_its_current_profile() {
        use blut_types::history::{DurationSample, SampleOutcome};
        let run = |job: String, node: &str, ms: u64, end: u64| {
            DurationSample::new(job, 0, "command", SampleOutcome::Done, ms, end)
                .with_label("compile")
                .with_node(node)
        };
        let mut samples = Vec::new();
        for i in 0..3u64 {
            samples.push(run(format!("a{i}"), "host-here", 10_000, i).with_profile("away"));
            samples.push(run(format!("p{i}"), "host-here", 90_000, 10 + i).with_profile("present"));
            samples.push(run(format!("l{i}"), "laptop", 30_000, 20 + i));
        }
        let estimator = HistoryEstimator::over(samples, crate::broker::history::NodeContext::new());
        let mut laptop = NodeView::new("laptop");
        laptop.cpus = 16;
        let place = |profile: Option<&str>| {
            let mut local = here();
            local.profile = profile.map(str::to_string);
            decide(
                &work(1.0),
                local,
                vec![laptop.clone()],
                vec![],
                &[],
                &estimator,
            )
        };

        let away = place(Some("away"));
        assert_eq!(away.chosen.as_deref(), Some("host-here"), "{away:?}");
        assert_eq!(away.ranked[0].run_ms, 10_000);
        assert_eq!(away.ranked[0].basis, "node");

        let present = place(Some("present"));
        assert_eq!(present.chosen.as_deref(), Some("laptop"), "{present:?}");
        let here_row = present
            .ranked
            .iter()
            .find(|s| s.node == "host-here")
            .unwrap();
        assert_eq!(here_row.run_ms, 90_000);
        assert_eq!(here_row.profile.as_deref(), Some("present"));
        let text = cluster_place::choice_text(&work(1.0), &present);
        assert!(text.contains("present"), "{text}");

        // A profile with no runs of its own: the machine's runs under every
        // profile (no `unknown` ones here), and the basis says so.
        let game = place(Some("game"));
        let here_row = game.ranked.iter().find(|s| s.node == "host-here").unwrap();
        assert_eq!(here_row.basis, "any_profile");
    }

    #[test]
    fn bad_needs_are_refused() {
        let args = EstimateArgs::for_place(Some(0.0));
        assert!(
            work_of(&args, "compile")
                .unwrap_err()
                .to_string()
                .contains("--cpu")
        );
        let args = EstimateArgs::for_place(None);
        assert!(work_of(&args, " ").is_err());
        let w = work_of(&args, "compile").unwrap();
        assert_eq!((w.needs.cpu_cores, w.class), (1.0, QueueClass::Batch));
    }

    #[cfg(feature = "p2p")]
    #[test]
    fn a_cluster_status_document_reads_as_nodes() {
        let doc = serde_json::json!({
            "schema": "blut.cluster-status/v1",
            "seed": "127.0.0.1:9320",
            "nodes": [
                {"peer_id": "aa", "seed": true, "local": false, "advert": {
                    "node": "peer-aa", "peer_id": "aabbccddeeff00", "host": "tower",
                    "worker": true,
                    "capacity": {"cpus": 32, "ram_bytes": 68719476736u64, "gpus": 0, "max_tasks": 8},
                    "profile": "present",
                    "caps": {"classes": ["ci", "batch"], "cpu_cores": 3.2},
                    "speed": 2.0,
                    "load": {"load1": 1.0, "tasks_running": 0}}},
                {"peer_id": "bb", "seed": false, "local": true, "advert": {"node": "host-here"}},
                {"peer_id": "cc", "seed": false, "local": false, "error": "no answer within 5s"},
                {"peer_id": "dd", "seed": false, "local": false,
                 "advert": {"peer_id": "dd", "withheld": true}},
                {"peer_id": "ee", "seed": false, "local": false, "indirect": true,
                 "via": "aa", "age_secs": 12, "advert": {
                    "node": "peer-ee", "peer_id": "ee", "worker": true,
                    "capacity": {"cpus": 128, "ram_bytes": 68719476736u64, "max_tasks": 64},
                    "speed": 9.0}},
            ],
        });
        let (nodes, unreachable) = nodes_from_status(&doc.to_string(), "host-here").unwrap();
        assert_eq!(nodes.len(), 1, "this machine's row is skipped");
        assert_eq!(nodes[0].id, "peer-aa");
        assert_eq!(nodes[0].caps.cpu_cores, Some(3.2));
        assert_eq!(unreachable.len(), 3);
        assert!(unreachable[0].why.contains("no answer within 5s"));
        assert!(unreachable[1].why.contains("withholds its advert"));
        // `ee`, known only by gossip, is never placed on, however fast.
        assert_eq!(unreachable[2].node, "ee");
        assert!(unreachable[2].why.contains("known only by gossip"));
        // `tower` is twice as fast, but its `present` profile caps BLUT at
        // 3.2 cores: 4-core CI work is never placed there (P4).
        let choice = decide(&work(4.0), here(), nodes, unreachable, &[], &Runs(vec![]));
        assert_eq!(choice.chosen.as_deref(), Some("host-here"));
        let text = cluster_place::choice_text(&work(4.0), &choice);
        assert!(text.contains("caps BLUT at 3.2 cores"), "{text}");
        assert!(text.contains("unreachable: no answer within 5s"), "{text}");
        let bad = serde_json::json!({"schema": "blut.other/v1", "nodes": []});
        assert!(nodes_from_status(&bad.to_string(), "x").is_err());
    }
}
