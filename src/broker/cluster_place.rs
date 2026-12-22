// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cluster placement (0.4 participation, P8 and P9, docs/PARTICIPATION.md,
//! package PT-PLACE): which node of a cluster a piece of work should run on.
//!
//! [`choose`] is a pure function over one [`NodeView`] per candidate node and
//! the [`Work`] to place. It picks the node with the **earliest estimated
//! finish** and says why ([`Choice`]). The callers build the views:
//!
//! - the mesh execution adapter (`--launcher p2p`), from each worker's hello
//!   and advert (`p2p::cluster::NodeAdvert`) and the per-node run history;
//! - `launch = "auto"` placement over SSH hosts (`broker::placement`), from
//!   the per-node run history, among the hosts whose own admission takes the
//!   node now;
//! - `blut queue estimate --place`, which prints the table.
//!
//! **The estimate of one node** is `start + transfer + run × stretch`:
//!
//! - `run` is the node's own duration estimate for the workload under the
//!   profile in force there (PT-EST, `broker::history::estimate_detail` with
//!   the node and its profile: its own runs under that profile, else under
//!   `unknown` (history from before profiles were recorded), else under every
//!   profile, else every node's scaled by calibrated speed; a node with no
//!   profile counts every profile). A node without one borrows the
//!   median of the others'; when no node has one, every node gets
//!   [`Policy::nominal_run_ms`] divided by its calibrated speed (1 when not
//!   calibrated), so only the speeds decide.
//! - `stretch` is the profile headroom (P2, P4, P5). The cores BLUT may use
//!   there are the lower of its CPUs and the ceiling of the participation
//!   profile in force (`cpu = "40%"` is 40 % of its CPUs), less what its
//!   running tasks need, and never more than the CPUs its load average leaves
//!   idle. When that is less than the work needs, the run stretches by the
//!   ratio, at most [`MAX_STRETCH`]. A capped node therefore loses to an
//!   uncapped one of the same speed.
//! - `start` is zero while the node has a free task slot; past its slots the
//!   work waits about one run per slot it is behind.
//! - `transfer` is the input's size over [`Policy::transfer_bytes_per_sec`]
//!   when the node does not hold the input already (data locality). The
//!   submitting machine always holds it.
//!
//! **Never past a node's profile (P4).** A node whose profile in force caps
//! BLUT below what the work needs (`cpu`, `ram`, or `gpu = false` for work
//! that needs a GPU), or whose machine has less than it needs, is passed
//! over with the reason. Placement reads a node's profile from its own
//! `broker.toml` (through its advert); nothing here can raise it, and the
//! node's own admission still decides when the work arrives.
//!
//! **Ties.** Every node whose finish is within [`Policy::tie_tolerance`] of
//! the earliest counts as tied. Among those, a node that holds the input
//! wins (locality, when the input has a known size), then the one with the
//! fewest of this submitter's tasks in flight, then the earlier finish,
//! then the one with more cores to spare under its profile (an owner at a
//! capped machine is left alone when an idle one does as well), then the
//! caller's order. `launch = "auto"` over SSH hosts counts the nodes each
//! machine's admission runs now as its tasks in flight
//! (`broker::placement`).
//!
//! **Fair share across the cluster.** A node's running tasks, from every
//! submitter, count against its slots and headroom, so a submitter does not
//! pile its work onto a node others already keep busy, and its own tasks in
//! flight spread a plan over the tied nodes. Fair share between projects on
//! one node stays that node's own admission (`[queue.fair_share]`, S3-fair):
//! the node is the authority over its capacity (P4).

use std::fmt::Write as _;

use blut_types::admission::{QueueClass, ResourceNeeds};
use serde::{Deserialize, Serialize};

use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::CpuCeiling;

/// The most a profile cap stretches a run in the estimate.
pub(crate) const MAX_STRETCH: f64 = 16.0;

/// Schema of `blut queue estimate --place --json`.
pub(crate) const PLACE_SCHEMA: &str = "blut.place/v1";

/// The knobs of [`choose`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Policy {
    /// The run estimate of a node when no node has history (ms, before the
    /// node's speed divides it).
    pub nominal_run_ms: u64,
    /// The assumed transfer rate of an input to a node that lacks it.
    pub transfer_bytes_per_sec: u64,
    /// Finishes within this fraction of the earliest are tied.
    pub tie_tolerance: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            nominal_run_ms: 60_000,
            transfer_bytes_per_sec: 100 * 1024 * 1024,
            tie_tolerance: 0.02,
        }
    }
}

/// What the work needs, as placement reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub(crate) struct PlaceNeeds {
    /// CPU cores; 0 (undeclared) counts as one.
    pub cpu_cores: f64,
    /// RAM, bytes.
    pub ram_bytes: u64,
    /// GPU devices.
    pub gpus: u32,
}

impl PlaceNeeds {
    /// From a node's declared needs.
    pub(crate) fn from_needs(needs: &ResourceNeeds) -> Self {
        Self {
            cpu_cores: f64::from(needs.cpu_millis) / 1000.0,
            ram_bytes: needs.ram_bytes,
            gpus: needs.gpu.count,
        }
    }

    fn cores(&self) -> f64 {
        if self.cpu_cores.is_finite() && self.cpu_cores > 0.0 {
            self.cpu_cores
        } else {
            1.0
        }
    }
}

/// The participation caps of the profile in force on a node, for the
/// classes they apply to (PT-CAP). Every field has a default, so a node
/// that sends none (or an older one) reads as uncapped.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ProfileCaps {
    /// The classes the caps apply to; empty caps nothing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<QueueClass>,
    /// The CPU ceiling, in cores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<f64>,
    /// The RAM cap, bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_bytes: Option<u64>,
    /// `false` when the profile takes the GPU away (`gpu = false`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<bool>,
}

impl ProfileCaps {
    /// Whether any cap is set.
    pub fn is_empty(&self) -> bool {
        self.cpu_cores.is_none() && self.ram_bytes.is_none() && self.gpu.is_none()
    }

    /// The caps work of `class` runs under: none for a class the profile
    /// does not cap (interactive is never capped).
    fn for_class(&self, class: QueueClass) -> Option<&Self> {
        (class != QueueClass::Interactive && self.classes.contains(&class) && !self.is_empty())
            .then_some(self)
    }
}

/// The profile in force on this machine and its caps, from `cfg` and the
/// presence state (and any active trigger) under `admission_dir`, on a
/// machine of `cpus` CPUs.
/// `(None, empty)` without `[presence]`.
pub(crate) fn local_profile_caps(
    cfg: &BrokerConfig,
    admission_dir: &std::path::Path,
    cpus: u32,
) -> (Option<String>, ProfileCaps) {
    if !cfg.presence.is_enabled() {
        return (None, ProfileCaps::default());
    }
    let eff = crate::broker::presence::effective(
        admission_dir,
        &cfg.presence,
        crate::broker::presence::now_unix_ms(),
    );
    // The trigger's profile when one is active (PT-GAME), else the state's.
    let (name, profile) = eff.profile(&cfg.presence);
    let mut caps = ProfileCaps {
        classes: profile.classes.clone(),
        ..ProfileCaps::default()
    };
    if let Some(cpu) = &profile.slice_caps.cpu {
        caps.cpu_cores = Some(match cpu.ceiling {
            CpuCeiling::Percent(p) => p / 100.0 * f64::from(cpus.max(1)),
            CpuCeiling::Cores(c) => c,
        });
    }
    caps.ram_bytes = profile.slice_caps.ram_bytes;
    // `gpu = false` is a GPU limit of 0 for every capped class.
    let gpu_off = !profile.classes.is_empty()
        && profile
            .classes
            .iter()
            .all(|class| profile.gpu_limit(*class) == Some(0));
    if gpu_off {
        caps.gpu = Some(false);
    }
    (Some(name.to_string()), caps)
}

/// One candidate node as placement sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeView {
    /// Its node identity (or host name, or peer id).
    pub id: String,
    /// How it is shown (`host (peer)`).
    pub label: String,
    /// Whether it is the submitting machine.
    pub local: bool,
    /// Calibrated relative speed.
    pub speed: Option<f64>,
    /// CPUs, 0 when unknown.
    pub cpus: u32,
    /// RAM, bytes, 0 when unknown.
    pub ram_bytes: u64,
    /// GPU devices.
    pub gpus: u32,
    /// The profile in force, when it has `[presence]`.
    pub profile: Option<String>,
    /// That profile's caps.
    pub caps: ProfileCaps,
    /// Tasks it runs now, from every submitter.
    pub running: u32,
    /// Its task slots; `None` is not bounded.
    pub max_tasks: Option<u32>,
    /// One-minute load average, when known.
    pub load1: Option<f64>,
    /// This submitter's tasks in flight there.
    pub in_flight: u32,
    /// Whether it already holds the work's input.
    pub holds_input: bool,
    /// Its own duration estimate for the work (ms), and where it came from.
    pub run: Option<(u64, String)>,
}

impl NodeView {
    /// A node with nothing known but its identity.
    pub(crate) fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            label: id.clone(),
            id,
            local: false,
            speed: None,
            cpus: 0,
            ram_bytes: 0,
            gpus: 0,
            profile: None,
            caps: ProfileCaps::default(),
            running: 0,
            max_tasks: None,
            load1: None,
            in_flight: 0,
            holds_input: false,
            run: None,
        }
    }
}

/// The work to place.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Work {
    /// Its workload (label, else stage name): what history is keyed on.
    pub workload: String,
    /// Its queue class: which profile caps apply.
    pub class: QueueClass,
    /// What it needs.
    pub needs: PlaceNeeds,
    /// The size of its input (bytes), for nodes that do not hold it.
    pub input_bytes: u64,
}

/// One node's estimate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Scored {
    /// Its position among the nodes [`choose`] was given.
    #[serde(skip)]
    pub index: usize,
    pub node: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Estimated finish from now (ms).
    pub finish_ms: u64,
    pub start_ms: u64,
    pub transfer_ms: u64,
    /// The run estimate before the stretch (ms).
    pub run_ms: u64,
    /// How much the profile headroom stretches the run.
    pub stretch: f64,
    /// Where the run estimate came from: a history basis, `median of
    /// others`, or `nominal`.
    pub basis: String,
    pub holds_input: bool,
    pub in_flight: u32,
    /// The cores BLUT may still use there under its profile (millicores),
    /// when its CPUs are known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spare_millicores: Option<u64>,
}

/// A node placement did not consider, and why.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct PassedOver {
    pub node: String,
    pub label: String,
    pub why: String,
}

/// What [`choose`] decided.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Choice {
    /// The chosen node, `None` when no node can take the work.
    pub chosen: Option<String>,
    /// Its position among the nodes [`choose`] was given.
    #[serde(skip)]
    pub chosen_index: Option<usize>,
    /// Why it was chosen (or why none was).
    pub why: String,
    /// Every node that could take it, the chosen one first, then by finish.
    pub ranked: Vec<Scored>,
    /// Every node that could not.
    pub passed_over: Vec<PassedOver>,
}

/// Why `node` can never take `work` under the profile in force (P4) or its
/// machine, or `None`.
pub(crate) fn refusal(work: &Work, node: &NodeView) -> Option<String> {
    let needs = &work.needs;
    if node.max_tasks == Some(0) {
        return Some("runs no dispatched work".into());
    }
    let profile = node.profile.as_deref().unwrap_or("in force");
    if let Some(caps) = node.caps.for_class(work.class) {
        if needs.gpus > 0 && caps.gpu == Some(false) {
            return Some(format!(
                "its profile `{profile}` takes the GPU away (gpu = false); the work needs {} GPU(s)",
                needs.gpus
            ));
        }
        if let Some(cap) = caps.cpu_cores
            && needs.cores() > cap + 1e-9
        {
            return Some(format!(
                "its profile `{profile}` caps BLUT at {} cores; the work needs {}",
                fmt_num(cap),
                fmt_num(needs.cores())
            ));
        }
        if let Some(cap) = caps.ram_bytes
            && needs.ram_bytes > cap
        {
            return Some(format!(
                "its profile `{profile}` caps BLUT at {} of RAM; the work needs {}",
                fmt_bytes(cap),
                fmt_bytes(needs.ram_bytes)
            ));
        }
    }
    if needs.gpus > node.gpus {
        return Some(format!(
            "has {} GPU(s); the work needs {}",
            node.gpus, needs.gpus
        ));
    }
    if node.cpus > 0 && needs.cores() > f64::from(node.cpus) + 1e-9 {
        return Some(format!(
            "has {} CPUs; the work needs {}",
            node.cpus,
            fmt_num(needs.cores())
        ));
    }
    if node.ram_bytes > 0 && needs.ram_bytes > node.ram_bytes {
        return Some(format!(
            "has {} of RAM; the work needs {}",
            fmt_bytes(node.ram_bytes),
            fmt_bytes(needs.ram_bytes)
        ));
    }
    None
}

/// A node's own duration estimate of a workload: the run part of a
/// [`NodeView`].
pub(crate) trait RunEstimator: Send + Sync {
    /// The estimate (ms) of `workload` on `node` under `profile`, the
    /// participation profile in force there (`None`: it has none, or it is
    /// not known), and its basis; `None` without enough history.
    fn run_ms(&self, workload: &str, node: &str, profile: Option<&str>) -> Option<(u64, String)>;
}

/// [`RunEstimator`] over the run history on disk (PT-EST): the node's own
/// runs under the profile, else under `unknown`, else under every profile,
/// else every node's scaled by calibrated speed.
pub(crate) struct HistoryEstimator {
    repo: Option<String>,
    ctx: crate::broker::history::NodeContext,
    /// Samples to estimate from instead of the history on disk.
    samples: Option<Vec<blut_types::history::DurationSample>>,
}

impl HistoryEstimator {
    /// Estimates for work of `repo`, with this machine's identity and the
    /// speeds on record.
    pub(crate) fn read(repo: Option<String>) -> Self {
        Self {
            repo,
            ctx: crate::broker::history::NodeContext::read(),
            samples: None,
        }
    }

    /// Estimates for work of no repository from `samples`, with this
    /// machine and the speeds in `ctx`, and no ingest.
    #[cfg(test)]
    pub(crate) fn over(
        samples: Vec<blut_types::history::DurationSample>,
        ctx: crate::broker::history::NodeContext,
    ) -> Self {
        Self {
            repo: None,
            ctx,
            samples: Some(samples),
        }
    }

    /// This machine's node identity, when readable.
    pub(crate) fn local_id(&self) -> Option<&str> {
        self.ctx.local_id.as_deref()
    }

    /// The calibrated speed on record for `node`.
    pub(crate) fn speed(&self, node: &str) -> Option<f64> {
        self.ctx.speeds.get(node).copied()
    }
}

impl RunEstimator for HistoryEstimator {
    fn run_ms(&self, workload: &str, node: &str, profile: Option<&str>) -> Option<(u64, String)> {
        let mut key =
            crate::broker::history::EstimateKey::new(self.repo.clone(), workload).with_node(node);
        if let Some(profile) = profile {
            key = key.with_profile(profile);
        }
        let detail = match &self.samples {
            Some(samples) => crate::broker::history::estimate_detail(samples, &key, &self.ctx),
            None => crate::broker::history::estimate_node_detail_with(&key, &self.ctx),
        };
        match detail.estimate {
            blut_types::queue::Estimate::Known { median_ms, .. } => Some((
                median_ms,
                detail
                    .basis
                    .map_or("history", |basis| basis.as_str())
                    .to_string(),
            )),
            _ => None,
        }
    }
}

/// The cores BLUT may still use on `node` for `work`: the lower of its CPUs
/// and the profile's ceiling, less what its running tasks need, and never
/// more than its load average leaves idle. `None` when its CPUs are unknown.
fn free_cores(work: &Work, node: &NodeView) -> Option<f64> {
    if node.cpus == 0 {
        return None;
    }
    let cpus = f64::from(node.cpus);
    let ceiling = node
        .caps
        .for_class(work.class)
        .and_then(|caps| caps.cpu_cores)
        .map_or(cpus, |cap| cap.min(cpus));
    let occupancy = f64::from(node.running.max(node.in_flight));
    let mut free = ceiling - occupancy * work.needs.cores();
    if let Some(load) = node.load1.filter(|l| l.is_finite() && *l >= 0.0) {
        free = free.min(cpus - load);
    }
    Some(free)
}

/// How much `free` cores stretch a run of `work`.
fn stretch(work: &Work, free: Option<f64>) -> f64 {
    let need = work.needs.cores();
    match free {
        Some(free) if free < need => (need / free.max(need / MAX_STRETCH)).min(MAX_STRETCH),
        _ => 1.0,
    }
}

/// When `node` would start `work`, given a run of `run_ms` there.
fn start_ms(node: &NodeView, run_ms: u64) -> u64 {
    let Some(slots) = node.max_tasks.filter(|m| *m > 0) else {
        return 0;
    };
    let occupancy = node.running.max(node.in_flight);
    if occupancy < slots {
        return 0;
    }
    let behind = u64::from(occupancy - slots) + 1;
    run_ms.saturating_mul(behind) / u64::from(slots)
}

/// Pick the node for `work` among `nodes` (see the module docs). The order
/// of `nodes` is the last tie-break.
pub(crate) fn choose(work: &Work, nodes: &[NodeView], policy: &Policy) -> Choice {
    let mut passed_over = Vec::new();
    let mut able: Vec<(usize, &NodeView)> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        match refusal(work, node) {
            Some(why) => passed_over.push(PassedOver {
                node: node.id.clone(),
                label: node.label.clone(),
                why,
            }),
            None => able.push((i, node)),
        }
    }
    let mut known: Vec<u64> = able
        .iter()
        .filter_map(|(_, n)| n.run.as_ref().map(|(ms, _)| *ms))
        .collect();
    known.sort_unstable();
    let median = known.get(known.len() / 2).copied();
    let mut scored: Vec<(usize, Scored)> = able
        .iter()
        .map(|(i, node)| {
            let (run_ms, basis) = match (&node.run, median) {
                (Some((ms, basis)), _) => (*ms, basis.clone()),
                (None, Some(ms)) => (ms, "median of others".to_string()),
                (None, None) => {
                    let speed = node.speed.filter(|s| s.is_finite() && *s > 0.0);
                    let ms = (policy.nominal_run_ms as f64 / speed.unwrap_or(1.0)).round() as u64;
                    let basis = if speed.is_some() {
                        "nominal, by speed"
                    } else {
                        "nominal"
                    };
                    (ms, basis.to_string())
                }
            };
            let free = free_cores(work, node);
            let stretch = stretch(work, free);
            let holds_input = node.local || node.holds_input;
            let transfer_ms = if holds_input || policy.transfer_bytes_per_sec == 0 {
                0
            } else {
                work.input_bytes.saturating_mul(1000) / policy.transfer_bytes_per_sec
            };
            let start = start_ms(node, run_ms);
            let run_stretched = (run_ms as f64 * stretch).round() as u64;
            let finish_ms = start
                .saturating_add(transfer_ms)
                .saturating_add(run_stretched);
            (
                *i,
                Scored {
                    index: *i,
                    node: node.id.clone(),
                    label: node.label.clone(),
                    profile: node.profile.clone(),
                    finish_ms,
                    start_ms: start,
                    transfer_ms,
                    run_ms,
                    stretch,
                    basis,
                    holds_input,
                    in_flight: node.in_flight,
                    spare_millicores: free.map(|f| (f.max(0.0) * 1000.0).round() as u64),
                },
            )
        })
        .collect();
    scored.sort_by(|a, b| a.1.finish_ms.cmp(&b.1.finish_ms).then(a.0.cmp(&b.0)));
    let Some(earliest) = scored.first().map(|(_, s)| s.finish_ms) else {
        let why = if nodes.is_empty() {
            "no node to place on".to_string()
        } else {
            "no node can take the work under its profile in force".to_string()
        };
        return Choice {
            chosen: None,
            chosen_index: None,
            why,
            ranked: Vec::new(),
            passed_over,
        };
    };
    let bound = earliest as f64 * (1.0 + policy.tie_tolerance.max(0.0));
    // Locality breaks ties only for an input of known size: `launch =
    // "auto"` over SSH hosts sizes none, and there the submitter's holding
    // it must not win every tie (fair share spreads the work).
    let sized = work.input_bytes > 0;
    let winner = scored
        .iter()
        .enumerate()
        .filter(|(_, (_, s))| s.finish_ms as f64 <= bound)
        .min_by_key(|(_, (i, s))| {
            (
                sized && !s.holds_input,
                s.in_flight,
                s.finish_ms,
                std::cmp::Reverse(s.spare_millicores.unwrap_or(0)),
                *i,
            )
        })
        .map(|(pos, _)| pos)
        .unwrap_or(0);
    let (_, best) = scored.remove(winner);
    let why = explain(&best, scored.iter().map(|(_, s)| s), earliest, bound, sized);
    let mut ranked = vec![best];
    ranked.extend(scored.into_iter().map(|(_, s)| s));
    Choice {
        chosen: Some(ranked[0].node.clone()),
        chosen_index: Some(ranked[0].index),
        why,
        ranked,
        passed_over,
    }
}

fn explain<'a>(
    best: &Scored,
    others: impl Iterator<Item = &'a Scored>,
    earliest: u64,
    bound: f64,
    sized: bool,
) -> String {
    let others: Vec<&Scored> = others.collect();
    let Some(next) = others.first() else {
        return format!(
            "the only node that can take it (finish in {})",
            fmt_ms(best.finish_ms)
        );
    };
    let tied: Vec<&&Scored> = others
        .iter()
        .filter(|s| s.finish_ms as f64 <= bound)
        .collect();
    if tied.is_empty() {
        return format!(
            "earliest estimated finish: {} against {} on {}",
            fmt_ms(best.finish_ms),
            fmt_ms(next.finish_ms),
            next.label
        );
    }
    let tie = format!(
        "tied within the tolerance with {} (finish {} here, earliest {})",
        tied.iter()
            .map(|s| s.label.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        fmt_ms(best.finish_ms),
        fmt_ms(earliest)
    );
    if sized && best.holds_input && tied.iter().any(|s| !s.holds_input) {
        format!("{tie}; it already holds the input (locality)")
    } else if tied.iter().any(|s| s.in_flight > best.in_flight) {
        format!("{tie}; fewer of this submitter's tasks in flight there (fair share)")
    } else if tied
        .iter()
        .any(|s| s.finish_ms == best.finish_ms && s.spare_millicores < best.spare_millicores)
    {
        format!("{tie}; more headroom under its profile in force")
    } else {
        tie
    }
}

/// The placement table: one row per node, the chosen one marked.
pub(crate) fn choice_text(work: &Work, choice: &Choice) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "place {} ({} class, {} cores, {} RAM, {} GPU)",
        work.workload,
        work.class.as_str(),
        fmt_num(work.needs.cores()),
        fmt_bytes(work.needs.ram_bytes),
        work.needs.gpus
    );
    let _ = writeln!(
        out,
        "  {:<28} {:<10} {:>9} {:>9} {:>8} {:>8}  basis",
        "NODE", "PROFILE", "FINISH", "RUN", "STRETCH", "MOVE"
    );
    for (i, s) in choice.ranked.iter().enumerate() {
        let mark = if i == 0 && choice.chosen.is_some() {
            "*"
        } else {
            " "
        };
        let _ = writeln!(
            out,
            "{mark} {:<28} {:<10} {:>9} {:>9} {:>8} {:>8}  {}",
            s.label,
            s.profile.as_deref().unwrap_or("-"),
            fmt_ms(s.finish_ms),
            fmt_ms(s.run_ms),
            format!("x{:.2}", s.stretch),
            if s.holds_input {
                "-".to_string()
            } else {
                fmt_ms(s.transfer_ms)
            },
            s.basis
        );
    }
    for p in &choice.passed_over {
        let _ = writeln!(out, "  {:<28} passed over: {}", p.label, p.why);
    }
    match &choice.chosen {
        Some(_) => {
            let _ = writeln!(out, "chosen: {} ({})", choice.ranked[0].label, choice.why);
        }
        None => {
            let _ = writeln!(out, "no node: {}", choice.why);
        }
    }
    out
}

fn fmt_num(x: f64) -> String {
    if (x - x.round()).abs() < 1e-9 {
        format!("{}", x.round() as i64)
    } else {
        format!("{x:.1}")
    }
}

fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    format!("{}G", fmt_num(b as f64 / GIB))
}

fn fmt_ms(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms < 120_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        crate::queue::render::elapsed(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn work(cores: f64) -> Work {
        Work {
            workload: "compile".into(),
            class: QueueClass::Ci,
            needs: PlaceNeeds {
                cpu_cores: cores,
                ram_bytes: 2 * GIB,
                gpus: 0,
            },
            input_bytes: 0,
        }
    }

    fn node(id: &str, cpus: u32, speed: Option<f64>) -> NodeView {
        let mut n = NodeView::new(id);
        n.cpus = cpus;
        n.ram_bytes = 64 * GIB;
        n.speed = speed;
        n.max_tasks = Some(4);
        n
    }

    fn present(cpu_cores: Option<f64>, ram: Option<u64>, gpu: Option<bool>) -> ProfileCaps {
        ProfileCaps {
            classes: vec![QueueClass::Ci, QueueClass::Batch],
            cpu_cores,
            ram_bytes: ram,
            gpu,
        }
    }

    #[test]
    fn the_fast_node_is_chosen() {
        let nodes = vec![node("slow", 16, Some(1.0)), node("fast", 16, Some(2.0))];
        let choice = choose(&work(2.0), &nodes, &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("fast"));
        assert_eq!(choice.ranked[0].finish_ms, 30_000);
        assert_eq!(choice.ranked[1].finish_ms, 60_000);
        assert!(
            choice.why.starts_with("earliest estimated finish"),
            "{}",
            choice.why
        );
    }

    #[test]
    fn per_node_history_beats_the_nominal_speed() {
        // The calibrated speed says `b` is faster, but this workload's own
        // history on each node says otherwise.
        let mut a = node("a", 16, Some(1.0));
        a.run = Some((20_000, "node".into()));
        let mut b = node("b", 16, Some(2.0));
        b.run = Some((40_000, "node".into()));
        let choice = choose(&work(1.0), &[a, b], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("a"));
        assert_eq!(choice.ranked[0].basis, "node");
    }

    #[test]
    fn a_node_without_history_borrows_the_median() {
        let mut a = node("a", 16, None);
        a.run = Some((10_000, "node".into()));
        let b = node("b", 16, None);
        let choice = choose(&work(1.0), &[a, b], &Policy::default());
        let b_row = choice.ranked.iter().find(|s| s.node == "b").unwrap();
        assert_eq!(b_row.basis, "median of others");
        assert_eq!(b_row.run_ms, 10_000);
    }

    #[test]
    fn a_capped_node_is_avoided() {
        // Same speed and size; `desk` is under `present` with 10 % of its
        // 16 CPUs (1.6 cores), so 2-core work stretches there.
        let mut desk = node("desk", 16, Some(1.0));
        desk.profile = Some("present".into());
        desk.caps = present(Some(1.6), None, None);
        let free = node("free", 16, Some(1.0));
        let w = work(1.5);
        // It fits under the cap, so the finish is the same: the headroom
        // decides.
        let choice = choose(&w, &[desk.clone(), free.clone()], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("free"));
        assert!(choice.why.contains("more headroom"), "{}", choice.why);
        // With 1.6 cores and a task already running there, 1.5-core work gets
        // 0.1 core: fifteen times as long.
        desk.running = 1;
        let choice = choose(&w, &[desk.clone(), free.clone()], &Policy::default());
        let desk_row = choice.ranked.iter().find(|s| s.node == "desk").unwrap();
        assert!(
            (desk_row.stretch - 15.0).abs() < 1e-9,
            "{}",
            desk_row.stretch
        );
        assert_eq!(choice.chosen.as_deref(), Some("free"));
        // Two running: nothing left, so the stretch is at its bound.
        desk.running = 2;
        let choice = choose(&w, &[desk, free], &Policy::default());
        let desk_row = choice.ranked.iter().find(|s| s.node == "desk").unwrap();
        assert_eq!(desk_row.stretch, MAX_STRETCH);
    }

    #[test]
    fn a_profile_below_the_needs_is_never_used() {
        // P4: even the faster node is passed over when its profile in force
        // caps BLUT below what the work needs.
        let mut desk = node("desk", 32, Some(4.0));
        desk.profile = Some("present".into());
        desk.caps = present(Some(3.2), Some(6 * GIB), Some(false));
        let other = node("other", 8, Some(1.0));
        let choice = choose(
            &work(4.0),
            &[desk.clone(), other.clone()],
            &Policy::default(),
        );
        assert_eq!(choice.chosen.as_deref(), Some("other"));
        assert!(
            choice.passed_over[0].why.contains("caps BLUT at 3.2 cores"),
            "{:?}",
            choice.passed_over
        );
        let mut big = work(1.0);
        big.needs.ram_bytes = 8 * GIB;
        let choice = choose(&big, &[desk.clone(), other.clone()], &Policy::default());
        assert!(choice.passed_over[0].why.contains("of RAM"));
        let mut gpu = work(1.0);
        gpu.needs.gpus = 1;
        desk.gpus = 1;
        let choice = choose(&gpu, &[desk.clone(), other], &Policy::default());
        assert_eq!(choice.chosen, None);
        assert!(choice.passed_over[0].why.contains("gpu = false"));
        // The caps are the profile's for its classes: interactive work is
        // never capped.
        let mut interactive = work(4.0);
        interactive.class = QueueClass::Interactive;
        let choice = choose(&interactive, &[desk], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("desk"));
    }

    #[test]
    fn locality_wins_ties() {
        let mut w = work(1.0);
        w.input_bytes = 10 * 1024 * 1024;
        // Equal speeds; transfer of 10 MiB at 100 MiB/s is 100 ms on a 60 s
        // run: inside the tie tolerance, so the holder wins by locality.
        let a = node("a", 16, Some(1.0));
        let mut b = node("b", 16, Some(1.0));
        b.holds_input = true;
        let choice = choose(&w, &[a.clone(), b.clone()], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("b"));
        assert!(choice.why.contains("locality"), "{}", choice.why);
        // Without the input on either, the caller's order decides.
        b.holds_input = false;
        let choice = choose(&w, &[a, b], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("a"));
    }

    #[test]
    fn locality_is_a_weight_not_an_override() {
        // A much faster node wins even when another holds the input.
        let mut w = work(1.0);
        w.input_bytes = 100 * 1024 * 1024;
        let mut holder = node("holder", 16, Some(1.0));
        holder.holds_input = true;
        let fast = node("fast", 16, Some(3.0));
        let choice = choose(&w, &[holder, fast], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("fast"));
        assert_eq!(choice.ranked[0].transfer_ms, 1000);
    }

    #[test]
    fn ties_spread_by_this_submitters_tasks_in_flight() {
        let mut a = node("a", 16, Some(1.0));
        a.in_flight = 1;
        let b = node("b", 16, Some(1.0));
        let choice = choose(&work(1.0), &[a, b], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("b"));
        assert!(choice.why.contains("fair share"), "{}", choice.why);
    }

    #[test]
    fn a_full_node_waits_and_other_submitters_count() {
        // `busy` is fast but every slot is held by other submitters' work.
        let mut busy = node("busy", 16, Some(2.0));
        busy.max_tasks = Some(2);
        busy.running = 4;
        let idle = node("idle", 16, Some(1.0));
        let choice = choose(&work(1.0), &[busy, idle], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("idle"));
        let busy_row = choice.ranked.iter().find(|s| s.node == "busy").unwrap();
        // Three behind on two slots: 1.5 runs of 30 s.
        assert_eq!(busy_row.start_ms, 45_000);
    }

    #[test]
    fn load_average_limits_the_headroom() {
        // A desktop busy with its own work (load 15 of 16) stretches the run.
        let mut gaming = node("gaming", 16, Some(1.5));
        gaming.load1 = Some(15.5);
        let other = node("other", 16, Some(1.0));
        let choice = choose(&work(2.0), &[gaming, other], &Policy::default());
        assert_eq!(choice.chosen.as_deref(), Some("other"));
    }

    #[test]
    fn no_nodes_and_no_able_nodes_say_so() {
        let choice = choose(&work(1.0), &[], &Policy::default());
        assert_eq!(choice.chosen, None);
        assert_eq!(choice.why, "no node to place on");
        let mut none = node("none", 16, None);
        none.max_tasks = Some(0);
        let choice = choose(&work(1.0), &[none], &Policy::default());
        assert_eq!(choice.chosen, None);
        assert_eq!(choice.passed_over[0].why, "runs no dispatched work");
    }

    #[test]
    fn the_text_marks_the_chosen_node() {
        let nodes = vec![node("slow", 16, Some(1.0)), node("fast", 16, Some(2.0))];
        let w = work(2.0);
        let text = choice_text(&w, &choose(&w, &nodes, &Policy::default()));
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[2].starts_with("* fast"), "{text}");
        assert!(lines[3].starts_with("  slow"), "{text}");
        assert!(
            lines.last().unwrap().starts_with("chosen: fast (earliest"),
            "{text}"
        );
    }

    #[test]
    fn local_caps_follow_the_profile_in_force() {
        let dir = tempfile::tempdir().unwrap();
        let cfg: BrokerConfig = toml::from_str(
            "[presence]\nno_session = \"unknown\"\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\n\
             cpu = \"25%\"\nram = \"6G\"\ngpu = false\n",
        )
        .unwrap();
        // No presence.json: unknown, which runs the `present` profile.
        let (name, caps) = local_profile_caps(&cfg, dir.path(), 16);
        assert_eq!(name.as_deref(), Some("present"));
        assert_eq!(caps.cpu_cores, Some(4.0));
        assert_eq!(caps.ram_bytes, Some(6 * GIB));
        assert_eq!(caps.gpu, Some(false));
        let none: BrokerConfig = toml::from_str("").unwrap();
        assert_eq!(
            local_profile_caps(&none, dir.path(), 16),
            (None, ProfileCaps::default())
        );
    }
}
