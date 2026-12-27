// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Node placement across hosts (#144, P144-route): which host a node with
//! `launch = "auto"` or an SSH host list runs on.
//!
//! A plan node's `launch` (PlanSpec, command DAG TOML) says where it may run:
//!
//! - none, or `local`: on this host, as always;
//! - `ssh:h1,h2`: on the first of these `[hosts.<name>]` whose own admission
//!   (`node-exec --probe` there) admits it now. While none does, the node is
//!   held here with one [`HoldKind::Host`] reason per held host, re-asking
//!   every [`HOLD_POLL`]; that wait counts against `--wait`
//!   (`admission_wait`), whose clock starts at the first probe. A name that
//!   `broker.toml` does not configure, a host that refuses the node and a host
//!   running other code fail the node; an unreachable host holds it;
//! - `auto`: on this host when its own admission (the in-process envelope and
//!   the host layer) would start the node now; else on the first configured
//!   host that admits it now; else on this host, where it waits in the local
//!   queue. Auto never holds a node for a remote host. With run history of
//!   the node's workload (PARTICIPATION.md P8, PT-PLACE), auto instead asks
//!   every host that could win over this host: an earlier estimated finish,
//!   or a tie while this host already runs work (every host, when this host
//!   would not start it now). Among this host and the hosts that admit the
//!   node now it picks the earliest estimated finish
//!   ([`cluster_place::choose`]); on a tie, the one whose admission runs the
//!   fewest nodes now (this host's ledger, an SSH host's probe answer), then
//!   this host. Concurrent work therefore spreads over equal hosts. Each
//!   host is still admitted by its own `broker.toml` (P4);
//! - `p2p`: through the p2p execution adapter (`--features p2p`), as nodes
//!   without `launch` already may be; a node that no peer can take fails.
//!
//! A node runs on another host only when its data may leave this one: a stage
//! that declares restricted data, a restricted tenant, a training-I/O node, or
//! a node in a fused chain or with a pre-admitted lease stays here (`auto`) or
//! fails (`ssh:`). The remote host checks restricted data again on its own.
//!
//! An SSH-placed node is admitted by the remote host's `broker.toml`, not this
//! host's, so it takes no local lease, and its events stream back under its
//! own node index (see [`crate::framework::remote_exec`]); the executor
//! reports `stage_placed` with `target: "ssh"` and the host's name. Its output
//! artifact comes back byte for byte and is promoted and cached here like a
//! local one. Everything else it does stays on the remote host: its logs,
//! its job directory `<job_id>.n<node_idx>` there, and the files a command
//! writes into its working directory, unless a later cache hit restores them.
//!
//! This module is crate-internal: the executor calls [`place_node`] and
//! [`run_on_host`] from `run_node_with_admission`.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut_types::admission::{
    HoldKind, HoldNumbers, HoldReason, NodeLaunch, NodeResources, QueueClass, ResourceNeeds,
};
use tokio_util::sync::CancellationToken;

use crate::broker::cluster_place::{self, NodeView, PlaceNeeds, RunEstimator, Work};
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostVerdict};
use crate::framework::artifact::{Artifact, ArtifactContentId};
use crate::framework::artifact_store::ArtifactRole;
use crate::framework::error::StageError;
use crate::framework::execution::{DataClassification, ExecutionFailure, ExecutionFailureKind};
use crate::framework::remote_exec::{RemoteExecError, RemoteExecutor};
use crate::framework::resource::Resource;
use crate::framework::retry::StageTimeout;
use crate::framework::stage::{ErasedArtifact, StageDyn, StagePlacement};
use crate::framework::status::{StageEvent, StatusHub};
use crate::framework::upstream::{ANY_UPSTREAM_KIND, Upstream};
use crate::ssh::protocol::{NodeExecRequest, ProbeRequest, ProbeVerdict};
use crate::ssh::transport::SshTarget;

/// How long a node held by its SSH hosts waits before asking them again.
pub(crate) const HOLD_POLL: Duration = Duration::from_secs(5);

/// How long past a remote node's own hard timeout the submitter waits for the
/// remote to report it, before it stops the node itself.
const REMOTE_TIMEOUT_GRACE: Duration = Duration::from_secs(60);

/// Where a node runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Placement {
    /// On this host.
    Local,
    /// On this SSH host.
    Ssh(SshTarget),
}

/// What one placement round decided.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Decision {
    /// Run the node there; the grant is what the host said it would give.
    Placed(Placement, Option<NodeResources>),
    /// Every host the node may run on holds it, for these reasons.
    Held(Vec<HoldReason>),
    /// The node can never run where it asks to.
    Refused(String),
}

/// Asks a host's admission about some needs without taking a lease
/// (`node-exec --probe`).
#[async_trait]
pub(crate) trait HostProbe: Send + Sync {
    /// What `target`'s host admission says now.
    async fn probe(
        &self,
        target: &SshTarget,
        request: &ProbeRequest,
    ) -> Result<ProbeVerdict, RemoteExecError>;
}

#[async_trait]
impl HostProbe for RemoteExecutor {
    async fn probe(
        &self,
        target: &SshTarget,
        request: &ProbeRequest,
    ) -> Result<ProbeVerdict, RemoteExecError> {
        RemoteExecutor::probe(self, target, request).await
    }
}

/// Whether this host would start a node now (`launch = "auto"`).
#[async_trait]
pub(crate) trait LocalProbe: Send + Sync {
    /// True when the node would be admitted here at once.
    async fn admits_now(&self) -> bool;

    /// How many nodes this host's admission runs now (its live leases),
    /// when it keeps a ledger: auto's ranking counts them so concurrent work
    /// spreads over tied hosts.
    async fn running(&self) -> Option<u32> {
        None
    }
}

/// The live top-level leases of this host's ledger: the nodes its admission
/// runs now, from every process. `None` when the ledger cannot be read.
/// `node-exec --probe` reports the same count for its host
/// ([`ProbeVerdict::Admit`]), so auto ranks this host and the SSH hosts by
/// one measure.
pub(crate) fn leases_here() -> Option<u32> {
    let entries = crate::broker::ledger::queue_entries().ok()?;
    let host = crate::host_identity::hostname();
    let n = entries
        .iter()
        .filter(|e| {
            e.state == blut_types::queue::QueueEntryState::Leased
                && e.parent.is_none()
                && e.host.as_deref().is_none_or(|h| h == host)
        })
        .count();
    Some(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The check that decides whether a node's whole local admission is free.
type InProcessCheck = Box<dyn Fn() -> bool + Send + Sync>;

/// [`LocalProbe`] over the executor's in-process envelope and this host's
/// admission layer, which is asked once and withdrawn from, as
/// `node-exec --probe` does on a remote host.
pub(crate) struct LocalAdmission {
    in_process: InProcessCheck,
    host: Option<(Arc<dyn HostAdmission>, AdmissionQuery)>,
}

impl LocalAdmission {
    /// `in_process` tries the node's in-process envelope without keeping it;
    /// `host` is this host's admission layer and the node's query, if any.
    pub(crate) fn new(
        in_process: InProcessCheck,
        host: Option<(Arc<dyn HostAdmission>, AdmissionQuery)>,
    ) -> Self {
        Self { in_process, host }
    }
}

#[async_trait]
impl LocalProbe for LocalAdmission {
    async fn admits_now(&self) -> bool {
        if !(self.in_process)() {
            return false;
        }
        let Some((layer, query)) = self.host.clone() else {
            return true;
        };
        tokio::task::spawn_blocking(move || {
            // The lease of an admit drops at the end of this statement.
            let admitted = matches!(layer.try_admit(&query, &[]), HostVerdict::Admit(_));
            layer.withdraw(&query);
            admitted
        })
        .await
        .unwrap_or(false)
    }

    async fn running(&self) -> Option<u32> {
        self.host.as_ref()?;
        tokio::task::spawn_blocking(leases_here)
            .await
            .ok()
            .flatten()
    }
}

/// What `launch = "auto"` ranks this host and the configured hosts by
/// (PT-PLACE): the work, and each one's view with its run estimate.
#[derive(Debug, Clone)]
pub(crate) struct AutoRanking {
    /// The node to place.
    pub work: Work,
    /// This host.
    pub local: NodeView,
    /// The configured hosts, by name.
    pub hosts: Vec<(String, NodeView)>,
}

impl AutoRanking {
    /// The ranking of `work` from `estimator`: this host is `local_id`,
    /// under `local_profile` (its participation profile in force, PT-EST),
    /// and a host is keyed by its configured name (the run history keys a
    /// node placed over SSH by its host name), under any profile.
    pub(crate) fn estimate(
        work: Work,
        local_id: &str,
        local_profile: Option<&str>,
        hosts: &[(String, SshTarget)],
        estimator: &dyn RunEstimator,
        speed: &dyn Fn(&str) -> Option<f64>,
    ) -> Self {
        let view = |id: &str, profile: Option<&str>| {
            let mut view = NodeView::new(id);
            view.speed = speed(id);
            view.profile = profile.map(str::to_string);
            view.run = estimator.run_ms(&work.workload, id, profile);
            view
        };
        let mut local = view(local_id, local_profile);
        local.local = true;
        local.label = format!("{local_id} (this host)");
        let hosts = hosts
            .iter()
            .map(|(name, _)| (name.clone(), view(name, None)))
            .collect();
        Self { work, local, hosts }
    }

    /// Whether any run estimate is known: without one auto keeps its order.
    fn has_estimates(&self) -> bool {
        self.local.run.is_some() || self.hosts.iter().any(|(_, view)| view.run.is_some())
    }

    fn host(&self, name: &str) -> NodeView {
        self.hosts
            .iter()
            .find(|(configured, _)| configured == name)
            .map_or_else(|| NodeView::new(name), |(_, view)| view.clone())
    }

    /// Whether `host` (counted as running nothing, as before it is asked)
    /// would be chosen over `local`.
    fn could_win(&self, local: &NodeView, host: &NodeView) -> bool {
        let pair = [local.clone(), host.clone()];
        cluster_place::choose(&self.work, &pair, &Default::default()).chosen_index == Some(1)
    }
}

/// Count `running` nodes on `view`: they occupy its slots and stand as the
/// tasks in flight there, which break ties ([`place_auto_ranked`]).
fn occupied(view: &mut NodeView, running: Option<u32>) {
    if let Some(n) = running {
        view.running = view.running.max(n);
        view.in_flight = view.in_flight.max(n);
    }
}

/// One placement round for a node with `launch`, asking for `needs` in
/// `class`: see the module docs. `hosts` are the configured hosts by name;
/// `local` answers for this host under `auto`.
pub(crate) async fn place(
    launch: &NodeLaunch,
    needs: &ResourceNeeds,
    class: QueueClass,
    hosts: &[(String, SshTarget)],
    probe: &dyn HostProbe,
    local: Option<&dyn LocalProbe>,
) -> Decision {
    place_ranked(launch, needs, class, hosts, probe, local, None).await
}

/// `auto` by estimated finish (PT-PLACE): among this host (when it would
/// start the node now) and the hosts that admit it now, the earliest
/// estimated finish. A host is asked only when it could win over this host:
/// it finishes earlier, or it ties and this host already runs work. Nothing
/// admits: this host, where the node waits.
///
/// Headroom: each candidate counts the nodes its own admission runs now,
/// this host from its ledger (`local_running`) and an SSH host from its
/// probe's answer (`ProbeVerdict::Admit::running`, the same count of its
/// ledger). The count stands as the tasks in flight there, so among tied
/// hosts the one running fewer wins and concurrent work spreads
/// (PARTICIPATION.md P8, `cluster_place` "Ties"). A host that does not say
/// counts as running nothing.
async fn place_auto_ranked(
    ranking: &AutoRanking,
    hosts: &[(String, SshTarget)],
    probe: &dyn HostProbe,
    local_admits: bool,
    local_running: Option<u32>,
    request: &ProbeRequest,
) -> Decision {
    let mut local = ranking.local.clone();
    occupied(&mut local, local_running);
    let mut views = Vec::new();
    let mut targets: Vec<Option<(SshTarget, Option<NodeResources>)>> = Vec::new();
    if local_admits {
        views.push(local.clone());
        targets.push(None);
    }
    for (name, target) in hosts {
        let mut view = ranking.host(name);
        if local_admits && !ranking.could_win(&local, &view) {
            tracing::debug!(host = %name, "auto placement: not asked, it would not win over this host");
            continue;
        }
        match ask(probe, name, target, request).await {
            Answer::Admit(grant, running) => {
                occupied(&mut view, running);
                views.push(view);
                targets.push(Some((target.clone(), grant)));
            }
            Answer::Hold(_) | Answer::Refuse(_) => {
                tracing::debug!(host = %name, "auto placement: the host does not take the node now");
            }
        }
    }
    let choice = cluster_place::choose(&ranking.work, &views, &Default::default());
    let Some(index) = choice.chosen_index else {
        return Decision::Placed(Placement::Local, None);
    };
    tracing::info!(
        "auto placement of {}: {} ({})",
        ranking.work.workload,
        choice.ranked[0].label,
        choice.why
    );
    match targets.swap_remove(index) {
        None => Decision::Placed(Placement::Local, None),
        Some((target, grant)) => Decision::Placed(Placement::Ssh(target), grant),
    }
}

/// [`place`], with `auto` ranked by `ranking` when it has estimates.
pub(crate) async fn place_ranked(
    launch: &NodeLaunch,
    needs: &ResourceNeeds,
    class: QueueClass,
    hosts: &[(String, SshTarget)],
    probe: &dyn HostProbe,
    local: Option<&dyn LocalProbe>,
    ranking: Option<&AutoRanking>,
) -> Decision {
    let request = ProbeRequest {
        needs: needs.clone(),
        class,
    };
    match launch {
        NodeLaunch::Ssh { hosts: wanted } => {
            let mut candidates = Vec::with_capacity(wanted.len());
            for name in wanted {
                match hosts.iter().find(|(configured, _)| configured == name) {
                    Some((name, target)) => candidates.push((name.as_str(), target)),
                    None => return Decision::Refused(unknown_host(name, hosts)),
                }
            }
            let mut holds = Vec::new();
            let mut refusals = Vec::new();
            for (name, target) in candidates {
                match ask(probe, name, target, &request).await {
                    Answer::Admit(grant, _) => {
                        return Decision::Placed(Placement::Ssh(target.clone()), grant);
                    }
                    Answer::Hold(reasons) => holds.extend(reasons),
                    Answer::Refuse(message) => refusals.push(message),
                }
            }
            if holds.is_empty() {
                Decision::Refused(refusals.join("; "))
            } else {
                Decision::Held(holds)
            }
        }
        NodeLaunch::Auto => {
            if let Some(ranking) = ranking.filter(|r| r.has_estimates()) {
                let (local_admits, local_running) = match local {
                    Some(local) => (local.admits_now().await, local.running().await),
                    None => (false, None),
                };
                return place_auto_ranked(
                    ranking,
                    hosts,
                    probe,
                    local_admits,
                    local_running,
                    &request,
                )
                .await;
            }
            if let Some(local) = local
                && local.admits_now().await
            {
                return Decision::Placed(Placement::Local, None);
            }
            for (name, target) in hosts {
                match ask(probe, name, target, &request).await {
                    Answer::Admit(grant, _) => {
                        return Decision::Placed(Placement::Ssh(target.clone()), grant);
                    }
                    Answer::Hold(_) | Answer::Refuse(_) => {
                        tracing::debug!(host = %name, "auto placement: the host does not take the node now");
                    }
                }
            }
            Decision::Placed(Placement::Local, None)
        }
        // `local`, and `p2p`, which the p2p execution adapter places.
        _ => Decision::Placed(Placement::Local, None),
    }
}

fn unknown_host(name: &str, hosts: &[(String, SshTarget)]) -> String {
    if hosts.is_empty() {
        format!("ssh host '{name}' is not configured: broker.toml has no [hosts]")
    } else {
        let known: Vec<&str> = hosts.iter().map(|(name, _)| name.as_str()).collect();
        format!(
            "ssh host '{name}' is not configured: broker.toml has no [hosts.{name}] \
             (configured: {})",
            known.join(", ")
        )
    }
}

/// One host's answer, as placement reads it.
enum Answer {
    /// The grant, and how many nodes the host runs now when it says.
    Admit(Option<NodeResources>, Option<u32>),
    Hold(Vec<HoldReason>),
    Refuse(String),
}

/// Probe host `name`. Its holds become [`HoldKind::Host`] reasons naming it;
/// a host that cannot be reached holds the node too (it may come back), while
/// one that refuses the node or runs other code refuses it.
async fn ask(
    probe: &dyn HostProbe,
    name: &str,
    target: &SshTarget,
    request: &ProbeRequest,
) -> Answer {
    match probe.probe(target, request).await {
        Ok(ProbeVerdict::Admit { grant, running }) => Answer::Admit(grant, running),
        Ok(ProbeVerdict::Hold { hold }) if hold.is_empty() => Answer::Hold(vec![
            HoldReason::new("host", HoldKind::Host)
                .with_resource("host")
                .with_host(name),
        ]),
        Ok(ProbeVerdict::Hold { hold }) => Answer::Hold(
            hold.into_iter()
                .map(|reason| as_host_hold(reason, name))
                .collect(),
        ),
        Ok(ProbeVerdict::Refuse { message }) => {
            Answer::Refuse(format!("ssh host {name} refuses the node: {message}"))
        }
        Err(RemoteExecError::Transport { message, .. }) => Answer::Hold(vec![
            HoldReason::new("ssh", HoldKind::Host)
                .with_resource("host")
                .with_reason(format!("unreachable: {message}"))
                .with_host(name),
        ]),
        Err(other) => Answer::Refuse(other.to_string()),
    }
}

/// A remote host's hold as this host reports it: the remote rule, reading and
/// limit, as a [`HoldKind::Host`] hold on `name`. Its numbers are the remote
/// host's, never this one's, whatever it states (AL-W2).
fn as_host_hold(mut reason: HoldReason, name: &str) -> HoldReason {
    reason.kind = HoldKind::Host;
    reason.host = Some(name.to_string());
    reason.numbers = HoldNumbers::Unstated;
    reason
}

/// What a node held by its hosts waits under.
pub(crate) struct HoldWait<'a> {
    /// The node's index, for events.
    pub node_idx: u32,
    /// The node's stage, for events.
    pub stage_name: &'a str,
    /// Where `stage_held` and `stage_admitted` go.
    pub status: &'a StatusHub,
    /// Stops the wait.
    pub cancel: &'a CancellationToken,
    /// The plan deadline.
    pub deadline: Option<Instant>,
    /// The longest wait from the first probe; `None` waits until cancelled,
    /// zero tries once.
    pub admission_wait: Option<Duration>,
    /// How long to wait between rounds.
    pub poll: Duration,
}

/// Why placement stopped without placing the node.
#[derive(Debug)]
pub(crate) enum PlacementStop {
    /// The node was held for `admission_wait`.
    NotAdmitted {
        /// How long it waited.
        waited: Duration,
        /// The last reasons.
        holds: Vec<HoldReason>,
    },
    /// The node can never run where it asks to.
    Refused(String),
    /// The wait was cancelled.
    Cancelled,
    /// The plan deadline passed.
    Deadline,
}

/// Run placement rounds until the node is placed: a held node reports
/// `stage_held` when its reasons change and `stage_admitted` once placed,
/// and waits [`HoldWait::poll`] between rounds within
/// [`HoldWait::admission_wait`] of the first round.
pub(crate) async fn place_until_admitted(
    launch: &NodeLaunch,
    needs: &ResourceNeeds,
    class: QueueClass,
    hosts: &[(String, SshTarget)],
    probe: &dyn HostProbe,
    local: Option<&dyn LocalProbe>,
    wait: &HoldWait<'_>,
) -> Result<Placement, PlacementStop> {
    let first_ask = Instant::now();
    let mut emitted: Option<Vec<HoldIdentity>> = None;
    loop {
        let decision = tokio::select! {
            biased;
            _ = wait.cancel.cancelled() => return Err(PlacementStop::Cancelled),
            _ = sleep_until_opt(wait.deadline) => return Err(PlacementStop::Deadline),
            decision = place(launch, needs, class, hosts, probe, local) => decision,
        };
        match decision {
            Decision::Placed(placement, grant) => {
                if emitted.is_some() {
                    wait.status.emit(StageEvent::StageAdmitted {
                        node_idx: wait.node_idx,
                        stage_name: wait.stage_name.to_string(),
                        waited_ms: u64::try_from(first_ask.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        grant,
                        profile: None,
                    });
                }
                return Ok(placement);
            }
            Decision::Refused(message) => return Err(PlacementStop::Refused(message)),
            Decision::Held(holds) => {
                let identity = hold_identity(&holds);
                if emitted.as_ref() != Some(&identity) {
                    wait.status.emit(StageEvent::StageHeld {
                        node_idx: wait.node_idx,
                        stage_name: wait.stage_name.to_string(),
                        hold: holds.clone(),
                    });
                    emitted = Some(identity);
                }
                let waited = first_ask.elapsed();
                let mut pause = wait.poll;
                if let Some(limit) = wait.admission_wait {
                    let remaining = limit.saturating_sub(waited);
                    if remaining.is_zero() {
                        return Err(PlacementStop::NotAdmitted { waited, holds });
                    }
                    pause = pause.min(remaining);
                }
                tokio::select! {
                    _ = wait.cancel.cancelled() => return Err(PlacementStop::Cancelled),
                    _ = sleep_until_opt(wait.deadline) => return Err(PlacementStop::Deadline),
                    _ = tokio::time::sleep(pause) => {}
                }
            }
        }
    }
}

/// What identifies a hold for change detection: not the reading, which moves.
type HoldIdentity = (String, HoldKind, String, Option<String>);

fn hold_identity(holds: &[HoldReason]) -> Vec<HoldIdentity> {
    holds
        .iter()
        .map(|hold| {
            (
                hold.rule.clone(),
                hold.kind,
                hold.resource.clone(),
                hold.host.clone(),
            )
        })
        .collect()
}

async fn sleep_until_opt(at: Option<Instant>) {
    match at {
        Some(at) => tokio::time::sleep_until(at.into()).await,
        None => std::future::pending().await,
    }
}

/// The node placement reads.
pub(crate) struct NodeSite<'a> {
    /// The node's `launch`.
    pub launch: &'a NodeLaunch,
    /// The job id, which names the node's job directory on the remote host.
    pub job_id: &'a str,
    /// The job directory here, which the node's input files live under.
    pub job_dir: &'a Path,
    /// The node's index.
    pub node_idx: u32,
    /// The node's stage.
    pub stage: &'a Arc<dyn StageDyn>,
    /// The stage's arguments.
    pub args: &'a serde_json::Value,
    /// The node's input.
    pub input: &'a ErasedArtifact,
    /// The node's declared needs.
    pub needs: Option<&'a ResourceNeeds>,
    /// The job's queue class.
    pub class: QueueClass,
    /// The node's timeout.
    pub timeout: StageTimeout,
    /// Why the node must stay on this host whatever its stage says, if it
    /// must (a restricted tenant, a fused chain, ...).
    pub pinned: Option<&'static str>,
    /// The job's tenant, which the host runs the node in.
    pub tenant: &'a crate::tenant::Tenant,
    /// The job's launch custody, which the host records with the tenant.
    pub custody: blut_types::trust::DataClass,
}

/// An SSH placement: where the node runs and the request that runs it.
#[derive(Debug)]
pub(crate) struct SshRun {
    /// The host.
    pub target: SshTarget,
    /// The host's configured name.
    pub name: String,
    /// The node, as the host runs it.
    pub request: NodeExecRequest,
    /// The checkout sent to the host before the node (`sync = "git"`).
    pub tree: Option<crate::ssh::tree::TreeShip>,
}

/// Place a node whose `launch` is `ssh:` or `auto` (any other launch is
/// local): `Some` when it runs on an SSH host. An `ssh:` node waits here,
/// held, until a host admits it (see [`place_until_admitted`]); an `auto`
/// node takes one round. Emits `stage_placed` for every SSH placement and
/// for `auto`'s choice.
pub(crate) async fn place_node(
    site: NodeSite<'_>,
    remote: Option<&RemoteExecutor>,
    local: Option<&dyn LocalProbe>,
    wait: &HoldWait<'_>,
) -> Result<Option<SshRun>, PlacementStop> {
    let explicit = match site.launch {
        NodeLaunch::Ssh { .. } => true,
        NodeLaunch::Auto => false,
        _ => return Ok(None),
    };
    let here = |why: String| -> Result<Option<SshRun>, PlacementStop> {
        if explicit {
            Err(PlacementStop::Refused(format!(
                "node {} ({}) has launch {}, but {why}",
                site.node_idx,
                site.stage.name(),
                site.launch
            )))
        } else {
            tracing::info!(
                "node {} ({}) runs on this machine: {why}",
                site.node_idx,
                site.stage.name()
            );
            emit_placed(wait, None);
            Ok(None)
        }
    };
    if let Some(why) = stays_here(site.stage.as_ref(), site.args).or(site.pinned) {
        return here(why.to_string());
    }
    let Some(remote) = remote else {
        return here("broker.toml configures no [hosts]".to_string());
    };
    let request = match exec_request(&site) {
        Ok(request) => request,
        Err(why) => return here(why),
    };
    let needs = host_needs(site.stage.as_ref(), site.args, site.needs);
    let hosts = remote.named_targets();
    let placement = if explicit {
        place_until_admitted(site.launch, &needs, site.class, &hosts, remote, local, wait).await?
    } else {
        let ranking = auto_ranking(&site, &needs, &hosts).await;
        match place_ranked(
            site.launch,
            &needs,
            site.class,
            &hosts,
            remote,
            local,
            ranking.as_ref(),
        )
        .await
        {
            Decision::Placed(placement, _) => placement,
            Decision::Held(_) | Decision::Refused(_) => Placement::Local,
        }
    };
    match placement {
        Placement::Ssh(target) => {
            let tree = match tree_to_send(&site).await {
                Ok(tree) => tree,
                Err(why) => return here(why),
            };
            let name = remote.name_of(&target).to_string();
            emit_placed(wait, Some(&name));
            Ok(Some(SshRun {
                target,
                name,
                request,
                tree,
            }))
        }
        Placement::Local => {
            emit_placed(wait, None);
            Ok(None)
        }
    }
}

/// The checkout a command node with `sync = "git"` sends to the host it is
/// placed on ([`crate::ssh::tree`]), or `None` for any other node. Only a
/// checkout this host's stores judge Open, with every path its commit
/// holds, is sent: the node's `cwd` was judged with its launch, but the
/// checkout around it may hold more. The judgement goes with the tree and
/// is asked again right before each send.
async fn tree_to_send(site: &NodeSite<'_>) -> Result<Option<crate::ssh::tree::TreeShip>, String> {
    use crate::commands::spec::{CommandSpec, TreeSync};
    let Ok(spec) = serde_json::from_value::<CommandSpec>(site.args.clone()) else {
        return Ok(None);
    };
    let Some(TreeSync::Git) = spec.sync else {
        return Ok(None);
    };
    let tenant = site.tenant.clone();
    let scope = crate::custody::JobScope {
        job_id: site.job_id.to_string(),
        job_dir: site.job_dir.to_path_buf(),
    };
    tokio::task::spawn_blocking(move || {
        let mut tree = crate::ssh::tree::prepare(&spec.cwd)?;
        let verdict = crate::ssh::tree::judge(
            &mut tree,
            crate::custody::gate::launch_judge(),
            &tenant,
            &scope,
        );
        if verdict != crate::custody::Verdict::Open {
            return Err(format!(
                "its checkout {} is not Open by this host's stores ({}), and only Open data \
                 leaves it",
                tree.path.display(),
                verdict.stderr_line(&scope.job_id)
            ));
        }
        Ok(Some(tree))
    })
    .await
    .map_err(|e| format!("pack its checkout: {e}"))?
}

/// The run-history ranking of an `auto` node over this host and `hosts`
/// (PT-PLACE); `None` when the history cannot be read.
async fn auto_ranking(
    site: &NodeSite<'_>,
    needs: &ResourceNeeds,
    hosts: &[(String, SshTarget)],
) -> Option<AutoRanking> {
    let work = Work {
        workload: site
            .stage
            .node_label_erased(site.args)
            .unwrap_or_else(|| site.stage.name().to_string()),
        class: site.class,
        needs: PlaceNeeds::from_needs(needs),
        input_bytes: 0,
    };
    let hosts = hosts.to_vec();
    tokio::task::spawn_blocking(move || {
        let estimator =
            cluster_place::HistoryEstimator::read(crate::broker::history::launch_repo());
        let local_id = estimator.local_id()?.to_string();
        let local_profile = match (
            crate::config::broker::load(),
            crate::paths::locate_admission_state_dir(),
        ) {
            (Ok(cfg), Ok(dir)) => crate::broker::presence::profile_in_force(
                &dir,
                &cfg.presence,
                crate::broker::presence::now_unix_ms(),
            ),
            _ => None,
        };
        Some(AutoRanking::estimate(
            work,
            &local_id,
            local_profile.as_deref(),
            &hosts,
            &estimator,
            &|node| estimator.speed(node),
        ))
    })
    .await
    .ok()
    .flatten()
}

fn emit_placed(wait: &HoldWait<'_>, host: Option<&str>) {
    wait.status.emit(StageEvent::StagePlaced {
        node_idx: wait.node_idx,
        stage_name: wait.stage_name.to_string(),
        target: if host.is_some() { "ssh" } else { "local" }.to_string(),
        host: host.map(str::to_string),
        node: None,
        profile: None,
    });
}

/// Why `stage` with `args` never runs on another host, or `None`.
fn stays_here(stage: &dyn StageDyn, args: &serde_json::Value) -> Option<&'static str> {
    matches!(
        stage.placement_erased(args),
        StagePlacement::Remote {
            data_class: DataClassification::Restricted
        }
    )
    .then_some("its stage handles restricted data, which never leaves this machine")
}

/// The needs a host is asked about: the node's declared needs, else those
/// derived from its stage, as local admission derives them.
fn host_needs(
    stage: &dyn StageDyn,
    args: &serde_json::Value,
    explicit: Option<&ResourceNeeds>,
) -> ResourceNeeds {
    explicit.cloned().unwrap_or_else(|| {
        ResourceNeeds::from_envelope(
            &stage.resource_envelope(args),
            stage.resources().contains(&Resource::Gpu),
            stage.cpu_cores(),
        )
    })
}

/// The request that runs the node on another host. Its input travels as a
/// packed artifact; `()` and an `any_upstream` input without members travel
/// as no input. A command takes its upstream for ordering only, so its
/// members are not sent; any other `any_upstream` stage with members cannot
/// run remotely yet (the remote would see them nested one level deeper).
fn exec_request(site: &NodeSite<'_>) -> Result<NodeExecRequest, String> {
    use crate::commands::stage::{CommandGpuStage, CommandStage};
    use crate::framework::stage::Stage;

    let stage = site.stage.as_ref();
    let mut request =
        NodeExecRequest::new(site.job_id, site.node_idx, stage.name(), site.args.clone())
            .with_class(site.class)
            .with_timeout(site.timeout)
            .with_custody(site.tenant.clone(), site.custody);
    if let Some(needs) = site.needs {
        request = request.with_needs(needs.clone());
    }
    let input = site.input;
    if input.kind == <() as Artifact>::KIND {
        return Ok(request);
    }
    if input.kind == ANY_UPSTREAM_KIND {
        let members = Upstream::decode_erased(input.clone())
            .map(|upstream| upstream.members.len())
            .map_err(|e| format!("its upstream input could not be read: {e}"))?;
        let ordering_only = [CommandStage::NAME, CommandGpuStage::NAME].contains(&stage.name());
        if members == 0 || ordering_only {
            return Ok(request);
        }
        return Err(format!(
            "stage '{}' reads {members} upstream artifacts, which a node on another host \
             cannot receive yet",
            stage.name()
        ));
    }
    let stored = crate::framework::artifact_store::capture(
        stage,
        input.clone(),
        site.job_dir,
        ArtifactRole::Input,
        None,
    )
    .map_err(|e| format!("its input cannot be shipped: {e}"))?;
    Ok(request.with_input(stored))
}

/// The failure of a node that cannot run where its `launch` says.
pub(crate) fn refusal(message: impl Into<String>) -> StageError {
    ExecutionFailure::new(ExecutionFailureKind::Stage, "EXECUTION_PLACEMENT", message)
        .into_stage_error()
}

/// Why [`run_on_host`] returned no output.
#[derive(Debug)]
pub(crate) enum RunStop {
    /// The node failed, was cancelled or timed out.
    Stage(StageError),
    /// The plan deadline passed; the remote node was stopped.
    Deadline,
}

/// One SSH-placed node attempt.
pub(crate) struct RemoteRun<'a> {
    /// Runs it.
    pub remote: &'a RemoteExecutor,
    /// Where and what.
    pub run: &'a SshRun,
    /// The node's stage, which restores its output here.
    pub stage: Arc<dyn StageDyn>,
    /// The attempt's private stage directory, which the output is restored
    /// into.
    pub stage_dir: &'a Path,
    /// Where the node's forwarded events go.
    pub status: &'a StatusHub,
    /// Stops the node (it kills the remote process).
    pub cancel: &'a CancellationToken,
    /// The plan deadline.
    pub deadline: Option<Instant>,
    /// How long to wait before sending a checkout again that the host keeps
    /// at another commit for a node ([`TreeResult::Busy`](crate::ssh::tree::TreeResult::Busy)).
    pub tree_poll: Duration,
}

/// Run an SSH-placed node and restore its output under the attempt's stage
/// directory. The remote enforces the node's timeout; this side stops it at
/// the plan deadline, or [`REMOTE_TIMEOUT_GRACE`] after its hard timeout if
/// the remote never reported it. A transport failure is retryable; a failure
/// on the remote host is a backend error the node's retry policy decides
/// about, as it would be here.
pub(crate) async fn run_on_host(
    attempt: RemoteRun<'_>,
) -> Result<(ErasedArtifact, ArtifactContentId), RunStop> {
    enum First<T> {
        Done(T),
        Deadline,
        Timeout(Duration),
    }
    let mut request = std::borrow::Cow::Borrowed(&attempt.run.request);
    if let Some(tree) = &attempt.run.tree {
        let pin = send_tree(&attempt, tree).await?;
        request = std::borrow::Cow::Owned(attempt.run.request.clone().with_tree(Some(
            crate::ssh::tree::TreeUse {
                path: tree.path.display().to_string(),
                commit: tree.commit.clone(),
                pin,
            },
        )));
    }
    let started = Instant::now();
    let stop = attempt.cancel.child_token();
    let hard = attempt.run.request.timeout.and_then(|timeout| timeout.hard);
    let ran = attempt
        .remote
        .run(&attempt.run.target, &request, attempt.status, &stop);
    tokio::pin!(ran);
    let first = tokio::select! {
        result = &mut ran => First::Done(result),
        _ = sleep_until_opt(attempt.deadline) => First::Deadline,
        _ = sleep_until_opt(hard.map(|hard| started + hard + REMOTE_TIMEOUT_GRACE)) => {
            First::Timeout(hard.unwrap_or_default())
        }
    };
    let result = match first {
        First::Done(result) => result,
        First::Deadline => {
            stop.cancel();
            let _ = ran.as_mut().await;
            return Err(RunStop::Deadline);
        }
        First::Timeout(limit) => {
            stop.cancel();
            let _ = ran.as_mut().await;
            return Err(RunStop::Stage(StageError::Timeout {
                limit,
                elapsed: started.elapsed(),
            }));
        }
    };
    let done = result.map_err(|error| RunStop::Stage(remote_stage_error(error)))?;
    let stage = attempt.stage.clone();
    let stage_dir = attempt.stage_dir.to_path_buf();
    let content_id = done.content_id;
    let host = attempt.run.name.clone();
    let restored = tokio::task::spawn_blocking(move || {
        crate::framework::artifact_store::restore(
            stage.as_ref(),
            &done.output,
            &stage_dir,
            ArtifactRole::Output,
            Some(content_id),
        )
    })
    .await;
    match restored {
        Ok(Ok(output)) => Ok((output, content_id)),
        Ok(Err(error)) => Err(RunStop::Stage(
            ExecutionFailure::artifact(format!("restore the output from ssh host {host}: {error}"))
                .into_stage_error(),
        )),
        Err(error) => Err(RunStop::Stage(
            ExecutionFailure::artifact(format!("restore worker failed: {error}"))
                .into_stage_error(),
        )),
    }
}

/// Send the node's checkout to its host before the node; the pin the host
/// answered with. While the host keeps another commit at that path for a
/// node there ([`TreeResult::Busy`](crate::ssh::tree::TreeResult::Busy)),
/// the node is held (`stage_held`, a host hold `tree_in_use`) and the
/// checkout is sent again every [`RemoteRun::tree_poll`]; `stage_admitted`
/// follows once it is in place.
async fn send_tree(
    attempt: &RemoteRun<'_>,
    tree: &crate::ssh::tree::TreeShip,
) -> Result<Option<String>, RunStop> {
    use crate::ssh::tree::TreeResult;
    let node_idx = attempt.run.request.node_idx;
    let stage_name = attempt.run.request.stage.clone();
    let mut held_since: Option<(Instant, String)> = None;
    loop {
        let sent = tokio::select! {
            sent = attempt.remote.ship_tree(&attempt.run.target, tree) => sent,
            _ = attempt.cancel.cancelled() => return Err(RunStop::Stage(StageError::Cancelled)),
            _ = sleep_until_opt(attempt.deadline) => return Err(RunStop::Deadline),
        };
        match sent {
            Ok((TreeResult::Busy { message }, _)) => {
                if held_since.as_ref().map(|(_, said)| said) != Some(&message) {
                    attempt.status.emit(StageEvent::StageHeld {
                        node_idx,
                        stage_name: stage_name.clone(),
                        hold: vec![
                            HoldReason::new("tree_in_use", HoldKind::Host)
                                .with_resource("host")
                                .with_reason(message.clone())
                                .with_host(&attempt.run.name),
                        ],
                    });
                    let since = held_since.map_or_else(Instant::now, |(since, _)| since);
                    held_since = Some((since, message));
                }
                tokio::select! {
                    _ = attempt.cancel.cancelled() => return Err(RunStop::Stage(StageError::Cancelled)),
                    _ = sleep_until_opt(attempt.deadline) => return Err(RunStop::Deadline),
                    _ = tokio::time::sleep(attempt.tree_poll) => {}
                }
            }
            Ok((result, pin)) => {
                if let Some((since, _)) = held_since {
                    attempt.status.emit(StageEvent::StageAdmitted {
                        node_idx,
                        stage_name,
                        waited_ms: u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX),
                        grant: None,
                        profile: None,
                    });
                }
                tracing::info!(
                    "node {node_idx}: checkout {} at {} on ssh host {}: {result:?}",
                    tree.path.display(),
                    tree.commit,
                    attempt.run.name
                );
                return Ok(pin);
            }
            Err(error) => return Err(RunStop::Stage(remote_stage_error(error))),
        }
    }
}

/// A remote failure as the executor's retry and error paths read it.
fn remote_stage_error(error: RemoteExecError) -> StageError {
    match error {
        RemoteExecError::Cancelled { .. } => StageError::Cancelled,
        RemoteExecError::Remote { .. } => StageError::Backend(anyhow::anyhow!("{error}")),
        other => other.into_execution_failure().into_stage_error(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// AL-W2: a remote host's hold keeps its rule, reading and limit for
    /// the local views, but states none of its numbers as this host's.
    #[test]
    fn a_remote_hold_states_no_number_as_this_hosts() {
        let remote = HoldReason::new("free_ram", HoldKind::Ambient)
            .with_resource("ram")
            .with_current(3.5)
            .with_limit(">=", 9.0)
            .with_numbers(HoldNumbers::Sensor);
        let relabelled = as_host_hold(remote, "builder-1");
        assert_eq!(relabelled.kind, HoldKind::Host);
        assert_eq!(relabelled.host.as_deref(), Some("builder-1"));
        assert_eq!(
            (relabelled.current, relabelled.limit),
            (Some(3.5), Some(9.0))
        );
        assert_eq!(relabelled.numbers, HoldNumbers::Unstated);
    }
}
