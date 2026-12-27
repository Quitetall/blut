// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for node placement and remote execution over SSH (#144, P144-route).
//!
//! Placement decisions run against a scripted probe. Routing runs whole plans
//! whose SSH nodes go through the in-crate loopback transport, which serves
//! `blut node-exec` in process with its own registry, admission and jobs
//! directory, as a remote host would.

// The routing tests hold TEST_ENV_LOCK (a std Mutex) across `.await` while
// the environment points at their sandbox; it is never contended by real
// async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::broker::placement::{
    Decision, HoldWait, HostProbe, LocalAdmission, LocalProbe, Placement, PlacementStop, place,
    place_until_admitted,
};
use crate::framework::artifact::Artifact;
use crate::framework::cookbook::{Catalog, Cookbook};
use crate::framework::execution::DataClassification;
use crate::framework::remote_exec::{RemoteExecError, RemoteExecutor};
use crate::framework::stage::{ErasedStageCtor, Stage, StagePlacement};
use crate::recipes::recipe::RecipeDef;
use crate::ssh::ServeConfig;
use crate::ssh::protocol::{NodeExecRequest, ProbeRequest, ProbeVerdict};
use crate::ssh::transport::loopback::{KILLED, LoopbackTransport};
use crate::ssh::transport::{ChildOutput, ChildStdin, RemoteChild, SshTarget, Transport};
use async_trait::async_trait;
use blut_types::admission::{HoldKind, HoldReason, NodeLaunch, QueueClass, ResourceNeeds};
use blut_types::trust::DataClass;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

/// Every wait in these tests is bounded by this.
const BOUND: Duration = Duration::from_secs(60);

// ── placement decisions against a scripted probe ───────────────────────

/// How a scripted host answers.
#[derive(Clone, Copy, Debug)]
enum Script {
    Admit,
    Hold,
    /// Hold the first `n` probes, then admit.
    HoldFor(usize),
    Refuse,
    Unreachable,
    OtherCode,
}

/// Answers probes by host, recording each host asked.
#[derive(Default)]
struct ScriptedProbe {
    scripts: Vec<(String, Script)>,
    asked: Mutex<Vec<String>>,
}

impl ScriptedProbe {
    fn new(scripts: &[(&str, Script)]) -> Self {
        Self {
            scripts: scripts
                .iter()
                .map(|(host, script)| (host.to_string(), *script))
                .collect(),
            asked: Mutex::new(Vec::new()),
        }
    }

    /// The configured hosts, each named after its ssh host.
    fn hosts(&self) -> Vec<(String, SshTarget)> {
        self.scripts
            .iter()
            .map(|(host, _)| (host.clone(), SshTarget::new(host.clone())))
            .collect()
    }

    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

fn ram_hold() -> HoldReason {
    HoldReason::new("free_ram", HoldKind::Ambient)
        .with_resource("ram")
        .with_current(4.0)
        .with_limit(">=", 12.0)
        .with_unit("G")
}

#[async_trait]
impl HostProbe for ScriptedProbe {
    async fn probe(
        &self,
        target: &SshTarget,
        _request: &ProbeRequest,
    ) -> Result<ProbeVerdict, RemoteExecError> {
        let asked = {
            let mut asked = self.asked.lock().unwrap();
            asked.push(target.host.clone());
            asked.iter().filter(|host| **host == target.host).count()
        };
        let host = target.host.clone();
        let script = self
            .scripts
            .iter()
            .find(|(name, _)| *name == host)
            .map(|(_, script)| *script)
            .expect("a scripted host");
        match script {
            Script::Admit => Ok(ProbeVerdict::Admit {
                grant: None,
                running: None,
            }),
            Script::HoldFor(n) if asked > n => Ok(ProbeVerdict::Admit {
                grant: None,
                running: None,
            }),
            Script::Hold | Script::HoldFor(_) => Ok(ProbeVerdict::Hold {
                hold: vec![ram_hold().with_current(asked as f64)],
            }),
            Script::Refuse => Ok(ProbeVerdict::Refuse {
                message: "this host never runs it".into(),
            }),
            Script::Unreachable => Err(RemoteExecError::Transport {
                host,
                message: "Connection refused (exit 255)".into(),
            }),
            Script::OtherCode => Err(RemoteExecError::IdentityMismatch {
                host,
                local: "a".repeat(64),
                remote: "b".repeat(64),
            }),
        }
    }
}

/// This host's answer under `auto`.
struct FixedLocal(bool);

#[async_trait]
impl LocalProbe for FixedLocal {
    async fn admits_now(&self) -> bool {
        self.0
    }
}

fn ssh(hosts: &[&str]) -> NodeLaunch {
    NodeLaunch::ssh(hosts.iter().map(|h| h.to_string()).collect())
}

async fn decide(launch: &NodeLaunch, probe: &ScriptedProbe, local: Option<bool>) -> Decision {
    let local = local.map(FixedLocal);
    place(
        launch,
        &ResourceNeeds::new().with_cpu_millis(1000),
        QueueClass::Batch,
        &probe.hosts(),
        probe,
        local.as_ref().map(|l| l as &dyn LocalProbe),
    )
    .await
}

#[tokio::test]
async fn ssh_places_on_the_first_host_that_admits() {
    let probe = ScriptedProbe::new(&[
        ("a", Script::Hold),
        ("b", Script::Admit),
        ("c", Script::Admit),
    ]);
    let decision = decide(&ssh(&["a", "b", "c"]), &probe, None).await;
    assert_eq!(
        decision,
        Decision::Placed(Placement::Ssh(SshTarget::new("b")), None)
    );
    assert_eq!(
        probe.asked(),
        ["a", "b"],
        "in the node's order, until one admits"
    );
}

#[tokio::test]
async fn ssh_holds_are_host_holds_naming_each_host() {
    let probe = ScriptedProbe::new(&[("a", Script::Hold), ("b", Script::Unreachable)]);
    let Decision::Held(holds) = decide(&ssh(&["a", "b"]), &probe, None).await else {
        panic!("held");
    };
    assert_eq!(holds.len(), 2, "{holds:?}");
    assert!(holds.iter().all(|hold| hold.kind == HoldKind::Host));
    assert_eq!(
        holds[0].rule, "free_ram",
        "the remote rule and reading stay"
    );
    assert_eq!(holds[0].host.as_deref(), Some("a"));
    assert_eq!(holds[0].limit, Some(12.0));
    assert_eq!(holds[1].rule, "ssh");
    assert_eq!(holds[1].host.as_deref(), Some("b"));
    assert!(
        holds[1]
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("unreachable") && r.contains("Connection refused")),
        "{:?}",
        holds[1]
    );
    assert!(holds[0].to_string().contains("on a"), "{}", holds[0]);
}

#[tokio::test]
async fn ssh_refuses_unknown_names_and_hosts_that_never_take_the_node() {
    let probe = ScriptedProbe::new(&[("a", Script::Refuse), ("b", Script::OtherCode)]);
    let Decision::Refused(message) = decide(&ssh(&["a", "zz"]), &probe, None).await else {
        panic!("refused");
    };
    assert!(
        message.contains("'zz'") && message.contains("configured: a, b"),
        "{message}"
    );
    assert!(
        probe.asked().is_empty(),
        "a typo is refused before any probe"
    );

    let Decision::Refused(message) = decide(&ssh(&["a", "b"]), &probe, None).await else {
        panic!("refused");
    };
    assert!(message.contains("never runs it"), "{message}");
    assert!(message.contains("runs other code"), "{message}");

    let empty = ScriptedProbe::new(&[]);
    let Decision::Refused(message) = decide(&ssh(&["a"]), &empty, None).await else {
        panic!("refused");
    };
    assert!(message.contains("no [hosts]"), "{message}");
}

#[tokio::test]
async fn auto_prefers_this_host_then_the_first_host_that_admits() {
    let probe = ScriptedProbe::new(&[("a", Script::Hold), ("b", Script::Admit)]);
    assert_eq!(
        decide(&NodeLaunch::Auto, &probe, Some(true)).await,
        Decision::Placed(Placement::Local, None)
    );
    assert!(
        probe.asked().is_empty(),
        "no host is asked when this one admits"
    );

    assert_eq!(
        decide(&NodeLaunch::Auto, &probe, Some(false)).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("b")), None)
    );

    let busy = ScriptedProbe::new(&[("a", Script::Hold), ("b", Script::Unreachable)]);
    assert_eq!(
        decide(&NodeLaunch::Auto, &busy, Some(false)).await,
        Decision::Placed(Placement::Local, None),
        "with no host free the node waits here"
    );
}

// ── auto by estimated finish (PT-PLACE) ───────────────────────────────

/// Fixed run estimates by node.
struct Runs(Vec<(&'static str, u64)>);

impl crate::broker::cluster_place::RunEstimator for Runs {
    fn run_ms(&self, _workload: &str, node: &str, _: Option<&str>) -> Option<(u64, String)> {
        self.0
            .iter()
            .find(|(n, _)| *n == node)
            .map(|(_, ms)| (*ms, "node".to_string()))
    }
}

fn ranking(
    probe: &ScriptedProbe,
    runs: &[(&'static str, u64)],
) -> crate::broker::placement::AutoRanking {
    let work = crate::broker::cluster_place::Work {
        workload: "compile".into(),
        class: QueueClass::Batch,
        needs: crate::broker::cluster_place::PlaceNeeds {
            cpu_cores: 1.0,
            ram_bytes: 0,
            gpus: 0,
        },
        input_bytes: 0,
    };
    crate::broker::placement::AutoRanking::estimate(
        work,
        "here",
        None,
        &probe.hosts(),
        &Runs(runs.to_vec()),
        &|_| None,
    )
}

async fn decide_ranked(
    probe: &ScriptedProbe,
    local: bool,
    ranking: &crate::broker::placement::AutoRanking,
) -> Decision {
    let local = FixedLocal(local);
    crate::broker::placement::place_ranked(
        &NodeLaunch::Auto,
        &ResourceNeeds::new().with_cpu_millis(1000),
        QueueClass::Batch,
        &probe.hosts(),
        probe,
        Some(&local as &dyn LocalProbe),
        Some(ranking),
    )
    .await
}

#[tokio::test]
async fn auto_with_history_picks_the_earliest_finish() {
    // This host admits, but `fast` has finished this workload in a quarter
    // of the time: it is asked, admits, and wins. `slow` is not asked.
    let probe = ScriptedProbe::new(&[("slow", Script::Admit), ("fast", Script::Admit)]);
    let r = ranking(
        &probe,
        &[("here", 40_000), ("slow", 80_000), ("fast", 10_000)],
    );
    assert_eq!(
        decide_ranked(&probe, true, &r).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("fast")), None)
    );
    assert_eq!(
        probe.asked(),
        ["fast"],
        "only a host that could finish earlier"
    );
}

#[tokio::test]
async fn auto_with_history_skips_a_host_whose_own_admission_holds() {
    // P4: `fast` would finish first, but its own broker.toml holds the node.
    let probe = ScriptedProbe::new(&[("fast", Script::Hold), ("mid", Script::Admit)]);
    let r = ranking(
        &probe,
        &[("here", 40_000), ("fast", 5_000), ("mid", 20_000)],
    );
    assert_eq!(
        decide_ranked(&probe, true, &r).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("mid")), None)
    );
    // This host is fastest: nothing is asked.
    let probe = ScriptedProbe::new(&[("a", Script::Admit)]);
    let r = ranking(&probe, &[("here", 10_000), ("a", 30_000)]);
    assert_eq!(
        decide_ranked(&probe, true, &r).await,
        Decision::Placed(Placement::Local, None)
    );
    assert!(probe.asked().is_empty());
}

/// Run estimates by node and profile: this host takes 10 s while away and
/// 90 s under its `present` caps; SSH host `box` takes 30 s.
struct ProfileRuns;

impl crate::broker::cluster_place::RunEstimator for ProfileRuns {
    fn run_ms(&self, _workload: &str, node: &str, profile: Option<&str>) -> Option<(u64, String)> {
        let ms = match (node, profile) {
            ("here", Some("away")) => 10_000,
            ("here", Some("present")) => 90_000,
            // A host is estimated over every profile.
            ("box", None) => 30_000,
            other => panic!("unexpected estimate {other:?}"),
        };
        Some((ms, "node".to_string()))
    }
}

/// PT-EST through `launch = "auto"`: this host is estimated under its
/// profile in force, so it keeps the node while away and passes it to the
/// faster host while present.
#[tokio::test]
async fn auto_estimates_this_host_under_its_profile_in_force() {
    let rank = |probe: &ScriptedProbe, profile: &str| {
        let work = crate::broker::cluster_place::Work {
            workload: "compile".into(),
            class: QueueClass::Batch,
            needs: crate::broker::cluster_place::PlaceNeeds {
                cpu_cores: 1.0,
                ram_bytes: 0,
                gpus: 0,
            },
            input_bytes: 0,
        };
        crate::broker::placement::AutoRanking::estimate(
            work,
            "here",
            Some(profile),
            &probe.hosts(),
            &ProfileRuns,
            &|_| None,
        )
    };
    let probe = ScriptedProbe::new(&[("box", Script::Admit)]);
    let away = rank(&probe, "away");
    assert_eq!(
        decide_ranked(&probe, true, &away).await,
        Decision::Placed(Placement::Local, None)
    );
    assert!(probe.asked().is_empty(), "nothing finishes earlier");

    let probe = ScriptedProbe::new(&[("box", Script::Admit)]);
    let present = rank(&probe, "present");
    assert_eq!(
        decide_ranked(&probe, true, &present).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("box")), None)
    );
    assert_eq!(probe.asked(), ["box"]);
}

#[tokio::test]
async fn auto_with_history_and_a_busy_host_here_asks_every_host() {
    // This host would not start it now: every host is asked, and the
    // earliest finish among those that admit wins, not the first in order.
    let probe = ScriptedProbe::new(&[
        ("a", Script::Admit),
        ("b", Script::Admit),
        ("c", Script::Hold),
    ]);
    let r = ranking(&probe, &[("a", 30_000), ("b", 20_000), ("c", 1_000)]);
    assert_eq!(
        decide_ranked(&probe, false, &r).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("b")), None)
    );
    assert_eq!(probe.asked(), ["a", "b", "c"]);
    // Nothing admits: it waits here, as without history.
    let held = ScriptedProbe::new(&[("a", Script::Hold)]);
    let r = ranking(&held, &[("a", 1_000)]);
    assert_eq!(
        decide_ranked(&held, false, &r).await,
        Decision::Placed(Placement::Local, None)
    );
}

/// Two simulated machines, this host and SSH host `a`, each counting the
/// nodes its admission runs, as its ledger would: a node placed on one runs
/// there until the test ends.
#[derive(Default)]
struct Running {
    here: AtomicUsize,
    there: AtomicUsize,
}

struct CountingLocal<'a>(&'a Running);

#[async_trait]
impl LocalProbe for CountingLocal<'_> {
    async fn admits_now(&self) -> bool {
        true
    }

    async fn running(&self) -> Option<u32> {
        Some(self.0.here.load(Ordering::SeqCst) as u32)
    }
}

struct CountingHost<'a>(&'a Running);

#[async_trait]
impl HostProbe for CountingHost<'_> {
    async fn probe(
        &self,
        _target: &SshTarget,
        _request: &ProbeRequest,
    ) -> Result<ProbeVerdict, RemoteExecError> {
        Ok(ProbeVerdict::Admit {
            grant: None,
            running: Some(self.0.there.load(Ordering::SeqCst) as u32),
        })
    }
}

#[tokio::test]
async fn auto_spreads_concurrent_work_over_equal_hosts() {
    // This host and `a` finish the workload in the same time and both admit
    // every node: concurrent nodes alternate between them instead of all
    // landing here (PT-PLACE headroom).
    let probe = ScriptedProbe::new(&[("a", Script::Admit)]);
    let r = ranking(&probe, &[("here", 10_000), ("a", 10_000)]);
    let running = Running::default();
    let mut placed = Vec::new();
    for _ in 0..4 {
        let decision = crate::broker::placement::place_ranked(
            &NodeLaunch::Auto,
            &ResourceNeeds::new().with_cpu_millis(1000),
            QueueClass::Ci,
            &probe.hosts(),
            &CountingHost(&running),
            Some(&CountingLocal(&running) as &dyn LocalProbe),
            Some(&r),
        )
        .await;
        match decision {
            Decision::Placed(Placement::Local, _) => {
                running.here.fetch_add(1, Ordering::SeqCst);
                placed.push("here");
            }
            Decision::Placed(Placement::Ssh(_), _) => {
                running.there.fetch_add(1, Ordering::SeqCst);
                placed.push("a");
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(placed, ["here", "a", "here", "a"]);
}

#[tokio::test]
async fn auto_without_history_keeps_its_order() {
    let probe = ScriptedProbe::new(&[("a", Script::Admit), ("b", Script::Admit)]);
    let r = ranking(&probe, &[]);
    assert_eq!(
        decide_ranked(&probe, true, &r).await,
        Decision::Placed(Placement::Local, None)
    );
    assert!(probe.asked().is_empty());
    assert_eq!(
        decide_ranked(&probe, false, &r).await,
        Decision::Placed(Placement::Ssh(SshTarget::new("a")), None)
    );
}

#[tokio::test]
async fn local_and_p2p_are_not_placed_on_ssh_hosts() {
    let probe = ScriptedProbe::new(&[("a", Script::Admit)]);
    for launch in [NodeLaunch::Local, NodeLaunch::P2p] {
        assert_eq!(
            decide(&launch, &probe, Some(false)).await,
            Decision::Placed(Placement::Local, None)
        );
    }
    assert!(probe.asked().is_empty());
}

/// Every lifecycle event emitted so far.
fn lifecycle(rx: &mut tokio::sync::mpsc::UnboundedReceiver<StageEvent>) -> Vec<StageEvent> {
    let mut out = Vec::new();
    while let Ok(event) = rx.try_recv() {
        out.push(event);
    }
    out
}

fn hold_wait<'a>(
    status: &'a StatusHub,
    cancel: &'a CancellationToken,
    admission_wait: Option<Duration>,
) -> HoldWait<'a> {
    HoldWait {
        node_idx: 3,
        stage_name: "s",
        status,
        cancel,
        deadline: None,
        admission_wait,
        poll: Duration::from_millis(10),
    }
}

#[tokio::test]
async fn a_held_node_reports_its_holds_once_and_runs_when_a_host_admits() {
    let probe = ScriptedProbe::new(&[("a", Script::HoldFor(3))]);
    let (status, mut rx) = StatusHub::new();
    let cancel = CancellationToken::new();
    let placement = place_until_admitted(
        &ssh(&["a"]),
        &ResourceNeeds::default(),
        QueueClass::Ci,
        &probe.hosts(),
        &probe,
        None,
        &hold_wait(&status, &cancel, None),
    )
    .await
    .unwrap();
    assert_eq!(placement, Placement::Ssh(SshTarget::new("a")));
    assert_eq!(probe.asked().len(), 4, "three holds, then the admit");
    let events = lifecycle(&mut rx);
    let held: Vec<&StageEvent> = events
        .iter()
        .filter(|e| matches!(e, StageEvent::StageHeld { .. }))
        .collect();
    assert_eq!(held.len(), 1, "the reasons did not change: {events:?}");
    let StageEvent::StageHeld { node_idx, hold, .. } = held[0] else {
        unreachable!()
    };
    assert_eq!(*node_idx, 3);
    assert_eq!(hold[0].kind, HoldKind::Host);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StageEvent::StageAdmitted { node_idx: 3, .. })),
        "admission clears the hold: {events:?}"
    );
}

#[tokio::test]
async fn the_admission_wait_counts_from_the_first_probe() {
    let probe = ScriptedProbe::new(&[("a", Script::Hold)]);
    let (status, _rx) = StatusHub::new();
    let cancel = CancellationToken::new();
    let once = place_until_admitted(
        &ssh(&["a"]),
        &ResourceNeeds::default(),
        QueueClass::Batch,
        &probe.hosts(),
        &probe,
        None,
        &hold_wait(&status, &cancel, Some(Duration::ZERO)),
    )
    .await
    .unwrap_err();
    let PlacementStop::NotAdmitted { holds, .. } = once else {
        panic!("not admitted: {once:?}");
    };
    assert_eq!(holds[0].host.as_deref(), Some("a"));
    assert_eq!(probe.asked().len(), 1, "--wait 0 tries once");

    let started = Instant::now();
    let bounded = place_until_admitted(
        &ssh(&["a"]),
        &ResourceNeeds::default(),
        QueueClass::Batch,
        &probe.hosts(),
        &probe,
        None,
        &hold_wait(&status, &cancel, Some(Duration::from_millis(120))),
    )
    .await
    .unwrap_err();
    let PlacementStop::NotAdmitted { waited, .. } = bounded else {
        panic!("not admitted: {bounded:?}");
    };
    assert!(waited >= Duration::from_millis(120), "{waited:?}");
    assert!(started.elapsed() < BOUND);
    assert!(probe.asked().len() > 2, "it re-asked while it waited");
}

#[tokio::test]
async fn cancel_and_the_deadline_end_the_wait() {
    let probe = ScriptedProbe::new(&[("a", Script::Hold)]);
    let (status, _rx) = StatusHub::new();
    let cancel = CancellationToken::new();
    let stopper = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        stopper.cancel();
    });
    let stop = place_until_admitted(
        &ssh(&["a"]),
        &ResourceNeeds::default(),
        QueueClass::Batch,
        &probe.hosts(),
        &probe,
        None,
        &hold_wait(&status, &cancel, None),
    )
    .await
    .unwrap_err();
    assert!(matches!(stop, PlacementStop::Cancelled), "{stop:?}");

    let cancel = CancellationToken::new();
    let mut wait = hold_wait(&status, &cancel, None);
    wait.deadline = Some(Instant::now() + Duration::from_millis(50));
    let stop = place_until_admitted(
        &ssh(&["a"]),
        &ResourceNeeds::default(),
        QueueClass::Batch,
        &probe.hosts(),
        &probe,
        None,
        &wait,
    )
    .await
    .unwrap_err();
    assert!(matches!(stop, PlacementStop::Deadline), "{stop:?}");
}

/// Admits or holds, recording withdrawals.
#[derive(Debug)]
struct OnceLayer {
    admit: bool,
    withdrawn: AtomicUsize,
}

impl HostAdmission for OnceLayer {
    fn name(&self) -> &str {
        "once"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        if self.admit {
            HostVerdict::Admit(HostLease::new("once"))
        } else {
            HostVerdict::Hold(vec![ram_hold()])
        }
    }
    fn withdraw(&self, _q: &AdmissionQuery) {
        self.withdrawn.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn local_admission_needs_the_envelope_and_the_host_layer() {
    let query = AdmissionQuery::new("job", 0, "s");
    let layer = |admit| {
        Arc::new(OnceLayer {
            admit,
            withdrawn: AtomicUsize::new(0),
        })
    };
    assert!(
        !LocalAdmission::new(Box::new(|| false), None)
            .admits_now()
            .await
    );
    assert!(
        LocalAdmission::new(Box::new(|| true), None)
            .admits_now()
            .await
    );
    let holding = layer(false);
    assert!(
        !LocalAdmission::new(
            Box::new(|| true),
            Some((holding.clone() as Arc<dyn HostAdmission>, query.clone()))
        )
        .admits_now()
        .await
    );
    assert_eq!(
        holding.withdrawn.load(Ordering::SeqCst),
        1,
        "asked once, withdrawn"
    );
    let admitting = layer(true);
    assert!(
        LocalAdmission::new(
            Box::new(|| true),
            Some((admitting.clone() as Arc<dyn HostAdmission>, query))
        )
        .admits_now()
        .await
    );
    assert_eq!(admitting.withdrawn.load(Ordering::SeqCst), 1);
}

// ── routing through the loopback transport ─────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Note(String);

impl Artifact for Note {
    const KIND: &'static str = "gr144-test.note";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.0.as_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct TextArgs {
    #[serde(default)]
    text: String,
}

/// `<text>@<job directory name>`: where the stage ran.
fn here(ctx: &StageContext, text: &str) -> String {
    let job = ctx
        .job_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("{text}@{job}")
}

/// `()` → where it ran.
struct Where;
#[async_trait]
impl Stage for Where {
    const NAME: &'static str = "gr144.where";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Note;
    type Args = TextArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &TextArgs) -> Result<Note, StageError> {
        Ok(Note(here(ctx, &args.text)))
    }
}

/// Its input, then where it ran.
struct Append;
#[async_trait]
impl Stage for Append {
    const NAME: &'static str = "gr144.append";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    type Input = Note;
    type Output = Note;
    type Args = TextArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Note,
        args: &TextArgs,
    ) -> Result<Note, StageError> {
        Ok(Note(format!("{}+{}", input.0, here(ctx, &args.text))))
    }
}

/// Declares restricted data.
struct Secret;
#[async_trait]
impl Stage for Secret {
    const NAME: &'static str = "gr144.secret";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Note;
    type Args = TextArgs;
    fn placement(&self, _: &TextArgs) -> StagePlacement {
        StagePlacement::remote(DataClassification::Restricted)
    }
    async fn run(&self, ctx: &StageContext, _: (), args: &TextArgs) -> Result<Note, StageError> {
        Ok(Note(here(ctx, &args.text)))
    }
}

/// `()` → where it ran. Seeded, so a bound seed keeps it on this machine:
/// the SSH wire does not carry the seed.
struct SeededWhere;
#[async_trait]
impl Stage for SeededWhere {
    const NAME: &'static str = "gr144.seeded_where";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = true;
    const SEMANTICS: Option<blut_types::semantics::StageSemantics> =
        Some(blut_types::semantics::StageSemantics::new(
            blut_types::semantics::Determinism::Seeded,
            blut_types::semantics::Effect::Pure,
            blut_types::semantics::Partiality::Atomic,
        ));
    type Input = ();
    type Output = Note;
    type Args = TextArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &TextArgs) -> Result<Note, StageError> {
        Ok(Note(here(ctx, &args.text)))
    }
}

static WAIT_STARTED: AtomicBool = AtomicBool::new(false);
/// Set when a [`Wait`] saw its cancel and returned, rather than being dropped.
static WAIT_STOPPED: AtomicBool = AtomicBool::new(false);

/// Waits until cancelled.
struct Wait;
#[async_trait]
impl Stage for Wait {
    const NAME: &'static str = "gr144.wait";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Note;
    type Args = TextArgs;
    async fn run(&self, ctx: &StageContext, _: (), _: &TextArgs) -> Result<Note, StageError> {
        WAIT_STARTED.store(true, Ordering::SeqCst);
        ctx.cancel.cancelled().await;
        WAIT_STOPPED.store(true, Ordering::SeqCst);
        Err(StageError::Cancelled)
    }
}

struct RouteCookbook;
impl Cookbook for RouteCookbook {
    fn name(&self) -> &'static str {
        "gr144-test"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[
            ("gr144.where", || Arc::new(Where)),
            ("gr144.append", || Arc::new(Append)),
            ("gr144.secret", || Arc::new(Secret)),
            ("gr144.wait", || Arc::new(Wait)),
            ("gr144.seeded_where", || Arc::new(SeededWhere)),
        ];
        S
    }
}

fn registry() -> Catalog {
    let mut reg = Catalog::new();
    reg.register(Box::new(RouteCookbook));
    reg
}

/// The remote host's admission: holds every node.
#[derive(Debug)]
struct AlwaysHold;

impl HostAdmission for AlwaysHold {
    fn name(&self) -> &str {
        "always-hold"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        HostVerdict::Hold(vec![ram_hold()])
    }
}

const ENV: [&str; 10] = [
    "BLUT_ADMISSION_DIR",
    "BLUT_BROKER_CONFIG",
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "LAMU_TRAIN_JOBS_DIR",
    "LAMU_TRAIN_DATA_DIR",
];

/// Holds TEST_ENV_LOCK and points every state directory at a temp dir; the
/// loopback "remote host" keeps its jobs under `remote-jobs`.
struct Sandbox {
    dir: tempfile::TempDir,
    prev: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let prev = ENV
            .iter()
            .map(|name| (*name, std::env::var_os(name)))
            .collect();
        for name in ENV {
            let value = match name {
                "BLUT_BROKER_CONFIG" => dir.path().join("absent-broker.toml"),
                other => dir.path().join(other.to_ascii_lowercase()),
            };
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(name, value) };
        }
        WAIT_STARTED.store(false, Ordering::SeqCst);
        WAIT_STOPPED.store(false, Ordering::SeqCst);
        Self {
            dir,
            prev,
            _lock: lock,
        }
    }

    /// A loopback host serving the route cookbook under `admission`.
    fn host(&self, admission: Option<Arc<dyn HostAdmission>>) -> LoopbackTransport {
        LoopbackTransport::new(
            registry(),
            ServeConfig {
                admission,
                broker: None,
                jobs_root: self.remote_jobs(),
                host: "loopback-host".into(),
                code_identity: crate::ssh::protocol::identity_hex(
                    crate::framework::code_identity::current_digest(),
                ),
                judge: crate::custody::gate::testing::RuleJudge::new(),
                tree_index: self.remote_jobs().with_extension("trees"),
            },
        )
    }

    fn remote_jobs(&self) -> PathBuf {
        self.dir.path().join("remote-jobs")
    }

    /// A fresh job directory whose name is the job id.
    fn job(&self, name: &str) -> PathBuf {
        let job = self.dir.path().join("jobs").join(name);
        std::fs::create_dir_all(&job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (name, value) in self.prev.drain(..) {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(name, v),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}

/// `[hosts.gpu] ssh = "gpu-box.lan", blut_bin = "/opt/blut"` over `transport`.
fn remote(transport: &LoopbackTransport) -> Arc<RemoteExecutor> {
    Arc::new(RemoteExecutor::named(
        Arc::new(transport.clone()),
        vec![(
            "gpu".to_string(),
            SshTarget::new("gpu-box.lan").with_blut_bin("/opt/blut"),
        )],
    ))
}

fn compile(
    nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
    edges: Vec<(NodeId, NodeId)>,
) -> CompiledPlan {
    CompiledPlan::from_erased_graph("gr144", serde_json::Value::Null, nodes, edges).unwrap()
}

fn text(text: &str) -> serde_json::Value {
    serde_json::json!({ "text": text })
}

/// A context for `job` with SSH hosts `remote`, launched with an Open
/// custody recorded in its directory (a remote host runs a node only for
/// an origin that names its record; these tests do not judge).
fn context(job: &Path, remote: Option<Arc<RemoteExecutor>>) -> ExecCtx {
    let job_id = job.file_name().unwrap().to_string_lossy().into_owned();
    let custody = crate::custody::gate::JudgedLaunch::judge_by(
        crate::custody::gate::testing::RuleJudge::new(),
        &job_id,
        job,
        &crate::tenant::Tenant::default(),
        crate::custody::LaunchInputs::default(),
        None,
        &[],
    );
    custody
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let mut ctx = ExecCtx::new(job.to_path_buf()).with_run_custody(custody.run_custody());
    ctx.dag_optimizer = None;
    ctx.remote = remote;
    ctx
}

/// `ctx` with its recorded custody tightened: Restricted from now on.
fn tightened(ctx: ExecCtx) -> ExecCtx {
    ctx.run_custody
        .as_ref()
        .expect("a recorded custody")
        .tighten(
            crate::custody::Cause::Node {
                node: "test".into(),
            },
            Vec::new(),
        )
        .unwrap();
    ctx
}

/// Run `plan` within [`BOUND`]; the result and the job's status lines.
async fn run(
    plan: CompiledPlan,
    ctx: ExecCtx,
) -> (Result<PlanResult, PlanError>, Vec<serde_json::Value>) {
    let job = ctx.job_dir.clone();
    let result = tokio::time::timeout(BOUND, execute_plan(plan, ctx))
        .await
        .expect("the plan ends");
    let body = std::fs::read_to_string(job.join("status.jsonl")).unwrap_or_default();
    let lines = body
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (result, lines)
}

fn of_kind<'a>(lines: &'a [serde_json::Value], kind: &str) -> Vec<&'a serde_json::Value> {
    lines.iter().filter(|line| line["kind"] == kind).collect()
}

fn final_note(result: &Result<PlanResult, PlanError>) -> String {
    let result = result.as_ref().expect("the plan succeeds");
    result
        .final_output
        .clone()
        .expect("an output")
        .into_typed::<Note>()
        .unwrap()
        .0
}

/// The `stage_failed` error of node `idx`.
fn failure(lines: &[serde_json::Value], idx: u64) -> String {
    of_kind(lines, "stage_failed")
        .into_iter()
        .find(|line| line["node_idx"] == idx)
        .and_then(|line| line["error"].as_str())
        .unwrap_or_default()
        .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ssh_node_runs_on_its_host_between_local_nodes() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);
    let job = sandbox.job("job-gr144-chain");
    let mut plan = compile(
        vec![
            (Arc::new(Where), text("a")),
            (Arc::new(Append), text("b")),
            (Arc::new(Append), text("c")),
        ],
        vec![(0, 1), (1, 2)],
    );
    plan.nodes[1].control.launch = Some(ssh(&["gpu"]));

    let (result, lines) = run(plan, context(&job, Some(remote(&transport)))).await;
    assert_eq!(
        final_note(&result),
        "a@job-gr144-chain+b@job-gr144-chain.n1+c@job-gr144-chain",
        "node 1 ran in its own job directory on the host, its input went there \
         and its output came back"
    );

    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed.len(), 1, "{placed:?}");
    assert_eq!(placed[0]["node_idx"], 1);
    assert_eq!(placed[0]["target"], "ssh");
    assert_eq!(placed[0]["host"], "gpu", "the configured name");
    let begins = of_kind(&lines, "stage_begin")
        .into_iter()
        .filter(|line| line["node_idx"] == 1)
        .count();
    assert_eq!(begins, 1, "the remote's own begin is not forwarded");
    assert!(
        of_kind(&lines, "stage_end")
            .iter()
            .any(|line| line["node_idx"] == 1),
        "the submitter reports the node's end"
    );

    let probe = vec![
        "/opt/blut".to_string(),
        "node-exec".to_string(),
        "--probe".to_string(),
    ];
    let exec = vec!["/opt/blut".to_string(), "node-exec".to_string()];
    assert_eq!(
        transport.spawned(),
        vec![
            ("gpu-box.lan".to_string(), probe),
            ("gpu-box.lan".to_string(), exec),
        ],
        "one probe, then the node"
    );
    assert!(
        sandbox
            .remote_jobs()
            .join("job-gr144-chain.n1")
            .join("status.jsonl")
            .is_file()
    );
    assert!(
        job.join("stages").join("1-gr144.append").is_dir(),
        "the output was promoted here"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_its_hosts_hold_fails_not_admitted_within_its_wait() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(Some(Arc::new(AlwaysHold)));
    let job = sandbox.job("job-gr144-held");
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let ctx = context(&job, Some(remote(&transport))).with_admission_wait(Some(Duration::ZERO));

    let (result, lines) = run(plan, ctx).await;
    let Err(PlanError::NotAdmitted { holds, .. }) = &result else {
        panic!("not admitted: {:?}", result.map(|r| r.n_stages));
    };
    assert_eq!(holds[0].kind, HoldKind::Host);
    assert_eq!(holds[0].host.as_deref(), Some("gpu"));
    assert_eq!(holds[0].rule, "free_ram");
    let held = of_kind(&lines, "stage_held");
    assert_eq!(held.len(), 1, "{lines:?}");
    assert_eq!(held[0]["hold"][0]["kind"], "host");
    assert_eq!(held[0]["hold"][0]["host"], "gpu");
    assert!(of_kind(&lines, "stage_placed").is_empty());
    let spawned = transport.spawned();
    assert!(
        spawned
            .iter()
            .all(|(_, argv)| argv.last().map(String::as_str) == Some("--probe")),
        "only probes: {spawned:?}"
    );
    assert!(!sandbox.remote_jobs().join("job-gr144-held.n0").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ssh_node_that_cannot_go_there_fails_and_auto_keeps_it_here() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);

    // No [hosts] at all.
    let job = sandbox.job("job-gr144-nohosts");
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let (result, lines) = run(plan, context(&job, None)).await;
    assert!(result.is_err());
    assert!(failure(&lines, 0).contains("no [hosts]"), "{lines:?}");

    // A name broker.toml does not configure.
    let job = sandbox.job("job-gr144-typo");
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu", "gpux"]));
    let (result, lines) = run(plan, context(&job, Some(remote(&transport)))).await;
    assert!(result.is_err());
    let error = failure(&lines, 0);
    assert!(
        error.contains("'gpux'") && error.contains("configured: gpu"),
        "{error}"
    );

    // Restricted data never leaves.
    let job = sandbox.job("job-gr144-secret");
    let mut plan = compile(vec![(Arc::new(Secret), text("s"))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let (result, lines) = run(plan, context(&job, Some(remote(&transport)))).await;
    assert!(result.is_err());
    assert!(failure(&lines, 0).contains("restricted data"), "{lines:?}");
    assert!(transport.spawned().is_empty(), "nothing was sent anywhere");

    // ... and under auto it runs here.
    let job = sandbox.job("job-gr144-secret-auto");
    let mut plan = compile(vec![(Arc::new(Secret), text("s"))], vec![]);
    plan.nodes[0].control.launch = Some(NodeLaunch::Auto);
    let (result, lines) = run(plan, context(&job, Some(remote(&transport)))).await;
    assert_eq!(final_note(&result), "s@job-gr144-secret-auto");
    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0]["target"], "local");
    assert!(transport.spawned().is_empty());
}

/// A launch whose custody the export boundary judged Restricted (its
/// arguments read clinical data, whatever its tenant) never sends a node to
/// an SSH host: placement asked only whether the tenant was restricted. A
/// context with no custody has the plan's arguments judged by the executor.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restricted_launch_custody_keeps_every_node_off_ssh_hosts() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);
    let plan = |recipe_args: serde_json::Value, launch: NodeLaunch| {
        let mut plan = CompiledPlan::from_erased_graph(
            "gr144",
            recipe_args,
            vec![(Arc::new(Where) as Arc<dyn StageDyn>, text("a"))],
            vec![],
        )
        .unwrap();
        plan.nodes[0].control.launch = Some(launch);
        plan
    };

    // An explicit host fails the node, naming the custody; nothing is sent.
    let job = sandbox.job("job-gr144-custody-ssh");
    let ctx = tightened(context(&job, Some(remote(&transport))));
    let (result, lines) = run(plan(serde_json::Value::Null, ssh(&["gpu"])), ctx).await;
    assert!(result.is_err(), "{lines:?}");
    let error = failure(&lines, 0);
    assert!(error.contains("launch custody is restricted"), "{error}");
    assert!(transport.spawned().is_empty(), "nothing was sent anywhere");

    // auto keeps it here.
    let job = sandbox.job("job-gr144-custody-auto");
    let ctx = tightened(context(&job, Some(remote(&transport))))
        .with_resource_limit(Resource::Cpu, 0)
        .with_deadline(Duration::from_secs(1));
    let (_, lines) = run(plan(serde_json::Value::Null, NodeLaunch::Auto), ctx).await;
    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed.len(), 1, "{lines:?}");
    assert_eq!(placed[0]["target"], "local");
    assert!(transport.spawned().is_empty(), "no host was asked");

    // No custody record (a library caller): Restricted, so the node stays
    // here whatever its arguments (O8).
    let job = sandbox.job("job-gr144-custody-judged");
    let mut ctx = context(&job, Some(remote(&transport)));
    ctx.run_custody = None;
    let (result, lines) = run(plan(serde_json::json!({ "lr": 1 }), ssh(&["gpu"])), ctx).await;
    assert!(result.is_err(), "{lines:?}");
    assert!(
        failure(&lines, 0).contains("launch custody is restricted"),
        "{lines:?}"
    );
    assert!(transport.spawned().is_empty(), "nothing was sent anywhere");

    // An Internal custody still places it on the host.
    let job = sandbox.job("job-gr144-custody-open");
    let (result, _) = run(
        plan(serde_json::Value::Null, ssh(&["gpu"])),
        context(&job, Some(remote(&transport))),
    )
    .await;
    assert_eq!(final_note(&result), "a@job-gr144-custody-open.n0");
}

/// Admits every node, and the first time it is asked tightens the custody
/// it holds: a job that tightens while a host takes its node (another
/// node's gate, a spawn).
#[derive(Debug)]
struct TightensOnFirstAsk(std::sync::Mutex<Option<Arc<crate::custody::gate::RunCustody>>>);

impl HostAdmission for TightensOnFirstAsk {
    fn name(&self) -> &str {
        "tightens"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        if let Some(custody) = self.0.lock().unwrap().take() {
            custody
                .tighten(
                    crate::custody::Cause::Node {
                        node: "elsewhere".into(),
                    },
                    Vec::new(),
                )
                .unwrap();
        }
        HostVerdict::Admit(HostLease::new("tightens"))
    }
}

/// Launch-review gap: placement captured the job's custody before a host
/// took the node, and the request was stamped with it, so a job that
/// tightened while its node was being placed still sent it, as Internal.
/// The node-start gate runs after placement, just before the node is
/// sent: a job no longer Open places the node again, which keeps it on
/// this machine (an explicit host fails it, naming the custody), and the
/// host got nothing but the probe.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_job_that_tightens_while_its_node_is_placed_sends_nothing() {
    let sandbox = Sandbox::new();
    let job = sandbox.job("job-gr144-tightens");
    let mut ctx = context(&job, None);
    let custody = ctx.run_custody.clone().expect("a recorded custody");
    let transport = sandbox.host(Some(Arc::new(TightensOnFirstAsk(std::sync::Mutex::new(
        Some(custody.clone()),
    )))));
    ctx.remote = Some(remote(&transport));
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));

    let (result, lines) = run(plan, ctx).await;
    assert!(!custody.is_open(), "the host's admission tightened it");
    assert!(result.is_err(), "{lines:?}");
    assert!(
        failure(&lines, 0).contains("launch custody is restricted"),
        "{lines:?}"
    );
    let spawned = transport.spawned();
    assert!(
        !spawned.is_empty()
            && spawned
                .iter()
                .all(|(_, argv)| argv.last().map(String::as_str) == Some("--probe")),
        "only the probe reached the host: {spawned:?}"
    );
    assert!(!sandbox.remote_jobs().join("job-gr144-tightens.n0").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_seeded_node_is_never_placed_on_an_ssh_host() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);
    let seeded = |launch: NodeLaunch| {
        let mut plan = compile(vec![(Arc::new(SeededWhere), text("s"))], vec![]).with_seed(5);
        assert_eq!(plan.seeds(), vec![(0, 5)]);
        plan.nodes[0].control.launch = Some(launch);
        plan
    };

    // An explicit host fails the node, naming the seed: the SSH run would
    // not carry it. Nothing is sent, not even a probe.
    let job = sandbox.job("job-gr144-seeded-ssh");
    let (result, lines) = run(
        seeded(ssh(&["gpu"])),
        context(&job, Some(remote(&transport))),
    )
    .await;
    assert!(result.is_err(), "{lines:?}");
    let error = failure(&lines, 0);
    assert!(
        error.contains("has launch ssh:gpu") && error.contains("it is seeded"),
        "{error}"
    );
    assert!(transport.spawned().is_empty(), "nothing was sent anywhere");

    // auto keeps it here even when this host has no CPU permit free, which
    // sends an unseeded node to the host that admits it
    // (`auto_runs_here_when_this_host_admits_and_on_a_host_when_it_does_not`):
    // it waits here for a permit until the plan's deadline.
    let job = sandbox.job("job-gr144-seeded-auto");
    let ctx = context(&job, Some(remote(&transport)))
        .with_resource_limit(Resource::Cpu, 0)
        .with_deadline(Duration::from_secs(1));
    let (result, lines) = run(seeded(NodeLaunch::Auto), ctx).await;
    assert!(result.is_err(), "it never had a permit here");
    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed.len(), 1, "{lines:?}");
    assert_eq!(placed[0]["target"], "local");
    assert!(transport.spawned().is_empty(), "no host was asked");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_runs_here_when_this_host_admits_and_on_a_host_when_it_does_not() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);

    let job = sandbox.job("job-gr144-auto-here");
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(NodeLaunch::Auto);
    let (result, lines) = run(plan, context(&job, Some(remote(&transport)))).await;
    assert_eq!(final_note(&result), "a@job-gr144-auto-here");
    assert_eq!(of_kind(&lines, "stage_placed")[0]["target"], "local");
    assert!(transport.spawned().is_empty(), "no host was asked");

    // No CPU permit is free here, so the node goes to the host that admits it.
    let job = sandbox.job("job-gr144-auto-there");
    let mut plan = compile(vec![(Arc::new(Where), text("a"))], vec![]);
    plan.nodes[0].control.launch = Some(NodeLaunch::Auto);
    let ctx = context(&job, Some(remote(&transport))).with_resource_limit(Resource::Cpu, 0);
    let (result, lines) = run(plan, ctx).await;
    assert_eq!(final_note(&result), "a@job-gr144-auto-there.n0");
    let placed = of_kind(&lines, "stage_placed");
    assert_eq!(placed[0]["target"], "ssh");
    assert_eq!(placed[0]["host"], "gpu");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_the_plan_stops_the_remote_node() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);
    let job = sandbox.job("job-gr144-cancel");
    let mut plan = compile(vec![(Arc::new(Wait), text(""))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let ctx = context(&job, Some(remote(&transport)));
    let cancel = ctx.cancel.clone();
    let stopper = tokio::spawn(async move {
        let deadline = Instant::now() + BOUND;
        while !WAIT_STARTED.load(Ordering::SeqCst) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        cancel.cancel();
    });
    let (result, _lines) = run(plan, ctx).await;
    stopper.await.unwrap();
    assert!(
        WAIT_STARTED.load(Ordering::SeqCst),
        "the node ran on the host"
    );
    assert!(
        matches!(result, Err(PlanError::Cancelled)),
        "{:?}",
        result.map(|r| r.n_stages)
    );
}

/// Launch-review follow-up of L6: the withdrawal watcher was chosen by the
/// plan's launcher, so a node an SSH host ran while the plan's launcher was
/// local ran on there after its job stopped being Open. Its job's custody
/// is asked while it runs on the host: the node is stopped there and fails,
/// withdrawn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ssh_node_is_withdrawn_when_its_job_tightens_while_it_runs() {
    let sandbox = Sandbox::new();
    let transport = sandbox.host(None);
    let job = sandbox.job("job-gr144-withdrawn");
    let mut plan = compile(vec![(Arc::new(Wait), text(""))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let ctx = context(&job, Some(remote(&transport)));
    let custody = ctx.run_custody.clone().expect("a recorded custody");
    let tightens = custody.clone();
    let tightener = tokio::spawn(async move {
        let deadline = Instant::now() + BOUND;
        while !WAIT_STARTED.load(Ordering::SeqCst) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tightens
            .tighten(
                crate::custody::Cause::Node {
                    node: "another".into(),
                },
                Vec::new(),
            )
            .unwrap();
    });
    let (result, lines) = run(plan, ctx).await;
    tightener.await.unwrap();
    assert!(
        WAIT_STARTED.load(Ordering::SeqCst),
        "the node ran on the host"
    );
    assert!(!custody.is_open(), "its job tightened");
    assert!(result.is_err(), "{lines:?}");
    let error = failure(&lines, 0);
    assert!(
        error.contains("an SSH host runs it off this machine") && error.contains("withdrawn"),
        "{error}"
    );
    assert!(WAIT_STOPPED.load(Ordering::SeqCst), "the host stopped it");
}

// ── stopping a cancelled remote node ────────────────────────────────────

/// Each spawned child's argv and exit code, and every kill.
#[derive(Debug, Default)]
struct Watch {
    exits: Mutex<Vec<(Vec<String>, Option<i32>)>>,
    kills: AtomicUsize,
}

/// A transport that records what its children exit with and every kill.
#[derive(Debug)]
struct Watched {
    inner: LoopbackTransport,
    watch: Arc<Watch>,
}

impl Transport for Watched {
    fn spawn(&self, target: &SshTarget, argv: &[String]) -> anyhow::Result<Box<dyn RemoteChild>> {
        Ok(Box::new(WatchedChild {
            inner: self.inner.spawn(target, argv)?,
            argv: argv.to_vec(),
            watch: self.watch.clone(),
        }))
    }
}

struct WatchedChild {
    inner: Box<dyn RemoteChild>,
    argv: Vec<String>,
    watch: Arc<Watch>,
}

#[async_trait]
impl RemoteChild for WatchedChild {
    fn stdin(&mut self) -> Option<ChildStdin> {
        self.inner.stdin()
    }
    fn stdout(&mut self) -> Option<ChildOutput> {
        self.inner.stdout()
    }
    fn stderr(&mut self) -> Option<ChildOutput> {
        self.inner.stderr()
    }
    fn kill(&mut self) -> std::io::Result<()> {
        self.watch.kills.fetch_add(1, Ordering::SeqCst);
        self.inner.kill()
    }
    async fn wait(&mut self) -> std::io::Result<Option<i32>> {
        let code = self.inner.wait().await?;
        self.watch
            .exits
            .lock()
            .unwrap()
            .push((self.argv.clone(), code));
        Ok(code)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancelled_remote_node_stops_on_its_own_before_any_kill() {
    let sandbox = Sandbox::new();
    let watch = Arc::new(Watch::default());
    let transport = Watched {
        inner: sandbox.host(None),
        watch: watch.clone(),
    };
    let remote = Arc::new(RemoteExecutor::named(
        Arc::new(transport),
        vec![(
            "gpu".to_string(),
            SshTarget::new("gpu-box.lan").with_blut_bin("/opt/blut"),
        )],
    ));
    let job = sandbox.job("job-gr144-stop");
    let mut plan = compile(vec![(Arc::new(Wait), text(""))], vec![]);
    plan.nodes[0].control.launch = Some(ssh(&["gpu"]));
    let ctx = context(&job, Some(remote));
    let cancel = ctx.cancel.clone();
    let stopper = tokio::spawn(async move {
        let deadline = Instant::now() + BOUND;
        while !WAIT_STARTED.load(Ordering::SeqCst) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        cancel.cancel();
    });
    let (result, _lines) = run(plan, ctx).await;
    stopper.await.unwrap();
    assert!(
        matches!(result, Err(PlanError::Cancelled)),
        "{:?}",
        result.map(|r| r.n_stages)
    );
    // The closed input cancelled the node there: the stage returned and
    // node-exec answered and exited on its own, so nothing was killed.
    assert!(
        WAIT_STOPPED.load(Ordering::SeqCst),
        "the remote stage stopped"
    );
    assert_eq!(watch.kills.load(Ordering::SeqCst), 0, "no kill");
    let exits = watch.exits.lock().unwrap().clone();
    let node = exits
        .iter()
        .find(|(argv, _)| argv.last().map(String::as_str) == Some("node-exec"))
        .expect("the node's session exited");
    assert_eq!(node.1, Some(1), "node-exec exits 1 after its error");
    assert_ne!(node.1, Some(KILLED));
}

/// A remote that never answers, ignores its input closing and exits only
/// when killed.
#[derive(Debug, Default)]
struct Deaf {
    kills: Arc<AtomicUsize>,
    /// Whether the input had closed when the (first) kill came.
    closed_before_kill: Arc<AtomicBool>,
}

impl Transport for Deaf {
    fn spawn(&self, _: &SshTarget, _: &[String]) -> anyhow::Result<Box<dyn RemoteChild>> {
        let (client_in, mut server_in) = tokio::io::duplex(1 << 16);
        let (server_out, client_out) = tokio::io::duplex(1 << 16);
        let closed = Arc::new(AtomicBool::new(false));
        let seen = closed.clone();
        tokio::spawn(async move {
            let _ = tokio::io::copy(&mut server_in, &mut tokio::io::sink()).await;
            seen.store(true, Ordering::SeqCst);
        });
        Ok(Box::new(DeafChild {
            stdin: Some(Box::new(client_in)),
            stdout: Some(Box::new(client_out)),
            _out: server_out,
            closed,
            killed: CancellationToken::new(),
            kills: self.kills.clone(),
            closed_before_kill: self.closed_before_kill.clone(),
        }))
    }
}

struct DeafChild {
    stdin: Option<ChildStdin>,
    stdout: Option<ChildOutput>,
    /// Held open: the remote never ends its output on its own.
    _out: tokio::io::DuplexStream,
    closed: Arc<AtomicBool>,
    killed: CancellationToken,
    kills: Arc<AtomicUsize>,
    closed_before_kill: Arc<AtomicBool>,
}

#[async_trait]
impl RemoteChild for DeafChild {
    fn stdin(&mut self) -> Option<ChildStdin> {
        self.stdin.take()
    }
    fn stdout(&mut self) -> Option<ChildOutput> {
        self.stdout.take()
    }
    fn stderr(&mut self) -> Option<ChildOutput> {
        None
    }
    fn kill(&mut self) -> std::io::Result<()> {
        if self.kills.fetch_add(1, Ordering::SeqCst) == 0 {
            self.closed_before_kill
                .store(self.closed.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        self.killed.cancel();
        Ok(())
    }
    async fn wait(&mut self) -> std::io::Result<Option<i32>> {
        self.killed.cancelled().await;
        Ok(Some(KILLED))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_remote_that_ignores_its_closed_input_is_killed_after_the_grace() {
    let deaf = Deaf::default();
    let kills = deaf.kills.clone();
    let closed_before_kill = deaf.closed_before_kill.clone();
    let grace = Duration::from_millis(300);
    let remote = RemoteExecutor::new(
        Arc::new(deaf),
        vec![SshTarget::new("gpu-box.lan").with_blut_bin("/opt/blut")],
    )
    .with_stop_grace(grace);
    let (status, _lifecycle) = StatusHub::new();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let started = Instant::now();
    let err = tokio::time::timeout(
        BOUND,
        remote.run(
            &remote.targets()[0].clone(),
            &NodeExecRequest::new("job-gr144-deaf", 0, "gr144.wait", text(""))
                .with_custody(crate::tenant::Tenant::default(), DataClass::Internal),
            &status,
            &cancel,
        ),
    )
    .await
    .expect("a deaf remote does not hang the cancel")
    .unwrap_err();
    assert!(matches!(err, RemoteExecError::Cancelled { .. }), "{err:?}");
    assert_eq!(kills.load(Ordering::SeqCst), 1, "killed once");
    assert!(
        closed_before_kill.load(Ordering::SeqCst),
        "its input closed before the kill"
    );
    assert!(
        started.elapsed() >= grace,
        "killed only after the grace: {:?}",
        started.elapsed()
    );
}
