// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Computer page's answers as they leave (docs/EXPORT_BOUNDARY.md §7.1,
//! §8): `GET /api/host/presence` and `POST /api/host/presence` are an export
//! route, so what they serve is a cloud value, built here from the typed
//! [`view`](super::view) the CLI's answer was read into, on the boundary.
//! Every server that a client on another machine may reach serves these, and
//! so does every other server to anyone but its launch token (a store
//! token, a request a proxy forwarded); the launch token on a server only
//! this machine reaches gets the local view instead (`local`, O18).
//!
//! - A GPU job leaves only when the boundary admits its job: its id as an
//!   [`Open`] job, its numbers drawn from its admitted row. A job it
//!   withholds is left out, and nothing counts it.
//! - The host's own readings and settings (its presence, the override, the
//!   release mode in force, the profiles, the caps, the drain and grace
//!   limits, a change's answer) leave as numbers of a row admitted for the
//!   `default` tenant, the one every change of the page acts in
//!   (`rbac::enforce` with `Tenant::default()`): the boundary admits no row
//!   about nothing.
//! - A state, a release mode and a source leave as a [`Word`] of the code; a
//!   profile, trigger, class, node or cap name only as a [`Name`] of the
//!   [`Ident`] grammar (no space, no path, no id-shaped part), else not at
//!   all.
//! - Free text never leaves: the presence's, a trigger's and the rule's
//!   `why`, the override's `by` and `reason`, a profile's `summary`, and a
//!   cap whose value is text that is not such a name. A job's release fallback leaves
//!   as the engine's one fixed reason, or as fixed text.

use std::collections::BTreeMap;

use blut::export::token::{self, Open};
use blut::export::{Admissible, ExportBoundary, Subject};
use blut_types::cloud::{Ident, Measure, Name, Number, Template, Word};
use blut_types::word;
use serde::Serialize;

use super::view::{
    Action, CapValue, Changed, Checkpoint, GpuJob, GpuJobState, Gpus, InForce, Node, OverrideView,
    Presence, PresenceView, ProfileView, Release, RuleView, Scalar, Trigger,
};

/// The tenant every change of the Computer page acts in.
const DEFAULT_TENANT: &str = "default";

/// The one reason the engine gives for a release it cannot do as asked
/// (`broker::preempt::NO_DRAIN`).
const NO_DRAIN: &str =
    "the node does not declare drain = true, so it cannot stop at its next checkpoint";

/// A reading or setting of this host's: admitted for [`DEFAULT_TENANT`].
struct Host<T>(T);

impl<T> Admissible for Host<T> {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Tenant(DEFAULT_TENANT)]
    }
}

/// A GPU job's row: admitted for its job.
struct JobRow(GpuJob);

impl Admissible for JobRow {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(self.0.job.as_str())]
    }
}

/// A value of a GPU job's (one device of its lease): admitted for its job.
struct OfJob<T> {
    job: String,
    value: T,
}

impl<T> Admissible for OfJob<T> {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(&self.job)]
    }
}

type R<T> = blut::error::Result<T>;

/// `value` as a number of the host's, when the boundary admits it.
fn host<T: Number>(b: &ExportBoundary<'_>, value: T) -> R<Option<Measure<T>>> {
    Ok(b.admit(Host(value))?
        .map(|row| row.measure(|r: &Host<T>| r.0)))
}

/// [`host`] of a value that may be absent.
fn host_opt<T: Number>(b: &ExportBoundary<'_>, value: Option<T>) -> R<Option<Measure<T>>> {
    match value {
        Some(value) => host(b, value),
        None => Ok(None),
    }
}

/// `text` as a name of the [`Ident`] grammar, or nothing.
fn name(text: &str) -> Option<Name<Ident>> {
    Name::parse(text)
}

fn presence(p: Presence) -> Word {
    match p {
        Presence::Present => word!("present"),
        Presence::Away => word!("away"),
        Presence::Unknown => word!("unknown"),
        Presence::Other => word!("other"),
    }
}

fn job_state(s: GpuJobState) -> Word {
    match s {
        GpuJobState::Running => word!("running"),
        GpuJobState::Draining => word!("draining"),
        GpuJobState::Stopping => word!("stopping"),
        GpuJobState::WaitingForGpu => word!("waiting_for_gpu"),
        GpuJobState::Resuming => word!("resuming"),
        GpuJobState::Other => word!("other"),
    }
}

fn release(r: Release) -> Word {
    match r {
        Release::NextCheckpoint => word!("next-checkpoint"),
        Release::Graceful => word!("graceful"),
        Release::Now => word!("now"),
        Release::Other => word!("other"),
    }
}

/// Where the presence in force came from.
fn presence_source(text: &str) -> Option<Word> {
    Some(match text {
        "live" => word!("live"),
        "override" => word!("override"),
        "seam" => word!("seam"),
        _ => return None,
    })
}

/// Where the release mode in force came from.
fn release_source(text: &str) -> Option<Word> {
    Some(match text {
        "override" => word!("override"),
        "request" => word!("request"),
        "trigger" => word!("trigger"),
        "profile" => word!("profile"),
        "default" => word!("default"),
        "config" => word!("config"),
        _ => return None,
    })
}

fn schema(text: &str) -> Word {
    match text {
        "blut.presence-show/v2" => word!("blut.presence-show/v2"),
        "blut.presence/v2" => word!("blut.presence/v2"),
        // `view::ShowSchema` reads no other.
        _ => word!("blut.presence-show/v1"),
    }
}

/// The rule that chose the profile in force (docs/PARTICIPATION.md P16):
/// which rule, the mode and where it came from, whether new starts are
/// paused, and the window's name when it is one. Its `why` is free text
/// and stays.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct RuleCloud {
    by: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode_source: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    paused: Option<Measure<bool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    window: Option<Name<Ident>>,
}

/// Which rule chose the profile.
fn rule_by(text: &str) -> Option<Word> {
    Some(match text {
        "override" => word!("override"),
        "window" => word!("window"),
        "mode" => word!("mode"),
        "trigger" => word!("trigger"),
        "detection" => word!("detection"),
        _ => return None,
    })
}

/// The participation mode in force.
fn mode_word(text: &str) -> Option<Word> {
    Some(match text {
        "auto" => word!("auto"),
        "responsive" => word!("responsive"),
        "background" => word!("background"),
        _ => return None,
    })
}

/// Where the mode in force came from.
fn mode_source(text: &str) -> Option<Word> {
    Some(match text {
        "set" => word!("set"),
        "broker.toml" => word!("broker.toml"),
        _ => return None,
    })
}

fn rule(b: &ExportBoundary<'_>, r: RuleView) -> R<Option<RuleCloud>> {
    let Some(by) = rule_by(r.by.as_str()) else {
        return Ok(None);
    };
    Ok(Some(RuleCloud {
        by,
        mode: r.mode.as_ref().and_then(|m| mode_word(m.as_str())),
        mode_source: r.mode_source.as_ref().and_then(|m| mode_source(m.as_str())),
        paused: host(b, r.paused)?,
        window: r.window.as_ref().and_then(|w| name(w.as_str())),
    }))
}

/// The trigger in force: its name and the profile it selects, when both
/// are names.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct TriggerCloud {
    trigger: Name<Ident>,
    profile: Name<Ident>,
    #[serde(skip_serializing_if = "Option::is_none")]
    since_unix_ms: Option<Measure<u64>>,
}

/// The override in force, without who set it or why.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct OverrideCloud {
    state: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    since_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    until_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<Name<Ident>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<Word>,
}

/// The release mode in force and where it came from.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct InForceCloud {
    mode: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<Word>,
}

/// One profile: its name, whether it caps the GPU, the release it asks for.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct ProfileCloud {
    name: Name<Ident>,
    #[serde(skip_serializing_if = "Option::is_none")]
    caps_gpu: Option<Measure<bool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<Word>,
}

/// One value of the caps applied.
#[derive(Serialize, blut_types::cloud::Classified)]
#[serde(untagged)]
pub enum ScalarCloud {
    Null,
    Bool(Measure<bool>),
    Num(Measure<f64>),
    Name(Name<Ident>),
    List(Vec<Name<Ident>>),
}

/// A value of the caps map: a scalar, or a class's own caps.
#[derive(Serialize, blut_types::cloud::Classified)]
#[serde(untagged)]
pub enum CapCloud {
    Scalar(ScalarCloud),
    Map(BTreeMap<Name<Ident>, ScalarCloud>),
}

/// The last checkpoint a job reported: numbers only.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct CheckpointCloud {
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_checkpoint_step: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_checkpoint_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_checkpoint_step: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_checkpoint_eta_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    updated_unix_ms: Option<Measure<u64>>,
}

/// Which node of a job holds the GPU.
#[derive(Serialize, blut_types::cloud::Classified)]
#[serde(untagged)]
pub enum NodeCloud {
    Index(Measure<u64>),
    Name(Name<Ident>),
}

/// The GPUs a lease holds.
#[derive(Serialize, blut_types::cloud::Classified)]
#[serde(untagged)]
pub enum GpusCloud {
    Count(Measure<u64>),
    Devices(Vec<Measure<u64>>),
}

/// One GPU job the boundary admits.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct GpuJobCloud {
    job: Open<token::Job>,
    #[serde(skip_serializing_if = "Option::is_none")]
    node: Option<NodeCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpus: Option<GpusCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    class: Option<Name<Ident>>,
    preemptible: Measure<bool>,
    drain: Measure<bool>,
    state: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release_requested_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release_asked: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release_fallback: Option<Template>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release_deadline_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint: Option<CheckpointCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lose_if_now_secs: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next_checkpoint_in_secs: Option<Measure<i64>>,
}

/// `GET /api/host/presence`, as it leaves. Every field but `schema`,
/// `configured`, `now_unix_ms`, `profiles` and `gpu_jobs` is absent when
/// presence is off, or when what it would hold may not leave.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct PresenceCloud {
    schema: Word,
    configured: Measure<bool>,
    now_unix_ms: Measure<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    since_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<Name<Ident>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    override_until_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trigger: Option<TriggerCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<RuleCloud>,
    #[serde(rename = "override", skip_serializing_if = "Option::is_none")]
    overridden: Option<OverrideCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<InForceCloud>,
    profiles: Vec<ProfileCloud>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drain_max_secs: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preempt_grace_secs: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    caps: Option<BTreeMap<Name<Ident>, CapCloud>>,
    gpu_jobs: Vec<GpuJobCloud>,
}

/// The answer of a change, as it leaves.
#[derive(Serialize, blut_types::cloud::Classified)]
pub struct ChangedCloud {
    ok: Measure<bool>,
    action: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    until_unix_ms: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    release: Option<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleared: Option<Measure<bool>>,
}

impl PresenceCloud {
    /// `view`, read at `now_unix_ms`, as it may leave; `None` when the
    /// boundary admits nothing of the host.
    pub fn of(b: &ExportBoundary<'_>, view: PresenceView, now_unix_ms: u64) -> R<Option<Self>> {
        let (Some(configured), Some(now_unix_ms)) =
            (host(b, view.configured)?, host(b, now_unix_ms)?)
        else {
            return Ok(None);
        };
        let mut gpu_jobs = Vec::new();
        for job in view.gpu_jobs.0 {
            if let Some(job) = gpu_job(b, job)? {
                gpu_jobs.push(job);
            }
        }
        let mut profiles = Vec::new();
        for p in view.profiles.0 {
            if let Some(p) = profile(b, p)? {
                profiles.push(p);
            }
        }
        Ok(Some(Self {
            schema: schema(view.schema.as_str()),
            configured,
            now_unix_ms,
            state: view.state.map(presence),
            source: view
                .source
                .as_ref()
                .and_then(|s| presence_source(s.as_str())),
            since_unix_ms: host_opt(b, view.since_unix_ms)?,
            profile: view.profile.as_ref().and_then(|p| name(p.as_str())),
            override_until_unix_ms: host_opt(b, view.override_until_unix_ms)?,
            trigger: match view.trigger {
                Some(t) => trigger(b, t)?,
                None => None,
            },
            rule: match view.rule {
                Some(r) => rule(b, r)?,
                None => None,
            },
            overridden: match view.overridden {
                Some(o) => Some(overridden(b, o)?),
                None => None,
            },
            release: view.release.map(in_force),
            profiles,
            drain_max_secs: host_opt(b, view.drain_max_secs)?,
            preempt_grace_secs: host_opt(b, view.preempt_grace_secs)?,
            caps: match view.caps {
                Some(caps) => Some(caps_of(b, caps.0)?),
                None => None,
            },
            gpu_jobs,
        }))
    }
}

fn trigger(b: &ExportBoundary<'_>, t: Trigger) -> R<Option<TriggerCloud>> {
    let (Some(trigger), Some(profile)) = (name(t.trigger.as_str()), name(t.profile.as_str()))
    else {
        return Ok(None);
    };
    Ok(Some(TriggerCloud {
        trigger,
        profile,
        since_unix_ms: host_opt(b, t.since_unix_ms)?,
    }))
}

fn overridden(b: &ExportBoundary<'_>, o: OverrideView) -> R<OverrideCloud> {
    Ok(OverrideCloud {
        state: presence(o.state),
        since_unix_ms: host_opt(b, o.since_unix_ms)?,
        until_unix_ms: host_opt(b, o.until_unix_ms)?,
        profile: o.profile.as_ref().and_then(|p| name(p.as_str())),
        release: o.release.map(release),
    })
}

fn in_force(r: InForce) -> InForceCloud {
    InForceCloud {
        mode: release(r.mode),
        source: r.source.as_ref().and_then(|s| release_source(s.as_str())),
    }
}

fn profile(b: &ExportBoundary<'_>, p: ProfileView) -> R<Option<ProfileCloud>> {
    let Some(name) = name(p.name.as_str()) else {
        return Ok(None);
    };
    Ok(Some(ProfileCloud {
        name,
        caps_gpu: host_opt(b, p.caps_gpu)?,
        release: p.release.map(release),
    }))
}

/// A scalar of the caps, or `None` when it may not leave.
fn scalar(b: &ExportBoundary<'_>, s: Scalar) -> R<Option<ScalarCloud>> {
    Ok(match s {
        Scalar::Null => Some(ScalarCloud::Null),
        Scalar::Bool(v) => host(b, v)?.map(ScalarCloud::Bool),
        Scalar::Num(n) => host(b, n.get())?.map(ScalarCloud::Num),
        Scalar::Text(t) => name(t.as_str()).map(ScalarCloud::Name),
        Scalar::List(list) => {
            let names: Option<Vec<_>> = list.0.iter().map(|t| name(t.as_str())).collect();
            names.map(ScalarCloud::List)
        }
    })
}

/// The caps applied: each entry whose key is a name and whose value may
/// leave.
fn caps_of(
    b: &ExportBoundary<'_>,
    caps: BTreeMap<super::view::Key, CapValue>,
) -> R<BTreeMap<Name<Ident>, CapCloud>> {
    let mut out = BTreeMap::new();
    for (key, value) in caps {
        let Some(key) = name(key.as_str()) else {
            continue;
        };
        let value = match value {
            CapValue::Scalar(s) => scalar(b, s)?.map(CapCloud::Scalar),
            CapValue::Map(map) => {
                let mut inner = BTreeMap::new();
                for (k, s) in map.0 {
                    if let (Some(k), Some(s)) = (name(k.as_str()), scalar(b, s)?) {
                        inner.insert(k, s);
                    }
                }
                Some(CapCloud::Map(inner))
            }
        };
        if let Some(value) = value {
            out.insert(key, value);
        }
    }
    Ok(out)
}

/// The job's release fallback as fixed text: the engine's one reason, or
/// text that names nothing of what it said.
fn fallback(text: &str) -> Template {
    if text == NO_DRAIN {
        blut_types::template!(
            "the node does not declare drain = true, so it cannot stop at its next checkpoint"
        )
    } else {
        blut_types::template!("it cannot release the GPU as asked")
    }
}

/// `job` as it may leave, or `None` when the boundary withholds its job.
fn gpu_job(b: &ExportBoundary<'_>, job: GpuJob) -> R<Option<GpuJobCloud>> {
    let Some(id) = b.admit_job(job.job.as_str())? else {
        return Ok(None);
    };
    let id_text = job.job.as_str().to_string();
    let devices = match &job.gpus {
        Some(Gpus::Devices(list)) => Some(list.0.clone()),
        _ => None,
    };
    let Some(row) = b.admit(JobRow(job))? else {
        return Ok(None);
    };
    let j = &row.row().0;
    let opt_u64 = |has: bool, of: fn(&JobRow) -> u64| has.then(|| row.measure(of));
    let node = match &j.node {
        Some(Node::Index(_)) => Some(NodeCloud::Index(row.measure(|r: &JobRow| match r.0.node {
            Some(Node::Index(i)) => i,
            _ => 0,
        }))),
        Some(Node::Name(n)) => name(n.as_str()).map(NodeCloud::Name),
        None => None,
    };
    let gpus = match (&j.gpus, devices) {
        (Some(Gpus::Count(_)), _) => {
            Some(GpusCloud::Count(row.measure(|r: &JobRow| match r.0.gpus {
                Some(Gpus::Count(n)) => n,
                _ => 0,
            })))
        }
        (Some(Gpus::Devices(_)), Some(devices)) => {
            let mut shown = Vec::new();
            for device in devices {
                if let Some(d) = b.admit(OfJob {
                    job: id_text.clone(),
                    value: device,
                })? {
                    shown.push(d.measure(|r: &OfJob<u64>| r.value));
                }
            }
            Some(GpusCloud::Devices(shown))
        }
        _ => None,
    };
    let checkpoint = j.checkpoint.as_ref().map(|c| checkpoint(&row, c));
    Ok(Some(GpuJobCloud {
        job: id,
        node,
        gpus,
        class: j.class.as_ref().and_then(|c| name(c.as_str())),
        preemptible: row.measure(|r: &JobRow| r.0.preemptible),
        drain: row.measure(|r: &JobRow| r.0.drain),
        state: job_state(j.state),
        release: j.release.map(release),
        release_requested_unix_ms: opt_u64(j.release_requested_unix_ms.is_some(), |r| {
            r.0.release_requested_unix_ms.unwrap_or_default()
        }),
        release_asked: j.release_asked.map(release),
        release_fallback: j.release_fallback.as_ref().map(|t| fallback(t.as_str())),
        release_deadline_unix_ms: opt_u64(j.release_deadline_unix_ms.is_some(), |r| {
            r.0.release_deadline_unix_ms.unwrap_or_default()
        }),
        checkpoint,
        lose_if_now_secs: opt_u64(j.lose_if_now_secs.is_some(), |r| {
            r.0.lose_if_now_secs.unwrap_or_default()
        }),
        next_checkpoint_in_secs: j
            .next_checkpoint_in_secs
            .map(|_| row.measure(|r: &JobRow| r.0.next_checkpoint_in_secs.unwrap_or_default())),
    }))
}

/// A job's checkpoint, drawn from its admitted row.
fn checkpoint(row: &token::Admitted<JobRow>, c: &Checkpoint) -> CheckpointCloud {
    fn cp(r: &JobRow) -> &Checkpoint {
        r.0.checkpoint
            .as_ref()
            .expect("drawn only from a row with a checkpoint")
    }
    let m = |has: Option<u64>, of: fn(&JobRow) -> u64| has.map(|_| row.measure(of));
    CheckpointCloud {
        step: m(c.step, |r| cp(r).step.unwrap_or_default()),
        last_checkpoint_step: m(c.last_checkpoint_step, |r| {
            cp(r).last_checkpoint_step.unwrap_or_default()
        }),
        last_checkpoint_unix_ms: m(c.last_checkpoint_unix_ms, |r| {
            cp(r).last_checkpoint_unix_ms.unwrap_or_default()
        }),
        next_checkpoint_step: m(c.next_checkpoint_step, |r| {
            cp(r).next_checkpoint_step.unwrap_or_default()
        }),
        next_checkpoint_eta_unix_ms: m(c.next_checkpoint_eta_unix_ms, |r| {
            cp(r).next_checkpoint_eta_unix_ms.unwrap_or_default()
        }),
        updated_unix_ms: m(c.updated_unix_ms, |r| {
            cp(r).updated_unix_ms.unwrap_or_default()
        }),
    }
}

impl ChangedCloud {
    /// `changed` as it leaves; `None` when the boundary admits nothing of
    /// the host.
    pub fn of(b: &ExportBoundary<'_>, changed: Changed) -> R<Option<Self>> {
        let Some(ok) = host(b, changed.ok)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            ok,
            action: match changed.action {
                Action::Take => word!("take"),
                Action::GiveBack => word!("give-back"),
                Action::Automatic => word!("automatic"),
            },
            state: changed.state.map(presence),
            until_unix_ms: host_opt(b, changed.until_unix_ms)?,
            release: changed.release.map(release),
            cleared: host_opt(b, changed.cleared)?,
        }))
    }
}
