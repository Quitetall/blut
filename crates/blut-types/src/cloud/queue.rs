// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host queue as an export shows it (docs/EXPORT_BOUNDARY.md §7.4, §8):
//! [`QueueCloud`], drawn from rows of the queue snapshot the boundary
//! admitted.
//!
//! - A job leaves as its admitted id, its class and state, its submission
//!   time and its nodes: never its name, its project, its nodes' labels or
//!   its tickets' tags.
//! - A node leaves as its index, its stage when the [`Stages`] vocabulary
//!   holds the name, its state, its typed holds, its own numbers (elapsed,
//!   needs, observed use) and its rank among the waiting nodes shown.
//! - A hold leaves as `{kind, resource, current, cmp, limit, unit}`, never
//!   its rule or reason text. A number leaves only when the hold's maker
//!   stated it is this host's own ([`HoldNumbers`], AL-W1): its reading
//!   for a probe of the whole host (free memory, load), and its limit for
//!   such a rule's. A capacity or presence cap is the host's configuration,
//!   but beside the use of the jobs shown it counts the use of the jobs
//!   withheld, so it does not leave (R2.7). A reading that sums live
//!   leases, a fair share, a count of processes or of queued work, one
//!   process's use and a command's output count other jobs, and a hold
//!   that states nothing (an older writer's) shows neither number. A hold
//!   another host took (a `host` hold, relabelled, or a p2p worker's, which
//!   keeps its kind) shows neither, whatever it states (AL-W2). A
//!   dependency hold names the job it waits for only as an admitted id;
//!   otherwise it reads [`Template::EARLIER_JOB`].
//! - A pool leaves as its configured name and `used`, the slots granted to
//!   the nodes of the jobs shown (O6). Its capacity does not leave: beside
//!   `used` and a pool hold it counts the slots withheld jobs hold (R2.7).
//!   Nor does a pool hold name its pool: a shown node held for a pool whose
//!   `used` is 0 would say that withheld jobs hold it (EMIT-5).
//!
//! Nothing counts what was left out: no partial flag, no withheld count, no
//! rank that counts a node not shown, and no estimate. A finish time is
//! simulated over every live job and a duration is drawn from every past
//! run of the workload, withheld ones included, so neither leaves.
//!
//! Every number is drawn from an [`Admitted`] row through a function
//! pointer, so the caller admits each job, node, hold and grant (its
//! subject is the job) and the types here draw from those rows only. The
//! row types are the caller's: they implement [`JobRow`], [`NodeRow`],
//! [`HoldRow`] and [`GrantRow`].

use std::collections::BTreeSet;

use serde::Serialize;

use super::classes::{Admitted, AdmittedJob, Agg, Label, Measure, Template, Vocabulary, Word};
use crate::admission::{HoldKind, HoldNumbers, HoldReason};
use crate::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode};

/// The schema word of [`QueueCloud`].
pub const SCHEMA: Word = crate::word!("blut.queue-cloud/v1");

/// A queue job's row: admitted for the job it is.
pub trait JobRow {
    /// The job.
    fn job(&self) -> &QueueJob;
}

/// A node's row: admitted for the node's job.
pub trait NodeRow {
    /// The node.
    fn node(&self) -> &QueueNode;
}

/// A hold's row: admitted for the held node's job.
pub trait HoldRow {
    /// The hold.
    fn hold(&self) -> &HoldReason;
}

/// The slots one node of a shown job holds in one pool: admitted for that
/// job.
pub trait GrantRow {
    /// The slots granted.
    fn slots(&self) -> u32;
}

/// The stage names a queue or a status line may show: a [`Vocabulary`] the
/// caller builds from the stage catalog.
#[derive(Clone, Debug, Default)]
pub struct Stages(BTreeSet<String>);

impl Stages {
    /// The catalog's stage names `names`.
    pub fn of(names: impl IntoIterator<Item = String>) -> Self {
        Self(names.into_iter().collect())
    }
}

impl Vocabulary for Stages {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

/// The pools this host's broker configuration declares.
#[derive(Clone, Debug, Default)]
pub struct Pools(BTreeSet<String>);

impl Pools {
    /// The configured pools `names`.
    pub fn of(names: impl IntoIterator<Item = String>) -> Self {
        Self(names.into_iter().collect())
    }
}

impl Vocabulary for Pools {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

/// The resources a hold may name: the words the engine's admission layers
/// read, and the configured pools. A rule's own metric key (a disk path, a
/// command line, a process list) is none of these, so it never leaves.
#[derive(Clone, Debug, Default)]
pub struct Resources(Pools);

impl Resources {
    /// The engine's own resource words.
    pub const ENGINE: &'static [&'static str] = &[
        "cpu", "ram", "memory", "gpu", "vram", "load", "queue", "job", "host", "presence",
    ];

    /// The engine's words and the configured `pools`.
    pub fn with_pools(pools: Pools) -> Self {
        Self(pools)
    }
}

impl Vocabulary for Resources {
    fn contains(&self, word: &str) -> bool {
        Self::ENGINE.contains(&word) || self.0.contains(word)
    }
}

/// The host queue, as an export shows it.
#[derive(Debug, Serialize, crate::cloud::Classified)]
#[serde(bound(serialize = "J: Serialize"))]
pub struct QueueCloud<J: AdmittedJob> {
    /// Always [`SCHEMA`].
    pub schema: Word,
    /// The jobs shown, in queue order.
    pub jobs: Vec<CloudJob<J>>,
    /// The configured pools.
    pub pools: Vec<CloudPool>,
}

impl<J: AdmittedJob> QueueCloud<J> {
    /// The queue of `jobs` and `pools`.
    pub fn new(jobs: Vec<CloudJob<J>>, pools: Vec<CloudPool>) -> Self {
        Self {
            schema: SCHEMA,
            jobs,
            pools,
        }
    }
}

/// One job shown.
#[derive(Debug, Serialize, crate::cloud::Classified)]
#[serde(bound(serialize = "J: Serialize"))]
pub struct CloudJob<J: AdmittedJob> {
    /// The job, admitted.
    pub job: J,
    /// Its queue class.
    pub class: Word,
    /// Its state.
    pub state: Word,
    /// When it was submitted (unix ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submitted_unix_ms: Option<Measure<u64>>,
    /// Its nodes.
    pub nodes: Vec<CloudNode<J>>,
}

impl<J: AdmittedJob> CloudJob<J> {
    /// The job `job` of the admitted `row`, with its `nodes`.
    pub fn of<R: JobRow>(job: J, row: &Admitted<R>, nodes: Vec<CloudNode<J>>) -> Self {
        let j = row.row().job();
        Self {
            job,
            class: class_word(j.class),
            state: job_state_word(j.state),
            submitted_unix_ms: j.submitted_unix_ms.map(|_| row.measure(submitted::<R>)),
            nodes,
        }
    }
}

/// One node of a job shown.
#[derive(Debug, Serialize, crate::cloud::Classified)]
#[serde(bound(serialize = "J: Serialize"))]
pub struct CloudNode<J: AdmittedJob> {
    /// The plan node index.
    pub idx: Measure<u32>,
    /// Its stage, when the vocabulary holds the name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<Label<Stages>>,
    /// Its state.
    pub state: Word,
    /// Why it is held.
    pub held_by: Vec<CloudHold<J>>,
    /// Time since it began (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<Measure<u64>>,
    /// Its rank among the waiting nodes shown (the first is 1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<Agg<u64>>,
    /// What it declared it needs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs: Option<CloudNeeds>,
    /// What it was seen to use.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed: Option<CloudObserved>,
}

impl<J: AdmittedJob> CloudNode<J> {
    /// The node of the admitted `row`, with its `holds` and its `position`
    /// among the waiting nodes shown.
    pub fn of<R: NodeRow>(
        row: &Admitted<R>,
        stages: &Stages,
        held_by: Vec<CloudHold<J>>,
        position: Option<Agg<u64>>,
    ) -> Self {
        let node = row.row().node();
        Self {
            idx: row.measure(idx::<R>),
            stage: Label::lookup(stages, &node.stage),
            state: node_state_word(node.state),
            held_by,
            elapsed_ms: node.elapsed_ms.map(|_| row.measure(elapsed::<R>)),
            position,
            needs: node.needs.as_ref().map(|_| CloudNeeds {
                cpu_millis: row.measure(need_cpu::<R>),
                ram_bytes: row.measure(need_ram::<R>),
                gpus: row.measure(need_gpus::<R>),
            }),
            observed: node.observed.as_ref().map(|seen| CloudObserved {
                cpu_pct: seen.cpu_pct.map(|_| row.measure(seen_cpu::<R>)),
                rss_bytes: seen.rss_bytes.map(|_| row.measure(seen_rss::<R>)),
                gpu_mem_mib: seen.gpu_mem_mib.map(|_| row.measure(seen_vram::<R>)),
            }),
        }
    }
}

/// What a node declared it needs.
#[derive(Debug, Serialize, crate::cloud::Classified)]
pub struct CloudNeeds {
    pub cpu_millis: Measure<u32>,
    pub ram_bytes: Measure<u64>,
    pub gpus: Measure<u32>,
}

/// What a running node was seen to use.
#[derive(Debug, Serialize, crate::cloud::Classified)]
pub struct CloudObserved {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_pct: Option<Measure<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rss_bytes: Option<Measure<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_mem_mib: Option<Measure<u64>>,
}

/// Why a node is held: its kind, the resource, the reading against the
/// limit, and the job a dependency waits for when that job is shown. Never
/// the rule's name or the reason's text, which can name another project,
/// a path or a job.
#[derive(Debug, Serialize, crate::cloud::Classified)]
#[serde(bound(serialize = "J: Serialize"))]
pub struct CloudHold<J: AdmittedJob> {
    /// The kind of limit.
    pub kind: Word,
    /// The resource the rule reads, when it is one of [`Resources`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource: Option<Label<Resources>>,
    /// The reading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current: Option<Measure<f64>>,
    /// The comparison the reading must satisfy to admit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cmp: Option<Word>,
    /// The limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<Measure<f64>>,
    /// The unit of the reading and the limit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<Word>,
    /// The job a dependency hold waits for, admitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after: Option<J>,
    /// A dependency hold whose job is not shown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub waits: Option<Template>,
}

impl<J: AdmittedJob> CloudHold<J> {
    /// The hold of the admitted `row`. `after` is the job a dependency hold
    /// waits for, when the boundary admitted it.
    pub fn of<R: HoldRow>(row: &Admitted<R>, resources: &Resources, after: Option<J>) -> Self {
        let hold = row.row().hold();
        let dependency = hold.kind == HoldKind::Dependency;
        // A number leaves only when the hold's maker stated it is this
        // host's own (AL-W1): a reading that sums leases, a share, a count
        // of other work, one process's use or a command's output would
        // count what is withheld, and its maker states no such reading. A
        // hold another host took (a `host` hold, or a worker's that keeps
        // its kind) is never this host's, whatever it states (AL-W2).
        let numbers = if hold.kind == HoldKind::Host || hold.host.is_some() {
            HoldNumbers::Unstated
        } else {
            hold.numbers
        };
        // A cap (`HoldNumbers::Cap`) is the host's configuration, but beside
        // the use of the jobs shown it counts the use of those withheld
        // (R2.7): only a sensor's numbers leave.
        let reading = numbers == HoldNumbers::Sensor;
        let limit_shown = hold.limit.filter(|_| reading);
        // A pool hold names no pool: beside that pool's `used`, which counts
        // the jobs shown only, a shown node held for a pool none of them
        // uses says the jobs withheld hold its slots (EMIT-5).
        let resource = match hold.kind {
            HoldKind::Pool => None,
            _ => Label::lookup(resources, &hold.resource),
        };
        Self {
            kind: hold_kind_word(hold.kind),
            resource,
            current: hold
                .current
                .filter(|_| reading)
                .map(|_| row.measure(current::<R>)),
            cmp: limit_shown.and_then(|_| cmp_word(&hold.cmp)),
            limit: limit_shown.map(|_| row.measure(limit::<R>)),
            unit: unit_word(&hold.unit),
            waits: (dependency && after.is_none()).then_some(Template::EARLIER_JOB),
            after: if dependency { after } else { None },
        }
    }
}

/// One configured pool. Its capacity does not leave: beside `used` and a
/// pool hold it would count the slots withheld jobs hold (R2.7).
#[derive(Debug, Serialize, crate::cloud::Classified)]
pub struct CloudPool {
    /// Its configured name.
    pub name: Label<Pools>,
    /// The slots granted to the nodes of the jobs shown (O6).
    pub used: Agg<u64>,
}

impl CloudPool {
    /// The pool `name`, whose shown use is `grants`.
    pub fn of<R: GrantRow>(name: Label<Pools>, grants: &[Admitted<R>]) -> Self {
        Self {
            name,
            used: Agg::sum(grants, slots::<R>),
        }
    }
}

fn submitted<R: JobRow>(r: &R) -> u64 {
    r.job().submitted_unix_ms.unwrap_or_default()
}

fn idx<R: NodeRow>(r: &R) -> u32 {
    r.node().idx
}

fn elapsed<R: NodeRow>(r: &R) -> u64 {
    r.node().elapsed_ms.unwrap_or_default()
}

fn need_cpu<R: NodeRow>(r: &R) -> u32 {
    r.node().needs.as_ref().map_or(0, |n| n.cpu_millis)
}

fn need_ram<R: NodeRow>(r: &R) -> u64 {
    r.node().needs.as_ref().map_or(0, |n| n.ram_bytes)
}

fn need_gpus<R: NodeRow>(r: &R) -> u32 {
    r.node().needs.as_ref().map_or(0, |n| n.gpu.count)
}

fn seen_cpu<R: NodeRow>(r: &R) -> f32 {
    r.node()
        .observed
        .as_ref()
        .and_then(|o| o.cpu_pct)
        .unwrap_or_default()
}

fn seen_rss<R: NodeRow>(r: &R) -> u64 {
    r.node()
        .observed
        .as_ref()
        .and_then(|o| o.rss_bytes)
        .unwrap_or_default()
}

fn seen_vram<R: NodeRow>(r: &R) -> u64 {
    r.node()
        .observed
        .as_ref()
        .and_then(|o| o.gpu_mem_mib)
        .unwrap_or_default()
}

fn current<R: HoldRow>(r: &R) -> f64 {
    r.hold().current.unwrap_or(f64::NAN)
}

fn limit<R: HoldRow>(r: &R) -> f64 {
    r.hold().limit.unwrap_or(f64::NAN)
}

fn slots<R: GrantRow>(r: &R) -> u64 {
    u64::from(r.slots())
}

/// A queue class's word.
pub fn class_word(class: crate::admission::QueueClass) -> Word {
    match class {
        crate::admission::QueueClass::Interactive => crate::word!("interactive"),
        crate::admission::QueueClass::Ci => crate::word!("ci"),
        crate::admission::QueueClass::Batch => crate::word!("batch"),
    }
}

/// A job state's word, as in the local JSON form.
pub fn job_state_word(state: JobQueueState) -> Word {
    match state {
        JobQueueState::Queued => crate::word!("queued"),
        JobQueueState::Running => crate::word!("running"),
        JobQueueState::Paused => crate::word!("paused"),
        JobQueueState::Done => crate::word!("done"),
        JobQueueState::Failed => crate::word!("failed"),
        JobQueueState::Cancelled => crate::word!("cancelled"),
        JobQueueState::Unknown => crate::word!("unknown"),
    }
}

/// A node state's word, as in the local JSON form.
pub fn node_state_word(state: NodeQueueState) -> Word {
    match state {
        NodeQueueState::Pending => crate::word!("pending"),
        NodeQueueState::Queued => crate::word!("queued"),
        NodeQueueState::Held => crate::word!("held"),
        NodeQueueState::Running => crate::word!("running"),
        NodeQueueState::Paused => crate::word!("paused"),
        NodeQueueState::Done => crate::word!("done"),
        NodeQueueState::Failed => crate::word!("failed"),
        NodeQueueState::Skipped => crate::word!("skipped"),
        NodeQueueState::UpstreamFailed => crate::word!("upstream_failed"),
        NodeQueueState::Cancelled => crate::word!("cancelled"),
        NodeQueueState::Unknown => crate::word!("unknown"),
    }
}

/// A hold kind's word.
pub fn hold_kind_word(kind: HoldKind) -> Word {
    match kind {
        HoldKind::Capacity => crate::word!("capacity"),
        HoldKind::Ambient => crate::word!("ambient"),
        HoldKind::Paused => crate::word!("paused"),
        HoldKind::Pool => crate::word!("pool"),
        HoldKind::Host => crate::word!("host"),
        HoldKind::Queue => crate::word!("queue"),
        HoldKind::Presence => crate::word!("presence"),
        HoldKind::Dependency => crate::word!("dependency"),
    }
}

/// A comparison's word, when it is one the engine writes.
fn cmp_word(cmp: &str) -> Option<Word> {
    Some(match cmp {
        "<=" => crate::word!("<="),
        "<" => crate::word!("<"),
        ">=" => crate::word!(">="),
        ">" => crate::word!(">"),
        "==" => crate::word!("=="),
        "!=" => crate::word!("!="),
        _ => return None,
    })
}

/// A unit's word, when it is one the engine writes.
fn unit_word(unit: &str) -> Option<Word> {
    Some(match unit {
        "%" => crate::word!("%"),
        "G" => crate::word!("G"),
        "MiB" => crate::word!("MiB"),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::{HoldNumbers, HoldReason, QueueClass, ResourceNeeds};
    use crate::cloud::gatekeeper;
    use crate::queue::{Estimate, QueueNode};
    use crate::trust::SidecarJob;

    struct Job(QueueJob);
    impl JobRow for Job {
        fn job(&self) -> &QueueJob {
            &self.0
        }
    }
    struct Node(QueueNode);
    impl NodeRow for Node {
        fn node(&self) -> &QueueNode {
            &self.0
        }
    }
    struct Hold(HoldReason);
    impl HoldRow for Hold {
        fn hold(&self) -> &HoldReason {
            &self.0
        }
    }
    struct Grant(u32);
    impl GrantRow for Grant {
        fn slots(&self) -> u32 {
            self.0
        }
    }

    fn admitted<R>(row: R) -> Admitted<R> {
        Admitted::admitted_by_the_boundary(row)
    }

    /// A hold leaves as its typed fields only: the rule, the reason, a
    /// rival project and a metric key that is a path never do.
    #[test]
    fn a_hold_leaves_typed() {
        let resources = Resources::with_pools(Pools::of(["licence".to_string()]));
        let fair = HoldReason::new("fair.cap", HoldKind::Queue)
            .with_resource("gpu")
            .with_current(75.0)
            .with_limit("<", 50.0)
            .with_unit("%")
            .with_reason("project clinical holds its cap of gpu in class batch while lab waits");
        let hold: CloudHold<SidecarJob> = CloudHold::of(&admitted(Hold(fair)), &resources, None);
        let json = gatekeeper::to_string(&hold).unwrap();
        assert_eq!(json, r#"{"kind":"queue","resource":"gpu","unit":"%"}"#);
        let ram = HoldReason::new("ram", HoldKind::Capacity)
            .with_resource("ram")
            .with_current(75.0)
            .with_limit("<", 50.0)
            .with_unit("%")
            .with_numbers(HoldNumbers::Cap);
        let hold: CloudHold<SidecarJob> = CloudHold::of(&admitted(Hold(ram)), &resources, None);
        assert_eq!(
            gatekeeper::to_string(&hold).unwrap(),
            r#"{"kind":"capacity","resource":"ram","unit":"%"}"#
        );
        let disk = HoldReason::new("disk", HoldKind::Ambient)
            .with_resource("disk_free_gib:/srv/clinical/ward7")
            .with_unit("Gi");
        let hold: CloudHold<SidecarJob> = CloudHold::of(&admitted(Hold(disk)), &resources, None);
        assert_eq!(
            gatekeeper::to_string(&hold).unwrap(),
            r#"{"kind":"ambient"}"#
        );
        let after = HoldReason::new("after:20270101-000000-000000002", HoldKind::Dependency)
            .with_resource("job")
            .with_reason("waits for job 20270101-000000-000000002 (running)");
        let hidden: CloudHold<SidecarJob> =
            CloudHold::of(&admitted(Hold(after.clone())), &resources, None);
        assert_eq!(
            gatekeeper::to_string(&hidden).unwrap(),
            r#"{"kind":"dependency","resource":"job","waits":"waits for an earlier job"}"#
        );
        let shown = CloudHold::of(
            &admitted(Hold(after)),
            &resources,
            Some(SidecarJob::for_tests("20270101-000000-000000002")),
        );
        assert_eq!(
            gatekeeper::to_string(&shown).unwrap(),
            r#"{"kind":"dependency","resource":"job","after":"20270101-000000-000000002"}"#
        );
    }

    /// AL-W1, AL-W2: a reading that sums leases (a capacity or presence
    /// cap: every live job's, withheld ones included) never leaves, nor
    /// does a remote host's hold relabelled `host`, whose kind and numbers
    /// are another layer's (a fair share). This host's own sensor reading
    /// leaves with its limit. R2.7: a capacity or presence cap's limit, a
    /// fact of this host's configuration, does not leave either: beside the
    /// use of the jobs shown it counts the use of those withheld.
    #[test]
    fn lease_sums_and_relabelled_holds_leave_no_reading() {
        let resources = Resources::default();
        let typed = |hold: HoldReason| {
            let hold: CloudHold<SidecarJob> =
                CloudHold::of(&admitted(Hold(hold)), &resources, None);
            gatekeeper::to_string(&hold).unwrap()
        };
        let gpu = HoldReason::new("capacity.gpu", HoldKind::Capacity)
            .with_resource("gpu")
            .with_current(2.0)
            .with_limit("<=", 2.0)
            .with_unit("")
            .with_reason("needs 1")
            .with_numbers(HoldNumbers::Cap);
        assert_eq!(typed(gpu), r#"{"kind":"capacity","resource":"gpu"}"#);
        let presence = HoldReason::new("presence.gpu", HoldKind::Presence)
            .with_resource("gpu")
            .with_current(3.0)
            .with_limit("<=", 4.0)
            .with_unit("")
            .with_reason("needs 2; present (live): the desk profile caps batch")
            .with_numbers(HoldNumbers::Cap);
        assert_eq!(typed(presence), r#"{"kind":"presence","resource":"gpu"}"#);
        let mut remote = HoldReason::new("fair.cap", HoldKind::Host)
            .with_resource("gpu")
            .with_current(75.0)
            .with_limit("<", 50.0)
            .with_unit("%")
            .with_reason("project clinical holds its cap of gpu in class batch")
            .with_numbers(HoldNumbers::Sensor);
        remote.host = Some("node-b".into());
        assert_eq!(
            typed(remote),
            r#"{"kind":"host","resource":"gpu","unit":"%"}"#
        );
        let ram = HoldReason::new("free_ram", HoldKind::Ambient)
            .with_resource("ram")
            .with_current(3.5)
            .with_limit(">=", 9.0)
            .with_unit("G")
            .with_numbers(HoldNumbers::Sensor);
        assert_eq!(
            typed(ram),
            r#"{"kind":"ambient","resource":"ram","current":3.5,"cmp":">=","limit":9.0,"unit":"G"}"#
        );
    }

    /// R2.7: a viewer who saw a pool's capacity, the slots the jobs shown
    /// hold and a node held for the pool counted the slots withheld jobs
    /// hold, and a capacity cap's limit beside the jobs shown did the same
    /// for a resource. Neither the capacity nor a cap's limit leaves.
    #[test]
    fn a_cap_and_a_pool_capacity_count_no_withheld_use() {
        let resources = Resources::default();
        for kind in [HoldKind::Capacity, HoldKind::Presence, HoldKind::Pool] {
            let cap = HoldReason::new("cap", kind)
                .with_resource("gpu")
                .with_current(2.0)
                .with_limit("<=", 2.0)
                .with_numbers(HoldNumbers::Cap);
            let hold: CloudHold<SidecarJob> = CloudHold::of(&admitted(Hold(cap)), &resources, None);
            let json = gatekeeper::to_string(&hold).unwrap();
            assert!(!json.contains("limit") && !json.contains("2.0"), "{json}");
        }
        let pools = Pools::of(["licence".to_string()]);
        let grants = [admitted(Grant(1))];
        let pool = CloudPool::of(Label::lookup(&pools, "licence").unwrap(), &grants);
        assert_eq!(
            gatekeeper::to_string(&pool).unwrap(),
            r#"{"name":"licence","used":1}"#
        );
    }

    /// EMIT-5: a pool hold leaves as its kind alone. Named, a shown node
    /// held for a pool beside that pool's `used`, which counts the jobs
    /// shown only, said that withheld jobs hold its slots when `used` was 0.
    /// A capacity hold keeps its resource word, which is not a pool.
    #[test]
    fn a_pool_hold_names_no_pool() {
        let resources = Resources::with_pools(Pools::of(["licence".to_string()]));
        let typed = |hold: HoldReason| {
            let hold: CloudHold<SidecarJob> =
                CloudHold::of(&admitted(Hold(hold)), &resources, None);
            gatekeeper::to_string(&hold).unwrap()
        };
        let pool = HoldReason::new("pool.licence", HoldKind::Pool)
            .with_resource("licence")
            .with_current(2.0)
            .with_limit("<=", 2.0)
            .with_reason("needs 1");
        assert_eq!(typed(pool), r#"{"kind":"pool"}"#);
        let legacy = HoldReason::new("pool.licence", HoldKind::Pool)
            .with_resource("licence")
            .with_reason("a legacy slot holder took the free slot");
        assert_eq!(typed(legacy), r#"{"kind":"pool"}"#);
        let capacity = HoldReason::new("capacity.gpu", HoldKind::Capacity)
            .with_resource("gpu")
            .with_numbers(HoldNumbers::Cap);
        assert_eq!(typed(capacity), r#"{"kind":"capacity","resource":"gpu"}"#);
    }

    /// AL-W1, AL-W2 (structural): a number leaves only when the hold's
    /// maker stated it is this host's own ([`HoldNumbers`]); the kind is no
    /// guide. An ambient hold that states nothing (an older writer's, a
    /// rule over one process's GPU memory or a process count, a command's
    /// output) shows neither number; a cap shows neither its limit nor its
    /// lease sum (R2.7); a presence hold over a desktop sensor shows both; and a
    /// hold another host took (a p2p worker's, which keeps its kind) shows
    /// neither, whatever it states.
    #[test]
    fn a_hold_shows_only_the_numbers_its_maker_stated() {
        let resources = Resources::default();
        let typed = |hold: HoldReason| {
            let hold: CloudHold<SidecarJob> =
                CloudHold::of(&admitted(Hold(hold)), &resources, None);
            gatekeeper::to_string(&hold).unwrap()
        };
        let largest = HoldReason::new("gpu_trainer_resident", HoldKind::Ambient)
            .with_resource("gpu_largest_proc_mib")
            .with_current(9800.0)
            .with_limit("<=", 6144.0)
            .with_unit("MiB");
        assert_eq!(typed(largest), r#"{"kind":"ambient","unit":"MiB"}"#);
        let count = HoldReason::new("no-python", HoldKind::Ambient)
            .with_resource("process_count:python")
            .with_current(3.0)
            .with_limit("<=", 0.0);
        assert_eq!(typed(count), r#"{"kind":"ambient"}"#);
        let lease_sum = HoldReason::new("capacity.cpu", HoldKind::Capacity)
            .with_resource("cpu")
            .with_current(7.0)
            .with_limit("<=", 8.0)
            .with_numbers(HoldNumbers::Cap);
        assert_eq!(typed(lease_sum), r#"{"kind":"capacity","resource":"cpu"}"#);
        let unstated_cap = HoldReason::new("executor", HoldKind::Capacity)
            .with_resource("gpu")
            .with_current(0.0)
            .with_limit(">=", 1.0);
        assert_eq!(
            typed(unstated_cap),
            r#"{"kind":"capacity","resource":"gpu"}"#
        );
        let desktop = HoldReason::new("presence.gpu", HoldKind::Presence)
            .with_resource("gpu")
            .with_current(2048.0)
            .with_limit("<=", 1024.0)
            .with_unit("MiB")
            .with_numbers(HoldNumbers::Sensor);
        assert_eq!(
            typed(desktop),
            r#"{"kind":"presence","resource":"gpu","current":2048.0,"cmp":"<=","limit":1024.0,"unit":"MiB"}"#
        );
        let worker = HoldReason::new("free_ram", HoldKind::Ambient)
            .with_resource("ram")
            .with_current(3.5)
            .with_limit(">=", 9.0)
            .with_unit("G")
            .with_host("worker-2")
            .with_numbers(HoldNumbers::Sensor);
        assert_eq!(
            typed(worker),
            r#"{"kind":"ambient","resource":"ram","unit":"G"}"#
        );
    }

    /// G11: no estimate leaves. A finish time is simulated over
    /// every live job, withheld ones included, and a duration estimate is
    /// drawn from every past run of the workload, so either one counts
    /// what is withheld.
    #[test]
    fn a_queue_carries_no_estimate() {
        let mut job = QueueJob::new(
            "20270101-000000-000000001",
            QueueClass::Batch,
            JobQueueState::Running,
        );
        job.estimate_finish_unix_ms = Some(1_800_000_000_000);
        job.estimate_is_lower_bound = true;
        let mut node = QueueNode::new(0, "train", NodeQueueState::Running);
        node.elapsed_ms = Some(60_000);
        node.estimate = Estimate::known(9, 3_600_000, 4_000_000, Some(3_540_000));
        let cloud_node: CloudNode<SidecarJob> =
            CloudNode::of(&admitted(Node(node)), &Stages::default(), Vec::new(), None);
        let cloud_job = CloudJob::of(
            SidecarJob::for_tests("20270101-000000-000000001"),
            &admitted(Job(job)),
            vec![cloud_node],
        );
        let json = gatekeeper::to_string(&QueueCloud::new(vec![cloud_job], Vec::new())).unwrap();
        for needle in [
            "estimate",
            "samples",
            "median",
            "p80",
            "remaining",
            "1800000000000",
        ] {
            assert!(!json.contains(needle), "`{needle}` in {json}");
        }
        assert!(json.contains(r#""elapsed_ms":60000"#), "{json}");
    }

    /// A job and its nodes leave as classes; a pool's use sums the grants
    /// it is given and nothing else.
    #[test]
    fn a_queue_is_classes_only() {
        let mut job = QueueJob::new(
            "20270101-000000-000000001",
            QueueClass::Batch,
            JobQueueState::Queued,
        );
        job.name = Some("patient alice".into());
        job.submitted_unix_ms = Some(5);
        let mut node = QueueNode::new(1, "train", NodeQueueState::Queued);
        node.label = Some("ward 7".into());
        node.needs = Some(ResourceNeeds::new().with_cpu_millis(2000));
        let stages = Stages::of(["train".to_string()]);
        let rank = [admitted(())];
        let cloud_node: CloudNode<SidecarJob> = CloudNode::of(
            &admitted(Node(node)),
            &stages,
            Vec::new(),
            Agg::rank(&rank, |_| 0u8, 0),
        );
        let cloud_job = CloudJob::of(
            SidecarJob::for_tests("20270101-000000-000000001"),
            &admitted(Job(job)),
            vec![cloud_node],
        );
        let pools = Pools::of(["licence".to_string()]);
        let grants = [admitted(Grant(1)), admitted(Grant(2))];
        let pool = CloudPool::of(Label::lookup(&pools, "licence").unwrap(), &grants);
        let queue = QueueCloud::new(vec![cloud_job], vec![pool]);
        let json = gatekeeper::to_string(&queue).unwrap();
        assert!(
            !json.contains("patient") && !json.contains("ward"),
            "{json}"
        );
        assert!(json.contains(r#""stage":"train""#), "{json}");
        assert!(json.contains(r#""position":1"#), "{json}");
        assert!(
            json.contains(r#""pools":[{"name":"licence","used":3}]"#),
            "{json}"
        );
        assert!(
            !json.contains("partial") && !json.contains("withheld"),
            "{json}"
        );
    }
}
