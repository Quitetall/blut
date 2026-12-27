// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Host admission: the hook through which the executor asks the host whether
//! a plan node may start now (general runner, #138, #139; see
//! docs/GENERAL_RUNNER.md).
//!
//! A [`HostAdmission`] layer answers each [`AdmissionQuery`] with a
//! [`HostVerdict`]: admit (with a [`HostLease`] held until the node ends),
//! hold (with the reasons), refuse (the node fails), or cancel (the node was
//! withdrawn from outside, as a superseded ticket is, and ends cancelled). The
//! executor files the node once
//! ([`HostAdmission::enqueue`]), then polls [`HostAdmission::try_admit`] at
//! the layer's [`poll_interval`](HostAdmission::poll_interval) until it is
//! admitted, its `--wait` runs out, or the plan is cancelled; it calls
//! [`HostAdmission::withdraw`] whenever it gives up. There is no daemon: the
//! waiting blut process polls the file ledger itself.
//!
//! [`configured`] builds the host's layers from `broker.toml`: the ambient
//! rules (#139) and the ledger (#138), composed all-or-nothing by
//! [`compose`]. With no `broker.toml` there are no layers and the executor
//! admits exactly as before.

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use blut_types::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};
use blut_types::queue::Estimate;
use blut_types::sched::{LeaseParentRef, TicketMeta};

use crate::error::Result;

/// One node's request for host admission.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionQuery {
    /// The job id (job directory name).
    pub job_id: String,
    /// Plan node index (topo position).
    pub node_idx: u32,
    /// Stage name.
    pub stage_name: String,
    /// The stage's human label for the node, when it gives one.
    pub label: Option<String>,
    /// What the node needs.
    pub needs: ResourceNeeds,
    /// Queue class of the launch.
    pub class: QueueClass,
    /// How long the node has waited so far.
    pub waited: Duration,
    /// What the launch's ticket carries besides class and needs (0.4).
    pub meta: TicketMeta,
    /// The node's duration estimate, when known (0.4).
    pub estimate: Option<Estimate>,
    /// The node's remaining critical path in ms, when known (0.4).
    pub cp_ms: Option<u64>,
    /// The node's declared hard timeout in ms (0.4).
    pub timeout_ms: Option<u64>,
    /// The lease a nested launch runs under (0.4).
    pub parent: Option<LeaseParentRef>,
    /// The node's identity for memory admission (P14): its plan, position,
    /// stage and arguments (`broker::mem_admit::node_identity`). Its
    /// footprint is learned and billed under it; `None` learns nothing and
    /// is billed its declared `ram=`, else the default.
    pub step: Option<String>,
}

impl AdmissionQuery {
    /// A query for node `node_idx` of `job_id`, running `stage_name`, with no
    /// needs, no label, the interactive class and no wait yet.
    pub fn new(job_id: impl Into<String>, node_idx: u32, stage_name: impl Into<String>) -> Self {
        Self {
            job_id: job_id.into(),
            node_idx,
            stage_name: stage_name.into(),
            label: None,
            needs: ResourceNeeds::default(),
            class: QueueClass::default(),
            waited: Duration::ZERO,
            meta: TicketMeta::default(),
            estimate: None,
            cp_ms: None,
            timeout_ms: None,
            parent: None,
            step: None,
        }
    }

    /// Set the label.
    pub fn with_label(mut self, label: Option<String>) -> Self {
        self.label = label;
        self
    }

    /// Set the needs.
    pub fn with_needs(mut self, needs: ResourceNeeds) -> Self {
        self.needs = needs;
        self
    }

    /// Set the queue class.
    pub fn with_class(mut self, class: QueueClass) -> Self {
        self.class = class;
        self
    }

    /// Set the time waited so far.
    pub fn with_waited(mut self, waited: Duration) -> Self {
        self.waited = waited;
        self
    }

    /// Set the ticket metadata.
    pub fn with_meta(mut self, meta: TicketMeta) -> Self {
        self.meta = meta;
        self
    }

    /// Set (or clear) the duration estimate.
    pub fn with_estimate(mut self, estimate: Option<Estimate>) -> Self {
        self.estimate = estimate;
        self
    }

    /// Set (or clear) the remaining critical path.
    pub fn with_cp_ms(mut self, cp_ms: Option<u64>) -> Self {
        self.cp_ms = cp_ms;
        self
    }

    /// Set (or clear) the hard timeout.
    pub fn with_timeout_ms(mut self, timeout_ms: Option<u64>) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Set (or clear) the parent lease.
    pub fn with_parent(mut self, parent: Option<LeaseParentRef>) -> Self {
        self.parent = parent;
        self
    }

    /// Set (or clear) the node's identity for memory admission.
    pub fn with_step(mut self, step: Option<String>) -> Self {
        self.step = step;
        self
    }
}

/// What a layer grants a node: its name, the resources it granted (when it
/// grants concrete ones, such as GPU devices) and the guards that hold the
/// grant. Dropping the lease drops the guards, which releases the grant.
#[non_exhaustive]
pub struct HostLease {
    /// The granting layer (`rules+ledger` once merged).
    pub layer: String,
    /// The concrete resources granted, when the layer says.
    pub grant: Option<NodeResources>,
    /// The participation profile in force when the layer admitted the node
    /// (the ledger names it when `[presence]` is configured).
    pub profile: Option<String>,
    /// The layer admitted the node's memory (docs/PARTICIPATION.md P14):
    /// its footprint fit beside what the host had committed. False when no
    /// layer looked at memory (no ledger, a class with `ram = false`, or a
    /// host whose RAM could not be read).
    pub ram_admitted: bool,
    guards: Vec<Box<dyn Any + Send + Sync>>,
}

impl HostLease {
    /// A lease from `layer` with no grant and no guards.
    pub fn new(layer: impl Into<String>) -> Self {
        Self {
            layer: layer.into(),
            grant: None,
            profile: None,
            ram_admitted: false,
            guards: Vec::new(),
        }
    }

    /// Say whether the layer admitted the node's memory.
    pub fn with_ram_admitted(mut self, admitted: bool) -> Self {
        self.ram_admitted = admitted;
        self
    }

    /// Set the grant.
    pub fn with_grant(mut self, grant: NodeResources) -> Self {
        self.grant = Some(grant);
        self
    }

    /// Set the participation profile in force at admission.
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    /// Hold `guard` until the lease drops (a lock guard, a lease file, ...).
    pub fn with_guard(mut self, guard: impl Any + Send + Sync) -> Self {
        self.guards.push(Box::new(guard));
        self
    }

    /// One lease holding both leases' guards. The grant is the first lease's,
    /// with the second's GPU devices and pools added and the larger CPU and
    /// RAM grant; either grant alone passes through. The profile is the first
    /// one named. Memory is admitted when either layer admitted it.
    pub fn merge(mut self, other: HostLease) -> Self {
        self.layer = if self.layer.is_empty() {
            other.layer
        } else if other.layer.is_empty() {
            self.layer
        } else {
            format!("{}+{}", self.layer, other.layer)
        };
        self.grant = match (self.grant.take(), other.grant) {
            (None, grant) | (grant, None) => grant,
            (Some(mut a), Some(b)) => {
                a.cpu_millis = a.cpu_millis.max(b.cpu_millis);
                a.ram_bytes = a.ram_bytes.max(b.ram_bytes);
                for device in b.gpu_devices {
                    if !a.gpu_devices.contains(&device) {
                        a.gpu_devices.push(device);
                    }
                }
                for (pool, slots) in b.pools {
                    a.pools.entry(pool).or_insert(slots);
                }
                Some(a)
            }
        };
        self.profile = self.profile.take().or(other.profile);
        self.ram_admitted |= other.ram_admitted;
        self.guards.extend(other.guards);
        self
    }
}

impl fmt::Debug for HostLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostLease")
            .field("layer", &self.layer)
            .field("grant", &self.grant)
            .field("profile", &self.profile)
            .field("ram_admitted", &self.ram_admitted)
            .field("guards", &self.guards.len())
            .finish()
    }
}

/// A layer's answer to one [`AdmissionQuery`].
#[non_exhaustive]
#[derive(Debug)]
pub enum HostVerdict {
    /// Start now, holding this lease until the node ends.
    Admit(HostLease),
    /// Not yet, for these reasons. Ask again after the poll interval.
    Hold(Vec<HoldReason>),
    /// Never on this host: the node fails with this message.
    Refuse(String),
    /// Withdrawn from outside (a later generation superseded the job): the
    /// node ends cancelled, not failed, and this message says why.
    Cancel(String),
}

/// A host admission layer. See the module docs for the call protocol.
pub trait HostAdmission: Send + Sync + fmt::Debug {
    /// The layer's name, for messages.
    fn name(&self) -> &str;

    /// File the node with the layer (a ledger ticket, a queue position). The
    /// executor calls it once before the first [`try_admit`](Self::try_admit).
    fn enqueue(&self, _q: &AdmissionQuery) {}

    /// Decide whether the node may start now. `prior_holds` are the reasons
    /// earlier layers of a composite gave in this same attempt.
    fn try_admit(&self, q: &AdmissionQuery, prior_holds: &[HoldReason]) -> HostVerdict;

    /// Forget the node: the executor stopped waiting (timeout, cancel,
    /// refusal). Must be safe to call for a node that was never filed.
    fn withdraw(&self, _q: &AdmissionQuery) {}

    /// How long the executor waits between two [`try_admit`](Self::try_admit)
    /// calls while the node is held.
    fn poll_interval(&self) -> Duration {
        Duration::from_secs(2)
    }
}

/// Compose layers all-or-nothing: no layer gives `None`, one layer passes
/// through, and several become one composite that
/// - files the node with every layer first (so the ledger ticket exists
///   before ambient rules are evaluated);
/// - asks every layer in order, passing the holds gathered so far, and admits
///   only when none holds; on any hold it drops the leases granted in this
///   attempt and returns the union of the reasons;
/// - stops at the first refusal;
/// - withdraws from every layer;
/// - polls at the shortest interval of its layers.
pub fn compose(layers: Vec<Arc<dyn HostAdmission>>) -> Option<Arc<dyn HostAdmission>> {
    match layers.len() {
        0 => None,
        1 => layers.into_iter().next(),
        _ => {
            let name = layers
                .iter()
                .map(|layer| layer.name().to_string())
                .collect::<Vec<_>>()
                .join("+");
            Some(Arc::new(Composite { name, layers }))
        }
    }
}

#[derive(Debug)]
struct Composite {
    name: String,
    layers: Vec<Arc<dyn HostAdmission>>,
}

impl HostAdmission for Composite {
    fn name(&self) -> &str {
        &self.name
    }

    fn enqueue(&self, q: &AdmissionQuery) {
        for layer in &self.layers {
            layer.enqueue(q);
        }
    }

    fn try_admit(&self, q: &AdmissionQuery, prior_holds: &[HoldReason]) -> HostVerdict {
        let mut holds: Vec<HoldReason> = Vec::new();
        let mut leases: Vec<HostLease> = Vec::new();
        // A layer may hold with no reason of its own (the ledger keeping a
        // ticket that only other holds keep waiting): still a hold.
        let mut held = false;
        for layer in &self.layers {
            let seen: Vec<HoldReason> = prior_holds.iter().chain(&holds).cloned().collect();
            match layer.try_admit(q, &seen) {
                HostVerdict::Admit(lease) => leases.push(lease),
                HostVerdict::Hold(reasons) => {
                    held = true;
                    holds.extend(reasons);
                }
                // Dropping `leases` here releases what earlier layers granted.
                HostVerdict::Refuse(message) => return HostVerdict::Refuse(message),
                HostVerdict::Cancel(message) => return HostVerdict::Cancel(message),
            }
        }
        if held {
            drop(leases);
            return HostVerdict::Hold(holds);
        }
        let merged = leases
            .into_iter()
            .reduce(HostLease::merge)
            .unwrap_or_else(|| HostLease::new(self.name.clone()));
        HostVerdict::Admit(merged)
    }

    fn withdraw(&self, q: &AdmissionQuery) {
        for layer in &self.layers {
            layer.withdraw(q);
        }
    }

    fn poll_interval(&self) -> Duration {
        self.layers
            .iter()
            .map(|layer| layer.poll_interval())
            .min()
            .unwrap_or(Duration::from_secs(2))
    }
}

/// The host's configured admission, from `broker.toml`.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct ConfiguredAdmission {
    /// The composed layers; `None` when no layer is configured.
    pub admission: Option<Arc<dyn HostAdmission>>,
    /// Whether the ledger layer is active. GPU exclusivity then comes from
    /// each node's ledger lease instead of the launch-wide scheduler lock.
    pub ledger_active: bool,
}

/// Build the host's admission from `broker.toml`: the ambient rules layer and
/// the ledger layer, composed in that order. No file, no layers.
pub fn configured() -> Result<ConfiguredAdmission> {
    let cfg = crate::config::broker::load()?;
    let ledger = super::ledger::admission(&cfg);
    let ledger_active = ledger.is_some();
    let layers: Vec<Arc<dyn HostAdmission>> = [super::rules::admission(&cfg), ledger]
        .into_iter()
        .flatten()
        .collect();
    Ok(ConfiguredAdmission {
        admission: compose(layers),
        ledger_active,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::HoldKind;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A layer that returns scripted verdicts and records every call.
    #[derive(Debug)]
    struct Fake {
        name: String,
        script: Mutex<Vec<&'static str>>,
        calls: Arc<Mutex<Vec<String>>>,
        seen_prior: Mutex<Vec<usize>>,
        dropped: Arc<AtomicUsize>,
        interval: Duration,
    }

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl Fake {
        fn new(name: &str, script: &[&'static str], calls: &Arc<Mutex<Vec<String>>>) -> Arc<Self> {
            Arc::new(Self {
                name: name.into(),
                script: Mutex::new(script.iter().rev().copied().collect()),
                calls: calls.clone(),
                seen_prior: Mutex::new(Vec::new()),
                dropped: Arc::new(AtomicUsize::new(0)),
                interval: Duration::from_secs(2),
            })
        }
    }

    impl HostAdmission for Fake {
        fn name(&self) -> &str {
            &self.name
        }
        fn enqueue(&self, _q: &AdmissionQuery) {
            self.calls
                .lock()
                .unwrap()
                .push(format!("{}:enqueue", self.name));
        }
        fn try_admit(&self, _q: &AdmissionQuery, prior: &[HoldReason]) -> HostVerdict {
            self.calls
                .lock()
                .unwrap()
                .push(format!("{}:try", self.name));
            self.seen_prior.lock().unwrap().push(prior.len());
            let next = self.script.lock().unwrap().pop().unwrap_or("admit");
            match next {
                "hold" => {
                    HostVerdict::Hold(vec![HoldReason::new(self.name.clone(), HoldKind::Ambient)])
                }
                "refuse" => HostVerdict::Refuse(format!("{} refuses", self.name)),
                "hold-silently" => HostVerdict::Hold(Vec::new()),
                _ => HostVerdict::Admit(
                    HostLease::new(self.name.clone())
                        .with_grant(NodeResources::new().with_gpu_devices(vec![1]))
                        .with_guard(DropCounter(self.dropped.clone())),
                ),
            }
        }
        fn withdraw(&self, _q: &AdmissionQuery) {
            self.calls
                .lock()
                .unwrap()
                .push(format!("{}:withdraw", self.name));
        }
        fn poll_interval(&self) -> Duration {
            self.interval
        }
    }

    fn layers(fakes: Vec<Arc<Fake>>) -> Vec<Arc<dyn HostAdmission>> {
        fakes
            .into_iter()
            .map(|f| f as Arc<dyn HostAdmission>)
            .collect()
    }

    fn query() -> AdmissionQuery {
        AdmissionQuery::new("job", 0, "stage")
    }

    #[test]
    fn compose_of_nothing_or_one() {
        assert!(compose(Vec::new()).is_none());
        let calls = Arc::new(Mutex::new(Vec::new()));
        let one: Arc<dyn HostAdmission> = Fake::new("only", &[], &calls);
        let composed = compose(vec![one.clone()]).unwrap();
        assert_eq!(composed.name(), "only");
    }

    #[test]
    fn enqueue_happens_before_any_try_admit() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let a = Fake::new("rules", &[], &calls);
        let b = Fake::new("ledger", &[], &calls);
        let c = compose(layers(vec![a, b])).unwrap();
        c.enqueue(&query());
        let verdict = c.try_admit(&query(), &[]);
        assert!(matches!(verdict, HostVerdict::Admit(_)));
        assert_eq!(
            *calls.lock().unwrap(),
            ["rules:enqueue", "ledger:enqueue", "rules:try", "ledger:try"]
        );
    }

    #[test]
    fn a_partial_hold_drops_the_leases_granted_in_the_attempt() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let first = Fake::new("ledger", &["admit"], &calls);
        let second = Fake::new("rules", &["hold"], &calls);
        let dropped = first.dropped.clone();
        let c = compose(layers(vec![first, second])).unwrap();
        match c.try_admit(&query(), &[]) {
            HostVerdict::Hold(reasons) => {
                assert_eq!(reasons.len(), 1);
                assert_eq!(reasons[0].rule, "rules");
            }
            other => panic!("expected hold, got {other:?}"),
        }
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "the ledger lease was released"
        );
    }

    #[test]
    fn prior_holds_reach_the_next_layer_and_reasons_union() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let first = Fake::new("rules", &["hold"], &calls);
        let second = Fake::new("ledger", &["hold"], &calls);
        let second_seen = second.clone();
        let c = compose(layers(vec![first, second])).unwrap();
        match c.try_admit(&query(), &[]) {
            HostVerdict::Hold(reasons) => assert_eq!(reasons.len(), 2),
            other => panic!("expected hold, got {other:?}"),
        }
        assert_eq!(*second_seen.seen_prior.lock().unwrap(), [1]);
    }

    #[test]
    fn a_hold_without_reasons_is_still_a_hold() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let first = Fake::new("rules", &[], &calls);
        let second = Fake::new("ledger", &["hold-silently"], &calls);
        let dropped = first.dropped.clone();
        let c = compose(layers(vec![first, second])).unwrap();
        match c.try_admit(&query(), &[]) {
            HostVerdict::Hold(reasons) => assert!(reasons.is_empty(), "{reasons:?}"),
            other => panic!("expected hold, got {other:?}"),
        }
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "the rules lease was released"
        );
    }

    #[test]
    fn refuse_short_circuits() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let first = Fake::new("rules", &["refuse"], &calls);
        let second = Fake::new("ledger", &[], &calls);
        let c = compose(layers(vec![first, second])).unwrap();
        assert!(
            matches!(c.try_admit(&query(), &[]), HostVerdict::Refuse(m) if m == "rules refuses")
        );
        assert_eq!(*calls.lock().unwrap(), ["rules:try"]);
        c.withdraw(&query());
        assert_eq!(
            *calls.lock().unwrap(),
            ["rules:try", "rules:withdraw", "ledger:withdraw"]
        );
    }

    #[test]
    fn poll_interval_is_the_minimum() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut slow = Fake::new("slow", &[], &calls);
        Arc::get_mut(&mut slow).unwrap().interval = Duration::from_secs(5);
        let mut fast = Fake::new("fast", &[], &calls);
        Arc::get_mut(&mut fast).unwrap().interval = Duration::from_millis(250);
        let c = compose(layers(vec![slow, fast])).unwrap();
        assert_eq!(c.poll_interval(), Duration::from_millis(250));
    }

    #[test]
    fn merged_lease_keeps_every_guard_and_the_grant() {
        let a_drops = Arc::new(AtomicUsize::new(0));
        let b_drops = Arc::new(AtomicUsize::new(0));
        let a = HostLease::new("rules").with_guard(DropCounter(a_drops.clone()));
        let b = HostLease::new("ledger")
            .with_grant(NodeResources::new().with_gpu_devices(vec![1]))
            .with_guard(DropCounter(b_drops.clone()));
        let merged = a.merge(b);
        assert_eq!(merged.layer, "rules+ledger");
        assert_eq!(merged.grant.as_ref().unwrap().gpu_devices, vec![1]);
        drop(merged);
        assert_eq!(a_drops.load(Ordering::SeqCst), 1);
        assert_eq!(b_drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn configured_without_a_broker_file_has_no_layers() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let prev = std::env::var_os("BLUT_BROKER_CONFIG");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("BLUT_BROKER_CONFIG", dir.path().join("absent.toml")) };
        let got = configured();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BLUT_BROKER_CONFIG", v),
                None => std::env::remove_var("BLUT_BROKER_CONFIG"),
            }
        }
        let got = got.unwrap();
        assert!(got.admission.is_none());
        assert!(!got.ledger_active);
    }
}
