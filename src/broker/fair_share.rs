// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Fair share between projects (0.4 scheduling track, package S3-fair,
//! docs/HOST_SCHEDULING.md, `[queue.fair_share]`).
//!
//! Use is accounted per (class, project): a project's batch work never
//! pushes back its own CI tickets. The project is the ticket's
//! `meta.project` through [`normalize_project`] (every spelling of one
//! repository is one account); a ticket without one is the account `""`.
//!
//! - **Use** is dominant-resource share times time: a lease that held
//!   `needs` of `capacity` for `t` ms costs `dominant_share_permille(needs,
//!   capacity) × t`. A nested lease counts only the pools it holds; its
//!   parent's lease holds its cpu, ram and GPU.
//! - **History** is `<admission_dir>/fairshare.json`. [`on_release`] adds a
//!   lease's use to it when the lease ends, under `ledger.lock`, after
//!   decaying what is there with integer half-life decay ([`decay`]). A
//!   missing, unreadable or corrupt file reads as empty.
//! - **[`usage`]** is the history decayed to now plus the use the live leases
//!   have accrued so far, charged against the capacity the last release
//!   recorded (before the first release, live leases are charged nothing).
//!   It copies `[queue.fair_share].weights` and `default_weight` into
//!   [`FairUsage`], because the policy stays `Copy`.
//! - **[`rank`]** orders by use per weight ascending, as a scaled integer.
//!   Equal ranks fall through to the objective and arrival.
//! - **[`cap_holds`]**: with `cap_permille`, a project whose live leases of
//!   the ticket's class hold at least that share of a dimension the ticket
//!   needs, while a project under the cap there waits for it too, is held
//!   with rule `fair.cap` (`HoldKind::Queue`). The decision treats such a
//!   ticket as held: it keeps its place and reserves nothing.
//!
//! With `enabled = false` (the default) every rank is 0, nothing is capped,
//! nothing is read and no file is written: the 0.3 order.
//!
//! `LeaseRelease` carries no fair-share settings, so [`on_release`] decays
//! with the half-life this process last decided with for the same admission
//! dir: every lease is granted by a decision that called [`usage`] first, in
//! the process that later drops it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut_types::admission::{HoldKind, HoldReason, QueueClass, ResourceNeeds};
use blut_types::sched::normalize_project;
use serde::{Deserialize, Serialize};

use super::ledger::LeaseRelease;
use super::queue_policy::{LeaseView, OrderCtx, Policy, Waiting};
use crate::config::broker::policy::FairShareConfig;

/// Whether this build implements fair share.
#[allow(dead_code)] // nothing refuses `[queue.fair_share]`; kept for the gates
pub(crate) const IMPLEMENTED: bool = true;

/// The rule name of a fair-share cap hold.
pub(crate) const FAIR_CAP: &str = "fair.cap";

/// The history file in the admission dir.
pub(crate) const FAIRSHARE_FILE: &str = "fairshare.json";

/// The schema of [`FAIRSHARE_FILE`].
const SCHEMA: &str = "blut.fairshare/v1";

/// Recent use per class and project, and the per-project weights of
/// `[queue.fair_share]` (which travel here, never in the `Copy` policy).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FairUsage {
    /// Decayed use per class, per project, in permille × ms.
    pub(crate) per_class: BTreeMap<QueueClass, BTreeMap<String, u64>>,
    /// `[queue.fair_share].weights`, keyed by normalized project.
    pub(crate) weights: BTreeMap<String, u32>,
    /// `[queue.fair_share].default_weight`.
    pub(crate) default_weight: u32,
}

/// `fairshare.json`: decayed use as of `as_of_ms`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct History {
    schema: String,
    /// When `usage` was last decayed (unix ms).
    as_of_ms: u64,
    /// The half-life it was decayed with (ms), for whoever reads the file.
    half_life_ms: u64,
    /// The capacity of the last release; live leases are charged against it.
    capacity: ResourceNeeds,
    /// Use per class, per project, in permille × ms.
    usage: BTreeMap<QueueClass, BTreeMap<String, u64>>,
}

impl History {
    /// The history under `dir`; empty when the file is missing, unreadable,
    /// corrupt or of another schema.
    fn read(dir: &Path) -> Self {
        std::fs::read(dir.join(FAIRSHARE_FILE))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<History>(&bytes).ok())
            .filter(|h| h.schema == SCHEMA)
            .unwrap_or_default()
    }

    /// Decay every account to `now_ms`, dropping those that reach 0.
    fn decay_to(&mut self, now_ms: u64, half_life_ms: u64) {
        let elapsed = now_ms.saturating_sub(self.as_of_ms);
        for projects in self.usage.values_mut() {
            for value in projects.values_mut() {
                *value = decay(*value, elapsed, half_life_ms);
            }
            projects.retain(|_, v| *v > 0);
        }
        self.usage.retain(|_, projects| !projects.is_empty());
        self.as_of_ms = self.as_of_ms.max(now_ms);
    }

    /// Write it atomically: a temp file renamed over the old one.
    fn write(&self, dir: &Path) -> std::io::Result<()> {
        let body = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        let path = dir.join(FAIRSHARE_FILE);
        let tmp = dir.join(format!(".{FAIRSHARE_FILE}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, &path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }
}

// ── Decay and shares ─────────────────────────────────────────────────────

/// `2^(-i/16)` in Q32, for `i` in `0..=16`.
const POW2_NEG_SIXTEENTHS: [u64; 17] = [
    4_294_967_296,
    4_112_874_773,
    3_938_502_376,
    3_771_522_796,
    3_611_622_603,
    3_458_501_653,
    3_311_872_529,
    3_171_459_999,
    3_037_000_500,
    2_908_241_642,
    2_784_941_738,
    2_666_869_345,
    2_553_802_834,
    2_445_529_972,
    2_341_847_524,
    2_242_560_872,
    2_147_483_648,
];

/// `value × 2^(-elapsed / half_life)`, in integers only: whole half-lives
/// are shifts, and the fraction of one is interpolated linearly between
/// sixteenths of a half-life (relative error below 3·10⁻⁴). A half-life of
/// 0 forgets everything at once.
pub(crate) fn decay(value: u64, elapsed_ms: u64, half_life_ms: u64) -> u64 {
    if elapsed_ms == 0 {
        return value;
    }
    if half_life_ms == 0 {
        return 0;
    }
    let whole = elapsed_ms / half_life_ms;
    if whole >= 64 {
        return 0;
    }
    let shifted = value >> whole;
    // The rest of a half-life, in Q32 of one half-life.
    let frac = (u128::from(elapsed_ms % half_life_ms) << 32) / u128::from(half_life_ms);
    let idx = (frac >> 28) as usize;
    let within = frac & ((1 << 28) - 1);
    let hi = u128::from(POW2_NEG_SIXTEENTHS[idx]);
    let lo = u128::from(POW2_NEG_SIXTEENTHS[idx + 1]);
    let factor = hi - (((hi - lo) * within) >> 28);
    u64::try_from((u128::from(shifted) * factor) >> 32).unwrap_or(u64::MAX)
}

/// One dimension a share is taken of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dim<'a> {
    Cpu,
    Ram,
    Gpu,
    Pool(&'a str),
}

impl Dim<'_> {
    fn get(self, needs: &ResourceNeeds) -> u64 {
        match self {
            Dim::Cpu => u64::from(needs.cpu_millis),
            Dim::Ram => needs.ram_bytes,
            Dim::Gpu => u64::from(needs.gpu.count),
            Dim::Pool(name) => u64::from(needs.pools.get(name).copied().unwrap_or(0)),
        }
    }

    fn name(self) -> String {
        match self {
            Dim::Cpu => "cpu".into(),
            Dim::Ram => "ram".into(),
            Dim::Gpu => "gpu".into(),
            Dim::Pool(name) => name.into(),
        }
    }
}

/// The dimensions of `capacity`: cpu, ram, gpu and each of its pools.
fn dims(capacity: &ResourceNeeds) -> impl Iterator<Item = Dim<'_>> {
    [Dim::Cpu, Dim::Ram, Dim::Gpu]
        .into_iter()
        .chain(capacity.pools.keys().map(|name| Dim::Pool(name)))
}

/// The largest share of `capacity` that `needs` takes in any dimension, in
/// permille, rounded up so any use counts (at most 1000). A dimension the
/// capacity does not have counts nothing.
pub(crate) fn dominant_share_permille(needs: &ResourceNeeds, capacity: &ResourceNeeds) -> u64 {
    dims(capacity)
        .map(|dim| {
            let (need, cap) = (dim.get(needs), dim.get(capacity));
            if need == 0 || cap == 0 {
                0
            } else {
                let share = (u128::from(need) * 1000).div_ceil(u128::from(cap));
                u64::try_from(share.min(1000)).unwrap_or(1000)
            }
        })
        .max()
        .unwrap_or(0)
}

/// The account of `project`: its normalized name, `""` without one.
fn account(project: Option<&str>) -> String {
    project.map(normalize_project).unwrap_or_default()
}

/// What a released lease held on the host: everything, or only its pools
/// when it was nested under a parent lease.
fn held_needs(rel: &LeaseRelease) -> ResourceNeeds {
    if rel.parent.is_none() {
        return rel.needs.clone();
    }
    let mut pools = ResourceNeeds::new();
    pools.pools = rel.needs.pools.clone();
    pools
}

// ── The half-life a release decays with ──────────────────────────────────

/// The half-life (ms) this process last decided with, per admission dir,
/// while fair share is on there.
static DECIDED: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());

fn remember(dir: &Path, half_life_ms: Option<u64>) {
    let mut decided = DECIDED.lock().unwrap_or_else(|p| p.into_inner());
    match half_life_ms {
        Some(ms) => {
            if decided.get(dir) != Some(&ms) {
                decided.insert(dir.to_path_buf(), ms);
            }
        }
        None => {
            decided.remove(dir);
        }
    }
}

fn decided_half_life(dir: &Path) -> Option<u64> {
    DECIDED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(dir)
        .copied()
}

// ── The seams ────────────────────────────────────────────────────────────

/// The usage recorded under `dir` decayed to `now_ms`, plus what the live
/// `leases` have accrued so far, with the weights of `cfg`. Without
/// `cfg.enabled` nothing is read and the usage is empty.
pub(crate) fn usage(
    dir: &Path,
    cfg: &FairShareConfig,
    leases: &[LeaseView],
    now_ms: u64,
) -> FairUsage {
    let half_life_ms = cfg.half_life.as_millis_u64();
    remember(dir, cfg.enabled.then_some(half_life_ms));
    let mut out = FairUsage {
        per_class: BTreeMap::new(),
        weights: cfg
            .weights
            .iter()
            .map(|(project, w)| (normalize_project(project), *w))
            .collect(),
        default_weight: cfg.default_weight,
    };
    if !cfg.enabled {
        return out;
    }
    let mut history = History::read(dir);
    history.decay_to(now_ms, half_life_ms);
    out.per_class = std::mem::take(&mut history.usage);
    for lease in leases {
        let (Some(class), Some(admitted_ms)) = (lease.class, lease.admitted_ms) else {
            continue;
        };
        let accrued = dominant_share_permille(&lease.needs, &history.capacity)
            .saturating_mul(now_ms.saturating_sub(admitted_ms));
        if accrued == 0 {
            continue;
        }
        let value = out
            .per_class
            .entry(class)
            .or_default()
            .entry(account(lease.project.as_deref()))
            .or_default();
        *value = value.saturating_add(accrued);
    }
    out
}

/// The fair-share rank of a ticket of `class` in `project`: smaller runs
/// first. It is the project's use in that class per weight, scaled by 2^32:
/// `use × 2^32 / weight`, so a weight of 2 halves it. A project with no use
/// ranks 0 whatever its weight; one with use and weight 0 ranks last. 0 for
/// everyone while fair share is off.
pub(crate) fn rank(
    class: QueueClass,
    project: Option<&str>,
    usage: &FairUsage,
    policy: &Policy,
) -> u128 {
    if !policy.fair.enabled {
        return 0;
    }
    let account = account(project);
    let used = usage
        .per_class
        .get(&class)
        .and_then(|projects| projects.get(&account))
        .copied()
        .unwrap_or(0);
    if used == 0 {
        return 0;
    }
    let weight = usage
        .weights
        .get(&account)
        .copied()
        .unwrap_or(usage.default_weight);
    if weight == 0 {
        return u128::MAX;
    }
    (u128::from(used) << 32) / u128::from(weight)
}

/// The holds of a ticket whose project is over its cap in its class: the
/// project's live leases of `t.class` hold at least `cap_permille` of a
/// dimension `t` needs, and an unheld ticket of the same class, from a
/// project under the cap in that dimension, needs it too. Nested tickets are
/// never capped and never count as waiting.
pub(crate) fn cap_holds(t: &Waiting, ctx: &OrderCtx<'_>, policy: &Policy) -> Vec<HoldReason> {
    let Some(cap_permille) = policy.fair.cap_permille else {
        return Vec::new();
    };
    if !policy.fair.enabled || t.nested {
        return Vec::new();
    }
    let capacity = ctx.capacity;
    // What each project's leases of this class hold.
    let mut held: BTreeMap<String, Vec<&ResourceNeeds>> = BTreeMap::new();
    for lease in ctx.leases.iter().filter(|l| l.class == Some(t.class)) {
        held.entry(account(lease.project.as_deref()))
            .or_default()
            .push(&lease.needs);
    }
    let used = |project: &str, dim: Dim<'_>| -> u64 {
        held.get(project).map_or(0, |needs| {
            needs
                .iter()
                .fold(0u64, |acc, n| acc.saturating_add(dim.get(n)))
        })
    };
    let over = |used: u64, dim: Dim<'_>| -> bool {
        u128::from(used) * 1000 >= u128::from(cap_permille) * u128::from(dim.get(capacity))
    };
    let me = account(t.meta.project.as_deref());
    // cpu and ram count only where the class is gated on them
    // (`[queue.admission]`): an ungated need is never a reason to wait.
    let gates = policy.gates.of(Some(t.class));
    let gated = |dim: Dim<'_>| match dim {
        Dim::Cpu => gates.cpu,
        Dim::Ram => gates.ram,
        Dim::Gpu | Dim::Pool(_) => true,
    };
    for dim in dims(capacity) {
        let cap = dim.get(capacity);
        let mine = used(&me, dim);
        if !gated(dim) || dim.get(&t.needs) == 0 || cap == 0 || !over(mine, dim) {
            continue;
        }
        let rival = ctx.waiting.iter().find_map(|u| {
            if u.class != t.class || u.held || u.nested || dim.get(&u.needs) == 0 {
                return None;
            }
            let theirs = account(u.meta.project.as_deref());
            (theirs != me && !over(used(&theirs, dim), dim)).then_some(theirs)
        });
        let Some(rival) = rival else {
            continue;
        };
        let shown = |p: &str| {
            if p.is_empty() {
                "(no project)".to_string()
            } else {
                p.to_string()
            }
        };
        return vec![
            HoldReason::new(FAIR_CAP, HoldKind::Queue)
                .with_resource(dim.name())
                .with_current(mine as f64 * 100.0 / cap as f64)
                .with_limit("<", f64::from(cap_permille) / 10.0)
                .with_unit("%")
                .with_reason(format!(
                    "project {} holds its cap of {} in class {} while {} waits",
                    shown(&me),
                    dim.name(),
                    t.class,
                    shown(&rival)
                )),
        ];
    }
    Vec::new()
}

/// Record a released lease's use (the caller holds `ledger.lock`): decay
/// `fairshare.json` to the release and add the lease's dominant share times
/// the time it was held. Nothing happens unless this process decided with
/// fair share on for `dir`. A corrupt file is replaced; a write that fails
/// is logged and dropped.
pub(crate) fn on_release(dir: &Path, rel: &LeaseRelease) {
    let Some(half_life_ms) = decided_half_life(dir) else {
        return;
    };
    let mut history = History::read(dir);
    history.decay_to(rel.released_ms, half_life_ms);
    let amount = dominant_share_permille(&held_needs(rel), &rel.capacity)
        .saturating_mul(rel.released_ms.saturating_sub(rel.admitted_ms));
    if amount > 0 {
        let value = history
            .usage
            .entry(rel.class)
            .or_default()
            .entry(account(rel.meta.project.as_deref()))
            .or_default();
        *value = value.saturating_add(amount);
    }
    history.schema = SCHEMA.to_string();
    history.half_life_ms = half_life_ms;
    history.capacity = rel.capacity.clone();
    if let Err(e) = history.write(dir) {
        tracing::warn!(
            "fair share: write {}: {e}",
            dir.join(FAIRSHARE_FILE).display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::queue_policy::{Decision, FairPolicy, decide, queue_order};
    use crate::config::broker::policy::ConfigDuration;
    use blut_types::sched::{BackfillMode, LeaseParentRef, TicketMeta};
    use proptest::prelude::*;

    const HOUR: u64 = 3_600_000;
    const HALF_LIFE: u64 = 6 * HOUR;
    const A: &str = "github.com/o/a";
    const B: &str = "github.com/o/b";
    const C: &str = "github.com/o/c";

    fn config(enabled: bool) -> FairShareConfig {
        FairShareConfig {
            enabled,
            half_life: ConfigDuration::from_secs(HALF_LIFE / 1000),
            ..FairShareConfig::default()
        }
    }

    fn fair_policy(cap_permille: Option<u16>) -> Policy {
        Policy {
            fair: FairPolicy {
                enabled: true,
                half_life_ms: HALF_LIFE,
                default_weight: 1,
                cap_permille,
            },
            ..Policy::legacy()
        }
    }

    fn needs(spec: &str) -> ResourceNeeds {
        spec.parse().expect("needs parse")
    }

    fn of(project: &str) -> TicketMeta {
        TicketMeta::new().with_project(project)
    }

    fn ticket(id: &str, class: QueueClass, spec: &str, at: u64, project: &str) -> Waiting {
        Waiting::new(id, class, needs(spec), at).with_meta(of(project))
    }

    fn lease(class: QueueClass, spec: &str, project: &str, admitted_ms: u64) -> LeaseView {
        LeaseView {
            needs: needs(spec),
            class: Some(class),
            project: Some(project.to_string()),
            admitted_ms: Some(admitted_ms),
            ..LeaseView::default()
        }
    }

    fn release(
        class: QueueClass,
        spec: &str,
        project: &str,
        capacity: &ResourceNeeds,
        admitted_ms: u64,
        released_ms: u64,
    ) -> LeaseRelease {
        LeaseRelease {
            job_id: "j".into(),
            node_idx: 0,
            lease_id: format!("{admitted_ms}-l"),
            class,
            needs: needs(spec),
            meta: of(project),
            admitted_ms,
            released_ms,
            p80_ms: None,
            timeout_ms: None,
            backfilled: false,
            capacity: capacity.clone(),
            parent: None,
        }
    }

    fn history(dir: &Path) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(dir.join(FAIRSHARE_FILE)).unwrap()).unwrap()
    }

    fn ids(order: &[&Waiting]) -> Vec<String> {
        order.iter().map(|t| t.id.clone()).collect()
    }

    fn order_of(tickets: &[Waiting], fair: &FairUsage, policy: &Policy, now: u64) -> Vec<String> {
        let capacity = ResourceNeeds::new();
        let ctx = OrderCtx {
            capacity: &capacity,
            leases: &[],
            waiting: tickets,
            fair,
            now_ms: now,
        };
        ids(&queue_order(&ctx, policy))
    }

    fn rules(d: &Decision) -> Vec<String> {
        match d {
            Decision::Hold(h) => h.iter().map(|h| h.rule.clone()).collect(),
            Decision::Admit { .. } => vec!["admit".into()],
            Decision::Refuse(m) => vec![format!("refuse: {m}")],
        }
    }

    // ── Decay ────────────────────────────────────────────────────────────

    #[test]
    fn decay_matches_the_reference_table_at_whole_half_lives() {
        // (value, half-lives, expected): v >> k, exactly.
        for (value, halves, want) in [
            (1_000_000u64, 0u64, 1_000_000u64),
            (1_000_000, 1, 500_000),
            (1_000_000, 2, 250_000),
            (1_000_000, 10, 976),
            (1 << 40, 10, 1 << 30),
            (u64::MAX, 1, u64::MAX >> 1),
            (u64::MAX, 10, u64::MAX >> 10),
            (7, 2, 1),
        ] {
            for half_life in [1_000, HALF_LIFE, 7 * 24 * HOUR] {
                assert_eq!(
                    decay(value, halves * half_life, half_life),
                    want,
                    "{value} after {halves} half-lives of {half_life} ms"
                );
            }
        }
        assert_eq!(decay(u64::MAX, 64 * HALF_LIFE, HALF_LIFE), 0);
        assert_eq!(decay(5, 0, 0), 5, "nothing elapsed");
        assert_eq!(decay(5, 1, 0), 0, "a half-life of 0 forgets at once");
    }

    #[test]
    fn the_table_is_two_to_the_minus_sixteenths() {
        for (i, q) in POW2_NEG_SIXTEENTHS.iter().enumerate() {
            let want = (2f64.powf(-(i as f64) / 16.0) * 4_294_967_296.0).round();
            assert_eq!(*q as f64, want, "entry {i}");
        }
    }

    /// How far `decay` may be from `value · 2^(-t/h)`: 3·10⁻⁴ of it for the
    /// table's linear interpolation, plus 2 for the two truncations to an
    /// integer (`value >> whole` and the final Q32 product, each under 1).
    fn decay_is_close(value: u64, elapsed: u64, half_life: u64) -> Result<(), String> {
        let got = decay(value, elapsed, half_life) as f64;
        let want = value as f64 * 2f64.powf(-(elapsed as f64) / half_life as f64);
        if (got - want).abs() < 3e-4 * want + 2.0 {
            Ok(())
        } else {
            Err(format!("{got} vs {want}"))
        }
    }

    #[test]
    fn decay_near_the_integer_floor_is_off_by_truncation_only() {
        // proptest's minimal failing inputs from CI (issue #244): a few
        // thousand left after many half-lives, where truncating to an
        // integer alone is a relative error above 3·10⁻⁴.
        for (value, elapsed, half_life, got) in [
            (627_591_121_033_285, 42_422_856, 1_082_464, 999),
            (135_512_691_580_970, 33_683_211, 910_859, 999),
            (190_272_439_246_883, 62_687_605, 1_673_060, 1000),
        ] {
            assert_eq!(decay(value, elapsed, half_life), got);
            decay_is_close(value, elapsed, half_life).unwrap();
        }
    }

    proptest! {
        /// Between whole half-lives the decay is within 3·10⁻⁴ (plus the
        /// integer truncation) of `2^(-t/h)`, and it never grows with time.
        #[test]
        fn decay_is_close_and_monotone(
            value in 1_000_000u64..1_000_000_000_000_000,
            elapsed in 0u64..(20 * HOUR),
            more in 0u64..HOUR,
            half_life in 1_000u64..(48 * HOUR),
        ) {
            decay_is_close(value, elapsed, half_life).map_err(TestCaseError::fail)?;
            prop_assert!(decay(value, elapsed + more, half_life) <= decay(value, elapsed, half_life));
        }
    }

    // ── Shares ───────────────────────────────────────────────────────────

    #[test]
    fn the_dominant_share_is_the_largest_and_rounds_up() {
        let mut host = needs("cpu=4,ram=16G,gpu=2");
        host.pools.insert("lic".into(), 3);
        for (spec, want) in [
            ("cpu=1", 250),
            ("cpu=1,ram=8G", 500),
            ("gpu=1", 500),
            ("pool=lic", 334),
            ("cpu=0.001", 1),
            ("cpu=8", 1000),
            ("pool=other", 0),
            ("cpu=0", 0),
        ] {
            assert_eq!(dominant_share_permille(&needs(spec), &host), want, "{spec}");
        }
        assert_eq!(
            dominant_share_permille(&needs("cpu=1"), &ResourceNeeds::new()),
            0,
            "nothing is a share of no capacity"
        );
    }

    // ── History ──────────────────────────────────────────────────────────

    #[test]
    fn a_release_is_recorded_decayed_and_per_normalized_project() {
        let dir = tempfile::tempdir().unwrap();
        let host = needs("cpu=4,ram=16G");
        usage(dir.path(), &config(true), &[], 0);
        // Two spellings of one repository are one account.
        let first = release(
            QueueClass::Batch,
            "cpu=2",
            "git@github.com:o/r.git",
            &host,
            0,
            1_000,
        );
        on_release(dir.path(), &first);
        let file = history(dir.path());
        assert_eq!(file["schema"], SCHEMA);
        assert_eq!(file["usage"]["batch"]["github.com/o/r"], 500_000);
        assert_eq!(file["half_life_ms"], HALF_LIFE);
        assert_eq!(file["capacity"]["cpu_millis"], 4_000);
        // One half-life later the first release counts half.
        let second = release(
            QueueClass::Batch,
            "cpu=4",
            "https://github.com/o/r",
            &host,
            1_000 + HALF_LIFE - 1_000,
            1_000 + HALF_LIFE,
        );
        on_release(dir.path(), &second);
        let file = history(dir.path());
        assert_eq!(
            file["usage"]["batch"]["github.com/o/r"],
            250_000 + 1_000_000
        );
        assert_eq!(file["as_of_ms"], 1_000 + HALF_LIFE);
        let fair = usage(dir.path(), &config(true), &[], 1_000 + 2 * HALF_LIFE);
        assert_eq!(
            fair.per_class[&QueueClass::Batch]["github.com/o/r"],
            (250_000 + 1_000_000) / 2
        );
    }

    #[test]
    fn a_nested_release_counts_its_pools_and_no_project_is_one_account() {
        let dir = tempfile::tempdir().unwrap();
        let mut host = needs("cpu=4,ram=16G");
        host.pools.insert("lic".into(), 2);
        usage(dir.path(), &config(true), &[], 0);
        let mut nested = release(QueueClass::Ci, "cpu=4,pool=lic", A, &host, 0, 1_000);
        nested.parent = Some(LeaseParentRef::new("p-lease", "parent", 0));
        on_release(dir.path(), &nested);
        let mut anonymous = release(QueueClass::Ci, "cpu=1", A, &host, 0, 1_000);
        anonymous.meta = TicketMeta::new();
        on_release(dir.path(), &anonymous);
        let file = history(dir.path());
        assert_eq!(file["usage"]["ci"][A], 500 * 1_000, "the pool, not the cpu");
        assert_eq!(file["usage"]["ci"][""], 250 * 1_000);
    }

    #[test]
    fn nothing_is_recorded_unless_this_process_decided_with_fair_share_on() {
        let host = needs("cpu=4");
        let never = tempfile::tempdir().unwrap();
        on_release(
            never.path(),
            &release(QueueClass::Batch, "cpu=4", A, &host, 0, 1_000),
        );
        assert!(!never.path().join(FAIRSHARE_FILE).exists());

        let off = tempfile::tempdir().unwrap();
        usage(off.path(), &config(true), &[], 0);
        let fair = usage(off.path(), &config(false), &[], 0);
        assert!(fair.per_class.is_empty());
        on_release(
            off.path(),
            &release(QueueClass::Batch, "cpu=4", A, &host, 0, 1_000),
        );
        assert!(
            !off.path().join(FAIRSHARE_FILE).exists(),
            "the last decision had fair share off"
        );
    }

    #[test]
    fn live_leases_accrue_against_the_recorded_capacity() {
        let dir = tempfile::tempdir().unwrap();
        let live = [lease(QueueClass::Batch, "cpu=2", A, 0)];
        let fair = usage(dir.path(), &config(true), &live, 1_000);
        assert!(
            fair.per_class.is_empty(),
            "no capacity is recorded before the first release"
        );
        let host = needs("cpu=4");
        on_release(
            dir.path(),
            &release(QueueClass::Ci, "cpu=4", B, &host, 0, 10),
        );
        let fair = usage(dir.path(), &config(true), &live, 1_000);
        assert_eq!(fair.per_class[&QueueClass::Batch][A], 500 * 1_000);
        assert_eq!(
            fair.per_class[&QueueClass::Ci][B],
            decay(1_000 * 10, 1_000 - 10, HALF_LIFE),
            "history is decayed from the release to now"
        );
    }

    #[test]
    fn a_corrupt_history_falls_back_to_the_base_order() {
        let dir = tempfile::tempdir().unwrap();
        let tickets = [
            ticket("a", QueueClass::Batch, "cpu=1", 0, A),
            ticket("b", QueueClass::Batch, "cpu=1", 1, B),
            ticket("c", QueueClass::Batch, "cpu=1", 2, C),
        ];
        let policy = fair_policy(None);
        let now = 10;
        let base = order_of(&tickets, &FairUsage::default(), &Policy::legacy(), now);
        assert_eq!(base, ["a", "b", "c"]);
        // A readable history moves `a` back: the fallback is not vacuous.
        usage(dir.path(), &config(true), &[], 0);
        on_release(
            dir.path(),
            &release(QueueClass::Batch, "cpu=1", A, &needs("cpu=1"), 0, 5),
        );
        let fair = usage(dir.path(), &config(true), &[], now);
        assert_eq!(order_of(&tickets, &fair, &policy, now), ["b", "c", "a"]);
        for junk in [
            &b"{\"schema\": \"blut.fairshare/v1\", \"usage\": {\"batch\": {"[..],
            b"",
            b"[1, 2, 3]",
            b"{\"schema\": \"blut.fairshare/v9\", \"usage\": {\"batch\": {\"github.com/o/a\": 5}}}",
            b"{\"schema\": \"blut.fairshare/v1\", \"usage\": {\"nightly\": {\"x\": 5}}}",
            b"\xff\xfe not utf-8",
        ] {
            std::fs::write(dir.path().join(FAIRSHARE_FILE), junk).unwrap();
            let fair = usage(dir.path(), &config(true), &[], now);
            assert!(fair.per_class.is_empty(), "{junk:?}");
            assert_eq!(order_of(&tickets, &fair, &policy, now), base, "{junk:?}");
        }
        // The next release replaces the corrupt file.
        on_release(
            dir.path(),
            &release(QueueClass::Batch, "cpu=1", B, &needs("cpu=1"), 0, 5),
        );
        assert_eq!(history(dir.path())["usage"]["batch"][B], 5_000);
    }

    // ── Rank ─────────────────────────────────────────────────────────────

    #[test]
    fn weights_come_from_fair_usage_and_halve_the_rank() {
        let dir = tempfile::tempdir().unwrap();
        usage(dir.path(), &config(true), &[], 0);
        on_release(
            dir.path(),
            &release(QueueClass::Batch, "cpu=1", A, &needs("cpu=4"), 0, 60_000),
        );
        let policy = fair_policy(None);
        let one = usage(dir.path(), &config(true), &[], 60_000);
        let mut weighted = config(true);
        // Any spelling of the repository names it.
        weighted
            .weights
            .insert("https://github.com/o/a.git".into(), 2);
        let two = usage(dir.path(), &weighted, &[], 60_000);
        assert_eq!(two.weights.get(A), Some(&2));
        let r1 = rank(QueueClass::Batch, Some(A), &one, &policy);
        let r2 = rank(QueueClass::Batch, Some(A), &two, &policy);
        assert!(r1 > 0);
        assert_eq!(r2 * 2, r1, "same policy, weight 2 halves the rank");
        // default_weight also comes from the config, through FairUsage.
        let mut heavy = config(true);
        heavy.default_weight = 4;
        let four = usage(dir.path(), &heavy, &[], 60_000);
        assert_eq!(rank(QueueClass::Batch, Some(A), &four, &policy) * 4, r1);
        // Weight 0 ranks last once it has use, and 0 before.
        let mut zero = config(true);
        zero.default_weight = 0;
        let zero = usage(dir.path(), &zero, &[], 60_000);
        assert_eq!(rank(QueueClass::Batch, Some(A), &zero, &policy), u128::MAX);
        assert_eq!(rank(QueueClass::Batch, Some(B), &zero, &policy), 0);
        // Off, everything ranks 0.
        assert_eq!(rank(QueueClass::Batch, Some(A), &one, &Policy::legacy()), 0);
    }

    #[test]
    fn after_six_hours_of_batch_a_projects_ci_tickets_rank_like_a_fresh_projects() {
        let dir = tempfile::tempdir().unwrap();
        let host = needs("cpu=4");
        usage(dir.path(), &config(true), &[], 0);
        on_release(
            dir.path(),
            &release(QueueClass::Batch, "cpu=4", A, &host, 0, 6 * HOUR),
        );
        // A batch lease is still running too.
        let live = [lease(QueueClass::Batch, "cpu=4", A, 0)];
        let now = 6 * HOUR;
        let fair = usage(dir.path(), &config(true), &live, now);
        let policy = fair_policy(None);
        assert!(rank(QueueClass::Batch, Some(A), &fair, &policy) > 0);
        assert_eq!(
            rank(QueueClass::Ci, Some(A), &fair, &policy),
            rank(QueueClass::Ci, Some(B), &fair, &policy)
        );
        assert_eq!(rank(QueueClass::Ci, Some(A), &fair, &policy), 0);
        let tickets = [
            ticket("a-ci", QueueClass::Ci, "cpu=1", now, A),
            ticket("b-ci", QueueClass::Ci, "cpu=1", now + 1, B),
        ];
        assert_eq!(
            order_of(&tickets, &fair, &policy, now + 2),
            ["a-ci", "b-ci"]
        );
    }

    // ── The flood ────────────────────────────────────────────────────────

    /// Run `tickets` one at a time on a one-core host, `run_ms` each, with the
    /// real `queue_order` and `decide`, recording each release with
    /// `on_release`. The ids in admission order.
    fn flood(cfg: &FairShareConfig, policy: &Policy, mut waiting: Vec<Waiting>) -> Vec<String> {
        let dir = tempfile::tempdir().unwrap();
        let host = needs("cpu=1");
        let run_ms = 60_000;
        let mut now = 1_000;
        let mut admitted = Vec::new();
        while !waiting.is_empty() {
            let fair = usage(dir.path(), cfg, &[], now);
            let ctx = OrderCtx {
                capacity: &host,
                leases: &[],
                waiting: &waiting,
                fair: &fair,
                now_ms: now,
            };
            let pick = queue_order(&ctx, policy)
                .into_iter()
                .find(|t| matches!(decide(&ctx, t, policy), Decision::Admit { .. }))
                .expect("an idle host admits a ticket")
                .clone();
            waiting.retain(|t| t.id != pick.id);
            let rel = LeaseRelease {
                meta: pick.meta.clone(),
                ..release(pick.class, "cpu=1", "", &host, now, now + run_ms)
            };
            now += run_ms;
            on_release(dir.path(), &rel);
            admitted.push(pick.id);
        }
        admitted
    }

    /// 50 tickets of `A`, then 2 each of `B` and `C`, all filed at once.
    fn flood_tickets() -> Vec<Waiting> {
        let mut tickets: Vec<Waiting> = (1..=50)
            .map(|i| ticket(&format!("a{i:02}"), QueueClass::Batch, "cpu=1", 0, A))
            .collect();
        for p in ["b", "c"] {
            for i in 1..=2 {
                let project = if p == "b" { B } else { C };
                tickets.push(ticket(
                    &format!("{p}{i}"),
                    QueueClass::Batch,
                    "cpu=1",
                    0,
                    project,
                ));
            }
        }
        tickets
    }

    /// The 1-based admission position of `id`.
    fn position(order: &[String], id: &str) -> usize {
        order.iter().position(|x| x == id).unwrap() + 1
    }

    #[test]
    fn a_flood_from_one_project_does_not_starve_the_small_ones() {
        // Without fair share the small projects wait for all 50.
        let base = flood(&config(false), &Policy::legacy(), flood_tickets());
        assert_eq!(position(&base, "b1"), 51);

        // Equal weights: round robin while all three wait.
        let fair = flood(&config(true), &fair_policy(None), flood_tickets());
        assert_eq!(fair[..6], ["a01", "b1", "c1", "a02", "b2", "c2"]);

        // The k-th ticket of a small project is admitted within its
        // weight-proportional share of the admissions: by k × W / w.
        for (weights, sum) in [([1u32, 1, 1], 3usize), ([2, 1, 1], 4), ([1, 2, 1], 4)] {
            let mut cfg = config(true);
            for (project, w) in [A, B, C].into_iter().zip(weights) {
                cfg.weights.insert(project.to_string(), w);
            }
            let order = flood(&cfg, &fair_policy(None), flood_tickets());
            for (p, w) in [("b", weights[1]), ("c", weights[2])] {
                for k in 1..=2usize {
                    let bound = (k * sum).div_ceil(w as usize);
                    let at = position(&order, &format!("{p}{k}"));
                    assert!(
                        at <= bound,
                        "{weights:?}: {p}{k} at {at} > {bound}: {order:?}"
                    );
                }
            }
        }
    }

    // ── The cap ──────────────────────────────────────────────────────────

    fn ctx<'a>(
        capacity: &'a ResourceNeeds,
        waiting: &'a [Waiting],
        leases: &'a [LeaseView],
        fair: &'a FairUsage,
    ) -> OrderCtx<'a> {
        OrderCtx {
            capacity,
            leases,
            waiting,
            fair,
            now_ms: 10,
        }
    }

    #[test]
    fn the_cap_holds_only_while_another_project_waits_and_reserves_nothing() {
        let host = needs("cpu=4,ram=16G");
        let leases = [lease(QueueClass::Batch, "cpu=2", A, 0)];
        let a2 = ticket("a2", QueueClass::Batch, "cpu=2", 0, A);
        let b1 = ticket("b1", QueueClass::Batch, "cpu=2", 1, B);
        // B's history puts its ticket behind A's.
        let mut fair = FairUsage {
            default_weight: 1,
            ..FairUsage::default()
        };
        fair.per_class
            .entry(QueueClass::Batch)
            .or_default()
            .insert(B.into(), 1 << 40);
        let capped = fair_policy(Some(500));

        // Alone, A's ticket is not capped: it fits and starts.
        let alone = [a2.clone()];
        let c = ctx(&host, &alone, &leases, &fair);
        assert_eq!(rules(&decide(&c, &a2, &capped)), ["admit"]);

        // With B waiting, A (at 50% of cpu in batch) is held by fair.cap.
        let both = [a2.clone(), b1.clone()];
        let c = ctx(&host, &both, &leases, &fair);
        assert_eq!(ids(&queue_order(&c, &capped)), ["a2", "b1"]);
        let Decision::Hold(holds) = decide(&c, &a2, &capped) else {
            panic!("A's ticket is capped");
        };
        assert_eq!(holds.len(), 1);
        assert_eq!(holds[0].rule, FAIR_CAP);
        assert_eq!(holds[0].kind, HoldKind::Queue);
        assert_eq!(holds[0].resource, "cpu");
        assert_eq!((holds[0].current, holds[0].limit), (Some(50.0), Some(50.0)));
        assert_eq!(
            holds[0].to_string(),
            "held by fair.cap: 50% (limit < 50%) - project github.com/o/a holds its cap of \
             cpu in class batch while github.com/o/b waits"
        );
        // ...and reserves nothing: B's ticket behind it starts.
        assert!(matches!(decide(&c, &b1, &capped), Decision::Admit { .. }));
        // Without the cap, A's ticket reserves its cpu and B waits behind it.
        let uncapped = fair_policy(None);
        assert_eq!(ids(&queue_order(&c, &uncapped)), ["a2", "b1"]);
        assert_eq!(rules(&decide(&c, &b1, &uncapped)), ["queue.order"]);
        // Under the cap, or with fair share off, nothing is held.
        assert!(cap_holds(&a2, &c, &fair_policy(Some(501))).is_empty());
        let mut off = capped;
        off.fair.enabled = false;
        assert!(cap_holds(&a2, &c, &off).is_empty());

        // A held rival does not wait.
        let held = [a2.clone(), b1.clone().with_held(true)];
        let c = ctx(&host, &held, &leases, &fair);
        assert_eq!(rules(&decide(&c, &a2, &capped)), ["admit"]);
        // Nor does a nested one, and a nested ticket is never capped.
        let nested = [a2.clone(), b1.clone().with_nested(true)];
        let c = ctx(&host, &nested, &leases, &fair);
        assert_eq!(rules(&decide(&c, &a2, &capped)), ["admit"]);
        let a_nested = a2.clone().with_nested(true);
        let with_b = [a_nested.clone(), b1.clone()];
        let c = ctx(&host, &with_b, &leases, &fair);
        assert!(cap_holds(&a_nested, &c, &capped).is_empty());
        // A rival that needs another dimension does not compete.
        let ram = [a2.clone(), ticket("b1", QueueClass::Batch, "ram=1G", 1, B)];
        let c = ctx(&host, &ram, &leases, &fair);
        assert!(cap_holds(&a2, &c, &capped).is_empty());
        // A rival of another class does not compete, and leases of another
        // class do not count.
        let ci = [a2.clone(), ticket("b1", QueueClass::Ci, "cpu=2", 1, B)];
        let c = ctx(&host, &ci, &leases, &fair);
        assert!(cap_holds(&a2, &c, &capped).is_empty());
        let ci_leases = [lease(QueueClass::Ci, "cpu=2", A, 0)];
        let c = ctx(&host, &both, &ci_leases, &fair);
        assert!(cap_holds(&a2, &c, &capped).is_empty());
        // A rival over the cap itself does not count: both may go on.
        let both_over = [
            lease(QueueClass::Batch, "cpu=1", A, 0),
            lease(QueueClass::Batch, "cpu=1", B, 0),
        ];
        let c = ctx(&host, &both, &both_over, &fair);
        assert!(cap_holds(&a2, &c, &fair_policy(Some(250))).is_empty());
        let a_over = [lease(QueueClass::Batch, "cpu=1", A, 0)];
        let c = ctx(&host, &both, &a_over, &fair);
        assert!(!cap_holds(&a2, &c, &fair_policy(Some(250))).is_empty());
    }

    // ── Never over-committing ────────────────────────────────────────────

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
        ]
    }

    fn arb_needs() -> impl Strategy<Value = ResourceNeeds> {
        (0u32..=4, 0u64..=8, 0u32..=2, 0u32..=1).prop_map(|(cpu, ram, gpu, lic)| {
            let mut n = ResourceNeeds::new()
                .with_cpu_millis(cpu * 500)
                .with_ram_bytes(ram << 30)
                .with_gpu(gpu, 0);
            if lic > 0 {
                n.pools.insert("lic".into(), lic);
            }
            n
        })
    }

    const PROJECTS: [&str; 3] = [A, B, C];

    proptest! {
        /// Admitting every ticket the policy admits, with fair share and a
        /// cap on, in any order of asking, never puts more in use than the
        /// capacity.
        #[test]
        fn never_over_commits_with_fair_share_on(
            specs in prop::collection::vec(
                (arb_class(), arb_needs(), 0u64..2_000_000, any::<bool>(), 0usize..3),
                1..8,
            ),
            used in prop::collection::vec(0u64..1_000_000_000, 3),
            weights in prop::collection::vec(0u32..4, 3),
            cap in prop::option::of(1u16..=1000),
            backfill in any::<bool>(),
            now in 0u64..4_000_000,
        ) {
            let mut tickets: Vec<Waiting> = specs
                .into_iter()
                .enumerate()
                .map(|(i, (class, needs, at, held, p))| {
                    Waiting::new(format!("t{i}"), class, needs, at)
                        .with_held(held)
                        .with_meta(of(PROJECTS[p]))
                })
                .collect();
            let mut fair = FairUsage { default_weight: 1, ..FairUsage::default() };
            for (i, project) in PROJECTS.iter().enumerate() {
                for class in [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch] {
                    fair.per_class.entry(class).or_default().insert(project.to_string(), used[i]);
                }
                fair.weights.insert(project.to_string(), weights[i]);
            }
            let policy = Policy {
                backfill: BackfillMode::from_bool(backfill),
                ..fair_policy(cap)
            };
            let mut host = ResourceNeeds::new()
                .with_cpu_millis(4000)
                .with_ram_bytes(16 << 30)
                .with_gpu(2, u64::MAX);
            host.pools.insert("lic".into(), 1);
            let mut leases: Vec<LeaseView> = Vec::new();
            for _round in 0..3 {
                let mut i = 0;
                while i < tickets.len() {
                    let candidate = tickets[i].clone();
                    let ctx = OrderCtx {
                        capacity: &host,
                        leases: &leases,
                        waiting: &tickets,
                        fair: &fair,
                        now_ms: now,
                    };
                    if let Decision::Admit { .. } = decide(&ctx, &candidate, &policy) {
                        leases.push(LeaseView {
                            needs: candidate.needs.clone(),
                            class: Some(candidate.class),
                            project: candidate.meta.project.clone(),
                            admitted_ms: Some(now),
                            ..LeaseView::default()
                        });
                        tickets.remove(i);
                        for dim in dims(&host) {
                            let sum = leases.iter().fold(0u64, |acc, l| acc + dim.get(&l.needs));
                            prop_assert!(sum <= dim.get(&host), "{dim:?}: {leases:?}");
                        }
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }
}
