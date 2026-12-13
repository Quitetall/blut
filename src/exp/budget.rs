// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Projects, reserves and caps what a trial may use.
//! Written by package EX-budget (docs/EXPERIMENTS.md §9, "EX-budget").
//!
//! Everything here is a pure function over an [`ExpLedgerRead`], a job
//! directory or numbers the caller gives, so the submit and the trial driver
//! can call it inside [`ExpLedger::append_checked`] or [`ExpLedger::update`]
//! and two writers never both spend the last of a budget.
//!
//! **Units.** Budgets, reservations and `TrialEnded.gpu_ms` are GPU
//! milliseconds. Duration estimates (`broker::history::estimate_node`) and
//! node timeouts are wall-clock milliseconds. The two meet only through
//! [`gpu_ms_of_wall`], [`wall_ms_ceil`] and [`wall_ms_floor`]:
//! `gpu_ms = wall_ms × gpu_count`. A reservation rounds up and a ceiling
//! rounds down.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use blut_types::experiment::{
    BudgetSpec, ExpRecord, StateChange, TrialOutcome, TrialRefusal, TrialRole, TrialStarted,
};
use blut_types::queue::Estimate;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ledger::{ExpLedger, ExpLedgerRead};
use crate::broker::admission::AdmitDecision;
use crate::broker::history::{EstimateKey, estimate_node};
use crate::cost::{self, CostRow};
use crate::error::Result;

/// One hour in milliseconds.
pub const MS_PER_HOUR: u64 = 3_600_000;
/// The margin on a preflight's training estimate: × 1.2, as `6 / 5`.
pub const PREFLIGHT_MARGIN: (u64, u64) = (6, 5);
/// The shortest default timeout of a script trial.
pub const SCRIPT_TIMEOUT_FLOOR_MS: u64 = MS_PER_HOUR;
/// The default timeout of a script trial with no estimate.
pub const SCRIPT_TIMEOUT_UNKNOWN_MS: u64 = 24 * MS_PER_HOUR;
/// The timeout factor used when the spec's is not a positive number.
pub const DEFAULT_TIMEOUT_FACTOR: f64 = 3.0;
/// The code a refusal for want of any estimate carries in its hint.
pub const NO_ESTIMATE: &str = "budget.no_estimate";

// ── units ────────────────────────────────────────────────────────────

/// GPU time of `wall_ms` on `gpu_count` devices. Saturates.
pub fn gpu_ms_of_wall(wall_ms: u64, gpu_count: u32) -> u64 {
    wall_ms.saturating_mul(u64::from(gpu_count))
}

/// Wall time of `gpu_ms` spread over `gpu_count` devices, rounded up. Zero
/// devices give zero.
pub fn wall_ms_ceil(gpu_ms: u64, gpu_count: u32) -> u64 {
    match gpu_count {
        0 => 0,
        n => gpu_ms.div_ceil(u64::from(n)),
    }
}

/// Wall time of `gpu_ms` spread over `gpu_count` devices, rounded down. Zero
/// devices give zero.
pub fn wall_ms_floor(gpu_ms: u64, gpu_count: u32) -> u64 {
    match gpu_count {
        0 => 0,
        n => gpu_ms / u64::from(n),
    }
}

/// The GPU budget in GPU-ms, `None` when it is unlimited. An infinite
/// `gpu_hours` is unlimited; a negative or NaN one allows nothing (a broken
/// limit fails closed).
pub fn gpu_ms_limit(spec: &BudgetSpec) -> Option<u64> {
    let hours = spec.gpu_hours?;
    if hours.is_nan() || hours < 0.0 {
        return Some(0);
    }
    if hours.is_infinite() {
        return None;
    }
    // `as` saturates for a float beyond u64.
    Some((hours * MS_PER_HOUR as f64).round() as u64)
}

fn timeout_factor(spec: &BudgetSpec) -> f64 {
    let f = spec.timeout_factor;
    if f.is_finite() && f > 0.0 {
        f
    } else {
        DEFAULT_TIMEOUT_FACTOR
    }
}

/// `ms × factor`, rounded down, saturating.
fn scale_floor(ms: u64, factor: f64) -> u64 {
    (ms as f64 * factor).floor() as u64
}

/// The nearest-rank 80th percentile of `values`, `None` when empty.
pub fn p80(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let rank = (sorted.len() * 80).div_ceil(100).max(1);
    sorted.get(rank - 1).copied()
}

// ── inputs and results ───────────────────────────────────────────────

/// One node of a trial's plan, as the projection sees it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeEstimateInput {
    /// The node's label, else its stage name: the key `broker::history`
    /// uses.
    pub workload: String,
    /// The node's GPU need after `[queue.default_needs]` for the trial's
    /// class. `0` is a CPU-only node.
    pub gpu_count: u32,
    /// Its declared timeout (wall-ms), when it has one.
    pub timeout_ms: Option<u64>,
}

impl NodeEstimateInput {
    /// Node `workload` holding `gpu_count` devices, with no timeout.
    pub fn new(workload: impl Into<String>, gpu_count: u32) -> Self {
        Self {
            workload: workload.into(),
            gpu_count,
            timeout_ms: None,
        }
    }

    /// Set the declared timeout (wall-ms).
    pub fn with_timeout_ms(mut self, timeout_ms: Option<u64>) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }
}

/// Where a projection came from, best first.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionSource {
    /// The p80 of this arm's completed jobs of the role.
    ArmHistory,
    /// The newest preflight estimate of this config, × 1.2.
    Preflight,
    /// The p80 of the champion arm's completed jobs of the role.
    ChampionHistory,
    /// The host's duration history of each GPU node.
    NodeHistory,
    /// At least one GPU node's declared timeout.
    DeclaredTimeout,
    /// The plan has no GPU node.
    NoGpu,
    /// Nothing to go on; only an unlimited budget allows it.
    Unknown,
}

/// What a job is expected to use.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Projection {
    /// GPU time.
    pub gpu_ms: u64,
    /// Wall time, rounded up.
    pub wall_ms: u64,
    /// Where it came from.
    pub source: ProjectionSource,
}

impl Projection {
    /// `gpu_ms` of GPU time over `wall_ms`, from `source`.
    pub fn new(gpu_ms: u64, wall_ms: u64, source: ProjectionSource) -> Self {
        Self {
            gpu_ms,
            wall_ms,
            source,
        }
    }
}

/// Whose time to project, and what the budget leaves.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionRequest<'a> {
    /// The experiment's tenant.
    pub tenant: &'a str,
    /// The experiment.
    pub exp: &'a str,
    /// The arm.
    pub arm: &'a str,
    /// The arm's config fingerprint, for its preflight estimate.
    pub fingerprint: Option<&'a str>,
    /// The champion's arm, when the champion came from this experiment.
    pub champion_arm: Option<&'a str>,
    /// The job's role.
    pub role: TrialRole,
    /// What the GPU budget leaves, `None` when it is unlimited.
    pub remaining_gpu_ms: Option<u64>,
}

impl<'a> ProjectionRequest<'a> {
    /// Role `role` of `arm` in `exp`, under an unlimited budget.
    pub fn new(tenant: &'a str, exp: &'a str, arm: &'a str, role: TrialRole) -> Self {
        Self {
            tenant,
            exp,
            arm,
            fingerprint: None,
            champion_arm: None,
            role,
            remaining_gpu_ms: None,
        }
    }

    /// Set the arm's config fingerprint.
    pub fn with_fingerprint(mut self, fingerprint: Option<&'a str>) -> Self {
        self.fingerprint = fingerprint;
        self
    }

    /// Set the champion's arm.
    pub fn with_champion_arm(mut self, champion_arm: Option<&'a str>) -> Self {
        self.champion_arm = champion_arm;
        self
    }

    /// Set what the budget leaves; `None` is unlimited.
    pub fn with_remaining_gpu_ms(mut self, remaining_gpu_ms: Option<u64>) -> Self {
        self.remaining_gpu_ms = remaining_gpu_ms;
        self
    }
}

/// A budget refusal, and what to do about it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetRefusal {
    /// The refusal to record.
    pub reason: TrialRefusal,
    /// What to do, or what the cost guard said.
    pub hint: Option<String>,
}

impl BudgetRefusal {
    /// `reason`, with no hint.
    pub fn new(reason: TrialRefusal) -> Self {
        Self { reason, hint: None }
    }

    /// Set the hint.
    pub fn with_hint(mut self, hint: Option<String>) -> Self {
        self.hint = hint;
        self
    }
}

impl From<TrialRefusal> for BudgetRefusal {
    fn from(reason: TrialRefusal) -> Self {
        Self::new(reason)
    }
}

impl std::fmt::Display for BudgetRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.reason {
            TrialRefusal::Budget {
                projected_gpu_ms,
                remaining_gpu_ms,
            } if *projected_gpu_ms == u64::MAX => write!(
                f,
                "no GPU time estimate, and the budget is limited ({remaining_gpu_ms} GPU-ms left)"
            )?,
            TrialRefusal::Budget {
                projected_gpu_ms,
                remaining_gpu_ms,
            } => write!(
                f,
                "needs {projected_gpu_ms} GPU-ms, the budget leaves {remaining_gpu_ms}"
            )?,
            other => write!(
                f,
                "refused: {}",
                serde_json::to_string(other).unwrap_or_default()
            )?,
        }
        if let Some(hint) = &self.hint {
            write!(f, "; {hint}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BudgetRefusal {}

// ── the ledger fold ──────────────────────────────────────────────────

/// The records of one experiment that the budget reads.
struct Fold<'r> {
    /// trial id → arm.
    arms: BTreeMap<&'r str, &'r str>,
    read: &'r ExpLedgerRead,
    tenant: &'r str,
    exp: &'r str,
}

impl<'r> Fold<'r> {
    fn new(read: &'r ExpLedgerRead, tenant: &'r str, exp: &'r str) -> Self {
        let mut fold = Self {
            arms: BTreeMap::new(),
            read,
            tenant,
            exp,
        };
        let arms: BTreeMap<&'r str, &'r str> = fold
            .records()
            .filter_map(|r| match r {
                ExpRecord::TrialQueued(q) => Some((q.trial_id.as_str(), q.arm.as_str())),
                _ => None,
            })
            .collect();
        fold.arms = arms;
        fold
    }

    fn records(&self) -> impl Iterator<Item = &'r ExpRecord> + use<'r> {
        let (tenant, exp) = (self.tenant, self.exp);
        self.read
            .records
            .iter()
            .filter(move |r| r.tenant() == tenant && r.experiment() == Some(exp))
    }

    /// The p80 of `arm`'s completed jobs of `role`.
    fn arm_p80(&self, arm: &str, role: TrialRole) -> Option<u64> {
        let gpu: Vec<u64> = self
            .records()
            .filter_map(|r| match r {
                ExpRecord::TrialEnded(e)
                    if e.role == role
                        && e.outcome == TrialOutcome::Completed
                        && self.arms.get(e.trial_id.as_str()) == Some(&arm) =>
                {
                    Some(e.gpu_ms)
                }
                _ => None,
            })
            .collect();
        p80(&gpu)
    }

    /// The training estimate (wall-ms) of the newest preflight of
    /// `fingerprint` that has one.
    fn preflight_estimate(&self, fingerprint: &str) -> Option<u64> {
        self.records()
            .filter_map(|r| match r {
                ExpRecord::PreflightRecorded(p) if p.record.config_fingerprint == fingerprint => {
                    p.record.estimate.as_ref().map(|e| e.wall_ms)
                }
                _ => None,
            })
            .last()
    }
}

/// The newest preflight training estimate (wall-ms) of `fingerprint` in
/// `exp`, when one has any. EX-submit and EX-trial use it for a script's
/// default timeout ([`script_timeout_ms`]).
pub fn preflight_estimate_ms(
    read: &ExpLedgerRead,
    tenant: &str,
    exp: &str,
    fingerprint: &str,
) -> Option<u64> {
    Fold::new(read, tenant, exp).preflight_estimate(fingerprint)
}

// ── projection ───────────────────────────────────────────────────────

/// What a job of `req.role` for `req.arm` should use. The first source that
/// exists wins:
///
/// 1. the p80 of this arm's completed jobs of the role;
/// 2. for a train job, the newest preflight estimate of the arm's config
///    × 1.2 × the GPU count (a changed script's own measurement beats the
///    champion's time);
/// 3. the p80 of the champion arm's completed jobs of the role;
/// 4. per GPU node, the host's p80 duration estimate × its GPU count, else
///    its declared timeout × its GPU count.
///
/// A plan with no GPU node projects 0. With nothing to go on, an unlimited
/// budget gives [`ProjectionSource::Unknown`] with 0 GPU-ms, so a script that
/// prints no step line can still become the first champion. A limited one
/// refuses with a hint naming `blut exp arm check <exp> <arm>`, which
/// measures one.
///
/// `history` answers the host's duration estimate of a workload; on a host,
/// [`host_history`].
pub fn project(
    nodes: &[NodeEstimateInput],
    read: &ExpLedgerRead,
    req: &ProjectionRequest<'_>,
    history: &dyn Fn(&str) -> Estimate,
) -> std::result::Result<Projection, BudgetRefusal> {
    let gpu_nodes: Vec<&NodeEstimateInput> = nodes.iter().filter(|n| n.gpu_count > 0).collect();
    let Some(gpus) = gpu_nodes.iter().map(|n| n.gpu_count).max() else {
        return Ok(Projection::new(0, 0, ProjectionSource::NoGpu));
    };
    let fold = Fold::new(read, req.tenant, req.exp);
    let from_gpu =
        |gpu_ms: u64, source| Projection::new(gpu_ms, wall_ms_ceil(gpu_ms, gpus), source);

    if let Some(gpu_ms) = fold.arm_p80(req.arm, req.role) {
        return Ok(from_gpu(gpu_ms, ProjectionSource::ArmHistory));
    }
    if req.role == TrialRole::Train
        && let Some(wall) = req.fingerprint.and_then(|f| fold.preflight_estimate(f))
    {
        let (num, den) = PREFLIGHT_MARGIN;
        let wall_ms = u64::try_from((u128::from(wall) * u128::from(num)).div_ceil(u128::from(den)))
            .unwrap_or(u64::MAX);
        return Ok(Projection::new(
            gpu_ms_of_wall(wall_ms, gpus),
            wall_ms,
            ProjectionSource::Preflight,
        ));
    }
    if let Some(champion) = req.champion_arm.filter(|c| *c != req.arm)
        && let Some(gpu_ms) = fold.arm_p80(champion, req.role)
    {
        return Ok(from_gpu(gpu_ms, ProjectionSource::ChampionHistory));
    }

    let (mut gpu_ms, mut wall_ms) = (0u64, 0u64);
    let mut source = ProjectionSource::NodeHistory;
    for node in &gpu_nodes {
        let wall = match history(&node.workload) {
            Estimate::Known { p80_ms, .. } => p80_ms,
            _ => match node.timeout_ms {
                Some(t) => {
                    source = ProjectionSource::DeclaredTimeout;
                    t
                }
                None => return unknown(req),
            },
        };
        gpu_ms = gpu_ms.saturating_add(gpu_ms_of_wall(wall, node.gpu_count));
        wall_ms = wall_ms.saturating_add(wall);
    }
    Ok(Projection::new(gpu_ms, wall_ms, source))
}

fn unknown(req: &ProjectionRequest<'_>) -> std::result::Result<Projection, BudgetRefusal> {
    match req.remaining_gpu_ms {
        None => Ok(Projection::new(0, 0, ProjectionSource::Unknown)),
        Some(remaining) => Err(BudgetRefusal::new(TrialRefusal::Budget {
            projected_gpu_ms: u64::MAX,
            remaining_gpu_ms: remaining,
        })
        .with_hint(Some(format!(
            "{NO_ESTIMATE}: nothing estimates this job's GPU time; \
             run `blut exp arm check {} {}` to measure one",
            req.exp, req.arm
        )))),
    }
}

/// The host's duration history for `repo`, as [`project`] asks for it:
/// `broker::history::estimate_node` keyed on `(repo, workload)`.
pub fn host_history(repo: Option<String>) -> impl Fn(&str) -> Estimate {
    move |workload| estimate_node(&EstimateKey::new(repo.clone(), workload))
}

// ── state ────────────────────────────────────────────────────────────

/// What an experiment has spent, holds and has queued, in GPU-ms.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BudgetState {
    /// Σ `TrialEnded.gpu_ms` + Σ `PreflightRecorded.gpu_ms`.
    pub spent_gpu_ms: u64,
    /// Live reservations by job id: `TrialStarted` of any role with no
    /// `TrialEnded` yet.
    pub reserved: BTreeMap<String, u64>,
    /// Projections of queued trials that have not started, by trial id.
    pub queued: BTreeMap<String, u64>,
}

impl BudgetState {
    /// Nothing spent, held or queued.
    pub fn new() -> Self {
        Self::default()
    }

    /// The state of `exp` (of `tenant`) in `read`.
    ///
    /// A `TrialEnded` releases its job's reservation and charges its
    /// `gpu_ms`, so one that was not admitted releases it at no cost. A
    /// queued trial's projection counts until it starts, is refused or is
    /// cancelled; a re-queued trial counts again.
    pub fn from_ledger(read: &ExpLedgerRead, tenant: &str, exp: &str) -> Self {
        let fold = Fold::new(read, tenant, exp);
        let mut state = Self::new();
        for record in fold.records() {
            match record {
                ExpRecord::TrialQueued(q) => {
                    state.queued.insert(q.trial_id.clone(), q.projected_gpu_ms);
                }
                ExpRecord::TrialStarted(s) => {
                    state.queued.remove(&s.trial_id);
                    state.reserved.insert(s.job_id.clone(), s.reserved_gpu_ms);
                }
                ExpRecord::TrialEnded(e) => {
                    state.reserved.remove(&e.job_id);
                    state.spent_gpu_ms = state.spent_gpu_ms.saturating_add(e.gpu_ms);
                }
                ExpRecord::TrialRefused(r) => {
                    state.queued.remove(&r.trial_id);
                }
                ExpRecord::PreflightRecorded(p) => {
                    state.spent_gpu_ms = state.spent_gpu_ms.saturating_add(p.record.gpu_ms);
                }
                ExpRecord::ExperimentState(s) if s.state == StateChange::Cancelled => {
                    match &s.arm {
                        None => state.queued.clear(),
                        Some(arm) => state.queued.retain(|trial, _| {
                            fold.arms.get(trial.as_str()) != Some(&arm.as_str())
                        }),
                    }
                }
                _ => {}
            }
        }
        state
    }

    /// The same without trial `trial_id`'s queued projection: the trial about
    /// to start is checked against everything else.
    pub fn excluding_trial(mut self, trial_id: &str) -> Self {
        self.queued.remove(trial_id);
        self
    }

    /// The same without job `job_id`'s reservation: a running job's ceiling
    /// is computed against the other live reservations.
    pub fn excluding_job(mut self, job_id: &str) -> Self {
        self.reserved.remove(job_id);
        self
    }

    /// Σ live reservations.
    pub fn reserved_gpu_ms(&self) -> u64 {
        self.reserved
            .values()
            .fold(0u64, |a, b| a.saturating_add(*b))
    }

    /// Σ queued projections.
    pub fn queued_gpu_ms(&self) -> u64 {
        self.queued.values().fold(0u64, |a, b| a.saturating_add(*b))
    }

    /// Spent + reserved + queued.
    pub fn committed_gpu_ms(&self) -> u64 {
        self.spent_gpu_ms
            .saturating_add(self.reserved_gpu_ms())
            .saturating_add(self.queued_gpu_ms())
    }

    /// What `spec`'s GPU budget leaves after everything committed, `None`
    /// when it is unlimited.
    pub fn remaining_gpu_ms(&self, spec: &BudgetSpec) -> Option<u64> {
        gpu_ms_limit(spec).map(|limit| limit.saturating_sub(self.committed_gpu_ms()))
    }
}

/// Whether a job projected at `projection` may start. An unlimited budget
/// allows it. A limited one refuses once spent ≥ budget, and when the
/// projection is more than budget − spent − reserved − queued.
pub fn check(
    spec: &BudgetSpec,
    state: &BudgetState,
    projection: &Projection,
) -> std::result::Result<(), TrialRefusal> {
    let Some(limit) = gpu_ms_limit(spec) else {
        return Ok(());
    };
    let remaining = limit.saturating_sub(state.committed_gpu_ms());
    if state.spent_gpu_ms >= limit || projection.gpu_ms > remaining {
        return Err(TrialRefusal::Budget {
            projected_gpu_ms: projection.gpu_ms,
            remaining_gpu_ms: remaining,
        });
    }
    Ok(())
}

/// Append `started` if the budget allows its `reserved_gpu_ms`, checked and
/// appended under the ledger's one lock, so two drivers never both take the
/// last of a budget. The trial's own queued projection is not counted
/// against it. The outer error is the ledger's; the inner one the refusal.
pub fn reserve(
    ledger: &ExpLedger,
    started: &TrialStarted,
    spec: &BudgetSpec,
) -> Result<std::result::Result<(), TrialRefusal>> {
    ledger.update(|read| {
        let state = BudgetState::from_ledger(read, &started.tenant, &started.experiment)
            .excluding_trial(&started.trial_id);
        let projection = Projection::new(started.reserved_gpu_ms, 0, ProjectionSource::Unknown);
        Ok(match check(spec, &state, &projection) {
            Ok(()) => (vec![started.clone().into()], Ok(())),
            Err(refusal) => (Vec::new(), Err(refusal)),
        })
    })
}

// ── money ────────────────────────────────────────────────────────────

/// What a money check needs besides the experiment's state.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct UsdContext<'a> {
    /// The tenant whose cap `budget.toml` holds.
    pub tenant: &'a str,
    /// The price of one GPU-hour, in micro-dollars.
    pub gpu_hour_usd_micros: u64,
    /// The cost ledger's rows.
    pub rows: &'a [CostRow],
    /// `budget.toml` (`cost::default_cap_path`).
    pub cap_path: &'a Path,
}

impl<'a> UsdContext<'a> {
    /// `tenant` at `gpu_hour_usd_micros` per GPU-hour, against `rows` and the
    /// caps in `cap_path`.
    pub fn new(
        tenant: &'a str,
        gpu_hour_usd_micros: u64,
        rows: &'a [CostRow],
        cap_path: &'a Path,
    ) -> Self {
        Self {
            tenant,
            gpu_hour_usd_micros,
            rows,
            cap_path,
        }
    }
}

/// The money check. Without `usd_micros` in `spec` it allows everything and
/// reads nothing. With it, the experiment's committed GPU time plus the
/// projection, priced, must fit `usd_micros`, and the projection must pass
/// `cost::budget_guard` for the tenant, whose cap fails closed: a missing
/// `budget.toml` refuses.
pub fn check_usd(
    spec: &BudgetSpec,
    state: &BudgetState,
    projection: &Projection,
    ctx: &UsdContext<'_>,
) -> std::result::Result<(), BudgetRefusal> {
    let Some(usd_cap) = spec.usd_micros else {
        return Ok(());
    };
    let rate = ctx.gpu_hour_usd_micros;
    let cap = i64::try_from(usd_cap).unwrap_or(i64::MAX);
    let committed = cost::projected_micros(state.committed_gpu_ms(), rate);
    let total = cost::projected_micros(
        state.committed_gpu_ms().saturating_add(projection.gpu_ms),
        rate,
    );
    if total.0 > cap {
        let left = u128::try_from(cap.saturating_sub(committed.0).max(0)).unwrap_or(0);
        let remaining_gpu_ms = match rate {
            0 => u64::MAX,
            r => u64::try_from(left * u128::from(MS_PER_HOUR) / u128::from(r)).unwrap_or(u64::MAX),
        };
        return Err(BudgetRefusal::new(TrialRefusal::Budget {
            projected_gpu_ms: projection.gpu_ms,
            remaining_gpu_ms,
        })
        .with_hint(Some(format!(
            "the experiment's usd budget ({usd_cap} micro-dollars) would be exceeded"
        ))));
    }
    let tenant_cap = cost::read_cap(ctx.cap_path, ctx.tenant);
    let additional = cost::projected_micros(projection.gpu_ms, rate);
    match cost::budget_guard(ctx.rows, ctx.tenant, tenant_cap, additional) {
        AdmitDecision::Admit { .. } => Ok(()),
        AdmitDecision::Refuse { reason } => Err(BudgetRefusal::new(TrialRefusal::Budget {
            projected_gpu_ms: projection.gpu_ms,
            remaining_gpu_ms: 0,
        })
        .with_hint(Some(reason))),
    }
}

// ── ceilings ─────────────────────────────────────────────────────────

/// What bound a node's hard ceiling.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CeilingSource {
    /// What the GPU budget leaves.
    Budget,
    /// `timeout_factor` × the node's p80.
    Factor,
    /// The node's declared timeout.
    Declared,
    /// Nothing: no budget ceiling and no declared timeout.
    None,
}

/// A node's reservation and hard ceiling.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ceiling {
    /// The hard ceiling in wall-ms, `None` for none.
    pub wall_ms: Option<u64>,
    /// What the node reserves, in GPU-ms: its p80, for accounting only.
    pub reserved_gpu_ms: u64,
    /// What bound the ceiling.
    pub source: CeilingSource,
}

impl Ceiling {
    /// A ceiling of `wall_ms`, bound by `source`, reserving `reserved_gpu_ms`.
    pub fn new(wall_ms: Option<u64>, reserved_gpu_ms: u64, source: CeilingSource) -> Self {
        Self {
            wall_ms,
            reserved_gpu_ms,
            source,
        }
    }
}

/// The ceiling of `node`, whose p80 wall time is `p80_wall_ms` when known.
///
/// - A CPU-only node gets only its declared timeout and reserves nothing.
/// - A GPU node reserves `p80_wall_ms × gpu_count`.
/// - Under an unlimited budget its ceiling is its declared timeout.
/// - Under a limited one it is `min(timeout_factor × p80_wall_ms,
///   (budget − spent − other live reservations) / gpu_count)`, rounded
///   down. Without a p80 the declared timeout stands in for the first term.
///
/// `state` must not hold this job's own reservation
/// ([`BudgetState::excluding_job`]). Queued projections are not subtracted.
pub fn node_ceiling(
    spec: &BudgetSpec,
    state: &BudgetState,
    node: &NodeEstimateInput,
    p80_wall_ms: Option<u64>,
) -> Ceiling {
    let declared = |reserved| match node.timeout_ms {
        Some(t) => Ceiling::new(Some(t), reserved, CeilingSource::Declared),
        None => Ceiling::new(None, reserved, CeilingSource::None),
    };
    if node.gpu_count == 0 {
        return declared(0);
    }
    let reserved = p80_wall_ms.map_or(0, |w| gpu_ms_of_wall(w, node.gpu_count));
    let Some(limit) = gpu_ms_limit(spec) else {
        return declared(reserved);
    };
    let left = limit
        .saturating_sub(state.spent_gpu_ms)
        .saturating_sub(state.reserved_gpu_ms());
    let budget_wall = wall_ms_floor(left, node.gpu_count);
    let other = match p80_wall_ms {
        Some(w) => Some((scale_floor(w, timeout_factor(spec)), CeilingSource::Factor)),
        None => node.timeout_ms.map(|t| (t, CeilingSource::Declared)),
    };
    match other {
        Some((wall, source)) if wall <= budget_wall => Ceiling::new(Some(wall), reserved, source),
        _ => Ceiling::new(Some(budget_wall), reserved, CeilingSource::Budget),
    }
}

/// The default timeout of a script trial, in wall-ms: `[trial] timeout`
/// when set; else the larger of 1 h and `timeout_factor` × the preflight
/// estimate; else 24 h. So every trial has a hard timeout.
pub fn script_timeout_ms(
    trial_timeout_secs: Option<u64>,
    spec: &BudgetSpec,
    preflight_estimate_ms: Option<u64>,
) -> u64 {
    if let Some(secs) = trial_timeout_secs {
        return secs.saturating_mul(1000);
    }
    match preflight_estimate_ms {
        Some(est) => scale_floor(est, timeout_factor(spec)).max(SCRIPT_TIMEOUT_FLOOR_MS),
        None => SCRIPT_TIMEOUT_UNKNOWN_MS,
    }
}

/// How a job stopped at its ceiling ended: `BudgetExhausted` when the budget
/// bound it, else `TimedOut`.
pub fn outcome_for_timeout(source: CeilingSource) -> TrialOutcome {
    match source {
        CeilingSource::Budget => TrialOutcome::BudgetExhausted,
        _ => TrialOutcome::TimedOut,
    }
}

// ── what a job used ──────────────────────────────────────────────────

/// One node's open admission while folding `status.jsonl`.
#[derive(Debug, Default, Clone, Copy)]
struct Open {
    since_ms: u64,
    gpus: u32,
    paused_since_ms: Option<u64>,
    paused_ms: u64,
}

impl Open {
    fn close(self, at_ms: u64) -> u64 {
        let tail = self.paused_since_ms.map_or(0, |p| at_ms.saturating_sub(p));
        let run = at_ms
            .saturating_sub(self.since_ms)
            .saturating_sub(self.paused_ms)
            .saturating_sub(tail);
        gpu_ms_of_wall(run, self.gpus)
    }
}

/// The GPU time a job used: for each node, from `StageAdmitted` to its end,
/// less its paused intervals, × the GPU devices it was granted. A node
/// admitted without a grant counts the GPUs its plan declares. Every
/// admitted attempt counts. A node still open at the last line is charged up
/// to that line. Lines without a write time (`at_ms`) are skipped.
pub fn gpu_ms_of_job(job_dir: &Path) -> Result<u64> {
    let lines = crate::jobs::read_status_lines_at(job_dir)?;
    let declared: Vec<u32> = crate::framework::graph::PlanGraph::read_from(job_dir)
        .map(|plan| {
            let mut gpus = vec![0; plan.nodes.len()];
            for node in &plan.nodes {
                if let (Some(slot), Some(needs)) = (gpus.get_mut(node.idx), &node.needs) {
                    *slot = needs.gpu.count;
                }
            }
            gpus
        })
        .unwrap_or_default();
    Ok(gpu_ms_of_lines(&lines, &declared))
}

/// [`gpu_ms_of_job`] over status lines, with each node's declared GPU count.
fn gpu_ms_of_lines(lines: &[String], declared: &[u32]) -> u64 {
    let mut open: BTreeMap<u64, Open> = BTreeMap::new();
    let mut paused_before: BTreeSet<u64> = BTreeSet::new();
    let (mut total, mut last_ms) = (0u64, 0u64);
    for line in lines {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let (Some(at), Some(node)) = (
            event.get("at_ms").and_then(Value::as_u64),
            event.get("node_idx").and_then(Value::as_u64),
        ) else {
            continue;
        };
        last_ms = last_ms.max(at);
        match event.get("kind").and_then(Value::as_str).unwrap_or("") {
            "stage_admitted" => {
                if let Some(prev) = open.remove(&node) {
                    total = total.saturating_add(prev.close(at));
                }
                let granted = event
                    .get("grant")
                    .and_then(|g| g.get("gpu_devices"))
                    .and_then(Value::as_array)
                    .map(|d| u32::try_from(d.len()).unwrap_or(u32::MAX));
                let gpus = granted.unwrap_or_else(|| {
                    usize::try_from(node)
                        .ok()
                        .and_then(|i| declared.get(i).copied())
                        .unwrap_or(0)
                });
                // A node paused while held starts its run paused.
                let paused_since_ms = paused_before.remove(&node).then_some(at);
                open.insert(
                    node,
                    Open {
                        since_ms: at,
                        gpus,
                        paused_since_ms,
                        paused_ms: 0,
                    },
                );
            }
            "stage_paused" => match open.get_mut(&node) {
                Some(o) => {
                    o.paused_since_ms.get_or_insert(at);
                }
                None => {
                    paused_before.insert(node);
                }
            },
            "stage_resumed" => {
                paused_before.remove(&node);
                if let Some(o) = open.get_mut(&node)
                    && let Some(since) = o.paused_since_ms.take()
                {
                    // Measured here, so the part of a pause before admission
                    // is never subtracted from the run.
                    o.paused_ms = o.paused_ms.saturating_add(at.saturating_sub(since));
                }
            }
            "stage_begin"
            | "stage_end"
            | "stage_failed"
            | "stage_retrying"
            | "stage_skipped"
            | "stage_pruned"
            | "stage_upstream_failed" => {
                paused_before.remove(&node);
                if let Some(prev) = open.remove(&node) {
                    total = total.saturating_add(prev.close(at));
                }
            }
            _ => {}
        }
    }
    for (_, o) in open {
        total = total.saturating_add(o.close(last_ms));
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(kind: &str, node: u32, at: u64, extra: &str) -> String {
        format!(r#"{{"kind":"{kind}","node_idx":{node},"stage_name":"s","at_ms":{at}{extra}}}"#)
    }

    #[test]
    fn p80_is_nearest_rank() {
        assert_eq!(p80(&[]), None);
        assert_eq!(p80(&[7]), Some(7));
        assert_eq!(p80(&[1, 2, 3, 4, 5]), Some(4));
        assert_eq!(p80(&[10, 1, 9, 2, 8, 3, 7, 4, 6, 5]), Some(8));
    }

    #[test]
    fn gpu_ms_charges_admission_to_end_times_the_grant() {
        let grant = r#","waited_ms":0,"grant":{"cpu_millis":0,"ram_bytes":0,"gpu_devices":[0,1],"pools":{}}"#;
        let lines = vec![
            line("stage_begin", 0, 0, ""),
            line("stage_admitted", 0, 1_000, grant),
            line("stage_end", 0, 11_000, ""),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[]), 20_000);
    }

    #[test]
    fn gpu_ms_falls_back_to_the_declared_count_without_a_grant() {
        let lines = vec![
            line("stage_admitted", 0, 0, r#","waited_ms":0"#),
            line("stage_end", 0, 5_000, ""),
            line("stage_admitted", 1, 5_000, r#","waited_ms":0"#),
            line("stage_end", 1, 9_000, ""),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[1, 0]), 5_000);
    }

    #[test]
    fn gpu_ms_of_an_open_pause_runs_to_the_end() {
        let lines = vec![
            line("stage_admitted", 0, 0, r#","waited_ms":0"#),
            line("stage_paused", 0, 4_000, ""),
            line("stage_failed", 0, 10_000, r#","error":"x""#),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[1]), 4_000);
    }

    #[test]
    fn a_pause_while_held_is_not_charged() {
        let lines = vec![
            line("stage_paused", 0, 0, ""),
            line("stage_admitted", 0, 1_000, r#","waited_ms":1000"#),
            line("stage_resumed", 0, 3_000, r#","paused_ms":3000"#),
            line("stage_end", 0, 5_000, ""),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[1]), 2_000);
    }

    #[test]
    fn every_admitted_attempt_counts() {
        let lines = vec![
            line("stage_admitted", 0, 0, r#","waited_ms":0"#),
            line("stage_retrying", 0, 3_000, ""),
            line("stage_admitted", 0, 5_000, r#","waited_ms":0"#),
            line("stage_end", 0, 6_000, ""),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[1]), 4_000);
    }

    #[test]
    fn an_open_node_is_charged_to_the_last_line() {
        let lines = vec![
            line("stage_admitted", 0, 0, r#","waited_ms":0"#),
            line("stage_step", 1, 7_000, r#","update":{}"#),
        ];
        assert_eq!(gpu_ms_of_lines(&lines, &[2, 0]), 14_000);
    }

    #[test]
    fn broken_limits_fail_closed_and_infinity_is_unlimited() {
        let spec = BudgetSpec::new().with_gpu_hours(Some(f64::MAX));
        assert_eq!(gpu_ms_limit(&spec), Some(u64::MAX));
        let spec = BudgetSpec::new().with_gpu_hours(Some(f64::NAN));
        assert_eq!(gpu_ms_limit(&spec), Some(0));
        let spec = BudgetSpec::new().with_gpu_hours(Some(-1.0));
        assert_eq!(gpu_ms_limit(&spec), Some(0));
        let spec = BudgetSpec::new().with_gpu_hours(Some(f64::INFINITY));
        assert_eq!(gpu_ms_limit(&spec), None);
    }
}
