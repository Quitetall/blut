// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Moves `@champion` by the experiment's policy or a person's decision.
//! Written by package EX-champion-ops.
//!
//! Every move goes through the model registry, the record of truth (D2):
//! [`crate::model_registry::promote_champion`] for [`apply_policy`],
//! [`promote_manual`], [`bootstrap`] and [`repin`], and
//! [`crate::model_registry::rollback_champion`] for [`rollback`]. After it, the
//! move's `ChampionChanged` is appended to `exp-ledger.jsonl` under one lock,
//! once per `(tenant, model, registry_seq)`
//! (`exp::reconcile::record_moves`). Nothing here appends
//! `Record::Promoted` to the run ledger (D11), and [`reject`] leaves the arm's
//! aliases where they are (D5).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use blut_types::experiment::{
    ArmCreated, ArmDisposition, ArmState, CHAMPION_ALIAS, CardExperiment, CardVerdict,
    ChampionChanged, ChampionPins, Decider, Decision, ExpRecord, ExpVerdict, ExperimentDeclared,
    ModelClaimed, PromotionPolicy, ScorecardRecorded, ScoredSubject, TrialEnded, TrialOutcome,
    TrialQueued, TrialRole, TrialStarted, VerdictAction, VerdictRecorded, arm_alias,
    arm_seed_alias,
};
use rusqlite::Connection;

use crate::exp::ids::pins_digest;
use crate::exp::ledger::{ExpLedger, ExpLedgerRead};
use crate::lineage_report::{CardContent, ModelCard};
use crate::model_registry::{
    self as mr, ChampionEvidence, ChampionExpectation, ChampionMove, ChampionMoveError, GateVerdict,
};

/// How long an operator's gate on `champion` may run, as long as
/// `blut model promote` allows by default.
const GATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Where the champion's records are.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// `exp-ledger.jsonl`.
    pub exp_ledger: PathBuf,
    /// `registry.db`.
    pub registry_db: PathBuf,
    /// `lineage.db`, for model cards.
    pub lineage_db: PathBuf,
    /// The jobs folder, for the checkpoints reconcile registers.
    pub jobs_dir: PathBuf,
}

impl Sources {
    /// These four paths.
    pub fn new(
        exp_ledger: impl Into<PathBuf>,
        registry_db: impl Into<PathBuf>,
        lineage_db: impl Into<PathBuf>,
        jobs_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            exp_ledger: exp_ledger.into(),
            registry_db: registry_db.into(),
            lineage_db: lineage_db.into(),
            jobs_dir: jobs_dir.into(),
        }
    }

    /// Where this host keeps them.
    pub fn from_env() -> Result<Self> {
        Ok(Self::new(
            crate::paths::exp_ledger_path()?,
            crate::registry_db::registry_db_path()?,
            crate::paths::data_dir()?.join("lineage.db"),
            crate::paths::jobs_dir()?,
        ))
    }

    /// The experiment ledger.
    pub fn ledger(&self) -> ExpLedger {
        ExpLedger::at(&self.exp_ledger)
    }
}

/// Why a champion operation did not happen. The CLI gives each its exit
/// code (D7).
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum OpError {
    /// The experiment, arm, verdict or checkpoint does not exist (exit 2).
    #[error("{0}")]
    NotFound(String),
    /// The verdict is not comparable: nothing promotes on it (exit 3).
    #[error("{0}")]
    NotComparable(String),
    /// The champion moved since the verdict, which must be recomputed.
    #[error("{0}")]
    Stale(String),
    /// A rule refused it; the message says which.
    #[error("{0}")]
    Refused(String),
}

fn refused(message: String) -> anyhow::Error {
    OpError::Refused(message).into()
}

fn not_found(message: String) -> anyhow::Error {
    OpError::NotFound(message).into()
}

/// What [`apply_policy`] did with a verdict.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyOutcome {
    /// `@champion` moved, now or when the same verdict was applied before.
    Promoted(ChampionMove),
    /// The policy is `approve`: a person promotes with `blut exp promote`.
    AwaitingApproval,
    /// The champion moved since the verdict, which must be recomputed.
    StaleVerdict(String),
    /// A rule refused the move.
    Refused(String),
    /// Nothing to do: not a promote verdict, or a control arm.
    NoAction,
}

// ── one experiment's records ────────────────────────────────────────

/// The newest declaration of each `(tenant, experiment)`, by tenant and name.
pub(crate) fn declarations(read: &ExpLedgerRead) -> Vec<&ExperimentDeclared> {
    let mut newest: BTreeMap<(&str, &str), &ExperimentDeclared> = BTreeMap::new();
    for record in &read.records {
        if let ExpRecord::ExperimentDeclared(d) = record {
            newest.insert((d.tenant.as_str(), d.experiment.as_str()), d);
        }
    }
    newest.into_values().collect()
}

/// The declaration of `exp`, in `tenant` when given. A name declared in
/// several tenants needs one.
pub(crate) fn find<'a>(
    read: &'a ExpLedgerRead,
    tenant: Option<&str>,
    exp: &str,
) -> Result<&'a ExperimentDeclared> {
    let wanted = tenant.map(crate::exp::spec::tenant_key);
    let found: Vec<&ExperimentDeclared> = declarations(read)
        .into_iter()
        .filter(|d| d.experiment == exp && wanted.as_ref().is_none_or(|t| *t == d.tenant))
        .collect();
    match found.as_slice() {
        [one] => Ok(one),
        [] => Err(not_found(format!(
            "no experiment '{exp}'{}. Run `blut exp list` to see the experiments",
            wanted
                .map(|t| format!(" in tenant '{t}'"))
                .unwrap_or_default()
        ))),
        many => Err(not_found(format!(
            "experiment '{exp}' is in the tenants {}; pass --tenant",
            many.iter()
                .map(|d| d.tenant.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// One experiment's records, in ledger order (`usize` is a record's place in
/// the ledger).
pub(crate) struct Folded<'a> {
    pub(crate) declared: &'a ExperimentDeclared,
    /// Every revision of each arm, oldest first.
    pub(crate) arms: BTreeMap<&'a str, Vec<&'a ArmCreated>>,
    pub(crate) dispositions: Vec<(usize, &'a ArmDisposition)>,
    pub(crate) verdicts: Vec<(usize, &'a VerdictRecorded)>,
    pub(crate) scorecards: Vec<&'a ScorecardRecorded>,
    /// The moves of the model's `@champion`, whichever experiment wrote them.
    pub(crate) moves: Vec<(usize, &'a ChampionChanged)>,
    /// Every declaration of the experiment, oldest first.
    pub(crate) declarations: Vec<&'a ExperimentDeclared>,
    pub(crate) queued: Vec<(usize, &'a TrialQueued)>,
    pub(crate) starts: Vec<(usize, &'a TrialStarted)>,
    pub(crate) ends: Vec<&'a TrialEnded>,
    /// Refused trials, by trial id.
    pub(crate) refused: Vec<(usize, &'a str)>,
}

impl<'a> Folded<'a> {
    pub(crate) fn of(read: &'a ExpLedgerRead, declared: &'a ExperimentDeclared) -> Self {
        let mut f = Folded {
            declared,
            arms: BTreeMap::new(),
            dispositions: Vec::new(),
            verdicts: Vec::new(),
            scorecards: Vec::new(),
            moves: Vec::new(),
            declarations: Vec::new(),
            queued: Vec::new(),
            starts: Vec::new(),
            ends: Vec::new(),
            refused: Vec::new(),
        };
        let (tenant, exp) = (declared.tenant.as_str(), declared.experiment.as_str());
        for (pos, record) in read.records.iter().enumerate() {
            if record.tenant() != tenant {
                continue;
            }
            if let ExpRecord::ChampionChanged(c) = record {
                if c.model == declared.model && c.alias == CHAMPION_ALIAS {
                    f.moves.push((pos, c));
                }
                continue;
            }
            if record.experiment() != Some(exp) {
                continue;
            }
            match record {
                ExpRecord::ExperimentDeclared(d) => f.declarations.push(d),
                ExpRecord::ArmCreated(a) => f.arms.entry(a.arm.as_str()).or_default().push(a),
                ExpRecord::ArmDisposition(d) => f.dispositions.push((pos, d)),
                ExpRecord::VerdictRecorded(v) => f.verdicts.push((pos, v)),
                ExpRecord::ScorecardRecorded(s) => f.scorecards.push(s),
                ExpRecord::TrialQueued(q) => f.queued.push((pos, q)),
                ExpRecord::TrialStarted(s) => f.starts.push((pos, s)),
                ExpRecord::TrialEnded(e) => f.ends.push(e),
                ExpRecord::TrialRefused(r) => f.refused.push((pos, r.trial_id.as_str())),
                _ => {}
            }
        }
        f
    }

    /// The arm's newest revision.
    pub(crate) fn arm(&self, arm: &str) -> Option<&'a ArmCreated> {
        self.arms
            .get(arm)
            .and_then(|revisions| revisions.last().copied())
    }

    /// The revision of `arm` with config `fingerprint`, else its newest.
    pub(crate) fn revision(&self, arm: &str, fingerprint: Option<&str>) -> Option<&'a ArmCreated> {
        let revisions = self.arms.get(arm)?;
        fingerprint
            .and_then(|fp| {
                revisions
                    .iter()
                    .rev()
                    .find(|a| a.config_fingerprint == fp)
                    .copied()
            })
            .or_else(|| revisions.last().copied())
    }

    /// The arm's newest disposition.
    pub(crate) fn disposition(&self, arm: &str) -> Option<&'a ArmDisposition> {
        self.dispositions
            .iter()
            .rev()
            .find(|(_, d)| d.arm == arm)
            .map(|(_, d)| *d)
    }

    /// The newest verdict on the arm's newest revision, else on any.
    pub(crate) fn newest_verdict(&self, arm: &str) -> Option<(usize, &'a VerdictRecorded)> {
        let fp = self.arm(arm).map(|a| a.config_fingerprint.as_str());
        let on_arm = || {
            self.verdicts
                .iter()
                .rev()
                .filter(|(_, v)| v.verdict.arm == arm)
        };
        on_arm()
            .find(|(_, v)| Some(v.verdict.config_fingerprint.as_str()) == fp)
            .or_else(|| on_arm().next())
            .copied()
    }

    /// An open arm: no Killed, Parked, Rejected or Withdrawn disposition after
    /// its last Revived, and no Reject verdict since then. A control arm can be
    /// open: it is scored, never promoted.
    pub(crate) fn is_open(&self, arm: &str) -> bool {
        if self.arm(arm).is_none() {
            return false;
        }
        let closed = self
            .disposition(arm)
            .is_some_and(|d| d.state != ArmState::Revived);
        let revived = self
            .dispositions
            .iter()
            .rev()
            .find(|(_, d)| d.arm == arm && d.state == ArmState::Revived)
            .map_or(0, |(pos, _)| *pos);
        let rejected = self
            .verdicts
            .iter()
            .rev()
            .find(|(pos, v)| *pos > revived && v.verdict.arm == arm)
            .is_some_and(|(_, v)| matches!(v.verdict.decision, Decision::Reject { .. }));
        !closed && !rejected
    }

    /// The names of the open arms.
    pub(crate) fn open_arms(&self) -> Vec<&'a str> {
        self.arms
            .keys()
            .copied()
            .filter(|arm| self.is_open(arm))
            .collect()
    }

    /// The newest queue line of each trial that is queued or live: not
    /// refused since, and with no job started, a job that has not ended, or a
    /// train job that finished and waits to be scored.
    pub(crate) fn live_trials(&self) -> Vec<&'a TrialQueued> {
        let mut newest: BTreeMap<&str, (usize, &TrialQueued)> = BTreeMap::new();
        for &(pos, q) in &self.queued {
            newest.insert(&q.trial_id, (pos, q));
        }
        newest
            .into_values()
            .filter(|&(queued_at, q)| {
                let refused = self
                    .refused
                    .iter()
                    .any(|(pos, id)| *pos > queued_at && *id == q.trial_id);
                let last = self
                    .starts
                    .iter()
                    .rev()
                    .find(|(pos, s)| *pos > queued_at && s.trial_id == q.trial_id);
                let live = match last {
                    None => true,
                    Some((_, s)) => match self.ends.iter().rev().find(|e| e.job_id == s.job_id) {
                        None => true,
                        Some(end) => {
                            s.role == TrialRole::Train && end.outcome == TrialOutcome::Completed
                        }
                    },
                };
                !refused && live
            })
            .map(|(_, q)| q)
            .collect()
    }

    pub(crate) fn scorecard(&self, id: &str) -> Option<&'a ScorecardRecorded> {
        self.scorecards
            .iter()
            .find(|s| s.scorecard_id == id)
            .copied()
    }
}

/// Read the ledger, or say which file could not be read.
pub(crate) fn read_ledger(src: &Sources) -> Result<ExpLedgerRead> {
    src.ledger()
        .read()
        .with_context(|| format!("read {}", src.exp_ledger.display()))
}

// ── moves by policy and by people ───────────────────────────────────

/// A champion move, ready to commit.
struct MovePlan {
    tenant: String,
    model: String,
    hash: String,
    evidence: ChampionEvidence,
    policy: PromotionPolicy,
    expectation: ChampionExpectation,
    /// What the operator's gate is told the change is.
    change_id: String,
}

/// The checkpoint a verdict can promote: the arm's first declared seed (D3),
/// with its seed and scorecard. From the verdict's own scorecards, else from
/// `arm.<arm>`.
fn promotable<'a>(
    f: &Folded<'a>,
    registry: &Connection,
    v: &ExpVerdict,
) -> Result<(String, u64, Option<&'a ScorecardRecorded>)> {
    for id in &v.challenger_scorecards {
        if let Some(card) = f.scorecard(id)
            && let ScoredSubject::Trial {
                arm,
                seed,
                seed_index: 0,
                model_id,
                ..
            } = &card.scorecard.subject
            && *arm == v.arm
        {
            return Ok((model_id.clone(), *seed, Some(card)));
        }
    }
    let d = f.declared;
    let alias = arm_alias(&v.arm);
    let hash = mr::resolve_pointer(registry, &d.tenant, &d.model, &alias)?.ok_or_else(|| {
        not_found(format!(
            "arm '{}' has no checkpoint that can be promoted: model://{}@{alias} is unset",
            v.arm, d.model
        ))
    })?;
    let seed = mr::origins(registry, &hash)?
        .iter()
        .find(|o| {
            o.experiment.as_deref() == Some(&d.experiment) && o.arm.as_deref() == Some(&v.arm)
        })
        .and_then(|o| o.seed)
        .unwrap_or(0);
    Ok((hash, seed, None))
}

/// What the new champion is pinned to: the verdict's suite and policy, and
/// the checkpoint's own scorecard.
fn pins_of(v: &ExpVerdict, seed: u64, card: Option<&ScorecardRecorded>) -> ChampionPins {
    ChampionPins::new(&v.suite_hash, &v.config_fingerprint)
        .with_policy_hash(v.policy_hash.clone())
        .with_scorecard_ids(
            card.map(|c| vec![c.scorecard_id.clone()])
                .unwrap_or_default(),
        )
        .with_arm(Some(v.arm.clone()))
        .with_seed(Some(seed))
        .with_comparability(
            card.map(|c| c.scorecard.comparability.clone())
                .unwrap_or_default(),
        )
}

/// The champion verdict `v` (at ledger place `pos`) was judged against: its
/// checkpoint, and the pins of the newest move to it before the verdict.
/// Without such a move its pins are unknown, so a pinned champion reads as
/// moved and the verdict must be recomputed.
fn judged_against(f: &Folded<'_>, pos: usize, v: &ExpVerdict) -> ChampionExpectation {
    let pins = f
        .moves
        .iter()
        .rev()
        .filter(|(at, _)| *at < pos)
        .find(|(_, c)| c.to.model_id == v.champion_model_id)
        .and_then(|(_, c)| c.pins.as_ref());
    ChampionExpectation::new(Some(v.champion_model_id.clone()), pins.map(pins_digest))
}

/// The plan of a promotion that `decided_by` makes on the verdict at ledger
/// place `pos`.
fn verdict_plan(
    f: &Folded<'_>,
    registry: &Connection,
    pos: usize,
    recorded: &VerdictRecorded,
    decided_by: Decider,
) -> Result<MovePlan> {
    let v = &recorded.verdict;
    let (hash, seed, card) = promotable(f, registry, v)?;
    let evidence =
        ChampionEvidence::new(&f.declared.experiment, pins_of(v, seed, card), decided_by)
            .with_verdict(&v.arm, seed, &recorded.verdict_id, v.decision.clone());
    Ok(MovePlan {
        tenant: f.declared.tenant.clone(),
        model: f.declared.model.clone(),
        hash,
        evidence,
        policy: f.declared.promotion,
        expectation: judged_against(f, pos, v),
        change_id: recorded.verdict_id.clone(),
    })
}

/// The aliases an operator governs (`$BLUT_MODEL_GOVERNED_ALIASES`).
fn governed() -> Vec<String> {
    crate::exp::actor::governed_aliases(
        std::env::var("BLUT_MODEL_GOVERNED_ALIASES").ok().as_deref(),
    )
}

/// The operator's gate on `champion`, when they govern it: their command
/// (`$BLUT_MODEL_GATE_CMD`), else not configured. `None` when ungoverned.
async fn operator_gate(plan: &MovePlan) -> Option<GateVerdict> {
    let governed = governed();
    let governed: Vec<&str> = governed.iter().map(String::as_str).collect();
    if !mr::is_governed(CHAMPION_ALIAS, &governed) {
        return None;
    }
    let spec = std::env::var("BLUT_MODEL_GATE_CMD").ok();
    let Some(gate) = spec.as_deref().and_then(mr::GateCmd::parse) else {
        return Some(GateVerdict::NotConfigured);
    };
    Some(
        mr::run_gate_async(
            &gate,
            &plan.hash,
            &plan.model,
            CHAMPION_ALIAS,
            &plan.change_id,
            GATE_TIMEOUT,
        )
        .await,
    )
}

/// Run the operator's gate, move the pointer, and record the move in the
/// ledger. The registry is opened after the gate has run, so nothing waits
/// on the gate while holding a connection.
async fn commit(
    src: &Sources,
    declared: &ExperimentDeclared,
    plan: &MovePlan,
) -> Result<std::result::Result<ChampionMove, ChampionMoveError>> {
    let gate = operator_gate(plan).await;
    let governed = governed();
    let governed: Vec<&str> = governed.iter().map(String::as_str).collect();
    let mut registry = mr::open_at(&src.registry_db)?;
    let moved = mr::promote_champion(
        &mut registry,
        &plan.hash,
        &plan.tenant,
        &plan.model,
        &plan.evidence,
        plan.policy,
        &plan.expectation,
        &governed,
        gate.as_ref(),
        now_unix(),
    );
    if moved.is_ok() {
        crate::exp::reconcile::record_moves(&src.ledger(), &registry, declared)?;
    }
    Ok(moved)
}

/// The champion move that verdict `verdict_id` made already, if any. A
/// rollback row copies the evidence of the step it restores, so it does not
/// count.
fn moved_by(
    registry: &Connection,
    tenant: &str,
    model: &str,
    verdict_id: &str,
) -> Result<Option<ChampionMove>> {
    let rows = mr::history_records(registry, tenant, model, CHAMPION_ALIAS)?;
    Ok(rows.iter().enumerate().find_map(|(i, row)| {
        let by_verdict = row.kind != "rollback"
            && row
                .evidence
                .as_ref()
                .and_then(|e| e.get("verdict_id"))
                .and_then(|id| id.as_str())
                == Some(verdict_id);
        by_verdict.then(|| {
            let from = i.checked_sub(1).map(|j| rows[j].model_hash.clone());
            ChampionMove::new(from, &row.model_hash, row.seq)
        })
    }))
}

/// The error of a move that did not happen.
fn move_error(e: ChampionMoveError, stale_hint: &str) -> anyhow::Error {
    match e {
        e @ ChampionMoveError::StaleVerdict { .. } => {
            OpError::Stale(format!("{e}{stale_hint}")).into()
        }
        ChampionMoveError::Refused(why) => refused(why),
        other => other.into(),
    }
}

/// Do what the experiment's promotion policy says with a recorded verdict:
///
/// - `auto` and a promote verdict: `@champion` moves to the arm's first seed
///   (`Decider::Auto`), against the champion the verdict was judged on. A
///   champion that moved since gives [`PolicyOutcome::StaleVerdict`]. Running
///   it again for the same verdict changes nothing;
/// - `approve` and a promote verdict: [`PolicyOutcome::AwaitingApproval`];
/// - anything else, and every control arm: [`PolicyOutcome::NoAction`].
pub async fn apply_policy(src: &Sources, recorded: &VerdictRecorded) -> Result<PolicyOutcome> {
    let read = read_ledger(src)?;
    let declared = find(&read, Some(&recorded.tenant), &recorded.experiment)?;
    let f = Folded::of(&read, declared);
    let control = f.arm(&recorded.verdict.arm).is_some_and(|arm| arm.control);
    if control || recorded.verdict.decision != Decision::Promote {
        return Ok(PolicyOutcome::NoAction);
    }
    match recorded.action {
        VerdictAction::AwaitingApproval => return Ok(PolicyOutcome::AwaitingApproval),
        VerdictAction::Auto => {}
        _ => return Ok(PolicyOutcome::NoAction),
    }
    let plan = {
        let registry = mr::open_at(&src.registry_db)?;
        let done = moved_by(
            &registry,
            &declared.tenant,
            &declared.model,
            &recorded.verdict_id,
        )?;
        if let Some(done) = done {
            crate::exp::reconcile::record_moves(&src.ledger(), &registry, declared)?;
            return Ok(PolicyOutcome::Promoted(done));
        }
        let pos = f
            .verdicts
            .iter()
            .find(|(_, v)| v.verdict_id == recorded.verdict_id)
            .map_or(usize::MAX, |(pos, _)| *pos);
        let decider = Decider::Auto {
            policy_hash: recorded.verdict.policy_hash.clone(),
        };
        verdict_plan(&f, &registry, pos, recorded, decider)?
    };
    Ok(match commit(src, declared, &plan).await? {
        Ok(moved) => PolicyOutcome::Promoted(moved),
        Err(e @ ChampionMoveError::StaleVerdict { .. }) => {
            PolicyOutcome::StaleVerdict(e.to_string())
        }
        Err(ChampionMoveError::Refused(why)) => PolicyOutcome::Refused(why),
        Err(e) => return Err(e.into()),
    })
}

/// A person promotes `arm` on its newest verdict, for `reason`:
/// `Decider::Approved` for a promote verdict, `Decider::Override` (only with
/// `override_`) for a reject or indeterminate one. A verdict that is not
/// comparable is refused, `--override` or not, as is a control arm. When the
/// champion moved since the verdict, the error says to recompute it.
/// Promoting the checkpoint that is champion already changes nothing.
pub async fn promote_manual(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
    reason: &str,
    actor: &str,
    override_: bool,
) -> Result<ChampionMove> {
    let read = read_ledger(src)?;
    let declared = find(&read, tenant, exp)?;
    let f = Folded::of(&read, declared);
    let created = f
        .arm(arm)
        .ok_or_else(|| not_found(format!("experiment '{exp}' has no arm '{arm}'")))?;
    if created.control {
        return Err(refused(format!(
            "'{arm}' is a control arm: it is never promoted"
        )));
    }
    let (pos, recorded) = f.newest_verdict(arm).ok_or_else(|| {
        not_found(format!(
            "arm '{arm}' has no verdict yet; see `blut exp verdict {exp} {arm}`"
        ))
    })?;
    let (actor, reason) = (actor.to_string(), reason.to_string());
    let decider = match &recorded.verdict.decision {
        Decision::NotComparable { .. } => {
            return Err(OpError::NotComparable(format!(
                "the verdict on '{arm}' is not comparable: nothing can promote on it, \
                 --override included"
            ))
            .into());
        }
        Decision::Promote if !override_ => Decider::Approved { actor, reason },
        Decision::Promote | Decision::Reject { .. } | Decision::Indeterminate { .. }
            if override_ =>
        {
            Decider::Override { actor, reason }
        }
        Decision::Reject { .. } | Decision::Indeterminate { .. } => {
            return Err(refused(format!(
                "the verdict on '{arm}' does not promote it; pass --override with a --reason \
                 to promote against it"
            )));
        }
        _ => {
            return Err(refused(format!(
                "the verdict on '{arm}' draws no conclusion that promotes"
            )));
        }
    };
    let plan = {
        let registry = mr::open_at(&src.registry_db)?;
        let plan = verdict_plan(&f, &registry, pos, recorded, decider)?;
        if let Some(now) = mr::current_champion(&registry, &plan.tenant, &plan.model)?
            && now.model_hash == plan.hash
        {
            crate::exp::reconcile::record_moves(&src.ledger(), &registry, declared)?;
            let rows = mr::history_records(&registry, &plan.tenant, &plan.model, CHAMPION_ALIAS)?;
            let from = rows
                .len()
                .checked_sub(2)
                .map(|i| rows[i].model_hash.clone());
            return Ok(ChampionMove::new(from, now.model_hash, now.generation));
        }
        plan
    };
    commit(src, declared, &plan)
        .await?
        .map_err(|e| move_error(e, &format!(": `blut exp verdict {exp} {arm} --recompute`")))
}

/// What a scorecard pins a champion to.
fn pins_of_card(declared: &ExperimentDeclared, card: &ScorecardRecorded) -> ChampionPins {
    let (arm, seed) = match &card.scorecard.subject {
        ScoredSubject::Trial { arm, seed, .. } => (Some(arm.clone()), Some(*seed)),
        _ => (None, None),
    };
    ChampionPins::new(
        &card.scorecard.suite_hash,
        card.scorecard
            .subject
            .config_fingerprint()
            .unwrap_or_default(),
    )
    .with_policy_hash(declared.policy_hash.clone())
    .with_scorecard_ids(vec![card.scorecard_id.clone()])
    .with_arm(arm)
    .with_seed(seed)
    .with_comparability(card.scorecard.comparability.clone())
}

/// The scorecard `scorecard_id` of the experiment, which must measure
/// `hash`.
fn card_of<'a>(f: &Folded<'a>, scorecard_id: &str, hash: &str) -> Result<&'a ScorecardRecorded> {
    let card = f.scorecard(scorecard_id).ok_or_else(|| {
        not_found(format!(
            "experiment '{}' has no scorecard {scorecard_id}",
            f.declared.experiment
        ))
    })?;
    let measured = card.scorecard.subject.model_id();
    if measured != hash {
        return Err(refused(format!(
            "scorecard {scorecard_id} measures {measured}, not {hash}"
        )));
    }
    Ok(card)
}

/// A checkpoint named by `blut exp champion set`: its hash, and the job that
/// produced it when one is known.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    /// The checkpoint.
    pub hash: String,
    /// The job that produced it. `None` for a bare hash, which therefore
    /// cannot be replicated (docs/EXPERIMENTS.md §7).
    pub job: Option<String>,
}

/// The lineage content id of the model `job` produced: the output of node
/// `node`, else of stage `stage`, else the job's last output.
fn lineage_model(
    src: &Sources,
    job: &str,
    node: Option<u32>,
    stage: &str,
) -> Result<Option<String>> {
    let Some(db) = crate::lineage_db::LineageDb::open_read_only_at(&src.lineage_db)? else {
        return Ok(None);
    };
    let rows = db.find_artifacts("")?;
    let of_job: Vec<_> = rows.iter().filter(|a| a.job_id == job).collect();
    let pick = node
        .and_then(|n| of_job.iter().find(|a| a.stage_idx == i64::from(n)))
        .or_else(|| of_job.iter().find(|a| a.stage_name == stage))
        .map(|a| a.content_hash.clone());
    Ok(match pick {
        Some(hash) => Some(hash),
        None => db.terminal_artifact(job)?.map(|a| a.content_hash),
    })
}

/// Resolve what `blut exp champion set` names: a bare hash, `job:<id>`, or
/// `model://<name>@<alias>`.
///
/// A checkpoint belongs to one model name (`model_registry::register`). A
/// `model://other@x` of another name therefore resolves through its origin job
/// to that job's lineage content id. When that is the same hash as `other`'s,
/// it is refused with the advice to register it under this experiment's model
/// by passing `job:<id>`.
pub fn resolve_model_ref(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    reference: &str,
) -> Result<ModelRef> {
    let read = read_ledger(src)?;
    let d = find(&read, tenant, exp)?;
    if let Some(job) = reference.strip_prefix("job:") {
        let hash = lineage_model(src, job, None, &d.model_stage)?.ok_or_else(|| {
            not_found(format!(
                "job {job} has no model output in the lineage index"
            ))
        })?;
        return Ok(ModelRef {
            hash,
            job: Some(job.to_string()),
        });
    }
    let Some((name, alias)) = mr::parse_model_uri(reference) else {
        return Ok(ModelRef {
            hash: reference.to_string(),
            job: None,
        });
    };
    let registry = mr::open_at(&src.registry_db)?;
    let pointed = mr::resolve_pointer(&registry, &d.tenant, name, alias)?
        .ok_or_else(|| not_found(format!("{reference} points at nothing")))?;
    let origin = mr::origins(&registry, &pointed)?.into_iter().next();
    if name == d.model {
        return Ok(ModelRef {
            hash: pointed,
            job: origin.map(|o| o.job_id),
        });
    }
    let Some(origin) = origin else {
        return Err(refused(format!(
            "{reference} is a checkpoint of model '{name}' with no origin job; a checkpoint \
             belongs to one model name, so it cannot become the champion of '{}'",
            d.model
        )));
    };
    match lineage_model(src, &origin.job_id, origin.node_idx, &d.model_stage)? {
        Some(id) if id != pointed => Ok(ModelRef {
            hash: id,
            job: Some(origin.job_id),
        }),
        _ => Err(refused(format!(
            "{reference} is a checkpoint of model '{name}': register under {} by passing \
             job:{}",
            d.model, origin.job_id
        ))),
    }
}

/// Make the checkpoint `reference` names ([`resolve_model_ref`]) the first
/// champion of `exp`, pinned to its scorecard `scorecard_id`
/// (`Decider::Bootstrap`).
///
/// The model must be registered under the experiment's model name: an
/// unregistered hash is registered there, a job's checkpoint gets its origin,
/// and a hash of another model name is refused. The experiment claims its
/// model name when it has not yet (D3).
pub async fn bootstrap(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    reference: &str,
    scorecard_id: &str,
    actor: &str,
    reason: &str,
) -> Result<ChampionMove> {
    let model = resolve_model_ref(src, tenant, exp, reference)?;
    let read = read_ledger(src)?;
    let declared = find(&read, tenant, exp)?;
    let f = Folded::of(&read, declared);
    let card = card_of(&f, scorecard_id, &model.hash)?;
    let (t, name) = (declared.tenant.as_str(), declared.model.as_str());
    let now = now_unix();
    {
        let registry = mr::open_at(&src.registry_db)?;
        match mr::get_model(&registry, &model.hash)? {
            Some(m) if m.name != name || m.tenant != t => {
                return Err(refused(format!(
                    "{} is a checkpoint of model '{}'; a checkpoint belongs to one model name, \
                     so it cannot become the champion of '{name}'",
                    model.hash, m.name
                )));
            }
            Some(_) => {}
            None => {
                let source = model.job.as_ref().map(|j| format!("job:{j}"));
                mr::register(&registry, &model.hash, name, t, source.as_deref(), now)?;
            }
        }
        if let Some(job) = &model.job
            && !mr::origins(&registry, &model.hash)?
                .iter()
                .any(|o| &o.job_id == job)
        {
            mr::record_origin(
                &registry,
                &mr::ModelOrigin::new(&model.hash, t, name, job),
                now,
            )?;
        }
        if mr::name_owner(&registry, t, name)?.is_none() {
            mr::claim_name(&registry, t, name, exp, now)?;
            let claimed = ModelClaimed::new(t, exp, now, name, actor);
            src.ledger().append(&claimed.into())?;
        }
    }
    let decided_by = Decider::Bootstrap {
        actor: actor.to_string(),
        reason: reason.to_string(),
    };
    let pins = pins_of_card(declared, card);
    let evidence = ChampionEvidence::new(exp, pins.clone(), decided_by)
        .with_arm(pins.arm.clone())
        .with_seed(pins.seed);
    let plan = MovePlan {
        tenant: t.to_string(),
        model: name.to_string(),
        hash: model.hash,
        evidence,
        policy: declared.promotion,
        expectation: ChampionExpectation::new(None, None),
        change_id: scorecard_id.to_string(),
    };
    commit(src, declared, &plan)
        .await?
        .map_err(|e| move_error(e, ""))
}

/// Pin the champion to its scorecard `scorecard_id` on the suite as it is
/// now: the same checkpoint with new pins (`Decider::Repin`).
pub async fn repin(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    scorecard_id: &str,
    actor: &str,
    reason: &str,
) -> Result<ChampionMove> {
    let read = read_ledger(src)?;
    let declared = find(&read, tenant, exp)?;
    let f = Folded::of(&read, declared);
    let (t, name) = (declared.tenant.as_str(), declared.model.as_str());
    let (state, last) = {
        let registry = mr::open_at(&src.registry_db)?;
        let state = mr::current_champion(&registry, t, name)?
            .ok_or_else(|| not_found(format!("experiment '{exp}' has no champion")))?;
        let last = mr::history_records(&registry, t, name, CHAMPION_ALIAS)?
            .pop()
            .and_then(|row| row.evidence)
            .and_then(|e| serde_json::from_value::<ChampionEvidence>(e).ok());
        (state, last)
    };
    let card = card_of(&f, scorecard_id, &state.model_hash)?;
    let mut pins = pins_of_card(declared, card);
    if pins.arm.is_none()
        && let Some(held) = &state.pins
    {
        if pins.config_fingerprint.is_empty() {
            pins.config_fingerprint = held.config_fingerprint.clone();
        }
        pins = pins.with_arm(held.arm.clone()).with_seed(held.seed);
    }
    let decided_by = Decider::Repin {
        actor: actor.to_string(),
        reason: reason.to_string(),
    };
    let evidence = ChampionEvidence::new(exp, pins, decided_by)
        .with_arm(last.as_ref().and_then(|e| e.arm.clone()))
        .with_seed(last.as_ref().and_then(|e| e.seed));
    let plan = MovePlan {
        tenant: t.to_string(),
        model: name.to_string(),
        hash: state.model_hash.clone(),
        evidence,
        policy: declared.promotion,
        expectation: ChampionExpectation::of(Some(&state)),
        change_id: scorecard_id.to_string(),
    };
    commit(src, declared, &plan)
        .await?
        .map_err(|e| move_error(e, ""))
}

/// What [`rollback`] did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolledBack {
    /// The move.
    pub moved: ChampionMove,
    /// The pins the restored champion has again.
    pub pins: Option<ChampionPins>,
    /// Set when they are not on the suite the experiment declares now.
    pub warning: Option<String>,
}

/// Roll `@champion` back one step, as `actor` for `reason`. It warns when the
/// restored champion was scored on another suite than the one the experiment
/// declares now: verdicts against it then need a rescore first.
pub fn rollback(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    actor: &str,
    reason: &str,
) -> Result<RolledBack> {
    let read = read_ledger(src)?;
    let declared = find(&read, tenant, exp)?;
    let (t, name) = (declared.tenant.as_str(), declared.model.as_str());
    let mut registry = mr::open_at(&src.registry_db)?;
    let moved = mr::rollback_champion(&mut registry, t, name, actor, reason, now_unix())
        .map_err(|e| move_error(e, ""))?;
    crate::exp::reconcile::record_moves(&src.ledger(), &registry, declared)?;
    let pins = mr::current_champion(&registry, t, name)?.and_then(|state| state.pins);
    let rescore = format!("rescore it (`blut exp champion rescore {exp}`) before new verdicts");
    let warning = match &pins {
        Some(p) if !declared.suite_hash.is_empty() && p.suite_hash != declared.suite_hash => {
            Some(format!(
                "the restored champion was scored on suite {}, not on the experiment's suite \
                 {}; {rescore}",
                p.suite_hash, declared.suite_hash
            ))
        }
        None => Some(format!(
            "the restored champion was set outside `blut exp` and has no pins; {rescore}"
        )),
        _ => None,
    };
    Ok(RolledBack {
        moved,
        pins,
        warning,
    })
}

/// What [`reject`] did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejected {
    /// The verdict the rejection rests on.
    pub verdict_id: String,
    /// `false` when the arm was rejected on that verdict already.
    pub appended: bool,
}

/// A person agrees with the verdict on `arm` and closes it:
/// `ArmDisposition{Rejected}` with the verdict as its reference. The arm's
/// aliases stay (D5). An arm that was never submitted has no `ArmCreated` and
/// is refused with the advice to kill it instead, as is an arm without a
/// verdict.
pub fn reject(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
    reason: &str,
    actor: &str,
) -> Result<Rejected> {
    let mut failure: Option<anyhow::Error> = None;
    let outcome = src.ledger().update(|read| {
        let decided = (|| -> Result<(Vec<ExpRecord>, Rejected)> {
            let declared = find(read, tenant, exp)?;
            let f = Folded::of(read, declared);
            let kill = format!("use `blut exp arm kill {exp} {arm}`");
            if f.arm(arm).is_none() {
                return Err(not_found(format!(
                    "arm '{arm}' was never submitted: {kill}"
                )));
            }
            let (_, verdict) = f.newest_verdict(arm).ok_or_else(|| {
                refused(format!("arm '{arm}' has no verdict to agree with: {kill}"))
            })?;
            let verdict_id = verdict.verdict_id.clone();
            let same = f
                .disposition(arm)
                .is_some_and(|d| d.state == ArmState::Rejected && d.reference == verdict_id);
            if same {
                let done = Rejected {
                    verdict_id,
                    appended: false,
                };
                return Ok((Vec::new(), done));
            }
            let record = ArmDisposition::new(
                &declared.tenant,
                exp,
                now_unix(),
                arm,
                ArmState::Rejected,
                reason,
                actor,
            )
            .with_reference(verdict_id.clone());
            let done = Rejected {
                verdict_id,
                appended: true,
            };
            Ok((vec![record.into()], done))
        })();
        decided.map_err(|e| {
            let message = e.to_string();
            failure = Some(e);
            crate::error::TrainError::other(message)
        })
    });
    match (outcome, failure) {
        (Ok(done), _) => Ok(done),
        (Err(_), Some(e)) => Err(e),
        (Err(e), None) => Err(e.into()),
    }
}

// ── model cards ─────────────────────────────────────────────────────

/// The alias of seed `seed` of `arm`, of `arm`, or `champion`.
pub fn alias_of(arm: Option<&str>, seed: Option<u64>) -> String {
    match (arm, seed) {
        (Some(arm), Some(seed)) => arm_seed_alias(arm, seed),
        (Some(arm), None) => arm_alias(arm),
        (None, _) => CHAMPION_ALIAS.to_string(),
    }
}

/// The model card of the checkpoint that `alias` of `exp`'s model points at,
/// with its experiment section: the arm and seed it came from, its scorecard
/// on the experiment's suite, and the verdicts on its arm. `pointers` lists
/// every alias that points at it now; they are not part of `card_hash`. A
/// checkpoint with no arm and seed (set by bare hash) gets no experiment
/// section.
///
/// An export: the experiment, the checkpoint and the run part pass the
/// export boundary ([`crate::export::ExportBoundary`]). An experiment the
/// boundary withholds reads as no experiment, and a checkpoint it withholds
/// as an alias that points at nothing. The run part is the lineage card of
/// the checkpoint, or else the run of its origin job
/// (`model_origins.job_id`) when the boundary allows that job and the index
/// holds its run in the experiment's tenant. The experiment section has no
/// scorecard or verdict that an export of the experiment leaves out for a
/// job it was drawn from (a scorecard an eval job the boundary withholds
/// measured, a verdict computed from one or naming a seed of a trial it
/// withholds).
pub fn card(src: &Sources, tenant: Option<&str>, exp: &str, alias: &str) -> Result<ModelCard> {
    card_with(src, tenant, exp, alias, |_, card| Ok(card))
}

/// [`card`], handed to `emit` with the export boundary that judged it, so
/// whatever prints the card passes the boundary's backstop too (`blut exp
/// card` prints its JSON through `emit_export` and its text through
/// `export_rendered`). The card passed the boundary's redaction, in the
/// shape it is printed, before its hash was taken (the boundary's
/// `model_card_as_shown`): a verdict's champion the boundary withholds, and
/// any identifier it withholds in the decisions, read `[withheld]`, so the
/// card and its hash are the same whatever is withheld, and the printed
/// card verifies.
pub fn card_with<T>(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    alias: &str,
    emit: impl FnOnce(&crate::export::ExportBoundary<'_>, ModelCard) -> Result<T>,
) -> Result<T> {
    let read = read_ledger(src)?;
    // A store the export cannot read refuses it with the one fixed text: a
    // path or a store's own error in it is a leak.
    let refused = |_| anyhow::anyhow!("{}", crate::export::EXPORT_REFUSED);
    let lineage =
        match crate::lineage_db::LineageDb::open_read_only_at(&src.lineage_db).map_err(refused)? {
            Some(db) => db,
            None => crate::lineage_db::LineageDb::empty().map_err(refused)?,
        };
    let mut stores = crate::export::Stores::from_env().map_err(refused)?;
    stores.lineage = src.lineage_db.clone();
    stores.models = src.registry_db.clone();
    stores.jobs = src.jobs_dir.clone();
    let boundary = crate::export::ExportBoundary::open(&lineage, &stores).map_err(refused)?;
    let declared = find_exported(&boundary, &read, tenant, exp)?;
    let mut f = Folded::of(&read, declared);
    // What an export of the experiment leaves out for a job it was drawn
    // from (exp::view): no scorecard or verdict of the card comes from it.
    let out = super::view::withheld_for_jobs(&read, declared, &boundary)?;
    f.scorecards
        .retain(|s| !out.cards.contains(s.scorecard_id.as_str()));
    f.verdicts
        .retain(|(_, v)| !out.verdicts.contains(v.verdict_id.as_str()));
    let (t, model) = (declared.tenant.as_str(), declared.model.as_str());
    let points_at_nothing = || not_found(format!("model://{model}@{alias} points at nothing"));
    let registry = mr::open_read_only(&src.registry_db)?.ok_or_else(points_at_nothing)?;
    let hash = mr::resolve_pointer(&registry, t, model, alias)?.ok_or_else(points_at_nothing)?;
    if !boundary.allows(crate::export::Subject::Model {
        tenant: t,
        hash: &hash,
    })? {
        return Err(points_at_nothing());
    }
    let origin = mr::origins(&registry, &hash)?
        .into_iter()
        .rev()
        .find(|o| o.experiment.as_deref() == Some(exp));
    let mut content = lineage_content(
        &boundary,
        t,
        &hash,
        origin.as_ref().map(|o| o.job_id.as_str()),
    )?;
    let (arm, seed) = match &origin {
        Some(o) => (o.arm.clone(), o.seed),
        None => {
            let pins = mr::current_champion(&registry, t, model)?
                .filter(|s| s.model_hash == hash)
                .and_then(|s| s.pins);
            (
                pins.as_ref().and_then(|p| p.arm.clone()),
                pins.and_then(|p| p.seed),
            )
        }
    };
    if let (Some(arm), Some(seed)) = (arm, seed) {
        content = content.with_experiment(Some(card_experiment(&f, &hash, &arm, seed)));
    }
    let mut card = ModelCard::new(content);
    card.pointers = mr::list_pointers(&registry, Some(t), Some(model))?
        .into_iter()
        .filter(|p| p.model_hash == hash)
        .map(|p| format!("model://{model}@{}", p.alias))
        .collect();
    let card = boundary.model_card_as_shown(&card)?;
    emit(&boundary, card)
}

/// The declaration of `exp` an export may show: [`find`] among the
/// experiments the boundary allows, so neither an error nor a tenant list
/// names a withheld one.
fn find_exported<'a>(
    boundary: &crate::export::ExportBoundary<'_>,
    read: &'a ExpLedgerRead,
    tenant: Option<&str>,
    exp: &str,
) -> Result<&'a ExperimentDeclared> {
    let wanted = tenant.map(crate::exp::spec::tenant_key);
    let mut found = Vec::new();
    for d in declarations(read) {
        if d.experiment == exp
            && wanted.as_ref().is_none_or(|t| *t == d.tenant)
            && boundary.allows(crate::export::Subject::Experiment { tenant: &d.tenant })?
        {
            found.push(d);
        }
    }
    match found.as_slice() {
        [one] => Ok(one),
        [] => Err(not_found(format!(
            "no experiment '{exp}'. Run `blut exp list` to see the experiments"
        ))),
        many => Err(not_found(format!(
            "experiment '{exp}' is in the tenants {}; pass --tenant",
            many.iter()
                .map(|d| d.tenant.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// The lineage part of a card: the lineage card of `hash` through the
/// boundary, or, when the index has none, the run of `job`, the
/// checkpoint's origin. `job` comes from the model registry, so it counts
/// only when the boundary allows it and the index holds its run in
/// `tenant`, the experiment's. A checkpoint no index knows gets a card that
/// names only its hash: the boundary judged that hash already.
fn lineage_content(
    boundary: &crate::export::ExportBoundary<'_>,
    tenant: &str,
    hash: &str,
    job: Option<&str>,
) -> Result<CardContent> {
    let db = boundary.lineage();
    let mut content = db
        .model_card(hash, crate::lineage_db::Visibility::Export(boundary))?
        .map(|card| card.content)
        .unwrap_or_else(|| CardContent::new(hash));
    if let Some(job) = job
        && content.job_id.as_deref() != Some(job)
        && let Some(run) = boundary.run(job)?
        && same_tenant(&run.tenant, tenant)
    {
        let mut metrics = db.final_metrics(job)?;
        metrics.sort_by(|a, b| a.0.cmp(&b.0));
        content = content
            .with_job_id(Some(job.to_string()))
            .with_recipe(Some(run.recipe))
            .with_config_fingerprint(run.config_fingerprint)
            .with_gate_outcome(run.outcome)
            .with_metrics(metrics);
    }
    Ok(content)
}

/// Whether a run's tenant `run_tenant` is `tenant`. A tenant that does not
/// parse is no tenant, so it is never the same.
fn same_tenant(run_tenant: &str, tenant: &str) -> bool {
    matches!(
        (crate::tenant::Tenant::parse(run_tenant), crate::tenant::Tenant::parse(tenant)),
        (Some(run), Some(experiment)) if run == experiment
    )
}

/// The experiment section of the card of `hash`, seed `seed` of `arm`.
fn card_experiment(f: &Folded<'_>, hash: &str, arm: &str, seed: u64) -> CardExperiment {
    let mine: Vec<&ScorecardRecorded> = f
        .scorecards
        .iter()
        .filter(|s| s.scorecard.subject.model_id() == hash)
        .copied()
        .collect();
    let card = mine
        .iter()
        .rev()
        .find(|s| s.scorecard.suite_hash == f.declared.suite_hash)
        .or_else(|| mine.last());
    let verdicts: Vec<CardVerdict> = f
        .verdicts
        .iter()
        .filter(|(_, v)| v.verdict.arm == arm)
        .map(|(_, v)| {
            CardVerdict::new(
                &v.verdict_id,
                v.verdict.decision.clone(),
                &v.verdict.champion_model_id,
            )
        })
        .collect();
    CardExperiment::new(&f.declared.experiment, arm, seed)
        .with_scorecard_id(card.map(|c| c.scorecard_id.clone()).unwrap_or_default())
        .with_suite_hash(
            card.map(|c| c.scorecard.suite_hash.clone())
                .unwrap_or_default(),
        )
        .with_verdicts(verdicts)
}

pub(crate) fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
