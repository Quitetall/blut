// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queues trials and starts their drivers. Written by package EX-submit
//! (docs/EXPERIMENTS.md §9, "EX-submit").
//!
//! [`submit`] is `blut exp submit`: it resolves the arms, checks the suite
//! against the champion's pins, expands arm × seed, builds each arm's train
//! plan dry, projects the budget and appends every line in one locked
//! update: the declaration and the model name claim when they are new, each
//! arm's `arm_created` at its first enqueue or for a new revision, then a
//! `trial_queued` per trial (and its `trial_refused` when the budget refuses
//! it). Then it starts drivers: detached units ([`super::unit::spawn_driver`])
//! up to `max_parallel`, round-robin across arms, or, with
//! [`Start::Foreground`], `driver::run_trial` in this process, one
//! trial at a time.
//!
//! The other verbs are here too: [`approve`], [`cancel`], [`pause`],
//! [`unpause`], [`resume`], and the champion's [`champion_set`],
//! [`champion_train`], [`champion_rescore`] and [`champion_replicate`].
//!
//! From the first `trial_queued` on, every seed and retry of an arm's
//! revision uses its `ArmCreated.resolved`: the files on disk are not read
//! again for it.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow};
use blut_types::admission::QueueClass;
use blut_types::experiment::{
    ApprovalRule, ApprovalState, ArmCreated, ArmSpec, BOOTSTRAP_ARM, ChampionPins, ChampionRef,
    ChangeCause, ExpRecord, ExperimentDeclared, ExperimentSpec, ExperimentState, FindingLevel,
    ModelClaimed, ParentRef, PreflightOutcome, PreflightRecord, ScoredSubject, SeedSpec,
    StateChange, StatsLevel, SubmitReport, TrialApproved, TrialEnded, TrialMarker, TrialOutcome,
    TrialPurpose, TrialQueued, TrialRefusal, TrialRefused, TrialRole, TrialStarted,
    is_reserved_arm_name, is_valid_seed,
};

use super::arms::{self, ArmContext, EngineArm, Identity, ResolveOptions};
use super::budget::{self, BudgetState, NodeEstimateInput, Projection, ProjectionRequest};
use super::champion::{self, Folded, Sources};
use super::ledger::ExpLedgerRead;
use super::spec::{self, SpecSearch};
use super::unit::{self, SpawnResult};
use crate::cli::CliExit;
// Exit code of a usage or spec error.
use crate::cli::exit::EXIT_USAGE;
use crate::framework::Catalog;
use crate::model_registry::{self as mr, ChampionState, ModelOrigin};

// The submodules name these as `super::<module>`.
use super::{actor, driver, ids, preflight, trial, view};
mod batch;
mod champion_verbs;
mod control;
mod drivers;
mod sides;
pub(crate) use batch::refusal_text;
use batch::{claim_in_registry, plan_and_append, preflight_findings};
pub use champion_verbs::{champion_replicate, champion_rescore, champion_set, champion_train};
pub use control::{approve, cancel, pause, resume, unpause};
use drivers::{run_foreground, spawn_ready, start};
use sides::{
    counted_seeds, engine_arm, human_ms, index_of, nth_seed, replicate_seeds, seed_count,
    used_seeds, user_arm,
};

/// How many drivers a submit starts at once when the experiment does not
/// say (`max_parallel`).
pub const DEFAULT_MAX_PARALLEL: u32 = 4;

/// One side of a comparison that trains in at most this long gets every
/// listed seed; a slower one gets one.
pub const QUICK_SIDE_MS: u64 = budget::MS_PER_HOUR;

/// How often `--foreground` looks at the host queue for a hold reason.
const HOLD_POLL: Duration = Duration::from_secs(5);

/// How long `exp cancel` gives a job of a foreground driver to stop.
const CANCEL_GRACE: Duration = Duration::from_secs(10);

/// How the trials start once they are queued.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Start {
    /// One detached driver unit per trial, up to `max_parallel`.
    #[default]
    Detached,
    /// In this process, one trial at a time; no unit is started.
    Foreground,
    /// Not at all: the trials stay queued (`exp resume` starts them).
    Queued,
}

/// What `blut exp submit` is asked to do.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmitRequest {
    /// The experiment.
    pub exp: String,
    /// Its tenant, when its name is in several.
    pub tenant: Option<String>,
    /// The arms to queue.
    pub arms: Vec<String>,
    /// Seeds per side (`--seeds N`).
    pub seeds: Option<u32>,
    /// Queue finished trials again (`--rerun`).
    pub rerun: bool,
    /// Why (`--reason`); `--rerun` needs one.
    pub reason: Option<String>,
    /// Queue an arm whose preflight failed (`--no-preflight`).
    pub no_preflight: bool,
    /// How the trials start.
    pub start: Start,
}

impl SubmitRequest {
    /// Queue `arms` of `exp`.
    pub fn new(exp: impl Into<String>, arms: Vec<String>) -> Self {
        Self {
            exp: exp.into(),
            arms,
            ..Self::default()
        }
    }

    /// See [`SubmitRequest::tenant`].
    pub fn with_tenant(mut self, tenant: Option<String>) -> Self {
        self.tenant = tenant;
        self
    }

    /// See [`SubmitRequest::seeds`].
    pub fn with_seeds(mut self, seeds: Option<u32>) -> Self {
        self.seeds = seeds;
        self
    }

    /// See [`SubmitRequest::rerun`] and [`SubmitRequest::reason`].
    pub fn with_rerun(mut self, rerun: bool, reason: Option<String>) -> Self {
        self.rerun = rerun;
        self.reason = reason;
        self
    }

    /// See [`SubmitRequest::no_preflight`].
    pub fn with_no_preflight(mut self, no_preflight: bool) -> Self {
        self.no_preflight = no_preflight;
        self
    }

    /// See [`SubmitRequest::start`].
    pub fn with_start(mut self, start: Start) -> Self {
        self.start = start;
        self
    }
}

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

// ── the experiment as a submit sees it ──────────────────────────────

/// An experiment loaded for queueing: its spec, its records, its
/// declaration as the files say now, and its champion.
struct Session<'r> {
    reg: &'r Catalog,
    ctx: ArmContext,
    /// The declaration the files give now.
    declared: ExperimentDeclared,
    /// Whether `declared` differs from the newest on record (spec or suite).
    declare: bool,
    /// The experiment's model name.
    model: String,
    /// Whether the model name still has to be claimed.
    claim: bool,
    champion: Option<ChampionState>,
    actor: String,
    host: String,
}

impl<'r> Session<'r> {
    /// Load `exp` (of `tenant`, else the one tenant it is declared in).
    fn open(reg: &'r Catalog, exp: &str, tenant: Option<&str>) -> Result<Self> {
        let sources = Sources::from_env()?;
        let read = sources.ledger().read()?;
        let tenant = match tenant {
            Some(t) => spec::tenant_key(t),
            None => champion::find(&read, None, exp)
                .map(|d| d.tenant.clone())
                .unwrap_or_else(|_| spec::tenant_key("")),
        };
        let search = SpecSearch::from_env(None)?;
        let ctx = ArmContext::load(sources, exp, &tenant, &search)
            .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
        if let Some(class @ (QueueClass::Interactive | QueueClass::Ci)) = ctx.spec.class {
            return Err(usage(format!(
                "experiment `{exp}` declares class {class:?}: trials are batch work, so only \
                 batch (or no class) is accepted"
            )));
        }
        let declared = spec::declared(&ctx.spec, &ctx.dir, reg, false)
            .with_context(|| format!("declare experiment `{exp}`"))?;
        let newest = ctx.read.records.iter().rev().find_map(|r| match r {
            ExpRecord::ExperimentDeclared(d) if d.experiment == exp && d.tenant == ctx.tenant => {
                Some(d)
            }
            _ => None,
        });
        let declare = newest.is_none_or(|d| {
            d.spec_sha256 != declared.spec_sha256 || d.suite_hash != declared.suite_hash
        });
        let (model, claim, champion) =
            match mr::open_read_only(&ctx.sources.registry_db).map_err(|e| anyhow!("{e}"))? {
                None => (ctx.spec.model.clone(), true, None),
                Some(conn) => {
                    let claimed =
                        mr::claimed_name(&conn, &ctx.tenant, exp).map_err(|e| anyhow!("{e}"))?;
                    let (model, claim) = match claimed {
                        Some(name) => (name, false),
                        None => {
                            let owner = mr::name_owner(&conn, &ctx.tenant, &ctx.spec.model)
                                .map_err(|e| anyhow!("{e}"))?;
                            if let Some(owner) = owner.filter(|o| o != exp) {
                                return Err(usage(format!(
                                    "model name `{}` belongs to experiment `{owner}`; give \
                                     `{exp}` its own `model` in experiment.toml",
                                    ctx.spec.model
                                )));
                            }
                            (ctx.spec.model.clone(), true)
                        }
                    };
                    let champion = mr::current_champion(&conn, &ctx.tenant, &model)
                        .map_err(|e| anyhow!("{e}"))?;
                    (model, claim, champion)
                }
            };
        Ok(Self {
            reg,
            ctx,
            declared,
            declare,
            model,
            claim,
            champion,
            actor: super::actor::acting_user(),
            host: crate::host_identity::hostname(),
        })
    }

    fn exp(&self) -> &str {
        &self.ctx.spec.name
    }

    fn tenant(&self) -> &str {
        &self.ctx.tenant
    }

    fn read(&self) -> &ExpLedgerRead {
        &self.ctx.read
    }

    fn pins(&self) -> Option<&ChampionPins> {
        self.champion.as_ref().and_then(|c| c.pins.as_ref())
    }

    fn folded(&self) -> Option<Folded<'_>> {
        let declared = champion::find(self.read(), Some(self.tenant()), self.exp()).ok()?;
        Some(Folded::of(self.read(), declared))
    }

    /// Whether the champion was moved outside `blut exp` (D2).
    fn external(&self) -> bool {
        let moved_outside = self.folded().is_some_and(|f| {
            f.moves
                .last()
                .is_some_and(|(_, c)| c.cause == ChangeCause::External)
        });
        moved_outside || self.champion.as_ref().is_some_and(|c| c.external)
    }

    /// Step 1a: the suite must be the one the champion was scored on.
    fn check_suite(&self) -> Result<()> {
        let Some(pins) = self.pins() else {
            return Ok(());
        };
        if pins.suite_hash == self.declared.suite_hash {
            return Ok(());
        }
        let what = self
            .ctx
            .spec
            .suite
            .score
            .as_deref()
            .map(|s| s.rsplit_once(':').map_or(s, |(file, _)| file).to_string())
            .unwrap_or_else(|| "the suite".to_string());
        Err(usage(format!(
            "{what} changed since the champion was scored: blut exp champion rescore {}, then \
             submit again",
            self.exp()
        )))
    }

    /// Step 3: the champion trials are compared against; refused when there
    /// is none (unless `bootstrap`) or it moved outside `blut exp`.
    fn champion_ref(&self, bootstrap: bool) -> Result<(Option<ChampionRef>, String)> {
        if self.external() {
            return Err(usage(format!(
                "the champion of `{0}` was moved outside `blut exp`; run `blut exp champion \
                 rescore {0}` or `blut exp rollback {0}` first",
                self.exp()
            )));
        }
        let Some(state) = &self.champion else {
            if bootstrap {
                return Ok((None, String::new()));
            }
            return Err(usage(format!(
                "experiment `{0}` has no champion: set one with `blut exp champion set {0} \
                 job:<id> --reason WHY` or train one with `blut exp champion set {0} --train \
                 --reason WHY`",
                self.exp()
            )));
        };
        let pins = state.pins.as_ref();
        let reference = ChampionRef::new(&state.model_hash)
            .with_arm(pins.and_then(|p| p.arm.clone()))
            .with_seed(pins.and_then(|p| p.seed));
        let digest = pins.map(super::ids::pins_digest).unwrap_or_default();
        Ok((Some(reference), digest))
    }

    /// The approval a new trial gets.
    fn approval(&self) -> ApprovalState {
        match self.ctx.spec.approval {
            ApprovalRule::EachLaunch => ApprovalState::Pending,
            _ => ApprovalState::Granted,
        }
    }
}

/// One arm to queue, and its seeds.
struct Side {
    /// The revision its trials use.
    created: ArmCreated,
    /// Append `created` first: a first enqueue, or a new revision.
    register: bool,
    /// `(seed, seed index, purpose)`, in order.
    seeds: Vec<(u64, u32, TrialPurpose)>,
}

/// What one locked append holds besides the declaration and the claim.
#[derive(Default)]
struct Batch {
    sides: Vec<Side>,
    /// Lines appended after the trials (an adopted train job).
    after: Vec<ExpRecord>,
    /// The trials train nothing (a rescore, an adopted job): no train plan
    /// is built and nothing is skipped as done.
    no_train: bool,
}

// ── submit ──────────────────────────────────────────────────────────

/// `blut exp submit`: queue `req.arms` of `req.exp` and start their drivers
/// (see the module docs). A refusal of the whole submit is a usage error
/// (exit 2) and writes nothing; a trial the budget refuses is in
/// [`SubmitReport::refused`].
pub async fn submit(reg: &Catalog, req: &SubmitRequest) -> Result<SubmitReport> {
    if req.rerun && req.reason.as_deref().is_none_or(|r| r.trim().is_empty()) {
        return Err(usage("--rerun needs --reason WHY"));
    }
    if req.arms.is_empty() {
        return Err(usage("name the arms to submit"));
    }
    if req.seeds == Some(0) {
        return Err(usage("--seeds must be at least 1"));
    }
    preflight_start(req.start)?;
    let s = Session::open(reg, &req.exp, req.tenant.as_deref())?;
    s.check_suite()?;
    let champion = s.champion_ref(false)?;

    // 1. The arms, and 4. their seeds.
    let mut notes = Vec::new();
    let mut batch = Batch::default();
    let mut most = 0u32;
    let mut names = BTreeSet::new();
    for name in &req.arms {
        if !names.insert(name.as_str()) {
            continue;
        }
        let (created, register) = user_arm(&s, name, &mut notes)?;
        let (n, why) = seed_count(&s, &created, req.seeds);
        check_seed_use(&created, n)?;
        most = most.max(n);
        let purpose = if created.control {
            TrialPurpose::Control
        } else {
            TrialPurpose::Challenger
        };
        let seeds: Vec<(u64, u32, TrialPurpose)> = match &created.seeds {
            Some(SeedSpec::List(list)) if req.seeds.is_none() => list
                .iter()
                .enumerate()
                .map(|(i, seed)| (*seed, u32::try_from(i).unwrap_or(u32::MAX), purpose))
                .collect(),
            _ => (0..n)
                .map(|i| (nth_seed(&s.ctx.spec.seeds.list, i), i, purpose))
                .collect(),
        };
        if let Some((seed, ..)) = seeds.iter().find(|(seed, ..)| !is_valid_seed(*seed)) {
            return Err(usage(format!("seed {seed} is past i64::MAX")));
        }
        notes.push(seed_note(&s, &created, &seeds, &why));
        batch.sides.push(Side {
            created,
            register,
            seeds,
        });
    }

    // 4. The champion's missing seeds, under a config-level policy.
    let level = s.ctx.spec.metrics.stats.level;
    if matches!(level, StatsLevel::Auto | StatsLevel::Config) && most > 1 {
        match champion_side(&s, most) {
            Ok(Some(side)) => {
                notes.push(format!(
                    "the champion's config gets {} more seed(s) {:?} on arm `{}`, so both sides \
                     have {most}",
                    side.seeds.len(),
                    side.seeds.iter().map(|x| x.0).collect::<Vec<_>>(),
                    side.created.arm
                ));
                batch.sides.push(side);
            }
            Ok(None) => {}
            Err(why) => notes.push(format!(
                "the champion's config cannot be trained again ({why}); its verdicts are about \
                 one checkpoint"
            )),
        }
    }
    for note in &notes {
        eprintln!("{note}");
    }

    let mut report = SubmitReport::new();
    plan_and_append(
        &s,
        batch,
        champion,
        req.reason.as_deref().filter(|_| req.rerun),
        req.no_preflight,
        &mut report,
    )?;
    let (exp, tenant) = (s.exp().to_string(), s.tenant().to_string());
    drop(s);
    if !report.awaiting_approval.is_empty() {
        eprintln!(
            "{} trial(s) wait for `blut exp approve {exp} <trial>|--all`",
            report.awaiting_approval.len()
        );
    }
    start(reg, &exp, Some(&tenant), req.start, None).await?;
    Ok(report)
}

/// Refused before anything is written: a foreground run under a parent
/// lease (a nested launch would run the trial with that node's pools only),
/// and a detached one with no user systemd manager.
fn preflight_start(start: Start) -> Result<()> {
    match start {
        Start::Foreground if crate::broker::nested::parent_lease().is_some() => Err(usage(
            "--foreground under a running node would run the trial with that node's pools \
             only; submit detached",
        )),
        Start::Detached if !unit::user_bus_available() => Err(usage(
            "no user systemd manager answers (`systemctl --user`), so no driver unit can be \
             started; run with --foreground, which drives the trials in this process",
        )),
        _ => Ok(()),
    }
}

/// More than one seed of a program that ignores its seed would be copies.
fn check_seed_use(created: &ArmCreated, n: u32) -> Result<()> {
    let uses_seed = created.resolved.target.as_ref().is_none_or(|t| t.uses_seed);
    if n > 1 && !uses_seed {
        return Err(usage(format!(
            "arm `{}` runs a program that does not use its seed, so {n} seeds would be copies \
             of one run; give it one seed (--seeds 1) or pass --seed to its random generators",
            created.arm
        )));
    }
    Ok(())
}

fn seed_note(
    s: &Session<'_>,
    created: &ArmCreated,
    seeds: &[(u64, u32, TrialPurpose)],
    why: &str,
) -> String {
    let estimate =
        budget::preflight_estimate_ms(s.read(), s.tenant(), s.exp(), &created.config_fingerprint);
    let script = created
        .resolved
        .target
        .as_ref()
        .is_some_and(|t| t.decl.is_some());
    let mut text = format!(
        "arm `{}`: {} seed(s) {:?} ({why})",
        created.arm,
        seeds.len(),
        seeds.iter().map(|x| x.0).collect::<Vec<_>>()
    );
    if let Some(ms) = estimate {
        text.push_str(&format!("; one seed trains in about {}", human_ms(ms)));
    }
    if script {
        let timeout =
            budget::script_timeout_ms(s.ctx.spec.timeout_secs, &s.ctx.spec.budget, estimate);
        text.push_str(&format!("; hard timeout {}", human_ms(timeout)));
    }
    text
}

/// The replicate side that brings the champion's config to `n` seeds, by
/// the rule of `champion replicate`. `None` when it has them already; the
/// error says why it cannot.
fn champion_side(s: &Session<'_>, n: u32) -> std::result::Result<Option<Side>, String> {
    let pins = s.pins().ok_or("there is no champion")?;
    if pins.config_fingerprint.is_empty() {
        return Err("it was set by bare hash and has no known config".to_string());
    }
    let have = counted_seeds(s, &pins.config_fingerprint);
    let missing = n.saturating_sub(u32::try_from(have.len()).unwrap_or(u32::MAX));
    if missing == 0 {
        return Ok(None);
    }
    replicate_side(s, missing).map(Some)
}

/// The replicate arm of the champion's config and `n` new seeds of it.
fn replicate_side(s: &Session<'_>, n: u32) -> std::result::Result<Side, String> {
    let engine = arms::resolve_replicate(s.reg, &s.ctx).map_err(|e| e.to_string())?;
    let (created, register) = engine_arm(s, &engine).map_err(|e| format!("{e:#}"))?;
    check_seed_use(&created, n + 1).map_err(|e| format!("{e:#}"))?;
    let list = &s.ctx.spec.seeds.list;
    let mut used = used_seeds(s.read(), s.tenant(), s.exp(), &created.config_fingerprint);
    if let Some(pins) = s.pins()
        && pins.config_fingerprint == created.config_fingerprint
        && let Some(seed) = pins.seed
    {
        used.insert(seed);
    }
    let seeds = replicate_seeds(list, &used, n)
        .into_iter()
        .map(|seed| (seed, index_of(list, seed), TrialPurpose::Control))
        .collect();
    Ok(Side {
        created,
        register,
        seeds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_follow_the_list_then_count_on() {
        let list = [0, 1, 2, 3, 4];
        let seeds: Vec<u64> = (0..8).map(|i| nth_seed(&list, i)).collect();
        assert_eq!(seeds, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(nth_seed(&[], 2), 2);
        assert_eq!(index_of(&list, 3), 3);
        assert_eq!(index_of(&list, 6), 6);
    }

    #[test]
    fn replicate_seeds_never_repeat_a_used_one() {
        let list = [0, 1, 2, 3, 4];
        let used: BTreeSet<u64> = [0, 1, 2, 3, 4].into_iter().collect();
        assert_eq!(replicate_seeds(&list, &used, 3), vec![5, 6, 7]);
        let used: BTreeSet<u64> = [0, 2, 9].into_iter().collect();
        assert_eq!(replicate_seeds(&list, &used, 4), vec![1, 3, 4, 10]);
        assert_eq!(replicate_seeds(&[], &BTreeSet::new(), 2), vec![0, 1]);
    }

    #[test]
    fn a_foreground_run_under_a_parent_lease_is_refused() {
        let lease = crate::broker::nested::ParentLease::for_test(
            blut_types::sched::LeaseParentRef::new("lease-1", "job-1", 0),
            QueueClass::Batch,
            None,
        );
        let refused =
            crate::broker::nested::with_test_parent(lease, || preflight_start(Start::Foreground));
        let error = refused.unwrap_err();
        assert_eq!(crate::cli::exit_code_of(&error), EXIT_USAGE);
        assert!(error.to_string().contains("submit detached"), "{error}");
    }

    #[test]
    fn short_times_read_well() {
        assert_eq!(human_ms(14_000), "14 s");
        assert_eq!(human_ms(3 * 3_600_000), "3 h");
        assert_eq!(human_ms(600_000), "10 min");
    }
}
