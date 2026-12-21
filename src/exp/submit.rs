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

// ── the arms to queue ───────────────────────────────────────────────

/// One arm to queue, and its seeds.
struct Side {
    /// The revision its trials use.
    created: ArmCreated,
    /// Append `created` first: a first enqueue, or a new revision.
    register: bool,
    /// `(seed, seed index, purpose)`, in order.
    seeds: Vec<(u64, u32, TrialPurpose)>,
}

/// Step 1 and 1b for a person's arm: the revision its trials use, and
/// whether it is a new one.
fn user_arm(s: &Session<'_>, name: &str, notes: &mut Vec<String>) -> Result<(ArmCreated, bool)> {
    if is_reserved_arm_name(name) {
        return Err(usage(format!(
            "arm names starting with `champion` are the engine's; `{name}` cannot be submitted \
             (see `blut exp champion …`)"
        )));
    }
    let state = arms::state_name(&s.ctx, name);
    if !matches!(state, "draft" | "open") {
        return Err(usage(format!(
            "arm `{name}` is {state}; `blut exp arm revive {} {name} --reason WHY` opens it again",
            s.exp()
        )));
    }
    let (live, scored) = arms::trial_status(&s.ctx, name);
    if live || scored {
        let newest = arms::revisions(&s.ctx, name)
            .last()
            .copied()
            .cloned()
            .ok_or_else(|| anyhow!("arm `{name}` has trials and no registration"))?;
        // Its revision is fixed: the file is not read again.
        if let Ok(path) = spec::arm_path(&s.ctx.dir, name)
            && let Ok(bytes) = std::fs::read(&path)
            && arms::sha256_hex(&bytes) != newest.spec_sha256
        {
            notes.push(format!(
                "{} changed since arm `{name}` was submitted; its trials keep the submitted \
                 config. `blut exp arm rebase {} {name}` makes a new arm of the change",
                path.display(),
                s.exp()
            ));
        }
        return Ok((newest, false));
    }
    let (arm, resolved) = arms::resolve_named(s.reg, &s.ctx, name, &ResolveOptions::new())
        .map_err(|e| {
            let mut text = format!("arm `{name}` does not pass its checks: {e}");
            for warning in &e.warnings {
                text.push_str(&format!("\n  warning: {warning}"));
            }
            usage(text)
        })?;
    let path = spec::arm_path(&s.ctx.dir, name)?;
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    match arms::created_record(
        &s.ctx,
        &arm,
        &resolved,
        &arms::sha256_hex(&bytes),
        champion::now_unix(),
    )
    .map_err(usage)?
    {
        Some(created) => Ok((created, true)),
        None => arms::revision(&s.ctx, name, Some(&resolved.fingerprint))
            .cloned()
            .map(|c| (c, false))
            .ok_or_else(|| anyhow!("arm `{name}` has no registration of its config")),
    }
}

/// Register an engine arm (`champion-0`, `champion-r-<fp12>`) as
/// [`user_arm`] does a person's: once per config. A new config is a new
/// revision even while an older one has trials: nobody edits these arms.
fn engine_arm(s: &Session<'_>, engine: &EngineArm) -> Result<(ArmCreated, bool)> {
    let text = arms::arm_text(&engine.spec).map_err(|e| anyhow!("{e}"))?;
    let name = engine.spec.name.as_str();
    if let Some(found) = arms::revisions(&s.ctx, name)
        .into_iter()
        .rev()
        .find(|a| a.config_fingerprint == engine.resolved.fingerprint)
    {
        return Ok((found.clone(), false));
    }
    let revision = arms::revisions(&s.ctx, name)
        .last()
        .map_or(1, |a| a.revision + 1);
    let created = ArmCreated::new(
        s.tenant(),
        champion::now_unix(),
        &engine.spec.hypothesis,
        engine.spec.author.clone(),
        engine.resolved.clone(),
    )
    .with_revision(revision)
    .with_control(engine.spec.control)
    .with_spec_sha256(arms::sha256_hex(text.as_bytes()));
    Ok((created, true))
}

/// The seeds one side of a comparison gets: `--seeds`, else the arm's
/// `[seeds]`, else the experiment's `per_arm`, else every listed seed when
/// the preflight estimate says the side trains within [`QUICK_SIDE_MS`], and
/// one otherwise or without an estimate. The text says why.
fn seed_count(s: &Session<'_>, created: &ArmCreated, asked: Option<u32>) -> (u32, String) {
    if let Some(n) = asked {
        return (n, "--seeds".to_string());
    }
    match &created.seeds {
        Some(SeedSpec::Count(n)) => return (*n, "the arm's [seeds]".to_string()),
        Some(SeedSpec::List(seeds)) => {
            return (
                u32::try_from(seeds.len()).unwrap_or(u32::MAX),
                "the arm's [seeds]".to_string(),
            );
        }
        _ => {}
    }
    if let Some(n) = s.ctx.spec.seeds.per_arm {
        return (n, "[seeds] per_arm".to_string());
    }
    let listed = u32::try_from(s.ctx.spec.seeds.list.len())
        .unwrap_or(u32::MAX)
        .max(1);
    match budget::preflight_estimate_ms(s.read(), s.tenant(), s.exp(), &created.config_fingerprint)
    {
        Some(ms) if ms.saturating_mul(u64::from(listed)) <= QUICK_SIDE_MS => (
            listed,
            format!(
                "every listed seed: one trains in about {} by its preflight",
                human_ms(ms)
            ),
        ),
        Some(ms) => (
            1,
            format!(
                "one seed: one trains in about {} by its preflight, too long for {listed}",
                human_ms(ms)
            ),
        ),
        None => (1, "one seed: there is no preflight estimate".to_string()),
    }
}

/// Seed `i` of a side: the `i`-th listed seed, then on from the largest
/// listed seed + 1.
fn nth_seed(list: &[u64], i: u32) -> u64 {
    let i = i as usize;
    match list.get(i) {
        Some(seed) => *seed,
        None => {
            let next = list.iter().max().map_or(0, |m| m.saturating_add(1));
            next.saturating_add((i - list.len()) as u64)
        }
    }
}

/// The place of `seed` in a side's order: its index in the list, else after
/// the list as [`nth_seed`] counts.
fn index_of(list: &[u64], seed: u64) -> u32 {
    if let Some(i) = list.iter().position(|s| *s == seed) {
        return u32::try_from(i).unwrap_or(u32::MAX);
    }
    let next = list.iter().max().map_or(0, |m| m.saturating_add(1));
    let extra = seed.saturating_sub(next);
    u32::try_from((list.len() as u64).saturating_add(extra)).unwrap_or(u32::MAX)
}

/// `n` seeds no trial of a config used (`used`): unused listed seeds first,
/// then upward from the largest seed used + 1. No `(config, seed)` trains
/// twice, so no retrain poses as an independent replicate.
fn replicate_seeds(list: &[u64], used: &BTreeSet<u64>, n: u32) -> Vec<u64> {
    let mut out: Vec<u64> = list
        .iter()
        .copied()
        .filter(|s| !used.contains(s))
        .take(n as usize)
        .collect();
    let mut next = used
        .iter()
        .chain(list)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    while out.len() < n as usize {
        if !used.contains(&next) && !out.contains(&next) {
            out.push(next);
        }
        next = next.saturating_add(1);
    }
    out
}

/// The seeds trials of config `fingerprint` used, whatever became of them.
fn used_seeds(read: &ExpLedgerRead, tenant: &str, exp: &str, fingerprint: &str) -> BTreeSet<u64> {
    read.records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q)
                if q.tenant == tenant
                    && q.experiment == exp
                    && q.config_fingerprint == fingerprint =>
            {
                Some(q.seed)
            }
            ExpRecord::ScorecardRecorded(c) if c.tenant == tenant && c.experiment == exp => {
                match &c.scorecard.subject {
                    ScoredSubject::Trial {
                        seed,
                        config_fingerprint,
                        ..
                    } if config_fingerprint == fingerprint => Some(*seed),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

/// The seeds of config `fingerprint` that count for a config-level verdict:
/// scored, or on their way (queued or running).
fn counted_seeds(s: &Session<'_>, fingerprint: &str) -> BTreeSet<u64> {
    let mut seeds: BTreeSet<u64> = BTreeSet::new();
    if let Some(f) = s.folded() {
        for card in &f.scorecards {
            if let ScoredSubject::Trial {
                seed,
                config_fingerprint,
                ..
            } = &card.scorecard.subject
                && config_fingerprint == fingerprint
            {
                seeds.insert(*seed);
            }
        }
        for q in f.live_trials() {
            if q.config_fingerprint == fingerprint {
                seeds.insert(q.seed);
            }
        }
    }
    if let Some(pins) = s.pins()
        && pins.config_fingerprint == fingerprint
        && let Some(seed) = pins.seed
    {
        seeds.insert(seed);
    }
    seeds
}

fn human_ms(ms: u64) -> String {
    let secs = ms.div_ceil(1000);
    match secs {
        0..=119 => format!("{secs} s"),
        120..=7199 => format!("{} min", secs.div_ceil(60)),
        _ => format!("{} h", secs.div_ceil(3600)),
    }
}

// ── one batch of trials ─────────────────────────────────────────────

/// A trial to append: queued, and refused at once when `refusal` is set.
struct Planned {
    queued: TrialQueued,
    refusal: Option<TrialRefusal>,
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

/// Steps 4 to 7 for `batch`: the trials of each side, skipped when done or
/// live, their train plans built dry, the preflight gate, the projection,
/// and one locked append of everything, the budget checked under the lock.
/// Returns the ids of the trials queued; `report` gets the rest.
fn plan_and_append(
    s: &Session<'_>,
    batch: Batch,
    champion: (Option<ChampionRef>, String),
    rerun: Option<&str>,
    no_preflight: bool,
    report: &mut SubmitReport,
) -> Result<Vec<String>> {
    let (champion_ref, digest) = champion;
    let live: BTreeSet<String> = s
        .folded()
        .map(|f| {
            f.live_trials()
                .into_iter()
                .map(|q| q.trial_id.clone())
                .collect()
        })
        .unwrap_or_default();
    let now = champion::now_unix();
    let mut planned: Vec<Planned> = Vec::new();
    let mut lines: Vec<ExpRecord> = Vec::new();
    if s.declare {
        lines.push(s.declared.clone().into());
    }
    if s.claim {
        lines.push(ModelClaimed::new(s.tenant(), s.exp(), now, &s.model, &s.actor).into());
    }
    for side in &batch.sides {
        let fp = side.created.config_fingerprint.clone();
        let arm = side.created.arm.clone();
        let mut trials: Vec<(u64, u32, TrialPurpose, Option<String>)> = Vec::new();
        for &(seed, index, purpose) in &side.seeds {
            let id = blut_types::experiment::trial_id(s.exp(), &arm, seed);
            if live.contains(&id) {
                report.skipped_live.push(id);
                continue;
            }
            let done = !batch.no_train && trial_done(s.read(), s.tenant(), s.exp(), &id, &fp);
            let reason = match (done, rerun) {
                (true, None) => {
                    report.skipped_done.push(id);
                    continue;
                }
                (true, Some(reason)) => Some(reason.to_string()),
                (false, _) => None,
            };
            trials.push((seed, index, purpose, reason));
        }
        let Some(&(first_seed, first_index, first_purpose, _)) = trials.first() else {
            continue;
        };
        let script = side
            .created
            .resolved
            .target
            .as_ref()
            .is_some_and(|t| t.decl.is_some());

        // 5a. The newest preflight of this config, suite and host.
        let mut preflight_skipped = None;
        if !batch.no_train && script && s.ctx.spec.preflight.enabled {
            let latest =
                super::preflight::latest(s.read(), s.exp(), &fp, &s.declared.suite_hash, &s.host);
            if let Some(found) = latest.filter(|r| matches!(r.outcome, PreflightOutcome::Failed)) {
                if no_preflight {
                    eprintln!(
                        "warning: arm `{arm}` failed its preflight; it is queued anyway \
                         (--no-preflight, recorded as skipped by {})",
                        s.actor
                    );
                    preflight_skipped = Some(s.actor.clone());
                } else {
                    eprintln!("{}", preflight_findings(&arm, found));
                    let refusal = super::driver::preflight_refusal(found)
                        .unwrap_or(TrialRefusal::Preflight { codes: Vec::new() });
                    for (seed, ..) in &trials {
                        report.refused.push((
                            blut_types::experiment::trial_id(s.exp(), &arm, *seed),
                            refusal.clone(),
                        ));
                    }
                    continue;
                }
            }
        }

        // 5 and 6. The train plan, built dry, and its projection.
        let (projected, refusal) = if batch.no_train {
            (0, None)
        } else {
            project_side(s, side, first_seed, first_index, first_purpose)?
        };
        if side.register {
            lines.push(side.created.clone().into());
        }
        for (seed, index, purpose, reason) in trials {
            let queued = TrialQueued::new(s.tenant(), s.exp(), now, &arm, seed, index, purpose)
                .with_champion(champion_ref.clone())
                .with_pins_digest(digest.clone())
                .with_config_fingerprint(fp.clone())
                .with_projected_gpu_ms(projected)
                .with_approval(s.approval())
                .with_rerun_reason(reason)
                .with_suite_hash(Some(s.declared.suite_hash.clone()))
                .with_preflight_skipped(preflight_skipped.clone());
            planned.push(Planned {
                queued,
                refusal: refusal.clone(),
            });
        }
    }
    if planned.is_empty() {
        // Nothing to queue: nothing is written, not even a declaration.
        return Ok(Vec::new());
    }

    // 2. The model name, then 7. one locked append.
    claim_in_registry(s)?;
    let budget_spec = s.ctx.spec.budget.clone();
    let (tenant, exp) = (s.tenant().to_string(), s.exp().to_string());
    let after = batch.after;
    let (queued, refused) = s.ctx.sources.ledger().update(move |read| {
        let mut state = BudgetState::from_ledger(read, &tenant, &exp);
        let mut out = lines;
        let mut queued = Vec::new();
        let mut refused = Vec::new();
        for p in planned {
            let id = p.queued.trial_id.clone();
            state.queued.remove(&id);
            let projected = p.queued.projected_gpu_ms;
            let projection = Projection::new(projected, 0, budget::ProjectionSource::Unknown);
            let refusal = p
                .refusal
                .or_else(|| budget::check(&budget_spec, &state, &projection).err());
            out.push(p.queued.into());
            match refusal {
                Some(reason) => {
                    out.push(TrialRefused::new(&tenant, &exp, now, &id, reason.clone()).into());
                    refused.push((id, reason));
                }
                None => {
                    state.queued.insert(id.clone(), projected);
                    queued.push(id);
                }
            }
        }
        out.extend(after);
        Ok((out, (queued, refused)))
    })?;
    for (id, reason) in &refused {
        eprintln!("trial {id} refused: {}", refusal_text(reason));
    }
    report.refused.extend(refused);
    if s.approval() == ApprovalState::Pending {
        report.awaiting_approval.extend(queued.iter().cloned());
    }
    report.queued.extend(queued.iter().cloned());
    Ok(queued)
}

/// Claim the experiment's model name in the registry on first use (D3);
/// its `model_claimed` line goes with the batch.
fn claim_in_registry(s: &Session<'_>) -> Result<()> {
    if !s.claim {
        return Ok(());
    }
    let conn = mr::open_at(&s.ctx.sources.registry_db).map_err(|e| anyhow!("{e}"))?;
    match mr::name_owner(&conn, s.tenant(), &s.model).map_err(|e| anyhow!("{e}"))? {
        Some(owner) if owner == s.exp() => Ok(()),
        Some(owner) => Err(usage(format!(
            "model name `{}` belongs to experiment `{owner}`",
            s.model
        ))),
        None => mr::claim_name(&conn, s.tenant(), &s.model, s.exp(), champion::now_unix())
            .map(|_| ())
            .map_err(|e| anyhow!("{e}")),
    }
}

/// Whether trial `id` of config `fingerprint` is done: its newest queue line
/// has that config and an eval job of it scored its own checkpoint.
fn trial_done(read: &ExpLedgerRead, tenant: &str, exp: &str, id: &str, fingerprint: &str) -> bool {
    let newest = read.records.iter().rev().find_map(|r| match r {
        ExpRecord::TrialQueued(q)
            if q.tenant == tenant && q.experiment == exp && q.trial_id == id =>
        {
            Some(q)
        }
        _ => None,
    });
    if newest.is_none_or(|q| q.config_fingerprint != fingerprint) {
        return false;
    }
    read.records.iter().any(|r| match r {
        ExpRecord::ScorecardRecorded(c) if c.tenant == tenant && c.experiment == exp => {
            matches!(&c.scorecard.subject, ScoredSubject::Trial { trial_id, config_fingerprint, .. }
                if trial_id == id && config_fingerprint == fingerprint)
        }
        _ => false,
    })
}

/// Steps 5 and 6 for one side: build its train plan dry with the first seed
/// (the plans of its seeds differ in the seed only) and project one train
/// job. A plan that does not build refuses the submit; a projection the
/// budget refuses is the refusal every trial of the side gets.
fn project_side(
    s: &Session<'_>,
    side: &Side,
    seed: u64,
    index: u32,
    purpose: TrialPurpose,
) -> Result<(u64, Option<TrialRefusal>)> {
    let created = &side.created;
    let marker = TrialMarker::new(
        s.exp(),
        s.tenant(),
        &created.arm,
        seed,
        index,
        TrialRole::Train,
        purpose,
    )
    .with_config_fingerprint(created.config_fingerprint.clone());
    let tspec = super::trial::trial_spec(
        &s.ctx.spec,
        &created.resolved,
        &marker,
        s.declared.suite_pins.clone(),
    );
    let mut inputs = super::trial::TrainInputs::from_host(&tspec)?;
    let script = created
        .resolved
        .target
        .as_ref()
        .is_some_and(|t| t.decl.is_some());
    let estimate =
        budget::preflight_estimate_ms(s.read(), s.tenant(), s.exp(), &created.config_fingerprint);
    if script && tspec.timeout_secs.is_none() {
        let ms = budget::script_timeout_ms(None, &s.ctx.spec.budget, estimate);
        inputs = inputs.with_default_timeout_secs(Some(ms.div_ceil(1000)));
    }
    let built = super::trial::build_train_plan_with(s.reg, &tspec, &inputs).map_err(|e| {
        usage(format!(
            "the train plan of arm `{}` does not build: {e:#}",
            created.arm
        ))
    })?;
    let workloads: Vec<NodeEstimateInput> = built
        .workloads
        .iter()
        .map(|w| {
            NodeEstimateInput::new(w.workload.clone(), w.gpu_count).with_timeout_ms(
                w.timeout
                    .map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX)),
            )
        })
        .collect();
    let state = BudgetState::from_ledger(s.read(), s.tenant(), s.exp());
    let champion_arm = s.pins().and_then(|p| p.arm.clone());
    let request = ProjectionRequest::new(s.tenant(), s.exp(), &created.arm, TrialRole::Train)
        .with_fingerprint(Some(&created.config_fingerprint))
        .with_champion_arm(champion_arm.as_deref())
        .with_remaining_gpu_ms(state.remaining_gpu_ms(&s.ctx.spec.budget));
    let history = budget::host_history(history_repo(s));
    match budget::project(&workloads, s.read(), &request, &history) {
        Ok(projection) => Ok((projection.gpu_ms, None)),
        Err(refusal) => {
            if let Some(hint) = &refusal.hint {
                eprintln!("{hint}");
            }
            Ok((0, Some(refusal.reason)))
        }
    }
}

/// The repository duration estimates are keyed on: that of the
/// experiment's newest job on record.
fn history_repo(s: &Session<'_>) -> Option<String> {
    s.read()
        .records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::TrialStarted(t) if t.tenant == s.tenant() && t.experiment == s.exp() => {
                let dir = crate::paths::job_dir(&t.job_id).ok()?;
                crate::jobs::read_provenance_at(&dir).ok().flatten()?.repo
            }
            _ => None,
        })
}

fn preflight_findings(arm: &str, record: &PreflightRecord) -> String {
    let mut text = format!(
        "arm `{arm}` failed its preflight on {}; nothing of it is queued:",
        record.host
    );
    for f in &record.findings {
        if f.level == FindingLevel::Error {
            text.push_str(&format!("\n  {}: {}", f.code, f.title));
        }
    }
    text.push_str("\nfix it and submit again, or pass --no-preflight");
    text
}

/// A refusal in words.
pub(crate) fn refusal_text(reason: &TrialRefusal) -> String {
    match reason {
        TrialRefusal::Budget { .. } => budget::BudgetRefusal::new(reason.clone()).to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| format!("{other:?}")),
    }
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

// ── starting drivers ────────────────────────────────────────────────

/// Start the trials of `exp` that may start: detached, up to
/// `max_parallel` drivers round-robin; in the foreground, one at a time
/// until none is left. `only` limits it to those trial ids.
async fn start(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    how: Start,
    only: Option<&BTreeSet<String>>,
) -> Result<Vec<String>> {
    match how {
        Start::Queued => Ok(Vec::new()),
        Start::Detached => spawn_ready(exp, tenant, only, false),
        Start::Foreground => run_foreground(reg, exp, tenant, only, false).await,
    }
}

/// The trials that may start now, round-robin across arms (each arm's
/// lowest seed index first, arms in the order they were first queued), and
/// how many have a job running. `include_started` adds live trials with a
/// job on record whose driver may be gone (`exp resume`), first.
fn ready_trials<'a>(
    read: &'a ExpLedgerRead,
    folded: &Folded<'a>,
    include_started: bool,
) -> (usize, Vec<&'a TrialQueued>) {
    let queued_at = |trial: &str| {
        folded
            .queued
            .iter()
            .rev()
            .find(|(_, q)| q.trial_id == trial)
            .map_or(0, |(pos, _)| *pos)
    };
    let live_trials = folded.live_trials();
    let ended: BTreeSet<&str> = folded.ends.iter().map(|e| e.job_id.as_str()).collect();
    // A trial with a job that started after its queue line and has not
    // ended: its driver is at work (an adopted job has ended).
    let running: BTreeSet<&str> = live_trials
        .iter()
        .filter(|q| {
            let at = queued_at(&q.trial_id);
            folded.starts.iter().any(|(pos, s)| {
                *pos > at && s.trial_id == q.trial_id && !ended.contains(s.job_id.as_str())
            })
        })
        .map(|q| q.trial_id.as_str())
        .collect();
    let each_launch = folded.declared.approval == ApprovalRule::EachLaunch;
    let approved = |q: &TrialQueued| {
        let pending = each_launch || q.approval == ApprovalState::Pending;
        let at = queued_at(&q.trial_id);
        !pending
            || read.records.iter().skip(at + 1).any(|r| {
                matches!(r, ExpRecord::TrialApproved(a)
                    if a.trial_id == q.trial_id && a.experiment == q.experiment)
            })
    };
    let bootstrap_live = live_trials
        .iter()
        .any(|q| q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::ChampionBootstrap);
    let mut first_seen: BTreeMap<&str, usize> = BTreeMap::new();
    for (pos, q) in &folded.queued {
        first_seen.entry(q.arm.as_str()).or_insert(*pos);
    }
    let mut ready: Vec<&TrialQueued> = live_trials
        .into_iter()
        .filter(|q| include_started || !running.contains(q.trial_id.as_str()))
        .filter(|q| approved(q))
        .filter(|q| is_reserved_arm_name(&q.arm) || folded.is_open(&q.arm))
        .filter(|q| {
            !(bootstrap_live && q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::Control)
        })
        .collect();
    ready.sort_by_key(|q| {
        (
            // A trial with a job on record first: it holds its place.
            !running.contains(q.trial_id.as_str()),
            q.seed_index,
            first_seen
                .get(q.arm.as_str())
                .copied()
                .unwrap_or(usize::MAX),
        )
    });
    let running = if include_started { 0 } else { running.len() };
    (running, ready)
}

/// The spec's `max_parallel`, else [`DEFAULT_MAX_PARALLEL`].
fn max_parallel(spec: &ExperimentSpec) -> usize {
    spec.max_parallel.unwrap_or(DEFAULT_MAX_PARALLEL).max(1) as usize
}

/// Step 9: spawn drivers of the ready trials while fewer than
/// `max_parallel` run. The trial ids whose driver was started.
fn spawn_ready(
    exp: &str,
    tenant: Option<&str>,
    only: Option<&BTreeSet<String>>,
    include_started: bool,
) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, tenant, exp)?;
    let search = SpecSearch::from_env(None)?;
    let found = spec::find_spec_dir(exp, &declared.tenant, &search)?;
    let spec = spec::load_experiment(&found.dir).map_err(|e| anyhow!("{e}"))?;
    let folded = Folded::of(&read, declared);
    let (mut live, ready) = ready_trials(&read, &folded, include_started);
    let max = max_parallel(&spec);
    let class = spec.class.unwrap_or(QueueClass::Batch);
    let attempts = spec.retry.attempts.max(1);
    let mut started = Vec::new();
    for q in ready {
        if live >= max {
            break;
        }
        if only.is_some_and(|only| !only.contains(&q.trial_id)) {
            continue;
        }
        match unit::spawn_driver(&q.experiment, &q.trial_id, attempts, class) {
            Ok(SpawnResult::Spawned { unit }) => {
                eprintln!("trial {}: driver {unit}", q.trial_id);
                started.push(q.trial_id.clone());
                live += 1;
            }
            Ok(SpawnResult::AlreadyLive { unit }) => {
                eprintln!("trial {}: its driver {unit} runs already", q.trial_id);
                live += 1;
            }
            Err(error) => eprintln!("trial {}: start its driver: {error:#}", q.trial_id),
        }
    }
    // Step 10.
    if !started.is_empty() && !unit::linger_enabled() {
        eprintln!(
            "warning: lingering is off for this user, so the trials stop when your last \
             session ends; `loginctl enable-linger` keeps them running (blut never turns it on)"
        );
    }
    Ok(started)
}

/// `--foreground`: drive the ready trials in this process, one at a time,
/// until none is left; each trial is driven once per call. The trial ids
/// driven.
async fn run_foreground(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    only: Option<&BTreeSet<String>>,
    include_started: bool,
) -> Result<Vec<String>> {
    preflight_start(Start::Foreground)?;
    let mut tried: BTreeSet<String> = BTreeSet::new();
    let mut driven = Vec::new();
    loop {
        let next = {
            let read = Sources::from_env()?.ledger().read()?;
            let declared = champion::find(&read, tenant, exp)?;
            let folded = Folded::of(&read, declared);
            let (_, ready) = ready_trials(&read, &folded, include_started);
            ready
                .into_iter()
                .find(|q| {
                    !tried.contains(&q.trial_id)
                        && only.is_none_or(|only| only.contains(&q.trial_id))
                })
                .map(|q| q.trial_id.clone())
        };
        let Some(trial) = next else {
            break;
        };
        tried.insert(trial.clone());
        eprintln!("trial {trial}: driving it in this process");
        let outcome = Box::pin(drive_watching_holds(reg, exp, &trial)).await?;
        eprintln!("trial {trial}: {outcome:?}");
        driven.push(trial);
    }
    Ok(driven)
}

/// `driver::run_trial`, printing the hold reasons of the trial's
/// running job from the host queue while it waits.
async fn drive_watching_holds(reg: &Catalog, exp: &str, trial: &str) -> Result<TrialOutcome> {
    let run = super::driver::run_trial(reg, exp, trial);
    tokio::pin!(run);
    let mut shown = String::new();
    loop {
        tokio::select! {
            outcome = &mut run => return outcome,
            () = tokio::time::sleep(HOLD_POLL) => {
                let (e, t) = (exp.to_string(), trial.to_string());
                let holds = tokio::task::spawn_blocking(move || holds_of(&e, &t))
                    .await
                    .unwrap_or_default();
                if !holds.is_empty() && holds != shown {
                    eprintln!("trial {trial}: held ({holds})");
                    shown = holds;
                }
            }
        }
    }
}

/// The hold reasons of the open job of trial `trial` in the host queue,
/// joined; empty when it holds nothing or cannot be read.
fn holds_of(exp: &str, trial: &str) -> String {
    let Ok(read) = Sources::from_env().and_then(|s| Ok(s.ledger().read()?)) else {
        return String::new();
    };
    let ended: BTreeSet<&str> = read
        .records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialEnded(e) if e.trial_id == trial => Some(e.job_id.as_str()),
            _ => None,
        })
        .collect();
    let Some(job) = read.records.iter().rev().find_map(|r| match r {
        ExpRecord::TrialStarted(s)
            if s.experiment == exp && s.trial_id == trial && !ended.contains(s.job_id.as_str()) =>
        {
            Some(s.job_id.clone())
        }
        _ => None,
    }) else {
        return String::new();
    };
    let Ok(snap) =
        crate::queue::snapshot_with(crate::queue::SnapshotOptions::new().without_history_ingest())
    else {
        return String::new();
    };
    let names: BTreeSet<String> = snap
        .jobs
        .iter()
        .filter(|j| j.job_id == job)
        .flat_map(|j| j.nodes.iter())
        .flat_map(|n| n.held_by.iter())
        .map(super::view::hold_name)
        .collect();
    names.into_iter().collect::<Vec<_>>().join(", ")
}

// ── approve, cancel, pause, unpause, resume ─────────────────────────

/// The live trials of `exp` that wait for an approval.
fn pending_approval<'a>(read: &'a ExpLedgerRead, folded: &Folded<'a>) -> Vec<&'a TrialQueued> {
    let each_launch = folded.declared.approval == ApprovalRule::EachLaunch;
    folded
        .live_trials()
        .into_iter()
        .filter(|q| {
            let pending = each_launch || q.approval == ApprovalState::Pending;
            let at = folded
                .queued
                .iter()
                .rev()
                .find(|(_, x)| x.trial_id == q.trial_id)
                .map_or(0, |(pos, _)| *pos);
            let approved = read.records.iter().skip(at + 1).any(|r| {
                matches!(r, ExpRecord::TrialApproved(a)
                    if a.trial_id == q.trial_id && a.experiment == q.experiment)
            });
            let started = folded
                .starts
                .iter()
                .any(|(pos, s)| *pos > at && s.trial_id == q.trial_id);
            pending && !approved && !started
        })
        .collect()
}

/// `blut exp approve`: record `trials` (or every waiting one) approved, then
/// start them. The trial ids approved.
pub async fn approve(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    trials: &[String],
    all: bool,
    how: Start,
) -> Result<Vec<String>> {
    if trials.is_empty() && !all {
        return Err(usage("name the trials to approve, or pass --all"));
    }
    preflight_start(how)?;
    let sources = Sources::from_env()?;
    let actor = super::actor::acting_user();
    let (tenant_key, ids) = {
        let read = sources.ledger().read()?;
        let declared =
            champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
        let folded = Folded::of(&read, declared);
        let waiting: Vec<String> = pending_approval(&read, &folded)
            .into_iter()
            .map(|q| q.trial_id.clone())
            .collect();
        let ids: Vec<String> = if all {
            waiting
        } else {
            if let Some(t) = trials.iter().find(|t| !waiting.contains(t)) {
                return Err(usage(format!(
                    "trial `{t}` of `{exp}` does not wait for an approval"
                )));
            }
            trials.to_vec()
        };
        (declared.tenant.clone(), ids)
    };
    if ids.is_empty() {
        eprintln!("no trial of {exp} waits for an approval");
        return Ok(ids);
    }
    let now = champion::now_unix();
    let lines: Vec<ExpRecord> = ids
        .iter()
        .map(|id| TrialApproved::new(&tenant_key, exp, now, id, &actor).into())
        .collect();
    sources.ledger().update(|_| Ok((lines, ())))?;
    let only: BTreeSet<String> = ids.iter().cloned().collect();
    start(reg, exp, Some(&tenant_key), how, Some(&only)).await?;
    Ok(ids)
}

/// The open jobs (started, not ended) of `exp`'s trials, of `arm` when
/// given: `(trial, job, unit)`.
fn open_jobs(folded: &Folded<'_>, arm: Option<&str>) -> Vec<(String, String, String)> {
    let ended: BTreeSet<&str> = folded.ends.iter().map(|e| e.job_id.as_str()).collect();
    folded
        .starts
        .iter()
        .filter(|(_, s)| !ended.contains(s.job_id.as_str()))
        .filter(|(_, s)| {
            arm.is_none_or(|arm| {
                blut_types::experiment::parse_trial_id(&s.trial_id)
                    .is_some_and(|(_, a, _)| a == arm)
            })
        })
        .map(|(_, s)| (s.trial_id.clone(), s.job_id.clone(), s.unit.clone()))
        .collect()
}

/// Append an `experiment_state` line for `exp` (or its `arm`); the
/// experiment's tenant.
fn record_state(
    sources: &Sources,
    exp: &str,
    tenant: Option<&str>,
    arm: Option<&str>,
    state: StateChange,
) -> Result<String> {
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    if let Some(arm) = arm
        && Folded::of(&read, declared).arm(arm).is_none()
    {
        return Err(usage(format!(
            "experiment `{exp}` has no registered arm `{arm}`"
        )));
    }
    let line = ExperimentState::new(
        &declared.tenant,
        exp,
        champion::now_unix(),
        state,
        super::actor::acting_user(),
    )
    .with_arm(arm.map(str::to_string));
    let tenant = declared.tenant.clone();
    sources.ledger().append(&line.into())?;
    Ok(tenant)
}

/// `blut exp cancel`: record the cancel, stop the driver units of the live
/// trials (`systemctl --user stop`, `$BLUT_SYSTEMCTL` when set), and cancel
/// the jobs of drivers that run in a terminal. The trials stopped.
pub async fn cancel(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Cancelled)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut stopped = Vec::new();
    for q in folded.live_trials() {
        if arm.is_some_and(|a| a != q.arm) {
            continue;
        }
        let unit = unit::driver_unit_name(exp, &q.trial_id);
        let status = crate::jobs::systemctl_command()
            .args(["--user", "stop", &format!("{unit}.service")])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if status.is_ok_and(|s| s.success()) {
            stopped.push(q.trial_id.clone());
        }
    }
    for (trial, job, unit) in open_jobs(&folded, arm) {
        if !unit.is_empty() {
            continue;
        }
        match crate::jobs::cancel_job(&job, CANCEL_GRACE).await {
            Ok(()) if !stopped.contains(&trial) => stopped.push(trial),
            Ok(()) => {}
            Err(error) => eprintln!("cancel job {job} of trial {trial}: {error}"),
        }
    }
    Ok(stopped)
}

/// `blut exp pause`: no trial or job starts, and the running jobs of the
/// trials are paused (`pause::pause_job`). The jobs paused.
pub fn pause(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Paused)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut paused = Vec::new();
    for (trial, job, _) in open_jobs(&folded, arm) {
        let reason = Some(format!("blut exp pause {exp}"));
        match crate::pause::pause_job(&job, None, reason) {
            Ok(()) => paused.push(job),
            Err(error) => eprintln!("pause job {job} of trial {trial}: {error:#}"),
        }
    }
    Ok(paused)
}

/// `blut exp unpause`: trials may start again, and paused jobs go on. The
/// jobs unpaused. Drivers that exited while paused start with `exp resume`.
pub fn unpause(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Resumed)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut unpaused = Vec::new();
    for (_, job, _) in open_jobs(&folded, arm) {
        if crate::pause::unpause_job(&job, None).is_ok() {
            unpaused.push(job);
        }
    }
    Ok(unpaused)
}

/// `blut exp resume`: start drivers again for the live trials of `exp` (or
/// of every experiment) that have none. A trial whose driver was lost goes
/// on where its records end. The trial ids started.
pub async fn resume(
    reg: &Catalog,
    exp: Option<&str>,
    tenant: Option<&str>,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let read = Sources::from_env()?.ledger().read()?;
    let exps: Vec<(String, String)> = match exp {
        Some(exp) => {
            let d = champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
            vec![(d.experiment.clone(), d.tenant.clone())]
        }
        None => champion::declarations(&read)
            .into_iter()
            .map(|d| (d.experiment.clone(), d.tenant.clone()))
            .collect(),
    };
    drop(read);
    let mut started = Vec::new();
    for (exp, tenant) in exps {
        let got = match how {
            Start::Queued => Vec::new(),
            Start::Detached => spawn_ready(&exp, Some(&tenant), None, true)?,
            Start::Foreground => run_foreground(reg, &exp, Some(&tenant), None, true).await?,
        };
        started.extend(got);
    }
    Ok(started)
}

// ── the champion ────────────────────────────────────────────────────

/// `blut exp champion set <exp> <ref>`: the first champion, from a
/// checkpoint that exists. With a scorecard of it on the current suite it is
/// set at once. Else, for `job:<id>` (or a `model://` with an origin job), a
/// bootstrap trial of `champion-0` adopts that job as its train job, scores
/// the checkpoint, and its driver sets the champion. A bare hash without a
/// scorecard is refused: nothing says where it is. The trial ids queued.
pub async fn champion_set(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    reference: &str,
    reason: &str,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    refuse_second_champion(&s)?;
    let model = champion::resolve_model_ref(&s.ctx.sources, Some(s.tenant()), exp, reference)
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;

    // A scorecard of it on this suite: set it now.
    let card = s.folded().and_then(|f| {
        f.scorecards
            .iter()
            .rev()
            .find(|c| {
                c.scorecard.subject.model_id() == model.hash
                    && c.scorecard.suite_hash == s.declared.suite_hash
            })
            .map(|c| c.scorecard_id.clone())
    });
    if let Some(card) = card {
        if s.declare {
            s.ctx.sources.ledger().append(&s.declared.clone().into())?;
        }
        let moved = champion::bootstrap(
            &s.ctx.sources,
            Some(s.tenant()),
            exp,
            reference,
            &card,
            &s.actor,
            reason,
        )
        .await?;
        eprintln!("the champion of {exp} is now {}", moved.to);
        if model.job.is_none() {
            eprintln!(
                "note: {} was set by bare hash: it has no origin, so it can be compared against \
                 but never replicated",
                model.hash
            );
        }
        return Ok(Vec::new());
    }
    let Some(job) = model.job.clone() else {
        return Err(usage(format!(
            "{} has no scorecard on the current suite and no job says where it is, so it cannot \
             be scored; set the champion by job:<id>",
            model.hash
        )));
    };

    // The bootstrap trial: champion-0 with the job's config, the job as its
    // train job.
    let (live, scored) = arms::trial_status(&s.ctx, BOOTSTRAP_ARM);
    if live || scored {
        return Err(usage(format!(
            "a first champion of `{exp}` is on its way already (arm {BOOTSTRAP_ARM}); `blut exp \
             board {exp}` shows it"
        )));
    }
    let engine = adopted_arm(&s, &job)?;
    let (created, register) = engine_arm(&s, &engine)?;
    let seed = nth_seed(&s.ctx.spec.seeds.list, 0);
    let trial = blut_types::experiment::trial_id(exp, BOOTSTRAP_ARM, seed);
    let (node, location) = model_location(&s, &job, &model.hash)?;
    let now = champion::now_unix();
    claim_in_registry(&s)?;
    {
        let mut conn = mr::open_at(&s.ctx.sources.registry_db).map_err(|e| anyhow!("{e}"))?;
        let origin = ModelOrigin::new(&model.hash, s.tenant(), &s.model, &job)
            .with_trial(exp, BOOTSTRAP_ARM, seed, 0)
            .with_node_idx(Some(node))
            .with_location(Some(location))
            .with_host(Some(s.host.clone()))
            .with_config_fingerprint(Some(created.config_fingerprint.clone()));
        mr::register_arm_model(&mut conn, &origin, now).map_err(usage)?;
    }
    let started = TrialStarted::new(s.tenant(), exp, now, &trial, TrialRole::Train, 1, &job)
        .with_host(s.host.clone());
    let ended = TrialEnded::new(&started, now, TrialOutcome::Completed);
    let batch = Batch {
        sides: vec![Side {
            created,
            register,
            seeds: vec![(seed, 0, TrialPurpose::ChampionBootstrap)],
        }],
        after: vec![started.into(), ended.into()],
        no_train: true,
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(&s, batch, (None, String::new()), None, false, &mut report)?;
    if queued.is_empty() {
        return Err(anyhow!(
            "the bootstrap trial was not queued: {:?}",
            report.refused
        ));
    }
    eprintln!(
        "trial {trial} scores checkpoint {} of job {job}; its driver sets the champion ({reason})",
        model.hash
    );
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
}

fn refuse_second_champion(s: &Session<'_>) -> Result<()> {
    match &s.champion {
        Some(state) => Err(usage(format!(
            "experiment `{}` has a champion already ({}); `blut exp promote` and `blut exp \
             rollback` move it",
            s.exp(),
            state.model_hash
        ))),
        None => Ok(()),
    }
}

/// `champion-0` with the config of job `job`: parent `job:<id>`, no changes.
/// The target's defaults when the job's config cannot be read.
fn adopted_arm(s: &Session<'_>, job: &str) -> Result<EngineArm> {
    let author =
        blut_types::experiment::Author::new(blut_types::experiment::AuthorKind::Agent, "blut")
            .with_on_behalf_of(Some(s.actor.clone()));
    let spec = ArmSpec::new(
        BOOTSTRAP_ARM,
        format!("the first champion, the checkpoint of job {job}"),
        author,
        ParentRef::new(format!("job:{job}")),
    )
    .with_control(true);
    let opts = ResolveOptions::new().with_control(true);
    match arms::resolve_inner(
        s.reg,
        &s.ctx,
        &spec,
        &opts,
        &mut Vec::new(),
        Identity::Bootstrap,
    ) {
        Ok(resolved) => {
            let mut spec = spec;
            spec.parent = resolved.parent.clone();
            Ok(EngineArm { spec, resolved })
        }
        Err(e) => {
            eprintln!(
                "warning: the config of job {job} could not be read ({e}); {BOOTSTRAP_ARM} \
                 records the target's defaults"
            );
            arms::resolve_bootstrap(s.reg, &s.ctx).map_err(|e| usage(e.to_string()))
        }
    }
}

/// Where job `job` keeps checkpoint `hash`: its node, and the folder an eval
/// job reads (the stage directory, the folder a cache hit restored it to, or
/// a script node's `out/`).
fn model_location(s: &Session<'_>, job: &str, hash: &str) -> Result<(u32, String)> {
    let db = crate::lineage_db::LineageDb::open_read_only_at(&s.ctx.sources.lineage_db)?
        .ok_or_else(|| usage("there is no lineage index, so the job's checkpoint is unknown"))?;
    let rows = db.find_artifacts("")?;
    let row = rows
        .iter()
        .find(|a| a.job_id == job && a.content_hash == hash)
        .ok_or_else(|| {
            usage(format!(
                "job {job} has no output {hash} in the lineage index"
            ))
        })?;
    let node = u32::try_from(row.stage_idx).map_err(|_| anyhow!("bad stage index"))?;
    let stage_dir = s
        .ctx
        .sources
        .jobs_dir
        .join(job)
        .join("stages")
        .join(format!("{}-{}", row.stage_idx, row.stage_name));
    let restored = stage_dir.join(".artifact-import").join(hash);
    let base = if restored.is_dir() {
        restored
    } else {
        stage_dir
    };
    let node_file = blut_types::cookbook::NODE_OUTPUT_FILE;
    let out = base.join("out");
    let location = if !base.join(node_file).is_file() && out.join(node_file).is_file() {
        out
    } else {
        base
    };
    if !location.is_dir() {
        return Err(usage(format!(
            "the checkpoint of job {job} is not at {} any more",
            location.display()
        )));
    }
    Ok((node, location.display().to_string()))
}

/// `blut exp champion set <exp> --train`: train the first champion from the
/// target's defaults (`champion-0`), resolved from the files as they are
/// now. Its first seed is the bootstrap trial, the others control seeds that
/// wait for it. The trial ids queued.
pub async fn champion_train(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    seeds: Option<u32>,
    no_preflight: bool,
    how: Start,
) -> Result<Vec<String>> {
    if seeds == Some(0) {
        return Err(usage("--seeds must be at least 1"));
    }
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    refuse_second_champion(&s)?;
    let (live, scored) = arms::trial_status(&s.ctx, BOOTSTRAP_ARM);
    if live || scored {
        return Err(usage(format!(
            "arm {BOOTSTRAP_ARM} of `{exp}` has a trial queued, running or scored already; \
             `blut exp board {exp}` shows it"
        )));
    }
    let engine = arms::resolve_bootstrap(reg, &s.ctx).map_err(|e| usage(e.to_string()))?;
    let script = engine
        .resolved
        .target
        .as_ref()
        .is_some_and(|t| t.decl.is_some());
    if script && s.ctx.spec.preflight.enabled && !no_preflight {
        let req = super::preflight::PreflightRequest {
            wait: super::preflight::GpuWait::Secs(60),
            force: false,
            run_secs: None,
            frozen: Some(super::preflight::FrozenArm {
                resolved: engine.resolved.clone(),
                suite_pins: s.declared.suite_pins.clone(),
            }),
        };
        let record = super::preflight::run(reg, exp, BOOTSTRAP_ARM, req).await?;
        if matches!(record.outcome, PreflightOutcome::Failed) {
            return Err(CliExit::new(
                crate::cli::exit::EXIT_FAILED,
                preflight_findings(BOOTSTRAP_ARM, &record),
            ));
        }
    }
    // Read again: the preflight's estimate decides the seeds.
    drop(s);
    let s = Session::open(reg, exp, tenant)?;
    let (created, register) = engine_arm(&s, &engine)?;
    let (n, why) = seed_count(&s, &created, seeds);
    check_seed_use(&created, n)?;
    let seeds: Vec<(u64, u32, TrialPurpose)> = (0..n)
        .map(|i| {
            let purpose = if i == 0 {
                TrialPurpose::ChampionBootstrap
            } else {
                TrialPurpose::Control
            };
            (nth_seed(&s.ctx.spec.seeds.list, i), i, purpose)
        })
        .collect();
    eprintln!("{}", seed_note(&s, &created, &seeds, &why));
    let first = blut_types::experiment::trial_id(exp, BOOTSTRAP_ARM, seeds[0].0);
    let batch = Batch {
        sides: vec![Side {
            created,
            register,
            seeds,
        }],
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(
        &s,
        batch,
        (None, String::new()),
        None,
        no_preflight,
        &mut report,
    )?;
    let tenant = s.tenant().to_string();
    drop(s);
    if !report.refused.is_empty() {
        return Err(CliExit::new(
            1,
            format!("{BOOTSTRAP_ARM} was refused: {:?}", report.refused),
        ));
    }
    // Detached, only the bootstrap trial starts; its driver starts the rest.
    let only: BTreeSet<String> = std::iter::once(first).collect();
    let only = (how == Start::Detached).then_some(&only);
    start(reg, exp, Some(&tenant), how, only).await?;
    Ok(queued)
}

/// `blut exp champion rescore`: declare the experiment as its files are now
/// (the new suite pins), then score the champion on that suite (purpose
/// `champion_rescore`); its driver repins the champion. The trial ids
/// queued.
pub async fn champion_rescore(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    let state = s.champion.as_ref().ok_or_else(|| {
        usage(format!(
            "experiment `{exp}` has no champion to rescore; `blut exp champion set` sets one"
        ))
    })?;
    let pins = state.pins.as_ref().ok_or_else(|| {
        usage(format!(
            "the champion of `{exp}` was moved outside `blut exp` and has no pins; `blut exp \
             rollback {exp}` goes back to the last one `blut exp` set"
        ))
    })?;
    let arm = pins.arm.clone().ok_or_else(|| {
        usage(format!(
            "the champion of `{exp}` has no arm record (set by bare hash), so it cannot be \
             scored again; set the champion by job:<id>"
        ))
    })?;
    let created = s
        .folded()
        .and_then(|f| {
            f.revision(&arm, Some(&pins.config_fingerprint))
                .filter(|a| a.config_fingerprint == pins.config_fingerprint)
                .cloned()
        })
        .ok_or_else(|| usage(format!("arm `{arm}` of the champion is not registered")))?;
    let seed = pins.seed.unwrap_or(0);
    let index = index_of(&s.ctx.spec.seeds.list, seed);
    let reference = ChampionRef::new(&state.model_hash)
        .with_arm(Some(arm.clone()))
        .with_seed(pins.seed);
    let digest = super::ids::pins_digest(pins);
    let batch = Batch {
        sides: vec![Side {
            created,
            register: false,
            seeds: vec![(seed, index, TrialPurpose::ChampionRescore)],
        }],
        no_train: true,
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(
        &s,
        batch,
        (Some(reference), digest),
        None,
        false,
        &mut report,
    )?;
    if queued.is_empty() {
        return Err(CliExit::new(
            1,
            format!(
                "the rescore was not queued: live {:?}, refused {:?}",
                report.skipped_live, report.refused
            ),
        ));
    }
    eprintln!(
        "the champion of {exp} is scored on suite {}; its driver repins it",
        s.declared.suite_hash
    );
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
}

/// `blut exp champion replicate <exp> --seeds N`: train `n` more seeds of
/// the champion's config on its control arm `champion-r-<fp12>`, with seeds
/// no trial of that config used. The trial ids queued.
pub async fn champion_replicate(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    n: u32,
    how: Start,
) -> Result<Vec<String>> {
    if n == 0 {
        return Err(usage("--seeds must be at least 1"));
    }
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    s.check_suite()?;
    let champion = s.champion_ref(false)?;
    let side = replicate_side(&s, n).map_err(|why| {
        usage(format!(
            "the champion of `{exp}` cannot be replicated: {why}"
        ))
    })?;
    eprintln!(
        "arm `{}`: {} seed(s) {:?} of the champion's config",
        side.created.arm,
        side.seeds.len(),
        side.seeds.iter().map(|x| x.0).collect::<Vec<_>>()
    );
    let batch = Batch {
        sides: vec![side],
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(&s, batch, champion, None, false, &mut report)?;
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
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
