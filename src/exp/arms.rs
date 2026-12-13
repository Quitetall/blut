// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resolves an arm: its parent, its arguments and its fingerprint.
//! Written by package EX-arms.
//!
//! [`resolve`] is the one check that `exp arm new`, `exp arm check` and
//! `exp submit` share (docs/EXPERIMENTS.md §9 "EX-arms"):
//!
//! 1. the names and the hypothesis;
//! 2. the parent resolves ([`super::parent`]); a parent that moved since the
//!    arm was written is a warning;
//! 3. and 4. `[set]` and the overrides go through the strict overlay
//!    ([`crate::config::overlay::apply_arm`]); a script arm, or an arm of a
//!    script, goes through `exp::target::resolve` (SA-script) instead;
//! 5. paths the schema cannot check are listed;
//! 6. the arguments are validated against the recipe's schema, shallow and
//!    deep;
//! 7. the recipe compiles with them;
//! 8. identity: not the parent's config (unless a control), not another arm's,
//!    and not a config that was killed or rejected for a config-level reason
//!    (unless revived);
//! 9. the recipe is in this binary.
//!
//! The engine's own arms, `champion-0` and `champion-r-<fp12>`, are made by
//! [`resolve_bootstrap`] and [`resolve_replicate`].

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use blut_types::cookbook::NodeDecl;
use blut_types::experiment::{
    ARM_SCHEMA, ArmCreated, ArmDisposition, ArmScript, ArmSpec, ArmState, Author, AuthorKind,
    BOOTSTRAP_ARM, ExpRecord, ExperimentSpec, ParentRef, ResolvedArm, ScoredSubject, SeedSpec,
    StatsLevel, TrialOutcome, TrialRole, is_reserved_arm_name, is_valid_arm_name,
    replicate_arm_name,
};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use super::champion::Sources;
use super::fingerprint::arm_fingerprint;
use super::ledger::ExpLedgerRead;
use super::parent::{self, NODE_TARGET, Parent, short};
use super::spec::{self, SpecSearch};
use super::target::{self, Freeze, TargetInput, TargetOutput};
use crate::config::overlay;
use crate::framework::Registry;
use crate::framework::cache::CacheHandle;

/// Where an arm file goes, under the spec directory.
const ARMS_DIR: &str = "arms";
/// The file of a nested arm, `arms/<arm>/arm.toml`.
const NESTED_ARM_FILE: &str = "arm.toml";
/// The schema tag of what `exp arm new --json` prints.
pub const NEW_REPORT_SCHEMA: &str = "blut.arm-new/v1";

// ── where an arm is resolved ────────────────────────────────────────

/// One experiment, its spec directory, its records and the stores, as an arm
/// is resolved against them.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ArmContext {
    /// The experiment.
    pub spec: ExperimentSpec,
    /// Its spec directory.
    pub dir: PathBuf,
    /// Its tenant, as records hold it.
    pub tenant: String,
    /// `exp-ledger.jsonl`, as it was read.
    pub read: ExpLedgerRead,
    /// The stores.
    pub sources: Sources,
}

impl ArmContext {
    /// `spec`, whose files are in `dir`, with the ledger as `read`.
    pub fn new(spec: ExperimentSpec, dir: PathBuf, read: ExpLedgerRead, sources: Sources) -> Self {
        Self {
            tenant: spec::tenant_key(&spec.tenant),
            spec,
            dir,
            read,
            sources,
        }
    }

    /// Find experiment `exp` ([`spec::find_spec_dir`]), read its
    /// `experiment.toml` and the ledger.
    pub fn load(
        sources: Sources,
        exp: &str,
        tenant: &str,
        search: &SpecSearch,
    ) -> anyhow::Result<Self> {
        let tenant_key = spec::tenant_key(tenant);
        let found = spec::find_spec_dir(exp, &tenant_key, search)?;
        let spec = spec::load_experiment(&found.dir)?;
        if spec.name != exp {
            bail!(
                "{} declares experiment `{}`, not `{exp}`",
                found.dir.join("experiment.toml").display(),
                spec.name
            );
        }
        if spec::tenant_key(&spec.tenant) != tenant_key {
            bail!(
                "experiment `{exp}` belongs to tenant {}, not {tenant_key}; pass --tenant",
                spec::tenant_key(&spec.tenant)
            );
        }
        let read = sources
            .ledger()
            .read()
            .with_context(|| format!("read {}", sources.exp_ledger.display()))?;
        Ok(Self::new(spec, found.dir, read, sources))
    }

    /// Read the ledger again.
    pub fn reread(&mut self) -> anyhow::Result<()> {
        self.read = self.sources.ledger().read()?;
        Ok(())
    }

    /// The records of this experiment, with their place in the ledger.
    fn records(&self) -> impl Iterator<Item = (usize, &ExpRecord)> {
        records_of(&self.read, &self.tenant, &self.spec.name)
    }
}

fn records_of<'a>(
    read: &'a ExpLedgerRead,
    tenant: &'a str,
    exp: &'a str,
) -> impl Iterator<Item = (usize, &'a ExpRecord)> {
    read.records
        .iter()
        .enumerate()
        .filter(move |(_, r)| r.tenant() == tenant && r.experiment() == Some(exp))
}

/// Every registration of `arm`, oldest first.
pub fn revisions<'a>(ctx: &'a ArmContext, arm: &str) -> Vec<&'a ArmCreated> {
    ctx.records()
        .filter_map(|(_, r)| match r {
            ExpRecord::ArmCreated(a) if a.arm == arm => Some(a),
            _ => None,
        })
        .collect()
}

/// The registration of `arm` with config `fingerprint`, else its newest.
pub fn revision<'a>(
    ctx: &'a ArmContext,
    arm: &str,
    fingerprint: Option<&str>,
) -> Option<&'a ArmCreated> {
    let all = revisions(ctx, arm);
    fingerprint
        .and_then(|fp| {
            all.iter()
                .rev()
                .find(|a| a.config_fingerprint == fp)
                .copied()
        })
        .or_else(|| all.last().copied())
}

/// The newest registration of every arm, by name.
pub fn registered(ctx: &ArmContext) -> BTreeMap<String, &ArmCreated> {
    let mut out = BTreeMap::new();
    for (_, record) in ctx.records() {
        if let ExpRecord::ArmCreated(a) = record {
            out.insert(a.arm.clone(), a);
        }
    }
    out
}

/// The newest disposition of `arm`.
pub fn disposition<'a>(ctx: &'a ArmContext, arm: &str) -> Option<&'a ArmDisposition> {
    ctx.records()
        .filter_map(|(_, r)| match r {
            ExpRecord::ArmDisposition(d) if d.arm == arm => Some(d),
            _ => None,
        })
        .last()
}

/// What an arm is now: `draft` (a file, never registered), `open`, or the
/// state of its newest disposition.
pub fn state_name(ctx: &ArmContext, arm: &str) -> &'static str {
    if revisions(ctx, arm).is_empty() {
        return "draft";
    }
    match disposition(ctx, arm).map(|d| d.state) {
        None | Some(ArmState::Revived) => "open",
        Some(ArmState::Killed) => "killed",
        Some(ArmState::Parked) => "parked",
        Some(ArmState::Rejected) => "rejected",
        Some(ArmState::Withdrawn) => "withdrawn",
        Some(_) => "closed",
    }
}

/// Whether any trial of `arm` is queued or live, and whether any has a
/// scorecard.
pub fn trial_status(ctx: &ArmContext, arm: &str) -> (bool, bool) {
    let mut queued: BTreeMap<&str, usize> = BTreeMap::new();
    let mut refused: Vec<(usize, &str)> = Vec::new();
    let mut started: Vec<(usize, &str, &str, TrialRole)> = Vec::new();
    let mut ended: BTreeMap<&str, TrialOutcome> = BTreeMap::new();
    let mut scored = false;
    for (pos, record) in ctx.records() {
        match record {
            ExpRecord::TrialQueued(q) if q.arm == arm => {
                queued.insert(q.trial_id.as_str(), pos);
            }
            ExpRecord::TrialRefused(r) => refused.push((pos, r.trial_id.as_str())),
            ExpRecord::TrialStarted(s) => {
                started.push((pos, s.trial_id.as_str(), s.job_id.as_str(), s.role));
            }
            ExpRecord::TrialEnded(e) => {
                ended.insert(e.job_id.as_str(), e.outcome);
            }
            ExpRecord::ScorecardRecorded(s) => {
                if matches!(&s.scorecard.subject, ScoredSubject::Trial { arm: a, .. } if a == arm) {
                    scored = true;
                }
            }
            _ => {}
        }
    }
    let live = queued.iter().any(|(trial, &at)| {
        if refused.iter().any(|(pos, id)| *pos > at && id == trial) {
            return false;
        }
        let last = started
            .iter()
            .rev()
            .find(|(pos, id, _, _)| *pos > at && id == trial);
        match last {
            None => true,
            Some((_, _, job, role)) => match ended.get(job) {
                None => true,
                Some(outcome) => *role == TrialRole::Train && *outcome == TrialOutcome::Completed,
            },
        }
    });
    (live, scored)
}

// ── options and errors ──────────────────────────────────────────────

/// How to resolve an arm.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolveOptions {
    /// It may have its parent's config: a control measures noise.
    pub control: bool,
    /// It may have a config that was killed or rejected (`--revive WHY`).
    pub revive: Option<String>,
    /// Resolve `dataset://` and `model://` handles before compiling.
    pub resolve_uris: bool,
    /// Freeze nothing: a script's code, environment and data keep
    /// placeholders. For a dry run, which must run nothing.
    pub offline: bool,
}

impl ResolveOptions {
    /// The defaults: no control, no revive, handles left as text, frozen.
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`ResolveOptions::control`].
    pub fn with_control(mut self, control: bool) -> Self {
        self.control = control;
        self
    }

    /// See [`ResolveOptions::revive`].
    pub fn with_revive(mut self, revive: Option<String>) -> Self {
        self.revive = revive;
        self
    }

    /// See [`ResolveOptions::resolve_uris`].
    pub fn with_resolve_uris(mut self, resolve_uris: bool) -> Self {
        self.resolve_uris = resolve_uris;
        self
    }

    /// See [`ResolveOptions::offline`].
    pub fn with_offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }
}

/// Everything that is wrong with an arm, and what a person should know.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArmErrors {
    /// Each problem, in finished sentences.
    pub errors: Vec<String>,
    /// What was found on the way.
    pub warnings: Vec<String>,
}

impl ArmErrors {
    /// The problems `errors`.
    pub fn new(errors: Vec<String>) -> Self {
        Self {
            errors,
            warnings: Vec::new(),
        }
    }
}

impl std::fmt::Display for ArmErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.errors.as_slice() {
            [one] => write!(f, "{one}"),
            many => {
                write!(f, "{} problems:", many.len())?;
                for error in many {
                    write!(f, "\n  - {error}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ArmErrors {}

/// Who resolves an arm, which decides the checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Identity {
    /// A person's arm: every check.
    User,
    /// An arm resolved as another's parent: no identity checks.
    Parent,
    /// The engine's `champion-r-<fp12>`.
    Replicate,
    /// The engine's `champion-0`.
    Bootstrap,
}

/// What resolves a script target: [`target::resolve`], or a test's own.
pub(crate) type TargetFn = fn(&Registry, &TargetInput<'_>) -> Result<TargetOutput, Vec<String>>;

/// The error for a recipe this binary does not have.
pub(crate) fn missing_recipe(recipe: &str) -> String {
    format!("recipe `{recipe}` is not in this binary's cookbooks (`blut recipe list` shows them)")
}

// ── resolution ──────────────────────────────────────────────────────

/// Resolve `arm` of `ctx` with every check (see the module docs). The error
/// lists every problem.
pub fn resolve(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &ArmSpec,
    opts: &ResolveOptions,
) -> Result<ResolvedArm, ArmErrors> {
    resolve_inner(reg, ctx, arm, opts, &mut Vec::new(), Identity::User)
}

/// Read arm `name` from the spec directory and [`resolve`] it.
pub fn resolve_named(
    reg: &Registry,
    ctx: &ArmContext,
    name: &str,
    opts: &ResolveOptions,
) -> Result<(ArmSpec, ResolvedArm), ArmErrors> {
    let arm = spec::load_arm(&ctx.dir, name, &ctx.spec)
        .map_err(|e| ArmErrors::new(vec![format!("{e:#}")]))?;
    let resolved = resolve(reg, ctx, &arm, opts)?;
    Ok((arm, resolved))
}

pub(crate) fn resolve_inner(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &ArmSpec,
    opts: &ResolveOptions,
    chain: &mut Vec<String>,
    identity: Identity,
) -> Result<ResolvedArm, ArmErrors> {
    resolve_with(reg, ctx, arm, opts, chain, identity, target::resolve)
}

/// The settled body of an arm, before its identity is checked.
struct Body {
    target_id: String,
    args: Value,
    trial_keys: Vec<String>,
    deltas: Vec<blut_types::experiment::ArgDelta>,
    unchecked: Vec<String>,
    schema_sha: String,
    target: Option<blut_types::experiment::ResolvedTarget>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_with(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &ArmSpec,
    opts: &ResolveOptions,
    chain: &mut Vec<String>,
    identity: Identity,
    target_fn: TargetFn,
) -> Result<ResolvedArm, ArmErrors> {
    let mut out = ArmErrors::default();
    // 1. Names and hypothesis.
    check_names(arm, identity, &mut out.errors);

    // 2. The parent.
    chain.push(arm.name.clone());
    let parent = parent::resolve(reg, ctx, &arm.parent.reference, chain);
    chain.pop();
    let parent = match parent {
        Ok(parent) => parent,
        Err(errors) => {
            out.errors.extend(errors);
            return Err(out);
        }
    };
    out.warnings.extend(parent.warnings.iter().cloned());

    // 3. to 7., and 9.
    let script = arm.script.is_some() || parent.is_script();
    let body = if script {
        script_body(reg, ctx, arm, &parent, opts, identity, target_fn, &mut out)
    } else {
        recipe_body(reg, ctx, arm, &parent, opts, &mut out)
    };
    let Some(body) = body else {
        return Err(out);
    };
    let fingerprint = arm_fingerprint(&body.target_id, &body.args, &body.trial_keys);
    let parent_fp = parent_fingerprint(reg, ctx, &parent);
    staleness(arm, &parent, parent_fp.as_deref(), &mut out.warnings);

    // 8. Identity.
    if identity == Identity::User {
        check_identity(
            ctx,
            arm,
            &fingerprint,
            &parent,
            parent_fp.as_deref(),
            opts,
            &mut out,
        );
    }
    if !out.errors.is_empty() {
        return Err(out);
    }
    let mut reference = parent.reference.clone();
    reference.fingerprint = parent_fp;
    if !body.unchecked.is_empty() {
        out.warnings.push(format!(
            "the recipe's schema cannot check {}",
            body.unchecked.join(", ")
        ));
    }
    Ok(ResolvedArm::new(
        &ctx.spec.name,
        &arm.name,
        body.target_id,
        body.args,
        fingerprint,
        reference,
    )
    .with_deltas(body.deltas)
    .with_unchecked(body.unchecked)
    .with_recipe_schema_sha(body.schema_sha)
    .with_warnings(out.warnings)
    .with_target(body.target))
}

fn check_names(arm: &ArmSpec, identity: Identity, errors: &mut Vec<String>) {
    let name = arm.name.as_str();
    let engine = matches!(identity, Identity::Replicate | Identity::Bootstrap);
    if !engine && is_reserved_arm_name(name) {
        errors.push(reserved(name));
    } else if !engine && !is_valid_arm_name(name) {
        errors.push(format!(
            "arm name `{name}` is not valid: a lower-case letter or digit, then up to 62 of \
             a-z, 0-9 and -"
        ));
    }
    let hypothesis = arm.hypothesis.trim();
    if hypothesis.is_empty()
        || hypothesis.eq_ignore_ascii_case("todo")
        || hypothesis.starts_with("TODO")
    {
        errors.push(format!(
            "arm `{name}` has no hypothesis: say why it should beat what it starts from"
        ));
    }
}

/// The error for a name only the engine may use.
pub(crate) fn reserved(name: &str) -> String {
    format!("arm name `{name}` is reserved: only the engine makes `champion` and `champion-*` arms")
}

fn recipe_body(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &ArmSpec,
    parent: &Parent,
    opts: &ResolveOptions,
    out: &mut ArmErrors,
) -> Option<Body> {
    let recipe = ctx.spec.recipe.as_str();
    // 9. The recipe is in this binary.
    let Some(def) = reg.find(recipe) else {
        out.errors.push(missing_recipe(recipe));
        return None;
    };
    let schema = (def.args_schema_fn)();
    // 3. and 4. The overlay, which parses the overrides and refuses the
    // trial, fixed and locked keys.
    let applied = match overlay::apply_arm(
        &parent.args,
        &arm.set,
        &arm.overrides,
        &ctx.spec.trial,
        &schema,
        ctx.spec.arms.allow_open_paths,
    ) {
        Ok(applied) => applied,
        Err(errors) => {
            out.errors.extend(errors.into_iter().map(|e| e.message));
            return None;
        }
    };
    // 6. Validation, shallow and deep, of what a trial would run.
    let probe = probe_args(&ctx.spec, &applied.args, &arm.name);
    let mut problems = Vec::new();
    let deep = crate::recipes::recipe::validate_args_deep(&schema, &probe);
    if deep.is_empty()
        && let Err(e) =
            crate::recipes::recipe::validate_args_against_schema(recipe, &schema, &probe)
    {
        problems.push(e.to_string());
    }
    problems.extend(
        deep.into_iter()
            .map(|p| format!("recipe `{recipe}` refuses the arguments: {p}")),
    );
    // 7. The compile dry run.
    if problems.is_empty() {
        let args = if opts.resolve_uris {
            match resolve_uris(ctx, probe) {
                Ok(args) => Some(args),
                Err(e) => {
                    problems.push(e);
                    None
                }
            }
        } else {
            Some(probe)
        };
        if let Some(args) = args
            && let Err(e) = (def.compile_fn)(args)
        {
            problems.push(format!(
                "recipe `{recipe}` does not compile with the arguments of arm `{}`: {e}",
                arm.name
            ));
        }
    }
    out.errors.extend(problems);
    Some(Body {
        target_id: recipe.to_string(),
        args: applied.args,
        trial_keys: ctx.spec.trial.per_trial(),
        deltas: applied.deltas,
        unchecked: applied.unchecked,
        schema_sha: sha256_hex(&CacheHandle::canonical_json_bytes(&schema)),
        target: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn script_body(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &ArmSpec,
    parent: &Parent,
    opts: &ResolveOptions,
    identity: Identity,
    target_fn: TargetFn,
    out: &mut ArmErrors,
) -> Option<Body> {
    let freeze = match identity {
        Identity::Replicate => Freeze::Parent,
        _ if opts.offline => Freeze::Offline,
        _ => Freeze::Snapshot,
    };
    let input = TargetInput {
        spec: &ctx.spec,
        dir: &ctx.dir,
        arm: (identity != Identity::Bootstrap).then_some(arm),
        parent: parent.resolved.as_ref(),
        freeze,
    };
    match target_fn(reg, &input) {
        Ok(resolved) => {
            out.warnings.extend(resolved.warnings);
            Some(Body {
                target_id: NODE_TARGET.to_string(),
                args: resolved.args,
                trial_keys: vec!["seed".to_string()],
                deltas: resolved.deltas,
                unchecked: resolved.unchecked,
                schema_sha: String::new(),
                target: Some(resolved.target),
            })
        }
        Err(errors) => {
            out.errors.extend(errors);
            None
        }
    }
}

/// What a trial of the arm would be given: the arguments with the first seed
/// and a run name.
fn probe_args(spec: &ExperimentSpec, args: &Value, arm: &str) -> Value {
    let mut probe = match args {
        Value::Object(_) => args.clone(),
        _ => Value::Object(Map::new()),
    };
    let seed = spec.seeds.list.first().copied().unwrap_or(0);
    set_path(&mut probe, &spec.trial.seed_arg, json!(seed));
    if let Some(run) = spec.trial.run_arg.as_deref().filter(|r| !r.is_empty()) {
        set_path(&mut probe, run, json!(format!("{arm}-check")));
    }
    probe
}

fn resolve_uris(ctx: &ArmContext, args: Value) -> Result<Value, String> {
    let tenant = crate::tenant::Tenant::parse(&ctx.tenant)
        .ok_or_else(|| format!("tenant {} is not a tenant", ctx.tenant))?;
    crate::registry_args::resolve_recipe_args(
        args,
        &tenant,
        crate::config::launcher::LaunchTarget::Local,
    )
    .map_err(|e| format!("the arguments' registry handles do not resolve: {e}"))
}

/// Set `value` at the dotted `path`, making tables on the way.
pub(crate) fn set_path(root: &mut Value, path: &str, value: Value) {
    if path.is_empty() {
        return;
    }
    if !root.is_object() {
        *root = Value::Object(Map::new());
    }
    let map = root.as_object_mut().expect("made a table above");
    match path.split_once('.') {
        None => {
            map.insert(path.to_string(), value);
        }
        Some((head, rest)) => {
            let child = map
                .entry(head.to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            set_path(child, rest, value);
        }
    }
}

/// The parent's config fingerprint: its record's, else that of an arm that
/// changes nothing. `None` for a script no record describes.
fn parent_fingerprint(reg: &Registry, ctx: &ArmContext, parent: &Parent) -> Option<String> {
    if let Some(resolved) = &parent.resolved {
        return Some(resolved.fingerprint.clone());
    }
    let args = normalised_args(reg, ctx, parent)?;
    Some(arm_fingerprint(
        &parent.target_id,
        &args,
        &ctx.spec.trial.per_trial(),
    ))
}

/// The parent's arguments as an arm that changes nothing would have them:
/// numbers typed by the schema, `trial.fixed` applied. `None` for a script.
pub(crate) fn normalised_args(reg: &Registry, ctx: &ArmContext, parent: &Parent) -> Option<Value> {
    if let Some(resolved) = &parent.resolved {
        return Some(resolved.args.clone());
    }
    if parent.is_script() {
        return None;
    }
    let schema = reg
        .find(&parent.target_id)
        .map_or(Value::Bool(true), |def| (def.args_schema_fn)());
    overlay::apply_arm(
        &parent.args,
        &Value::Null,
        &[],
        &ctx.spec.trial,
        &schema,
        true,
    )
    .ok()
    .map(|applied| applied.args)
}

fn staleness(arm: &ArmSpec, parent: &Parent, fp_now: Option<&str>, warnings: &mut Vec<String>) {
    let written = &arm.parent;
    if parent.reference.reference.starts_with('@')
        && let (Some(then), Some(now)) = (written.champion_seq, parent.reference.champion_seq)
        && then != now
    {
        warnings.push(format!(
            "the champion has moved since arm `{}` was written (generation {then}, now {now}); \
             `blut exp arm rebase` makes it again from the current one",
            arm.name
        ));
    }
    if let (Some(then), Some(now)) = (written.fingerprint.as_deref(), fp_now)
        && then != now
    {
        warnings.push(format!(
            "parent {} is no longer the config arm `{}` was written against ({} then, {} now)",
            written.reference,
            arm.name,
            short(then),
            short(now)
        ));
    }
}

fn check_identity(
    ctx: &ArmContext,
    arm: &ArmSpec,
    fingerprint: &str,
    parent: &Parent,
    parent_fp: Option<&str>,
    opts: &ResolveOptions,
    out: &mut ArmErrors,
) {
    let control = opts.control || arm.control;
    if parent_fp == Some(fingerprint) && !control {
        let mut message = format!(
            "arm `{}` trains the same config as its parent {} ({}): change something, or pass \
             --control to measure the noise",
            arm.name,
            parent.reference.reference,
            short(fingerprint)
        );
        if parent.is_script()
            && let Some(file) = parent
                .resolved
                .as_ref()
                .and_then(|r| r.target.as_ref())
                .and_then(|t| t.decl.as_ref())
                .and_then(script_file)
        {
            message.push_str(&format!(
                "; if you edited {file} since, add `--script {file}` to try the edit"
            ));
        }
        out.errors.push(message);
    }
    for (name, created) in registered(ctx) {
        // A killed or rejected arm is the rule below's: --revive may try
        // its config again under a new name.
        if name != arm.name
            && !is_reserved_arm_name(&name)
            && created.config_fingerprint == fingerprint
            && matches!(state_name(ctx, &name), "open" | "parked")
        {
            out.errors.push(format!(
                "arm `{}` trains the same config as arm `{name}` ({}); looks are counted per \
                 config, so a copy would not reset them",
                arm.name,
                short(fingerprint)
            ));
        }
    }
    if let Some((other, closed)) = closed_config(ctx, fingerprint) {
        let config_level = is_config_level(ctx, closed);
        let what = match closed.state {
            ArmState::Killed => "killed",
            ArmState::Rejected => "rejected",
            _ => "parked",
        };
        let said = format!(
            "arm `{other}` with this config was {what} by {}: {}",
            closed.by, closed.reason
        );
        match (closed.state, config_level, &opts.revive) {
            (ArmState::Parked, _, _) => out.warnings.push(said),
            (_, false, _) => out.warnings.push(format!(
                "{said}. That verdict judged one checkpoint, not the config"
            )),
            (_, true, Some(why)) => out.warnings.push(format!("{said}. Revived: {why}")),
            (_, true, None) => out.errors.push(format!(
                "{said}. Pass --revive WHY to try this config again"
            )),
        }
    }
}

/// The program file of a script's declaration: the first `run` word that
/// names a `.py` file.
pub(crate) fn script_file(decl: &NodeDecl) -> Option<String> {
    decl.run
        .iter()
        .find(|word| word.ends_with(".py"))
        .cloned()
        .or_else(|| {
            decl.call
                .as_deref()
                .map(|call| call.split(':').next().unwrap_or(call).to_string())
        })
}

/// The newest killed, parked or rejected disposition of any arm whose
/// registration at that time had config `fingerprint`, unless a revival
/// followed it.
fn closed_config<'a>(
    ctx: &'a ArmContext,
    fingerprint: &str,
) -> Option<(String, &'a ArmDisposition)> {
    let mut config_of: BTreeMap<&str, &str> = BTreeMap::new();
    let mut last: Option<(String, &ArmDisposition)> = None;
    for (_, record) in ctx.records() {
        match record {
            ExpRecord::ArmCreated(a) => {
                config_of.insert(a.arm.as_str(), a.config_fingerprint.as_str());
            }
            ExpRecord::ArmDisposition(d)
                if config_of.get(d.arm.as_str()).copied() == Some(fingerprint) =>
            {
                last = match d.state {
                    ArmState::Killed | ArmState::Parked | ArmState::Rejected => {
                        Some((d.arm.clone(), d))
                    }
                    _ => None,
                };
            }
            _ => {}
        }
    }
    last
}

/// Whether `closed` judged the config: a manual kill, or a verdict at config
/// level. A verdict that cannot be found counts as config level.
fn is_config_level(ctx: &ArmContext, closed: &ArmDisposition) -> bool {
    if closed.reference.is_empty() {
        return true;
    }
    let level = ctx.records().find_map(|(_, r)| match r {
        ExpRecord::VerdictRecorded(v) if v.verdict_id == closed.reference => Some(v.verdict.level),
        _ => None,
    });
    level != Some(StatsLevel::Checkpoint)
}

// ── the engine's arms ───────────────────────────────────────────────

/// An arm the engine makes, with the file it would have.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EngineArm {
    /// The arm, as a file would declare it.
    pub spec: ArmSpec,
    /// The arm, settled.
    pub resolved: ResolvedArm,
}

fn engine_author() -> Author {
    Author::new(AuthorKind::Agent, "blut").with_on_behalf_of(Some(super::actor::acting_user()))
}

/// The control arm `champion-r-<fp12>` that trains the current champion's
/// config again: parent `@champion`, no changes. A script champion is
/// resolved from its stored code, data, environment and arguments, whatever
/// the files say now. Each champion config has its own replicate arm, and
/// the identity checks do not apply to it.
///
/// A champion set by bare hash has no origin and cannot be replicated: set
/// it by `job:<id>`.
pub fn resolve_replicate(reg: &Registry, ctx: &ArmContext) -> Result<EngineArm, ArmErrors> {
    let provisional = ArmSpec::new(
        "champion-r",
        "replicates the champion's config to measure its noise",
        engine_author(),
        ParentRef::new("@champion"),
    )
    .with_control(true);
    let opts = ResolveOptions::new().with_control(true);
    let resolved = resolve_inner(
        reg,
        ctx,
        &provisional,
        &opts,
        &mut Vec::new(),
        Identity::Replicate,
    )?;
    let fp = resolved
        .parent
        .fingerprint
        .clone()
        .unwrap_or_else(|| resolved.fingerprint.clone());
    let name = replicate_arm_name(&fp);
    let mut spec = provisional;
    spec.name = name.clone();
    spec.parent = resolved.parent.clone();
    let mut resolved = resolved;
    resolved.arm = name;
    Ok(EngineArm { spec, resolved })
}

/// The control arm `champion-0` that `exp champion set --train` trains: the
/// target's defaults. No person can make it.
pub fn resolve_bootstrap(reg: &Registry, ctx: &ArmContext) -> Result<EngineArm, ArmErrors> {
    let spec = ArmSpec::new(
        BOOTSTRAP_ARM,
        "the first champion, trained from the target's defaults",
        engine_author(),
        ParentRef::new("defaults"),
    )
    .with_control(true);
    let opts = ResolveOptions::new().with_control(true);
    let resolved = resolve_inner(reg, ctx, &spec, &opts, &mut Vec::new(), Identity::Bootstrap)?;
    let mut spec = spec;
    spec.parent = resolved.parent.clone();
    Ok(EngineArm { spec, resolved })
}

// ── registration ────────────────────────────────────────────────────

/// SHA-256 of `bytes`, in hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The record that registers `arm`, as `resolved`, from its file whose bytes
/// hash to `spec_sha256`. `exp submit` calls it at the first enqueue.
///
/// - `None` when the newest revision already is this file and this config.
/// - A file is editable until one of its trials is queued or live, or has a
///   scorecard. Before that, a changed file gives the next revision: a
///   script that crashed can be fixed under the same name.
/// - After that a changed file is refused, naming `blut exp arm rebase`.
pub fn created_record(
    ctx: &ArmContext,
    arm: &ArmSpec,
    resolved: &ResolvedArm,
    spec_sha256: &str,
    now_unix: i64,
) -> Result<Option<ArmCreated>, String> {
    let all = revisions(ctx, &arm.name);
    let revision = match all.last() {
        None => 1,
        Some(newest) => {
            let same_file = newest.spec_sha256 == spec_sha256;
            if same_file && newest.config_fingerprint == resolved.fingerprint {
                return Ok(None);
            }
            let (live, scored) = trial_status(ctx, &arm.name);
            if live || scored {
                if same_file {
                    return Ok(None);
                }
                let why = if live {
                    "a trial of it is queued or running"
                } else {
                    "a trial of it has a scorecard"
                };
                return Err(format!(
                    "arm `{}` cannot change: {why}. `blut exp arm rebase {} {}` writes {}",
                    arm.name,
                    ctx.spec.name,
                    arm.name,
                    next_name(ctx, &arm.name)
                ));
            }
            newest.revision + 1
        }
    };
    Ok(Some(created(
        ctx,
        arm,
        resolved,
        revision,
        spec_sha256,
        now_unix,
    )))
}

fn created(
    ctx: &ArmContext,
    arm: &ArmSpec,
    resolved: &ResolvedArm,
    revision: u32,
    spec_sha256: &str,
    now_unix: i64,
) -> ArmCreated {
    ArmCreated::new(
        &ctx.tenant,
        now_unix,
        &arm.hypothesis,
        arm.author.clone(),
        resolved.clone(),
    )
    .with_revision(revision)
    .with_control(arm.control)
    .with_overrides(arm.overrides.clone())
    .with_set(arm.set.clone())
    .with_tags(arm.tags.clone())
    .with_seeds(arm.seeds.clone())
    .with_generator(arm.generator.clone())
    .with_spec_sha256(spec_sha256.to_string())
}

/// What [`set_state`] appended.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StateChange {
    /// The arm.
    pub arm: String,
    /// Its new state.
    pub state: ArmState,
    /// Whether the arm was registered first, because only its file existed.
    pub registered: bool,
}

/// Kill, park or revive `arm`. An arm that only has a file is registered
/// first (`ArmCreated`, then `ArmDisposition`), in one locked append.
pub fn set_state(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &str,
    state: ArmState,
    reason: &str,
    by: &str,
    now_unix: i64,
) -> anyhow::Result<StateChange> {
    if reason.trim().is_empty() {
        bail!("say why: --reason WHY");
    }
    // An unregistered arm is resolved from its file, before the lock.
    let first = if revisions(ctx, arm).is_empty() {
        let file = spec::arm_path(&ctx.dir, arm)?;
        let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
        let spec = spec::load_arm(&ctx.dir, arm, &ctx.spec)?;
        let opts = ResolveOptions::new().with_offline(true);
        let resolved = resolve_inner(reg, ctx, &spec, &opts, &mut Vec::new(), Identity::Parent)
            .map_err(|e| anyhow::anyhow!("arm `{arm}` does not resolve: {e}"))?;
        Some(created(
            ctx,
            &spec,
            &resolved,
            1,
            &sha256_hex(&bytes),
            now_unix,
        ))
    } else {
        None
    };
    let (tenant, exp) = (ctx.tenant.clone(), ctx.spec.name.clone());
    let disposition = ArmDisposition::new(&tenant, &exp, now_unix, arm, state, reason, by);
    let registered = ctx.sources.ledger().update(|read| {
        let now = ArmContext {
            read: read.clone(),
            ..ctx.clone()
        };
        let current = state_name(&now, arm);
        let refuse = |m: String| Err(crate::error::TrainError::other(m));
        match (state, current) {
            (ArmState::Revived, "open" | "draft") => {
                return refuse(format!("arm `{arm}` is open; there is nothing to revive"));
            }
            (ArmState::Killed, "killed") | (ArmState::Parked, "parked") => {
                return refuse(format!("arm `{arm}` is {current} already"));
            }
            _ => {}
        }
        let mut records: Vec<ExpRecord> = Vec::new();
        let registers = current == "draft";
        if registers {
            let Some(created) = first.clone() else {
                return refuse(format!("arm `{arm}` changed while it was read; try again"));
            };
            records.push(created.into());
        }
        records.push(disposition.clone().into());
        Ok((records, registers))
    })?;
    Ok(StateChange {
        arm: arm.to_string(),
        state,
        registered,
    })
}

// ── a new arm ───────────────────────────────────────────────────────

/// Where a script arm's script comes from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptSource {
    /// `--script FILE`.
    File(String),
    /// `-- PROGRAM ARGS…`.
    Command(Vec<String>),
}

/// What `exp arm new` was asked for.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NewRequest {
    /// The arm.
    pub arm: String,
    /// Why it should be better.
    pub hypothesis: String,
    /// What it starts from; `@champion` when `None`.
    pub from: Option<String>,
    /// `--set`: `k=v` goes to `[set]`, `+k=v` and `~k` to the overrides.
    pub set: Vec<String>,
    /// `--override`.
    pub overrides: Vec<String>,
    /// Its own seeds.
    pub seeds: Option<SeedSpec>,
    /// Free labels.
    pub tags: Vec<String>,
    /// Who makes it; the acting user when `None`.
    pub author: Option<Author>,
    /// A control: it may have its parent's config.
    pub control: bool,
    /// Why a killed config is tried again.
    pub revive: Option<String>,
    /// The script, for a script arm.
    pub script: Option<ScriptSource>,
    /// Resolve registry handles before compiling.
    pub resolve_uris: bool,
}

impl NewRequest {
    /// Arm `arm`, which should be better because of `hypothesis`.
    pub fn new(arm: impl Into<String>, hypothesis: impl Into<String>) -> Self {
        Self {
            arm: arm.into(),
            hypothesis: hypothesis.into(),
            ..Self::default()
        }
    }
}

macro_rules! request_builders {
    ($($name:ident($field:ident: $ty:ty)),* $(,)?) => {
        impl NewRequest {
            $(
                #[doc = concat!("See [`NewRequest::", stringify!($field), "`].")]
                pub fn $name(mut self, $field: $ty) -> Self {
                    self.$field = $field;
                    self
                }
            )*
        }
    };
}

request_builders!(
    with_from(from: Option<String>),
    with_set(set: Vec<String>),
    with_overrides(overrides: Vec<String>),
    with_seeds(seeds: Option<SeedSpec>),
    with_tags(tags: Vec<String>),
    with_author(author: Option<Author>),
    with_control(control: bool),
    with_revive(revive: Option<String>),
    with_script(script: Option<ScriptSource>),
    with_resolve_uris(resolve_uris: bool),
);

/// A new arm, checked, before its file is written.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    /// The arm.
    pub arm: ArmSpec,
    /// The text of its file.
    pub text: String,
    /// Where the file goes.
    pub file: PathBuf,
    /// The arm, settled.
    pub resolved: ResolvedArm,
}

impl Draft {
    /// What `exp arm new --json` prints. The file is named relative to the
    /// spec directory `dir`.
    pub fn report(&self, dir: &Path, written: bool) -> Value {
        let file = self.file.strip_prefix(dir).unwrap_or(&self.file);
        json!({
            "schema": NEW_REPORT_SCHEMA,
            "experiment": self.resolved.exp,
            "arm": self.arm.name,
            "file": file.to_string_lossy().replace('\\', "/"),
            "written": written,
            "text": self.text,
            "resolved": self.resolved,
        })
    }
}

/// Make the file of a new arm from `req` and check it, without writing it.
/// `created` is the time to record, in Unix seconds. With `offline`, nothing
/// is frozen (a dry run).
pub fn draft(
    reg: &Registry,
    ctx: &ArmContext,
    req: &NewRequest,
    created_unix: i64,
    offline: bool,
) -> Result<Draft, ArmErrors> {
    draft_with(reg, ctx, req, created_unix, offline, target::resolve)
}

pub(crate) fn draft_with(
    reg: &Registry,
    ctx: &ArmContext,
    req: &NewRequest,
    created_unix: i64,
    offline: bool,
    target_fn: TargetFn,
) -> Result<Draft, ArmErrors> {
    let name = req.arm.as_str();
    if is_reserved_arm_name(name) {
        return Err(ArmErrors::new(vec![reserved(name)]));
    }
    if !is_valid_arm_name(name) {
        return Err(ArmErrors::new(vec![format!(
            "arm name `{name}` is not valid: a lower-case letter or digit, then up to 62 of \
             a-z, 0-9 and -"
        )]));
    }
    let file = ctx.dir.join(ARMS_DIR).join(format!("{name}.toml"));
    let nested = ctx.dir.join(ARMS_DIR).join(name).join(NESTED_ARM_FILE);
    if let Some(held) = [&file, &nested].into_iter().find(|f| f.exists()) {
        return Err(ArmErrors::new(vec![format!(
            "arm `{name}` has a file already, {}: edit it, or `blut exp arm rebase {} {name}`",
            held.display(),
            ctx.spec.name
        )]));
    }
    if !revisions(ctx, name).is_empty() {
        return Err(ArmErrors::new(vec![format!(
            "arm `{name}` is registered already, without a file here; choose another name"
        )]));
    }
    let author = req.author.clone().unwrap_or_else(default_author);
    let from = req.from.clone().unwrap_or_else(|| "@champion".to_string());

    // `k=v` goes to [set], `+k=v` and `~k` to the overrides.
    let schema = (ctx.spec.target.is_none())
        .then(|| reg.find(&ctx.spec.recipe))
        .flatten()
        .map(|def| (def.args_schema_fn)());
    let mut set = Value::Null;
    let mut overrides = Vec::new();
    let mut errors = Vec::new();
    for entry in &req.set {
        if entry.starts_with('+') || entry.starts_with('~') {
            overrides.push(entry.clone());
            continue;
        }
        match entry.split_once('=') {
            Some((path, raw)) if !path.trim().is_empty() => {
                let path = path.trim();
                set_path(&mut set, path, typed_value(schema.as_ref(), path, raw));
            }
            _ => errors.push(format!(
                "--set {entry}: write k=v to set an argument, +k=v to add one, ~k to remove one"
            )),
        }
    }
    overrides.extend(req.overrides.iter().cloned());
    if !errors.is_empty() {
        return Err(ArmErrors::new(errors));
    }

    let mut arm = ArmSpec::new(name, &req.hypothesis, author, ParentRef::new(&from))
        .with_tags(req.tags.clone())
        .with_created(rfc3339(created_unix))
        .with_control(req.control)
        .with_set(set)
        .with_overrides(overrides)
        .with_seeds(req.seeds.clone());
    if let Some(source) = &req.script {
        let mut chain = vec![name.to_string()];
        let parent = parent::resolve(reg, ctx, &from, &mut chain).ok();
        match scaffold_script(ctx, source, parent.as_ref()) {
            Ok(script) => arm.script = Some(script),
            Err(e) => return Err(ArmErrors::new(vec![e])),
        }
    }
    let opts = ResolveOptions::new()
        .with_control(req.control)
        .with_revive(req.revive.clone())
        .with_resolve_uris(req.resolve_uris)
        .with_offline(offline);
    let resolved = resolve_with(
        reg,
        ctx,
        &arm,
        &opts,
        &mut Vec::new(),
        Identity::User,
        target_fn,
    )?;
    // The file records what the parent was, so a later check can tell it
    // moved.
    arm.parent = resolved.parent.clone();
    let text = arm_text(&arm).map_err(|e| ArmErrors::new(vec![e]))?;
    let parsed = spec::parse_arm(&text, name)
        .map_err(|e| ArmErrors::new(vec![format!("the arm file would not read back: {e}")]))?;
    let mut problems = spec::check_arm(&parsed, &ctx.spec);
    if parsed != arm {
        problems.push(format!(
            "the arm file would not read back as written; this is a bug. The file:\n{text}"
        ));
    }
    if !problems.is_empty() {
        return Err(ArmErrors::new(problems));
    }
    Ok(Draft {
        arm,
        text,
        file,
        resolved,
    })
}

/// The author when none is named: `$BLUT_AGENT_ID` as an agent acting for
/// the user, else the user.
pub fn default_author() -> Author {
    let user = super::actor::acting_user();
    match std::env::var("BLUT_AGENT_ID")
        .ok()
        .filter(|id| !id.trim().is_empty())
    {
        Some(agent) => Author::new(AuthorKind::Agent, agent).with_on_behalf_of(Some(user)),
        None => Author::new(AuthorKind::User, user),
    }
}

/// `raw` typed for `path`: text for a string argument, else read as an
/// override value is.
fn typed_value(schema: Option<&Value>, path: &str, raw: &str) -> Value {
    use crate::recipes::recipe::{ArgKind, PathStatus, schema_path_status};
    if let Some(schema) = schema
        && let PathStatus::Known { ty } = schema_path_status(schema, path)
        && ty.kind == ArgKind::String
    {
        return Value::String(raw.to_string());
    }
    crate::config::config_to_json(&crate::config::hydra::parse_override_value(raw))
}

/// The `[script]` table of a script arm, from what the scaffold read. Under a
/// script parent only what differs from it is written.
fn scaffold_script(
    ctx: &ArmContext,
    source: &ScriptSource,
    parent: Option<&Parent>,
) -> Result<ArmScript, String> {
    let root = spec::project_root(&ctx.spec, &ctx.dir)?;
    let python = ctx.spec.target.as_ref().and_then(|t| t.python.clone());
    let scaffold = match source {
        ScriptSource::File(file) => super::scaffold::from_script(&root, python.as_deref(), file),
        ScriptSource::Command(argv) => super::scaffold::from_command(&root, argv),
    }
    .map_err(|e| format!("{e:#}"))?;
    let decl = scaffold.decl;
    let model = decl.outputs.values().next();
    let mut script = ArmScript::new()
        .with_run((!decl.run.is_empty()).then(|| decl.run.clone()))
        .with_call(decl.call.clone())
        .with_args(decl.args.clone())
        .with_loader(model.and_then(|m| m.loader.clone()))
        .with_saves(model.and_then(|m| m.from.clone()))
        .with_python(scaffold.python)
        .with_data(decl.data.clone())
        .with_exclude(scaffold.exclude)
        .with_smoke(decl.smoke.clone())
        .with_needs(decl.needs.clone());
    let parent_decl = parent
        .and_then(|p| p.resolved.as_ref())
        .and_then(|r| r.target.as_ref())
        .and_then(|t| t.decl.clone())
        .or_else(|| {
            parent
                .filter(|p| p.is_script())
                .and(ctx.spec.target.as_ref())
                .map(|t| t.decl.clone())
        });
    if let Some(base) = parent_decl {
        let base_model = base.outputs.values().next();
        if script.run.as_ref() == Some(&base.run) {
            script.run = None;
        }
        if script.call == base.call {
            script.call = None;
        }
        script.args.retain(|k, v| base.args.get(k) != Some(v));
        if script.loader == base_model.and_then(|m| m.loader.clone()) {
            script.loader = None;
        }
        if script.saves == base_model.and_then(|m| m.from.clone()) {
            script.saves = None;
        }
        script.data.retain(|d| !base.data.contains(d));
        script.smoke.retain(|k, v| base.smoke.get(k) != Some(v));
        if script.needs == base.needs {
            script.needs = None;
        }
    }
    Ok(script)
}

/// Write `draft`'s file. Of two writers of one name exactly one succeeds.
pub fn write(draft: &Draft) -> anyhow::Result<PathBuf> {
    let file = &draft.file;
    let dir = file.parent().context("an arm file has a folder")?;
    let nested = dir.join(&draft.arm.name).join(NESTED_ARM_FILE);
    if nested.exists() {
        bail!(
            "arm `{}` has a file already, {}",
            draft.arm.name,
            nested.display()
        );
    }
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut out = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(file)
    {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => bail!(
            "arm `{}` has a file already, {}: it was written meanwhile",
            draft.arm.name,
            file.display()
        ),
        Err(e) => return Err(e).with_context(|| format!("create {}", file.display())),
    };
    out.write_all(draft.text.as_bytes())
        .and_then(|()| out.sync_all())
        .with_context(|| format!("write {}", file.display()))?;
    Ok(file.clone())
}

/// The name `rebase` gives arm `arm`: `<arm>-r2`, or the next free `-rN`.
pub fn next_name(ctx: &ArmContext, arm: &str) -> String {
    let (base, from) = match arm.rsplit_once("-r") {
        Some((base, n)) if !base.is_empty() && n.parse::<u32>().is_ok_and(|n| n >= 2) => {
            (base, n.parse::<u32>().unwrap_or(1) + 1)
        }
        _ => (arm, 2),
    };
    let taken: BTreeSet<String> = registered(ctx).into_keys().collect();
    (from..)
        .map(|n| format!("{base}-r{n}"))
        .find(|name| {
            !taken.contains(name)
                && !ctx.dir.join(ARMS_DIR).join(format!("{name}.toml")).exists()
                && !ctx.dir.join(ARMS_DIR).join(name).exists()
        })
        .expect("some name is free")
}

/// Make arm `arm` again from what its parent is now, as `new_name` or
/// [`next_name`]: the same changes, a new file.
pub fn rebase(
    reg: &Registry,
    ctx: &ArmContext,
    arm: &str,
    new_name: Option<&str>,
    created_unix: i64,
    offline: bool,
) -> Result<Draft, ArmErrors> {
    let old = spec::load_arm(&ctx.dir, arm, &ctx.spec)
        .map_err(|e| ArmErrors::new(vec![format!("{e:#}")]))?;
    let name = new_name.map_or_else(|| next_name(ctx, arm), str::to_string);
    if is_reserved_arm_name(&name) {
        return Err(ArmErrors::new(vec![reserved(&name)]));
    }
    let file = ctx.dir.join(ARMS_DIR).join(format!("{name}.toml"));
    if file.exists() || ctx.dir.join(ARMS_DIR).join(&name).exists() {
        return Err(ArmErrors::new(vec![format!(
            "arm `{name}` has a file already"
        )]));
    }
    let mut new = old.clone();
    new.name = name.clone();
    new.created = rfc3339(created_unix);
    new.generator = None;
    new.parent = ParentRef::new(&old.parent.reference);
    let opts = ResolveOptions::new()
        .with_control(old.control)
        .with_offline(offline);
    let resolved = resolve(reg, ctx, &new, &opts)?;
    new.parent = resolved.parent.clone();
    let text = arm_text(&new).map_err(|e| ArmErrors::new(vec![e]))?;
    Ok(Draft {
        arm: new,
        text,
        file,
        resolved,
    })
}

/// `unix` as an RFC 3339 time.
pub(crate) fn rfc3339(unix: i64) -> String {
    jiff::Timestamp::from_second(unix)
        .map(|t| t.to_string())
        .unwrap_or_default()
}

// ── the arm file ────────────────────────────────────────────────────

/// The text of `arm`'s file (`blut.arm/v1`), which `spec::parse_arm` reads
/// back as `arm`.
pub fn arm_text(arm: &ArmSpec) -> Result<String, String> {
    let mut doc = toml::Table::new();
    let text = |s: &str| toml::Value::String(s.to_string());
    doc.insert("schema".into(), text(ARM_SCHEMA));
    doc.insert("name".into(), text(&arm.name));
    doc.insert("hypothesis".into(), text(&arm.hypothesis));
    let mut author = toml::Table::new();
    let kind = match arm.author.kind {
        AuthorKind::Agent => "agent",
        _ => "user",
    };
    author.insert("kind".into(), text(kind));
    author.insert("id".into(), text(&arm.author.id));
    if let Some(on_behalf_of) = &arm.author.on_behalf_of {
        author.insert("on_behalf_of".into(), text(on_behalf_of));
    }
    doc.insert("author".into(), toml::Value::Table(author));
    if !arm.tags.is_empty() {
        doc.insert(
            "tags".into(),
            toml::Value::Array(arm.tags.iter().map(|t| text(t)).collect()),
        );
    }
    if !arm.created.is_empty() {
        doc.insert("created".into(), text(&arm.created));
    }
    if arm.control {
        doc.insert("control".into(), toml::Value::Boolean(true));
    }
    if !arm.overrides.is_empty() {
        doc.insert(
            "overrides".into(),
            toml::Value::Array(arm.overrides.iter().map(|o| text(o)).collect()),
        );
    }
    let p = &arm.parent;
    let mut parent = toml::Table::new();
    parent.insert("reference".into(), text(&p.reference));
    for (key, value) in [
        ("model", &p.model),
        ("job", &p.job),
        ("fingerprint", &p.fingerprint),
    ] {
        if let Some(value) = value {
            parent.insert(key.into(), text(value));
        }
    }
    if let Some(seq) = p.champion_seq {
        let seq =
            i64::try_from(seq).map_err(|_| format!("champion generation {seq} is too large"))?;
        parent.insert("champion_seq".into(), toml::Value::Integer(seq));
    }
    doc.insert("parent".into(), toml::Value::Table(parent));
    match &arm.set {
        Value::Null => {}
        Value::Object(map) if map.is_empty() => {}
        set @ Value::Object(_) => {
            doc.insert("set".into(), json_to_toml(set, "[set]")?);
        }
        other => return Err(format!("[set] is a table, not {other}")),
    }
    if let Some(seeds) = &arm.seeds {
        let mut table = toml::Table::new();
        match seeds {
            SeedSpec::Count(n) => {
                table.insert("count".into(), toml::Value::Integer(i64::from(*n)));
            }
            SeedSpec::List(list) => {
                let list = list
                    .iter()
                    .map(|s| {
                        i64::try_from(*s)
                            .map(toml::Value::Integer)
                            .map_err(|_| format!("seed {s} is above {}", i64::MAX))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                table.insert("list".into(), toml::Value::Array(list));
            }
            _ => return Err("this binary cannot write these seeds".to_string()),
        }
        doc.insert("seeds".into(), toml::Value::Table(table));
    }
    if let Some(generator) = &arm.generator {
        let value = toml::Value::try_from(generator).map_err(|e| format!("[generator]: {e}"))?;
        doc.insert("generator".into(), value);
    }
    if let Some(script) = &arm.script {
        let value = toml::Value::try_from(script).map_err(|e| format!("[script]: {e}"))?;
        doc.insert("script".into(), value);
    }
    toml::to_string(&doc).map_err(|e| format!("write the arm file: {e}"))
}

/// `value` as TOML. TOML has no null: `~k` removes a key instead.
fn json_to_toml(value: &Value, what: &str) -> Result<toml::Value, String> {
    Ok(match value {
        Value::Null => {
            return Err(format!(
                "{what} holds null, which TOML cannot write; remove the key with ~key"
            ));
        }
        Value::Bool(b) => toml::Value::Boolean(*b),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => toml::Value::Integer(i),
            (None, Some(f)) if n.is_f64() => toml::Value::Float(f),
            _ => return Err(format!("{what}: {n} does not fit a TOML integer")),
        },
        Value::String(s) => toml::Value::String(s.clone()),
        Value::Array(items) => toml::Value::Array(
            items
                .iter()
                .map(|v| json_to_toml(v, what))
                .collect::<Result<_, _>>()?,
        ),
        Value::Object(map) => toml::Value::Table(
            map.iter()
                .map(|(k, v)| Ok((k.clone(), json_to_toml(v, &format!("{what} `{k}`"))?)))
                .collect::<Result<_, String>>()?,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_path_makes_tables_on_the_way() {
        let mut v = Value::Null;
        set_path(&mut v, "a.b", json!(1));
        set_path(&mut v, "c", json!("x"));
        assert_eq!(v, json!({"a": {"b": 1}, "c": "x"}));
    }

    #[test]
    fn json_becomes_toml_and_null_is_refused() {
        let ok = json_to_toml(&json!({"a": [1, 2.5], "b": {"c": true}}), "[set]").unwrap();
        let mut expected = toml::Table::new();
        expected.insert(
            "a".into(),
            toml::Value::Array(vec![toml::Value::Integer(1), toml::Value::Float(2.5)]),
        );
        let mut b = toml::Table::new();
        b.insert("c".into(), toml::Value::Boolean(true));
        expected.insert("b".into(), toml::Value::Table(b));
        assert_eq!(ok, toml::Value::Table(expected));
        let error = json_to_toml(&json!({"a": null}), "[set]").unwrap_err();
        assert!(error.contains("~key"), "{error}");
        assert!(json_to_toml(&json!(u64::MAX), "[set]").is_err());
    }

    #[test]
    fn times_are_rfc3339() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
    }
}
