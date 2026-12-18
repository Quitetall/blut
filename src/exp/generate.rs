// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Makes arms with the HPO samplers. Written by package EX-sweep.
//!
//! [`plan`] is `exp arm sweep` without the printing (docs/EXPERIMENTS.md §9
//! "EX-sweep"):
//!
//! 1. A script target, or a script parent, is refused: sweeps over a script's
//!    arguments are not in 0.4.
//! 2. The space: Hydra axes (`--sweep k=a,b`, expanded by
//!    `config::hydra::expand_simple_sweeps`), or a search space
//!    (`--space`/`--param`) and a sampler. Schedulers are refused.
//! 3. Every dimension path is checked against the recipe's schema before
//!    anything is sampled.
//! 4. The cap: every generated arm of the experiment counts against
//!    `[arms].max_generated`, and a sweep that would pass it is refused.
//! 5. The history: the registered arms generated from the same space and the
//!    same parent config, each with the mean of the objective over its scored
//!    seeds.
//! 6. Each draw becomes an arm whose `[set]` is the draw, resolved through
//!    the strict overlay like any arm. A config already tried (an arm, a file,
//!    the parent, this batch) is skipped, and so is a killed or rejected one.
//!
//! Nothing is written until every candidate is resolved; [`write()`] writes
//! the files.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut_types::experiment::{
    ArmFamily, ArmSpec, Author, Direction, ExpRecord, GeneratorRecord, MetricRole, ParentRef,
    ScoredSubject, is_reserved_arm_name, is_valid_arm_name, is_valid_seed,
};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::arms::{self, ArmContext, ArmErrors, Draft, Identity, ResolveOptions};
use super::spec;
use crate::framework::Registry;
use crate::framework::cache::CacheHandle;
use crate::hpo::results::{HpoManifest, TrialOutcome};
use crate::hpo::space::{Dist, Overlay, SearchSpace, TrialResult};
use crate::hpo::surrogate::{GridSampler, MvTpeConfig, MvTpeSampler};
use crate::hpo::{GpConfig, GpSampler, RandomSampler, Sampler, TpeConfig, TpeSampler};
use crate::recipes::recipe::{ArgKind, PathStatus, schema_path_status};

/// The schema tag of what `exp arm sweep --json` prints.
pub const SWEEP_REPORT_SCHEMA: &str = "blut.arm-sweep/v1";
/// The name a generated arm starts with, `sweep-<n>`, unless `--prefix`.
pub const DEFAULT_PREFIX: &str = "sweep";
/// The points per continuous dimension of a grid over a search space.
pub const DEFAULT_GRID_LEVELS: usize = 3;
/// The refusal of a script experiment or a script parent.
pub const SCRIPT_REFUSAL: &str = "sweeps over a script's arguments are not in 0.4";
/// The HPO schedulers, which stop trials rather than propose arms.
pub const SCHEDULERS: &[&str] = &["asha", "median", "percentile", "pbt", "surrogate"];
/// Draws a sampler gets per arm asked for before the sweep settles for
/// fewer new configs.
const DRAWS_PER_ARM: usize = 64;
/// The most points a grid is walked for before it is called endless.
const GRID_WALK_LIMIT: usize = 100_000;

// ── the request ─────────────────────────────────────────────────────

/// A sampler a sweep may use.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Algo {
    /// Every point of the grid, in order.
    Grid,
    /// Independent draws.
    Random,
    /// Tree-structured Parzen estimator, per dimension.
    Tpe,
    /// A Gaussian process with expected improvement.
    Gp,
    /// TPE over whole configurations.
    Mvtpe,
}

impl Algo {
    /// `random`, `grid`, `tpe`, `gp` or `mvtpe`. A scheduler is refused by
    /// name.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim().to_ascii_lowercase();
        match text.as_str() {
            "grid" => Ok(Self::Grid),
            "random" => Ok(Self::Random),
            "tpe" => Ok(Self::Tpe),
            "gp" => Ok(Self::Gp),
            "mvtpe" => Ok(Self::Mvtpe),
            s if SCHEDULERS.contains(&s) => Err(format!(
                "--algo {s} is a scheduler: it stops trials of a running search and \
                 proposes no arms. A sweep takes random, grid, tpe, gp or mvtpe"
            )),
            other => Err(format!(
                "--algo {other} is not a sampler: random, grid, tpe, gp or mvtpe"
            )),
        }
    }

    /// Its name, as a [`GeneratorRecord`] holds it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Random => "random",
            Self::Tpe => "tpe",
            Self::Gp => "gp",
            Self::Mvtpe => "mvtpe",
        }
    }

    /// Whether it reads the history.
    pub fn uses_history(self) -> bool {
        matches!(self, Self::Tpe | Self::Gp | Self::Mvtpe)
    }
}

/// Where a sweep's configs come from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum SweepSource {
    /// Hydra axes, `k=a,b` or `k=range(0,4)`: every combination, in order.
    Axes(Vec<String>),
    /// A search space and the sampler that draws from it.
    Space {
        /// The space.
        space: SearchSpace,
        /// The sampler.
        algo: Algo,
        /// Grid points per continuous dimension.
        levels: usize,
    },
}

/// What `exp arm sweep` was asked for.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SweepRequest {
    /// Why the arms should be better. Every arm gets it.
    pub hypothesis: String,
    /// The space.
    pub source: SweepSource,
    /// How many arms: a sampler's default is 1; a grid's is every new point.
    pub n: Option<u32>,
    /// The seed the sampler's seed is derived from.
    pub seed: u64,
    /// The metric the history scores; the experiment's first target when
    /// `None`.
    pub objective: Option<String>,
    /// The names, `<prefix>-<n>`; [`DEFAULT_PREFIX`] when `None`.
    pub prefix: Option<String>,
    /// What the arms start from; `@champion` when `None`.
    pub from: Option<String>,
    /// Who makes them; the acting user when `None`.
    pub author: Option<Author>,
}

impl SweepRequest {
    /// Arms from `source`, each better because of `hypothesis`.
    pub fn new(hypothesis: impl Into<String>, source: SweepSource) -> Self {
        Self {
            hypothesis: hypothesis.into(),
            source,
            n: None,
            seed: 0,
            objective: None,
            prefix: None,
            from: None,
            author: None,
        }
    }
}

macro_rules! sweep_builders {
    ($($name:ident($field:ident: $ty:ty)),* $(,)?) => {
        impl SweepRequest {
            $(
                #[doc = concat!("See [`SweepRequest::", stringify!($field), "`].")]
                pub fn $name(mut self, $field: $ty) -> Self {
                    self.$field = $field;
                    self
                }
            )*
        }
    };
}

sweep_builders!(
    with_n(n: Option<u32>),
    with_seed(seed: u64),
    with_objective(objective: Option<String>),
    with_prefix(prefix: Option<String>),
    with_from(from: Option<String>),
    with_author(author: Option<Author>),
);

// ── the result ──────────────────────────────────────────────────────

/// A draw that made no arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Skipped {
    /// What it would have set.
    pub set: Value,
    /// Its config fingerprint.
    pub fingerprint: String,
    /// Why: `duplicate` or `killed`.
    pub reason: String,
    /// The arm (or parent) whose config it is.
    pub of: String,
}

/// A sweep, resolved, before its files are written.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Sweep {
    /// The new arms.
    pub drafts: Vec<Draft>,
    /// Draws that made no arm.
    pub skipped: Vec<Skipped>,
    /// The sampler.
    pub algo: &'static str,
    /// SHA-256 of the space.
    pub space_sha: String,
    /// The sampler's seed.
    pub seed: u64,
    /// The batch's id.
    pub batch_id: String,
    /// The parent's config fingerprint, which the history shares.
    pub parent_fingerprint: Option<String>,
    /// The metric the history scores.
    pub objective: String,
    /// The arms the sampler learned from.
    pub history: Vec<String>,
    /// Digest of what it learned.
    pub history_digest: String,
    /// Generated arms of the experiment before this sweep.
    pub generated_before: u32,
    /// `[arms].max_generated`.
    pub max_generated: u32,
    /// The family size a generated arm is tested at.
    pub family_size: u32,
    /// `alpha / max_looks / family_size`.
    pub effective_alpha: f64,
    /// What to tell the user.
    pub warnings: Vec<String>,
}

impl Sweep {
    /// What `exp arm sweep --json` prints. Files are named relative to the
    /// spec directory `dir`.
    pub fn report(&self, dir: &Path, written: bool) -> Value {
        let arms: Vec<Value> = self
            .drafts
            .iter()
            .map(|d| {
                let file = d.file.strip_prefix(dir).unwrap_or(&d.file);
                json!({
                    "arm": d.arm.name,
                    "file": file.to_string_lossy().replace('\\', "/"),
                    "fingerprint": d.resolved.fingerprint,
                    "set": d.arm.set,
                })
            })
            .collect();
        json!({
            "schema": SWEEP_REPORT_SCHEMA,
            "written": written,
            "algo": self.algo,
            "space_sha": self.space_sha,
            "seed": self.seed,
            "batch_id": self.batch_id,
            "parent_fingerprint": self.parent_fingerprint,
            "objective": self.objective,
            "history": self.history,
            "history_digest": self.history_digest,
            "generated_before": self.generated_before,
            "max_generated": self.max_generated,
            "family_size": self.family_size,
            "effective_alpha": self.effective_alpha,
            "arms": arms,
            "skipped": self.skipped,
            "warnings": self.warnings,
        })
    }
}

// ── the sweep ───────────────────────────────────────────────────────

/// Resolve the arms of `req` against `ctx`, writing nothing. `created_unix`
/// is the time the files record. With `offline`, nothing is frozen (a dry
/// run). The error lists every problem.
pub fn plan(
    reg: &Registry,
    ctx: &ArmContext,
    req: &SweepRequest,
    created_unix: i64,
    offline: bool,
) -> Result<Sweep, ArmErrors> {
    let fail = |e: String| ArmErrors::new(vec![e]);
    // 1. Scripts.
    if ctx.spec.target.is_some() {
        return Err(fail(format!(
            "experiment `{}` trains a script: {SCRIPT_REFUSAL}",
            ctx.spec.name
        )));
    }
    if !is_valid_seed(req.seed) {
        return Err(fail(format!("--seed {} is above {}", req.seed, i64::MAX)));
    }
    let prefix = req.prefix.as_deref().unwrap_or(DEFAULT_PREFIX);
    let first = format!("{prefix}-1");
    if is_reserved_arm_name(&first) || !is_valid_arm_name(&first) {
        return Err(fail(format!(
            "--prefix {prefix} cannot start an arm name: a lower-case letter or digit, then \
             a-z, 0-9 and -, and not `champion`"
        )));
    }
    let Some(def) = reg.find(&ctx.spec.recipe) else {
        return Err(fail(arms::missing_recipe(&ctx.spec.recipe)));
    };
    let schema = (def.args_schema_fn)();

    // 2. The space, and the configs of a grid over axes.
    let (space, algo, axes) = match &req.source {
        SweepSource::Axes(axes) => {
            let (space, combos) = axes_space(&schema, axes).map_err(ArmErrors::new)?;
            (space, Algo::Grid, Some(combos))
        }
        SweepSource::Space { space, algo, .. } => {
            space.validate().map_err(fail)?;
            (space.clone(), *algo, None)
        }
    };

    // 3. Every dimension path, before any sampling.
    let paths = check_paths(ctx, &schema, &space);
    if !paths.is_empty() {
        return Err(ArmErrors::new(paths));
    }

    // The objective and its direction.
    let (objective, maximize) = objective(ctx, req.objective.as_deref()).map_err(fail)?;

    // The parent, through an arm that changes nothing.
    let author = req.author.clone().unwrap_or_else(arms::default_author);
    let from = req.from.clone().unwrap_or_else(|| "@champion".to_string());
    let opts = ResolveOptions::new()
        .with_control(true)
        .with_offline(offline);
    let probe = ArmSpec::new(
        &first,
        &req.hypothesis,
        author.clone(),
        ParentRef::new(&from),
    );
    let probe = arms::resolve_inner(reg, ctx, &probe, &opts, &mut Vec::new(), Identity::Parent)?;
    if probe.target.is_some() {
        return Err(fail(format!("parent {from} is a script: {SCRIPT_REFUSAL}")));
    }
    let parent_fp = probe.parent.fingerprint.clone();

    // 4. The cap.
    let known = Known::read(reg, ctx, &opts);
    let generated = u32::try_from(known.generated.len()).unwrap_or(u32::MAX);
    let cap = ctx.spec.arms.max_generated;
    let remaining = cap.saturating_sub(generated);
    if remaining == 0 {
        return Err(fail(format!(
            "experiment `{}` has {generated} generated arms and [arms] max_generated is {cap}: \
             no sweep may make more",
            ctx.spec.name
        )));
    }
    let wanted = match (req.n, algo) {
        (Some(0), _) => return Err(fail("--n 0 makes nothing".to_string())),
        (Some(n), _) => Some(n),
        (None, Algo::Grid) => None,
        (None, _) => Some(1),
    };
    if let Some(n) = wanted
        && n > remaining
    {
        return Err(fail(cap_refusal(ctx, n, generated, cap)));
    }

    // 5. The history and the seed.
    let space_sha = arms::sha256_hex(&CacheHandle::canonical_json_bytes(
        &serde_json::to_value(&space).unwrap_or(Value::Null),
    ));
    let history = history(ctx, &space, &space_sha, parent_fp.as_deref(), &objective);
    let history_digest = arms::sha256_hex(&CacheHandle::canonical_json_bytes(&Value::Array(
        history
            .iter()
            .map(|(arm, t)| json!([arm, overlay_value(&t.overlay), t.objective]))
            .collect(),
    )));
    let seed = derive_seed(req.seed, &space_sha, generated);
    let batch_id =
        arms::sha256_hex(format!("{}\n{space_sha}\n{seed}\n{generated}", ctx.spec.name).as_bytes())
            [..16]
            .to_string();
    let results: Vec<TrialResult> = history.iter().map(|(_, t)| t.clone()).collect();

    // 6. Draw, resolve and filter.
    let mut draws = Draws::new(&req.source, algo, axes, seed, maximize, wanted);
    let mut names = Names::new(ctx, &known, prefix);
    let mut seen = known.configs.clone();
    if let Some(fp) = &parent_fp {
        seen.entry(fp.clone())
            .or_insert_with(|| format!("parent {from}"));
    }
    let mut drafts: Vec<Draft> = Vec::new();
    let mut skipped = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let created = arms::rfc3339(created_unix);
    while wanted.is_none_or(|n| drafts.len() < n as usize) {
        let Some(overlay) = draws.next(&space, &results) else {
            break;
        };
        let mut set = Value::Null;
        for (path, value) in &overlay {
            arms::set_path(&mut set, path, value.clone());
        }
        let name = names.peek();
        let arm = ArmSpec::new(
            &name,
            &req.hypothesis,
            author.clone(),
            ParentRef::new(&from),
        )
        .with_created(created.clone())
        .with_set(set.clone());
        let resolved =
            match arms::resolve_inner(reg, ctx, &arm, &opts, &mut Vec::new(), Identity::Parent) {
                Ok(resolved) => resolved,
                Err(errors) => {
                    failures.extend(errors.errors);
                    continue;
                }
            };
        let fp = resolved.fingerprint.clone();
        let (reason, of) = match (known.killed.get(&fp), seen.get(&fp)) {
            (Some(by), _) => ("killed", by.clone()),
            (None, Some(by)) => ("duplicate", by.clone()),
            (None, None) => ("", String::new()),
        };
        if !reason.is_empty() {
            skipped.push(Skipped {
                set,
                fingerprint: fp,
                reason: reason.to_string(),
                of,
            });
            continue;
        }
        if wanted.is_none() && drafts.len() as u32 >= remaining {
            // A grid with more new points than the cap allows.
            let n = drafts.len() as u32 + 1 + draws.left_hint();
            return Err(fail(cap_refusal(ctx, n, generated, cap)));
        }
        seen.insert(fp, name.clone());
        names.take();
        let mut arm = arm;
        arm.parent = resolved.parent.clone();
        drafts.push(Draft {
            file: ctx.dir.join("arms").join(format!("{name}.toml")),
            text: String::new(),
            arm,
            resolved,
        });
    }

    let mut warnings = Vec::new();
    failures.sort();
    failures.dedup();
    if drafts.is_empty() && !failures.is_empty() {
        return Err(ArmErrors::new(failures));
    }
    if !failures.is_empty() {
        warnings.push(format!(
            "{} draw(s) did not resolve and made no arm: {}",
            failures.len(),
            failures.join("; ")
        ));
    }
    if let Some(n) = wanted
        && drafts.len() < n as usize
    {
        warnings.push(format!(
            "{} found {} new config(s) of the {n} asked for; the others it drew were tried \
             already",
            algo.name(),
            drafts.len(),
        ));
    }
    if algo.uses_history() && history.is_empty() {
        warnings.push(format!(
            "{} has no scored arms of this space and parent to learn from; it draws at random \
             until it has a few",
            algo.name()
        ));
    }

    // The generator records, now that the batch size is known.
    let batch_size = drafts.len() as u32;
    for (index, draft) in drafts.iter_mut().enumerate() {
        let record = GeneratorRecord::new(
            algo.name(),
            &space_sha,
            seed,
            &batch_id,
            index as u32,
            batch_size,
        )
        .with_history_digest(history_digest.clone());
        draft.arm.generator = Some(record);
        draft.text = finished_text(ctx, &draft.arm)?;
    }

    let stats = &ctx.spec.metrics.stats;
    let family_size = if stats.generated_family == ArmFamily::Cap {
        cap
    } else {
        1
    };
    let effective_alpha =
        stats.alpha / f64::from(stats.max_looks.max(1)) / f64::from(family_size.max(1));
    Ok(Sweep {
        drafts,
        skipped,
        algo: algo.name(),
        space_sha,
        seed,
        batch_id,
        parent_fingerprint: parent_fp,
        objective,
        history: history.into_iter().map(|(arm, _)| arm).collect(),
        history_digest,
        generated_before: generated,
        max_generated: cap,
        family_size,
        effective_alpha,
        warnings,
    })
}

/// Write the files of `sweep`'s arms, in order. Of two writers of one name
/// exactly one succeeds.
pub fn write(sweep: &Sweep) -> anyhow::Result<Vec<PathBuf>> {
    sweep.drafts.iter().map(arms::write).collect()
}

fn cap_refusal(ctx: &ArmContext, n: u32, generated: u32, cap: u32) -> String {
    format!(
        "{n} more generated arm(s) would pass [arms] max_generated = {cap} of experiment `{}`, \
         which has {generated} already ({} left)",
        ctx.spec.name,
        cap.saturating_sub(generated)
    )
}

/// The file text of `arm`, checked to read back as itself.
fn finished_text(ctx: &ArmContext, arm: &ArmSpec) -> Result<String, ArmErrors> {
    let text = arms::arm_text(arm).map_err(|e| ArmErrors::new(vec![e]))?;
    let parsed = spec::parse_arm(&text, &arm.name)
        .map_err(|e| ArmErrors::new(vec![format!("the arm file would not read back: {e}")]))?;
    let mut problems = spec::check_arm(&parsed, &ctx.spec);
    if &parsed != arm {
        problems.push(format!(
            "the arm file would not read back as written; this is a bug. The file:\n{text}"
        ));
    }
    if problems.is_empty() {
        Ok(text)
    } else {
        Err(ArmErrors::new(problems))
    }
}

/// The sampler's seed: `seed`, the space and how many arms were generated
/// before, hashed, at most `i64::MAX`.
pub fn derive_seed(seed: u64, space_sha: &str, generated_before: u32) -> u64 {
    let hex = arms::sha256_hex(format!("{seed}\n{space_sha}\n{generated_before}").as_bytes());
    u64::from_str_radix(&hex[..16], 16).unwrap_or(0) & (i64::MAX as u64)
}

// ── the space ───────────────────────────────────────────────────────

/// The space of Hydra axes, one choice per axis, and every combination of
/// them in `expand_simple_sweeps`'s order.
fn axes_space(schema: &Value, axes: &[String]) -> Result<(SearchSpace, Vec<Overlay>), Vec<String>> {
    let mut errors = Vec::new();
    let mut space = SearchSpace::default();
    if axes.is_empty() {
        errors.push("a sweep needs --sweep k=a,b, or --space or --param".to_string());
    }
    for axis in axes {
        let key = match axis.split_once('=') {
            Some((key, _)) if !key.trim().is_empty() && !key.starts_with(['+', '~']) => {
                key.trim().to_string()
            }
            _ => {
                errors.push(format!(
                    "--sweep {axis}: an axis is k=a,b,… or k=range(start,stop[,step])"
                ));
                continue;
            }
        };
        if space.dims.contains_key(&key) {
            errors.push(format!("--sweep names `{key}` twice"));
            continue;
        }
        let choices: Vec<Value> = crate::config::hydra::expand_simple_sweeps(&[axis.as_str()])
            .into_iter()
            .flatten()
            .filter_map(|entry| {
                entry
                    .split_once('=')
                    .map(|(_, raw)| typed(schema, &key, raw))
            })
            .collect();
        space.dims.insert(key, Dist::Choice { choices });
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let refs: Vec<&str> = axes.iter().map(String::as_str).collect();
    let combos = crate::config::hydra::expand_simple_sweeps(&refs)
        .into_iter()
        .map(|combo| {
            combo
                .iter()
                .filter_map(|entry| entry.split_once('='))
                .map(|(key, raw)| (key.trim().to_string(), typed(schema, key.trim(), raw)))
                .collect()
        })
        .collect();
    Ok((space, combos))
}

/// `raw` typed for `path`: text for a string argument, else read as an
/// override value is.
fn typed(schema: &Value, path: &str, raw: &str) -> Value {
    if let PathStatus::Known { ty } = schema_path_status(schema, path)
        && ty.kind == ArgKind::String
    {
        return Value::String(raw.to_string());
    }
    crate::config::config_to_json(&crate::config::hydra::parse_override_value(raw))
}

/// Every problem with the space's dimension paths: unknown to the schema,
/// open when the experiment does not allow it, or a key the trial owns.
fn check_paths(ctx: &ArmContext, schema: &Value, space: &SearchSpace) -> Vec<String> {
    let trial = &ctx.spec.trial;
    let per_trial = trial.per_trial();
    let mut errors = Vec::new();
    for path in space.dim_paths() {
        let under = |key: &str| path == key || path.starts_with(&format!("{key}."));
        if per_trial.iter().any(|k| under(k)) {
            errors.push(format!(
                "dimension `{path}` is set by each trial ([trial]); a sweep cannot vary it"
            ));
            continue;
        }
        if trial.fixed.keys().any(|k| under(k)) || trial.locked.iter().any(|k| under(k)) {
            errors.push(format!(
                "dimension `{path}` is fixed or locked by the experiment's [trial]"
            ));
            continue;
        }
        match schema_path_status(schema, path) {
            PathStatus::Known { .. } => {}
            PathStatus::Unknown {
                suggestion,
                accepted,
            } => {
                let hint = match suggestion {
                    Some(near) => format!("; did you mean `{near}`?"),
                    None if !accepted.is_empty() => {
                        format!("; it accepts {}", accepted.join(", "))
                    }
                    None => String::new(),
                };
                errors.push(format!(
                    "dimension `{path}` is not an argument of recipe `{}`{hint}",
                    ctx.spec.recipe
                ));
            }
            PathStatus::Open if ctx.spec.arms.allow_open_paths => {}
            PathStatus::Open => errors.push(format!(
                "the recipe's schema cannot check dimension `{path}`; [arms] allow_open_paths = \
                 true allows it"
            )),
        }
    }
    errors
}

/// The objective's name and whether larger is better.
fn objective(ctx: &ArmContext, name: Option<&str>) -> Result<(String, bool), String> {
    let metrics = &ctx.spec.metrics.metrics;
    let policy = match name {
        Some(name) => metrics.iter().find(|m| m.metric == name),
        None => metrics.iter().find(|m| m.role == MetricRole::Target),
    };
    match policy {
        Some(p) => Ok((p.metric.clone(), p.direction == Direction::Maximize)),
        None => {
            let names: Vec<&str> = metrics.iter().map(|m| m.metric.as_str()).collect();
            Err(match name {
                Some(name) => format!(
                    "--objective {name} is not a metric of experiment `{}`: {}",
                    ctx.spec.name,
                    names.join(", ")
                ),
                None => format!("experiment `{}` has no target metric", ctx.spec.name),
            })
        }
    }
}

// ── what the experiment has ─────────────────────────────────────────

/// The arms an experiment has, as a sweep sees them.
struct Known {
    /// Every name, registered or a file.
    names: BTreeSet<String>,
    /// The generated ones.
    generated: BTreeSet<String>,
    /// Config fingerprint → an arm with it.
    configs: BTreeMap<String, String>,
    /// Config fingerprint → the killed or rejected arm with it.
    killed: BTreeMap<String, String>,
}

impl Known {
    fn read(reg: &Registry, ctx: &ArmContext, opts: &ResolveOptions) -> Self {
        let mut known = Self {
            names: BTreeSet::new(),
            generated: BTreeSet::new(),
            configs: BTreeMap::new(),
            killed: BTreeMap::new(),
        };
        for record in records(ctx) {
            if let ExpRecord::ArmCreated(a) = record {
                known.names.insert(a.arm.clone());
                if a.generator.is_some() {
                    known.generated.insert(a.arm.clone());
                }
                known
                    .configs
                    .entry(a.config_fingerprint.clone())
                    .or_insert_with(|| a.arm.clone());
            }
        }
        for name in known.names.clone() {
            if matches!(arms::state_name(ctx, &name), "killed" | "rejected") {
                for a in arms::revisions(ctx, &name) {
                    known
                        .killed
                        .insert(a.config_fingerprint.clone(), name.clone());
                }
            }
        }
        for name in spec::arm_paths(&ctx.dir).unwrap_or_default().into_keys() {
            known.names.insert(name.clone());
            let Ok(arm) = spec::load_arm(&ctx.dir, &name, &ctx.spec) else {
                continue;
            };
            if arm.generator.is_some() {
                known.generated.insert(name.clone());
            }
            if let Ok(resolved) =
                arms::resolve_inner(reg, ctx, &arm, opts, &mut Vec::new(), Identity::Parent)
            {
                known.configs.entry(resolved.fingerprint).or_insert(name);
            }
        }
        known
    }
}

/// The records of `ctx`'s experiment.
fn records(ctx: &ArmContext) -> impl Iterator<Item = &ExpRecord> {
    ctx.read
        .records
        .iter()
        .filter(|r| r.tenant() == ctx.tenant && r.experiment() == Some(ctx.spec.name.as_str()))
}

/// The registered arms generated from `space_sha` on the parent config
/// `parent_fp`, by name, each as the values of the space's paths in its
/// arguments and the mean of `objective` over its scored seeds. Arms with no
/// scored seed are left out.
fn history(
    ctx: &ArmContext,
    space: &SearchSpace,
    space_sha: &str,
    parent_fp: Option<&str>,
    objective: &str,
) -> Vec<(String, TrialResult)> {
    let Some(parent_fp) = parent_fp else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (name, arm) in arms::registered(ctx) {
        let same_space = arm
            .generator
            .as_ref()
            .is_some_and(|g| g.space_sha == space_sha);
        if !same_space || arm.parent.fingerprint.as_deref() != Some(parent_fp) {
            continue;
        }
        let mut by_seed: BTreeMap<u64, f64> = BTreeMap::new();
        for record in records(ctx) {
            let ExpRecord::ScorecardRecorded(s) = record else {
                continue;
            };
            let ScoredSubject::Trial {
                arm: a,
                seed,
                config_fingerprint,
                ..
            } = &s.scorecard.subject
            else {
                continue;
            };
            if *a != name || *config_fingerprint != arm.config_fingerprint {
                continue;
            }
            if let Some(value) = s
                .scorecard
                .metrics
                .get(objective)
                .and_then(|m| m.value)
                .filter(|v| v.is_finite())
            {
                by_seed.insert(*seed, value);
            }
        }
        if by_seed.is_empty() {
            continue;
        }
        let mean = by_seed.values().sum::<f64>() / by_seed.len() as f64;
        let overlay: Option<Overlay> = space
            .dim_paths()
            .into_iter()
            .map(|path| get_path(&arm.resolved.args, path).map(|v| (path.to_string(), v.clone())))
            .collect();
        if let Some(overlay) = overlay {
            out.push((
                name,
                TrialResult {
                    overlay,
                    objective: mean,
                },
            ));
        }
    }
    out
}

/// The value at dotted `path` of `root`.
fn get_path<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(root, |node, key| node.get(key))
}

fn overlay_value(overlay: &Overlay) -> Value {
    Value::Object(
        overlay
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<Map<String, Value>>(),
    )
}

// ── drawing ─────────────────────────────────────────────────────────

/// Where the next config comes from.
enum Draws {
    /// The combinations of the axes, in order.
    List(std::vec::IntoIter<Overlay>),
    /// A grid over a space: stops when it comes round again.
    Grid {
        sampler: GridSampler,
        first: Option<Overlay>,
        walked: usize,
    },
    /// A sampler with a budget of draws.
    Sampler {
        sampler: Box<dyn Sampler>,
        left: usize,
    },
}

impl Draws {
    fn new(
        source: &SweepSource,
        algo: Algo,
        axes: Option<Vec<Overlay>>,
        seed: u64,
        maximize: bool,
        wanted: Option<u32>,
    ) -> Self {
        if let Some(list) = axes {
            return Self::List(list.into_iter());
        }
        let levels = match source {
            SweepSource::Space { levels, .. } => *levels,
            SweepSource::Axes(_) => DEFAULT_GRID_LEVELS,
        };
        let sampler: Box<dyn Sampler> = match algo {
            Algo::Grid => {
                return Self::Grid {
                    sampler: GridSampler::new(levels),
                    first: None,
                    walked: 0,
                };
            }
            Algo::Random => Box::new(RandomSampler::new(seed)),
            Algo::Tpe => Box::new(TpeSampler::new(
                TpeConfig {
                    maximize,
                    ..TpeConfig::default()
                },
                seed,
            )),
            Algo::Gp => {
                let mut gp = GpSampler::new(GpConfig::default(), seed);
                gp.maximize = maximize;
                Box::new(gp)
            }
            Algo::Mvtpe => Box::new(MvTpeSampler::new(
                MvTpeConfig {
                    maximize,
                    ..MvTpeConfig::default()
                },
                seed,
            )),
        };
        let n = wanted.unwrap_or(1) as usize;
        Self::Sampler {
            sampler,
            left: n.saturating_mul(DRAWS_PER_ARM),
        }
    }

    fn next(&mut self, space: &SearchSpace, history: &[TrialResult]) -> Option<Overlay> {
        match self {
            Self::List(list) => list.next(),
            Self::Grid {
                sampler,
                first,
                walked,
            } => {
                if *walked >= GRID_WALK_LIMIT {
                    return None;
                }
                let point = sampler.ask(space, history);
                *walked += 1;
                match first {
                    Some(f) if *f == point => None,
                    Some(_) => Some(point),
                    None => {
                        *first = Some(point.clone());
                        Some(point)
                    }
                }
            }
            Self::Sampler { sampler, left } => {
                if *left == 0 {
                    return None;
                }
                *left -= 1;
                Some(sampler.ask(space, history))
            }
        }
    }

    /// How many configs are left at least, for a refusal's count.
    fn left_hint(&self) -> u32 {
        match self {
            Self::List(list) => u32::try_from(list.len()).unwrap_or(u32::MAX),
            _ => 0,
        }
    }
}

/// The names `<prefix>-<n>`, continuing after the highest taken.
struct Names<'a> {
    prefix: &'a str,
    next: u64,
    taken: &'a BTreeSet<String>,
    dir: PathBuf,
}

impl<'a> Names<'a> {
    fn new(ctx: &ArmContext, known: &'a Known, prefix: &'a str) -> Self {
        let next = known
            .names
            .iter()
            .filter_map(|name| {
                name.strip_prefix(prefix)?
                    .strip_prefix('-')?
                    .parse::<u64>()
                    .ok()
            })
            .max()
            .map_or(1, |n| n + 1);
        Self {
            prefix,
            next,
            taken: &known.names,
            dir: ctx.dir.join("arms"),
        }
    }

    /// The next free name, without taking it.
    fn peek(&mut self) -> String {
        loop {
            let name = format!("{}-{}", self.prefix, self.next);
            let free = !self.taken.contains(&name)
                && !self.dir.join(format!("{name}.toml")).exists()
                && !self.dir.join(&name).exists();
            if free {
                return name;
            }
            self.next += 1;
        }
    }

    fn take(&mut self) {
        self.next += 1;
    }
}

// ── import ──────────────────────────────────────────────────────────

/// What `exp arm import` was asked for.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ImportRequest {
    /// The arm.
    pub arm: String,
    /// Why it should be better.
    pub hypothesis: String,
    /// The HPO job.
    pub job: String,
    /// Its trial; the best completed one when `None`.
    pub trial: Option<u32>,
    /// What it starts from; `@champion` when `None`.
    pub from: Option<String>,
    /// Who makes it; the acting user when `None`.
    pub author: Option<Author>,
}

impl ImportRequest {
    /// Arm `arm` from a trial of HPO job `job`.
    pub fn new(
        arm: impl Into<String>,
        hypothesis: impl Into<String>,
        job: impl Into<String>,
    ) -> Self {
        Self {
            arm: arm.into(),
            hypothesis: hypothesis.into(),
            job: job.into(),
            trial: None,
            from: None,
            author: None,
        }
    }
}

macro_rules! import_builders {
    ($($name:ident($field:ident: $ty:ty)),* $(,)?) => {
        impl ImportRequest {
            $(
                #[doc = concat!("See [`ImportRequest::", stringify!($field), "`].")]
                pub fn $name(mut self, $field: $ty) -> Self {
                    self.$field = $field;
                    self
                }
            )*
        }
    };
}

import_builders!(
    with_trial(trial: Option<u32>),
    with_from(from: Option<String>),
    with_author(author: Option<Author>),
);

/// The arm that sets what trial `req.trial` of the HPO job with `manifest`
/// and leaderboard `board` sampled, on top of its parent. It is checked like
/// `exp arm new`'s, and is not a generated arm: an HPO job's trials are not
/// in the experiment's family. Nothing is written.
pub fn import(
    reg: &Registry,
    ctx: &ArmContext,
    req: &ImportRequest,
    manifest: &HpoManifest,
    board: &[TrialOutcome],
    created_unix: i64,
    offline: bool,
) -> Result<Draft, ArmErrors> {
    let fail = |e: String| ArmErrors::new(vec![e]);
    if ctx.spec.target.is_some() {
        return Err(fail(format!(
            "experiment `{}` trains a script: {SCRIPT_REFUSAL}",
            ctx.spec.name
        )));
    }
    if manifest.recipe != ctx.spec.recipe {
        return Err(fail(format!(
            "HPO job {} searched recipe `{}`, and experiment `{}` trains `{}`",
            req.job, manifest.recipe, ctx.spec.name, ctx.spec.recipe
        )));
    }
    let name = req.arm.as_str();
    if is_reserved_arm_name(name) {
        return Err(fail(arms::reserved(name)));
    }
    let file = ctx.dir.join("arms").join(format!("{name}.toml"));
    if file.exists() || ctx.dir.join("arms").join(name).exists() {
        return Err(fail(format!("arm `{name}` has a file already")));
    }
    if !arms::revisions(ctx, name).is_empty() {
        return Err(fail(format!(
            "arm `{name}` is registered already, without a file here; choose another name"
        )));
    }
    let outcome = match req.trial {
        Some(id) => board
            .iter()
            .find(|o| o.trial_id == id)
            .ok_or_else(|| fail(format!("HPO job {} has no trial {id}", req.job)))?,
        None => board
            .iter()
            .find(|o| o.objective.is_some() && o.status == "done")
            .ok_or_else(|| {
                fail(format!(
                    "HPO job {} has no completed trial with a {}; name one as {}:<trial>",
                    req.job, manifest.metric, req.job
                ))
            })?,
    };
    let mut set = Value::Null;
    for (path, value) in &outcome.overlay {
        arms::set_path(&mut set, path, value.clone());
    }
    let author = req.author.clone().unwrap_or_else(arms::default_author);
    let from = req.from.clone().unwrap_or_else(|| "@champion".to_string());
    let mut arm = ArmSpec::new(name, &req.hypothesis, author, ParentRef::new(&from))
        .with_created(arms::rfc3339(created_unix))
        .with_tags(vec![format!("hpo-{}-{}", req.job, outcome.trial_id)])
        .with_set(set);
    let opts = ResolveOptions::new().with_offline(offline);
    let resolved = arms::resolve_inner(reg, ctx, &arm, &opts, &mut Vec::new(), Identity::User)?;
    arm.parent = resolved.parent.clone();
    let text = finished_text(ctx, &arm)?;
    Ok(Draft {
        arm,
        text,
        file,
        resolved,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedulers_are_refused_by_name() {
        for s in SCHEDULERS {
            let e = Algo::parse(s).unwrap_err();
            assert!(e.contains("scheduler"), "{s}: {e}");
        }
        for (s, a) in [
            ("grid", Algo::Grid),
            ("random", Algo::Random),
            ("TPE", Algo::Tpe),
            ("gp", Algo::Gp),
            ("mvtpe", Algo::Mvtpe),
        ] {
            assert_eq!(Algo::parse(s), Ok(a));
            assert_eq!(Algo::parse(a.name()), Ok(a));
        }
        assert!(Algo::parse("bayes").unwrap_err().contains("not a sampler"));
    }

    #[test]
    fn the_seed_depends_on_each_input_and_fits_an_i64() {
        let a = derive_seed(7, "s", 0);
        assert_eq!(a, derive_seed(7, "s", 0));
        assert_ne!(a, derive_seed(8, "s", 0));
        assert_ne!(a, derive_seed(7, "t", 0));
        assert_ne!(a, derive_seed(7, "s", 1));
        for n in 0..64 {
            assert!(derive_seed(n, "s", 3) <= i64::MAX as u64);
        }
    }

    #[test]
    fn axes_expand_to_their_product_typed_by_the_schema() {
        let schema = json!({
            "type": "object",
            "properties": {"lr": {"type": "number"}, "opt": {"type": "string"}},
        });
        let (space, combos) = axes_space(
            &schema,
            &["lr=0.1,0.2".to_string(), "opt=1,adam".to_string()],
        )
        .unwrap();
        assert_eq!(space.dim_paths(), ["lr", "opt"]);
        assert_eq!(combos.len(), 4);
        assert_eq!(
            combos[0],
            vec![
                ("lr".to_string(), json!(0.1)),
                ("opt".to_string(), json!("1"))
            ]
        );
        assert!(axes_space(&schema, &["~lr".to_string()]).is_err());
        assert!(axes_space(&schema, &[]).is_err());
    }
}
