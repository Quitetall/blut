// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading `experiment.toml`: the serde mirrors of its tables and the checks
//! that turn them into an [`ExperimentSpec`].

use super::*;

// ── experiment.toml: the mirrors ────────────────────────────────────

/// Every top-level key of `experiment.toml`.
const EXPERIMENT_KEYS: &[&str] = &[
    "schema",
    "name",
    "tenant",
    "description",
    "class",
    "project",
    "priority",
    "comparability",
    "max_parallel",
    "target",
    "preflight",
    "trial",
    "seeds",
    "suite",
    "metric",
    "stats",
    "policy",
    "budget",
    "arms",
    "use",
    "retry",
    "early_stop",
    "track",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetFile {
    kind: String,
    model: Option<String>,
    recipe: Option<String>,
    model_stage: Option<String>,
    run: Option<toml::Value>,
    call: Option<String>,
    args: Option<toml::Value>,
    python: Option<String>,
    lock: Option<String>,
    data: Option<Vec<String>>,
    loader: Option<String>,
    saves: Option<String>,
    smoke: Option<toml::Table>,
    env_pass: Option<Vec<String>>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    root: Option<String>,
}

impl TargetFile {
    /// The keys of a script target that are set.
    fn script_keys(&self) -> Vec<&'static str> {
        set_keys(&[
            ("run", self.run.is_some()),
            ("call", self.call.is_some()),
            ("args", self.args.is_some()),
            ("python", self.python.is_some()),
            ("lock", self.lock.is_some()),
            ("data", self.data.is_some()),
            ("loader", self.loader.is_some()),
            ("saves", self.saves.is_some()),
            ("smoke", self.smoke.is_some()),
            ("env_pass", self.env_pass.is_some()),
            ("include", self.include.is_some()),
            ("exclude", self.exclude.is_some()),
            ("root", self.root.is_some()),
        ])
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreflightFile {
    enabled: Option<bool>,
    run_secs: Option<u32>,
    smoke_steps: Option<u32>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrialFile {
    seed_arg: Option<String>,
    run_arg: Option<String>,
    fixed: Option<toml::Table>,
    locked: Option<Vec<String>>,
    needs: Option<String>,
    timeout: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedsFile {
    list: Option<Vec<toml::Value>>,
    per_arm: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteFile {
    name: Option<String>,
    recipe: Option<String>,
    model_arg: Option<String>,
    args: Option<toml::Table>,
    datasets: Option<Vec<String>>,
    rescore_champion: Option<RescoreChampion>,
    score: Option<String>,
    files: Option<Vec<String>>,
    data: Option<Vec<String>>,
    loader: Option<String>,
    python: Option<String>,
    needs: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricFile {
    metric: String,
    source: Option<String>,
    direction: String,
    role: MetricRole,
    min_effect: Option<f64>,
    margin: Option<f64>,
    unit: Option<String>,
    requires: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StatsFile {
    alpha: Option<f64>,
    guardrail_alpha: Option<f64>,
    power: Option<f64>,
    resamples: Option<u32>,
    rng_seed: Option<u64>,
    target_rule: Option<TargetRule>,
    max_looks: Option<u32>,
    level: Option<StatsLevel>,
    replication: Option<Replication>,
    generated_family: Option<ArmFamily>,
    min_units_shifted: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyFile {
    promotion: Option<PromotionPolicy>,
    approval: Option<ApprovalRule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetFile {
    gpu_hours: Option<toml::Value>,
    wall: Option<toml::Value>,
    usd: Option<f64>,
    timeout_factor: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmsFile {
    max_generated: Option<u32>,
    allow_open_paths: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UseFile {
    allow_unverified: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetryFile {
    attempts: Option<u32>,
    on: Option<Vec<RetryCause>>,
    exit_codes: Option<Vec<i32>>,
    backoff: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EarlyStopFile {
    metric: String,
    rule: String,
    budget_key: Option<String>,
    grace: Option<u64>,
    invariant_keys: Option<Vec<String>>,
    margin: Option<f64>,
    patience: Option<u32>,
    p: Option<f64>,
    min: Option<u64>,
    max: Option<u64>,
    eta: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrackFile {
    project: Option<String>,
    group: Option<String>,
    tags: Option<Vec<String>>,
    mirror: Option<Vec<String>>,
}

// ── experiment.toml: reading ────────────────────────────────────────

/// The keys and tables of `experiment.toml`, each read on its own so that an
/// error in one does not hide those of another.
#[derive(Default)]
struct ExperimentParts {
    schema: Option<Spanned>,
    name: Option<String>,
    tenant: Option<String>,
    description: Option<String>,
    class: Option<String>,
    project: Option<String>,
    priority: Option<i64>,
    comparability: Option<Vec<String>>,
    max_parallel: Option<u32>,
    target: Option<(TargetFile, usize)>,
    preflight: Option<PreflightFile>,
    trial: Option<TrialFile>,
    seeds: Option<SeedsFile>,
    suite: Option<(SuiteFile, usize)>,
    metrics: Vec<MetricFile>,
    stats: Option<StatsFile>,
    policy: Option<PolicyFile>,
    budget: Option<BudgetFile>,
    arms: Option<ArmsFile>,
    use_policy: Option<UseFile>,
    retry: Option<RetryFile>,
    early_stop: Option<EarlyStopFile>,
    track: Option<TrackFile>,
}

/// Read the text of an `experiment.toml`. The error lists everything that is
/// wrong with the text on its own; [`validate`] checks the rest.
///
/// A script target gets the recipe `node`, the model stage
/// `exp-<experiment>.train` and the trial key `seed`. `[target] model`
/// defaults to the experiment's name.
pub fn parse_experiment(text: &str) -> Result<ExperimentSpec, SpecErrors> {
    let (mut reader, doc) = Reader::open(text).map_err(|errors| SpecErrors::new("", errors))?;
    let mut parts = ExperimentParts::default();
    for (key, value) in doc {
        match key.as_str() {
            "schema" => parts.schema = Some(value),
            "name" => parts.name = reader.read("`name`", value),
            "tenant" => parts.tenant = reader.read("`tenant`", value),
            "description" => parts.description = reader.read("`description`", value),
            "class" => parts.class = reader.read("`class`", value),
            "project" => parts.project = reader.read("`project`", value),
            "priority" => parts.priority = reader.read("`priority`", value),
            "comparability" => parts.comparability = reader.read("`comparability`", value),
            "max_parallel" => parts.max_parallel = reader.read("`max_parallel`", value),
            "target" => {
                let line = reader.line(&value);
                parts.target = reader.read("[target]", value).map(|target| (target, line));
            }
            "preflight" => parts.preflight = reader.read("[preflight]", value),
            "trial" => parts.trial = reader.read("[trial]", value),
            "seeds" => parts.seeds = reader.read("[seeds]", value),
            "suite" => {
                let line = reader.line(&value);
                parts.suite = reader.read("[suite]", value).map(|suite| (suite, line));
            }
            "metric" => read_metric_tables(&mut reader, value, &mut parts.metrics),
            "stats" => parts.stats = reader.read("[stats]", value),
            "policy" => parts.policy = reader.read("[policy]", value),
            "budget" => parts.budget = reader.read("[budget]", value),
            "arms" => parts.arms = reader.read("[arms]", value),
            "use" => parts.use_policy = reader.read("[use]", value),
            "retry" => parts.retry = reader.read("[retry]", value),
            "early_stop" => parts.early_stop = reader.read("[early_stop]", value),
            "track" => parts.track = reader.read("[track]", value),
            _ => reader.unknown(&key, &value, EXPERIMENT_KEYS),
        }
    }
    let schema = parts.schema.take();
    reader.schema(schema, EXPERIMENT_SCHEMA);
    let spec = build_experiment(&mut reader, parts);
    match spec {
        Some(spec) if reader.errors.is_empty() => Ok(spec),
        _ => Err(SpecErrors::new("", reader.errors)),
    }
}

fn read_metric_tables(reader: &mut Reader<'_>, value: Spanned, metrics: &mut Vec<MetricFile>) {
    let line = reader.line(&value);
    match value.into_inner() {
        toml::Value::Array(items) => {
            for (i, item) in items.into_iter().enumerate() {
                match MetricFile::deserialize(item) {
                    Ok(metric) => metrics.push(metric),
                    Err(error) => reader.error(format!(
                        "[[metric]] #{} (from line {line}): {}",
                        i + 1,
                        error.message().trim()
                    )),
                }
            }
        }
        other => reader.error(format!(
            "`metric` (line {line}) is a list of tables, written [[metric]], not {}",
            other.type_str()
        )),
    }
}

/// The experiment the parts declare, or `None` when a part it needs is
/// missing. Every error goes to `reader`.
fn build_experiment(reader: &mut Reader<'_>, parts: ExperimentParts) -> Option<ExperimentSpec> {
    if parts.name.is_none() {
        reader.error("`name` is missing: write name = \"<experiment>\"");
    }
    let name = parts.name.clone().unwrap_or_default();
    let target = match parts.target {
        Some((target, line)) => read_target(reader, target, line, &name),
        None => {
            reader.error("[target] is missing: write kind = \"recipe\" or kind = \"script\"");
            None
        }
    };
    let trial = read_trial(reader, parts.trial.unwrap_or_default(), target.as_ref());
    let suite = match parts.suite {
        Some((suite, line)) => read_suite(reader, suite, line),
        None => {
            reader.error("[suite] is missing: write one of name, recipe or score");
            None
        }
    };
    let metrics = read_metrics(reader, parts.metrics, parts.stats);
    let seeds = parts
        .seeds
        .map(|seeds| read_seeds(reader, seeds))
        .unwrap_or_default();
    let budget = parts.budget.map(|budget| read_budget(reader, budget));
    let class = parts
        .class
        .and_then(|class| match class.parse::<QueueClass>() {
            Ok(class) => Some(class),
            Err(error) => {
                reader.error(format!("class = \"{class}\": {error}"));
                None
            }
        });
    let priority = parts
        .priority
        .and_then(|priority| match i8::try_from(priority) {
            Ok(priority) => Some(priority),
            Err(_) => {
                reader.error(format!(
                    "priority = {priority} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"
                ));
                None
            }
        });
    let early_stop = parts
        .early_stop
        .and_then(|early_stop| read_early_stop(reader, early_stop));
    let retry = parts.retry.map(|retry| read_retry(reader, retry));

    let (trial, needs, timeout_secs) = trial;
    let (target, suite) = (target?, suite?);
    let mut spec = ExperimentSpec::new(
        name,
        target.recipe,
        target.model,
        target.model_stage,
        trial,
        suite,
        metrics,
    )
    .with_needs(needs)
    .with_timeout_secs(timeout_secs)
    .with_seeds(seeds)
    .with_class(class)
    .with_project(parts.project)
    .with_priority(priority)
    .with_max_parallel(parts.max_parallel)
    .with_early_stop(early_stop)
    .with_target(target.script)
    .with_tenant(parts.tenant.unwrap_or_default())
    .with_description(parts.description);
    if let Some(comparability) = parts.comparability {
        spec.comparability = comparability;
    }
    if let Some(budget) = budget {
        spec.budget = budget;
    }
    if let Some(policy) = parts.policy {
        if let Some(promotion) = policy.promotion {
            spec.promotion = promotion;
        }
        if let Some(approval) = policy.approval {
            spec.approval = approval;
        }
    }
    if let Some(retry) = retry {
        spec.retry = retry;
    }
    if let Some(arms) = parts.arms {
        let mut rules = ArmRules::new();
        if let Some(max_generated) = arms.max_generated {
            rules.max_generated = max_generated;
        }
        if let Some(allow) = arms.allow_open_paths {
            rules.allow_open_paths = allow;
        }
        spec.arms = rules;
    }
    if let Some(allow) = parts
        .use_policy
        .and_then(|use_policy| use_policy.allow_unverified)
    {
        spec.use_policy = UsePolicy::new().with_allow_unverified(allow);
    }
    if let Some(track) = parts.track {
        spec.track = TrackHints::new()
            .with_project(track.project)
            .with_group(track.group)
            .with_tags(track.tags.unwrap_or_default())
            .with_mirror(track.mirror.unwrap_or_default());
    }
    if let Some(preflight) = parts.preflight {
        let mut read = PreflightSpec::new();
        if let Some(enabled) = preflight.enabled {
            read.enabled = enabled;
        }
        if let Some(run_secs) = preflight.run_secs {
            read.run_secs = run_secs;
        }
        if let Some(smoke_steps) = preflight.smoke_steps {
            read.smoke_steps = smoke_steps;
        }
        spec.preflight = read;
    }
    Some(spec)
}

/// What `[target]` declares.
struct TargetRead {
    recipe: String,
    model: String,
    model_stage: String,
    script: Option<ScriptTarget>,
}

fn read_target(
    reader: &mut Reader<'_>,
    target: TargetFile,
    line: usize,
    exp: &str,
) -> Option<TargetRead> {
    let model = target.model.clone().unwrap_or_else(|| exp.to_string());
    match target.kind.as_str() {
        "recipe" => {
            for key in target.script_keys() {
                reader.error(format!(
                    "[target] (line {line}) `{key}` belongs to kind = \"script\", not \"recipe\""
                ));
            }
            if target.recipe.is_none() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"recipe\" needs `recipe`, the recipe that \
                     trains"
                ));
            }
            if target.model_stage.is_none() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"recipe\" needs `model_stage`, the stage whose \
                     output is the model; `blut exp init` fills it from the cookbook"
                ));
            }
            Some(TargetRead {
                recipe: target.recipe?,
                model,
                model_stage: target.model_stage?,
                script: None,
            })
        }
        "script" => {
            if target.recipe.is_some() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"script\" takes no `recipe`: a script runs as \
                     the recipe `{NODE_RECIPE}`"
                ));
            }
            if target.model_stage.is_some() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"script\" takes no `model_stage`: the model is \
                     the output of `{}`",
                    script_model_stage(exp)
                ));
            }
            let script = read_script_target(reader, target, line, exp);
            Some(TargetRead {
                recipe: NODE_RECIPE.to_string(),
                model,
                model_stage: script_model_stage(exp),
                script: Some(script),
            })
        }
        other => {
            reader.error(format!(
                "[target] (line {line}) kind = \"{other}\" is not a target kind; write \"recipe\" \
                 or \"script\""
            ));
            None
        }
    }
}

/// `exp-<experiment>.train`: the model stage of a script target.
pub fn script_model_stage(exp: &str) -> String {
    node_ref(&format!("{SCRIPT_COOKBOOK_PREFIX}{exp}"), SCRIPT_NODE_ID)
}

fn read_script_target(
    reader: &mut Reader<'_>,
    target: TargetFile,
    line: usize,
    exp: &str,
) -> ScriptTarget {
    let what = format!("[target] (line {line})");
    let run = reader
        .keep_opt(target.run, |run| run_list(run, &what))
        .flatten()
        .unwrap_or_default();
    let args = read_args(reader, target.args.as_ref(), "[target.args]");
    let smoke = read_smoke(reader, target.smoke.as_ref(), &what);
    let model = OutputDecl::new(format!("{SCRIPT_COOKBOOK_PREFIX}{exp}.{MODEL_OUTPUT}"))
        .with_path(target.saves.is_none().then(|| ".".to_string()))
        .with_from(target.saves)
        .with_loader(target.loader);
    let mut decl = match target.call {
        Some(call) => NodeDecl::calling(SCRIPT_NODE_ID, call),
        None => NodeDecl::running(SCRIPT_NODE_ID, Vec::new()),
    };
    decl.run = run;
    let decl = decl
        .with_args(args)
        .with_outputs(BTreeMap::from([(MODEL_OUTPUT.to_string(), model)]))
        .with_env_pass(target.env_pass.unwrap_or_default())
        .with_data(target.data.unwrap_or_default())
        .with_smoke(smoke);
    ScriptTarget::new(decl)
        .with_python(target.python)
        .with_lock(target.lock)
        .with_root(target.root)
        .with_include(target.include.unwrap_or_default())
        .with_exclude(target.exclude.unwrap_or_default())
}

/// An `args` table, read by the cookbook manifest's reader.
pub(super) fn read_args(
    reader: &mut Reader<'_>,
    args: Option<&toml::Value>,
    what: &str,
) -> BTreeMap<String, ArgDecl> {
    match args.map(parse_args_table).transpose() {
        Ok(args) => args.unwrap_or_default(),
        Err(errors) => {
            for error in errors {
                reader.error(format!("{what}: {error}"));
            }
            BTreeMap::new()
        }
    }
}

/// A `smoke` table: arguments that make a program finish in seconds.
pub(super) fn read_smoke(
    reader: &mut Reader<'_>,
    smoke: Option<&toml::Table>,
    what: &str,
) -> BTreeMap<String, Value> {
    let read = reader.keep_opt(smoke, |smoke| {
        table_to_json(smoke).map_err(|error| format!("{what} `smoke`: {error}"))
    });
    read.flatten().unwrap_or_default().into_iter().collect()
}

/// The trial keys, the training needs and the timeout.
type TrialRead = (TrialKeys, Option<ResourceNeeds>, Option<u64>);

fn read_trial(reader: &mut Reader<'_>, trial: TrialFile, target: Option<&TargetRead>) -> TrialRead {
    let script = target.is_some_and(|target| target.script.is_some());
    if script {
        for key in set_keys(&[
            ("seed_arg", trial.seed_arg.is_some()),
            ("run_arg", trial.run_arg.is_some()),
        ]) {
            reader.error(format!(
                "[trial] `{key}` is for a recipe; a script takes its seed as {{seed}} in `run`"
            ));
        }
    } else if target.is_some() && trial.seed_arg.is_none() {
        reader.error(
            "[trial] `seed_arg` is missing: the dotted path of the recipe argument that takes \
             the seed",
        );
    }
    let fixed = reader.keep_opt(trial.fixed.as_ref(), |fixed| {
        table_to_json(fixed).map_err(|error| format!("[trial] `fixed`: {error}"))
    });
    let needs = reader.keep_opt(trial.needs.as_deref(), |needs| {
        parse_needs(needs, "[trial] needs")
    });
    let timeout = reader.keep_opt(trial.timeout.as_ref(), |timeout| {
        duration_secs(timeout, "[trial] timeout")
    });
    let (seed_arg, run_arg) = if script {
        (SCRIPT_SEED_ARG.to_string(), None)
    } else {
        (trial.seed_arg.unwrap_or_default(), trial.run_arg)
    };
    let keys = TrialKeys::new(seed_arg)
        .with_run_arg(run_arg)
        .with_fixed(
            fixed
                .flatten()
                .unwrap_or_default()
                .into_iter()
                .collect::<BTreeMap<_, _>>(),
        )
        .with_locked(trial.locked.unwrap_or_default());
    (keys, needs.flatten(), timeout.flatten())
}

fn read_suite(reader: &mut Reader<'_>, suite: SuiteFile, line: usize) -> Option<SuiteSpec> {
    let what = format!("[suite] (line {line})");
    let forms = set_keys(&[
        ("name", suite.name.is_some()),
        ("recipe", suite.recipe.is_some()),
        ("score", suite.score.is_some()),
    ]);
    let form = match forms.as_slice() {
        [form] => *form,
        [] => {
            reader.error(format!(
                "{what} names no suite: write one of name, recipe or score"
            ));
            return None;
        }
        several => {
            reader.error(format!(
                "{what} sets {}: a suite is exactly one of name, recipe or score",
                several.join(" and ")
            ));
            return None;
        }
    };
    let allowed: &[&str] = match form {
        "name" => &[],
        "recipe" => &["model_arg", "args", "datasets"],
        _ => &["files", "data", "loader", "python", "args", "needs"],
    };
    for key in set_keys(&[
        ("model_arg", suite.model_arg.is_some()),
        ("args", suite.args.is_some()),
        ("datasets", suite.datasets.is_some()),
        ("files", suite.files.is_some()),
        ("data", suite.data.is_some()),
        ("loader", suite.loader.is_some()),
        ("python", suite.python.is_some()),
        ("needs", suite.needs.is_some()),
    ]) {
        if !allowed.contains(&key) {
            reader.error(format!(
                "{what} `{key}` does not apply to a suite by {form}"
            ));
        }
    }
    let args = reader.keep_opt(suite.args.as_ref(), |args| {
        table_to_json(args).map_err(|error| format!("{what} `args`: {error}"))
    });
    let needs = reader.keep_opt(suite.needs.as_deref(), |needs| {
        parse_needs(needs, "[suite] needs")
    });
    let base = if let Some(name) = suite.name {
        SuiteSpec::named(name)
    } else if let Some(recipe) = suite.recipe {
        SuiteSpec::from_recipe(recipe, suite.model_arg.unwrap_or_default())
    } else {
        SuiteSpec::from_score(suite.score.unwrap_or_default())
    };
    Some(
        base.with_args(args.flatten().map_or(Value::Null, Value::Object))
            .with_datasets(suite.datasets.unwrap_or_default())
            .with_rescore_champion(suite.rescore_champion.unwrap_or_default())
            .with_files(suite.files.unwrap_or_default())
            .with_data(suite.data.unwrap_or_default())
            .with_loader(suite.loader)
            .with_python(suite.python)
            .with_needs(needs.flatten()),
    )
}

fn read_metrics(
    reader: &mut Reader<'_>,
    metrics: Vec<MetricFile>,
    stats: Option<StatsFile>,
) -> MetricSet {
    let mut policies = Vec::new();
    for metric in metrics {
        let Some(direction) = Direction::parse(&metric.direction) else {
            reader.error(format!(
                "[[metric]] `{}`: direction = \"{}\" is not a direction; write \"maximize\" or \
                 \"minimize\"",
                metric.metric, metric.direction
            ));
            continue;
        };
        policies.push(
            MetricPolicy::new(metric.metric, direction, metric.role)
                .with_source(metric.source)
                .with_min_effect(metric.min_effect)
                .with_margin(metric.margin)
                .with_unit(metric.unit)
                .with_requires(metric.requires.unwrap_or_default()),
        );
    }
    let mut policy = StatsPolicy::new();
    if let Some(stats) = stats {
        macro_rules! take {
            ($($field:ident),*) => {$(
                if let Some(value) = stats.$field {
                    policy.$field = value;
                }
            )*};
        }
        take!(
            alpha,
            guardrail_alpha,
            power,
            resamples,
            rng_seed,
            target_rule,
            max_looks,
            level,
            replication,
            generated_family,
            min_units_shifted
        );
    }
    MetricSet::new(policies).with_stats(policy)
}

fn read_seeds(reader: &mut Reader<'_>, seeds: SeedsFile) -> SeedPolicy {
    let list = reader
        .keep_opt(seeds.list, |list| seed_list(list, "[seeds] list"))
        .flatten()
        .unwrap_or_default();
    SeedPolicy::new(list).with_per_arm(seeds.per_arm)
}

fn read_budget(reader: &mut Reader<'_>, budget: BudgetFile) -> BudgetSpec {
    let mut spec = BudgetSpec::new();
    match budget.gpu_hours {
        Some(toml::Value::String(text)) if text == "unlimited" => {}
        Some(toml::Value::Integer(n)) => spec.gpu_hours = Some(n as f64),
        Some(toml::Value::Float(x)) => spec.gpu_hours = Some(x),
        Some(other) => reader.error(format!(
            "[budget] gpu_hours is a number of hours or \"unlimited\", not {other}"
        )),
        None => {}
    }
    spec.wall_secs = reader
        .keep_opt(budget.wall.as_ref(), |wall| {
            duration_secs(wall, "[budget] wall")
        })
        .flatten();
    if let Some(usd) = budget.usd {
        if usd.is_finite() && usd >= 0.0 {
            spec.usd_micros = Some((usd * 1e6).round() as u64);
        } else {
            reader.error(format!(
                "[budget] usd = {usd} is not an amount of US dollars"
            ));
        }
    }
    if let Some(factor) = budget.timeout_factor {
        spec.timeout_factor = factor;
    }
    spec
}

fn read_retry(reader: &mut Reader<'_>, retry: RetryFile) -> RetrySpec {
    let mut spec = RetrySpec::new();
    if let Some(attempts) = retry.attempts {
        spec.attempts = attempts;
    }
    if let Some(on) = retry.on {
        spec.on = on;
    }
    if let Some(exit_codes) = retry.exit_codes {
        spec.exit_codes = exit_codes;
    }
    if let Some(Some(secs)) = reader.keep_opt(retry.backoff.as_ref(), |backoff| {
        duration_secs(backoff, "[retry] backoff")
    }) {
        spec.backoff_secs = secs;
    }
    spec
}

fn read_early_stop(reader: &mut Reader<'_>, stop: EarlyStopFile) -> Option<EarlyStopSpec> {
    let (rule, takes): (Option<StopRule>, &[&str]) = match stop.rule.as_str() {
        "margin" => (
            stop.margin
                .zip(stop.patience)
                .map(|(margin, patience)| StopRule::Margin { margin, patience }),
            &["margin", "patience"][..],
        ),
        "percentile" => (stop.p.map(|p| StopRule::Percentile { p }), &["p"][..]),
        "asha" => (
            match (stop.min, stop.max, stop.eta) {
                (Some(min), Some(max), Some(eta)) => Some(StopRule::Asha { min, max, eta }),
                _ => None,
            },
            &["min", "max", "eta"][..],
        ),
        other => {
            reader.error(format!(
                "[early_stop] rule = \"{other}\" is not a rule; write \"margin\", \"percentile\" \
                 or \"asha\""
            ));
            return None;
        }
    };
    let mut ok = true;
    for key in set_keys(&[
        ("margin", stop.margin.is_some()),
        ("patience", stop.patience.is_some()),
        ("p", stop.p.is_some()),
        ("min", stop.min.is_some()),
        ("max", stop.max.is_some()),
        ("eta", stop.eta.is_some()),
    ]) {
        if !takes.contains(&key) {
            reader.error(format!(
                "[early_stop] `{key}` does not apply to rule = \"{}\"",
                stop.rule
            ));
            ok = false;
        }
    }
    let Some(rule) = rule else {
        reader.error(format!(
            "[early_stop] rule = \"{}\" needs {}",
            stop.rule,
            takes.join(", ")
        ));
        return None;
    };
    let mut spec = EarlyStopSpec::new(stop.metric, rule)
        .with_grace(stop.grace.unwrap_or_default())
        .with_invariant_keys(stop.invariant_keys.unwrap_or_default());
    if let Some(budget_key) = stop.budget_key {
        spec.budget_key = budget_key;
    }
    ok.then_some(spec)
}
