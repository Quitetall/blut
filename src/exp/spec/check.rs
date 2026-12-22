// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Validating a spec against this binary's cookbooks.

use super::*;

// ── validation ──────────────────────────────────────────────────────

/// Check `spec`, whose `experiment.toml` is in `dir`, against this binary's
/// cookbooks. Every error is collected.
pub fn validate(spec: &ExperimentSpec, dir: &Path, reg: &Catalog) -> Checked {
    let mut checked = Checked::default();
    check_names_and_seeds(spec, &mut checked.errors);
    match &spec.target {
        None => check_recipe_target(spec, reg, &mut checked),
        Some(target) => {
            for finding in validate_node(&target.decl, DeclSite::Experiment) {
                let fix = finding
                    .fix
                    .as_deref()
                    .map(|fix| format!(" ({fix})"))
                    .unwrap_or_default();
                let line = format!("[target]: {}{fix}", finding.title);
                match finding.level {
                    FindingLevel::Error => checked.errors.push(line),
                    _ => checked.warnings.push(line),
                }
            }
            if let Err(error) = project_root(spec, dir) {
                checked.errors.push(error);
            }
        }
    }
    check_metrics(spec, &mut checked.errors);
    check_suite(spec, reg, &mut checked.errors);
    check_policies(spec, &mut checked.errors);
    checked
}

fn check_names_and_seeds(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    if !is_valid_exp_name(&spec.name) {
        errors.push(format!(
            "name = \"{}\" is not valid: 1 to 64 of A-Z, a-z, 0-9, _ and -",
            spec.name
        ));
    }
    if Tenant::parse(&spec.tenant).is_none() {
        errors.push(format!(
            "tenant = \"{}\" is not valid: project[/domain], of A-Z, a-z, 0-9, _, . and -",
            spec.tenant
        ));
    }
    let model_ok = !spec.model.is_empty()
        && spec
            .model
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if !model_ok {
        errors.push(format!(
            "model = \"{}\" is not a model name: one or more of A-Z, a-z, 0-9, _, . and -",
            spec.model
        ));
    }
    errors.extend(seed_errors(&spec.seeds.list, "[seeds] list"));
    match spec.seeds.per_arm {
        Some(0) => errors.push("[seeds] per_arm is 0; it is at least 1".to_string()),
        Some(per_arm) if per_arm as usize > spec.seeds.list.len() => errors.push(format!(
            "[seeds] per_arm = {per_arm} is more than the {} listed seeds",
            spec.seeds.list.len()
        )),
        _ => {}
    }
}

/// Seeds above `i64::MAX`, and seeds listed twice.
pub(super) fn seed_errors(seeds: &[u64], what: &str) -> Vec<String> {
    let mut errors = Vec::new();
    let mut seen = BTreeSet::new();
    for seed in seeds {
        if !is_valid_seed(*seed) {
            errors.push(format!("{what}: seed {seed} is above {}", i64::MAX));
        }
        if !seen.insert(*seed) {
            errors.push(format!("{what}: seed {seed} is listed twice"));
        }
    }
    errors
}

/// Compile `def` with `args`.
pub(super) fn compile(def: &RecipeDef, args: Value) -> Result<CompiledPlan, String> {
    (def.compile_fn)(args).map_err(|error| error.to_string())
}

/// The stage of each node of `plan`, in order.
fn stage_names(plan: &CompiledPlan) -> Vec<&'static str> {
    plan.nodes.iter().map(|node| node.stage.name()).collect()
}

/// Compile the training recipe `def` as `exp init` and a trial start from:
/// with its default arguments, else with the cookbook's prefill.
fn compile_target(def: &RecipeDef, reg: &Catalog) -> Result<CompiledPlan, String> {
    compile(def, json!({})).or_else(|_| {
        let prefill: Value =
            serde_json::from_str(&reg.prefill_args(def.name)).unwrap_or_else(|_| json!({}));
        compile(def, prefill)
    })
}

/// The stages of the training recipe `recipe`, in plan order, each once: what
/// `model_stage` may name.
pub fn recipe_stages(recipe: &str, reg: &Catalog) -> anyhow::Result<Vec<String>> {
    let def = reg
        .find(recipe)
        .ok_or_else(|| anyhow!("recipe `{recipe}` is not in this binary's cookbooks"))?;
    let plan = compile_target(def, reg).map_err(|error| {
        anyhow!(
            "recipe `{recipe}` does not compile with its default arguments or its prefill: {error}"
        )
    })?;
    Ok(unique(stage_names(&plan)))
}

/// `names` without repeats, in order.
fn unique(names: Vec<&str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(*name))
        .map(str::to_string)
        .collect()
}

/// A dotted `path` that the args schema of `recipe` says it does not have, in
/// words. `None` when the schema knows the path or leaves it open.
fn unknown_path(schema: &Value, path: &str, recipe: &str) -> Option<String> {
    match schema_path_status(schema, path) {
        PathStatus::Unknown { suggestion, .. } => {
            let hint = suggestion
                .map(|close| format!("; did you mean `{close}`?"))
                .unwrap_or_default();
            Some(format!(
                "`{path}` is not an argument of recipe `{recipe}`{hint}"
            ))
        }
        _ => None,
    }
}

fn check_recipe_target(spec: &ExperimentSpec, reg: &Catalog, checked: &mut Checked) {
    let Some(def) = reg.find(&spec.recipe) else {
        checked.errors.push(format!(
            "[target] recipe `{}` is not in this binary's cookbooks",
            spec.recipe
        ));
        return;
    };
    match compile_target(def, reg) {
        Err(error) => checked.errors.push(format!(
            "[target] recipe `{}` does not compile with its default arguments or its prefill: \
             {error}",
            spec.recipe
        )),
        Ok(plan) => {
            let stages = stage_names(&plan);
            let count = stages
                .iter()
                .filter(|stage| **stage == spec.model_stage)
                .count();
            if count == 0 {
                checked.errors.push(format!(
                    "[target] model_stage = \"{}\" is not a stage of recipe `{}`; its stages are {}",
                    spec.model_stage,
                    spec.recipe,
                    unique(stages).join(", ")
                ));
            } else if count > 1 {
                checked.warnings.push(format!(
                    "[target] stage `{}` appears {count} times in recipe `{}`",
                    spec.model_stage, spec.recipe
                ));
            }
        }
    }
    let schema = (def.args_schema_fn)();
    let trial = &spec.trial;
    if trial.seed_arg.trim().is_empty() {
        checked.errors.push("[trial] seed_arg is empty".to_string());
    }
    let paths = std::iter::once(("seed_arg", trial.seed_arg.as_str()))
        .chain(trial.run_arg.as_deref().map(|run| ("run_arg", run)))
        .chain(trial.fixed.keys().map(|path| ("fixed", path.as_str())))
        .chain(trial.locked.iter().map(|path| ("locked", path.as_str())));
    for (key, path) in paths {
        if path.trim().is_empty() {
            continue;
        }
        if let Some(problem) = unknown_path(&schema, path, &spec.recipe) {
            checked.errors.push(format!("[trial] {key}: {problem}"));
        }
    }
}

fn check_metrics(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    let metrics = &spec.metrics.metrics;
    let mut names = BTreeSet::new();
    for metric in metrics {
        let name = &metric.metric;
        if name.trim().is_empty() {
            errors.push("[[metric]] has an empty name".to_string());
        } else if !names.insert(name.as_str()) {
            errors.push(format!("[[metric]] `{name}` is declared twice"));
        }
        if metric
            .source
            .as_deref()
            .is_some_and(|source| source.trim().is_empty())
        {
            errors.push(format!("[[metric]] `{name}` has an empty source"));
        }
        match metric.role {
            MetricRole::Target => {
                match metric.min_effect {
                    None => errors.push(format!(
                        "[[metric]] `{name}` is a target without min_effect, the smallest gain \
                         worth having"
                    )),
                    Some(effect) if !(effect.is_finite() && effect >= 0.0) => errors.push(format!(
                        "[[metric]] `{name}`: min_effect = {effect} is below 0"
                    )),
                    Some(_) => {}
                }
                if metric.margin.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is a target; margin is for guardrails"
                    ));
                }
            }
            MetricRole::Guardrail => {
                match metric.margin {
                    Some(margin) if margin.is_finite() && margin > 0.0 => {}
                    Some(margin) => errors.push(format!(
                        "[[metric]] `{name}`: a guardrail's margin is above 0, not {margin}"
                    )),
                    None => errors.push(format!(
                        "[[metric]] `{name}` is a guardrail without margin, how much worse is \
                         still acceptable (above 0)"
                    )),
                }
                if metric.min_effect.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is a guardrail; min_effect is for targets"
                    ));
                }
            }
            _ => {
                if metric.min_effect.is_some() || metric.margin.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is reported only; min_effect and margin are for \
                         targets and guardrails"
                    ));
                }
            }
        }
    }
    if !metrics
        .iter()
        .any(|metric| metric.role == MetricRole::Target)
    {
        errors.push(
            "no [[metric]] is a target: declare at least one with role = \"target\"".to_string(),
        );
    }
    let stats = &spec.metrics.stats;
    for (key, value) in [
        ("alpha", stats.alpha),
        ("guardrail_alpha", stats.guardrail_alpha),
        ("power", stats.power),
    ] {
        if !(value > 0.0 && value < 1.0) {
            errors.push(format!("[stats] {key} = {value} is not between 0 and 1"));
        }
    }
    if stats.resamples < 99 {
        errors.push(format!(
            "[stats] resamples = {} is below 99",
            stats.resamples
        ));
    }
    if stats.max_looks < 1 {
        errors.push("[stats] max_looks is 0; it is at least 1".to_string());
    }
    if stats.min_units_shifted < 10 {
        errors.push(format!(
            "[stats] min_units_shifted = {} is below 10",
            stats.min_units_shifted
        ));
    }
}

fn check_suite(spec: &ExperimentSpec, reg: &Catalog, errors: &mut Vec<String>) {
    let suite = &spec.suite;
    if let Some(name) = &suite.name {
        match reg.suite(name) {
            None => {
                let offered: Vec<String> = reg
                    .eval_suites()
                    .into_iter()
                    .map(|suite| suite.name)
                    .collect();
                let offered = if offered.is_empty() {
                    "none".to_string()
                } else {
                    offered.join(", ")
                };
                errors.push(format!(
                    "[suite] name = \"{name}\" is not a suite of this binary's cookbooks; they \
                     offer: {offered}"
                ));
            }
            Some(def) => {
                if let Some(recipe) = &def.suite.recipe {
                    check_suite_recipe(recipe, &def.suite, reg, &format!("suite `{name}`"), errors);
                }
            }
        }
    }
    if let Some(recipe) = &suite.recipe {
        check_suite_recipe(recipe, suite, reg, "[suite]", errors);
    }
    for (key, entry) in [("score", &suite.score), ("loader", &suite.loader)] {
        if let Some(entry) = entry
            && !is_entry(entry)
        {
            errors.push(format!(
                "[suite] {key} = \"{entry}\" is not `file.py:function`"
            ));
        }
    }
}

fn check_suite_recipe(
    recipe: &str,
    suite: &SuiteSpec,
    reg: &Catalog,
    what: &str,
    errors: &mut Vec<String>,
) {
    let Some(def) = reg.find(recipe) else {
        errors.push(format!(
            "{what}: recipe `{recipe}` is not in this binary's cookbooks"
        ));
        return;
    };
    if suite.model_arg.trim().is_empty() {
        errors.push(format!(
            "{what}: model_arg is missing, the argument of `{recipe}` that takes the model's path"
        ));
        return;
    }
    let schema = (def.args_schema_fn)();
    if let Some(problem) = unknown_path(&schema, &suite.model_arg, recipe) {
        errors.push(format!("{what}: model_arg {problem}"));
    }
    if get_dotted(&suite.args, &suite.model_arg).is_some() {
        errors.push(format!(
            "{what}: args sets `{}`, which each trial fills with the model's path",
            suite.model_arg
        ));
    }
    if let Err(error) = compile(def, suite_compile_args(suite)) {
        errors.push(format!(
            "{what}: recipe `{recipe}` does not compile with these args: {error}"
        ));
    }
}

fn check_policies(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    match spec.class {
        Some(QueueClass::Interactive) => errors.push(
            "class = \"interactive\" is refused: trials are batch work, and interactive work \
             passes the limits that keep the machine usable for a person"
                .to_string(),
        ),
        Some(QueueClass::Ci) => errors.push(
            "class = \"ci\" is refused: ci work is superseded and capped by ci.slice; trials \
             are batch work"
                .to_string(),
        ),
        _ => {}
    }
    if let Some(priority) = spec.priority
        && !(PRIORITY_MIN..=PRIORITY_MAX).contains(&priority)
    {
        errors.push(format!(
            "priority = {priority} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"
        ));
    }
    if spec
        .project
        .as_deref()
        .is_some_and(|project| project.trim().is_empty())
    {
        errors.push("project is empty; leave it out to derive it from the repository".to_string());
    }
    if spec.comparability.iter().any(|key| key.trim().is_empty()) {
        errors.push("comparability holds an empty key".to_string());
    }
    if spec.max_parallel == Some(0) {
        errors.push("max_parallel is 0; it is at least 1".to_string());
    }
    if spec.arms.max_generated < 1 {
        errors.push("[arms] max_generated is 0; it is at least 1".to_string());
    }
    let budget = &spec.budget;
    if let Some(hours) = budget.gpu_hours
        && !(hours.is_finite() && hours >= 0.0)
    {
        errors.push(format!("[budget] gpu_hours = {hours} is below 0"));
    }
    if !(budget.timeout_factor.is_finite() && budget.timeout_factor >= 1.5) {
        errors.push(format!(
            "[budget] timeout_factor = {} is below 1.5",
            budget.timeout_factor
        ));
    }
    if !(10..=600).contains(&spec.preflight.run_secs) {
        errors.push(format!(
            "[preflight] run_secs = {} is outside 10..=600",
            spec.preflight.run_secs
        ));
    }
    if spec.retry.attempts < 1 {
        errors.push("[retry] attempts is 0; it is at least 1, the first included".to_string());
    }
    if let Some(stop) = &spec.early_stop {
        check_early_stop(stop, errors);
    }
}

fn check_early_stop(stop: &EarlyStopSpec, errors: &mut Vec<String>) {
    if stop.metric.trim().is_empty() {
        errors.push("[early_stop] metric is empty".to_string());
    }
    match &stop.rule {
        StopRule::Margin { margin, patience } => {
            if !(margin.is_finite() && *margin >= 0.0) {
                errors.push(format!("[early_stop] margin = {margin} is below 0"));
            }
            if *patience < 1 {
                errors.push("[early_stop] patience is 0; it is at least 1".to_string());
            }
        }
        StopRule::Percentile { p } => {
            if !(0.0..=100.0).contains(p) {
                errors.push(format!("[early_stop] p = {p} is outside 0..=100"));
            }
        }
        StopRule::Asha { min, max, eta } => {
            if min > max {
                errors.push(format!("[early_stop] min = {min} is above max = {max}"));
            }
            if *eta < 2 {
                errors.push(format!("[early_stop] eta = {eta} is below 2"));
            }
        }
        _ => {}
    }
}
