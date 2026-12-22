// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Suite and policy hashes, and the experiment's declaration.

use super::*;

// ── hashes and the declaration ──────────────────────────────────────

/// The value at dotted `path` of `args`.
pub(super) fn get_dotted<'v>(args: &'v Value, path: &str) -> Option<&'v Value> {
    path.split('.')
        .try_fold(args, |value, key| value.as_object()?.get(key))
}

/// `value` as a table, replacing whatever else it held.
fn ensure_object(value: &mut Value) -> &mut Map<String, Value> {
    if !value.is_object() {
        *value = Value::Object(Map::new());
    }
    value
        .as_object_mut()
        .expect("an object since the line above")
}

/// Set dotted `path` of `args` to `value`, making tables on the way.
pub(super) fn set_dotted(args: &mut Value, path: &str, value: Value) {
    let (parents, last) = match path.rsplit_once('.') {
        Some((parents, last)) => (Some(parents), last),
        None => (None, path),
    };
    let mut here = args;
    for key in parents.into_iter().flat_map(|parents| parents.split('.')) {
        here = ensure_object(here)
            .entry(key)
            .or_insert_with(|| Value::Object(Map::new()));
    }
    ensure_object(here).insert(last.to_string(), value);
}

/// The args a suite recipe is compiled with to read its stages: its own, and
/// a placeholder for the model.
pub(super) fn suite_compile_args(suite: &SuiteSpec) -> Value {
    let mut args = match &suite.args {
        Value::Object(map) => Value::Object(map.clone()),
        _ => Value::Object(Map::new()),
    };
    set_dotted(&mut args, &suite.model_arg, json!(MODEL_PLACEHOLDER));
    args
}

/// `value` with every `dataset://` string replaced by `pin(uri)`.
pub(super) fn replace_pins(
    value: &Value,
    pin: &mut dyn FnMut(&str) -> anyhow::Result<String>,
) -> anyhow::Result<Value> {
    Ok(match value {
        Value::String(text) if text.starts_with("dataset://") => Value::String(pin(text)?),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| replace_pins(item, pin))
                .collect::<anyhow::Result<_>>()?,
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| Ok((key.clone(), replace_pins(item, pin)?)))
                .collect::<anyhow::Result<_>>()?,
        ),
        other => other.clone(),
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// Gives the manifest sha256 of a `dataset://` handle.
pub type ResolveDataset<'r> = dyn FnMut(&str) -> anyhow::Result<String> + 'r;

/// The suite of `spec` as its hash covers it, and its pins for a `score`
/// suite.
fn canonical_suite(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<(Value, Option<SuitePins>)> {
    let suite = match &spec.suite.name {
        Some(name) => {
            reg.suite(name)
                .ok_or_else(|| anyhow!("suite `{name}` is not in this binary's cookbooks"))?
                .suite
        }
        None => spec.suite.clone(),
    };
    if suite.score.is_some() {
        let mut scored = spec.clone();
        scored.suite = suite;
        let pins = crate::exp::script_suite::pins(reg, &scored, dir)?;
        let canonical = serde_json::to_value(&pins).context("serialize the suite's pins")?;
        return Ok((canonical, Some(pins)));
    }
    let recipe = suite
        .recipe
        .as_deref()
        .ok_or_else(|| anyhow!("the suite names no recipe and no scoring function"))?;
    let def = reg
        .find(recipe)
        .ok_or_else(|| anyhow!("suite recipe `{recipe}` is not in this binary's cookbooks"))?;
    let plan = compile(def, suite_compile_args(&suite))
        .map_err(|error| anyhow!("suite recipe `{recipe}` does not compile: {error}"))?;
    let stages: BTreeMap<&str, u32> = plan
        .nodes
        .iter()
        .map(|node| (node.stage.name(), node.stage.schema()))
        .collect();
    let mut hashed_offline = false;
    let mut pin = |uri: &str| -> anyhow::Result<String> {
        if offline {
            hashed_offline = true;
            Ok(sha256_hex(uri.as_bytes()))
        } else {
            resolve(uri)
                .with_context(|| format!("resolve {uri} (--offline hashes the name instead)"))
        }
    };
    let args = replace_pins(&suite.args, &mut pin)?;
    let mut datasets = Vec::with_capacity(suite.datasets.len());
    for uri in &suite.datasets {
        if !uri.starts_with("dataset://") {
            bail!("[suite] datasets holds `{uri}`, which is not a dataset:// handle");
        }
        datasets.push(pin(uri)?);
    }
    let mut canonical = json!({
        "recipe": recipe,
        "model_arg": suite.model_arg,
        "args": args,
        "datasets": datasets,
        "stages": stages,
    });
    if hashed_offline {
        canonical["offline"] = Value::Bool(true);
    }
    Ok((canonical, None))
}

/// [`suite_canonical`], with `resolve` giving the manifest sha256 of each
/// `dataset://` handle.
pub fn suite_canonical_with(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<Value> {
    canonical_suite(spec, dir, reg, offline, resolve).map(|(canonical, _)| canonical)
}

/// What the suite hash of `spec` covers.
///
/// - A suite by `name` is the suite its cookbook offers.
/// - A recipe suite is the recipe, its model argument, its args, its datasets
///   and the schema version of each of its stages. Each `dataset://` handle is
///   replaced by its manifest sha256, and one that does not resolve is an
///   error. With `offline`, every handle is replaced by the sha256 of its text
///   instead, and `"offline": true` is recorded.
/// - A `score` suite is its frozen pins, and nothing about any arm.
pub fn suite_canonical(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
) -> anyhow::Result<Value> {
    let mut resolver = DatasetResolver::new(&spec.tenant);
    suite_canonical_with(spec, dir, reg, offline, &mut |uri| resolver.resolve(uri))
}

/// Resolves `dataset://` handles through the dataset registry, which it opens
/// on first use.
struct DatasetResolver {
    tenant: String,
    conn: Option<rusqlite::Connection>,
}

impl DatasetResolver {
    fn new(tenant: &str) -> Self {
        Self {
            tenant: tenant.to_string(),
            conn: None,
        }
    }

    fn resolve(&mut self, uri: &str) -> anyhow::Result<String> {
        let tenant = Tenant::parse(&self.tenant)
            .ok_or_else(|| anyhow!("tenant `{}` is not valid", self.tenant))?;
        if self.conn.is_none() {
            self.conn = Some(crate::datasets_db::open()?);
        }
        let conn = self.conn.as_ref().expect("opened above");
        let resolved = crate::dataset_registry::resolve_uri(
            conn,
            uri,
            &tenant,
            crate::config::launcher::LaunchTarget::Local,
        )?;
        Ok(resolved.manifest_sha256)
    }
}

/// The suite hash of `spec`: [`ids::suite_hash`] of [`suite_canonical`]. This
/// is the only implementation; trials and submits call it.
pub fn suite_hash(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
) -> anyhow::Result<String> {
    Ok(ids::suite_hash(&suite_canonical(spec, dir, reg, offline)?))
}

/// The policy hash of `spec`: [`ids::policy_hash`] of its metrics.
pub fn policy_hash(spec: &ExperimentSpec) -> String {
    ids::policy_hash(&spec.metrics)
}

/// The record that declares `spec`, whose `experiment.toml` is in `dir`.
/// `spec_sha256` is the sha256 of the file's bytes, `at_unix` is now and `by`
/// is the acting user.
pub fn declared(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
) -> anyhow::Result<ExperimentDeclared> {
    let mut resolver = DatasetResolver::new(&spec.tenant);
    declared_with(spec, dir, reg, offline, &mut |uri| resolver.resolve(uri))
}

/// [`declared`], with `resolve` giving the manifest sha256 of each
/// `dataset://` handle.
pub fn declared_with(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Catalog,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<ExperimentDeclared> {
    let file = dir.join(EXPERIMENT_FILE);
    let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let (canonical, pins) = canonical_suite(spec, dir, reg, offline, resolve)?;
    let spec_dir = std::path::absolute(dir)
        .with_context(|| format!("resolve {}", dir.display()))?
        .display()
        .to_string();
    let at_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        });
    Ok(ExperimentDeclared::new(
        tenant_key(&spec.tenant),
        &spec.name,
        at_unix,
        &spec.recipe,
        &spec.model,
        &spec.model_stage,
        spec.metrics.clone(),
    )
    .with_spec_sha256(sha256_hex(&bytes))
    .with_spec_dir(spec_dir)
    .with_suite_hash(ids::suite_hash(&canonical))
    .with_policy_hash(policy_hash(spec))
    .with_promotion(spec.promotion)
    .with_approval(spec.approval)
    .with_budget(spec.budget.clone())
    .with_comparability(spec.comparability.clone())
    .with_project(spec.project.clone())
    .with_priority(spec.priority)
    .with_suite_pins(pins)
    .with_by(crate::exp::actor::acting_user()))
}
