// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resolve runtime paths for the trainer subprocess + per-job state.
//!
//! Resolution policy is keep-it-discoverable: every input has an env
//! var the user can override. Stores default to the XDG base directories
//! under `blut/` (data `$XDG_DATA_HOME/blut`, config `$XDG_CONFIG_HOME/blut`,
//! state `$XDG_STATE_HOME/blut`, cache `$XDG_CACHE_HOME/blut`).
//!
//! # `BLUT_*` names, `LAMU_*` fallbacks
//!
//! Every variable BLUT once read under a `LAMU_*` name has a `BLUT_*` name
//! ([`ENV_RENAMES`]): `BLUT_TRAIN_DATA_DIR` for `LAMU_TRAIN_DATA_DIR`, and so
//! on. The `BLUT_*` name wins; the `LAMU_*` name is read only when the
//! `BLUT_*` one is unset or empty ([`env_var_os`]). docs/CLI.md lists them.
//! Below, `$BLUT_TRAIN_DATA_DIR` stands for either name.
//!
//! # Where each store is
//!
//! Each store ([`Store`]) resolves, in order:
//!
//! 1. its own explicit variable, if set (e.g. `$BLUT_REGISTRY_DB`);
//! 2. `$BLUT_TRAIN_DATA_DIR/<name>` when that is set (a separate install:
//!    two values of it are two independent installs);
//! 3. its default ([`store_default`]): the new location below, unless that
//!    is absent and the pre-0.4 location exists, which then stays in use.
//!
//! | Store | Explicit variable | Under the root | Default | Pre-0.4 default |
//! |---|---|---|---|---|
//! | jobs | `BLUT_TRAIN_JOBS_DIR` | `train-jobs/` | data `train-jobs/` | `~/.local/share/lamu/train-jobs/` |
//! | stage checkpoints | `BLUT_CHECKPOINTS_DIR` | beside the jobs | data `train-jobs-checkpoints/` | `~/.local/share/lamu/train-jobs-checkpoints/` |
//! | global stage cache | `BLUT_TRAIN_CACHE_DIR` | `train-cache/` | cache `train-cache/` | `~/.local/share/lamu/train-cache/` |
//! | training data, ledgers, lineage ([`data_dir`]) | `BLUT_TRAIN_DATA_DIR` | the root itself | data `train-data/` | `~/.local/share/lamu/train-data/` |
//! | model + plan registry | `BLUT_REGISTRY_DB` | `registry.db` | data `registry.db` | `~/.blut/registry.db` |
//! | dataset catalog tags | `BLUT_CATALOG_DB` | `catalog.db` | data `catalog.db` | `~/.blut/catalog.db` |
//! | datasets | `BLUT_MEMORY_DB` | `conversations.db` | data `datasets.db` | `~/.local/share/lamu/conversations.db` (shared with LAMU, never moved) |
//! | auto-train policy | `BLUT_TRAIN_POLICY` | `train-policy.toml` | config `train-policy.toml` | `~/.config/lamu/train-policy.toml` |
//! | footprint calibration | `BLUT_FOOTPRINT_PATH` | `footprints.json` | config `footprints.json` | same |
//! | backend registry config | `BLUT_REGISTRY_PATH` | `registry.yaml` | config `registry.yaml` | same |
//! | partitions | `BLUT_PARTITIONS_DIR` | `partitions/` | config `partitions/` | same |
//! | tenant quotas | `BLUT_TENANTS_CONFIG` | `tenants.toml` | config `tenants.toml` | same |
//! | declarative recipes | `BLUT_USER_RECIPES_DIR` | `recipes/` | config `recipes/` | same |
//! | SLA log, SLA rules | `BLUT_SLA_PATH`, `BLUT_SLA_RULES` | `sla.jsonl`, `sla.toml` | state `sla.jsonl`, config `sla.toml` | `~/.blut/` |
//! | cost ledger, budget caps | `BLUT_COST_LEDGER`, `BLUT_BUDGET_CAP` | `cost.jsonl`, `budget.toml` | data `cost.jsonl`, config `budget.toml` | `~/.blut/` |
//! | trigger bindings, events | `BLUT_TRIGGERS`, `BLUT_EVENTS_DIR` | `triggers.toml`, `events/` | config `triggers.toml`, state `events/` | `~/.blut/` |
//! | web tokens, web audit, notifier cursors | flags of the sidecars | `web-tokens.toml`, `audit.jsonl`, `notify-cursors.json` | config, state, state | `~/.blut/` |
//! | experiment state ([`exp_state_dir`]) | `BLUT_EXP_STATE_DIR` | `exp/` | in the training data | |
//! | code snapshots ([`code_store_dir`]) | `BLUT_CODE_DIR` | `code/` | in the training data | |
//! | installed cookbooks ([`cookbooks_file`]) | `BLUT_COOKBOOKS_FILE` | `cookbooks.json` | in the training data | |
//! | host admission state ([`admission_state_dir`]) | `BLUT_ADMISSION_DIR` | not moved | `$XDG_STATE_HOME/blut/admission/` or `~/.local/state/blut/admission/` (Windows: `%LOCALAPPDATA%\blut\admission\`) | same |
//! | host broker config ([`broker_config_path`]) | `BLUT_BROKER_CONFIG` | not moved | `$XDG_CONFIG_HOME/blut/broker.toml` or `~/.config/blut/broker.toml` | same |
//!
//! Not moved: the scheduler lock (it arbitrates the GPU between every
//! process on the machine, including older binaries, so it stays at
//! `~/.local/share/lamu/scheduler.lock`), the host admission state and
//! broker config (one host, one admission ledger, whichever install a
//! process belongs to; never `$XDG_RUNTIME_DIR`, so queued work survives a
//! logout), and the systemd timer units of `blut schedule` (systemd reads
//! only `~/.config/systemd/user`).
//!
//! # Moving old stores
//!
//! [`migration_plan`] lists the stores still at a pre-0.4 location, and the
//! stores `$BLUT_TRAIN_DATA_DIR` left behind (set on an existing install, it
//! points at a new, empty state while the old defaults hold data).
//! [`migrate`] moves them with one rename each, refusing a move across
//! filesystems. `blut doctor` reports the plan with the commands that carry
//! it out; the CLI prints a one-line note at a terminal when there is
//! something to move ([`note_old_locations`]).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::error::{Result, TrainError};

/// The variables BLUT reads under a `BLUT_*` name, each with the `LAMU_*`
/// name it had before 0.4, which stays a fallback. Besides these, every
/// paradigm trainer's `BLUT_<NAME>_PY` falls back to `LAMU_<NAME>_PY`
/// ([`legacy_env_name`]), and experiment drivers receive every `BLUT_CACHE_*`
/// and `LAMU_CACHE_*` variable.
#[rustfmt::skip]
pub const ENV_RENAMES: &[(&str, &str)] = &[
    ("BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR"),
    ("BLUT_TRAIN_JOBS_DIR", "LAMU_TRAIN_JOBS_DIR"),
    ("BLUT_TRAIN_CACHE_DIR", "LAMU_TRAIN_CACHE_DIR"),
    ("BLUT_CACHE_MAX_GB", "LAMU_CACHE_MAX_GB"),
    ("BLUT_STATUS_MAX_MB", "LAMU_STATUS_MAX_MB"),
    ("BLUT_MEMORY_DB", "LAMU_MEMORY_DB"),
    ("BLUT_TRAIN_POLICY", "LAMU_TRAIN_POLICY"),
    ("BLUT_REGISTRY_PATH", "LAMU_REGISTRY_PATH"),
    ("BLUT_LLAMACPP_DIR", "LAMU_LLAMACPP_DIR"),
    ("BLUT_TRAIN_PYTHON", "LAMU_TRAIN_PYTHON"),
    ("BLUT_TRAINER_PY", "LAMU_TRAINER_PY"),
];

/// The `LAMU_*` fallback of the `BLUT_*` variable `name`: its row of
/// [`ENV_RENAMES`], or `LAMU_<NAME>_PY` for a trainer script's
/// `BLUT_<NAME>_PY`. `None` for a variable that never had a `LAMU_*` name.
pub fn legacy_env_name(name: &str) -> Option<String> {
    if let Some((_, old)) = ENV_RENAMES.iter().find(|(new, _)| *new == name) {
        return Some((*old).to_string());
    }
    let stem = name.strip_prefix("BLUT_")?;
    stem.ends_with("_PY").then(|| format!("LAMU_{stem}"))
}

/// The value of the `BLUT_*` variable `name` and the variable it came from:
/// `name` when it is set and non-empty, else its `LAMU_*` fallback
/// ([`legacy_env_name`]) when that is set, else `name` when it is set to the
/// empty string. `None` when neither is set.
pub fn env_source(name: &str) -> Option<(String, OsString)> {
    env_source_in(&|n| std::env::var_os(n), name)
}

/// [`env_source`] over an explicit environment.
pub fn env_source_in(
    env: &dyn Fn(&str) -> Option<OsString>,
    name: &str,
) -> Option<(String, OsString)> {
    let own = env(name);
    if let Some(value) = own.as_ref().filter(|v| !v.is_empty()) {
        return Some((name.to_string(), value.clone()));
    }
    if let Some(old) = legacy_env_name(name)
        && let Some(value) = env(&old)
    {
        return Some((old, value));
    }
    own.map(|value| (name.to_string(), value))
}

/// The value of the `BLUT_*` variable `name`, else of its `LAMU_*` fallback
/// (see [`env_source`]).
pub fn env_var_os(name: &str) -> Option<OsString> {
    env_source(name).map(|(_, value)| value)
}

/// [`env_var_os`] as a `String`; `None` when unset or not valid UTF-8.
pub fn env_var(name: &str) -> Option<String> {
    env_var_os(name).and_then(|value| value.into_string().ok())
}

/// The root of a separate install: `$BLUT_TRAIN_DATA_DIR` (or
/// `$LAMU_TRAIN_DATA_DIR`) when set and non-empty (see the module docs for
/// what lives under it).
pub fn state_root() -> Option<PathBuf> {
    env_var_os("BLUT_TRAIN_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// `<state root>/<name>` when `$BLUT_TRAIN_DATA_DIR` is set, else `None`
/// (the store keeps its historical default).
pub fn under_state_root(name: &str) -> Option<PathBuf> {
    state_root().map(|root| root.join(name))
}

/// One of BLUT's stores: a directory or file with a default location (see
/// the module table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Store {
    /// Per-job state, one directory per job.
    Jobs,
    /// Stage checkpoint slots, beside the jobs directory.
    Checkpoints,
    /// The global stage cache.
    StageCache,
    /// Materialized training data, the ledgers and the lineage index.
    TrainData,
    /// The model and plan registry.
    Registry,
    /// Dataset catalog tags.
    Catalog,
    /// The dataset registry.
    Datasets,
    /// The auto-train policy.
    TrainPolicy,
    /// Footprint calibration.
    Footprints,
    /// The backend registry config.
    BackendRegistry,
    /// Partitions.
    Partitions,
    /// Tenant quotas.
    Tenants,
    /// Declarative recipes.
    Recipes,
    /// The SLA breach log.
    SlaLog,
    /// SLA rules.
    SlaRules,
    /// The cost ledger.
    CostLedger,
    /// Budget caps.
    BudgetCaps,
    /// Trigger bindings.
    Triggers,
    /// Trigger event spools.
    Events,
    /// `blut-web`'s token store.
    WebTokens,
    /// `blut-web`'s audit log.
    WebAudit,
    /// `blut-notify`'s cursors.
    NotifyCursors,
}

/// A base directory a default lives under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    /// `$HOME`.
    Home,
    /// `dirs::data_local_dir()` (`$XDG_DATA_HOME`, `~/.local/share`).
    Data,
    /// `dirs::config_dir()` (`$XDG_CONFIG_HOME`, `~/.config`).
    Config,
    /// `$XDG_STATE_HOME`, `~/.local/state` (Windows: the data directory).
    State,
    /// `dirs::cache_dir()` (`$XDG_CACHE_HOME`, `~/.cache`).
    Cache,
}

/// The user's base directories, resolved once. `None` where unknown.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bases {
    pub home: Option<PathBuf>,
    pub data: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub state: Option<PathBuf>,
    pub cache: Option<PathBuf>,
}

impl Bases {
    /// The process's base directories (`$XDG_*` first, then the platform's
    /// conventional ones).
    pub fn from_env() -> Self {
        Self {
            home: dirs::home_dir(),
            data: dirs::data_local_dir(),
            config: dirs::config_dir(),
            state: default_state_base(),
            cache: dirs::cache_dir(),
        }
    }

    fn get(&self, base: Base) -> Option<&Path> {
        match base {
            Base::Home => self.home.as_deref(),
            Base::Data => self.data.as_deref(),
            Base::Config => self.config.as_deref(),
            Base::State => self.state.as_deref(),
            Base::Cache => self.cache.as_deref(),
        }
    }
}

#[cfg(windows)]
fn default_state_base() -> Option<PathBuf> {
    dirs::data_local_dir()
}

#[cfg(not(windows))]
fn default_state_base() -> Option<PathBuf> {
    std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| dirs::home_dir().map(|h| h.join(".local").join("state")))
}

/// One row of [`STORES`].
struct Spec {
    store: Store,
    /// What the store holds, as the CLI names it.
    what: &'static str,
    /// The store's own variables (the first is the one to suggest). When any
    /// is set, the store is wherever it says and is never migrated.
    variables: &'static [&'static str],
    /// Its name under `$BLUT_TRAIN_DATA_DIR`, when that roots it.
    under_root: Option<&'static str>,
    /// Its default.
    new: (Base, &'static str),
    /// Where it lived before 0.4, when that differs.
    legacy: Option<(Base, &'static str)>,
    /// The legacy location belongs to another program too (LAMU's memory
    /// database), so it is used in place but never moved.
    shared: bool,
}

#[rustfmt::skip]
const STORES: &[Spec] = &[
    Spec { store: Store::Jobs, what: "jobs", variables: &["BLUT_TRAIN_JOBS_DIR", "LAMU_TRAIN_JOBS_DIR"], under_root: Some("train-jobs"), new: (Base::Data, "blut/train-jobs"), legacy: Some((Base::Data, "lamu/train-jobs")), shared: false },
    Spec { store: Store::Checkpoints, what: "stage checkpoints", variables: &["BLUT_CHECKPOINTS_DIR", "BLUT_TRAIN_JOBS_DIR", "LAMU_TRAIN_JOBS_DIR"], under_root: None, new: (Base::Data, "blut/train-jobs-checkpoints"), legacy: Some((Base::Data, "lamu/train-jobs-checkpoints")), shared: false },
    Spec { store: Store::StageCache, what: "global stage cache", variables: &["BLUT_TRAIN_CACHE_DIR", "LAMU_TRAIN_CACHE_DIR"], under_root: Some("train-cache"), new: (Base::Cache, "blut/train-cache"), legacy: Some((Base::Data, "lamu/train-cache")), shared: false },
    Spec { store: Store::TrainData, what: "training data and ledgers", variables: &["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR"], under_root: None, new: (Base::Data, "blut/train-data"), legacy: Some((Base::Data, "lamu/train-data")), shared: false },
    Spec { store: Store::Registry, what: "model + plan registry", variables: &["BLUT_REGISTRY_DB"], under_root: Some("registry.db"), new: (Base::Data, "blut/registry.db"), legacy: Some((Base::Home, ".blut/registry.db")), shared: false },
    Spec { store: Store::Catalog, what: "dataset catalog tags", variables: &["BLUT_CATALOG_DB"], under_root: Some("catalog.db"), new: (Base::Data, "blut/catalog.db"), legacy: Some((Base::Home, ".blut/catalog.db")), shared: false },
    Spec { store: Store::Datasets, what: "datasets", variables: &["BLUT_MEMORY_DB", "LAMU_MEMORY_DB"], under_root: Some("conversations.db"), new: (Base::Data, "blut/datasets.db"), legacy: Some((Base::Data, "lamu/conversations.db")), shared: true },
    Spec { store: Store::TrainPolicy, what: "auto-train policy", variables: &["BLUT_TRAIN_POLICY", "LAMU_TRAIN_POLICY"], under_root: Some("train-policy.toml"), new: (Base::Config, "blut/train-policy.toml"), legacy: Some((Base::Config, "lamu/train-policy.toml")), shared: false },
    Spec { store: Store::Footprints, what: "footprint calibration", variables: &["BLUT_FOOTPRINT_PATH"], under_root: Some("footprints.json"), new: (Base::Config, "blut/footprints.json"), legacy: None, shared: false },
    Spec { store: Store::BackendRegistry, what: "backend registry config", variables: &["BLUT_REGISTRY_PATH", "LAMU_REGISTRY_PATH"], under_root: Some("registry.yaml"), new: (Base::Config, "blut/registry.yaml"), legacy: None, shared: false },
    Spec { store: Store::Partitions, what: "partitions", variables: &["BLUT_PARTITIONS_DIR"], under_root: Some("partitions"), new: (Base::Config, "blut/partitions"), legacy: None, shared: false },
    Spec { store: Store::Tenants, what: "tenant quotas", variables: &["BLUT_TENANTS_CONFIG"], under_root: Some("tenants.toml"), new: (Base::Config, "blut/tenants.toml"), legacy: None, shared: false },
    Spec { store: Store::Recipes, what: "declarative recipes", variables: &["BLUT_USER_RECIPES_DIR"], under_root: Some("recipes"), new: (Base::Config, "blut/recipes"), legacy: None, shared: false },
    Spec { store: Store::SlaLog, what: "SLA log", variables: &["BLUT_SLA_PATH"], under_root: Some("sla.jsonl"), new: (Base::State, "blut/sla.jsonl"), legacy: Some((Base::Home, ".blut/sla.jsonl")), shared: false },
    Spec { store: Store::SlaRules, what: "SLA rules", variables: &["BLUT_SLA_RULES"], under_root: Some("sla.toml"), new: (Base::Config, "blut/sla.toml"), legacy: Some((Base::Home, ".blut/sla.toml")), shared: false },
    Spec { store: Store::CostLedger, what: "cost ledger", variables: &["BLUT_COST_LEDGER"], under_root: Some("cost.jsonl"), new: (Base::Data, "blut/cost.jsonl"), legacy: Some((Base::Home, ".blut/cost.jsonl")), shared: false },
    Spec { store: Store::BudgetCaps, what: "budget caps", variables: &["BLUT_BUDGET_CAP"], under_root: Some("budget.toml"), new: (Base::Config, "blut/budget.toml"), legacy: Some((Base::Home, ".blut/budget.toml")), shared: false },
    Spec { store: Store::Triggers, what: "trigger bindings", variables: &["BLUT_TRIGGERS"], under_root: Some("triggers.toml"), new: (Base::Config, "blut/triggers.toml"), legacy: Some((Base::Home, ".blut/triggers.toml")), shared: false },
    Spec { store: Store::Events, what: "trigger events", variables: &["BLUT_EVENTS_DIR"], under_root: Some("events"), new: (Base::State, "blut/events"), legacy: Some((Base::Home, ".blut/events")), shared: false },
    Spec { store: Store::WebTokens, what: "web token store", variables: &[], under_root: Some("web-tokens.toml"), new: (Base::Config, "blut/web-tokens.toml"), legacy: Some((Base::Home, ".blut/web-tokens.toml")), shared: false },
    Spec { store: Store::WebAudit, what: "web audit log", variables: &[], under_root: Some("audit.jsonl"), new: (Base::State, "blut/audit.jsonl"), legacy: Some((Base::Home, ".blut/audit.jsonl")), shared: false },
    Spec { store: Store::NotifyCursors, what: "notifier cursors", variables: &[], under_root: Some("notify-cursors.json"), new: (Base::State, "blut/notify-cursors.json"), legacy: Some((Base::Home, ".blut/notify-cursors.json")), shared: false },
];

fn spec(store: Store) -> &'static Spec {
    STORES
        .iter()
        .find(|s| s.store == store)
        .expect("every Store has a row in STORES")
}

impl Store {
    /// What the store holds, as the CLI names it.
    pub fn what(self) -> &'static str {
        spec(self).what
    }
}

/// Whether anything is at `path` (a dangling link counts).
fn exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// The default of `store` over `bases`, and whether it is the pre-0.4 one:
/// the new location, unless it is absent and the old one exists.
fn resolve_default(spec: &Spec, bases: &Bases) -> Option<(PathBuf, bool)> {
    let new = bases.get(spec.new.0).map(|b| b.join(spec.new.1));
    if let Some((base, rel)) = spec.legacy
        && let Some(old) = bases.get(base).map(|b| b.join(rel))
        && !new.as_deref().is_some_and(exists)
        && exists(&old)
    {
        return Some((old, true));
    }
    new.map(|new| (new, false))
}

/// The default location of `store`, ignoring its variables and
/// `$BLUT_TRAIN_DATA_DIR`: the new location (module table), unless that is
/// absent and the pre-0.4 one exists, which is then kept in use until
/// [`migrate`] moves it. `None` when the base directory is unknown.
pub fn store_default(store: Store) -> Option<PathBuf> {
    resolve_default(spec(store), &Bases::from_env()).map(|(p, _)| p)
}

/// Where `store` is when its own variable is unset:
/// `$BLUT_TRAIN_DATA_DIR/<name>` when the root is set and roots it, else
/// [`store_default`].
pub fn store_path(store: Store) -> Option<PathBuf> {
    let spec = spec(store);
    if let Some(name) = spec.under_root
        && let Some(root) = state_root()
    {
        return Some(root.join(name));
    }
    store_default(store)
}

/// Why a store is in a [`MigrationPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    /// It is still at its pre-0.4 default and the new one is absent.
    Legacy,
    /// `$BLUT_TRAIN_DATA_DIR` roots it, it is empty there, and its default
    /// location holds data (the root was set on an existing install).
    Stranded,
}

/// One store to move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub store: Store,
    pub kind: MoveKind,
    pub from: PathBuf,
    pub to: PathBuf,
    /// The store's own variable: setting it to `from` keeps the data in place
    /// instead (`None` for stores without one).
    pub variable: Option<&'static str>,
}

impl Move {
    /// The renames that move the store: a SQLite database's existing
    /// `-wal`, `-shm` and `-journal` files first, then the store itself.
    pub fn renames(&self) -> Vec<(PathBuf, PathBuf)> {
        let mut renames = companions(&self.from, &self.to);
        renames.push((self.from.clone(), self.to.clone()));
        renames
    }
}

/// A store kept at its pre-0.4 location because another program uses it too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub store: Store,
    pub at: PathBuf,
    pub variable: Option<&'static str>,
    pub reason: &'static str,
}

/// Why a [`Kept`] store is not moved.
const SHARED_REASON: &str = "LAMU uses this file too, so it is not moved";

/// What [`migrate`] would do: the stores to move and those kept in place.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MigrationPlan {
    pub moves: Vec<Move>,
    pub kept: Vec<Kept>,
}

impl MigrationPlan {
    /// Whether there is nothing to move.
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

/// The stores at old locations, for `blut doctor`/`blut init` to show and
/// [`migrate`] to move. Reads the filesystem; changes nothing.
pub fn migration_plan() -> MigrationPlan {
    migration_plan_in(&|name| std::env::var_os(name), &Bases::from_env())
}

/// [`migration_plan`] over an explicit environment and base directories.
pub fn migration_plan_in(env: &dyn Fn(&str) -> Option<OsString>, bases: &Bases) -> MigrationPlan {
    let root = env_source_in(env, "BLUT_TRAIN_DATA_DIR")
        .map(|(_, v)| v)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut plan = MigrationPlan::default();
    for spec in STORES {
        if spec.variables.iter().any(|v| env(v).is_some()) {
            continue; // the store's own variable decides
        }
        let variable = spec.variables.first().copied();
        match (&root, spec.under_root) {
            (Some(root), Some(name)) => {
                let Some((default, is_legacy)) = resolve_default(spec, bases) else {
                    continue;
                };
                let to = root.join(name);
                if default != to && holds_data(&default) && !holds_data(&to) {
                    if spec.shared && is_legacy {
                        plan.kept.push(Kept {
                            store: spec.store,
                            at: default,
                            variable,
                            reason: SHARED_REASON,
                        });
                        continue;
                    }
                    plan.moves.push(Move {
                        store: spec.store,
                        kind: MoveKind::Stranded,
                        from: default,
                        to,
                        variable,
                    });
                }
            }
            // The root holds this store some other way (or is the store).
            (Some(_), None) => {}
            (None, _) => {
                let Some((from, true)) = resolve_default(spec, bases) else {
                    continue;
                };
                if spec.shared {
                    plan.kept.push(Kept {
                        store: spec.store,
                        at: from,
                        variable,
                        reason: SHARED_REASON,
                    });
                    continue;
                }
                let Some(to) = bases.get(spec.new.0).map(|b| b.join(spec.new.1)) else {
                    continue;
                };
                plan.moves.push(Move {
                    store: spec.store,
                    kind: MoveKind::Legacy,
                    from,
                    to,
                    variable,
                });
            }
        }
    }
    plan
}

/// What [`migrate`] did with one [`Move`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoveOutcome {
    /// Renamed into place.
    Moved,
    /// Not moved, and why; `hint` is what to do instead.
    Refused { reason: String, hint: String },
}

/// Move every store of `plan`, each with one `rename` (a SQLite database
/// with its `-wal`, `-shm` and `-journal` files). A store on another
/// filesystem than its target is refused with a hint, never copied; so is a
/// target that already holds something (an empty directory or empty file
/// left by an earlier command is replaced). Call it only when no BLUT
/// process is running: a job writing into a store that moves would lose
/// writes. Returns one outcome per move, in order.
pub fn migrate(plan: &MigrationPlan) -> Vec<(Move, MoveOutcome)> {
    plan.moves
        .iter()
        .map(|m| (m.clone(), migrate_one(m)))
        .collect()
}

fn keep_hint(m: &Move) -> String {
    match m.variable {
        Some(var) => format!(
            "move {} to {} by hand, or set {var}={} to keep it where it is",
            m.from.display(),
            m.to.display(),
            m.from.display()
        ),
        None => format!("move {} to {} by hand", m.from.display(), m.to.display()),
    }
}

/// The `-wal`, `-shm` and `-journal` files of a SQLite database at `from`
/// that exist, each with where it goes beside `to`.
fn companions(from: &Path, to: &Path) -> Vec<(PathBuf, PathBuf)> {
    if from.extension().is_none_or(|e| e != "db") {
        return Vec::new();
    }
    let with = |p: &Path, suffix: &str| {
        let mut s = p.as_os_str().to_owned();
        s.push(suffix);
        PathBuf::from(s)
    };
    ["-wal", "-shm", "-journal"]
        .iter()
        .map(|suffix| (with(from, suffix), with(to, suffix)))
        .filter(|(f, _)| exists(f))
        .collect()
}

fn migrate_one(m: &Move) -> MoveOutcome {
    let refused = |reason: String| MoveOutcome::Refused {
        reason,
        hint: keep_hint(m),
    };
    if !exists(&m.from) {
        return refused(format!("{} no longer exists", m.from.display()));
    }
    // Companions first: a database renamed without its write-ahead log would
    // lose the writes still in the log.
    let renames = m.renames();
    for (_, to) in &renames {
        if exists(to) && !clear_empty(to) {
            return refused(format!("{} already exists", to.display()));
        }
    }
    if let Some(parent) = m.to.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return refused(format!("cannot create {}: {e}", parent.display()));
    }
    for (i, (from, to)) in renames.iter().enumerate() {
        if let Err(e) = std::fs::rename(from, to) {
            // Put back what moved, so the store is whole in one place.
            for (back_from, back_to) in renames[..i].iter().rev() {
                let _ = std::fs::rename(back_to, back_from);
            }
            let reason = if e.kind() == std::io::ErrorKind::CrossesDevices {
                format!(
                    "{} and {} are on different filesystems",
                    from.display(),
                    to.display()
                )
            } else {
                format!("cannot move {}: {e}", from.display())
            };
            return refused(reason);
        }
    }
    MoveOutcome::Moved
}

/// Remove `path` when it is an empty directory or an empty file; whether it
/// is gone.
fn clear_empty(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir(path).is_ok(),
        Ok(meta) if meta.is_file() && meta.len() == 0 => std::fs::remove_file(path).is_ok(),
        Ok(_) => false,
        Err(_) => true,
    }
}

/// Whether `path` holds user data: a directory with a file somewhere in its
/// first few levels, a SQLite database with a row in any table, or any other
/// non-empty file. A database created by an earlier command but never
/// written to is empty.
fn holds_data(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if meta.is_dir() {
        return tree_has_file(path, 4);
    }
    if meta.len() == 0 {
        return false;
    }
    if path.extension().is_some_and(|e| e == "db") {
        return sqlite_has_rows(path).unwrap_or(true);
    }
    true
}

fn tree_has_file(dir: &Path, depth: u32) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| match e.file_type() {
        Ok(t) if t.is_dir() => depth > 0 && tree_has_file(&e.path(), depth - 1),
        Ok(_) => true,
        Err(_) => false,
    })
}

/// `Some(true)` when any table of the SQLite file at `path` has a row; `None`
/// when it cannot be read as one (the caller then judges by size).
fn sqlite_has_rows(path: &Path) -> Option<bool> {
    use rusqlite::{Connection, OpenFlags};
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .ok()?;
    let tables: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
        .ok()?
        .query_map([], |r| r.get(0))
        .ok()?
        .collect::<rusqlite::Result<_>>()
        .ok()?;
    for table in tables {
        let quoted = table.replace('"', "\"\"");
        let any: Option<i64> = conn
            .query_row(&format!("SELECT 1 FROM \"{quoted}\" LIMIT 1"), [], |r| {
                r.get(0)
            })
            .ok();
        if any.is_some() {
            return Some(true);
        }
    }
    Some(false)
}

/// The one-line note [`note_old_locations`] prints, or `None` when nothing
/// is to move.
fn old_locations_note(plan: &MigrationPlan) -> Option<String> {
    let first = plan.moves.first()?;
    let more = match plan.moves.len() - 1 {
        0 => String::new(),
        1 => ", and 1 more store".to_string(),
        n => format!(", and {n} more stores"),
    };
    let place = match first.kind {
        MoveKind::Legacy => "its pre-0.4 location",
        MoveKind::Stranded => "outside $BLUT_TRAIN_DATA_DIR",
    };
    Some(format!(
        "blut: note: {} is at {place} ({}){more}; `blut doctor` shows how to move it",
        first.store.what(),
        first.from.display(),
    ))
}

/// Print, once per process, a one-line note on stderr when a store is at an
/// old location ([`migration_plan`]), pointing at `blut doctor`. Only at a
/// terminal: `blut::cli::run` calls it at startup, except under `--json` or
/// `--quiet`.
pub fn note_old_locations() {
    use std::io::IsTerminal as _;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !std::io::stderr().is_terminal() {
            return;
        }
        if let Some(note) = old_locations_note(&migration_plan()) {
            eprintln!("{note}");
        }
    });
}

/// The host admission ledger's state directory (general runner, #138), created
/// if missing: `$BLUT_ADMISSION_DIR` (must be absolute), else
/// `$XDG_STATE_HOME/blut/admission`, else `~/.local/state/blut/admission`; on
/// Windows `%LOCALAPPDATA%\blut\admission`. Never `$XDG_RUNTIME_DIR`, and
/// independent of [`state_root`]: one host has one admission ledger.
pub fn admission_state_dir() -> Result<PathBuf> {
    let dir = locate_admission_state_dir()?;
    std::fs::create_dir_all(&dir).map_err(|source| TrainError::Io {
        path: dir.clone(),
        source,
    })?;
    Ok(dir)
}

/// Where [`admission_state_dir`] is, without creating it. For readers, which
/// take a missing directory as empty state, so looking something up never
/// creates the directory; only a write does.
pub(crate) fn locate_admission_state_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("BLUT_ADMISSION_DIR").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(dir);
        if !dir.is_absolute() {
            return Err(TrainError::other(format!(
                "$BLUT_ADMISSION_DIR must be an absolute path, got {}",
                dir.display()
            )));
        }
        return Ok(dir);
    }
    default_admission_state_dir()
}

#[cfg(windows)]
fn default_admission_state_dir() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::data_local_dir)
        .ok_or_else(|| TrainError::other("%LOCALAPPDATA% unset; set $BLUT_ADMISSION_DIR"))?;
    Ok(base.join("blut").join("admission"))
}

#[cfg(not(windows))]
fn default_admission_state_dir() -> Result<PathBuf> {
    if let Some(state) = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(state.join("blut").join("admission"));
    }
    let home = dirs::home_dir()
        .ok_or_else(|| TrainError::other("home directory unknown; set $BLUT_ADMISSION_DIR"))?;
    Ok(home
        .join(".local")
        .join("state")
        .join("blut")
        .join("admission"))
}

/// Where the host broker config lives (general runner, #138):
/// `$BLUT_BROKER_CONFIG`, else `$XDG_CONFIG_HOME/blut/broker.toml`, else
/// `~/.config/blut/broker.toml`. `None` only when no home directory is known.
/// The file need not exist: no file means no host admission.
pub fn broker_config_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("BLUT_BROKER_CONFIG").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(path));
    }
    if let Some(config) = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Some(config.join("blut").join("broker.toml"));
    }
    dirs::home_dir().map(|home| home.join(".config").join("blut").join("broker.toml"))
}

/// Directory holding all per-job state. One subdir per job id.
///
/// Default: `$XDG_DATA_HOME/blut/train-jobs/` (or the pre-0.4
/// `~/.local/share/lamu/train-jobs/` while only that exists)
/// Override: `$BLUT_TRAIN_JOBS_DIR`, else `$BLUT_TRAIN_DATA_DIR/train-jobs/`
/// (each falls back to its `LAMU_*` name).
pub fn jobs_dir() -> Result<PathBuf> {
    if let Some(p) = utf8_path_env("BLUT_TRAIN_JOBS_DIR")? {
        return Ok(p);
    }
    // Job paths are recorded in JSON, so the root must be UTF-8 as well.
    if let Some(root) = utf8_path_env("BLUT_TRAIN_DATA_DIR")?.filter(|p| !p.as_os_str().is_empty())
    {
        return Ok(root.join("train-jobs"));
    }
    store_default(Store::Jobs)
        .ok_or_else(|| TrainError::other("data_local_dir() unavailable; set $BLUT_TRAIN_JOBS_DIR"))
}

/// Every spelling the jobs directory has had on this host, as far as this
/// process can tell: [`jobs_dir`] now; each of its variables as set, a
/// `LAMU_*` fallback included even where its `BLUT_*` name wins
/// (`$BLUT_TRAIN_JOBS_DIR`, `$BLUT_TRAIN_DATA_DIR/train-jobs`); and its
/// default and pre-0.4 default (`<data>/blut/train-jobs`,
/// `<data>/lamu/train-jobs`) under the data directory `$XDG_DATA_HOME`
/// names now and under `~/.local/share`. A path recorded before the jobs
/// directory moved (a registry record under the pre-0.4 root) names a job
/// by one of them: the export boundary takes each as a jobs root
/// (docs/EXPORT_BOUNDARY.md §6.4). Absolute paths only, sorted, distinct;
/// none needs to exist.
pub(crate) fn jobs_dir_spellings() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = jobs_dir().into_iter().collect();
    for name in ["BLUT_TRAIN_JOBS_DIR", "LAMU_TRAIN_JOBS_DIR"] {
        if let Some(value) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(value));
        }
    }
    for name in ["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR"] {
        if let Some(value) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(value).join("train-jobs"));
        }
    }
    let spec = spec(Store::Jobs);
    let home = dirs::home_dir();
    let data = [
        dirs::data_local_dir(),
        home.as_ref().map(|home| home.join(".local").join("share")),
    ];
    for base in data.into_iter().flatten() {
        let bases = Bases {
            home: home.clone(),
            data: Some(base),
            ..Bases::default()
        };
        for (at, rel) in std::iter::once(spec.new).chain(spec.legacy) {
            if let Some(base) = bases.get(at) {
                out.push(base.join(rel));
            }
        }
    }
    out.retain(|path| path.is_absolute());
    out.sort();
    out.dedup();
    out
}

/// A directory override whose paths end up inside JSON (artifact handles,
/// sidecars, lineage). A non-UTF-8 value cannot be recorded there, so it is
/// refused up front, naming the variable, rather than ignored (it used to
/// fall back to the default directory without a word) or accepted only for
/// the first stage to fail serializing its output. A `BLUT_*` name falls back
/// to its `LAMU_*` name ([`env_source`]); the error names the one that was set.
fn utf8_path_env(name: &str) -> Result<Option<PathBuf>> {
    let Some((source, raw)) = env_source(name) else {
        return Ok(None);
    };
    match raw.into_string() {
        Ok(p) => Ok(Some(PathBuf::from(p))),
        Err(raw) => Err(TrainError::other(format!(
            "${source} ({}) is not valid UTF-8; blut records job paths in JSON, so \
             point it at a UTF-8 path",
            raw.to_string_lossy()
        ))),
    }
}

/// Directory for one job. Created on demand.
pub fn job_dir(job_id: &str) -> Result<PathBuf> {
    let p = jobs_dir()?.join(job_id);
    std::fs::create_dir_all(&p).map_err(|e| TrainError::Io {
        path: p.clone(),
        source: e,
    })?;
    Ok(p)
}

/// Materialized JSONL data dir for `--from-conversations` etc.
///
/// Default: `$XDG_DATA_HOME/blut/train-data/` (or the pre-0.4
/// `~/.local/share/lamu/train-data/` while only that exists)
/// Override: `$BLUT_TRAIN_DATA_DIR` (or `$LAMU_TRAIN_DATA_DIR`)
pub fn data_dir() -> Result<PathBuf> {
    if let Some(p) = utf8_path_env("BLUT_TRAIN_DATA_DIR")? {
        return Ok(p);
    }
    store_default(Store::TrainData)
        .ok_or_else(|| TrainError::other("data_local_dir() unavailable; set $BLUT_TRAIN_DATA_DIR"))
}

/// `$<name>` when it is set, else `<data dir>/<file>`.
fn under_data_dir(name: &str, file: &str) -> Result<PathBuf> {
    match utf8_path_env(name)?.filter(|path| !path.as_os_str().is_empty()) {
        Some(path) => Ok(path),
        None => Ok(data_dir()?.join(file)),
    }
}

/// The experiment ledger, beside the run ledger: `<data dir>/exp-ledger.jsonl`.
pub fn exp_ledger_path() -> Result<PathBuf> {
    Ok(data_dir()?.join("exp-ledger.jsonl"))
}

/// Locks, scratch and per-item scores of experiments: `$BLUT_EXP_STATE_DIR`,
/// else `<data dir>/exp`. Not created here.
pub fn exp_state_dir() -> Result<PathBuf> {
    under_data_dir("BLUT_EXP_STATE_DIR", "exp")
}

/// The code, environment and data snapshots of scripts and cookbooks:
/// `$BLUT_CODE_DIR`, else `<data dir>/code`. Not created here. It holds source
/// code, so whoever creates it gives it mode 0700.
pub fn code_store_dir() -> Result<PathBuf> {
    under_data_dir("BLUT_CODE_DIR", "code")
}

/// The list of installed cookbooks: `$BLUT_COOKBOOKS_FILE`, else
/// `<data dir>/cookbooks.json`.
pub fn cookbooks_file() -> Result<PathBuf> {
    under_data_dir("BLUT_COOKBOOKS_FILE", "cookbooks.json")
}

// ─────────────────────────────────────────────────────────────────
// Reusable root primitives (domain-agnostic).
//
// The engine offers only the root-existence / path-join error-format
// primitives below. Locating any PARTICULAR repo (a meta-repo, a
// submodule that holds `ai_models/`/`scripts/`, etc.) is a COOKBOOK
// concern — a cookbook composes these primitives with its own roots /
// env-var names. The engine assumes nothing about the directory it
// lives in (the contained launcher embeds its own helper script).
// ─────────────────────────────────────────────────────────────────

/// Validate that `root` holds the `expects` subtree; clean `Err`
/// naming the env var to set if not. Generic primitive — domain
/// cookbooks pass their own roots / env-var names.
pub fn validate_holds(root: PathBuf, expects: &str, env_name: &str) -> Result<PathBuf> {
    if root.join(expects).is_dir() {
        Ok(root)
    } else {
        Err(TrainError::other(format!(
            "{} does not hold {}/ (from {})",
            root.display(),
            expects,
            env_name
        )))
    }
}

/// Join `rel` onto `root`, assert the leading component matches
/// `expect_first` (guards against call-site drift), and assert the
/// final path exists. Clean `Err` naming the override env var. Generic
/// primitive — domain cookbooks pass their own roots / rel paths.
pub fn join_existing(
    root: &Path,
    rel: &[&str],
    expect_first: &str,
    env_name: &str,
) -> Result<PathBuf> {
    debug_assert_eq!(
        rel.first().copied(),
        Some(expect_first),
        "ai_models_script/scripts_script rel must start with {expect_first}"
    );
    let mut p = root.to_path_buf();
    for c in rel {
        p.push(c);
    }
    if p.exists() {
        Ok(p)
    } else {
        Err(TrainError::other(format!(
            "{} not found (root {}; override with ${})",
            p.display(),
            root.display(),
            env_name
        )))
    }
}

/// Resolve the python interpreter to run trainer.py with.
///
/// Order:
///   1. `$BLUT_TRAIN_PYTHON` (or `$LAMU_TRAIN_PYTHON`) env (explicit override)
///   2. `~/local-llm/.venv/bin/python` (user's existing workhorse venv)
///   3. `~/.local/share/lamu/train-venv/bin/python` (managed venv, if
///      ever created — placeholder; venv bootstrap is a future step)
///   4. `python3` on `$PATH` (last resort; deps may be missing)
pub fn resolve_python() -> Result<PathBuf> {
    if let Some(p) = env_var_os("BLUT_TRAIN_PYTHON") {
        return Ok(PathBuf::from(p));
    }
    let home = dirs::home_dir()
        .ok_or_else(|| TrainError::other("home_dir() unavailable; set $BLUT_TRAIN_PYTHON"))?;
    let candidates = [
        home.join("local-llm/.venv/bin/python"),
        home.join(".local/share/lamu/train-venv/bin/python"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    // Last-ditch: rely on PATH. Spawn-time errors will surface
    // missing-deps clearly via trainer.py's lazy import.
    Ok(PathBuf::from("python3"))
}

/// Resolve trainer.py.
///
/// Order:
///   1. `$BLUT_TRAINER_PY` (or `$LAMU_TRAINER_PY`) env (explicit override;
///      for hermetic tests)
///   2. `<crate manifest dir>/python/trainer.py` (development /
///      cargo-run path; works when the binary is invoked from the
///      workspace).
///   3. Sibling-of-binary lookup: `<dir-of-current-exe>/../share/lamu/python/trainer.py`
///      (FHS-ish layout for a future `cargo install` deployment).
///   4. `~/.local/share/lamu/python/trainer.py` (user-installed copy).
///
/// First existing path wins. Errors with the env var name if none
/// resolve so the user has one sentence to fix.
/// Resolve a paradigm-specific trainer script
/// (`trainer_dpo.py`, `trainer_distill.py`, etc.). Same search
/// order as `resolve_trainer_script` but with a configurable
/// filename. Used by DPO + distill stages.
pub fn resolve_trainer_script_named(name: &str) -> Result<PathBuf> {
    if let Some(p) = env_var(&format!("BLUT_{}_PY", name.to_uppercase())) {
        return Ok(PathBuf::from(p));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("python")
            .join(name),
    );
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent().and_then(|p| p.parent())
    {
        candidates.push(dir.join("share/lamu/python").join(name));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".local/share/lamu/python").join(name));
    }
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    Err(TrainError::other(format!(
        "{name} not found. Tried: {}. Set $BLUT_{}_PY to override.",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", "),
        name.to_uppercase()
    )))
}

pub fn resolve_trainer_script() -> Result<PathBuf> {
    resolve_trainer_script_with(env_var("BLUT_TRAINER_PY"))
}

/// [`resolve_trainer_script`] with the override passed in rather than read from
/// the process environment.
///
/// The env read is lifted to the caller so tests can exercise both branches
/// WITHOUT mutating global state. They used to `unsafe { env::set_var(...) }`
/// around a shared mutex, which serializes the two tests against each other but
/// not against the hundreds of others reading env concurrently — that is the
/// data race that made `set_var` unsafe in Rust 2024. It passed on a 32-core
/// dev box and failed both tests on a 4-core CI runner, where the interleaving
/// differs.
fn resolve_trainer_script_with(override_path: Option<String>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        return Ok(PathBuf::from(p));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("python")
            .join("trainer.py"),
    );
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent().and_then(|p| p.parent())
    {
        // <prefix>/bin/lamu-train → <prefix>/share/lamu/python/trainer.py
        candidates.push(
            dir.join("share")
                .join("lamu")
                .join("python")
                .join("trainer.py"),
        );
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".local/share/lamu/python/trainer.py"));
    }
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    Err(TrainError::other(format!(
        "trainer.py not found. Tried: {}. \
         Set $BLUT_TRAINER_PY to override.",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Set (`Some`) or remove (`None`) each variable, run `f`, then restore
    /// them. The caller holds `TEST_ENV_LOCK`.
    fn with_env<T>(vars: &[(&str, Option<&str>)], f: impl FnOnce() -> T) -> T {
        let saved: Vec<_> = vars
            .iter()
            .map(|(k, _)| (*k, std::env::var_os(k)))
            .collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe {
            for (k, v) in vars {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        let out = f();
        unsafe {
            for (k, v) in saved {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        out
    }

    /// The explicit overrides win on every platform.
    #[test]
    fn explicit_admission_and_broker_overrides_win_everywhere() {
        let _g = lock();
        let tmp = tempfile::tempdir().unwrap();
        let explicit = tmp.path().join("explicit");
        let broker = tmp.path().join("broker.toml");
        let (dir, config) = with_env(
            &[
                ("BLUT_ADMISSION_DIR", Some(explicit.to_str().unwrap())),
                ("BLUT_BROKER_CONFIG", Some(broker.to_str().unwrap())),
            ],
            || (admission_state_dir(), broker_config_path()),
        );
        assert_eq!(dir.unwrap(), explicit);
        assert_eq!(config, Some(broker));
    }

    #[cfg(not(windows))]
    #[test]
    fn admission_state_dir_precedence() {
        let _g = lock();
        let tmp = tempfile::tempdir().unwrap();
        let explicit = tmp.path().join("explicit");
        let state = tmp.path().join("state");
        let explicit_s = explicit.to_str().unwrap();
        let state_s = state.to_str().unwrap();
        let got = with_env(
            &[
                ("BLUT_ADMISSION_DIR", Some(explicit_s)),
                ("XDG_STATE_HOME", Some(state_s)),
            ],
            admission_state_dir,
        )
        .unwrap();
        assert_eq!(got, explicit);
        assert!(got.is_dir(), "the directory is created");
        let got = with_env(
            &[
                ("BLUT_ADMISSION_DIR", None),
                ("XDG_STATE_HOME", Some(state_s)),
                ("LAMU_TRAIN_DATA_DIR", Some("/nonexistent/other-install")),
            ],
            admission_state_dir,
        )
        .unwrap();
        assert_eq!(got, state.join("blut").join("admission"));
        let home = tmp.path().join("home");
        let got = with_env(
            &[
                ("BLUT_ADMISSION_DIR", None),
                ("XDG_STATE_HOME", None),
                ("HOME", Some(home.to_str().unwrap())),
            ],
            admission_state_dir,
        )
        .unwrap();
        assert_eq!(got, home.join(".local/state/blut/admission"));
        let err = with_env(
            &[("BLUT_ADMISSION_DIR", Some("relative/dir"))],
            admission_state_dir,
        )
        .expect_err("a relative dir is refused");
        assert!(err.to_string().contains("BLUT_ADMISSION_DIR"), "{err}");
    }

    #[cfg(not(windows))]
    #[test]
    fn broker_config_path_precedence() {
        let _g = lock();
        let got = with_env(
            &[
                ("BLUT_BROKER_CONFIG", Some("/x/broker.toml")),
                ("XDG_CONFIG_HOME", Some("/cfg")),
            ],
            broker_config_path,
        );
        assert_eq!(got, Some(PathBuf::from("/x/broker.toml")));
        let got = with_env(
            &[
                ("BLUT_BROKER_CONFIG", None),
                ("XDG_CONFIG_HOME", Some("/cfg")),
            ],
            broker_config_path,
        );
        assert_eq!(got, Some(PathBuf::from("/cfg/blut/broker.toml")));
        let got = with_env(
            &[
                ("BLUT_BROKER_CONFIG", None),
                ("XDG_CONFIG_HOME", None),
                ("HOME", Some("/home/someone")),
            ],
            broker_config_path,
        );
        assert_eq!(
            got,
            Some(PathBuf::from("/home/someone/.config/blut/broker.toml"))
        );
    }

    /// allowlist-audit.md: the export boundary takes every spelling the
    /// jobs root has had as a jobs root. Each variable as set (a `LAMU_*`
    /// fallback too, where its `BLUT_*` name wins) and the new and pre-0.4
    /// defaults under the data directory and under `~/.local/share`.
    #[test]
    fn every_spelling_of_the_jobs_root_is_named() {
        let _g = lock();
        let spellings = with_env(
            &[
                ("BLUT_TRAIN_JOBS_DIR", Some("/b/jobs")),
                ("LAMU_TRAIN_JOBS_DIR", Some("/l/jobs")),
                ("BLUT_TRAIN_DATA_DIR", Some("/bd")),
                ("LAMU_TRAIN_DATA_DIR", Some("/ld")),
                ("XDG_DATA_HOME", Some("/xdg")),
                ("HOME", Some("/h")),
            ],
            jobs_dir_spellings,
        );
        for expected in [
            "/b/jobs",
            "/l/jobs",
            "/bd/train-jobs",
            "/ld/train-jobs",
            "/xdg/blut/train-jobs",
            "/xdg/lamu/train-jobs",
            "/h/.local/share/blut/train-jobs",
            "/h/.local/share/lamu/train-jobs",
        ] {
            assert!(
                spellings.contains(&PathBuf::from(expected)),
                "{expected}: {spellings:?}"
            );
        }
        assert!(spellings.iter().all(|path| path.is_absolute()));
        let mut sorted = spellings.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, spellings);
    }

    #[test]
    fn jobs_dir_respects_env() {
        let _g = lock();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", "/tmp/lamu-jobs-test");
        }
        assert_eq!(jobs_dir().unwrap(), PathBuf::from("/tmp/lamu-jobs-test"));
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    #[test]
    fn jobs_dir_default_under_data_local() {
        let _g = lock();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::remove_var("LAMU_TRAIN_JOBS_DIR");
        }
        let p = jobs_dir().unwrap();
        // The new default, or the pre-0.4 one on a machine that still has it.
        assert!(
            p.ends_with("blut/train-jobs") || p.ends_with("lamu/train-jobs"),
            "{}",
            p.display()
        );
        unsafe {
            if let Some(v) = prev {
                std::env::set_var("LAMU_TRAIN_JOBS_DIR", v);
            }
        }
    }

    #[test]
    fn job_dir_creates_subdir() {
        let _g = lock();
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }
        let dir = job_dir("test-job-123").unwrap();
        assert!(dir.exists() && dir.is_dir());
        assert_eq!(dir.file_name().unwrap(), "test-job-123");
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    #[test]
    fn resolve_python_respects_env() {
        let _g = lock();
        let prev = std::env::var("LAMU_TRAIN_PYTHON").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_PYTHON", "/usr/bin/python7");
        }
        assert_eq!(resolve_python().unwrap(), PathBuf::from("/usr/bin/python7"));
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_PYTHON", v),
                None => std::env::remove_var("LAMU_TRAIN_PYTHON"),
            }
        }
    }

    #[test]
    fn resolve_trainer_errors_without_python_in_engine() {
        // Engine carve (v1.0): the engine ships ZERO python — the generic
        // `trainer.py` moved to `blut-backends`. With no override and no
        // checked-in `python/trainer.py`, resolution must fail-closed with a
        // clear error (not silently succeed).
        //
        // No env mutation and no lock: the override is a parameter. The
        // previous form wrote LAMU_TRAINER_PY with `unsafe { set_var }`, which
        // races every concurrent env reader in the suite and failed on CI while
        // passing locally.
        let err = resolve_trainer_script_with(None)
            .expect_err("pure engine ships no trainer.py — resolution must error");
        assert!(
            err.to_string().contains("trainer.py not found"),
            "got: {err}"
        );
    }

    #[test]
    fn resolve_trainer_respects_env() {
        // Same reason: the override is passed in, not written to the process
        // environment.
        assert_eq!(
            resolve_trainer_script_with(Some("/some/custom/trainer.py".to_string())).unwrap(),
            PathBuf::from("/some/custom/trainer.py")
        );
    }

    /// Base directories under `dir`, as on Linux with every `$XDG_*` set.
    fn bases_in(dir: &Path) -> Bases {
        Bases {
            home: Some(dir.join("home")),
            data: Some(dir.join("data")),
            config: Some(dir.join("config")),
            state: Some(dir.join("state")),
            cache: Some(dir.join("cache")),
        }
    }

    fn env_of(
        pairs: &'static [(&'static str, &'static str)],
        root: Option<PathBuf>,
    ) -> impl Fn(&str) -> Option<OsString> {
        move |name: &str| -> Option<OsString> {
            if name == "LAMU_TRAIN_DATA_DIR" {
                return root.clone().map(PathBuf::into_os_string);
            }
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.into())
        }
    }

    #[test]
    fn every_store_has_exactly_one_row() {
        use std::collections::HashSet;
        let mut seen = HashSet::new();
        for spec in STORES {
            assert!(seen.insert(spec.store), "{:?} twice", spec.store);
            assert!(spec.new.1.starts_with("blut/"), "{:?}", spec.store);
        }
        // `spec` panics on a store without a row.
        for store in [Store::Jobs, Store::NotifyCursors, Store::Datasets] {
            let _ = store.what();
        }
    }

    /// 0.4 moved the defaults to XDG locations under `blut/`. A pre-0.4
    /// store stays in use while the new location is absent; the plan names
    /// it, `migrate` moves it, and the new location wins from then on.
    #[test]
    fn a_pre_0_4_store_stays_in_use_until_migrated() {
        let td = tempfile::tempdir().unwrap();
        let bases = bases_in(td.path());
        let none = env_of(&[], None);
        let jobs = spec(Store::Jobs);
        // Joined as the code joins them, so the note's path has the same
        // separators on Windows.
        let new = td.path().join("data").join("blut/train-jobs");
        let old = td.path().join("data").join("lamu/train-jobs");

        // Fresh: the new location, nothing to move.
        assert_eq!(resolve_default(jobs, &bases), Some((new.clone(), false)));
        assert!(migration_plan_in(&none, &bases).is_empty());

        std::fs::create_dir_all(old.join("job-1")).unwrap();
        std::fs::write(old.join("job-1/status.jsonl"), "{}\n").unwrap();
        assert_eq!(resolve_default(jobs, &bases), Some((old.clone(), true)));
        let plan = migration_plan_in(&none, &bases);
        assert_eq!(
            plan.moves,
            vec![Move {
                store: Store::Jobs,
                kind: MoveKind::Legacy,
                from: old.clone(),
                to: new.clone(),
                variable: Some("BLUT_TRAIN_JOBS_DIR"),
            }]
        );
        let note = old_locations_note(&plan).unwrap();
        assert!(note.contains("blut doctor"), "{note}");
        assert!(note.contains(&old.display().to_string()), "{note}");

        // A store's own variable decides: nothing to move.
        let pinned = env_of(&[("LAMU_TRAIN_JOBS_DIR", "/elsewhere")], None);
        assert!(migration_plan_in(&pinned, &bases).is_empty());

        let done = migrate(&plan);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].1, MoveOutcome::Moved);
        assert!(new.join("job-1/status.jsonl").is_file());
        assert!(!old.exists());
        assert_eq!(resolve_default(jobs, &bases), Some((new, false)));
        assert!(migration_plan_in(&none, &bases).is_empty());
        assert!(old_locations_note(&migration_plan_in(&none, &bases)).is_none());
    }

    /// The new location exists as well: it wins, and the old one is left
    /// alone (never merged).
    #[test]
    fn the_new_location_wins_once_it_exists() {
        let td = tempfile::tempdir().unwrap();
        let bases = bases_in(td.path());
        std::fs::create_dir_all(td.path().join("home/.blut")).unwrap();
        std::fs::write(td.path().join("home/.blut/sla.toml"), "old").unwrap();
        std::fs::create_dir_all(td.path().join("config/blut")).unwrap();
        std::fs::write(td.path().join("config/blut/sla.toml"), "new").unwrap();
        assert_eq!(
            resolve_default(spec(Store::SlaRules), &bases),
            Some((td.path().join("config/blut/sla.toml"), false))
        );
        assert!(migration_plan_in(&env_of(&[], None), &bases).is_empty());
    }

    /// A SQLite database moves with its write-ahead log; a target that holds
    /// something is refused with a hint naming the variable, and nothing
    /// moves.
    #[test]
    fn migrate_moves_a_database_with_its_log_and_refuses_an_occupied_target() {
        let td = tempfile::tempdir().unwrap();
        let from = td.path().join("old/registry.db");
        let to = td.path().join("new/registry.db");
        std::fs::create_dir_all(from.parent().unwrap()).unwrap();
        std::fs::write(&from, "db").unwrap();
        std::fs::write(td.path().join("old/registry.db-wal"), "wal").unwrap();
        let m = Move {
            store: Store::Registry,
            kind: MoveKind::Legacy,
            from: from.clone(),
            to: to.clone(),
            variable: Some("BLUT_REGISTRY_DB"),
        };
        let plan = MigrationPlan {
            moves: vec![m.clone()],
            kept: vec![],
        };

        // Occupied: refused, nothing moved.
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::write(td.path().join("new/registry.db-wal"), "other").unwrap();
        let MoveOutcome::Refused { reason, hint } = &migrate(&plan)[0].1 else {
            panic!("an occupied target must be refused");
        };
        assert!(reason.contains("already exists"), "{reason}");
        assert!(hint.contains("BLUT_REGISTRY_DB="), "{hint}");
        assert!(from.is_file() && td.path().join("old/registry.db-wal").is_file());

        // An empty leftover is replaced.
        std::fs::write(td.path().join("new/registry.db-wal"), "").unwrap();
        assert_eq!(migrate(&plan)[0].1, MoveOutcome::Moved);
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "db");
        assert_eq!(
            std::fs::read_to_string(td.path().join("new/registry.db-wal")).unwrap(),
            "wal"
        );
        assert!(!from.exists());
    }

    /// E2E follow-up: an install that already set `$LAMU_TRAIN_DATA_DIR`
    /// saw empty jobs and registries once the variable rooted every store,
    /// with no word. The stores left behind are in the plan, with the
    /// variable that points back at them.
    #[test]
    fn stores_left_behind_by_the_state_root_are_named() {
        let td = tempfile::tempdir().unwrap();
        let bases = bases_in(td.path());
        let (home, data, config, root) = (
            td.path().join("home"),
            td.path().join("data"),
            td.path().join("config"),
            td.path().join("root"),
        );
        // Old data: a job, a registry with a row, a policy file.
        std::fs::create_dir_all(data.join("lamu/train-jobs/job-1")).unwrap();
        std::fs::write(data.join("lamu/train-jobs/job-1/status.jsonl"), "{}\n").unwrap();
        std::fs::create_dir_all(home.join(".blut")).unwrap();
        let reg = rusqlite::Connection::open(home.join(".blut/registry.db")).unwrap();
        reg.execute_batch("CREATE TABLE t (x); INSERT INTO t VALUES (1);")
            .unwrap();
        drop(reg);
        std::fs::create_dir_all(config.join("lamu")).unwrap();
        std::fs::write(config.join("lamu/train-policy.toml"), "x = 1\n").unwrap();
        // The root exists (it held materialized training data) and an earlier
        // command created an empty registry and an empty jobs tree in it.
        std::fs::create_dir_all(root.join("train-jobs/empty")).unwrap();
        let empty = rusqlite::Connection::open(root.join("registry.db")).unwrap();
        empty.execute_batch("CREATE TABLE t (x);").unwrap();
        drop(empty);

        let stranded = |env: &dyn Fn(&str) -> Option<OsString>| -> Vec<(&'static str, PathBuf)> {
            migration_plan_in(env, &bases)
                .moves
                .into_iter()
                .inspect(|m| assert_eq!(m.kind, MoveKind::Stranded))
                .map(|m| (m.variable.unwrap(), m.from))
                .collect()
        };

        let got = stranded(&env_of(&[], Some(root.clone())));
        assert_eq!(
            got,
            vec![
                ("BLUT_TRAIN_JOBS_DIR", data.join("lamu/train-jobs")),
                ("BLUT_REGISTRY_DB", home.join(".blut/registry.db")),
                ("BLUT_TRAIN_POLICY", config.join("lamu/train-policy.toml")),
            ]
        );
        let note = old_locations_note(&migration_plan_in(&env_of(&[], Some(root.clone())), &bases))
            .unwrap();
        assert!(
            note.contains("BLUT_TRAIN_DATA_DIR") && note.contains("2 more"),
            "{note}"
        );

        // A store's own variable decides for it...
        let got = stranded(&env_of(
            &[("LAMU_TRAIN_JOBS_DIR", "/elsewhere")],
            Some(root.clone()),
        ));
        assert!(
            got.iter().all(|(v, _)| *v != "BLUT_TRAIN_JOBS_DIR"),
            "{got:?}"
        );
        // ...under either of its names.
        let got = stranded(&env_of(
            &[("BLUT_TRAIN_JOBS_DIR", "/elsewhere")],
            Some(root.clone()),
        ));
        assert!(
            got.iter().all(|(v, _)| *v != "BLUT_TRAIN_JOBS_DIR"),
            "{got:?}"
        );

        // A store already in use under the root is not stranded.
        std::fs::write(root.join("train-policy.toml"), "y = 2\n").unwrap();
        let reg = rusqlite::Connection::open(root.join("registry.db")).unwrap();
        reg.execute("INSERT INTO t VALUES (2)", []).unwrap();
        drop(reg);
        let got = stranded(&env_of(&[], Some(root.clone())));
        let named: Vec<&str> = got.iter().map(|(v, _)| *v).collect();
        assert_eq!(named, vec!["BLUT_TRAIN_JOBS_DIR"]);
    }

    /// A non-UTF-8 jobs dir was read with `env::var(..).ok()`, so it was
    /// dropped and jobs silently went to the default
    /// `~/.local/share/lamu/train-jobs`. It cannot be honoured either (job
    /// paths are recorded in JSON), so it is refused, naming the variable.
    #[cfg(unix)]
    #[test]
    fn a_non_utf8_jobs_dir_is_refused_not_ignored() {
        use std::os::unix::ffi::OsStrExt;
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = std::ffi::OsStr::from_bytes(b"/nonexistent/jobs-\xff");
        let prev = std::env::var_os("LAMU_TRAIN_JOBS_DIR");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("LAMU_TRAIN_JOBS_DIR", dir) };
        let got = jobs_dir();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        let err = got.expect_err("must refuse, not fall back").to_string();
        assert!(err.contains("LAMU_TRAIN_JOBS_DIR"), "{err}");
    }
}
