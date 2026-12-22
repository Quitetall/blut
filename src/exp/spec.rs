// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads, checks and finds `experiment.toml` and the arm files
//! (docs/EXPERIMENTS.md §4 and §9 "EX-spec").
//!
//! A spec directory holds:
//!
//! - `experiment.toml`, the experiment (schema `blut.experiment/v1`);
//! - `arms/<arm>.toml` or `arms/<arm>/arm.toml`, one arm each (`blut.arm/v1`);
//! - `spaces/*.yaml`, search spaces.
//!
//! Reading is strict: an unknown key is an error, and every error is collected
//! before anything is reported. [`parse_experiment`] and [`parse_arm`] read the
//! text alone. [`validate`] then checks the experiment against this binary's
//! cookbooks and its spec directory, and [`check_arm`] an arm against its
//! experiment. Arms are only read here; `exp arm` resolves them.
//!
//! [`suite_hash`] is the one implementation of an experiment's suite hash, and
//! [`declared`] builds the ledger record that declares an experiment.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::cookbook::{
    ArgDecl, NODE_RECIPE, NodeDecl, OutputDecl, SCRIPT_COOKBOOK_PREFIX, node_ref,
};
use blut_types::experiment::{
    ARM_SCHEMA, ApprovalRule, ArmFamily, ArmRules, ArmScript, ArmSpec, Author, AuthorKind,
    BudgetSpec, Direction, EXPERIMENT_SCHEMA, EarlyStopSpec, ExpRecord, ExperimentDeclared,
    ExperimentSpec, FindingLevel, GeneratorRecord, MetricPolicy, MetricRole, MetricSet,
    PRIORITY_MAX, PRIORITY_MIN, ParentRef, PreflightSpec, PromotionPolicy, Replication,
    RescoreChampion, RetryCause, RetrySpec, ScriptTarget, SeedPolicy, SeedSpec, StatsLevel,
    StatsPolicy, StopRule, SuitePins, SuiteSpec, TargetRule, TrackHints, TrialKeys, UsePolicy,
    is_reserved_arm_name, is_valid_arm_name, is_valid_exp_name, is_valid_seed,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::cookbooks::manifest::{DeclSite, parse_args_table, validate_node};
use crate::exp::ids;
use crate::exp::ledger::ExpLedger;
use crate::framework::{Catalog, CompiledPlan};
use crate::recipes::recipe::{PathStatus, RecipeDef, closest_name, schema_path_status};
use crate::tenant::Tenant;

mod arm;
mod check;
mod experiment;
mod hash;
mod layout;
pub use arm::{check_arm, parse_arm};
use check::{compile, seed_errors};
pub use check::{recipe_stages, validate};
pub use experiment::{parse_experiment, script_model_stage};
use experiment::{read_args, read_smoke};
pub use hash::{
    ResolveDataset, declared, declared_with, policy_hash, suite_canonical, suite_canonical_with,
    suite_hash,
};
use hash::{get_dotted, suite_compile_args};
pub use layout::{
    FoundSpec, SpecSearch, SpecSource, arm_path, arm_paths, find_spec_dir, latest_declared,
    load_arm, load_experiment, project_root, space_paths, tenant_key,
};

/// The experiment's file in its spec directory.
pub const EXPERIMENT_FILE: &str = "experiment.toml";
/// The folder of arm files in a spec directory.
pub const ARMS_DIR: &str = "arms";
/// The file of an arm that has a folder of its own: `arms/<arm>/arm.toml`.
pub const ARM_FILE: &str = "arm.toml";
/// The folder of search spaces in a spec directory.
pub const SPACES_DIR: &str = "spaces";
/// The folder, in a project, that holds its spec directories.
pub const EXPERIMENTS_DIR: &str = "experiments";
/// The variable whose `<exp>` subfolder is a spec directory.
pub const EXP_DIR_ENV: &str = "BLUT_EXP_DIR";

/// The node id of a script target: its model stage is `exp-<experiment>.train`.
const SCRIPT_NODE_ID: &str = "train";
/// The output of a script target that holds the model.
const MODEL_OUTPUT: &str = "model";
/// The trial key of a script: a node takes its seed as `seed`.
const SCRIPT_SEED_ARG: &str = "seed";
/// What a suite recipe's model argument holds while the suite is compiled to
/// read its stages. A trial puts the checkpoint's path there.
const MODEL_PLACEHOLDER: &str = "/blut/model";

// ── errors ──────────────────────────────────────────────────────────

/// Everything wrong with one spec file.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecErrors {
    /// The file. Empty for text that was not read from a file.
    pub file: PathBuf,
    /// Every problem, in the order found.
    pub errors: Vec<String>,
}

impl SpecErrors {
    /// `errors` of `file`.
    pub fn new(file: impl Into<PathBuf>, errors: Vec<String>) -> Self {
        Self {
            file: file.into(),
            errors,
        }
    }

    fn at(mut self, file: &Path) -> Self {
        self.file = file.to_path_buf();
        self
    }
}

impl fmt::Display for SpecErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.errors.len();
        let what = if n == 1 { "problem" } else { "problems" };
        if self.file.as_os_str().is_empty() {
            write!(f, "{n} {what}:")?;
        } else {
            write!(f, "{}: {n} {what}:", self.file.display())?;
        }
        for error in &self.errors {
            write!(f, "\n  - {error}")?;
        }
        Ok(())
    }
}

impl std::error::Error for SpecErrors {}

/// What [`validate`] found: errors stop a submit; warnings are printed.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Checked {
    /// What must be fixed.
    pub errors: Vec<String>,
    /// What a person should know.
    pub warnings: Vec<String>,
}

impl Checked {
    /// Whether nothing must be fixed.
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

// ── reading TOML ────────────────────────────────────────────────────

type Spanned = toml::Spanned<toml::Value>;

/// The 1-based line of byte `offset` in `text`.
fn line_of(text: &str, offset: usize) -> usize {
    text.get(..offset.min(text.len()))
        .map_or(1, |head| head.bytes().filter(|b| *b == b'\n').count() + 1)
}

/// Reads one file's keys and tables, collecting every error.
struct Reader<'a> {
    text: &'a str,
    errors: Vec<String>,
}

impl<'a> Reader<'a> {
    /// The top-level keys of `text`, or the one error that stops TOML itself.
    fn open(text: &'a str) -> Result<(Self, BTreeMap<String, Spanned>), Vec<String>> {
        match toml::from_str::<BTreeMap<String, Spanned>>(text) {
            Ok(doc) => Ok((
                Self {
                    text,
                    errors: Vec::new(),
                },
                doc,
            )),
            Err(error) => {
                let message = error.message().trim().to_string();
                Err(vec![match error.span() {
                    Some(span) => format!("line {}: {message}", line_of(text, span.start)),
                    None => message,
                }])
            }
        }
    }

    fn line(&self, value: &Spanned) -> usize {
        line_of(self.text, value.span().start)
    }

    fn error(&mut self, message: impl Into<String>) {
        self.errors.push(message.into());
    }

    /// The value of `result`; `None` when it is an error, which is recorded.
    fn keep<T>(&mut self, result: Result<T, String>) -> Option<T> {
        result.map_err(|error| self.error(error)).ok()
    }

    /// An optional value read by `read`; `None` when reading it failed.
    fn keep_opt<V, T>(
        &mut self,
        value: Option<V>,
        read: impl FnOnce(V) -> Result<T, String>,
    ) -> Option<Option<T>> {
        let result = value.map(read).transpose();
        self.keep(result)
    }

    /// Read `value`, the key or table `what`, as `T`.
    fn read<T: DeserializeOwned>(&mut self, what: &str, value: Spanned) -> Option<T> {
        let line = self.line(&value);
        match T::deserialize(value.into_inner()) {
            Ok(read) => Some(read),
            Err(error) => {
                self.error(format!("{what} (line {line}): {}", error.message().trim()));
                None
            }
        }
    }

    /// An unknown top-level key, with the closest known one.
    fn unknown(&mut self, key: &str, value: &Spanned, known: &[&str]) {
        let line = self.line(value);
        let hint = closest_name(key, known.iter().copied())
            .map(|close| format!("; did you mean `{close}`?"))
            .unwrap_or_default();
        self.error(format!("unknown key `{key}` (line {line}){hint}"));
    }

    /// The `schema` key, which must be exactly `expected`.
    fn schema(&mut self, value: Option<Spanned>, expected: &str) {
        let Some(value) = value else {
            self.error(format!(
                "`schema` is missing: write schema = \"{expected}\""
            ));
            return;
        };
        if let Some(schema) = self.read::<String>("`schema`", value)
            && schema != expected
        {
            self.error(format!(
                "schema = \"{schema}\" is not a version this binary reads; it reads \"{expected}\""
            ));
        }
    }
}

/// `value` as JSON. Dates and non-finite numbers have no JSON form.
fn toml_to_json(value: &toml::Value) -> Result<Value, String> {
    Ok(match value {
        toml::Value::String(text) => Value::String(text.clone()),
        toml::Value::Integer(n) => Value::from(*n),
        toml::Value::Float(x) => serde_json::Number::from_f64(*x)
            .map(Value::Number)
            .ok_or_else(|| format!("{x} is not a finite number"))?,
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(date) => {
            return Err(format!(
                "{date} is a TOML date; write it as a quoted string"
            ));
        }
        toml::Value::Array(items) => {
            Value::Array(items.iter().map(toml_to_json).collect::<Result<_, _>>()?)
        }
        toml::Value::Table(table) => Value::Object(table_to_json(table)?),
    })
}

fn table_to_json(table: &toml::Table) -> Result<Map<String, Value>, String> {
    table
        .iter()
        .map(|(key, value)| Ok((key.clone(), toml_to_json(value)?)))
        .collect()
}

/// A program and its arguments: a list of strings, never a shell string.
fn run_list(value: toml::Value, what: &str) -> Result<Vec<String>, String> {
    match value {
        toml::Value::String(text) => {
            let words: Vec<String> = text
                .split_whitespace()
                .map(|word| toml::Value::String(word.to_string()).to_string())
                .collect();
            Err(format!(
                "{what} `run` is a list, never a shell string: write run = [{}]",
                words.join(", ")
            ))
        }
        toml::Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                toml::Value::String(word) => Ok(word),
                other => Err(format!(
                    "{what} `run` holds only strings, not {}",
                    other.type_str()
                )),
            })
            .collect(),
        other => Err(format!(
            "{what} `run` is a list of strings, not {}",
            other.type_str()
        )),
    }
}

/// A seed list: integers from 0 to `i64::MAX`.
fn seed_list(values: Vec<toml::Value>, what: &str) -> Result<Vec<u64>, String> {
    values
        .into_iter()
        .map(|value| match value {
            toml::Value::Integer(n) => {
                u64::try_from(n).map_err(|_| format!("{what}: seed {n} is negative"))
            }
            other => Err(format!(
                "{what}: a seed is an integer from 0 to {}, not {}",
                i64::MAX,
                other.type_str()
            )),
        })
        .collect()
}

/// Seconds, from an integer or a duration such as `90m` or `1h 30m`.
fn duration_secs(value: &toml::Value, what: &str) -> Result<u64, String> {
    match value {
        toml::Value::Integer(n) => {
            u64::try_from(*n).map_err(|_| format!("{what} = {n} is negative"))
        }
        toml::Value::String(text) => crate::human_duration::parse(text)
            .map(|duration| duration.as_secs())
            .map_err(|error| format!("{what} = \"{text}\": {error}")),
        other => Err(format!(
            "{what} is a duration such as \"2h\", not {}",
            other.type_str()
        )),
    }
}

fn parse_needs(text: &str, what: &str) -> Result<ResourceNeeds, String> {
    text.parse::<ResourceNeeds>()
        .map_err(|error| format!("{what} = \"{text}\": {error}"))
}

/// Whether `entry` reads `file:function`.
fn is_entry(entry: &str) -> bool {
    entry
        .rsplit_once(':')
        .is_some_and(|(file, function)| !file.trim().is_empty() && !function.trim().is_empty())
}

/// The names of the `(name, set)` pairs that are set.
fn set_keys<'k>(pairs: &[(&'k str, bool)]) -> Vec<&'k str> {
    pairs
        .iter()
        .filter_map(|(key, set)| set.then_some(*key))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::arm::is_placeholder;
    use super::hash::{replace_pins, set_dotted};
    use super::*;

    #[test]
    fn lines_count_from_one() {
        assert_eq!(line_of("a\nb\nc", 0), 1);
        assert_eq!(line_of("a\nb\nc", 2), 2);
        assert_eq!(line_of("a\nb\nc", 99), 3);
    }

    #[test]
    fn dotted_paths_read_and_write() {
        let mut args = json!({"a": {"b": 1}, "f": 0});
        assert_eq!(get_dotted(&args, "a.b"), Some(&json!(1)));
        assert_eq!(get_dotted(&args, "a.c"), None);
        set_dotted(&mut args, "a.c.d", json!(2));
        set_dotted(&mut args, "e", json!(3));
        set_dotted(&mut args, "f.g", json!(4));
        assert_eq!(
            args,
            json!({"a": {"b": 1, "c": {"d": 2}}, "e": 3, "f": {"g": 4}})
        );
    }

    #[test]
    fn placeholders_are_not_hypotheses() {
        for text in ["", "  ", "TODO", "todo", "<TODO>", "TODO: say why"] {
            assert!(is_placeholder(text), "{text:?}");
        }
        for text in ["wider is better", "Todoist-style batching helps"] {
            assert!(!is_placeholder(text), "{text:?}");
        }
    }

    #[test]
    fn durations_take_seconds_or_text() {
        let secs = |value: toml::Value| duration_secs(&value, "t");
        assert_eq!(secs(toml::Value::Integer(90)), Ok(90));
        assert_eq!(secs(toml::Value::String("1h 30m".into())), Ok(5400));
        assert!(secs(toml::Value::Integer(-1)).is_err());
        assert!(secs(toml::Value::Boolean(true)).is_err());
    }

    #[test]
    fn a_suite_entry_is_file_and_function() {
        assert!(is_entry("score.py:score"));
        assert!(!is_entry("score.py"));
        assert!(!is_entry(":score"));
        assert!(!is_entry("score.py:"));
    }

    #[test]
    fn dataset_handles_are_replaced_at_any_depth() {
        let args = json!({"a": "dataset://x@1", "b": ["dataset://y@2", "plain"], "c": {"d": 1}});
        let replaced = replace_pins(&args, &mut |uri: &str| Ok(format!("sha-of-{uri}"))).unwrap();
        assert_eq!(
            replaced,
            json!({
                "a": "sha-of-dataset://x@1",
                "b": ["sha-of-dataset://y@2", "plain"],
                "c": {"d": 1},
            })
        );
    }
}
