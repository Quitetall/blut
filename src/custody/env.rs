// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The environment a stage process starts with (docs/EXPORT_BOUNDARY.md
//! §3.2), which a leaf's `$NAME` expands from.
//!
//! A stage the engine runs in-process, or as a trainer, starts with the
//! launching process's environment and the run-facts variables, which win.
//! A command node starts with less ([`StageEnv::command`], what
//! `commands::stage` gives it): the base variables of the launching process
//! (`PATH`, `HOME`, `USER`, `LANG`, `TMPDIR`), its `env_pass` names, its
//! literal `env`, then the run-facts variables. A variable of the launching
//! process that the node is not passed is unset in it, so the judge reads
//! the node's text with that environment, not the launch's.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

/// The environment a launch's stages start with: the launching process's
/// own (or, for a node another host runs, that host's), with the run-facts
/// variables every process of the run is handed, which win.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageEnv {
    vars: BTreeMap<String, String>,
    /// The names of the run-facts variables: the engine sets them on every
    /// process, a command node's included, last.
    run: BTreeSet<String>,
}

impl StageEnv {
    /// The environment of a launch from a process whose environment is
    /// `process`, whose run-facts variables are `run_env`.
    pub fn new(
        process: impl IntoIterator<Item = (String, String)>,
        run_env: &[(String, String)],
    ) -> Self {
        let mut vars: BTreeMap<String, String> = process.into_iter().collect();
        vars.extend(run_env.iter().cloned());
        Self {
            vars,
            run: run_env.iter().map(|(name, _)| name.clone()).collect(),
        }
    }

    /// The environment a stage of a run from this process starts with:
    /// this process's environment, then `run_env`.
    pub fn of_process(run_env: &[(String, String)]) -> Self {
        Self::new(
            std::env::vars_os().map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            }),
            run_env,
        )
    }

    /// Every variable a stage that is not a command node starts with.
    pub fn vars(&self) -> &BTreeMap<String, String> {
        &self.vars
    }

    /// The value of `name` a stage that is not a command node is handed.
    pub fn get(&self, name: &str) -> Option<&String> {
        self.vars.get(name)
    }

    /// The environment the command node `node` (an object with a `shell`
    /// or an `argv`) starts with: the base variables of the launching
    /// process, its `env_pass` names, its literal `env`, then the run-facts
    /// variables, as `commands::stage` builds it. Nothing else of the
    /// launching process reaches it.
    pub fn command(&self, node: &Map<String, Value>) -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        let mut pass = |name: &str| {
            if let Some(value) = self.vars.get(name) {
                env.insert(name.to_string(), value.clone());
            }
        };
        for name in crate::commands::stage::BASE_ENV {
            pass(name);
        }
        if let Some(Value::Array(passed)) = node.get("env_pass") {
            for name in passed.iter().filter_map(Value::as_str) {
                pass(name);
            }
        }
        if let Some(Value::Object(literal)) = node.get("env") {
            for (name, value) in literal {
                if let Some(value) = value.as_str() {
                    env.insert(name.clone(), value.to_string());
                }
            }
        }
        for name in &self.run {
            if let Some(value) = self.vars.get(name) {
                env.insert(name.clone(), value.clone());
            }
        }
        env
    }
}

/// A process environment with no run-facts variables (a test's, a judge
/// that knows none).
impl From<BTreeMap<String, String>> for StageEnv {
    fn from(vars: BTreeMap<String, String>) -> Self {
        Self {
            vars,
            run: BTreeSet::new(),
        }
    }
}

/// Whether `object` is a command node's: it holds a `shell` or an `argv`.
pub(crate) fn is_command(object: &Map<String, Value>) -> bool {
    object.contains_key("shell") || object.contains_key("argv")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// R2.1: a command node starts with the base variables, its `env_pass`
    /// names, its `env` and the run facts, which win; nothing else of the
    /// launching process.
    #[test]
    fn a_command_node_gets_only_what_it_is_passed() {
        let env = StageEnv::new(
            [
                ("HOME".to_string(), "/home/u".to_string()),
                ("TERM".to_string(), "zz".to_string()),
                ("TOKEN".to_string(), "t".to_string()),
                ("BLUT_JOB_ID".to_string(), "stale".to_string()),
            ],
            &[("BLUT_JOB_ID".to_string(), "J".to_string())],
        );
        assert_eq!(env.get("TERM").map(String::as_str), Some("zz"));
        let node = json!({
            "shell": "x",
            "env_pass": ["TOKEN", "UNSET"],
            "env": {"Y": "cu", "BLUT_JOB_ID": "mine"},
        });
        let command = env.command(node.as_object().unwrap());
        assert_eq!(
            command,
            BTreeMap::from([
                ("BLUT_JOB_ID".to_string(), "J".to_string()),
                ("HOME".to_string(), "/home/u".to_string()),
                ("TOKEN".to_string(), "t".to_string()),
                ("Y".to_string(), "cu".to_string()),
            ])
        );
    }
}
