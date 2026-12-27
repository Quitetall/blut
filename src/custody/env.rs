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
//! the node's text with that environment, not the launch's. A command node
//! of a DAG file a command node hands to `blut run` starts with what that
//! outer node's environment gives it ([`StageEnv::nested`]).
//!
//! Some values are not known when the judge runs, so a reference to them
//! is unjudgeable ([`StageEnv::unknown`]):
//!
//! - the variables the engine sets on a process after its own `env` and
//!   `env_pass` (`commands::stage::ENGINE_ENV`: the checkpoint, drain and
//!   nested-launch variables and `CUDA_VISIBLE_DEVICES`), and on a `node`
//!   or `node_gpu` stage's program (`commands::node::stage::NODE_ENV`), but
//!   for the run facts, whose value the judge has;
//! - a variable of the launching process whose value is not UTF-8: a stage
//!   that inherits it gets its bytes, which no text the judge reads spells,
//!   and a command node is not handed it at all (`commands::stage`
//!   passes only UTF-8 values).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;

use serde_json::{Map, Value};

use super::shell;

/// The environment a launch's stages start with: the launching process's
/// own (or, for a node another host runs, that host's), with the run-facts
/// variables every process of the run is handed, which win.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageEnv {
    vars: BTreeMap<String, String>,
    /// The names of the run-facts variables: the engine sets them on every
    /// process, a command node's included, last.
    run: BTreeSet<String>,
    /// The names whose value a stage starts with is not known (module
    /// docs): a reference to one is unjudgeable.
    unknown: BTreeSet<String>,
    /// The names of the launching process whose value is not UTF-8: an
    /// `env_pass` entry naming one hands a stage bytes the judge cannot
    /// read.
    not_utf8: BTreeSet<String>,
}

impl StageEnv {
    /// The environment of a launch from a process whose environment is
    /// `process`, whose run-facts variables are `run_env`.
    pub fn new(
        process: impl IntoIterator<Item = (String, String)>,
        run_env: &[(String, String)],
    ) -> Self {
        Self::build(
            process.into_iter().map(|(name, value)| (name, Some(value))),
            run_env,
        )
    }

    /// The environment a stage of a run from this process starts with:
    /// this process's environment, then `run_env`.
    pub fn of_process(run_env: &[(String, String)]) -> Self {
        Self::of_os(std::env::vars_os(), run_env)
    }

    /// [`Self::new`] from a process environment that may not be UTF-8: a
    /// value that is not is left out and its name is unknown; a name that
    /// is not is left out (no `$NAME` spells it).
    pub fn of_os(
        process: impl IntoIterator<Item = (OsString, OsString)>,
        run_env: &[(String, String)],
    ) -> Self {
        Self::build(
            process.into_iter().filter_map(|(name, value)| {
                let name = name.into_string().ok()?;
                Some((name, value.into_string().ok()))
            }),
            run_env,
        )
    }

    /// `process` (a value `None` when it is not UTF-8), the engine's own
    /// variables left out as unknown, then `run_env`, which wins.
    fn build(
        process: impl Iterator<Item = (String, Option<String>)>,
        run_env: &[(String, String)],
    ) -> Self {
        let mut vars = BTreeMap::new();
        let mut not_utf8 = BTreeSet::new();
        for (name, value) in process {
            match value {
                Some(value) => {
                    vars.insert(name, value);
                }
                None => {
                    not_utf8.insert(name);
                }
            }
        }
        let mut unknown = not_utf8.clone();
        for name in crate::commands::stage::ENGINE_ENV {
            vars.remove(*name);
            unknown.insert((*name).to_string());
        }
        let run: BTreeSet<String> = run_env.iter().map(|(name, _)| name.clone()).collect();
        for (name, value) in run_env {
            vars.insert(name.clone(), value.clone());
            unknown.remove(name);
            not_utf8.remove(name);
        }
        Self {
            vars,
            run,
            unknown,
            not_utf8,
        }
    }

    /// Every variable a stage that is not a command node starts with.
    pub fn vars(&self) -> &BTreeMap<String, String> {
        &self.vars
    }

    /// The value of `name` a stage that is not a command node is handed.
    pub fn get(&self, name: &str) -> Option<&String> {
        self.vars.get(name)
    }

    /// The names whose value a stage starts with the judge does not know
    /// (module docs): a reference to one is unjudgeable.
    pub fn unknown(&self) -> &BTreeSet<String> {
        &self.unknown
    }

    /// The names of the launching process whose value is not UTF-8.
    pub fn not_utf8(&self) -> &BTreeSet<String> {
        &self.not_utf8
    }

    /// The environment the command node `node` (an object with a `shell`
    /// or an `argv`, or a node stage's args: `is_command`) starts with: the
    /// base variables of the launching process, its `env_pass` names, its
    /// literal `env`, then the run-facts variables, as `commands::stage`
    /// builds it. Nothing else of the launching process reaches it, and
    /// what the engine sets after the node's own is left out (unknown).
    pub fn command(&self, node: &Map<String, Value>) -> BTreeMap<String, String> {
        let mut env = command_env(&self.vars, node);
        for name in &self.run {
            if let Some(value) = self.vars.get(name) {
                env.insert(name.clone(), value.clone());
            }
        }
        env
    }

    /// The environment the command node `node` starts with when a process
    /// whose environment is `outer` runs it, such as a DAG file a command
    /// node hands to `blut run`: built from `outer` as [`Self::command`]
    /// builds it from the launching process, so a name `outer` does not
    /// hold is unset in it. The run-facts variables are left out: the run
    /// that process starts sets its own, whose values the judge does not
    /// know.
    pub fn nested(
        &self,
        outer: &BTreeMap<String, String>,
        node: &Map<String, Value>,
    ) -> BTreeMap<String, String> {
        let mut env = command_env(outer, node);
        for name in &self.run {
            env.remove(name);
        }
        env
    }

    /// Whether `env`, the environment a command node starts with
    /// ([`Self::command`], [`Self::nested`]), holds a variable a shell reads
    /// itself (`shell::assignable`: `BASH_ENV`, `BASH_FUNC_name%%`,
    /// `SHELLOPTS`, `HOME`, …) that the launch gave it: any such name but a
    /// base variable with the launching process's own value. A shell runs
    /// code or takes options from these before its script (bash sources
    /// `$BASH_ENV`, zsh `$HOME/.zshenv`), so a script read in such an
    /// environment is not read as its shell reads it. A `HOME` reaches a
    /// DAG file's nodes from the outer node that runs it, where it is
    /// another base (docs/EXPORT_BOUNDARY.md §3.3).
    pub(crate) fn sets_shell_reads(&self, env: &BTreeMap<String, String>) -> bool {
        env.iter().any(|(name, value)| {
            !shell::assignable(name)
                && !(crate::commands::stage::BASE_ENV.contains(&name.as_str())
                    && self.vars.get(name) == Some(value))
        })
    }
}

/// The environment `commands::stage` gives the command node `node` from a
/// process environment `vars`, before the run facts: the base variables,
/// its `env_pass` names and its literal `env`, but for what the engine sets
/// after them.
fn command_env(
    vars: &BTreeMap<String, String>,
    node: &Map<String, Value>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let mut pass = |name: &str| {
        if let Some(value) = vars.get(name) {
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
    for name in crate::commands::stage::ENGINE_ENV {
        env.remove(*name);
    }
    if is_node_args(node) {
        for name in crate::commands::node::stage::NODE_ENV {
            env.remove(*name);
        }
    }
    env
}

/// A process environment with no run-facts variables (a test's, a judge
/// that knows none).
impl From<BTreeMap<String, String>> for StageEnv {
    fn from(vars: BTreeMap<String, String>) -> Self {
        Self::new(vars, &[])
    }
}

/// Whether `object` is a command node's: it holds a `shell` or an `argv`,
/// or it is a `node` or `node_gpu` stage's args, which run a `run` argv or
/// a `call` ([`is_node_args`]).
pub(crate) fn is_command(object: &Map<String, Value>) -> bool {
    object.contains_key("shell") || object.contains_key("argv") || is_node_args(object)
}

/// Whether `object` may be a `node` or `node_gpu` stage's args
/// (`NodeArgs`): any object with a string `id` and a string `code`
/// snapshot. Its program is a `run` list (an argv) or a Python function
/// (`call`, handed its `args`, with no `run`), and the stage runs either
/// with a command node's environment, so the judge reads every such
/// object as a command node's, whichever it names (D1).
pub(crate) fn is_node_args(object: &Map<String, Value>) -> bool {
    object.get("id").is_some_and(Value::is_string)
        && object.get("code").is_some_and(Value::is_string)
}

/// Whether the member `key` of `object` is a command's argv: an `argv`, or
/// a node stage's `run` list ([`is_node_args`]).
pub(crate) fn is_argv(object: &Map<String, Value>, key: &str) -> bool {
    key == "argv"
        || (key == "run" && is_node_args(object) && object.get("run").is_some_and(Value::is_array))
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

    /// AL-E1, AL-E2: what the engine sets after a command's own variables
    /// (and a node stage on its program) is left out of the command's
    /// environment and of the stage environment, and is unknown; a run
    /// fact keeps its value.
    #[test]
    fn what_the_engine_sets_is_unknown() {
        let env = StageEnv::new(
            [
                ("BLUT_CHECKPOINT_DIR".to_string(), "/srv/pub".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "0".to_string()),
                ("BLUT_OUT_DIR".to_string(), "/srv/pub".to_string()),
                ("PATH".to_string(), "/bin".to_string()),
            ],
            &[("BLUT_SEED".to_string(), "7".to_string())],
        );
        assert_eq!(env.get("BLUT_CHECKPOINT_DIR"), None);
        assert!(env.unknown().contains("BLUT_CHECKPOINT_DIR"));
        assert!(env.unknown().contains("CUDA_VISIBLE_DEVICES"));
        assert!(!env.unknown().contains("BLUT_SEED"));
        let command = json!({
            "argv": ["x"],
            "env": {"BLUT_PARENT_LEASE": "/srv/pub", "OK": "1"},
            "env_pass": ["BLUT_CHECKPOINT_DIR", "BLUT_OUT_DIR"],
        });
        let command = env.command(command.as_object().unwrap());
        assert_eq!(
            command.keys().collect::<Vec<_>>(),
            ["BLUT_OUT_DIR", "BLUT_SEED", "OK", "PATH"]
        );
        let node = json!({
            "v": 1, "id": "cb:n", "code": "c", "run": ["python", "t.py"],
            "env_pass": ["BLUT_OUT_DIR"],
        });
        assert!(is_command(node.as_object().unwrap()));
        let node = env.command(node.as_object().unwrap());
        assert_eq!(node.keys().collect::<Vec<_>>(), ["BLUT_SEED"]);
    }

    /// Review round 3: a command's environment sets a variable a shell
    /// reads itself when it holds one but a base variable with the
    /// launching process's own value: the process's `HOME` is the host's,
    /// a `HOME` an outer node set, `BASH_ENV`, `BASH_FUNC_name%%`,
    /// `SHELLOPTS` and `BASHOPTS` are the launch's. EXP-3: the launching
    /// process's own `SSH_CLIENT` and `SSH2_CLIENT` (blut started from an
    /// SSH session) are no base variable: a command starts without them,
    /// so Debian's bash sources no `~/.bashrc` for its `bash -c`.
    #[test]
    fn a_shell_read_name_is_the_launchs_unless_it_is_the_processs_base() {
        let env = StageEnv::new(
            [
                ("HOME".to_string(), "/home/u".to_string()),
                ("PATH".to_string(), "/bin".to_string()),
                ("BASH_ENV".to_string(), "/srv/f".to_string()),
                ("SSH_CLIENT".to_string(), "10.0.0.1 5022 22".to_string()),
                ("SSH2_CLIENT".to_string(), "10.0.0.1 5022 22".to_string()),
            ],
            &[("BLUT_SEED".to_string(), "7".to_string())],
        );
        let of = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs
                .iter()
                .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
                .collect()
        };
        let node = json!({"shell": "x"});
        let started = env.command(node.as_object().unwrap());
        assert!(!env.sets_shell_reads(&started));
        assert!(
            !started.contains_key("SSH_CLIENT") && !started.contains_key("SSH2_CLIENT"),
            "{started:?}"
        );
        assert!(!env.sets_shell_reads(&of(&[("HOME", "/home/u"), ("PATH", "/srv/bin")])));
        assert!(!env.sets_shell_reads(&of(&[("SEED", "1"), ("BLUT_SEED", "7")])));
        for set in [
            ("HOME", "/srv/pub"),
            ("BASH_ENV", "/srv/f"),
            ("BASH_FUNC_cat%%", "() { true; }"),
            ("SHELLOPTS", "xtrace"),
            ("BASHOPTS", "extdebug"),
            ("ENV", "/srv/f"),
            ("ZDOTDIR", "/srv"),
            ("XDG_CONFIG_HOME", "/srv"),
            ("SSH_CLIENT", "10.0.0.1 5022 22"),
            ("SSH2_CLIENT", "10.0.0.1 5022 22"),
        ] {
            assert!(env.sets_shell_reads(&of(&[set])), "{set:?}");
        }
        // A nested node's `HOME` is the outer node's.
        let outer = env.command(
            json!({"argv": ["blut"], "env": {"HOME": "/srv/pub"}})
                .as_object()
                .unwrap(),
        );
        let inner = env.nested(&outer, node.as_object().unwrap());
        assert!(env.sets_shell_reads(&inner));
    }
}
