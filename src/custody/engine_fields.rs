// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Engine-owned fields (docs/EXPORT_BOUNDARY.md §3.3, "Engine-owned
//! fields"): the members of a launch's values that the engine alone reads
//! and never hands a command, as argv, environment or file. What they name
//! restricts nothing, so a node id that happens to spell an existing path
//! (`local` beside `/usr/local`) does not withhold a launch.
//!
//! Which members they are is decided by the stage the engine hands the
//! value to and the shape it reads it with, never by a key name alone:
//!
//! - a plan node's own args (origins `Node`, `Template`, `Spawn`, `Delta`,
//!   `Resume`) whose registered stage the engine recorded with the value
//!   (`LaunchInputs::stages`) is `command` or `command_gpu`, and that parse
//!   as a command node's args (`CommandSpec`, which refuses unknown keys):
//!   [`COMMAND`];
//! - in a PlanSpec (origin `PlanSpec`) that parses as one, each node's
//!   [`SPEC_NODE`] members, and the args of a node whose `stage` is
//!   `command` or `command_gpu` as above, in the plan and in each map
//!   template;
//! - in a config that is a BLUT DAG file the engine reads ([`engine_reads`]:
//!   the launch's own, or a `blut run` operand), the [`DAG_NODE`] members of
//!   each `[[node]]` and the [`DAG_DEFAULTS`] members of `[defaults]`, which
//!   `config_files::dag_view` drops before the judge reads the file.
//!
//! The judge still judges an engine-owned leaf, but only to class it: one
//! that names something is `LeafClass::Engine`, which no export shows.
//!
//! Every other value is judged leaf by leaf as before: a `node_id` in a
//! node stage's `args` (which its program is handed), in the recipe args,
//! in a config a command reads, or in an object that is not a command
//! node's args. The same text anywhere a command does read it (its argv,
//! its `env`, its `inputs`) is judged there.

use std::collections::BTreeSet;

use serde_json::Value;

use super::Origin;
use crate::commands::spec::CommandSpec;
use crate::commands::stage::{CommandGpuStage, CommandStage};
use crate::framework::plan_spec::PlanSpec;
use crate::framework::stage::Stage as _;

/// The registered stages whose args are a command node's (`CommandSpec`).
const COMMAND_STAGES: [&str; 2] = [CommandStage::NAME, CommandGpuStage::NAME];

/// Whether `stage` is a command stage.
fn is_command_stage(stage: Option<&str>) -> bool {
    stage.is_some_and(|stage| COMMAND_STAGES.contains(&stage))
}

/// The members of a command node's args the engine alone reads: the node's
/// id (its cache key, its systemd unit's name, `blut run`'s failure
/// report) and its declared effect (the cache and retry policy).
pub(super) const COMMAND: [&str; 2] = ["node_id", "effect"];

/// The members of a PlanSpec node that are admission and scheduling
/// metadata: what the node needs, where it may run, whether it is cached,
/// its retry policy and its timeouts. None reaches the stage.
pub(super) const SPEC_NODE: [&str; 5] = ["needs", "launch", "cache", "retry", "timeout"];

/// The members of a DAG file's `[[node]]` that lower to the engine's own
/// fields: the node's id and its `after` edges (ids of other nodes), and
/// what lowers to [`SPEC_NODE`] and to [`COMMAND`]'s `effect`.
pub(super) const DAG_NODE: [&str; 8] = [
    "id", "after", "needs", "launch", "cache", "timeout", "retry", "effect",
];

/// The members of a DAG file's `[defaults]` that lower to [`SPEC_NODE`].
pub(super) const DAG_DEFAULTS: [&str; 3] = ["needs", "timeout", "retry"];

/// The JSON pointer of each engine-owned member of `value`, a value of
/// `origin` that is the args of the registered stage `stage` when the
/// engine recorded one. A member's whole subtree is engine-owned, its keys
/// included.
pub(super) fn pointers(origin: &Origin, value: &Value, stage: Option<&str>) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    match origin {
        Origin::Node { .. }
        | Origin::Template { .. }
        | Origin::Spawn { .. }
        | Origin::Delta { .. }
        | Origin::Resume { .. } => {
            if is_command_stage(stage) {
                command(value, "", &mut found);
            }
        }
        Origin::PlanSpec => {
            if serde_json::from_value::<PlanSpec>(value.clone()).is_ok() {
                plan(value, "", &mut found);
            }
        }
        // Handed to stages, programs and launchers as they are, or read
        // as data: nothing in them is the engine's alone.
        Origin::RecipeArgs
        | Origin::Marker { .. }
        | Origin::HpoTrial { .. }
        | Origin::HpoChoice { .. }
        | Origin::HpoSpace
        | Origin::Overlay { .. }
        | Origin::LaunchOptions
        | Origin::Cluster
        | Origin::Env { .. }
        | Origin::Config { .. } => {}
    }
    found
}

/// [`COMMAND`]'s members of `value`, at `at`, the args of a command stage,
/// when it parses as a command node's args.
fn command(value: &Value, at: &str, found: &mut BTreeSet<String>) {
    let Value::Object(object) = value else {
        return;
    };
    if serde_json::from_value::<CommandSpec>(value.clone()).is_err() {
        return;
    }
    for key in COMMAND {
        if object.contains_key(key) {
            found.insert(format!("{at}/{key}"));
        }
    }
}

/// The engine-owned members of the PlanSpec `value` at `at`: each node's
/// [`SPEC_NODE`] members and its command args' [`COMMAND`] members, then
/// each map template's, at any depth.
fn plan(value: &Value, at: &str, found: &mut BTreeSet<String>) {
    if let Some(Value::Array(nodes)) = value.get("nodes") {
        for (i, node) in nodes.iter().enumerate() {
            let Value::Object(object) = node else {
                continue;
            };
            let node_at = format!("{at}/nodes/{i}");
            for key in SPEC_NODE {
                if object.contains_key(key) {
                    found.insert(format!("{node_at}/{key}"));
                }
            }
            let stage = object.get("stage").and_then(Value::as_str);
            if let Some(args) = object.get("args")
                && is_command_stage(stage)
            {
                command(args, &format!("{node_at}/args"), found);
            }
        }
    }
    if let Some(Value::Array(maps)) = value.get("expansions") {
        for (i, map) in maps.iter().enumerate() {
            if let Some(template) = map.get("template") {
                plan(template, &format!("{at}/expansions/{i}/template"), found);
            }
        }
    }
}

/// The pointer of each leaf of `value`, a value of `origin`, whose config
/// the engine reads itself as a DAG file: the PlanSpec's `name` (the plan
/// of `blut run FILE.toml` is named after the file, and the judge reads
/// the file back by that name), and each operand of an argv that runs
/// `blut run` (`["blut", "run", "inner.toml"]`, any path to `blut`). A DAG
/// file any other leaf names (another program's argv, a shell script, an
/// `env` value, an input, a config) is read by that program, and keeps its
/// engine-owned members as leaves (`config_files::dag_view`).
pub(super) fn engine_reads(origin: &Origin, value: &Value) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    if matches!(origin, Origin::PlanSpec) && value.get("name").is_some_and(Value::is_string) {
        found.insert("/name".to_string());
    }
    let mut pending = vec![(value, String::new())];
    while let Some((value, at)) = pending.pop() {
        match value {
            Value::Object(object) => {
                for (key, member) in object {
                    let member_at = format!("{at}/{}", super::judge::escape(key));
                    if super::env::is_argv(object, key)
                        && let Value::Array(entries) = member
                        && runs_blut_run(entries)
                    {
                        for i in 2..entries.len() {
                            found.insert(format!("{member_at}/{i}"));
                        }
                    }
                    pending.push((member, member_at));
                }
            }
            Value::Array(values) => {
                for (i, member) in values.iter().enumerate() {
                    pending.push((member, format!("{at}/{i}")));
                }
            }
            Value::String(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
    found
}

/// Whether the argv `entries` runs `blut run`: its program's file name is
/// `blut` and its first argument `run`.
fn runs_blut_run(entries: &[Value]) -> bool {
    let program = entries.first().and_then(Value::as_str);
    let is_blut = program.is_some_and(|program| {
        std::path::Path::new(program)
            .file_name()
            .is_some_and(|name| name == "blut")
    });
    is_blut && entries.get(1).and_then(Value::as_str) == Some("run")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node() -> Origin {
        Origin::Node { id: "0".into() }
    }

    const COMMAND_STAGE: Option<&str> = Some(CommandStage::NAME);

    /// Only an object the engine reads as a command node's args has
    /// engine-owned members; the shape decides, not the key.
    #[test]
    fn only_a_command_nodes_args_have_engine_owned_members() {
        let spec =
            json!({"node_id": "local", "argv": ["true"], "cwd": "/w", "effect": "idempotent"});
        assert_eq!(
            pointers(&node(), &spec, COMMAND_STAGE),
            BTreeSet::from(["/node_id".to_string(), "/effect".to_string()])
        );
        for not_a_spec in [
            // An unknown key: not a `CommandSpec`.
            json!({"node_id": "local", "argv": ["true"], "cwd": "/w", "x": 1}),
            // Neither argv nor shell.
            json!({"node_id": "local", "cwd": "/w"}),
            // A node stage's args, whose `args` its program is handed.
            json!({"v": 1, "id": "n", "code": "c", "run": ["true"],
                   "args": {"node_id": "local", "argv": ["true"], "cwd": "/w"}}),
        ] {
            assert!(
                pointers(&node(), &not_a_spec, COMMAND_STAGE).is_empty(),
                "{not_a_spec}"
            );
        }
        // The stage decides too: the same args of another stage, or of a
        // stage the engine did not record, are judged leaf by leaf.
        for stage in [None, Some("node"), Some("cb.command")] {
            assert!(pointers(&node(), &spec, stage).is_empty(), "{stage:?}");
        }
        assert_eq!(
            pointers(&node(), &spec, Some(CommandGpuStage::NAME)).len(),
            2
        );
        for origin in [
            Origin::RecipeArgs,
            Origin::Config {
                path: "/w/c.json".into(),
            },
            Origin::Overlay { name: "o".into() },
        ] {
            assert!(
                pointers(&origin, &spec, COMMAND_STAGE).is_empty(),
                "{origin:?}"
            );
        }
    }

    /// A PlanSpec's nodes, its command args and its templates' nodes.
    #[test]
    fn a_plan_specs_nodes_and_templates() {
        let args = json!({"node_id": "a", "argv": ["true"], "cwd": "/w"});
        let spec = json!({
            "name": "p",
            "nodes": [
                {"stage": "command", "args": args, "launch": "local", "cache": "never"},
                {"stage": "other", "args": {"node_id": "b"}},
                {"stage": "other", "args": args},
            ],
            "expansions": [{"parent": 1, "template": {
                "name": "t", "nodes": [{"stage": "command", "args": args}]
            }}],
        });
        assert_eq!(
            pointers(&Origin::PlanSpec, &spec, None),
            BTreeSet::from(
                [
                    "/nodes/0/args/node_id",
                    "/nodes/0/launch",
                    "/nodes/0/cache",
                    "/expansions/0/template/nodes/0/args/node_id",
                ]
                .map(String::from)
            )
        );
        // Not a PlanSpec: nothing is the engine's.
        let mut odd = spec.clone();
        odd["x"] = json!(1);
        assert!(pointers(&Origin::PlanSpec, &odd, None).is_empty());
    }

    /// Only the launch's own plan name and a `blut run` operand are read by
    /// the engine.
    #[test]
    fn the_engine_reads_its_own_dag_file_and_blut_run_operands() {
        assert_eq!(
            engine_reads(&Origin::PlanSpec, &json!({"name": "dag", "nodes": []})),
            BTreeSet::from(["/name".to_string()])
        );
        assert!(engine_reads(&Origin::RecipeArgs, &json!({"name": "dag"})).is_empty());
        let args = json!({
            "node_id": "a", "cwd": "/w",
            "argv": ["/usr/local/bin/blut", "run", "--fail-fast", "inner.toml"],
            "env": {"F": "x.toml"},
        });
        assert_eq!(
            engine_reads(&node(), &args),
            BTreeSet::from(["/argv/2".to_string(), "/argv/3".to_string()])
        );
        for other in [
            json!({"argv": ["python", "run", "x.toml"]}),
            json!({"argv": ["blut", "plan", "x.toml"]}),
            json!({"shell": "blut run x.toml"}),
            json!({"argv": ["sh", "-c", "blut run x.toml"]}),
        ] {
            assert!(engine_reads(&node(), &other).is_empty(), "{other}");
        }
    }
}
