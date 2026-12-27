// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Engine-owned fields (docs/EXPORT_BOUNDARY.md §3.3, "Engine-owned
//! fields"): the members of a launch's values that the engine alone reads
//! and never hands a command, as argv, environment or file. The judge
//! classes their leaves by their text and reads nothing from them: they
//! name nothing a stage reads, so a node id that happens to spell an
//! existing path (`local` beside `/usr/local`) does not withhold a launch.
//!
//! Which members they are is decided by the shape the engine reads the
//! value with, never by a key name alone:
//!
//! - a plan node's own args (origins `Node`, `Template`, `Spawn`, `Delta`,
//!   `Resume`) that parse as a command node's args (`CommandSpec`, which
//!   refuses unknown keys): [`COMMAND`];
//! - in a PlanSpec (origin `PlanSpec`) that parses as one, each node's
//!   [`SPEC_NODE`] members, and its args as above, in the plan and in each
//!   map template;
//! - in a config that is a BLUT DAG file, the [`DAG_NODE`] members of each
//!   `[[node]]` and the [`DAG_DEFAULTS`] members of `[defaults]`, which
//!   `config_files::dag_view` drops before the judge reads the file.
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
use crate::framework::plan_spec::PlanSpec;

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
/// `origin`. A member's whole subtree is engine-owned, its keys included.
pub(super) fn pointers(origin: &Origin, value: &Value) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    match origin {
        Origin::Node { .. }
        | Origin::Template { .. }
        | Origin::Spawn { .. }
        | Origin::Delta { .. }
        | Origin::Resume { .. } => command(value, "", &mut found),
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

/// [`COMMAND`]'s members of `value`, at `at`, when it parses as a command
/// node's args.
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
            if let Some(args) = object.get("args") {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node() -> Origin {
        Origin::Node { id: "0".into() }
    }

    /// Only an object the engine reads as a command node's args has
    /// engine-owned members; the shape decides, not the key.
    #[test]
    fn only_a_command_nodes_args_have_engine_owned_members() {
        let spec =
            json!({"node_id": "local", "argv": ["true"], "cwd": "/w", "effect": "idempotent"});
        assert_eq!(
            pointers(&node(), &spec),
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
            assert!(pointers(&node(), &not_a_spec).is_empty(), "{not_a_spec}");
        }
        for origin in [
            Origin::RecipeArgs,
            Origin::Config {
                path: "/w/c.json".into(),
            },
            Origin::Overlay { name: "o".into() },
        ] {
            assert!(pointers(&origin, &spec).is_empty(), "{origin:?}");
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
            ],
            "expansions": [{"parent": 1, "template": {
                "name": "t", "nodes": [{"stage": "command", "args": args}]
            }}],
        });
        assert_eq!(
            pointers(&Origin::PlanSpec, &spec),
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
        assert!(pointers(&Origin::PlanSpec, &odd).is_empty());
    }
}
