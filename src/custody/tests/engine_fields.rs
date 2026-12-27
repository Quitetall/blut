// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Engine-owned fields (docs/EXPORT_BOUNDARY.md §3.3, "Engine-owned
//! fields"): a command node's `node_id` and `effect`, a PlanSpec node's
//! admission and scheduling metadata, and a DAG file's node ids, `after`
//! edges and scheduling keys are read by the engine alone, so the judge
//! does not read them as paths. The same text anywhere a command reads it
//! (its argv, its env, a config, a node stage's `args`) is judged as before.

use std::path::Path;

use serde_json::{Value, json};

use super::world::{World, codes, open, path_text};
use crate::custody::{LaunchBase, LaunchInputs, LeafClass, Origin, ReasonCode};

/// The world with two names in the open root `{T}/srv/pub` that read
/// what is not open: `ward7` (a link to the withheld `{T}/srv/ward7`) and
/// `local` (a link to `{T}/other`, which no grant covers), as `local`
/// named `/usr/local` from a node in `/usr`; and `{T}/srv/pub/w`, where
/// the nodes work.
fn world() -> World {
    let w = World::new();
    let pub_dir = w.t.join("srv/pub");
    std::fs::create_dir_all(pub_dir.join("w")).expect("a directory");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(w.t.join("srv/ward7"), pub_dir.join("ward7")).expect("a link");
        std::os::unix::fs::symlink(w.t.join("other"), pub_dir.join("local")).expect("a link");
    }
    w
}

/// The launch from `{T}/srv/pub` with its nodes working in
/// `{T}/srv/pub/w`: a bare `ward7` or `local` reads what is not open.
fn launch(w: &World) -> LaunchBase {
    let mut launch = w.launch.clone();
    launch.cwd = w.t.join("srv/pub");
    launch.node_cwds = vec![w.t.join("srv/pub/w")];
    launch
}

/// What `blut run {T}/srv/pub/<name>.toml` judges: the PlanSpec the file
/// lowers to (named after the file, so the plan's name reads the file back
/// as a DAG config) and each node's args.
fn dag_inputs(w: &World, name: &str, text: &str) -> LaunchInputs {
    let path = w.t.join("srv/pub").join(format!("{name}.toml"));
    std::fs::write(&path, w.fill(text)).expect("the DAG file");
    let spec = crate::commands::dag_file::lower_file(&path).expect("the DAG lowers");
    let mut inputs = LaunchInputs::default();
    for (i, node) in spec.nodes.iter().enumerate() {
        let origin = Origin::Node { id: i.to_string() };
        inputs.push_staged(origin, node.args.clone(), Some(&node.stage));
    }
    inputs.add_plan_spec(&spec).expect("the PlanSpec encodes");
    inputs
}

/// `value` (filled in) as the args of one node of the command stage.
fn node(w: &World, value: &Value) -> LaunchInputs {
    staged(w, value, Some(COMMAND))
}

/// `value` (filled in) as one node's args, of the registered `stage`.
fn staged(w: &World, value: &Value, stage: Option<&str>) -> LaunchInputs {
    let filled: Value = serde_json::from_str(&w.fill(&value.to_string())).expect("json");
    let mut inputs = LaunchInputs::default();
    inputs.push_staged(Origin::Node { id: "0".into() }, filled, stage);
    inputs
}

/// The command stage's registered name.
const COMMAND: &str = "command";

/// The reasons of a judgement, as `code origin pointer` lines.
fn reasons(judgement: &crate::custody::Judgement) -> Vec<String> {
    match &judgement.verdict {
        crate::custody::Verdict::Open => Vec::new(),
        crate::custody::Verdict::Restricted(reasons) => reasons
            .iter()
            .map(|r| format!("{:?} {:?} {}", r.code, r.origin, r.pointer))
            .collect(),
    }
}

/// The reproduction (blut e83f35d2, 2026-12-27): a two-node command DAG
/// whose second node's id is a name that exists, relative to a base, as
/// data no grant covers was judged Restricted at `/node/1/id` (the DAG
/// file), `/node_id` (the node's args) and `/nodes/1/args/node_id` (the
/// PlanSpec). A node id, an `after` edge and a `launch` placement are the
/// engine's own: no command is handed them, so they name nothing.
#[test]
fn engine_owned_fields_of_a_command_dag_name_nothing() {
    let w = world();
    let inputs = dag_inputs(
        &w,
        "dag",
        r#"version = 1

[defaults]
timeout = "30m"
retry = 2

[[node]]
id = "remote"
run = ["uname", "-n"]
cwd = "w"

[[node]]
id = "ward7"
run = ["uname", "-n"]
cwd = "w"
after = ["remote"]
launch = "local"

[[node]]
id = "local"
run = ["uname", "-n"]
cwd = "w"
after = ["ward7"]
effect = "idempotent"
needs = "cpu=1"
cache = "never"
"#,
    );
    let judgement = w.judge_with(&launch(&w), &inputs, crate::custody::Bounds::DEFAULT);
    assert!(
        open(&judgement),
        "engine-owned fields judged as paths: {:#?}",
        reasons(&judgement)
    );
    // The DAG file was read back as a config (its name is a token that
    // reads it), so the config's ids were in reach of the judge.
    let dag = w.t.join("srv/pub/dag.toml");
    assert!(
        judgement
            .reads
            .iter()
            .any(|read| format!("{read:?}").contains(&path_text(&dag))),
        "the plan's name reads the DAG file: {:?}",
        judgement.reads
    );
    // An id that names nothing is a token, which an export may show; one
    // that names something (`ward7` reads the withheld `srv/ward7`, `local`
    // the uncovered `other`) is `Engine`, which no export shows.
    let class = |pointer: &str| judgement.leaves.get(pointer).cloned();
    assert_eq!(class("/0/node_id"), Some(LeafClass::Token), "remote");
    assert_eq!(class("/1/node_id"), Some(LeafClass::Engine), "ward7");
    assert_eq!(class("/2/node_id"), Some(LeafClass::Engine), "local");
    assert_eq!(class("/3/nodes/1/launch"), Some(LeafClass::Engine), "local");
}

/// The same leaves under a node's own args: a command node's `node_id`
/// and `effect` name nothing, but its `cwd`, `argv` and `env` are judged.
#[test]
fn a_command_nodes_id_names_nothing_but_its_command_is_judged() {
    let w = world();
    let launch = launch(&w);
    let judge =
        |value: &Value| w.judge_with(&launch, &node(&w, value), crate::custody::Bounds::DEFAULT);
    let id_only = judge(&json!({
        "node_id": "ward7", "argv": ["uname", "-n"], "cwd": "{T}/srv/pub/w",
        "effect": "idempotent",
    }));
    assert!(open(&id_only), "{:#?}", reasons(&id_only));
    // The bypass: the id is also what the command reads.
    for value in [
        json!({"node_id": "ward7", "argv": ["ls", "ward7"], "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "ward7", "shell": "ls ward7", "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "ward7", "argv": ["sh", "-c", "ls $D"], "cwd": "{T}/srv/pub/w",
               "env": {"D": "ward7"}}),
        json!({"node_id": "ward7", "argv": ["ls"], "cwd": "{T}/srv/pub/w",
               "inputs": ["../ward7"]}),
    ] {
        let judgement = judge(&value);
        assert!(!open(&judgement), "{value}: Open");
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{value}: {:#?}",
            reasons(&judgement)
        );
        assert!(
            !reasons(&judgement).iter().any(|r| r.ends_with("/node_id")),
            "{value}: the id itself is never the reason: {:#?}",
            reasons(&judgement)
        );
    }
}

/// An id that is also what the command reads is still judged where the
/// command reads it: in the DAG file's `run`, and in the plan's argv.
#[test]
fn a_dag_id_that_reaches_the_command_is_still_judged() {
    let w = world();
    let inputs = dag_inputs(
        &w,
        "leak",
        r#"version = 1

[[node]]
id = "ward7"
run = ["ls", "ward7"]
cwd = "w"
"#,
    );
    let judgement = w.judge_with(&launch(&w), &inputs, crate::custody::Bounds::DEFAULT);
    assert!(!open(&judgement), "an argv that names withheld data: Open");
    let found = reasons(&judgement);
    for pointer in ["/argv/1", "/nodes/0/args/argv/1"] {
        assert!(
            found.iter().any(|r| r.ends_with(pointer)),
            "no reason at {pointer}: {found:#?}"
        );
    }
    assert!(
        !found
            .iter()
            .any(|r| r.ends_with("/node_id") || r.ends_with("/id")),
        "the id itself is never the reason: {found:#?}"
    );
}

/// Only the engine's own reading is skipped. A `node_id` the engine does
/// not read as a command node's is a leaf like any other: in a node stage's
/// `args` (handed to its program), in a config file a command reads, in
/// the recipe args, and in an object that is not a command node's args.
#[test]
fn a_node_id_outside_a_command_nodes_args_is_judged() {
    let w = world();
    let launch = launch(&w);
    let cfg = w.t.join("srv/pub/c.json");
    std::fs::write(
        &cfg,
        w.fill(r#"{"node_id": "ward7", "argv": ["true"], "cwd": "{T}/srv/pub/w"}"#),
    )
    .expect("a config");
    let restricted = |inputs: &LaunchInputs, what: &str| {
        let judgement = w.judge_with(&launch, inputs, crate::custody::Bounds::DEFAULT);
        assert!(
            !open(&judgement) && codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{what}: {:#?}",
            reasons(&judgement)
        );
    };
    // A node stage hands its `args` to its program.
    restricted(
        &node(
            &w,
            &json!({"v": 1, "id": "n", "code": "c1", "run": ["python", "f.py"],
                    "args": {"node_id": "ward7", "argv": ["true"], "cwd": "{T}/srv/pub/w"}}),
        ),
        "node stage args",
    );
    // A config a command reads is read as data.
    restricted(
        &node(
            &w,
            &json!({"node_id": "a", "argv": ["python", "f.py", "c.json"], "cwd": "{T}/srv/pub/w"}),
        ),
        "config",
    );
    // The recipe args go to the recipe's stages.
    restricted(
        &LaunchInputs {
            values: vec![(
                Origin::RecipeArgs,
                json!({"node_id": "ward7", "argv": ["true"], "cwd": path_text(Path::new(&w.t.join("srv/pub/w")))}),
            )],
            ..Default::default()
        },
        "recipe args",
    );
    // Not a command node's args: an unknown key.
    restricted(
        &node(
            &w,
            &json!({"node_id": "ward7", "argv": ["true"], "cwd": "{T}/srv/pub/w", "x": 1}),
        ),
        "not a command spec",
    );
}

/// Issue 2 of the review: the stage decides, not the shape alone. The same
/// command args handed to a stage the engine did not record, or to another
/// stage, are judged leaf by leaf: their id is a reason.
#[test]
fn a_command_shaped_value_of_another_stage_is_judged() {
    let w = world();
    let launch = launch(&w);
    let value = json!({"node_id": "ward7", "argv": ["uname", "-n"], "cwd": "{T}/srv/pub/w"});
    let open_one = w.judge_with(&launch, &node(&w, &value), crate::custody::Bounds::DEFAULT);
    assert!(open(&open_one), "{:#?}", reasons(&open_one));
    for stage in [None, Some("node"), Some("cb.command")] {
        let judgement = w.judge_with(
            &launch,
            &staged(&w, &value, stage),
            crate::custody::Bounds::DEFAULT,
        );
        assert!(
            reasons(&judgement).iter().any(|r| r.ends_with(" /node_id")),
            "{stage:?}: {:#?}",
            reasons(&judgement)
        );
    }
    // In a PlanSpec, a node of another stage with the same args.
    let mut inputs = LaunchInputs::default();
    let spec = crate::framework::plan_spec::PlanSpec {
        name: "p".into(),
        nodes: vec![crate::framework::plan_spec::SpecNode::new(
            "other",
            serde_json::from_str(&w.fill(&value.to_string())).expect("json"),
        )],
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: crate::framework::plan_spec::PLAN_SPEC_VERSION,
    };
    inputs.add_plan_spec(&spec).expect("the PlanSpec encodes");
    let judgement = w.judge_with(&launch, &inputs, crate::custody::Bounds::DEFAULT);
    assert!(
        reasons(&judgement)
            .iter()
            .any(|r| r.ends_with(" /nodes/0/args/node_id")),
        "{:#?}",
        reasons(&judgement)
    );
}

/// A DAG file's engine-owned members are dropped only for the launch's own
/// DAG file. Any program that names one, `blut run` included, reads its
/// ids as it likes, so they stay leaves.
#[test]
fn a_dag_file_another_program_reads_keeps_its_ids_judged() {
    let w = world();
    let launch = launch(&w);
    std::fs::write(
        w.t.join("srv/pub/other.toml"),
        "version = 1\n\n[[node]]\nid = \"ward7\"\nrun = [\"uname\", \"-n\"]\n",
    )
    .expect("a DAG file");
    let judge =
        |value: Value| w.judge_with(&launch, &node(&w, &value), crate::custody::Bounds::DEFAULT);
    // Any program that names it, `blut run` included: its id is a leaf of
    // the config. The judge cannot tell `blut run`'s own operand from a
    // program's (`blut run -- python f.py x.toml`), nor blut from any
    // program so named, so only the launch's own DAG file is the engine's.
    for value in [
        json!({"node_id": "a", "argv": ["python", "f.py", "{T}/srv/pub/other.toml"],
               "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "a", "argv": ["blut", "run", "--", "python", "f.py",
               "{T}/srv/pub/other.toml"], "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "a", "argv": ["{T}/srv/pub/w/bin/blut", "run",
               "{T}/srv/pub/other.toml"], "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "a", "argv": ["blut", "run", "{T}/srv/pub/other.toml"],
               "cwd": "{T}/srv/pub/w"}),
        json!({"node_id": "a", "shell": "blut run {T}/srv/pub/other.toml",
               "cwd": "{T}/srv/pub/w"}),
    ] {
        let judgement = judge(value.clone());
        assert!(
            codes(&judgement).contains(&ReasonCode::RestrictedRecord),
            "{value}: {:#?}",
            reasons(&judgement)
        );
    }
}

/// A node another host sends is judged with its stage, as a launch's own
/// nodes are: on the host, a command node's `node_id` names nothing (a DAG
/// node `local` working where `local` reads what is not open), while the
/// same args of another stage are judged leaf by leaf and restrict it.
#[test]
fn a_sent_command_nodes_id_names_nothing_on_its_host() {
    let w = world();
    let args = json!({ "node_id": "local", "argv": ["true"], "cwd": "{T}/srv/pub/w" });
    let filled: Value = serde_json::from_str(&w.fill(&args.to_string())).expect("json");
    let judge = |stage: &str| {
        let inputs = crate::custody::gate::remote_node_inputs(stage, &filled);
        assert_eq!(inputs.stage(0), Some(stage));
        w.judge_with(&launch(&w), &inputs, crate::custody::Bounds::DEFAULT)
    };
    let command = judge(COMMAND);
    assert!(open(&command), "{:?}", reasons(&command));
    let other = judge("ssh-e2e.write");
    assert!(!open(&other), "another stage's node_id is judged");
}
