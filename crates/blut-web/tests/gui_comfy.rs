// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! gui-comfy (docs/GUI.md §5 and §6): ComfyUI import, export and delegation.
//!
//! The fixtures in tests/fixtures/comfy are hand-written in the shapes
//! ComfyUI saves: one text-to-image workflow as an API-format prompt, as a
//! UI workflow of version 0.4 (array links, widgets named only by a saved
//! `/object_info`, a reroute, a primitive, a note and a muted node) and as a
//! UI workflow of version 1 (object links, every widget named by its input,
//! a reroute and a markdown note), plus that `/object_info`.
//!
//! Delegation runs the real `blut-web comfy run` binary against a fake
//! ComfyUI: an axum server in this process that implements `/prompt`,
//! `/history/{id}`, `/view`, `/queue`, `/interrupt` and `/object_info` with
//! scripted outcomes. No real ComfyUI and no GPU are used. The limits on what
//! one run fetches are tested through `client::run` in this process, where
//! they can be lowered.
//!
//! What an import holds in memory while it converts is tested in
//! `gui_comfy_memory.rs`, which counts allocations.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path as AxPath, Query, State};
use axum::http::{Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use blut::framework::plan_spec::{ConditionGateSpec, MapSpec, PlanSpec, SpecNode};
use blut::framework::{RetryPolicy, StageTimeout};
use blut_types::admission::{CachePolicy, NodeLaunch, ResourceNeeds};
use blut_web::gui::comfy::cli::{ComfyCommand, is_unsafe};
use blut_web::gui::comfy::client::{
    self, Limits, MAX_OUTPUT_FILES, RESULT_FILE, RESULT_SCHEMA, Reach, RunError, RunRequest,
    RunResult, ServerUrl,
};
use blut_web::gui::comfy::convert::{self, DEFAULT_SERVER, DEFAULT_TIMEOUT, ObjectInfo};
use blut_web::gui::editor::slots::{CONCURRENT_INTAKE, CONCURRENT_WORK, Capacity};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::types::{
    COMFY_STAGE, ComfyFormat, ComfyPromptArgs, Diagnostic, Exported, Imported, MAX_FILE_BYTES,
    Severity, canonical_text, is_canonical,
};
use blut_web::gui::{GuiConfig, GuiState};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tower::util::ServiceExt;

const BIN: &str = env!("CARGO_BIN_EXE_blut-web");
const API: &str = "txt2img.api.json";
const UI_04: &str = "txt2img.ui-0.4.json";
const UI_1: &str = "txt2img.ui-1.json";
const OBJECT_INFO: &str = "object_info.json";

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/comfy")
        .join(name)
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap()
}

fn fixture_json(name: &str) -> Value {
    serde_json::from_slice(&fixture(name)).unwrap()
}

fn object_info() -> ObjectInfo {
    ObjectInfo::parse(&fixture(OBJECT_INFO)).unwrap()
}

fn cookbook_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("cookbooks/comfy")
}

fn import(name: &str, info: Option<&ObjectInfo>) -> Imported {
    convert::import(name, &fixture(name), info, None)
        .unwrap_or_else(|problems| panic!("{name}: {problems:#?}"))
}

fn prompt_of(imported: &Imported) -> &Value {
    &imported.spec.nodes[0].args["prompt"]
}

/// `prompt` without each node's `_meta`, which holds only the node's title.
/// ComfyUI ignores it when it runs a prompt, and a UI workflow names a title
/// only when it was changed: the server's display names come from
/// `/object_info`.
fn without_meta(prompt: &Value) -> Value {
    let mut prompt = prompt.clone();
    for node in prompt.as_object_mut().unwrap().values_mut() {
        node.as_object_mut().unwrap().remove("_meta");
    }
    prompt
}

/// Whether `problems` has an error at `node` and `field` whose message
/// contains `text`.
fn has(problems: &[Diagnostic], node: Option<u64>, field: Option<&str>, text: &str) -> bool {
    problems
        .iter()
        .any(|d| d.node == node && d.field.as_deref() == field && d.message.contains(text))
}

// ── conversion ──────────────────────────────────────────────────────

#[test]
fn the_api_fixture_imports_as_it_is_into_one_comfy_prompt_node() {
    let imported = import(API, None);
    assert_eq!(imported.source_format, ComfyFormat::Api);
    assert!(imported.warnings.is_empty(), "{:#?}", imported.warnings);
    let spec = &imported.spec;
    assert_eq!(spec.name, "txt2img.api");
    assert_eq!(spec.nodes.len(), 1);
    assert!(spec.edges.is_empty() && spec.expansions.is_empty());
    assert!(spec.condition_gates.is_empty());
    assert_eq!(spec.nodes[0].stage, COMFY_STAGE);
    let args: ComfyPromptArgs = serde_json::from_value(spec.nodes[0].args.clone()).unwrap();
    assert_eq!(args.server, DEFAULT_SERVER);
    assert_eq!(args.timeout, DEFAULT_TIMEOUT);
    assert_eq!(args.prompt, fixture_json(API));
    // The text is the editor's canonical form, ready to save.
    assert_eq!(imported.text, canonical_text(spec));
    assert_eq!(is_canonical(&imported.text), Some(true));
}

#[test]
fn the_ui_0_4_workflow_converts_to_the_api_fixture() {
    let imported = import(UI_04, Some(&object_info()));
    assert_eq!(imported.source_format, ComfyFormat::Ui);
    // Exactly, titles included: the custom one from the workflow, the rest
    // from the saved /object_info's display names.
    assert_eq!(prompt_of(&imported), &fixture_json(API));
    // The note and the muted preview were dropped, each with a warning.
    let warnings = &imported.warnings;
    assert_eq!(warnings.len(), 2, "{warnings:#?}");
    assert!(warnings.iter().all(|w| w.severity == Severity::Warning));
    assert!(has(warnings, Some(12), None, "note"), "{warnings:#?}");
    assert!(has(warnings, Some(13), None, "muted"), "{warnings:#?}");
}

#[test]
fn the_ui_1_workflow_converts_to_the_api_fixture() {
    // Every widget is named by its input: no /object_info is needed.
    let imported = import(UI_1, None);
    assert_eq!(imported.source_format, ComfyFormat::Ui);
    let prompt = prompt_of(&imported);
    assert_eq!(without_meta(prompt), without_meta(&fixture_json(API)));
    // Without /object_info, only the title the workflow sets is known.
    assert_eq!(prompt["6"]["_meta"]["title"], "Positive Prompt");
    assert!(prompt["3"].get("_meta").is_none());
    // With it, the prompt is the API fixture exactly.
    let with_info = import(UI_1, Some(&object_info()));
    assert_eq!(prompt_of(&with_info), &fixture_json(API));
    assert_eq!(imported.warnings.len(), 1, "{:#?}", imported.warnings);
    assert!(has(&imported.warnings, Some(12), None, "note"));
}

#[test]
fn import_then_export_is_value_equal() {
    let info = object_info();
    for name in [API, UI_04, UI_1] {
        let imported = import(name, Some(&info));
        let exported = convert::export(&imported.spec)
            .unwrap_or_else(|problems| panic!("{name}: {problems:#?}"));
        assert_eq!(&exported.prompt, prompt_of(&imported), "{name}");
        assert_eq!(exported.prompt, fixture_json(API), "{name}");
        // The text is the same value, pretty, with one trailing newline.
        assert!(exported.text.ends_with("}\n") && !exported.text.ends_with("\n\n"));
        let reread: Value = serde_json::from_str(&exported.text).unwrap();
        assert_eq!(reread, exported.prompt, "{name}");
        // And through the saved text of the plan.
        let saved: PlanSpec = serde_json::from_str(&imported.text).unwrap();
        assert_eq!(convert::export(&saved).unwrap(), exported, "{name}");
    }
}

#[test]
fn export_refuses_with_every_problem_named() {
    let prompt = fixture_json(API);
    let mut first = SpecNode::new(
        COMFY_STAGE,
        json!({"prompt": prompt, "server": DEFAULT_SERVER, "timeout": 60, "seed": 1}),
    );
    first.retry = Some(RetryPolicy::transient(3, Duration::from_secs(2)));
    first.timeout = Some(StageTimeout {
        soft: Some(Duration::from_secs(5)),
        hard: None,
    });
    first.priority = Some(5);
    first.pure = true;
    first.needs = Some("gpu=1".parse::<ResourceNeeds>().unwrap());
    first.launch = Some(NodeLaunch::Local);
    first.cache = Some(CachePolicy::Never);
    let template: PlanSpec =
        serde_json::from_value(json!({"name": "each", "nodes": [{"stage": "score"}]})).unwrap();
    let spec = PlanSpec {
        name: "mixed".into(),
        nodes: vec![
            first,
            SpecNode::new("command", json!({"argv": ["true"]})),
            SpecNode::new(COMFY_STAGE, json!({"server": DEFAULT_SERVER})),
        ],
        edges: vec![(0, 1)],
        expansions: vec![MapSpec {
            parent: 0,
            template,
            label: None,
        }],
        condition_gates: vec![ConditionGateSpec {
            condition: 0,
            target: 1,
            when: true,
        }],
        version: 1,
    };
    let problems = convert::export(&spec).unwrap_err();
    let expected: &[(Option<u64>, Option<&str>, &str)] = &[
        (None, Some("nodes"), "3 nodes"),
        (None, Some("edges"), "is not empty (1)"),
        (None, Some("expansions"), "is not empty (1)"),
        (None, Some("condition_gates"), "is not empty (1)"),
        (Some(0), Some("retry"), "no equivalent"),
        (Some(0), Some("timeout"), "no equivalent"),
        (Some(0), Some("priority"), "no equivalent"),
        (Some(0), Some("pure"), "no equivalent"),
        (Some(0), Some("needs"), "no equivalent"),
        (Some(0), Some("launch"), "no equivalent"),
        (Some(0), Some("cache"), "no equivalent"),
        (Some(0), Some("args.seed"), "not an argument"),
        (Some(1), Some("stage"), "\"command\""),
        (Some(2), Some("args.prompt"), "needs its `prompt`"),
    ];
    for (node, field, text) in expected {
        assert!(
            has(&problems, *node, *field, text),
            "missing {node:?} {field:?} {text:?} in {problems:#?}"
        );
    }
    assert_eq!(problems.len(), expected.len(), "{problems:#?}");
    assert!(problems.iter().all(|d| d.severity == Severity::Error));

    // A prompt that is not a prompt is named inside the argument.
    let mut broken = prompt.clone();
    broken["3"]["inputs"]["model"] = json!(["44", 0]);
    let spec: PlanSpec = serde_json::from_value(json!({
        "name": "broken", "nodes": [{"stage": "comfy.prompt", "args": {"prompt": broken}}]
    }))
    .unwrap();
    let problems = convert::export(&spec).unwrap_err();
    assert!(
        has(
            &problems,
            Some(0),
            Some("args.prompt.inputs.model"),
            "\"44\""
        ),
        "{problems:#?}"
    );
}

#[test]
fn a_ui_workflow_that_cannot_be_expressed_is_refused_naming_each_node() {
    let mut workflow = fixture_json(UI_1);
    let nodes = workflow["nodes"].as_array_mut().unwrap();
    // Bypass the negative prompt.
    for node in nodes.iter_mut() {
        if node["id"] == 7 {
            node["mode"] = json!(4);
        }
    }
    // A group node and a subgraph.
    nodes.push(
        json!({"id": 20, "type": "workflow>Upscale", "mode": 0, "inputs": [], "outputs": [],
                      "properties": {}, "widgets_values": []}),
    );
    nodes.push(
        json!({"id": 21, "type": "3f2a9c4e-1b7d-4c8e-a0f5-6d2e8b9c1a37", "mode": 0,
                      "inputs": [], "outputs": [], "properties": {}, "widgets_values": []}),
    );
    workflow["definitions"] = json!({"subgraphs": [{"id": "3f2a9c4e-1b7d-4c8e-a0f5-6d2e8b9c1a37",
        "name": "Hires fix", "nodes": [], "links": [], "inputs": [], "outputs": []}]});
    let bytes = serde_json::to_vec(&workflow).unwrap();
    let problems = convert::import("wf.json", &bytes, None, None).unwrap_err();
    assert!(
        has(&problems, Some(7), None, "bypassed (mode 4)"),
        "{problems:#?}"
    );
    assert!(
        has(&problems, Some(20), None, "group node"),
        "{problems:#?}"
    );
    assert!(has(&problems, Some(21), None, "subgraph"), "{problems:#?}");
    assert_eq!(problems.len(), 3, "{problems:#?}");

    // Widgets that cannot be named: the 0.4 workflow without /object_info.
    let problems = convert::import(UI_04, &fixture(UI_04), None, None).unwrap_err();
    for id in [3, 4, 5, 6, 7, 9] {
        assert!(
            has(
                &problems,
                Some(id),
                Some("widgets_values"),
                "cannot be named"
            ),
            "node {id}: {problems:#?}"
        );
    }
    assert!(
        problems[0].message.contains("blut-web comfy object-info"),
        "{problems:#?}"
    );
    // An /object_info that does not describe the class says so.
    let partial = ObjectInfo::parse(br#"{"KSampler": {"input": {"required": {}}}}"#).unwrap();
    let problems = convert::import(UI_04, &fixture(UI_04), Some(&partial), None).unwrap_err();
    assert!(
        has(
            &problems,
            Some(4),
            Some("widgets_values"),
            "does not describe class \"CheckpointLoaderSimple\""
        ),
        "{problems:#?}"
    );
    assert!(
        has(
            &problems,
            Some(3),
            Some("widgets_values"),
            "gives class \"KSampler\" 0 widgets"
        ),
        "{problems:#?}"
    );
}

#[test]
fn a_muted_node_is_dropped_with_every_input_it_feeds() {
    let mut workflow = fixture_json(UI_1);
    for node in workflow["nodes"].as_array_mut().unwrap() {
        if node["id"] == 7 {
            node["mode"] = json!(2);
        }
    }
    let bytes = serde_json::to_vec(&workflow).unwrap();
    let imported = convert::import("wf.json", &bytes, None, None).unwrap();
    let prompt = prompt_of(&imported);
    assert!(prompt.get("7").is_none());
    assert!(
        prompt["3"]["inputs"].get("negative").is_none(),
        "{prompt:#}"
    );
    assert!(prompt["3"]["inputs"].get("positive").is_some());
    let warnings = &imported.warnings;
    assert!(has(warnings, Some(7), None, "muted"), "{warnings:#?}");
    assert!(
        has(warnings, Some(3), Some("inputs.negative"), "muted node 7"),
        "{warnings:#?}"
    );
}

#[test]
fn an_oversized_prompt_a_plan_and_other_json_are_refused() {
    let mut prompt = fixture_json(API);
    prompt["6"]["inputs"]["text"] = json!("x".repeat(130 * 1024));
    let bytes = serde_json::to_vec(&prompt).unwrap();
    let problems = convert::import("big.json", &bytes, None, None).unwrap_err();
    assert!(has(&problems, None, None, "Q7"), "{problems:#?}");

    let plan = canonical_text(&import(API, None).spec);
    let problems = convert::import("plan.json", plan.as_bytes(), None, None).unwrap_err();
    assert!(
        has(&problems, None, None, "PlanSpec already"),
        "{problems:#?}"
    );

    let problems = convert::import("o.json", br#"{"a": 1}"#, None, None).unwrap_err();
    assert!(
        has(&problems, None, None, "not a ComfyUI workflow"),
        "{problems:#?}"
    );

    let problems =
        convert::import(API, &fixture(API), None, Some("https://gpu-box:8188")).unwrap_err();
    assert!(has(&problems, None, Some("server"), "Q6"), "{problems:#?}");

    // A node id that would name a folder outside the output directory.
    let bad = json!({"../9": {"class_type": "SaveImage", "inputs": {}}});
    let problems =
        convert::import("bad.json", &serde_json::to_vec(&bad).unwrap(), None, None).unwrap_err();
    assert!(
        has(&problems, None, None, "not a plain name"),
        "{problems:#?}"
    );
}

/// The first few of `problems`, for a failure message.
fn first(problems: &[Diagnostic]) -> &[Diagnostic] {
    &problems[..problems.len().min(3)]
}

/// A prompt over the limit is refused for its size alone, before a message
/// is made for any bad node or input in it: a file many times the limit
/// holds many, and each message is larger than the bytes that caused it.
/// Export measures its prompt the same way.
#[test]
fn a_prompt_over_the_limit_is_refused_before_its_nodes_are_checked() {
    // 10,000 nodes, each with an id that is not a plain name and no
    // `inputs`: two problems apiece, 270 KB in all.
    let nodes: serde_json::Map<String, Value> = (0..10_000)
        .map(|i| (format!("/{i}"), json!({"class_type": "x"})))
        .collect();
    let prompt = Value::Object(nodes);
    let bytes = serde_json::to_vec(&prompt).unwrap();
    assert!(bytes.len() > 2 * convert::MAX_PROMPT_BYTES);
    let problems = convert::import("many.json", &bytes, None, None).unwrap_err();
    assert_eq!(problems.len(), 1, "{:#?}", first(&problems));
    assert!(
        has(&problems, None, None, &format!("{} bytes", bytes.len())),
        "{problems:#?}"
    );
    assert!(has(&problems, None, None, "Q7"), "{problems:#?}");

    let spec: PlanSpec = serde_json::from_value(json!({
        "name": "many", "nodes": [{"stage": COMFY_STAGE, "args": {"prompt": prompt}}]
    }))
    .unwrap();
    let problems = convert::export(&spec).unwrap_err();
    assert_eq!(problems.len(), 1, "{:#?}", first(&problems));
    assert!(
        has(&problems, Some(0), Some("args.prompt"), "Q7"),
        "{problems:#?}"
    );
}

/// An API-format prompt of one node whose `n` inputs are each arrays nested
/// `depth` deep: small as compact JSON, and many times larger as pretty
/// JSON, which indents each level once more.
fn deep_prompt(n: usize, depth: usize) -> Value {
    let chain: Value =
        serde_json::from_str(&format!("{}{}", "[".repeat(depth), "]".repeat(depth))).unwrap();
    let inputs: serde_json::Map<String, Value> =
        (0..n).map(|i| (format!("a{i}"), chain.clone())).collect();
    json!({"9": {"class_type": "SaveImage", "inputs": inputs}})
}

/// A one-node plan delegating `prompt`.
fn comfy_plan(prompt: Value) -> PlanSpec {
    serde_json::from_value(json!({
        "name": "deep", "nodes": [{"stage": COMFY_STAGE, "args": {"prompt": prompt}}]
    }))
    .unwrap()
}

/// A prompt within the 120 KiB limit as compact JSON can still be many
/// times the 2 MiB limit of a file as pretty JSON: 100 levels of nesting
/// indent its innermost brackets 200 spaces. Export rendered it whole, with
/// no budget (14.8 MB of text for a 120 KiB prompt, 121 times it, and 40
/// MiB held to make it), and import rendered the plan's canonical text the
/// same way. Each now renders through a budget of a file's size and refuses
/// what does not fit, which no file could hold anyway.
#[test]
fn a_prompt_whose_text_is_over_a_files_limit_is_refused_not_rendered() {
    let prompt = deep_prompt(500, 100);
    let compact = serde_json::to_vec(&prompt).unwrap();
    assert!(
        compact.len() <= convert::MAX_PROMPT_BYTES,
        "{}",
        compact.len()
    );

    let problems = convert::export(&comfy_plan(prompt.clone())).unwrap_err();
    assert_eq!(problems.len(), 1, "{:#?}", first(&problems));
    assert!(
        has(
            &problems,
            Some(0),
            Some("args.prompt"),
            &format!("over the {MAX_FILE_BYTES}-byte limit")
        ),
        "{problems:#?}"
    );

    let problems = convert::import("deep.json", &compact, None, None).unwrap_err();
    assert_eq!(problems.len(), 1, "{:#?}", first(&problems));
    assert!(
        has(
            &problems,
            None,
            None,
            &format!("over the {MAX_FILE_BYTES}-byte limit")
        ),
        "{problems:#?}"
    );

    // Shallower, the same prompt renders: the budget refuses only text no
    // file could hold, and the text is what `to_string_pretty` writes.
    let prompt = deep_prompt(500, 20);
    let exported = convert::export(&comfy_plan(prompt.clone())).unwrap();
    assert_eq!(
        exported.text,
        format!("{}\n", serde_json::to_string_pretty(&prompt).unwrap())
    );
    assert!(exported.text.len() <= MAX_FILE_BYTES);
    let compact = serde_json::to_vec(&prompt).unwrap();
    let imported = convert::import("deep.json", &compact, None, None).unwrap();
    assert_eq!(imported.text, canonical_text(&imported.spec));
}

// ── what an import costs in time ────────────────────────────────────

/// Far above what each import below takes (well under a second, in a debug
/// build), and far below what each took when one part of it was scanned
/// once per input, per node or per name (about a minute each, debug).
const QUICK: Duration = Duration::from_secs(10);

/// `f()`, which must finish within [`QUICK`].
fn quick<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = f();
    let took = start.elapsed();
    assert!(took < QUICK, "{what} took {took:?}");
    out
}

/// Every input of a node takes a link into a loop of two reroutes, in a
/// workflow of many nodes. Each link is followed once, not once per input
/// to the length of the node list.
#[test]
fn many_inputs_through_a_loop_of_reroutes_take_time_in_proportion() {
    const NODES: u64 = 16_000;
    const INPUTS: usize = 16_000;
    // Link 1 leaves reroute 1, link 2 leaves reroute 2, and each reroute
    // takes the other's link.
    let mut nodes = vec![
        json!({"id": 1, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": 2}]}),
        json!({"id": 2, "type": "Reroute", "inputs": [{"name": "", "type": "*", "link": 1}]}),
    ];
    nodes.extend((3..NODES).map(|id| json!({"id": id, "type": "Reroute"})));
    let inputs: Vec<Value> = (0..INPUTS)
        .map(|i| json!({"name": format!("a{i}"), "type": "*", "link": 1}))
        .collect();
    nodes.push(json!({"id": NODES, "type": "Sink", "inputs": inputs}));
    let workflow = json!({
        "nodes": nodes,
        "links": [[1, 1, 0, 2, 0, "*"], [2, 2, 0, 1, 0, "*"]]
    });
    let bytes = serde_json::to_vec(&workflow).unwrap();
    assert!(bytes.len() <= MAX_FILE_BYTES);
    let problems = quick("the loop", || {
        convert::import("loop.json", &bytes, None, None)
    })
    .unwrap_err();
    // One problem per input, all counted; the first ones are listed.
    assert_eq!(problems.total(), INPUTS, "{:#?}", first(&problems));
    assert_eq!(problems.len(), convert::MAX_DIAGNOSTICS);
    assert!(
        has(
            &problems,
            Some(NODES),
            Some("inputs.a7"),
            "loop of reroutes"
        ),
        "{:#?}",
        first(&problems)
    );
}

/// Many nodes of a class with many widgets, each saving its values by name.
/// The class's names are a set made once, not once per node.
#[test]
fn many_nodes_of_a_class_with_many_widgets_take_time_in_proportion() {
    const WIDGETS: usize = 8_000;
    const NODES: u64 = 20_000;
    let required: serde_json::Map<String, Value> = (0..WIDGETS)
        .map(|i| (format!("w{i}"), json!(["INT"])))
        .collect();
    let info = serde_json::to_vec(&json!({"X": {"input": {"required": required}}})).unwrap();
    let info = quick("the /object_info", || ObjectInfo::parse(&info)).unwrap();
    assert_eq!(info.widget_names("X").map(|w| w.len()), Some(WIDGETS));
    let nodes: Vec<Value> = (1..=NODES)
        .map(|id| json!({"id": id, "type": "X", "widgets_values": {}}))
        .collect();
    let bytes = serde_json::to_vec(&json!({"nodes": nodes, "links": []})).unwrap();
    assert!(bytes.len() <= MAX_FILE_BYTES);
    let problems = quick("the nodes", || {
        convert::import("many.json", &bytes, Some(&info), None)
    })
    .unwrap_err();
    // 20,000 nodes make a prompt over the limit, and that is all.
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(has(&problems, None, None, "Q7"), "{problems:#?}");

    // Still named: a known name is kept, an unknown one dropped.
    let one = json!({"nodes": [{"id": 1, "type": "X", "widgets_values": {"w7": 3, "zz": 1}}],
                     "links": []});
    let imported = convert::import(
        "one.json",
        &serde_json::to_vec(&one).unwrap(),
        Some(&info),
        None,
    )
    .unwrap();
    assert_eq!(prompt_of(&imported)["1"]["inputs"], json!({"w7": 3}));
    assert!(
        has(
            &imported.warnings,
            Some(1),
            Some("widgets_values.zz"),
            "dropped"
        ),
        "{:#?}",
        imported.warnings
    );
}

/// A saved `/object_info` whose class has many inputs, and an `input_order`
/// that names the last of them many times. Each name is looked up by hash,
/// not by a scan of the inputs.
#[test]
fn an_object_info_class_with_many_inputs_takes_time_in_proportion() {
    const INPUTS: usize = 40_000;
    const NAMED: usize = 150_000;
    let required: serde_json::Map<String, Value> = (0..INPUTS)
        .map(|i| (format!("i{i}"), json!(["INT"])))
        .collect();
    // The last in the file: a scan reaches it after every other.
    let last = required.keys().next_back().unwrap().clone();
    let order = vec![last.clone(); NAMED];
    let bytes = serde_json::to_vec(&json!({"X": {
        "input": {"required": required},
        "input_order": {"required": order}
    }}))
    .unwrap();
    assert!(bytes.len() <= MAX_FILE_BYTES);
    let info = quick("the /object_info", || ObjectInfo::parse(&bytes)).unwrap();
    let names = info.widget_names("X").unwrap();
    assert_eq!(names.len(), NAMED);
    assert!(names.iter().all(|n| *n == last));

    // Without `input_order`, the file's order: every input once.
    let bytes = serde_json::to_vec(&json!({"X": {"input": {"required": required}}})).unwrap();
    let info = quick("the /object_info", || ObjectInfo::parse(&bytes)).unwrap();
    let names = info.widget_names("X").unwrap();
    assert_eq!(names.len(), INPUTS);
    assert!(names.iter().zip(required.keys()).all(|(a, b)| a == b));
}

// ── the routes ──────────────────────────────────────────────────────

const HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const HOST: &str = "127.0.0.1:7838";

struct Web {
    _dir: tempfile::TempDir,
    app: Router,
    /// The editor's slots, which the ComfyUI routes share: a test can take
    /// them to fill.
    capacity: Capacity,
}

fn web() -> Web {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(workspace.join("flows")).unwrap();
    for name in [API, UI_04, UI_1] {
        std::fs::copy(fixture_path(name), workspace.join("flows").join(name)).unwrap();
    }
    std::fs::copy(fixture_path(OBJECT_INFO), workspace.join(OBJECT_INFO)).unwrap();
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: PathBuf::from("/bin/false"),
        audit_path: dir.path().join("state").join("audit.jsonl"),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace,
            bind: HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    Web {
        capacity: gui.editor.clone(),
        app: blut_web::build_app(state, Some(gui)),
        _dir: dir,
    }
}

async fn call(web: &Web, uri: &str, body: &str) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = web.app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 64 << 20)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn the_import_route_reads_the_workspace_and_returns_the_plan() {
    let web = web();
    let body = json!({"path": "flows/txt2img.ui-0.4.json", "object_info": OBJECT_INFO,
                      "server": "http://gpu-box.lan:8188"});
    let (status, answer) = call(&web, "/api/comfy/import", &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{answer:#}");
    let imported: Imported = serde_json::from_value(answer).unwrap();
    assert_eq!(imported.source_format, ComfyFormat::Ui);
    assert_eq!(
        imported.spec.nodes[0].args["server"],
        "http://gpu-box.lan:8188"
    );
    assert_eq!(prompt_of(&imported), &fixture_json(API));
    assert_eq!(imported.text, canonical_text(&imported.spec));
    assert_eq!(imported.warnings.len(), 2);

    // Refusals: every problem at once, as diagnostics.
    let body = json!({"path": "flows/txt2img.ui-0.4.json"});
    let (status, answer) = call(&web, "/api/comfy/import", &body.to_string()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer:#}");
    assert_eq!(
        answer["diagnostics"].as_array().unwrap().len(),
        6,
        "{answer:#}"
    );
    let body = json!({"path": "flows/txt2img.api.json", "server": "https://x"});
    let (status, answer) = call(&web, "/api/comfy/import", &body.to_string()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer:#}");
    assert_eq!(answer["diagnostics"][0]["field"], "server");

    // Files stay in the workspace.
    for (path, want) in [
        ("../outside.json", StatusCode::BAD_REQUEST),
        ("/etc/passwd.json", StatusCode::BAD_REQUEST),
        ("flows/missing.json", StatusCode::NOT_FOUND),
    ] {
        let body = json!({"path": path});
        let (status, answer) = call(&web, "/api/comfy/import", &body.to_string()).await;
        assert_eq!(status, want, "{path}: {answer:#}");
        assert!(answer["error"].is_string(), "{answer:#}");
    }
    let body = json!({"path": "flows/txt2img.ui-0.4.json", "object_info": "../oi.json"});
    let (status, _) = call(&web, "/api/comfy/import", &body.to_string()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // A body that is not an import request.
    let (status, answer) = call(&web, "/api/comfy/import", r#"{"path": 5}"#).await;
    assert!(status.is_client_error(), "{status}");
    assert!(answer["error"].is_string(), "{answer:#}");
    let (status, _) = call(&web, "/api/comfy/import", r#"{"path": "a.json", "x": 1}"#).await;
    assert!(status.is_client_error(), "{status}");
}

#[tokio::test]
async fn the_export_route_returns_the_prompt_or_every_refusal() {
    let web = web();
    let spec = import(API, None).spec;
    let (status, answer) = call(
        &web,
        "/api/comfy/export",
        &json!({"spec": spec}).to_string(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer:#}");
    let exported: Exported = serde_json::from_value(answer).unwrap();
    assert_eq!(exported.prompt, fixture_json(API));

    let mut two = spec.clone();
    two.nodes.push(two.nodes[0].clone());
    two.nodes[1].priority = Some(1);
    let (status, answer) = call(&web, "/api/comfy/export", &json!({"spec": two}).to_string()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer:#}");
    let problems: Vec<Diagnostic> = serde_json::from_value(answer["diagnostics"].clone()).unwrap();
    assert!(
        has(&problems, None, Some("nodes"), "2 nodes"),
        "{problems:#?}"
    );
    assert!(
        has(&problems, Some(1), Some("priority"), "no equivalent"),
        "{problems:#?}"
    );
    assert_eq!(problems.len(), 2, "{problems:#?}");

    let (status, answer) = call(&web, "/api/comfy/export", "{}").await;
    assert!(status.is_client_error(), "{status}");
    assert!(answer["error"].is_string(), "{answer:#}");
}

/// A body that is not the route's request is refused (422) with axum's
/// message cut, as every GUI parse message is: serde quotes a string it did
/// not expect whole, each U+007F as `\u{7f}`, and the answer escaped that
/// again. A 2 MB export body gave a 14 MB refusal before.
#[tokio::test]
async fn a_body_that_is_not_the_request_is_refused_in_a_few_bytes() {
    let web = web();
    let body = format!(
        r#"{{"spec":{{"name":"x","nodes":"{}"}}}}"#,
        "\u{7f}".repeat(1_999_000)
    );
    let request = Request::builder()
        .method(Method::POST)
        .uri("/api/comfy/export")
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = web.app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 64 << 20)
        .await
        .unwrap();
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(bytes.len() < 4096, "{}", bytes.len());
    let answer: Value = serde_json::from_slice(&bytes).unwrap();
    let error = answer["error"].as_str().unwrap();
    assert!(error.contains("invalid type: string \"\\u{7f}"), "{error}");
    assert!(error.contains(" bytes left out ...] "), "{error}");
    assert!(error.contains("expected a sequence"), "{error}");
}

/// [`call`], with the answer's size in bytes.
async fn call_sized(web: &Web, uri: &str, body: String) -> (StatusCode, usize, Value) {
    let request = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("host", HOST)
        .header("origin", "http://127.0.0.1:7838")
        .header("sec-fetch-site", "same-origin")
        .header(header::AUTHORIZATION, format!("Bearer {HEX}"))
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = web.app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 64 << 20)
        .await
        .unwrap();
    (
        status,
        bytes.len(),
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// What either route answers is bounded: an export's answer is the prompt
/// (at most 120 KiB as compact JSON) and its text (at most a file, 2 MiB,
/// which the answer escapes to at most twice that), and a prompt whose text
/// would be longer is refused in a few bytes. Before, a prompt of nested
/// arrays was answered with 200 and all of its text, 121 times the prompt
/// for 119 levels, and an import of it with its canonical text whole.
#[tokio::test]
async fn a_prompt_whose_text_is_over_a_files_limit_is_refused_by_the_routes_in_a_few_bytes() {
    let web = web();
    let deep = deep_prompt(500, 100);
    let body = json!({"spec": comfy_plan(deep.clone())}).to_string();
    let (status, size, answer) = call_sized(&web, "/api/comfy/export", body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer:#}");
    assert!(size < 4096, "{size} bytes");
    assert_eq!(
        answer["diagnostics"][0]["field"], "args.prompt",
        "{answer:#}"
    );

    std::fs::write(
        web._dir.path().join("ws/flows/deep.json"),
        serde_json::to_vec(&deep).unwrap(),
    )
    .unwrap();
    let body = json!({"path": "flows/deep.json"}).to_string();
    let (status, size, answer) = call_sized(&web, "/api/comfy/import", body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{answer:#}");
    assert!(size < 4096, "{size} bytes");

    // The largest answer an export gives: the text near its limit, all of
    // it newlines and indentation, each newline escaped to two bytes.
    let shallow = deep_prompt(500, 34);
    let body = json!({"spec": comfy_plan(shallow.clone())}).to_string();
    let (status, size, answer) = call_sized(&web, "/api/comfy/export", body).await;
    assert_eq!(status, StatusCode::OK, "{answer:#}");
    let text = answer["text"].as_str().unwrap();
    assert!(text.len() > MAX_FILE_BYTES / 2, "{}", text.len());
    assert!(text.len() <= MAX_FILE_BYTES, "{}", text.len());
    assert!(
        size <= convert::MAX_PROMPT_BYTES + 2 * MAX_FILE_BYTES + 1024,
        "{size} bytes"
    );
}

/// The two routes take the editor's slots, as its own routes do: a body is
/// read in an intake slot, then parsed, converted and rendered only in a
/// work slot, on the blocking pool. With every work slot taken, an import
/// or an export is refused (503) before its body is parsed, so a body that
/// is not a request at all is refused as busy too; with every intake slot
/// taken, before its body is read. Before, both parsed and converted on the
/// server's async workers, as many at once as were sent, and eight exports
/// of a 120 KiB prompt held 165 MiB together.
#[tokio::test]
async fn the_routes_read_and_work_in_the_editors_slots() {
    let web = web();
    let spec = import(API, None).spec;
    let requests = [
        (
            "/api/comfy/import",
            json!({"path": "flows/txt2img.api.json"}).to_string(),
            StatusCode::OK,
        ),
        (
            "/api/comfy/export",
            json!({"spec": spec}).to_string(),
            StatusCode::OK,
        ),
        // Not a request: refused when parsed, which is done only in a slot.
        (
            "/api/comfy/import",
            r#"{"path": 5}"#.to_string(),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/api/comfy/export",
            "{}".to_string(),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ];
    for (slots, n, what) in [
        (&web.capacity.work, CONCURRENT_WORK, "work"),
        (&web.capacity.intake, CONCURRENT_INTAKE, "intake"),
    ] {
        let held: Vec<_> = (0..n).map(|_| slots.take().unwrap()).collect();
        for (uri, body, _) in &requests {
            let (status, answer) = call(&web, uri, body).await;
            assert_eq!(
                status,
                StatusCode::SERVICE_UNAVAILABLE,
                "{what}: {uri} {body}: {answer:#}"
            );
            assert!(
                answer["error"].as_str().unwrap().contains("busy"),
                "{what}: {uri}: {answer:#}"
            );
        }
        drop(held);
        // Free again: each is answered for what it is.
        for (uri, body, want) in &requests {
            let (status, answer) = call(&web, uri, body).await;
            assert_eq!(status, *want, "{what}: {uri} {body}: {answer:#}");
        }
        assert_eq!(web.capacity.work.free(), CONCURRENT_WORK);
        assert_eq!(web.capacity.intake.free(), CONCURRENT_INTAKE);
    }
}

/// The page sends the buffer it holds as the export's `spec`, as it is, and
/// a buffer may be a whole file: the export route reads a body of a file
/// and 64 KiB. Before, it read at most 2 MiB, so a buffer of 2 MiB was
/// refused (413) for the 9 bytes around it. A larger body still is.
#[tokio::test]
async fn a_buffer_as_large_as_a_file_can_be_exported() {
    let web = web();
    let mut text = canonical_text(&import(API, None).spec);
    text.push_str(&" ".repeat(MAX_FILE_BYTES - text.len()));
    let (status, answer) = call(&web, "/api/comfy/export", &format!("{{\"spec\":{text}}}")).await;
    assert_eq!(status, StatusCode::OK, "{answer:#}");
    assert_eq!(answer["prompt"], fixture_json(API));

    let over = format!(
        "{{\"spec\":{text}{}}}",
        " ".repeat(blut_web::gui::comfy::EXPORT_BODY_LIMIT - text.len())
    );
    let (status, answer) = call(&web, "/api/comfy/export", &over).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{answer:#}");
    let over = format!(
        "{{\"path\":\"flows/txt2img.api.json\"{}}}",
        " ".repeat(blut_web::gui::comfy::IMPORT_BODY_LIMIT)
    );
    let (status, answer) = call(&web, "/api/comfy/import", &over).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{answer:#}");
}

// ── the commands ────────────────────────────────────────────────────

struct Ran {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn blut_web(args: &[&std::ffi::OsStr]) -> Ran {
    let out = std::process::Command::new(BIN)
        .args(args)
        .env_remove("RUST_LOG")
        .output()
        .unwrap();
    Ran {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn os(text: &str) -> OsString {
    OsString::from(text)
}

#[test]
fn comfy_import_and_export_print_what_the_routes_return() {
    let dir = tempfile::tempdir().unwrap();
    let ran = blut_web(&[
        &os("comfy"),
        &os("import"),
        fixture_path(UI_04).as_os_str(),
        &os("--object-info"),
        fixture_path(OBJECT_INFO).as_os_str(),
    ]);
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    let imported = import(UI_04, Some(&object_info()));
    assert_eq!(ran.stdout, imported.text);
    assert_eq!(ran.stderr.matches("warning:").count(), 2, "{}", ran.stderr);

    let plan = dir.path().join("plan.json");
    std::fs::write(&plan, &ran.stdout).unwrap();
    let ran = blut_web(&[&os("comfy"), &os("export"), plan.as_os_str()]);
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    assert_eq!(
        serde_json::from_str::<Value>(&ran.stdout).unwrap(),
        fixture_json(API)
    );

    // Refused: exit 1 and every problem.
    let ran = blut_web(&[&os("comfy"), &os("import"), fixture_path(UI_04).as_os_str()]);
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(ran.stderr.contains("refused, 6 problems"), "{}", ran.stderr);
    assert!(
        ran.stderr.contains("error: node 3, widgets_values:"),
        "{}",
        ran.stderr
    );
    assert!(ran.stdout.is_empty());
    let mut spec = imported.spec.clone();
    spec.nodes[0].pure = true;
    std::fs::write(&plan, canonical_text(&spec)).unwrap();
    let ran = blut_web(&[&os("comfy"), &os("export"), plan.as_os_str()]);
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(
        ran.stderr.contains("error: node 0, pure:"),
        "{}",
        ran.stderr
    );

    // Usage: a file that cannot be read, a bad server.
    let ran = blut_web(&[&os("comfy"), &os("import"), &os("/nonexistent/wf.json")]);
    assert_eq!(ran.code, Some(2), "{}", ran.stderr);
    let ran = blut_web(&[
        &os("comfy"),
        &os("run"),
        &os("--server"),
        &os("https://gpu-box:8188"),
        &os("--prompt"),
        &os("{}"),
        &os("--out"),
        dir.path().join("out").as_os_str(),
    ]);
    assert_eq!(ran.code, Some(2), "{}", ran.stderr);
}

/// A problem names what the file holds: an input's name, an argument's, a
/// field serde did not expect. None of it reaches the terminal raw, so a
/// file cannot set the window title, clear the screen or recolour it.
#[test]
fn text_from_the_file_in_a_problem_is_escaped_on_the_terminal() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, value: &Value| {
        let path = dir.path().join(name);
        std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path
    };
    // API format: an input named with escapes, linking to a missing node.
    let api = write(
        "api.json",
        &json!({"1": {"class_type": "A", "inputs": {"a\u{1b}]0;pwned\u{7}\u{1b}[2J": ["2", 0]}}}),
    );
    // UI format: an input named with an escape, whose link is not an id.
    let ui = write(
        "ui.json",
        &json!({"nodes": [{"id": 1, "type": "A",
                           "inputs": [{"name": "b\u{1b}[31m", "link": "x"}]}],
                "links": []}),
    );
    // A plan whose comfy.prompt node has an argument named with an escape.
    let mut spec = serde_json::to_value(import(API, None).spec).unwrap();
    spec["nodes"][0]["args"]["k\u{1b}[2J"] = json!(1);
    let args = write("args.json", &spec);
    // A plan with a field PlanSpec does not have: serde's message names it.
    let mut spec = serde_json::to_value(import(API, None).spec).unwrap();
    spec["x\u{1b}[2J"] = json!(1);
    let unknown = write("unknown.json", &spec);

    for (command, path, code, says) in [
        ("import", &api, 1, "inputs.a\\u{1b}]0;pwned\\u{7}\\u{1b}[2J"),
        ("import", &ui, 1, "inputs.b\\u{1b}[31m"),
        ("export", &args, 1, "args.k\\u{1b}[2J"),
        ("export", &unknown, 2, "`x\\u{1b}[2J`"),
    ] {
        let ran = blut_web(&[&os("comfy"), &os(command), path.as_os_str()]);
        let what = format!("{command} {}", path.display());
        assert_eq!(ran.code, Some(code), "{what}: {}", ran.stderr);
        assert!(ran.stderr.contains(says), "{what}: {}", ran.stderr);
        assert!(
            !ran.stderr.chars().any(|c| c.is_control() && c != '\n'),
            "{what}: {:?}",
            ran.stderr
        );
    }
}

/// Whether `text` holds a character that must not reach a terminal as it
/// is, other than a newline.
fn unsafe_on_a_terminal(text: &str) -> bool {
    text.chars().any(|c| c != '\n' && is_unsafe(c))
}

/// The JSON `comfy import` and `export` print holds the file's strings.
/// serde_json leaves an 8-bit CSI (U+009B), a text-direction override and
/// the zero-width characters in them as they are; on stdout each is a JSON
/// escape, so the text parses to the same value and writes none of them.
#[test]
fn json_printed_on_stdout_escapes_what_the_file_put_in_it() {
    let dir = tempfile::tempdir().unwrap();
    let odd = json!({"1": {
        "class_type": "A\u{9b}2J\u{202e}B",
        "inputs": {"t\u{200b}": "x\u{2028}y\u{7f}", "n": 1},
        "_meta": {"title": "\u{61c}t\u{feff}"}
    }});
    let api = dir.path().join("odd.json");
    std::fs::write(&api, serde_json::to_vec(&odd).unwrap()).unwrap();
    let imported = convert::import("odd.json", &std::fs::read(&api).unwrap(), None, None).unwrap();
    assert!(unsafe_on_a_terminal(&imported.text), "the case is real");

    let ran = blut_web(&[&os("comfy"), &os("import"), api.as_os_str()]);
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    assert!(!unsafe_on_a_terminal(&ran.stdout), "{:?}", ran.stdout);
    assert!(ran.stdout.contains("A\\u009b2J\\u202eB"), "{}", ran.stdout);
    let printed: Value = serde_json::from_str(&ran.stdout).unwrap();
    assert_eq!(printed, serde_json::to_value(&imported.spec).unwrap());

    // Export prints the prompt of a plan that holds the same strings.
    let plan = dir.path().join("plan.json");
    std::fs::write(&plan, &imported.text).unwrap();
    let ran = blut_web(&[&os("comfy"), &os("export"), plan.as_os_str()]);
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    assert!(!unsafe_on_a_terminal(&ran.stdout), "{:?}", ran.stdout);
    assert_eq!(serde_json::from_str::<Value>(&ran.stdout).unwrap(), odd);
}

// ── a fake ComfyUI ──────────────────────────────────────────────────

const PROMPT_ID: &str = "4f8c1b2e-7d3a-4e9b-a1c5-0d6e2f9b8a71";

/// What the fake does with the prompt it is sent.
#[derive(Clone)]
enum Script {
    /// `/history` is empty `pending` times, then the prompt has `outputs`.
    Success { pending: usize, outputs: Value },
    /// `POST /prompt` answers 400 with this body.
    Refuse(Value),
    /// The prompt fails on its second poll.
    ExecError,
    /// The prompt never finishes; `/queue` shows it waiting (`queued`) or
    /// running.
    Hang { queued: bool },
    /// `/object_info` answers this text.
    ObjectInfo(String),
}

#[derive(Default, Debug)]
struct Seen {
    prompts: Vec<Value>,
    polls: usize,
    views: Vec<BTreeMap<String, String>>,
    interrupts: Vec<Value>,
    queue_posts: Vec<Value>,
}

struct Fake {
    script: Script,
    files: BTreeMap<String, Vec<u8>>,
    seen: Mutex<Seen>,
}

impl Fake {
    fn new(script: Script) -> Arc<Self> {
        Arc::new(Self {
            script,
            files: BTreeMap::from([
                ("lighthouse_00001_.png".to_string(), b"\x89PNG one".to_vec()),
                ("lighthouse_00002_.png".to_string(), b"\x89PNG two".to_vec()),
                (ODD.to_string(), b"\x89PNG odd".to_vec()),
                (PERSIAN.to_string(), b"\x89PNG persian".to_vec()),
                (ASTRONAUT.to_string(), b"\x89PNG astronaut".to_vec()),
            ]),
            seen: Mutex::new(Seen::default()),
        })
    }

    /// [`Fake::new`], serving a file under each of `names` too.
    fn serving(script: Script, names: &[&str]) -> Arc<Self> {
        let mut fake = Arc::into_inner(Self::new(script)).unwrap();
        for name in names {
            fake.files
                .insert(name.to_string(), format!("PNG {name}").into_bytes());
        }
        Arc::new(fake)
    }

    fn seen<T>(&self, f: impl FnOnce(&Seen) -> T) -> T {
        f(&self.seen.lock().unwrap())
    }
}

async fn fake_prompt(
    State(fake): State<Arc<Fake>>,
    axum::Json(body): axum::Json<Value>,
) -> Response {
    fake.seen.lock().unwrap().prompts.push(body);
    match &fake.script {
        Script::Refuse(answer) => {
            (StatusCode::BAD_REQUEST, axum::Json(answer.clone())).into_response()
        }
        _ => axum::Json(json!({"prompt_id": PROMPT_ID, "number": 7, "node_errors": {}}))
            .into_response(),
    }
}

fn history_entry(outputs: Value, status: Value) -> Value {
    json!({PROMPT_ID: {
        "prompt": [7, PROMPT_ID, fixture_json(API), {"client_id": "c"}, ["9"]],
        "outputs": outputs,
        "status": status,
        "meta": {"9": {"node_id": "9", "display_node": "9", "parent_node": null, "real_node_id": "9"}}
    }})
}

async fn fake_history(State(fake): State<Arc<Fake>>, AxPath(id): AxPath<String>) -> Response {
    let polls = {
        let mut seen = fake.seen.lock().unwrap();
        seen.polls += 1;
        seen.polls
    };
    if id != PROMPT_ID {
        return axum::Json(json!({})).into_response();
    }
    let answer = match &fake.script {
        Script::Success { pending, outputs } if polls > *pending => history_entry(
            outputs.clone(),
            json!({"status_str": "success", "completed": true, "messages": [
                ["execution_start", {"prompt_id": PROMPT_ID, "timestamp": 1766400000000u64}],
                ["execution_success", {"prompt_id": PROMPT_ID, "timestamp": 1766400004000u64}]]}),
        ),
        Script::ExecError if polls > 1 => history_entry(
            json!({}),
            json!({"status_str": "error", "completed": false, "messages": [
                ["execution_start", {"prompt_id": PROMPT_ID, "timestamp": 1766400000000u64}],
                ["execution_error", {"prompt_id": PROMPT_ID, "node_id": "3", "node_type": "KSampler",
                  "executed": ["4", "5", "6", "7"], "exception_message": "CUDA out of memory.\u{1b}[31m",
                  "exception_type": "torch.OutOfMemoryError", "traceback": [], "current_inputs": {},
                  "current_outputs": {}, "timestamp": 1766400001000u64}]]}),
        ),
        _ => json!({}),
    };
    axum::Json(answer).into_response()
}

/// An output whose `/view` never answers.
const NEVER: &str = "never.png";
/// An output whose `/view` answers, sends the first bytes of the file, and
/// then nothing more.
const HALF: &str = "half.png";
/// An output whose name holds a text-direction override: not a plain name,
/// and not text to print as it is.
const ODD: &str = "odd\u{202e}gnp.png";
/// Outputs named after a prefix a person typed, with the joiners ordinary
/// text needs: Persian ("I want"), whose spelling needs the zero-width
/// non-joiner, and the astronaut emoji, a woman and a rocket joined by the
/// zero-width joiner.
const PERSIAN: &str = "\u{645}\u{6cc}\u{200c}\u{62e}\u{648}\u{627}\u{647}\u{645}_00001_.png";
const ASTRONAUT: &str = "\u{1f469}\u{200d}\u{1f680}_00001_.png";

async fn fake_view(
    State(fake): State<Arc<Fake>>,
    Query(query): Query<BTreeMap<String, String>>,
) -> Response {
    let file = query
        .get("filename")
        .and_then(|f| fake.files.get(f))
        .cloned();
    let never = query.get("filename").is_some_and(|f| f == NEVER);
    let half = query.get("filename").is_some_and(|f| f == HALF);
    fake.seen.lock().unwrap().views.push(query);
    if never {
        std::future::pending::<()>().await;
    }
    if half {
        let body = async_stream::stream! {
            yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"\x89PNG first half"));
            std::future::pending::<()>().await;
        };
        return (StatusCode::OK, Body::from_stream(body)).into_response();
    }
    match file {
        Some(bytes) => (StatusCode::OK, bytes).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn fake_interrupt(
    State(fake): State<Arc<Fake>>,
    axum::Json(body): axum::Json<Value>,
) -> Response {
    fake.seen.lock().unwrap().interrupts.push(body);
    StatusCode::OK.into_response()
}

async fn fake_queue(State(fake): State<Arc<Fake>>) -> Response {
    let entry = json!([7, PROMPT_ID, {}, {"client_id": "c"}, ["9"]]);
    let answer = match fake.script {
        Script::Hang { queued: true } => json!({"queue_running": [], "queue_pending": [entry]}),
        Script::Hang { queued: false } => json!({"queue_running": [entry], "queue_pending": []}),
        _ => json!({"queue_running": [], "queue_pending": []}),
    };
    axum::Json(answer).into_response()
}

async fn fake_queue_post(
    State(fake): State<Arc<Fake>>,
    axum::Json(body): axum::Json<Value>,
) -> Response {
    fake.seen.lock().unwrap().queue_posts.push(body);
    StatusCode::OK.into_response()
}

/// What the fake's `/object_info` answers: the fixture, and a class whose
/// name and display name hold an 8-bit CSI and a text-direction override.
fn served_object_info() -> Value {
    let mut info = fixture_json(OBJECT_INFO);
    info["Odd\u{9b}2J\u{202e}Node"] =
        json!({"display_name": "odd\u{202e}", "input": {"required": {}}});
    info
}

async fn fake_object_info(State(fake): State<Arc<Fake>>) -> Response {
    match &fake.script {
        Script::ObjectInfo(text) => {
            ([(header::CONTENT_TYPE, "application/json")], text.clone()).into_response()
        }
        _ => axum::Json(served_object_info()).into_response(),
    }
}

/// Serve `fake` on a free loopback port; its `http://` address.
async fn serve(fake: Arc<Fake>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/prompt", post(fake_prompt))
        .route("/history/{id}", get(fake_history))
        .route("/view", get(fake_view))
        .route("/interrupt", post(fake_interrupt))
        .route("/queue", get(fake_queue).post(fake_queue_post))
        .route("/object_info", get(fake_object_info))
        .with_state(fake);
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

/// `blut-web ARGS…`, waited for (at most 60 s) while this runtime keeps
/// serving the fake.
async fn run_bin(args: Vec<OsString>) -> Ran {
    run_bin_told(args, None).await
}

/// [`run_bin`], with `BLUT_MAY_LEAVE_BOX` set to `may_leave`, or unset (a
/// shell) when it is `None`.
async fn run_bin_told(args: Vec<OsString>, may_leave: Option<&str>) -> Ran {
    let mut command = tokio::process::Command::new(BIN);
    command.args(&args).env_remove("RUST_LOG");
    match may_leave {
        Some(value) => command.env(client::ENV_MAY_LEAVE_BOX, value),
        None => command.env_remove(client::ENV_MAY_LEAVE_BOX),
    };
    let child = command.kill_on_drop(true).output();
    let out = tokio::time::timeout(Duration::from_secs(60), child)
        .await
        .expect("blut-web comfy run finishes within 60 s")
        .unwrap();
    Ran {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_args(server: &str, prompt: &Value, timeout: u64, out: &Path) -> Vec<OsString> {
    vec![
        os("comfy"),
        os("run"),
        os("--server"),
        os(server),
        os("--prompt"),
        os(&prompt.to_string()),
        os("--timeout"),
        os(&timeout.to_string()),
        os("--out"),
        out.as_os_str().to_os_string(),
    ]
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The outputs the fake reports for the API fixture's SaveImage node.
fn two_images() -> Value {
    json!({"9": {"images": [
        {"filename": "lighthouse_00001_.png", "subfolder": "", "type": "output"},
        {"filename": "lighthouse_00002_.png", "subfolder": "lighthouse runs/a&b", "type": "output"}
    ]}})
}

/// EMIT-3: `blut-web comfy run` is the program of the `comfy.prompt`
/// cookbook node, so its prompt is a job's data. It goes to a server on
/// another machine only when the engine told the process that the job's
/// custody lets data leave this one (`BLUT_MAY_LEAVE_BOX=1`, set on every
/// node after its own environment). Unset (a shell), `0` (a restricted
/// job) or anything else, such a server is refused with exit 77 before
/// anything opens, an address or a name alike, and no output directory is
/// made. The operator's own server on this machine is served as before,
/// by a loopback address or by `localhost`.
#[tokio::test]
async fn a_prompt_leaves_this_machine_only_when_its_job_may() {
    let dir = tempfile::tempdir().unwrap();
    let prompt = fixture_json(API);
    for (server, told) in [
        ("http://192.0.2.1:8188", None),
        ("http://192.0.2.1:8188", Some("0")),
        ("http://gpu-box.invalid:8188", Some("0")),
        ("http://192.0.2.1:8188", Some("yes")),
    ] {
        let out = dir.path().join("refused");
        let ran = run_bin_told(run_args(server, &prompt, 1, &out), told).await;
        assert_eq!(ran.code, Some(77), "{server} {told:?}: {}", ran.stderr);
        assert!(
            ran.stderr.contains("is not on this machine"),
            "{server} {told:?}: {}",
            ran.stderr
        );
        assert!(!out.exists(), "{server} {told:?}");
    }
    // The control: told it may leave, it goes on to the network (a
    // documentation address: unreachable, or out of its one second).
    let out = dir.path().join("told");
    let ran = run_bin_told(
        run_args("http://192.0.2.1:8188", &prompt, 1, &out),
        Some("1"),
    )
    .await;
    assert!(
        matches!(ran.code, Some(1 | 75)),
        "{:?}: {}",
        ran.code,
        ran.stderr
    );
    assert!(
        !ran.stderr.contains("is not on this machine"),
        "{}",
        ran.stderr
    );

    // This machine, unset as at a shell: by address and by name.
    for by_name in [false, true] {
        let fake = Fake::new(Script::Success {
            pending: 0,
            outputs: two_images(),
        });
        let mut server = serve(fake.clone()).await;
        if by_name {
            server = server.replace("127.0.0.1", "localhost");
        }
        let out = dir.path().join(format!("here-{by_name}"));
        let ran = run_bin_told(run_args(&server, &prompt, 60, &out), None).await;
        assert_eq!(ran.code, Some(0), "{server}: {}", ran.stderr);
        fake.seen(|seen| assert_eq!(seen.prompts.len(), 1, "{server}"));
    }
}

#[tokio::test]
async fn success_after_two_polls_fetches_every_file_with_its_sha256() {
    let fake = Fake::new(Script::Success {
        pending: 1,
        outputs: two_images(),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    let prompt = fixture_json(API);
    let ran = run_bin(run_args(&server, &prompt, 60, &out)).await;
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    assert!(ran.stdout.contains("2 file(s)"), "{}", ran.stdout);

    // It sent the prompt as it is, with a client id, and polled twice.
    fake.seen(|seen| {
        assert_eq!(seen.prompts.len(), 1);
        assert_eq!(seen.prompts[0]["prompt"], prompt);
        assert!(
            seen.prompts[0]["client_id"]
                .as_str()
                .is_some_and(|c| c.len() == 32)
        );
        assert_eq!(seen.polls, 2);
        assert_eq!(seen.views.len(), 2);
        let second = &seen.views[1];
        assert_eq!(second["filename"], "lighthouse_00002_.png");
        assert_eq!(second["subfolder"], "lighthouse runs/a&b");
        assert_eq!(second["type"], "output");
        assert!(seen.interrupts.is_empty() && seen.queue_posts.is_empty());
    });

    // The files, and the record of them.
    let result: RunResult =
        serde_json::from_slice(&std::fs::read(out.join(RESULT_FILE)).unwrap()).unwrap();
    assert_eq!(result.schema, RESULT_SCHEMA);
    assert_eq!(result.server, server);
    assert_eq!(result.prompt_id, PROMPT_ID);
    assert_eq!(result.files.len(), 2);
    for (file, name) in result
        .files
        .iter()
        .zip(["lighthouse_00001_.png", "lighthouse_00002_.png"])
    {
        let bytes = std::fs::read(out.join("9").join(name)).unwrap();
        assert_eq!(bytes, fake.files[name]);
        assert_eq!(file.node, "9");
        assert_eq!(file.filename, name);
        assert_eq!(file.path, format!("9/{name}"));
        assert_eq!(file.bytes, bytes.len() as u64);
        assert_eq!(file.sha256, sha256(&bytes));
    }
    assert_eq!(result.files[1].subfolder, "lighthouse runs/a&b");
}

#[tokio::test]
async fn a_refused_prompt_exits_2_with_the_node_errors() {
    let fake = Fake::new(Script::Refuse(json!({
        "error": {"type": "prompt_outputs_failed_validation",
                  "message": "Prompt outputs failed validation", "details": "", "extra_info": {}},
        "node_errors": {"4": {"errors": [{"type": "value_not_in_list", "message": "Value not in list",
            "details": "ckpt_name: 'sd15\u{1b}[2J.safetensors' not in ['v1-5-pruned-emaonly-fp16.safetensors']",
            "extra_info": {"input_name": "ckpt_name"}}],
            "dependent_outputs": ["9"], "class_type": "CheckpointLoaderSimple"}}
    })));
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let ran = run_bin(run_args(
        &server,
        &fixture_json(API),
        60,
        &dir.path().join("o"),
    ))
    .await;
    // 2: a refusal, which retrying does not change (BLUT's exit table).
    assert_eq!(ran.code, Some(2), "{}", ran.stderr);
    assert!(
        ran.stderr.contains("Prompt outputs failed validation"),
        "{}",
        ran.stderr
    );
    assert!(
        ran.stderr
            .contains("node 4 (CheckpointLoaderSimple): Value not in list: ckpt_name"),
        "{}",
        ran.stderr
    );
    // What the server said is escaped, never passed to the terminal raw.
    assert!(!ran.stderr.contains('\u{1b}'), "{}", ran.stderr);
    assert!(ran.stderr.contains("\\u{1b}[2J"), "{}", ran.stderr);
    assert_eq!(fake.seen(|s| s.polls), 0);
    assert!(!dir.path().join("o").exists());
}

/// A refusal with ten thousand node errors, about a node whose id is long
/// and whose class is past the cut: the run ends refused at once, listing
/// the first errors and counting the rest, never a line per error each
/// with the id and class written out again.
#[tokio::test]
async fn a_refusal_with_many_node_errors_lists_the_first_and_counts_the_rest() {
    let node = "\u{20000}".repeat(10_000);
    let errors: Vec<Value> = (0..10_000).map(|_| json!({})).collect();
    let fake = Fake::new(Script::Refuse(json!({
        "node_errors": {node: {"class_type": "C".repeat(2001), "errors": errors}}
    })));
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o");
    let start = std::time::Instant::now();
    let err = run_here(
        &server,
        &out,
        Duration::from_secs(60),
        Limits::default(),
        never(),
    )
    .await
    .unwrap_err();
    let took = start.elapsed();
    let RunError::Refused(text) = &err else {
        panic!(
            "not a refusal: {}",
            err.to_string().chars().take(200).collect::<String>()
        );
    };
    assert_eq!(err.exit_code(), 2);
    assert!(text.len() < 1 << 20, "{} bytes", text.len());
    assert_eq!(text.lines().count(), 51, "50 errors and the count");
    assert!(
        text.ends_with("and 9950 more node errors, not listed"),
        "{}",
        text.lines().last().unwrap_or_default()
    );
    assert!(took < Duration::from_secs(5), "took {took:?}");
    assert_eq!(fake.seen(|s| s.polls), 0);
    assert!(!out.exists());
}

#[tokio::test]
async fn an_execution_error_exits_1() {
    let fake = Fake::new(Script::ExecError);
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let ran = run_bin(run_args(
        &server,
        &fixture_json(API),
        60,
        &dir.path().join("o"),
    ))
    .await;
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(
        ran.stderr
            .contains("node 3 (KSampler): torch.OutOfMemoryError: CUDA out of memory."),
        "{}",
        ran.stderr
    );
    assert!(!ran.stderr.contains('\u{1b}'), "{}", ran.stderr);
    assert_eq!(fake.seen(|s| s.views.len()), 0);
    assert!(!dir.path().join("o").join(RESULT_FILE).exists());
}

#[tokio::test]
async fn an_output_name_from_the_server_that_is_not_a_plain_name_is_refused() {
    for (outputs, says) in [
        (
            json!({"9": {"images": [
                {"filename": "lighthouse_00001_.png", "subfolder": "", "type": "output"},
                {"filename": "../../escape.png", "subfolder": "", "type": "output"}]}}),
            "not a plain file name",
        ),
        (
            json!({"../99": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}}),
            "not in the prompt",
        ),
    ] {
        let fake = Fake::new(Script::Success {
            pending: 0,
            outputs,
        });
        let server = serve(fake.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a").join("b").join("outputs");
        let ran = run_bin(run_args(&server, &fixture_json(API), 60, &out)).await;
        // 1: the server answered outside the protocol.
        assert_eq!(ran.code, Some(1), "{}", ran.stderr);
        assert!(ran.stderr.contains(says), "{}", ran.stderr);
        // Checked before anything was fetched or written.
        assert_eq!(fake.seen(|s| s.views.len()), 0);
        assert!(!out.exists());
        assert!(!dir.path().join("a").join("escape.png").exists());
        assert!(!dir.path().join("escape.png").exists());
    }
}

#[tokio::test]
async fn a_timeout_stops_the_prompt_and_exits_1_saying_it_timed_out() {
    // Running: interrupted, by its id.
    let fake = Fake::new(Script::Hang { queued: false });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let started = std::time::Instant::now();
    let ran = run_bin(run_args(
        &server,
        &fixture_json(API),
        1,
        &dir.path().join("o"),
    ))
    .await;
    // 1, the table's failure; the message is what says it timed out.
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(ran.stderr.contains("the timeout passed"), "{}", ran.stderr);
    assert!(started.elapsed() < Duration::from_secs(20));
    fake.seen(|seen| {
        assert!(seen.polls >= 1);
        assert_eq!(seen.interrupts, vec![json!({"prompt_id": PROMPT_ID})]);
        assert!(seen.queue_posts.is_empty());
    });

    // Still queued: deleted from the queue, and nothing else interrupted.
    let fake = Fake::new(Script::Hang { queued: true });
    let server = serve(fake.clone()).await;
    let ran = run_bin(run_args(
        &server,
        &fixture_json(API),
        1,
        &dir.path().join("p"),
    ))
    .await;
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(ran.stderr.contains("the timeout passed"), "{}", ran.stderr);
    fake.seen(|seen| {
        assert!(seen.interrupts.is_empty());
        assert_eq!(seen.queue_posts, vec![json!({"delete": [PROMPT_ID]})]);
    });
}

#[tokio::test]
async fn sigterm_stops_the_prompt_and_exits_130() {
    let fake = Fake::new(Script::Hang { queued: false });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let child = tokio::process::Command::new(BIN)
        .args(run_args(
            &server,
            &fixture_json(API),
            600,
            &dir.path().join("o"),
        ))
        .env_remove("RUST_LOG")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let pid = child.id().unwrap();
    // Wait until it is polling: the prompt is queued and has an id.
    let polling = async {
        while fake.seen(|s| s.polls) == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), polling)
        .await
        .expect("the run polls");
    let killed = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    let out = tokio::time::timeout(Duration::from_secs(30), child.wait_with_output())
        .await
        .expect("it exits after SIGTERM")
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(130), "{stderr}");
    assert!(stderr.contains("cancelled"), "{stderr}");
    assert_eq!(
        fake.seen(|s| s.interrupts.clone()),
        vec![json!({"prompt_id": PROMPT_ID})]
    );
}

#[tokio::test]
async fn an_unreachable_server_exits_75() {
    // A port that was free a moment ago and has no listener now.
    let address = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap()
    };
    let dir = tempfile::tempdir().unwrap();
    let ran = run_bin(run_args(
        &format!("http://{address}"),
        &fixture_json(API),
        60,
        &dir.path().join("o"),
    ))
    .await;
    // 75: temporarily unavailable, try again later.
    assert_eq!(ran.code, Some(75), "{}", ran.stderr);
    assert!(ran.stderr.contains("cannot reach"), "{}", ran.stderr);
}

#[tokio::test]
async fn object_info_prints_the_servers_node_definitions() {
    let fake = Fake::new(Script::ExecError);
    let server = serve(fake).await;
    let ran = run_bin(vec![
        os("comfy"),
        os("object-info"),
        os("--server"),
        os(&server),
    ])
    .await;
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    let printed: Value = serde_json::from_str(&ran.stdout).unwrap();
    assert_eq!(printed, served_object_info());
    // The server's strings are JSON escapes on stdout, not raw characters.
    assert!(!unsafe_on_a_terminal(&ran.stdout), "{:?}", ran.stdout);
    assert!(
        ran.stdout.contains("Odd\\u009b2J\\u202eNode"),
        "{}",
        ran.stdout
    );
    // What it printed names the 0.4 workflow's widgets.
    let info = ObjectInfo::parse(ran.stdout.as_bytes()).unwrap();
    assert_eq!(
        info.widget_names("KSampler").unwrap(),
        [
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise"
        ]
    );
}

/// An answer nested as deep as the client parses, two spaces of indent per
/// level, is a hundred times larger pretty-printed: 2.4 MB of it would print
/// about 300 MB. `object-info` measures what it would print, refuses past
/// its limit, and prints nothing; it never builds the text in memory.
#[tokio::test]
async fn object_info_too_large_to_print_is_refused_and_prints_nothing() {
    let depth = 125;
    let zeros = vec!["0"; 1_200_000].join(",");
    let text = format!(
        "{{\"Deep\":{}{zeros}{}}}",
        "[".repeat(depth),
        "]".repeat(depth)
    );
    let fake = Fake::new(Script::ObjectInfo(text));
    let server = serve(fake).await;
    let ran = run_bin(vec![
        os("comfy"),
        os("object-info"),
        os("--server"),
        os(&server),
    ])
    .await;
    // 1: the server answered outside what the client accepts.
    assert_eq!(ran.code, Some(1), "{}", ran.stderr);
    assert!(ran.stdout.is_empty(), "{} bytes printed", ran.stdout.len());
    assert!(ran.stderr.contains("nothing was printed"), "{}", ran.stderr);
    assert!(
        ran.stderr.contains(&format!(
            "more than {} bytes",
            blut_web::gui::comfy::cli::MAX_OBJECT_INFO_TEXT
        )),
        "{}",
        ran.stderr
    );
}

// ── what one run fetches ────────────────────────────────────────────

/// `client::run` in this process, with `limits`, against the fake at
/// `server`.
async fn run_here(
    server: &str,
    out: &Path,
    timeout: Duration,
    limits: Limits,
    cancel: impl Future<Output = ()>,
) -> Result<RunResult, RunError> {
    let request = RunRequest {
        server: ServerUrl::parse(server).unwrap(),
        prompt: fixture_json(API),
        timeout,
        out: out.to_path_buf(),
        limits,
        reach: Reach::ThisMachine,
    };
    client::run(&request, cancel).await
}

fn never() -> std::future::Pending<()> {
    std::future::pending()
}

/// A history answer may name any number of files; one run fetches at most
/// `MAX_OUTPUT_FILES`, and more are refused before the first is fetched.
#[tokio::test]
async fn more_output_files_than_one_run_fetches_are_refused_before_any_is_fetched() {
    let images: Vec<Value> = (0..=MAX_OUTPUT_FILES)
        .map(|i| json!({"filename": format!("f{i}.png"), "subfolder": "", "type": "output"}))
        .collect();
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: json!({"9": {"images": images}}),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    let err = run_here(
        &server,
        &out,
        Duration::from_secs(60),
        Limits::default(),
        never(),
    )
    .await
    .unwrap_err();
    let says = format!("more than {MAX_OUTPUT_FILES} output files");
    assert!(
        matches!(&err, RunError::Protocol(m) if m.contains(&says)),
        "{err}"
    );
    assert_eq!(err.exit_code(), 1);
    assert_eq!(fake.seen(|s| s.views.len()), 0);
    assert!(!out.exists());

    // A lowered limit: two outputs, one allowed.
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: two_images(),
    });
    let server = serve(fake.clone()).await;
    let limits = Limits {
        max_files: 1,
        ..Limits::default()
    };
    let err = run_here(&server, &out, Duration::from_secs(60), limits, never())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("more than 1 output files"),
        "{err}"
    );
    assert_eq!(fake.seen(|s| s.views.len()), 0);
    assert!(!out.exists());
}

/// The byte limit is for the whole run, not each file, and a run that
/// fails while fetching leaves nothing it made: not the files fetched whole,
/// not the one cut short, not the directories.
#[tokio::test]
async fn one_run_fetches_at_most_its_byte_limit_and_a_failed_fetch_leaves_nothing() {
    // The fake's two files are 8 bytes each: 16 fit, 15 do not.
    for (max_bytes, fits) in [(16, true), (15, false)] {
        let fake = Fake::new(Script::Success {
            pending: 0,
            outputs: two_images(),
        });
        let server = serve(fake.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("a").join("outputs");
        let limits = Limits {
            max_bytes,
            ..Limits::default()
        };
        let ran = run_here(&server, &out, Duration::from_secs(60), limits, never()).await;
        assert_eq!(fake.seen(|s| s.views.len()), 2);
        if fits {
            let result = ran.unwrap();
            assert_eq!(result.files.iter().map(|f| f.bytes).sum::<u64>(), 16);
            assert!(out.join(RESULT_FILE).is_file());
            continue;
        }
        let err = ran.unwrap_err();
        assert!(
            matches!(&err, RunError::Protocol(m) if m.contains("more than 15 bytes")),
            "{err}"
        );
        assert!(!dir.path().join("a").exists(), "the run left what it made");
        assert!(dir.path().is_dir());
    }

    // An output directory that was there is kept, with what was in it.
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: two_images(),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("keep.txt"), b"mine").unwrap();
    let limits = Limits {
        max_bytes: 10,
        ..Limits::default()
    };
    run_here(&server, &out, Duration::from_secs(60), limits, never())
        .await
        .unwrap_err();
    let left: Vec<_> = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(left, ["keep.txt"]);

    // A timeout, or a stop, while the server has not answered for a file:
    // the file fetched whole before it is removed too.
    let stalled = json!({"9": {"images": [
        {"filename": "lighthouse_00001_.png", "subfolder": "", "type": "output"},
        {"filename": NEVER, "subfolder": "", "type": "output"}]}});
    for timed_out in [true, false] {
        let fake = Fake::new(Script::Success {
            pending: 0,
            outputs: stalled.clone(),
        });
        let server = serve(fake.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("outputs");
        let (timeout, stop) = if timed_out {
            (Duration::from_secs(2), Duration::from_secs(600))
        } else {
            (Duration::from_secs(600), Duration::from_secs(2))
        };
        let err = run_here(
            &server,
            &out,
            timeout,
            Limits::default(),
            tokio::time::sleep(stop),
        )
        .await
        .unwrap_err();
        if timed_out {
            assert_eq!(err, RunError::Timeout { stopped: false });
        } else {
            assert_eq!(err, RunError::Cancelled);
        }
        assert_eq!(fake.seen(|s| s.views.len()), 2, "both files were asked for");
        assert!(!out.exists(), "the run left what it made");
    }
}

/// Finishes once `file` exists and holds at least one byte.
async fn written(file: PathBuf) {
    while !std::fs::metadata(&file).is_ok_and(|m| m.len() > 0) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A timeout, or a stop, in the middle of a file: the server sent its first
/// bytes and then nothing more. The file, half written, is removed with the
/// rest of what the run made.
#[tokio::test]
async fn a_file_cut_off_half_written_is_removed() {
    let stalled = json!({"9": {"images": [
        {"filename": "lighthouse_00001_.png", "subfolder": "", "type": "output"},
        {"filename": HALF, "subfolder": "", "type": "output"}]}});
    // Stopped once the file holds bytes: the stop comes after it exists.
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: stalled.clone(),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    let half = out.join("9").join(HALF);
    let err = run_here(
        &server,
        &out,
        Duration::from_secs(60),
        Limits::default(),
        written(half.clone()),
    )
    .await
    .unwrap_err();
    assert_eq!(err, RunError::Cancelled);
    assert!(!out.exists(), "the run left what it made");

    // Timed out, while the file was seen holding bytes.
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: stalled,
    });
    let server = serve(fake.clone()).await;
    let (ran, seen) = tokio::join!(
        run_here(
            &server,
            &out,
            Duration::from_secs(3),
            Limits::default(),
            never()
        ),
        tokio::time::timeout(Duration::from_secs(30), written(half.clone())),
    );
    assert!(seen.is_ok(), "the file was never half written");
    assert_eq!(ran.unwrap_err(), RunError::Timeout { stopped: false });
    assert!(!out.exists(), "the run left what it made");
}

/// A file name from the server that would reorder its text where it is
/// shown (a text-direction override makes `invoice\u{202e}fdp.exe` look
/// like `invoiceexe.pdf`), that holds a character that only hides (a
/// zero-width space, a tag character, a soft hyphen: each makes a name that
/// looks like `a.png`), or that starts with `-` and would be read as an
/// option, is not a plain name: the run is refused before any file is
/// fetched, nothing is made here, and the message escapes the name.
#[tokio::test]
async fn a_servers_file_name_that_reorders_hides_or_looks_like_an_option_is_refused() {
    for (name, escaped) in [
        (ODD, "odd\\u{202e}gnp.png"),
        ("invoice\u{202e}fdp.exe", "invoice\\u{202e}fdp.exe"),
        ("a\u{200b}b.png", "a\\u{200b}b.png"),
        ("\u{feff}z.png", "\\u{feff}z.png"),
        ("x\u{2066}y.png", "x\\u{2066}y.png"),
        ("a\u{e0041}.png", "a\\u{e0041}.png"),
        ("a\u{ad}.png", "a\\u{ad}.png"),
        ("-rf.png", "-rf.png"),
    ] {
        let fake = Fake::new(Script::Success {
            pending: 0,
            outputs: json!({"9": {"images": [
                {"filename": "lighthouse_00001_.png", "subfolder": "", "type": "output"},
                {"filename": name, "subfolder": "", "type": "output"}]}}),
        });
        let server = serve(fake.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("outputs");
        let err = run_here(
            &server,
            &out,
            Duration::from_secs(60),
            Limits::default(),
            never(),
        )
        .await
        .unwrap_err();
        let shown = err.to_string();
        assert!(matches!(err, RunError::Protocol(_)), "{name:?}: {shown}");
        assert!(shown.contains("not a plain file name"), "{shown}");
        assert!(shown.contains(escaped), "{shown}");
        assert!(!unsafe_on_a_terminal(&shown), "{shown:?}");
        assert_eq!(fake.seen(|s| s.views.len()), 0, "{name:?}");
        assert!(!out.exists(), "{name:?}");
    }
}

/// ComfyUI names an output after the prefix a person typed, and ordinary
/// text holds joiners: Persian spelling needs the zero-width non-joiner, and
/// an emoji sequence the zero-width joiner. Such a name is a plain name: the
/// file is fetched under it, and the record lists it as the server gave it.
#[tokio::test]
async fn a_servers_file_name_with_the_joiners_ordinary_text_needs_is_fetched() {
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: json!({"9": {"images": [
            {"filename": PERSIAN, "subfolder": "", "type": "output"},
            {"filename": ASTRONAUT, "subfolder": "", "type": "output"}]}}),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    let result = run_here(
        &server,
        &out,
        Duration::from_secs(60),
        Limits::default(),
        never(),
    )
    .await
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fake.seen(|s| s.views.len()), 2);
    assert_eq!(result.files.len(), 2);
    for (file, name) in result.files.iter().zip([PERSIAN, ASTRONAUT]) {
        assert_eq!(file.filename, name);
        assert_eq!(file.path, format!("9/{name}"));
        let bytes = std::fs::read(out.join("9").join(name)).unwrap();
        assert_eq!(bytes, fake.files[name]);
        assert_eq!(file.sha256, sha256(&bytes));
    }
}

/// Run against a server whose history lists `names` as outputs of node 9,
/// into `out`; what the run ended with, and how many files it fetched.
async fn run_naming(names: &[&str], out: &Path) -> (Result<RunResult, RunError>, usize) {
    let images: Vec<Value> = names
        .iter()
        .map(|name| json!({"filename": name, "subfolder": "", "type": "output"}))
        .collect();
    let fake = Fake::serving(
        Script::Success {
            pending: 0,
            outputs: json!({"9": {"images": images}}),
        },
        names,
    );
    let server = serve(fake.clone()).await;
    let ran = run_here(
        &server,
        out,
        Duration::from_secs(60),
        Limits::default(),
        never(),
    )
    .await;
    (ran, fake.seen(|s| s.views.len()))
}

/// A file name from the server that starts or ends with a space (of any
/// kind), so that it sits beside the name without it looking the same, or
/// that Windows would not write as named (a trailing dot it drops, a device
/// such as `NUL` or `con.txt`), is not a plain name: the run is refused
/// before any file is fetched. Each was fetched before.
#[tokio::test]
async fn a_servers_file_name_with_a_space_at_an_end_a_trailing_dot_or_a_device_is_refused() {
    for name in [
        "lighthouse_00001_.png ",
        " lighthouse_00001_.png",
        "lighthouse_00001_.png\u{a0}",
        "\u{3000}lighthouse_00001_.png",
        "x.exe.",
        "NUL",
        "con.txt",
        "Com1.png",
        "lpt\u{b9}.tar.gz",
        "CONOUT$",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("outputs");
        let (ran, views) = run_naming(&["lighthouse_00001_.png", name], &out).await;
        let err = ran.unwrap_err();
        let shown = err.to_string();
        assert!(matches!(err, RunError::Protocol(_)), "{name:?}: {shown}");
        assert!(shown.contains("not a plain file name"), "{shown}");
        assert!(!unsafe_on_a_terminal(&shown), "{shown:?}");
        assert_eq!(views, 0, "{name:?}");
        assert!(!out.exists(), "{name:?}");
    }
}

/// A file name from the server whose ends an invisible character hides (a
/// space, then a variation selector or a joiner that draws nothing), that
/// starts or ends with a blank that is not whitespace (the Braille blank),
/// or that starts with a joiner or selector, which joins or selects nothing
/// there (`\u{200d}.png` shows as `.png`, `\u{fe0f}` as nothing), is not a
/// plain name: the run is refused before any file is fetched. Each was
/// fetched before, beside the name it looks like.
#[tokio::test]
async fn a_servers_file_name_whose_end_an_invisible_character_or_a_blank_hides_is_refused() {
    for name in [
        "lighthouse_00001_.png \u{fe0f}",
        "lighthouse_00001_.png\u{a0}\u{200d}",
        "lighthouse_00001_.png \u{34f}",
        "\u{200c} lighthouse_00001_.png",
        "\u{fe0f}\u{3000}lighthouse_00001_.png",
        "lighthouse_00001_.png\u{2800}",
        "\u{2800}lighthouse_00001_.png",
        "\u{200d}.png",
        "\u{fe0f}",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("outputs");
        let (ran, views) = run_naming(&["lighthouse_00001_.png", name], &out).await;
        let err = ran.unwrap_err();
        let shown = err.to_string();
        assert!(matches!(err, RunError::Protocol(_)), "{name:?}: {shown}");
        assert!(shown.contains("not a plain file name"), "{shown}");
        assert!(!unsafe_on_a_terminal(&shown), "{shown:?}");
        assert_eq!(views, 0, "{name:?}");
        assert!(!out.exists(), "{name:?}");
    }
}

/// Two outputs of one node whose names differ only in the invisible
/// characters a plain name keeps (a joiner, a variation selector, the
/// combining grapheme joiner, a Mongolian selector) or in which blank they
/// use (a space, a no-break space, the Braille blank) would sit in one
/// folder looking the same: the run is refused before any file is fetched.
/// Each pair was fetched before, as two files.
#[tokio::test]
async fn two_outputs_of_a_node_whose_names_look_the_same_are_refused() {
    for (first, second) in [
        ("x.png", "x\u{fe0f}.png"),
        ("x.png", "x\u{200d}.png"),
        ("x.png", "x\u{200c}.png"),
        ("x.png", "x\u{34f}.png"),
        ("x.png", "x\u{180b}.png"),
        ("x.png", "x.png\u{e0100}"),
        ("a b.png", "a\u{a0}b.png"),
        ("a b.png", "a\u{2800}b.png"),
        ("a b.png", "a \u{fe0f}b.png"),
        ("\u{2764}\u{fe0f}.png", "\u{2764}.png"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("outputs");
        let (ran, views) = run_naming(&[first, second], &out).await;
        let err = ran.unwrap_err();
        let shown = err.to_string();
        assert!(matches!(err, RunError::Protocol(_)), "{second:?}: {shown}");
        assert!(shown.contains("which look the same"), "{shown}");
        assert!(!unsafe_on_a_terminal(&shown), "{shown:?}");
        assert_eq!(views, 0, "{second:?}");
        assert!(!out.exists(), "{second:?}");
    }
    // Names that differ where it shows are two files, as before.
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("outputs");
    let (ran, views) = run_naming(&["a b.png", "ab.png", "a\u{a0}.png"], &out).await;
    let result = ran.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((result.files.len(), views), (3, 3));
}

/// When writing an output here fails (a file of that name is there
/// already), the message escapes the path like all text from the server,
/// the directory's name included, and the file that was there is kept.
#[tokio::test]
async fn a_failed_write_names_the_file_escaped() {
    let name = "lighthouse_00001_.png";
    let fake = Fake::new(Script::Success {
        pending: 0,
        outputs: json!({"9": {"images": [{"filename": name, "subfolder": "", "type": "output"}]}}),
    });
    let server = serve(fake.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out\u{202e}puts");
    std::fs::create_dir_all(out.join("9")).unwrap();
    std::fs::write(out.join("9").join(name), b"mine").unwrap();
    let err = run_here(
        &server,
        &out,
        Duration::from_secs(60),
        Limits::default(),
        never(),
    )
    .await
    .unwrap_err();
    let shown = err.to_string();
    assert!(matches!(err, RunError::Local(_)), "{shown}");
    assert!(shown.contains("out\\u{202e}puts"), "{shown}");
    assert!(!unsafe_on_a_terminal(&shown), "{shown:?}");
    assert_eq!(std::fs::read(out.join("9").join(name)).unwrap(), b"mine");
}

// ── the cookbook ────────────────────────────────────────────────────

#[test]
fn the_cookbook_manifest_loads_with_no_findings_and_declares_the_stage() {
    let loaded = blut::cookbooks::manifest::load_checked(&cookbook_dir())
        .unwrap_or_else(|errors| panic!("{errors}"));
    assert!(loaded.warnings.is_empty(), "{:#?}", loaded.warnings);
    let manifest = &loaded.manifest;
    assert_eq!(manifest.nodes.len(), 1);
    let node = &manifest.nodes[0];
    assert_eq!(format!("{}.{}", manifest.name, node.id), COMFY_STAGE);
    assert_eq!(node.outputs["outputs"].kind, "comfy.outputs");
    assert!(node.inputs.is_empty());
    // Its arguments are ComfyPromptArgs, with the import's defaults.
    let args = serde_json::to_value(ComfyPromptArgs {
        server: String::new(),
        prompt: json!({}),
        timeout: 0,
    })
    .unwrap();
    let declared: Vec<&String> = node.args.keys().collect();
    let fields: Vec<&String> = args.as_object().unwrap().keys().collect();
    assert_eq!(declared, fields);
    assert_eq!(node.args["server"].default, Some(json!(DEFAULT_SERVER)));
    assert_eq!(node.args["timeout"].default, Some(json!(DEFAULT_TIMEOUT)));
    assert_eq!(node.args["prompt"].default, None, "the prompt is required");
}

#[derive(clap::Parser, Debug)]
struct WebCli {
    #[command(subcommand)]
    command: Top,
}

#[derive(clap::Subcommand, Debug)]
enum Top {
    Comfy {
        #[command(subcommand)]
        cmd: ComfyCommand,
    },
}

#[tokio::test]
async fn the_argv_the_cookbook_makes_is_the_one_comfy_run_parses_and_runs() {
    use clap::Parser as _;
    let fake = Fake::new(Script::Success {
        pending: 1,
        outputs: two_images(),
    });
    let server = serve(fake.clone()).await;
    let imported =
        convert::import(UI_1, &fixture(UI_1), Some(&object_info()), Some(&server)).unwrap();

    // The command line the cookbook's rules make from the imported node.
    let loaded = blut::cookbooks::manifest::load_checked(&cookbook_dir()).unwrap();
    let decl = &loaded.manifest.nodes[0];
    let dir = tempfile::tempdir().unwrap();
    let out_dir = dir.path().join("out");
    let outputs = BTreeMap::from([("outputs".to_string(), out_dir.join("outputs"))]);
    let args = imported.spec.nodes[0].args.as_object().unwrap().clone();
    let bindings = blut::cookbooks::argv::Bindings::new(&args, &decl.args, dir.path(), &out_dir)
        .with_outputs(&outputs);
    let argv = blut::cookbooks::argv::render(&decl.run, decl.call.as_deref(), &bindings).unwrap();
    assert_eq!(argv[..3], ["blut-web", "comfy", "run"]);

    // It parses as `comfy run`, with every value intact.
    let parsed = WebCli::try_parse_from(&argv).unwrap_or_else(|e| panic!("{e}\n{argv:?}"));
    let Top::Comfy {
        cmd:
            ComfyCommand::Run {
                server: parsed_server,
                prompt,
                timeout,
                out,
            },
    } = parsed.command
    else {
        panic!("not `comfy run`: {argv:?}");
    };
    assert_eq!(parsed_server, server);
    assert_eq!(
        serde_json::from_str::<Value>(&prompt).unwrap(),
        args["prompt"]
    );
    assert_eq!(timeout, DEFAULT_TIMEOUT);
    assert_eq!(out, out_dir.join("outputs"));

    // And the program runs it.
    let ran = run_bin(argv[1..].iter().map(OsString::from).collect()).await;
    assert_eq!(ran.code, Some(0), "{}", ran.stderr);
    let result: RunResult =
        serde_json::from_slice(&std::fs::read(out_dir.join("outputs").join(RESULT_FILE)).unwrap())
            .unwrap();
    assert_eq!(result.files.len(), 2);
    assert_eq!(
        fake.seen(|s| s.prompts[0]["prompt"].clone()),
        args["prompt"]
    );
}

/// Set in the child that [`an_imported_plan_compiles_against_a_catalog_with_the_cookbook`]
/// runs: the sandbox folder.
const CATALOG_CHILD: &str = "BLUT_WEB_GUI_COMFY_CATALOG_CHILD";

/// Every BLUT state folder inside `root`, so that installing a cookbook
/// touches nothing of this machine's.
fn state_env(root: &Path) -> Vec<(&'static str, OsString)> {
    vec![
        ("HOME", root.join("home").into()),
        ("XDG_DATA_HOME", root.join("xdg-data").into()),
        ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
        ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
        ("XDG_STATE_HOME", root.join("xdg-state").into()),
        ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
        ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
        ("LAMU_TRAIN_CACHE_DIR", root.join("global-cache").into()),
        ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
        ("BLUT_CODE_DIR", root.join("code").into()),
        ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
        ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
        ("BLUT_NO_CONTAIN", "1".into()),
    ]
}

#[test]
fn an_imported_plan_compiles_against_a_catalog_with_the_cookbook() {
    // Installing a cookbook writes BLUT's state; the child process gets
    // every state folder in a sandbox, so this process's environment is
    // never changed.
    let dir = tempfile::tempdir().unwrap();
    for sub in ["home", "data", "jobs"] {
        std::fs::create_dir_all(dir.path().join(sub)).unwrap();
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "catalog_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CATALOG_CHILD, dir.path())
        .envs(state_env(dir.path()))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("CATALOG-CHILD-OK 3"), "stdout:\n{stdout}");
}

/// The child half of the test above: a no-op unless [`CATALOG_CHILD`] is set.
#[test]
fn catalog_child() {
    use blut::cookbooks::install::{self, ManifestCookbook};
    use blut::framework::cookbook::Catalog;
    let Some(root) = std::env::var_os(CATALOG_CHILD) else {
        return;
    };
    let source = PathBuf::from(root).join("src").join("comfy");
    std::fs::create_dir_all(&source).unwrap();
    std::fs::copy(
        cookbook_dir().join("blut-cookbook.toml"),
        source.join("blut-cookbook.toml"),
    )
    .unwrap();
    let added = install::add(&source, None, &[]).unwrap();
    let cookbook = ManifestCookbook::load(&added.entry).unwrap();
    let mut catalog = Catalog::new();
    blut::commands::register(&mut catalog);
    catalog.register_manifest(cookbook);

    let info = object_info();
    let mut compiled = 0;
    for name in [API, UI_04, UI_1] {
        let spec = import(name, Some(&info)).spec;
        spec.compile(&catalog)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        // It lowers to the engine's own node stage, running `blut-web comfy
        // run` with the prompt as one argument.
        let lowered = blut::cookbooks::lower::lower_for_check(&spec, &catalog).unwrap();
        assert_eq!(lowered.nodes[0].stage, "node", "{name}");
        let args = &lowered.nodes[0].args;
        assert_eq!(args["run"][0], "blut-web", "{name}: {args:#}");
        assert_eq!(args["args"]["prompt"], fixture_json(API), "{name}");
        compiled += 1;
    }
    // A plan with a stage no cookbook has does not compile: the check above
    // is not vacuous.
    let mut wrong = import(API, Some(&info)).spec;
    wrong.nodes[0].stage = "comfy.nope".into();
    assert!(wrong.compile(&catalog).is_err());
    println!("CATALOG-CHILD-OK {compiled}");
}
