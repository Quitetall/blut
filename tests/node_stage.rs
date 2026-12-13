// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The node stages from outside the crate: their cache keys, what is cached,
//! where they may run, and the recipe `node`. The runs themselves are tested
//! in src/commands/node/stage_tests.rs, because snapshots are crate-private.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use blut::commands::node::recipe::{NODE_RECIPE_DEF, compile, scores_items};
use blut::commands::node::stage::{NodeGpuStage, NodeStage};
use blut::framework::artifact::ContentHash;
use blut::framework::cache::CacheHandle;
use blut::framework::stage::Stage;
use blut_types::cookbook::{DataPin, NodeArgs, OutputDecl, SmokeSpec};
use serde_json::json;

const CODE: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
const OTHER_CODE: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";
const ENV: &str = "sha256:3333333333333333333333333333333333333333333333333333333333333333";
const DATA: &str = "sha256:4444444444444444444444444444444444444444444444444444444444444444";

fn read(rel: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .replace("\r\n", "\n")
}

/// A training node as lowering writes it.
fn base() -> NodeArgs {
    NodeArgs::new("tinyclf.train", CODE)
        .with_env(Some(ENV.into()))
        .with_run(
            ["python", "train.py", "{args}", "--out", "{out.model}"]
                .map(String::from)
                .to_vec(),
        )
        .with_pythonpath(vec![".".into()])
        .with_args(
            json!({"lr": 0.001, "steps": 100})
                .as_object()
                .unwrap()
                .clone(),
        )
        .with_seed(Some(0))
        .with_data(vec![DataPin::new("data/train.csv", DATA, 1024)])
        .with_outputs(BTreeMap::from([(
            "model".to_string(),
            OutputDecl::new("tinyclf.model"),
        )]))
}

fn variants() -> Vec<(&'static str, NodeArgs)> {
    let mut args = base().args.clone();
    args.insert("lr".into(), json!(0.01));
    let mut code = base();
    code.code = OTHER_CODE.into();
    vec![
        ("base", base()),
        ("seed", base().with_seed(Some(1))),
        ("code", code),
        ("env", base().with_env(Some(OTHER_CODE.into()))),
        (
            "data",
            base().with_data(vec![DataPin::new("data/train.csv", OTHER_CODE, 1024)]),
        ),
        ("pythonpath", base().with_pythonpath(vec!["src".into()])),
        ("arg", base().with_args(args)),
    ]
}

fn key(args: &NodeArgs) -> String {
    CacheHandle::key_for_partitioned(
        NodeStage::NAME,
        NodeStage::SCHEMA,
        ContentHash::of_bytes(b"golden node input"),
        &serde_json::to_value(args).unwrap(),
        b"golden-code-sha",
        None,
    )
    .to_hex()
}

/// Each pinned part of a node moves its key; the keys are frozen, so a
/// change to how a node's args serialize shows here.
#[test]
fn every_pinned_part_moves_the_key_and_the_keys_match_the_golden() {
    let mut actual = String::new();
    let mut seen = std::collections::BTreeSet::new();
    for (name, args) in variants() {
        let key = key(&args);
        assert!(seen.insert(key.clone()), "{name} did not move the key");
        writeln!(actual, "{name} {key}").unwrap();
    }
    assert_eq!(seen.len(), 7);
    assert_eq!(key(&base()), key(&base()), "equal args, equal key");
    let golden = read("tests/goldens/node_cache_keys_v1.txt");
    assert!(
        golden == actual,
        "golden node_cache_keys_v1.txt differs; fix the change, or update it only if the change \
         is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

#[test]
fn a_smoke_run_is_never_cached_and_restricted_data_never_leaves() {
    let real = base();
    let smoke = base().with_smoke(Some(SmokeSpec::new(60)));
    assert!(NodeStage.cacheable(&real));
    assert!(!NodeStage.cacheable(&smoke));
    assert!(!NodeGpuStage.cacheable(&smoke));
    for args in [&real, &smoke] {
        assert_eq!(NodeStage.placement(args).remote_class(), None);
        assert_eq!(NodeGpuStage.placement(args).remote_class(), None);
    }
    assert!(!NodeStage::RESOURCES.contains(&blut::framework::resource::Resource::Gpu));
    assert!(NodeGpuStage::RESOURCES.contains(&blut::framework::resource::Resource::Gpu));
}

#[test]
fn the_recipe_runs_one_node_and_reports_the_items_of_a_scoring_node() {
    assert_eq!(NODE_RECIPE_DEF.name, "node");
    let plan = compile(serde_json::to_value(base()).unwrap()).unwrap();
    assert_eq!(plan.n_nodes(), 1);

    let gpu = compile(serde_json::to_value(base().with_gpus(1u32)).unwrap()).unwrap();
    assert!(gpu.render_ascii().unwrap().contains("node_gpu"));

    let scoring = base().with_outputs(BTreeMap::from([(
        "items".to_string(),
        OutputDecl::new("blut.items").with_path(Some("items.jsonl".into())),
    )]));
    assert!(scores_items(&scoring));
    let plan = compile(serde_json::to_value(&scoring).unwrap()).unwrap();
    assert_eq!(plan.n_nodes(), 2);
    assert!(plan.render_ascii().unwrap().contains("node_to_eval_report"));

    let Err(err) = compile(json!({"id": "x"})) else {
        panic!("args that are not a node's must be refused");
    };
    let err = err.to_string();
    assert!(err.contains("node's arguments"), "{err}");
}
