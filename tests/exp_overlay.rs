// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-overlay (BLUT 0.4): the strict overlay that turns an arm's
//! `[set]` and overrides into its arguments, and the schema path checker
//! (docs/EXPERIMENTS.md §9 "EX-overlay"). Only the public API is used here;
//! the override grammar (`pub(crate)`) is tested beside its code.
//!
//! The KnightLM fixtures are three of its `arms/` folders, copied verbatim;
//! their expected JSON was written by KnightLM's own `scripts/arm.py`
//! (tests/fixtures/overlay/knightlm/README.md has the command and commit).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blut::config::overlay::{
    Applied, OverlayError, OverlayErrorKind, apply_arm, apply_overrides, merge_tables,
};
use blut::framework::CacheHandle;
use blut::recipes::recipe::{
    ArgKind, PathStatus, schema_of, schema_path_status, validate_args_against_schema,
    validate_args_deep,
};
use blut_types::experiment::{DeltaOrigin, TrialKeys};
use serde_json::{Map, Value, json};

// ── fixtures ────────────────────────────────────────────────────────

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/overlay")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .replace("\r\n", "\n")
}

/// The arms in the KnightLM fixture, each after its parent.
const KNIGHTLM_ARMS: [&str; 3] = ["main", "t4-encoder", "t5-encoder-cgt"];

/// arm.py's `OWN`: keys that describe one arm and are never inherited.
const KNIGHTLM_OWN: [&str; 8] = [
    "name",
    "extends",
    "status",
    "owner",
    "hypothesis",
    "results",
    "run",
    "compare",
];

fn knightlm_arm(name: &str) -> Value {
    let path = fixtures().join("knightlm").join(name).join("arm.toml");
    toml::from_str(&read(&path)).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn knightlm_expected(name: &str) -> String {
    read(&fixtures().join(format!("knightlm/expected/{name}.json")))
}

/// arm.py's `chain`: `[name, parent, ..., main]`.
fn knightlm_chain(name: &str) -> Vec<String> {
    let mut chain = vec![name.to_string()];
    let mut current = name.to_string();
    while current != "main" {
        let parent = knightlm_arm(&current)["extends"]
            .as_str()
            .unwrap_or_else(|| panic!("{current} has no extends"))
            .to_string();
        assert!(!chain.contains(&parent), "extends loops at {parent}");
        chain.push(parent.clone());
        current = parent;
    }
    chain
}

fn without_own(mut spec: Value) -> Value {
    if let Value::Object(map) = &mut spec {
        for key in KNIGHTLM_OWN {
            map.remove(key);
        }
    }
    spec
}

/// arm.py's `resolve`, with `merge` doing its merging.
fn knightlm_resolve(name: &str, merge: fn(&mut Value, &Value)) -> Value {
    let mut spec = Value::Object(Map::new());
    for ancestor in knightlm_chain(name).iter().rev() {
        let mut inherited = without_own(spec);
        merge(&mut inherited, &knightlm_arm(ancestor));
        spec = inherited;
    }
    let map = spec.as_object_mut().expect("a table");
    map.entry("run").or_insert_with(|| json!(name));
    map.entry("compare").or_insert_with(|| json!("main"));
    spec
}

/// The bytes arm.py wrote: `json.dumps(spec, indent=2, sort_keys=True,
/// ensure_ascii=False)` and a newline.
fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).expect("serializes") + "\n"
}

fn canonical(value: &Value) -> Vec<u8> {
    CacheHandle::canonical_json_bytes(value)
}

fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

// ── a mirror of lamquant's recipe arguments ─────────────────────────

/// lamquant's `SnapshotsV2SourceArgs`.
#[allow(dead_code)]
#[derive(schemars::JsonSchema)]
struct SnapshotsArgs {
    /// `accessio snapshots` output directory.
    directory: PathBuf,
    /// The split ledger the snapshots were built against.
    split_ledger: PathBuf,
}

#[allow(dead_code)]
#[derive(schemars::JsonSchema)]
struct Tuning {
    warmup: u32,
    #[serde(default)]
    dropout: f64,
}

/// Shaped like lamquant's `lamquant_joint_codec::Args`, plus a flattened
/// struct, an untyped value and a map.
#[allow(dead_code)]
#[derive(schemars::JsonSchema)]
struct Args {
    /// LamQuant repo root.
    #[serde(default)]
    lamquant_home: String,
    /// REQUIRED sealed ABIR v2 snapshots and their split ledger.
    snapshots: SnapshotsArgs,
    #[serde(default)]
    preset: String,
    #[serde(default)]
    tier: u32,
    #[serde(default)]
    seed: u32,
    #[serde(default)]
    run_name: String,
    #[serde(default)]
    lr: Option<f32>,
    #[serde(default)]
    base_lr: f64,
    #[serde(default)]
    epochs: Option<u32>,
    #[serde(default)]
    gan: Option<bool>,
    #[serde(default)]
    extra_args: Vec<String>,
    #[serde(default)]
    band_weights: Vec<f64>,
    #[serde(flatten)]
    tuning: Tuning,
    /// Anything; the schema says nothing about it.
    #[serde(default)]
    extra: Value,
    #[serde(default)]
    env: BTreeMap<String, String>,
}

fn schema() -> Value {
    schema_of::<Args>()
}

fn base() -> Value {
    json!({
        "lamquant_home": "/lq",
        "snapshots": {"directory": "/snap", "split_ledger": "/snap/ledger.json"},
        "preset": "medium",
        "tier": 2,
        "seed": 7,
        "run_name": "parent-run",
        "lr": 0.5,
        "base_lr": 2,
        "epochs": 10,
        "extra_args": ["--fast", "--quiet"],
        "band_weights": [1, 2],
        "warmup": 100,
        "extra": {"note": "x"},
        "env": {"A": "1"}
    })
}

fn trial() -> TrialKeys {
    TrialKeys::new("seed").with_run_arg(Some("run_name".to_string()))
}

fn arm(set: Value, overrides: &[&str]) -> Result<Applied, Vec<OverlayError>> {
    apply_arm(
        &base(),
        &set,
        &strings(overrides),
        &trial(),
        &schema(),
        true,
    )
}

fn ok_arm(set: Value, overrides: &[&str]) -> Applied {
    arm(set, overrides).unwrap_or_else(|e| panic!("{overrides:?}: {e:?}"))
}

fn errors(set: Value, overrides: &[&str]) -> Vec<OverlayError> {
    match arm(set, overrides) {
        Ok(applied) => panic!("{overrides:?} applied: {:?}", applied.args),
        Err(errors) => errors,
    }
}

fn one_error(set: Value, overrides: &[&str]) -> OverlayError {
    let mut all = errors(set, overrides);
    assert_eq!(all.len(), 1, "{all:?}");
    all.remove(0)
}

// ── merging ─────────────────────────────────────────────────────────

#[test]
fn tables_merge_and_everything_else_replaces() {
    let mut base = json!({
        "a": {"x": 1, "y": {"deep": true, "keep": 1}},
        "list": [1, 2, 3],
        "steps": [{"name": "one", "gpu": true}],
        "scalar": 1,
        "table": {"k": 1}
    });
    merge_tables(
        &mut base,
        &json!({
            "a": {"y": {"deep": false}, "z": 3},
            "list": [9],
            "steps": [{"name": "two"}],
            "scalar": {"now": "a table"},
            "table": "now a string"
        }),
    );
    assert_eq!(
        base,
        json!({
            "a": {"x": 1, "y": {"deep": false, "keep": 1}, "z": 3},
            "list": [9],
            "steps": [{"name": "two"}],
            "scalar": {"now": "a table"},
            "table": "now a string"
        })
    );
}

#[test]
fn knightlm_arms_resolve_like_arm_py_byte_for_byte() {
    for name in KNIGHTLM_ARMS {
        let actual = pretty(&knightlm_resolve(name, merge_tables));
        assert!(
            actual == knightlm_expected(name),
            "{name} differs from arm.py's output; got:\n{actual}"
        );
    }
}

/// The same arms through `apply_arm`: the parent's resolved recipe is the
/// base, the arm's own table is `[set]`, and the seed is the trial key. The
/// result is arm.py's, without the seed.
#[test]
fn knightlm_arms_through_apply_arm() {
    let trial = TrialKeys::new("train.hp.seed");
    for pair in KNIGHTLM_ARMS.windows(2) {
        let (parent, child) = (pair[0], pair[1]);
        let base = without_own(knightlm_resolve(parent, merge_tables));
        let set = without_own(knightlm_arm(child));
        let applied = apply_arm(&base, &set, &[], &trial, &Value::Bool(true), true)
            .unwrap_or_else(|e| panic!("{child}: {e:?}"));
        let mut expected: Value =
            serde_json::from_str(&knightlm_expected(child)).expect("expected JSON");
        expected = without_own(expected);
        expected["train"]["hp"]
            .as_object_mut()
            .expect("train.hp")
            .remove("seed");
        assert_eq!(pretty(&applied.args), pretty(&expected), "{child}");
        assert!(
            applied.deltas.iter().all(|d| d.origin == DeltaOrigin::Set),
            "{child}: {:?}",
            applied.deltas
        );
        // Every path is unchecked under an open schema.
        assert_eq!(applied.unchecked.len(), applied.touched.len(), "{child}");
    }
    let applied = apply_arm(
        &without_own(knightlm_resolve("t4-encoder", merge_tables)),
        &without_own(knightlm_arm("t5-encoder-cgt")),
        &[],
        &trial,
        &Value::Bool(true),
        true,
    )
    .expect("t5 applies");
    let deltas: Vec<(&str, Option<&Value>, Option<&Value>)> = applied
        .deltas
        .iter()
        .map(|d| (d.path.as_str(), d.parent.as_ref(), d.arm.as_ref()))
        .collect();
    assert_eq!(
        deltas,
        [(
            "view.kind",
            Some(&json!("play-enc")),
            Some(&json!("play-enc-cgt"))
        )]
    );
}

// ── overrides ───────────────────────────────────────────────────────

#[test]
fn an_unknown_path_names_the_closest_declared_one() {
    let e = one_error(json!(null), &["snapshots.split_leger=/x"]);
    assert_eq!(e.kind, OverlayErrorKind::UnknownPath);
    assert!(
        e.message.contains("did you mean `snapshots.split_ledger`?"),
        "{e}"
    );
    let e = one_error(json!(null), &["tierr=3"]);
    assert!(e.message.contains("did you mean `tier`?"), "{e}");
    // Too far from every key: no guess, but the keys that are accepted.
    let e = one_error(json!(null), &["snapshots.xyzzy=1"]);
    assert!(!e.message.contains("did you mean"), "{e}");
    assert!(e.message.contains("directory, split_ledger"), "{e}");
    // In `[set]` too.
    let e = one_error(json!({"snapshots": {"split_leger": "/x"}}), &[]);
    assert_eq!(e.kind, OverlayErrorKind::UnknownPath);
    assert!(e.message.contains("snapshots.split_ledger"), "{e}");
}

#[test]
fn a_new_key_where_the_schema_cannot_vouch_needs_plus() {
    let e = one_error(json!(null), &["extra.fresh=1"]);
    assert_eq!(e.kind, OverlayErrorKind::UnknownPath);
    assert!(e.message.contains("write `+extra.fresh=1`"), "{e}");
    let applied = ok_arm(json!(null), &["+extra.fresh=1"]);
    assert_eq!(applied.args["extra"]["fresh"], json!(1));
    // A closed schema refuses the key either way: `+` would not help.
    let e = one_error(json!(null), &["+tierr=1"]);
    assert_eq!(e.kind, OverlayErrorKind::UnknownPath);
    assert!(!e.message.contains("write `+"), "{e}");
}

#[test]
fn a_missing_table_on_the_way_is_an_error() {
    // Hydra's `recipe run --set` skips these without a word.
    let e = one_error(json!(null), &["extra.a.b=1"]);
    assert_eq!(e.kind, OverlayErrorKind::MissingParent);
    assert!(e.message.contains("`extra.a` does not exist"), "{e}");
    let e = one_error(json!(null), &["+extra.a.b=1"]);
    assert_eq!(e.kind, OverlayErrorKind::MissingParent);
    // A value that is not a table is no way through either.
    let e = one_error(json!(null), &["tier.x=1"]);
    assert_eq!(e.kind, OverlayErrorKind::NotATable);
    // A declared table the parent does not have.
    let mut no_snapshots = base();
    no_snapshots.as_object_mut().unwrap().remove("snapshots");
    let e = apply_arm(
        &no_snapshots,
        &Value::Null,
        &strings(&["snapshots.directory=/d"]),
        &trial(),
        &schema(),
        true,
    )
    .unwrap_err();
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].kind, OverlayErrorKind::MissingParent);
}

#[test]
fn plus_adds_only_what_is_not_there_and_tilde_deletes() {
    let e = one_error(json!(null), &["+tier=3"]);
    assert_eq!(e.kind, OverlayErrorKind::AlreadyExists);
    assert!(e.message.contains("write `tier=3`"), "{e}");

    let applied = ok_arm(json!(null), &["~epochs"]);
    assert!(applied.args.get("epochs").is_none());
    let deleted = applied.deltas.iter().find(|d| d.path == "epochs").unwrap();
    assert_eq!(deleted.origin, DeltaOrigin::Override);
    assert_eq!(deleted.parent, Some(json!(10)));
    assert_eq!(deleted.arm, None);

    let applied = ok_arm(json!(null), &["~epochs", "+epochs=3"]);
    assert_eq!(applied.args["epochs"], json!(3));

    let e = one_error(json!(null), &["~epoch"]);
    assert_eq!(e.kind, OverlayErrorKind::Missing);
    assert!(e.message.contains("did you mean `~epochs`?"), "{e}");

    // `~k=v` removes only that value; numbers compare by value.
    assert!(
        ok_arm(json!(null), &["~base_lr=2"])
            .args
            .get("base_lr")
            .is_none()
    );
    let e = one_error(json!(null), &["~tier=3"]);
    assert_eq!(e.kind, OverlayErrorKind::DeleteMismatch);
}

#[test]
fn overrides_apply_in_order_after_set() {
    let applied = ok_arm(json!({"tier": 3}), &["tier=4"]);
    assert_eq!(applied.args["tier"], json!(4));
    let origin = applied.deltas.iter().find(|d| d.path == "tier").unwrap();
    assert_eq!(origin.origin, DeltaOrigin::Override);

    // Order matters: delete then add works, add then delete does not.
    assert_eq!(
        ok_arm(json!(null), &["~lr", "+lr=0.25"]).args["lr"],
        json!(0.25)
    );
    let e = errors(json!(null), &["+lr=0.25", "~lr"]);
    assert_eq!(e[0].kind, OverlayErrorKind::AlreadyExists);

    let applied = ok_arm(json!(null), &["epochs=1", "epochs=2", "epochs=3"]);
    assert_eq!(applied.args["epochs"], json!(3));
    assert_eq!(applied.touched, ["epochs"]);
}

#[test]
fn every_error_is_collected() {
    let all = errors(
        json!({"snapshots": {"split_leger": "/x"}}),
        &[
            "tierr=1",
            "+tier=1",
            "~nothing",
            "gan=maybe",
            "++x=1",
            "seed=1",
        ],
    );
    let kinds: Vec<OverlayErrorKind> = all.iter().map(|e| e.kind).collect();
    assert_eq!(
        kinds,
        [
            OverlayErrorKind::UnknownPath,
            OverlayErrorKind::UnknownPath,
            OverlayErrorKind::AlreadyExists,
            OverlayErrorKind::Missing,
            OverlayErrorKind::BadValue,
            OverlayErrorKind::Syntax,
            OverlayErrorKind::Protected,
        ],
        "{all:#?}"
    );
}

#[test]
fn apply_overrides_alone_reports_what_it_touched() {
    let mut args = base();
    let touched = apply_overrides(
        &mut args,
        &strings(&["tier=5", "+extra.y=2", "~epochs"]),
        &schema(),
    )
    .expect("applies");
    assert_eq!(touched.paths, ["tier", "extra.y", "epochs"]);
    assert_eq!(touched.unchecked, ["extra.y"]);
    assert_eq!(args["tier"], json!(5));
}

// ── typing ──────────────────────────────────────────────────────────

#[test]
fn a_string_argument_keeps_the_text() {
    let trial = TrialKeys::new("seed");
    let applied = apply_arm(
        &base(),
        &Value::Null,
        &strings(&["run_name=42", "preset='true'", "lamquant_home=\"/a b\""]),
        &trial,
        &schema(),
        true,
    )
    .expect("applies");
    assert_eq!(applied.args["run_name"], json!("42"));
    assert_eq!(applied.args["preset"], json!("true"));
    assert_eq!(applied.args["lamquant_home"], json!("/a b"));
    assert!(applied.unchecked.is_empty(), "{:?}", applied.unchecked);
}

#[test]
fn integral_numbers_of_number_arguments_are_floats() {
    let int = ok_arm(json!(null), &["base_lr=1"]);
    let float = ok_arm(json!(null), &["base_lr=1.0"]);
    assert_eq!(canonical(&int.args), canonical(&float.args));
    assert_eq!(int.args["base_lr"], json!(1.0));
    // The same through `[set]`, and an untouched parent value is a float too.
    let set_int = ok_arm(json!({"base_lr": 1}), &[]);
    assert_eq!(canonical(&set_int.args), canonical(&float.args));
    assert_eq!(ok_arm(json!(null), &[]).args["base_lr"], json!(2.0));
    // No delta for a value that only changed form.
    assert!(ok_arm(json!(null), &[]).deltas.is_empty());
    // An `Option<f32>` takes null.
    assert_eq!(ok_arm(json!(null), &["lr=null"]).args["lr"], Value::Null);
    assert_eq!(ok_arm(json!(null), &["lr=3"]).args["lr"], json!(3.0));
    // An integer stays one.
    assert_eq!(ok_arm(json!(null), &["tier=4"]).args["tier"], json!(4));
    assert_eq!(ok_arm(json!(null), &["tier=8.0"]).args["tier"], json!(8));
}

#[test]
fn lists_parse_and_take_their_item_type() {
    let applied = ok_arm(
        json!(null),
        &["band_weights=[1, 2.5]", "extra_args=[1,--b]"],
    );
    assert_eq!(applied.args["band_weights"], json!([1.0, 2.5]));
    assert_eq!(applied.args["extra_args"], json!(["1", "--b"]));
    assert_eq!(
        ok_arm(json!(null), &["extra_args=[]"]).args["extra_args"],
        json!([])
    );
    let e = one_error(json!(null), &["band_weights=1,2"]);
    assert_eq!(e.kind, OverlayErrorKind::BadValue);
    let e = one_error(json!(null), &["band_weights=[1,x]"]);
    assert!(e.message.contains("item 1"), "{e}");
}

#[test]
fn a_value_that_does_not_fit_is_refused() {
    for bad in [
        "tier=fast",
        "tier=1.5",
        "gan=yes",
        "base_lr=nan",
        "snapshots=/x",
    ] {
        let e = one_error(json!(null), &[bad]);
        assert_eq!(e.kind, OverlayErrorKind::BadValue, "{bad}: {e}");
    }
    let applied = ok_arm(
        json!(null),
        &[r#"snapshots={"directory":"/d","split_ledger":"/l"}"#],
    );
    assert_eq!(applied.args["snapshots"]["directory"], json!("/d"));
}

#[test]
fn open_paths_are_unchecked_and_refused_when_not_allowed() {
    let overrides = strings(&["extra.note=7", "+env.CUDA=0", "+extra.new=[a,b]"]);
    let applied =
        apply_arm(&base(), &Value::Null, &overrides, &trial(), &schema(), true).expect("allowed");
    assert_eq!(applied.unchecked, ["env.CUDA", "extra.new", "extra.note"]);
    // Hydra typing where the schema cannot say.
    assert_eq!(applied.args["extra"]["note"], json!(7));
    assert_eq!(applied.args["extra"]["new"], json!(["a", "b"]));

    let refused = apply_arm(
        &base(),
        &Value::Null,
        &overrides,
        &trial(),
        &schema(),
        false,
    )
    .unwrap_err();
    assert_eq!(refused.len(), 3, "{refused:#?}");
    assert!(refused.iter().all(|e| e.kind == OverlayErrorKind::OpenPath));
    assert!(refused.iter().any(|e| e.path == "env.CUDA"));

    // `[set]` under an open path too.
    let refused = apply_arm(
        &base(),
        &json!({"extra": {"k": 1}}),
        &[],
        &trial(),
        &schema(),
        false,
    )
    .unwrap_err();
    assert_eq!(refused[0].path, "extra.k");
}

// ── trial, fixed and locked keys ────────────────────────────────────

fn strict_trial() -> TrialKeys {
    TrialKeys::new("seed")
        .with_run_arg(Some("run_name".to_string()))
        .with_fixed(BTreeMap::from([("preset".to_string(), json!("fast"))]))
        .with_locked(vec!["snapshots".to_string()])
}

#[test]
fn trial_fixed_and_locked_keys_are_refused_by_name() {
    let refused = apply_arm(
        &base(),
        &json!({"seed": 1}),
        &strings(&["run_name=x", "preset=slow", "snapshots.directory=/y"]),
        &strict_trial(),
        &schema(),
        true,
    )
    .unwrap_err();
    let messages: Vec<&str> = refused.iter().map(|e| e.message.as_str()).collect();
    assert_eq!(refused.len(), 4, "{messages:#?}");
    assert!(
        refused
            .iter()
            .all(|e| e.kind == OverlayErrorKind::Protected)
    );
    for (key, list) in [
        ("`seed`", "trial.seed_arg"),
        ("`run_name`", "trial.run_arg"),
        ("`preset`", "trial.fixed"),
        ("`snapshots`", "trial.locked"),
    ] {
        assert!(
            messages.iter().any(|m| m.contains(key) && m.contains(list)),
            "{key} in {list}: {messages:#?}"
        );
    }
    // A table that holds a locked key is the key too.
    let mut base = base();
    base["extra"] = json!({"locked": {"inner": 1}});
    let trial = TrialKeys::new("seed").with_locked(vec!["extra.locked.inner".to_string()]);
    let refused = apply_arm(
        &base,
        &Value::Null,
        &strings(&["~extra.locked"]),
        &trial,
        &schema(),
        true,
    )
    .unwrap_err();
    assert!(
        refused[0].message.contains("`extra.locked.inner`"),
        "{refused:?}"
    );
}

#[test]
fn trial_keys_are_stripped_and_fixed_values_applied_last() {
    let applied = apply_arm(
        &base(),
        &Value::Null,
        &strings(&["tier=3"]),
        &strict_trial(),
        &schema(),
        true,
    )
    .expect("applies");
    assert!(applied.args.get("seed").is_none());
    assert!(applied.args.get("run_name").is_none());
    assert_eq!(applied.args["preset"], json!("fast"));
    let origins: Vec<(&str, DeltaOrigin)> = applied
        .deltas
        .iter()
        .map(|d| (d.path.as_str(), d.origin))
        .collect();
    assert_eq!(
        origins,
        [
            ("preset", DeltaOrigin::Fixed),
            ("tier", DeltaOrigin::Override)
        ]
    );
}

// ── the schema path checker ─────────────────────────────────────────

#[test]
fn a_nested_typo_under_snapshots_is_caught() {
    let schema = schema();
    match schema_path_status(&schema, "snapshots.split_leger") {
        PathStatus::Unknown { suggestion, .. } => {
            assert_eq!(suggestion.as_deref(), Some("snapshots.split_ledger"));
        }
        other => panic!("{other:?}"),
    }
    match schema_path_status(&schema, "snapshot.directory") {
        PathStatus::Unknown { suggestion, .. } => {
            assert_eq!(suggestion.as_deref(), Some("snapshots.directory"));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        schema_path_status(&schema, "snapshots.split_ledger"),
        PathStatus::Known { ty, .. } if ty.kind == ArgKind::String
    ));
    // The shallow check lets the nested typo through; the deep one does not.
    let mut args = base();
    args["snapshots"] = json!({"directory": "/d", "split_leger": "/l"});
    assert!(validate_args_against_schema("r", &schema, &args).is_ok());
    let problems = validate_args_deep(&schema, &args);
    assert!(
        problems
            .iter()
            .any(|p| p.contains("missing required arg 'snapshots.split_ledger'")),
        "{problems:?}"
    );
    assert!(
        problems
            .iter()
            .any(|p| p.contains("'snapshots.split_leger'")),
        "{problems:?}"
    );
}

#[test]
fn flattened_fields_are_declared() {
    let schema = schema();
    assert!(matches!(
        schema_path_status(&schema, "warmup"),
        PathStatus::Known { ty, .. } if ty.kind == ArgKind::Integer
    ));
    assert!(matches!(
        schema_path_status(&schema, "dropout"),
        PathStatus::Known { ty, .. } if ty.kind == ArgKind::Number
    ));
    assert!(validate_args_deep(&schema, &base()).is_empty());
    assert_eq!(ok_arm(json!(null), &["warmup=5"]).args["warmup"], json!(5));
}

#[test]
fn an_untyped_value_and_a_map_are_open() {
    let schema = schema();
    for path in [
        "extra",
        "extra.anything",
        "extra.a.b.c",
        "env.CUDA_VISIBLE_DEVICES",
    ] {
        assert_eq!(
            schema_path_status(&schema, path),
            PathStatus::Open,
            "{path}"
        );
    }
    assert!(matches!(
        schema_path_status(&schema, "env"),
        PathStatus::Known { ty, .. } if ty.kind == ArgKind::Object
    ));
    // A flattened `serde_json::Value` map opens the whole level.
    #[allow(dead_code)]
    #[derive(schemars::JsonSchema)]
    struct Open {
        mode: String,
        #[serde(flatten)]
        rest: BTreeMap<String, Value>,
    }
    let open = schema_of::<Open>();
    assert!(matches!(
        schema_path_status(&open, "mode"),
        PathStatus::Known { .. }
    ));
    assert_eq!(schema_path_status(&open, "anything.deep"), PathStatus::Open);
    assert!(validate_args_deep(&open, &json!({"mode": "a", "x": {"y": 1}})).is_empty());
}

#[test]
fn types_follow_refs_options_and_lists() {
    let schema = schema();
    let known = |path: &str| match schema_path_status(&schema, path) {
        PathStatus::Known { ty } => ty,
        other => panic!("{path}: {other:?}"),
    };
    assert_eq!(known("lr").kind, ArgKind::Number);
    assert!(known("lr").nullable);
    assert!(!known("base_lr").nullable);
    assert_eq!(known("gan").kind, ArgKind::Boolean);
    assert_eq!(known("snapshots").kind, ArgKind::Object);
    let list = known("band_weights");
    assert_eq!(list.kind, ArgKind::Array);
    assert_eq!(list.items.map(|i| i.kind), Some(ArgKind::Number));
    assert!(matches!(
        schema_path_status(&schema, "tier.x"),
        PathStatus::Unknown { .. }
    ));
}

#[test]
fn deep_validation_names_each_problem_by_path() {
    let schema = schema();
    let mut args = base();
    args["snapshots"] = json!({"directory": 3, "split_ledger": "/l"});
    args["band_weights"] = json!([1, "x"]);
    args["tier"] = json!("two");
    let problems = validate_args_deep(&schema, &args);
    assert_eq!(
        problems,
        [
            "arg 'band_weights[1]' expected number, got string",
            "arg 'snapshots.directory' expected string, got number",
            "arg 'tier' expected integer, got string",
        ],
        "{problems:#?}"
    );
    assert_eq!(
        validate_args_deep(&schema, &json!(3)),
        ["args must be a JSON object"]
    );
    assert!(validate_args_deep(&schema, &Value::Null).is_empty());
}

// ── planted drifts: each must be detected ───────────────────────────

/// A wrong merge that merges lists item by item, as some config tools do.
fn merge_lists_too(base: &mut Value, top: &Value) {
    match (base, top) {
        (Value::Object(base), Value::Object(top)) => {
            for (key, value) in top {
                match base.get_mut(key) {
                    Some(slot) => merge_lists_too(slot, value),
                    None => {
                        base.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (Value::Array(base), Value::Array(top)) => {
            for (i, value) in top.iter().enumerate() {
                match base.get_mut(i) {
                    Some(slot) => merge_lists_too(slot, value),
                    None => base.push(value.clone()),
                }
            }
        }
        (base, top) => *base = top.clone(),
    }
}

/// The scenario every planted drift is measured against. Its expected
/// arguments are written out by hand, not computed.
fn scenario_set() -> Value {
    json!({"extra_args": ["--slow"]})
}

fn scenario_overrides() -> Vec<&'static str> {
    vec!["base_lr=1", "~epochs", "tier=3", "+extra.added=yes"]
}

fn scenario_expected() -> Value {
    json!({
        "lamquant_home": "/lq",
        "snapshots": {"directory": "/snap", "split_ledger": "/snap/ledger.json"},
        "preset": "medium",
        "tier": 3,
        "lr": 0.5,
        "base_lr": 1.0,
        "extra_args": ["--slow"],
        "band_weights": [1.0, 2.0],
        "warmup": 100,
        "extra": {"note": "x", "added": "yes"},
        "env": {"A": "1"}
    })
}

fn scenario(overrides: &[&str]) -> Value {
    ok_arm(scenario_set(), overrides).args
}

#[test]
fn the_scenario_matches_its_hand_written_arguments() {
    assert_eq!(
        canonical(&scenario(&scenario_overrides())),
        canonical(&scenario_expected())
    );
}

#[test]
fn planted_drifts_are_detected() {
    let expected = canonical(&scenario_expected());
    let good = scenario(&scenario_overrides());
    assert_eq!(canonical(&good), expected);

    // 1. An integer where the schema says number: what a missing
    //    normalisation would leave.
    let mut as_int = good.clone();
    as_int["base_lr"] = json!(1);
    assert_ne!(canonical(&as_int), expected, "int vs float went unseen");

    // 2. Lists merged item by item instead of replaced: in the scenario, and
    //    through KnightLM's whole chain against arm.py's output.
    let mut list_merged = good.clone();
    let mut extra_args = base()["extra_args"].clone();
    merge_lists_too(&mut extra_args, &scenario_set()["extra_args"]);
    list_merged["extra_args"] = extra_args;
    assert_ne!(canonical(&list_merged), expected, "list merge went unseen");
    for name in ["t4-encoder", "t5-encoder-cgt"] {
        assert_ne!(
            pretty(&knightlm_resolve(name, merge_lists_too)),
            knightlm_expected(name),
            "{name}: a list merge must not match arm.py"
        );
    }

    // 3. A dropped `~key`.
    let dropped: Vec<&str> = scenario_overrides()
        .into_iter()
        .filter(|o| !o.starts_with('~'))
        .collect();
    assert_ne!(
        canonical(&scenario(&dropped)),
        expected,
        "dropped ~key unseen"
    );

    // 4. An ignored override.
    let ignored: Vec<&str> = scenario_overrides()
        .into_iter()
        .filter(|o| *o != "tier=3")
        .collect();
    assert_ne!(
        canonical(&scenario(&ignored)),
        expected,
        "ignored override unseen"
    );
}
