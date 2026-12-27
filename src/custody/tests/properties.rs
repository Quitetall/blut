// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The judge's property tests (§15): a restricted reference embedded in
//! random JSON, prefixes, suffixes and encodings never judges Open, and
//! inert tokens do. `PROPTEST_CASES` raises the case count (the full gate
//! runs more).

use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use serde_json::{Value, json};

use super::world::{CLIN_REL, World, codes, open, withheld_hash};
use crate::custody::{LaunchInputs, MarkerPart, Origin, ReasonCode};

/// The cases each property runs by default.
const CASES: u32 = 48;

fn runner() -> TestRunner {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(CASES);
    TestRunner::new(Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    })
}

const PREFIXES: &[&str] = &[
    "", "--data=", "-i", "@", "x ", "key:", "file://", "file:", "/", "(", "\"", "run ", "a,",
    "--x ", "x=", "lease l-",
];

const SUFFIXES: &[&str] = &[
    "",
    " --out out/",
    ",",
    ")",
    "\n",
    " && cd ../..",
    "%20&& cd ../..",
    "\\ && cd ../..",
    "/..",
    "/../x",
    "@clinical/icu",
    ".",
    " ",
    "\"",
];

/// `text` in encoding `n`.
fn encode(text: &str, n: usize) -> String {
    match n {
        0 => text.to_string(),
        1 => text.replace(' ', "%20"),
        2 => text.replace('/', "%2F"),
        3 => text.replace('/', "\\/"),
        4 => text.replace(' ', "\\ "),
        5 => format!("\"{text}\""),
        6 => text.bytes().map(|b| format!("%{b:02X}")).collect(),
        _ => format!("'{text}'"),
    }
}

/// Where a leaf is put: a key or an index at each level.
#[derive(Clone, Debug)]
enum Step {
    Key(String),
    Index(usize),
}

/// `leaf` placed at `path`, with an inert sibling at each level, as a value
/// or as the last key.
fn place(leaf: String, path: &[Step], as_key: bool) -> Value {
    let mut value = if as_key {
        let mut object = serde_json::Map::new();
        object.insert(leaf, json!(1));
        Value::Object(object)
    } else {
        Value::String(leaf)
    };
    for step in path.iter().rev() {
        value = match step {
            Step::Key(key) => {
                let mut object = serde_json::Map::new();
                object.insert("lr".into(), json!(0.001));
                object.insert("opt".into(), json!("adamw"));
                object.insert(key.clone(), value);
                Value::Object(object)
            }
            Step::Index(i) => {
                let mut items: Vec<Value> = (0..*i).map(|n| json!(n)).collect();
                items.push(value);
                items.push(json!("baseline"));
                Value::Array(items)
            }
        };
    }
    value
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        "[a-z_]{1,8}".prop_map(Step::Key),
        Just(Step::Key("argv".into())),
        Just(Step::Key("shell".into())),
        (0usize..3).prop_map(Step::Index),
    ]
}

fn origin(n: usize) -> Origin {
    match n {
        0 => Origin::RecipeArgs,
        1 => Origin::Node { id: "n".into() },
        2 => Origin::Env { name: "E".into() },
        3 => Origin::HpoSpace,
        4 => Origin::Spawn { seq: 1 },
        5 => Origin::Overlay { name: "o".into() },
        6 => Origin::Marker {
            part: MarkerPart::SourceArgs,
        },
        _ => Origin::PlanSpec,
    }
}

/// A restricted path, name, hash or job id, embedded in random JSON with
/// random prefixes, suffixes, separators and encodings, never judges Open.
#[test]
fn property_embedded_restricted_never_open() {
    let w = World::new();
    let references = vec![
        w.fill(&format!("{{T}}/{CLIN_REL}")),
        w.fill("{T}/srv/ward7/rec.edf"),
        w.fill("{T}/srv/ward7"),
        w.fill("{T}/jobs/{J1}/model.bin"),
        w.fill("{T}/srv/open/icu"),
        withheld_hash(),
        w.fill("{J1}"),
        "Ward 7 ICU".to_string(),
        "dataset://ward7-icu".to_string(),
    ];
    let strategy = (
        0..references.len(),
        0..PREFIXES.len(),
        0..SUFFIXES.len(),
        0usize..8,
        proptest::collection::vec(step(), 0..4),
        any::<bool>(),
        0usize..8,
    );
    runner()
        .run(
            &strategy,
            |(reference, prefix, suffix, encoding, path, as_key, origin_n)| {
                let leaf = format!(
                    "{}{}{}",
                    PREFIXES[prefix],
                    encode(&references[reference], encoding),
                    SUFFIXES[suffix]
                );
                let value = place(leaf.clone(), &path, as_key);
                let judgement = w.judge(&LaunchInputs {
                    values: vec![(origin(origin_n), value.clone())],
                    ..Default::default()
                });
                if open(&judgement) {
                    return Err(TestCaseError::fail(format!("Open: {value}")));
                }
                Ok(())
            },
        )
        .expect("no embedding judges Open");
}

/// The reasons a token-only text may still be Restricted for: a token that
/// names an entry of a base or a record, or that is shaped as an id.
const LISTED: &[ReasonCode] = &[
    ReasonCode::RestrictedRecord,
    ReasonCode::WithheldJob,
    ReasonCode::UnknownHash,
    ReasonCode::UnknownJob,
    ReasonCode::UnknownPath,
];

/// Random words with no `/` and no record names judge Open, or Restricted
/// only for a listed reason.
#[test]
fn property_inert_text_is_open() {
    let w = World::new();
    let word = prop_oneof![
        "[A-Za-z0-9_][A-Za-z0-9_.+-]{0,10}",
        "--?[a-z][a-z-]{0,8}",
        "[a-z]{1,6}=[0-9.e-]{1,6}",
    ];
    let strategy = proptest::collection::vec(word, 1..8);
    runner()
        .run(&strategy, |words| {
            let text = words.join(" ");
            let judgement = w.judge(&super::world::args(Value::String(text.clone())));
            let unlisted: Vec<ReasonCode> = codes(&judgement)
                .into_iter()
                .filter(|code| !LISTED.contains(code))
                .collect();
            if !unlisted.is_empty() {
                return Err(TestCaseError::fail(format!("{text}: {unlisted:?}")));
            }
            Ok(())
        })
        .expect("inert text is Open");
}
