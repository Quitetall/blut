// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-source licences on registered datasets: declared at registration,
//! refused when malformed, and collected through lineage beside the model card,
//! with every input no declaration covers named.
//!
//! A node's bytes are a registered dataset's when one of its files has the
//! record's SHA-256 (the hash bridge, docs/EXPORT_BOUNDARY.md): lineage
//! names bytes by content id, the registry by file digest.

use blut::dataset_sources::{self, model_card_with_licences, upstream_licences};
use blut::datasets_db;
use blut::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, LineageDb, RunRow};
use blut::lineage_report::LicensedModelCard;

/// A 64-hex content hash built by repeating `c`.
fn h(c: char) -> String {
    c.to_string().repeat(64)
}

/// The SHA-256 of the one file of the artifact `h(c)`.
fn file_of(c: char) -> String {
    format!("f{}", c.to_string().repeat(63))
}

fn artifact(idx: i64, stage: &str, hash: &str) -> ArtifactRow {
    ArtifactRow {
        job_id: "job".into(),
        stage_idx: idx,
        stage_name: stage.into(),
        content_hash: hash.into(),
        kind: "dataset.jsonl".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(1000 + idx),
    }
}

fn edge(to_idx: i64, input: &str, output: &str) -> EdgeRow {
    EdgeRow {
        job_id: "job".into(),
        to_idx,
        input_hash: input.into(),
        output_hash: output.into(),
    }
}

/// Register `name` as holding the file bytes `sha256`, with `metadata`.
fn register(
    conn: &rusqlite::Connection,
    dir: &std::path::Path,
    name: &str,
    sha256: &str,
    metadata: Option<&str>,
) {
    let path = dir.join(format!("{name}.jsonl"));
    std::fs::write(&path, "{\"text\":\"x\"}\n").unwrap();
    let mut rec =
        datasets_db::record_from_jsonl(name, &path, "jsonl", metadata.map(String::from)).unwrap();
    rec.sha256 = sha256.into();
    datasets_db::add(conn, &rec).unwrap();
}

/// Lineage:  corpus(a) ─► mix(m) ─► model(z)
///           book(b)   ─►┘          ▲
///           loose(u)  ─────────────┘   (unregistered: licence unknown)
fn fixture() -> (tempfile::TempDir, LineageDb, rusqlite::Connection) {
    let td = tempfile::tempdir().unwrap();
    let lineage = LineageDb::open_at(td.path().join("lineage.db")).unwrap();
    lineage
        .record_run(&RunRow {
            job_id: "job".into(),
            recipe: "train".into(),
            tenant: "research/dev".into(),
            ..Default::default()
        })
        .unwrap();
    lineage.mirror_open_custody("job").unwrap();
    // One artifact per stage: a job's stage holds one.
    for (idx, stage, c) in [
        (0, "load", 'a'),
        (1, "load", 'b'),
        (2, "load", 'u'),
        (3, "mix", 'm'),
        (4, "train", 'z'),
    ] {
        lineage
            .record_artifact(&artifact(idx, stage, &h(c)))
            .unwrap();
        lineage
            .record_artifact_digests(&h(c), &[FileDigestRow::new("data.jsonl", file_of(c))])
            .unwrap();
    }
    lineage.record_edge(&edge(3, &h('a'), &h('m'))).unwrap();
    lineage.record_edge(&edge(3, &h('b'), &h('m'))).unwrap();
    lineage.record_edge(&edge(4, &h('m'), &h('z'))).unwrap();
    lineage.record_edge(&edge(4, &h('u'), &h('z'))).unwrap();

    let datasets = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
    register(
        &datasets,
        td.path(),
        "corpus",
        &file_of('a'),
        Some(r#"{"sources":[{"id":"lichess-2026-09","licence":"CC0-1.0","rows":5}]}"#),
    );
    register(
        &datasets,
        td.path(),
        "book",
        &file_of('b'),
        Some(r#"{"sources":[{"id":"gutenberg-33870","license":"LicenseRef-public-domain-us"}]}"#),
    );
    (td, lineage, datasets)
}

#[test]
fn the_card_lists_every_upstream_licence_and_the_undeclared_input() {
    let (_td, lineage, datasets) = fixture();
    let got = upstream_licences(
        blut::lineage_db::LocalOnly::box_owner(),
        &lineage,
        &datasets,
        &h('z'),
    )
    .unwrap();
    let pairs: Vec<(&str, Vec<&str>)> = got
        .licences
        .iter()
        .map(|l| {
            (
                l.licence.as_str(),
                l.sources.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("CC0-1.0", vec!["corpus/lichess-2026-09"]),
            ("LicenseRef-public-domain-us", vec!["book/gutenberg-33870"]),
        ]
    );
    assert_eq!(got.undeclared, vec![h('u')]);
}

#[test]
fn a_declaration_on_a_derived_dataset_covers_what_is_upstream_of_it() {
    let (td, lineage, datasets) = fixture();
    // An unregistered input to the mixture: undeclared while nothing covers it.
    lineage
        .record_artifact(&artifact(5, "load", &h('c')))
        .unwrap();
    lineage.record_edge(&edge(3, &h('c'), &h('m'))).unwrap();
    let before = upstream_licences(
        blut::lineage_db::LocalOnly::box_owner(),
        &lineage,
        &datasets,
        &h('z'),
    )
    .unwrap();
    assert_eq!(before.undeclared, vec![h('c'), h('u')]);

    // Registering the mixture with its sources covers everything upstream of it.
    register(
        &datasets,
        td.path(),
        "mix",
        &file_of('m'),
        Some(r#"{"sources":[{"id":"mixed-c","licence":"MIT"}]}"#),
    );
    let after = upstream_licences(
        blut::lineage_db::LocalOnly::box_owner(),
        &lineage,
        &datasets,
        &h('z'),
    )
    .unwrap();
    assert_eq!(after.undeclared, vec![h('u')]);
    let licences: Vec<&str> = after.licences.iter().map(|l| l.licence.as_str()).collect();
    assert_eq!(
        licences,
        vec!["CC0-1.0", "LicenseRef-public-domain-us", "MIT"]
    );
}

#[test]
fn the_licence_section_has_its_own_hash_and_leaves_the_card_alone() {
    let (_td, lineage, datasets) = fixture();
    let plain = lineage
        .model_card(blut::lineage_db::LocalOnly::box_owner(), &h('z'))
        .unwrap()
        .unwrap();
    let card = model_card_with_licences(
        blut::lineage_db::LocalOnly::box_owner(),
        &lineage,
        &datasets,
        &h('z'),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        card.card, plain,
        "the card inside is the one built without it"
    );
    assert!(card.verify());

    // The JSON keeps every key of the plain card and adds the section.
    let (with, without) = (
        serde_json::to_value(&card).unwrap(),
        serde_json::to_value(&plain).unwrap(),
    );
    for (key, value) in without.as_object().unwrap() {
        assert_eq!(&with[key], value, "{key}");
    }
    let back: LicensedModelCard = serde_json::from_value(with).unwrap();
    assert_eq!(back, card);

    // Dropping an undeclared input from an exported card is detected.
    let mut edited = card.clone();
    edited.licences.undeclared.clear();
    assert!(edited.card.verify() && !edited.verify());

    let text = card.render();
    assert!(text.contains("CC0-1.0: corpus/lichess-2026-09"), "{text}");
    assert!(text.contains("undeclared (1)"), "{text}");
}

#[test]
fn registration_refuses_a_malformed_declaration() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("d.jsonl");
    std::fs::write(&path, "{}\n").unwrap();
    let err = datasets_db::record_from_jsonl(
        "d",
        &path,
        "jsonl",
        Some(r#"{"sources":[{"id":"a","licence":"MIT"},{"id":"a","licence":"MIT"}]}"#.into()),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("declared twice"), "{err}");
}

#[test]
fn the_gate_reads_the_registered_declaration() {
    let (_td, _lineage, datasets) = fixture();
    let book = datasets_db::get_by_name(&datasets, "book")
        .unwrap()
        .unwrap();
    let sources = dataset_sources::from_metadata(book.metadata.as_deref()).unwrap();
    dataset_sources::check(
        "book",
        sources.as_deref(),
        &["LicenseRef-public-domain-us".into()],
    )
    .unwrap();
    let err = dataset_sources::check("book", sources.as_deref(), &["CC0-1.0".into()])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("gutenberg-33870 (LicenseRef-public-domain-us)"),
        "{err}"
    );
}
