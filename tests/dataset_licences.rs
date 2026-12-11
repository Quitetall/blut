// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-source licences on registered datasets: declared at registration,
//! refused when malformed, projected into the catalog, and collected through
//! lineage into the model card, with every input no declaration covers named.

use blut::catalog::{self, CatalogQuery};
use blut::dataset_sources::{self, model_card_with_licences, upstream_licences};
use blut::datasets_db;
use blut::lineage_db::{ArtifactRow, EdgeRow, LineageDb, RunRow};

/// A 64-hex content hash built by repeating `c`.
fn h(c: char) -> String {
    c.to_string().repeat(64)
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

/// Register `name` as holding the bytes `sha256`, with `metadata`.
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
    for (idx, stage, c) in [
        (0, "load", 'a'),
        (0, "load", 'b'),
        (0, "load", 'u'),
        (1, "mix", 'm'),
        (2, "train", 'z'),
    ] {
        lineage
            .record_artifact(&artifact(idx, stage, &h(c)))
            .unwrap();
    }
    lineage.record_edge(&edge(1, &h('a'), &h('m'))).unwrap();
    lineage.record_edge(&edge(1, &h('b'), &h('m'))).unwrap();
    lineage.record_edge(&edge(2, &h('m'), &h('z'))).unwrap();
    lineage.record_edge(&edge(2, &h('u'), &h('z'))).unwrap();

    let datasets = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
    register(
        &datasets,
        td.path(),
        "corpus",
        &h('a'),
        Some(r#"{"sources":[{"id":"lichess-2026-09","licence":"CC0-1.0","rows":5}]}"#),
    );
    register(
        &datasets,
        td.path(),
        "book",
        &h('b'),
        Some(r#"{"sources":[{"id":"gutenberg-33870","license":"LicenseRef-public-domain-us"}]}"#),
    );
    (td, lineage, datasets)
}

#[test]
fn the_card_lists_every_upstream_licence_and_the_undeclared_input() {
    let (_td, lineage, datasets) = fixture();
    let got = upstream_licences(&lineage, &datasets, &h('z'), true).unwrap();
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
        .record_artifact(&artifact(0, "load", &h('c')))
        .unwrap();
    lineage.record_edge(&edge(1, &h('c'), &h('m'))).unwrap();
    let before = upstream_licences(&lineage, &datasets, &h('z'), true).unwrap();
    assert_eq!(before.undeclared, vec![h('c'), h('u')]);

    // Registering the mixture with its sources covers everything upstream of it.
    register(
        &datasets,
        td.path(),
        "mix",
        &h('m'),
        Some(r#"{"sources":[{"id":"mixed-c","licence":"MIT"}]}"#),
    );
    let after = upstream_licences(&lineage, &datasets, &h('z'), true).unwrap();
    assert_eq!(after.undeclared, vec![h('u')]);
    let licences: Vec<&str> = after.licences.iter().map(|l| l.licence.as_str()).collect();
    assert_eq!(
        licences,
        vec!["CC0-1.0", "LicenseRef-public-domain-us", "MIT"]
    );
}

#[test]
fn the_licence_section_is_hashed_and_a_card_without_it_is_unchanged() {
    let (_td, lineage, datasets) = fixture();
    let plain = lineage.model_card(&h('z'), true).unwrap().unwrap();
    assert!(plain.content.licences.is_none());
    let json = serde_json::to_value(&plain).unwrap();
    assert!(
        json.get("licences").is_none(),
        "a card built without the registry keeps its old bytes"
    );

    let card = model_card_with_licences(&lineage, &datasets, &h('z'), true)
        .unwrap()
        .unwrap();
    assert!(card.verify());
    assert_ne!(
        card.card_hash, plain.card_hash,
        "the licence section is content"
    );
    let again = model_card_with_licences(&lineage, &datasets, &h('z'), true)
        .unwrap()
        .unwrap();
    assert_eq!(card.card_hash, again.card_hash);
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
fn the_catalog_projects_licences_and_filters_on_them() {
    let (_td, lineage, datasets) = fixture();
    let entries = catalog::build_index(&datasets, &lineage).unwrap();
    let corpus = entries.iter().find(|e| e.name == "corpus").unwrap();
    assert_eq!(corpus.licences, vec!["CC0-1.0"]);

    let q = CatalogQuery::parse("licence:CC0-1.0").unwrap();
    let hits = catalog::search(&entries, |_| Vec::new(), &q, false);
    let names: Vec<&str> = hits.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["corpus"]);
    assert!(CatalogQuery::parse("license:MIT").is_ok());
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
