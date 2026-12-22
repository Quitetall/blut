// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The rule, one test per clause (docs/EXPORT_BOUNDARY.md §2.3), against a
//! real index, registry and job directories in a temporary data directory.
//! Every surface is held to these by the export matrix
//! (`crates/blut-web/tests/export_matrix.rs`).

use super::*;
use crate::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, ReadKind, RunRead, RunRow};

/// A 64-hex hash of `c` repeated.
fn h(c: char) -> String {
    c.to_string().repeat(64)
}

/// A 64-hex hash: `prefix`, then `fill`.
fn hx(prefix: &str, fill: char) -> String {
    format!("{prefix}{}", fill.to_string().repeat(64 - prefix.len()))
}

/// A data directory with its stores: the lineage index, the registry, the
/// model registry and the job directories.
struct World {
    _dir: tempfile::TempDir,
    stores: Stores,
    db: LineageDb,
}

impl World {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let stores = Stores::under(dir.path());
        std::fs::create_dir_all(&stores.jobs).unwrap();
        let db = LineageDb::open_at(&stores.lineage).unwrap();
        Self {
            _dir: dir,
            stores,
            db,
        }
    }

    /// A run in `tenant`, scanned, that read `reads`.
    fn run_reading(&self, job: &str, tenant: &str, reads: &[RunRead]) {
        self.db
            .record_run(&RunRow {
                job_id: job.into(),
                recipe: "r".into(),
                tenant: tenant.into(),
                ..Default::default()
            })
            .unwrap();
        self.db.record_run_scan(job, false, reads).unwrap();
    }

    fn run(&self, job: &str, tenant: &str) {
        self.run_reading(job, tenant, &[]);
    }

    /// An artifact `hash` that `job` wrote at stage `idx`, with known files.
    fn art(&self, job: &str, idx: i64, hash: &str) {
        self.art_with(job, idx, hash, &[]);
    }

    fn art_with(&self, job: &str, idx: i64, hash: &str, files: &[&str]) {
        self.db
            .record_artifact(&ArtifactRow {
                job_id: job.into(),
                stage_idx: idx,
                stage_name: format!("stage-{job}-{idx}"),
                content_hash: hash.into(),
                kind: "ckpt".into(),
                schema_ver: 1,
                sidecar_path: None,
                produced_unix: Some(1000 + idx),
            })
            .unwrap();
        let rows: Vec<FileDigestRow> = files
            .iter()
            .enumerate()
            .map(|(i, sha)| FileDigestRow::new(format!("f{i}"), *sha))
            .collect();
        self.db.record_artifact_digests(hash, &rows).unwrap();
    }

    fn edge(&self, job: &str, to_idx: i64, input: &str, output: &str) {
        self.db
            .record_edge(&EdgeRow {
                job_id: job.into(),
                to_idx,
                input_hash: input.into(),
                output_hash: output.into(),
            })
            .unwrap();
    }

    fn registry(&self) -> rusqlite::Connection {
        let conn = crate::datasets_db::open_at(&self.stores.datasets).unwrap();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS dataset_refs (
                tenant TEXT NOT NULL, name TEXT NOT NULL, version TEXT NOT NULL,
                dataset_id TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
                clinical INTEGER NOT NULL, pinned_at INTEGER NOT NULL,
                PRIMARY KEY (tenant, name, version));",
        )
        .unwrap();
        conn
    }

    /// A registry record `name` of the bytes `sha` with `metadata`.
    fn record(
        &self,
        name: &str,
        sha: &str,
        metadata: Option<&str>,
    ) -> crate::datasets_db::DatasetRecord {
        let record = crate::datasets_db::DatasetRecord {
            id: format!("id-{name}"),
            name: name.into(),
            kind: "jsonl".into(),
            source_path: self._dir.path().join(format!("{name}.jsonl")),
            sha256: sha.into(),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: metadata.map(str::to_string),
        };
        crate::datasets_db::add(&self.registry(), &record).unwrap();
        record
    }

    /// A binding of the bytes `sha` into `tenant`.
    fn pin(&self, tenant: &str, sha: &str, clinical: bool) {
        self.registry()
            .execute(
                "INSERT INTO dataset_refs VALUES (?1, 'n', ?2, 'id', ?3, ?4, 1)",
                rusqlite::params![tenant, sha, sha, clinical],
            )
            .unwrap();
    }

    /// A job directory for `job` with a tenant marker (`None`: none).
    fn job_dir(&self, job: &str, marker: Option<&str>, args: Option<serde_json::Value>) {
        let dir = self.stores.jobs.join(job);
        std::fs::create_dir_all(&dir).unwrap();
        if let Some(marker) = marker {
            std::fs::write(dir.join("tenant"), marker).unwrap();
        }
        if let Some(args) = args {
            std::fs::write(dir.join("args.json"), args.to_string()).unwrap();
        }
    }

    fn boundary(&self) -> ExportBoundary<'_> {
        ExportBoundary::open(&self.db, &self.stores).unwrap()
    }

    fn shows(&self, hash: &str) -> bool {
        self.boundary().allows(Subject::Hash(hash)).unwrap()
    }

    fn clean(&self, job: &str) -> bool {
        self.boundary().allows(Subject::Job(job)).unwrap()
    }

    /// The hashes the exported graph of `root` holds.
    fn exported(&self, root: &str) -> Vec<String> {
        match self.boundary().graph(root).unwrap() {
            Found::Shown(g) => {
                for (from, to) in &g.edges {
                    assert!(
                        g.nodes.iter().any(|n| &n.content_hash == from)
                            && g.nodes.iter().any(|n| &n.content_hash == to),
                        "edge {from} -> {to} names a node the export withheld"
                    );
                }
                g.nodes.into_iter().map(|n| n.content_hash).collect()
            }
            _ => Vec::new(),
        }
    }
}

/// The open world most tests start from: `job-model` (research) trained
/// `model` from `src` (produced by `job-src`) and the raw input `raw`.
fn open_world() -> World {
    let w = World::new();
    w.run("job-src", "research/dev");
    w.run("job-model", "research/dev");
    w.art("job-src", 0, &h('a'));
    w.art("job-model", 1, &h('b'));
    w.edge("job-src", 0, &h('e'), &h('a'));
    w.edge("job-model", 1, &h('a'), &h('b'));
    w
}

#[test]
fn an_open_world_is_shown_whole() {
    let w = open_world();
    let mut got = w.exported(&h('b'));
    got.sort();
    assert_eq!(got, [h('a'), h('b'), h('e')]);
    assert!(w.clean("job-model"));
}

// ── producers (A1, A2): J1 ────────────────────────────────────────────

#[test]
fn a_restricted_producer_withholds_and_taints() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    w.edge("job-model", 1, &h('c'), &h('b'));
    assert!(!w.shows(&h('c')));
    // D1: the open run read clinical-only bytes; its output is withheld too.
    assert!(!w.clean("job-model"));
    assert!(w.exported(&h('b')).is_empty());
}

#[test]
fn a_second_producer_withholds_by_name_but_does_not_taint() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('a'));
    let b = w.boundary();
    let verdict = b.hash_verdict(&h('a')).unwrap();
    assert!(!verdict.name_ok, "co-produced by a clinical run");
    assert!(!verdict.content_restricted, "reproducible from open data");
    assert!(b.allows(Subject::Job("job-model")).unwrap());
    assert_eq!(w.exported(&h('b')), [h('b')]);
}

#[test]
fn an_edge_only_restricted_producer_withholds() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.edge("job-clin", 3, &h('9'), &h('a'));
    assert!(!w.shows(&h('a')));
    assert!(!w.exported(&h('b')).contains(&h('9')));
}

#[test]
fn an_unparseable_or_noncanonical_tenant_is_restricted() {
    for tenant in ["a/b/c", " research/dev", "Clinical"] {
        let w = open_world();
        w.run("job-odd", tenant);
        w.art("job-odd", 0, &h('d'));
        assert!(!w.shows(&h('d')), "{tenant:?}");
    }
}

#[test]
fn an_artifact_whose_run_is_unknown_is_withheld() {
    let w = open_world();
    w.art("job-gone", 0, &h('d'));
    assert!(!w.shows(&h('d')));
}

// ── job directories (A3): J1, J2, J4, D5 ──────────────────────────────

#[test]
fn a_marker_that_disagrees_with_the_index_withholds() {
    let w = open_world();
    w.job_dir("job-model", Some("clinical/prod"), None);
    assert!(!w.clean("job-model"));
    let w = open_world();
    w.job_dir("job-model", Some("research/dev"), None);
    assert!(w.clean("job-model"));
}

#[test]
fn a_job_minted_after_the_cutover_needs_a_marker() {
    let w = World::new();
    let late = "20270101-000000-000000001";
    let early = "20260101-000000-000000001";
    for job in [late, early] {
        w.run(job, "default");
        w.job_dir(job, None, None);
    }
    assert!(!w.clean(late), "no marker after the cutover");
    assert!(w.clean(early), "an old job falls back to the index");
    w.job_dir(late, Some("default"), None);
    assert!(w.clean(late));
}

#[test]
fn an_unindexed_job_is_judged_from_its_directory() {
    let w = World::new();
    let job = "20270101-000000-000000002";
    w.job_dir(
        job,
        Some("research/dev"),
        Some(serde_json::json!({"lr": 1})),
    );
    assert!(w.clean(job));
    let marked = "20270101-000000-000000003";
    w.job_dir(
        marked,
        Some("research/dev"),
        Some(serde_json::json!({"cfg": {"data_class": "PHI"}})),
    );
    assert!(!w.clean(marked), "J2 reads the job directory's args");
}

#[test]
fn a_run_never_scanned_without_a_directory_is_withheld() {
    let w = World::new();
    w.db.record_run(&RunRow {
        job_id: "job-old".into(),
        recipe: "r".into(),
        ..Default::default()
    })
    .unwrap();
    assert!(!w.clean("job-old"), "J4: its reads are unknown");
}

#[test]
fn an_args_marker_withholds() {
    let w = World::new();
    w.db.record_run(&RunRow {
        job_id: "job-m".into(),
        recipe: "r".into(),
        args_json: Some(r#"{"x":{"restricted":true}}"#.into()),
        ..Default::default()
    })
    .unwrap();
    w.db.record_run_scan("job-m", true, &[]).unwrap();
    assert!(!w.clean("job-m"));
}

// ── the registry through the bridge (A9–A12) ──────────────────────────

/// The structural gap: the registry was asked only about bytes no run
/// produced, so a produced artifact registered as clinical was exported.
#[test]
fn a_produced_artifact_the_registry_restricts_is_withheld_and_taints() {
    let w = open_world();
    let file = h('f');
    w.db.record_artifact_digests(&h('a'), &[FileDigestRow::new("data.jsonl", &file)])
        .unwrap();
    w.record("ward", &file, Some(r#"{"clinical":true}"#));
    assert!(!w.shows(&h('a')));
    assert!(!w.clean("job-model"), "its reader is tainted");
    assert!(w.exported(&h('b')).is_empty());
}

#[test]
fn every_restricted_metadata_spelling_counts() {
    for metadata in [
        r#"{"restricted":true}"#,
        r#"{"tenant":"clinical/icu"}"#,
        r#"{"restricted":"yes"}"#,
        "not json",
    ] {
        let w = open_world();
        let file = h('f');
        w.db.record_artifact_digests(&h('a'), &[FileDigestRow::new("x", &file)])
            .unwrap();
        w.record("ward", &file.to_ascii_uppercase(), Some(metadata));
        assert!(!w.shows(&h('a')), "{metadata}");
    }
}

#[test]
fn a_pin_into_a_restricted_tenant_withholds_by_name_only() {
    for (tenant, clinical) in [
        ("clinical/prod", true),
        ("clinical/prod", false),
        ("a/b/c", false),
        ("research", true),
    ] {
        let w = open_world();
        let file = h('f');
        w.db.record_artifact_digests(&h('a'), &[FileDigestRow::new("x", &file)])
            .unwrap();
        w.pin(tenant, &file, clinical);
        let b = w.boundary();
        let verdict = b.hash_verdict(&h('a')).unwrap();
        assert!(!verdict.name_ok, "{tenant} {clinical}");
        assert!(!verdict.content_restricted, "D3: a pin does not taint");
        assert!(b.allows(Subject::Job("job-model")).unwrap());
    }
}

#[test]
fn a_raw_source_is_judged_by_the_registry() {
    let w = open_world();
    w.record("raw", &h('e'), Some(r#"{"restricted":true}"#));
    assert!(!w.shows(&h('e')));
    assert!(!w.clean("job-src"), "its reader is tainted");
}

#[test]
fn unknown_files_are_withheld_while_the_registry_holds_unattributed_bytes() {
    let w = open_world();
    // `h('a')` has a known (empty) file list; this one has none.
    w.db.record_artifact(&ArtifactRow {
        job_id: "job-model".into(),
        stage_idx: 5,
        stage_name: "legacy".into(),
        content_hash: h('7'),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(5),
    })
    .unwrap();
    assert!(w.shows(&h('7')), "nothing is withheld yet");
    w.record("ward", &h('8'), Some(r#"{"clinical":true}"#));
    assert!(!w.shows(&h('7')), "D2: it may be the ward's bytes");
    assert!(w.shows(&h('a')), "a known file list accounts for itself");
    // Another job's artifact holds the ward's bytes: every withheld record
    // is attributed, so unknown files no longer withhold.
    w.run("job-ward", "default");
    w.art_with("job-ward", 0, &h('9'), &[&h('8')]);
    assert!(w.shows(&h('7')), "every withheld record is attributed");
    assert!(
        !w.shows(&h('9')),
        "the ward's bytes themselves are withheld"
    );
}

#[test]
fn a_missing_registry_refuses_when_a_run_read_a_pin() {
    let w = open_world();
    w.run_reading("job-pin", "default", &[RunRead::new(ReadKind::Pin, h('1'))]);
    assert!(ExportBoundary::open(&w.db, &w.stores).is_err());
    w.registry();
    assert!(ExportBoundary::open(&w.db, &w.stores).is_ok());
}

#[test]
fn an_unreadable_registry_refuses() {
    let w = open_world();
    std::fs::write(&w.stores.datasets, b"this is not sqlite at all, not at all").unwrap();
    let error = ExportBoundary::open(&w.db, &w.stores).err().unwrap();
    assert_eq!(error.to_string(), EXPORT_REFUSED);
}

// ── reads (A7): J5 ────────────────────────────────────────────────────

#[test]
fn a_run_that_reads_restricted_data_is_tainted() {
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let open = w.record("open", &h('6'), None);
    let cases = [
        (RunRead::new(ReadKind::Pin, h('5')), false),
        (RunRead::new(ReadKind::Pin, h('6')), true),
        (
            RunRead::new(ReadKind::Hex, h('5').to_ascii_uppercase()),
            false,
        ),
        (
            RunRead::new(ReadKind::Path, ward.source_path.display().to_string()),
            false,
        ),
        (
            RunRead::new(ReadKind::Path, open.source_path.display().to_string()),
            true,
        ),
    ];
    for (i, (read, clean)) in cases.into_iter().enumerate() {
        let job = format!("job-{i}");
        w.run_reading(&job, "default", std::slice::from_ref(&read));
        assert_eq!(w.clean(&job), clean, "{read:?}");
    }
}

#[test]
fn a_pin_into_a_clinical_tenant_does_not_taint_its_reader() {
    let w = World::new();
    w.record("public", &h('6'), None);
    w.pin("clinical/prod", &h('6'), true);
    w.run_reading("job", "default", &[RunRead::new(ReadKind::Pin, h('6'))]);
    assert!(w.clean("job"), "D3");
}

#[test]
fn a_run_that_reads_a_withheld_run_is_tainted() {
    let w = World::new();
    w.run("job-clin", "clinical/prod");
    w.run_reading("job", "default", &[RunRead::new(ReadKind::Run, "job-clin")]);
    assert!(!w.clean("job"));
    let path = w.stores.jobs.join("job-clin").join("stages/0-x/out.bin");
    w.job_dir("job-clin", Some("clinical/prod"), None);
    w.run_reading(
        "job-path",
        "default",
        &[RunRead::new(ReadKind::Path, path.display().to_string())],
    );
    assert!(!w.clean("job-path"), "a path in a withheld job's directory");
}

// ── the model registry (A13) ──────────────────────────────────────────

#[test]
fn a_model_registered_under_a_restricted_tenant_is_withheld() {
    let w = open_world();
    let conn = crate::model_registry::open_at(&w.stores.models).unwrap();
    conn.execute(
        "INSERT INTO models (model_hash, name, tenant, created_at) VALUES (?1, 'm', 'clinical/prod', 1)",
        rusqlite::params![h('b')],
    )
    .unwrap();
    assert!(!w.shows(&h('b')));
    let b = w.boundary();
    assert!(
        !b.allows(Subject::Model {
            tenant: "default",
            hash: &h('b')
        })
        .unwrap()
    );
}

#[test]
fn a_model_is_allowed_only_in_its_own_tenant() {
    let w = open_world();
    let conn = crate::model_registry::open_at(&w.stores.models).unwrap();
    conn.execute(
        "INSERT INTO models (model_hash, name, tenant, created_at) VALUES (?1, 'm', 'research/dev', 1)",
        rusqlite::params![h('b')],
    )
    .unwrap();
    let b = w.boundary();
    assert!(
        b.allows(Subject::Model {
            tenant: "research/dev",
            hash: &h('b')
        })
        .unwrap()
    );
    assert!(
        !b.allows(Subject::Model {
            tenant: "default",
            hash: &h('b')
        })
        .unwrap()
    );
    assert!(
        !b.allows(Subject::Model {
            tenant: "research/dev",
            hash: &h('c')
        })
        .unwrap()
    );
}

// ── the memo, cycles, case ────────────────────────────────────────────

#[test]
fn a_memoized_boundary_answers_as_a_cold_one() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    w.edge("job-clin", 0, &h('a'), &h('c'));
    let warm = w.boundary();
    let ids = [h('a'), h('b'), h('c'), h('e'), h('0')];
    let first: Vec<bool> = ids
        .iter()
        .map(|i| warm.allows(Subject::Hash(i)).unwrap())
        .collect();
    let again: Vec<bool> = ids
        .iter()
        .map(|i| warm.allows(Subject::Hash(i)).unwrap())
        .collect();
    let cold: Vec<bool> = ids
        .iter()
        .map(|i| w.boundary().allows(Subject::Hash(i)).unwrap())
        .collect();
    assert_eq!(first, again);
    assert_eq!(first, cold);
}

/// Two runs, each made its output from the other's: a cycle, which
/// withholds both.
#[test]
fn a_cycle_withholds() {
    let w = World::new();
    w.run("job-1", "default");
    w.run("job-2", "default");
    w.art("job-1", 0, &h('a'));
    w.art("job-2", 0, &h('b'));
    w.edge("job-1", 0, &h('b'), &h('a'));
    w.edge("job-2", 0, &h('a'), &h('b'));
    assert!(!w.shows(&h('a')));
    assert!(!w.shows(&h('b')));
}

/// A run reads its own outputs (one stage's output is the next stage's
/// input): that is no cycle, and it stays clean. Its own output that the
/// registry restricts taints it.
#[test]
fn a_run_reading_its_own_outputs_is_clean() {
    let w = World::new();
    w.run("job", "default");
    w.art("job", 0, &h('a'));
    w.art("job", 1, &h('b'));
    w.art("job", 2, &h('c'));
    w.edge("job", 1, &h('a'), &h('b'));
    w.edge("job", 2, &h('b'), &h('c'));
    w.run_reading("job-hex", "default", &[RunRead::new(ReadKind::Hex, h('9'))]);
    w.art("job-hex", 0, &h('9'));
    assert!(w.clean("job"));
    assert!(w.shows(&h('c')));
    assert!(w.clean("job-hex"), "it named its own output");
    w.db.record_artifact_digests(&h('b'), &[FileDigestRow::new("x", h('f'))])
        .unwrap();
    w.record("ward", &h('f'), Some(r#"{"clinical":true}"#));
    assert!(!w.clean("job"));
    assert!(!w.shows(&h('c')));
}

#[test]
fn legacy_capitals_reach_the_same_verdict() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    for spelling in [h('c'), h('c').to_ascii_uppercase()] {
        assert!(!w.shows(&spelling));
    }
    assert_eq!(
        w.boundary().resolve(&hx("CC", 'c')).unwrap(),
        Found::NotFound
    );
}

// ── views ─────────────────────────────────────────────────────────────

#[test]
fn resolve_names_only_what_it_shows_and_refuses_non_hex() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    for (i, hash) in [hx("abc", '1'), hx("abc", '2'), hx("abd", '1')]
        .iter()
        .enumerate()
    {
        w.art("job-clin", 10 + i as i64, hash);
    }
    for (i, hash) in [hx("abc", '3'), hx("abc", '4'), hx("abd", '2')]
        .iter()
        .enumerate()
    {
        w.art("job-src", 10 + i as i64, hash);
    }
    let b = w.boundary();
    match b.resolve("abc").unwrap() {
        Found::Ambiguous(list) => {
            assert_eq!(
                list,
                [
                    hx("abc", '3')[..16].to_string(),
                    hx("abc", '4')[..16].to_string()
                ]
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(b.resolve("ABD").unwrap(), Found::Shown(hx("abd", '2')));
    assert_eq!(b.resolve(&hx("abd", '1')).unwrap(), Found::NotFound);
    for odd in ["%", "ab_", "", "zz", &"a".repeat(65)] {
        assert_eq!(b.resolve(odd).unwrap(), Found::NotFound, "{odd:?}");
    }
}

#[test]
fn a_trace_ends_silently_at_a_withheld_hop() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 4, &h('a'));
    match w.boundary().trace(&h('b')).unwrap() {
        Found::Shown(view) => {
            let steps: Vec<&str> = view
                .chain
                .iter()
                .map(|s| s.artifact.content_hash.as_str())
                .collect();
            assert_eq!(steps, [h('b')]);
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        w.boundary().trace(&h('a')).unwrap(),
        Found::NotFound
    ));
}

/// The leak that was still open: a consumer of a catalog entry's bytes was
/// judged by its producing run only, while the entry also asked the
/// registry. An open run's output that is registered and pinned into a
/// clinical tenant appeared as a consumer.
#[test]
fn a_catalog_consumer_the_registry_withholds_is_not_listed() {
    let w = World::new();
    w.run("job-in", "default");
    w.run("job-open", "default");
    let (file, out_file) = (h('1'), h('2'));
    w.art_with("job-in", 0, &h('a'), &[&file]);
    w.art_with("job-open", 1, &h('b'), &[&out_file]);
    w.art_with("job-open", 2, &h('d'), &[]);
    w.edge("job-open", 1, &h('a'), &h('b'));
    w.edge("job-open", 2, &h('a'), &h('d'));
    w.record("corpus", &file, None);
    w.record("derived", &out_file, None);
    w.pin("clinical/prod", &out_file, true);
    let entries = w.boundary().catalog().unwrap();
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["corpus"], "the pinned record itself is withheld");
    assert_eq!(entries[0].consumers, [h('d')]);
    assert_eq!(entries[0].produced_by.as_deref(), Some("stage-job-in-0"));
}

#[test]
fn a_withheld_record_cannot_be_projected_for_an_export() {
    let w = World::new();
    let ward = w.record("ward", &h('1'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    assert!(
        crate::catalog::project(&ward, &w.db, crate::lineage_db::Visibility::Export(&b)).is_err()
    );
    assert!(b.catalog().unwrap().is_empty());
}

#[test]
fn a_view_refuses_a_boundary_over_another_index() {
    let w = open_world();
    let other = World::new();
    let b = other.boundary();
    assert!(
        w.db.graph_upstream(&h('b'), crate::lineage_db::Visibility::Export(&b))
            .is_err()
    );
}

#[test]
fn diff_reads_unknown_for_a_withheld_run() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    let b = w.boundary();
    assert!(matches!(
        b.diff("job-src", "job-model").unwrap(),
        Found::Shown(_)
    ));
    assert_eq!(b.diff("job-src", "job-clin").unwrap(), Found::NotFound);
    assert_eq!(b.diff("job-src", "job-nope").unwrap(), Found::NotFound);
}

#[test]
fn redact_and_scrub_replace_what_is_withheld() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    let job = "20260101-000000-000000009";
    w.run(job, "clinical/prod");
    w.record("ward", &h('9'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    let mut value = serde_json::json!({
        "a": h('c'), "b": h('a'), "c": [job, "clinical/prod", "ward", "fine"],
    });
    b.redact(&mut value).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "a": WITHHELD, "b": h('a'), "c": [WITHHELD, WITHHELD, WITHHELD, "fine"],
        })
    );
    let text = format!(
        "x {} y {} job={job} t=clinical/prod z {}",
        h('c'),
        &h('c')[..12],
        h('a')
    );
    let scrubbed = b.scrub(&text).unwrap();
    assert!(!scrubbed.contains(&h('c')[..12]), "{scrubbed}");
    assert!(!scrubbed.contains(job), "{scrubbed}");
    assert!(!scrubbed.contains("clinical"), "{scrubbed}");
    assert!(scrubbed.contains(&h('a')), "{scrubbed}");
}

#[test]
fn launch_custody_refuses_markers_and_restricted_reads() {
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    assert!(!b.launch_restricted(&serde_json::json!({"lr": 1})).unwrap());
    assert!(
        b.launch_restricted(&serde_json::json!({"security_class": "restricted"}))
            .unwrap()
    );
    assert!(
        b.launch_restricted(&serde_json::json!({"data": ward.source_path}))
            .unwrap()
    );
    assert!(
        b.launch_restricted(&serde_json::json!({"pin": {"sha256": h('5')}}))
            .unwrap()
    );
}

#[test]
fn the_tenant_rule_is_canonical_and_fail_closed() {
    for (label, ok) in [
        ("", true),
        ("default", true),
        ("research/dev", true),
        ("clinical", false),
        ("Restricted/x", false),
        ("a/b/c", false),
        (" research", false),
        ("research ", false),
    ] {
        assert_eq!(tenant_allowed(label), ok, "{label:?}");
    }
}
