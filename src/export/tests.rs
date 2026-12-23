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

    /// A registry record `name` of the bytes `sha` at `path` (which need
    /// not exist) with `metadata`.
    fn record_at(
        &self,
        name: &str,
        sha: &str,
        path: &std::path::Path,
        metadata: Option<&str>,
    ) -> crate::datasets_db::DatasetRecord {
        let record = crate::datasets_db::DatasetRecord {
            id: format!("id-{name}"),
            name: name.into(),
            kind: "jsonl".into(),
            source_path: path.to_path_buf(),
            sha256: sha.into(),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: metadata.map(str::to_string),
        };
        crate::datasets_db::add(&self.registry(), &record).unwrap();
        record
    }

    /// The `dataset://<name>@<version>` binding of `record` in `tenant`.
    fn bind(
        &self,
        tenant: &str,
        name: &str,
        version: &str,
        record: &crate::datasets_db::DatasetRecord,
    ) {
        self.registry()
            .execute(
                "INSERT INTO dataset_refs VALUES (?1, ?2, ?3, ?4, ?5, 0, 1)",
                rusqlite::params![tenant, name, version, record.id, record.sha256],
            )
            .unwrap();
    }

    /// The data directory's root.
    fn root(&self) -> &std::path::Path {
        self._dir.path()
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

    /// A job directory for `job` in `research/dev` with `args`, launched
    /// from `cwd` (its provenance records it as its folder and home), or
    /// from a folder it did not record.
    fn launched(&self, job: &str, args: serde_json::Value, cwd: Option<&std::path::Path>) {
        self.job_dir(job, Some("research/dev"), Some(args));
        if let Some(cwd) = cwd {
            std::fs::write(
                self.stores.jobs.join(job).join("provenance.json"),
                serde_json::json!({
                    "blut_build": "t",
                    "started_unix": 1,
                    "cwd": cwd,
                    "home": cwd,
                })
                .to_string(),
            )
            .unwrap();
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

/// A registry of nested records: `eegall/` (open) holds `eegall/ward7/`
/// (clinical), which holds `eegall/ward7/x.edf` (open metadata);
/// `eegall/open/y.edf` (open) lies beside it, and `ward7-v2` is another
/// version of the directory `eegall/ward7/` (open metadata). Their bytes are
/// `1`, `2`, `3`, `4` and `7`.
struct Nested {
    w: World,
    all: std::path::PathBuf,
    ward: std::path::PathBuf,
    beside: std::path::PathBuf,
    records: Vec<(crate::datasets_db::DatasetRecord, bool)>,
}

fn nested() -> Nested {
    let w = World::new();
    let all = w._dir.path().join("eegall");
    let ward = all.join("ward7");
    let beside = all.join("open");
    std::fs::create_dir_all(&ward).unwrap();
    std::fs::create_dir_all(&beside).unwrap();
    std::fs::write(ward.join("x.edf"), "eeg").unwrap();
    std::fs::write(beside.join("y.edf"), "eeg").unwrap();
    let mut records = Vec::new();
    for (name, path, sha, metadata, allowed) in [
        (
            "eegall",
            all.clone(),
            '1',
            Some(r#"{"modality":"eeg"}"#),
            false,
        ),
        (
            "ward7",
            ward.clone(),
            '2',
            Some(r#"{"clinical":true}"#),
            false,
        ),
        ("x", ward.join("x.edf"), '3', None, false),
        ("y", beside.join("y.edf"), '4', None, true),
        ("ward7-v2", ward.clone(), '7', None, false),
    ] {
        let record = record_at(name, path, &h(sha), metadata);
        crate::datasets_db::add(&w.registry(), &record).unwrap();
        records.push((record, allowed));
    }
    Nested {
        w,
        all,
        ward,
        beside,
        records,
    }
}

fn record_at(
    name: &str,
    path: std::path::PathBuf,
    sha: &str,
    metadata: Option<&str>,
) -> crate::datasets_db::DatasetRecord {
    crate::datasets_db::DatasetRecord {
        id: format!("id-{name}"),
        name: name.into(),
        kind: "edf".into(),
        source_path: path,
        sha256: sha.into(),
        n_examples: 1,
        n_tokens: None,
        created_at: 1,
        metadata: metadata.map(str::to_string),
    }
}

/// A record is judged by the path rule a read of its path is: an open
/// directory that holds a clinical record is clinical data, and so is an
/// open record inside a clinical directory, and another version of the
/// clinical directory (the same directory holds the same files). Their names
/// and bytes are withheld, and a launch reading them is Restricted. An open
/// record beside them still exports.
#[test]
fn a_record_at_inside_or_around_a_restricted_record_is_withheld() {
    let n = nested();
    let b = n.w.boundary();
    for (record, allowed) in &n.records {
        assert_eq!(
            b.allows(Subject::Dataset(record)).unwrap(),
            *allowed,
            "{}",
            record.name
        );
    }
    let names: Vec<String> = b.catalog().unwrap().into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["y"], "the catalog lists the open record");
    for (sha, allowed) in [
        ('1', false),
        ('2', false),
        ('3', false),
        ('4', true),
        ('7', false),
    ] {
        assert_eq!(b.allows(Subject::Hash(&h(sha))).unwrap(), allowed, "{sha}");
    }
    for (path, restricted) in [
        (&n.all, true),
        (&n.ward, true),
        (&n.ward.join("x.edf"), true),
        (&n.beside, false),
    ] {
        assert_eq!(
            b.launch_restricted(&serde_json::json!({ "data": path }))
                .unwrap(),
            restricted,
            "{}",
            path.display()
        );
    }
}

/// A record the registry does not hold is judged by its own path too.
#[test]
fn a_record_outside_the_registry_is_judged_by_its_path() {
    let n = nested();
    let b = n.w.boundary();
    let inside = record_at("z", n.ward.join("z.edf"), &h('5'), None);
    assert!(!b.allows(Subject::Dataset(&inside)).unwrap());
    let beside = record_at("v", n.beside.join("v.edf"), &h('6'), None);
    assert!(b.allows(Subject::Dataset(&beside)).unwrap());
}

/// A run that pins a record holding restricted bytes read clinical data
/// (J5), as a run that reads its path does; a pin of the open record
/// beside it does not taint.
#[test]
fn a_run_that_pins_a_record_holding_restricted_bytes_is_tainted() {
    let n = nested();
    for (job, pinned, clean) in [
        ("job-all", '1', false),
        ("job-x", '3', false),
        ("job-y", '4', true),
        ("job-v2", '7', false),
    ] {
        n.w.run_reading(
            job,
            "research/dev",
            &[RunRead::new(ReadKind::Pin, h(pinned))],
        );
        assert_eq!(n.w.clean(job), clean, "{job}");
    }
}

/// Clinical bytes under another name and path are clinical data, read by
/// path as by pin: `datasets_db::add` takes the same bytes under a second
/// name. So are the bytes of a record inside clinical data under another
/// name, and an open directory holding the same bytes as one that holds
/// clinical data, though what lies inside that copy stays open: only bytes
/// that are restricted data whole make what lies inside them restricted.
#[test]
fn the_bytes_of_a_restricted_record_are_restricted_under_any_path() {
    let n = nested();
    let copies = n.w._dir.path().join("copies");
    std::fs::create_dir_all(copies.join("all/open")).unwrap();
    for file in ["ward.edf", "x.edf", "all/open/z.edf"] {
        std::fs::write(copies.join(file), "eeg").unwrap();
    }
    let mut records = Vec::new();
    for (name, path, sha, allowed) in [
        // The clinical directory's bytes, `x`'s and `eegall`'s, elsewhere.
        ("ward-copy", copies.join("ward.edf"), '2', false),
        ("x-copy", copies.join("x.edf"), '3', false),
        ("all-copy", copies.join("all"), '1', false),
        // Inside that copy of the holder: an open file.
        ("z", copies.join("all/open/z.edf"), '5', true),
    ] {
        let record = record_at(name, path, &h(sha), Some(r#"{"modality":"eeg"}"#));
        crate::datasets_db::add(&n.w.registry(), &record).unwrap();
        records.push((record, allowed));
    }
    let b = n.w.boundary();
    for (record, allowed) in &records {
        assert_eq!(
            b.allows(Subject::Dataset(record)).unwrap(),
            *allowed,
            "{}",
            record.name
        );
        assert_eq!(
            b.launch_restricted(&serde_json::json!({ "data": record.source_path }))
                .unwrap(),
            !allowed,
            "a launch reading {}",
            record.name
        );
    }
    for (job, read, clean) in [
        ("job-ward-copy", copies.join("ward.edf"), false),
        ("job-x-copy", copies.join("x.edf"), false),
        ("job-all-copy", copies.join("all"), false),
        ("job-copies", copies.clone(), false),
        ("job-z", copies.join("all/open/z.edf"), true),
    ] {
        n.w.run_reading(
            job,
            "research/dev",
            &[RunRead::new(ReadKind::Path, read.display().to_string())],
        );
        assert_eq!(n.w.clean(job), clean, "{job}");
    }
}

/// An artifact whose directory holds clinical bytes under an open name is
/// restricted content, its files unknown or not.
#[test]
fn an_artifact_directory_holding_clinical_bytes_under_another_name_is_restricted() {
    let n = nested();
    let stage = n.w._dir.path().join("out/stage-0");
    std::fs::create_dir_all(&stage).unwrap();
    std::fs::write(stage.join("ward.edf"), "eeg").unwrap();
    let copy = record_at(
        "ward-copy",
        stage.join("ward.edf"),
        &h('2'),
        Some(r#"{"modality":"eeg"}"#),
    );
    crate::datasets_db::add(&n.w.registry(), &copy).unwrap();
    n.w.run("job-out", "research/dev");
    n.w.db
        .record_artifact(&ArtifactRow {
            job_id: "job-out".into(),
            stage_idx: 0,
            stage_name: "out".into(),
            content_hash: h('d'),
            kind: "ckpt".into(),
            schema_ver: 1,
            sidecar_path: Some(stage.join("artifact.json").display().to_string()),
            produced_unix: Some(1),
        })
        .unwrap();
    let verdict = n.w.boundary().hash_verdict(&h('d')).unwrap();
    assert!(!verdict.name_ok);
    assert!(verdict.content_restricted);
}

/// A file at a clinical file's path is another version of what is there:
/// its own bytes, which a pin checks against the live file. It exports, and
/// a pin of it does not taint; a launch reading the path reads whatever is
/// there, and is Restricted.
#[test]
fn a_file_version_at_a_clinical_files_path_is_judged_by_its_own_bytes() {
    let w = World::new();
    let file = w._dir.path().join("rec.edf");
    std::fs::write(&file, "de-identified").unwrap();
    let live = crate::datasets_db::compute_file_sha256(&file).unwrap();
    let mut versions = Vec::new();
    for (name, sha, metadata) in [
        ("rec@v1", h('8'), Some(r#"{"clinical":true}"#)),
        ("rec@v2", live.clone(), None),
    ] {
        let record = record_at(name, file.clone(), &sha, metadata);
        crate::datasets_db::add(&w.registry(), &record).unwrap();
        versions.push(record);
    }
    let b = w.boundary();
    assert!(!b.allows(Subject::Dataset(&versions[0])).unwrap());
    assert!(b.allows(Subject::Dataset(&versions[1])).unwrap());
    let listed: Vec<(String, Option<String>)> = b
        .catalog()
        .unwrap()
        .into_iter()
        .map(|e| (e.name, e.version))
        .collect();
    assert_eq!(listed, [("rec".to_string(), Some("v2".to_string()))]);
    assert!(
        b.launch_restricted(&serde_json::json!({ "data": file }))
            .unwrap()
    );
    w.run_reading(
        "job-v2",
        "research/dev",
        &[RunRead::new(ReadKind::Pin, live)],
    );
    assert!(w.clean("job-v2"));
}

/// A read at or around the job directories (the directory that holds them,
/// the data directory) reads every job directory: restricted when one is a
/// run's that is not clean, as a read inside it is, and so is a record of
/// such a directory. Open runs that each read them do not taint one
/// another.
#[test]
fn a_read_at_or_around_the_job_directories_reads_every_run_in_them() {
    let w = open_world();
    let jobs = w.stores.jobs.clone();
    let root = w._dir.path().to_path_buf();
    for (job, read) in [("job-a", &jobs), ("job-b", &root)] {
        w.job_dir(job, Some("research/dev"), None);
        w.run_reading(
            job,
            "research/dev",
            &[RunRead::new(ReadKind::Path, read.display().to_string())],
        );
    }
    // An open run that read nothing.
    w.job_dir("job-c", Some("research/dev"), None);
    w.run("job-c", "research/dev");
    let data_root = record_at("data-root", root.clone(), &h('6'), None);
    crate::datasets_db::add(&w.registry(), &data_root).unwrap();
    let launch = |b: &ExportBoundary<'_>, path: &std::path::Path| {
        b.launch_restricted(&serde_json::json!({ "data": path }))
            .unwrap()
    };
    let b = w.boundary();
    assert!(b.allows(Subject::Job("job-a")).unwrap());
    assert!(b.allows(Subject::Job("job-b")).unwrap());
    assert!(b.allows(Subject::Dataset(&data_root)).unwrap());
    for path in [&jobs, &root, &jobs.join("job-a")] {
        assert!(!launch(&b, path), "{}", path.display());
    }
    drop(b);
    // A clinical run's directory among them.
    w.job_dir("job-clin", Some("clinical/prod"), None);
    w.run("job-clin", "clinical/prod");
    let b = w.boundary();
    for path in [
        &jobs,
        &root,
        &jobs.join("job-clin"),
        &jobs.join("job-clin/out"),
    ] {
        assert!(launch(&b, path), "{}", path.display());
    }
    assert!(!launch(&b, &jobs.join("job-c")), "an open run's directory");
    assert!(!b.allows(Subject::Job("job-a")).unwrap());
    assert!(!b.allows(Subject::Job("job-b")).unwrap());
    assert!(!b.allows(Subject::Dataset(&data_root)).unwrap());
}

/// Running text shows the path of an open file beside a clinical directory,
/// in an open directory withheld for holding both: a read of it reads no
/// restricted data, and the holder's name is shown as that path's own
/// component. What lies in the clinical directory, the holder's own path,
/// and the holder's name standing anywhere else stay withheld; so does every
/// path inside a holder whose bytes are bound into a restricted tenant.
#[test]
fn running_text_shows_an_open_path_inside_a_directory_withheld_for_what_it_holds() {
    let n = nested();
    let b = n.w.boundary();
    let open = [n.beside.join("y.edf"), n.beside.join("notes.txt")];
    for path in &open {
        let text = format!("read {} ok", path.display());
        assert_eq!(b.scrub(&text).unwrap(), text);
        assert!(
            !b.launch_restricted(&serde_json::json!({ "data": path }))
                .unwrap()
        );
    }
    for path in [
        n.ward.join("x.edf"),
        n.ward.join("q.txt"),
        n.ward.clone(),
        n.all.clone(),
    ] {
        assert_eq!(
            b.scrub(&format!("read {} ok", path.display())).unwrap(),
            "read [withheld] ok",
            "{}",
            path.display()
        );
    }
    assert_eq!(b.scrub("holder eegall").unwrap(), "holder [withheld]");
    let elsewhere = n.w._dir.path().join("scratch/eegall/a.txt");
    let scrubbed = b.scrub(&format!("read {}", elsewhere.display())).unwrap();
    assert!(
        scrubbed.ends_with("/scratch/[withheld]/a.txt"),
        "{scrubbed}"
    );
    drop(b);
    // The holder's bytes bound into a clinical tenant: its name is withheld
    // for itself, and so is what lies inside it.
    n.w.pin("clinical/prod", &h('1'), true);
    let b = n.w.boundary();
    for path in &open {
        assert_eq!(
            b.scrub(&format!("read {} ok", path.display())).unwrap(),
            "read [withheld] ok"
        );
    }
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

/// Everything an event the warning tests capture writes.
#[derive(Clone, Default)]
struct Captured(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A launch the stores refuse to judge is Restricted (fail closed), and a
/// warning names why: such a run is relayed nowhere and gets no remote
/// cache, whatever it reads, and its operator must be able to tell.
#[test]
fn a_launch_the_stores_refuse_is_restricted_with_a_warning_naming_why() {
    use blut_types::trust::DataClass;
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // D6: an indexed run read a pin, and this host has no registry.
    let w = open_world();
    w.run_reading("job-pin", "default", &[RunRead::new(ReadKind::Pin, h('1'))]);
    assert!(ExportBoundary::open(&w.db, &w.stores).is_err());
    let open = crate::tenant::Tenant::parse("research/dev").unwrap();
    let logged = Captured::default();
    let sink = logged.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || sink.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .finish();
    let keys = [
        "BLUT_TRAIN_DATA_DIR",
        "LAMU_TRAIN_DATA_DIR",
        "BLUT_TRAIN_JOBS_DIR",
        "LAMU_TRAIN_JOBS_DIR",
        "BLUT_REGISTRY_DB",
        "BLUT_MEMORY_DB",
        "LAMU_MEMORY_DB",
    ];
    let saved: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
    // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
    unsafe {
        for key in keys {
            std::env::remove_var(key);
        }
        std::env::set_var("BLUT_TRAIN_DATA_DIR", w._dir.path());
    }
    let from_env = Stores::from_env();
    let class = tracing::subscriber::with_default(subscriber, || {
        launch_custody(&open, &serde_json::json!({ "lr": 1 }), None)
    });
    unsafe {
        for (key, value) in saved {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
    assert_eq!(from_env.unwrap(), w.stores, "the launch judged this world");
    assert_eq!(class, DataClass::Restricted);
    let logged = String::from_utf8(logged.0.lock().unwrap().clone()).unwrap();
    assert!(logged.contains("WARN"), "{logged}");
    assert!(logged.contains("launch custody: Restricted"), "{logged}");
    assert!(
        logged.contains("is missing, and an indexed run read a pinned dataset"),
        "the warning names the refusal's detail: {logged}"
    );
}

/// The card hash a local view shows beside its own (`blut model show`): the
/// exported card's, and none where no card is exported, the stores refusing
/// to be judged included. A refusal never fails the local view.
#[test]
fn a_local_view_has_no_card_hash_where_the_boundary_refuses() {
    let w = open_world();
    let card = match w.boundary().card(&h('b')).unwrap() {
        Found::Shown(card) => card.card.card_hash,
        other => panic!("{other:?}"),
    };
    assert_eq!(exported_card_hash(&w.stores, &h('b')), Some(card));
    assert_eq!(exported_card_hash(&w.stores, &h('f')), None, "unknown");
    // D6: the boundary refuses every view.
    w.run_reading("job-pin", "default", &[RunRead::new(ReadKind::Pin, h('1'))]);
    assert!(ExportBoundary::open(&w.db, &w.stores).is_err());
    assert_eq!(exported_card_hash(&w.stores, &h('b')), None);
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

// ── review fixes ──────────────────────────────────────────────────────

/// J1's third tenant source: the run ledger's `RunStarted`. The index and
/// the job directory say research; the ledger says clinical.
#[test]
fn the_run_ledger_tenant_must_agree() {
    let w = open_world();
    let job = "20260101-000000-000000031";
    w.run(job, "research/dev");
    w.job_dir(job, Some("research/dev"), None);
    w.art(job, 0, &h('d'));
    assert!(w.clean(job), "no ledger record: the other sources agree");
    let line = serde_json::json!({
        "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": job,
        "recipe": "r", "intent": "probe", "started_unix": 1,
        "tenant": "clinical/prod", "identity": { "blut_job_id": job },
    });
    std::fs::write(&w.stores.run_ledger, format!("{line}\n")).unwrap();
    assert!(!w.clean(job), "the run ledger says clinical");
    assert!(!w.shows(&h('d')));
    let agreeing = line.to_string().replace("clinical/prod", "research/dev");
    std::fs::write(&w.stores.run_ledger, format!("{agreeing}\n")).unwrap();
    assert!(w.clean(job));
}

/// The bytes of an artifact include the registry records at its artifact
/// paths: a restricted record inside its stage directory restricts it, and
/// taints a reader.
#[test]
fn a_record_inside_an_artifact_directory_restricts_it() {
    let w = open_world();
    let stage = w.stores.jobs.join("job-src").join("stages").join("5-load");
    std::fs::create_dir_all(&stage).unwrap();
    w.job_dir("job-src", Some("research/dev"), None);
    let sidecar = stage.join("output.metadata.json");
    std::fs::write(&sidecar, "{}").unwrap();
    w.db.record_artifact(&ArtifactRow {
        job_id: "job-src".into(),
        stage_idx: 5,
        stage_name: "load".into(),
        content_hash: h('d'),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: Some(sidecar.display().to_string()),
        produced_unix: Some(5),
    })
    .unwrap();
    w.db.record_artifact_digests(&h('d'), &[]).unwrap();
    w.edge("job-model", 1, &h('d'), &h('b'));
    assert!(w.shows(&h('d')));
    let data = stage.join("icu.edf");
    std::fs::write(&data, "eeg").unwrap();
    let record = crate::datasets_db::DatasetRecord {
        id: "id-icu".into(),
        name: "icu".into(),
        kind: "edf".into(),
        source_path: data,
        sha256: h('7'),
        n_examples: 1,
        n_tokens: None,
        created_at: 1,
        metadata: Some(r#"{"clinical":true}"#.into()),
    };
    crate::datasets_db::add(&w.registry(), &record).unwrap();
    let b = w.boundary();
    let verdict = b.hash_verdict(&h('d')).unwrap();
    assert!(!verdict.name_ok && verdict.content_restricted);
    assert!(!b.allows(Subject::Job("job-model")).unwrap(), "D1");
}

/// A run indexed before reads were recorded whose directory is gone (D5's
/// cutover): judged by the arguments the index recorded, not withheld for
/// having no scan. A run after the cutover needs its scan.
#[test]
fn a_legacy_run_without_a_directory_is_judged_by_its_recorded_arguments() {
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let legacy = |job: &str, args: Option<serde_json::Value>| {
        w.db.record_run(&RunRow {
            job_id: job.into(),
            recipe: "r".into(),
            tenant: "default".into(),
            args_json: args.map(|a| a.to_string()),
            ..Default::default()
        })
        .unwrap();
    };
    let plain = "20260519-091316-528412513";
    legacy(plain, None);
    assert!(
        !w.clean(plain),
        "J4: no arguments recorded and no directory, so its reads are unknown"
    );
    let args = "20260519-091316-528412514";
    legacy(args, Some(serde_json::json!({ "lr": 1, "out": "/tmp/x" })));
    assert!(w.clean(args));
    let reads_ward = "20260519-091316-528412515";
    legacy(
        reads_ward,
        Some(serde_json::json!({ "extra": format!("--data={}", ward.source_path.display()) })),
    );
    assert!(
        !w.clean(reads_ward),
        "its recorded arguments read a clinical record"
    );
    // The folder it was launched from is gone with its directory: a relative
    // path of two or more components is judged by the records it ends.
    let relative = "20260519-091316-528412518";
    let tail = ward
        .source_path
        .strip_prefix(ward.source_path.parent().unwrap().parent().unwrap())
        .unwrap()
        .display()
        .to_string();
    legacy(
        relative,
        Some(serde_json::json!({ "data": format!("./{tail}") })),
    );
    assert!(!w.clean(relative), "{tail}");
    let handle = "20260519-091316-528412516";
    legacy(
        handle,
        Some(serde_json::json!({ "data": "dataset://eeg@v1" })),
    );
    assert!(
        !w.clean(handle),
        "a handle's bytes were named only by the lost recipe.json"
    );
    let late = "20270101-000000-000000001";
    legacy(late, None);
    assert!(!w.clean(late), "after the cutover a run must be scanned");
    let clinical = "20260519-091316-528412517";
    w.db.record_run(&RunRow {
        job_id: clinical.into(),
        recipe: "r".into(),
        tenant: "clinical/prod".into(),
        ..Default::default()
    })
    .unwrap();
    assert!(!w.clean(clinical));
}

/// A path is a read wherever an argument names it: a whole value, inside a
/// longer string (`--data=/…`), or as an object key.
#[test]
fn a_path_inside_an_argument_or_a_key_is_a_read() {
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let path = ward.source_path.display().to_string();
    for (k, args) in [
        serde_json::json!({ "data": path }),
        serde_json::json!({ "extra": format!("--data={path} --fast") }),
        serde_json::json!({ "mix": { path.clone(): 1.0 } }),
        serde_json::json!({ "cmd": ["train", format!("in:{path}")] }),
    ]
    .into_iter()
    .enumerate()
    {
        let job = format!("20270101-000000-00000010{k}");
        w.job_dir(&job, Some("research/dev"), Some(args.clone()));
        assert!(!w.clean(&job), "{args}");
        assert!(w.boundary().launch_restricted(&args).unwrap(), "{args}");
    }
    for open in [
        serde_json::json!({ "url": "https://host/a/b" }),
        serde_json::json!({ "ratio": "km/h", "note": "a / b" }),
    ] {
        assert!(!w.boundary().launch_restricted(&open).unwrap(), "{open}");
    }
    let reads = crate::lineage_db::bridge::reads_in_args(
        &serde_json::json!({ "resume": "run://20260101-000000-000000001", "x": "a=/srv/d.edf." }),
        &crate::lineage_db::bridge::PathBase::default(),
    )
    .unwrap();
    assert!(reads.contains(&RunRead::new(ReadKind::Run, "20260101-000000-000000001")));
    assert!(reads.contains(&RunRead::new(ReadKind::Path, "/srv/d.edf")));
}

/// D6 without the bridge tables: a run read a pin, the registry is missing,
/// and the index was never opened for writing since the upgrade. Judging the
/// pin refuses the view.
#[test]
fn a_pin_read_with_no_registry_refuses_without_the_bridge_tables() {
    let dir = tempfile::tempdir().unwrap();
    let stores = Stores::under(dir.path());
    let job = "20260101-000000-000000041";
    std::fs::create_dir_all(stores.jobs.join(job)).unwrap();
    std::fs::write(stores.jobs.join(job).join("tenant"), "default").unwrap();
    std::fs::write(
        stores.jobs.join(job).join("recipe.json"),
        serde_json::json!({
            "resolved_handles": { "datasets": [{ "manifest_sha256": h('1') }] },
        })
        .to_string(),
    )
    .unwrap();
    {
        // An index as an older binary wrote it: no bridge tables.
        let conn = rusqlite::Connection::open(&stores.lineage).unwrap();
        conn.execute_batch(
            "CREATE TABLE runs (job_id TEXT PRIMARY KEY, recipe TEXT NOT NULL,
                config_fingerprint TEXT, git_sha TEXT, started_unix INTEGER, ended_unix INTEGER,
                outcome TEXT, host TEXT, gpu_name TEXT, ram_gib INTEGER, vram_mib INTEGER,
                tenant TEXT NOT NULL DEFAULT '', experiment TEXT, args_json TEXT);
             CREATE TABLE artifacts (job_id TEXT NOT NULL, stage_idx INTEGER NOT NULL,
                stage_name TEXT NOT NULL, content_hash TEXT NOT NULL, kind TEXT NOT NULL,
                schema_ver INTEGER NOT NULL, sidecar_path TEXT, produced_unix INTEGER,
                reused INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (job_id, stage_idx));
             CREATE TABLE lineage_edges (job_id TEXT NOT NULL, to_idx INTEGER NOT NULL,
                input_hash TEXT NOT NULL, output_hash TEXT NOT NULL,
                PRIMARY KEY (job_id, to_idx, input_hash));",
        )
        .unwrap();
    }
    let Ok(Some(db)) = LineageDb::open_read_only_at(&stores.lineage) else {
        // An index this old is refused outright: refused either way.
        return;
    };
    let b = ExportBoundary::open(&db, &stores).unwrap();
    let error = b
        .allows(Subject::Job(job))
        .expect_err("the pin cannot be judged");
    assert_eq!(error.to_string(), EXPORT_REFUSED);
}

/// An artifact this host holds only as cache hits is still traced.
#[test]
fn an_artifact_held_only_as_cache_hits_is_traced() {
    let w = World::new();
    w.run("job-hit", "research/dev");
    w.art("job-hit", 0, &h('a'));
    w.db.mark_artifact_reused("job-hit", 0, true).unwrap();
    match w.boundary().trace(&h('a')).unwrap() {
        Found::Shown(view) => assert_eq!(view.chain[0].artifact.content_hash, h('a')),
        other => panic!("{other:?}"),
    }
}

/// The redaction replaces a withheld identifier inside a longer string, keys
/// included, in place: the rest of the document, its key order and its
/// other strings are what the view wrote.
#[test]
fn redaction_replaces_identifiers_inside_strings_and_keeps_the_document() {
    let w = open_world();
    let job = "20260101-000000-000000777";
    w.run(job, "clinical/prod");
    let ward = w.record("ward", &h('9'), Some(r#"{"clinical":true}"#));
    let path = ward.source_path.display().to_string();
    let b = w.boundary();
    let json = serde_json::json!({
        "zeta": format!("after:{job}"),
        "alpha": format!("waits for job {job} (running)"),
        "args": { "extra": format!("--data={path}"), "keep": "train" },
        "mix": { path.clone(): 1.0, "open": 2.0 },
        "hold": "behind 3 higher-priority node(s)",
        "model": format!("sha256:{}", h('a')),
    })
    .to_string();
    // A compact document, written in this key order (not sorted).
    let ordered = json.replacen("{\"alpha\"", "{\"zz\":1,\"alpha\"", 1);
    let out = b.redact_json_text(&ordered).unwrap();
    assert!(!out.contains(job), "{out}");
    assert!(!out.contains(&path), "{out}");
    assert!(out.contains("\"after:[withheld]\""), "{out}");
    assert!(out.contains("waits for job [withheld] (running)"), "{out}");
    assert!(out.contains("--data=[withheld]"), "{out}");
    assert!(out.contains("\"open\":2.0"), "{out}");
    assert!(out.contains("\"keep\":\"train\""), "{out}");
    assert!(out.contains("behind higher-priority work"), "{out}");
    assert!(out.contains(&h('a')), "an open hash stays: {out}");
    assert!(
        out.starts_with("{\"zz\":1,\"alpha\""),
        "key order kept: {out}"
    );
    // A pretty document stays pretty; an untouched one is returned as is.
    let pretty = serde_json::to_string_pretty(&serde_json::json!({ "j": job })).unwrap();
    assert!(
        b.redact_json_text(&pretty)
            .unwrap()
            .contains("\n  \"j\": \"[withheld]\"")
    );
    let untouched = "{\"b\":1,\"a\":\"fine\"}";
    assert_eq!(b.redact_json_text(untouched).unwrap(), untouched);
    // A JSON pointer spells the path with `~1`.
    let pointer = format!("$/mix/{}", path.replace('/', "~1"));
    assert_eq!(b.scrub(&pointer).unwrap(), WITHHELD);
}

/// A rendered view prints a 12-character prefix of a hash no other part of
/// the request judged: the scrub finds the hash it begins in the stores.
#[test]
fn scrub_replaces_the_prefix_of_a_hash_no_view_judged() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    let b = w.boundary();
    let text = format!("champion {} and {}", &h('c')[..12], &h('a')[..12]);
    let scrubbed = b.scrub(&text).unwrap();
    assert_eq!(
        scrubbed,
        format!("champion {WITHHELD} and {}", &h('a')[..12])
    );
}

/// The launch custody: a restricted tenant, a marker, or a read of
/// restricted data makes a launch Restricted.
#[test]
fn launch_class_follows_tenant_markers_and_reads() {
    use blut_types::trust::DataClass;
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    let open = crate::tenant::Tenant::parse("research/dev").unwrap();
    let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
    let args = serde_json::json!({ "lr": 1 });
    assert_eq!(
        b.launch_class(&open, &args, None).unwrap(),
        DataClass::Internal
    );
    assert_eq!(
        b.launch_class(&clinical, &args, None).unwrap(),
        DataClass::Restricted
    );
    let reads = serde_json::json!({ "data": format!("x={}", ward.source_path.display()) });
    assert_eq!(
        b.launch_class(&open, &args, Some(&reads)).unwrap(),
        DataClass::Restricted
    );
}

// ── sidecars, SLA and dispatch ─────────────────────────────────────────

/// An SLA breach names its job id and tenant, and notify may post it off
/// the box. Its class came from the run's tenant only: a research run that
/// read a clinical record, or whose launch was recorded Restricted, breached
/// as Internal.
#[test]
fn an_sla_breach_is_judged_by_the_boundary_and_the_recorded_custody() {
    use blut_types::trust::DataClass;
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let started = |job: &str, tenant: &str| {
        w.db.record_run(&RunRow {
            job_id: job.into(),
            recipe: "r".into(),
            tenant: tenant.into(),
            started_unix: Some(1),
            ..Default::default()
        })
        .unwrap();
    };
    let path_read =
        |path: &std::path::Path| RunRead::new(ReadKind::Path, path.display().to_string());
    let open = "20260101-000000-000000041";
    let tainted = "20260101-000000-000000042";
    let recorded = "20260101-000000-000000043";
    let clinical = "20260101-000000-000000044";
    for job in [open, tainted, recorded] {
        started(job, "research/dev");
    }
    started(clinical, "clinical/prod");
    for job in [open, recorded, clinical] {
        w.db.record_run_scan(job, false, &[]).unwrap();
    }
    w.db.record_run_scan(tainted, false, &[path_read(&ward.source_path)])
        .unwrap();
    // `recorded`'s launch was judged Restricted; its directory says so, and
    // the boundary withholds it for that too (J3).
    w.job_dir(recorded, Some("research/dev"), None);
    std::fs::write(
        w.stores
            .jobs
            .join(recorded)
            .join(blut_types::trust::CUSTODY_MARKER),
        "restricted",
    )
    .unwrap();
    // `legacy` was launched before the marker cutover and records no
    // custody: the boundary allows it, but nothing judged it yet.
    let legacy = "20260101-000000-000000045";
    started(legacy, "research/dev");
    w.db.record_run_scan(legacy, false, &[]).unwrap();
    w.job_dir(legacy, Some("research/dev"), None);
    assert!(w.clean(open) && w.clean(legacy) && !w.clean(tainted) && !w.clean(recorded));
    let class = |stores: Option<&Stores>| {
        let mut breaches: Vec<crate::sla::SlaBreach> = [open, tainted, recorded, clinical, legacy]
            .into_iter()
            .map(|job| crate::sla::SlaBreach {
                rule: "cap".into(),
                kind: crate::sla::SlaKind::MaxRuntime,
                job_id: job.into(),
                tenant: "research/dev".into(),
                data_class: DataClass::Internal,
                observed_secs: 2,
                limit_secs: 1,
                summary: format!("max_runtime breach on job {job}"),
                detected_unix: 10,
            })
            .collect();
        crate::sla::judge_breaches(&w.db, stores, &mut breaches);
        breaches
            .into_iter()
            .map(|b| (b.job_id, b.data_class))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        class(Some(&w.stores)),
        [
            (open.to_string(), DataClass::Internal),
            (tainted.to_string(), DataClass::Restricted),
            (recorded.to_string(), DataClass::Restricted),
            (clinical.to_string(), DataClass::Restricted),
            (legacy.to_string(), DataClass::Restricted),
        ]
    );
    // No stores to judge by: every breach stays on the box.
    assert!(class(None).iter().all(|(_, c)| *c == DataClass::Restricted));
    // Once the engine judged the legacy job, its breach may leave.
    let b = w.boundary();
    assert_eq!(
        b.record_legacy_custody(legacy).unwrap(),
        Some(DataClass::Internal)
    );
    drop(b);
    assert!(
        class(Some(&w.stores))
            .iter()
            .any(|(job, c)| job == legacy && *c == DataClass::Internal)
    );
}

/// A job launched before the marker cutover records no custody, and the
/// sidecars read that as Internal whatever the job read: a research run of
/// 2026-12-15 that read a clinical record by path was posted, mirrored and
/// scraped. The engine now judges each such job as an export of its job and
/// writes the verdict; until then the sidecars keep it on the box.
#[test]
fn a_legacy_job_without_a_custody_marker_is_judged_and_recorded() {
    use blut_types::trust::{CUSTODY_MARKER, DataClass, JobCustody, MarkerRead};
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let open = "20261215-000000-000000001";
    let tainted = "20261215-000000-000000002";
    let marked = "20261215-000000-000000003";
    let new = "20261223-000000-000000004";
    w.run(open, "research/dev");
    w.run_reading(
        tainted,
        "research/dev",
        &[RunRead::new(
            ReadKind::Path,
            ward.source_path.display().to_string(),
        )],
    );
    w.run(marked, "research/dev");
    w.run(new, "research/dev");
    for job in [open, tainted, marked, new] {
        w.job_dir(job, Some("research/dev"), None);
    }
    std::fs::write(w.stores.jobs.join(marked).join(CUSTODY_MARKER), "internal").unwrap();
    let sidecar = |job: &str| {
        let dir = w.stores.jobs.join(job);
        let read = |name: &str| std::fs::read_to_string(dir.join(name));
        let (tenant, custody) = (read("tenant"), read(CUSTODY_MARKER));
        JobCustody::of_markers(job, MarkerRead::of(&tenant), MarkerRead::of(&custody))
            .allows_off_box()
    };
    // Before the engine judged them, the sidecars keep both legacy jobs here.
    assert!(!sidecar(open) && !sidecar(tainted));
    let done = record_legacy_custody(&w.stores).unwrap();
    assert_eq!((done.judged, done.restricted), (2, 1));
    let marker = |job: &str| std::fs::read_to_string(w.stores.jobs.join(job).join(CUSTODY_MARKER));
    assert_eq!(marker(open).unwrap(), "internal");
    assert_eq!(marker(tainted).unwrap(), "restricted");
    // Open legacy data still leaves; the tainted job does not.
    assert!(sidecar(open) && !sidecar(tainted));
    // A recorded marker is never rewritten, and a job minted from the
    // cutover on is not legacy: it stays as its launch left it.
    assert_eq!(marker(marked).unwrap(), "internal");
    assert!(marker(new).is_err());
    assert_eq!(w.boundary().record_legacy_custody(open).unwrap(), None);
    assert_eq!(
        record_legacy_custody(&w.stores).unwrap(),
        LegacyCustody::default()
    );
    // A recorded custody is only ever made stricter.
    let dir = w.stores.jobs.join(open);
    assert!(!crate::jobs::record_custody_at(&dir, DataClass::Public).unwrap());
    assert_eq!(marker(open).unwrap(), "internal");
    assert!(crate::jobs::record_custody_at(&dir, DataClass::Restricted).unwrap());
    assert_eq!(marker(open).unwrap(), "restricted");
    assert!(!crate::jobs::record_custody_at(&dir, DataClass::Internal).unwrap());
    assert_eq!(marker(open).unwrap(), "restricted");
}

/// Every path that mints a job writes both job markers before its run
/// starts, through one function: hpo and k8s wrote the tenant only, and
/// the sidecars read a missing custody marker as Internal. A new path that
/// mints a job fails here until it is listed with the call that writes its
/// markers.
#[test]
fn every_path_that_mints_a_job_writes_both_markers() {
    // Each file that mints a job id, and the call through which the job's
    // markers are written: itself, or the recipe launch it hands the id to.
    const MINTERS: &[(&str, &str)] = &[
        ("src/cli/recipe/launch.rs", "persist_launch_records("),
        ("src/cli/hpo.rs", "jobs::write_launch_markers("),
        ("src/cli/k8s_run.rs", "jobs::write_launch_markers("),
        ("src/exp/driver/run.rs", "launch_trial_plan("),
        ("src/exp/preflight/smoke.rs", "launch_preflight_plan("),
    ];
    fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("src"), &mut files);
    let calls = |text: &str, call: &str| {
        text.lines()
            .filter(|l| !l.trim_start().starts_with("//") && l.contains(call) && !l.contains("fn "))
            .count()
    };
    let mut minters = Vec::new();
    let mut problems = Vec::new();
    for file in &files {
        let rel = file.strip_prefix(root).unwrap().display().to_string();
        if rel.contains("test") {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap();
        if calls(&text, "new_job_id()") > 0 {
            minters.push(rel.clone());
        }
        // Only the one writer writes a marker on its own.
        if rel != "src/jobs.rs"
            && (calls(&text, "write_tenant(") > 0 || calls(&text, "write_custody(") > 0)
        {
            problems.push(format!("{rel} writes one job marker without the other"));
        }
        // A run starts only where both markers were written first.
        if rel != "src/run_record.rs" && calls(&text, "run_record::start_run(") > 0 {
            let first = |call: &str| text.lines().position(|l| l.contains(call));
            match (
                first("jobs::write_launch_markers("),
                first("run_record::start_run("),
            ) {
                (Some(markers), Some(start)) if markers < start => {}
                _ => problems.push(format!("{rel} starts a run before writing its markers")),
            }
        }
    }
    minters.sort();
    let mut listed: Vec<String> = MINTERS.iter().map(|(f, _)| f.to_string()).collect();
    listed.sort();
    assert_eq!(
        minters, listed,
        "list each file that mints a job in MINTERS"
    );
    for (file, route) in MINTERS {
        let text = std::fs::read_to_string(root.join(file)).unwrap();
        if calls(&text, route) == 0 {
            problems.push(format!("{file} no longer calls {route}"));
        }
    }
    // The recipe launch writes both, before its run starts.
    let recipe = std::fs::read_to_string(root.join("src/cli/recipe.rs")).unwrap();
    let body = recipe
        .split("fn persist_launch_records(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .unwrap_or_default();
    match (
        body.find("jobs::write_launch_markers("),
        body.find("run_record::start_run("),
    ) {
        (Some(markers), Some(start)) if markers < start => {}
        _ => problems.push("persist_launch_records does not write both markers first".into()),
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

// ── argument scanning (E2, E5, E9) ────────────────────────────────────

/// A path may hold a space or a delimiter, and arguments write paths in
/// many ways: each names the clinical record as a read, in a scanned run
/// and in a launch. A path beside it in the same folder stays open.
#[test]
fn a_path_with_spaces_or_delimiters_is_a_read_however_it_is_written() {
    let w = World::new();
    let ward_dir = w.root().join("EEG Exports").join("Patient (001)=a:b");
    let ward = w.record_at(
        "ward",
        &h('5'),
        &ward_dir.join("rec 1.edf"),
        Some(r#"{"clinical":true}"#),
    );
    w.record_at("open", &h('6'), &ward_dir.join("open.edf"), None);
    let path = ward.source_path.display().to_string();
    let url = format!("file://{}", path.replace(' ', "%20"));
    let shapes = [
        serde_json::json!({ "data": path }),
        serde_json::json!({ "extra": format!("--data={path}") }),
        serde_json::json!({ "extra": format!("--data={path} --epochs 3") }),
        serde_json::json!({ "cmd": format!("train in:{path}") }),
        serde_json::json!({ "cmd": format!("load({path})") }),
        serde_json::json!({ "data": format!("/{path}") }),
        serde_json::json!({ "data": format!("file://{path}") }),
        serde_json::json!({ "data": url }),
        serde_json::json!({ "data": format!("file://localhost{path}") }),
        serde_json::json!(["train", format!("-i{path}")]),
        serde_json::json!({ "argv": format!("@{path}") }),
        serde_json::json!({ "dir": ward_dir.display().to_string() }),
        serde_json::json!({ "dir": format!("{} --x", ward_dir.display()) }),
    ];
    for (k, args) in shapes.into_iter().enumerate() {
        let job = format!("20270101-000000-0000002{k:02}");
        w.job_dir(&job, Some("research/dev"), Some(args.clone()));
        assert!(!w.clean(&job), "{args}");
        assert!(w.boundary().launch_restricted(&args).unwrap(), "{args}");
    }
    let open = ward_dir.join("open.edf").display().to_string();
    for (k, args) in [
        serde_json::json!({ "data": open }),
        serde_json::json!({ "extra": format!("--data={open} --epochs 3") }),
        serde_json::json!({ "data": format!("file://{open}") }),
        serde_json::json!({ "url": "https://host/EEG Exports/a" }),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(!w.boundary().launch_restricted(&args).unwrap(), "{args}");
        let job = format!("20270101-000000-0000003{k:02}");
        w.job_dir(&job, Some("research/dev"), Some(args.clone()));
        assert!(w.clean(&job), "{args}");
    }
}

/// A relative path names a file in the folder the run was launched from
/// (recorded in its provenance), `~/` one in its home; with neither known,
/// a relative path of two or more components is judged by the records it
/// ends. A bare file name of an unknown folder is not judged.
#[test]
fn a_relative_or_home_path_is_a_read() {
    let w = World::new();
    let site = w.root().join("site");
    let ward_dir = site.join("ward");
    w.record_at(
        "ward",
        &h('5'),
        &ward_dir.join("rec2.edf"),
        Some(r#"{"clinical":true}"#),
    );
    let launched = |job: &str, args: serde_json::Value, cwd: Option<&std::path::Path>| {
        w.job_dir(job, Some("research/dev"), Some(args));
        if let Some(cwd) = cwd {
            std::fs::write(
                w.stores.jobs.join(job).join("provenance.json"),
                serde_json::json!({
                    "blut_build": "t",
                    "started_unix": 1,
                    "cwd": cwd,
                    "home": cwd,
                })
                .to_string(),
            )
            .unwrap();
        }
    };
    let (site, ward_dir) = (site.as_path(), ward_dir.as_path());
    let cases: [(serde_json::Value, Option<&std::path::Path>, bool); 9] = [
        (
            serde_json::json!({ "data": "ward/rec2.edf" }),
            Some(site),
            false,
        ),
        (
            serde_json::json!({ "data": "./ward/rec2.edf" }),
            Some(site),
            false,
        ),
        (
            serde_json::json!({ "x": "--data=../ward/rec2.edf" }),
            Some(ward_dir),
            false,
        ),
        (
            serde_json::json!({ "data": "rec2.edf" }),
            Some(ward_dir),
            false,
        ),
        (
            serde_json::json!({ "data": "~/ward/rec2.edf" }),
            Some(site),
            false,
        ),
        (serde_json::json!({ "data": "ward/rec2.edf" }), None, false),
        (
            serde_json::json!({ "data": "./site/ward/rec2.edf" }),
            None,
            false,
        ),
        // Open: another file, and a bare name with no folder to resolve it.
        (
            serde_json::json!({ "data": "ward/rec3.edf" }),
            Some(site),
            true,
        ),
        (serde_json::json!({ "data": "rec2.edf" }), None, true),
    ];
    for (k, (args, cwd, clean)) in cases.into_iter().enumerate() {
        let job = format!("20270101-000000-0000004{k:02}");
        launched(&job, args.clone(), cwd);
        assert_eq!(w.clean(&job), clean, "{args} from {cwd:?}");
    }
    // A launch resolves against this process's folder.
    let here = std::env::current_dir().unwrap();
    let probe = here.join("eb2-relative-probe").join("ward");
    w.record_at(
        "probe",
        &h('7'),
        &probe.join("rec.edf"),
        Some(r#"{"clinical":true}"#),
    );
    let b = w.boundary();
    for args in [
        serde_json::json!({ "data": "eb2-relative-probe/ward/rec.edf" }),
        serde_json::json!({ "data": "./eb2-relative-probe/ward/rec.edf" }),
        serde_json::json!({ "x": "--data=eb2-relative-probe/ward/rec.edf" }),
    ] {
        assert!(b.launch_restricted(&args).unwrap(), "{args}");
    }
    assert!(
        !b.launch_restricted(&serde_json::json!({ "data": "eb2-relative-probe/ward/x.edf" }))
            .unwrap()
    );
}

/// A launch's registry handles are judged by what they resolve to in its
/// tenant; one that names nothing is unknown, so restricted.
#[test]
fn a_launch_judges_what_its_registry_handles_resolve_to() {
    let w = open_world();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let open = w.record("open", &h('6'), None);
    w.bind("default", "ward", "v1", &ward);
    w.bind("default", "open", "v1", &open);
    w.bind("research/dev", "open", "v2", &open);
    // A model pointer to bytes a clinical run produced, and one to open bytes.
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    let models = crate::model_registry::open_at(&w.stores.models).unwrap();
    for (alias, hash) in [("champion", h('c')), ("open", h('b'))] {
        models
            .execute(
                "INSERT INTO model_pointers (tenant, name, alias, model_hash, updated_at)
                 VALUES ('default', 'm', ?1, ?2, 1)",
                rusqlite::params![alias, hash],
            )
            .unwrap();
    }
    let b = w.boundary();
    let restricted = |handle: &str| {
        b.launch_restricted(&serde_json::json!({ "data": handle }))
            .unwrap()
    };
    assert!(restricted("dataset://ward@v1"));
    assert!(!restricted("dataset://open@v1"));
    assert!(restricted("dataset://open@v2"), "bound in another tenant");
    assert!(restricted("dataset://nope@v1"), "names nothing");
    assert!(restricted("model://m@champion"));
    assert!(restricted("model-path://m@champion"));
    assert!(!restricted("model://m@open"));
    assert!(restricted("model://m@gone"));
    let dev = crate::tenant::Tenant::parse("research/dev").unwrap();
    assert!(
        !b.launch_restricted_in(&dev, &serde_json::json!({ "d": "dataset://open@v2" }))
            .unwrap()
    );
}

/// The argument marker rule is the registry's metadata rule (E5): one
/// classifier, failing closed, at any depth.
#[test]
fn the_argument_marker_rule_is_the_registrys() {
    let mut wrong = Vec::new();
    for (args, marked) in [
        (serde_json::json!({ "clinical": true }), true),
        (serde_json::json!({ "x": { "Clinical": "yes" } }), true),
        (serde_json::json!({ "restricted": 1 }), true),
        (serde_json::json!({ "tenant": "clinical/ward" }), true),
        (serde_json::json!({ "tenant": "a/b/c" }), true),
        (serde_json::json!({ "tenant": 7 }), true),
        (
            serde_json::json!({ "data_class": ["internal", "clinical"] }),
            true,
        ),
        (
            serde_json::json!({ "access_class": { "level": "phi" } }),
            true,
        ),
        (serde_json::json!({ "classification": " PHI " }), true),
        (serde_json::json!({ "security_class": 3 }), true),
        (serde_json::json!({ "data_class": true }), true),
        // A null marker cannot say "not restricted" (R6).
        (serde_json::json!({ "clinical": null }), true),
        (serde_json::json!({ "restricted": null }), true),
        (serde_json::json!({ "tenant": null }), true),
        (
            serde_json::json!({ "classification": ["cat", "clinical"] }),
            true,
        ),
        (
            serde_json::json!({ "classification": { "clinical": true } }),
            true,
        ),
        (serde_json::json!({ "restricted": false }), false),
        (serde_json::json!({ "tenant": "research/dev" }), false),
        (serde_json::json!({ "data_class": null }), false),
        (serde_json::json!({ "classification": "internal" }), false),
        (
            serde_json::json!({ "task": "classification", "lr": 1 }),
            false,
        ),
        // `classification` that is not a word is an ML setting (R8).
        (serde_json::json!({ "classification": true }), false),
        (
            serde_json::json!({ "heads": { "classification": { "n_classes": 3 } } }),
            false,
        ),
        (
            serde_json::json!({ "classification": ["cat", "dog"] }),
            false,
        ),
    ] {
        let metadata = args.to_string();
        if args_marked(&args) != marked
            || crate::dataset_registry::metadata_restricted(Some(&metadata)) != marked
        {
            wrong.push(format!("{args} should be marked: {marked}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    let w = World::new();
    let job = "20270101-000000-000000501";
    w.job_dir(
        job,
        Some("research/dev"),
        Some(serde_json::json!({ "src": { "clinical": "yes" } })),
    );
    assert!(!w.clean(job), "J2");
}

/// Arguments with more distinct reads than a scan records are unknown:
/// restricted at launch, never clean in a run. Below the bound, a long list
/// of open files is judged file by file (R8).
#[test]
fn arguments_past_the_scan_bound_are_unknown() {
    let w = World::new();
    let open: Vec<String> = (0..70_000).map(|i| format!("/srv/f{i}.edf")).collect();
    let open = serde_json::json!({ "files": open, "again": vec!["/srv/f1.edf"; 100_000] });
    assert!(!w.boundary().launch_restricted(&open).unwrap());
    let listed = "20270101-000000-000000600";
    w.job_dir(listed, Some("research/dev"), Some(open));
    assert!(w.clean(listed));
    let many: Vec<String> = (0..300_000).map(|i| format!("/srv/f{i}.edf")).collect();
    let args = serde_json::json!({ "files": many });
    assert!(
        crate::lineage_db::bridge::reads_in_args(
            &args,
            &crate::lineage_db::bridge::PathBase::default()
        )
        .is_none()
    );
    assert!(w.boundary().launch_restricted(&args).unwrap());
    let job = "20270101-000000-000000601";
    w.job_dir(job, Some("research/dev"), Some(args));
    assert!(!w.clean(job));
}

/// The launch custody of a plan judges every argument its stages are given
/// and its marker records (E10): a restricted read only in a node, only in
/// a map template, only in the marker's resolved handles, is Restricted.
#[test]
fn launch_class_judges_node_template_and_handle_args() {
    use blut_types::trust::DataClass;
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    let open = crate::tenant::Tenant::parse("research/dev").unwrap();
    let read = serde_json::json!({ "data": ward.source_path });
    for (args, source) in [
        (
            serde_json::json!([{ "lr": 1 }, read.clone()]),
            serde_json::json!({}),
        ),
        (
            serde_json::json!([{ "lr": 1 }, { "nested": [read.clone()] }]),
            serde_json::json!({}),
        ),
        (
            serde_json::json!([{ "lr": 1 }]),
            serde_json::json!({ "resolved_handles": { "datasets": [{
                "tenant": "research/dev", "name": "ward", "version": "v1",
                "manifest_sha256": h('5'), "source_path": "/elsewhere/x.jsonl",
                "clinical": false,
            }]}}),
        ),
    ] {
        assert_eq!(
            b.launch_class(&open, &args, Some(&source)).unwrap(),
            DataClass::Restricted,
            "{args} {source}"
        );
    }
    assert_eq!(
        b.launch_class(
            &open,
            &serde_json::json!([{ "lr": 1 }]),
            Some(&serde_json::json!({}))
        )
        .unwrap(),
        DataClass::Internal
    );
}

/// R1: what an older scan recorded may be short (P3: it cut
/// `<root>/EEG Exports/rec 1.edf` at its space), so it is not trusted: a
/// run it scanned is scanned again from its job directory, and with its
/// directory gone (minted before the cutover) judged by its recorded
/// arguments with the older scan's reads besides.
#[test]
fn reads_an_older_scan_recorded_are_not_trusted() {
    let w = World::new();
    let path = w.root().join("EEG Exports").join("rec 1.edf");
    w.record_at("ward", &h('5'), &path, Some(r#"{"clinical":true}"#));
    let indexed = |job: &str, args: Option<serde_json::Value>, reads: &[RunRead], version| {
        w.db.record_run(&RunRow {
            job_id: job.into(),
            recipe: "r".into(),
            tenant: "research/dev".into(),
            args_json: args.map(|a| a.to_string()),
            ..Default::default()
        })
        .unwrap();
        w.db.record_run_scan_as(job, false, reads, version).unwrap();
    };
    let cut = RunRead::new(ReadKind::Path, w.root().join("EEG").display().to_string());
    let job = "20270101-000000-000000701";
    w.job_dir(
        job,
        Some("research/dev"),
        Some(serde_json::json!({ "data": path })),
    );
    indexed(job, None, std::slice::from_ref(&cut), 1);
    assert!(!w.clean(job), "the directory is scanned again");
    // Directory gone: the older scan's reads still count, beside the
    // arguments the index recorded.
    let whole = RunRead::new(ReadKind::Path, path.display().to_string());
    let gone = "20261201-000000-000000702";
    indexed(gone, Some(serde_json::json!({ "lr": 1 })), &[whole], 1);
    assert!(!w.clean(gone));
    let gone_open = "20261201-000000-000000703";
    indexed(gone_open, Some(serde_json::json!({ "lr": 1 })), &[cut], 1);
    assert!(w.clean(gone_open), "an open legacy run stays exportable");
    let unknown = "20261201-000000-000000704";
    indexed(unknown, None, &[], 1);
    assert!(
        !w.clean(unknown),
        "no arguments recorded: its reads are unknown"
    );
}

/// R1: an artifact file list an older scan recorded may be short (a symlink
/// left out), so it is unknown (D2 while the registry withholds bytes no
/// known list accounts for) until the current scan records it again; its
/// files still count as files the artifact holds.
#[test]
fn a_file_list_an_older_scan_recorded_is_unknown() {
    let w = World::new();
    w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let open_file = [FileDigestRow::new("f0", h('6'))];
    w.run("job-b", "research/dev");
    w.db.record_artifact(&ArtifactRow {
        job_id: "job-b".into(),
        stage_idx: 0,
        stage_name: "s".into(),
        content_hash: h('b'),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(1),
    })
    .unwrap();
    w.db.record_artifact_digests_as(&h('b'), &open_file, 1)
        .unwrap();
    assert!(!w.shows(&h('b')), "an older scan's list is unknown");
    w.db.record_artifact_digests(&h('b'), &open_file).unwrap();
    assert!(w.shows(&h('b')), "the current scan's list is trusted");
    // A file an older scan recorded is still held by the artifact.
    w.run("job-c", "research/dev");
    w.db.record_artifact(&ArtifactRow {
        job_id: "job-c".into(),
        stage_idx: 0,
        stage_name: "s".into(),
        content_hash: h('c'),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(1),
    })
    .unwrap();
    w.db.record_artifact_digests_as(&h('c'), &[FileDigestRow::new("f0", h('5'))], 1)
        .unwrap();
    w.db.record_artifact_digests(&h('c'), &[]).unwrap();
    assert!(!w.shows(&h('c')), "its clinical file still counts");
}

/// R3: a relative folder holding a restricted record is a read of it. With
/// the launch folder unknown, by the records that hold it as whole
/// components (P1); with it known, whatever the value's shape (P2): `.`
/// from inside the record's folder, `..` from below it, its bare name from
/// its parent, `~` with home there. An open folder, an open bare name and a
/// bare name of an unknown folder stay open.
#[test]
fn a_relative_folder_holding_a_restricted_record_is_a_read() {
    let w = World::new();
    let site = w.root().join("site");
    let ward = site.join("ward");
    let below = ward.join("below");
    let open_dir = site.join("open");
    std::fs::create_dir_all(&below).unwrap();
    std::fs::create_dir_all(&open_dir).unwrap();
    w.record_at(
        "ward",
        &h('5'),
        &ward.join("rec2.edf"),
        Some(r#"{"clinical":true}"#),
    );
    w.record_at("open", &h('6'), &open_dir.join("a.edf"), None);
    let (site, ward, below, open_dir) = (
        site.as_path(),
        ward.as_path(),
        below.as_path(),
        open_dir.as_path(),
    );
    let cases: [(serde_json::Value, Option<&std::path::Path>, bool); 15] = [
        (serde_json::json!({ "data_dir": "site/ward" }), None, false),
        (
            serde_json::json!({ "data_dir": "./site/ward/" }),
            None,
            false,
        ),
        (
            serde_json::json!({ "x": "--dir=../site/ward" }),
            None,
            false,
        ),
        (serde_json::json!({ "data_dir": "." }), Some(ward), false),
        (serde_json::json!({ "data_dir": "./" }), Some(ward), false),
        (serde_json::json!({ "data_dir": ".." }), Some(below), false),
        (serde_json::json!({ "data_dir": "ward" }), Some(site), false),
        (serde_json::json!({ "x": "--dir=ward" }), Some(site), false),
        (serde_json::json!({ "data_dir": "~" }), Some(ward), false),
        // Open.
        (serde_json::json!({ "data_dir": "site/open" }), None, true),
        (serde_json::json!({ "data_dir": "open" }), Some(site), true),
        (serde_json::json!({ "data_dir": "." }), Some(open_dir), true),
        (serde_json::json!({ "data_dir": "ward" }), None, true),
        (
            serde_json::json!({ "optimizer": "adam", "lr": "1e-3", "device": "cuda:0" }),
            Some(site),
            true,
        ),
        (serde_json::json!({ "data_dir": "~" }), Some(open_dir), true),
    ];
    let mut wrong = Vec::new();
    for (k, (args, cwd, clean)) in cases.into_iter().enumerate() {
        let job = format!("20270101-000000-0000008{k:02}");
        w.launched(&job, args.clone(), cwd);
        if w.clean(&job) != clean {
            wrong.push(format!("{args} from {cwd:?} should be clean: {clean}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // A launch resolves against this process's folder, or the folder it
    // runs in.
    let here = std::env::current_dir().unwrap();
    w.record_at(
        "probe",
        &h('7'),
        &here.join("eb2-folder-probe").join("ward").join("rec.edf"),
        Some(r#"{"clinical":true}"#),
    );
    let b = w.boundary();
    for args in [
        serde_json::json!({ "data_dir": "." }),
        serde_json::json!({ "data_dir": "./" }),
        serde_json::json!({ "data_dir": "eb2-folder-probe" }),
        serde_json::json!({ "data_dir": "eb2-folder-probe/" }),
        serde_json::json!({ "data_dir": "eb2-folder-probe/ward" }),
    ] {
        assert!(b.launch_restricted(&args).unwrap(), "{args}");
    }
    assert!(
        !b.launch_restricted(&serde_json::json!({ "data_dir": "eb2-folder-probe-open" }))
            .unwrap()
    );
    let default = crate::tenant::Tenant::default();
    let bare = serde_json::json!({ "data": "rec2.edf" });
    assert!(b.launch_restricted_in_dir(&default, &bare, ward).unwrap());
    assert!(!b.launch_restricted(&bare).unwrap());
    assert!(
        !b.launch_restricted_in_dir(&default, &bare, open_dir)
            .unwrap()
    );
}

/// R4: a relative path is judged against the launch folder and, of two or
/// more components, by the records that hold it wherever they are: a stage
/// runs in its own folder (a cookbook trainer's, a command node's `cwd`),
/// so the launch folder alone is not where it read. A command node's `cwd`
/// is a folder its relative paths name.
#[test]
fn a_relative_path_is_judged_where_a_stage_may_read_it() {
    let w = World::new();
    let ward = w.root().join("site").join("ward");
    let sub = ward.join("sub");
    w.record_at(
        "ward",
        &h('5'),
        &ward.join("rec2.edf"),
        Some(r#"{"clinical":true}"#),
    );
    let elsewhere = w.root().join("x").join("y").join("launch");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::create_dir_all(&sub).unwrap();
    let node =
        |argv: serde_json::Value| serde_json::json!({ "node": { "cwd": sub, "argv": argv } });
    let cases = [
        (serde_json::json!({ "data": "ward/rec2.edf" }), false),
        (node(serde_json::json!(["prog", "../rec2.edf"])), false),
        (node(serde_json::json!(["prog", "--in=.."])), false),
        (serde_json::json!({ "data": "ward/rec3.edf" }), true),
        (
            node(serde_json::json!(["prog", "../rec3.edf", "--in=."])),
            true,
        ),
    ];
    let mut wrong = Vec::new();
    for (k, (args, clean)) in cases.into_iter().enumerate() {
        let job = format!("20270101-000000-0000009{k:02}");
        w.launched(&job, args.clone(), Some(&elsewhere));
        if w.clean(&job) != clean {
            wrong.push(format!("{args} should be clean: {clean}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    let b = w.boundary();
    assert!(
        b.launch_restricted(&node(serde_json::json!(["prog", "../rec2.edf"])))
            .unwrap()
    );
    assert!(
        b.launch_restricted(&serde_json::json!({ "data": "./site/ward/rec2.edf" }))
            .unwrap(),
        "by the records that hold it, from any folder"
    );
}

/// R2: an export judges a run by everything its launch custody judged
/// (`launch-args.json`: each node's and map template's args, an HPO
/// trial's and its search space), not only by `args.json` (the recipe
/// args): a clinical read only a search space names, or a marker only a
/// node carries, withholds the run, with no custody marker.
#[test]
fn a_run_is_judged_by_what_its_launch_custody_judged() {
    use blut_types::trust::DataClass;
    let w = World::new();
    let ward = w.record("ward", &h('5'), Some(r#"{"clinical":true}"#));
    let tenant = crate::tenant::Tenant::parse("research/dev").unwrap();
    let launched = |job: &str, args: serde_json::Value| {
        w.job_dir(
            job,
            Some("research/dev"),
            Some(serde_json::json!({ "lr": 1 })),
        );
        let custody =
            LaunchCustody::judged_by(&w.boundary(), &tenant, args, serde_json::json!({})).unwrap();
        std::fs::write(
            w.stores.jobs.join(job).join(crate::jobs::LAUNCH_ARGS_FILE),
            custody.record().to_string(),
        )
        .unwrap();
        custody.class()
    };
    let space = serde_json::json!({ "dims": { "data": {
        "dist": "choice", "choices": [ward.source_path, "open"],
    } } });
    let searched = "20270101-000000-000001001";
    let class = launched(
        searched,
        serde_json::json!([{ "lr": 1 }, { "data": "open" }, space]),
    );
    assert_eq!(class, DataClass::Restricted);
    assert!(!w.clean(searched), "J4/J5: the search space is read");
    let marked = "20270101-000000-000001002";
    launched(
        marked,
        serde_json::json!([{ "lr": 1 }, { "cfg": { "clinical": true } }]),
    );
    assert!(!w.clean(marked), "J2: a node's marker");
    let open = "20270101-000000-000001003";
    assert_eq!(
        launched(open, serde_json::json!([{ "lr": 1 }, { "data": "open" }])),
        DataClass::Internal
    );
    assert!(w.clean(open));
}

/// J3: the launch custody a job directory records, when it records one, is
/// what the boundary judged at launch, and the sidecars obey it: a
/// Restricted one withholds the run, as does one that cannot be read; an
/// Internal one, or none, leaves the run to the other clauses.
#[test]
fn a_restricted_launch_custody_withholds_its_run() {
    let w = World::new();
    let open = "20270101-000000-000001101";
    w.job_dir(
        open,
        Some("research/dev"),
        Some(serde_json::json!({ "lr": 1 })),
    );
    assert!(w.clean(open));
    let marker = w
        .stores
        .jobs
        .join(open)
        .join(blut_types::trust::CUSTODY_MARKER);
    std::fs::write(&marker, "restricted\n").unwrap();
    assert!(!w.clean(open), "a Restricted custody marker");
    std::fs::write(&marker, "internal\n").unwrap();
    assert!(w.clean(open));
    std::fs::remove_file(&marker).unwrap();
    std::fs::create_dir(&marker).unwrap();
    assert!(!w.clean(open), "a custody marker that cannot be read");
}
