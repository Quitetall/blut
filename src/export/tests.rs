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
    for path in [n.ward.join("x.edf"), n.ward.clone(), n.all.clone()] {
        assert_eq!(
            b.scrub(&format!("read {} ok", path.display())).unwrap(),
            "read [withheld] ok",
            "{}",
            path.display()
        );
    }
    // A path inside the clinical directory that no record names runs to the
    // end of its argument: a file name may hold spaces.
    assert_eq!(
        b.scrub(&format!("read {} ok", n.ward.join("q.txt").display()))
            .unwrap(),
        "read [withheld]"
    );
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
            "read [withheld]"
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
        // A `classification` that is not a word marks, as every class key
        // does (E5, docs/EXPORT_BOUNDARY.md §3.3); a list of words does not.
        (serde_json::json!({ "classification": true }), true),
        (
            serde_json::json!({ "heads": { "classification": { "n_classes": 3 } } }),
            true,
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

/// A withheld record's path is replaced whole wherever it stands, spaces and
/// delimiters included, and a path inside a withheld directory with it, to
/// the end of its argument (E11): tokenizing at the first space found only
/// `<dir>/EEG`, and a child of a directory was cut at its first space.
#[test]
fn a_withheld_path_with_spaces_and_delimiters_is_replaced_whole() {
    let w = open_world();
    let file = w.record_at(
        "ward-file",
        &h('5'),
        &w.root().join("EEG Exports/Patient 001/rec (1).edf"),
        Some(r#"{"clinical":true}"#),
    );
    let dir = w.record_at(
        "ward-dir",
        &h('6'),
        &w.root().join("ICU Ward=7"),
        Some(r#"{"clinical":true}"#),
    );
    let icu = w.record_at(
        "icu-dir",
        &h('7'),
        &w.root().join("icu2"),
        Some(r#"{"clinical":true}"#),
    );
    let file = file.source_path.display().to_string();
    let dir = dir.source_path.display().to_string();
    let icu = icu.source_path.display().to_string();
    let b = w.boundary();
    let leaked = [
        "EEG Exports",
        "Patient",
        "001",
        "002",
        "rec (1)",
        "ICU Ward",
        "Ward=7",
        "icu2",
        "Jane",
        "Doe",
        "1999",
    ];
    for (text, shown) in [
        (format!("--data={file}"), "--data=[withheld]"),
        (
            format!("load ({file}), then stop"),
            "load ([withheld]), then stop",
        ),
        (
            format!("loading file://{file}"),
            "loading file://[withheld]",
        ),
        (format!("-i{file}"), "-i[withheld]"),
        (format!("x={file}."), "x=[withheld]."),
        (format!("in {dir}: 3 files"), "in [withheld]: 3 files"),
        // A child of a withheld directory, spaces and all.
        (
            format!("--data={dir}/Patient 002/rec.edf"),
            "--data=[withheld]",
        ),
        (
            format!("--data={icu}/Jane Doe 1999-01-01.edf --epochs 3"),
            "--data=[withheld] --epochs 3",
        ),
        (
            format!("--data={icu}//Jane Doe 1999.edf"),
            "--data=[withheld]",
        ),
        (
            format!("--data={icu}/./Jane Doe 1999.edf"),
            "--data=[withheld]",
        ),
        (
            format!("\"{icu}/Jane Doe (1999).edf\", then /open/x.edf"),
            "\"[withheld]\", then /open/x.edf",
        ),
    ] {
        let scrubbed = b.scrub(&text).unwrap();
        for word in leaked {
            assert!(!scrubbed.contains(word), "{text} -> {scrubbed}");
        }
        assert_eq!(scrubbed, shown, "{text}");
    }
    // As a JSON value, a key and a JSON pointer too.
    let mut value = serde_json::json!({
        "extra": format!("--data={file}"),
        "mix": { file.clone(): 1.0, "open": 2.0 },
    });
    b.redact(&mut value).unwrap();
    assert_eq!(
        value,
        serde_json::json!({ "extra": "--data=[withheld]", "mix": { "open": 2.0 } })
    );
    let pointer = format!("$/mix/{}", file.replace('/', "~1"));
    assert_eq!(b.scrub(&pointer).unwrap(), WITHHELD);
    // A sibling whose name only begins with the record's stays.
    let sibling = format!("--data={dir}2/x.edf");
    assert_eq!(b.scrub(&sibling).unwrap(), sibling);
}

/// A withheld record's path is replaced however it is written (E11):
/// percent-encoded, shell-escaped, with `//`, `/./` or `/x/..` in it. Only
/// the literal spelling was matched.
#[test]
fn a_withheld_path_is_replaced_however_it_is_written() {
    let w = open_world();
    let record = w.record_at(
        "ward-file",
        &h('5'),
        &w.root().join("EEG Exports/Patient 001/rec (1).edf"),
        Some(r#"{"clinical":true}"#),
    );
    let path = record.source_path.display().to_string();
    let root = w._dir.path().display().to_string();
    let encoded = path
        .replace(' ', "%20")
        .replace('(', "%28")
        .replace(')', "%29");
    let escaped = path
        .replace(' ', "\\ ")
        .replace('(', "\\(")
        .replace(')', "\\)");
    let b = w.boundary();
    for (text, shown) in [
        (format!("file://{encoded}"), WITHHELD.to_string()),
        (
            format!("--data=file://{encoded} --x"),
            "--data=file://[withheld] --x".into(),
        ),
        (format!("--data={escaped}"), "--data=[withheld]".into()),
        (
            format!("--data={}", path.replace("Patient 001/", "Patient 001/./")),
            "--data=[withheld]".into(),
        ),
        (
            format!("--data={}", path.replace("EEG Exports/", "EEG Exports//")),
            "--data=[withheld]".into(),
        ),
        (
            format!("--data={root}/open/../EEG Exports/Patient 001/rec (1).edf"),
            "--data=[withheld]".into(),
        ),
        (encoded.clone(), WITHHELD.into()),
    ] {
        assert_eq!(b.scrub(&text).unwrap(), shown, "{text}");
    }
    let mut value = serde_json::json!({ "url": format!("file://{encoded}"), encoded.clone(): 1 });
    b.redact(&mut value).unwrap();
    assert_eq!(value, serde_json::json!({ "url": WITHHELD }));
    // An open path written so stays as written.
    for open in [
        format!("file://{root}/open%20set/x.edf"),
        format!("{root}/open\\ set//x.edf"),
    ] {
        assert_eq!(b.scrub(&open).unwrap(), open);
    }
}

/// A record whose path holds `%20` literally (a downloaded file's name) is
/// found as written, and a path inside it too: text is read with `%20`
/// decoded, and so are the record's strings.
#[test]
fn a_record_path_holding_a_percent_escape_literally_is_found() {
    let w = open_world();
    let literal = w.record_at(
        "dl",
        &h('6'),
        &w.root().join("dl%20set"),
        Some(r#"{"clinical":true}"#),
    );
    let literal = literal.source_path.display().to_string();
    let b = w.boundary();
    for text in [
        format!("--data={literal}"),
        format!("--data={literal}/Jane Doe.edf"),
    ] {
        assert_eq!(b.scrub(&text).unwrap(), "--data=[withheld]", "{text}");
    }
}

/// A withheld record's name with a space is replaced in running text where
/// it stands as a word (G6): only a whole string matched before.
#[test]
fn a_withheld_name_with_spaces_is_replaced_where_it_stands() {
    let w = open_world();
    w.record("Ward 7 ICU", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    assert_eq!(
        b.scrub("trained on Ward 7 ICU.").unwrap(),
        "trained on [withheld]."
    );
    assert_eq!(
        b.scrub("Ward 7 ICU, then more").unwrap(),
        "[withheld], then more"
    );
    for open in ["trained on Ward 7 ICU2", "xWard 7 ICU", "Ward 7 ICU.edf"] {
        assert_eq!(b.scrub(open).unwrap(), open);
    }
}

/// A withheld job glued into a longer token by `-` (a Slurm job name, a
/// broker lease) is replaced (G6): job ids were split out only at `.` and
/// `_`.
#[test]
fn a_withheld_job_glued_into_a_longer_token_is_replaced() {
    let w = open_world();
    let job = "20260101-000000-000000009";
    w.run(job, "clinical/prod");
    let open = "20260101-000000-000000001";
    w.run(open, "research/dev");
    let b = w.boundary();
    for text in [
        format!("slurm job blut-{job}-0"),
        format!("lease l-{job} expired"),
        format!("log {job}.log"),
    ] {
        let scrubbed = b.scrub(&text).unwrap();
        assert!(!scrubbed.contains(job), "{text} -> {scrubbed}");
        assert!(scrubbed.contains(WITHHELD), "{text} -> {scrubbed}");
    }
    let shown = format!("slurm job blut-{open}-0, lease l-{open}");
    assert_eq!(b.scrub(&shown).unwrap(), shown);
}

/// A withheld hash with more hex glued on either side is replaced (G6): a
/// hex run longer than 64 characters was never judged.
#[test]
fn a_withheld_hash_with_more_hex_glued_on_is_replaced() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    let b = w.boundary();
    for text in [
        format!("ckpt {}00", h('c')),
        format!("ckpt 00{}", h('c')),
        format!("pair {}{}", h('a'), h('c')),
    ] {
        let scrubbed = b.scrub(&text).unwrap();
        assert!(!scrubbed.contains(&h('c')[..12]), "{text} -> {scrubbed}");
        assert!(scrubbed.contains(WITHHELD), "{text} -> {scrubbed}");
    }
    let shown = format!("ckpt {}00", h('a'));
    assert_eq!(b.scrub(&shown).unwrap(), shown);
}

/// The prefix of a withheld hash is replaced with more hex glued in front of
/// it, and a long run of hex costs one look-up, not one judgement per
/// window (G6): a prefix was judged only from the start of a run, and every
/// 64-character window of a longer run was judged as a hash.
#[test]
fn a_withheld_prefix_is_replaced_wherever_it_starts_in_a_run() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    let withheld = hx("c0ffee127777", 'c');
    w.art("job-clin", 0, &withheld);
    let b = w.boundary();
    for text in [
        "ckpt c0ffee127777",
        "ckpt c0ffee1200",
        "ckpt 00c0ffee127777",
        "ckpt 00c0ffee12777700",
        "ckpt C0FFEE127777",
    ] {
        let scrubbed = b.scrub(text).unwrap();
        assert_eq!(scrubbed, format!("ckpt {WITHHELD}"), "{text}");
    }
    // An open hash's prefix, glued so, stays; so does hex that begins no
    // known hash.
    for open in [
        format!("ckpt 00{}", &h('a')[..12]),
        "ckpt 00c0ffee1".to_string(),
        "ckpt 00c0ffee12777".to_string(),
        "commit 0123456789abcdef0123456789abcdef01234567".to_string(),
    ] {
        assert_eq!(b.scrub(&open).unwrap(), open);
    }
}

/// A long run of hex costs one look-up of the hashes it could hold, not a
/// judgement of each of its 64-character windows (G6): every window was
/// judged as a hash, each a run of the authorities' queries.
#[test]
fn a_long_run_of_hex_judges_only_the_hashes_it_could_hold() {
    let w = open_world();
    w.run("job-clin", "clinical/prod");
    let withheld = hx("c0ffee127777", 'c');
    w.art("job-clin", 0, &withheld);
    let b = w.boundary();
    let blob: String = (0..4096u32)
        .map(|i| char::from_digit((i * 7 + i / 16) % 16, 16).unwrap())
        .collect();
    let before = b.memo.borrow().hashes.len();
    assert_eq!(b.scrub(&blob).unwrap(), blob);
    let judged = b.memo.borrow().hashes.len() - before;
    assert!(judged <= 8, "{judged} hashes judged");
    let glued = format!("{blob}{withheld}{blob}");
    assert_eq!(b.scrub(&glued).unwrap(), WITHHELD);
}

/// A record an export may show keeps the names it shares with a withheld
/// one, its base name and a source id both declare (G15): any string a
/// withheld record shared was withheld, so `tuh@v3` exported as
/// `[withheld]@v3`.
#[test]
fn an_open_record_keeps_the_names_it_shares_with_a_withheld_one() {
    let w = open_world();
    let sources = r#""sources":[{"id":"tuh-eeg","licence":"CC-BY-4.0"}]"#;
    w.record(
        "tuh@v1",
        &h('5'),
        Some(format!(r#"{{"restricted":true,{sources}}}"#).as_str()),
    );
    let open = w.record("tuh@v3", &h('6'), Some(format!("{{{sources}}}").as_str()));
    // A base and a source only withheld records hold stay withheld.
    w.record(
        "ward@v1",
        &h('7'),
        Some(r#"{"clinical":true,"sources":[{"id":"ward-feed","licence":"x"}]}"#),
    );
    let b = w.boundary();
    assert!(b.allows(Subject::Dataset(&open)).unwrap());
    let text = "tuh@v3 (source tuh-eeg) and tuh";
    assert_eq!(b.scrub(text).unwrap(), text);
    assert_eq!(
        b.scrub("tuh@v1 and ward (source ward-feed), ward@v1.")
            .unwrap(),
        "[withheld] and [withheld] (source [withheld]), [withheld]."
    );
    let mut value = serde_json::json!({ "name": "tuh", "version": "v3", "other": "ward" });
    b.redact(&mut value).unwrap();
    assert_eq!(
        value,
        serde_json::json!({ "name": "tuh", "version": "v3", "other": WITHHELD })
    );
    let catalog = b.export_json(&b.catalog().unwrap()).unwrap();
    assert!(
        catalog.contains(r#""name":"tuh","version":"v3""#),
        "{catalog}"
    );
}

/// A restricted tenant label with its domain is withheld wherever it stands
/// in text, after an `@` too; the bare words `clinical` and `restricted`
/// inside text are words (G16): `@` became a token character, so
/// `alice@clinical/icu` passed whole, and every such word was replaced.
#[test]
fn a_restricted_label_with_its_domain_is_withheld_after_an_at_too() {
    let w = open_world();
    let b = w.boundary();
    let licence = "non clinical EEG, Restricted Health Data License";
    assert_eq!(b.scrub(licence).unwrap(), licence);
    for (text, shown) in [
        (
            "tenant Clinical/ICU. and restricted/ward",
            "tenant [withheld]. and [withheld]",
        ),
        ("owner alice@clinical/icu", "owner alice@[withheld]"),
        ("run@Clinical/ICU-7 done", "run@[withheld] done"),
        ("?tenant=clinical%2Ficu&x=1", "?tenant=[withheld]&x=1"),
        ("alice@research/dev", "alice@research/dev"),
    ] {
        assert_eq!(b.scrub(text).unwrap(), shown, "{text}");
    }
    let mut value = serde_json::json!({
        "owner": "alice@clinical/icu",
        "note": "see clinical/icu, not clinical",
        "label": "clinical/icu",
    });
    b.redact(&mut value).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "owner": "alice@[withheld]",
            "note": "see [withheld], not clinical",
            "label": WITHHELD,
        })
    );
}

/// The bare words `clinical` and `restricted` standing whole as data, a
/// value or a map's key, are a tenant label; a field of a view's type named
/// so is a word of the type (G16): keys were judged as words, so a cost
/// rollup's `by_tenant` kept a restricted tenant, and before that a catalog
/// entry lost its `clinical` field.
#[test]
fn a_bare_restricted_word_standing_whole_as_data_is_a_label() {
    let w = open_world();
    let b = w.boundary();
    // Untyped data: every key is data, judged whole.
    let mut value = serde_json::json!({
        "clinical": false,
        "Restricted": 6,
        "research/dev": 7,
        "tenant": "clinical",
        "clinical/icu": 1,
        "by_tenant": { "clinical": 5, "research/dev": 2 },
    });
    b.redact(&mut value).unwrap();
    assert_eq!(
        value,
        serde_json::json!({
            "research/dev": 7,
            "tenant": WITHHELD,
            "by_tenant": { "research/dev": 2 },
        })
    );
    let untyped = serde_json::json!({ "clinical": 5, "Restricted": 6, "research/dev": 7 });
    assert_eq!(b.export_json(&untyped).unwrap(), r#"{"research/dev":7}"#);
    // A typed view keeps a field named so; a map's keys are data.
    #[derive(serde::Serialize)]
    struct Rollup {
        clinical: bool,
        by_tenant: std::collections::BTreeMap<String, u32>,
    }
    let rollup = Rollup {
        clinical: false,
        by_tenant: [("clinical", 5), ("Restricted", 6), ("research/dev", 7)]
            .map(|(k, v)| (k.to_string(), v))
            .into(),
    };
    assert_eq!(
        b.export_json(&rollup).unwrap(),
        r#"{"clinical":false,"by_tenant":{"research/dev":7}}"#
    );
    w.record("open-set", &h('5'), Some(r#"{"modality":"eeg"}"#));
    let b = w.boundary();
    let catalog = b.export_json(&b.catalog().unwrap()).unwrap();
    assert!(catalog.contains(r#""clinical":false"#), "{catalog}");
}

/// The open model card of a run whose recipe names a withheld job: the
/// exported card verifies, and its hash is the same whichever job is
/// withheld (G17). The card was hashed before the redaction replaced the
/// job, so it failed its own verification, and its hash told the two apart.
#[test]
fn an_exported_card_verifies_and_hashes_nothing_withheld() {
    let card_of = |withheld: &str| {
        let w = World::new();
        w.run(withheld, "clinical/prod");
        w.db.record_run(&RunRow {
            job_id: "job-model".into(),
            recipe: format!("train --after {withheld}"),
            tenant: "research/dev".into(),
            ..Default::default()
        })
        .unwrap();
        w.db.record_run_scan("job-model", false, &[]).unwrap();
        w.art("job-model", 1, &h('b'));
        let b = w.boundary();
        let Found::Shown(card) = b.card(&h('b')).unwrap() else {
            panic!("no card");
        };
        // What every printer of it does after: idempotent.
        let printed = b.redact_json_text(&serde_json::to_string(&card).unwrap());
        let printed: crate::lineage_report::LicensedModelCard =
            serde_json::from_str(&printed.unwrap()).unwrap();
        assert_eq!(printed, card);
        card
    };
    let a = card_of("20260101-000000-000000009");
    let b = card_of("20260101-000000-000000008");
    assert!(a.verify());
    assert_eq!(
        a.card.content.recipe.as_deref(),
        Some("train --after [withheld]")
    );
    assert_eq!(a.card.card_hash, b.card.card_hash);
    assert_eq!(a.licences_hash, b.licences_hash);
}

/// A typed view keeps the words of its type, its field and variant names,
/// whatever a withheld record is called (G18): `train@v1` withheld made
/// every trial's role `train` unreadable as its type, and the experiment
/// views refused.
#[test]
fn a_typed_view_keeps_the_words_of_its_type() {
    use blut_types::experiment::TrialRole;
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Row {
        role: TrialRole,
        roles: Vec<TrialRole>,
        train: u32,
        note: String,
        by_role: std::collections::HashMap<TrialRole, u32>,
    }
    let w = open_world();
    w.record("train@v1", &h('5'), Some(r#"{"clinical":true}"#));
    w.record("eval", &h('6'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    let row = Row {
        role: TrialRole::Train,
        roles: vec![TrialRole::Eval, TrialRole::ChampionEval],
        train: 1,
        note: "train".into(),
        by_role: [(TrialRole::Eval, 2)].into(),
    };
    let shown = b.redact_typed(&row).unwrap();
    assert_eq!(shown.role, TrialRole::Train);
    assert_eq!(shown.roles, row.roles);
    assert_eq!(shown.train, 1);
    assert_eq!(shown.by_role, row.by_role);
    // Data that names a withheld record is still withheld.
    assert_eq!(shown.note, WITHHELD);
    let json = b.export_json(&row).unwrap();
    assert!(json.starts_with(r#"{"role":"train","roles":["eval","champion_eval"],"train":1"#));
    // Text rendered from the value keeps them; other text does not.
    let render = |row: &Row| format!("role train note {}", row.note);
    assert_eq!(
        b.export_rendered(&row, render).unwrap(),
        format!("role train note {WITHHELD}")
    );
    assert_eq!(b.scrub("role train").unwrap(), format!("role {WITHHELD}"));
}

/// Text rendered from a value is rendered from the value redacted, so a word
/// of its type that data spells is replaced in the data and kept as the word
/// (the queue page rendered its snapshot unredacted, and kept a record
/// named `pending` wherever it stood).
#[test]
fn a_rendering_is_drawn_from_the_redacted_value() {
    use blut_types::queue::Estimate;
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum State {
        Pending,
        Running,
    }
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Node {
        state: State,
        dataset: String,
        estimate: Estimate,
    }
    let w = open_world();
    w.record("pending", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    let node = Node {
        state: State::Pending,
        dataset: "pending".into(),
        estimate: Estimate::no_history(1, 3),
    };
    let rendered = b
        .export_rendered(&node, |n| {
            format!("{:?} dataset {}", n.state, n.dataset).to_lowercase()
        })
        .unwrap();
    assert_eq!(rendered, format!("pending dataset {WITHHELD}"));
    assert_eq!(node.state, State::Pending);
    assert_ne!(node.state, State::Running);
}

/// The words serde writes for a type through the calls data takes are kept:
/// an internally tagged enum's tag, a flattened struct's field names, every
/// key of a `--json` envelope (G18): a restricted `known@v1` made every
/// queue estimate unreadable (503), a restricted `metrics@v1` refused every
/// model card, and a restricted `recipe` dropped a card's recipe.
#[test]
fn the_words_serde_writes_as_data_are_kept() {
    use blut_types::queue::Estimate;
    let w = open_world();
    for (i, name) in [
        "known@v1",
        "no_history@v1",
        "metrics@v1",
        "recipe",
        "schema",
        "hits",
    ]
    .into_iter()
    .enumerate()
    {
        w.record(
            name,
            &format!("{:0>64x}", 0x51 + i),
            Some(r#"{"clinical":true}"#),
        );
    }
    w.record("blocked", &h('5'), Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    // An internally tagged enum, its tag a struct's field value.
    for estimate in [
        Estimate::known(4, 1_000, 2_000, Some(500)),
        Estimate::no_history(1, 3),
        Estimate::blocked("blocked"),
    ] {
        let shown = b.redact_typed(&estimate).unwrap();
        let json = b.export_json(&estimate).unwrap();
        if let Estimate::Blocked { rule } = &shown {
            // Its data is still judged.
            assert_eq!(rule, WITHHELD);
            assert_eq!(json, r#"{"kind":"blocked","rule":"[withheld]"}"#);
        } else {
            assert_eq!(shown, estimate);
            assert_eq!(json, serde_json::to_string(&estimate).unwrap());
        }
    }
    // A tag written into a map (a flattened variant).
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum Tagged {
        Known {
            #[serde(flatten)]
            extra: std::collections::BTreeMap<String, u32>,
        },
    }
    let tagged = Tagged::Known {
        extra: [("recipe".to_string(), 1), ("open".to_string(), 2)].into(),
    };
    assert_eq!(
        b.redact_typed(&tagged).unwrap(),
        Tagged::Known {
            extra: [("open".to_string(), 2)].into()
        }
    );
    // A flattened card: its fields stay, and the card verifies.
    let mut content = crate::lineage_report::CardContent::new(h('a'));
    content.recipe = Some("demo".into());
    content.metrics = vec![("loss".into(), 0.5)];
    let card = crate::lineage_report::LicensedModelCard::new(
        crate::lineage_report::ModelCard::new(content),
        Default::default(),
    );
    let shown = b.card_as_shown(&card).unwrap();
    assert_eq!(shown, card);
    assert!(shown.verify());
    // Every key of a `--json` envelope: the schema and the payload's
    // fields, and a list's key.
    #[derive(serde::Serialize)]
    struct Body {
        recipe: &'static str,
        metrics: u32,
    }
    let env = crate::cli::json_out::Envelope::new(
        "blut.x/v1",
        Body {
            recipe: "demo",
            metrics: 1,
        },
    );
    assert_eq!(
        b.export_json(&env).unwrap(),
        r#"{"schema":"blut.x/v1","recipe":"demo","metrics":1}"#
    );
    let listed =
        crate::cli::json_out::Envelope::new("blut.x/v1", crate::cli::json_out::keyed("hits", [1]));
    assert_eq!(
        b.export_json(&listed).unwrap(),
        r#"{"schema":"blut.x/v1","hits":[1]}"#
    );
    // Data written as a type's own value is still judged: a field's string,
    // a map's string value.
    #[derive(serde::Serialize)]
    struct Data<'a> {
        name: &'a str,
        owned: String,
        map: std::collections::BTreeMap<&'a str, &'a str>,
    }
    let data = Data {
        name: "recipe",
        owned: "recipe".into(),
        map: [("recipe", "recipe"), ("x", "recipe")].into(),
    };
    assert_eq!(
        b.export_json(&data).unwrap(),
        r#"{"name":"[withheld]","owned":"[withheld]","map":{"x":"[withheld]"}}"#
    );
}

/// The typed export writes what `serde_json` writes when nothing is
/// withheld: every shape a view's type can take, numbers as written, keys
/// in the type's order.
#[test]
fn a_typed_export_is_serde_json_when_nothing_is_withheld() {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "snake_case")]
    enum Kind {
        Unit,
        Newtype(u8),
        Tuple(i8, String),
        Struct { a: f32 },
    }
    #[derive(serde::Serialize)]
    struct Inner {
        z: u64,
        a: Option<i64>,
    }
    #[derive(serde::Serialize)]
    struct Outer {
        kinds: Vec<Kind>,
        #[serde(flatten)]
        inner: Inner,
        map: std::collections::BTreeMap<u32, f64>,
        big: i128,
        c: char,
        unit: (),
        f: f32,
        nan: f64,
        pair: (bool, &'static str),
    }
    let value = Outer {
        kinds: vec![
            Kind::Unit,
            Kind::Newtype(7),
            Kind::Tuple(-1, "x".into()),
            Kind::Struct { a: 0.1 },
        ],
        inner: Inner { z: 3, a: None },
        map: [(2, 1.5), (10, -0.25)].into(),
        big: -(1i128 << 70),
        c: 'q',
        unit: (),
        f: 0.3,
        nan: f64::NAN,
        pair: (true, "open"),
    };
    let w = open_world();
    let b = w.boundary();
    assert_eq!(
        b.export_json(&value).unwrap(),
        serde_json::to_string(&value).unwrap()
    );
    assert_eq!(
        b.export_json_pretty(&value).unwrap(),
        serde_json::to_string_pretty(&value).unwrap()
    );
}

/// A later `..` folds no withheld path or job id out of what the backstop
/// reads (E11): it read only the text with `/x/..` folded, and the fold reads
/// all after a path's last `/` as one component, so `--data=<dir> && cd
/// ../..` passed whole. A withheld directory's path stays withheld when the
/// path written after it steps out of it again.
#[test]
fn a_later_dot_dot_folds_nothing_withheld_away() {
    let w = open_world();
    let icu = w.record_at(
        "icu-dir",
        &h('7'),
        &w.root().join("icu2"),
        Some(r#"{"clinical":true}"#),
    );
    let icu = icu.source_path.display().to_string();
    let job = "20260101-000000-000000009";
    w.run(job, "clinical/prod");
    let b = w.boundary();
    for (text, shown) in [
        (
            format!("python train.py --data {icu} && cd ../.."),
            "python train.py --data [withheld] && cd ../..".to_string(),
        ),
        (
            format!("--data={icu} --cfg ../../cfg.toml"),
            "--data=[withheld] --cfg ../../cfg.toml".to_string(),
        ),
        (format!("{icu}/../open/x.edf"), WITHHELD.to_string()),
        (
            format!("/srv/x: job {job} failed, see out/.."),
            "/srv/x: job [withheld] failed, see out/..".to_string(),
        ),
    ] {
        assert_eq!(b.scrub(&text).unwrap(), shown, "{text}");
    }
    // An open path written so is shown.
    let open = format!("{}/open/a/../x.edf && cd ../..", w.root().display());
    assert_eq!(b.scrub(&open).unwrap(), open);
}

/// A whole hash an export may show, of an artifact the index holds, is
/// judged by itself, as it was before the hex rework (G6): no other hash is
/// looked up or judged for it. Every open hash shown searched every hash of
/// the index for the heads it holds, and judged those it found.
#[test]
fn an_open_hash_is_judged_by_itself() {
    let w = open_world();
    let (one, two) = (hx("5eed5eed1", '1'), hx("5eed5eed2", '2'));
    w.art("job-src", 5, &one);
    w.art("job-src", 6, &two);
    w.run("job-clin", "clinical/prod");
    w.art("job-clin", 0, &h('c'));
    let b = w.boundary();
    for text in [one.clone(), format!("ckpt {one}.json, after {}", h('b'))] {
        assert_eq!(b.scrub(&text).unwrap(), text);
    }
    assert!(!b.memo.borrow().hashes.contains_key(&two));
    // A withheld one is withheld by itself, glued or not.
    assert_eq!(
        b.scrub(&format!("ckpt {}.json", h('c'))).unwrap(),
        format!("ckpt {WITHHELD}")
    );
    // A prefix is judged against the hashes it begins.
    assert_eq!(
        b.scrub(&format!("ckpt {}", &h('c')[..12])).unwrap(),
        format!("ckpt {WITHHELD}")
    );
    let shown = format!("ckpt {}", &two[..12]);
    assert_eq!(b.scrub(&shown).unwrap(), shown);
    assert!(b.memo.borrow().hashes.contains_key(&two));
}
