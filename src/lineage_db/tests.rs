// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the lineage index.

use super::*;

/// A lineage DB in its own temporary directory, removed when the test
/// drops it (the DB first, then the directory). It used to leak the
/// directory with `TempDir::keep`, one per test per run.
struct TestDb {
    db: LineageDb,
    _dir: tempfile::TempDir,
}

impl std::ops::Deref for TestDb {
    type Target = LineageDb;
    fn deref(&self) -> &LineageDb {
        &self.db
    }
}

impl std::ops::DerefMut for TestDb {
    fn deref_mut(&mut self) -> &mut LineageDb {
        &mut self.db
    }
}

fn db() -> TestDb {
    let dir = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
    TestDb { db, _dir: dir }
}

fn art(job: &str, idx: i64, hash: &str) -> ArtifactRow {
    ArtifactRow {
        job_id: job.into(),
        stage_idx: idx,
        stage_name: format!("s{idx}"),
        content_hash: hash.into(),
        kind: "ckpt".into(),
        schema_ver: 1,
        sidecar_path: Some(format!("/j/{job}/stages/{idx}/output.metadata.json")),
        produced_unix: Some(1000 + idx),
    }
}

/// The export check of an empty dataset registry: only the runs decide.
fn nothing_registered(_: &str) -> Result<bool> {
    Ok(false)
}

fn run_in(job: &str, tenant: &str) -> RunRow {
    RunRow {
        job_id: job.into(),
        recipe: "r".into(),
        tenant: tenant.into(),
        ..Default::default()
    }
}

fn edge(job: &str, to_idx: i64, input: &str, output: &str) -> EdgeRow {
    EdgeRow {
        job_id: job.into(),
        to_idx,
        input_hash: input.into(),
        output_hash: output.into(),
    }
}

/// A lineage index and a dataset registry for the export boundary:
///
/// ```text
/// restricted ─┐                      (registered, `restricted: true`, no run)
/// malformed  ─┤                      (registered, `restricted: "yes"`, no run)
/// open       ─┼─► model              (registered, `restricted: false`, no run)
/// unknown    ─┤    (research run)    (not registered, no run)
/// badtenant  ─┘                      (artifact of a run whose tenant does not parse)
///     ▲
/// badinput                           (not registered, no run: only behind badtenant)
/// ```
struct ExportFixture {
    db: TestDb,
    registry: rusqlite::Connection,
    _registry_dir: tempfile::TempDir,
}

impl ExportFixture {
    fn new() -> Self {
        let db = db();
        db.record_run(&run_in("job-model", "research/dev")).unwrap();
        db.record_run(&run_in("job-bad", "a/b/c")).unwrap();
        db.record_artifact(&art("job-model", 1, "model")).unwrap();
        db.record_artifact(&art("job-bad", 0, "badtenant")).unwrap();
        for input in ["restricted", "malformed", "open", "unknown", "badtenant"] {
            db.record_edge(&edge("job-model", 1, input, "model"))
                .unwrap();
        }
        db.record_edge(&edge("job-bad", 0, "badinput", "badtenant"))
            .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let registry = crate::datasets_db::open_at(&dir.path().join("datasets.db")).unwrap();
        for (name, metadata) in [
            ("restricted", r#"{"restricted":true}"#),
            ("malformed", r#"{"restricted":"yes"}"#),
            ("open", r#"{"restricted":false}"#),
        ] {
            let path = dir.path().join(format!("{name}.jsonl"));
            std::fs::write(&path, "{\"x\":1}\n").unwrap();
            let mut record =
                crate::datasets_db::record_from_jsonl(name, &path, "jsonl", None).unwrap();
            // The registry names the bytes the lineage index records.
            record.sha256 = name.into();
            record.metadata = Some(metadata.into());
            crate::datasets_db::add(&registry, &record).unwrap();
        }
        Self {
            db,
            registry,
            _registry_dir: dir,
        }
    }

    fn withholds(&self) -> impl Fn(&str) -> Result<bool> + '_ {
        |sha256: &str| crate::dataset_registry::export_withholds(Some(&self.registry), sha256)
    }

    /// The hashes of the exported graph of `model`, sorted.
    fn exported(&self) -> Vec<String> {
        let withholds = self.withholds();
        let graph = self
            .db
            .graph_upstream("model", Visibility::Export(&withholds))
            .unwrap();
        for (from, to) in &graph.edges {
            assert!(
                graph.nodes.iter().any(|n| &n.content_hash == from)
                    && graph.nodes.iter().any(|n| &n.content_hash == to),
                "edge {from} -> {to} names a node the export withheld"
            );
        }
        graph.nodes.into_iter().map(|n| n.content_hash).collect()
    }

    /// The data sources of the exported card of `model`.
    fn card_sources(&self) -> Vec<String> {
        let withholds = self.withholds();
        self.db
            .model_card("model", Visibility::Export(&withholds))
            .unwrap()
            .expect("the model's run is exportable")
            .content
            .data_sources
    }
}

#[test]
fn every_node_is_shown_without_the_export_boundary() {
    let f = ExportFixture::new();
    let graph = f.db.graph_upstream("model", Visibility::All).unwrap();
    let hashes: Vec<&str> = graph
        .nodes
        .iter()
        .map(|n| n.content_hash.as_str())
        .collect();
    assert_eq!(
        hashes,
        [
            "badinput",
            "badtenant",
            "malformed",
            "model",
            "open",
            "restricted",
            "unknown"
        ]
    );
}

#[test]
fn export_withholds_a_run_whose_tenant_does_not_parse() {
    let f = ExportFixture::new();
    let exported = f.exported();
    assert!(!exported.contains(&"badtenant".to_string()), "{exported:?}");
    assert!(
        !exported.contains(&"badinput".to_string()),
        "the inputs of a withheld artifact are never walked: {exported:?}"
    );
    assert!(!f.card_sources().contains(&"badtenant".to_string()));
}

#[test]
fn export_withholds_a_restricted_dataset_with_no_run() {
    let f = ExportFixture::new();
    assert!(!f.exported().contains(&"restricted".to_string()));
    assert!(!f.card_sources().contains(&"restricted".to_string()));
}

#[test]
fn export_withholds_a_dataset_whose_marker_is_not_boolean() {
    let f = ExportFixture::new();
    assert!(!f.exported().contains(&"malformed".to_string()));
    assert!(!f.card_sources().contains(&"malformed".to_string()));
}

#[test]
fn export_keeps_an_unrestricted_dataset_with_no_run() {
    let f = ExportFixture::new();
    assert!(f.exported().contains(&"open".to_string()));
    assert!(f.card_sources().contains(&"open".to_string()));
}

#[test]
fn export_keeps_an_unregistered_hash_with_no_run() {
    let f = ExportFixture::new();
    assert_eq!(f.exported(), ["model", "open", "unknown"]);
    assert_eq!(f.card_sources(), ["open", "unknown"]);
}

/// `trace` refuses an artifact with no run; the export withholds it.
#[test]
fn export_withholds_an_artifact_without_run_custody() {
    let f = ExportFixture::new();
    f.db.record_artifact(&art("orphan-job", 0, "orphan"))
        .unwrap();
    f.db.record_edge(&edge("job-model", 1, "orphan", "model"))
        .unwrap();
    assert!(!f.exported().contains(&"orphan".to_string()));
}

/// Bytes with no artifact row but recorded as a stage output are judged by
/// the run that recorded the edge, not by the registry.
#[test]
fn export_judges_an_output_without_an_artifact_row_by_its_edge_run() {
    let f = ExportFixture::new();
    f.db.record_run(&run_in("job-clinical", "clinical/prod"))
        .unwrap();
    f.db.record_edge(&edge("job-clinical", 1, "phi", "derived"))
        .unwrap();
    f.db.record_edge(&edge("job-model", 1, "derived", "model"))
        .unwrap();
    let exported = f.exported();
    assert!(!exported.contains(&"derived".to_string()), "{exported:?}");
    assert!(!exported.contains(&"phi".to_string()), "{exported:?}");
}

#[test]
fn export_refuses_when_the_registry_cannot_answer() {
    let f = ExportFixture::new();
    let broken = |_: &str| Err(TrainError::other("registry unreadable"));
    assert!(
        f.db.graph_upstream("model", Visibility::Export(&broken))
            .is_err()
    );
    // A withheld root ends the walk before any raw input reaches the registry.
    let restricted_model =
        f.db.model_card("badtenant", Visibility::Export(&broken))
            .unwrap();
    assert!(restricted_model.is_none(), "a withheld model has no card");
}

impl ExportFixture {
    /// Bytes `shared`, an input of `model`, that two runs produced: `job-open`
    /// (research) from `open-input`, and `job-clinical` (clinical) from
    /// `clinical-recording`, raw bytes no registry entry marks, so only the
    /// clinical run's custody keeps them out of an export. `job-open`'s row
    /// is the newest and not a cache hit: a lookup by hash attributes the
    /// bytes to it. With `clinical_row` false the clinical run recorded only
    /// its edge. `spelling` is how the clinical run's records spell the hash.
    fn produce_shared_twice(&self, clinical_row: bool, spelling: &str) {
        self.db
            .record_run(&run_in("job-open", "research/dev"))
            .unwrap();
        self.db
            .record_run(&run_in("job-clinical", "clinical/prod"))
            .unwrap();
        let mut open = art("job-open", 2, "shared");
        open.produced_unix = Some(2000);
        self.db.record_artifact(&open).unwrap();
        self.db
            .record_edge(&edge("job-open", 2, "open-input", "shared"))
            .unwrap();
        if clinical_row {
            let mut clinical = art("job-clinical", 2, spelling);
            clinical.produced_unix = Some(1000);
            self.db.record_artifact(&clinical).unwrap();
        }
        self.db
            .record_edge(&edge("job-clinical", 2, "clinical-recording", spelling))
            .unwrap();
        self.db
            .record_edge(&edge("job-model", 1, "shared", "model"))
            .unwrap();
        assert_eq!(
            self.db.find_artifacts("shared").unwrap()[0].job_id,
            "job-open",
            "the unrestricted run's row is the attributed one"
        );
    }

    /// `shared`, everything upstream of it and every edge touching them are
    /// out of the export of `model` (graph and card, `model` spelled
    /// `model`), and `shared` exports nothing of its own (spelled `shared`).
    fn assert_shared_withheld(&self, model: &str, shared: &str) {
        const HIDDEN: [&str; 4] = ["shared", "open-input", "clinical-recording", "job-clinical"];
        let withholds = self.withholds();
        let graph = self
            .db
            .graph_upstream(model, Visibility::Export(&withholds))
            .unwrap();
        let hashes: Vec<&str> = graph
            .nodes
            .iter()
            .map(|n| n.content_hash.as_str())
            .collect();
        assert_eq!(hashes, ["model", "open", "unknown"]);
        for (from, to) in &graph.edges {
            assert!(
                !HIDDEN.contains(&from.as_str()) && !HIDDEN.contains(&to.as_str()),
                "edge {from} -> {to} touches withheld bytes"
            );
        }
        let rendered = serde_json::to_string(&graph).unwrap() + &graph.to_dot();
        let card = self
            .db
            .model_card(model, Visibility::Export(&withholds))
            .unwrap()
            .expect("the model's run is exportable");
        assert_eq!(card.content.data_sources, ["open", "unknown"]);
        let rendered = rendered + &serde_json::to_string(&card).unwrap() + &card.render();
        for hidden in HIDDEN {
            assert!(
                !rendered.contains(hidden),
                "{hidden} leaked into the export:\n{rendered}"
            );
        }
        let own = self
            .db
            .graph_upstream(shared, Visibility::Export(&withholds))
            .unwrap();
        assert!(own.nodes.is_empty(), "{own:?}");
        assert!(own.edges.is_empty(), "{own:?}");
        assert!(
            self.db
                .model_card(shared, Visibility::Export(&withholds))
                .unwrap()
                .is_none()
        );
    }
}

/// Content addressing lets a restricted and an unrestricted run produce the
/// same bytes. The export judged only the row a lookup by hash picks (the
/// unrestricted one) and then walked every run's input edges, so the
/// restricted run's inputs left in the export.
#[test]
fn export_withholds_bytes_a_restricted_run_also_produced() {
    let f = ExportFixture::new();
    f.produce_shared_twice(true, "shared");
    f.assert_shared_withheld("model", "shared");
}

/// The same when the restricted run left no artifact row, only its edge.
#[test]
fn export_withholds_bytes_a_restricted_run_only_recorded_an_edge_into() {
    let f = ExportFixture::new();
    f.produce_shared_twice(false, "shared");
    f.assert_shared_withheld("model", "shared");
}

/// Bytes two unrestricted runs produced are exported with every input of
/// both: the rule withholds for a restricted producer, not for a second one.
#[test]
fn export_keeps_bytes_two_unrestricted_runs_produced() {
    let f = ExportFixture::new();
    f.db.record_run(&run_in("job-a", "research/dev")).unwrap();
    f.db.record_run(&run_in("job-b", "default")).unwrap();
    f.db.record_artifact(&art("job-a", 2, "shared")).unwrap();
    f.db.record_artifact(&art("job-b", 3, "shared")).unwrap();
    f.db.record_edge(&edge("job-a", 2, "input-a", "shared"))
        .unwrap();
    f.db.record_edge(&edge("job-b", 3, "input-b", "shared"))
        .unwrap();
    f.db.record_edge(&edge("job-model", 1, "shared", "model"))
        .unwrap();
    assert_eq!(
        f.exported(),
        ["input-a", "input-b", "model", "open", "shared", "unknown"]
    );
    let withholds = f.withholds();
    let graph =
        f.db.graph_upstream("model", Visibility::Export(&withholds))
            .unwrap();
    for (from, to) in [
        ("input-a", "shared"),
        ("input-b", "shared"),
        ("shared", "model"),
    ] {
        assert!(
            graph.edges.contains(&(from.to_string(), to.to_string())),
            "{from} -> {to} missing: {:?}",
            graph.edges
        );
    }
    assert_eq!(f.card_sources(), ["input-a", "input-b", "open", "unknown"]);
}

/// A hash spelled in capitals reaches the same verdict: at the public entry
/// points, in the restricted run's records, and in an edge row that spells
/// it in capitals, as rows written before ingest lowercased hashes may.
#[test]
fn export_withholds_bytes_a_restricted_run_produced_whatever_the_case() {
    let f = ExportFixture::new();
    f.produce_shared_twice(true, "SHARED");
    f.db.conn
        .execute(
            "INSERT INTO lineage_edges (job_id, to_idx, input_hash, output_hash)
             VALUES ('job-model', 1, 'SHARED', 'model')",
            [],
        )
        .unwrap();
    f.assert_shared_withheld("model", "shared");
    f.assert_shared_withheld("Model", "SHARED");
    f.assert_shared_withheld("MODEL", "Shared");
}

/// `trace` refuses what the export withholds: bytes a restricted run also
/// produced, whichever row a lookup by hash picks.
#[test]
fn generic_trace_refuses_bytes_a_restricted_run_also_produced() {
    for clinical_row in [true, false] {
        let f = ExportFixture::new();
        f.produce_shared_twice(clinical_row, "shared");
        for spelling in ["shared", "SHARED"] {
            let error = f.db.trace(spelling).unwrap_err().to_string();
            assert!(error.contains("Restricted provenance"), "{error}");
        }
    }
}

#[test]
fn metric_store_records_ranks_and_finals() {
    let db = db();
    db.record_metrics(&[
        // j1 PEAKS at step 2 (0.8) then COLLAPSES to a final 0.4 (step=-1).
        // final/ranking must use 0.4, NOT the max-step 0.8 — the bug guard.
        MetricRow {
            job_id: "j1".into(),
            node_idx: 0,
            step: 1,
            metric: "val_r".into(),
            value: 0.3,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j1".into(),
            node_idx: 0,
            step: 2,
            metric: "val_r".into(),
            value: 0.8,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j1".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.4,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j2".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.6,
            wall_unix: None,
        },
    ])
    .unwrap();
    // final = the step=-1 headline (0.4), not the peak (0.8).
    assert_eq!(db.final_metric("j1", "val_r").unwrap(), Some(0.4));
    assert_eq!(db.final_metric("j1", "absent").unwrap(), None);
    // ranking by FINAL: j2 (0.6) beats j1 (0.4) — j1's peak 0.8 is ignored.
    let top = db.top_runs_by_metric("val_r", true, 10).unwrap();
    assert_eq!(top[0].0, "j2");
    assert_eq!(top[0].2, 0.6);
    assert_eq!(top[1].0, "j1");
    assert_eq!(top[1].2, 0.4, "ranks by final, not best-ever");
}

#[test]
fn results_queries_best_series_and_terminal_artifact() {
    let db = db();
    // val_r peaks at step 2 (0.8) then collapses to a final 0.4 (step=-1).
    db.record_metrics(&[
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: 0,
            metric: "val_r".into(),
            value: 0.3,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: 1,
            metric: "val_r".into(),
            value: 0.5,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: 2,
            metric: "val_r".into(),
            value: 0.8,
            wall_unix: None,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.4,
            wall_unix: None,
        },
    ])
    .unwrap();
    // best (peak) is the step=2 0.8, NOT the collapsed final 0.4.
    assert_eq!(db.best_metric("j", "val_r", true).unwrap(), Some((2, 0.8)));
    // trajectory excludes the step=-1 marker → exactly the 3 real samples.
    let series = db.metric_series("j", "val_r").unwrap();
    assert_eq!(series, vec![(0, 0.3), (1, 0.5), (2, 0.8)]);
    // a never-sampled metric → None / empty.
    assert_eq!(db.best_metric("j", "absent", true).unwrap(), None);
    assert!(db.metric_series("j", "absent").unwrap().is_empty());

    // terminal artifact = highest stage_idx.
    db.record_artifact(&art("j", 0, "h0")).unwrap();
    db.record_artifact(&art("j", 3, "h3")).unwrap();
    let term = db.terminal_artifact("j").unwrap().unwrap();
    assert_eq!(term.stage_idx, 3);
    assert_eq!(
        term.sidecar_path.as_deref(),
        Some("/j/j/stages/3/output.metadata.json")
    );
    // a job with no artifacts → None.
    assert!(db.terminal_artifact("other").unwrap().is_none());
}

#[test]
fn gpu_saturation_summarizes_gauges() {
    let db = db();
    // 4 samples: util 90,95,20,80 → mean 71.25; below floor(50) = 1/4 = 0.25.
    let g = |t: i64, u: f64| GaugeRow {
        job_id: "j".into(),
        node_idx: 0,
        wall_unix: t,
        gpu_util: Some(u),
        ..Default::default()
    };
    db.record_gauges(&[g(1, 90.0), g(2, 95.0), g(3, 20.0), g(4, 80.0)])
        .unwrap();
    let s = db.gpu_saturation("j", 50.0).unwrap().unwrap();
    assert_eq!(s.samples, 4);
    assert!(
        (s.saturation - 71.25).abs() < 1e-9,
        "mean util {}",
        s.saturation
    );
    assert!((s.wasted - 0.25).abs() < 1e-9, "wasted {}", s.wasted);
    // a job with no gauges → None.
    assert!(db.gpu_saturation("other", 50.0).unwrap().is_none());
}

#[test]
fn open_is_idempotent_and_migrates() {
    let td = tempfile::tempdir().unwrap();
    let p = td.path().join("lineage.db");
    let _ = LineageDb::open_at(&p).unwrap();
    // Re-open the same file: schema is CREATE IF NOT EXISTS → no error.
    let db = LineageDb::open_at(&p).unwrap();
    assert_eq!(db.run_count().unwrap(), 0);
}

#[test]
fn v3_run_rows_migrate_to_experiment_and_args_json() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("lineage-v3.db");
    let legacy = rusqlite::Connection::open(&path).unwrap();
    legacy
        .execute_batch(
            "CREATE TABLE runs (
                    job_id TEXT PRIMARY KEY,
                    recipe TEXT NOT NULL,
                    config_fingerprint TEXT,
                    git_sha TEXT,
                    started_unix INTEGER,
                    ended_unix INTEGER,
                    outcome TEXT,
                    host TEXT,
                    gpu_name TEXT,
                    ram_gib INTEGER,
                    vram_mib INTEGER,
                    tenant TEXT NOT NULL DEFAULT 'default'
                 );
                 INSERT INTO runs (job_id, recipe, tenant)
                    VALUES ('legacy', 'demo', 'research/dev');
                 PRAGMA user_version=3;",
        )
        .unwrap();
    drop(legacy);

    let db = LineageDb::open_at(&path).unwrap();
    let legacy = db.get_run("legacy").unwrap().unwrap();
    assert_eq!(legacy.tenant, "research/dev");
    assert_eq!(legacy.experiment, None);
    assert_eq!(legacy.args_json, None);
    db.record_run(&RunRow {
        job_id: "new".into(),
        recipe: "demo".into(),
        experiment: Some("campaign-a".into()),
        args_json: Some("{\"lr\":0.01}".into()),
        ..RunRow::default()
    })
    .unwrap();
    assert_eq!(
        db.get_run("new").unwrap().unwrap().args_json.as_deref(),
        Some("{\"lr\":0.01}")
    );
    assert_eq!(
        db.get_run("new").unwrap().unwrap().experiment.as_deref(),
        Some("campaign-a")
    );
}

#[test]
fn record_and_query_run() {
    let db = db();
    let r = RunRow {
        job_id: "job-1".into(),
        recipe: "lamquant_joint_codec".into(),
        git_sha: Some("abc123".into()),
        outcome: Some("done".into()),
        ..Default::default()
    };
    db.record_run(&r).unwrap();
    assert_eq!(
        db.get_run("job-1").unwrap().unwrap().git_sha.as_deref(),
        Some("abc123")
    );
    assert!(db.get_run("nope").unwrap().is_none());
}

#[test]
fn record_run_is_idempotent_upsert_preserving_provenance() {
    let db = db();
    db.record_run(&RunRow {
        job_id: "j".into(),
        recipe: "r".into(),
        git_sha: Some("sha".into()),
        ..Default::default()
    })
    .unwrap();
    // A later partial record (e.g. the Done stamp) must NOT clobber git_sha.
    db.record_run(&RunRow {
        job_id: "j".into(),
        recipe: "r".into(),
        ended_unix: Some(42),
        outcome: Some("done".into()),
        ..Default::default()
    })
    .unwrap();
    let got = db.get_run("j").unwrap().unwrap();
    assert_eq!(
        got.git_sha.as_deref(),
        Some("sha"),
        "COALESCE preserves prior provenance"
    );
    assert_eq!(got.ended_unix, Some(42));
    assert_eq!(db.run_count().unwrap(), 1, "upsert, not duplicate");
}

#[test]
fn record_run_refuses_experiment_or_args_reassignment() {
    let db = db();
    db.record_run(&RunRow {
        job_id: "immutable".into(),
        recipe: "r".into(),
        experiment: Some("campaign-a".into()),
        args_json: Some("{\"lr\":0.01}".into()),
        ..RunRow::default()
    })
    .unwrap();
    // Formatting-only JSON differences remain idempotent.
    db.record_run(&RunRow {
        job_id: "immutable".into(),
        recipe: "r".into(),
        experiment: Some("campaign-a".into()),
        args_json: Some("{ \"lr\" : 0.01 }".into()),
        ..RunRow::default()
    })
    .unwrap();
    assert!(
        db.record_run(&RunRow {
            job_id: "immutable".into(),
            recipe: "r".into(),
            experiment: Some("campaign-b".into()),
            ..RunRow::default()
        })
        .is_err()
    );
    assert!(
        db.record_run(&RunRow {
            job_id: "immutable".into(),
            recipe: "r".into(),
            args_json: Some("{\"lr\":0.02}".into()),
            ..RunRow::default()
        })
        .is_err()
    );
}

/// A cache-hit job writes a sidecar for the artifact it reused, with a
/// newer timestamp than the producing run. `lineage card` and `graph`
/// attributed the model to that job and showed none of its metrics.
#[test]
fn an_artifact_is_attributed_to_the_job_that_produced_it() {
    let db = db();
    for job in ["producer", "cache-hit"] {
        db.record_run(&RunRow {
            job_id: job.into(),
            recipe: "train".into(),
            outcome: Some("done".into()),
            ..Default::default()
        })
        .unwrap();
    }
    let mut produced = art("producer", 1, "modelhash");
    produced.produced_unix = Some(100);
    let mut reused = art("cache-hit", 1, "modelhash");
    reused.produced_unix = Some(200);
    db.record_artifact(&produced).unwrap();
    db.record_artifact(&reused).unwrap();
    db.mark_artifact_reused("cache-hit", 1, true).unwrap();
    db.record_metrics(&[MetricRow {
        job_id: "producer".into(),
        node_idx: 1,
        step: -1,
        metric: "val_r".into(),
        value: 0.5,
        wall_unix: None,
    }])
    .unwrap();
    let card = db
        .model_card("modelhash", Visibility::Export(&nothing_registered))
        .unwrap()
        .expect("a card");
    let rendered = card.render();
    assert!(rendered.contains("producer"), "{rendered}");
    assert!(rendered.contains("val_r"), "{rendered}");
    assert_eq!(
        db.find_artifacts("modelhash").unwrap()[0].job_id,
        "producer"
    );
    // Re-recording the row (a reindex) resets the flag until marked again.
    db.record_artifact(&reused).unwrap();
    assert_eq!(
        db.find_artifacts("modelhash").unwrap()[0].job_id,
        "cache-hit",
        "unmarked, the newer row wins as before"
    );
}

#[test]
fn find_artifacts_by_hash_prefix() {
    let db = db();
    db.record_artifact(&art("j", 0, "deadbeefcafe")).unwrap();
    db.record_artifact(&art("j", 1, "deadc0de0000")).unwrap();
    assert_eq!(db.find_artifacts("deadbeef").unwrap().len(), 1);
    assert_eq!(db.find_artifacts("dead").unwrap().len(), 2);
    assert_eq!(db.find_artifacts("ffff").unwrap().len(), 0);
    // Case-insensitive (to_hex is lowercase; tolerate an uppercase query).
    assert_eq!(db.find_artifacts("DEADBEEF").unwrap().len(), 1);
}

#[test]
fn trace_walks_upstream_chain() {
    let db = db();
    // corpus(C) → train(T) → gate(G): three stages, two edges.
    db.record_run(&RunRow {
        job_id: "j".into(),
        recipe: "r".into(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&art("j", 0, "corpushash")).unwrap();
    db.record_artifact(&art("j", 1, "trainhash")).unwrap();
    db.record_artifact(&art("j", 2, "gatehash")).unwrap();
    db.record_edge(&EdgeRow {
        job_id: "j".into(),
        to_idx: 1,
        input_hash: "corpushash".into(),
        output_hash: "trainhash".into(),
    })
    .unwrap();
    db.record_edge(&EdgeRow {
        job_id: "j".into(),
        to_idx: 2,
        input_hash: "trainhash".into(),
        output_hash: "gatehash".into(),
    })
    .unwrap();

    let chain = db.trace("gatehash").unwrap();
    let hashes: Vec<&str> = chain
        .iter()
        .map(|s| s.artifact.content_hash.as_str())
        .collect();
    assert_eq!(
        hashes,
        vec!["gatehash", "trainhash", "corpushash"],
        "upstream order"
    );
    assert!(
        chain[0].run.is_some(),
        "trace annotates each hop with its run"
    );
}

#[test]
fn generic_trace_refuses_restricted_provenance() {
    let db = db();
    db.record_run(&RunRow {
        job_id: "clinical-job".into(),
        recipe: "r".into(),
        tenant: "clinical/prod".into(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&art("clinical-job", 0, "restrictedhash"))
        .unwrap();
    let error = db.trace("restrictedhash").unwrap_err().to_string();
    assert!(error.contains("Restricted provenance"));
}

/// The export withholds such a run's artifacts; `trace` refuses them.
#[test]
fn generic_trace_refuses_a_run_whose_tenant_does_not_parse() {
    let db = db();
    db.record_run(&run_in("bad-job", "a/b/c")).unwrap();
    db.record_artifact(&art("bad-job", 0, "badhash")).unwrap();
    let error = db.trace("badhash").unwrap_err().to_string();
    assert!(error.contains("invalid tenant metadata"), "{error}");
}

#[test]
fn generic_trace_refuses_artifact_without_run_custody() {
    let db = db();
    db.record_artifact(&art("orphan-job", 0, "orphanhash"))
        .unwrap();
    let error = db.trace("orphanhash").unwrap_err().to_string();
    assert!(error.contains("no run custody metadata"));
}

#[test]
fn stage_idx_parsed_from_sidecar_path() {
    assert_eq!(
        stage_idx_of(Path::new("/j/stages/0-make/output.metadata.json")),
        0
    );
    assert_eq!(
        stage_idx_of(Path::new("/j/stages/12-train_joint/output.metadata.json")),
        12
    );
    assert_eq!(
        stage_idx_of(Path::new("/j/stages/garbage/output.metadata.json")),
        0
    );
}

#[test]
fn trace_is_cycle_guarded() {
    let db = db();
    db.record_run(&RunRow {
        job_id: "j".into(),
        recipe: "r".into(),
        ..Default::default()
    })
    .unwrap();
    db.record_artifact(&art("j", 0, "a")).unwrap();
    db.record_artifact(&art("j", 1, "b")).unwrap();
    // A pathological cycle a→b→a must terminate, not hang.
    db.record_edge(&EdgeRow {
        job_id: "j".into(),
        to_idx: 1,
        input_hash: "b".into(),
        output_hash: "a".into(),
    })
    .unwrap();
    db.record_edge(&EdgeRow {
        job_id: "j".into(),
        to_idx: 0,
        input_hash: "a".into(),
        output_hash: "b".into(),
    })
    .unwrap();
    let chain = db.trace("a").unwrap();
    assert!(chain.len() <= 2, "cycle guard bounds the walk");
}

/// Point the job and data dirs at a fresh tempdir for one test.
struct IsolatedDirs {
    _td: tempfile::TempDir,
    prev: [(&'static str, Option<std::ffi::OsString>); 2],
}
impl IsolatedDirs {
    fn new() -> Self {
        let td = tempfile::tempdir().unwrap();
        let prev = ["LAMU_TRAIN_JOBS_DIR", "LAMU_TRAIN_DATA_DIR"].map(|k| (k, std::env::var_os(k)));
        // SAFETY: callers hold TEST_ENV_LOCK; restored in Drop.
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs"));
            std::env::set_var("LAMU_TRAIN_DATA_DIR", td.path().join("data"));
        }
        Self { _td: td, prev }
    }
}
impl Drop for IsolatedDirs {
    fn drop(&mut self) {
        for (k, v) in &self.prev {
            // SAFETY: still under the caller's TEST_ENV_LOCK.
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

/// A run's git SHA and timing came from the INDEXING process: `git
/// rev-parse HEAD` of wherever `blut lineage reindex` ran, `ended_unix =
/// now`, and no start time at all. They must come from the job directory.
#[test]
fn ingest_records_launch_provenance_not_the_indexing_process() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _dirs = IsolatedDirs::new();
    let with = "20261023-010203-000000001";
    let legacy = "20261023-010203-000000002";
    crate::jobs::write_provenance(with, Some("launch-sha".into())).unwrap();
    // Written once: a later call (a resume) keeps the launch record.
    crate::jobs::write_provenance(with, Some("resume-sha".into())).unwrap();
    crate::jobs::write_state(with, crate::jobs::JobState::Done).unwrap();
    crate::jobs::write_state(legacy, crate::jobs::JobState::Failed).unwrap();
    let recorded = crate::jobs::read_provenance(with).unwrap().unwrap();
    ingest_job(with, "r", "done").unwrap();
    ingest_job(legacy, "r", "failed").unwrap();
    // Reindexing again (from any directory) changes nothing.
    ingest_job(with, "r", "done").unwrap();

    let db = LineageDb::open().unwrap();
    let run = db.get_run(with).unwrap().unwrap();
    assert_eq!(run.git_sha.as_deref(), Some("launch-sha"));
    assert_eq!(run.started_unix, Some(recorded.started_unix));
    assert!(
        run.ended_unix
            .is_some_and(|e| e >= recorded.started_unix - 1)
    );
    let old = db.get_run(legacy).unwrap().unwrap();
    assert_eq!(
        old.git_sha, None,
        "no launch record: unknown, not the indexer's HEAD"
    );
    let id_time = jiff::civil::date(2026, 10, 23)
        .at(1, 2, 3, 0)
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
        .unwrap()
        .timestamp()
        .as_second();
    assert_eq!(
        old.started_unix,
        Some(id_time),
        "legacy start from the job id"
    );
    assert!(old.ended_unix.is_some());
}

/// `lineage freshness` and partition staleness compared the HEAD of the
/// launch directory with the HEAD of the current one, and reported STALE
/// ("a re-run re-executes") for a run a re-run then served from cache.
/// The verdict must compare what the cache key folds in: the engine build.
#[test]
fn code_freshness_compares_the_engine_build_commit() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _dirs = IsolatedDirs::new();
    let this = "20261023-010203-000000003";
    let other = "20261023-010203-000000004";
    let legacy = "20261023-010203-000000005";
    crate::jobs::write_provenance(this, Some("any".into())).unwrap();
    crate::jobs::write_provenance(other, Some("any".into())).unwrap();
    let path = crate::paths::job_dir(other)
        .unwrap()
        .join("provenance.json");
    let mut rec = crate::jobs::read_provenance(other).unwrap().unwrap();
    rec.blut_build = "0123456789ab".into();
    std::fs::write(&path, serde_json::to_vec(&rec).unwrap()).unwrap();
    crate::paths::job_dir(legacy).unwrap();
    let db = LineageDb::open().unwrap();
    let build = env!("BLUT_GIT_HASH");
    if is_known_build(build) {
        assert_eq!(
            db.code_freshness(this).unwrap(),
            CodeFreshness::Fresh {
                git_sha: build.into()
            }
        );
        assert!(db.code_freshness(other).unwrap().is_stale());
    } else {
        assert_eq!(db.code_freshness(this).unwrap(), CodeFreshness::Unknown);
        assert_eq!(db.code_freshness(other).unwrap(), CodeFreshness::Unknown);
    }
    assert_eq!(db.code_freshness(legacy).unwrap(), CodeFreshness::Unknown);
}

/// `blut schedule sla check` evaluated "0 run(s)" forever: no run row ever carried
/// a start time, so every run was skipped. A finished run that exceeded a
/// `max_runtime_secs` bound must now breach.
#[test]
fn sla_check_sees_indexed_runs() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let dirs = IsolatedDirs::new();
    let job = "20261023-010203-000000006";
    crate::jobs::write_provenance(job, None).unwrap();
    let path = crate::paths::job_dir(job).unwrap().join("provenance.json");
    let mut rec = crate::jobs::read_provenance(job).unwrap().unwrap();
    rec.started_unix -= 600;
    std::fs::write(&path, serde_json::to_vec(&rec).unwrap()).unwrap();
    crate::jobs::write_state(job, crate::jobs::JobState::Done).unwrap();
    ingest_job(job, "train", "done").unwrap();
    let rules = dirs._td.path().join("sla.toml");
    std::fs::write(
        &rules,
        "[[rule]]\nname = \"cap\"\nrecipe = \"train\"\nmax_runtime_secs = 60\n",
    )
    .unwrap();
    let out = dirs._td.path().join("sla.jsonl");
    let report = crate::sla::check_paths(&rules, &out).unwrap();
    assert_eq!(report.run_count, 1);
    assert_eq!(report.breaches.len(), 1, "{:?}", report.breaches);
}

#[test]
fn freshness_verdict_classifies_code_drift() {
    // Same SHA → FRESH.
    assert_eq!(
        freshness_verdict(Some("abc123".into()), Some("abc123".into())),
        CodeFreshness::Fresh {
            git_sha: "abc123".into()
        }
    );
    // Different SHA → STALE (built_sha vs head).
    assert_eq!(
        freshness_verdict(Some("old".into()), Some("new".into())),
        CodeFreshness::Stale {
            built_sha: "old".into(),
            head: "new".into()
        }
    );
    // Missing either side → UNKNOWN (not stale — just unverifiable).
    assert_eq!(
        freshness_verdict(None, Some("h".into())),
        CodeFreshness::Unknown
    );
    assert_eq!(
        freshness_verdict(Some("r".into()), None),
        CodeFreshness::Unknown
    );
    assert_eq!(freshness_verdict(None, None), CodeFreshness::Unknown);
    // is_stale only true for Stale.
    assert!(freshness_verdict(Some("a".into()), Some("b".into())).is_stale());
    assert!(!freshness_verdict(Some("a".into()), Some("a".into())).is_stale());
}

#[test]
fn final_metrics_for_nodes_reads_only_the_named_nodes() {
    // `exp compare` on an HPO job used the job-wide MAX over every
    // trial's final values; it now reads the headline trial's nodes.
    let td = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(td.path().join("lineage.db")).unwrap();
    let row = |node: i64, metric: &str, value: f64| MetricRow {
        job_id: "hpo-1".into(),
        node_idx: node,
        step: -1,
        metric: metric.into(),
        value,
        wall_unix: None,
    };
    db.record_metrics(&[
        row(0, "loss", 0.2),
        row(0, "val_r", 0.8),
        row(1, "loss", 0.9),
        row(1, "val_r", 0.1),
    ])
    .unwrap();
    assert_eq!(
        db.final_metrics_for_nodes("hpo-1", &[0]).unwrap(),
        vec![("loss".to_string(), 0.2), ("val_r".to_string(), 0.8)]
    );
    assert_eq!(
        db.final_metrics("hpo-1").unwrap(),
        vec![("loss".to_string(), 0.9), ("val_r".to_string(), 0.8)],
        "the job-wide aggregate mixes trials"
    );
}

/// A db written before ingest lowercased hashes may hold a restricted run's
/// artifact and edge rows in capitals. `producers_of` matches lowercased
/// hashes with `=`, so it missed them, and the export judged the bytes by the
/// unrestricted run alone: it showed them and the unrestricted run's input.
/// Opening the db for writing lowercases those rows; a read-only open refuses
/// the db until then.
#[test]
fn reopening_a_legacy_db_lowercases_its_hashes_so_the_export_withholds_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lineage.db");
    {
        let db = LineageDb::open_at(&path).unwrap();
        db.record_run(&run_in("job-open", "research/dev")).unwrap();
        db.record_run(&run_in("job-clinical", "clinical/prod"))
            .unwrap();
        db.record_run(&run_in("job-model", "research/dev")).unwrap();
        db.record_artifact(&art("job-open", 2, "shared")).unwrap();
        db.record_edge(&edge("job-open", 2, "open-input", "shared"))
            .unwrap();
        db.record_artifact(&art("job-model", 1, "model")).unwrap();
        db.record_edge(&edge("job-model", 1, "shared", "model"))
            .unwrap();
        // As a binary from before ingest lowercased hashes wrote them: the
        // clinical run's rows, and the model's edge a second time.
        db.conn
            .execute_batch(
                "INSERT INTO artifacts (job_id, stage_idx, stage_name, content_hash, kind, schema_ver)
                    VALUES ('job-clinical', 2, 's2', 'SHARED', 'ckpt', 1);
                 INSERT INTO lineage_edges (job_id, to_idx, input_hash, output_hash)
                    VALUES ('job-clinical', 2, 'CLINICAL-RECORDING', 'SHARED');
                 INSERT INTO lineage_edges (job_id, to_idx, input_hash, output_hash)
                    VALUES ('job-model', 1, 'Shared', 'MODEL');",
            )
            .unwrap();
    }
    let refused = LineageDb::open_read_only_at(&path)
        .err()
        .expect("a read-only open refuses hashes in capitals");
    assert!(
        refused.to_string().contains("open it once for writing"),
        "{refused}"
    );

    let exported = |db: &LineageDb| -> Vec<String> {
        let graph = db
            .graph_upstream("model", Visibility::Export(&nothing_registered))
            .unwrap();
        let mut seen: Vec<String> = graph.nodes.into_iter().map(|n| n.content_hash).collect();
        seen.extend(graph.edges.into_iter().flat_map(|(a, b)| [a, b]));
        seen.sort();
        seen.dedup();
        seen
    };
    let db = LineageDb::open_at(&path).unwrap();
    assert_eq!(exported(&db), ["model"]);
    let refused = db.trace("shared").unwrap_err().to_string();
    assert!(refused.contains("Restricted provenance"), "{refused}");
    let count = |sql: &str| -> i64 { db.conn.query_row(sql, [], |r| r.get(0)).unwrap() };
    assert_eq!(
        count("SELECT COUNT(*) FROM lineage_edges WHERE job_id = 'job-model'"),
        1,
        "the edge stored twice is kept once"
    );
    assert_eq!(
        count("SELECT COUNT(*) FROM artifacts WHERE content_hash <> lower(content_hash)")
            + count(
                "SELECT COUNT(*) FROM lineage_edges
             WHERE input_hash <> lower(input_hash) OR output_hash <> lower(output_hash)"
            ),
        0
    );
    drop(db);
    // Migrated, a read-only open reads it, and withholds the same.
    let db = LineageDb::open_read_only_at(&path).unwrap().unwrap();
    assert_eq!(exported(&db), ["model"]);
    // A second open finds nothing to do.
    drop(db);
    LineageDb::open_at(&path).unwrap();
}

/// Two legacy edges of one job into one node whose input hashes differ only
/// in case collide once lowercased. With different outputs neither can be
/// dropped (each is a run's claim to have produced bytes), so the db is
/// refused, unchanged, with the way to rebuild it.
#[test]
fn a_legacy_edge_that_lowercases_onto_another_output_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lineage.db");
    {
        let db = LineageDb::open_at(&path).unwrap();
        db.record_edge(&edge("job", 1, "input", "out-a")).unwrap();
        db.conn
            .execute(
                "INSERT INTO lineage_edges (job_id, to_idx, input_hash, output_hash)
                 VALUES ('job', 1, 'INPUT', 'OUT-B')",
                [],
            )
            .unwrap();
    }
    let error = LineageDb::open_at(&path).err().expect("refused");
    assert!(
        error.to_string().contains("blut lineage reindex"),
        "{error}"
    );
    let conn = rusqlite::Connection::open(&path).unwrap();
    let legacy: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM lineage_edges WHERE input_hash = 'INPUT'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(legacy, 1, "the refused migration changed nothing");
}
