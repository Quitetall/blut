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
            restricted: false,
        },
        MetricRow {
            job_id: "j1".into(),
            node_idx: 0,
            step: 2,
            metric: "val_r".into(),
            value: 0.8,
            wall_unix: None,
            restricted: false,
        },
        MetricRow {
            job_id: "j1".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.4,
            wall_unix: None,
            restricted: false,
        },
        MetricRow {
            job_id: "j2".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.6,
            wall_unix: None,
            restricted: false,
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
            restricted: false,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: 1,
            metric: "val_r".into(),
            value: 0.5,
            wall_unix: None,
            restricted: false,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: 2,
            metric: "val_r".into(),
            value: 0.8,
            wall_unix: None,
            restricted: false,
        },
        MetricRow {
            job_id: "j".into(),
            node_idx: 0,
            step: -1,
            metric: "val_r".into(),
            value: 0.4,
            wall_unix: None,
            restricted: false,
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
        restricted: false,
    }])
    .unwrap();
    let card = db
        .model_card(crate::lineage_db::LocalOnly::box_owner(), "modelhash")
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

    let chain = db
        .trace(crate::lineage_db::LocalOnly::box_owner(), "gatehash")
        .unwrap();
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
    let chain = db
        .trace(crate::lineage_db::LocalOnly::box_owner(), "a")
        .unwrap();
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

/// E3: ingest bridges a sidecar without files from its stage directory only
/// when that directory is the artifact: a stage the job produced, in a job
/// minted before sidecars recorded files. A cache hit's directory, and a
/// later job's output that recorded no files (it was not persisted), leave
/// the files unknown, never a list of whatever else is in the directory.
#[test]
fn ingest_bridges_files_only_from_a_stage_directory_that_is_the_artifact() {
    use crate::framework::artifact::{ArtifactContentId, ArtifactMetadata, ContentHash};
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _dirs = IsolatedDirs::new();
    let stage = |job: &str, dir: &str, seed: &[u8]| -> String {
        let id = ArtifactContentId::from_digest(ContentHash::of_bytes(seed));
        let at = crate::paths::job_dir(job).unwrap().join("stages").join(dir);
        std::fs::create_dir_all(&at).unwrap();
        std::fs::write(at.join("log.txt"), seed).unwrap();
        ArtifactMetadata::new("ckpt", 1, id)
            .write_to(&at.join("output.metadata.json"))
            .unwrap();
        id.to_hex()
    };
    let legacy = "20261023-010203-000000021";
    let produced = stage(legacy, "0-make", b"made");
    let hit = stage(legacy, "1-hit", b"hit");
    std::fs::write(
        crate::paths::job_dir(legacy).unwrap().join("status.jsonl"),
        format!(
            "{}\n",
            serde_json::json!({
                "kind": "stage_skipped", "node_idx": 1, "stage_name": "hit",
                "invocation_key": "ab".repeat(32),
            })
        ),
    )
    .unwrap();
    let late = "20270101-000000-000000022";
    let unpersisted = stage(late, "0-make", b"late");
    for job in [legacy, late] {
        crate::jobs::write_state(job, crate::jobs::JobState::Done).unwrap();
        ingest_job(job, "r", "done").unwrap();
    }
    let db = LineageDb::open().unwrap();
    assert_eq!(
        db.file_digests(&produced).unwrap().map(|f| f.len()),
        Some(1),
        "a produced stage of a legacy job is bridged from its directory"
    );
    assert_eq!(db.file_digests(&hit).unwrap(), None, "a cache hit");
    assert_eq!(
        db.file_digests(&unpersisted).unwrap(),
        None,
        "an output that recorded no files"
    );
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

/// `sla check`, the pass sensord and `schedule sla check` run, wrote each
/// breach with the class of its run's tenant, so notify posted the job id of
/// a run whose launch custody was Restricted. It then judged every indexed
/// run on every pass, whatever breached. It now judges each job in breach
/// once, as an export of its job, and no other. The judgement is
/// `admitted`; every breach is written Restricted, which a notifier from
/// before `admitted` keeps on the box.
#[test]
fn sla_check_judges_each_breaching_job_and_no_other() {
    use blut_types::trust::DataClass;
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let dirs = IsolatedDirs::new();
    // Legacy jobs, recorded by their markers alone. The allowlist withholds
    // a legacy job until its owner attests it (docs/EXPORT_BOUNDARY.md §8),
    // so each open one is attested; its marker still reads Internal.
    let launch = |job: &str, tenant: &str, custody: DataClass, recipe: &str| {
        let parsed = crate::tenant::Tenant::parse(tenant).unwrap();
        crate::jobs::write_markers_in(&crate::paths::job_dir(job).unwrap(), &parsed, custody)
            .unwrap();
        crate::jobs::write_provenance(job, None).unwrap();
        let path = crate::paths::job_dir(job).unwrap().join("provenance.json");
        let mut rec = crate::jobs::read_provenance(job).unwrap().unwrap();
        rec.started_unix -= 600;
        std::fs::write(&path, serde_json::to_vec(&rec).unwrap()).unwrap();
        crate::jobs::write_state(job, crate::jobs::JobState::Done).unwrap();
        ingest_job(job, recipe, "done").unwrap();
        if custody != DataClass::Restricted {
            let stores = crate::export::Stores::from_env().unwrap();
            crate::custody::attest::attest(&stores, job, "reads only open data", "test").unwrap();
        }
    };
    let open = "20261223-010203-000000011";
    let tainted = "20261223-010203-000000012";
    let other = "20261223-010203-000000013";
    launch(open, "research/a", DataClass::Internal, "train");
    launch(tainted, "research/b", DataClass::Restricted, "train");
    launch(other, "research/c", DataClass::Internal, "other");
    let rules = dirs._td.path().join("sla.toml");
    std::fs::write(
        &rules,
        "[[rule]]\nname = \"cap\"\nrecipe = \"train\"\nmax_runtime_secs = 60\n",
    )
    .unwrap();
    let out = dirs._td.path().join("sla.jsonl");
    crate::sla::JUDGED.with(|count| count.set(0));
    let report = crate::sla::check_paths(&rules, &out).unwrap();
    assert_eq!(report.run_count, 3);
    assert_eq!(crate::sla::JUDGED.with(|count| count.get()), 2);
    let written: std::collections::BTreeMap<String, (DataClass, bool)> =
        std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|line| {
                let breach = crate::sla::SlaBreach::from_line(line).unwrap();
                (breach.job_id, (breach.data_class, breach.admitted))
            })
            .collect();
    assert_eq!(
        written,
        [
            (open.to_string(), (DataClass::Restricted, true)),
            (tainted.to_string(), (DataClass::Restricted, false)),
        ]
        .into_iter()
        .collect()
    );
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
        restricted: false,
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
/// unrestricted run alone, and showed them.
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
        db.record_artifact(&art("job-model", 1, "model")).unwrap();
        // Each stage's file list is known (D2).
        db.record_artifact_digests("shared", &[]).unwrap();
        db.record_artifact_digests("model", &[]).unwrap();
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
        refused
            .to_string()
            .contains("`blut lineage reindex` migrates it"),
        "{refused}"
    );

    // The runs that are not restricted carry an Open v2 custody record
    // that read nothing; only the clinical run's rows withhold.
    let stores = crate::export::Stores::under(dir.path());
    let exported = |db: &LineageDb| -> Vec<String> {
        let boundary = crate::export::ExportBoundary::open(db, &stores).unwrap();
        let Some(root) = boundary.admit_hash("model").unwrap() else {
            return Vec::new();
        };
        let (graph, _) = crate::export::cloud::graph::upstream(&boundary, &root).unwrap();
        let mut seen: Vec<String> = graph
            .nodes
            .iter()
            .map(|n| n.content_hash.as_str().to_string())
            .collect();
        seen.extend(
            graph
                .edges
                .iter()
                .flat_map(|e| [e.0.as_str().to_string(), e.1.as_str().to_string()]),
        );
        seen.sort();
        seen.dedup();
        seen
    };
    let db = LineageDb::open_at(&path).unwrap();
    for job in ["job-open", "job-model"] {
        db.mirror_open_custody(job).unwrap();
    }
    assert_eq!(exported(&db), ["model"]);
    let boundary = crate::export::ExportBoundary::open(&db, &stores).unwrap();
    assert!(
        boundary.admit_hash("shared").unwrap().is_none(),
        "no view of an export names withheld bytes"
    );
    drop(boundary);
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

/// Launches that start at once each open the index to record their custody,
/// and each switches a new file to WAL. Waiting for that switch could
/// deadlock, so SQLite answers SQLITE_BUSY at once, without the busy
/// handler. The open must retry it, not fail the launch with "set WAL:
/// database is locked" (tests/wrappers_shim.rs `parity_default_4tb_runs_two_at_a_time`
/// failed that way with three launches).
#[test]
fn opening_a_new_index_at_once_never_fails_the_wal_switch() {
    const OPENERS: usize = 8;
    for round in 0..25 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lineage.db");
        let start = std::sync::Arc::new(std::sync::Barrier::new(OPENERS));
        let opens: Vec<_> = (0..OPENERS)
            .map(|_| {
                let (path, start) = (path.clone(), std::sync::Arc::clone(&start));
                std::thread::spawn(move || {
                    start.wait();
                    LineageDb::open_at(&path)
                        .map(drop)
                        .map_err(|e| e.to_string())
                })
            })
            .collect();
        for open in opens {
            if let Err(error) = open.join().unwrap() {
                panic!("round {round}: {error}");
            }
        }
    }
}

/// EMIT-S1: an export's metric reader reads only rows judged open. A row
/// drawn from a marked line is not one; nor is one indexed before the
/// `restricted` column (the migration adds it as 1), nor one an older
/// binary writes, naming no such column. The local reader reads them all.
#[test]
fn an_exports_metrics_are_only_rows_judged_open() {
    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("lineage.db");
    let legacy = rusqlite::Connection::open(&path).unwrap();
    legacy
        .execute_batch(
            "CREATE TABLE metrics (
                 job_id TEXT NOT NULL, node_idx INTEGER NOT NULL, step INTEGER NOT NULL,
                 metric TEXT NOT NULL, value REAL NOT NULL, wall_unix INTEGER,
                 PRIMARY KEY (job_id, node_idx, step, metric)
             );
             INSERT INTO metrics VALUES ('j', 0, -1, 'indexed_before', 0.5, NULL);",
        )
        .unwrap();
    drop(legacy);
    let db = LineageDb::open_at(&path).unwrap();
    let row = |metric: &str, restricted: bool| MetricRow {
        job_id: "j".into(),
        node_idx: 0,
        step: -1,
        metric: metric.into(),
        value: 0.25,
        wall_unix: None,
        restricted,
    };
    db.record_metrics(&[row("open", false), row("marked", true)])
        .unwrap();
    db.conn
        .execute(
            "INSERT INTO metrics (job_id, node_idx, step, metric, value, wall_unix)
             VALUES ('j', 0, -1, 'older_binary', 0.75, NULL)",
            [],
        )
        .unwrap();
    assert_eq!(
        db.open_final_metrics("j").unwrap(),
        vec![("open".to_string(), 0.25)]
    );
    assert_eq!(
        db.open_headline_metrics("j").unwrap(),
        vec![("open".to_string(), 0.25)]
    );
    let mut local: Vec<String> = db
        .final_metrics("j")
        .unwrap()
        .into_iter()
        .map(|(m, _)| m)
        .collect();
    local.sort();
    assert_eq!(local, ["indexed_before", "marked", "older_binary", "open"]);
}
