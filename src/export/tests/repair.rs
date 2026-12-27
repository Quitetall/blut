// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary's first repair round (R1): the launch judge's
//! restriction epoch, experiment names, runtime tightenings, a rejudge
//! racing a tightening, and what the sweep covers (docs/EXPORT_BOUNDARY.md
//! §4.2, §5.3, §5.7, §7.1, §9), against real stores in a temporary data
//! directory.

use std::sync::Arc;

use super::*;
use crate::custody::gate::{JudgedLaunch, LaunchJudge, StoreJudge};
use crate::custody::sweep::{Mode, migrate, sweep, validation_is_fresh};
use blut_types::trust::{CustodyFile, FileRead, JobCustody, StatRead};

/// Whether the sidecars admit `job` off the box now:
/// [`JobCustody::of_record`] over its files and the stores as they are.
pub(super) fn sidecar_admits(w: &World, job: &str) -> bool {
    let dir = w.job_dir(job);
    let mut read =
        |file: CustodyFile| FileRead::of(std::fs::read_to_string(file.path(&dir, &w.stores.data)));
    let stat = |path: &Path| match std::fs::metadata(path) {
        Ok(meta) => StatRead::Found(crate::datasets_db::stat_identity(&meta)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => StatRead::Missing,
        Err(_) => StatRead::Unreadable,
    };
    JobCustody::of_record(job, &mut read, &stat).allows_off_box()
}

/// Whether the log of `job` holds a `Revoked`.
pub(super) fn revoked(w: &World, job: &str) -> bool {
    read_log(&w.job_dir(job))
        .unwrap()
        .iter()
        .any(|entry| matches!(entry, LogEntry::Revoked { .. }))
}

/// A corpus record of the bytes `h('c')` in its own folder, and an Open job
/// granted it.
pub(super) fn corpus_and_job(w: &World, job: &str) -> crate::datasets_db::DatasetRecord {
    let file = w.file("corpus/x.jsonl", "x");
    let corpus = w.record("corpus", &h('c'), file.parent().unwrap(), 1, None);
    w.launch(
        job,
        Verdict::Open,
        vec![Grant::Record {
            id: corpus.id.clone(),
            sha256: h('c'),
        }],
        vec![Read::Record {
            value: corpus.id.clone(),
        }],
        serde_json::json!({"data": "corpus"}),
    );
    corpus
}

/// R1.3: the launch judge's restriction epoch was the dataset registry's
/// alone. A model-registry write changes what the judge answers (a hash is
/// content-open only while every tenant it is registered under is
/// internal) yet left the epoch where it was, so a launch judged before it
/// and recorded after it was not judged again.
#[test]
fn a_model_registry_write_moves_the_launch_judges_epoch() {
    let w = World::new();
    w.model(&h('a'), DEV);
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    let judge = StoreJudge::new(w.stores.clone());
    let before = judge.restriction_epoch();
    w.model(&h('b'), "clinical/prod");
    assert_ne!(judge.restriction_epoch(), before);
    let moved = judge.restriction_epoch();
    w.add_url_root("https://open.example.org/");
    assert_ne!(
        judge.restriction_epoch(),
        moved,
        "the registry moves it too"
    );
}

/// R1.4: `admit_experiment` minted any name under an internal tenant: a
/// withheld job's id, a 377-character hex run, a restricted record's name.
/// An experiment name leaves only as one word of the label grammar, not
/// id-shaped, that names no withheld record.
#[test]
fn an_experiment_name_leaves_only_as_a_word_that_names_nothing_withheld() {
    let w = World::new();
    let ward = w.file("ward/x.edf", "x");
    w.record(
        "chb01_03",
        &h('d'),
        ward.parent().unwrap(),
        1,
        Some(r#"{"clinical":true}"#),
    );
    let clinical = job(7);
    w.clinical_job(&clinical);
    let boundary = w.boundary();
    let long = "a".repeat(377);
    for name in [
        clinical.as_str(),
        "20270101-000000-000000001",
        long.as_str(),
        "chb01_03",
        "follow-up-of-chb01_03",
        "ward run",
        "../x",
        "",
    ] {
        assert!(
            boundary.admit_experiment(DEV, name).is_none(),
            "{name:?} was admitted"
        );
    }
    for name in ["lr-sweep", "warmup_v2", "chb-baseline"] {
        assert!(
            boundary.admit_experiment(DEV, name).is_some(),
            "{name:?} was withheld"
        );
    }
    assert!(
        boundary
            .admit_experiment("clinical/prod", "lr-sweep")
            .is_none()
    );
}

/// R1.7: a runtime gate tightened an upstream job A by appending to A's own
/// log only. No store file changed, so the validation stayed fresh, and a
/// dependent job B (granted A) stayed admitted by the sidecars while the
/// exports withheld it. A tightening sweeps what rests on the job.
#[test]
fn a_runtime_tightening_sweeps_what_rests_on_the_job() {
    let w = World::new();
    let (a, b) = (job(1), job(2));
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    w.run_row(&a, DEV, None);
    let judged = JudgedLaunch::judge_by(
        Arc::new(StoreJudge::new(w.stores.clone())),
        &a,
        &w.job_dir(&a),
        &crate::tenant::Tenant::parse(DEV).unwrap(),
        LaunchInputs::default(),
        None,
        &[],
    );
    assert_eq!(judged.verdict(), &Verdict::Open);
    judged.record_in(&w.db).unwrap();
    let run = judged.run_custody();
    w.launch(
        &b,
        Verdict::Open,
        vec![Grant::Job(a.clone())],
        vec![Read::Run { value: a.clone() }],
        serde_json::json!({}),
    );
    migrate(&w.stores).unwrap();
    assert!(w.allows_job(&b) && sidecar_admits(&w, &b));

    run.tighten(
        crate::custody::Cause::Node { node: "n".into() },
        vec![Reason {
            code: ReasonCode::UnknownPath,
            origin: None,
            pointer: "/0".into(),
        }],
    )
    .unwrap();
    assert!(!w.allows_job(&b));
    assert!(
        !sidecar_admits(&w, &b),
        "B rests on A, tightened at runtime"
    );
    assert!(revoked(&w, &b));
    assert!(validation_is_fresh(&w.stores), "the sweep validated again");
}

/// R1.8: `blut export rejudge` appended `Rejudged{open}` without regard to
/// what the log gained while it judged, so a node-start tightening appended
/// meanwhile was cleared, the job exported, and a second rejudge opened it
/// again. The entry covers only the entries it judged.
#[test]
fn a_tightening_appended_while_a_rejudge_judges_stands() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    let dir = w.job_dir(&id);
    let mut judge = |rejudging: &crate::custody::attest::Rejudging<'_>| {
        append_log(
            &dir,
            &LogEntry::Tightened {
                at_unix: 2,
                cause: crate::custody::Cause::Node { node: "n".into() },
                reasons: vec![Reason {
                    code: ReasonCode::Unjudgeable,
                    origin: None,
                    pointer: "/0".into(),
                }],
            },
        )
        .unwrap();
        crate::custody::attest::recorded_judge(rejudging)
    };
    let after = crate::custody::attest::rejudge(&w.stores, &id, "owner", &mut judge).unwrap();
    assert_eq!(after, VerdictWord::Restricted);
    assert!(!w.allows_job(&id));
    // A second rejudge keeps the tightening's reason: it never wears off.
    let again = crate::custody::attest::rejudge(
        &w.stores,
        &id,
        "owner",
        &mut crate::custody::attest::recorded_judge,
    )
    .unwrap();
    assert_eq!(again, VerdictWord::Restricted);
    assert!(!w.allows_job(&id));
}

/// R1.9: the sweep re-judged only the jobs the index mirrors, while the
/// sidecars admitted any job directory with an Open record under a fresh
/// validation. A job whose mirror rows were lost (an index recreated, a
/// reindex that skipped it) was never revoked. The validation names the
/// jobs it covered, and the sidecars admit no other.
#[test]
fn the_sidecars_admit_only_the_jobs_the_last_sweep_covered() {
    let w = World::new();
    let b = job(1);
    let corpus = corpus_and_job(&w, &b);
    migrate(&w.stores).unwrap();
    assert!(sidecar_admits(&w, &b));
    // The index loses its mirror of B.
    let index = rusqlite::Connection::open(&w.stores.lineage).unwrap();
    for table in ["custody_records", "custody_reads", "custody_grants"] {
        index
            .execute(&format!("DELETE FROM {table} WHERE job_id = ?1"), [&b])
            .unwrap();
    }
    drop(index);
    w.raw_registry_write(
        "UPDATE datasets SET metadata = '{\"clinical\":true}' WHERE id = ?1",
        [&corpus.id],
    );
    for mode in [Mode::Quick, Mode::Full] {
        let swept = sweep(&w.stores, mode).unwrap();
        assert!(swept.validated, "{swept:?}");
        assert!(!w.allows_job(&b));
        assert!(!sidecar_admits(&w, &b), "{mode:?}: no sweep covered B");
    }
}

/// R1.10: the validation named each store by its path alone. A registry
/// replaced in place (a staged copy renamed over it) whose epoch reached the
/// validated one got a quick sweep over its change rows after that number,
/// missing the earlier row that made the granted corpus clinical.
#[test]
fn a_registry_replaced_in_place_makes_the_next_sweep_full() {
    let w = World::new();
    let b = job(1);
    let corpus = corpus_and_job(&w, &b);
    migrate(&w.stores).unwrap();
    assert!(sidecar_admits(&w, &b));
    let validated = {
        let conn = rusqlite::Connection::open(&w.stores.datasets).unwrap();
        crate::custody::schema::restriction_epoch(&conn, crate::custody::schema::Store::Registry)
            .unwrap()
            .unwrap()
    };
    // A registry staged elsewhere: the corpus clinical first, then writes
    // until its epoch is past the validated one.
    let staged = w.dir.path().join("staged.db");
    let conn = crate::datasets_db::open_at(&staged).unwrap();
    conn.execute(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES (?1, 'corpus', 'jsonl', ?2, ?3, 1, NULL, 1, \
         '{\"clinical\":true}')",
        rusqlite::params![
            corpus.id,
            corpus.source_path.to_str().unwrap(),
            corpus.sha256
        ],
    )
    .unwrap();
    for n in 0..=validated {
        conn.execute(
            "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
             created_at, metadata) VALUES (?1, ?1, 'jsonl', ?2, ?3, 1, NULL, 1, NULL)",
            rusqlite::params![
                format!("filler-{n}"),
                format!("/nowhere/filler-{n}"),
                format!("{n:064x}")
            ],
        )
        .unwrap();
    }
    drop(conn);
    std::fs::rename(&staged, &w.stores.datasets).unwrap();
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.full, "{swept:?}");
    assert!(!w.allows_job(&b));
    assert!(!sidecar_admits(&w, &b));
    assert!(revoked(&w, &b));
}

/// R1.10: a registry restored from a backup of itself (the same database,
/// so the same generation) and written to until its epoch reached the
/// validated one had lost the open root the job was granted by; the quick
/// sweep read only the rows after the validated epoch. The validation
/// records the history of the change rows it covered.
#[test]
fn a_registry_restored_from_a_backup_makes_the_next_sweep_full() {
    let w = World::new();
    let b = job(1);
    let data = w.file("open/x.jsonl", "x");
    let root = data.parent().unwrap().to_path_buf();
    drop(w.registry());
    let backup = w.dir.path().join("backup.db");
    std::fs::copy(&w.stores.datasets, &backup).unwrap();
    w.add_root(&root);
    w.launch(
        &b,
        Verdict::Open,
        vec![Grant::Root(root.clone())],
        vec![Read::Path {
            value: data.clone(),
            stat: None,
        }],
        serde_json::json!({"data": data}),
    );
    migrate(&w.stores).unwrap();
    assert!(w.allows_job(&b) && sidecar_admits(&w, &b));
    std::fs::copy(&backup, &w.stores.datasets).unwrap();
    // As many writes as the backup lacks.
    w.raw_registry_write(
        "INSERT INTO judged_env (name) VALUES ('BLUT_R110_FILLER')",
        [],
    );
    assert!(!w.allows_job(&b));
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.full, "{swept:?}");
    assert!(!sidecar_admits(&w, &b));
    assert!(revoked(&w, &b));
}

/// R1.11: a change to `judged_env` kept the sweep quick and reached no job.
/// A job launched with a variable in its stage environment that the owner
/// now judges ran with its value unjudged (only its digest is kept, so it
/// cannot be judged again), and stayed Open. Such a job is withheld; a job
/// whose launch judged the variable, or whose environment lacked it, stays.
#[test]
fn a_new_judged_env_name_withholds_the_jobs_whose_environment_held_it() {
    let w = World::new();
    let (held, judged, without) = (job(1), job(2), job(3));
    let launch = |job: &str, names: &[&str], env_input: bool| {
        w.run_row(job, DEV, None);
        let base = LaunchBase {
            env_names: names.iter().map(|n| n.to_string()).collect(),
            ..LaunchBase::default()
        };
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, serde_json::json!({}));
        if env_input {
            inputs.push(
                Origin::Env {
                    name: "TUH_ROOT".into(),
                },
                serde_json::json!("/open/tuh-mirror"),
            );
        }
        record_launch(
            &w.job_dir(job),
            &Launch {
                job_id: job,
                tenant: &crate::tenant::Tenant::parse(DEV).unwrap(),
                base: &base,
                inputs: &inputs,
                judgement: &Judgement {
                    verdict: Verdict::Open,
                    grants: vec![],
                    reads: vec![],
                    leaves: Default::default(),
                },
                restriction_epoch: 0,
                minted_unix: 1,
            },
            &w.db,
        )
        .unwrap();
    };
    launch(&held, &["HOME", "TUH_ROOT"], false);
    launch(&judged, &["HOME", "TUH_ROOT"], true);
    launch(&without, &["HOME"], false);
    migrate(&w.stores).unwrap();
    for job in [&held, &judged, &without] {
        assert!(sidecar_admits(&w, job), "{job}");
    }
    w.raw_registry_write("INSERT INTO judged_env (name) VALUES ('TUH_ROOT')", []);
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.validated, "{swept:?}");
    assert!(!w.allows_job(&held));
    assert!(!sidecar_admits(&w, &held));
    for job in [&judged, &without] {
        assert!(w.allows_job(job), "{job}");
        assert!(sidecar_admits(&w, job), "{job}");
    }
}
