// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The custody-state findings of the export allowlist's review (STATE-1 to
//! STATE-5): where the export predicate and the sweep the sidecars trust
//! disagreed (docs/EXPORT_BOUNDARY.md §5.6, §6.2, §6.4, §9), against real
//! stores in a temporary data directory.

use super::repair::{revoked, sidecar_admits};
use super::*;
use crate::custody::sweep::{Mode, migrate, sweep, validation_is_fresh};

/// A clinical record named `wardname`, registered by raw SQL as another
/// process would: no sweep after it.
fn withhold_wardname(w: &World) {
    let ward = w.file("ward/x.edf", "x");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardname', 'edf', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [ward.to_str().unwrap(), h('e').as_str()],
    );
}

/// The stores the sweep reads, made.
fn stores_made(w: &World) {
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
}

/// STATE-1: the predicate judges a record by the artifacts holding its
/// bytes, and an artifact by the bytes of its files, but the sweep reached
/// from a tightened job only its outputs. A job granted an open copy of the
/// job's checkpoint file (by record, or by the file's hash) was withheld by
/// the predicate and stayed covered, so the sidecars admitted it. The
/// sweep's reach is closed over the bytes now.
#[test]
fn a_tightening_reaches_a_job_granted_a_copy_of_its_files() {
    let w = World::new();
    stores_made(&w);
    let (producer, by_record, by_hash, unrelated) = (job(1), job(2), job(3), job(4));
    w.open_job(&producer);
    let file_sha = h('f');
    w.art(&producer, 0, &h('a'), Some(&[&file_sha]));
    // An open record of the checkpoint file's bytes, registered after the
    // artifact was produced: a copy of it.
    let copy = w.file("copies/model.bin", "m");
    let record = w.record("ckpt-copy", &file_sha, &copy, 2000, None);
    w.launch(
        &by_record,
        Verdict::Open,
        vec![Grant::Record {
            id: record.id.clone(),
            sha256: file_sha.clone(),
        }],
        vec![Read::Record {
            value: record.id.clone(),
        }],
        serde_json::json!({"init": "dataset://ckpt-copy"}),
    );
    w.launch(
        &by_hash,
        Verdict::Open,
        vec![Grant::Hash {
            h: file_sha.clone(),
            via_job: String::new(),
        }],
        vec![Read::Hash {
            value: file_sha.clone(),
        }],
        serde_json::json!({"init": format!("sha256:{file_sha}")}),
    );
    w.open_job(&unrelated);
    let first = migrate(&w.stores).unwrap();
    assert!(
        first.swept.validated && first.swept.revoked.is_empty(),
        "{first:?}"
    );
    for id in [&by_record, &by_hash, &unrelated] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
        assert!(sidecar_admits(&w, id), "{id}");
    }

    tighten(&w, &producer, ReasonCode::UnknownPath);
    // The predicate withholds both at once ...
    assert!(!w.record_allowed(&record));
    assert!(!w.allows_job(&by_record), "{by_record}");
    assert!(!w.allows_job(&by_hash), "{by_hash}");
    // ... and the next sweep reaches them through the bytes.
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(!swept.full && swept.validated, "{swept:?}");
    let mut revoked_now = swept.revoked.clone();
    revoked_now.sort();
    assert_eq!(
        revoked_now,
        [producer.clone(), by_record.clone(), by_hash.clone()],
        "{swept:?}"
    );
    for id in [&by_record, &by_hash] {
        assert!(revoked(&w, id), "{id}");
        assert!(!sidecar_admits(&w, id), "{id}");
    }
    assert!(sidecar_admits(&w, &unrelated));
}

/// STATE-2: the name rule ran only in the sweep, so between a record being
/// withheld and the next sweep the predicate allowed an Open job whose
/// inputs spelled its name, and an export (which runs no sweep) sent it.
/// The predicate holds the name rule itself now, over the job directory's
/// inputs or the index's mirror of them, and the sweep re-judges with it.
/// A job spelling its own open output (a record in its own directory,
/// judged by the job) stays allowed: no cycle.
#[test]
fn a_record_withheld_after_launch_withholds_a_job_spelling_it_before_any_sweep() {
    let w = World::new();
    stores_made(&w);
    let (named, pruned, unrelated, own) = (job(1), job(2), job(3), job(4));
    for id in [&named, &pruned] {
        w.launch(
            id,
            Verdict::Open,
            vec![],
            vec![],
            serde_json::json!({"note": "train on\nWardname"}),
        );
    }
    w.ingest_and_prune(&pruned);
    w.launch(
        &unrelated,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "nWardnames"}),
    );
    w.launch(
        &own,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"out": "own-out.jsonl"}),
    );
    let output = w.file(
        &format!("train-jobs/{own}/stages/0-train/own-out.jsonl"),
        "{}",
    );
    w.record("own-out", &h('7'), &output, 3, None);
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.validated, "{first:?}");
    for id in [&named, &pruned, &unrelated, &own] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }

    withhold_wardname(&w);
    // No sweep has run: the predicate withholds them itself.
    for id in [&named, &pruned] {
        assert!(!w.allows_job(id), "{id}");
        assert!(
            codes(&w.reasons(id)).contains(&ReasonCode::RestrictedRecord),
            "{id}: {:?}",
            w.reasons(id)
        );
    }
    assert!(w.allows_job(&unrelated), "{:?}", w.reasons(&unrelated));
    assert!(w.allows_job(&own), "{:?}", w.reasons(&own));
    // The sweep revokes exactly what the predicate withholds.
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.validated, "{swept:?}");
    let mut revoked_now = swept.revoked.clone();
    revoked_now.sort();
    assert_eq!(revoked_now, [named.clone(), pruned], "{swept:?}");
    assert!(!sidecar_admits(&w, &named));
    assert!(sidecar_admits(&w, &unrelated));
    assert!(sidecar_admits(&w, &own));
}

/// The name rule judges the records a job's inputs spell by every other
/// rule, so two Open jobs whose inputs spell each other's registered
/// outputs (a base name every stage writes) are no cycle, which would
/// withhold both, and stay allowed. A job spelling its own output, marked
/// restricted, is withheld.
#[test]
fn jobs_spelling_each_others_outputs_are_no_cycle() {
    let w = World::new();
    let (a, b, marked) = (job(1), job(2), job(3));
    let outputs = [
        (&a, "dataset.jsonl", None),
        (&b, "dataset.jsonl", None),
        (&marked, "ward-out.jsonl", Some(r#"{"clinical":true}"#)),
    ];
    for (n, (id, name, metadata)) in outputs.into_iter().enumerate() {
        w.launch(
            id,
            Verdict::Open,
            vec![],
            vec![],
            serde_json::json!({ "out": name }),
        );
        let out = w.file(&format!("train-jobs/{id}/stages/0-train/{name}"), "{}");
        w.record(
            &format!("out-{n}"),
            &h(char::from(b'1' + n as u8)),
            &out,
            3,
            metadata,
        );
    }
    for id in [&a, &b] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }
    assert!(!w.allows_job(&marked));
}

/// A job launched Open in [`DEV`] whose stage environment held `names`; with
/// `judged`, its launch judged the value of `TUH_ROOT`.
fn launch_with_env(w: &World, job: &str, names: &[&str], judged: bool) {
    w.run_row(job, DEV, None);
    let base = LaunchBase {
        env_names: names.iter().map(|n| n.to_string()).collect(),
        ..LaunchBase::default()
    };
    let mut inputs = LaunchInputs::default();
    inputs.push(Origin::RecipeArgs, serde_json::json!({}));
    if judged {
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
}

/// STATE-3 (environment): the predicate held a pruned job to the owner's
/// `judged_env` list not at all, while the sweep revoked every pruned job
/// on any new name. Ingest and the prune mirror the stage environment's
/// names and the judged ones into the index (`custody_env`), and the
/// predicate holds a pruned job to the list from the mirror: one whose
/// environment held a name it did not judge is withheld, and so is one
/// whose environment was never mirrored. The sweep re-judges only those.
#[test]
fn a_pruned_job_is_held_to_the_judged_env_list_by_its_mirror() {
    let w = World::new();
    stores_made(&w);
    let (held, judged, without, unmirrored) = (job(1), job(2), job(3), job(4));
    launch_with_env(&w, &held, &["HOME", "TUH_ROOT"], false);
    launch_with_env(&w, &judged, &["HOME", "TUH_ROOT"], true);
    launch_with_env(&w, &without, &["HOME"], false);
    launch_with_env(&w, &unmirrored, &["HOME"], false);
    for id in [&held, &judged, &without, &unmirrored] {
        w.ingest_and_prune(id);
    }
    // An index an older binary mirrored: the inputs, but no environment.
    rusqlite::Connection::open(&w.stores.lineage)
        .unwrap()
        .execute(
            "DELETE FROM custody_env WHERE job_id = ?1",
            [unmirrored.as_str()],
        )
        .unwrap();
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.validated, "{first:?}");
    for id in [&held, &judged, &without, &unmirrored] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }

    w.raw_registry_write("INSERT INTO judged_env (name) VALUES ('TUH_ROOT')", []);
    // No sweep has run: the predicate holds the rule itself.
    for id in [&held, &unmirrored] {
        assert!(!w.allows_job(id), "{id}");
        assert!(
            codes(&w.reasons(id)).contains(&ReasonCode::Unjudgeable),
            "{id}: {:?}",
            w.reasons(id)
        );
    }
    for id in [&judged, &without] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.validated, "{swept:?}");
    let mut revoked_now = swept.revoked.clone();
    revoked_now.sort();
    assert_eq!(revoked_now, [held, unmirrored], "{swept:?}");
    for id in [&judged, &without] {
        assert_eq!(
            w.db.custody_row(id).unwrap().unwrap().effective,
            VerdictWord::Open
        );
    }
}

/// STATE-3 (arguments): once a job's directory is pruned, the index's run
/// arguments (`args_json`) are all that is left of what it ran with, and
/// the predicate never held them to what its launch judged. A pruned job
/// whose index arguments hold a string none of its mirrored inputs hold is
/// withheld.
#[test]
fn a_pruned_jobs_index_arguments_must_be_what_its_launch_judged() {
    let w = World::new();
    let (same, diverging) = (job(1), job(2));
    let judged = serde_json::json!({"data": "open-corpus", "lr": 0.1});
    for id in [&same, &diverging] {
        w.launch(id, Verdict::Open, vec![], vec![], judged.clone());
    }
    w.run_row(&same, DEV, Some(&judged.to_string()));
    w.run_row(
        &diverging,
        DEV,
        Some(&serde_json::json!({"data": "open-corpus", "note": "never judged"}).to_string()),
    );
    // With its directory, the index's arguments must be one of its inputs.
    assert!(w.allows_job(&same), "{:?}", w.reasons(&same));
    assert!(!w.allows_job(&diverging));
    for id in [&same, &diverging] {
        w.ingest_and_prune(id);
    }
    // Without it, every string of them must be one its inputs held.
    assert!(w.allows_job(&same), "{:?}", w.reasons(&same));
    assert!(!w.allows_job(&diverging));
    assert!(
        codes(&w.reasons(&diverging)).contains(&ReasonCode::Store),
        "{:?}",
        w.reasons(&diverging)
    );
}

/// STATE-4: a cache-hit row of the bytes a job consumed counted the job as
/// their producer, so it read them as its own output and never checked
/// them: once the job that computed them was withheld, the consumer stayed
/// allowed. Only a computing row or an edge makes bytes a job's own.
#[test]
fn a_cache_hit_never_makes_the_bytes_it_reused_the_jobs_own() {
    let w = World::new();
    let (writer, reuser) = (job(1), job(2));
    w.open_job(&writer);
    w.art(&writer, 0, &h('c'), Some(&[]));
    w.open_job(&reuser);
    w.art(&reuser, 0, &h('c'), Some(&[]));
    w.db.mark_artifact_reused(&reuser, 0, true).unwrap();
    w.edge(&reuser, &h('c'), &h('d'));
    w.art(&reuser, 1, &h('d'), Some(&[]));
    assert!(w.allows_job(&reuser), "{:?}", w.reasons(&reuser));

    tighten(&w, &writer, ReasonCode::UnknownPath);
    assert!(!w.allows_hash(&h('c')));
    assert!(!w.allows_job(&reuser), "{reuser} consumed withheld bytes");
}

/// STATE-5: a Restricted launch is a job directory that is not Open, new
/// under the jobs root, so the predicate withholds at once an Open job
/// that reads at or around the root. Nothing told the sweep or the
/// sidecars: no store file changed, the launch left nothing pending, and
/// the validation stayed fresh, so the sidecars kept relaying the reader.
/// The launch leaves itself pending and makes the validation stale: every
/// sidecar holds until the next sweep, which revokes the reader.
#[test]
fn a_restricted_launch_holds_the_jobs_reading_around_the_jobs_root() {
    let w = World::new();
    stores_made(&w);
    let (reader, quiet, clinical) = (job(1), job(2), job(3));
    let root = w.stores.jobs.clone();
    w.launch(
        &reader,
        Verdict::Open,
        vec![],
        vec![Read::Path {
            value: root.clone(),
            stat: None,
        }],
        serde_json::json!({ "data": root }),
    );
    w.open_job(&quiet);
    let first = migrate(&w.stores).unwrap();
    assert!(
        first.swept.validated && first.swept.revoked.is_empty(),
        "{first:?}"
    );
    assert!(sidecar_admits(&w, &reader));
    assert!(sidecar_admits(&w, &quiet));

    w.clinical_job(&clinical);
    assert!(!w.allows_job(&reader));
    assert!(!validation_is_fresh(&w.stores), "every sidecar holds");
    assert!(!sidecar_admits(&w, &reader));
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(!swept.full && swept.validated, "{swept:?}");
    assert_eq!(swept.revoked, std::slice::from_ref(&reader), "{swept:?}");
    assert!(revoked(&w, &reader));
    assert!(!sidecar_admits(&w, &reader));
    assert!(sidecar_admits(&w, &quiet));
    assert!(!sidecar_admits(&w, &clinical));
    assert!(w.db.custody_pending().unwrap().is_empty());
}
