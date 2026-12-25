// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Custody state after launch (docs/EXPORT_BOUNDARY.md §5.4, §5.6, §5.7,
//! §6.2, §6.4, §9): what a prune, a reindex, a rejudge and a runtime read
//! leave behind, a status line of a job that is not Open, the bytes of a
//! withheld artifact's file, and a record under an old spelling of the
//! jobs root, against real stores in a temporary data directory.

use super::repair::{revoked, sidecar_admits};
use super::*;
use crate::custody::sweep::{Mode, migrate, sweep, validation_is_fresh};

/// The effective custody the index's mirror holds for `job`.
fn mirrored(w: &World, job: &str) -> VerdictWord {
    w.db.custody_row(job).unwrap().unwrap().effective
}

/// G13: once a job directory is pruned, the mirror is the only custody
/// authority left, and nothing synced it before the prune. A job a runtime
/// gate tightened, whose sweep stopped before it set the mirror and whose
/// run ended without an ingest, was withheld with its directory and allowed
/// without it. The prune mirrors the record, the effective custody and the
/// custody inputs first, as the directory holds them.
#[test]
fn a_prune_mirrors_the_custody_its_directory_held() {
    let w = World::new();
    let (tightened, open) = (job(1), job(2));
    w.open_job(&tightened);
    w.open_job(&open);
    tighten(&w, &tightened, ReasonCode::UnknownPath);
    assert!(!w.allows_job(&tightened));
    assert_eq!(
        mirrored(&w, &tightened),
        VerdictWord::Open,
        "no sweep set it"
    );

    for id in [&tightened, &open] {
        let now_restricted =
            crate::custody::record::mirror_before_prune(&w.boundary(), &w.job_dir(id)).unwrap();
        assert_eq!(now_restricted, id == &tightened, "{id}");
        w.prune(id);
    }
    assert!(!w.allows_job(&tightened), "pruned, it stays withheld");
    assert_eq!(mirrored(&w, &tightened), VerdictWord::Restricted);
    assert!(
        w.db.custody_pending().unwrap().contains(&tightened),
        "what rests on it is left for the sweep"
    );
    assert!(w.allows_job(&open), "{:?}", w.reasons(&open));
    assert_eq!(mirrored(&w, &open), VerdictWord::Open);
}

/// G13: a reindex or an ingest that read a job's log before a sweep revoked
/// it wrote its stale Open over the revocation (INSERT OR REPLACE), and the
/// directory could be pruned before the next sweep. A mirror never loosens:
/// only the owner's act opens a job the index holds restricted.
#[test]
fn a_mirror_never_loosens_a_job_the_index_holds_restricted() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    w.db.set_custody_effective(&id, VerdictWord::Restricted)
        .unwrap();
    // An ingest of the log as it was before the revocation reached it.
    crate::lineage_db::mirror_job_custody(&w.db, &w.job_dir(&id));
    assert_eq!(mirrored(&w, &id), VerdictWord::Restricted);
    assert!(!w.allows_job(&id));

    // The owner's rejudge opens it.
    let opened = crate::custody::attest::rejudge(&w.stores, &id, "owner", &mut open_judge).unwrap();
    assert_eq!(opened, VerdictWord::Open);
    assert_eq!(mirrored(&w, &id), VerdictWord::Open);
    w.ingest_and_prune(&id);
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
}

/// G14, AL-P13: a pruned job whose runtime additions no ingest mirrored
/// (the run was killed and its directory pruned, or ingest failed before
/// it mirrored them) read what nobody knows at runtime. §6.2 item 5: a
/// runtime addition that cannot be read withholds the job. The predicate
/// withholds it, and the sweep re-judges and revokes it in the mirror, so
/// the sidecars hold it too.
#[test]
fn a_pruned_job_whose_runtime_inputs_were_never_mirrored_is_withheld() {
    let w = World::new();
    let rec = w.file("site/sub/x.edf", "x");
    w.add_root(rec.parent().unwrap().parent().unwrap());
    let (unmirrored, mirrored_job) = (job(1), job(2));
    for id in [&unmirrored, &mirrored_job] {
        w.open_job(id);
        let read = Read::Path {
            value: rec.clone(),
            stat: None,
        };
        spawn(&w, id, serde_json::json!({"data": "x.edf"}), read);
    }
    w.prune(&unmirrored);
    w.ingest_and_prune(&mirrored_job);
    assert!(!w.allows_job(&unmirrored));
    assert!(
        codes(&w.reasons(&unmirrored)).contains(&ReasonCode::Store),
        "{:?}",
        w.reasons(&unmirrored)
    );
    assert!(
        w.allows_job(&mirrored_job),
        "{:?}",
        w.reasons(&mirrored_job)
    );

    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.validated, "{first:?}");
    assert!(first.swept.revoked.contains(&unmirrored), "{first:?}");
    assert!(!first.swept.revoked.contains(&mirrored_job), "{first:?}");
    assert_eq!(mirrored(&w, &unmirrored), VerdictWord::Restricted);
}

/// G15: `blut export rejudge` that found an upstream job Restricted set
/// the mirror but neither made the validation stale nor swept, so the
/// sidecars kept admitting a job granted it until some unrelated registry
/// write. A rejudge that restricts a job marks the validation stale, and
/// the sweep the command runs then revokes what rests on it.
#[test]
fn a_rejudge_that_restricts_a_job_holds_the_sidecars_until_a_sweep() {
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (a, b) = (job(1), job(2));
    w.open_job(&a);
    w.launch(
        &b,
        Verdict::Open,
        vec![Grant::Job(a.clone())],
        vec![Read::Run { value: a.clone() }],
        serde_json::json!({}),
    );
    migrate(&w.stores).unwrap();
    assert!(validation_is_fresh(&w.stores));
    assert!(sidecar_admits(&w, &b));

    let mut judge = |_: &crate::custody::attest::Rejudging<'_>| {
        Ok(Judgement {
            verdict: restricted(ReasonCode::UnknownPath),
            grants: Vec::new(),
            reads: Vec::new(),
            leaves: Default::default(),
        })
    };
    let after = crate::custody::attest::rejudge(&w.stores, &a, "owner", &mut judge).unwrap();
    assert_eq!(after, VerdictWord::Restricted);
    assert!(!w.allows_job(&b));
    assert!(!validation_is_fresh(&w.stores));
    assert!(!sidecar_admits(&w, &b), "B rests on A, rejudged Restricted");

    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.validated, "{swept:?}");
    assert!(revoked(&w, &b));
    assert!(!sidecar_admits(&w, &b));
}

/// AL-P12: a job that read, at runtime, a path inside an upstream job's
/// directory carries no grant or read naming that job, so a tightening of
/// the upstream job never reached it: the predicate withheld it while the
/// sidecars, under a fresh validation, admitted it. The sweep reaches the
/// jobs that read at, inside or around the tightened job's directory.
#[test]
fn a_tightening_reaches_a_job_that_read_inside_its_directory_at_runtime() {
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (a, b, unrelated) = (job(1), job(2), job(3));
    for id in [&a, &b, &unrelated] {
        w.open_job(id);
    }
    let output = w.job_dir(&a).join("stages").join("0-train").join("out.bin");
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    std::fs::write(&output, "o").unwrap();
    let read = Read::Path {
        value: output,
        stat: None,
    };
    spawn(&w, &b, serde_json::json!({"data": "out.bin"}), read);
    migrate(&w.stores).unwrap();
    assert!(w.allows_job(&b), "{:?}", w.reasons(&b));
    assert!(sidecar_admits(&w, &b));

    tighten(&w, &a, ReasonCode::UnknownPath);
    crate::custody::sweep::after_tightening(&w.stores, &a);
    assert!(!w.allows_job(&b));
    assert!(validation_is_fresh(&w.stores), "the sweep validated again");
    assert!(
        !sidecar_admits(&w, &b),
        "B read inside A's directory at runtime"
    );
    assert!(revoked(&w, &b));
    assert!(sidecar_admits(&w, &unrelated));
}

/// allowlist-audit.md: four records lay inside withheld jobs' directories
/// under the pre-0.4 spelling of the jobs root
/// (`~/.local/share/lamu/train-jobs/<job>/...`), which no longer exists,
/// and were allowed: the judge matched a record's path against the current
/// jobs root alone. Every spelling the root has had counts (the ones
/// `paths::jobs_dir_spellings` names, here a root `jobs-before`), and so
/// does any folder named `train-jobs` followed by a job id.
#[test]
fn a_record_under_an_old_spelling_of_the_jobs_root_is_withheld_with_its_job() {
    let w = World::new();
    let (clinical, open) = (job(1), job(2));
    w.clinical_job(&clinical);
    w.open_job(&open);
    let pre04 = w.dir.path().join("home/.local/share/lamu/train-jobs");
    let before = w.dir.path().join("jobs-before");
    let knight = w.record(
        "knight",
        &h('1'),
        &pre04
            .join(&clinical)
            .join("stages/0-materialize_corpus/dataset.jsonl"),
        1,
        None,
    );
    let moved = w.record(
        "moved",
        &h('2'),
        &before.join(&clinical).join("out.jsonl"),
        1,
        None,
    );
    let beside = w.record(
        "beside",
        &h('3'),
        &pre04
            .join(&open)
            .join("stages/0-materialize_corpus/dataset.jsonl"),
        1,
        None,
    );
    let mut boundary = w.boundary();
    boundary.old_job_roots.push(before.clone());
    for record in [&knight, &moved] {
        assert!(
            !boundary.allows(Subject::Dataset(record)).unwrap(),
            "{}",
            record.name
        );
        assert!(
            codes(&boundary.why(&record.id).unwrap()).contains(&ReasonCode::WithheldJob),
            "{}: {:?}",
            record.name,
            boundary.why(&record.id)
        );
    }
    assert!(
        boundary.allows(Subject::Dataset(&beside)).unwrap(),
        "an Open job's directory: {:?}",
        boundary.why(&beside.id)
    );
    // The job of each, by any spelling.
    assert_eq!(
        boundary.job_holding(&before.join(&clinical).join("x")),
        Some(clinical.clone())
    );
    assert_eq!(boundary.job_holding(&before), None);
}

/// A read at or around one spelling of the jobs root reads the job
/// directories in that spelling, not every spelling's: a job that read the
/// stores' own root is not withheld for a withheld job's directory under
/// an old root it never read, and one that read the old root is.
#[test]
fn a_read_around_one_spelling_of_the_jobs_root_reads_only_its_jobs() {
    let stranger = "20261101-000000-000000777";
    for old in [false, true] {
        let w = World::new();
        let before = w.dir.path().join("jobs-before");
        std::fs::create_dir_all(before.join(stranger)).unwrap();
        let read = if old {
            before.clone()
        } else {
            w.stores.jobs.clone()
        };
        let reader = job(1);
        w.launch(
            &reader,
            Verdict::Open,
            vec![],
            vec![Read::Path {
                value: read.clone(),
                stat: None,
            }],
            serde_json::json!({ "data": read }),
        );
        let mut boundary = w.boundary();
        boundary.old_job_roots.push(before.clone());
        let reasons = boundary.why(&reader).unwrap();
        assert_eq!(
            boundary.allows(Subject::Job(&reader)).unwrap(),
            !old,
            "{}: {reasons:?}",
            read.display()
        );
        assert_eq!(
            reasons
                .iter()
                .any(|reason| reason.detail.contains(stranger)),
            old,
            "{reasons:?}"
        );
    }
}

/// AL-W4: the bytes of a file of a withheld job's artifact were known to
/// no authority by their own digest (only through `artifact_digests`), so
/// the judge answered "unknown hash", which a remote GUI's workspace
/// answer served. A file digest is judged by the artifacts that hold it,
/// and a hash any store knows is told apart from one none knows.
#[test]
fn a_file_digest_is_judged_by_the_artifacts_that_hold_it() {
    let w = World::new();
    let (clinical, open, reuser) = (job(1), job(2), job(3));
    w.clinical_job(&clinical);
    w.open_job(&open);
    w.open_job(&reuser);
    w.art(&clinical, 0, &h('a'), Some(&[&h('1')]));
    w.art(&open, 0, &h('b'), Some(&[&h('2')]));
    // Held only by a cache hit: no job here computed it.
    w.art(&reuser, 0, &h('c'), Some(&[]));
    w.db.mark_artifact_reused(&reuser, 0, true).unwrap();
    let boundary = w.boundary();
    let allows = |hash: &str| boundary.allows(Subject::Hash(hash)).unwrap();
    let knows = |hash: &str| boundary.knows_hash(hash).unwrap();

    assert!(!allows(&h('1')));
    assert!(knows(&h('1')));
    assert!(
        codes(&boundary.why(&h('1')).unwrap()).contains(&ReasonCode::WithheldJob),
        "{:?}",
        boundary.why(&h('1'))
    );
    assert!(
        allows(&h('2')),
        "a file only open artifacts hold is open as they are: {:?}",
        boundary.why(&h('2'))
    );
    assert!(!allows(&h('c')) && knows(&h('c')));
    assert!(!allows(&h('9')) && !knows(&h('9')), "no store knows it");
}

/// G16: the published `blut-notify` 0.4.0-alpha.1 classes a status line by
/// its job's tenant and the line's own `data_class`, and never reads the
/// custody record, so it sent the lines of a v2 job that is not Open in an
/// open tenant off the box. The status writer stamps every line of such a
/// job `"data_class":"restricted"`, reading the job's custody again at each
/// lifecycle line; an Open job's lines carry no stamp.
#[tokio::test]
async fn status_lines_of_a_job_that_is_not_open_say_so() {
    use crate::framework::status::{StageEvent, StatusHub, spawn_status_writer_checked};
    let w = World::new();
    let (open, clinical, tightened, unrecorded) = (job(1), job(2), job(3), job(4));
    w.open_job(&open);
    w.clinical_job(&clinical);
    w.open_job(&tightened);
    std::fs::create_dir_all(w.job_dir(&unrecorded)).unwrap();
    let begin = |name: &str| StageEvent::StageBegin {
        node_idx: 0,
        stage_name: name.into(),
        input_hash: crate::framework::artifact::ContentHash::of_bytes(b"i"),
        input_content_ids: Vec::new(),
    };
    let lines = |dir: &Path| -> Vec<serde_json::Value> {
        std::fs::read_to_string(dir.join("status.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    for id in [&open, &clinical, &tightened, &unrecorded] {
        let dir = w.job_dir(id);
        let (hub, rx) = StatusHub::new();
        let writer = spawn_status_writer_checked(&hub, rx, &dir).unwrap();
        hub.emit(begin("first"));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while lines(&dir).is_empty() {
            assert!(std::time::Instant::now() < deadline, "{id}: no line");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        if id == &tightened {
            tighten(&w, id, ReasonCode::UnknownPath);
        }
        hub.emit(begin("second"));
        drop(hub);
        writer.await.unwrap().unwrap();
        let written = lines(&dir);
        let classes: Vec<Option<&str>> = written
            .iter()
            .map(|line| line["data_class"].as_str())
            .collect();
        let expected = if id == &open {
            vec![None, None]
        } else if id == &tightened {
            vec![None, Some("restricted")]
        } else {
            vec![Some("restricted"), Some("restricted")]
        };
        assert_eq!(classes, expected, "{id}");
    }
}
