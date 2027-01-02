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
        let now_restricted = crate::custody::record::custody_before_prune(
            &w.stores,
            &w.boundary(),
            &w.job_dir(id),
            crate::custody::record::PruneStart::Whole,
        )
        .unwrap();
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
        boundary.jobs_holding(&before.join(&clinical).join("x")),
        vec![clinical.clone()]
    );
    assert!(boundary.jobs_holding(&before).is_empty());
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

// ----------------------------------------------------------------------
// Security review of d12c9e7e
// ----------------------------------------------------------------------

/// Review finding 1: the predicate places a read inside a job's directory
/// under any spelling of the jobs root and under any folder named
/// `train-jobs` followed by the job id, but the sweep reached only the
/// spellings it lists. A job that read the tightened job's directory under
/// an unlisted `train-jobs` folder, at launch or at runtime, was withheld
/// by the predicate and admitted by the sidecars.
#[test]
fn a_tightening_reaches_a_job_that_read_its_directory_under_an_unlisted_root() {
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (a, by_launch, at_runtime, unrelated) = (job(1), job(2), job(3), job(4));
    w.open_job(&a);
    w.open_job(&unrelated);
    // A copy of A's directory under an open root no spelling of the jobs
    // root names.
    let elsewhere = w.dir.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    w.add_root(&elsewhere);
    let copy = elsewhere
        .join("train-jobs")
        .join(&a)
        .join("stages/0-train/out.bin");
    w.launch(
        &by_launch,
        Verdict::Open,
        vec![],
        vec![Read::Path {
            value: copy.clone(),
            stat: None,
        }],
        serde_json::json!({ "data": copy }),
    );
    w.open_job(&at_runtime);
    let read = Read::Path {
        value: copy.clone(),
        stat: None,
    };
    spawn(
        &w,
        &at_runtime,
        serde_json::json!({"data": "out.bin"}),
        read,
    );
    migrate(&w.stores).unwrap();
    for id in [&by_launch, &at_runtime] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
        assert!(sidecar_admits(&w, id), "{id}");
    }

    tighten(&w, &a, ReasonCode::UnknownPath);
    crate::custody::sweep::after_tightening(&w.stores, &a);
    assert!(validation_is_fresh(&w.stores), "the sweep validated again");
    for id in [&by_launch, &at_runtime] {
        assert!(!w.allows_job(id), "{id}");
        assert!(!sidecar_admits(&w, id), "{id} read inside A's directory");
        assert!(revoked(&w, id), "{id}");
    }
    assert!(sidecar_admits(&w, &unrelated));
}

/// Review finding (round 3): the predicate judges a read as spelled and
/// canonical, but the sweep filed a reader under the job holding the
/// spelling only. A read spelled inside A's directory that resolves into
/// B's, or spelled under an open root that resolves to the jobs root (and
/// so holds B's directory), was withheld by the predicate when B was
/// tightened and admitted by the sidecars. A reader is filed under every
/// job its read reads.
#[cfg(unix)]
#[test]
fn a_tightening_reaches_a_read_that_resolves_into_its_directory() {
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (a, b, by_launch, at_runtime, around) = (job(1), job(2), job(3), job(4), job(5));
    w.open_job(&a);
    w.open_job(&b);
    w.open_job(&at_runtime);
    let out = w.job_dir(&b).join("stages/0-train/out.bin");
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::write(&out, "b").unwrap();
    std::os::unix::fs::symlink(w.job_dir(&b), w.job_dir(&a).join("link")).unwrap();
    let through_a = w.job_dir(&a).join("link/stages/0-train/out.bin");
    assert_eq!(
        std::fs::canonicalize(&through_a).unwrap(),
        std::fs::canonicalize(&out).unwrap()
    );
    // A link to the jobs root under an open root.
    let elsewhere = w.dir.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    w.add_root(&elsewhere);
    let jobs_root = w.job_dir(&a).parent().unwrap().to_path_buf();
    std::os::unix::fs::symlink(&jobs_root, elsewhere.join("jobs")).unwrap();
    let read = |value: &Path| Read::Path {
        value: value.to_path_buf(),
        stat: None,
    };
    w.launch(
        &by_launch,
        Verdict::Open,
        vec![],
        vec![read(&through_a)],
        serde_json::json!({ "data": through_a }),
    );
    spawn(
        &w,
        &at_runtime,
        serde_json::json!({"data": "out.bin"}),
        read(&through_a),
    );
    let jobs_link = elsewhere.join("jobs");
    w.launch(
        &around,
        Verdict::Open,
        vec![],
        vec![read(&jobs_link)],
        serde_json::json!({ "data": jobs_link }),
    );
    migrate(&w.stores).unwrap();
    for id in [&by_launch, &at_runtime, &around] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
        assert!(sidecar_admits(&w, id), "{id}");
    }

    tighten(&w, &b, ReasonCode::UnknownPath);
    crate::custody::sweep::after_tightening(&w.stores, &b);
    assert!(validation_is_fresh(&w.stores), "the sweep validated again");
    // Each reader the predicate withholds is revoked, and no sidecar admits
    // it; every one missed is named.
    let missed: Vec<(&String, bool, bool)> = [&by_launch, &at_runtime, &around]
        .into_iter()
        .inspect(|id| assert!(!w.allows_job(id), "{id}"))
        .map(|id| (id, sidecar_admits(&w, id), revoked(&w, id)))
        .filter(|(_, admits, revoked)| *admits || !revoked)
        .collect();
    assert!(
        missed.is_empty(),
        "read inside B's directory, (job, admitted, revoked): {missed:?}"
    );
    assert!(w.allows_job(&a), "{:?}", w.reasons(&a));
    assert!(sidecar_admits(&w, &a));
}

/// Review finding 2: the bytes of a file of open artifacts were judged by
/// those artifacts alone, never by a registry record or model of the same
/// bytes. A file record inside a directory whose binding is restricted is
/// withheld, not as restricted data whole, so only that record said so,
/// and its bytes passed as a file of an open artifact. A restricted model
/// or binding of the bytes withholds them by name, as before.
#[test]
fn a_file_digest_of_open_artifacts_is_judged_by_its_records_and_models_too() {
    let w = World::new();
    let open = job(1);
    w.open_job(&open);
    w.art(&open, 0, &h('a'), Some(&[&h('2')]));
    w.art(&open, 1, &h('b'), Some(&[&h('3')]));
    w.art(&open, 2, &h('c'), Some(&[&h('5')]));
    w.art(&open, 3, &h('e'), Some(&[&h('6')]));
    let held = w.file("site/f.edf", "f");
    let site = w.record("site", &h('d'), held.parent().unwrap(), 1, None);
    w.pin("clinical/icu", &h('d'), &site.id, true);
    let inside = w.record("f", &h('2'), &held, 2, None);
    w.model(&h('3'), "clinical/prod");
    let open_record = w.record("g", &h('5'), &w.file("open/g.edf", "g"), 3, None);
    let boundary = w.boundary();
    assert!(!boundary.allows(Subject::Dataset(&inside)).unwrap());
    assert!(boundary.allows(Subject::Dataset(&open_record)).unwrap());
    for artifact in [h('a'), h('b'), h('c'), h('e')] {
        assert!(
            boundary.allows(Subject::Hash(&artifact)).unwrap(),
            "{artifact}: {:?}",
            boundary.why(&artifact)
        );
    }
    let allows = |hash: &str| boundary.allows(Subject::Hash(hash)).unwrap();
    assert!(
        !allows(&h('2')),
        "its only record is withheld: {:?}",
        boundary.why(&h('2'))
    );
    assert!(
        codes(&boundary.why(&h('2')).unwrap()).contains(&ReasonCode::RestrictedRecord),
        "{:?}",
        boundary.why(&h('2'))
    );
    assert!(!allows(&h('3')), "a model under a restricted tenant");
    assert!(allows(&h('5')), "{:?}", boundary.why(&h('5')));
    assert!(allows(&h('6')), "{:?}", boundary.why(&h('6')));
}

/// Review finding 3: without a usable digest bridge (an index only an
/// older binary wrote), no file digest of any artifact was known, so the
/// bytes of a withheld artifact's file were "known to no store" and a
/// remote GUI served them. An index that holds artifacts but cannot say
/// what their files hold knows every hash, as far as anyone can tell.
#[test]
fn without_a_digest_bridge_an_index_of_artifacts_knows_every_digest() {
    let w = World::new();
    let clinical = job(1);
    w.clinical_job(&clinical);
    let boundary = w.boundary();
    assert!(!boundary.knows_hash(&h('9')).unwrap(), "no artifact yet");
    drop(boundary);
    w.art(&clinical, 0, &h('a'), Some(&[&h('1')]));
    let boundary = w.boundary();
    assert!(boundary.knows_hash(&h('1')).unwrap());
    assert!(
        !boundary.knows_hash(&h('9')).unwrap(),
        "the bridge says no file holds it"
    );
    drop(boundary);

    rusqlite::Connection::open(&w.stores.lineage)
        .unwrap()
        .execute_batch("DROP TABLE artifact_digests_known")
        .unwrap();
    let boundary = w.boundary();
    for digest in [h('1'), h('9')] {
        assert!(boundary.knows_hash(&digest).unwrap(), "{digest}");
        assert!(
            !boundary.allows(Subject::Hash(&digest)).unwrap(),
            "{digest}"
        );
    }
}

/// Review finding (round 3): with the digest bridge present, an artifact
/// whose file list was never recorded, or recorded by an older scan, has
/// file digests no store knows, so a file of a withheld job's artifact
/// was "known to no store" and a remote GUI served it. While a job that is
/// not allowed holds such an artifact, every hash counts as known; an
/// unlisted artifact of an allowed job withholds nothing.
#[test]
fn an_artifact_of_a_withheld_job_with_no_known_file_list_knows_every_digest() {
    let w = World::new();
    let (open, clinical, older) = (job(1), job(2), job(3));
    w.open_job(&open);
    w.clinical_job(&clinical);
    w.clinical_job(&older);
    let unknown = h('9');
    // An allowed job's artifact whose file list is not known, and a
    // withheld job's artifact whose list is known: nothing unknown is
    // withheld.
    w.art(&open, 0, &h('a'), None);
    w.art(&clinical, 0, &h('b'), Some(&[&h('1')]));
    let boundary = w.boundary();
    assert!(boundary.knows_hash(&h('1')).unwrap());
    assert!(
        !boundary.knows_hash(&unknown).unwrap(),
        "the unlisted artifact is an allowed job's"
    );
    drop(boundary);

    // A withheld job's artifact whose file list a scan never recorded.
    w.art(&clinical, 1, &h('c'), None);
    let boundary = w.boundary();
    assert!(boundary.knows_hash(&unknown).unwrap());
    assert!(!boundary.allows(Subject::Hash(&unknown)).unwrap());
    drop(boundary);

    // Recorded since: nothing unknown is withheld again.
    w.db.record_artifact_digests(&h('c'), &[FileDigestRow::new("f", h('2'))])
        .unwrap();
    assert!(!w.boundary().knows_hash(&unknown).unwrap());

    // A withheld job's artifact whose file list an older scan recorded.
    w.art(&older, 0, &h('d'), None);
    w.db.record_artifact_digests_as(&h('d'), &[FileDigestRow::new("f", h('3'))], 2)
        .unwrap();
    let boundary = w.boundary();
    assert!(boundary.knows_hash(&unknown).unwrap());
    assert!(!boundary.allows(Subject::Hash(&unknown)).unwrap());
}

/// Review finding 4: a prune that resumes a removal read the custody files
/// left in the part-removed directory and mirrored them, overwriting the
/// fuller mirror the first run wrote with less. A resumed removal keeps
/// the mirror its first run wrote; one no run mirrored first (an older
/// binary's) leaves the mirror restricted.
#[test]
fn a_resumed_prune_keeps_the_mirror_its_first_run_wrote() {
    use crate::custody::record::{PruneStart, custody_before_prune};
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let rec = w.file("site/sub/x.edf", "x");
    w.add_root(rec.parent().unwrap().parent().unwrap());
    let (mirrored_first, older) = (job(1), job(2));
    for id in [&mirrored_first, &older] {
        w.open_job(id);
        let read = Read::Path {
            value: rec.clone(),
            stat: None,
        };
        spawn(&w, id, serde_json::json!({"data": "x.edf"}), read);
    }
    let reads = |id: &str| w.db.custody_runtime_reads(id).unwrap().map(|r| r.len());
    let part_remove = |id: &str| {
        std::fs::remove_dir_all(w.job_dir(id).join(crate::custody::CUSTODY_INPUTS_DIR)).unwrap();
    };

    // This binary: the first run mirrors the whole directory, then stops
    // part-way through removing it.
    let first = custody_before_prune(
        &w.stores,
        &w.boundary(),
        &w.job_dir(&mirrored_first),
        PruneStart::Whole,
    )
    .unwrap();
    assert!(!first);
    assert_eq!(reads(&mirrored_first), Some(1));
    part_remove(&mirrored_first);
    let resumed = custody_before_prune(
        &w.stores,
        &w.boundary(),
        &w.job_dir(&mirrored_first),
        PruneStart::Resumed { mirrored: true },
    )
    .unwrap();
    assert!(!resumed);
    assert_eq!(reads(&mirrored_first), Some(1), "the fuller mirror stands");
    assert_eq!(mirrored(&w, &mirrored_first), VerdictWord::Open);
    w.prune(&mirrored_first);
    assert!(
        w.allows_job(&mirrored_first),
        "{:?}",
        w.reasons(&mirrored_first)
    );

    // An older binary's removal, which mirrored nothing first: the mirror
    // an ingest wrote cannot be known to hold the whole.
    crate::lineage_db::mirror_job_custody(&w.db, &w.job_dir(&older));
    migrate(&w.stores).unwrap();
    assert!(validation_is_fresh(&w.stores));
    part_remove(&older);
    let tightened = custody_before_prune(
        &w.stores,
        &w.boundary(),
        &w.job_dir(&older),
        PruneStart::Resumed { mirrored: false },
    )
    .unwrap();
    assert!(tightened, "the mirror held it Open");
    assert_eq!(mirrored(&w, &older), VerdictWord::Restricted);
    assert!(!validation_is_fresh(&w.stores));
    w.prune(&older);
    assert!(!w.allows_job(&older));
}

/// Review finding (round 3): a mirror a removal's first run wrote stood
/// whatever what is left of the custody said since. What is left of the
/// record and the log is read on a resumed removal: when it says the job
/// is not Open, or cannot be read, the mirror is held restricted.
#[test]
fn a_resumed_prune_holds_the_mirror_restricted_when_what_is_left_says_so() {
    use crate::custody::record::{PruneStart, custody_before_prune};
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (tightened, unreadable, recorded, untouched) = (job(1), job(2), job(3), job(4));
    for id in [&tightened, &unreadable, &recorded, &untouched] {
        w.open_job(id);
        let first =
            custody_before_prune(&w.stores, &w.boundary(), &w.job_dir(id), PruneStart::Whole)
                .unwrap();
        assert!(!first);
        assert_eq!(mirrored(&w, id), VerdictWord::Open);
    }
    let resume = |id: &str| {
        custody_before_prune(
            &w.stores,
            &w.boundary(),
            &w.job_dir(id),
            PruneStart::Resumed { mirrored: true },
        )
        .unwrap()
    };
    let unrecord = |id: &str| {
        std::fs::remove_file(w.job_dir(id).join(crate::custody::CUSTODY_RECORD)).unwrap();
    };

    // The record went first; the log, left behind, was tightened since.
    unrecord(&tightened);
    tighten(&w, &tightened, ReasonCode::UnknownPath);
    // The log left behind cannot be read.
    unrecord(&unreadable);
    std::fs::write(
        w.job_dir(&unreadable).join(crate::custody::CUSTODY_LOG),
        "{not json\n",
    )
    .unwrap();
    // A record beside a log that tightens it (a run since wrote both).
    tighten(&w, &recorded, ReasonCode::UnknownPath);
    // Nothing said since: the mirror stands.
    unrecord(&untouched);

    for id in [&tightened, &unreadable, &recorded] {
        assert!(resume(id), "{id}: the mirror held it Open");
        assert_eq!(mirrored(&w, id), VerdictWord::Restricted, "{id}");
    }
    assert!(!resume(&untouched));
    assert_eq!(mirrored(&w, &untouched), VerdictWord::Open);
}

/// Review finding 5: a prune that tightened a mirror said so in memory
/// only, and ran the sweep at its end: a prune that stopped in between
/// left the validation fresh, and the sidecars admitting what rests on the
/// job, until something else swept. The validation is made stale before
/// the mirror changes, and a prune owes a sweep while the index holds a
/// job pending.
#[test]
fn a_prune_that_tightens_a_mirror_makes_the_validation_stale_first() {
    use crate::custody::record::{PruneStart, custody_before_prune};
    let w = World::new();
    drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    let (tightened, other) = (job(1), job(2));
    w.open_job(&tightened);
    w.open_job(&other);
    migrate(&w.stores).unwrap();
    assert!(validation_is_fresh(&w.stores));
    assert!(sidecar_admits(&w, &other));
    assert!(!crate::job_retention::sweep_owed(&w.stores, false));

    tighten(&w, &tightened, ReasonCode::UnknownPath);
    // The prune mirrors the tightening, then stops before its sweep.
    let now_restricted = custody_before_prune(
        &w.stores,
        &w.boundary(),
        &w.job_dir(&tightened),
        PruneStart::Whole,
    )
    .unwrap();
    assert!(now_restricted);
    assert!(!validation_is_fresh(&w.stores), "every sidecar holds");
    assert!(!sidecar_admits(&w, &other));
    assert!(
        crate::job_retention::sweep_owed(&w.stores, false),
        "the next prune owes the sweep this one never ran"
    );
    sweep(&w.stores, Mode::Quick).unwrap();
    assert!(!crate::job_retention::sweep_owed(&w.stores, false));
    assert!(sidecar_admits(&w, &other));
}
