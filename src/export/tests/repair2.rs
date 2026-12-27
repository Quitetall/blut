// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary's second repair round (R2) against real stores in a
//! temporary data directory: a registry's triggers put back, the files a
//! validation fingerprints, a sweep racing a tightening, and what a quick
//! sweep reads (docs/EXPORT_BOUNDARY.md §5.5, §9).

use super::repair::{corpus_and_job, revoked, sidecar_admits};
use super::*;
use crate::custody::schema::{Store, restriction_epoch, store_generation};
use crate::custody::sweep::{Mode, migrate, sweep};

/// The registry's restriction epoch and generation as a reader sees them.
fn registry_state(w: &World) -> (Option<u64>, Option<String>) {
    let conn = rusqlite::Connection::open(&w.stores.datasets).unwrap();
    (
        restriction_epoch(&conn, Store::Registry).unwrap(),
        store_generation(&conn).unwrap(),
    )
}

/// Mark the corpus `id` clinical with a raw write: no store code runs.
fn make_clinical(w: &World, id: &str) {
    let conn = rusqlite::Connection::open(&w.stores.datasets).unwrap();
    conn.execute(
        "UPDATE datasets SET metadata = '{\"clinical\":true}' WHERE id = ?1",
        [id],
    )
    .unwrap();
}

/// R2.9: a table rebuild drops the triggers on it. A restriction written
/// while they were missing moved no epoch and wrote no change row, and the
/// next open for writing put the triggers back as they were (`IF NOT
/// EXISTS`), so a quick sweep found nothing changed and validated, and the
/// sidecars admitted the job. A store whose triggers are missing, or are
/// not this build's (a trigger of the same name that records nothing), has
/// no epoch; putting them back rotates its generation, so the next sweep is
/// full and revokes the job. A store whose triggers hold keeps its
/// generation when opened again.
#[test]
fn a_registry_write_its_triggers_missed_makes_the_next_sweep_full() {
    for replace in [
        "DROP TRIGGER blut_epoch_v1_datasets_au",
        "DROP TRIGGER blut_epoch_v1_datasets_au; \
         CREATE TRIGGER blut_epoch_v1_datasets_au AFTER UPDATE ON datasets \
         FOR EACH ROW BEGIN SELECT 1; END;",
    ] {
        let w = World::new();
        let b = job(1);
        let corpus = corpus_and_job(&w, &b);
        migrate(&w.stores).unwrap();
        assert!(sidecar_admits(&w, &b));
        let (epoch, generation) = registry_state(&w);
        assert!(epoch.is_some() && generation.is_some());
        drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
        assert_eq!(registry_state(&w), (epoch, generation.clone()), "held");
        {
            let conn = rusqlite::Connection::open(&w.stores.datasets).unwrap();
            conn.execute_batch(replace).unwrap();
        }
        assert_eq!(registry_state(&w).0, None, "{replace}: a reader holds");
        make_clinical(&w, &corpus.id);
        drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
        let (after, rotated) = registry_state(&w);
        assert_eq!(after, epoch, "{replace}: the write moved no epoch");
        assert_ne!(rotated, generation, "{replace}: the generation rotated");
        let swept = sweep(&w.stores, Mode::Quick).unwrap();
        assert!(swept.full, "{replace}: {swept:?}");
        assert!(!sidecar_admits(&w, &b), "{replace}");
        assert!(revoked(&w, &b), "{replace}");
    }
}

/// R2.12: the validation fingerprinted each registry's `-wal` as it was: a
/// read-only open makes an empty one, and a read-write open that writes
/// nothing removes it when it closes, so opens that changed nothing made
/// the validation stale, and the sidecars held and swept again. An empty
/// `-wal` holds no frames: it reads as none, and the validation stays
/// fresh through such opens.
#[test]
fn opens_that_write_nothing_leave_the_validation_fresh() {
    let w = World::new();
    let b = job(1);
    corpus_and_job(&w, &b);
    migrate(&w.stores).unwrap();
    assert!(sidecar_admits(&w, &b));
    let wal = std::path::PathBuf::from(format!("{}-wal", w.stores.datasets.display()));
    let wal_state = || std::fs::metadata(&wal).ok().map(|meta| meta.len());
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(wal_state());
    for round in 0..2 {
        let read_only = crate::datasets_db::open_read_only_at(&w.stores.datasets)
            .unwrap()
            .expect("the registry");
        read_only
            .query_row("SELECT count(*) FROM datasets", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap();
        seen.insert(wal_state());
        assert!(sidecar_admits(&w, &b), "round {round}: read-only open");
        drop(read_only);
        seen.insert(wal_state());
        assert!(sidecar_admits(&w, &b), "round {round}: read-only close");
        drop(crate::datasets_db::open_at(&w.stores.datasets).unwrap());
        seen.insert(wal_state());
        assert!(sidecar_admits(&w, &b), "round {round}: read-write open");
    }
    assert!(
        seen.contains(&None) && seen.contains(&Some(0)),
        "the opens made and removed an empty -wal: {seen:?}"
    );
}

/// R2.14: a runtime tightening marked the validation stale by a read,
/// modify and write of it with no lock, and a sweep that began before the
/// tightening (so judged the dependent job as Open) wrote its validation
/// after the mark: the stale mark was lost, and the sidecars admitted a job
/// resting on the tightened one. A sweep now validates only when no
/// tightening was counted since it began; it passes again and revokes.
#[test]
fn a_sweep_that_began_before_a_tightening_does_not_validate() {
    let w = World::new();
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
    assert!(w.allows_job(&b) && sidecar_admits(&w, &b));
    let mut tightened = false;
    let swept = crate::custody::sweep::sweep_with(&w.stores, Mode::Quick, &mut || {
        if std::mem::replace(&mut tightened, true) {
            return;
        }
        // A's node gate tightens it, while the sweep had judged B Open.
        append_log(
            &w.job_dir(&a),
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
        crate::custody::sweep::mark_stale(&w.stores).unwrap();
    })
    .unwrap();
    assert!(tightened);
    assert!(!sidecar_admits(&w, &b), "B rests on A: {swept:?}");
    assert!(revoked(&w, &b), "{swept:?}");
}
