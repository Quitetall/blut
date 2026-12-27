// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! L3: the restriction epoch a judgement is held against
//! (docs/EXPORT_BOUNDARY.md §4.2, §5.5): each store's epoch and generation,
//! compared whole, and never a 0 for a store that cannot be read.

use std::sync::Arc;

use super::*;
use crate::custody::gate::{HostJudged, LaunchJudge, StoreJudge};

/// An Open judgement of `file` by this host's stores, as a host judges a
/// file its command line names before it leaves.
fn judged(w: &World, file: &Path) -> HostJudged {
    let judge: Arc<dyn LaunchJudge> = Arc::new(StoreJudge::new(w.stores.clone()));
    let judged = HostJudged::launch_option(
        judge,
        &serde_json::json!(file.display().to_string()),
        &crate::tenant::Tenant::default(),
        &w.scope("l3"),
    );
    assert_eq!(judged.verdict(), Verdict::Open, "judged Open first");
    judged
}

/// The epoch was the dataset registry's and the model registry's summed,
/// and a store whose epoch could not be read counted 0. A restriction that
/// moved the registry's epoch while the model store's read as 0 (its
/// triggers gone, as an older binary or a table rebuild leaves them) left
/// the sum where it was, and nothing was judged again. An unreadable epoch
/// is unknown: the judgement cannot be held, and nothing leaves.
#[test]
fn an_unreadable_store_epoch_never_reads_as_zero() {
    let w = World::new();
    let file = w.file("open/in.txt", "row");
    w.add_root(file.parent().unwrap());
    w.model(&h('a'), DEV);
    let judged = judged(&w, &file);
    assert!(judged.check_before_leaving(), "nothing moved");

    rusqlite::Connection::open(&w.stores.models)
        .unwrap()
        .execute_batch("DROP TRIGGER blut_epoch_v1_models_ai")
        .unwrap();
    assert!(
        crate::custody::roots::remove(
            &w.registry(),
            crate::custody::roots::RootKind::Path,
            file.parent().unwrap().to_str().unwrap(),
        )
        .unwrap()
    );
    assert!(
        !judged.check_before_leaving(),
        "a store whose epoch cannot be read holds nothing Open"
    );
}

/// A model store replaced by a fresh one (its epoch back at 0) while a
/// registry restriction moved the registry's by as much left the sum where
/// it was. The epoch is compared per store, with each store's generation:
/// either move is a move, and the judgement is made again.
#[test]
fn a_replaced_store_moves_the_epoch_whatever_the_sum() {
    let w = World::new();
    let file = w.file("open/in.txt", "row");
    w.add_root(file.parent().unwrap());
    w.model(&h('a'), DEV);
    let judged = judged(&w, &file);

    std::fs::remove_file(&w.stores.models).unwrap();
    drop(crate::model_registry::open_at(&w.stores.models).unwrap());
    assert!(
        crate::custody::roots::remove(
            &w.registry(),
            crate::custody::roots::RootKind::Path,
            file.parent().unwrap().to_str().unwrap(),
        )
        .unwrap()
    );
    assert!(
        !judged.check_before_leaving(),
        "judged again: the folder is no longer an open root"
    );
    assert!(matches!(judged.verdict(), Verdict::Restricted(_)));
}
