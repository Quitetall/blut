// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A recorded Open custody for tests that do not judge
//! (docs/EXPORT_BOUNDARY.md §4). A run with no custody record is Restricted
//! for every dispatch and uses no remote cache tier (O8), so a test of
//! either records one, as a launch does.

use std::path::Path;
use std::sync::Arc;

use blut::custody::gate::{JudgedLaunch, LaunchJudge, RunCustody};
use blut::custody::judge::JudgeBase;
use blut::custody::{Judgement, LaunchInputs, Verdict};

/// A judge that finds every launch Open.
#[derive(Debug)]
struct Open;

impl LaunchJudge for Open {
    fn judge(&self, _: &JudgeBase<'_>, _: &LaunchInputs, _: &blut::tenant::Tenant) -> Judgement {
        Judgement {
            verdict: Verdict::Open,
            grants: Vec::new(),
            reads: Vec::new(),
            leaves: Default::default(),
        }
    }

    fn judged_env(&self) -> blut::error::Result<Vec<String>> {
        Ok(Vec::new())
    }

    fn restriction_epoch(&self) -> Option<blut::custody::gate::RestrictionEpoch> {
        use blut::custody::gate::{RestrictionEpoch, StoreEpoch};
        Some(RestrictionEpoch {
            registry: StoreEpoch::Absent,
            models: StoreEpoch::Absent,
        })
    }
}

/// Record an Open custody in the job directory `job_dir` (named for its
/// job), and return the run's custody.
pub fn open_custody(job_dir: &Path) -> Arc<RunCustody> {
    let job_id = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .expect("a job directory named for its job");
    let launch = JudgedLaunch::judge_by(
        Arc::new(Open),
        job_id,
        job_dir,
        &blut::tenant::Tenant::default(),
        LaunchInputs::default(),
        None,
        &[],
    );
    launch
        .record_in(&blut::lineage_db::LineageDb::empty().expect("an index in memory"))
        .expect("the custody is recorded");
    launch.run_custody()
}

/// The checkout this test binary was built from, which the tests run in.
/// A launch from it is given its project label (`github.com/...`, or
/// `local:` and its path), which the judge resolves under it as text a
/// stage is handed (docs/EXPORT_BOUNDARY.md §3.1, `LaunchOptions`).
pub fn checkout() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Declare each of `dirs` an open root in the dataset registry of the
/// stores this process names, as the owner does with `blut export
/// open-root add` (docs/EXPORT_BOUNDARY.md §3.4, O3): a test whose launch
/// must be Open declares the folders it reads and writes, and the checkout
/// it is launched from ([`checkout`]), so a launch that reads nothing else
/// is Open because the stores say so. Panics unless the registry lies
/// under `sandbox`, so a test never writes this host's stores, and when a
/// root would hold the job or data directories, which an owner cannot
/// declare open either.
pub fn declare_open_roots(sandbox: &Path, dirs: &[&Path]) {
    let stores = blut::export::Stores::from_env().expect("the stores");
    let sandbox = std::fs::canonicalize(sandbox).expect("the sandbox exists");
    let folder = stores.datasets.parent().expect("the registry's folder");
    std::fs::create_dir_all(folder).unwrap();
    let folder = std::fs::canonicalize(folder).unwrap();
    assert!(
        folder.starts_with(&sandbox),
        "the registry {} is not in the sandbox {}",
        stores.datasets.display(),
        sandbox.display()
    );
    let conn = blut::datasets_db::open_at(&stores.datasets).expect("the registry");
    for dir in dirs {
        let dir = std::fs::canonicalize(dir).expect("an open root exists");
        for held in [&stores.jobs, &stores.data] {
            let held = std::fs::canonicalize(held).unwrap_or_else(|_| held.clone());
            assert!(
                !held.starts_with(&dir),
                "{} holds {}",
                dir.display(),
                held.display()
            );
        }
        blut::custody::roots::add(
            &conn,
            blut::custody::roots::RootKind::Path,
            dir.to_str().expect("a UTF-8 path"),
            Some("test fixture"),
        )
        .expect("the open root is declared");
    }
}
