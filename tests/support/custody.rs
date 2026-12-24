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

    fn restriction_epoch(&self) -> u64 {
        0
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
