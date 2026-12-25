// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What a launch knows about the run it starts: which experiment, arm, trial and
//! seed, and which attempt. The launcher sets it, the run records are written
//! from it, and the trainer reads it from its environment.

use std::path::Path;

use blut_types::cookbook::ENV_SMOKE;
use blut_types::experiment::{ChampionRef, TrackHints, TrialMarker, TrialPurpose, TrialRole};

use crate::run_ledger::Intent;
use crate::tenant::Tenant;

/// The run in the run ledger ([`run_uid_for`]).
pub(crate) const ENV_RUN_UID: &str = "BLUT_RUN_UID";
/// The job. It does not change when the job is resumed, so trackers and the SDK
/// key on it.
pub(crate) const ENV_JOB_ID: &str = "BLUT_JOB_ID";
/// The job's directory.
pub(crate) const ENV_JOB_DIR: &str = "BLUT_JOB_DIR";
/// The experiment.
pub(crate) const ENV_EXPERIMENT: &str = "BLUT_EXPERIMENT";
/// The arm.
pub(crate) const ENV_ARM: &str = "BLUT_ARM";
/// The seed.
pub(crate) const ENV_SEED: &str = "BLUT_SEED";
/// The trial.
pub(crate) const ENV_TRIAL: &str = "BLUT_TRIAL";
/// A directory the trial's jobs share, for scratch.
pub(crate) const ENV_TRIAL_DIR: &str = "BLUT_TRIAL_DIR";

/// What a launch knows about the run it starts. All of it is optional: a plain
/// `recipe run` sets none.
///
/// There are two attempt numbers and they never mix (D12). `resume_attempt` is
/// set by `plan resume`, which continues the same job. `trial_attempt` is set by
/// the trial driver, whose every attempt is a new job; it goes into the trial
/// marker and not into the run's id.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RunFacts {
    /// Why it was launched.
    pub(crate) intent: Option<Intent>,
    /// The experiment.
    pub(crate) experiment: Option<String>,
    /// The arm.
    pub(crate) arm: Option<String>,
    /// The trial.
    pub(crate) trial_id: Option<String>,
    /// The seed.
    pub(crate) seed: Option<u64>,
    /// That seed's place in the arm's list.
    pub(crate) seed_index: Option<u32>,
    /// What this job of the trial does.
    pub(crate) role: Option<TrialRole>,
    /// What the trial is for.
    pub(crate) purpose: Option<TrialPurpose>,
    /// Which `plan resume` this is: 2 for the first. Set only by it.
    pub(crate) resume_attempt: Option<u32>,
    /// Which attempt of the trial's role this job is, from 1. Set only by the
    /// trial driver.
    pub(crate) trial_attempt: Option<u32>,
    /// The config fingerprint.
    pub(crate) config_fingerprint: Option<String>,
    /// The argument paths that fingerprint left out.
    pub(crate) seed_keys: Vec<String>,
    /// Where a tracker mirror files the run.
    pub(crate) track: Option<TrackHints>,
    /// The champion when the trial was queued.
    pub(crate) champion: Option<ChampionRef>,
    /// The plan node whose output is the model.
    pub(crate) model_node: Option<u32>,
    /// A preflight's smoke run. It belongs to no trial: it gets no marker and
    /// no trial variables, and writes no run record.
    pub(crate) preflight: bool,
    /// The trial's other jobs started before this one ([`trial_jobs`]):
    /// every job handed the same `BLUT_TRIAL_DIR`. The launch is judged with
    /// them (docs/EXPORT_BOUNDARY.md §4.1, G11), so one that is not Open
    /// makes it Restricted, and one revoked later reaches it through its
    /// grant.
    pub(crate) trial_jobs: Vec<String>,
}

/// The jobs of trial `trial` of experiment `experiment` that `read` holds
/// a `TrialStarted` of, but `own`: in any tenant and since any queueing,
/// since `BLUT_TRIAL_DIR` (`<exp state>/<experiment>/trials/<trial>`) names
/// neither. Each was handed that scratch directory, so what it wrote there
/// a later job of the trial may read (G11).
pub(crate) fn trial_jobs(
    read: &crate::exp::ledger::ExpLedgerRead,
    experiment: &str,
    trial: &str,
    own: &str,
) -> Vec<String> {
    let mut jobs: Vec<String> = read
        .records
        .iter()
        .filter_map(|record| match record {
            blut_types::experiment::ExpRecord::TrialStarted(started)
                if started.experiment == experiment
                    && started.trial_id == trial
                    && started.job_id != own =>
            {
                Some(started.job_id.clone())
            }
            _ => None,
        })
        .collect();
    jobs.sort();
    jobs.dedup();
    jobs
}

/// The run's id in the run ledger: the job id, and `<job>~a<n>` for the `n`th
/// attempt of a `plan resume` (D12).
pub(crate) fn run_uid_for(job_id: &str, resume_attempt: u32) -> String {
    if resume_attempt <= 1 {
        job_id.to_string()
    } else {
        format!("{job_id}~a{resume_attempt}")
    }
}

impl RunFacts {
    /// The variables every process of job `job_id` gets. What is not known is
    /// left unset.
    pub(crate) fn env(
        &self,
        job_id: &str,
        job_dir: &Path,
        resume_attempt: u32,
    ) -> Vec<(String, String)> {
        let path = |p: &Path| p.to_string_lossy().into_owned();
        let mut env = vec![
            (ENV_RUN_UID, run_uid_for(job_id, resume_attempt)),
            (ENV_JOB_ID, job_id.to_string()),
            (ENV_JOB_DIR, path(job_dir)),
        ];
        if let Some(experiment) = &self.experiment {
            env.push((ENV_EXPERIMENT, experiment.clone()));
        }
        if let Some(seed) = self.seed {
            env.push((ENV_SEED, seed.to_string()));
        }
        if self.preflight {
            env.push((ENV_SMOKE, "1".to_string()));
        } else {
            if let Some(arm) = &self.arm {
                env.push((ENV_ARM, arm.clone()));
            }
            if let Some(trial) = &self.trial_id {
                env.push((ENV_TRIAL, trial.clone()));
                if let (Some(experiment), Ok(state)) =
                    (&self.experiment, crate::paths::exp_state_dir())
                {
                    let dir = state.join(experiment).join("trials").join(trial);
                    env.push((ENV_TRIAL_DIR, path(&dir)));
                }
            }
        }
        env.into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    }

    /// The job's trial marker. `None` unless the launch names a trial in full:
    /// its experiment, arm, seed, role and purpose.
    pub(crate) fn marker(&self, tenant: &Tenant) -> Option<TrialMarker> {
        if self.preflight {
            return None;
        }
        self.trial_id.as_ref()?;
        Some(
            TrialMarker::new(
                self.experiment.clone()?,
                tenant.to_string(),
                self.arm.clone()?,
                self.seed?,
                self.seed_index.unwrap_or(0),
                self.role?,
                self.purpose?,
            )
            .with_trial_attempt(self.trial_attempt.unwrap_or(1))
            .with_champion(self.champion.clone())
            .with_config_fingerprint(self.config_fingerprint.clone().unwrap_or_default())
            .with_model_node(self.model_node),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The variables of `facts` for job `j`, with the experiment state in
    /// `/state`.
    fn env(facts: &RunFacts, resume_attempt: u32) -> BTreeMap<String, String> {
        let _lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let saved = std::env::var_os("BLUT_EXP_STATE_DIR");
        // SAFETY: TEST_ENV_LOCK serializes env mutation in this crate.
        unsafe { std::env::set_var("BLUT_EXP_STATE_DIR", "/state") };
        let env = facts.env("j", Path::new("/jobs/j"), resume_attempt);
        // SAFETY: TEST_ENV_LOCK is still held.
        unsafe {
            match saved {
                Some(value) => std::env::set_var("BLUT_EXP_STATE_DIR", value),
                None => std::env::remove_var("BLUT_EXP_STATE_DIR"),
            }
        }
        env.into_iter().collect()
    }

    fn trial() -> RunFacts {
        RunFacts {
            experiment: Some("digits".into()),
            arm: Some("conv".into()),
            trial_id: Some("digits.conv.s3".into()),
            seed: Some(3),
            seed_index: Some(1),
            role: Some(TrialRole::Train),
            purpose: Some(TrialPurpose::Challenger),
            trial_attempt: Some(2),
            config_fingerprint: Some("fp".into()),
            champion: Some(ChampionRef::new("m0")),
            model_node: Some(0),
            ..RunFacts::default()
        }
    }

    #[test]
    fn only_a_resume_changes_the_run_uid() {
        assert_eq!(run_uid_for("j", 1), "j");
        assert_eq!(run_uid_for("j", 2), "j~a2");
        let first = env(&RunFacts::default(), 1);
        let names: Vec<&str> = first.keys().map(String::as_str).collect();
        assert_eq!(names, [ENV_JOB_DIR, ENV_JOB_ID, ENV_RUN_UID]);
        assert_eq!(first[ENV_RUN_UID], "j");
        let resumed = env(&RunFacts::default(), 3);
        assert_eq!(
            (&*resumed[ENV_RUN_UID], &*resumed[ENV_JOB_ID]),
            ("j~a3", "j")
        );
    }

    /// The second attempt of a trial is the first run of a new job.
    #[test]
    fn a_trial_attempt_is_not_in_the_run_uid() {
        let facts = trial();
        assert_eq!((facts.trial_attempt, facts.resume_attempt), (Some(2), None));
        let env = env(&facts, facts.resume_attempt.unwrap_or(1));
        assert_eq!(env[ENV_RUN_UID], "j");
        assert_eq!(env[ENV_EXPERIMENT], "digits");
        assert_eq!((&*env[ENV_ARM], &*env[ENV_SEED]), ("conv", "3"));
        assert_eq!(env[ENV_TRIAL], "digits.conv.s3");
        let dir: std::path::PathBuf = ["/state", "digits", "trials", "digits.conv.s3"]
            .iter()
            .collect();
        assert_eq!(Path::new(&env[ENV_TRIAL_DIR]), dir);
        assert!(!env.contains_key(ENV_SMOKE));

        let marker = facts.marker(&Tenant::default()).expect("a whole trial");
        assert_eq!(marker.trial_id, "digits.conv.s3");
        assert_eq!((marker.trial_attempt, marker.seed_index), (2, 1));
        assert_eq!(
            (marker.role, marker.model_node),
            (TrialRole::Train, Some(0))
        );
        assert_eq!(marker.config_fingerprint, "fp");
    }

    #[test]
    fn a_preflight_belongs_to_no_trial() {
        let facts = RunFacts {
            preflight: true,
            ..trial()
        };
        let env = env(&facts, 1);
        assert_eq!(env[ENV_SMOKE], "1");
        for name in [ENV_TRIAL, ENV_TRIAL_DIR, ENV_ARM] {
            assert!(!env.contains_key(name), "{name}");
        }
        assert_eq!(env[ENV_SEED], "3");
        assert!(facts.marker(&Tenant::default()).is_none());
    }

    /// G11: every job of a trial is handed one scratch directory, which the
    /// judge never sees unless an argument names it. The jobs it was handed
    /// to before are each job of the trial the experiment ledger records as
    /// started, in any tenant (the directory names none) and since any
    /// queueing, but the job itself.
    #[test]
    fn a_trials_earlier_jobs_are_every_job_its_scratch_was_handed_to() {
        use blut_types::experiment::{TrialRole, TrialStarted};
        let dir = tempfile::tempdir().unwrap();
        let ledger = crate::exp::ledger::ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
        for (tenant, exp, trial, job) in [
            (
                "default",
                "digits",
                "digits.conv.s3",
                "20270101-000000-000000001",
            ),
            (
                "research/dev",
                "digits",
                "digits.conv.s3",
                "20270101-000000-000000002",
            ),
            (
                "default",
                "digits",
                "digits.conv.s4",
                "20270101-000000-000000003",
            ),
            (
                "default",
                "other",
                "digits.conv.s3",
                "20270101-000000-000000004",
            ),
            (
                "default",
                "digits",
                "digits.conv.s3",
                "20270101-000000-000000005",
            ),
            (
                "default",
                "digits",
                "digits.conv.s3",
                "20270101-000000-000000001",
            ),
        ] {
            ledger
                .append(&TrialStarted::new(tenant, exp, 1, trial, TrialRole::Train, 1, job).into())
                .unwrap();
        }
        let read = ledger.read().unwrap();
        assert_eq!(
            trial_jobs(
                &read,
                "digits",
                "digits.conv.s3",
                "20270101-000000-000000005"
            ),
            ["20270101-000000-000000001", "20270101-000000-000000002"]
        );
    }

    #[test]
    fn a_marker_needs_the_whole_trial() {
        let tenant = Tenant::default();
        assert!(RunFacts::default().marker(&tenant).is_none());
        for drop in [
            |f: &mut RunFacts| f.trial_id = None,
            |f: &mut RunFacts| f.experiment = None,
            |f: &mut RunFacts| f.arm = None,
            |f: &mut RunFacts| f.seed = None,
            |f: &mut RunFacts| f.role = None,
            |f: &mut RunFacts| f.purpose = None,
        ] {
            let mut facts = trial();
            drop(&mut facts);
            assert!(facts.marker(&tenant).is_none(), "{facts:?}");
        }
    }
}
