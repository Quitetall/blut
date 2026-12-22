// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The driver's bookkeeping after a job (verdicts, the promotion policy, the
//! first champion) and the chain of further drivers.

use super::*;

impl<'r> Driver<'r> {
    // ── bookkeeping ─────────────────────────────────────────────────

    pub(super) async fn bookkeeping(&mut self, trial: &Trial, spec: &ExperimentSpec) -> Result<()> {
        let q = trial.queued.clone();
        let csrc = champion::Sources::from_env()?;
        let actor = super::actor::acting_user();
        let tenant = Some(trial.tenant.as_str());
        let read = self.read()?;
        let jobs = trial.jobs(&read);
        let newest_card = |role| {
            jobs.of_role(role)
                .iter()
                .rev()
                .find_map(|(_, e)| e.and_then(|e| e.scorecard_id.clone()))
        };
        let own_card = newest_card(TrialRole::Eval);
        let champion_card = newest_card(TrialRole::ChampionEval);
        let trained = jobs.trained().map(|(s, _)| s.job_id.clone());
        let folded = Folded::of(&read, &trial.declared);
        let pins = folded.moves.last().and_then(|(_, c)| c.pins.clone());
        let has_champion = !folded.moves.is_empty();
        drop(read);

        match q.purpose {
            TrialPurpose::ChampionBootstrap => {
                if !has_champion && let (Some(job), Some(card)) = (&trained, &own_card) {
                    let moved = champion::bootstrap(
                        &csrc,
                        tenant,
                        trial.exp(),
                        &format!("job:{job}"),
                        card,
                        &actor,
                        &format!("trained by trial {}", q.trial_id),
                    )
                    .await?;
                    eprintln!("the champion of {} is now {}", trial.exp(), moved.to);
                }
                return Ok(());
            }
            TrialPurpose::ChampionRescore => {
                if let Some(card) = &champion_card
                    && let Err(error) = champion::repin(
                        &csrc,
                        tenant,
                        trial.exp(),
                        card,
                        &actor,
                        &format!("rescored by trial {}", q.trial_id),
                    )
                    .await
                {
                    eprintln!("repin the champion of {}: {error:#}", trial.exp());
                }
                return Ok(());
            }
            _ => {}
        }

        let of_champion = |arm: &str, fp: &str| {
            arm == BOOTSTRAP_ARM
                || pins.as_ref().is_some_and(|p| {
                    p.arm.as_deref() == Some(arm)
                        || (!p.config_fingerprint.is_empty() && p.config_fingerprint == fp)
                })
        };
        if !of_champion(&q.arm, &q.config_fingerprint) {
            return self.verdict_of(trial, spec, &q.arm).await;
        }
        // The arm that is the champion gets no verdict, but other arms may
        // have waited for its seeds.
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let arms: Vec<String> = folded
            .open_arms()
            .into_iter()
            .filter(|arm| {
                let fp = folded
                    .arm(arm)
                    .map(|a| a.config_fingerprint.as_str())
                    .unwrap_or("");
                !of_champion(arm, fp)
            })
            .map(str::to_string)
            .collect();
        drop(read);
        for arm in arms {
            if let Err(error) = self.verdict_of(trial, spec, &arm).await {
                eprintln!("verdict on arm {arm}: {error:#}");
            }
        }
        Ok(())
    }

    /// Record the verdict on `arm` once its evidence is complete, rescoring
    /// what a config-level verdict lacks, then apply the promotion policy.
    ///
    /// A verdict on this evidence that is on record already gets the policy
    /// too: the driver that recorded it may have died before applying it.
    /// Applying the policy to a verdict again changes nothing
    /// ([`champion::apply_policy`] finds the move it made), so the champion
    /// moves once.
    async fn verdict_of(&mut self, trial: &Trial, spec: &ExperimentSpec, arm: &str) -> Result<()> {
        let vsrc = verdict::Sources::from_env()?;
        let csrc = champion::Sources::from_env()?;
        let tenant = Some(trial.tenant.as_str());
        let exp = trial.exp();
        let mut round = 0;
        loop {
            match verdict::record_if_complete(&vsrc, tenant, exp, arm)? {
                VerdictRecord::Recorded { .. } | VerdictRecord::Existing { .. } => break,
                VerdictRecord::NotReady { reason } => {
                    // Only the arm's last trial rescores what the verdict
                    // lacks; earlier ones leave it to that one.
                    let needs = if arm == trial.queued.arm && self.arm_trials_done(trial, arm)? {
                        verdict::missing(&vsrc, tenant, exp, arm)?
                    } else {
                        Vec::new()
                    };
                    let subjects: Vec<Subject> = needs.iter().filter_map(rescore_subject).collect();
                    if subjects.is_empty() {
                        eprintln!("no verdict on {arm} yet: {reason}");
                        return Ok(());
                    }
                    if round >= RESCORE_ROUNDS {
                        return self.record_indeterminate(&vsrc, trial, arm, "stable eval code");
                    }
                    round += 1;
                    for subject in subjects {
                        self.rescore(trial, spec, subject).await?;
                    }
                }
            }
        }
        for stale_round in 0..=STALE_ROUNDS {
            let Some(line) = verdict::latest_recorded(&vsrc, tenant, exp, arm)? else {
                return Ok(());
            };
            match self.promoter.apply(&csrc, &line).await? {
                PolicyOutcome::Promoted(moved) => {
                    eprintln!("@champion of {exp} is {} by the verdict on {arm}", moved.to);
                    return Ok(());
                }
                PolicyOutcome::StaleVerdict(why) => {
                    if stale_round == STALE_ROUNDS {
                        return self.record_indeterminate(&vsrc, trial, arm, "champion moved");
                    }
                    eprintln!("the verdict on {arm} is stale: {why}");
                    // The new champion's evidence: its scorecard under the
                    // challenger's digest, else one champion eval for it.
                    for need in verdict::missing(&vsrc, tenant, exp, arm)?
                        .iter()
                        .filter(|n| n.side == Side::Champion)
                    {
                        if let Some(subject) = rescore_subject(need) {
                            self.rescore(trial, spec, subject).await?;
                        }
                    }
                    if !matches!(
                        verdict::record_if_complete(&vsrc, tenant, exp, arm)?,
                        VerdictRecord::Recorded { .. }
                    ) {
                        return Ok(());
                    }
                }
                _ => return Ok(()),
            }
        }
        Ok(())
    }

    /// Whether every trial of `arm` other than this one has ended.
    fn arm_trials_done(&self, trial: &Trial, arm: &str) -> Result<bool> {
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        Ok(!folded
            .live_trials()
            .iter()
            .any(|q| q.arm == arm && q.trial_id != trial.id()))
    }

    /// Score `subject` (a config rescore, or a new champion) with one eval
    /// job under this trial, through the gates and attempts of any eval job.
    async fn rescore(
        &mut self,
        trial: &Trial,
        spec: &ExperimentSpec,
        subject: Subject,
    ) -> Result<()> {
        let limit = spec.retry.attempts.max(1).saturating_mul(4);
        for _ in 0..limit {
            let read = self.read()?;
            let jobs = trial.jobs(&read);
            let notes = read_notes(&self.notes());
            let starts = subject_jobs(&read, &jobs, &subject, &notes);
            if starts
                .iter()
                .any(|(_, e)| e.is_some_and(|e| e.scorecard_id.is_some()))
            {
                return Ok(());
            }
            let attempts = starts
                .iter()
                .filter(|(_, e)| counts(*e, was_admitted))
                .count();
            let folded = Folded::of(&read, &trial.declared);
            let step = gate_launch(
                &read,
                trial,
                spec,
                &folded,
                subject.role,
                attempts,
                Some(subject.clone()),
            )?;
            drop(read);
            let Step::Launch(job) = step else {
                return Ok(());
            };
            if self.launch(trial, spec, *job).await?.is_some() {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Record an indeterminate verdict on `arm` that needs `what`.
    fn record_indeterminate(
        &self,
        vsrc: &verdict::Sources,
        trial: &Trial,
        arm: &str,
        what: &str,
    ) -> Result<()> {
        let mut v: ExpVerdict = verdict::evaluate(vsrc, Some(&trial.tenant), trial.exp(), arm)?;
        v.decision = Decision::Indeterminate {
            needs: Needs::new().with_note(Some(what.to_string())),
        };
        let id = super::ids::verdict_id(&v);
        eprintln!("the verdict on {arm} is indeterminate: needs {what}");
        let line = VerdictRecorded::new(
            champion::now_unix(),
            id,
            v,
            VerdictAction::None,
            super::actor::acting_user(),
        );
        Ok(self.ledger.append(&line.into())?)
    }

    // ── the chain ───────────────────────────────────────────────────

    /// Start the next approved trials while fewer than `max_parallel` run.
    pub(super) fn chain(&self) -> Result<()> {
        let read = self.read()?;
        let trial = Trial::of(&read, self.opts)?;
        let spec = trial.spec()?;
        let folded = Folded::of(&read, &trial.declared);
        let max = spec.max_parallel.unwrap_or(1).max(1) as usize;
        let (mut live, pending) = chain_candidates(&read, &folded, &self.opts.trial_id);
        let class = spec.class.unwrap_or(QueueClass::Batch);
        for queued in pending {
            if live >= max {
                break;
            }
            match super::unit::spawn_driver(
                &queued.experiment,
                &queued.trial_id,
                spec.retry.attempts.max(1),
                class,
            ) {
                Ok(started) => {
                    eprintln!("started the driver of {}: {started:?}", queued.trial_id);
                    live += 1;
                }
                Err(error) => eprintln!("start the driver of {}: {error:#}", queued.trial_id),
            }
        }
        Ok(())
    }
}
