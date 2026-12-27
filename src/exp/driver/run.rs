// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The driver's startup and its phases, one job at a time.

use super::*;

impl<'r> Driver<'r> {
    // ── startup ─────────────────────────────────────────────────────

    /// Reconcile the champion, then end every job a lost driver left open.
    pub(super) async fn startup(&mut self) -> Result<()> {
        let sources = champion::Sources::from_env()?;
        if let Err(error) = super::reconcile::reconcile(&sources, None, Some(&self.opts.exp)) {
            eprintln!("reconcile {}: {error:#}", self.opts.exp);
        }
        let read = self.read()?;
        let trial = Trial::of(&read, self.opts)?;
        let open: Vec<TrialStarted> = trial.jobs(&read).open().into_iter().cloned().collect();
        drop(read);
        for started in open {
            self.end_orphan(&trial, &started).await?;
        }
        Ok(())
    }

    /// End a job the previous driver left: a finished one from its directory
    /// (an eval job is scored, a train job registered), a running one is
    /// stopped and lost.
    async fn end_orphan(&mut self, trial: &Trial, started: &TrialStarted) -> Result<()> {
        let job = started.job_id.as_str();
        let exists = crate::paths::job_dir(job).is_ok_and(|d| d.is_dir());
        let outcome = match crate::jobs::read_state(job).ok() {
            Some(crate::jobs::JobState::Done) => TrialOutcome::Completed,
            Some(crate::jobs::JobState::Cancelled) => TrialOutcome::Cancelled,
            _ => {
                // Its node units may outlive the driver: stop them first.
                if exists && let Err(error) = crate::jobs::cancel_job(job, ORPHAN_GRACE).await {
                    eprintln!("stop the units of lost job {job}: {error}");
                }
                TrialOutcome::Lost
            }
        };
        eprintln!(
            "trial {}: {} job {job} of the previous driver ended {outcome:?}",
            trial.id(),
            role_name(started.role)
        );
        let mut ended =
            TrialEnded::new(started, champion::now_unix(), outcome).with_gpu_ms(gpu_ms_of(job));
        if let Ok(dir) = crate::paths::job_dir(job)
            && exists
        {
            ended = ended.with_findings(super::diagnose::findings(&dir));
        }
        if outcome == TrialOutcome::Completed {
            if started.role == TrialRole::Train {
                if let Err(error) = super::aliases::on_train_end(job) {
                    eprintln!("register the model of train job {job}: {error}");
                }
            } else {
                let note = read_notes(&self.notes()).get(job).cloned();
                match self.score_orphan(trial, job, note.as_ref()) {
                    Ok(id) => ended = ended.with_scorecard_id(Some(id)),
                    Err(error) => {
                        eprintln!("score eval job {job}: {error:#}");
                        ended.outcome = TrialOutcome::Failed;
                    }
                }
            }
        }
        Ok(self.ledger.append(&ended.into())?)
    }

    // ── the phases ──────────────────────────────────────────────────

    pub(super) async fn run(&mut self) -> Result<Driven> {
        loop {
            let read = self.read()?;
            let trial = Trial::of(&read, self.opts)?;
            if let Some(waiting) = waits(&read, &trial) {
                return Ok(waiting);
            }
            let spec = trial.spec()?;
            let step = self.next_step(&read, &trial, &spec)?;
            drop(read);
            match step {
                Step::Launch(job) => {
                    if let Some(driven) = self.launch(&trial, &spec, *job).await? {
                        return Ok(driven);
                    }
                }
                Step::Refuse(refusal) => return self.refuse(&trial, refusal),
                Step::Wait(why) => {
                    eprintln!("{why}");
                    return Ok(Driven::Waiting(why));
                }
                Step::Finished => {
                    self.bookkeeping(&trial, &spec).await?;
                    return Ok(Driven::Ended(self.last.unwrap_or(TrialOutcome::Completed)));
                }
                Step::Failed(outcome) => {
                    self.bookkeeping(&trial, &spec).await?;
                    return Ok(Driven::Ended(outcome));
                }
            }
        }
    }

    /// What the trial needs next.
    fn next_step(
        &self,
        read: &ExpLedgerRead,
        trial: &Trial,
        spec: &ExperimentSpec,
    ) -> Result<Step> {
        let jobs = trial.jobs(read);
        let folded = Folded::of(read, &trial.declared);
        if trial.queued.arm != BOOTSTRAP_ARM && !folded.is_open(&trial.queued.arm) {
            return Ok(Step::Refuse(TrialRefusal::ArmClosed));
        }

        // The train phase. A lost eval job never trains again.
        if trial.trains() {
            match jobs.trained() {
                Some((_, end)) if end.outcome != TrialOutcome::Completed => {
                    return Ok(Step::Finished);
                }
                Some(_) => {}
                None => {
                    let trains = jobs.of_role(TrialRole::Train);
                    if let Some((s, Some(end))) = trains.last()
                        && !self.retry_jobs.contains(&s.job_id)
                        && !retried_later(end.outcome, &spec.retry, ram_need_declared(spec, trial))
                    {
                        return Ok(Step::Failed(end.outcome));
                    }
                    let attempts = trains
                        .iter()
                        .filter(|(_, e)| counts(*e, was_admitted))
                        .count();
                    return gate_launch(
                        read,
                        trial,
                        spec,
                        &folded,
                        TrialRole::Train,
                        attempts,
                        None,
                    );
                }
            }
        }

        // The eval phase: one job per subject.
        let notes = read_notes(&self.notes());
        for subject in self.subjects(read, trial, spec, &folded)? {
            let starts = subject_jobs(read, &jobs, &subject, &notes);
            if starts
                .iter()
                .any(|(_, e)| e.is_some_and(|e| e.scorecard_id.is_some()))
            {
                continue;
            }
            if let Some((s, Some(end))) = starts.last()
                && !self.retry_jobs.contains(&s.job_id)
                && !retried_later(end.outcome, &spec.retry, false)
            {
                return Ok(Step::Failed(end.outcome));
            }
            let attempts = starts
                .iter()
                .filter(|(_, e)| counts(*e, was_admitted))
                .count();
            return gate_launch(
                read,
                trial,
                spec,
                &folded,
                subject.role,
                attempts,
                Some(subject),
            );
        }
        Ok(Step::Finished)
    }

    /// The checkpoints this trial's eval phase scores, in order: its own,
    /// then the champion's when it is scored beside every trial; for a
    /// config rescore, what the arm's verdict lacks.
    fn subjects(
        &self,
        read: &ExpLedgerRead,
        trial: &Trial,
        spec: &ExperimentSpec,
        folded: &Folded<'_>,
    ) -> Result<Vec<Subject>> {
        let q = &trial.queued;
        let mut out = Vec::new();
        if trial.trains() {
            let jobs = trial.jobs(read);
            let Some((started, end)) = jobs.trained() else {
                return Ok(out);
            };
            if end.outcome != TrialOutcome::Completed {
                return Ok(out);
            }
            let alias = arm_seed_alias(&q.arm, q.seed);
            let label = format!("{}.s{}", q.arm, q.seed);
            let location = registry_subject(trial, &alias, &label)?.ok_or_else(|| {
                anyhow!(
                    "`{alias}` points at no checkpoint with a known location after train job {}",
                    started.job_id
                )
            })?;
            out.push(Subject {
                role: TrialRole::Eval,
                purpose: q.purpose,
                scored: ScoredSubject::Trial {
                    arm: q.arm.clone(),
                    trial_id: q.trial_id.clone(),
                    seed: q.seed,
                    seed_index: q.seed_index,
                    run_uid: started.job_id.clone(),
                    model_id: location.model_id.clone(),
                    config_fingerprint: q.config_fingerprint.clone(),
                },
                location,
            });
        }
        let scores_champion = match q.purpose {
            TrialPurpose::ChampionRescore => true,
            TrialPurpose::ChampionBootstrap | TrialPurpose::ConfigRescore => false,
            _ => spec.suite.rescore_champion == RescoreChampion::PerTrial,
        };
        if scores_champion
            && let Some((_, champion)) = folded.moves.last()
            && out.iter().all(|s| s.model_id() != champion.to.model_id)
            && let Some(location) = registry_subject(trial, CHAMPION_ALIAS, CHAMPION_ALIAS)?
        {
            out.push(Subject {
                role: TrialRole::ChampionEval,
                purpose: q.purpose,
                scored: ScoredSubject::Champion {
                    model_id: location.model_id.clone(),
                    config_fingerprint: champion
                        .pins
                        .as_ref()
                        .map(|p| p.config_fingerprint.clone())
                        .unwrap_or_default(),
                },
                location,
            });
        }
        if q.purpose == TrialPurpose::ConfigRescore {
            let src = verdict::Sources::from_env()?;
            for need in verdict::missing(&src, Some(&trial.tenant), trial.exp(), &q.arm)? {
                out.extend(rescore_subject(&need));
            }
        }
        Ok(out)
    }

    /// Gate 3a, then build, reserve (gate 6), launch and record one job.
    /// `Some` ends the driver run.
    pub(super) async fn launch(
        &mut self,
        trial: &Trial,
        spec: &ExperimentSpec,
        job: NextJob,
    ) -> Result<Option<Driven>> {
        if job.role == TrialRole::Train
            && let Some(refusal) = self.preflight_gate(trial, spec).await?
        {
            return self.refuse(trial, refusal).map(Some);
        }
        if job.role == TrialRole::Train && trial.queued.purpose == TrialPurpose::ChampionBootstrap {
            self.claim_model_name(trial)?;
        }
        let purpose = job
            .subject
            .as_ref()
            .map_or(trial.queued.purpose, |s| s.purpose);
        let marker = TrialMarker::new(
            trial.exp(),
            &trial.tenant,
            &trial.queued.arm,
            trial.queued.seed,
            trial.queued.seed_index,
            job.role,
            purpose,
        )
        .with_config_fingerprint(trial.queued.config_fingerprint.clone());
        let tspec =
            super::trial::trial_spec(spec, &trial.arm.resolved, &marker, trial.pins.clone());
        let tenant = crate::tenant::Tenant::parse(&trial.tenant)
            .ok_or_else(|| anyhow!("`{}` is not a valid tenant", trial.tenant))?;
        let job_id = crate::jobs::new_job_id();
        let read = self.read()?;

        // The plan.
        let (name, mut plan, model_node, workloads) = match &job.subject {
            None => {
                let mut inputs = super::trial::TrainInputs::from_host(&tspec)?;
                let script = trial
                    .arm
                    .resolved
                    .target
                    .as_ref()
                    .is_some_and(|t| t.decl.is_some());
                if script && tspec.timeout_secs.is_none() {
                    let estimate = budget::preflight_estimate_ms(
                        &read,
                        &trial.tenant,
                        trial.exp(),
                        &trial.queued.config_fingerprint,
                    );
                    let ms = budget::script_timeout_ms(None, &trial.declared.budget, estimate);
                    inputs = inputs.with_default_timeout_secs(Some(ms.div_ceil(1000)));
                }
                let built = super::trial::build_train_plan_with(self.reg, &tspec, &inputs)?;
                let workloads: Vec<NodeEstimateInput> = built
                    .workloads
                    .iter()
                    .map(|w| {
                        NodeEstimateInput::new(w.workload.clone(), w.gpu_count).with_timeout_ms(
                            w.timeout
                                .map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX)),
                        )
                    })
                    .collect();
                (
                    tspec.recipe.clone(),
                    built.plan,
                    Some(built.model_node),
                    workloads,
                )
            }
            Some(subject) => {
                let plan = super::trial::build_eval_plan(
                    self.reg,
                    spec,
                    trial.pins.as_ref(),
                    &subject.location,
                    None,
                )?;
                let workloads = workloads_of(&plan)?;
                (plan.name.clone(), plan, None, workloads)
            }
        };
        if job.role == TrialRole::Train && self.ram_growth > 0 {
            grow_ram(&mut plan, model_node, self.ram_growth);
        }

        // Gate 6: the projection, the reservation and the ceilings.
        let folded = Folded::of(&read, &trial.declared);
        let champion_arm = folded
            .moves
            .last()
            .and_then(|(_, c)| c.pins.as_ref().and_then(|p| p.arm.clone()));
        let state = budget::BudgetState::from_ledger(&read, &trial.tenant, trial.exp());
        let request =
            ProjectionRequest::new(&trial.tenant, trial.exp(), &trial.queued.arm, job.role)
                .with_fingerprint(Some(&trial.queued.config_fingerprint))
                .with_champion_arm(champion_arm.as_deref())
                .with_remaining_gpu_ms(
                    state
                        .clone()
                        .excluding_trial(trial.id())
                        .remaining_gpu_ms(&trial.declared.budget),
                );
        let history = budget::host_history(history_repo(&read, trial));
        let projection = match budget::project(&workloads, &read, &request, &history) {
            Ok(projection) => projection,
            Err(refusal) => {
                if let Some(hint) = &refusal.hint {
                    eprintln!("{hint}");
                }
                return self.refuse(trial, refusal.reason).map(Some);
            }
        };
        let others = state.excluding_job(&job_id);
        let mut ceilings: BTreeMap<u32, CeilingSource> = BTreeMap::new();
        let mut ceiling_ms = 0u64;
        let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
        for (idx, node_id) in order.iter().enumerate() {
            let Some(input) = workloads.get(idx).filter(|w| w.gpu_count > 0) else {
                continue;
            };
            let p80 = match history(&input.workload) {
                blut_types::queue::Estimate::Known { p80_ms, .. } => Some(p80_ms),
                _ => None,
            };
            let ceiling = budget::node_ceiling(&trial.declared.budget, &others, input, p80);
            ceilings.insert(u32::try_from(idx).unwrap_or(u32::MAX), ceiling.source);
            if let Some(wall) = ceiling.wall_ms {
                ceiling_ms = ceiling_ms.max(wall);
                let node = &mut plan.nodes[*node_id as usize];
                let current = node.timeout.unwrap_or_else(|| node.stage.timeout());
                let hard = Duration::from_millis(wall);
                node.timeout = Some(StageTimeout {
                    soft: current.soft,
                    hard: Some(current.hard.map_or(hard, |h| h.min(hard))),
                });
            }
        }
        let deadline = deadline_left(&read, trial);
        // The trial's jobs before this one, each handed the scratch this
        // one is (G11): the launch is judged with them.
        let trial_jobs = crate::run_facts::trial_jobs(&read, trial.exp(), trial.id(), &job_id);
        drop(read);

        // Early stopping, for a challenger's training.
        let (control, cell, disabled) = if job.role == TrialRole::Train {
            self.early_stop(trial, &tspec, model_node)?
        } else {
            (None, None, None)
        };

        let unit = if self.opts.detached && std::env::var_os("INVOCATION_ID").is_some() {
            super::unit::driver_unit_name(trial.exp(), trial.id())
        } else {
            String::new()
        };
        let started = TrialStarted::new(
            &trial.tenant,
            trial.exp(),
            champion::now_unix(),
            trial.id(),
            job.role,
            job.attempt,
            &job_id,
        )
        .with_unit(unit)
        .with_host(crate::host_identity::hostname())
        .with_reserved_gpu_ms(projection.gpu_ms)
        .with_ceiling_ms(ceiling_ms)
        .with_early_stop_disabled(disabled);
        if let Some(subject) = &job.subject {
            append_note(
                &self.notes(),
                &JobNote {
                    job_id: job_id.clone(),
                    role: job.role,
                    model_id: subject.model_id().to_string(),
                },
            )?;
        }
        if let Err(refusal) = budget::reserve(&self.ledger, &started, &trial.declared.budget)? {
            return self.refuse(trial, refusal).map(Some);
        }

        // The launch, under the trial ticket contract.
        let facts = RunFacts {
            intent: Some(crate::run_ledger::Intent::Campaign),
            experiment: Some(trial.exp().to_string()),
            arm: Some(trial.queued.arm.clone()),
            trial_id: Some(trial.id().to_string()),
            seed: Some(trial.queued.seed),
            seed_index: Some(trial.queued.seed_index),
            role: Some(job.role),
            purpose: Some(purpose),
            trial_attempt: Some(job.attempt),
            config_fingerprint: Some(trial.queued.config_fingerprint.clone()),
            track: Some(tspec.track.clone()),
            champion: trial.queued.champion.clone(),
            model_node,
            trial_jobs,
            ..RunFacts::default()
        };
        let launch = trial_launch(spec, &job_id, facts, control, deadline)?;
        eprintln!(
            "trial {}: {} job {job_id}, attempt {}",
            trial.id(),
            role_name(job.role),
            job.attempt
        );
        let began = Instant::now();
        let result = crate::cli::launch_trial_plan(
            self.reg,
            &name,
            plan,
            tenant,
            Some(trial.exp().to_string()),
            launch,
        )
        .await;
        let wall_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
        if let Err(error) = &result {
            eprintln!("job {job_id} of trial {}: {error:#}", trial.id());
        }

        // How it ended.
        let fact = fact_of(&result, &job_id, cell.as_ref().and_then(|c| c.get()));
        let classified = classify(
            &fact,
            &ClassifyCtx {
                retry: &spec.retry,
                ram_declared: ram_need_declared(spec, trial),
                ceilings: &ceilings,
                waited: !matches!(&result, Err(e) if lock_refusal(e)),
            },
        );
        let recorded = self.record_end(
            &started,
            &classified,
            wall_ms,
            model_node,
            job.subject.as_ref(),
        )?;
        Ok(match classified.next {
            Next::Stop => {
                self.last = Some(recorded);
                None
            }
            Next::Retry { after, grow_ram } => {
                self.retry_jobs.insert(job_id);
                if grow_ram {
                    self.ram_growth += 1;
                }
                tokio::time::sleep(after).await;
                None
            }
            Next::Again { after } => {
                tokio::time::sleep(after).await;
                None
            }
            Next::Refuse(refusal) => Some(self.refuse(trial, refusal)?),
        })
    }

    /// Append the job's `TrialEnded`: a completed train job after
    /// registering its model, a completed eval job with its scorecard.
    /// Returns the outcome recorded.
    fn record_end(
        &self,
        started: &TrialStarted,
        classified: &Classified,
        wall_ms: u64,
        model_node: Option<u32>,
        subject: Option<&Subject>,
    ) -> Result<TrialOutcome> {
        let job = started.job_id.as_str();
        let job_dir = crate::paths::job_dir(job).ok().filter(|d| d.is_dir());
        let mut ended = TrialEnded::new(started, champion::now_unix(), classified.outcome)
            .with_wall_ms(wall_ms)
            .with_stop(classified.stop.clone());
        if classified.outcome != TrialOutcome::NotAdmitted {
            ended = ended.with_gpu_ms(gpu_ms_of(job));
        }
        if let Some(dir) = &job_dir {
            ended = ended
                .with_findings(super::diagnose::findings(dir))
                .with_measured(super::diagnose::measured(dir, model_node.unwrap_or(0)));
        }
        if classified.outcome == TrialOutcome::Completed {
            match subject {
                None => {
                    if let Err(error) = super::aliases::on_train_end(job) {
                        eprintln!("register the model of train job {job}: {error}");
                    }
                }
                Some(subject) => match self.score(job, &subject.scored) {
                    Ok(id) => ended = ended.with_scorecard_id(Some(id)),
                    Err(error) => {
                        eprintln!("score eval job {job}: {error:#}");
                        ended.outcome = TrialOutcome::Failed;
                    }
                },
            }
        }
        let outcome = ended.outcome;
        self.ledger.append(&ended.into())?;
        Ok(outcome)
    }

    /// Score an eval job a lost driver left finished: its subject is what
    /// the driver noted before launching it.
    fn score_orphan(&self, trial: &Trial, job: &str, note: Option<&JobNote>) -> Result<String> {
        let dir = crate::paths::job_dir(job)?;
        let marker = super::marker::read_trial_marker(&dir)?;
        if let Some(subject) = marker.and_then(|m| m.subject) {
            return self.score(job, &subject);
        }
        let note = note.ok_or_else(|| anyhow!("no record says what eval job {job} scored"))?;
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let spec = trial.spec()?;
        let subject = self
            .subjects(&read, trial, &spec, &folded)?
            .into_iter()
            .find(|s| s.role == note.role && s.model_id() == note.model_id)
            .ok_or_else(|| anyhow!("what eval job {job} scored ({}) is gone", note.model_id))?;
        self.score(job, &subject.scored)
    }

    /// Name the job's subject in its `trial.json`, then record its scorecard.
    /// The id is the one that counts: recorded now, there already, or the
    /// earlier measurement a different one conflicts with (D13).
    fn score(&self, job: &str, scored: &ScoredSubject) -> Result<String> {
        let dir = crate::paths::job_dir(job)?;
        let marker = super::marker::read_trial_marker(&dir)?
            .ok_or_else(|| anyhow!("eval job {job} has no trial.json"))?;
        if marker.subject.is_none() {
            super::marker::write_trial_marker(&dir, &marker.with_subject(Some(scored.clone())))?;
        }
        let card = super::scorecard::from_eval_job(job)?;
        Ok(super::scorecard::record(&self.ledger, &card)?
            .scorecard_id()
            .to_string())
    }

    /// Claim the experiment's model name before the first champion trains,
    /// so its train job can register the checkpoint under it (D3). Nothing
    /// when the experiment has a name, or another experiment owns this one.
    fn claim_model_name(&self, trial: &Trial) -> Result<()> {
        let registry = crate::model_registry::open().map_err(|e| anyhow!("{e}"))?;
        let tenant = trial.tenant.as_str();
        let name = trial.declared.model.as_str();
        let claimed = crate::model_registry::claimed_name(&registry, tenant, trial.exp())
            .map_err(|e| anyhow!("{e}"))?;
        let owner = crate::model_registry::name_owner(&registry, tenant, name)
            .map_err(|e| anyhow!("{e}"))?;
        if claimed.is_some() || owner.is_some() {
            return Ok(());
        }
        let now = champion::now_unix();
        crate::model_registry::claim_name(&registry, tenant, name, trial.exp(), now)
            .map_err(|e| anyhow!("{e}"))?;
        let line = blut_types::experiment::ModelClaimed::new(
            tenant,
            trial.exp(),
            now,
            name,
            super::actor::acting_user(),
        );
        Ok(self.ledger.append(&line.into())?)
    }

    /// Gate 3a: the preflight of a script arm, on the arm as it was
    /// submitted. A failed one refuses this trial, and every other seed of
    /// the arm finds the same record.
    async fn preflight_gate(
        &self,
        trial: &Trial,
        spec: &ExperimentSpec,
    ) -> Result<Option<TrialRefusal>> {
        let script = trial
            .arm
            .resolved
            .target
            .as_ref()
            .is_some_and(|t| t.decl.is_some());
        if !script || !spec.preflight.enabled || trial.queued.preflight_skipped.is_some() {
            return Ok(None);
        }
        let host = crate::host_identity::hostname();
        let on_file = {
            let read = self.read()?;
            super::preflight::latest(
                &read,
                trial.exp(),
                &trial.queued.config_fingerprint,
                &trial.suite_hash,
                &host,
            )
            .cloned()
        };
        let record = match on_file {
            Some(found) if !matches!(found.outcome, PreflightOutcome::Skipped { .. }) => found,
            _ => {
                let req = PreflightRequest {
                    wait: GpuWait::Unlimited,
                    force: false,
                    run_secs: None,
                    frozen: Some(FrozenArm {
                        resolved: trial.arm.resolved.clone(),
                        suite_pins: trial.pins.clone(),
                    }),
                };
                self.preflight
                    .run(self.reg, trial.exp(), &trial.queued.arm, req)
                    .await?
            }
        };
        Ok(preflight_refusal(&record))
    }

    /// The early-stopping policy of a challenger's train job, its decision
    /// cell, and why it is off when it was asked for.
    #[allow(clippy::type_complexity)]
    fn early_stop(
        &self,
        trial: &Trial,
        tspec: &TrialSpec,
        model_node: Option<u32>,
    ) -> Result<(
        Option<Arc<dyn crate::framework::control::ControlPolicy>>,
        Option<super::stop::DecisionCell>,
        Option<String>,
    )> {
        let Some(early) = tspec.early_stop.as_ref() else {
            return Ok((None, None, None));
        };
        if trial.queued.purpose != TrialPurpose::Challenger {
            return Ok((None, None, None));
        }
        let Some(direction) = direction_of(&trial.declared, &early.metric) else {
            return Ok((
                None,
                None,
                Some(format!(
                    "the experiment declares no direction for `{}`",
                    early.metric
                )),
            ));
        };
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let curve = reference_curve(&folded, &early.metric, &early.budget_key)?;
        if let Some(reason) =
            super::stop::disabled_reason(tspec, &trial.arm.resolved.deltas, curve.as_ref())
        {
            return Ok((None, None, Some(reason)));
        }
        let Some(curve) = curve else {
            return Ok((None, None, None));
        };
        let stop = super::stop::ChampionStop::new(early, direction, curve, model_node);
        let cell = stop.decision_cell();
        Ok((Some(Arc::new(stop)), Some(cell), None))
    }

    fn refuse(&self, trial: &Trial, refusal: TrialRefusal) -> Result<Driven> {
        eprintln!("trial {} refused: {refusal:?}", trial.id());
        let line = TrialRefused::new(
            &trial.tenant,
            trial.exp(),
            champion::now_unix(),
            trial.id(),
            refusal.clone(),
        );
        self.ledger.append(&line.into())?;
        Ok(Driven::Refused(refusal))
    }
}
