// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The champion verbs: set, train, rescore and replicate.

use super::*;

// ── the champion ────────────────────────────────────────────────────

/// `blut exp champion set <exp> <ref>`: the first champion, from a
/// checkpoint that exists. With a scorecard of it on the current suite it is
/// set at once. Else, for `job:<id>` (or a `model://` with an origin job), a
/// bootstrap trial of `champion-0` adopts that job as its train job, scores
/// the checkpoint, and its driver sets the champion. A bare hash without a
/// scorecard is refused: nothing says where it is. The trial ids queued.
pub async fn champion_set(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    reference: &str,
    reason: &str,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    refuse_second_champion(&s)?;
    let model = champion::resolve_model_ref(&s.ctx.sources, Some(s.tenant()), exp, reference)
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;

    // A scorecard of it on this suite: set it now.
    let card = s.folded().and_then(|f| {
        f.scorecards
            .iter()
            .rev()
            .find(|c| {
                c.scorecard.subject.model_id() == model.hash
                    && c.scorecard.suite_hash == s.declared.suite_hash
            })
            .map(|c| c.scorecard_id.clone())
    });
    if let Some(card) = card {
        if s.declare {
            s.ctx.sources.ledger().append(&s.declared.clone().into())?;
        }
        let moved = champion::bootstrap(
            &s.ctx.sources,
            Some(s.tenant()),
            exp,
            reference,
            &card,
            &s.actor,
            reason,
        )
        .await?;
        eprintln!("the champion of {exp} is now {}", moved.to);
        if model.job.is_none() {
            eprintln!(
                "note: {} was set by bare hash: it has no origin, so it can be compared against \
                 but never replicated",
                model.hash
            );
        }
        return Ok(Vec::new());
    }
    let Some(job) = model.job.clone() else {
        return Err(usage(format!(
            "{} has no scorecard on the current suite and no job says where it is, so it cannot \
             be scored; set the champion by job:<id>",
            model.hash
        )));
    };

    // The bootstrap trial: champion-0 with the job's config, the job as its
    // train job.
    let (live, scored) = arms::trial_status(&s.ctx, BOOTSTRAP_ARM);
    if live || scored {
        return Err(usage(format!(
            "a first champion of `{exp}` is on its way already (arm {BOOTSTRAP_ARM}); `blut exp \
             board {exp}` shows it"
        )));
    }
    let engine = adopted_arm(&s, &job)?;
    let (created, register) = engine_arm(&s, &engine)?;
    let seed = nth_seed(&s.ctx.spec.seeds.list, 0);
    let trial = blut_types::experiment::trial_id(exp, BOOTSTRAP_ARM, seed);
    let (node, location) = model_location(&s, &job, &model.hash)?;
    let now = champion::now_unix();
    claim_in_registry(&s)?;
    {
        let mut conn = mr::open_at(&s.ctx.sources.registry_db).map_err(|e| anyhow!("{e}"))?;
        let origin = ModelOrigin::new(&model.hash, s.tenant(), &s.model, &job)
            .with_trial(exp, BOOTSTRAP_ARM, seed, 0)
            .with_node_idx(Some(node))
            .with_location(Some(location))
            .with_host(Some(s.host.clone()))
            .with_config_fingerprint(Some(created.config_fingerprint.clone()));
        mr::register_arm_model(&mut conn, &origin, now).map_err(usage)?;
    }
    let started = TrialStarted::new(s.tenant(), exp, now, &trial, TrialRole::Train, 1, &job)
        .with_host(s.host.clone());
    let ended = TrialEnded::new(&started, now, TrialOutcome::Completed);
    let batch = Batch {
        sides: vec![Side {
            created,
            register,
            seeds: vec![(seed, 0, TrialPurpose::ChampionBootstrap)],
        }],
        after: vec![started.into(), ended.into()],
        no_train: true,
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(&s, batch, (None, String::new()), None, false, &mut report)?;
    if queued.is_empty() {
        return Err(anyhow!(
            "the bootstrap trial was not queued: {:?}",
            report.refused
        ));
    }
    eprintln!(
        "trial {trial} scores checkpoint {} of job {job}; its driver sets the champion ({reason})",
        model.hash
    );
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
}

fn refuse_second_champion(s: &Session<'_>) -> Result<()> {
    match &s.champion {
        Some(state) => Err(usage(format!(
            "experiment `{}` has a champion already ({}); `blut exp promote` and `blut exp \
             rollback` move it",
            s.exp(),
            state.model_hash
        ))),
        None => Ok(()),
    }
}

/// `champion-0` with the config of job `job`: parent `job:<id>`, no changes.
/// The target's defaults when the job's config cannot be read.
fn adopted_arm(s: &Session<'_>, job: &str) -> Result<EngineArm> {
    let author =
        blut_types::experiment::Author::new(blut_types::experiment::AuthorKind::Agent, "blut")
            .with_on_behalf_of(Some(s.actor.clone()));
    let spec = ArmSpec::new(
        BOOTSTRAP_ARM,
        format!("the first champion, the checkpoint of job {job}"),
        author,
        ParentRef::new(format!("job:{job}")),
    )
    .with_control(true);
    let opts = ResolveOptions::new().with_control(true);
    match arms::resolve_inner(
        s.reg,
        &s.ctx,
        &spec,
        &opts,
        &mut Vec::new(),
        Identity::Bootstrap,
    ) {
        Ok(resolved) => {
            let mut spec = spec;
            spec.parent = resolved.parent.clone();
            Ok(EngineArm { spec, resolved })
        }
        Err(e) => {
            eprintln!(
                "warning: the config of job {job} could not be read ({e}); {BOOTSTRAP_ARM} \
                 records the target's defaults"
            );
            arms::resolve_bootstrap(s.reg, &s.ctx).map_err(|e| usage(e.to_string()))
        }
    }
}

/// Where job `job` keeps checkpoint `hash`: its node, and the folder an eval
/// job reads (the stage directory, the folder a cache hit restored it to, or
/// a script node's `out/`).
fn model_location(s: &Session<'_>, job: &str, hash: &str) -> Result<(u32, String)> {
    let db = crate::lineage_db::LineageDb::open_read_only_at(&s.ctx.sources.lineage_db)?
        .ok_or_else(|| usage("there is no lineage index, so the job's checkpoint is unknown"))?;
    let rows = db.find_artifacts("")?;
    let row = rows
        .iter()
        .find(|a| a.job_id == job && a.content_hash == hash)
        .ok_or_else(|| {
            usage(format!(
                "job {job} has no output {hash} in the lineage index"
            ))
        })?;
    let node = u32::try_from(row.stage_idx).map_err(|_| anyhow!("bad stage index"))?;
    let stage_dir = s
        .ctx
        .sources
        .jobs_dir
        .join(job)
        .join("stages")
        .join(format!("{}-{}", row.stage_idx, row.stage_name));
    let restored = stage_dir.join(".artifact-import").join(hash);
    let base = if restored.is_dir() {
        restored
    } else {
        stage_dir
    };
    let node_file = blut_types::cookbook::NODE_OUTPUT_FILE;
    let out = base.join("out");
    let location = if !base.join(node_file).is_file() && out.join(node_file).is_file() {
        out
    } else {
        base
    };
    if !location.is_dir() {
        return Err(usage(format!(
            "the checkpoint of job {job} is not at {} any more",
            location.display()
        )));
    }
    Ok((node, location.display().to_string()))
}

/// `blut exp champion set <exp> --train`: train the first champion from the
/// target's defaults (`champion-0`), resolved from the files as they are
/// now. Its first seed is the bootstrap trial, the others control seeds that
/// wait for it. The trial ids queued.
pub async fn champion_train(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    seeds: Option<u32>,
    no_preflight: bool,
    how: Start,
) -> Result<Vec<String>> {
    if seeds == Some(0) {
        return Err(usage("--seeds must be at least 1"));
    }
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    refuse_second_champion(&s)?;
    let (live, scored) = arms::trial_status(&s.ctx, BOOTSTRAP_ARM);
    if live || scored {
        return Err(usage(format!(
            "arm {BOOTSTRAP_ARM} of `{exp}` has a trial queued, running or scored already; \
             `blut exp board {exp}` shows it"
        )));
    }
    let engine = arms::resolve_bootstrap(reg, &s.ctx).map_err(|e| usage(e.to_string()))?;
    let script = engine
        .resolved
        .target
        .as_ref()
        .is_some_and(|t| t.decl.is_some());
    if script && s.ctx.spec.preflight.enabled && !no_preflight {
        let req = super::preflight::PreflightRequest {
            wait: super::preflight::GpuWait::Secs(60),
            force: false,
            run_secs: None,
            frozen: Some(super::preflight::FrozenArm {
                resolved: engine.resolved.clone(),
                suite_pins: s.declared.suite_pins.clone(),
            }),
        };
        let record = super::preflight::run(reg, exp, BOOTSTRAP_ARM, req).await?;
        if matches!(record.outcome, PreflightOutcome::Failed) {
            return Err(CliExit::new(
                crate::cli::exit::EXIT_FAILED,
                preflight_findings(BOOTSTRAP_ARM, &record),
            ));
        }
    }
    // Read again: the preflight's estimate decides the seeds.
    drop(s);
    let s = Session::open(reg, exp, tenant)?;
    let (created, register) = engine_arm(&s, &engine)?;
    let (n, why) = seed_count(&s, &created, seeds);
    check_seed_use(&created, n)?;
    let seeds: Vec<(u64, u32, TrialPurpose)> = (0..n)
        .map(|i| {
            let purpose = if i == 0 {
                TrialPurpose::ChampionBootstrap
            } else {
                TrialPurpose::Control
            };
            (nth_seed(&s.ctx.spec.seeds.list, i), i, purpose)
        })
        .collect();
    eprintln!("{}", seed_note(&s, &created, &seeds, &why));
    let first = blut_types::experiment::trial_id(exp, BOOTSTRAP_ARM, seeds[0].0);
    let batch = Batch {
        sides: vec![Side {
            created,
            register,
            seeds,
        }],
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(
        &s,
        batch,
        (None, String::new()),
        None,
        no_preflight,
        &mut report,
    )?;
    let tenant = s.tenant().to_string();
    drop(s);
    if !report.refused.is_empty() {
        return Err(CliExit::new(
            1,
            format!("{BOOTSTRAP_ARM} was refused: {:?}", report.refused),
        ));
    }
    // Detached, only the bootstrap trial starts; its driver starts the rest.
    let only: BTreeSet<String> = std::iter::once(first).collect();
    let only = (how == Start::Detached).then_some(&only);
    start(reg, exp, Some(&tenant), how, only).await?;
    Ok(queued)
}

/// `blut exp champion rescore`: declare the experiment as its files are now
/// (the new suite pins), then score the champion on that suite (purpose
/// `champion_rescore`); its driver repins the champion. The trial ids
/// queued.
pub async fn champion_rescore(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    let state = s.champion.as_ref().ok_or_else(|| {
        usage(format!(
            "experiment `{exp}` has no champion to rescore; `blut exp champion set` sets one"
        ))
    })?;
    let pins = state.pins.as_ref().ok_or_else(|| {
        usage(format!(
            "the champion of `{exp}` was moved outside `blut exp` and has no pins; `blut exp \
             rollback {exp}` goes back to the last one `blut exp` set"
        ))
    })?;
    let arm = pins.arm.clone().ok_or_else(|| {
        usage(format!(
            "the champion of `{exp}` has no arm record (set by bare hash), so it cannot be \
             scored again; set the champion by job:<id>"
        ))
    })?;
    let created = s
        .folded()
        .and_then(|f| {
            f.revision(&arm, Some(&pins.config_fingerprint))
                .filter(|a| a.config_fingerprint == pins.config_fingerprint)
                .cloned()
        })
        .ok_or_else(|| usage(format!("arm `{arm}` of the champion is not registered")))?;
    let seed = pins.seed.unwrap_or(0);
    let index = index_of(&s.ctx.spec.seeds.list, seed);
    let reference = ChampionRef::new(&state.model_hash)
        .with_arm(Some(arm.clone()))
        .with_seed(pins.seed);
    let digest = super::ids::pins_digest(pins);
    let batch = Batch {
        sides: vec![Side {
            created,
            register: false,
            seeds: vec![(seed, index, TrialPurpose::ChampionRescore)],
        }],
        no_train: true,
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(
        &s,
        batch,
        (Some(reference), digest),
        None,
        false,
        &mut report,
    )?;
    if queued.is_empty() {
        return Err(CliExit::new(
            1,
            format!(
                "the rescore was not queued: live {:?}, refused {:?}",
                report.skipped_live, report.refused
            ),
        ));
    }
    eprintln!(
        "the champion of {exp} is scored on suite {}; its driver repins it",
        s.declared.suite_hash
    );
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
}

/// `blut exp champion replicate <exp> --seeds N`: train `n` more seeds of
/// the champion's config on its control arm `champion-r-<fp12>`, with seeds
/// no trial of that config used. The trial ids queued.
pub async fn champion_replicate(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    n: u32,
    how: Start,
) -> Result<Vec<String>> {
    if n == 0 {
        return Err(usage("--seeds must be at least 1"));
    }
    preflight_start(how)?;
    let s = Session::open(reg, exp, tenant)?;
    s.check_suite()?;
    let champion = s.champion_ref(false)?;
    let side = replicate_side(&s, n).map_err(|why| {
        usage(format!(
            "the champion of `{exp}` cannot be replicated: {why}"
        ))
    })?;
    eprintln!(
        "arm `{}`: {} seed(s) {:?} of the champion's config",
        side.created.arm,
        side.seeds.len(),
        side.seeds.iter().map(|x| x.0).collect::<Vec<_>>()
    );
    let batch = Batch {
        sides: vec![side],
        ..Batch::default()
    };
    let mut report = SubmitReport::new();
    let queued = plan_and_append(&s, batch, champion, None, false, &mut report)?;
    let tenant = s.tenant().to_string();
    drop(s);
    start(reg, exp, Some(&tenant), how, None).await?;
    Ok(queued)
}
