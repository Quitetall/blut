// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Planning one batch of trials and appending it to the ledger.

use super::*;

// ── one batch of trials ─────────────────────────────────────────────

/// A trial to append: queued, and refused at once when `refusal` is set.
struct Planned {
    queued: TrialQueued,
    refusal: Option<TrialRefusal>,
}

/// Steps 4 to 7 for `batch`: the trials of each side, skipped when done or
/// live, their train plans built dry, the preflight gate, the projection,
/// and one locked append of everything, the budget checked under the lock.
/// Returns the ids of the trials queued; `report` gets the rest.
pub(super) fn plan_and_append(
    s: &Session<'_>,
    batch: Batch,
    champion: (Option<ChampionRef>, String),
    rerun: Option<&str>,
    no_preflight: bool,
    report: &mut SubmitReport,
) -> Result<Vec<String>> {
    let (champion_ref, digest) = champion;
    let live: BTreeSet<String> = s
        .folded()
        .map(|f| {
            f.live_trials()
                .into_iter()
                .map(|q| q.trial_id.clone())
                .collect()
        })
        .unwrap_or_default();
    let now = champion::now_unix();
    let mut planned: Vec<Planned> = Vec::new();
    let mut lines: Vec<ExpRecord> = Vec::new();
    if s.declare {
        lines.push(s.declared.clone().into());
    }
    if s.claim {
        lines.push(ModelClaimed::new(s.tenant(), s.exp(), now, &s.model, &s.actor).into());
    }
    for side in &batch.sides {
        let fp = side.created.config_fingerprint.clone();
        let arm = side.created.arm.clone();
        let mut trials: Vec<(u64, u32, TrialPurpose, Option<String>)> = Vec::new();
        for &(seed, index, purpose) in &side.seeds {
            let id = blut_types::experiment::trial_id(s.exp(), &arm, seed);
            if live.contains(&id) {
                report.skipped_live.push(id);
                continue;
            }
            let done = !batch.no_train && trial_done(s.read(), s.tenant(), s.exp(), &id, &fp);
            let reason = match (done, rerun) {
                (true, None) => {
                    report.skipped_done.push(id);
                    continue;
                }
                (true, Some(reason)) => Some(reason.to_string()),
                (false, _) => None,
            };
            trials.push((seed, index, purpose, reason));
        }
        let Some(&(first_seed, first_index, first_purpose, _)) = trials.first() else {
            continue;
        };
        let script = side
            .created
            .resolved
            .target
            .as_ref()
            .is_some_and(|t| t.decl.is_some());

        // 5a. The newest preflight of this config, suite and host.
        let mut preflight_skipped = None;
        if !batch.no_train && script && s.ctx.spec.preflight.enabled {
            let latest =
                super::preflight::latest(s.read(), s.exp(), &fp, &s.declared.suite_hash, &s.host);
            if let Some(found) = latest.filter(|r| matches!(r.outcome, PreflightOutcome::Failed)) {
                if no_preflight {
                    eprintln!(
                        "warning: arm `{arm}` failed its preflight; it is queued anyway \
                         (--no-preflight, recorded as skipped by {})",
                        s.actor
                    );
                    preflight_skipped = Some(s.actor.clone());
                } else {
                    eprintln!("{}", preflight_findings(&arm, found));
                    let refusal = super::driver::preflight_refusal(found)
                        .unwrap_or(TrialRefusal::Preflight { codes: Vec::new() });
                    for (seed, ..) in &trials {
                        report.refused.push((
                            blut_types::experiment::trial_id(s.exp(), &arm, *seed),
                            refusal.clone(),
                        ));
                    }
                    continue;
                }
            }
        }

        // 5 and 6. The train plan, built dry, and its projection.
        let (projected, refusal) = if batch.no_train {
            (0, None)
        } else {
            project_side(s, side, first_seed, first_index, first_purpose)?
        };
        if side.register {
            lines.push(side.created.clone().into());
        }
        for (seed, index, purpose, reason) in trials {
            let queued = TrialQueued::new(s.tenant(), s.exp(), now, &arm, seed, index, purpose)
                .with_champion(champion_ref.clone())
                .with_pins_digest(digest.clone())
                .with_config_fingerprint(fp.clone())
                .with_projected_gpu_ms(projected)
                .with_approval(s.approval())
                .with_rerun_reason(reason)
                .with_suite_hash(Some(s.declared.suite_hash.clone()))
                .with_preflight_skipped(preflight_skipped.clone());
            planned.push(Planned {
                queued,
                refusal: refusal.clone(),
            });
        }
    }
    if planned.is_empty() {
        // Nothing to queue: nothing is written, not even a declaration.
        return Ok(Vec::new());
    }

    // 2. The model name, then 7. one locked append.
    claim_in_registry(s)?;
    let budget_spec = s.ctx.spec.budget.clone();
    let (tenant, exp) = (s.tenant().to_string(), s.exp().to_string());
    let after = batch.after;
    let (queued, refused) = s.ctx.sources.ledger().update(move |read| {
        let mut state = BudgetState::from_ledger(read, &tenant, &exp);
        let mut out = lines;
        let mut queued = Vec::new();
        let mut refused = Vec::new();
        for p in planned {
            let id = p.queued.trial_id.clone();
            state.queued.remove(&id);
            let projected = p.queued.projected_gpu_ms;
            let projection = Projection::new(projected, 0, budget::ProjectionSource::Unknown);
            let refusal = p
                .refusal
                .or_else(|| budget::check(&budget_spec, &state, &projection).err());
            out.push(p.queued.into());
            match refusal {
                Some(reason) => {
                    out.push(TrialRefused::new(&tenant, &exp, now, &id, reason.clone()).into());
                    refused.push((id, reason));
                }
                None => {
                    state.queued.insert(id.clone(), projected);
                    queued.push(id);
                }
            }
        }
        out.extend(after);
        Ok((out, (queued, refused)))
    })?;
    for (id, reason) in &refused {
        eprintln!("trial {id} refused: {}", refusal_text(reason));
    }
    report.refused.extend(refused);
    if s.approval() == ApprovalState::Pending {
        report.awaiting_approval.extend(queued.iter().cloned());
    }
    report.queued.extend(queued.iter().cloned());
    Ok(queued)
}

/// Claim the experiment's model name in the registry on first use (D3);
/// its `model_claimed` line goes with the batch.
pub(super) fn claim_in_registry(s: &Session<'_>) -> Result<()> {
    if !s.claim {
        return Ok(());
    }
    let conn = mr::open_at(&s.ctx.sources.registry_db).map_err(|e| anyhow!("{e}"))?;
    match mr::name_owner(&conn, s.tenant(), &s.model).map_err(|e| anyhow!("{e}"))? {
        Some(owner) if owner == s.exp() => Ok(()),
        Some(owner) => Err(usage(format!(
            "model name `{}` belongs to experiment `{owner}`",
            s.model
        ))),
        None => mr::claim_name(&conn, s.tenant(), &s.model, s.exp(), champion::now_unix())
            .map(|_| ())
            .map_err(|e| anyhow!("{e}")),
    }
}

/// Whether trial `id` of config `fingerprint` is done: its newest queue line
/// has that config and an eval job of it scored its own checkpoint.
fn trial_done(read: &ExpLedgerRead, tenant: &str, exp: &str, id: &str, fingerprint: &str) -> bool {
    let newest = read.records.iter().rev().find_map(|r| match r {
        ExpRecord::TrialQueued(q)
            if q.tenant == tenant && q.experiment == exp && q.trial_id == id =>
        {
            Some(q)
        }
        _ => None,
    });
    if newest.is_none_or(|q| q.config_fingerprint != fingerprint) {
        return false;
    }
    read.records.iter().any(|r| match r {
        ExpRecord::ScorecardRecorded(c) if c.tenant == tenant && c.experiment == exp => {
            matches!(&c.scorecard.subject, ScoredSubject::Trial { trial_id, config_fingerprint, .. }
                if trial_id == id && config_fingerprint == fingerprint)
        }
        _ => false,
    })
}

/// Steps 5 and 6 for one side: build its train plan dry with the first seed
/// (the plans of its seeds differ in the seed only) and project one train
/// job. A plan that does not build refuses the submit; a projection the
/// budget refuses is the refusal every trial of the side gets.
fn project_side(
    s: &Session<'_>,
    side: &Side,
    seed: u64,
    index: u32,
    purpose: TrialPurpose,
) -> Result<(u64, Option<TrialRefusal>)> {
    let created = &side.created;
    let marker = TrialMarker::new(
        s.exp(),
        s.tenant(),
        &created.arm,
        seed,
        index,
        TrialRole::Train,
        purpose,
    )
    .with_config_fingerprint(created.config_fingerprint.clone());
    let tspec = super::trial::trial_spec(
        &s.ctx.spec,
        &created.resolved,
        &marker,
        s.declared.suite_pins.clone(),
    );
    let mut inputs = super::trial::TrainInputs::from_host(&tspec)?;
    let script = created
        .resolved
        .target
        .as_ref()
        .is_some_and(|t| t.decl.is_some());
    let estimate =
        budget::preflight_estimate_ms(s.read(), s.tenant(), s.exp(), &created.config_fingerprint);
    if script && tspec.timeout_secs.is_none() {
        let ms = budget::script_timeout_ms(None, &s.ctx.spec.budget, estimate);
        inputs = inputs.with_default_timeout_secs(Some(ms.div_ceil(1000)));
    }
    let built = super::trial::build_train_plan_with(s.reg, &tspec, &inputs).map_err(|e| {
        usage(format!(
            "the train plan of arm `{}` does not build: {e:#}",
            created.arm
        ))
    })?;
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
    let state = BudgetState::from_ledger(s.read(), s.tenant(), s.exp());
    let champion_arm = s.pins().and_then(|p| p.arm.clone());
    let request = ProjectionRequest::new(s.tenant(), s.exp(), &created.arm, TrialRole::Train)
        .with_fingerprint(Some(&created.config_fingerprint))
        .with_champion_arm(champion_arm.as_deref())
        .with_remaining_gpu_ms(state.remaining_gpu_ms(&s.ctx.spec.budget));
    let history = budget::host_history(history_repo(s));
    match budget::project(&workloads, s.read(), &request, &history) {
        Ok(projection) => Ok((projection.gpu_ms, None)),
        Err(refusal) => {
            if let Some(hint) = &refusal.hint {
                eprintln!("{hint}");
            }
            Ok((0, Some(refusal.reason)))
        }
    }
}

/// The repository duration estimates are keyed on: that of the
/// experiment's newest job on record.
fn history_repo(s: &Session<'_>) -> Option<String> {
    s.read()
        .records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::TrialStarted(t) if t.tenant == s.tenant() && t.experiment == s.exp() => {
                let dir = crate::paths::job_dir(&t.job_id).ok()?;
                crate::jobs::read_provenance_at(&dir).ok().flatten()?.repo
            }
            _ => None,
        })
}

pub(super) fn preflight_findings(arm: &str, record: &PreflightRecord) -> String {
    let mut text = format!(
        "arm `{arm}` failed its preflight on {}; nothing of it is queued:",
        record.host
    );
    for f in &record.findings {
        if f.level == FindingLevel::Error {
            text.push_str(&format!("\n  {}: {}", f.code, f.title));
        }
    }
    text.push_str("\nfix it and submit again, or pass --no-preflight");
    text
}

/// A refusal in words.
pub(crate) fn refusal_text(reason: &TrialRefusal) -> String {
    match reason {
        TrialRefusal::Budget { .. } => budget::BudgetRefusal::new(reason.clone()).to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| format!("{other:?}")),
    }
}
