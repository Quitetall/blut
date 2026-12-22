// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The arms a submit queues, and the seeds each one runs.

use super::*;

// ── the arms to queue ───────────────────────────────────────────────

/// Step 1 and 1b for a person's arm: the revision its trials use, and
/// whether it is a new one.
pub(super) fn user_arm(
    s: &Session<'_>,
    name: &str,
    notes: &mut Vec<String>,
) -> Result<(ArmCreated, bool)> {
    if is_reserved_arm_name(name) {
        return Err(usage(format!(
            "arm names starting with `champion` are the engine's; `{name}` cannot be submitted \
             (see `blut exp champion …`)"
        )));
    }
    let state = arms::state_name(&s.ctx, name);
    if !matches!(state, "draft" | "open") {
        return Err(usage(format!(
            "arm `{name}` is {state}; `blut exp arm revive {} {name} --reason WHY` opens it again",
            s.exp()
        )));
    }
    let (live, scored) = arms::trial_status(&s.ctx, name);
    if live || scored {
        let newest = arms::revisions(&s.ctx, name)
            .last()
            .copied()
            .cloned()
            .ok_or_else(|| anyhow!("arm `{name}` has trials and no registration"))?;
        // Its revision is fixed: the file is not read again.
        if let Ok(path) = spec::arm_path(&s.ctx.dir, name)
            && let Ok(bytes) = std::fs::read(&path)
            && arms::sha256_hex(&bytes) != newest.spec_sha256
        {
            notes.push(format!(
                "{} changed since arm `{name}` was submitted; its trials keep the submitted \
                 config. `blut exp arm rebase {} {name}` makes a new arm of the change",
                path.display(),
                s.exp()
            ));
        }
        return Ok((newest, false));
    }
    let (arm, resolved) = arms::resolve_named(s.reg, &s.ctx, name, &ResolveOptions::new())
        .map_err(|e| {
            let mut text = format!("arm `{name}` does not pass its checks: {e}");
            for warning in &e.warnings {
                text.push_str(&format!("\n  warning: {warning}"));
            }
            usage(text)
        })?;
    let path = spec::arm_path(&s.ctx.dir, name)?;
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    match arms::created_record(
        &s.ctx,
        &arm,
        &resolved,
        &arms::sha256_hex(&bytes),
        champion::now_unix(),
    )
    .map_err(usage)?
    {
        Some(created) => Ok((created, true)),
        None => arms::revision(&s.ctx, name, Some(&resolved.fingerprint))
            .cloned()
            .map(|c| (c, false))
            .ok_or_else(|| anyhow!("arm `{name}` has no registration of its config")),
    }
}

/// Register an engine arm (`champion-0`, `champion-r-<fp12>`) as
/// [`user_arm`] does a person's: once per config. A new config is a new
/// revision even while an older one has trials: nobody edits these arms.
pub(super) fn engine_arm(s: &Session<'_>, engine: &EngineArm) -> Result<(ArmCreated, bool)> {
    let text = arms::arm_text(&engine.spec).map_err(|e| anyhow!("{e}"))?;
    let name = engine.spec.name.as_str();
    if let Some(found) = arms::revisions(&s.ctx, name)
        .into_iter()
        .rev()
        .find(|a| a.config_fingerprint == engine.resolved.fingerprint)
    {
        return Ok((found.clone(), false));
    }
    let revision = arms::revisions(&s.ctx, name)
        .last()
        .map_or(1, |a| a.revision + 1);
    let created = ArmCreated::new(
        s.tenant(),
        champion::now_unix(),
        &engine.spec.hypothesis,
        engine.spec.author.clone(),
        engine.resolved.clone(),
    )
    .with_revision(revision)
    .with_control(engine.spec.control)
    .with_spec_sha256(arms::sha256_hex(text.as_bytes()));
    Ok((created, true))
}

/// The seeds one side of a comparison gets: `--seeds`, else the arm's
/// `[seeds]`, else the experiment's `per_arm`, else every listed seed when
/// the preflight estimate says the side trains within [`QUICK_SIDE_MS`], and
/// one otherwise or without an estimate. The text says why.
pub(super) fn seed_count(
    s: &Session<'_>,
    created: &ArmCreated,
    asked: Option<u32>,
) -> (u32, String) {
    if let Some(n) = asked {
        return (n, "--seeds".to_string());
    }
    match &created.seeds {
        Some(SeedSpec::Count(n)) => return (*n, "the arm's [seeds]".to_string()),
        Some(SeedSpec::List(seeds)) => {
            return (
                u32::try_from(seeds.len()).unwrap_or(u32::MAX),
                "the arm's [seeds]".to_string(),
            );
        }
        _ => {}
    }
    if let Some(n) = s.ctx.spec.seeds.per_arm {
        return (n, "[seeds] per_arm".to_string());
    }
    let listed = u32::try_from(s.ctx.spec.seeds.list.len())
        .unwrap_or(u32::MAX)
        .max(1);
    match budget::preflight_estimate_ms(s.read(), s.tenant(), s.exp(), &created.config_fingerprint)
    {
        Some(ms) if ms.saturating_mul(u64::from(listed)) <= QUICK_SIDE_MS => (
            listed,
            format!(
                "every listed seed: one trains in about {} by its preflight",
                human_ms(ms)
            ),
        ),
        Some(ms) => (
            1,
            format!(
                "one seed: one trains in about {} by its preflight, too long for {listed}",
                human_ms(ms)
            ),
        ),
        None => (1, "one seed: there is no preflight estimate".to_string()),
    }
}

/// Seed `i` of a side: the `i`-th listed seed, then on from the largest
/// listed seed + 1.
pub(super) fn nth_seed(list: &[u64], i: u32) -> u64 {
    let i = i as usize;
    match list.get(i) {
        Some(seed) => *seed,
        None => {
            let next = list.iter().max().map_or(0, |m| m.saturating_add(1));
            next.saturating_add((i - list.len()) as u64)
        }
    }
}

/// The place of `seed` in a side's order: its index in the list, else after
/// the list as [`nth_seed`] counts.
pub(super) fn index_of(list: &[u64], seed: u64) -> u32 {
    if let Some(i) = list.iter().position(|s| *s == seed) {
        return u32::try_from(i).unwrap_or(u32::MAX);
    }
    let next = list.iter().max().map_or(0, |m| m.saturating_add(1));
    let extra = seed.saturating_sub(next);
    u32::try_from((list.len() as u64).saturating_add(extra)).unwrap_or(u32::MAX)
}

/// `n` seeds no trial of a config used (`used`): unused listed seeds first,
/// then upward from the largest seed used + 1. No `(config, seed)` trains
/// twice, so no retrain poses as an independent replicate.
pub(super) fn replicate_seeds(list: &[u64], used: &BTreeSet<u64>, n: u32) -> Vec<u64> {
    let mut out: Vec<u64> = list
        .iter()
        .copied()
        .filter(|s| !used.contains(s))
        .take(n as usize)
        .collect();
    let mut next = used
        .iter()
        .chain(list)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    while out.len() < n as usize {
        if !used.contains(&next) && !out.contains(&next) {
            out.push(next);
        }
        next = next.saturating_add(1);
    }
    out
}

/// The seeds trials of config `fingerprint` used, whatever became of them.
pub(super) fn used_seeds(
    read: &ExpLedgerRead,
    tenant: &str,
    exp: &str,
    fingerprint: &str,
) -> BTreeSet<u64> {
    read.records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialQueued(q)
                if q.tenant == tenant
                    && q.experiment == exp
                    && q.config_fingerprint == fingerprint =>
            {
                Some(q.seed)
            }
            ExpRecord::ScorecardRecorded(c) if c.tenant == tenant && c.experiment == exp => {
                match &c.scorecard.subject {
                    ScoredSubject::Trial {
                        seed,
                        config_fingerprint,
                        ..
                    } if config_fingerprint == fingerprint => Some(*seed),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

/// The seeds of config `fingerprint` that count for a config-level verdict:
/// scored, or on their way (queued or running).
pub(super) fn counted_seeds(s: &Session<'_>, fingerprint: &str) -> BTreeSet<u64> {
    let mut seeds: BTreeSet<u64> = BTreeSet::new();
    if let Some(f) = s.folded() {
        for card in &f.scorecards {
            if let ScoredSubject::Trial {
                seed,
                config_fingerprint,
                ..
            } = &card.scorecard.subject
                && config_fingerprint == fingerprint
            {
                seeds.insert(*seed);
            }
        }
        for q in f.live_trials() {
            if q.config_fingerprint == fingerprint {
                seeds.insert(q.seed);
            }
        }
    }
    if let Some(pins) = s.pins()
        && pins.config_fingerprint == fingerprint
        && let Some(seed) = pins.seed
    {
        seeds.insert(seed);
    }
    seeds
}

pub(super) fn human_ms(ms: u64) -> String {
    let secs = ms.div_ceil(1000);
    match secs {
        0..=119 => format!("{secs} s"),
        120..=7199 => format!("{} min", secs.div_ceil(60)),
        _ => format!("{} h", secs.div_ceil(3600)),
    }
}
