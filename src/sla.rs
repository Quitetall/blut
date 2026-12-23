// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SLA rules (ADR 0094) — declarative "this run should finish by T / data must
//! be no older than N", evaluated as a PURE read over run observations (the
//! jobs store + lineage timestamps). Charter-clean: `blut schedule sla check` reads and
//! writes only `sla.jsonl`; it never mutates a run, opens a socket, or launches
//! anything. A breach is itself an event the notify sidecar (or a re-trigger)
//! consumes.
//!
//! The breach RECORD is the keystone [`blut_types::sla::SlaBreach`] so the
//! producer here and the `blut-notify` consumer share one definition. Every
//! `summary` this module writes is a PHI-FREE one-liner (job ids + seconds),
//! never patient content — a `restricted` breach can still notify a local sink.

pub use blut_types::sla::{SlaBreach, SlaKind};
use blut_types::trust::DataClass;

/// One declarative SLA rule (a row of the rule file). A rule with no bound is a
/// no-op; a rule may carry several bounds (each evaluated independently).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlaRule {
    pub name: String,
    /// Match only runs of this recipe (`None` = any recipe): a registry
    /// recipe name, or a deploy pointer URI (`registry://plan@prod`), which is
    /// the recipe a `recipe declare registry://plan@<name> --run` launch (and
    /// a sensord dispatch of one) records.
    #[serde(default)]
    pub recipe: Option<String>,
    /// Max wall-clock runtime in seconds before a `MaxRuntime` breach.
    #[serde(default)]
    pub max_runtime_secs: Option<i64>,
    /// Absolute wall-clock deadline (unix seconds); a still-running job past it
    /// is a `Deadline` breach.
    #[serde(default)]
    pub deadline_unix: Option<i64>,
    /// Freshness window in seconds; data older than this is a `Freshness`
    /// breach.
    #[serde(default)]
    pub freshness_secs: Option<i64>,
}

/// A run's observed state — what `sla check` reads from the jobs store + lineage
/// and feeds to [`evaluate`]. Kept separate from the DB rows so the evaluation
/// logic is pure and unit-testable without a live store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunObservation {
    pub job_id: String,
    pub recipe: String,
    pub tenant: String,
    pub data_class: DataClass,
    pub started_unix: i64,
    /// `None` = still running.
    pub ended_unix: Option<i64>,
    /// Age of the run's freshest data dependency in seconds (`None` = unknown ⇒
    /// freshness not evaluated, never a false breach).
    pub data_age_secs: Option<i64>,
}

/// One complete SLA evaluation pass, shared by `blut schedule sla check` and sensord.
#[derive(Clone, Debug)]
pub struct SlaCheckReport {
    pub rule_count: usize,
    pub run_count: usize,
    pub breaches: Vec<SlaBreach>,
    pub new_rows: usize,
}

fn breach(
    rule: &SlaRule,
    kind: SlaKind,
    obs: &RunObservation,
    observed: i64,
    limit: i64,
    now: i64,
) -> SlaBreach {
    // PHI-FREE summary: job id + seconds only. The tenant is a slug, not patient
    // content; no run payload is read here.
    let summary = format!(
        "{} breach on job {} (rule '{}'): {}s vs limit {}s",
        kind.as_str(),
        obs.job_id,
        rule.name,
        observed,
        limit,
    );
    SlaBreach {
        rule: rule.name.clone(),
        kind,
        job_id: obs.job_id.clone(),
        tenant: obs.tenant.clone(),
        data_class: obs.data_class,
        observed_secs: observed,
        limit_secs: limit,
        summary,
        detected_unix: now,
        admitted: false,
    }
}

/// Evaluate every rule at wall-clock `now` (unix s), returning the breaches.
/// `max_runtime_secs` and `freshness_secs` judge the newest matching run per
/// tenant (by start time and by measured data age respectively), so an old
/// breach stops counting once a newer run meets the rule; `deadline_unix`
/// judges every run still running. Pure: no I/O, deterministic in its inputs.
pub fn evaluate(rules: &[SlaRule], runs: &[RunObservation], now: i64) -> Vec<SlaBreach> {
    let mut out = Vec::new();
    for obs in runs {
        for rule in rules {
            if let Some(want) = &rule.recipe
                && want != &obs.recipe
            {
                continue; // rule scoped to a different recipe
            }
            // Deadline: a run STILL running past the wall-clock deadline.
            if let Some(deadline) = rule.deadline_unix
                && obs.ended_unix.is_none()
                && now > deadline
            {
                out.push(breach(rule, SlaKind::Deadline, obs, now, deadline, now));
            }
        }
    }
    // MaxRuntime judges the NEWEST run per tenant: elapsed = (end or now) −
    // start. Judged per run, one historical slow run kept `sla check` failing
    // forever, however fast every later run was.
    for rule in rules {
        let Some(max) = rule.max_runtime_secs else {
            continue;
        };
        for newest in newest_started_per_tenant(rule, runs) {
            let elapsed = newest.ended_unix.unwrap_or(now) - newest.started_unix;
            if elapsed > max {
                out.push(breach(rule, SlaKind::MaxRuntime, newest, elapsed, max, now));
            }
        }
    }
    // Freshness is a property of the NEWEST data a recipe has produced, per
    // tenant: one rule breaches when the freshest matching run is older than
    // the window. Evaluated per run, every historical run past the window was
    // a breach forever, and once runs were visible to SLA evaluation a single
    // old run kept `sla check` failing however fresh the latest output was.
    for rule in rules {
        let Some(window) = rule.freshness_secs else {
            continue;
        };
        for newest in newest_measured_per_tenant(rule, runs) {
            if let Some(age) = newest.data_age_secs
                && age > window
            {
                out.push(breach(rule, SlaKind::Freshness, newest, age, window, now));
            }
        }
    }
    out
}

/// For a runtime rule: per tenant, the matching run that started last (ties
/// broken by job id, which sorts by creation time).
fn newest_started_per_tenant<'a>(
    rule: &SlaRule,
    runs: &'a [RunObservation],
) -> Vec<&'a RunObservation> {
    let mut by_tenant: std::collections::BTreeMap<&str, &RunObservation> =
        std::collections::BTreeMap::new();
    for obs in runs {
        if rule.recipe.as_ref().is_some_and(|want| want != &obs.recipe) {
            continue;
        }
        let entry = by_tenant.entry(obs.tenant.as_str()).or_insert(obs);
        if (obs.started_unix, &obs.job_id) > (entry.started_unix, &entry.job_id) {
            *entry = obs;
        }
    }
    by_tenant.into_values().collect()
}

/// For a freshness rule: per tenant, the matching run with the newest
/// measured data, plus `None`-aged runs only for tenants with no measured run.
fn newest_measured_per_tenant<'a>(
    rule: &SlaRule,
    runs: &'a [RunObservation],
) -> Vec<&'a RunObservation> {
    let mut by_tenant: std::collections::BTreeMap<&str, &RunObservation> =
        std::collections::BTreeMap::new();
    for obs in runs {
        if rule.recipe.as_ref().is_some_and(|want| want != &obs.recipe) {
            continue;
        }
        let entry = by_tenant.entry(obs.tenant.as_str()).or_insert(obs);
        let newer = match (obs.data_age_secs, entry.data_age_secs) {
            (Some(a), Some(b)) => a < b,
            (Some(_), None) => true,
            _ => false,
        };
        if newer {
            *entry = obs;
        }
    }
    by_tenant.into_values().collect()
}

/// Freshness rules are fail-closed: for every tenant with a matching run, at
/// least one matching run must carry a measured artifact timestamp. Returning
/// an error is preferable to a false-clean SLA report when provenance is
/// incomplete. A run that produced nothing (one that failed early) does not
/// make a tenant unmeasured when another of its runs is measured.
pub fn require_freshness_measurements(
    rules: &[SlaRule],
    runs: &[RunObservation],
) -> Result<(), String> {
    for rule in rules {
        if rule.freshness_secs.is_none() {
            continue;
        }
        for observation in newest_measured_per_tenant(rule, runs) {
            if observation.data_age_secs.is_none() {
                return Err(format!(
                    "freshness rule '{}' is unmeasured for job '{}' (lineage has no produced_unix artifact)",
                    rule.name, observation.job_id
                ));
            }
        }
    }
    Ok(())
}

/// Append breaches to `sla.jsonl` (one JSON line each, `O_APPEND`). Returns the
/// number of rows written. Creates the parent dir on demand.
pub fn append_breaches(path: &std::path::Path, breaches: &[SlaBreach]) -> std::io::Result<usize> {
    if breaches.is_empty() {
        return Ok(0);
    }
    let mut existing = std::collections::HashSet::new();
    match std::fs::read_to_string(path) {
        Ok(text) => {
            for breach in text
                .lines()
                .filter_map(|line| SlaBreach::from_line(line).ok())
            {
                existing.insert((
                    breach.rule,
                    breach.kind.as_str().to_string(),
                    breach.job_id,
                    breach.limit_secs,
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let new: Vec<&SlaBreach> = breaches
        .iter()
        .filter(|breach| {
            existing.insert((
                breach.rule.clone(),
                breach.kind.as_str().to_string(),
                breach.job_id.clone(),
                breach.limit_secs,
            ))
        })
        .collect();
    if new.is_empty() {
        return Ok(0);
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    for b in &new {
        writeln!(f, "{}", b.to_line())?;
    }
    Ok(new.len())
}

/// A `sla.toml` rule file: `[[rule]]` tables → [`SlaRule`]s.
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct RulesFile {
    #[serde(default)]
    pub rule: Vec<SlaRule>,
}

/// Load SLA rules from a TOML file (`[[rule]]` entries). Absent file ⇒ no rules
/// (SLA checking is opt-in, not a hard error).
pub fn load_rules(path: &std::path::Path) -> std::io::Result<Vec<SlaRule>> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let parsed: RulesFile = toml::from_str(&text).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("parse {path:?}: {e}"),
        )
    })?;
    validate_rules(&parsed.rule).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("validate {path:?}: {error}"),
        )
    })?;
    Ok(parsed.rule)
}

/// A rule's `recipe` scope: a recipe name (`[A-Za-z0-9_.-]`, not starting
/// with `-`), or a deploy pointer URI. A pointer launch records the URI as its
/// recipe, and the URI's `:`, `/` and `@` used to fail this check, so no rule
/// could select those runs.
fn valid_recipe_scope(recipe: &str) -> bool {
    if crate::registry_db::parse_pointer_uri(recipe).is_some() {
        return true;
    }
    !recipe.is_empty()
        && !recipe.starts_with('-')
        && recipe
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
}

fn validate_rules(rules: &[SlaRule]) -> Result<(), String> {
    let mut names = std::collections::HashSet::new();
    for rule in rules {
        let safe_name = !rule.name.is_empty()
            && rule
                .name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'));
        if !safe_name || !names.insert(rule.name.clone()) {
            return Err(format!(
                "invalid or duplicate SLA rule name {:?}",
                rule.name
            ));
        }
        if rule
            .recipe
            .as_deref()
            .is_some_and(|recipe| !valid_recipe_scope(recipe))
        {
            return Err(format!(
                "invalid recipe scope in SLA rule {:?} (expected a recipe name or \
                 registry://plan@<name>)",
                rule.name
            ));
        }
        if rule.max_runtime_secs.is_none()
            && rule.deadline_unix.is_none()
            && rule.freshness_secs.is_none()
        {
            return Err(format!("SLA rule {:?} declares no bounds", rule.name));
        }
        if rule.max_runtime_secs.is_some_and(|value| value <= 0)
            || rule.deadline_unix.is_some_and(|value| value <= 0)
            || rule.freshness_secs.is_some_and(|value| value <= 0)
        {
            return Err(format!("SLA rule {:?} bounds must be positive", rule.name));
        }
    }
    Ok(())
}

/// Evaluate the configured rules over live lineage and append new breach rows.
/// This is the single implementation used by the CLI and long-running daemon.
/// Every breach is judged by the export boundary as an export of its job
/// before it is written; only breaching jobs are judged, so a pass costs the
/// history's observations plus one judgement per job in breach.
pub fn check_paths(
    rules_path: &std::path::Path,
    out_path: &std::path::Path,
) -> crate::error::Result<SlaCheckReport> {
    let rules = load_rules(rules_path)?;
    if rules.is_empty() {
        return Ok(SlaCheckReport {
            rule_count: 0,
            run_count: 0,
            breaches: Vec::new(),
            new_rows: 0,
        });
    }
    let db = crate::lineage_db::LineageDb::open()?;
    let now = now_unix();
    let mut observations = Vec::new();
    for run in db.all_runs()? {
        if let Some(observation) = observation_from_run_with_db(&db, &run, now)? {
            observations.push(observation);
        }
    }
    require_freshness_measurements(&rules, &observations)
        .map_err(crate::error::TrainError::other)?;
    let mut breaches = evaluate(&rules, &observations, now);
    if !breaches.is_empty() {
        let stores = crate::export::Stores::from_env()
            .inspect_err(|error| {
                tracing::warn!(
                    "sla: this host's stores cannot be resolved ({error}); every breach is \
                     restricted and stays on this machine"
                )
            })
            .ok();
        judge_breaches(&db, stores.as_ref(), &mut breaches);
    }
    let new_rows = append_breaches(out_path, &breaches)?;
    Ok(SlaCheckReport {
        rule_count: rules.len(),
        run_count: observations.len(),
        breaches,
        new_rows,
    })
}

/// Build a [`RunObservation`] from a lineage run row (`None` if the run has no
/// start time — SLA timing is undefined without it, never a false breach). The
/// data class is derived from the tenant: a `restricted` tenant, or one that
/// does not parse, ⇒ `Restricted` (fail closed), else `Internal`. The
/// DB-aware wrapper below supplies the measured artifact freshness; this pure
/// base leaves it unmeasured.
pub fn observation_from_run(run: &crate::lineage_db::RunRow) -> Option<RunObservation> {
    let started = run.started_unix?;
    let tenant = if run.tenant.is_empty() {
        "default"
    } else {
        run.tenant.as_str()
    };
    let data_class = if crate::tenant::Tenant::parse(tenant).is_none_or(|t| t.is_restricted()) {
        DataClass::Restricted
    } else {
        DataClass::Internal
    };
    Some(RunObservation {
        job_id: run.job_id.clone(),
        recipe: run.recipe.clone(),
        tenant: tenant.to_string(),
        data_class,
        started_unix: started,
        ended_unix: run.ended_unix,
        data_age_secs: None,
    })
}

/// Build a run observation with a measured lineage freshness age.
pub fn observation_from_run_with_db(
    db: &crate::lineage_db::LineageDb,
    run: &crate::lineage_db::RunRow,
    now: i64,
) -> crate::error::Result<Option<RunObservation>> {
    let Some(mut observation) = observation_from_run(run) else {
        return Ok(None);
    };
    observation.data_age_secs = db
        .freshest_artifact_unix(&run.job_id)?
        .map(|produced| now.saturating_sub(produced).max(0));
    Ok(Some(observation))
}

/// Judge each breach by the export boundary over `stores` as an export of
/// its job: a breach names its job id and tenant. A breach is `admitted`
/// only when the boundary admits its job
/// ([`ExportBoundary::admit_job`](crate::export::ExportBoundary::admit_job),
/// the allowlist predicate over the job's v2 custody record). With no
/// stores, or a boundary that cannot open, no breach is: it still reaches a
/// local sink. The notify sidecar then requires `JobCustody::of_record`
/// before a typed notice of it leaves the box, and the summary never does.
///
/// Every judged breach is written Restricted, admitted or not: a notifier
/// from before `admitted` acts on `data_class` alone and would send an
/// Internal breach's summary off the box. It refuses an admitted line
/// whole, and keeps the rest local (docs/EXPORT_BOUNDARY.md §5.4). Each job
/// in breach is judged once, and no other run is judged at all
/// ([`evaluate`] does not read a run's class).
pub(crate) fn judge_breaches(
    db: &crate::lineage_db::LineageDb,
    stores: Option<&crate::export::Stores>,
    breaches: &mut [SlaBreach],
) {
    let boundary = stores.and_then(|stores| {
        crate::export::ExportBoundary::open(db, stores)
            .inspect_err(|_| {
                tracing::warn!(
                    "sla: the export boundary cannot judge this host's runs; every breach is \
                     restricted and stays on this machine"
                )
            })
            .ok()
    });
    let mut judged: std::collections::HashMap<String, bool> = std::collections::HashMap::new();
    for breach in breaches.iter_mut() {
        let leaves = *judged.entry(breach.job_id.clone()).or_insert_with(|| {
            #[cfg(test)]
            JUDGED.with(|count| count.set(count.get() + 1));
            boundary
                .as_ref()
                .is_some_and(|boundary| matches!(boundary.admit_job(&breach.job_id), Ok(Some(_))))
        });
        breach.data_class = DataClass::Restricted;
        breach.admitted = leaves;
    }
}

#[cfg(test)]
thread_local! {
    /// How many jobs [`judge_breaches`] judged on this thread.
    pub(crate) static JUDGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Current wall-clock unix seconds (SLA evaluation's `now`).
pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Default sla.jsonl location (`$BLUT_SLA_PATH`, else `$XDG_STATE_HOME/blut/sla.jsonl`).
pub fn default_sla_path() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("BLUT_SLA_PATH") {
        return std::path::PathBuf::from(p);
    }
    crate::paths::store_path(crate::paths::Store::SlaLog).unwrap_or_else(|| "sla.jsonl".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A breach row's data class decides whether a notifier may send it on.
    /// A tenant that does not parse was `Internal`.
    #[test]
    fn a_run_whose_tenant_does_not_parse_is_restricted() {
        let class = |tenant: &str| {
            observation_from_run(&crate::lineage_db::RunRow {
                job_id: "j".into(),
                recipe: "r".into(),
                tenant: tenant.into(),
                started_unix: Some(1),
                ..Default::default()
            })
            .unwrap()
            .data_class
        };
        assert_eq!(class("a/b/c"), DataClass::Restricted);
        assert_eq!(class("clinical/prod"), DataClass::Restricted);
        assert_eq!(class("research/dev"), DataClass::Internal);
        assert_eq!(class(""), DataClass::Internal);
    }

    fn obs(
        recipe: &str,
        tenant: &str,
        dc: DataClass,
        started: i64,
        ended: Option<i64>,
    ) -> RunObservation {
        RunObservation {
            job_id: "job-abc".into(),
            recipe: recipe.into(),
            tenant: tenant.into(),
            data_class: dc,
            started_unix: started,
            ended_unix: ended,
            data_age_secs: None,
        }
    }

    #[test]
    fn max_runtime_breach_is_detected_and_redacted() {
        let rules = vec![SlaRule {
            name: "cap-1h".into(),
            recipe: Some("train".into()),
            max_runtime_secs: Some(3600),
            deadline_unix: None,
            freshness_secs: None,
        }];
        // Ran 4200s (started at 0, still running at now=4200) vs a 3600 cap.
        let runs = vec![obs(
            "train",
            "clinical/prod",
            DataClass::Restricted,
            0,
            None,
        )];
        let breaches = evaluate(&rules, &runs, 4200);
        assert_eq!(breaches.len(), 1);
        assert_eq!(breaches[0].kind, SlaKind::MaxRuntime);
        assert_eq!(breaches[0].observed_secs, 4200);
        assert_eq!(breaches[0].limit_secs, 3600);
        // PHI-free summary: no patient content, job-id + seconds only.
        assert!(breaches[0].summary.contains("job-abc"));
        assert!(!breaches[0].summary.contains("patient"));
    }

    #[test]
    fn recipe_scope_and_finished_run_within_cap_do_not_breach() {
        let rules = vec![SlaRule {
            name: "cap".into(),
            recipe: Some("train".into()),
            max_runtime_secs: Some(3600),
            deadline_unix: None,
            freshness_secs: None,
        }];
        // Different recipe → no breach.
        let other = vec![obs("eval", "shared", DataClass::Internal, 0, Some(9000))];
        assert!(evaluate(&rules, &other, 9000).is_empty());
        // Right recipe, finished within cap → no breach.
        let ok = vec![obs("train", "shared", DataClass::Internal, 0, Some(1800))];
        assert!(evaluate(&rules, &ok, 5000).is_empty());
    }

    #[test]
    fn deadline_and_freshness_breaches() {
        let rules = vec![SlaRule {
            name: "r".into(),
            recipe: None,
            max_runtime_secs: None,
            deadline_unix: Some(1000),
            freshness_secs: Some(60),
        }];
        let mut o = obs("any", "shared", DataClass::Public, 0, None);
        o.data_age_secs = Some(120);
        let breaches = evaluate(&rules, &[o], 2000);
        // Both a Deadline (running past 1000) and a Freshness (120 > 60) breach.
        assert_eq!(breaches.len(), 2);
        assert!(breaches.iter().any(|b| b.kind == SlaKind::Deadline));
        assert!(breaches.iter().any(|b| b.kind == SlaKind::Freshness));
    }

    #[test]
    fn append_writes_one_line_per_breach() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("sub").join("sla.jsonl");
        let rules = vec![SlaRule {
            name: "cap".into(),
            recipe: None,
            max_runtime_secs: Some(10),
            deadline_unix: None,
            freshness_secs: None,
        }];
        let runs = vec![obs("t", "shared", DataClass::Public, 0, Some(100))];
        let breaches = evaluate(&rules, &runs, 100);
        let n = append_breaches(&path, &breaches).unwrap();
        assert_eq!(n, 1);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(SlaBreach::from_line(text.lines().next().unwrap()).is_ok());
        assert_eq!(append_breaches(&path, &breaches).unwrap(), 0);
        assert_eq!(std::fs::read_to_string(path).unwrap().lines().count(), 1);

        let duplicate_batch = vec![breaches[0].clone(), breaches[0].clone()];
        let second_path = td.path().join("duplicate.jsonl");
        assert_eq!(append_breaches(&second_path, &duplicate_batch).unwrap(), 1);
        assert_eq!(
            std::fs::read_to_string(second_path)
                .unwrap()
                .lines()
                .count(),
            1
        );
    }

    #[test]
    fn configured_freshness_is_fail_closed_when_unmeasured() {
        let rules = vec![SlaRule {
            name: "fresh".into(),
            recipe: None,
            max_runtime_secs: None,
            deadline_unix: None,
            freshness_secs: Some(60),
        }];
        let runs = vec![obs("train", "shared", DataClass::Internal, 0, Some(10))];
        assert!(require_freshness_measurements(&rules, &runs).is_err());

        let mut measured = runs[0].clone();
        measured.data_age_secs = Some(30);
        require_freshness_measurements(&rules, &[measured]).unwrap();
    }

    /// Freshness judged each run: every run older than the window breached,
    /// so one old run kept `sla check` failing after a fresh run, and a run
    /// that failed before producing anything made the rule unmeasured.
    #[test]
    fn freshness_judges_the_newest_measured_run_per_tenant() {
        let rules = vec![SlaRule {
            name: "fresh".into(),
            recipe: Some("train".into()),
            max_runtime_secs: None,
            deadline_unix: None,
            freshness_secs: Some(60),
        }];
        let aged = |job: &str, tenant: &str, age: Option<i64>| {
            let mut o = obs("train", tenant, DataClass::Internal, 0, Some(10));
            o.job_id = job.into();
            o.data_age_secs = age;
            o
        };
        let runs = vec![
            aged("old", "a", Some(9_000)),
            aged("fresh", "a", Some(5)),
            aged("failed-early", "a", None),
            aged("stale-b", "b", Some(600)),
        ];
        require_freshness_measurements(&rules, &runs).unwrap();
        let breaches = evaluate(&rules, &runs, 10_000);
        assert_eq!(breaches.len(), 1, "{breaches:?}");
        assert_eq!(breaches[0].job_id, "stale-b");
        // A tenant whose only runs are unmeasured stays fail-closed.
        assert!(require_freshness_measurements(&rules, &[aged("x", "c", None)]).is_err());
    }

    /// Runtime was judged per run: one slow run kept `sla check` failing
    /// forever, however fast every later run was.
    #[test]
    fn max_runtime_judges_the_newest_run_per_tenant() {
        let rules = vec![SlaRule {
            name: "cap".into(),
            recipe: Some("train".into()),
            max_runtime_secs: Some(100),
            deadline_unix: None,
            freshness_secs: None,
        }];
        let run = |job: &str, tenant: &str, start: i64, end: Option<i64>| {
            let mut o = obs("train", tenant, DataClass::Internal, start, end);
            o.job_id = job.into();
            o
        };
        // Tenant a: an old slow run, then a fast one — no breach.
        // Tenant b: an old fast run, then a slow one — one breach, the new run.
        let runs = vec![
            run("a-slow", "a", 0, Some(500)),
            run("a-fast", "a", 1000, Some(1050)),
            run("b-fast", "b", 0, Some(50)),
            run("b-slow", "b", 1000, Some(1300)),
        ];
        let breaches = evaluate(&rules, &runs, 2000);
        assert_eq!(breaches.len(), 1, "{breaches:?}");
        assert_eq!(breaches[0].job_id, "b-slow");
        // A newest run still running is judged on its runtime so far.
        let running = vec![
            run("a-old", "a", 0, Some(10)),
            run("a-live", "a", 900, None),
        ];
        let breaches = evaluate(&rules, &running, 1200);
        assert_eq!(breaches.len(), 1);
        assert_eq!(breaches[0].job_id, "a-live");
        assert_eq!(breaches[0].observed_secs, 300);
    }

    #[test]
    fn rule_validation_rejects_ambiguous_or_nonpositive_contracts() {
        let invalid = SlaRule {
            name: "duplicate".into(),
            recipe: None,
            max_runtime_secs: Some(0),
            deadline_unix: None,
            freshness_secs: None,
        };
        assert!(validate_rules(std::slice::from_ref(&invalid)).is_err());
        let mut valid = invalid;
        valid.max_runtime_secs = Some(1);
        assert!(validate_rules(&[valid.clone(), valid]).is_err());
    }

    /// A pointer launch records `registry://plan@<name>` as its recipe; the
    /// URI's `:`, `/` and `@` failed rule validation, so no rule could select
    /// those runs (a rule with no recipe matched them along with everything).
    #[test]
    fn a_rule_can_scope_to_a_deploy_pointer() {
        let rule = |recipe: &str| SlaRule {
            name: "r".into(),
            recipe: Some(recipe.into()),
            max_runtime_secs: Some(100),
            deadline_unix: None,
            freshness_secs: None,
        };
        for ok in [
            "train",
            "eval-v2.1",
            "registry://plan@prod",
            "registry://plan@a_b.c-1",
        ] {
            assert!(validate_rules(&[rule(ok)]).is_ok(), "{ok:?}");
        }
        for bad in [
            "",
            "-x",
            "a/b",
            "registry://plan@",
            "registry://plan@a b",
            "registry://plan@../x",
            "registry://model@prod",
            "registry://plan@prod/x",
        ] {
            assert!(validate_rules(&[rule(bad)]).is_err(), "{bad:?}");
        }
        let run = |job: &str, recipe: &str| {
            let mut o = obs(recipe, "default", DataClass::Internal, 0, None);
            o.job_id = job.into();
            o
        };
        let runs = vec![
            run("pointer", "registry://plan@prod"),
            run("spec-name", "prod"),
            run("other-pointer", "registry://plan@staging"),
        ];
        let breaches = evaluate(&[rule("registry://plan@prod")], &runs, 500);
        assert_eq!(breaches.len(), 1, "{breaches:?}");
        assert_eq!(breaches[0].job_id, "pointer");
    }

    #[test]
    fn absent_rule_file_is_a_side_effect_free_noop() {
        let td = tempfile::tempdir().unwrap();
        let output = td.path().join("sla.jsonl");
        let report = check_paths(&td.path().join("missing.toml"), &output).unwrap();
        assert_eq!(report.rule_count, 0);
        assert_eq!(report.run_count, 0);
        assert!(!output.exists());
    }
}
