// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Turns the scorecards of an arm into a verdict.
//! Written by package EX-score.
//!
//! Everything a verdict uses is read from `exp-ledger.jsonl` and the items
//! store, so the same ledger lines give the same bytes ([`recompute`]):
//!
//! - the metric policy is the experiment's newest declaration;
//! - the suite is that of the arm's newest `TrialQueued`;
//! - the arm's seeds are those of its newest revision's trials, by seed
//!   index. Each seed's model is its newest train job that left one
//!   (completed, stopped early or diverged), so a `--rerun` replaces it;
//! - the target comparability digest `D` is that of the arm's newest
//!   scorecard, and every scorecard is looked up by its key under `D` (D13).
//!   A seed scored only under another suite or digest is missing and is
//!   scored again ([`missing`]), so one verdict never mixes them;
//! - the champion's evidence is the scorecard of its checkpoint under the
//!   same key, whichever subject recorded it; at config level, one more per
//!   (config fingerprint, seed) of its config;
//! - looks are counted per (config fingerprint, champion, suite) over the
//!   verdicts before this one (D14).
//!
//! [`record_if_complete`] appends the verdict once every seed is done and no
//! scorecard is missing, and never twice for the same evidence.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use blut_stats::{ArmEvidence, ChampionEvidence, ItemTable, SeedEvidence, SeedOutcome};
use blut_types::experiment::{
    ArmCreated, ArmFamily, ChampionChanged, Decision, ExpRecord, ExpVerdict, ExperimentDeclared,
    ExperimentSpec, Method, MetricOutcome, MetricVerdict, Mismatch, PromotionPolicy, Scorecard,
    ScorecardRecorded, ScoredSubject, SeedRow, StatsLevel, TrialEnded, TrialOutcome, TrialPurpose,
    TrialQueued, TrialRole, TrialStarted, VerdictAction, VerdictRecorded, arm_seed_alias,
    replicate_arm_name,
};

use crate::exp::ids::{self, ScorecardKey};
use crate::exp::items_store;
use crate::exp::ledger::ExpLedger;

/// Where a verdict's inputs are.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// `exp-ledger.jsonl`.
    pub exp_ledger: PathBuf,
    /// `registry.db`: where a checkpoint that has no scorecard yet is.
    pub registry_db: PathBuf,
    /// The experiment state directory, whose `items/` holds the item files.
    pub state_dir: PathBuf,
}

impl Sources {
    /// These three paths.
    pub fn new(
        exp_ledger: impl Into<PathBuf>,
        registry_db: impl Into<PathBuf>,
        state_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            exp_ledger: exp_ledger.into(),
            registry_db: registry_db.into(),
            state_dir: state_dir.into(),
        }
    }

    /// Where this host keeps them.
    pub fn from_env() -> anyhow::Result<Self> {
        Ok(Self::new(
            crate::paths::exp_ledger_path()?,
            crate::registry_db::registry_db_path()?,
            crate::paths::exp_state_dir()?,
        ))
    }

    fn ledger(&self) -> ExpLedger {
        ExpLedger::at(&self.exp_ledger)
    }
}

/// The experiment, arm or verdict asked for does not exist.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotFound {
    /// What was not found.
    pub what: String,
}

impl NotFound {
    /// `what` was not found.
    pub fn new(what: impl Into<String>) -> Self {
        Self { what: what.into() }
    }
}

impl std::fmt::Display for NotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.what)
    }
}

impl std::error::Error for NotFound {}

/// Which side of a comparison a checkpoint is on.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// The champion, or another seed of its config.
    Champion,
    /// The arm.
    Challenger,
}

/// A checkpoint the verdict needs a scorecard of, under its suite and
/// comparability digest. The driver scores it with purpose `ConfigRescore`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RescoreNeed {
    /// The checkpoint.
    pub model_id: String,
    /// Where it is, from the registry's origins. `None` when none is known.
    pub location: Option<String>,
    /// The host `location` is on.
    pub host: Option<String>,
    /// Its seed.
    pub seed: u64,
    /// Which side it is evidence for.
    pub side: Side,
    /// What the eval job's `trial.json` names as its subject.
    pub subject: ScoredSubject,
}

impl RescoreNeed {
    /// Score `subject` on `side`.
    pub fn new(side: Side, seed: u64, subject: ScoredSubject) -> Self {
        Self {
            model_id: subject.model_id().to_string(),
            location: None,
            host: None,
            seed,
            side,
            subject,
        }
    }

    /// Set where the checkpoint is.
    pub fn with_location(mut self, location: Option<String>, host: Option<String>) -> Self {
        self.location = location;
        self.host = host;
        self
    }
}

/// What [`record_if_complete`] did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum VerdictRecord {
    /// Nothing: the evidence is not all in yet.
    NotReady {
        /// What it waits for.
        reason: String,
    },
    /// The verdict was appended.
    Recorded {
        /// Its id.
        verdict_id: String,
        /// What the promotion policy does with it.
        action: VerdictAction,
        /// The verdict.
        verdict: Box<ExpVerdict>,
    },
    /// A verdict on the same evidence against the same champion is there
    /// already. Nothing was appended, and no look was used.
    Existing {
        /// Its id.
        verdict_id: String,
    },
}

/// A recorded verdict, computed again from the ledger lines before it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Recomputed {
    /// The verdict as it was recorded.
    pub recorded: VerdictRecorded,
    /// The same, computed again.
    pub verdict: ExpVerdict,
    /// Whether the two have the same bytes: the same verdict id.
    pub equal: bool,
    /// The recorded verdict was computed by another version of the
    /// statistics.
    pub algo_changed: bool,
    /// Where they differ, as JSON paths such as `metrics[0].p_better_raw`.
    pub differences: Vec<String>,
    /// What the recomputation could not take from the ledger.
    pub notes: Vec<String>,
}

// ── the public functions ────────────────────────────────────────────

/// The verdict on `arm` of `exp` as the evidence stands now. `tenant` is
/// needed only when the experiment's name is used in several.
pub fn evaluate(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
) -> anyhow::Result<ExpVerdict> {
    let read = read(src)?;
    let folded = Folded::of(&read, tenant, exp)?;
    let judged = folded.judge(arm, &src.state_dir, None)?;
    let v = judged.verdict;
    // Evidence that was judged already is that verdict, not another look.
    Ok(folded
        .same_evidence(&v)
        .filter(|held| held.verdict.arm == arm)
        .map_or(v, |held| held.verdict.clone()))
}

/// The checkpoints the verdict on `arm` still needs a scorecard of, on
/// either side. Empty when none is missing.
pub fn missing(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
) -> anyhow::Result<Vec<RescoreNeed>> {
    let read = read(src)?;
    let folded = Folded::of(&read, tenant, exp)?;
    let judged = folded.judge(arm, &src.state_dir, None)?;
    let registry = crate::model_registry::open_read_only(&src.registry_db)?;
    judged
        .gaps
        .iter()
        .map(|gap| gap.need(&folded, registry.as_ref()))
        .collect()
}

/// Append the verdict on `arm` when every declared seed's trial has ended
/// and [`missing`] is empty. Under level `auto` or `config` it also waits
/// while a trial of the champion's own config is queued or running: judging
/// early would use a look on less evidence.
///
/// It decides under the ledger's lock, so of two callers on the same
/// evidence one appends and the other finds it ([`VerdictRecord::Existing`]).
pub fn record_if_complete(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
) -> anyhow::Result<VerdictRecord> {
    let ledger = src.ledger();
    let mut failure: Option<anyhow::Error> = None;
    let result =
        ledger.update(
            |read| match decide_record(read, tenant, exp, arm, &src.state_dir) {
                Ok((records, result)) => Ok((records, result)),
                Err(error) => {
                    let message = format!("{error:#}");
                    failure = Some(error);
                    Err(crate::error::TrainError::other(message))
                }
            },
        );
    match (result, failure) {
        (_, Some(error)) => Err(error),
        (Ok(result), None) => Ok(result),
        (Err(error), None) => Err(error.into()),
    }
}

fn decide_record(
    read: &crate::exp::ledger::ExpLedgerRead,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
    state_dir: &Path,
) -> anyhow::Result<(Vec<ExpRecord>, VerdictRecord)> {
    let folded = Folded::of(read, tenant, exp)?;
    let judged = folded.judge(arm, state_dir, None)?;
    if let Some(reason) = judged.waiting {
        return Ok((Vec::new(), VerdictRecord::NotReady { reason }));
    }
    let v = judged.verdict;
    if let Some(held) = folded.same_evidence(&v) {
        let verdict_id = held.verdict_id.clone();
        return Ok((Vec::new(), VerdictRecord::Existing { verdict_id }));
    }
    let action = match (&v.decision, folded.declared.promotion) {
        (Decision::Promote, PromotionPolicy::Approve) => VerdictAction::AwaitingApproval,
        (Decision::Promote, PromotionPolicy::Auto) => VerdictAction::Auto,
        _ => VerdictAction::None,
    };
    let verdict_id = ids::verdict_id(&v);
    let record = VerdictRecorded::new(
        now_unix(),
        &verdict_id,
        v.clone(),
        action,
        crate::exp::actor::acting_user(),
    );
    Ok((
        vec![record.into()],
        VerdictRecord::Recorded {
            verdict_id,
            action,
            verdict: Box::new(v),
        },
    ))
}

/// The newest verdict recorded on `arm`, with its line.
pub fn latest_recorded(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
) -> anyhow::Result<Option<VerdictRecorded>> {
    let read = read(src)?;
    let folded = Folded::of(&read, tenant, exp)?;
    folded.arm(arm)?;
    Ok(folded
        .verdicts
        .iter()
        .rev()
        .find(|(_, r)| r.verdict.arm == arm)
        .map(|(_, r)| (*r).clone()))
}

/// Compute the newest recorded verdict on `arm` again, from the ledger lines
/// before it and the items store. Used by `exp verdict --recompute` and by
/// the driver's retry after a stale verdict.
pub fn recompute(
    src: &Sources,
    tenant: Option<&str>,
    exp: &str,
    arm: &str,
) -> anyhow::Result<Recomputed> {
    let read = read(src)?;
    let folded = Folded::of(&read, tenant, exp)?;
    folded.arm(arm)?;
    let (pos, recorded) = folded
        .verdicts
        .iter()
        .rev()
        .find(|(_, r)| r.verdict.arm == arm)
        .map(|(pos, r)| (*pos, (*r).clone()))
        .ok_or_else(|| NotFound::new(format!("arm '{arm}' of '{exp}' has no recorded verdict")))?;
    let before = &read.records[..pos];
    let earlier = Folded::of_records(before, Some(&recorded.tenant), exp)?;
    let judged = earlier.judge(arm, &src.state_dir, Some(&recorded.verdict))?;
    let verdict = judged.verdict;
    let equal = ids::verdict_id(&verdict) == recorded.verdict_id;
    let algo_changed = recorded.verdict.algo != blut_stats::ALGO;
    let differences = if equal {
        Vec::new()
    } else {
        // The recorded verdict was read back from JSON, so compare with the
        // new one read back the same way.
        let new: serde_json::Value = serde_json::from_str(&serde_json::to_string(&verdict)?)?;
        let old = serde_json::to_value(&recorded.verdict)?;
        let mut paths = Vec::new();
        diff_paths("", &old, &new, &mut paths);
        paths
    };
    Ok(Recomputed {
        recorded,
        verdict,
        equal,
        algo_changed,
        differences,
        notes: judged.notes,
    })
}

// ── reading ─────────────────────────────────────────────────────────

fn read(src: &Sources) -> anyhow::Result<crate::exp::ledger::ExpLedgerRead> {
    src.ledger()
        .read()
        .with_context(|| format!("read {}", src.exp_ledger.display()))
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        })
}

/// Whether a train job that ended so left a checkpoint.
fn is_model_outcome(outcome: TrialOutcome) -> bool {
    matches!(
        outcome,
        TrialOutcome::Completed | TrialOutcome::EarlyStopped | TrialOutcome::Diverged
    )
}

/// One trial of one revision: its newest `TrialQueued` and what followed.
struct Trial<'a> {
    queued: &'a TrialQueued,
    queued_pos: usize,
    starts: Vec<(usize, &'a TrialStarted)>,
    ends: Vec<(usize, &'a TrialEnded)>,
    refused_pos: Option<usize>,
}

impl<'a> Trial<'a> {
    fn train_ends(&self) -> impl DoubleEndedIterator<Item = (usize, &'a TrialEnded)> + '_ {
        self.ends
            .iter()
            .filter(|(_, e)| e.role == TrialRole::Train)
            .copied()
    }

    /// The newest train job that left a checkpoint.
    fn newest_model(&self) -> Option<(usize, &'a TrialEnded)> {
        self.train_ends()
            .rev()
            .find(|(_, e)| is_model_outcome(e.outcome))
    }

    /// The first train job that left a checkpoint.
    fn first_model(&self) -> Option<(usize, &'a TrialEnded)> {
        self.train_ends().find(|(_, e)| is_model_outcome(e.outcome))
    }

    /// A job that started and has not ended.
    fn live(&self) -> bool {
        self.starts
            .iter()
            .any(|(_, s)| !self.ends.iter().any(|(_, e)| e.job_id == s.job_id))
    }

    /// Whether nothing more happens to it: no job runs, something ended or
    /// refused it since it was last queued, and a checkpoint it trained has
    /// been through an eval job.
    fn terminal(&self) -> bool {
        if self.live() {
            return false;
        }
        let acted = self.ends.iter().any(|(pos, _)| *pos > self.queued_pos)
            || self.refused_pos.is_some_and(|pos| pos > self.queued_pos);
        if !acted {
            return false;
        }
        match self.train_ends().next_back() {
            Some((pos, end)) if end.outcome == TrialOutcome::Completed => {
                self.ends.iter().any(|(p, e)| {
                    *p > pos && matches!(e.role, TrialRole::Eval | TrialRole::ChampionEval)
                })
            }
            _ => true,
        }
    }
}

/// One experiment's records.
struct Folded<'a> {
    declared: &'a ExperimentDeclared,
    /// Every revision of each arm, oldest first.
    arms: BTreeMap<&'a str, Vec<&'a ArmCreated>>,
    trials: Vec<Trial<'a>>,
    /// Each scorecard with its key, in ledger order.
    scorecards: Vec<(ScorecardKey, &'a ScorecardRecorded)>,
    verdicts: Vec<(usize, &'a VerdictRecorded)>,
    champion: Option<&'a ChampionChanged>,
}

impl<'a> Folded<'a> {
    fn of(
        read: &'a crate::exp::ledger::ExpLedgerRead,
        tenant: Option<&str>,
        exp: &str,
    ) -> anyhow::Result<Self> {
        Self::of_records(&read.records, tenant, exp)
    }

    fn of_records(
        records: &'a [ExpRecord],
        tenant: Option<&str>,
        exp: &str,
    ) -> anyhow::Result<Self> {
        let wanted = tenant.map(crate::exp::spec::tenant_key);
        let mut declared: BTreeMap<&str, &ExperimentDeclared> = BTreeMap::new();
        for record in records {
            if let ExpRecord::ExperimentDeclared(d) = record
                && d.experiment == exp
                && wanted.as_ref().is_none_or(|t| *t == d.tenant)
            {
                declared.insert(&d.tenant, d);
            }
        }
        let declared = match declared.len() {
            0 => {
                return Err(NotFound::new(format!(
                    "no experiment '{exp}'{}. Run `blut exp list` to see the experiments",
                    wanted
                        .as_ref()
                        .map(|t| format!(" in tenant '{t}'"))
                        .unwrap_or_default()
                ))
                .into());
            }
            1 => *declared.values().next().expect("one"),
            _ => {
                return Err(NotFound::new(format!(
                    "experiment '{exp}' is in the tenants {}; pass --tenant",
                    declared.keys().copied().collect::<Vec<_>>().join(", ")
                ))
                .into());
            }
        };
        let tenant = declared.tenant.as_str();
        let mut folded = Folded {
            declared,
            arms: BTreeMap::new(),
            trials: Vec::new(),
            scorecards: Vec::new(),
            verdicts: Vec::new(),
            champion: None,
        };
        let mut current: HashMap<&str, usize> = HashMap::new();
        for (pos, record) in records.iter().enumerate() {
            if record.tenant() != tenant {
                continue;
            }
            if let ExpRecord::ChampionChanged(c) = record {
                if c.model == declared.model && c.alias == blut_types::experiment::CHAMPION_ALIAS {
                    folded.champion = Some(c);
                }
                continue;
            }
            if record.experiment() != Some(exp) {
                continue;
            }
            match record {
                ExpRecord::ArmCreated(a) => folded.arms.entry(&a.arm).or_default().push(a),
                ExpRecord::TrialQueued(q) => {
                    let same = current.get(q.trial_id.as_str()).copied().filter(|&i| {
                        folded.trials[i].queued.config_fingerprint == q.config_fingerprint
                    });
                    match same {
                        // A rerun of the same revision: its jobs carry on.
                        Some(i) => {
                            folded.trials[i].queued = q;
                            folded.trials[i].queued_pos = pos;
                        }
                        None => {
                            current.insert(&q.trial_id, folded.trials.len());
                            folded.trials.push(Trial {
                                queued: q,
                                queued_pos: pos,
                                starts: Vec::new(),
                                ends: Vec::new(),
                                refused_pos: None,
                            });
                        }
                    }
                }
                ExpRecord::TrialStarted(s) => {
                    if let Some(&i) = current.get(s.trial_id.as_str()) {
                        folded.trials[i].starts.push((pos, s));
                    }
                }
                ExpRecord::TrialEnded(e) => {
                    if let Some(&i) = current.get(e.trial_id.as_str()) {
                        folded.trials[i].ends.push((pos, e));
                    }
                }
                ExpRecord::TrialRefused(r) => {
                    if let Some(&i) = current.get(r.trial_id.as_str()) {
                        folded.trials[i].refused_pos = Some(pos);
                    }
                }
                ExpRecord::ScorecardRecorded(s) => {
                    folded
                        .scorecards
                        .push((ids::scorecard_key(&s.scorecard), s));
                }
                ExpRecord::VerdictRecorded(v) => folded.verdicts.push((pos, v)),
                _ => {}
            }
        }
        Ok(folded)
    }

    /// The recorded verdict on the same evidence against the same champion
    /// as `v`.
    fn same_evidence(&self, v: &ExpVerdict) -> Option<&'a VerdictRecorded> {
        self.verdicts.iter().map(|(_, r)| *r).find(|r| {
            r.verdict.evidence_digest == v.evidence_digest
                && r.verdict.champion_model_id == v.champion_model_id
        })
    }

    /// The arm's newest revision.
    fn arm(&self, arm: &str) -> anyhow::Result<&'a ArmCreated> {
        self.arms
            .get(arm)
            .and_then(|revisions| revisions.last().copied())
            .ok_or_else(|| {
                NotFound::new(format!(
                    "experiment '{}' has no arm '{arm}'",
                    self.declared.experiment
                ))
                .into()
            })
    }

    /// The model a train job of `trial_id` left, as a scorecard of it names
    /// it.
    fn model_of(&self, trial_id: &str, job_id: &str) -> Option<&'a str> {
        self.scorecards
            .iter()
            .find_map(|(_, s)| match &s.scorecard.subject {
                ScoredSubject::Trial {
                    trial_id: t,
                    run_uid,
                    model_id,
                    ..
                } if t == trial_id && run_uid == job_id => Some(model_id.as_str()),
                _ => None,
            })
    }

    /// The scorecard that counts for `model` on `suite` under `digest`: the
    /// first one recorded under that key.
    fn card(&self, suite: &str, model: &str, digest: &str) -> Option<&'a ScorecardRecorded> {
        let key = ScorecardKey::new(
            &self.declared.experiment,
            &self.declared.tenant,
            suite,
            model,
            digest,
        );
        self.scorecards
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, s)| *s)
    }
}

// ── judging ─────────────────────────────────────────────────────────

/// One checkpoint the verdict counts, on either side.
struct Slot<'a> {
    side: Side,
    seed: u64,
    seed_index: u32,
    arm: &'a str,
    trial_id: &'a str,
    fingerprint: &'a str,
    /// The train job that left it, with how it ended. `None` for the
    /// champion's checkpoint, and for a seed that left none.
    train: Option<&'a TrialEnded>,
    /// How the seed's newest train job ended, when it left no checkpoint.
    failed: Option<TrialOutcome>,
    /// Its lineage id, when the ledger knows it.
    model_id: Option<String>,
    /// Its scorecard under the verdict's key.
    card: Option<&'a ScorecardRecorded>,
}

impl Slot<'_> {
    /// Whether it has a checkpoint that needs a scorecard and has none.
    fn lacks_card(&self) -> bool {
        self.card.is_none()
            && match self.train {
                Some(end) => end.outcome == TrialOutcome::Completed,
                None => self.side == Side::Champion && self.failed.is_none(),
            }
    }
}

/// A checkpoint without the scorecard the verdict needs.
struct Gap<'a> {
    slot_side: Side,
    seed: u64,
    seed_index: u32,
    arm: &'a str,
    trial_id: &'a str,
    fingerprint: &'a str,
    /// The train job, or `None` for the champion's checkpoint.
    job_id: Option<&'a str>,
    model_id: Option<String>,
}

impl Gap<'_> {
    fn need(
        &self,
        folded: &Folded<'_>,
        registry: Option<&rusqlite::Connection>,
    ) -> anyhow::Result<RescoreNeed> {
        let name = &folded.declared.model;
        let tenant = &folded.declared.tenant;
        let model_id = match (&self.model_id, self.job_id, registry) {
            (Some(model), _, _) => model.clone(),
            (None, Some(job), Some(conn)) => {
                let alias = arm_seed_alias(self.arm, self.seed);
                crate::model_registry::history_records(conn, tenant, name, &alias)?
                    .into_iter()
                    .find(|m| {
                        m.evidence
                            .as_ref()
                            .and_then(|e| e.get("job_id"))
                            .and_then(|j| j.as_str())
                            == Some(job)
                    })
                    .map(|m| m.model_hash)
                    .ok_or_else(|| {
                        anyhow!(
                            "the checkpoint of job {job} (seed {} of arm {}) is unknown: no \
                             scorecard names it and @{alias} never pointed at it",
                            self.seed,
                            self.arm
                        )
                    })?
            }
            (None, _, _) => bail!(
                "the checkpoint of seed {} of arm {} is unknown: no scorecard names it and \
                 there is no registry",
                self.seed,
                self.arm
            ),
        };
        let subject = match self.job_id {
            None => ScoredSubject::Champion {
                model_id: model_id.clone(),
                config_fingerprint: self.fingerprint.to_string(),
            },
            Some(job) => ScoredSubject::Trial {
                arm: self.arm.to_string(),
                trial_id: self.trial_id.to_string(),
                seed: self.seed,
                seed_index: self.seed_index,
                run_uid: job.to_string(),
                model_id: model_id.clone(),
                config_fingerprint: self.fingerprint.to_string(),
            },
        };
        let mut need = RescoreNeed::new(self.slot_side, self.seed, subject);
        if let Some(conn) = registry {
            let origins = crate::model_registry::origins(conn, &model_id)?;
            let here = crate::host_identity::hostname();
            let best = origins
                .iter()
                .filter(|o| o.location.is_some())
                .max_by_key(|o| {
                    (
                        self.job_id.is_some_and(|job| o.job_id == job),
                        o.host.as_deref().is_none_or(|h| h == here),
                    )
                });
            if let Some(origin) = best {
                need = need.with_location(origin.location.clone(), origin.host.clone());
            }
        }
        Ok(need)
    }
}

/// A verdict with what it is missing and what it waits for.
struct Judged<'a> {
    verdict: ExpVerdict,
    gaps: Vec<Gap<'a>>,
    /// Why it must not be recorded yet.
    waiting: Option<String>,
    notes: Vec<String>,
}

impl<'a> Folded<'a> {
    /// The verdict on `arm`. `recorded` is the verdict being recomputed,
    /// whose spec values stand in when the spec file changed since.
    fn judge(
        &self,
        arm_name: &str,
        state_dir: &Path,
        recorded: Option<&ExpVerdict>,
    ) -> anyhow::Result<Judged<'a>> {
        let declared = self.declared;
        let set = &declared.metrics;
        let stats = &set.stats;
        let arm = self.arm(arm_name)?;
        let fingerprint = arm.config_fingerprint.as_str();
        let mut notes = Vec::new();

        // The arm's declared seeds: its newest revision's trials.
        let mut trials: Vec<&Trial<'a>> = self
            .trials
            .iter()
            .filter(|t| {
                t.queued.arm == arm_name
                    && t.queued.config_fingerprint == fingerprint
                    && t.queued.purpose != TrialPurpose::ConfigRescore
            })
            .collect();
        trials.sort_by_key(|t| (t.queued.seed_index, t.queued.seed));
        if trials.is_empty() {
            bail!("arm '{arm_name}' has no trials yet: submit it first");
        }
        let newest = trials
            .iter()
            .max_by_key(|t| t.queued_pos)
            .expect("an arm with trials");
        let suite = newest
            .queued
            .suite_hash
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| declared.suite_hash.clone());

        let mut challenger: Vec<Slot<'a>> = trials
            .iter()
            .map(|t| {
                let model = t.newest_model();
                Slot {
                    side: Side::Challenger,
                    seed: t.queued.seed,
                    seed_index: t.queued.seed_index,
                    arm: &t.queued.arm,
                    trial_id: &t.queued.trial_id,
                    fingerprint,
                    train: model.map(|(_, e)| e),
                    failed: match model {
                        Some(_) => None,
                        None => t.train_ends().next_back().map(|(_, e)| e.outcome),
                    },
                    model_id: model
                        .and_then(|(_, e)| self.model_of(&t.queued.trial_id, &e.job_id))
                        .map(str::to_string),
                    card: None,
                }
            })
            .collect();

        // The target digest: that of the arm's newest scorecard on this suite.
        let models: BTreeSet<&str> = challenger
            .iter()
            .filter_map(|s| s.model_id.as_deref())
            .collect();
        let digest = self
            .scorecards
            .iter()
            .rev()
            .find(|(k, _)| k.suite_hash == suite && models.contains(k.model_id.as_str()))
            .map(|(k, _)| k.comparability_digest.clone());
        if let Some(d) = &digest {
            for slot in &mut challenger {
                if let Some(model) = &slot.model_id {
                    slot.card = self.card(&suite, model, d);
                }
            }
        }

        // The champion.
        let change = self.champion.ok_or_else(|| {
            anyhow!(
                "experiment '{}' has no champion: set one with `blut exp champion set`",
                declared.experiment
            )
        })?;
        let pins = change.pins.as_ref();
        let champion_model = change.to.model_id.as_str();
        let champion_fp = pins.map_or("", |p| p.config_fingerprint.as_str());
        let champion_seed = pins.and_then(|p| p.seed).or(change.to.seed);
        let champion_arm = pins
            .and_then(|p| p.arm.as_deref())
            .or(change.to.arm.as_deref());
        let mut checkpoint = Slot {
            side: Side::Champion,
            seed: champion_seed.unwrap_or(0),
            seed_index: 0,
            arm: champion_arm.unwrap_or(""),
            trial_id: "",
            fingerprint: champion_fp,
            train: None,
            failed: None,
            model_id: Some(champion_model.to_string()),
            card: None,
        };
        if let Some(d) = &digest {
            checkpoint.card = self.card(&suite, champion_model, d);
        }

        // Seeds of the champion's config, for a config-level test.
        let config_level = match stats.level {
            StatsLevel::Config => true,
            StatsLevel::Auto => trials.len() >= 2,
            _ => false,
        };
        let mut config: Vec<Slot<'a>> = Vec::new();
        if config_level && !champion_fp.is_empty() {
            let controls: BTreeSet<&str> = self
                .arms
                .iter()
                .filter(|(_, revisions)| revisions.last().is_some_and(|a| a.control))
                .map(|(name, _)| *name)
                .collect();
            let replicate = replicate_arm_name(champion_fp);
            let mut first: BTreeMap<u64, (usize, &Trial<'a>, &'a TrialEnded)> = BTreeMap::new();
            for t in &self.trials {
                let a = t.queued.arm.as_str();
                let of_config = Some(a) == champion_arm || controls.contains(a) || a == replicate;
                if !of_config
                    || a == arm_name
                    || t.queued.config_fingerprint != champion_fp
                    || t.queued.purpose == TrialPurpose::ConfigRescore
                    || Some(t.queued.seed) == champion_seed
                {
                    continue;
                }
                if let Some((pos, end)) = t.first_model() {
                    let earlier = first.get(&t.queued.seed).is_some_and(|(p, ..)| *p < pos);
                    if !earlier {
                        first.insert(t.queued.seed, (pos, t, end));
                    }
                }
            }
            for (seed, (_, t, end)) in first {
                let model_id = self
                    .model_of(&t.queued.trial_id, &end.job_id)
                    .map(str::to_string);
                let card = match (&digest, &model_id) {
                    (Some(d), Some(m)) => self.card(&suite, m, d),
                    _ => None,
                };
                config.push(Slot {
                    side: Side::Champion,
                    seed,
                    seed_index: t.queued.seed_index,
                    arm: &t.queued.arm,
                    trial_id: &t.queued.trial_id,
                    fingerprint: champion_fp,
                    train: Some(end),
                    failed: None,
                    model_id,
                    card,
                });
            }
        }

        // A champion pinned to another suite is not compared on this one.
        let pinned = pins
            .map(|p| p.suite_hash.as_str())
            .filter(|s| !s.is_empty() && *s != suite);

        // What is missing, and what the verdict waits for.
        let mut gaps = Vec::new();
        if pinned.is_none() {
            let side_ok = digest.is_some();
            for slot in challenger
                .iter()
                .chain(std::iter::once(&checkpoint).filter(|_| side_ok))
                .chain(config.iter().filter(|_| side_ok))
            {
                if slot.lacks_card() {
                    gaps.push(Gap {
                        slot_side: slot.side,
                        seed: slot.seed,
                        seed_index: slot.seed_index,
                        arm: slot.arm,
                        trial_id: slot.trial_id,
                        fingerprint: slot.fingerprint,
                        job_id: slot.train.map(|e| e.job_id.as_str()),
                        model_id: slot.model_id.clone(),
                    });
                }
            }
        }
        let waiting = if let Some(t) = trials.iter().find(|t| !t.terminal()) {
            Some(format!("trial {} has not finished", t.queued.trial_id))
        } else if !gaps.is_empty() {
            Some(format!(
                "{} checkpoint(s) have no scorecard under the verdict's suite and comparability \
                 digest yet",
                gaps.len()
            ))
        } else if matches!(stats.level, StatsLevel::Auto | StatsLevel::Config)
            && let Some(t) = self.trials.iter().find(|t| {
                !champion_fp.is_empty()
                    && t.queued.config_fingerprint == champion_fp
                    && !t.terminal()
            })
        {
            Some(format!(
                "trial {} of the champion's config is queued or running",
                t.queued.trial_id
            ))
        } else {
            None
        };

        // The evidence.
        let mut tables: HashMap<String, ItemTable> = HashMap::new();
        let mut seeds = Vec::with_capacity(challenger.len());
        for slot in &challenger {
            seeds.push(evidence(slot, self, state_dir, &mut tables)?);
        }
        let family_size = if arm.generator.is_some() && stats.generated_family == ArmFamily::Cap {
            match self.spec() {
                Ok(spec) => spec.arms.max_generated,
                Err(error) => match recorded {
                    Some(r) => {
                        notes.push(format!(
                            "family size {} taken from the recorded verdict: {error:#}",
                            r.family_size
                        ));
                        r.family_size
                    }
                    None => return Err(error),
                },
            }
        } else {
            1
        };
        let arm_evidence = ArmEvidence::new(seeds)
            .with_control(arm.control)
            .with_family_size(family_size);
        let checkpoint_evidence = evidence(&checkpoint, self, state_dir, &mut tables)?;
        let mut config_evidence = vec![checkpoint_evidence.clone()];
        for slot in &config {
            config_evidence.push(evidence(slot, self, state_dir, &mut tables)?);
        }
        let champion_evidence =
            ChampionEvidence::new(checkpoint_evidence).with_config_seeds(config_evidence);

        // Looks (D14), counted over the verdicts before this one.
        let earlier: Vec<&ExpVerdict> = self
            .verdicts
            .iter()
            .map(|(_, r)| &r.verdict)
            .filter(|v| {
                v.consumes_look && v.champion_model_id == champion_model && v.suite_hash == suite
            })
            .collect();
        let used = earlier
            .iter()
            .filter(|v| v.config_fingerprint == fingerprint)
            .count();
        let look = u32::try_from(used).unwrap_or(u32::MAX).saturating_add(1);

        let mut verdict = match pinned {
            Some(pinned) => not_comparable(
                self,
                arm,
                champion_model,
                pinned,
                &suite,
                &arm_evidence,
                look,
            ),
            None => {
                let evaluation = blut_stats::evaluate(
                    set,
                    &champion_evidence,
                    &arm_evidence,
                    &declared.comparability,
                    look,
                )
                .map_err(|e| anyhow!("the verdict on arm '{arm_name}' cannot be computed: {e}"))?;
                let needs_note = match &evaluation.decision {
                    Decision::Indeterminate { needs } => needs.note.clone().unwrap_or_default(),
                    _ => String::new(),
                };
                let cautions: Vec<String> = evaluation
                    .notes
                    .iter()
                    .filter(|note| !needs_note.contains(note.as_str()))
                    .cloned()
                    .collect();
                ExpVerdict::new(
                    &declared.experiment,
                    &declared.tenant,
                    arm_name,
                    fingerprint,
                    evaluation.level,
                    champion_model,
                    evaluation.decision,
                )
                .with_metrics(evaluation.metrics)
                .with_seeds(evaluation.seeds)
                .with_family_size(evaluation.family_size)
                .with_alpha_effective(evaluation.alpha_effective)
                .with_rng_seed(evaluation.rng_seed)
                .with_resamples(evaluation.resamples)
                .with_consumes_look(evaluation.consumes_look)
                .with_cautions(cautions)
            }
        };

        // Scorecard ids, the evidence digest and the look.
        let card_id = |slot: &Slot<'_>| slot.card.map(|c| c.scorecard_id.clone());
        let challenger_ids: Vec<String> = challenger.iter().filter_map(card_id).collect();
        let mut champion_ids: Vec<String> = Vec::new();
        for id in std::iter::once(&checkpoint)
            .chain(config.iter())
            .filter_map(card_id)
        {
            if !champion_ids.contains(&id) {
                champion_ids.push(id);
            }
        }
        verdict.seeds = verdict
            .seeds
            .into_iter()
            .map(|row| {
                let id = challenger
                    .iter()
                    .find(|s| s.seed == row.seed)
                    .and_then(card_id);
                row.with_scorecard_id(id)
            })
            .collect();
        let outcomes: Vec<(u64, TrialOutcome)> =
            verdict.seeds.iter().map(|r| (r.seed, r.outcome)).collect();
        let evidence_digest = ids::evidence_digest(&champion_ids, &challenger_ids, &outcomes);
        let looks_left = stats
            .max_looks
            .saturating_sub(look - 1 + u32::from(verdict.consumes_look));
        let mut tried: BTreeSet<&str> = earlier
            .iter()
            .map(|v| v.config_fingerprint.as_str())
            .collect();
        tried.insert(fingerprint);
        let uses_seed = arm.resolved.target.as_ref().is_none_or(|t| t.uses_seed);
        let settle_seeds = if looks_left == 0 || !uses_seed {
            None
        } else if stats.level == StatsLevel::Auto && verdict.level == StatsLevel::Checkpoint {
            match self.spec() {
                Ok(spec) => u32::try_from(spec.seeds.list.len()).ok().filter(|n| *n > 0),
                Err(error) => match recorded {
                    Some(r) => {
                        notes.push(format!(
                            "settle seeds taken from the recorded verdict: {error:#}"
                        ));
                        r.settle_seeds
                    }
                    None => return Err(error),
                },
            }
        } else if let (StatsLevel::Config, Decision::Indeterminate { needs }) =
            (verdict.level, &verdict.decision)
        {
            needs.seeds_per_arm.max(needs.champion_seeds)
        } else {
            None
        };
        let (changed, mut cautions) = self.inputs(arm, champion_arm, champion_fp);
        cautions.extend(std::mem::take(&mut verdict.cautions));
        let verdict = verdict
            .with_champion_scorecards(champion_ids)
            .with_challenger_scorecards(challenger_ids)
            .with_suite_hash(suite)
            .with_policy_hash(ids::policy_hash(set))
            .with_algo(blut_stats::ALGO.to_string())
            .with_look(look)
            .with_evidence_digest(evidence_digest)
            .with_looks_left(looks_left)
            .with_settle_seeds(settle_seeds)
            .with_arms_tried(u32::try_from(tried.len()).unwrap_or(u32::MAX))
            .with_changed(changed)
            .with_cautions(cautions);
        Ok(Judged {
            verdict,
            gaps,
            waiting,
            notes,
        })
    }

    /// What differs from the champion's arm besides code and arguments, and
    /// what makes the suite doubtful (`exp::target`).
    fn inputs(
        &self,
        arm: &ArmCreated,
        champion_arm: Option<&str>,
        champion_fp: &str,
    ) -> (Vec<String>, Vec<String>) {
        let champion = champion_arm.and_then(|name| {
            let revisions = self.arms.get(name)?;
            revisions
                .iter()
                .rev()
                .find(|a| a.config_fingerprint == champion_fp)
                .or(revisions.last())
                .copied()
        });
        let changed = champion
            .map(|c| crate::exp::target::changed(&arm.resolved, &c.resolved))
            .unwrap_or_default();
        let cautions = self
            .declared
            .suite_pins
            .as_ref()
            .map(|pins| crate::exp::target::cautions(&arm.resolved, pins))
            .unwrap_or_default();
        (changed, cautions)
    }

    /// The experiment as it was declared, read from its spec directory. The
    /// file must be the one declared: a later edit is not declared yet.
    fn spec(&self) -> anyhow::Result<ExperimentSpec> {
        let declared = self.declared;
        let file = Path::new(&declared.spec_dir).join(crate::exp::spec::EXPERIMENT_FILE);
        let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
        if !declared.spec_sha256.is_empty()
            && items_store::sha256_hex(&bytes) != declared.spec_sha256
        {
            bail!(
                "{} changed since experiment '{}' was declared; `blut exp submit` declares it \
                 again",
                file.display(),
                declared.experiment
            );
        }
        let text = String::from_utf8(bytes).with_context(|| format!("{}", file.display()))?;
        crate::exp::spec::parse_experiment(&text).map_err(|e| anyhow!("{}: {e}", file.display()))
    }
}

/// The evidence of one slot, with its per-item scores.
fn evidence(
    slot: &Slot<'_>,
    folded: &Folded<'_>,
    state_dir: &Path,
    tables: &mut HashMap<String, ItemTable>,
) -> anyhow::Result<SeedEvidence> {
    let model = slot.model_id.clone().unwrap_or_default();
    let outcome = match (slot.train.map(|e| e.outcome), slot.card) {
        (Some(TrialOutcome::EarlyStopped), _) => SeedOutcome::EarlyStopped,
        (Some(TrialOutcome::Diverged), _) => SeedOutcome::Diverged,
        (_, Some(_)) => SeedOutcome::Scored,
        _ => SeedOutcome::Missing,
    };
    let trial_outcome = slot.train.map(|e| e.outcome).or(slot.failed);
    let mut seed = SeedEvidence::new(slot.seed, slot.seed_index, model, slot.fingerprint, outcome)
        .with_trial_outcome(trial_outcome);
    if let (SeedOutcome::Scored, Some(card)) = (outcome, slot.card) {
        let items = items_of(&card.scorecard, folded, state_dir, tables)?;
        seed = seed
            .with_scorecard(Some(card.scorecard.clone()))
            .with_items(items);
    }
    Ok(seed)
}

/// The item tables of the metrics the policy names, read from the store.
fn items_of(
    card: &Scorecard,
    folded: &Folded<'_>,
    state_dir: &Path,
    tables: &mut HashMap<String, ItemTable>,
) -> anyhow::Result<BTreeMap<String, ItemTable>> {
    let mut out = BTreeMap::new();
    for policy in &folded.declared.metrics.metrics {
        let key = policy.scorecard_key();
        let Some(refs) = card.metrics.get(key).and_then(|m| m.items.as_ref()) else {
            continue;
        };
        if !tables.contains_key(&refs.sha256) {
            let bytes = items_store::read(state_dir, &card.tenant, &refs.sha256)?;
            let table = ItemTable::parse_jsonl(&bytes)
                .map_err(|e| anyhow!("items file {}: {e}", refs.sha256))?;
            tables.insert(refs.sha256.clone(), table);
        }
        out.insert(key.to_string(), tables[&refs.sha256].clone());
    }
    Ok(out)
}

/// The verdict when the champion was scored on another suite: nothing is
/// tested, and no look is used.
fn not_comparable(
    folded: &Folded<'_>,
    arm: &ArmCreated,
    champion_model: &str,
    pinned: &str,
    suite: &str,
    evidence: &ArmEvidence,
    look: u32,
) -> ExpVerdict {
    let set = &folded.declared.metrics;
    let reason = Mismatch::new("suite_hash")
        .with_champion(Some(pinned.to_string()))
        .with_challenger(Some(suite.to_string()));
    let metrics: Vec<MetricVerdict> = set
        .metrics
        .iter()
        .map(|policy| {
            MetricVerdict::new(
                &policy.metric,
                policy.role,
                policy.direction,
                Method::NotTested {
                    reason: "the champion was scored on another suite".to_string(),
                },
                MetricOutcome::NotComparable {
                    reason: reason.clone(),
                },
            )
            .with_min_effect(policy.min_effect)
            .with_unit(policy.unit.clone())
        })
        .collect();
    let seeds: Vec<SeedRow> = evidence
        .seeds
        .iter()
        .map(|s| {
            let outcome = s.trial_outcome.unwrap_or(match s.outcome {
                SeedOutcome::Scored => TrialOutcome::Completed,
                SeedOutcome::EarlyStopped => TrialOutcome::EarlyStopped,
                SeedOutcome::Diverged => TrialOutcome::Diverged,
                _ => TrialOutcome::Failed,
            });
            SeedRow::new(s.seed, s.seed_index, outcome)
        })
        .collect();
    let level = match set.stats.level {
        StatsLevel::Config => StatsLevel::Config,
        _ => StatsLevel::Checkpoint,
    };
    ExpVerdict::new(
        &folded.declared.experiment,
        &folded.declared.tenant,
        &arm.arm,
        &arm.config_fingerprint,
        level,
        champion_model,
        Decision::NotComparable {
            reasons: vec![reason],
        },
    )
    .with_metrics(metrics)
    .with_seeds(seeds)
    .with_family_size(evidence.family_size)
    .with_rng_seed(set.stats.rng_seed)
    .with_resamples(set.stats.resamples)
    .with_look(look)
}

/// The JSON paths where `old` and `new` differ.
fn diff_paths(at: &str, old: &serde_json::Value, new: &serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    match (old, new) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let path = if at.is_empty() {
                    key.clone()
                } else {
                    format!("{at}.{key}")
                };
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => diff_paths(&path, x, y, out),
                    _ => out.push(path),
                }
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                diff_paths(&format!("{at}[{i}]"), x, y, out);
            }
        }
        _ if old != new => out.push(if at.is_empty() { "$".into() } else { at.into() }),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn diff_paths_names_each_changed_leaf() {
        let old = json!({"a": 1, "m": [{"p": 0.5}, {"p": 0.25}], "gone": true});
        let new = json!({"a": 1, "m": [{"p": 0.5}, {"p": 0.125}], "new": 1});
        let mut out = Vec::new();
        diff_paths("", &old, &new, &mut out);
        assert_eq!(out, ["gone", "m[1].p", "new"]);
    }
}
