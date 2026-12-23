// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp ledger` — read and curate the append-only run ledger.
//!
//! Every mutating subcommand here APPENDS. Nothing rewrites or deletes a line,
//! because the ledger is the record of what happened, not a view of what is
//! currently true. `mark-canonical` appends a promotion record; `gc` appends
//! tombstones. If a future subcommand needs to remove a line, it is the wrong
//! subcommand.

use anyhow::{Result, anyhow};
use clap::Subcommand;

use super::json_out;

use crate::run_ledger::{Arm, Record, RunLedger, Tier, Verdict, compare};
use crate::tenant::Tenant;

#[derive(Subcommand, Debug)]
pub(super) enum LedgerCommand {
    /// List recorded runs and their tier: scratch, recorded or canonical.
    List {
        /// Show only this tier (`scratch` | `recorded` | `canonical`).
        #[arg(long)]
        tier: Option<String>,
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show every record of one run, in the order it was written.
    Show {
        /// Run uid (or unique prefix).
        uid: String,
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Mark a run canonical: the run a result cites. Appends; never rewrites.
    MarkCanonical {
        /// Run uid (or unique prefix).
        uid: String,
        /// Why this run is canonical. Required: a mark without a reason is
        /// a click, not a judgement.
        #[arg(long)]
        reason: String,
        /// Who is marking it. Defaults to $USER.
        #[arg(long)]
        by: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Collect scratch runs, leaving a tombstone so citations still resolve.
    ///
    /// Never touches another tier. Without `--commit`, only reports.
    Gc {
        /// Append the tombstones. Without this, only reports.
        #[arg(long)]
        commit: bool,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Compare two configurations on a metric, and refuse to overclaim.
    ///
    /// Groups runs into arms by experiment and config fingerprint, and asks
    /// whether the gap between two arms is larger than the spread of reruns
    /// of the same arm with other seeds. With one run per arm there is no
    /// such spread, and the answer is INDETERMINATE however large the gap.
    Compare {
        /// Experiment id both arms belong to, e.g. `mnist`.
        experiment: String,
        /// Baseline arm: a config fingerprint (or unique prefix).
        baseline: String,
        /// Candidate arm: a config fingerprint (or unique prefix).
        candidate: String,
        /// Metric to compare, as recorded in the runs' final metrics.
        #[arg(long)]
        metric: String,
        /// Two-sided significance threshold.
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
        /// Print the comparison as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Check the ledger's structure, and optionally that citations resolve.
    ///
    /// Every line must parse, every run must start once and end at most
    /// once, and curation records must name real runs. With `--citations`,
    /// every cited result must match exactly one completed run. Exits 1
    /// listing each problem.
    Verify {
        /// A JSON array of `{"id": ..., "source": ...}` citations; each must
        /// resolve to exactly one completed run that claims the id and whose
        /// identity the source names.
        #[arg(long, value_name = "FILE")]
        citations: Option<std::path::PathBuf>,
        /// Only runs of this tenant project may resolve a citation.
        #[arg(long, value_name = "PROJECT", requires = "citations")]
        project: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
}

fn open() -> Result<RunLedger> {
    let path = RunLedger::default_path().map_err(|e| anyhow!("{e}"))?;
    Ok(RunLedger::at(path))
}

fn parse_tier(s: &str) -> Result<Tier> {
    match s {
        "scratch" => Ok(Tier::Scratch),
        "recorded" => Ok(Tier::Recorded),
        "canonical" => Ok(Tier::Canonical),
        other => Err(anyhow!(
            "unknown tier {other:?}; expected scratch | recorded | canonical"
        )),
    }
}

fn resolve_uid(ledger: &RunLedger, prefix: &str) -> Result<String> {
    let tiers = ledger.tiers().map_err(|e| anyhow!("{e}"))?;
    let hits: Vec<&String> = tiers.keys().filter(|k| k.starts_with(prefix)).collect();
    match hits.len() {
        0 => Err(anyhow!("no run matches {prefix:?}")),
        1 => Ok(hits[0].clone()),
        // Never guess which run the operator meant — a wrong promotion is a
        // false provenance claim, and those are the expensive kind.
        n => Err(anyhow!(
            "{prefix:?} is ambiguous: {n} runs match ({}…)",
            hits.iter()
                .take(3)
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub(super) fn run_ledger_cmd(cmd: LedgerCommand) -> Result<()> {
    let ledger = open()?;
    match cmd {
        LedgerCommand::List { tier, json } => {
            let want = tier.as_deref().map(parse_tier).transpose()?;
            let tiers = ledger.tiers().map_err(|e| anyhow!("{e}"))?;
            let read = ledger.read().map_err(|e| anyhow!("{e}"))?;
            let collected = collected_runs(&read.records);
            let rows: Vec<(&String, &Tier)> = tiers
                .iter()
                .filter(|(_, t)| want.is_none_or(|w| **t == w))
                .collect();
            if json {
                let out: Vec<_> = rows
                    .iter()
                    .map(|(uid, t)| {
                        serde_json::json!({
                            "run_uid": uid,
                            "tier": t,
                            "collected": collected.contains(uid.as_str()),
                        })
                    })
                    .collect();
                json_out::emit_list("blut.ledger-runs/v1", "runs", &out)?;
            } else if rows.is_empty() {
                println!("(no runs)");
            } else {
                for (uid, t) in rows {
                    // A collected run keeps its tier (its tombstone is what
                    // citations resolve to); say so instead of listing it as
                    // a live scratch run.
                    let note = if collected.contains(uid.as_str()) {
                        "  (collected)"
                    } else {
                        ""
                    };
                    println!("{uid}  {}{note}", tier_label(*t));
                }
            }
            if let Some(note) = unknown_note(read.unknown) {
                // Beside `--json` it goes to stderr: stdout is the document.
                if json {
                    eprintln!("{note}");
                } else {
                    println!("{note}");
                }
            }
        }
        LedgerCommand::Show { uid, json } => {
            let uid = resolve_uid(&ledger, &uid)?;
            let read = ledger.read().map_err(|e| anyhow!("{e}"))?;
            let recs: Vec<&Record> = read.records.iter().filter(|r| r.run_uid() == uid).collect();
            if json {
                json_out::emit(
                    "blut.ledger-run/v1",
                    serde_json::json!({ "run_uid": uid, "records": recs }),
                )?;
            } else {
                print!("{}", render_show(&uid, &recs));
            }
        }
        LedgerCommand::MarkCanonical {
            uid,
            reason,
            by,
            json,
        } => {
            if reason.trim().is_empty() {
                return Err(anyhow!("--reason must not be blank"));
            }
            let uid = resolve_uid(&ledger, &uid)?;
            let by = by
                .or_else(|| std::env::var("USER").ok())
                .ok_or_else(|| anyhow!("cannot determine promoter; pass --by"))?;
            append_promotion(&ledger, &uid, reason, by)?;
            if json {
                return json_out::emit(
                    "blut.ledger-mark-canonical-result/v1",
                    serde_json::json!({ "run_uid": uid, "tier": "canonical" }),
                );
            }
            println!("marked {uid} canonical");
        }
        LedgerCommand::Gc { commit, json } => {
            let tiers = ledger.tiers().map_err(|e| anyhow!("{e}"))?;
            let read = ledger.read().map_err(|e| anyhow!("{e}"))?;
            // Only Scratch is ever collectable, and a run already tombstoned is
            // not collected twice.
            let already = collected_runs(&read.records);
            let summaries = summarize_runs(&read.records);
            let victims: Vec<&String> = tiers
                .iter()
                .filter(|(uid, t)| {
                    t.is_clearable()
                        && !already.contains(uid.as_str())
                        && summaries
                            .get(uid.as_str())
                            .is_some_and(RunSummary::can_clear)
                })
                .map(|(uid, _)| uid)
                .collect();
            let gc_json = |collected: bool| {
                json_out::emit(
                    "blut.ledger-gc-result/v1",
                    serde_json::json!({ "runs": victims, "collected": collected }),
                )
            };
            if victims.is_empty() {
                if json {
                    return gc_json(commit);
                }
                println!("nothing to collect");
                return Ok(());
            }
            if !commit && json {
                return gc_json(false);
            }
            if !commit {
                println!("would collect {} scratch run(s):", victims.len());
                for uid in &victims {
                    println!("  {uid}");
                }
                println!("re-run with --commit to append tombstones");
                return Ok(());
            }
            for uid in victims.iter().copied() {
                let recipe = read
                    .records
                    .iter()
                    .find_map(|r| match r {
                        Record::RunStarted {
                            run_uid, recipe, ..
                        } if run_uid == uid => Some(recipe.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "unknown".to_string());
                append_clear(&ledger, uid, recipe)?;
                if !json {
                    println!("collected {uid}");
                }
            }
            if json {
                return gc_json(true);
            }
        }
        LedgerCommand::Compare {
            experiment,
            baseline,
            candidate,
            metric,
            alpha,
            json,
        } => {
            let read = ledger.read().map_err(|e| anyhow!("{e}"))?;
            let (base_arm, cand_arm) = compare_arms(
                &read.records,
                &experiment,
                &baseline,
                &candidate,
                &metric,
                alpha,
            )?;
            let result = compare(&metric, &base_arm, &cand_arm, alpha);
            if json {
                // Built with `json!`, not by string formatting: the formatted
                // version printed `NaN` for an empty arm, which is not JSON.
                json_out::emit("blut.ledger-compare/v1", comparison_json(&result))?;
            } else {
                println!("experiment {experiment}  metric {}", result.metric);
                println!(
                    "  {:<24} n={}  mean {:.6}",
                    result.baseline,
                    result.baseline_n,
                    base_arm.mean()
                );
                println!(
                    "  {:<24} n={}  mean {:.6}",
                    result.candidate,
                    result.candidate_n,
                    cand_arm.mean()
                );
                println!("  delta            {:+.6}", result.delta);
                match result.within_sd {
                    Some(sd) => println!("  within-arm sd    {sd:.6}  (the noise floor)"),
                    None => println!("  within-arm sd    unknown — no arm has a repeat"),
                }
                if let Some(effect) = result.effect_size {
                    println!("  effect size      {effect:.2} sd");
                }
                match &result.verdict {
                    Verdict::Indeterminate {
                        reason,
                        seeds_per_arm_needed,
                    } => {
                        println!("  VERDICT          INDETERMINATE");
                        println!("    {reason}");
                        println!(
                            "    {seeds_per_arm_needed} seeds per arm would make this decidable."
                        );
                    }
                    Verdict::Decided {
                        p_value,
                        significant,
                    } => {
                        println!(
                            "  VERDICT          {} (exact permutation p = {p_value:.4})",
                            if *significant {
                                "SIGNIFICANT"
                            } else {
                                "not significant"
                            }
                        );
                    }
                }
            }
        }
        LedgerCommand::Verify {
            citations,
            project,
            json,
        } => {
            let read = ledger.read().map_err(|e| anyhow!("{e}"))?;
            let mut problems = Vec::new();
            if read.malformed > 0 {
                problems.push(format!("{} malformed line(s)", read.malformed));
            }
            problems.extend(ledger_structure_problems(&read.records));
            if let Some(path) = &citations {
                problems.extend(unresolved_citations(
                    &read.records,
                    &read_citations(path)?,
                    project.as_deref(),
                ));
            }
            if json {
                json_out::emit(
                    "blut.ledger-verify/v1",
                    serde_json::json!({
                        "ok": problems.is_empty(),
                        "records": read.records.len(),
                        "unknown": read.unknown,
                        "problems": problems,
                    }),
                )?;
                if problems.is_empty() {
                    return Ok(());
                }
                return Err(anyhow!("{} problem(s)", problems.len()));
            }
            if let Some(note) = unknown_note(read.unknown) {
                println!("{note}");
            }
            if problems.is_empty() {
                println!("ledger verify: OK ({} record(s))", read.records.len());
            } else {
                for p in &problems {
                    eprintln!("FAIL: {p}");
                }
                return Err(anyhow!("{} problem(s)", problems.len()));
            }
        }
    }
    Ok(())
}

/// What to say about lines of a kind only a later version knows. They are no
/// problem of the file, but what this version prints is then not all of it.
fn unknown_note(unknown: usize) -> Option<String> {
    (unknown > 0).then(|| format!("unknown {unknown} (written by a later version of blut)"))
}

/// Runs that `ledger gc` has tombstoned.
fn collected_runs(records: &[Record]) -> std::collections::BTreeSet<&str> {
    records
        .iter()
        .filter_map(|r| match r {
            Record::Cleared { run_uid, .. } => Some(run_uid.as_str()),
            _ => None,
        })
        .collect()
}

/// The tier as `--tier` spells it.
/// `ledger show` as text: one line per record in write order, then the run
/// identity fields that record adds or changes, indented. It printed each
/// record's Rust `Debug` form (`RunStarted { schema: "blut.run-ledger/v1", …`).
fn render_show(uid: &str, records: &[&Record]) -> String {
    use crate::run_ledger::{Intent, Outcome};
    use std::fmt::Write as _;
    fn when(unix: i64) -> String {
        jiff::Timestamp::from_second(unix)
            .map(|t| t.strftime("%Y-%m-%d %H:%M:%SZ").to_string())
            .unwrap_or_else(|_| format!("@{unix}"))
    }
    fn intent_label(intent: Intent) -> &'static str {
        match intent {
            Intent::Smoke => "smoke",
            Intent::Probe => "probe",
            Intent::Campaign => "campaign",
        }
    }
    fn outcome_label(outcome: Outcome) -> &'static str {
        match outcome {
            Outcome::Completed => "completed",
            Outcome::Diverged => "diverged",
            Outcome::Killed => "killed",
            Outcome::Oom => "oom",
            Outcome::Failed => "failed",
            Outcome::Preempted => "preempted",
        }
    }
    let mut out = format!("run {uid}\n");
    // The identity fields printed so far: a record lists only what it adds or
    // changes, so the end record does not repeat the start record's identity.
    let mut shown: std::collections::BTreeMap<&'static str, String> =
        std::collections::BTreeMap::new();
    let mut identity_lines = |out: &mut String, id: &crate::run_ledger::RunIdentity| {
        let fields: [(&'static str, Option<String>); 8] = [
            (
                "job",
                (!id.blut_job_id.is_empty()).then(|| id.blut_job_id.clone()),
            ),
            ("trainer run", id.trainer_run_id.clone()),
            ("git", id.git_sha.clone()),
            ("config", id.config_fingerprint.clone()),
            (
                "checkpoints",
                (!id.checkpoint_sha256.is_empty()).then(|| id.checkpoint_sha256.join(", ")),
            ),
            ("pccp change", id.pccp_change_id.clone()),
            ("attestation", id.attestation_ref.clone()),
            (
                "ledger rows",
                (!id.ledger_rows.is_empty()).then(|| id.ledger_rows.join(", ")),
            ),
        ];
        for (label, value) in fields {
            let Some(value) = value else { continue };
            if shown.get(label) != Some(&value) {
                let _ = writeln!(out, "    {label:<12} {value}");
                shown.insert(label, value);
            }
        }
    };
    for record in records {
        match record {
            Record::RunStarted {
                recipe,
                intent,
                started_unix,
                tenant,
                experiment,
                seed,
                identity,
                ..
            } => {
                let tenant = if tenant.is_empty() { "default" } else { tenant };
                let _ = write!(
                    out,
                    "{}  started   recipe={recipe} intent={} tenant={tenant}",
                    when(*started_unix),
                    intent_label(*intent)
                );
                if let Some(experiment) = experiment {
                    let _ = write!(out, " experiment={experiment}");
                }
                if let Some(seed) = seed {
                    let _ = write!(out, " seed={seed}");
                }
                out.push('\n');
                identity_lines(&mut out, identity);
            }
            Record::RunEnded {
                ended_unix,
                duration_secs,
                outcome,
                tier,
                identity,
                metrics,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "{}  ended     outcome={} tier={} duration={}",
                    when(*ended_unix),
                    outcome_label(*outcome),
                    tier_label(*tier),
                    crate::human_duration::format_secs(*duration_secs)
                );
                if !metrics.is_empty() {
                    let metrics = metrics
                        .iter()
                        .map(|(name, value)| format!("{name}={value}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let _ = writeln!(out, "    {:<12} {metrics}", "metrics");
                }
                identity_lines(&mut out, identity);
            }
            Record::Promoted {
                promoted_unix,
                reason,
                by,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "{}  promoted  canonical by {by}: {reason}",
                    when(*promoted_unix)
                );
            }
            Record::Cleared {
                cleared_unix,
                recipe,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "{}  cleared   recipe={recipe} (scratch run collected; this tombstone remains)",
                    when(*cleared_unix)
                );
            }
        }
    }
    out
}

fn tier_label(tier: Tier) -> &'static str {
    match tier {
        Tier::Scratch => "scratch",
        Tier::Recorded => "recorded",
        Tier::Canonical => "canonical",
    }
}

/// Build the two arms `ledger compare` tests, refusing every input that used
/// to produce a confident-looking verdict about nothing:
///
/// - an `--alpha` outside (0, 1): `--alpha 2` turned an underpowered
///   comparison into "SIGNIFICANT";
/// - a fingerprint prefix that matches no arm, or several: an unknown prefix
///   gave an empty arm and a verdict, and the empty prefix matched every run
///   in the experiment, the candidate's included;
/// - baseline and candidate resolving to the same arm;
/// - an arm none of whose runs recorded `metric` (a typo).
fn compare_arms(
    records: &[Record],
    experiment: &str,
    baseline: &str,
    candidate: &str,
    metric: &str,
    alpha: f64,
) -> Result<(Arm, Arm)> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(anyhow!(
            "--alpha must be between 0 and 1 (exclusive), got {alpha}"
        ));
    }
    // config_fingerprint -> the runs that started under it in this experiment.
    let mut arms: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
    for r in records {
        if let Record::RunStarted {
            run_uid,
            experiment: Some(e),
            identity,
            ..
        } = r
            && e == experiment
            && let Some(fp) = identity.config_fingerprint.as_deref()
        {
            arms.entry(fp).or_default().push(run_uid.as_str());
        }
    }
    if arms.is_empty() {
        return Err(anyhow!(
            "no run in the ledger declares experiment {experiment:?} with a config_fingerprint"
        ));
    }
    let resolve = |prefix: &str, role: &str| -> Result<&str> {
        let hits: Vec<&str> = arms
            .keys()
            .copied()
            .filter(|fp| !prefix.is_empty() && fp.starts_with(prefix))
            .collect();
        match hits.as_slice() {
            [one] => Ok(*one),
            [] => Err(anyhow!(
                "{role} {prefix:?} matches no config_fingerprint in experiment {experiment:?} \
                 (known: {})",
                arms.keys().copied().collect::<Vec<_>>().join(", ")
            )),
            many => Err(anyhow!(
                "{role} {prefix:?} is ambiguous in experiment {experiment:?}: matches {}",
                many.join(", ")
            )),
        }
    };
    let base_fp = resolve(baseline, "baseline")?;
    let cand_fp = resolve(candidate, "candidate")?;
    if base_fp == cand_fp {
        return Err(anyhow!(
            "baseline and candidate are the same arm ({base_fp}); compare two configurations"
        ));
    }
    let arm = |fp: &str| -> Result<Arm> {
        let uids = &arms[fp];
        let values: Vec<f64> = records
            .iter()
            .filter_map(|r| match r {
                Record::RunEnded {
                    run_uid, metrics, ..
                } if uids.contains(&run_uid.as_str()) => metrics.get(metric).copied(),
                _ => None,
            })
            .collect();
        if values.is_empty() {
            let mut recorded: Vec<&str> = records
                .iter()
                .filter_map(|r| match r {
                    Record::RunEnded {
                        run_uid, metrics, ..
                    } if uids.contains(&run_uid.as_str()) => Some(metrics.keys()),
                    _ => None,
                })
                .flatten()
                .map(String::as_str)
                .collect();
            recorded.sort_unstable();
            recorded.dedup();
            return Err(anyhow!(
                "arm {fp} has {} run(s) but none ended with metric {metric:?} (recorded: {})",
                uids.len(),
                if recorded.is_empty() {
                    "none".to_string()
                } else {
                    recorded.join(", ")
                }
            ));
        }
        Ok(Arm {
            label: fp.to_string(),
            values,
        })
    };
    Ok((arm(base_fp)?, arm(cand_fp)?))
}

/// `ledger compare --json`. `json!` maps a non-finite number to `null`.
fn comparison_json(result: &crate::run_ledger::Comparison) -> serde_json::Value {
    let verdict = match &result.verdict {
        Verdict::Indeterminate {
            reason,
            seeds_per_arm_needed,
        } => serde_json::json!({
            "kind": "indeterminate",
            "reason": reason,
            "seeds_per_arm_needed": seeds_per_arm_needed,
        }),
        Verdict::Decided {
            p_value,
            significant,
        } => serde_json::json!({
            "kind": "decided",
            "p_value": p_value,
            "significant": significant,
        }),
    };
    serde_json::json!({
        "metric": result.metric,
        "baseline_n": result.baseline_n,
        "candidate_n": result.candidate_n,
        "delta": result.delta,
        "within_sd": result.within_sd,
        "min_achievable_p": result.min_achievable_p,
        "verdict": verdict,
    })
}

fn append_promotion(ledger: &RunLedger, uid: &str, reason: String, by: String) -> Result<()> {
    let record = Record::Promoted {
        schema: crate::run_ledger::SCHEMA.into(),
        run_uid: uid.to_string(),
        promoted_unix: now_unix(),
        reason,
        by,
    };
    ledger
        .append_checked(&record, |read| {
            if read.malformed > 0 {
                return Err(crate::error::TrainError::other(format!(
                    "ledger contains {} malformed line(s); refusing promotion",
                    read.malformed
                )));
            }
            let summaries = summarize_runs(&read.records);
            let summary = summaries
                .get(uid)
                .ok_or_else(|| crate::error::TrainError::other(format!("{uid}: no run history")))?;
            if !summary.can_promote() {
                return Err(crate::error::TrainError::other(format!(
                    "{uid}: only one completed, uncurated run may be promoted"
                )));
            }
            Ok(())
        })
        .map_err(|error| anyhow!("{error}"))
}

fn append_clear(ledger: &RunLedger, uid: &str, recipe: String) -> Result<()> {
    let record = Record::Cleared {
        schema: crate::run_ledger::SCHEMA.into(),
        run_uid: uid.to_string(),
        cleared_unix: now_unix(),
        recipe,
    };
    ledger
        .append_checked(&record, |read| {
            if read.malformed > 0 {
                return Err(crate::error::TrainError::other(format!(
                    "ledger contains {} malformed line(s); refusing collection",
                    read.malformed
                )));
            }
            let summaries = summarize_runs(&read.records);
            let summary = summaries
                .get(uid)
                .ok_or_else(|| crate::error::TrainError::other(format!("{uid}: no run history")))?;
            if !summary.can_clear() {
                return Err(crate::error::TrainError::other(format!(
                    "{uid}: only one completed Scratch run may be collected"
                )));
            }
            Ok(())
        })
        .map_err(|error| anyhow!("{error}"))
}

#[derive(Default)]
struct RunSummary {
    start_count: usize,
    end_count: usize,
    promoted_count: usize,
    cleared_count: usize,
    effective_tier: Option<Tier>,
    project: Option<String>,
    order_valid: bool,
}

impl RunSummary {
    fn can_promote(&self) -> bool {
        self.start_count == 1
            && self.end_count == 1
            && matches!(self.effective_tier, Some(Tier::Scratch | Tier::Recorded))
            && self.promoted_count == 0
            && self.cleared_count == 0
            && self.order_valid
    }

    fn can_clear(&self) -> bool {
        self.can_promote() && self.effective_tier == Some(Tier::Scratch)
    }
}

fn summarize_runs(records: &[Record]) -> std::collections::BTreeMap<&str, RunSummary> {
    let mut runs = std::collections::BTreeMap::new();
    for record in records {
        let summary = runs.entry(record.run_uid()).or_insert_with(|| RunSummary {
            order_valid: true,
            ..RunSummary::default()
        });
        match record {
            Record::RunStarted { tenant, .. } => {
                if summary.start_count != 0 {
                    summary.order_valid = false;
                }
                summary.start_count += 1;
                summary.project = Tenant::parse(tenant).map(|tenant| tenant.project().to_string());
            }
            Record::RunEnded { tier, .. } => {
                if summary.start_count != 1 || summary.end_count != 0 || *tier == Tier::Canonical {
                    summary.order_valid = false;
                }
                summary.end_count += 1;
                summary.effective_tier = Some(*tier);
            }
            Record::Promoted { .. } => {
                if !summary.can_promote() {
                    summary.order_valid = false;
                }
                summary.promoted_count += 1;
                summary.effective_tier = Some(Tier::Canonical);
            }
            Record::Cleared { .. } => {
                if !summary.can_clear() {
                    summary.order_valid = false;
                }
                summary.cleared_count += 1;
            }
        }
    }
    runs
}

fn ledger_structure_problems(records: &[Record]) -> Vec<String> {
    let mut problems = Vec::new();
    for (run_uid, summary) in summarize_runs(records) {
        if summary.start_count != 1 {
            problems.push(format!(
                "{run_uid}: {} run_started records",
                summary.start_count
            ));
        }
        if summary.end_count > 1 {
            problems.push(format!(
                "{run_uid}: {} run_ended records",
                summary.end_count
            ));
        }
        if !summary.order_valid {
            problems.push(format!("{run_uid}: invalid append order"));
        }
    }
    problems
}

/// One cited result: an id the citing document uses, and the source it
/// names for it (a job id, run id, or text that mentions one).
#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Citation {
    id: String,
    source: String,
}

fn source_mentions(source: &str, value: &str) -> bool {
    let value = value.trim();
    if value.is_empty() {
        return false;
    }
    if source.trim() == value {
        return true;
    }
    if source
        .split('`')
        .enumerate()
        .any(|(index, span)| index % 2 == 1 && span.trim() == value)
    {
        return true;
    }
    source.split_whitespace().any(|token| {
        token.trim_matches(|character: char| {
            matches!(
                character,
                ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}'
            )
        }) == value
    })
}

fn identity_matches_source(identity: &crate::run_ledger::RunIdentity, source: &str) -> bool {
    source_mentions(source, &identity.blut_job_id)
        || identity
            .trainer_run_id
            .as_deref()
            .is_some_and(|value| source_mentions(source, value))
        || identity
            .git_sha
            .as_deref()
            .is_some_and(|value| source_mentions(source, value))
        || identity
            .checkpoint_sha256
            .iter()
            .any(|value| source_mentions(source, value))
        || identity
            .pccp_change_id
            .as_deref()
            .is_some_and(|value| source_mentions(source, value))
        || identity
            .attestation_ref
            .as_deref()
            .is_some_and(|value| source_mentions(source, value))
}

/// Every citation that does not resolve to exactly one completed run that
/// claims its id and whose identity its source names. With `project`, only
/// runs of that tenant project count.
fn unresolved_citations(
    records: &[Record],
    citations: &[Citation],
    project: Option<&str>,
) -> Vec<String> {
    let eligible: std::collections::BTreeSet<_> = summarize_runs(records)
        .into_iter()
        .filter_map(|(run_uid, summary)| {
            (summary.start_count == 1
                && summary.end_count == 1
                && summary.project.is_some()
                && project.is_none_or(|p| summary.project.as_deref() == Some(p))
                && summary.order_valid)
                .then_some(run_uid)
        })
        .collect();

    let mut out = Vec::new();
    for citation in citations {
        let matching_runs: std::collections::BTreeSet<_> = records
            .iter()
            .filter(|record| eligible.contains(record.run_uid()))
            .filter_map(|record| match record {
                Record::RunStarted {
                    run_uid, identity, ..
                }
                | Record::RunEnded {
                    run_uid, identity, ..
                } if identity.ledger_rows.contains(&citation.id)
                    && identity_matches_source(identity, &citation.source) =>
                {
                    Some(run_uid.as_str())
                }
                _ => None,
            })
            .collect();
        if matching_runs.is_empty() {
            out.push(format!(
                "citation {} source {:?} matches no completed run",
                citation.id, citation.source
            ));
        } else if matching_runs.len() > 1 {
            out.push(format!(
                "citation {} source {:?} matches {} runs (ambiguous provenance)",
                citation.id,
                citation.source,
                matching_runs.len()
            ));
        }
    }
    out
}

/// The citations in `path`: a non-empty JSON array of `{id, source}` with
/// unique, non-empty ids and sources. Fail-closed: a missing or empty file is
/// missing evidence, not zero citations.
fn read_citations(path: &std::path::Path) -> Result<Vec<Citation>> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| anyhow!("cannot read {}: {error}", path.display()))?;
    parse_citations(&text).map_err(|error| anyhow!("{}: {error}", path.display()))
}

fn parse_citations(text: &str) -> Result<Vec<Citation>> {
    let citations: Vec<Citation> = serde_json::from_str(text)
        .map_err(|error| anyhow!("not a JSON array of {{id, source}}: {error}"))?;
    if citations.is_empty() {
        return Err(anyhow!("no citations"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for citation in &citations {
        if citation.id.trim().is_empty() || citation.source.trim().is_empty() {
            return Err(anyhow!("a citation has an empty id or source"));
        }
        if !seen.insert(citation.id.as_str()) {
            return Err(anyhow!(
                "citation {} is listed twice (duplicate)",
                citation.id
            ));
        }
    }
    Ok(citations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_ledger::{Intent, Outcome, RunIdentity, SCHEMA};
    use std::sync::{Arc, Barrier};

    fn cites(pairs: &[(&str, &str)]) -> Vec<Citation> {
        pairs
            .iter()
            .map(|(id, source)| Citation {
                id: (*id).into(),
                source: (*source).into(),
            })
            .collect()
    }

    fn started(uid: &str, tenant: &str, rows: &[&str]) -> Record {
        Record::run_started(
            uid,
            "test",
            Intent::Campaign,
            0,
            tenant,
            RunIdentity {
                trainer_run_id: Some(uid.into()),
                ledger_rows: rows.iter().map(|row| (*row).into()).collect(),
                ..RunIdentity::default()
            },
        )
    }

    fn ended(uid: &str, rows: &[&str]) -> Record {
        ended_at_tier(uid, rows, Tier::Recorded)
    }

    fn ended_at_tier(uid: &str, rows: &[&str], tier: Tier) -> Record {
        Record::RunEnded {
            schema: SCHEMA.into(),
            run_uid: uid.into(),
            ended_unix: 1,
            duration_secs: 1,
            outcome: Outcome::Completed,
            tier,
            identity: RunIdentity {
                trainer_run_id: Some(uid.into()),
                ledger_rows: rows.iter().map(|row| (*row).into()).collect(),
                ..RunIdentity::default()
            },
            metrics: std::collections::BTreeMap::new(),
        }
    }

    fn promoted(uid: &str) -> Record {
        Record::Promoted {
            schema: SCHEMA.into(),
            run_uid: uid.into(),
            promoted_unix: 2,
            reason: "test".into(),
            by: "test".into(),
        }
    }

    fn cleared(uid: &str) -> Record {
        Record::Cleared {
            schema: SCHEMA.into(),
            run_uid: uid.into(),
            cleared_unix: 2,
            recipe: "test".into(),
        }
    }

    /// `ledger show` printed each record's Rust `Debug` form.
    #[test]
    fn show_renders_records_as_text_not_debug() {
        let mut start = started("run-a", "", &["2.6"]);
        if let Record::RunStarted {
            started_unix,
            experiment,
            seed,
            identity,
            ..
        } = &mut start
        {
            *started_unix = 1_790_000_000;
            *experiment = Some("E1".into());
            *seed = Some(3);
            identity.blut_job_id = "20260920-000000-1".into();
            identity.git_sha = Some("abc123".into());
        }
        let mut end = ended("run-a", &["2.6"]);
        if let Record::RunEnded {
            ended_unix,
            duration_secs,
            metrics,
            identity,
            ..
        } = &mut end
        {
            *ended_unix = 1_790_000_090;
            *duration_secs = 90;
            metrics.insert("val_r".into(), 0.5);
            identity.blut_job_id = "20260920-000000-1".into();
            identity.git_sha = Some("abc123".into());
            identity.checkpoint_sha256 = vec!["feed".into()];
        }
        let records = [start, end, promoted("run-a"), cleared("run-a")];
        let refs: Vec<&Record> = records.iter().collect();
        let text = render_show("run-a", &refs);
        for debug in ["RunStarted", "RunEnded", "schema", "Some(", "{", "\""] {
            assert!(!text.contains(debug), "Debug residue {debug:?} in:\n{text}");
        }
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "run run-a");
        assert_eq!(
            lines[1],
            "2026-09-21 14:13:20Z  started   recipe=test intent=campaign tenant=default \
             experiment=E1 seed=3"
        );
        assert!(
            text.contains("    job          20260920-000000-1\n"),
            "{text}"
        );
        assert!(text.contains("    ledger rows  2.6\n"), "{text}");
        assert!(
            text.contains(
                "2026-09-21 14:14:50Z  ended     outcome=completed tier=recorded duration=1m 30s\n"
            ),
            "{text}"
        );
        assert!(text.contains("    metrics      val_r=0.5\n"), "{text}");
        // The end record repeats the start's identity; only what it adds shows.
        assert_eq!(text.matches("    job ").count(), 1, "{text}");
        assert_eq!(text.matches("    git ").count(), 1, "{text}");
        assert!(text.contains("    checkpoints  feed\n"), "{text}");
        assert!(
            text.contains("promoted  canonical by test: test\n"),
            "{text}"
        );
        assert!(text.contains("cleared   recipe=test"), "{text}");
    }

    #[test]
    fn tier_parsing_rejects_unknown() {
        assert!(parse_tier("scratch").is_ok());
        assert!(parse_tier("canonical").is_ok());
        assert!(parse_tier("promoted").is_err());
    }

    #[test]
    fn a_foreign_project_cannot_resolve_a_citation() {
        let c = cites(&[("2.1", "`mine` / `duplicate`")]);
        let records = vec![started("foreign", "tritium", &["2.1"])];
        let problems = unresolved_citations(&records, &c, Some("acme"));
        assert_eq!(problems.len(), 1);

        let records = vec![started("mine", "acme/codec", &["2.1"]), ended("mine", &[])];
        assert!(unresolved_citations(&records, &c, Some("acme")).is_empty());

        let records = vec![started("invalid", "acme/../other", &["2.1"])];
        assert_eq!(unresolved_citations(&records, &c, Some("acme")).len(), 1);

        let records = vec![
            started("duplicate", "acme/a", &[]),
            started("duplicate", "acme/b", &["2.1"]),
        ];
        assert_eq!(unresolved_citations(&records, &c, Some("acme")).len(), 1);
        assert!(!ledger_structure_problems(&records).is_empty());
    }

    #[test]
    fn citations_are_fail_closed() {
        assert!(
            parse_citations("[]").is_err(),
            "no citations is missing evidence"
        );
        assert!(parse_citations("{}").is_err());
        assert!(parse_citations(r#"[{"id": "1", "source": ""}]"#).is_err());
        assert!(parse_citations(r#"[{"id": "1", "source": "a", "x": 1}]"#).is_err());
        let error = parse_citations(r#"[{"id": "1", "source": "a"}, {"id": "1", "source": "b"}]"#)
            .unwrap_err();
        assert!(error.to_string().contains("duplicate"), "{error}");
        assert_eq!(
            parse_citations(r#"[{"id": "2.1", "source": "run-a"}]"#).unwrap(),
            cites(&[("2.1", "run-a")])
        );
    }

    #[test]
    fn without_a_project_any_completed_run_resolves_a_citation() {
        let c = cites(&[("7", "`run-x`")]);
        let records = vec![started("run-x", "tritium", &["7"]), ended("run-x", &[])];
        assert!(unresolved_citations(&records, &c, None).is_empty());
        assert_eq!(unresolved_citations(&records, &c, Some("acme")).len(), 1);
    }

    #[test]
    fn duplicate_terminal_records_are_ambiguous() {
        let c = cites(&[("2.1", "duplicate")]);
        let records = vec![
            started("duplicate", "acme", &[]),
            ended("duplicate", &[]),
            ended("duplicate", &["2.1"]),
        ];
        assert!(!ledger_structure_problems(&records).is_empty());
        assert_eq!(unresolved_citations(&records, &c, Some("acme")).len(), 1);
    }

    #[test]
    fn ledger_row_claim_must_match_cited_source_identity() {
        let c = cites(&[("2.4", "`/tmp/eval_april.py`")]);
        let records = vec![started("unrelated-run", "acme", &["2.4"])];
        assert_eq!(
            unresolved_citations(&records, &c, Some("acme")).len(),
            1,
            "a self-declared row backlink cannot replace cited source identity"
        );

        let c = cites(&[("2.4", "`wanted-run`")]);
        let records = vec![started("wanted-run", "acme", &["2.4"])];
        assert_eq!(
            unresolved_citations(&records, &c, Some("acme")).len(),
            1,
            "an incomplete run cannot resolve a scientific result"
        );
        let records = vec![
            started("wanted-run", "acme", &["2.4"]),
            ended("wanted-run", &[]),
        ];
        assert!(unresolved_citations(&records, &c, Some("acme")).is_empty());
    }

    #[test]
    fn later_start_cannot_repair_invalid_append_order() {
        let c = cites(&[("2.1", "out-of-order")]);
        let records = vec![
            ended("out-of-order", &["2.1"]),
            started("out-of-order", "acme", &[]),
        ];
        assert!(!ledger_structure_problems(&records).is_empty());
        assert_eq!(unresolved_citations(&records, &c, Some("acme")).len(), 1);

        for record in [promoted("late"), cleared("late")] {
            assert!(
                !ledger_structure_problems(&[record, started("late", "acme", &[]),]).is_empty()
            );
        }
    }

    #[test]
    fn curation_requires_completed_compatible_tier() {
        for records in [
            vec![started("x", "acme", &[]), promoted("x")],
            vec![started("x", "acme", &[]), cleared("x")],
            vec![started("x", "acme", &[]), ended("x", &[]), cleared("x")],
            vec![
                started("x", "acme", &[]),
                ended_at_tier("x", &[], Tier::Scratch),
                promoted("x"),
                cleared("x"),
            ],
            vec![
                started("x", "acme", &[]),
                ended_at_tier("x", &[], Tier::Canonical),
            ],
        ] {
            assert!(!ledger_structure_problems(&records).is_empty());
        }

        for records in [
            vec![started("x", "acme", &[]), ended("x", &[]), promoted("x")],
            vec![
                started("x", "acme", &[]),
                ended_at_tier("x", &[], Tier::Scratch),
                cleared("x"),
            ],
        ] {
            assert!(ledger_structure_problems(&records).is_empty());
        }
    }

    fn arm_run(uid: &str, experiment: &str, fp: &str, value: Option<f64>) -> [Record; 2] {
        let mut start = started(uid, "t", &[]);
        if let Record::RunStarted {
            experiment: e,
            identity,
            ..
        } = &mut start
        {
            *e = Some(experiment.into());
            identity.config_fingerprint = Some(fp.into());
        }
        let mut end = ended(uid, &[]);
        if let (Record::RunEnded { metrics, .. }, Some(v)) = (&mut end, value) {
            metrics.insert("score".into(), v);
        }
        [start, end]
    }

    /// `ledger compare` produced a verdict for inputs that name nothing:
    /// `--alpha 2` reported SIGNIFICANT, an unknown prefix compared an empty
    /// arm, and the empty prefix pooled every run (the candidate's too).
    #[test]
    fn compare_refuses_inputs_that_name_nothing() {
        let mut records = Vec::new();
        for (uid, fp, v) in [
            ("a0", "aaaa1111", 0.50),
            ("a1", "aaaa1111", 0.52),
            ("a2", "aaaa1111", 0.51),
            ("b0", "bbbb2222", 0.60),
            ("b1", "bbbb2222", 0.61),
            ("b2", "bbbb2222", 0.62),
            ("x0", "aaab3333", 0.70),
        ] {
            records.extend(arm_run(uid, "E1", fp, Some(v)));
        }
        records.extend(arm_run("n0", "E1", "cccc4444", None));
        let err = |b: &str, c: &str, metric: &str, alpha: f64| {
            compare_arms(&records, "E1", b, c, metric, alpha)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        assert!(err("aaaa", "bbbb", "score", 2.0).contains("--alpha"));
        assert!(err("aaaa", "bbbb", "score", 0.0).contains("--alpha"));
        assert!(err("aaaa", "zzzz", "score", 0.05).contains("matches no"));
        assert!(err("", "bbbb", "score", 0.05).contains("matches no"));
        assert!(err("aaa", "bbbb", "score", 0.05).contains("ambiguous"));
        assert!(err("aaaa", "aaaa1", "score", 0.05).contains("same arm"));
        assert!(err("aaaa", "bbbb", "nosuch", 0.05).contains("score"));
        assert!(err("aaaa", "cccc", "score", 0.05).contains("none ended"));
        assert!(
            compare_arms(&records, "E9", "aaaa", "bbbb", "score", 0.05)
                .unwrap_err()
                .to_string()
                .contains("E9")
        );
        let (b, c) = compare_arms(&records, "E1", "aaaa", "bbbb", "score", 0.05).unwrap();
        assert_eq!((b.values.len(), c.values.len()), (3, 3));
        assert_eq!(b.label, "aaaa1111");
    }

    /// The hand-formatted `--json` printed `"delta":NaN`, which no JSON
    /// parser accepts.
    #[test]
    fn comparison_json_is_valid_json_for_non_finite_values() {
        let empty = Arm {
            label: "a".into(),
            values: vec![],
        };
        let one = Arm {
            label: "b".into(),
            values: vec![1.0],
        };
        let result = compare("m", &empty, &one, 0.05);
        assert!(result.delta.is_nan());
        let text = comparison_json(&result).to_string();
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(parsed["delta"].is_null(), "{text}");
        assert_eq!(parsed["verdict"]["kind"], "indeterminate");
    }

    #[test]
    fn concurrent_promotions_append_exactly_one_record() {
        let root = tempfile::tempdir().unwrap();
        let ledger = RunLedger::at(root.path().join("ledger.jsonl"));
        ledger.append(&started("x", "acme", &[])).unwrap();
        ledger.append(&ended("x", &[])).unwrap();

        let barrier = Arc::new(Barrier::new(3));
        let handles: Vec<_> = (0..2)
            .map(|index| {
                let ledger = ledger.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    append_promotion(&ledger, "x", format!("reason-{index}"), format!("u{index}"))
                })
            })
            .collect();
        barrier.wait();
        let successes = handles
            .into_iter()
            .map(|handle| handle.join().unwrap().is_ok())
            .filter(|success| *success)
            .count();
        assert_eq!(successes, 1);

        let read = ledger.read().unwrap();
        assert_eq!(
            read.records
                .iter()
                .filter(|record| matches!(record, Record::Promoted { .. }))
                .count(),
            1
        );
        assert!(ledger_structure_problems(&read.records).is_empty());
    }

    #[test]
    fn curation_rejects_malformed_history_without_appending() {
        let root = tempfile::tempdir().unwrap();
        let ledger = RunLedger::at(root.path().join("ledger.jsonl"));
        ledger.append(&started("x", "acme", &[])).unwrap();
        ledger.append(&ended("x", &[])).unwrap();
        {
            use std::io::Write as _;
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(ledger.path())
                .unwrap();
            file.write_all(b"{not-json}\n").unwrap();
        }
        let before = std::fs::read(ledger.path()).unwrap();

        assert!(append_promotion(&ledger, "x", "reason".into(), "user".into()).is_err());
        assert!(append_clear(&ledger, "x", "test".into()).is_err());
        assert_eq!(std::fs::read(ledger.path()).unwrap(), before);
    }

    /// Lines of a kind from a later version are no damage: curation goes on.
    #[test]
    fn curation_accepts_lines_of_an_unknown_kind() {
        let root = tempfile::tempdir().unwrap();
        let ledger = RunLedger::at(root.path().join("ledger.jsonl"));
        ledger.append(&started("x", "acme", &[])).unwrap();
        ledger.append(&ended("x", &[])).unwrap();
        let mut text = std::fs::read_to_string(ledger.path()).unwrap();
        text.push_str("{\"kind\":\"from_the_future\",\"run_uid\":\"x\"}\n");
        std::fs::write(ledger.path(), text).unwrap();

        append_promotion(&ledger, "x", "reason".into(), "user".into()).unwrap();
        let read = ledger.read().unwrap();
        assert_eq!(
            (read.records.len(), read.unknown, read.malformed),
            (3, 1, 0)
        );
        assert_eq!(
            unknown_note(read.unknown).as_deref(),
            Some("unknown 1 (written by a later version of blut)")
        );
        assert_eq!(unknown_note(0), None);
    }

    #[test]
    fn curation_rejects_unterminated_history_without_appending() {
        let root = tempfile::tempdir().unwrap();
        let ledger = RunLedger::at(root.path().join("ledger.jsonl"));
        ledger.append(&started("x", "acme", &[])).unwrap();
        ledger.append(&ended("x", &[])).unwrap();
        let mut before = std::fs::read(ledger.path()).unwrap();
        assert_eq!(before.pop(), Some(b'\n'));
        std::fs::write(ledger.path(), &before).unwrap();

        assert!(append_promotion(&ledger, "x", "reason".into(), "user".into()).is_err());
        assert_eq!(std::fs::read(ledger.path()).unwrap(), before);
    }

    #[test]
    fn concurrent_clears_and_promote_vs_clear_have_one_legal_winner() {
        for promote_race in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let ledger = RunLedger::at(root.path().join("ledger.jsonl"));
            ledger.append(&started("x", "acme", &[])).unwrap();
            ledger
                .append(&ended_at_tier("x", &[], Tier::Scratch))
                .unwrap();

            let barrier = Arc::new(Barrier::new(3));
            let first_ledger = ledger.clone();
            let first_barrier = Arc::clone(&barrier);
            let first = std::thread::spawn(move || {
                first_barrier.wait();
                append_clear(&first_ledger, "x", "test".into())
            });
            let second_ledger = ledger.clone();
            let second_barrier = Arc::clone(&barrier);
            let second = std::thread::spawn(move || {
                second_barrier.wait();
                if promote_race {
                    append_promotion(&second_ledger, "x", "reason".into(), "user".into())
                } else {
                    append_clear(&second_ledger, "x", "test".into())
                }
            });
            barrier.wait();
            let successes = [first.join().unwrap(), second.join().unwrap()]
                .into_iter()
                .filter(Result::is_ok)
                .count();
            assert_eq!(successes, 1);

            let read = ledger.read().unwrap();
            let curations = read
                .records
                .iter()
                .filter(|record| matches!(record, Record::Promoted { .. } | Record::Cleared { .. }))
                .count();
            assert_eq!(curations, 1);
            assert!(ledger_structure_problems(&read.records).is_empty());
        }
    }
}
