// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp verdict` and `score`. Written by package EX-score.
//!
//! `exp verdict` prints the newest recorded verdict on an arm, or, when none
//! is recorded yet, what the evidence says now. `--recompute` computes the
//! recorded one again from the ledger lines before it. Exit codes (D7): 3
//! when the two sides are not comparable, 1 when a recomputed verdict differs
//! or was recorded by another version of the statistics, 2 for a usage error
//! or an experiment or arm that does not exist.

use anyhow::{Result, anyhow};
use blut_types::experiment::{
    Decision, ExpVerdict, MetricVerdict, StatsLevel, headline, is_valid_exp_name,
};
use serde::Serialize;

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::ledger::ExpLedger;
use crate::exp::scorecard::{self, RecordResult};
use crate::exp::verdict::{self, NotFound, Sources};
use crate::framework::Catalog;
use crate::tenant::Tenant;

// A verdict whose sides are not comparable exits EXIT_NOT_COMPARABLE; a
// recomputed verdict that differs from the recorded one exits EXIT_MISMATCH.
use crate::cli::exit::{EXIT_FAILED as EXIT_MISMATCH, EXIT_NOT_COMPARABLE};

/// Arguments of `exp verdict`.
#[derive(clap::Args, Debug)]
pub(crate) struct VerdictArgs {
    /// The experiment.
    pub exp: String,
    /// The arm.
    pub arm: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the verdict as JSON (schema `blut.exp-verdict/v1`), with its
    /// `headline`.
    #[arg(long, conflicts_with = "md")]
    pub json: bool,
    /// Print it as Markdown.
    #[arg(long)]
    pub md: bool,
    /// Compute the recorded verdict again and compare the two.
    #[arg(long)]
    pub recompute: bool,
    /// With --recompute, print only where the two differ.
    #[arg(long, requires = "recompute")]
    pub changed_only: bool,
}

/// Arguments of `exp score`.
#[derive(clap::Args, Debug)]
pub(crate) struct ScoreArgs {
    /// The experiment.
    pub exp: String,
    /// The eval job.
    #[arg(long)]
    pub job: String,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

/// A missing experiment, arm or verdict is a usage error.
fn classified(error: anyhow::Error) -> anyhow::Error {
    if error
        .chain()
        .any(|cause| cause.downcast_ref::<NotFound>().is_some())
    {
        CliExit::wrap(EXIT_USAGE, error)
    } else {
        error
    }
}

fn tenant(raw: Option<&str>) -> Result<Option<&str>> {
    match raw {
        Some(t) if Tenant::parse(t).is_none() => {
            Err(CliExit::new(EXIT_USAGE, format!("invalid --tenant '{t}'")))
        }
        other => Ok(other),
    }
}

pub(crate) async fn run_verdict(_reg: &Catalog, args: VerdictArgs) -> Result<()> {
    let tenant = tenant(args.tenant.as_deref())?;
    let src = Sources::from_env()?;
    if args.recompute {
        return recompute(&src, tenant, &args);
    }
    let recorded =
        verdict::latest_recorded(&src, tenant, &args.exp, &args.arm).map_err(classified)?;
    let v = match recorded {
        Some(record) => record.verdict,
        None => {
            eprintln!(
                "No verdict on arm {} is recorded yet; this is what the evidence says now.",
                args.arm
            );
            verdict::evaluate(&src, tenant, &args.exp, &args.arm).map_err(classified)?
        }
    };
    print_verdict(&v, &args)?;
    not_comparable(&v)
}

fn recompute(src: &Sources, tenant: Option<&str>, args: &VerdictArgs) -> Result<()> {
    let r = verdict::recompute(src, tenant, &args.exp, &args.arm).map_err(classified)?;
    if args.json {
        #[derive(Serialize)]
        struct Out<'a> {
            recorded_verdict_id: &'a str,
            recomputed_verdict_id: String,
            equal: bool,
            algo_changed: bool,
            #[serde(skip_serializing_if = "<[String]>::is_empty")]
            differences: &'a [String],
            #[serde(skip_serializing_if = "<[String]>::is_empty")]
            notes: &'a [String],
            verdict: serde_json::Value,
        }
        crate::cli::json_out::emit(
            "blut.exp-verdict-recompute/v1",
            Out {
                recorded_verdict_id: &r.recorded.verdict_id,
                recomputed_verdict_id: crate::exp::ids::verdict_id(&r.verdict),
                equal: r.equal,
                algo_changed: r.algo_changed,
                differences: &r.differences,
                notes: &r.notes,
                verdict: with_headline(&r.verdict)?,
            },
        )?;
    } else if args.changed_only {
        for path in &r.differences {
            println!("{path}");
        }
    } else {
        let status = if r.equal {
            "the same bytes"
        } else {
            "DIFFERENT bytes"
        };
        println!(
            "recomputed verdict {} of arm {}: {status}",
            short(&r.recorded.verdict_id),
            args.arm
        );
        for note in &r.notes {
            println!("note: {note}");
        }
        if !r.differences.is_empty() {
            println!("differs in: {}", r.differences.join(", "));
        }
        println!();
        print_verdict(&r.verdict, args)?;
    }
    if r.algo_changed {
        return Err(CliExit::new(
            EXIT_MISMATCH,
            format!(
                "the verdict was recorded with statistics {}, and this build computes {}",
                r.recorded.verdict.algo,
                blut_stats::ALGO
            ),
        ));
    }
    if !r.equal {
        return Err(CliExit::new(
            EXIT_MISMATCH,
            format!(
                "the recomputed verdict differs from the recorded one in {}",
                r.differences.join(", ")
            ),
        ));
    }
    not_comparable(&r.verdict)
}

fn not_comparable(v: &ExpVerdict) -> Result<()> {
    match &v.decision {
        Decision::NotComparable { reasons } => Err(CliExit::new(
            EXIT_NOT_COMPARABLE,
            format!(
                "arm {} is not comparable with the champion: {}",
                v.arm,
                reasons
                    .iter()
                    .map(|m| m.key.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
        _ => Ok(()),
    }
}

/// The verdict as JSON, with its `headline`.
fn with_headline(v: &ExpVerdict) -> Result<serde_json::Value> {
    let mut value = serde_json::to_value(v)?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| anyhow!("a verdict is a JSON object"))?;
    object.insert("headline".into(), serde_json::to_value(headline(v))?);
    Ok(value)
}

fn print_verdict(v: &ExpVerdict, args: &VerdictArgs) -> Result<()> {
    if args.json {
        return crate::cli::json_out::emit_tagged(&with_headline(v)?);
    }
    print!("{}", if args.md { markdown(v) } else { text(v) });
    Ok(())
}

// ── text ────────────────────────────────────────────────────────────

const NONE: &str = "-";

fn short(id: &str) -> String {
    id.chars().take(12).collect()
}

fn word<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(serde_json::Value::Object(map)) => map.keys().next().cloned().unwrap_or_default(),
        _ => NONE.to_string(),
    }
}

/// A number, short enough for a column.
fn number(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if v.abs() < 1e-3 || v.abs() >= 1e6 {
        return format!("{v:.2e}");
    }
    let text = format!("{v:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    text.to_string()
}

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| NONE.to_string(), number)
}

const HEADER: [&str; 8] = [
    "METRIC", "ROLE", "CHAMPION", "ARM", "DELTA", "INTERVAL", "P", "OUTCOME",
];

fn metric_row(m: &MetricVerdict) -> [String; 8] {
    let interval = m.ci.map_or_else(
        || NONE.to_string(),
        |ci| format!("{} to {}", number(ci.lo), number(ci.hi)),
    );
    let p = m.p_better_adj.or(m.p_noninferior).or(m.p_better_raw);
    [
        m.metric.clone(),
        word(&m.role),
        opt(m.champion),
        opt(m.challenger),
        opt(m.delta),
        interval,
        opt(p),
        word(&m.outcome),
    ]
}

fn seed_rows(v: &ExpVerdict) -> Vec<[String; 3]> {
    v.seeds
        .iter()
        .map(|s| {
            [
                format!("{} (#{})", s.seed, s.seed_index),
                word(&s.outcome),
                s.scorecard_id.as_deref().map_or(NONE.to_string(), short),
            ]
        })
        .collect()
}

fn align<const N: usize>(header: &[&str; N], rows: &[[String; N]]) -> String {
    let mut widths = header.map(str::len);
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let mut out = String::new();
        for (i, (cell, w)) in cells.iter().zip(widths).enumerate() {
            if i + 1 == N {
                out.push_str(cell);
            } else {
                out.push_str(&format!("{cell:<w$}  "));
            }
        }
        out.trim_end().to_string() + "\n"
    };
    let mut out = line(header.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// What the verdict was computed with, in one line.
fn footer(v: &ExpVerdict) -> String {
    let level = match v.level {
        StatsLevel::Config => "config",
        _ => "checkpoint",
    };
    let look = if v.consumes_look {
        format!("look {} (used)", v.look)
    } else {
        format!("look {} (not used)", v.look)
    };
    format!(
        "{level} level, {look}, {} left; family {}, alpha' {}; {} against champion {}; \
         evidence {}",
        v.looks_left,
        v.family_size,
        number(v.alpha_effective),
        v.algo,
        short(&v.champion_model_id),
        short(&v.evidence_digest),
    )
}

fn text(v: &ExpVerdict) -> String {
    let h = headline(v);
    let mut out = format!("{}\n", h.line);
    for next in &h.next {
        out.push_str(&format!("next: {next}\n"));
    }
    out.push('\n');
    let rows: Vec<[String; 8]> = v.metrics.iter().map(metric_row).collect();
    out.push_str(&align(&HEADER, &rows));
    if !v.seeds.is_empty() {
        out.push('\n');
        out.push_str(&align(&["SEED", "OUTCOME", "SCORECARD"], &seed_rows(v)));
    }
    out.push('\n');
    out.push_str(&footer(v));
    out.push('\n');
    out
}

fn md_cell(cell: &str) -> String {
    cell.replace('|', "\\|")
}

fn md_table<const N: usize>(header: &[&str; N], rows: &[[String; N]]) -> String {
    let mut out = format!("| {} |\n", header.join(" | "));
    out.push_str(&format!("|{}\n", "---|".repeat(N)));
    for row in rows {
        let cells: Vec<String> = row.iter().map(|c| md_cell(c)).collect();
        out.push_str(&format!("| {} |\n", cells.join(" | ")));
    }
    out
}

fn markdown(v: &ExpVerdict) -> String {
    let h = headline(v);
    let mut lines = h.line.lines();
    let mut out = format!("**{}**\n\n", lines.next().unwrap_or_default());
    for line in lines {
        out.push_str(&format!("{line}\n\n"));
    }
    for next in &h.next {
        out.push_str(&format!("- `{next}`\n"));
    }
    if !h.next.is_empty() {
        out.push('\n');
    }
    let rows: Vec<[String; 8]> = v.metrics.iter().map(metric_row).collect();
    out.push_str(&md_table(&HEADER, &rows));
    if !v.seeds.is_empty() {
        out.push('\n');
        out.push_str(&md_table(&["SEED", "OUTCOME", "SCORECARD"], &seed_rows(v)));
    }
    out.push_str(&format!("\n{}\n", footer(v)));
    out
}

// ── exp score ───────────────────────────────────────────────────────

pub(crate) async fn run_score(_reg: &Catalog, args: ScoreArgs) -> Result<()> {
    if !is_valid_exp_name(&args.exp) {
        return Err(CliExit::new(
            EXIT_USAGE,
            format!("'{}' is not an experiment name", args.exp),
        ));
    }
    let plain = !args.job.is_empty()
        && args.job != "."
        && args.job != ".."
        && !args.job.contains(['/', '\\']);
    let job_dir = crate::paths::jobs_dir()?.join(&args.job);
    if !plain || !job_dir.is_dir() {
        return Err(CliExit::new(EXIT_USAGE, format!("no job '{}'", args.job)));
    }
    let marker = crate::exp::marker::read_trial_marker(&job_dir)?;
    if let Some(marker) = &marker
        && marker.exp != args.exp
    {
        return Err(CliExit::new(
            EXIT_USAGE,
            format!(
                "job {} belongs to experiment '{}', not '{}'",
                args.job, marker.exp, args.exp
            ),
        ));
    }
    let card = scorecard::from_eval_job(&args.job)?;
    let ledger = ExpLedger::at(crate::paths::exp_ledger_path()?);
    let result = scorecard::record(&ledger, &card)?;
    let id = crate::exp::ids::scorecard_id(&card);
    if args.json {
        #[derive(Serialize)]
        struct Out<'a> {
            result: &'static str,
            scorecard_id: &'a str,
            measured_id: &'a str,
            scorecard: &'a blut_types::experiment::Scorecard,
        }
        let kind = match &result {
            RecordResult::Recorded { .. } => "recorded",
            RecordResult::Existing { .. } => "existing",
            _ => "conflict",
        };
        return crate::cli::json_out::emit(
            "blut.exp-score-result/v1",
            Out {
                result: kind,
                scorecard_id: result.scorecard_id(),
                measured_id: &id,
                scorecard: &card,
            },
        );
    }
    let what = format!(
        "checkpoint {} on suite {}",
        short(card.subject.model_id()),
        short(&card.suite_hash)
    );
    match &result {
        RecordResult::Recorded { id } => println!("recorded scorecard {} of {what}", short(id)),
        RecordResult::Existing { id } => {
            println!("scorecard {} of {what} was recorded already", short(id))
        }
        _ => println!(
            "{what} was measured already as scorecard {}, which counts. This measurement \
             ({}) differs and was not stored (D13).",
            short(result.scorecard_id()),
            short(&id)
        ),
    }
    Ok(())
}
