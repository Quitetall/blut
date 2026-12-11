// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Prints those views as text.
//!
//! The cells every front end shares ([`arm_row`], [`trial_row`],
//! [`list_row`], [`verdict_rows`]) and the forms the CLI prints: the board's
//! [`table`], its [`markdown`] and the [`frame`] `--follow` redraws, the
//! list ([`list_table`]) and the curves ([`curves_table`]). Pure: no I/O and
//! no clock; elapsed times were measured when the view was read.
//!
//! A value that is not known prints as `-`.

use std::time::Duration;

use blut_types::experiment::view::{
    ArmRow, ChampionView, CurveSet, ExpBoard, ExpList, ExpSummary, RECONCILE_HINT, TrialRow,
    VerdictBrief, VerdictHistory,
};
use serde::Serialize;

use crate::queue::render::elapsed;

/// The column headers of [`rows`]: an arm's row, then one per trial.
pub const COLUMNS: [&str; 7] = [
    "ARM", "STATE", "VERDICT", "JOB", "HELD BY", "ELAPSED", "NOTE",
];

/// The column headers of [`list_row`].
pub const LIST_COLUMNS: [&str; 8] = [
    "EXPERIMENT",
    "TENANT",
    "MODEL",
    "CHAMPION",
    "ARMS",
    "LIVE",
    "LAST VERDICT",
    "POLICY",
];

/// The column headers of [`verdict_rows`].
pub const VERDICT_COLUMNS: [&str; 6] = ["AT", "ARM", "VERDICT", "LEVEL", "LOOK", "ACTION"];

/// The column headers of [`curves_table`].
pub const CURVE_COLUMNS: [&str; 9] = [
    "SIDE", "ARM", "SEED", "METRIC", "POINTS", "FIRST", "LAST", "LOWEST", "SOURCE",
];

/// The last line of a [`frame`]: the board itself changes nothing.
pub const FOOTER: &str =
    "Act from a shell: `blut exp promote|reject <exp> <arm>`, `blut exp cancel <exp>`.";

/// What prints for a value that is not known.
const NONE: &str = "-";

/// The snake_case name of a unit variant (the first key of one with data),
/// as in the JSON form.
fn word<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(serde_json::Value::Object(map)) => map.keys().next().cloned().unwrap_or_default(),
        _ => String::new(),
    }
}

/// The first 12 hex digits of a content id.
fn short(id: &str) -> String {
    id.strip_prefix("sha256:")
        .unwrap_or(id)
        .chars()
        .take(12)
        .collect()
}

/// A metric value: whole numbers bare, others to at most 4 decimals.
fn number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let text = format!("{v:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Unix seconds as UTC.
fn utc(secs: i64) -> String {
    jiff::Timestamp::from_second(secs)
        .map(|t| t.strftime("%Y-%m-%d %H:%M:%SZ").to_string())
        .unwrap_or_else(|_| format!("@{secs}"))
}

fn or_none(cell: String) -> String {
    if cell.is_empty() {
        NONE.to_string()
    } else {
        cell
    }
}

/// A verdict's cell: the headline's label, `(stale)` once the champion moved.
pub fn verdict_cell(verdict: Option<&VerdictBrief>) -> String {
    match verdict {
        Some(v) if v.stale => format!("{} (stale)", v.label),
        Some(v) => v.label.clone(),
        None => NONE.to_string(),
    }
}

/// The champion's cell in the list: its checkpoint, `!` when the registry
/// points elsewhere and ` ext` when it moved outside `blut exp`.
pub fn champion_cell(champion: Option<&ChampionView>) -> String {
    let Some(c) = champion else {
        return NONE.to_string();
    };
    let hash = c
        .model_hash
        .as_deref()
        .or(c.pointer.as_deref())
        .map(short)
        .unwrap_or_else(|| NONE.to_string());
    let mut cell = hash;
    if !c.consistent {
        cell.push('!');
    }
    if c.external {
        cell.push_str(" ext");
    }
    cell
}

/// An arm's row of [`rows`].
pub fn arm_row(arm: &ArmRow) -> [String; 7] {
    let mut name = arm.arm.clone();
    if arm.control {
        name.push_str(" (control)");
    }
    if arm.revision > 1 {
        name.push_str(&format!(" r{}", arm.revision));
    }
    let mut note = vec![arm.reason.clone().unwrap_or_else(|| arm.hypothesis.clone())];
    if let Some(preflight) = &arm.preflight {
        note.push(format!("preflight {}", word(preflight)));
    }
    if let Some(code) = &arm.code {
        note.push(format!("code {code}"));
    }
    if arm.hidden_trials > 0 {
        note.push(format!("{} earlier trials hidden", arm.hidden_trials));
    }
    let note: Vec<String> = note.into_iter().filter(|n| !n.is_empty()).collect();
    [
        name,
        arm.state.as_str().to_string(),
        verdict_cell(arm.verdict.as_ref()),
        NONE.to_string(),
        NONE.to_string(),
        NONE.to_string(),
        or_none(note.join("; ")),
    ]
}

/// A trial's row of [`rows`]: its seed, state and place in the queue, its
/// score, newest job, holds, elapsed time, and the rest in the note.
pub fn trial_row(arm_revision: u32, trial: &TrialRow) -> [String; 7] {
    let mut seed = format!("  s{}", trial.seed);
    if let Some(revision) = trial.revision.filter(|r| *r != arm_revision) {
        seed.push_str(&format!(" r{revision}"));
    }
    let mut state = trial.state.as_str().to_string();
    if let Some(place) = trial.queue_position {
        state.push_str(&format!(" #{place}"));
    }
    let score = trial
        .headline
        .as_ref()
        .map(|h| match h.value {
            Some(v) => format!(
                "{} {}{}",
                h.metric,
                number(v),
                h.unit.as_deref().unwrap_or("")
            ),
            None => format!("{} {NONE}", h.metric),
        })
        .unwrap_or_else(|| NONE.to_string());
    let mut note = Vec::new();
    if let Some(role) = &trial.role {
        note.push(word(role));
    }
    // The node's label, unless it only repeats the role.
    if let Some(phase) = trial.phase.as_ref().filter(|p| !note.contains(p)) {
        note.push(phase.clone());
    }
    if let Some(outcome) = &trial.outcome {
        note.push(word(outcome));
    }
    if let Some(estimate) = &trial.estimate {
        note.push(format!("estimate {estimate}"));
    }
    if let Some(host) = &trial.host {
        note.push(format!("on {host}"));
    }
    if let Some(priority) = trial.priority.filter(|p| *p != 0) {
        note.push(format!("priority {priority}"));
    }
    if let Some(project) = &trial.project {
        note.push(format!("project {project}"));
    }
    for link in &trial.tracker_links {
        note.push(format!("{} {}", link.sink, link.external_id));
    }
    [
        seed,
        state,
        score,
        trial.job_id.clone().unwrap_or_else(|| NONE.to_string()),
        or_none(trial.held_by.join(", ")),
        trial
            .elapsed_ms
            .map(elapsed)
            .unwrap_or_else(|| NONE.to_string()),
        or_none(note.join(", ")),
    ]
}

/// The board's table cells: each arm's row, then one per trial of it.
pub fn rows(board: &ExpBoard) -> Vec<[String; 7]> {
    let mut out = Vec::new();
    for arm in &board.arms {
        out.push(arm_row(arm));
        for trial in &arm.trials {
            out.push(trial_row(arm.revision, trial));
        }
    }
    out
}

/// The verdict history's table cells, oldest first.
pub fn verdict_rows(history: &VerdictHistory) -> Vec<[String; 6]> {
    history
        .verdicts
        .iter()
        .map(|entry| {
            let v = &entry.verdict;
            [
                utc(v.at_unix),
                v.arm.clone(),
                verdict_cell(Some(v)),
                word(&v.level),
                v.look.to_string(),
                word(&v.action),
            ]
        })
        .collect()
}

/// An experiment's row of [`list_table`].
pub fn list_row(summary: &ExpSummary) -> [String; 8] {
    let last = summary
        .last_verdict
        .as_ref()
        .map(|v| format!("{} {}", v.arm, verdict_cell(Some(v))))
        .unwrap_or_else(|| NONE.to_string());
    let mut policy = word(&summary.promotion);
    if summary.paused {
        policy.push_str(", paused");
    }
    [
        summary.experiment.clone(),
        summary.tenant.clone(),
        summary.model.clone(),
        champion_cell(summary.champion.as_ref()),
        summary.arms.to_string(),
        summary.live.to_string(),
        last,
        policy,
    ]
}

/// Left-aligned columns two spaces apart, trailing spaces trimmed.
fn align<const N: usize>(header: &[&str; N], rows: &[[String; N]]) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let mut text = String::new();
        for (i, (cell, w)) in cells.iter().zip(&widths).enumerate() {
            if i > 0 {
                text.push_str("  ");
            }
            text.push_str(cell);
            text.extend(std::iter::repeat_n(
                ' ',
                w.saturating_sub(cell.chars().count()),
            ));
        }
        format!("{}\n", text.trim_end())
    };
    let mut out = line(header.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// The lines above the arms: label and text; an empty label continues the
/// line above.
fn header(board: &ExpBoard) -> Vec<(&'static str, String)> {
    let e = &board.experiment;
    let mut out = vec![
        (
            "experiment",
            format!("{} (tenant {})", e.experiment, e.tenant),
        ),
        (
            "model",
            format!("{}, trained by recipe {}", e.model, e.recipe),
        ),
    ];
    match &e.champion {
        None => out.push(("champion", "none".to_string())),
        Some(c) => {
            let mut text = c
                .model_hash
                .as_deref()
                .map(short)
                .unwrap_or_else(|| "not recorded".to_string());
            if let Some(arm) = &c.arm {
                text.push_str(&format!(", arm {arm}"));
            }
            if let Some(seed) = c.seed {
                text.push_str(&format!(" seed {seed}"));
            }
            if let Some(since) = c.since_unix {
                text.push_str(&format!(", since {}", utc(since)));
            }
            if let Some(suite) = &c.suite_hash {
                text.push_str(&format!(", suite {}", short(suite)));
            }
            if let Some(cause) = &c.cause {
                text.push_str(&format!(" ({})", word(cause)));
            }
            out.push(("champion", text));
            if c.external {
                out.push((
                    "",
                    "moved outside blut exp: rescore it or roll it back before submitting"
                        .to_string(),
                ));
            }
            if !c.consistent {
                let pointer = c.pointer.as_deref().map(short);
                out.push((
                    "",
                    format!(
                        "! the registry points at {}: run `{RECONCILE_HINT}`",
                        pointer.as_deref().unwrap_or("nothing")
                    ),
                ));
            }
        }
    }
    let mut policy = format!("promotion {}, level {}", word(&e.promotion), word(&e.level));
    if e.paused {
        policy.push_str(", paused");
    }
    out.push(("policy", policy));
    for p in &board.policy {
        let mut text = format!("{} {} {}", p.metric, word(&p.role), word(&p.direction));
        let unit = p.unit.as_deref().unwrap_or("");
        if let Some(effect) = p.min_effect {
            text.push_str(&format!(", min effect {}{unit}", number(effect)));
        }
        if let Some(margin) = p.margin {
            text.push_str(&format!(", margin {}{unit}", number(margin)));
        }
        out.push(("", text));
    }
    let b = &board.budget;
    let limit = |ms: Option<u64>| ms.map(elapsed).unwrap_or_else(|| "none".to_string());
    let mut budget = format!(
        "GPU {} spent, {} reserved, limit {}; wall {} spent, limit {}",
        elapsed(b.gpu_ms_spent),
        elapsed(b.gpu_ms_reserved),
        limit(b.gpu_ms_limit),
        elapsed(b.wall_ms_spent),
        limit(b.wall_ms_limit),
    );
    if let Some(micros) = b.usd_micros_limit {
        budget.push_str(&format!("; money limit ${:.2}", micros as f64 / 1e6));
    }
    out.push(("budget", budget));
    if let Some(error) = &board.queue_error {
        out.push((
            "queue",
            format!("unreadable, running trials show unknown: {error}"),
        ));
    }
    if let Some(ledger) = ledger_note(board.ledger_malformed, board.ledger_unknown) {
        out.push(("ledger", ledger));
    }
    out
}

fn plural(n: u64) -> &'static str {
    if n == 1 { "" } else { "s" }
}

fn ledger_note(malformed: u64, unknown: u64) -> Option<String> {
    let mut parts = Vec::new();
    if malformed > 0 {
        parts.push(format!("{malformed} malformed line{}", plural(malformed)));
    }
    if unknown > 0 {
        parts.push(format!(
            "{unknown} line{} of a later version",
            plural(unknown)
        ));
    }
    (!parts.is_empty()).then(|| format!("{} skipped", parts.join(", ")))
}

/// What `blut exp board` prints: the experiment, its champion, policy and
/// budget, then the arms and their trials.
pub fn table(board: &ExpBoard) -> String {
    let lines = header(board);
    let width = lines
        .iter()
        .map(|(label, _)| label.len())
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (label, text) in &lines {
        out.push_str(&format!("{label:width$}  {text}\n"));
    }
    out.push('\n');
    if board.arms.is_empty() {
        out.push_str("no arms yet: `blut exp arm new`\n");
    } else {
        out.push_str(&align(&COLUMNS, &rows(board)));
    }
    out
}

/// A cell for a markdown table.
fn md_cell(cell: &str) -> String {
    cell.replace('|', "\\|")
}

/// What `blut exp board --format md` prints: the same as [`table`], as a
/// list and a markdown table.
pub fn markdown(board: &ExpBoard) -> String {
    let mut out = format!("# Experiment {}\n\n", board.experiment.experiment);
    for (label, text) in header(board) {
        if label.is_empty() {
            out.push_str(&format!("  - {}\n", md_cell(&text)));
        } else {
            out.push_str(&format!("- **{label}**: {}\n", md_cell(&text)));
        }
    }
    out.push('\n');
    if board.arms.is_empty() {
        out.push_str("No arms yet.\n");
        return out;
    }
    out.push_str(&format!("| {} |\n", COLUMNS.join(" | ")));
    out.push_str(&format!("|{}\n", "---|".repeat(COLUMNS.len())));
    for row in rows(board) {
        let cells: Vec<String> = row.iter().map(|c| md_cell(c.trim_start())).collect();
        out.push_str(&format!("| {} |\n", cells.join(" | ")));
    }
    out
}

/// One frame of `blut exp board --follow`: a heading naming the experiment,
/// the time it was read and the interval, then [`table`], then [`FOOTER`].
pub fn frame(board: &ExpBoard, every: Option<Duration>) -> String {
    let at = i64::try_from(board.generated_unix_ms / 1000)
        .map(utc)
        .unwrap_or_else(|_| format!("@{}", board.generated_unix_ms));
    let mut out = format!("blut exp board {} at {at}", board.experiment.experiment);
    if let Some(every) = every {
        let every = if every.as_secs() == 0 || every.subsec_millis() != 0 {
            format!("{}ms", every.as_millis())
        } else {
            crate::human_duration::format_secs(every.as_secs())
        };
        out.push_str(&format!(" (every {every}; Ctrl-C to stop)"));
    }
    out.push_str("\n\n");
    out.push_str(&table(board));
    out.push('\n');
    out.push_str(FOOTER);
    out.push('\n');
    out
}

/// What `blut exp list` prints.
pub fn list_table(list: &ExpList) -> String {
    let mut out = if list.experiments.is_empty() {
        "no experiments\n".to_string()
    } else {
        let rows: Vec<[String; 8]> = list.experiments.iter().map(list_row).collect();
        align(&LIST_COLUMNS, &rows)
    };
    if list.withheld_restricted > 0 {
        out.push_str(&format!(
            "{} experiments of restricted tenants withheld\n",
            list.withheld_restricted
        ));
    }
    if let Some(ledger) = ledger_note(list.ledger_malformed, list.ledger_unknown) {
        out.push_str(&format!("ledger: {ledger}\n"));
    }
    out
}

/// What `blut exp curves` prints without `--json`: one row per series, with
/// its first, last and lowest point.
pub fn curves_table(curves: &CurveSet) -> String {
    if curves.series.is_empty() {
        return format!(
            "no curves for {} of {} yet\n",
            curves.arm, curves.experiment
        );
    }
    let point = |p: Option<&blut_types::experiment::view::CurvePoint>| {
        p.map(|p| format!("{}: {}", p.step, number(p.value)))
            .unwrap_or_else(|| NONE.to_string())
    };
    let rows: Vec<[String; 9]> = curves
        .series
        .iter()
        .map(|s| {
            let lowest = s.points.iter().min_by(|a, b| a.value.total_cmp(&b.value));
            let mut source = word(&s.source);
            if s.live {
                source.push_str(", live");
            }
            [
                word(&s.side),
                s.arm.clone(),
                s.seed.to_string(),
                s.metric.clone(),
                s.total_points.to_string(),
                point(s.points.first()),
                point(s.points.last()),
                point(lowest),
                source,
            ]
        })
        .collect();
    align(&CURVE_COLUMNS, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::experiment::view::{ArmStatus, TrialState};

    #[test]
    fn numbers_and_ids_print_short() {
        assert_eq!(number(3.0), "3");
        assert_eq!(number(0.912_34), "0.9123");
        assert_eq!(number(0.5), "0.5");
        assert_eq!(short("sha256:0123456789abcdef"), "0123456789ab");
        assert_eq!(utc(1_796_119_200), "2026-12-01 10:00:00Z");
    }

    #[test]
    fn a_champion_cell_marks_inconsistency_and_external_moves() {
        assert_eq!(champion_cell(None), "-");
        let fine = ChampionView::new(true).with_model_hash("sha256:aaaabbbbccccdddd".to_string());
        assert_eq!(champion_cell(Some(&fine)), "aaaabbbbcccc");
        let moved = fine.clone().with_external(true);
        assert_eq!(champion_cell(Some(&moved)), "aaaabbbbcccc ext");
        let pointer_only = ChampionView::new(false).with_pointer("ffff0000ffff0000".to_string());
        assert_eq!(champion_cell(Some(&pointer_only)), "ffff0000ffff!");
    }

    #[test]
    fn rows_put_each_trial_under_its_arm() {
        let trial = TrialRow::new("e.conv.s3", 3, 0, TrialState::Held)
            .with_queue_position(2u32)
            .with_held_by(vec!["presence.cpu".to_string()]);
        let arm = ArmRow::new("conv", 1, "faster", "@champion", "fp", ArmStatus::Queued)
            .with_trials(vec![trial]);
        let rows = [arm_row(&arm), trial_row(arm.revision, &arm.trials[0])];
        assert_eq!(rows[0][0], "conv");
        assert_eq!(rows[0][6], "faster");
        assert_eq!(rows[1][0], "  s3");
        assert_eq!(rows[1][1], "held #2");
        assert_eq!(rows[1][4], "presence.cpu");
    }
}
