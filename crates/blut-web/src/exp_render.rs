// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The HTML fragments of the experiment pages (EX-web, ADR 0093 v1): pure
//! functions from the `blut::exp::view` structs to markup. No I/O and no
//! clock; every value was read by the engine's view.
//!
//! - Every string from a view goes through [`esc`] once, where it is written
//!   into the markup: hypotheses, reasons, metric names and tracker ids are
//!   free text.
//! - A tracker link becomes an `<a>` only for an `http` or `https` URL
//!   ([`safe_href`]), with `rel="noopener noreferrer"`; any other URL, such
//!   as `javascript:`, is dropped and its text shown.
//! - The cells of the list, the runs table and the verdicts are
//!   `blut::exp::render`'s, as `blut exp board` prints them (a value that is
//!   not known is `-` there). The scorecard diff shows `—` for a missing
//!   value.
//! - SVG coordinates are numbers formatted here; no text from a view is
//!   written into an attribute of the drawing.

use std::fmt::Write as _;

use blut::exp::render;
use blut_types::experiment::view::{
    ChampionChangeRow, CurveSeries, CurveSet, CurveSide, DiffRow, ExpBoard, ExpList,
    RECONCILE_HINT, ScorecardDiff, TrackerLink, VerdictHistory,
};
use blut_types::experiment::{ChangeCause, Direction, MetricRole};
use serde::Serialize;

/// What the scorecard diff shows for a value that is not known.
const MISSING: &str = "\u{2014}";

/// The width and height of a curve drawing (its `viewBox`).
const SVG_W: f64 = 720.0;
const SVG_H: f64 = 300.0;
/// The plot area's left, right and bottom edges; its top follows the legend.
const PLOT_LEFT: f64 = 64.0;
const PLOT_RIGHT: f64 = 704.0;
const PLOT_BOTTOM: f64 = 268.0;
/// The legend: rows of [`LEGEND_COLS`] entries, at most [`LEGEND_ROWS`] rows.
const LEGEND_TOP: f64 = 26.0;
const LEGEND_ROW: f64 = 14.0;
const LEGEND_COLS: usize = 3;
const LEGEND_ROWS: usize = 3;
const LEGEND_SLOT: f64 = 213.0;
/// The longest legend label, in characters.
const LEGEND_LABEL: usize = 24;
/// The champion's curves: dashed gray.
const CHAMPION_STROKE: &str = "#90a4ae";
/// The challenger's seeds, one colour each, in turn.
const PALETTE: [&str; 8] = [
    "#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac", "#f06292",
];
const TEXT_FILL: &str = "#cfd8dc";
const FRAME_STROKE: &str = "#37474f";

// ── text ────────────────────────────────────────────────────────────

/// `text` for HTML and SVG, in an element or in a quoted attribute.
pub(crate) fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// `url` when it is an absolute `http` or `https` URL with no whitespace or
/// control character in it; else `None`.
pub(crate) fn safe_href(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    let web = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
    let clean = !url.chars().any(|c| c.is_whitespace() || c.is_control());
    (web && clean && !rest.is_empty()).then_some(url)
}

/// `text` as a URL query value: unreserved bytes as they are, every other
/// byte percent-encoded.
fn query_value(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// The page of experiment `exp` (and of one of its arms), as the shell's
/// own link: `/exp?e=…&tenant=…&arm=…`. Not yet escaped.
fn page_href(exp: &str, tenant: &str, arm: Option<&str>) -> String {
    let mut href = format!("/exp?e={}", query_value(exp));
    if !tenant.is_empty() {
        let _ = write!(href, "&tenant={}", query_value(tenant));
    }
    if let Some(arm) = arm {
        let _ = write!(href, "&arm={}", query_value(arm));
    }
    href
}

/// A link the shell follows without reloading (the token stays in memory).
fn nav_link(href: &str, text: &str) -> String {
    format!("<a data-nav href=\"{}\">{}</a>", esc(href), esc(text))
}

/// The snake_case name of a unit variant, as in the JSON form.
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

/// A metric value as `blut exp` prints one: whole numbers bare, others to at
/// most 4 decimals.
fn number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let text = format!("{v:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Unix seconds as UTC, as `blut exp` prints them: `2026-12-01 10:00:00Z`.
fn utc(secs: i64) -> String {
    // Years 0 to 9999, the range the CLI's formatter prints.
    if !(-62_167_219_200..=253_402_300_799).contains(&secs) {
        return format!("@{secs}");
    }
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Days to a civil date (H. Hinnant's algorithm), from 0000-03-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

/// A table head of `columns`.
fn thead(columns: &[&str]) -> String {
    let mut out = String::from("<thead><tr>");
    for column in columns {
        let _ = write!(out, "<th>{}</th>", esc(column));
    }
    out.push_str("</tr></thead>\n");
    out
}

/// A table cell of `text`, with an optional class.
fn td(text: &str, class: Option<&str>) -> String {
    match class {
        Some(class) => format!("<td class=\"{}\">{}</td>", esc(class), esc(text)),
        None => format!("<td>{}</td>", esc(text)),
    }
}

// ── the list ────────────────────────────────────────────────────────

/// `GET /api/exp?format=html`: every experiment, each linked to its page.
pub(crate) fn list_html(list: &ExpList) -> String {
    let mut out = String::from("<section class=\"exp-list\">\n<h2>experiments</h2>\n");
    if list.experiments.is_empty() {
        out.push_str("<p class=\"empty\">no experiments</p>\n");
    } else {
        out.push_str("<table class=\"list\">\n");
        out.push_str(&thead(&render::LIST_COLUMNS));
        out.push_str("<tbody>\n");
        for summary in &list.experiments {
            let cells = render::list_row(summary);
            let href = page_href(&summary.experiment, &summary.tenant, None);
            let _ = write!(out, "<tr><td>{}</td>", nav_link(&href, &cells[0]));
            for cell in &cells[1..] {
                out.push_str(&td(cell, None));
            }
            out.push_str("</tr>\n");
        }
        out.push_str("</tbody>\n</table>\n");
    }
    if list.withheld_restricted > 0 {
        let _ = writeln!(
            out,
            "<p class=\"note\">{} experiments of restricted tenants withheld</p>",
            list.withheld_restricted
        );
    }
    if let Some(note) = ledger_note(list.ledger_malformed, list.ledger_unknown) {
        let _ = writeln!(out, "<p class=\"warn\">ledger: {}</p>", esc(&note));
    }
    out.push_str("</section>\n");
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

// ── the board and its runs ──────────────────────────────────────────

/// One line of the board's summary: its label (empty: it continues the line
/// above), its text, and whether it warns.
struct Line {
    label: &'static str,
    text: String,
    warn: bool,
}

fn line(label: &'static str, text: impl Into<String>) -> Line {
    Line {
        label,
        text: text.into(),
        warn: false,
    }
}

fn warning(label: &'static str, text: impl Into<String>) -> Line {
    Line {
        label,
        text: text.into(),
        warn: true,
    }
}

/// The lines above the runs: the experiment, its champion, policy and
/// budget, and what could not be read.
fn summary(board: &ExpBoard) -> Vec<Line> {
    let e = &board.experiment;
    let mut out = vec![
        line("tenant", e.tenant.clone()),
        line(
            "model",
            format!("{}, trained by recipe {}", e.model, e.recipe),
        ),
    ];
    match &e.champion {
        None => out.push(line("champion", "none")),
        Some(c) => {
            let mut text = render::champion_cell(Some(c));
            if let Some(arm) = &c.arm {
                let _ = write!(text, ", arm {arm}");
            }
            if let Some(seed) = c.seed {
                let _ = write!(text, " seed {seed}");
            }
            if let Some(since) = c.since_unix {
                let _ = write!(text, ", since {}", utc(since));
            }
            if let Some(suite) = &c.suite_hash {
                let _ = write!(text, ", suite {}", short(suite));
            }
            if let Some(cause) = &c.cause {
                let _ = write!(text, " ({})", word(cause));
            }
            out.push(line("champion", text));
            if c.external {
                out.push(warning(
                    "",
                    "moved outside blut exp: rescore it or roll it back before submitting",
                ));
            }
            if !c.consistent {
                let pointer = c.pointer.as_deref().map(short);
                out.push(warning(
                    "",
                    format!(
                        "the registry points at {}: run `{RECONCILE_HINT}`",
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
    out.push(line("policy", policy));
    for p in &board.policy {
        let mut text = format!("{} {} {}", p.metric, word(&p.role), word(&p.direction));
        let unit = p.unit.as_deref().unwrap_or("");
        if let Some(effect) = p.min_effect {
            let _ = write!(text, ", min effect {}{unit}", number(effect));
        }
        if let Some(margin) = p.margin {
            let _ = write!(text, ", margin {}{unit}", number(margin));
        }
        out.push(line("", text));
    }
    let b = &board.budget;
    let elapsed = blut::queue::render::elapsed;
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
        let _ = write!(budget, "; money limit ${:.2}", micros as f64 / 1e6);
    }
    out.push(line("budget", budget));
    if let Some(error) = &board.queue_error {
        out.push(warning(
            "queue",
            format!("unreadable, running trials show unknown: {error}"),
        ));
    }
    if let Some(note) = ledger_note(board.ledger_malformed, board.ledger_unknown) {
        out.push(warning("ledger", note));
    }
    out
}

/// `GET /api/exp/{exp}?format=html`: the experiment's summary, then its
/// runs table.
pub(crate) fn board_html(board: &ExpBoard) -> String {
    let e = &board.experiment;
    let mut out = String::from("<section class=\"board\">\n");
    let href = page_href(&e.experiment, &e.tenant, None);
    let _ = writeln!(
        out,
        "<h2>experiment {}</h2>",
        nav_link(&href, &e.experiment)
    );
    out.push_str("<dl>\n");
    for l in summary(board) {
        let class = if l.warn { " class=\"warn\"" } else { "" };
        let _ = writeln!(
            out,
            "<dt>{}</dt><dd{class}>{}</dd>",
            esc(l.label),
            esc(&l.text)
        );
    }
    out.push_str("</dl>\n");
    out.push_str(&runs_html(board));
    out.push_str("</section>\n");
    out
}

/// `GET /api/exp/{exp}/runs?format=html`: each arm's row, then one per
/// trial, in the columns of `blut exp board` and a last one of tracker
/// links. A held trial names its holds (`capacity`, `presence.cpu`, …).
pub(crate) fn runs_html(board: &ExpBoard) -> String {
    if board.arms.is_empty() {
        return "<p class=\"empty\">no arms yet</p>\n".to_string();
    }
    let e = &board.experiment;
    let mut columns: Vec<&str> = render::COLUMNS.to_vec();
    columns.push("LINKS");
    let mut out = String::from("<table class=\"runs\">\n");
    out.push_str(&thead(&columns));
    out.push_str("<tbody>\n");
    for arm in &board.arms {
        let cells = render::arm_row(arm);
        let href = page_href(&e.experiment, &e.tenant, Some(&arm.arm));
        let stale = arm.verdict.as_ref().is_some_and(|v| v.stale);
        let _ = write!(
            out,
            "<tr class=\"arm {}\"><td>{}</td>",
            esc(arm.state.as_str()),
            nav_link(&href, &cells[0])
        );
        for (i, cell) in cells.iter().enumerate().skip(1) {
            let class = match i {
                2 if stale => Some("verdict stale"),
                2 => Some("verdict"),
                6 => Some("note"),
                _ => None,
            };
            out.push_str(&td(cell, class));
        }
        out.push_str("<td></td></tr>\n");
        for trial in &arm.trials {
            let cells = render::trial_row(arm.revision, trial);
            let _ = write!(out, "<tr class=\"trial {}\">", esc(trial.state.as_str()));
            for (i, cell) in cells.iter().enumerate() {
                let class = match i {
                    4 if !trial.held_by.is_empty() => Some("held"),
                    6 => Some("note"),
                    _ => None,
                };
                out.push_str(&td(cell, class));
            }
            let _ = writeln!(out, "<td>{}</td></tr>", tracker_links(&trial.tracker_links));
        }
    }
    out.push_str("</tbody>\n</table>\n");
    out
}

/// A trial's tracker links: an `<a>` for an http(s) URL, else the text.
fn tracker_links(links: &[TrackerLink]) -> String {
    links
        .iter()
        .map(|link| {
            let text = esc(&format!("{} {}", link.sink, link.external_id));
            match link.url.as_deref().and_then(safe_href) {
                Some(url) => format!(
                    "<a href=\"{}\" rel=\"noopener noreferrer\" target=\"_blank\">{text}</a>",
                    esc(url)
                ),
                None => text,
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

// ── curves ──────────────────────────────────────────────────────────

/// `GET /api/exp/{exp}/arms/{arm}/curves?format=html`: one drawing per
/// metric, the champion's trials dashed gray and each seed of the arm in a
/// colour of its own.
pub(crate) fn curves_html(set: &CurveSet) -> String {
    if set.series.is_empty() {
        return format!(
            "<p class=\"empty\">no curves for {} of {} yet</p>\n",
            esc(&set.arm),
            esc(&set.experiment)
        );
    }
    let mut out = String::new();
    for metric in &set.metrics {
        let series: Vec<&CurveSeries> = set.series.iter().filter(|s| &s.metric == metric).collect();
        if series.is_empty() {
            let _ = writeln!(out, "<p class=\"empty\">no {} points yet</p>", esc(metric));
        } else {
            out.push_str(&curve_svg(set, metric, &series));
        }
    }
    out
}

/// A coordinate, to a tenth.
fn coord(v: f64) -> String {
    format!("{v:.1}")
}

/// One legend entry: its label and how its curves are drawn.
struct Key {
    label: String,
    stroke: &'static str,
    dashed: bool,
}

/// `text` cut to `max` characters, the last one an ellipsis.
fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max - 1).collect();
        out.push('\u{2026}');
        out
    }
}

/// The drawing of `metric`: `series` are its curves, in the view's order.
fn curve_svg(set: &CurveSet, metric: &str, series: &[&CurveSeries]) -> String {
    // How each curve is drawn, and the legend.
    let mut keys: Vec<Key> = Vec::new();
    if series.iter().any(|s| s.side == CurveSide::Champion) {
        let arm = set.champion_arm.as_deref().unwrap_or("champion");
        keys.push(Key {
            label: format!("champion ({arm})"),
            stroke: CHAMPION_STROKE,
            dashed: true,
        });
    }
    let mut styles: Vec<(&'static str, bool)> = Vec::with_capacity(series.len());
    let mut colour = 0;
    for s in series {
        if s.side == CurveSide::Champion {
            styles.push((CHAMPION_STROKE, true));
        } else {
            let stroke = PALETTE[colour % PALETTE.len()];
            colour += 1;
            styles.push((stroke, false));
            let live = if s.live { " live" } else { "" };
            keys.push(Key {
                label: format!("{} s{}{live}", s.arm, s.seed),
                stroke,
                dashed: false,
            });
        }
    }
    let room = LEGEND_COLS * LEGEND_ROWS;
    if keys.len() > room {
        let more = keys.len() - (room - 1);
        keys.truncate(room - 1);
        keys.push(Key {
            label: format!("+{more} more"),
            stroke: TEXT_FILL,
            dashed: false,
        });
    }
    let rows = keys.len().div_ceil(LEGEND_COLS).max(1);
    let plot_top = LEGEND_TOP + rows as f64 * LEGEND_ROW + 8.0;

    // The ranges every curve shares.
    let points = series.iter().flat_map(|s| s.points.iter());
    let (mut step_lo, mut step_hi) = (i64::MAX, i64::MIN);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points {
        step_lo = step_lo.min(p.step);
        step_hi = step_hi.max(p.step);
        lo = lo.min(p.value);
        hi = hi.max(p.value);
    }
    let x_of = |step: i64| {
        if step_hi > step_lo {
            PLOT_LEFT
                + (step as f64 - step_lo as f64) / (step_hi as f64 - step_lo as f64)
                    * (PLOT_RIGHT - PLOT_LEFT)
        } else {
            (PLOT_LEFT + PLOT_RIGHT) / 2.0
        }
    };
    let y_of = |value: f64| {
        if hi > lo {
            PLOT_BOTTOM - (value - lo) / (hi - lo) * (PLOT_BOTTOM - plot_top)
        } else {
            (PLOT_BOTTOM + plot_top) / 2.0
        }
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" class=\"curves\" viewBox=\"0 0 {} {}\" \
         width=\"100%\" role=\"img\" font-family=\"monospace\" font-size=\"11\">",
        SVG_W, SVG_H
    );
    let _ = writeln!(
        out,
        "<title>{} of {} and the champion</title>",
        esc(metric),
        esc(&set.arm)
    );
    let _ = writeln!(
        out,
        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"{FRAME_STROKE}\"/>",
        coord(PLOT_LEFT),
        coord(plot_top),
        coord(PLOT_RIGHT - PLOT_LEFT),
        coord(PLOT_BOTTOM - plot_top)
    );
    let _ = writeln!(out, "<g fill=\"{TEXT_FILL}\">");
    let _ = writeln!(
        out,
        "<text x=\"8\" y=\"16\">{}: {}</text>",
        esc(metric),
        esc(&set.arm)
    );
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
        coord(PLOT_LEFT - 4.0),
        coord(plot_top + 4.0),
        esc(&number(hi))
    );
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>",
        coord(PLOT_LEFT - 4.0),
        coord(PLOT_BOTTOM),
        esc(&number(lo))
    );
    let axis = PLOT_BOTTOM + 18.0;
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\">{step_lo}</text>",
        coord(PLOT_LEFT),
        coord(axis)
    );
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">step</text>",
        coord((PLOT_LEFT + PLOT_RIGHT) / 2.0),
        coord(axis)
    );
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{step_hi}</text>",
        coord(PLOT_RIGHT),
        coord(axis)
    );
    for (i, key) in keys.iter().enumerate() {
        let x = PLOT_LEFT + (i % LEGEND_COLS) as f64 * LEGEND_SLOT;
        let y = LEGEND_TOP + (i / LEGEND_COLS) as f64 * LEGEND_ROW;
        let dash = if key.dashed {
            " stroke-dasharray=\"6 4\""
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"2\"{dash}/>\
             <text x=\"{}\" y=\"{}\">{}</text>",
            coord(x),
            coord(y),
            coord(x + 20.0),
            coord(y),
            key.stroke,
            coord(x + 24.0),
            coord(y + 4.0),
            esc(&clip(&key.label, LEGEND_LABEL))
        );
    }
    out.push_str("</g>\n");
    // The champion's curves first, under the arm's.
    let order = (0..series.len())
        .filter(|&i| series[i].side == CurveSide::Champion)
        .chain((0..series.len()).filter(|&i| series[i].side != CurveSide::Champion));
    for i in order {
        let s = series[i];
        let (stroke, dashed) = styles[i];
        let tip = esc(&series_tip(s));
        let dash = if dashed {
            " stroke-dasharray=\"6 4\""
        } else {
            ""
        };
        if let [only] = s.points.as_slice() {
            let _ = writeln!(
                out,
                "<circle cx=\"{}\" cy=\"{}\" r=\"2.5\" fill=\"{stroke}\"><title>{tip}</title></circle>",
                coord(x_of(only.step)),
                coord(y_of(only.value))
            );
            continue;
        }
        let points: Vec<String> = s
            .points
            .iter()
            .map(|p| format!("{},{}", coord(x_of(p.step)), coord(y_of(p.value))))
            .collect();
        let _ = writeln!(
            out,
            "<polyline fill=\"none\" stroke=\"{stroke}\" stroke-width=\"1.5\"{dash} points=\"{}\">\
             <title>{tip}</title></polyline>",
            points.join(" ")
        );
    }
    out.push_str("</svg>\n");
    out
}

/// A curve's tooltip: whose it is, how many points, and its last one.
fn series_tip(s: &CurveSeries) -> String {
    let side = match s.side {
        CurveSide::Champion => "champion",
        _ => "challenger",
    };
    let mut tip = format!(
        "{} seed {} ({side}), {}: {} of {} points",
        s.arm,
        s.seed,
        s.metric,
        s.points.len(),
        s.total_points
    );
    if let Some(last) = s.points.last() {
        let _ = write!(tip, ", last {} at step {}", number(last.value), last.step);
    }
    let _ = write!(tip, ", job {}", s.job_id);
    if s.live {
        tip.push_str(", live");
    }
    tip
}

// ── the scorecard diff ──────────────────────────────────────────────

/// The order the scorecard diff groups metrics in.
fn role_rank(role: Option<MetricRole>) -> u8 {
    match role {
        Some(MetricRole::Target) => 0,
        Some(MetricRole::Guardrail) => 1,
        Some(MetricRole::Cost) => 2,
        Some(MetricRole::Info) => 3,
        _ => 4,
    }
}

/// How a row's delta reads in its metric's direction: `better`, `worse`,
/// `same`, or `none` (no delta, or no direction). Only the sign of the
/// recorded values: the verdict is what decides.
fn delta_class(row: &DiffRow) -> &'static str {
    match (row.delta, row.direction) {
        (Some(0.0), _) => "same",
        (Some(d), Some(Direction::Maximize)) if d > 0.0 => "better",
        (Some(d), Some(Direction::Minimize)) if d < 0.0 => "better",
        (Some(_), Some(_)) => "worse",
        _ => "none",
    }
}

fn value_cell(value: Option<f64>, unit: Option<&str>) -> String {
    match value {
        Some(v) => format!("{}{}", number(v), unit.unwrap_or("")),
        None => MISSING.to_string(),
    }
}

fn delta_cell(delta: Option<f64>, unit: Option<&str>) -> String {
    match delta {
        Some(d) if d > 0.0 => format!("+{}{}", number(d), unit.unwrap_or("")),
        Some(d) => format!("{}{}", number(d), unit.unwrap_or("")),
        None => MISSING.to_string(),
    }
}

/// `GET /api/exp/{exp}/arms/{arm}/scorecard?format=html`: the arm's
/// scorecard beside the champion's, target metrics first, then guardrails,
/// cost and info; a NOT COMPARABLE banner names what differs.
pub(crate) fn scorecard_html(diff: &ScorecardDiff) -> String {
    let mut out = String::from("<section class=\"scorecard\">\n");
    let _ = writeln!(
        out,
        "<h3>scorecard of {} against the champion</h3>",
        esc(&diff.arm)
    );
    if !diff.comparable {
        out.push_str("<div class=\"banner\">NOT COMPARABLE<ul>\n");
        if diff.champion_scorecard.is_none() {
            out.push_str("<li>the champion has no scorecard</li>\n");
        }
        if diff.challenger_scorecard.is_none() {
            out.push_str("<li>this arm has no scorecard of its first seed</li>\n");
        }
        for m in &diff.mismatches {
            let _ = writeln!(
                out,
                "<li>{}: champion {}, challenger {}</li>",
                esc(&m.key),
                esc(m.champion.as_deref().unwrap_or(MISSING)),
                esc(m.challenger.as_deref().unwrap_or(MISSING))
            );
        }
        out.push_str("</ul></div>\n");
    }
    let side = |model: Option<&str>, card: Option<&str>| {
        format!(
            "{} (scorecard {})",
            model.map(short).as_deref().unwrap_or(MISSING),
            card.map(short).as_deref().unwrap_or(MISSING)
        )
    };
    let _ = writeln!(
        out,
        "<p>champion {}; challenger {}</p>",
        esc(&side(
            diff.champion_model.as_deref(),
            diff.champion_scorecard.as_deref()
        )),
        esc(&side(
            diff.challenger_model.as_deref(),
            diff.challenger_scorecard.as_deref()
        ))
    );
    if diff.rows.is_empty() {
        out.push_str("<p class=\"empty\">no metrics</p>\n</section>\n");
        return out;
    }
    let mut rows: Vec<&DiffRow> = diff.rows.iter().collect();
    rows.sort_by_key(|r| role_rank(r.role));
    out.push_str("<table class=\"diff\">\n");
    out.push_str(&thead(&["METRIC", "CHAMPION", "CHALLENGER", "DELTA"]));
    out.push_str("<tbody>\n");
    let mut group = None;
    for row in rows {
        let rank = role_rank(row.role);
        if group != Some(rank) {
            group = Some(rank);
            let name = row.role.map(|r| word(&r)).unwrap_or_else(|| "other".into());
            let _ = writeln!(
                out,
                "<tr class=\"group\"><th colspan=\"4\">{}</th></tr>",
                esc(&name)
            );
        }
        let unit = row.unit.as_deref();
        let _ = writeln!(
            out,
            "<tr class=\"{}\">{}{}{}{}</tr>",
            delta_class(row),
            td(&row.metric, None),
            td(&value_cell(row.champion, unit), None),
            td(&value_cell(row.challenger, unit), None),
            td(&delta_cell(row.delta, unit), Some("delta"))
        );
    }
    out.push_str("</tbody>\n</table>\n</section>\n");
    out
}

// ── the verdict history ─────────────────────────────────────────────

/// One line of the verdict history: a verdict (its index) or a move.
enum Event<'a> {
    Verdict(usize),
    Move(&'a ChampionChangeRow),
}

/// `GET /api/exp/{exp}/verdicts?format=html`: newest first, the verdicts
/// and the champion's moves interleaved. A verdict the champion moved past
/// is marked stale; a move made outside `blut exp` is marked external.
pub(crate) fn verdicts_html(history: &VerdictHistory) -> String {
    let mut out = String::from("<section class=\"verdicts\">\n<h3>verdicts</h3>\n");
    if history.verdicts.is_empty() && history.champion_changes.is_empty() {
        out.push_str("<p class=\"empty\">no verdicts or champion moves yet</p>\n</section>\n");
        return out;
    }
    // Oldest first, a verdict before a move of the same second (the move
    // follows the verdict it rests on); then reversed.
    let mut events = Vec::new();
    let (mut v, mut m) = (0, 0);
    while v < history.verdicts.len() || m < history.champion_changes.len() {
        let verdict_at = history.verdicts.get(v).map(|e| e.verdict.at_unix);
        let move_at = history.champion_changes.get(m).map(|c| c.at_unix);
        match (verdict_at, move_at) {
            (Some(a), Some(b)) if a <= b => {
                events.push(Event::Verdict(v));
                v += 1;
            }
            (Some(_), None) => {
                events.push(Event::Verdict(v));
                v += 1;
            }
            _ => {
                events.push(Event::Move(&history.champion_changes[m]));
                m += 1;
            }
        }
    }
    let cells = render::verdict_rows(history);
    out.push_str("<table class=\"history\">\n");
    out.push_str(&thead(&[
        "AT", "EVENT", "ARM", "RESULT", "LEVEL", "LOOK", "ACTION", "NOTE",
    ]));
    out.push_str("<tbody>\n");
    for event in events.iter().rev() {
        match *event {
            Event::Verdict(i) => {
                let entry = &history.verdicts[i];
                let row = &cells[i];
                let class = if entry.verdict.stale {
                    "verdict stale"
                } else {
                    "verdict"
                };
                let note = format!("{} (by {})", entry.headline.line, entry.by);
                let _ = writeln!(
                    out,
                    "<tr class=\"{class}\">{}{}{}{}{}{}{}{}</tr>",
                    td(&row[0], None),
                    td("verdict", None),
                    td(&row[1], None),
                    td(&row[2], Some("result")),
                    td(&row[3], None),
                    td(&row[4], None),
                    td(&row[5], None),
                    td(&note, Some("note"))
                );
            }
            Event::Move(change) => {
                let mut class = String::from("move");
                let mut result = word(&change.cause);
                if change.external {
                    class.push_str(" external");
                    if change.cause != ChangeCause::External {
                        result.push_str(", external");
                    }
                }
                if change.cause == ChangeCause::Rollback {
                    class.push_str(" rollback");
                }
                let mut note = format!(
                    "{} to {}",
                    change.from.as_deref().map(short).as_deref().unwrap_or("-"),
                    short(&change.to)
                );
                if let Some(verdict) = &change.verdict_id {
                    let _ = write!(note, ", on verdict {}", short(verdict));
                }
                let _ = writeln!(
                    out,
                    "<tr class=\"{class}\">{}{}{}{}{}{}{}{}</tr>",
                    td(&utc(change.at_unix), None),
                    td("champion", None),
                    td(change.arm.as_deref().unwrap_or("-"), None),
                    td(&result, Some("result")),
                    td("-", None),
                    td("-", None),
                    td("-", None),
                    td(&note, Some("note"))
                );
            }
        }
    }
    out.push_str("</tbody>\n</table>\n</section>\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::experiment::view::{
        ArmRow, ArmStatus, BudgetView, ChampionView, CurvePoint, CurveSource, ExpSummary,
        HeadlineMetric, PolicyRow, TrialRow, TrialState, VerdictBrief, VerdictEntry,
    };
    use blut_types::experiment::{
        Decision, Headline, HeadlineWord, Mismatch, StatsLevel, VerdictAction,
    };

    const HOSTILE: &str = "<script>alert(1)</script>\" onerror=\"alert(2)";

    /// No markup of `HOSTILE` survives in `html`.
    fn assert_inert(html: &str) {
        assert!(!html.contains("<script"), "{html}");
        assert!(!html.contains("\" onerror="), "{html}");
        assert!(!html.contains("javascript:"), "{html}");
        assert!(html.contains("&lt;script&gt;"), "{html}");
        assert!(html.contains("&quot; onerror=&quot;"), "{html}");
    }

    #[test]
    fn esc_covers_markup_and_both_quotes() {
        assert_eq!(
            esc("<a href=\"x\" title='y'>&</a>"),
            "&lt;a href=&quot;x&quot; title=&#39;y&#39;&gt;&amp;&lt;/a&gt;"
        );
        assert_eq!(esc("plain-name_1"), "plain-name_1");
    }

    #[test]
    fn only_http_and_https_links_survive() {
        for good in [
            "https://mlflow.example.org/#/runs/17",
            "http://localhost:5000/x",
            "HTTPS://Example.org/a?b=1&c=2",
        ] {
            assert_eq!(safe_href(good), Some(good));
        }
        for bad in [
            "javascript:alert(1)",
            "JavaScript://%0Aalert(1)",
            "data:text/html,<script>",
            "vbscript:x",
            " https://lead.example",
            "https://tab\t.example",
            "https://",
            "/relative/path",
            "mlflow://run/17",
        ] {
            assert_eq!(safe_href(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn times_and_numbers_print_as_the_cli_prints_them() {
        assert_eq!(utc(1_796_119_200), "2026-12-01 10:00:00Z");
        assert_eq!(utc(0), "1970-01-01 00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29 00:00:00Z");
        assert_eq!(utc(-1), "1969-12-31 23:59:59Z");
        assert_eq!(utc(i64::MAX), format!("@{}", i64::MAX));
        assert_eq!(number(3.0), "3");
        assert_eq!(number(0.912_34), "0.9123");
        // The same instant through the CLI's own formatter.
        let brief = VerdictBrief::new(
            "v",
            "a",
            1_796_120_210,
            StatsLevel::Checkpoint,
            Decision::Promote,
            VerdictAction::None,
            1,
            HeadlineWord::Win,
            "WIN",
        );
        let history = VerdictHistory::new(
            "e",
            vec![VerdictEntry::new(brief, headline_of("x"), "c", "b")],
            vec![],
        );
        assert_eq!(render::verdict_rows(&history)[0][0], utc(1_796_120_210));
    }

    #[test]
    fn query_values_are_percent_encoded_and_links_escaped() {
        assert_eq!(query_value("a b&c=d/é"), "a%20b%26c%3Dd%2F%C3%A9");
        let href = page_href("digits", "lab/vision", Some("conv"));
        assert_eq!(href, "/exp?e=digits&tenant=lab%2Fvision&arm=conv");
        assert_eq!(
            nav_link(&href, "conv"),
            "<a data-nav href=\"/exp?e=digits&amp;tenant=lab%2Fvision&amp;arm=conv\">conv</a>"
        );
    }

    fn headline_of(line: &str) -> Headline {
        serde_json::from_value(serde_json::json!({"word": "win", "line": line})).unwrap()
    }

    fn hostile_board() -> ExpBoard {
        let link = TrackerLink::new(HOSTILE, "mlflow", "run-1")
            .with_url("javascript:alert(1)".to_string());
        let good = TrackerLink::new("lab", "mlflow", "run-2")
            .with_url("https://ok.example/run?a=1&b=\"2\"".to_string());
        let trial = TrialRow::new("e.conv.s0", 0, 0, TrialState::Held)
            .with_held_by(vec!["presence.cpu".to_string(), HOSTILE.to_string()])
            .with_phase(HOSTILE.to_string())
            .with_headline(HeadlineMetric::new(HOSTILE, Some(0.5)))
            .with_tracker_links(vec![link, good]);
        let arm = ArmRow::new("conv", 1, HOSTILE, "@champion", "fp", ArmStatus::Queued)
            .with_reason(HOSTILE.to_string())
            .with_trials(vec![trial]);
        let summary = ExpSummary::new("digits", HOSTILE, HOSTILE, HOSTILE, 1).with_champion(
            ChampionView::new(false)
                .with_pointer(HOSTILE.to_string())
                .with_arm(HOSTILE.to_string())
                .with_external(true),
        );
        let policy = PolicyRow::new(HOSTILE, MetricRole::Target, Direction::Maximize)
            .with_unit(HOSTILE.to_string());
        ExpBoard::new(1, summary, BudgetView::new())
            .with_policy(vec![policy])
            .with_arms(vec![arm])
            .with_queue_error(HOSTILE.to_string())
    }

    #[test]
    fn the_board_and_runs_escape_every_string_and_drop_javascript_links() {
        let board = hostile_board();
        for html in [board_html(&board), runs_html(&board)] {
            assert_inert(&html);
            assert!(
                html.contains(
                    "<a href=\"https://ok.example/run?a=1&amp;b=&quot;2&quot;\" \
                     rel=\"noopener noreferrer\" target=\"_blank\">lab run-2</a>"
                ),
                "{html}"
            );
            assert_eq!(html.matches("<a href=").count(), 1, "one external link");
            assert!(html.contains("presence.cpu"), "holds by name: {html}");
        }
        let list = ExpList::new(vec![board.experiment.clone()]);
        assert_inert(&list_html(&list));
    }

    #[test]
    fn curves_escape_metric_and_arm_names() {
        let points = vec![CurvePoint::new(0, 2.0), CurvePoint::new(100, 1.5)];
        let series = CurveSeries::new(
            HOSTILE,
            CurveSide::Challenger,
            "t",
            0,
            "job",
            0,
            HOSTILE,
            CurveSource::StatusLog,
            points,
        );
        let set = CurveSet::new("digits", HOSTILE, vec![HOSTILE.to_string()], vec![series])
            .with_champion_arm(HOSTILE.to_string());
        let svg = curves_html(&set);
        assert_inert(&svg);
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("viewBox=\"0 0 720 300\" width=\"100%\""));
        assert!(svg.contains("points=\"64.0,48.0 704.0,268.0\""), "{svg}");
        let empty = CurveSet::new(HOSTILE, HOSTILE, vec![], vec![]);
        assert_inert(&curves_html(&empty));
    }

    #[test]
    fn a_curve_of_one_point_is_a_dot_and_extra_seeds_fold_into_the_legend() {
        let series: Vec<CurveSeries> = (0..12u64)
            .map(|seed| {
                CurveSeries::new(
                    "conv",
                    CurveSide::Challenger,
                    format!("e.conv.s{seed}"),
                    seed,
                    "job",
                    0,
                    "loss",
                    CurveSource::Lineage,
                    vec![CurvePoint::new(5, 1.0)],
                )
            })
            .collect();
        let set = CurveSet::new("e", "conv", vec!["loss".to_string()], series);
        let svg = curves_html(&set);
        assert_eq!(svg.matches("<circle").count(), 12);
        assert!(svg.contains("+4 more"), "{svg}");
        assert!(!svg.contains("<polyline"));
    }

    #[test]
    fn the_scorecard_diff_groups_roles_and_bans_uncomparable_results() {
        let rows = vec![
            DiffRow::new("speed", Some(1.0), Some(2.0)),
            DiffRow::new("latency", Some(14.0), Some(12.5))
                .with_role(MetricRole::Guardrail)
                .with_direction(Direction::Minimize)
                .with_unit("ms".to_string()),
            DiffRow::new(HOSTILE, Some(0.875), None)
                .with_role(MetricRole::Target)
                .with_direction(Direction::Maximize),
            DiffRow::new("accuracy", Some(0.9), Some(0.85))
                .with_role(MetricRole::Target)
                .with_direction(Direction::Maximize),
        ];
        let diff = ScorecardDiff::new("e", HOSTILE, false, rows)
            .with_champion_scorecard("sha256:e0e0e0e0e0e0e0e0".to_string())
            .with_mismatches(vec![
                Mismatch::new(HOSTILE)
                    .with_champion("a".to_string())
                    .with_challenger(HOSTILE.to_string()),
            ]);
        let html = scorecard_html(&diff);
        assert_inert(&html);
        assert!(html.contains("NOT COMPARABLE"), "{html}");
        assert!(html.contains("this arm has no scorecard"), "{html}");
        let groups: Vec<&str> = html
            .match_indices("<th colspan=\"4\">")
            .map(|(i, _)| &html[i + 16..i + 16 + html[i + 16..].find('<').unwrap()])
            .collect();
        assert_eq!(groups, ["target", "guardrail", "other"]);
        assert!(
            html.contains("<td>\u{2014}</td>"),
            "a missing value: {html}"
        );
        assert!(html.contains("<tr class=\"better\"><td>latency</td><td>14ms</td><td>12.5ms</td><td class=\"delta\">-1.5ms</td></tr>"), "{html}");
        assert!(
            html.contains("<tr class=\"worse\"><td>accuracy</td>"),
            "{html}"
        );
        assert!(html.contains("<tr class=\"none\"><td>speed</td>"), "{html}");
        let fine = ScorecardDiff::new("e", "conv", true, vec![]);
        assert!(!scorecard_html(&fine).contains("NOT COMPARABLE"));
    }

    #[test]
    fn the_verdict_history_is_newest_first_with_stale_and_external_marks() {
        let brief = |id: &str, at: i64, stale: bool| {
            VerdictBrief::new(
                id,
                "conv",
                at,
                StatsLevel::Checkpoint,
                Decision::Promote,
                VerdictAction::AwaitingApproval,
                1,
                HeadlineWord::Win,
                "WIN, 1 seed",
            )
            .with_stale(stale)
        };
        let history = VerdictHistory::new(
            "e",
            vec![
                VerdictEntry::new(brief("v1", 100, true), headline_of(HOSTILE), "c0", "ana"),
                VerdictEntry::new(brief("v2", 300, false), headline_of("fine"), "c1", "ana"),
            ],
            vec![
                ChampionChangeRow::new(50, ChangeCause::External, "sha256:c0c0"),
                ChampionChangeRow::new(100, ChangeCause::Promote, "sha256:c1c1")
                    .with_from("sha256:c0c0".to_string())
                    .with_verdict_id("v1".to_string()),
                ChampionChangeRow::new(400, ChangeCause::Rollback, "sha256:c0c0"),
            ],
        );
        let html = verdicts_html(&history);
        assert_inert(&html);
        let classes: Vec<&str> = html
            .match_indices("<tr class=\"")
            .map(|(i, _)| &html[i + 11..i + 11 + html[i + 11..].find('"').unwrap()])
            .collect();
        assert_eq!(
            classes,
            [
                "move rollback",
                "verdict",
                "move",
                "verdict stale",
                "move external"
            ]
        );
        assert!(html.contains("WIN, 1 seed (stale)"), "{html}");
        assert!(
            html.contains("<td class=\"result\">external</td>"),
            "{html}"
        );
        let empty = VerdictHistory::new("e", vec![], vec![]);
        assert!(verdicts_html(&empty).contains("no verdicts"));
    }
}
