// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Drawing of the Experiments view: its three levels and the curves chart.

use super::*;

// ── drawing ─────────────────────────────────────────────────────────

/// The glyph of a trial state, and its colour: ● scored, ◐ running, ○ queued,
/// ✕ failed, ■ stopped, ? not known; `* o . x # ?` under an ASCII charset.
pub(crate) fn glyph(state: &str) -> (&'static str, Style) {
    let (unicode, ascii, style) = match state {
        "scored" => ("●", "*", theme::success()),
        "running" | "scoring" => ("◐", "o", theme::signal()),
        "paused" => ("◐", "o", theme::warning()),
        "queued" | "awaiting_approval" => ("○", ".", theme::normal()),
        "held" => ("○", ".", theme::warning()),
        "failed" | "refused" => ("✕", "x", theme::error()),
        "stopped" | "cancelled" => ("■", "#", theme::dim()),
        _ => ("?", "?", theme::normal()),
    };
    (if theme::ascii_only() { ascii } else { unicode }, style)
}

/// The colour of an arm or trial state.
fn state_style(state: &str) -> Style {
    match state {
        "promoted" | "scored" => theme::success(),
        "running" | "scoring" => theme::signal(),
        "queued" | "held" | "paused" | "awaiting_approval" => theme::warning(),
        "failed" | "refused" | "killed" | "rejected" => theme::error(),
        "stopped" | "cancelled" | "parked" | "withdrawn" | "ended" | "draft" => theme::dim(),
        _ => theme::normal(),
    }
}

/// A table cell: spans drawn side by side.
pub(super) type Cell = Vec<Span<'static>>;

fn cell(text: impl Into<String>, style: Style) -> Cell {
    vec![Span::styled(text.into(), style)]
}

fn cell_width(cell: &Cell) -> usize {
    cell.iter().map(Span::width).sum()
}

/// A header and rows, each cell padded to its column and two spaces apart,
/// the selected row marked. At most `room` rows, scrolled to the selection.
fn table(
    header: &[&str],
    rows: &[Vec<Cell>],
    selected: Option<usize>,
    room: usize,
) -> Vec<Line<'static>> {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, c) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell_width(c));
        }
    }
    let head: String = header
        .iter()
        .zip(&widths)
        .map(|(h, w)| format!("{h}{}  ", " ".repeat(w.saturating_sub(h.chars().count()))))
        .collect();
    let mut lines = vec![Line::from(vec![
        Span::raw("  "),
        Span::styled(head.trim_end().to_string(), theme::highlight()),
    ])];
    let room = room.max(1);
    let start = selected.map_or(0, |s| (s + 1).saturating_sub(room));
    let marker = if theme::ascii_only() { "> " } else { "▶ " };
    for (i, row) in rows.iter().enumerate().skip(start).take(room) {
        let is_selected = selected == Some(i);
        let mut spans = vec![Span::raw(if is_selected { marker } else { "  " })];
        for (c, w) in row.iter().zip(&widths) {
            spans.extend(c.iter().cloned());
            spans.push(Span::raw(" ".repeat(w.saturating_sub(cell_width(c)) + 2)));
        }
        let line = Line::from(spans);
        lines.push(if is_selected {
            line.style(theme::selected())
        } else {
            line
        });
    }
    lines
}

/// `area` split into a body and, below it, `bottom` rows.
fn split_bottom(area: Rect, bottom: u16) -> (Rect, Rect) {
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(bottom)])
        .split(area);
    (parts[0], parts[1])
}

fn error_line(what: &str, e: &str) -> Line<'static> {
    Line::from(Span::styled(
        format!("cannot read {what}: {e}"),
        theme::error(),
    ))
}

/// Draw the Experiments view into `area`.
pub(crate) fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let view = &app.exp;
    let title = View::Experiments.title();
    let name = view.open.as_ref().map_or("-", |(_, exp)| exp.as_str());
    let title = match view.level {
        Level::List => format!(" {title} (↑↓ select · Enter board · b back) "),
        Level::Board => {
            format!(" {title} · {name} (Enter arm · Q queue · L/G/M job views · b list) ")
        }
        Level::Detail => format!(
            " {title} · {name} · {} (m metric · s seeds/mean · ↑↓ arm · b board) ",
            view.detail.as_ref().map_or("-", |d| d.arm.as_str())
        ),
    };
    let block = Block::default()
        .title(Span::styled(title, theme::title()))
        .border_style(theme::dim())
        .borders(Borders::ALL);
    let inner = block.inner(area);
    f.render_widget(block, area);
    match view.level {
        Level::List => draw_list(f, inner, view),
        Level::Board => draw_board(f, inner, view),
        Level::Detail => draw_detail(f, inner, view),
    }
}

fn list_cells(row: &ListRow) -> Vec<Cell> {
    row.cells
        .iter()
        .enumerate()
        .map(|(col, text)| match col {
            0 => cell(text.clone(), theme::normal().add_modifier(Modifier::BOLD)),
            3 if text.contains('!') || text.ends_with(" ext") => {
                cell(text.clone(), theme::warning())
            }
            6 => {
                let style = if text.ends_with("(stale)") {
                    theme::dim()
                } else {
                    theme::normal()
                };
                cell(crate::render::truncate(text, LAST_VERDICT_MAX), style)
            }
            _ => cell(text.clone(), theme::normal()),
        })
        .collect()
}

fn draw_list(f: &mut Frame<'_>, area: Rect, view: &ExpView) {
    let detail_height = if area.height >= 12 { 4 } else { 0 };
    let (top, bottom) = split_bottom(area, detail_height);
    let mut lines = Vec::new();
    if let Some(e) = &view.list_error {
        lines.push(error_line("the experiments", e));
    }
    if view.list.rows.is_empty() {
        lines.push(Line::from(Span::styled("no experiments", theme::dim())));
    } else {
        let rows: Vec<Vec<Cell>> = view.list.rows.iter().map(list_cells).collect();
        let room = usize::from(top.height).saturating_sub(lines.len() + 1 + view.list.notes.len());
        lines.extend(table(
            &render::LIST_COLUMNS,
            &rows,
            Some(view.list_cursor),
            room,
        ));
    }
    for note in &view.list.notes {
        lines.push(Line::from(Span::styled(note.clone(), theme::dim())));
    }
    f.render_widget(Paragraph::new(lines), top);
    if detail_height == 0 {
        return;
    }
    let Some(row) = view.list.rows.get(view.list_cursor) else {
        return;
    };
    let mut lines = vec![Line::from(vec![
        Span::styled("selected: ", theme::key_label()),
        Span::styled(
            format!(
                "{} of tenant {} (Enter opens its board)",
                row.experiment, row.tenant
            ),
            theme::normal(),
        ),
    ])];
    if let Some(verdict) = &row.verdict {
        lines.push(Line::from(vec![
            Span::styled("last verdict: ", theme::key_label()),
            Span::styled(verdict.clone(), theme::normal()),
        ]));
    }
    for note in &row.champion_notes {
        lines.push(Line::from(Span::styled(note.clone(), theme::warning())));
    }
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), bottom);
}

/// The SEEDS cell: an arm's glyph per trial, or a trial's own.
fn seeds_cell(kind: &RowKind) -> Cell {
    let states: &[&'static str] = match kind {
        RowKind::Arm { seeds, .. } => seeds,
        RowKind::Trial { state, .. } => std::slice::from_ref(state),
    };
    states
        .iter()
        .map(|state| {
            let (g, style) = glyph(state);
            Span::styled(g, style)
        })
        .collect()
}

pub(super) fn board_cells(row: &BoardRow) -> Vec<Cell> {
    let (state, base) = match &row.kind {
        RowKind::Arm { state, .. } => (*state, theme::normal().add_modifier(Modifier::BOLD)),
        RowKind::Trial { state, .. } => (*state, theme::normal()),
    };
    let mut cells = vec![seeds_cell(&row.kind)];
    for (col, text) in row.cells.iter().enumerate() {
        let shown = |max: usize| crate::render::truncate(text, max);
        cells.push(match col {
            0 => cell(shown(ARM_MAX), base),
            1 => cell(
                text.clone(),
                state_style(state).add_modifier(Modifier::BOLD),
            ),
            2 => cell(shown(VERDICT_MAX), base),
            4 => cell(shown(HELD_BY_MAX), theme::warning()),
            6 => cell(shown(NOTE_MAX), theme::dim()),
            _ => cell(text.clone(), theme::normal()),
        });
    }
    cells
}

/// The glyphs and what they mean.
fn glyph_legend() -> Line<'static> {
    let mut spans = Vec::new();
    for state in ["scored", "running", "queued", "failed", "stopped"] {
        let (g, style) = glyph(state);
        spans.push(Span::styled(g, style));
        spans.push(Span::styled(format!(" {state}  "), theme::dim()));
    }
    Line::from(spans)
}

fn draw_board(f: &mut Frame<'_>, area: Rect, view: &ExpView) {
    let Some(board) = &view.board else {
        let line = match &view.board_error {
            Some(e) => error_line("the board", e),
            None => Line::from(Span::styled("reading the board…", theme::dim())),
        };
        f.render_widget(Paragraph::new(line).wrap(Wrap { trim: false }), area);
        return;
    };
    let detail_height = if area.height >= 16 { 3 } else { 0 };
    let (top, bottom) = split_bottom(area, detail_height);
    let height = usize::from(top.height);
    // A short window keeps the table and shows only the header's first line.
    let header_lines = if height >= board.header.len() + 6 {
        board.header.len()
    } else {
        board.header.len().min(1)
    };
    let mut lines: Vec<Line<'static>> = board
        .header
        .iter()
        .take(header_lines)
        .map(|line| {
            let style = if line.contains("! the registry") {
                theme::warning()
            } else {
                theme::normal()
            };
            Line::from(Span::styled(line.clone(), style))
        })
        .collect();
    if let Some(e) = &view.board_error {
        lines.push(error_line("the board again", e));
    }
    lines.push(Line::from(""));
    if board.rows.is_empty() {
        lines.push(Line::from(Span::styled(
            "no arms yet: `blut exp arm new`",
            theme::dim(),
        )));
    } else {
        let mut header = vec!["SEEDS"];
        header.extend(render::COLUMNS);
        let rows: Vec<Vec<Cell>> = board.rows.iter().map(board_cells).collect();
        // The table's header, and a blank line and the glyph legend under it.
        let room = height.saturating_sub(lines.len() + 3);
        lines.extend(table(&header, &rows, Some(view.board_cursor), room));
        lines.push(Line::from(""));
        lines.push(glyph_legend());
    }
    f.render_widget(Paragraph::new(lines), top);
    if detail_height > 0
        && let Some(row) = view.selected_row()
    {
        f.render_widget(
            Paragraph::new(selected_lines(row)).wrap(Wrap { trim: false }),
            bottom,
        );
    }
}

/// The selected board row in full: the table caps its long cells.
fn selected_lines(row: &BoardRow) -> Vec<Line<'static>> {
    match &row.kind {
        RowKind::Arm { headline, .. } => {
            let sentence = headline
                .as_deref()
                .and_then(|h| h.lines().next())
                .unwrap_or("no verdict yet")
                .to_string();
            vec![
                Line::from(vec![
                    Span::styled(format!("arm {}: ", row.arm), theme::key_label()),
                    Span::styled(sentence, theme::normal()),
                ]),
                Line::from(Span::styled(
                    format!("Enter: the verdicts and curves of {}", row.arm),
                    theme::dim(),
                )),
            ]
        }
        RowKind::Trial {
            trial_id,
            state,
            job,
            held_by,
        } => {
            let job = match job {
                Some(job) => format!(", job {job} (Q queue · L log · G DAG · M metrics)"),
                None => ", no job yet".to_string(),
            };
            let mut lines = vec![Line::from(vec![
                Span::styled(format!("trial {trial_id}: "), theme::key_label()),
                Span::styled(state.to_string(), state_style(state)),
                Span::styled(job, theme::normal()),
            ])];
            if !held_by.is_empty() {
                lines.push(Line::from(vec![
                    Span::styled("held by: ", theme::key_label()),
                    Span::styled(held_by.join(", "), theme::warning()),
                ]));
            }
            lines
        }
    }
}

fn draw_detail(f: &mut Frame<'_>, area: Rect, view: &ExpView) {
    let Some(d) = &view.detail else {
        return;
    };
    let (tenant, exp) = view
        .open
        .clone()
        .unwrap_or_else(|| ("-".to_string(), "-".to_string()));
    let verdict_height = if area.height >= 12 {
        let wanted = d.verdicts.len().max(1) + 2 + usize::from(d.verdicts_error.is_some());
        u16::try_from(wanted)
            .unwrap_or(u16::MAX)
            .min(area.height / 3)
    } else {
        0
    };
    let hint_height = if area.height >= 8 { 2 } else { 0 };
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(verdict_height),
            Constraint::Min(1),
            Constraint::Length(hint_height),
        ])
        .split(area);
    if verdict_height > 0 {
        f.render_widget(
            Paragraph::new(verdict_lines(d, usize::from(verdict_height))),
            parts[0],
        );
    }
    draw_chart(f, parts[1], d);
    if hint_height > 0 {
        let metric = d.shown_metric().unwrap_or("<metric>");
        let tenant_flag = if tenant == "default" {
            String::new()
        } else {
            format!(" --tenant {tenant}")
        };
        let lines = vec![
            Line::from(Span::styled(
                render::FOOTER
                    .replace("<exp>", &exp)
                    .replace("<arm>", &d.arm),
                theme::key_hint(),
            )),
            Line::from(Span::styled(
                format!(
                    "As text: `blut exp curves {exp} {}{tenant_flag} --metric {metric}`",
                    d.arm
                ),
                theme::dim(),
            )),
        ];
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), parts[2]);
    }
}

/// The arm's verdicts, newest last: the newest rows that fit `height`.
fn verdict_lines(d: &Detail, height: usize) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(Span::styled(
        format!("verdicts of {}", d.arm),
        theme::heading(),
    ))];
    if let Some(e) = &d.verdicts_error {
        lines.push(error_line("the verdicts", e));
    }
    if d.verdicts.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("no verdict for {} yet", d.arm),
            theme::dim(),
        )));
        return lines;
    }
    let room = height.saturating_sub(lines.len() + 1).max(1);
    let shown = &d.verdicts[d.verdicts.len().saturating_sub(room)..];
    let rows: Vec<Vec<Cell>> = shown
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(col, text)| {
                    let style = if col == 2 && text.ends_with("(stale)") {
                        theme::dim()
                    } else {
                        theme::normal()
                    };
                    cell(text.clone(), style)
                })
                .collect()
        })
        .collect();
    lines.extend(table(&render::VERDICT_COLUMNS, &rows, None, room));
    lines
}

/// One line of the chart.
pub(crate) struct Plot {
    pub(crate) name: String,
    pub(crate) style: Style,
    pub(crate) marker: Marker,
    pub(crate) points: Vec<(f64, f64)>,
}

/// The colour of a challenger's `i`th seed; the champion's seeds are dim.
fn side_style(champion: bool, i: usize) -> Style {
    if champion {
        return theme::dim();
    }
    let palette = [
        theme::signal(),
        theme::amber(),
        theme::verified(),
        theme::highlight(),
        theme::warning(),
    ];
    palette[i % palette.len()]
}

/// The lines the chart draws for `metric`: the champion's side first (under
/// the challenger's), a line per seed, or with `mean` one per side. Braille
/// points, or under an ASCII charset `.` for the champion and `*` for the
/// challenger, which the legend repeats.
pub(crate) fn plots(curves: &CurvesModel, metric: &str, mean: bool) -> Vec<Plot> {
    let ascii = theme::ascii_only();
    let mut out = Vec::new();
    for champion in [true, false] {
        let side: Vec<&Series> = curves
            .series
            .iter()
            .filter(|s| s.metric == metric && s.champion == champion)
            .collect();
        let Some(first) = side.first() else {
            continue;
        };
        let (marker, prefix) = match (ascii, champion) {
            (false, _) => (Marker::Braille, ""),
            (true, true) => (Marker::Custom('.'), ". "),
            (true, false) => (Marker::Custom('*'), "* "),
        };
        let whose = if champion { " (champion)" } else { "" };
        if mean {
            out.push(Plot {
                name: format!("{prefix}{} mean of {}{whose}", first.arm, side.len()),
                style: side_style(champion, 0),
                marker,
                points: mean_curve(&side),
            });
        } else {
            for (i, s) in side.iter().enumerate() {
                let live = if s.live { " live" } else { "" };
                out.push(Plot {
                    name: format!("{prefix}{} s{}{live}{whose}", s.arm, s.seed),
                    style: side_style(champion, i),
                    marker,
                    points: s.points.clone(),
                });
            }
        }
    }
    out
}

/// The mean of `series` at every step any of them has: each is read between
/// its own points (linearly), and only from its first step to its last.
pub(crate) fn mean_curve(series: &[&Series]) -> Vec<(f64, f64)> {
    let mut steps: Vec<f64> = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.0))
        .collect();
    steps.sort_by(f64::total_cmp);
    steps.dedup();
    steps
        .into_iter()
        .filter_map(|x| {
            let values: Vec<f64> = series
                .iter()
                .filter_map(|s| value_at(&s.points, x))
                .collect();
            (!values.is_empty()).then(|| (x, values.iter().sum::<f64>() / values.len() as f64))
        })
        .collect()
}

/// A curve's value at `x`, between its points; `None` outside them.
pub(super) fn value_at(points: &[(f64, f64)], x: f64) -> Option<f64> {
    let (first, last) = (points.first()?, points.last()?);
    if x < first.0 || x > last.0 {
        return None;
    }
    let i = points.partition_point(|p| p.0 < x);
    let hi = *points.get(i)?;
    if hi.0 == x || i == 0 {
        return Some(hi.1);
    }
    let lo = points[i - 1];
    Some(lo.1 + (hi.1 - lo.1) * (x - lo.0) / (hi.0 - lo.0))
}

/// An axis label.
fn number(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".to_string()
    } else if !(1e-3..1e6).contains(&a) {
        format!("{v:.2e}")
    } else if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        let text = format!("{v:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Bounds a little wider than `lo..hi`, and never empty.
fn padded(lo: f64, hi: f64) -> [f64; 2] {
    let span = hi - lo;
    let pad = if span > 0.0 {
        span * 0.05
    } else {
        lo.abs().max(1.0) * 0.05
    };
    [lo - pad, hi + pad]
}

fn chart_block(title: String) -> Block<'static> {
    Block::default()
        .title(Span::styled(title, theme::title()))
        .border_style(theme::dim())
        .borders(Borders::ALL)
}

fn draw_chart(f: &mut Frame<'_>, area: Rect, d: &Detail) {
    let message = |f: &mut Frame<'_>, line: Line<'static>| {
        f.render_widget(
            Paragraph::new(line)
                .block(chart_block(format!(" curves of {} ", d.arm)))
                .wrap(Wrap { trim: false }),
            area,
        );
    };
    let Some(curves) = &d.curves else {
        let line = match &d.curves_error {
            Some(e) => error_line("the curves", e),
            None => Line::from(Span::styled("reading the curves…", theme::dim())),
        };
        return message(f, line);
    };
    let Some(metric) = d.shown_metric() else {
        let text = format!(
            "no curves for {} yet: they come from the train node of each trial's train job",
            d.arm
        );
        return message(f, Line::from(Span::styled(text, theme::dim())));
    };
    let plots = plots(curves, metric, d.mean);
    let xs = || plots.iter().flat_map(|p| p.points.iter().map(|q| q.0));
    let ys = || plots.iter().flat_map(|p| p.points.iter().map(|q| q.1));
    let (Some(x_lo), Some(x_hi), Some(y_lo), Some(y_hi)) = (
        xs().min_by(f64::total_cmp),
        xs().max_by(f64::total_cmp),
        ys().min_by(f64::total_cmp),
        ys().max_by(f64::total_cmp),
    ) else {
        let text = format!("no points of {metric} for {} yet", d.arm);
        return message(f, Line::from(Span::styled(text, theme::dim())));
    };
    let at = curves
        .metrics
        .iter()
        .position(|m| m == metric)
        .map_or(1, |i| i + 1);
    let against = match &curves.champion_arm {
        Some(champion) => format!(" against champion {champion} (dim)"),
        None => String::new(),
    };
    let shown = if d.mean { "mean" } else { "seeds" };
    let title = format!(
        " {metric} ({at} of {}) · {} {shown}{against} ",
        curves.metrics.len(),
        d.arm
    );
    // Too small for axes and a legend: the curves as `blut exp curves`
    // prints them.
    if area.height < 8 || area.width < 30 {
        let lines: Vec<Line<'static>> = curves
            .summary
            .iter()
            .map(|line| Line::from(Span::styled(line.clone(), theme::normal())))
            .collect();
        f.render_widget(Paragraph::new(lines).block(chart_block(title)), area);
        return;
    }
    let x_bounds = if x_hi > x_lo {
        [x_lo, x_hi]
    } else {
        [x_lo, x_lo + 1.0]
    };
    let y_bounds = padded(y_lo, y_hi);
    let labels = |[lo, hi]: [f64; 2]| vec![number(lo), number((lo + hi) / 2.0), number(hi)];
    let datasets: Vec<Dataset<'_>> = plots
        .iter()
        .map(|p| {
            Dataset::default()
                .name(p.name.clone())
                .marker(p.marker)
                .graph_type(GraphType::Line)
                .style(p.style)
                .data(&p.points)
        })
        .collect();
    let chart = Chart::new(datasets)
        .block(chart_block(title))
        .x_axis(
            Axis::default()
                .title("step")
                .style(theme::dim())
                .bounds(x_bounds)
                .labels(labels(x_bounds)),
        )
        .y_axis(
            Axis::default()
                .style(theme::dim())
                .bounds(y_bounds)
                .labels(labels(y_bounds)),
        )
        .hidden_legend_constraints((Constraint::Percentage(50), Constraint::Percentage(90)));
    f.render_widget(chart, area);
}
