// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Queue view (#145, P145-ui): this host's queue with the columns of
//! `blut queue status`, and pause, unpause and cancel as explicit key actions
//! behind a y/N confirm.
//!
//! The data is `blut::queue::snapshot_with`, read when the view opens and on
//! every refresh tick while it is open; no other view reads it, and
//! `blut tui --check` renders a built-in sample instead ([`QueueView::sample`]).
//! Below the pools it lists the slot wrappers' outside jobs
//! (`blut::queue::outside`, the lines `blut queue status` prints under the
//! same heading): read-only, never selectable, no action reaches them.
//!
//! blut-tui links `blut` but not `blut-types`, so it cannot name
//! `QueueSnapshot`. The view model is therefore built from the snapshot's JSON
//! form (what `blut queue status --json` prints), deserialized back with its
//! type pinned by `blut::queue::render::rows`, so the cells are the CLI's own.
//!
//! Actions call the engine: `blut::pause::pause_job`, `blut::pause::unpause_job`
//! and `blut::jobs::cancel_job` (with `blut cancel`'s 10 s grace). They can
//! block (the freezer self-test, the cancel grace), so inside the cockpit's
//! runtime they run on a blocking thread and report through a channel that the
//! refresh drains.

use std::sync::mpsc;
use std::time::Duration;

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::{
    Frame,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};

use blut::queue::render;

use super::{App, View, theme};

/// The reason a pause from this view records (shown in queue views).
const PAUSE_REASON: &str = "paused from blut tui";

/// Grace before SIGKILL when cancelling: `blut cancel`'s default.
const CANCEL_GRACE: Duration = Duration::from_secs(10);

/// Widest a HELD BY, RESOURCES or NODE cell is drawn in the table. The
/// selected row's cells are shown whole under it.
const HELD_BY_MAX: usize = 56;
const RESOURCES_MAX: usize = 48;
const NODE_MAX: usize = 32;

/// One row of the view: the seven cells `blut queue status` prints, and the
/// job (and node) a key action on it targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueueRow {
    pub(crate) cells: [String; 7],
    pub(crate) job: String,
    /// `None` on a job row.
    pub(crate) node: Option<u32>,
    /// The job's state name on a job row, the node's on a node row.
    pub(crate) state: &'static str,
}

/// What the view shows: one snapshot, as rows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct QueueModel {
    /// `blut queue on <host> at <time>`; empty until the first read.
    pub(crate) heading: String,
    /// One row per job, then one per node of that job.
    pub(crate) rows: Vec<QueueRow>,
    /// One line per pool.
    pub(crate) pools: Vec<String>,
    /// The outside jobs of the slot wrappers: a heading, the column header
    /// and one line each; empty when there are none.
    pub(crate) outside: Vec<String>,
}

impl QueueModel {
    /// The model of a `QueueSnapshot` in its JSON form.
    pub(crate) fn from_json(value: serde_json::Value) -> Result<Self, String> {
        let snap = serde_json::from_value(value)
            .map_err(|e| format!("not a blut.queue/v1 snapshot: {e}"))?;
        // This call fixes the snapshot's type, which this crate cannot name.
        let cells = render::rows(&snap);
        let heading = render::frame(&snap, None)
            .lines()
            .next()
            .unwrap_or_default()
            .to_string();
        let mut targets = Vec::with_capacity(cells.len());
        for job in &snap.jobs {
            targets.push((job.job_id.clone(), None, render::job_state_name(job.state)));
            for node in &job.nodes {
                targets.push((
                    job.job_id.clone(),
                    Some(node.idx),
                    render::node_state_name(node.state),
                ));
            }
        }
        if targets.len() != cells.len() {
            return Err(format!(
                "the queue table has {} rows for {} jobs and nodes",
                cells.len(),
                targets.len()
            ));
        }
        let rows = cells
            .into_iter()
            .zip(targets)
            .map(|(cells, (job, node, state))| QueueRow {
                cells,
                job,
                node,
                state,
            })
            .collect();
        let pools = snap
            .pools
            .iter()
            .map(|p| {
                format!(
                    "pool {}: {} of {} slots used, {} by legacy holders, {} free",
                    p.name,
                    p.used,
                    p.capacity,
                    p.legacy_used,
                    p.capacity
                        .saturating_sub(p.used)
                        .saturating_sub(p.legacy_used)
                )
            })
            .collect();
        Ok(Self {
            heading,
            rows,
            pools,
            outside: Vec::new(),
        })
    }
}

/// A key action of the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActionKind {
    Pause,
    Unpause,
    Cancel,
}

impl ActionKind {
    fn verb(self) -> &'static str {
        match self {
            ActionKind::Pause => "pause",
            ActionKind::Unpause => "unpause",
            ActionKind::Cancel => "cancel",
        }
    }

    fn doing(self) -> &'static str {
        match self {
            ActionKind::Pause => "pausing",
            ActionKind::Unpause => "unpausing",
            ActionKind::Cancel => "cancelling",
        }
    }

    /// What the action does, for the confirm prompt.
    fn effect(self) -> &'static str {
        match self {
            ActionKind::Pause => {
                "Freezes its running units; a node still waiting keeps its place in the queue."
            }
            ActionKind::Unpause => "Thaws its units and lets its waiting nodes go.",
            ActionKind::Cancel => "Stops every node of the job: SIGTERM, then SIGKILL after 10 s.",
        }
    }
}

/// A key action on one job, or on one node of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueueAction {
    pub(crate) kind: ActionKind,
    pub(crate) job: String,
    /// `None` for the whole job.
    pub(crate) node: Option<u32>,
}

impl QueueAction {
    /// `node 1 of job <id>`, or `job <id>`.
    pub(crate) fn target(&self) -> String {
        match self.node {
            Some(node) => format!("node {node} of job {}", self.job),
            None => format!("job {}", self.job),
        }
    }
}

/// Reads the queue as JSON; `true` adds the finished jobs.
pub(crate) type Source = fn(bool) -> Result<serde_json::Value, String>;

/// Runs a confirmed action; either way the text is the status line.
pub(crate) type Runner = fn(&QueueAction) -> Result<String, String>;

/// [`Source`] of the cockpit: `blut::queue::snapshot_with`.
pub(crate) fn read_snapshot(all: bool) -> Result<serde_json::Value, String> {
    let snap = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new().with_all(all))
        .map_err(|e| e.to_string())?;
    serde_json::to_value(&snap).map_err(|e| e.to_string())
}

/// [`Runner`] of the cockpit: the engine's pause, unpause and cancel. Blocks.
pub(crate) fn run_action(action: &QueueAction) -> Result<String, String> {
    let target = action.target();
    match action.kind {
        ActionKind::Pause => {
            blut::pause::pause_job(&action.job, action.node, Some(PAUSE_REASON.to_string()))
                .map(|()| format!("paused {target}"))
                .map_err(|e| format!("pause {target} failed: {e:#}"))
        }
        ActionKind::Unpause => blut::pause::unpause_job(&action.job, action.node)
            .map(|()| format!("unpaused {target}"))
            .map_err(|e| format!("unpause {target} failed: {e:#}")),
        ActionKind::Cancel => cancel(&action.job)
            .map(|()| format!("cancelled {target}"))
            .map_err(|e| format!("cancel {target} failed: {e}")),
    }
}

/// `blut::cancel_origin::cancel_by_user` (the user's cancel is recorded,
/// then `blut::jobs::cancel_job`), from a thread that may block.
fn cancel(job: &str) -> Result<(), String> {
    let cancel = blut::cancel_origin::cancel_by_user(job, CANCEL_GRACE);
    let done = match tokio::runtime::Handle::try_current() {
        // A blocking thread of the cockpit's runtime (QueueView::start).
        Ok(handle) => handle.block_on(cancel),
        Err(_) => tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("no runtime to cancel on: {e}"))?
            .block_on(cancel),
    };
    done.map_err(|e| e.to_string())
}

/// Reads the outside jobs as lines (the cockpit's: [`read_outside`]).
pub(crate) type OutsideSource = fn() -> Vec<String>;

/// [`OutsideSource`] of the cockpit: `blut::queue::outside::list`, as
/// `blut queue status` prints it. A failed read is one line saying why.
pub(crate) fn read_outside() -> Vec<String> {
    match blut::queue::outside::list() {
        Ok(list) => render::outside_table(&list.jobs, list.generated_unix_ms)
            .lines()
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect(),
        Err(e) => vec![format!("outside jobs unreadable: {e}")],
    }
}

/// No outside jobs: the default under test, so a test never reads this
/// host's records.
pub(crate) fn no_outside() -> Vec<String> {
    Vec::new()
}

/// Read the queue through `source` and the outside jobs through `outside`;
/// `all` adds the finished jobs. Blocks.
pub(crate) fn read(
    source: Source,
    outside: OutsideSource,
    all: bool,
) -> Result<QueueModel, String> {
    let mut model = source(all).and_then(QueueModel::from_json)?;
    model.outside = outside();
    Ok(model)
}

/// The Queue view's state, held by the App.
pub(crate) struct QueueView {
    pub(crate) model: QueueModel,
    /// Why the last read failed; the rows of the last good read stay shown.
    pub(crate) error: Option<String>,
    /// The selected row.
    pub(crate) cursor: usize,
    /// Also show finished jobs (`blut queue status --all`).
    pub(crate) all: bool,
    /// The action waiting for its y/N.
    pub(crate) confirm: Option<QueueAction>,
    /// The view Esc and `b` return to.
    pub(crate) back: View,
    /// Actions started and not reported yet.
    pub(crate) in_flight: usize,
    outcome_tx: mpsc::Sender<String>,
    outcome_rx: mpsc::Receiver<String>,
    pub(crate) source: Source,
    pub(crate) outside: OutsideSource,
    pub(crate) runner: Runner,
}

impl QueueView {
    pub(crate) fn new() -> Self {
        let (outcome_tx, outcome_rx) = mpsc::channel();
        Self {
            model: QueueModel::default(),
            error: None,
            cursor: 0,
            all: false,
            confirm: None,
            back: View::Console,
            in_flight: 0,
            outcome_tx,
            outcome_rx,
            source: read_snapshot,
            outside: if cfg!(test) { no_outside } else { read_outside },
            runner: run_action,
        }
    }

    /// A fixed queue with a held node and an open confirm, so that
    /// `blut tui --check` draws the table and the prompt without reading this
    /// host's queue.
    pub(crate) fn sample() -> Self {
        let job = "20261201-100000-000000001";
        let cells = |c: [&str; 7]| c.map(String::from);
        let mut view = Self::new();
        view.model = QueueModel {
            heading: "blut queue on example-host (a sample)".into(),
            rows: vec![
                QueueRow {
                    cells: cells([job, "example", "queued", "-", "1m00s", "-", "class=ci"]),
                    job: job.into(),
                    node: None,
                    state: "queued",
                },
                QueueRow {
                    cells: cells([
                        "",
                        "0 train",
                        "held #1",
                        "held by example_rule: 2 (limit <= 1)",
                        "1m00s",
                        "no history (0 of 3 samples)",
                        "cpu=1,ram=0,gpu=0",
                    ]),
                    job: job.into(),
                    node: Some(0),
                    state: "held",
                },
            ],
            pools: vec!["pool example: 0 of 1 slots used, 0 by legacy holders, 1 free".into()],
            outside: vec![
                render::OUTSIDE_HEADING.into(),
                "POOL    STATE    WAITED  RAN    PID   SESSION       COMMAND".into(),
                "oneoff  waiting  2m10s   -      4242  example/feat  cargo test -p example".into(),
            ],
        };
        view.cursor = 1;
        view.confirm = view.action_on_selected(ActionKind::Pause);
        view
    }

    /// Read the queue again. A failed read keeps the rows it had and says why.
    pub(crate) fn reload(&mut self) {
        let read = read(self.source, self.outside, self.all);
        self.apply_read(read);
    }

    /// Take in a read of the queue (from [`read`], on any thread).
    pub(crate) fn apply_read(&mut self, read: Result<QueueModel, String>) {
        match read {
            Ok(model) => {
                self.model = model;
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
        self.cursor = self.cursor.min(self.model.rows.len().saturating_sub(1));
    }

    pub(crate) fn selected(&self) -> Option<&QueueRow> {
        self.model.rows.get(self.cursor)
    }

    /// The job of the selected row.
    pub(crate) fn selected_job(&self) -> Option<String> {
        self.selected().map(|row| row.job.clone())
    }

    pub(crate) fn move_cursor(&mut self, delta: isize) {
        let len = self.model.rows.len();
        if len == 0 {
            return;
        }
        self.cursor = (self.cursor as isize + delta).rem_euclid(len as isize) as usize;
    }

    /// `kind` on the selected row: on its node (pause and unpause on a node
    /// row), else on its whole job (a job row, and every cancel).
    pub(crate) fn action_on_selected(&self, kind: ActionKind) -> Option<QueueAction> {
        let row = self.selected()?;
        let node = match kind {
            ActionKind::Cancel => None,
            ActionKind::Pause | ActionKind::Unpause => row.node,
        };
        Some(QueueAction {
            kind,
            job: row.job.clone(),
            node,
        })
    }

    /// Run a confirmed action: on a blocking thread inside a tokio runtime
    /// (the cockpit), inline without one. Returns the status line.
    pub(crate) fn start(&mut self, action: QueueAction) -> String {
        let line = format!("{} {}...", action.kind.doing(), action.target());
        let runner = self.runner;
        let tx = self.outcome_tx.clone();
        let work = move || {
            let outcome = runner(&action).unwrap_or_else(|e| e);
            // The receiver lives as long as the App; a send after it is gone
            // has nobody left to tell.
            let _ = tx.send(outcome);
        };
        self.in_flight += 1;
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn_blocking(work);
            }
            Err(_) => work(),
        }
        line
    }

    /// The outcomes of the actions that finished since the last call, oldest
    /// first.
    pub(crate) fn take_outcomes(&mut self) -> Vec<String> {
        let done: Vec<String> = self.outcome_rx.try_iter().collect();
        self.in_flight = self.in_flight.saturating_sub(done.len());
        done
    }
}

/// The answer to an open confirm, which takes every key: `y` or `Y` runs the
/// action, any other key leaves the job as it is. `false` when no confirm is
/// open. The view's other keys are in the keymap (`keymap::BINDINGS`).
pub(crate) fn answer_confirm(app: &mut App, k: KeyEvent) -> bool {
    let Some(action) = app.queue.confirm.take() else {
        return false;
    };
    let line = match k.code {
        KeyCode::Char('y' | 'Y') => {
            let started = app.queue.start(action);
            let done = app.queue.take_outcomes();
            if done.is_empty() {
                started
            } else {
                app.queue.reload();
                done.join("; ")
            }
        }
        _ => format!("did not {} {}", action.kind.verb(), action.target()),
    };
    app.set_status(line);
    true
}

/// Open the confirm for `kind` on the selected row.
pub(crate) fn ask(app: &mut App, kind: ActionKind) {
    match app.queue.action_on_selected(kind) {
        Some(action) => {
            app.set_status(format!(
                "{} {}? y confirms",
                action.kind.verb(),
                action.target()
            ));
            app.queue.confirm = Some(action);
        }
        None => app.set_status("no job selected"),
    }
}

/// Colour of a state cell.
fn state_style(state: &str) -> Style {
    match state {
        "running" => theme::success(),
        "held" | "queued" => theme::warning(),
        "paused" => theme::highlight(),
        "failed" | "upstream_failed" => theme::error(),
        "done" | "skipped" | "cancelled" => theme::dim(),
        _ => theme::normal(),
    }
}

/// The cell as the table draws it: capped to its column's limit.
fn shown(col: usize, cell: &str) -> String {
    let max = match col {
        1 => NODE_MAX,
        3 => HELD_BY_MAX,
        6 => RESOURCES_MAX,
        _ => usize::MAX,
    };
    super::render::truncate(cell, max)
}

/// Draw the Queue view into `area`.
pub(crate) fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let view = &app.queue;
    let block = Block::default()
        .title(Span::styled(
            format!(" {} ", View::Queue.title()),
            theme::title(),
        ))
        .border_style(theme::dim())
        .borders(Borders::ALL);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let detail_height = if inner.height >= 12 { 4 } else { 0 };
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(1), Constraint::Length(detail_height)])
        .split(inner);
    f.render_widget(
        Paragraph::new(table_lines(view, usize::from(parts[0].height))),
        parts[0],
    );
    if detail_height > 0 {
        f.render_widget(
            Paragraph::new(detail_lines(view)).wrap(Wrap { trim: false }),
            parts[1],
        );
    }
    if let Some(action) = &view.confirm {
        draw_confirm(f, area, action);
    }
}

/// The heading, the table (scrolled to the selection) and the pools.
fn table_lines(view: &QueueView, height: usize) -> Vec<Line<'static>> {
    let mut heading = if view.model.heading.is_empty() {
        "queue not read yet (r reads it)".to_string()
    } else {
        view.model.heading.clone()
    };
    if view.all {
        heading.push_str(" · finished jobs shown");
    }
    if view.in_flight > 0 {
        heading.push_str(&format!(" · {} action(s) running", view.in_flight));
    }
    let mut lines = vec![Line::from(Span::styled(heading, theme::heading()))];
    if let Some(e) = &view.error {
        lines.push(Line::from(Span::styled(
            format!("cannot read the queue: {e}"),
            theme::error(),
        )));
    }
    lines.push(Line::from(""));
    if view.model.rows.is_empty() {
        let hint = if view.all {
            "no jobs in the queue"
        } else {
            "no jobs in the queue (a: also finished jobs)"
        };
        lines.push(Line::from(Span::styled(hint, theme::dim())));
    } else {
        let mut widths: Vec<usize> = render::COLUMNS.iter().map(|h| h.chars().count()).collect();
        for row in &view.model.rows {
            for (col, (w, cell)) in widths.iter_mut().zip(&row.cells).enumerate() {
                *w = (*w).max(shown(col, cell).chars().count());
            }
        }
        let pad = |text: &str, w: usize| {
            let fill = w.saturating_sub(text.chars().count());
            format!("{text}{}  ", " ".repeat(fill))
        };
        let header: String = render::COLUMNS
            .iter()
            .zip(&widths)
            .map(|(h, w)| pad(h, *w))
            .collect();
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(header.trim_end().to_string(), theme::highlight()),
        ]));
        let pool_lines = if view.model.pools.is_empty() {
            0
        } else {
            view.model.pools.len() + 1
        } + if view.model.outside.is_empty() {
            0
        } else {
            view.model.outside.len() + 1
        };
        let room = height.saturating_sub(lines.len() + pool_lines).max(1);
        let start = (view.cursor + 1).saturating_sub(room);
        let marker = if theme::ascii_only() { "> " } else { "▶ " };
        for (i, row) in view.model.rows.iter().enumerate().skip(start).take(room) {
            let selected = i == view.cursor;
            let base = if row.node.is_none() {
                theme::normal().add_modifier(Modifier::BOLD)
            } else {
                theme::normal()
            };
            let mut spans = vec![Span::raw(if selected { marker } else { "  " })];
            for (col, (cell, w)) in row.cells.iter().zip(&widths).enumerate() {
                let style = if col == 2 {
                    state_style(row.state).add_modifier(Modifier::BOLD)
                } else {
                    base
                };
                spans.push(Span::styled(pad(&shown(col, cell), *w), style));
            }
            let line = Line::from(spans);
            lines.push(if selected {
                line.style(theme::selected())
            } else {
                line
            });
        }
    }
    if !view.model.pools.is_empty() {
        lines.push(Line::from(""));
        for pool in &view.model.pools {
            lines.push(Line::from(Span::styled(pool.clone(), theme::dim())));
        }
    }
    if !view.model.outside.is_empty() {
        lines.push(Line::from(""));
        for (i, line) in view.model.outside.iter().enumerate() {
            let style = if i == 0 {
                theme::heading()
            } else {
                theme::dim()
            };
            lines.push(Line::from(Span::styled(format!("  {line}"), style)));
        }
    }
    lines
}

/// The selected row in full: the table caps its long cells.
fn detail_lines(view: &QueueView) -> Vec<Line<'static>> {
    let Some(row) = view.selected() else {
        return Vec::new();
    };
    let what = match row.node {
        Some(node) => format!("node {node} of job {} ({})", row.job, row.state),
        None => format!("job {} ({})", row.job, row.state),
    };
    let mut lines = vec![Line::from(vec![
        Span::styled("selected: ", theme::key_label()),
        Span::styled(what, theme::normal()),
    ])];
    for (label, col) in [("", 3), ("estimate: ", 5), ("resources: ", 6)] {
        let cell = &row.cells[col];
        if !cell.is_empty() && cell != "-" {
            lines.push(Line::from(vec![
                Span::styled(label, theme::key_label()),
                Span::styled(cell.clone(), theme::normal()),
            ]));
        }
    }
    lines
}

/// The y/N prompt over the view.
fn draw_confirm(f: &mut Frame<'_>, area: Rect, action: &QueueAction) {
    let mut verb = action.kind.verb().to_string();
    if let Some(first) = verb.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    super::render::draw_confirm_box(
        f,
        area,
        &format!("{verb} {}?", action.target()),
        action.kind.effect(),
    );
}
