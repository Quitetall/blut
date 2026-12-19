// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Experiments view (EX-tui): every experiment, its arms and trials, its
//! verdicts and its training curves. Read only.
//!
//! Three levels, walked down with Enter and up with Esc or `b`:
//!
//! 1. **List** (`blut exp list`): name, tenant, model, champion (`!` when the
//!    registry's `@champion` is not the recorded one, `ext` when it moved
//!    outside `blut exp`), arms, live trials, the last verdict (its label
//!    carries the level, `(stale)` once the champion moved) and the policy.
//! 2. **Board** (`blut exp board`): the board's header, then its arms table
//!    with a SEEDS column in front, one glyph per trial: ● scored, ◐ running,
//!    ○ queued, ✕ failed, ■ stopped (`* o . x #` under an ASCII charset). A
//!    waiting trial's holds show by name.
//! 3. **Detail** of one arm: its verdicts, a chart of its training curves
//!    beside the champion arm's (champion seeds dim, challenger seeds
//!    coloured; `s` shows each side's mean instead, `m` the next metric), and
//!    the commands that act on it.
//!
//! The data is `blut::exp::view` and the cells are `blut::exp::render`, the
//! CLI's own. blut-tui links `blut` but not `blut-types`, so, as in the Queue
//! view, each view is taken in its JSON form and deserialized back with its
//! type pinned by the `render` function that prints it.
//!
//! Refresh: the list, or the open board, is read on every refresh tick while
//! the view is shown, never while another view is. Curves are read on opening
//! an arm and on `r`; after that at most every [`CURVE_EVERY`], only while a
//! trial of the arm or of the champion's arm is live, and only when a live
//! job's `status.jsonl` changed length or modification time since the last
//! read. Verdicts are read on opening an arm, on `r`, and when the arm's
//! verdict cell on the board changes.
//!
//! Nothing here acts on an experiment: promoting, rejecting and cancelling
//! stay with `blut exp` in a shell, and the detail names those commands. `Q`
//! opens the Queue view with the selected trial's job selected, and `L`, `G`
//! and `M` that job's log, DAG and metrics; Esc or `b` there come back here.
//! `blut tui --check` draws [`ExpView::sample`], built in, so it reads no
//! ledger.

use std::collections::BTreeSet;
use std::time::{Duration, Instant, SystemTime};

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::{
    Frame,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    symbols::Marker,
    text::{Line, Span},
    widgets::{Axis, Block, Borders, Chart, Dataset, GraphType, Paragraph, Wrap},
};
use serde_json::Value;

use blut::exp::render;
use blut::exp::view::{Sources, ViewOptions};

use super::{App, View, theme};

/// The least time between two reads of an arm's curves while it has a live
/// trial.
pub(crate) const CURVE_EVERY: Duration = Duration::from_secs(5);

/// Widest an ARM, VERDICT, HELD BY or NOTE cell of the board is drawn, and a
/// LAST VERDICT cell of the list. The selected row is shown whole under the
/// table.
const ARM_MAX: usize = 28;
const VERDICT_MAX: usize = 28;
const HELD_BY_MAX: usize = 40;
const NOTE_MAX: usize = 48;
const LAST_VERDICT_MAX: usize = 36;

/// What the list says under an inconsistent or external champion.
const RECONCILE_NOTE: &str =
    "! the registry's @champion is not the recorded champion: run `blut exp reconcile`";
const EXTERNAL_NOTE: &str =
    "ext: the champion moved outside `blut exp`; rescore it or roll it back";

/// The three levels of the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    List,
    Board,
    Detail,
}

impl Level {
    pub(crate) const ALL: [Level; 3] = [Level::List, Level::Board, Level::Detail];
}

// ── the models: what the view shows, built from the views' JSON ─────────

/// One experiment of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListRow {
    /// The cells `blut exp list` prints.
    pub(crate) cells: [String; 8],
    pub(crate) experiment: String,
    pub(crate) tenant: String,
    /// What `!` and `ext` in the champion cell mean, when they show.
    pub(crate) champion_notes: Vec<String>,
    /// The last verdict in words, with its level and whether it is stale.
    pub(crate) verdict: Option<String>,
}

/// The list level.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ListModel {
    pub(crate) rows: Vec<ListRow>,
    /// What `blut exp list` prints under its table: withheld experiments and
    /// skipped ledger lines.
    pub(crate) notes: Vec<String>,
}

impl ListModel {
    /// The model of an `ExpList` in its JSON form.
    pub(crate) fn from_json(value: Value) -> Result<Self, String> {
        let list = serde_json::from_value(value)
            .map_err(|e| format!("not a blut.exp-list/v1 list: {e}"))?;
        // This call fixes the list's type, which this crate cannot name.
        let text = render::list_table(&list);
        let rows: Vec<ListRow> = list
            .experiments
            .iter()
            .map(|s| {
                let mut champion_notes = Vec::new();
                if let Some(c) = &s.champion {
                    if !c.consistent {
                        champion_notes.push(RECONCILE_NOTE.to_string());
                    }
                    if c.external {
                        champion_notes.push(EXTERNAL_NOTE.to_string());
                    }
                }
                let verdict = s.last_verdict.as_ref().map(|v| {
                    let level = word(serde_json::to_value(v.level));
                    let mut text = format!("{} {}, {level} level", v.arm, v.label);
                    if v.stale {
                        text.push_str(", stale: the champion moved since");
                    }
                    text
                });
                ListRow {
                    cells: render::list_row(s),
                    experiment: s.experiment.clone(),
                    tenant: s.tenant.clone(),
                    champion_notes,
                    verdict,
                }
            })
            .collect();
        // The table is a header and a line per experiment, or one line that
        // says there are none; what follows are the notes.
        let table_lines = if rows.is_empty() { 1 } else { rows.len() + 1 };
        let notes = text.lines().skip(table_lines).map(String::from).collect();
        Ok(Self { rows, notes })
    }
}

/// What a row of the board is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RowKind {
    Arm {
        state: &'static str,
        /// Its trials' states, in row order.
        seeds: Vec<&'static str>,
        /// The verdict's sentence, when it has one.
        headline: Option<String>,
    },
    Trial {
        trial_id: String,
        state: &'static str,
        job: Option<String>,
        /// The holds by name.
        held_by: Vec<String>,
    },
}

/// One row of the board: an arm, or a trial under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BoardRow {
    /// The cells `blut exp board` prints.
    pub(crate) cells: [String; 7],
    /// The arm; for a trial row, its arm.
    pub(crate) arm: String,
    pub(crate) kind: RowKind,
}

impl BoardRow {
    /// What keeps a selection on the same row across reads.
    fn key(&self) -> (String, Option<String>) {
        match &self.kind {
            RowKind::Arm { .. } => (self.arm.clone(), None),
            RowKind::Trial { trial_id, .. } => (self.arm.clone(), Some(trial_id.clone())),
        }
    }
}

/// The board level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BoardModel {
    pub(crate) experiment: String,
    pub(crate) tenant: String,
    pub(crate) champion_arm: Option<String>,
    /// The lines above the table of `blut exp board`.
    pub(crate) header: Vec<String>,
    pub(crate) rows: Vec<BoardRow>,
}

impl BoardModel {
    /// The model of an `ExpBoard` in its JSON form.
    pub(crate) fn from_json(value: Value) -> Result<Self, String> {
        let board = serde_json::from_value(value)
            .map_err(|e| format!("not a blut.exp-board/v1 board: {e}"))?;
        // This call fixes the board's type, which this crate cannot name.
        let cells = render::rows(&board);
        let header = render::table(&board)
            .lines()
            .take_while(|line| !line.is_empty())
            .map(String::from)
            .collect();
        let mut kinds = Vec::with_capacity(cells.len());
        for arm in &board.arms {
            kinds.push((
                arm.arm.clone(),
                RowKind::Arm {
                    state: arm.state.as_str(),
                    seeds: arm.trials.iter().map(|t| t.state.as_str()).collect(),
                    headline: arm.headline.as_ref().map(|h| h.line.clone()),
                },
            ));
            for t in &arm.trials {
                kinds.push((
                    arm.arm.clone(),
                    RowKind::Trial {
                        trial_id: t.trial_id.clone(),
                        state: t.state.as_str(),
                        job: t.job_id.clone(),
                        held_by: t.held_by.clone(),
                    },
                ));
            }
        }
        if kinds.len() != cells.len() {
            return Err(format!(
                "the board has {} rows for {} arms and trials",
                cells.len(),
                kinds.len()
            ));
        }
        let rows = cells
            .into_iter()
            .zip(kinds)
            .map(|(cells, (arm, kind))| BoardRow { cells, arm, kind })
            .collect();
        let e = &board.experiment;
        Ok(Self {
            experiment: e.experiment.clone(),
            tenant: e.tenant.clone(),
            champion_arm: e.champion.as_ref().and_then(|c| c.arm.clone()),
            header,
            rows,
        })
    }

    /// The row of `arm`.
    fn arm_row(&self, arm: &str) -> Option<&BoardRow> {
        self.rows
            .iter()
            .find(|r| r.arm == arm && matches!(r.kind, RowKind::Arm { .. }))
    }
}

/// One curve: a metric of one trial's train node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Series {
    pub(crate) arm: String,
    /// A trial of the champion's arm.
    pub(crate) champion: bool,
    pub(crate) seed: u64,
    pub(crate) job: String,
    pub(crate) metric: String,
    pub(crate) live: bool,
    /// (step, value), by step.
    pub(crate) points: Vec<(f64, f64)>,
}

/// An arm's curves beside the champion arm's.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CurvesModel {
    pub(crate) champion_arm: Option<String>,
    pub(crate) metrics: Vec<String>,
    pub(crate) series: Vec<Series>,
    /// What `blut exp curves` prints: shown when the chart does not fit.
    pub(crate) summary: Vec<String>,
}

impl CurvesModel {
    /// The model of a `CurveSet` in its JSON form.
    pub(crate) fn from_json(value: Value) -> Result<Self, String> {
        let set = serde_json::from_value(value)
            .map_err(|e| format!("not a blut.exp-curves/v1 set: {e}"))?;
        // This call fixes the set's type, which this crate cannot name.
        let summary = render::curves_table(&set)
            .lines()
            .map(String::from)
            .collect();
        let series = set
            .series
            .iter()
            .map(|s| Series {
                arm: s.arm.clone(),
                champion: word(serde_json::to_value(s.side)) == "champion",
                seed: s.seed,
                job: s.job_id.clone(),
                metric: s.metric.clone(),
                live: s.live,
                points: s.points.iter().map(|p| (p.step as f64, p.value)).collect(),
            })
            .collect();
        Ok(Self {
            champion_arm: set.champion_arm.clone(),
            metrics: set.metrics.clone(),
            series,
            summary,
        })
    }
}

/// The verdict table's cells of `arm`, from a `VerdictHistory` in its JSON
/// form.
pub(crate) fn verdict_rows(value: Value, arm: &str) -> Result<Vec<[String; 6]>, String> {
    let history = serde_json::from_value(value)
        .map_err(|e| format!("not a blut.exp-verdicts/v1 history: {e}"))?;
    // This call fixes the history's type, which this crate cannot name.
    Ok(render::verdict_rows(&history)
        .into_iter()
        .filter(|row| row[1] == arm)
        .collect())
}

/// The string a unit enum serializes to.
fn word(value: serde_json::Result<Value>) -> String {
    match value {
        Ok(Value::String(s)) => s,
        _ => String::new(),
    }
}

// ── reading ─────────────────────────────────────────────────────────

/// Where the view reads: `blut::exp::view` over [`Sources`], each result in
/// its JSON form.
#[derive(Debug, Clone)]
pub(crate) struct Reader {
    /// `None`: this host's ([`Sources::from_env`]), resolved at each read.
    pub(crate) sources: Option<Sources>,
    pub(crate) options: ViewOptions,
}

/// The JSON form of a view that may be absent.
macro_rules! maybe_json {
    ($read:expr) => {
        match $read {
            Ok(Some(view)) => serde_json::to_value(&view)
                .map(Some)
                .map_err(|e| e.to_string()),
            Ok(None) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    };
}

impl Reader {
    /// This host's experiments: every tenant, now, with the queue.
    pub(crate) fn host() -> Self {
        Self {
            sources: None,
            options: ViewOptions::new(),
        }
    }

    fn sources(&self) -> Result<Sources, String> {
        match &self.sources {
            Some(sources) => Ok(sources.clone()),
            None => Sources::from_env().map_err(|e| e.to_string()),
        }
    }

    fn of(&self, tenant: &str) -> ViewOptions {
        self.options.clone().for_tenant(tenant)
    }

    pub(crate) fn list(&self) -> Result<Value, String> {
        let list =
            blut::exp::view::list(&self.sources()?, &self.options).map_err(|e| e.to_string())?;
        serde_json::to_value(&list).map_err(|e| e.to_string())
    }

    pub(crate) fn board(&self, tenant: &str, exp: &str) -> Result<Option<Value>, String> {
        maybe_json!(blut::exp::view::board(
            &self.sources()?,
            exp,
            &self.of(tenant)
        ))
    }

    pub(crate) fn verdicts(&self, tenant: &str, exp: &str) -> Result<Option<Value>, String> {
        maybe_json!(blut::exp::view::verdicts(
            &self.sources()?,
            exp,
            &self.of(tenant)
        ))
    }

    /// Every metric the experiment displays: its `display_curves`, else every
    /// metric the train node reports.
    pub(crate) fn curves(
        &self,
        tenant: &str,
        exp: &str,
        arm: &str,
    ) -> Result<Option<Value>, String> {
        maybe_json!(blut::exp::view::curves(
            &self.sources()?,
            exp,
            arm,
            None,
            &self.of(tenant)
        ))
    }

    /// Length and modification time of `job`'s `status.jsonl`.
    pub(crate) fn stamp(&self, job: &str) -> Option<(u64, SystemTime)> {
        let log = self.sources().ok()?.jobs_dir.join(job).join("status.jsonl");
        let meta = std::fs::metadata(log).ok()?;
        Some((meta.len(), meta.modified().ok()?))
    }
}

/// A live job and the length and mtime of its `status.jsonl`.
pub(crate) type Stamp = (String, Option<(u64, SystemTime)>);

// ── the view's state ────────────────────────────────────────────────

/// The detail level: one arm.
#[derive(Debug, Clone)]
pub(crate) struct Detail {
    pub(crate) arm: String,
    /// Its rows of the verdict table.
    pub(crate) verdicts: Vec<[String; 6]>,
    pub(crate) verdicts_error: Option<String>,
    /// The arm's verdict cell on the board when the verdicts were read; `None`
    /// before the first read.
    pub(crate) verdicts_for: Option<String>,
    pub(crate) curves: Option<CurvesModel>,
    pub(crate) curves_error: Option<String>,
    /// When the curves were last read.
    pub(crate) curves_at: Option<Instant>,
    /// The live jobs' logs at that read: the series it found live, and the
    /// running or paused trials on the board.
    pub(crate) stamps: Vec<Stamp>,
    /// The metric asked for with `m`; the first one shown otherwise.
    pub(crate) metric: Option<String>,
    /// Each side's mean instead of every seed.
    pub(crate) mean: bool,
}

impl Detail {
    fn new(arm: String, metric: Option<String>, mean: bool) -> Self {
        Self {
            arm,
            verdicts: Vec::new(),
            verdicts_error: None,
            verdicts_for: None,
            curves: None,
            curves_error: None,
            curves_at: None,
            stamps: Vec::new(),
            metric,
            mean,
        }
    }

    /// The metric the chart shows: the one asked for when the curves have it,
    /// else their first.
    pub(crate) fn shown_metric(&self) -> Option<&str> {
        let metrics = &self.curves.as_ref()?.metrics;
        self.metric
            .as_deref()
            .filter(|m| metrics.iter().any(|x| x == m))
            .or_else(|| metrics.first().map(String::as_str))
    }
}

/// Where the operator is in the Experiments view: a refresh read for one
/// place is dropped once they have moved to another.
pub(crate) type Nav = (
    Level,
    Option<(String, String)>,
    usize,
    usize,
    Option<(String, Option<String>, bool)>,
    Option<View>,
);

/// The Experiments view's state, held by the App. Clone: a refresh reads
/// into a copy off the UI thread.
#[derive(Clone)]
pub(crate) struct ExpView {
    pub(crate) level: Level,
    pub(crate) list: ListModel,
    pub(crate) list_cursor: usize,
    /// Why the last read of the list failed; the last good rows stay shown.
    pub(crate) list_error: Option<String>,
    /// The experiment on the board: tenant and name.
    pub(crate) open: Option<(String, String)>,
    pub(crate) board: Option<BoardModel>,
    pub(crate) board_cursor: usize,
    pub(crate) board_error: Option<String>,
    pub(crate) detail: Option<Detail>,
    /// The view Esc and `b` return to from the list.
    pub(crate) back: View,
    /// The view `L`, `G` or `M` opened; Esc and `b` there come back here.
    pub(crate) jumped: Option<View>,
    pub(crate) reader: Reader,
}

impl ExpView {
    /// Where the operator is: level, experiment, cursors, arm and its
    /// display options, and the view `L`/`G`/`M` opened.
    pub(crate) fn nav(&self) -> Nav {
        (
            self.level,
            self.open.clone(),
            self.list_cursor,
            self.board_cursor,
            self.detail
                .as_ref()
                .map(|d| (d.arm.clone(), d.metric.clone(), d.mean)),
            self.jumped,
        )
    }

    pub(crate) fn new() -> Self {
        Self {
            level: Level::List,
            list: ListModel::default(),
            list_cursor: 0,
            list_error: None,
            open: None,
            board: None,
            board_cursor: 0,
            board_error: None,
            detail: None,
            back: View::Console,
            jumped: None,
            reader: Reader::host(),
        }
    }

    /// A built-in experiment at the detail level, its list and board loaded
    /// too, so that `blut tui --check` draws every level without reading a
    /// ledger. The selected row is a held trial.
    pub(crate) fn sample() -> Result<Self, String> {
        let mut view = Self::new();
        view.list = ListModel::from_json(sample::list())?;
        let board = BoardModel::from_json(sample::board())?;
        view.open = Some((board.tenant.clone(), board.experiment.clone()));
        let arm = "conv";
        view.board_cursor = board
            .rows
            .iter()
            .position(|r| matches!(r.kind, RowKind::Trial { state: "held", .. }))
            .unwrap_or(0);
        let mut detail = Detail::new(arm.to_string(), None, false);
        detail.verdicts = verdict_rows(sample::verdicts(), arm)?;
        detail.verdicts_for = board.arm_row(arm).map(|r| r.cells[2].clone());
        detail.curves = Some(CurvesModel::from_json(sample::curves())?);
        view.board = Some(board);
        view.detail = Some(detail);
        view.level = Level::Detail;
        Ok(view)
    }

    /// Read what the current level shows: on a refresh tick, or on opening
    /// the view.
    pub(crate) fn reload(&mut self) {
        self.refresh(false);
    }

    /// [`Self::reload`]; `force` also reads the verdicts and the curves.
    pub(crate) fn refresh(&mut self, force: bool) {
        match self.level {
            Level::List => self.read_list(),
            Level::Board => self.read_board(),
            Level::Detail => {
                self.read_board();
                self.read_detail(force, Instant::now());
            }
        }
    }

    fn read_list(&mut self) {
        match self.reader.list().and_then(ListModel::from_json) {
            Ok(list) => {
                self.list = list;
                self.list_error = None;
            }
            Err(e) => self.list_error = Some(e),
        }
        self.list_cursor = self.list_cursor.min(self.list.rows.len().saturating_sub(1));
    }

    fn read_board(&mut self) {
        let Some((tenant, exp)) = self.open.clone() else {
            return;
        };
        let key = self.selected_row().map(BoardRow::key);
        match self.reader.board(&tenant, &exp) {
            Ok(Some(value)) => match BoardModel::from_json(value) {
                Ok(board) => {
                    self.board = Some(board);
                    self.board_error = None;
                }
                Err(e) => self.board_error = Some(e),
            },
            Ok(None) => {
                self.board_error = Some(format!(
                    "experiment {exp} of tenant {tenant} is not in the ledger"
                ))
            }
            Err(e) => self.board_error = Some(e),
        }
        let rows = self.board.as_ref().map_or(&[][..], |b| &b.rows[..]);
        if let Some(key) = key
            && let Some(i) = rows.iter().position(|r| r.key() == key)
        {
            self.board_cursor = i;
        }
        self.board_cursor = self.board_cursor.min(rows.len().saturating_sub(1));
    }

    /// Read the open arm's verdicts and curves where they are due, or both
    /// with `force`. `now` stamps the curves' read.
    fn read_detail(&mut self, force: bool, now: Instant) {
        let Some((tenant, exp)) = self.open.clone() else {
            return;
        };
        let Some(arm) = self.detail.as_ref().map(|d| d.arm.clone()) else {
            return;
        };
        let cell = self
            .board
            .as_ref()
            .and_then(|b| b.arm_row(&arm))
            .map(|r| r.cells[2].clone())
            .unwrap_or_default();
        let verdicts_due = force
            || self
                .detail
                .as_ref()
                .is_none_or(|d| d.verdicts_for.as_deref() != Some(cell.as_str()));
        let verdicts = verdicts_due.then(|| {
            self.reader
                .verdicts(&tenant, &exp)
                .and_then(|v| v.map_or(Ok(Vec::new()), |v| verdict_rows(v, &arm)))
        });
        let first = self.detail.as_ref().is_some_and(|d| d.curves_at.is_none());
        let curves_due = if force || first {
            Some(self.stamps())
        } else {
            self.curves_due(now)
        };
        let curves = curves_due.map(|stamps| {
            let read = self
                .reader
                .curves(&tenant, &exp, &arm)
                .and_then(|v| v.map(CurvesModel::from_json).transpose());
            (stamps, read)
        });
        let Some(d) = self.detail.as_mut() else {
            return;
        };
        if let Some(read) = verdicts {
            d.verdicts_for = Some(cell);
            match read {
                Ok(rows) => {
                    d.verdicts = rows;
                    d.verdicts_error = None;
                }
                Err(e) => d.verdicts_error = Some(e),
            }
        }
        let Some((before, read)) = curves else {
            return;
        };
        d.curves_at = Some(now);
        match read {
            Ok(Some(curves)) => {
                d.curves = Some(curves);
                d.curves_error = None;
            }
            Ok(None) => {
                d.curves = None;
                d.curves_error = Some(format!("arm {arm} is not in experiment {exp}"));
            }
            Err(e) => d.curves_error = Some(e),
        }
        // The jobs live now, each with its log as it was before the read (so
        // a line written during it is read next time); a job the read found
        // live is stamped now.
        let stamps = self
            .live_jobs()
            .into_iter()
            .map(|job| {
                let stamp = match before.iter().find(|(j, _)| *j == job) {
                    Some((_, stamp)) => *stamp,
                    None => self.reader.stamp(&job),
                };
                (job, stamp)
            })
            .collect();
        if let Some(d) = self.detail.as_mut() {
            d.stamps = stamps;
        }
    }

    /// The jobs whose curves may still grow: the live series of the last
    /// read, and the running or paused trials of the arm and of the champion's
    /// arm on the board.
    pub(crate) fn live_jobs(&self) -> Vec<String> {
        let Some(d) = &self.detail else {
            return Vec::new();
        };
        let mut jobs = BTreeSet::new();
        if let Some(curves) = &d.curves {
            jobs.extend(
                curves
                    .series
                    .iter()
                    .filter(|s| s.live)
                    .map(|s| s.job.clone()),
            );
        }
        if let Some(board) = &self.board {
            let champion = board.champion_arm.as_deref();
            for row in &board.rows {
                if let RowKind::Trial {
                    state,
                    job: Some(job),
                    ..
                } = &row.kind
                    && (row.arm == d.arm || Some(row.arm.as_str()) == champion)
                    && matches!(*state, "running" | "paused")
                {
                    jobs.insert(job.clone());
                }
            }
        }
        jobs.into_iter().collect()
    }

    fn stamps(&self) -> Vec<Stamp> {
        self.live_jobs()
            .into_iter()
            .map(|job| {
                let stamp = self.reader.stamp(&job);
                (job, stamp)
            })
            .collect()
    }

    /// The live jobs' stamps when the curves are due again: at least
    /// [`CURVE_EVERY`] after the last read, and a live job's log changed (or
    /// the set of live jobs did). `None`: keep the curves.
    pub(crate) fn curves_due(&self, now: Instant) -> Option<Vec<Stamp>> {
        let d = self.detail.as_ref()?;
        let at = d.curves_at?;
        if now.saturating_duration_since(at) < CURVE_EVERY {
            return None;
        }
        let stamps = self.stamps();
        (stamps != d.stamps).then_some(stamps)
    }

    pub(crate) fn selected_row(&self) -> Option<&BoardRow> {
        self.board.as_ref()?.rows.get(self.board_cursor)
    }

    /// The job `Q`, `L`, `G` and `M` act on: the selected trial's; on an arm
    /// row, its trial that runs or waits, else its last with a job.
    pub(crate) fn selected_job(&self) -> Option<String> {
        if self.level == Level::List {
            return None;
        }
        let board = self.board.as_ref()?;
        let row = board.rows.get(self.board_cursor)?;
        if let RowKind::Trial { job, .. } = &row.kind {
            return job.clone();
        }
        let trials: Vec<(&str, &str)> = board
            .rows
            .iter()
            .filter(|r| r.arm == row.arm)
            .filter_map(|r| match &r.kind {
                RowKind::Trial {
                    state,
                    job: Some(job),
                    ..
                } => Some((*state, job.as_str())),
                _ => None,
            })
            .collect();
        trials
            .iter()
            .find(|(state, _)| {
                matches!(*state, "running" | "paused" | "scoring" | "held" | "queued")
            })
            .or(trials.last())
            .map(|(_, job)| job.to_string())
    }

    fn move_cursor(&mut self, delta: isize) {
        let step = |cursor: usize, len: usize| {
            if len == 0 {
                0
            } else {
                (cursor as isize + delta).rem_euclid(len as isize) as usize
            }
        };
        match self.level {
            Level::List => self.list_cursor = step(self.list_cursor, self.list.rows.len()),
            Level::Board => {
                let len = self.board.as_ref().map_or(0, |b| b.rows.len());
                self.board_cursor = step(self.board_cursor, len);
            }
            Level::Detail => {
                // The previous or next arm.
                let Some(board) = &self.board else {
                    return;
                };
                let arms: Vec<(usize, &str)> = board
                    .rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| matches!(r.kind, RowKind::Arm { .. }))
                    .map(|(i, r)| (i, r.arm.as_str()))
                    .collect();
                let current = self.detail.as_ref().map(|d| d.arm.as_str());
                let at = arms
                    .iter()
                    .position(|(_, arm)| Some(*arm) == current)
                    .unwrap_or(0);
                let Some(&(row, arm)) = arms.get(step(at, arms.len())) else {
                    return;
                };
                let arm = arm.to_string();
                self.board_cursor = row;
                self.open_arm(arm);
            }
        }
    }

    /// Enter: the list opens a board, the board opens an arm.
    fn enter(&mut self) {
        match self.level {
            Level::List => {
                let Some(row) = self.list.rows.get(self.list_cursor) else {
                    return;
                };
                self.open = Some((row.tenant.clone(), row.experiment.clone()));
                self.board = None;
                self.board_error = None;
                self.board_cursor = 0;
                self.level = Level::Board;
                self.read_board();
            }
            Level::Board => {
                if let Some(arm) = self.selected_row().map(|r| r.arm.clone()) {
                    self.open_arm(arm);
                }
            }
            Level::Detail => {}
        }
    }

    /// Open the detail of `arm`, keeping the metric and the mean toggle.
    fn open_arm(&mut self, arm: String) {
        let (metric, mean) = self
            .detail
            .as_ref()
            .map(|d| (d.metric.clone(), d.mean))
            .unwrap_or_default();
        self.detail = Some(Detail::new(arm, metric, mean));
        self.level = Level::Detail;
        self.read_detail(true, Instant::now());
    }

    /// `m`: the next metric. Returns the status line.
    fn next_metric(&mut self) -> String {
        let Some(d) = self.detail.as_mut() else {
            return "no arm open".into();
        };
        let metrics = d
            .curves
            .as_ref()
            .map(|c| c.metrics.clone())
            .unwrap_or_default();
        if metrics.is_empty() {
            return "no curves yet".into();
        }
        let at = d
            .shown_metric()
            .and_then(|m| metrics.iter().position(|x| x == m))
            .unwrap_or(0);
        let next = (at + 1) % metrics.len();
        d.metric = Some(metrics[next].clone());
        format!(
            "metric {} ({} of {})",
            metrics[next],
            next + 1,
            metrics.len()
        )
    }

    /// The key hint of the status bar.
    pub(crate) fn hint(&self) -> &'static str {
        match self.level {
            Level::List => "↑↓ select • Enter board • r refresh • b back • q quit",
            Level::Board => {
                "↑↓ select • Enter arm • Q queue • L/G/M log/DAG/metrics • r refresh • b list • q quit"
            }
            Level::Detail => {
                "↑↓ arm • m metric • s seeds/mean • Q queue • L/G/M log/DAG/metrics • r refresh • b board • q quit"
            }
        }
    }
}

// ── keys ────────────────────────────────────────────────────────────

/// `E`: open the view where it was left. Esc and `b` on its list return to
/// the view it was opened from, unless that view was opened from here.
pub(crate) fn open(app: &mut App) {
    let from_here = app.exp.jumped == Some(app.view)
        || (app.view == View::Queue && app.queue.back == View::Experiments);
    if app.view != View::Experiments && !from_here {
        app.exp.back = app.view;
    }
    app.exp.jumped = None;
    app.set_view(View::Experiments);
}

/// Keys of the Experiments view; `true` when the key was handled here.
///
/// ↑↓/j/k select (on the detail: the previous or next arm), Enter opens,
/// Esc/`b` go up a level, `r` reads again, `m` and `s` switch the chart's
/// metric and its seeds or mean, `Q` opens the Queue on the selected trial's
/// job, `L`, `G` and `M` its log, DAG and metrics. Also takes Esc and `b` in
/// the view `L`, `G` or `M` opened, which come back here.
pub(crate) fn handle_key(app: &mut App, k: KeyEvent) -> bool {
    if app.view != View::Experiments {
        return back_from_jump(app, k);
    }
    match k.code {
        KeyCode::Esc | KeyCode::Char('b') => up(app),
        KeyCode::Up | KeyCode::Char('k') => app.exp.move_cursor(-1),
        KeyCode::Down | KeyCode::Char('j') => app.exp.move_cursor(1),
        KeyCode::Enter => app.exp.enter(),
        KeyCode::Char('r') => {
            app.exp.refresh(true);
            app.set_status("refreshed");
        }
        KeyCode::Char('m') if app.exp.level == Level::Detail => {
            let line = app.exp.next_metric();
            app.set_status(line);
        }
        KeyCode::Char('s') if app.exp.level == Level::Detail => {
            if let Some(d) = app.exp.detail.as_mut() {
                d.mean = !d.mean;
                let line = if d.mean {
                    "chart: each side's mean over its seeds"
                } else {
                    "chart: every seed"
                };
                app.set_status(line);
            }
        }
        KeyCode::Char('Q') => open_queue(app),
        KeyCode::Char('L') => jump(app, View::Log),
        KeyCode::Char('G') => jump(app, View::Dag),
        KeyCode::Char('M') => jump(app, View::Metrics),
        _ => return false,
    }
    true
}

/// Esc or `b` in the view `L`, `G` or `M` opened: back to this view.
fn back_from_jump(app: &mut App, k: KeyEvent) -> bool {
    let Some(jumped) = app.exp.jumped else {
        return false;
    };
    if jumped != app.view {
        app.exp.jumped = None;
        return false;
    }
    if matches!(k.code, KeyCode::Esc | KeyCode::Char('b')) {
        app.exp.jumped = None;
        app.set_view(View::Experiments);
        return true;
    }
    false
}

/// Esc or `b`: the detail goes back to the board, the board to the list, the
/// list to the view the Experiments view was opened from.
fn up(app: &mut App) {
    match app.exp.level {
        Level::Detail => {
            app.exp.level = Level::Board;
            app.exp.detail = None;
        }
        Level::Board => {
            let exp = &mut app.exp;
            exp.level = Level::List;
            exp.open = None;
            exp.board = None;
            exp.board_error = None;
            exp.read_list();
        }
        Level::List => {
            let back = match app.exp.back {
                View::Experiments => View::Console,
                back => back,
            };
            app.set_view(back);
        }
    }
}

/// `Q`: the Queue view, with the selected trial's job selected (with the
/// finished jobs shown when it has ended).
fn open_queue(app: &mut App) {
    let job = app.exp.selected_job();
    app.open_queue();
    let Some(job) = job else {
        return;
    };
    let find = |app: &App| {
        app.queue
            .model
            .rows
            .iter()
            .position(|row| row.job == job && row.node.is_none())
    };
    let mut row = find(app);
    if row.is_none() && !app.queue.all {
        app.queue.all = true;
        app.queue.reload();
        row = find(app);
        if row.is_none() {
            app.queue.all = false;
            app.queue.reload();
        }
    }
    match row {
        Some(i) => {
            app.queue.cursor = i;
            app.set_status(format!("job {job} selected"));
        }
        None => app.set_status(format!("job {job} is not in this host's queue")),
    }
}

/// `L`, `G`, `M`: the log, DAG or metrics of the selected trial's job.
fn jump(app: &mut App, to: View) {
    let Some(job) = app.exp.selected_job() else {
        app.set_status("select a trial with a job first (Enter opens the board)");
        return;
    };
    if to == View::Log {
        let mut at = app.jobs.iter().position(|j| j.id == job);
        if at.is_none() {
            app.refresh_jobs();
            at = app.jobs.iter().position(|j| j.id == job);
        }
        let Some(at) = at else {
            app.set_status(format!("job {job} is not in this host's jobs store"));
            return;
        };
        app.selected.select(Some(at));
        app.refresh_log();
    }
    app.exp.jumped = Some(to);
    // `set_view` loads the per-job views for `current_job_id`, which is this
    // job while the view is still Experiments.
    app.set_view(to);
}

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
type Cell = Vec<Span<'static>>;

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
                cell(super::render::truncate(text, LAST_VERDICT_MAX), style)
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

fn board_cells(row: &BoardRow) -> Vec<Cell> {
    let (state, base) = match &row.kind {
        RowKind::Arm { state, .. } => (*state, theme::normal().add_modifier(Modifier::BOLD)),
        RowKind::Trial { state, .. } => (*state, theme::normal()),
    };
    let mut cells = vec![seeds_cell(&row.kind)];
    for (col, text) in row.cells.iter().enumerate() {
        let shown = |max: usize| super::render::truncate(text, max);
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
fn value_at(points: &[(f64, f64)], x: f64) -> Option<f64> {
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

// ── the built-in sample ─────────────────────────────────────────────

/// What [`ExpView::sample`] shows: experiment `digits` with a control arm
/// `base` (the champion's), a running arm `conv` with a held seed, and a
/// killed arm `wide`; and an experiment `speech` whose champion is
/// inconsistent and external.
mod sample {
    use serde_json::{Value, json};

    /// 2026-12-01T10:00:00Z.
    const T: i64 = 1_796_119_200;

    fn id(byte: &str) -> String {
        format!("sha256:{}", byte.repeat(32))
    }

    struct Verdict<'a> {
        id: &'a str,
        arm: &'a str,
        after: i64,
        decision: &'a str,
        action: &'a str,
        word: &'a str,
        label: &'a str,
    }

    const BASE: Verdict<'static> = Verdict {
        id: "d0",
        arm: "base",
        after: 500,
        decision: "reported",
        action: "none",
        word: "reported",
        label: "REPORTED",
    };

    const CONV: Verdict<'static> = Verdict {
        id: "d1",
        arm: "conv",
        after: 600,
        decision: "promote",
        action: "awaiting_approval",
        word: "win",
        label: "WIN, 1 seed",
    };

    fn verdict(v: &Verdict<'_>) -> Value {
        json!({
            "verdict_id": id(v.id),
            "arm": v.arm,
            "at_unix": T + v.after,
            "level": "checkpoint",
            "decision": v.decision,
            "action": v.action,
            "look": 1,
            "word": v.word,
            "label": v.label,
            "seeds_needed": 5
        })
    }

    fn summary() -> Value {
        json!({
            "experiment": "digits",
            "tenant": "default",
            "model": "digits",
            "recipe": "train_digits",
            "declared_unix": T,
            "promotion": "approve",
            "level": "auto",
            "arms": 3,
            "live": 2,
            "champion": {
                "pointer": id("a0"),
                "model_hash": id("a0"),
                "arm": "base",
                "seed": 0,
                "since_unix": T + 300,
                "suite_hash": id("5a"),
                "cause": "set",
                "consistent": true
            },
            "last_verdict": verdict(&CONV)
        })
    }

    pub(super) fn list() -> Value {
        json!({
            "schema": "blut.exp-list/v1",
            "experiments": [
                summary(),
                {
                    "experiment": "speech",
                    "tenant": "lab",
                    "model": "speech",
                    "recipe": "train_speech",
                    "declared_unix": T - 86_400,
                    "promotion": "auto",
                    "level": "config",
                    "arms": 1,
                    "live": 0,
                    "paused": true,
                    "champion": {
                        "pointer": id("ff"),
                        "model_hash": id("c0"),
                        "cause": "external",
                        "consistent": false,
                        "external": true
                    }
                }
            ],
            "withheld_restricted": 0,
            "ledger_malformed": 0,
            "ledger_unknown": 0
        })
    }

    fn trial(arm: &str, seed: u64, state: &str, job: &str, extra: Value) -> Value {
        let mut t = json!({
            "trial_id": format!("digits.{arm}.s{seed}"),
            "seed": seed,
            "seed_index": seed,
            "revision": 1,
            "job_id": job,
            "state": state
        });
        if let (Some(t), Value::Object(extra)) = (t.as_object_mut(), extra) {
            t.extend(extra);
        }
        t
    }

    pub(super) fn board() -> Value {
        let scored = |value: f64, elapsed: u64| {
            json!({"role": "eval", "outcome": "completed", "elapsed_ms": elapsed,
                   "headline": {"metric": "accuracy", "value": value}})
        };
        json!({
            "schema": "blut.exp-board/v1",
            "generated_unix_ms": (T + 3600) * 1000,
            "experiment": summary(),
            "policy": [
                {"metric": "accuracy", "role": "target", "direction": "maximize", "min_effect": 0.01},
                {"metric": "loss", "role": "guardrail", "direction": "minimize", "margin": 0.05}
            ],
            "arms": [
                {
                    "arm": "base",
                    "revision": 1,
                    "control": true,
                    "hypothesis": "the champion's config again",
                    "parent": "@champion",
                    "config_fingerprint": id("f0"),
                    "state": "scored",
                    "trials": [
                        trial("base", 0, "scored", "20261201-100100-000000001", scored(0.875, 60_000)),
                        trial("base", 1, "scored", "20261201-100200-000000002", scored(0.8711, 61_000))
                    ],
                    "verdict": verdict(&BASE)
                },
                {
                    "arm": "conv",
                    "revision": 1,
                    "hypothesis": "a convolution sees the strokes",
                    "parent": "@champion",
                    "config_fingerprint": id("f1"),
                    "state": "running",
                    "trials": [
                        trial("conv", 0, "scored", "20261201-100300-000000003", scored(0.9375, 60_000)),
                        trial("conv", 1, "running", "20261201-103000-000000007",
                            json!({"role": "train", "phase": "train", "elapsed_ms": 1_799_000,
                                   "host": "gpu-1", "priority": 2, "project": "vision"})),
                        trial("conv", 2, "held", "20261201-103100-000000008",
                            json!({"role": "train", "queue_position": 2, "priority": 2,
                                   "held_by": ["presence.cpu", "fair.cap"]}))
                    ],
                    "verdict": verdict(&CONV),
                    "headline": {
                        "word": "win",
                        "line": "WIN, 1 seed  this conv checkpoint beats the champion's: accuracy 0.9375 against 0.8750\nOne seed does not settle the idea.",
                        "next": ["blut exp submit digits conv --seeds 5"]
                    }
                },
                {
                    "arm": "wide",
                    "revision": 1,
                    "hypothesis": "twice the width",
                    "parent": "@champion",
                    "config_fingerprint": id("f2"),
                    "state": "killed",
                    "trials": [
                        trial("wide", 0, "failed", "20261201-100400-000000004",
                            json!({"role": "train", "outcome": "diverged", "elapsed_ms": 200_000})),
                        trial("wide", 1, "stopped", "20261201-100500-000000005",
                            json!({"role": "train", "outcome": "early_stopped", "elapsed_ms": 90_000}))
                    ],
                    "reason": "diverged at seed 0"
                }
            ],
            "budget": {
                "gpu_ms_limit": 36_000_000,
                "gpu_ms_spent": 1_760_000,
                "gpu_ms_reserved": 3_600_000,
                "wall_ms_limit": 86_400_000,
                "wall_ms_spent": 1_760_000
            },
            "ledger_malformed": 0,
            "ledger_unknown": 0
        })
    }

    pub(super) fn verdicts() -> Value {
        let entry = |v: &Verdict<'_>, line: &str| {
            json!({
                "verdict": verdict(v),
                "headline": {"word": v.word, "line": line},
                "champion_model_id": id("a0"),
                "by": "ana"
            })
        };
        json!({
            "schema": "blut.exp-verdicts/v1",
            "experiment": "digits",
            "verdicts": [
                entry(&BASE, "REPORTED  base is a control arm"),
                entry(&CONV, "WIN, 1 seed  this conv checkpoint beats the champion's")
            ],
            "champion_changes": [
                {"at_unix": T + 300, "cause": "set", "to": id("a0"), "arm": "base"}
            ]
        })
    }

    /// A falling loss and a rising accuracy for one seed; conv's seed 1 is
    /// live and halfway.
    fn series(side: &str, arm: &str, seed: u64, metric: &str) -> Value {
        let live = arm == "conv" && seed == 1;
        let last = if live { 60 } else { 120 };
        let rate = if arm == "conv" { 0.035 } else { 0.025 } + seed as f64 * 0.002;
        let points: Vec<Value> = (0..=last)
            .step_by(4)
            .map(|step| {
                let decay = (-rate * f64::from(step)).exp();
                let value = if metric == "loss" {
                    0.2 + 2.0 * decay
                } else {
                    0.95 - 0.85 * decay
                };
                json!({"step": step, "value": value})
            })
            .collect();
        let job = if live {
            "20261201-103000-000000007".to_string()
        } else {
            format!("20261201-0900{seed}0-00000002{seed}")
        };
        let mut s = json!({
            "arm": arm,
            "side": side,
            "trial_id": format!("digits.{arm}.s{seed}"),
            "seed": seed,
            "job_id": job,
            "node": 0,
            "metric": metric,
            "source": if live { "status_log" } else { "lineage" },
            "total_points": points.len(),
            "points": points
        });
        if live {
            s["live"] = json!(true);
        }
        s
    }

    pub(super) fn curves() -> Value {
        let mut all = Vec::new();
        for metric in ["loss", "accuracy"] {
            for (side, arm) in [("champion", "base"), ("challenger", "conv")] {
                for seed in [0, 1] {
                    all.push(series(side, arm, seed, metric));
                }
            }
        }
        json!({
            "schema": "blut.exp-curves/v1",
            "experiment": "digits",
            "arm": "conv",
            "champion_arm": "base",
            "metrics": ["loss", "accuracy"],
            "series": all
        })
    }
}

/// The view over the sample and the fixture ledger: its levels at every size,
/// its keys, the chart and the curve refresh rule.
#[cfg(test)]
#[path = "exp_view_tests.rs"]
mod tests;
