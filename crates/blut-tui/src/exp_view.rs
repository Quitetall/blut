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

    pub(crate) fn move_cursor(&mut self, delta: isize) {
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
    pub(crate) fn enter(&mut self) {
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
    pub(crate) fn next_metric(&mut self) -> String {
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

    /// The keymap context of the level shown.
    pub(crate) fn key_ctx(&self) -> crate::keymap::Ctx {
        use crate::keymap::Ctx;
        match self.level {
            Level::List => Ctx::ExpList,
            Level::Board => Ctx::ExpBoard,
            Level::Detail => Ctx::ExpDetail,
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

/// `s` on the detail: the chart shows every seed, or each side's mean.
pub(crate) fn toggle_seeds(app: &mut App) {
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

/// Esc or `b` in a view `L`, `G` or `M` opened from here: back to this
/// view. `false` when the view was not opened from here.
pub(crate) fn back_from_jump(app: &mut App) -> bool {
    let Some(jumped) = app.exp.jumped else {
        return false;
    };
    app.exp.jumped = None;
    if jumped != app.view {
        return false;
    }
    app.set_view(View::Experiments);
    true
}

/// Esc or `b`: the detail goes back to the board, the board to the list, the
/// list to the view the Experiments view was opened from.
pub(crate) fn up(app: &mut App) {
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
pub(crate) fn open_queue(app: &mut App) {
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
pub(crate) fn jump(app: &mut App, to: View) {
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

mod paint;
pub(crate) use paint::*;

// ── the built-in sample ─────────────────────────────────────────────

/// What [`ExpView::sample`] shows: experiment `digits` with a control arm
/// `base` (the champion's), a running arm `conv` with a held seed, and a
/// killed arm `wide`; and an experiment `speech` whose champion is
/// inconsistent and external.
mod sample;

/// The view over the sample and the fixture ledger: its levels at every size,
/// its keys, the chart and the curve refresh rule.
#[cfg(test)]
#[path = "exp_view_tests.rs"]
mod tests;
