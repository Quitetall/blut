// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut tui` — the terminal UI over the engine's own state.
//!
//! A single ratatui surface multiplexed by a `View` enum. Bare `blut tui`
//! lands on the engine `Console`; a cookbook's TUI lands on its `Cockpit`
//! view, shown as the **Overview** (header / running jobs / resources /
//! recipe menu). The other views are launchers + analytic / provenance
//! panels, all reading the engine's OWN state — the jobs store, the lineage
//! DB, the content-addressed cache, and the plan graph (the same sources as
//! the `jobs` / `log` / `dag` / `lineage` CLI subcommands). There is no
//! domain knowledge and no separate data model: a panel shows what the
//! engine recorded for a run, so it works for any cookbook.
//!
//! ## Views
//!   * `Jobs`        — full jobs list (all states, color-coded)
//!   * `Log`         — the selected job's `status.jsonl` tail
//!   * `System`      — GPU / MEM / DISK / CPU probe
//!   * `History`     — every job ⋈ its lineage record (recipe / outcome / metric)
//!   * `Leaderboard` — runs ranked by the cookbooks' primary metric (else `loss`)
//!   * `Compare`     — marked runs side by side (final metrics + GPU sat)
//!   * `Dag`         — the selected run's plan graph + per-node status
//!   * `Lineage`     — stage hashes · cache hits/misses · code freshness
//!   * `Artifacts`   — the run's content-addressed stage outputs
//!   * `Metrics`     — the selected run's final metric values
//!   * `Catalog`     — registered recipes by course + their args schema
//!   * `Reset`       — generic maintenance (prune cache / clear job / forget footprints)
//!   * `Queue`       — this host's queue (`blut queue status`) + pause / unpause / cancel
//!   * `Experiments` — experiments, their arms and trials, verdicts and curves (read only)
//!   * `Node`        — this node's identity and speed, and the cluster it is in
//!
//! ## Keys
//! Every key of the main surfaces is one row of [`keymap::BINDINGS`]; the key
//! handler and the legend on the bottom row both read that table, and `?`
//! shows all of it. Esc never quits (Ctrl-C and `q` do). Every destructive
//! action (cancel a job, the Maintenance actions, the Queue's pause / cancel)
//! asks in a y/N modal first.
//!
//! The row above the legend is the status bar: the presence profile in force,
//! the trigger that chose it, its caps and anything pending or frozen, read
//! (read-only) the way `blut host show` reads it.

use anyhow::{Context, Result};
use std::io;
use std::time::{Duration, Instant};

use crossterm::{
    event::{self, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::Modifier,
    text::{Line, Span},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap},
};

use blut::jobs::{JobState, JobSummary};
// The TUI sources its recipe catalog from the injected Catalog
// (App.catalog) — blut-core ships NO recipes. The in-module tests bring
// their own domain-free fixture catalog (`test_fixtures`) so the generic
// catalog / filter / menu logic is exercised without any concrete
// cookbook (those moved to the cookbook crates at C2a / C2b).
#[cfg(test)]
use test_fixtures::{FIXTURE, test_registry};

/// Domain-free recipe fixtures for the TUI tests. blut-core is a generic
/// engine with zero recipes, so its TUI tests run against synthetic
/// `RecipeDef`s wrapped in a test cookbook — exactly the shape a real
/// cookbook crate registers at runtime. Names are neutral (no real recipe
/// names) and avoid the reserved-hotkey first chars.
#[cfg(test)]
mod test_fixtures {
    use blut::framework::{Catalog, Cookbook};
    use blut::recipes::recipe::{RecipeCategory, RecipeDef};

    fn empty_object_schema() -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {}})
    }

    /// A `schema_of`-shaped schema with real typed fields, so the per-field
    /// form (F2) tests have editable rows + scalar types to round-trip. Two
    /// typed fields (`lr: number` default 0.001, `tag: string` no default).
    fn typed_args_schema() -> serde_json::Value {
        serde_json::json!({
            "$ref": "#/definitions/Args",
            "definitions": {
                "Args": {
                    "type": "object",
                    "properties": {
                        "lr": { "type": "number", "default": 0.001 },
                        "tag": { "type": "string" }
                    }
                }
            }
        })
    }

    pub(super) static TRAIN_ALPHA: RecipeDef = RecipeDef {
        name: "train_alpha",
        description: "fixture training recipe alpha",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &["dataset.jsonl"],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: empty_object_schema,
        compile_fn: |_| {
            Err(blut::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };
    pub(super) static TRAIN_BETA: RecipeDef = RecipeDef {
        name: "train_beta",
        description: "fixture training recipe beta",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &["dataset.jsonl"],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: empty_object_schema,
        compile_fn: |_| {
            Err(blut::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };
    pub(super) static EVAL_GAMMA: RecipeDef = RecipeDef {
        name: "eval_gamma",
        description: "fixture evaluation recipe gamma",
        backend_id: "fixture",
        category: RecipeCategory::Eval,
        input_kinds: &["checkpoint.hf"],
        output_kind: "eval.report",
        schedule: None,
        args_schema_fn: empty_object_schema,
        compile_fn: |_| {
            Err(blut::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };

    /// A `dataset.jsonl`-consuming recipe whose schema declares the
    /// `registered_name` input convention — so the F3 picker→inject tests can
    /// assert the picked dataset lands in the right form field.
    fn dataset_input_schema() -> serde_json::Value {
        serde_json::json!({
            "$ref": "#/definitions/Args",
            "definitions": {
                "Args": {
                    "type": "object",
                    "properties": {
                        "registered_name": { "type": "string" },
                        "epochs": { "type": "integer", "default": 1 }
                    }
                }
            }
        })
    }

    pub(super) static TRAIN_EPSILON: RecipeDef = RecipeDef {
        name: "train_epsilon",
        description: "fixture recipe consuming a registered dataset",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &["dataset.jsonl"],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: dataset_input_schema,
        compile_fn: |_| {
            Err(blut::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };

    /// A graph-input recipe (empty `input_kinds` → skips the F3 dataset
    /// picker, opens the form directly) WITH a real typed args schema, so the
    /// F2 per-field form tests have editable rows.
    pub(super) static TRAIN_DELTA: RecipeDef = RecipeDef {
        name: "train_delta",
        description: "fixture training recipe delta (graph-input, typed args)",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &[],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: typed_args_schema,
        compile_fn: |_| {
            Err(blut::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };

    /// The fixture catalog the TUI tests index (stands in for the recipes
    /// a real cookbook crate registers at runtime). Train + Eval
    /// categories exercise the category-grouped cockpit/menu paths.
    pub(super) static FIXTURE: &[&RecipeDef] =
        &[&TRAIN_ALPHA, &TRAIN_BETA, &EVAL_GAMMA, &TRAIN_DELTA];

    struct FixtureCookbook;
    impl Cookbook for FixtureCookbook {
        fn name(&self) -> &'static str {
            "fixture"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            FIXTURE
        }
    }

    /// A registry holding exactly the fixture cookbook — what the TUI
    /// tests build their `App` from (stands in for a real cookbook crate's
    /// `registry()`).
    pub(super) fn test_registry() -> Catalog {
        let mut r = Catalog::new();
        r.register(Box::new(FixtureCookbook));
        r
    }
}

/// Point `datasets_db` at an empty per-process temp file so the F3 dataset
/// picker never touches the operator's real `conversations.db`. The fixture
/// recipes declare `input_kinds`, so opening one routes through
/// `open_dataset_picker`; with an empty DB it finds no datasets and falls
/// straight through to the args editor (the path the existing Picker→Editor
/// tests assert). Idempotent + safe to call from every test helper.
#[cfg(test)]
fn isolate_datasets_db_for_tests() {
    use std::sync::OnceLock;
    static DB: OnceLock<std::path::PathBuf> = OnceLock::new();
    let path = DB.get_or_init(|| {
        std::env::temp_dir().join(format!("blut-tui-datasets-{}.db", std::process::id()))
    });
    // SAFETY: `set_var` is `unsafe` because a concurrent `getenv` in another
    // thread is a data race. Here every caller writes the SAME OnceLock-derived
    // path, so the only value ever stored is identical — a benign race (the
    // observed value is the same regardless of ordering). This is `#[cfg(test)]`
    // and the env var is read only by `datasets_db::registry_path()`, which the
    // dataset picker calls synchronously from the (single-threaded) test driving
    // the key handler, never concurrently with this write.
    unsafe {
        std::env::set_var("BLUT_MEMORY_DB", path);
    }
}

mod builder;
mod console;
mod exp_view;
mod host_status;
mod keymap;
mod queue_view;
mod refresh;
mod render;
mod system;
mod theme;
mod views;

// The draw_* painters live in render.rs but keep their unqualified names
// here — the event loop and the headless check harness call them as before.
use render::*;

/// Which surface the single ratatui frame is currently showing.
/// `Cockpit` is the default single-column overview; the rest are the
/// detail panels (revived from the formerly-dead `draw_jobs`/`draw_log`
/// /`draw_system`) and the screens ported from the Python cockpit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    /// The BLUT engine console — the default landing surface (redesign).
    Console,
    Cockpit,
    Jobs,
    Log,
    System,
    History,
    Leaderboard,
    Compare,
    Dag,
    Lineage,
    Artifacts,
    Metrics,
    Catalog,
    Reset,
    /// This host's queue (#145): `blut queue status` with key actions.
    Queue,
    /// Experiments (EX-tui): list, board and an arm's verdicts and curves.
    Experiments,
    /// This node and the cluster it is in.
    Node,
}

impl View {
    fn title(self) -> &'static str {
        match self {
            View::Console => "BLUT Console",
            View::Cockpit => "Overview",
            View::Jobs => "Jobs",
            View::Log => "Job Log",
            View::System => "System",
            View::History => "Run History",
            View::Leaderboard => "Leaderboard",
            View::Compare => "Compare Runs",
            View::Dag => "Run DAG",
            View::Lineage => "Lineage & Provenance",
            View::Artifacts => "Artifacts",
            View::Metrics => "Run Metrics",
            View::Catalog => "Recipe Catalog",
            View::Reset => "Maintenance",
            View::Queue => "Queue",
            View::Experiments => "Experiments",
            View::Node => "Node",
        }
    }
}

/// One editable row in the per-field args form (F2). Built from a
/// recipe schema's top-level `properties`: a `name`, a `ty` hint
/// (the schema's scalar `type` string, e.g. `"number"` / `"string"`,
/// or `"any"` when the schema declares none / a union), and the live
/// `value` the user edits as text. On submit the rows are reassembled
/// into the args JSON object and run through the SAME
/// `validate_args_against_schema` the freeform buffer used.
struct EditorField {
    name: String,
    ty: String,
    value: String,
}

/// Modal overlay state. `None` = main jobs+log view; `Picker` floats
/// a recipe list over the main view; `DatasetPicker` floats a
/// kind-filtered dataset list (F3/U5) before the editor; `Editor`
/// shows a per-field args form (F2) built from the recipe's schema
/// properties, with an optional raw-JSON fallback toggle.
enum Overlay {
    None,
    /// The `?` key help: every binding of the context it was opened from,
    /// from the keymap. Any key closes it.
    Help {
        ctx: keymap::Ctx,
    },
    /// Console cookbook selector: pick a registered cookbook's TUI to open
    /// (or Esc to stay in BLUT). `items` are the detected `(label, about)`
    /// captured at open, in `registry.cookbook_tuis()` order — `cursor` indexes
    /// both, so the selection maps straight to the launch index.
    CookbookPicker {
        cursor: usize,
        items: Vec<(String, String)>,
    },
    Picker {
        query: String,
        cursor: usize,
    },
    /// F3/U5: pick a dataset (filtered to the recipe's `input_kinds`)
    /// to feed the recipe's input before opening the args editor.
    /// `datasets` is the pre-filtered, owned list (name + kind +
    /// source_path captured at open). Esc skips → editor with no
    /// dataset injected.
    DatasetPicker {
        recipe: &'static blut::recipes::RecipeDef,
        datasets: Vec<DatasetChoice>,
        cursor: usize,
    },
    Editor {
        recipe: &'static str,
        /// Per-field form rows (the DEFAULT surface). Empty only for a
        /// truly schema-less recipe (`{}`), in which case the form shows
        /// a hint and the raw fallback is the way to add fields.
        fields: Vec<EditorField>,
        /// Which field row is focused (typing edits this row's value).
        focus: usize,
        /// Raw-JSON fallback toggle (Ctrl+R). `false` = the per-field
        /// form (default); `true` = the freeform JSON buffer in
        /// `raw_buffer`. Submitting from raw mode uses `raw_buffer`
        /// verbatim; from form mode the fields are assembled to JSON.
        raw_mode: bool,
        /// The freeform JSON buffer used while `raw_mode` is on. Seeded
        /// from the fields when the toggle flips on; re-parsed back into
        /// the fields when it flips off (so an edit in either view
        /// survives the toggle).
        raw_buffer: String,
    },
}

/// A dataset row offered by the kind-filtered picker (F3). Owns just the
/// fields the picker needs — name (the `registered_name` we inject),
/// kind (shown), and source_path (injected when a recipe takes a path
/// arg rather than a registered name).
#[derive(Clone)]
struct DatasetChoice {
    name: String,
    kind: String,
    source_path: String,
    n_examples: i64,
}

/// Auto-refresh cadence for jobs list + system probes.
const REFRESH_TICK: Duration = Duration::from_millis(1500);

/// Refresh ticks (≈ `FOCUS_GIVE_UP_TICKS × REFRESH_TICK` ≈ 30 s) a
/// post-spawn auto-focus waits for its job to surface before giving up.
const FOCUS_GIVE_UP_TICKS: u8 = 20;

/// Maximum log lines kept in memory per selected job. Older lines are
/// dropped (caller hits `r` or re-selects to re-tail from disk).
const MAX_LOG_LINES: usize = 2000;

struct App {
    /// The engine-console model (mesh / DAG / broker / ledger / cache / gov).
    console: console::ConsoleModel,
    /// Which console surface is shown (Home or a drill-down), when `view` is
    /// `Console`. Switched by the number keys.
    console_tab: console::ConsoleTab,
    /// The console DAG builder (Build tab): a plan composed from `ingredients`.
    builder: builder::DagBuilder,
    /// The ingredient palette — every registered stage with its kinds, built
    /// once from the registry for the Build tab.
    ingredients: Vec<blut::framework::Ingredient>,
    /// Set when the operator picks a cookbook's TUI to open from the console
    /// selector: index into `registry.cookbook_tuis()`. The run loop returns
    /// [`ConsoleOutcome::OpenCookbookTui`] and the CLI launches it, then
    /// re-enters the console.
    launch_cookbook: Option<usize>,
    /// `true` when this App instance is a cookbook's training cockpit (launched
    /// via [`run_cockpit`]), `false` for the BLUT engine console. Gates the key
    /// map: the cockpit surface owns the training-view switches + recipe picker;
    /// the console owns the drill-down tabs + the cookbook selector. Keeps the
    /// two surfaces from leaking each other's navigation.
    cookbook_mode: bool,
    jobs: Vec<JobSummary>,
    selected: ListState,
    log_lines: Vec<String>,
    log_job_id: Option<String>,
    system: system::SystemSnapshot,
    last_refresh: Instant,
    status_msg: Option<(String, Instant)>,
    overlay: Overlay,
    /// User pressed quit — main loop exits at top of next iteration.
    quit: bool,
    /// Active surface (cockpit / detail panel / migrated screen).
    view: View,
    /// Cached run rows (History / Leaderboard), sourced from the jobs store
    /// ⋈ the lineage DB. Re-read on view-entry + refresh so the panels
    /// aren't I/O-bound per draw.
    runs: Vec<views::RunRow>,
    /// Per-job view caches, loaded for `current_job_id()` on view-entry +
    /// refresh: the selected run's artifacts, plan DAG, lineage/provenance,
    /// and final metrics.
    artifacts: Vec<views::ArtifactRow>,
    dag: Option<blut::framework::GraphSnapshot>,
    lineage: views::LineageView,
    metrics: Vec<(String, f64)>,
    compare: Vec<views::CompareCol>,
    /// Cursor for list-style views (history / leaderboard / artifacts /
    /// catalog). `marked` holds the job ids selected for Compare.
    list_cursor: usize,
    marked: Vec<String>,
    /// Reset view: the selected row, and the action waiting for its y/N in
    /// the confirm modal.
    reset_cursor: usize,
    reset_confirm: Option<views::ResetAction>,
    /// The Queue view: its snapshot rows, selection and pending actions.
    queue: queue_view::QueueView,
    /// The Experiments view: its level, what it read and its selection.
    exp: exp_view::ExpView,
    /// The cookbook catalog this session was launched with (the binary
    /// composes it). Source of the recipe catalog + per-recipe default
    /// args — the TUI indexes the composed catalog, not any static slice,
    /// so it is domain-agnostic. [[project_blut_cookbook_split]]
    registry: std::sync::Arc<blut::framework::Catalog>,
    /// Flat recipe catalog (union of the registry's cookbooks), collected
    /// once at startup. `filter_recipes` / `recipe_menu` index into this.
    catalog: Vec<&'static blut::recipes::RecipeDef>,
    /// F1: after a TUI-launched spawn, auto-focus the new job's Log on the
    /// first refresh that surfaces it. `focus_baseline_top` is the newest
    /// job id at spawn time; jobs are newest-first, so when index 0 differs
    /// from it the new job has appeared and we jump to its live tail.
    pending_focus: bool,
    focus_baseline_top: Option<String>,
    /// Refresh ticks left before a pending auto-focus gives up — so a spawn
    /// whose job never surfaces (child died before writing its job dir)
    /// can't hijack focus onto an unrelated job that appears much later.
    focus_ticks_left: u8,
    /// The job `x` asked to cancel, waiting for its y/N.
    cancel_confirm: Option<String>,
    /// The program a recipe launch runs (`recipe run …`): this binary.
    recipe_exe: fn() -> std::path::PathBuf,
    /// Recipe runs this cockpit started that have not exited yet.
    recipe_children: Vec<(String, std::process::Child)>,
    /// The GPU / memory / disk probe a refresh runs (`nvidia-smi`, `df`).
    system_probe: fn() -> system::SystemSnapshot,
    /// The metric History and the Leaderboard rank by, and whether higher is
    /// better: the cookbooks' primary metric ([`App::rank_metric_of`]).
    rank_metric: (String, bool),
    /// Presence, caps, node and cluster, as the last refresh read them.
    host: host_status::HostStatus,
    /// Its reader (read-only); tests keep the default that reads nothing.
    host_probe: fn() -> host_status::HostStatus,
    /// The background refresh in flight, if any.
    refresh_rx: Option<std::sync::mpsc::Receiver<refresh::Gathered>>,
}

/// This binary, else `blut` on PATH.
fn this_exe() -> std::path::PathBuf {
    std::env::current_exe().unwrap_or_else(|_| "blut".into())
}

/// Maintenance-view rows: generic, domain-agnostic destructive actions on
/// the engine's own state (cache / job dir / footprint store).
const RESET_ROWS: &[views::ResetAction] = &[
    views::ResetAction::PruneCache,
    views::ResetAction::ClearJob,
    views::ResetAction::ForgetFootprints,
];

impl App {
    fn new(registry: impl Into<std::sync::Arc<blut::framework::Catalog>>) -> Self {
        let registry = registry.into();
        let mut selected = ListState::default();
        selected.select(Some(0));
        // Collect the catalog once: the union of the registered cookbooks'
        // recipes. Elements are `&'static`, so the Vec owns no borrow of
        // `registry` and `App` can hold both without a self-referential tie.
        let catalog: Vec<&'static blut::recipes::RecipeDef> = registry.all().collect();
        let ingredients = registry.ingredient_palette();
        let rank_metric = Self::rank_metric_of(&registry, &catalog);
        Self {
            rank_metric,
            console: console::ConsoleModel::idle(),
            console_tab: console::ConsoleTab::Home,
            builder: builder::DagBuilder::default(),
            ingredients,
            launch_cookbook: None,
            cookbook_mode: false,
            jobs: Vec::new(),
            selected,
            log_lines: Vec::new(),
            log_job_id: None,
            system: system::SystemSnapshot::default(),
            last_refresh: Instant::now() - REFRESH_TICK,
            status_msg: None,
            overlay: Overlay::None,
            quit: false,
            view: View::Console,
            runs: Vec::new(),
            artifacts: Vec::new(),
            dag: None,
            lineage: views::LineageView::default(),
            metrics: Vec::new(),
            compare: Vec::new(),
            list_cursor: 0,
            marked: Vec::new(),
            reset_cursor: 0,
            reset_confirm: None,
            queue: queue_view::QueueView::new(),
            exp: exp_view::ExpView::new(),
            registry,
            catalog,
            pending_focus: false,
            focus_baseline_top: None,
            focus_ticks_left: 0,
            cancel_confirm: None,
            recipe_exe: this_exe,
            recipe_children: Vec::new(),
            system_probe: system::SystemSnapshot::probe,
            host: host_status::none(),
            host_probe: if cfg!(test) {
                host_status::none
            } else {
                host_status::read
            },
            refresh_rx: None,
        }
    }

    /// Switch the active view, lazily (re)loading the data it needs.
    /// Resets the list cursor so a freshly-entered view starts at the
    /// top.
    fn set_view(&mut self, view: View) {
        // Capture the selected run BEFORE the cursor resets — the per-job
        // views (DAG / Lineage / Artifacts / Metrics) key off it.
        let job = self.current_job_id();
        self.view = view;
        self.list_cursor = 0;
        self.load_view_data(view, job.as_deref());
        if view == View::Reset {
            self.reset_cursor = 0;
            self.reset_confirm = None;
        }
        self.set_status(format!("view: {}", view.title()));
    }

    /// Open the console cookbook selector. Detects the registered cookbooks that
    /// ship a TUI; if exactly one, launches it directly; if several, opens the
    /// picker; if none, says so (BLUT is then the whole surface).
    fn open_cookbook_picker(&mut self) {
        let items: Vec<(String, String)> = self
            .registry
            .cookbook_tuis()
            .iter()
            .map(|t| (t.label().to_string(), t.about().to_string()))
            .collect();
        match items.len() {
            0 => {
                self.set_status("no cookbook TUIs detected — BLUT is the whole surface".to_string())
            }
            1 => {
                self.launch_cookbook = Some(0);
                self.quit = true;
            }
            _ => self.overlay = Overlay::CookbookPicker { cursor: 0, items },
        }
    }

    /// (Re)load the data the given view renders. Split from `set_view` so the
    /// periodic refresh can re-pull the active view (live DAG / metrics on a
    /// running job). `job` is the run the per-job views target.
    fn load_view_data(&mut self, view: View, job: Option<&str>) {
        match view {
            View::Queue => self.queue.reload(),
            View::Experiments => self.exp.reload(),
            _ => {
                let data = refresh::read_view_data(view, job, &self.marked, &self.rank_metric);
                self.apply_view_data(data);
            }
        }
        self.clamp_list_cursor();
    }

    /// A refresh may have SHRUNK the active list (a job disappeared, the DB
    /// returned fewer rows). Re-clamp the cursor so it can't point past the
    /// end — otherwise `current_job_id()` (which drives Compare-mark,
    /// Enter→DAG, and the Reset→ClearJob target) would act on a different run
    /// than the highlighted row.
    fn clamp_list_cursor(&mut self) {
        let len = self.active_list_len();
        self.list_cursor = self.list_cursor.min(len.saturating_sub(1));
    }

    /// Number of rows in the cursor-driven list for the active view (0 for views
    /// with no `list_cursor` — including Reset, which uses its own
    /// `reset_cursor`, so its `list_cursor` is harmlessly clamped to 0).
    fn active_list_len(&self) -> usize {
        match self.view {
            View::History | View::Leaderboard => self.runs.len(),
            View::Artifacts => self.artifacts.len(),
            View::Catalog => self.catalog.len(),
            _ => 0,
        }
    }

    /// The job id the per-job views (DAG / Lineage / Artifacts / Metrics)
    /// operate on: the Cockpit/Jobs/Log selection, else the run under the list
    /// cursor (History / Leaderboard), else the newest job.
    fn current_job_id(&self) -> Option<String> {
        // On the cockpit + the Jobs/Log views the live cursor is `self.selected`
        // over `self.jobs`; honour it so jumping straight to a detail view uses
        // the highlighted job, not just the newest.
        if matches!(self.view, View::Cockpit | View::Jobs | View::Log)
            && let Some(j) = self.selected.selected().and_then(|i| self.jobs.get(i))
        {
            return Some(j.id.clone());
        }
        if self.view == View::Queue
            && let Some(job) = self.queue.selected_job()
        {
            return Some(job);
        }
        // The Experiments view's trial, also in the per-job view its L/G/M
        // opened, so a refresh there keeps that job.
        if (self.view == View::Experiments || self.exp.jumped == Some(self.view))
            && let Some(job) = self.exp.selected_job()
        {
            return Some(job);
        }
        if let Some(r) = self.runs.get(self.list_cursor) {
            return Some(r.job_id.clone());
        }
        self.jobs.first().map(|j| j.id.clone())
    }

    /// Move the cursor in whichever list-style view is active.
    fn move_list(&mut self, delta: isize) {
        if self.view == View::Reset {
            // RESET_ROWS is a fixed, non-empty const slice.
            let len = RESET_ROWS.len() as isize;
            self.reset_cursor = (self.reset_cursor as isize + delta).rem_euclid(len) as usize;
            return;
        }
        let len = self.active_list_len();
        if len == 0 {
            return;
        }
        self.list_cursor = (self.list_cursor as isize + delta).rem_euclid(len as isize) as usize;
    }

    /// Filtered list of recipes against the picker's fuzzy query.
    /// Returns `(idx_in_catalog, score)` pairs sorted by score desc —
    /// indices into the supplied `catalog`. Takes the catalog as a param
    /// (rather than `&self`) so callers can pass `&self.catalog` as a
    /// disjoint-field borrow alongside a `&mut self.overlay` in the
    /// picker handler.
    fn filter_recipes(catalog: &[&'static blut::recipes::RecipeDef], query: &str) -> Vec<usize> {
        use fuzzy_matcher::FuzzyMatcher;
        use fuzzy_matcher::skim::SkimMatcherV2;
        let matcher = SkimMatcherV2::default();
        let mut scored: Vec<(usize, i64)> = catalog
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                if query.is_empty() {
                    Some((i, 0))
                } else {
                    matcher.fuzzy_match(r.name, query).map(|s| (i, s))
                }
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| catalog[a.0].name.cmp(catalog[b.0].name))
        });
        scored.into_iter().map(|(i, _)| i).collect()
    }

    fn open_picker(&mut self) {
        self.overlay = Overlay::Picker {
            query: String::new(),
            cursor: 0,
        };
    }

    fn submit_editor(&mut self) {
        let Overlay::Editor {
            recipe,
            fields,
            raw_mode,
            raw_buffer,
            ..
        } = &self.overlay
        else {
            return;
        };
        let recipe = *recipe;
        // The buffer to launch = the raw JSON when the fallback is on, else
        // the per-field form assembled back into a JSON object.
        let buffer = if *raw_mode {
            raw_buffer.clone()
        } else {
            assemble_fields(fields)
        };
        // U3 (F2): run the SAME schema preflight the CLI does (B/P5) BEFORE
        // launching, so a malformed / wrong-typed / missing arg surfaces a
        // precise message in-TUI and the Editor STAYS OPEN to fix — instead
        // of a detached job that only shows `Failed` minutes later. The
        // catalog holds the recipe's `args_schema_fn`; on any reject we set
        // the status and return without spawning.
        if let Err(msg) = self.validate_editor_args(recipe, &buffer) {
            self.set_status(msg);
            return;
        }
        self.spawn_recipe(recipe, &buffer);
        self.overlay = Overlay::None;
    }

    /// Validate an Editor buffer for `recipe` against its arg schema. `Ok` =
    /// safe to launch; `Err(msg)` is a human-facing reason (bad JSON, or a
    /// schema violation) for the status bar. An unknown recipe / missing
    /// schema is permissive (serde + the CLI compile backstop it).
    fn validate_editor_args(&self, recipe: &str, buffer: &str) -> Result<(), String> {
        let raw: serde_json::Value =
            serde_json::from_str(buffer).map_err(|e| format!("args are not valid JSON: {e}"))?;
        if let Some(def) = self.catalog.iter().find(|r| r.name == recipe) {
            let schema = (def.args_schema_fn)();
            blut::recipes::recipe::validate_args_against_schema(recipe, &schema, &raw)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Toggle the Editor's raw-JSON fallback (Ctrl+R). Form→raw seeds the raw
    /// buffer from the current fields. Raw→form re-parses the raw buffer back
    /// into the fields — but ONLY if it's valid JSON. On a parse error we STAY
    /// in raw mode and set a status, so a malformed raw edit can never silently
    /// flip to a stale form (and then launch stale data) — the user is kept on
    /// the JSON they must fix. No-op unless the Editor overlay is open.
    fn toggle_editor_raw_mode(&mut self) {
        let mut parse_err: Option<String> = None;
        if let Overlay::Editor {
            fields,
            raw_mode,
            raw_buffer,
            ..
        } = &mut self.overlay
        {
            if *raw_mode {
                // raw → form: re-derive field VALUES from the edited JSON,
                // keeping the existing field set + types (a typo'd key doesn't
                // spawn phantom rows); unknown keys are appended as `any`.
                match serde_json::from_str::<serde_json::Value>(raw_buffer) {
                    Ok(serde_json::Value::Object(m)) => {
                        let mut seen = std::collections::HashSet::new();
                        for f in fields.iter_mut() {
                            if let Some(v) = m.get(&f.name) {
                                f.value = value_to_field_text(v);
                            } else {
                                f.value.clear();
                            }
                            seen.insert(f.name.clone());
                        }
                        for (k, v) in &m {
                            if !seen.contains(k) {
                                fields.push(EditorField {
                                    name: k.clone(),
                                    ty: "any".into(),
                                    value: value_to_field_text(v),
                                });
                            }
                        }
                        *raw_mode = false;
                    }
                    Ok(_) => {
                        // Valid JSON but not an object (e.g. a bare array) — the
                        // form can't represent it; keep raw mode + warn.
                        parse_err =
                            Some("raw args must be a JSON object to switch to the form".into());
                    }
                    Err(e) => {
                        // Stay in raw mode so the user fixes the JSON; the form
                        // is never shown with stale values.
                        parse_err = Some(format!("raw JSON invalid ({e}) — staying in raw mode"));
                    }
                }
            } else {
                *raw_buffer = assemble_fields(fields);
                *raw_mode = true;
            }
        }
        if let Some(msg) = parse_err {
            self.set_status(msg);
        }
    }

    /// Open the args Editor overlay for a recipe as a PER-FIELD FORM (F2),
    /// built from the recipe's schema `properties` and seeded with the same
    /// prefill the freeform buffer used: the schema-default template ⊕ the
    /// owning cookbook's domain overlay (E2). The serde defaults are the
    /// single source; the overlay only adds domain paths + curated
    /// non-default starts on top. Keeps blut-core domain-agnostic — no
    /// hardcoded paths.
    fn open_editor(&mut self, recipe: &'static blut::recipes::RecipeDef) {
        // The prefill JSON is the source of the seed VALUES; the schema's
        // `properties` is the source of the field SET + per-field type hints.
        let prefill = self.registry.prefill_args(recipe.name);
        let schema = (recipe.args_schema_fn)();
        let fields = build_fields(&schema, &prefill);
        // raw_buffer mirrors the form so flipping to the raw fallback starts
        // from the same content the form shows.
        let raw_buffer = assemble_fields(&fields);
        self.overlay = Overlay::Editor {
            recipe: recipe.name,
            fields,
            focus: 0,
            raw_mode: false,
            raw_buffer,
        };
    }

    /// Open the kind-filtered dataset picker for a recipe (F3/U5). Queries
    /// `datasets_db` for datasets whose `kind` matches the recipe's
    /// `input_kinds`, then floats the selectable list. A recipe with EMPTY
    /// `input_kinds` (graph-input, no dataset to pick) skips straight to the
    /// args editor — unchanged from before this feature. If the db can't be
    /// opened (e.g. no datasets registered yet) we degrade to the editor with
    /// a status note rather than blocking the launch.
    fn open_dataset_picker(&mut self, recipe: &'static blut::recipes::RecipeDef) {
        if recipe.input_kinds.is_empty() {
            self.open_editor(recipe);
            return;
        }
        let datasets = match blut::datasets_db::open()
            .and_then(|conn| blut::datasets_db::list_by_kinds(&conn, recipe.input_kinds))
        {
            Ok(rows) => rows
                .into_iter()
                .map(|r| DatasetChoice {
                    name: r.name,
                    kind: r.kind,
                    source_path: r.source_path.to_string_lossy().into_owned(),
                    n_examples: r.n_examples,
                })
                .collect::<Vec<_>>(),
            Err(e) => {
                // No registry / no matching datasets is not an error worth
                // blocking on — fall through to the editor so the operator can
                // still type a path by hand.
                self.set_status(format!(
                    "dataset picker: {e}; opening args editor (set the input by hand)"
                ));
                self.open_editor(recipe);
                return;
            }
        };
        if datasets.is_empty() {
            self.set_status(format!(
                "no datasets of kind [{}] registered — opening args editor",
                recipe.input_kinds.join(", ")
            ));
            self.open_editor(recipe);
            return;
        }
        self.overlay = Overlay::DatasetPicker {
            recipe,
            datasets,
            cursor: 0,
        };
    }

    /// A dataset was picked in the DatasetPicker (F3): inject it into the
    /// recipe's input arg, then open the per-field editor. The injection
    /// target is schema-driven — the recipe's args schema decides which field
    /// receives the dataset. A `registered_name` field (the
    /// `materialize_dataset_path` convention) gets the dataset's registered
    /// NAME, so the stage re-resolves + re-hashes it from `datasets_db` at run
    /// time; otherwise a `path` / `input` / `dataset` / `lma_root` field gets
    /// the dataset's `source_path`. If the schema declares none of those we
    /// still open the editor (the operator wires the input by hand) and note it
    /// in the status bar. The chosen value is layered onto the prefill so the
    /// editor opens with the dataset already filled in.
    fn pick_dataset(&mut self, recipe: &'static blut::recipes::RecipeDef, choice: &DatasetChoice) {
        let schema = (recipe.args_schema_fn)();
        let prop_names = schema_prop_names(&schema);
        // Prefer the registered-name convention; fall back to a path arg.
        let (field, value) = if prop_names.iter().any(|n| n == "registered_name") {
            ("registered_name", choice.name.clone())
        } else if let Some(p) = ["path", "input", "dataset", "lma_root"]
            .into_iter()
            .find(|c| prop_names.iter().any(|n| n == c))
        {
            (p, choice.source_path.clone())
        } else {
            // No obvious input arg in the schema — open the editor anyway so
            // the launch isn't blocked, and tell the operator.
            self.set_status(format!(
                "picked '{}' but recipe '{}' has no registered_name/path arg — set the input by hand",
                choice.name, recipe.name
            ));
            self.open_editor(recipe);
            return;
        };
        // Build the editor from prefill, then overwrite the input field's row
        // value with the picked dataset.
        self.open_editor(recipe);
        if let Overlay::Editor {
            fields, raw_buffer, ..
        } = &mut self.overlay
        {
            if let Some(row) = fields.iter_mut().find(|f| f.name == field) {
                row.value = value.clone();
            } else {
                // The schema-default template may have omitted an optional
                // field with no default; add it so the picked dataset is
                // actually carried into the args.
                fields.push(EditorField {
                    name: field.to_string(),
                    ty: schema_field_type(&schema, field),
                    value: value.clone(),
                });
            }
            *raw_buffer = assemble_fields(fields);
            self.set_status(format!(
                "input: {field} = '{value}' (from dataset '{}')",
                choice.name
            ));
        }
    }

    /// Spawn `<this binary> recipe run <name> --args '<json>'` as a child.
    /// Recipes come from the registry this binary was built with, so only
    /// this binary can run them; the recipe is a process of its own so the
    /// run outlives a cockpit that quits. The status bar reports the pid; the
    /// new job appears on a later refresh, and a run that exits non-zero is
    /// reported by [`Self::report_outcomes`] rather than lost.
    fn spawn_recipe(&mut self, name: &str, args_json: &str) {
        let exe = (self.recipe_exe)();
        match std::process::Command::new(exe)
            .args(["recipe", "run", name, "--args", args_json])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => {
                self.set_status(format!(
                    "spawned '{name}' (pid {}) — focusing its log when it appears…",
                    child.id()
                ));
                self.recipe_children.push((name.to_string(), child));
                // F1: remember the current newest job so refresh_jobs can
                // detect the new one (which lands at index 0, newest-first)
                // and jump straight to its live status.jsonl tail.
                self.focus_baseline_top = self.jobs.first().map(|j| j.id.clone());
                self.pending_focus = true;
                self.focus_ticks_left = FOCUS_GIVE_UP_TICKS;
            }
            Err(e) => self.set_status(format!("spawn '{name}' failed: {e}")),
        }
    }

    /// Auto-assigned recipe hotkeys. Builds the menu dynamically from
    /// the injected catalog (sorted by category + name), assigning hotkeys from
    /// the pool `1..9, then a..z` skipping the reserved keys (q quit,
    /// r refresh, x cancel (c stays reserved: the console's cookbook
    /// selector), R custom-recipe-picker, j/k vi navigation,
    /// l reserved for U3 log toggle). Recipes beyond the available
    /// hotkeys still show in the menu but require `R` to launch.
    fn recipe_menu(
        catalog: &[&'static blut::recipes::RecipeDef],
    ) -> Vec<(Option<char>, &'static blut::recipes::RecipeDef)> {
        // Menu order = each course's pipeline position (ADR 0055).
        // `Course::order()` is a compiler-forced exhaustive match, so a
        // newly-added course can't silently drop to the bottom here.
        let mut sorted: Vec<&'static blut::recipes::RecipeDef> = catalog.to_vec();
        sorted.sort_by(|a, b| {
            a.category
                .order()
                .cmp(&b.category.order())
                .then_with(|| a.name.cmp(b.name))
        });
        // Reserved keys: the cockpit built-ins (q/r/x/R, and c), vi nav (j/k/l), and
        // back-nav (b) — excluded from the recipe-hotkey pool so a recipe can
        // never shadow a navigation key (lowercase + uppercase both reserved).
        // Plus every character the overview's keymap binds, so a new key in
        // the table can never be shadowed by a recipe.
        let mut reserved: Vec<char> =
            vec!['q', 'Q', 'r', 'R', 'c', 'C', 'x', 'j', 'k', 'l', 'b', 'B'];
        reserved.extend(keymap::overview_chars());
        let mut pool: Vec<char> = ('1'..='9').collect();
        pool.extend('a'..='z');
        pool.retain(|c| !reserved.contains(c));
        let mut menu = Vec::with_capacity(sorted.len());
        let mut pool_iter = pool.into_iter();
        for r in sorted {
            menu.push((pool_iter.next(), r));
        }
        menu
    }

    /// Read the jobs store now (on this thread) and take it in.
    fn refresh_jobs(&mut self) {
        let read = refresh::read_jobs();
        self.apply_jobs(read);
    }

    /// Take in a read of the jobs store: keep the selection in range and
    /// finish a pending post-spawn auto-focus.
    fn apply_jobs(&mut self, read: Result<Vec<JobSummary>, String>) {
        match read {
            Ok(js) => {
                self.jobs = js;
                if self.jobs.is_empty() {
                    self.selected.select(None);
                } else {
                    let cur = self.selected.selected().unwrap_or(0);
                    self.selected.select(Some(cur.min(self.jobs.len() - 1)));
                }
                // F1: a TUI-launched spawn is pending focus — when its job
                // surfaces (a new newest id at index 0, distinct from the
                // pre-spawn baseline), select it + jump to the Log tail.
                if self.pending_focus {
                    let appeared = self
                        .jobs
                        .first()
                        .is_some_and(|top| Some(&top.id) != self.focus_baseline_top.as_ref());
                    if appeared {
                        self.pending_focus = false;
                        self.selected.select(Some(0));
                        self.set_view(View::Log);
                        self.refresh_log();
                    } else {
                        // Bound the wait: give up after FOCUS_GIVE_UP_TICKS so a
                        // spawn whose job never surfaces can't hijack focus onto
                        // an unrelated job that appears much later.
                        self.focus_ticks_left = self.focus_ticks_left.saturating_sub(1);
                        if self.focus_ticks_left == 0 {
                            self.pending_focus = false;
                        }
                    }
                }
            }
            Err(e) => self.set_status(format!("list_jobs failed: {e}")),
        }
    }

    /// Re-read the selected job's log now (on this thread): on a key that
    /// selects or opens a job.
    fn refresh_log(&mut self) {
        let Some(idx) = self.selected.selected() else {
            self.log_lines.clear();
            self.log_job_id = None;
            return;
        };
        let Some(job) = self.jobs.get(idx) else {
            return;
        };
        let id = job.id.clone();
        self.log_lines = refresh::read_log(&id);
        self.log_job_id = Some(id);
    }

    fn move_selection(&mut self, delta: isize) {
        if self.jobs.is_empty() {
            self.selected.select(None);
            return;
        }
        let n = self.jobs.len() as isize;
        let cur = self.selected.selected().unwrap_or(0) as isize;
        let next = ((cur + delta).rem_euclid(n)) as usize;
        self.selected.select(Some(next));
        self.refresh_log();
    }

    fn set_status(&mut self, msg: impl Into<String>) {
        self.status_msg = Some((msg.into(), Instant::now()));
    }

    /// The view Esc and `b` return to: the cockpit on a cookbook's surface,
    /// the console on the engine's.
    fn home_view(&self) -> View {
        if self.cookbook_mode {
            View::Cockpit
        } else {
            View::Console
        }
    }

    /// `x`: ask before cancelling the selected job. Only a live job (running,
    /// queued or paused) can be cancelled; the next key answers the y/N.
    fn cancel_selected(&mut self) {
        let Some(idx) = self.selected.selected() else {
            self.set_status("no job selected");
            return;
        };
        let Some(job) = self.jobs.get(idx) else {
            self.set_status("no job selected");
            return;
        };
        if !job.state.is_live() {
            self.set_status(format!(
                "job {} is {} — nothing to cancel",
                job.id,
                job.state.as_str()
            ));
            return;
        }
        let id = job.id.clone();
        self.set_status(format!("cancel job {id}? y confirms"));
        self.cancel_confirm = Some(id);
    }

    /// Cancel `job` in-process through `blut::cancel_origin::cancel_by_user`,
    /// as the Queue view does, on a blocking thread when the cockpit's runtime
    /// is there. The status line says what was started; the engine's real
    /// answer (`cancelled job …` or why not) replaces it when it arrives.
    fn start_cancel(&mut self, job: String) {
        let started = self.queue.start(queue_view::QueueAction {
            kind: queue_view::ActionKind::Cancel,
            job,
            node: None,
        });
        self.set_status(started);
        self.report_outcomes();
    }

    /// Put the outcomes of finished cancels, pauses and recipe runs on the
    /// status line. Cheap (a channel drain and `try_wait`), so the run loop
    /// calls it every pass.
    fn report_outcomes(&mut self) {
        let mut done = self.queue.take_outcomes();
        self.recipe_children
            .retain_mut(|(name, child)| match child.try_wait() {
                Ok(None) => true,
                Ok(Some(status)) if status.success() => false,
                Ok(Some(status)) => {
                    done.push(format!("recipe run '{name}' failed ({status})"));
                    false
                }
                Err(e) => {
                    done.push(format!("recipe run '{name}': {e}"));
                    false
                }
            });
        if !done.is_empty() {
            self.set_status(done.join("; "));
        }
    }

    /// Refresh every live data source (jobs, system probes, console model,
    /// log tail, the active view's data) now, on this thread: for `r` and the
    /// headless paths. The run loop's periodic refresh is
    /// [`Self::start_refresh`], which reads off the UI thread.
    fn refresh_all(&mut self) {
        let gathered = refresh::gather(self.refresh_request());
        self.apply_gathered(gathered);
        self.last_refresh = Instant::now();
    }

    /// Open the Queue view; Esc and `b` return to the view it was opened from.
    fn open_queue(&mut self) {
        if self.view != View::Queue {
            self.queue.back = self.view;
        }
        self.set_view(View::Queue);
    }

    /// Toggle the run under the list cursor in/out of the Compare selection
    /// (History / Leaderboard views). Capped at 3 marks. `marked` holds job
    /// ids.
    fn toggle_mark(&mut self) {
        let Some(row) = self.runs.get(self.list_cursor) else {
            return;
        };
        let id = row.job_id.clone();
        if let Some(pos) = self.marked.iter().position(|n| *n == id) {
            self.marked.remove(pos);
            self.set_status(format!("unmarked {id}"));
        } else if self.marked.len() >= 3 {
            self.set_status("compare holds at most 3 runs — unmark one first");
        } else {
            self.marked.push(id.clone());
            self.set_status(format!("marked {id} for compare ({}/3)", self.marked.len()));
        }
    }

    /// Enter on a Maintenance row: ask in the confirm modal; `y` there runs
    /// it ([`Self::run_reset`]).
    fn fire_reset(&mut self) {
        let Some(action) = RESET_ROWS.get(self.reset_cursor).copied() else {
            return;
        };
        self.reset_confirm = Some(action);
    }

    /// Run a confirmed Maintenance action.
    fn run_reset(&mut self, action: views::ResetAction) {
        let job = self.current_job_id();
        let msg = views::reset(action, job.as_deref());
        self.set_status(msg);
    }

    /// The metric to rank runs by: the primary metric the cookbooks declare
    /// for their recipes (`Cookbook::primary_metric`), the one most recipes
    /// share when they differ (ties by name); `loss`, lower better, when no
    /// cookbook names one. Its direction is the cookbook's metric definition,
    /// else lower is better.
    fn rank_metric_of(
        registry: &blut::framework::Catalog,
        catalog: &[&'static blut::recipes::RecipeDef],
    ) -> (String, bool) {
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for r in catalog {
            if let Some(m) = registry.primary_metric(r.name) {
                *counts.entry(m).or_default() += 1;
            }
        }
        let metric = counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(m, _)| m)
            .unwrap_or_else(|| views::DEFAULT_METRIC.to_string());
        let maximize = registry.metric_maximizes(&metric).unwrap_or(false);
        (metric, maximize)
    }

    /// Where a key press lands: the view, and the Experiments view's level.
    fn key_ctx(&self) -> keymap::Ctx {
        use keymap::Ctx;
        match self.view {
            View::Console => Ctx::Console,
            View::Cockpit => Ctx::Overview,
            View::Jobs => Ctx::Jobs,
            View::Log => Ctx::Log,
            View::System => Ctx::System,
            View::History | View::Leaderboard => Ctx::Runs,
            View::Compare => Ctx::Compare,
            View::Dag | View::Lineage | View::Metrics => Ctx::Panel,
            View::Artifacts => Ctx::Artifacts,
            View::Catalog => Ctx::Catalog,
            View::Reset => Ctx::Reset,
            View::Node => Ctx::Node,
            View::Queue => Ctx::Queue,
            View::Experiments => self.exp.key_ctx(),
        }
    }

    /// The number of console tabs shown (the Privacy tab only with data).
    fn console_tabs(&self) -> usize {
        console::ConsoleTab::visible(&self.console).len()
    }

    /// The legend of the status bar, from the keymap.
    fn legend(&self) -> String {
        keymap::legend(self.key_ctx(), self.console_tabs())
    }
}

// ── F2 per-field form helpers (free fns, schema/JSON only) ──────────────
//
// These bridge the recipe's args JSON schema + the prefill JSON to the
// editable form rows and back. They are pure (no &self) so the render code
// and the key handler can call them with disjoint borrows.

/// Resolve a `schema_of`-shaped schema (`{"$ref":"#/definitions/<Name>",
/// "definitions":{…}}`) to its root args object (the `<Name>` definition,
/// falling back to `"Args"`). Mirrors `recipe::schema_root` (which is
/// private to that module).
fn schema_args_root(
    schema: &serde_json::Value,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    let defs = schema.get("definitions").and_then(|d| d.as_object());
    if let Some(defs) = defs {
        let name = schema
            .get("$ref")
            .and_then(|r| r.as_str())
            .and_then(|r| r.rsplit('/').next())
            .unwrap_or("Args");
        if let Some(obj) = defs
            .get(name)
            .or_else(|| defs.get("Args"))
            .and_then(|d| d.as_object())
        {
            return Some(obj);
        }
    }
    // An inline (non-$ref) object schema — used by fixtures + simple recipes.
    schema.as_object().filter(|o| o.contains_key("properties"))
}

/// Ordered list of the recipe schema's top-level property names. Used by the
/// dataset-picker injection to find the recipe's input arg.
fn schema_prop_names(schema: &serde_json::Value) -> Vec<String> {
    schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
        .map(|props| props.keys().cloned().collect())
        .unwrap_or_default()
}

/// The scalar `type` string a schema declares for `field` (e.g. `"number"`),
/// or `"any"` when it declares none / a union (`Option<T>` → `["T","null"]`).
fn schema_field_type(schema: &serde_json::Value, field: &str) -> String {
    schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(field))
        .and_then(|d| d.get("type"))
        .and_then(|t| t.as_str())
        .map(String::from)
        .unwrap_or_else(|| "any".into())
}

/// Build the per-field form rows for a recipe from its schema `properties`,
/// seeding each row's value from the prefill JSON (the schema-default
/// template ⊕ cookbook overlay). Field ORDER follows the schema's
/// `properties` order so the form reads like the recipe's `Args` struct.
/// A field present in the prefill but absent from `properties` (e.g. an
/// overlay-only key) is appended after the declared fields so nothing the
/// prefill set is silently dropped.
fn build_fields(schema: &serde_json::Value, prefill: &str) -> Vec<EditorField> {
    let prefill_obj: serde_json::Map<String, serde_json::Value> =
        match serde_json::from_str::<serde_json::Value>(prefill) {
            Ok(serde_json::Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
    let mut rows = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(props) = schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
    {
        for (name, def) in props {
            let ty = def
                .get("type")
                .and_then(|t| t.as_str())
                .map(String::from)
                .unwrap_or_else(|| "any".into());
            // Seed from the prefill value (already the merged default), else
            // leave blank — a blank optional field is omitted on assembly.
            let value = prefill_obj
                .get(name)
                .map(value_to_field_text)
                .unwrap_or_default();
            rows.push(EditorField {
                name: name.clone(),
                ty,
                value,
            });
            seen.insert(name.clone());
        }
    }
    // Overlay-only / extra prefill keys not declared in the schema.
    for (name, v) in &prefill_obj {
        if !seen.contains(name) {
            rows.push(EditorField {
                name: name.clone(),
                ty: "any".into(),
                value: value_to_field_text(v),
            });
        }
    }
    rows
}

/// Render a JSON value as the text a form row shows. Strings drop their
/// surrounding quotes (the operator edits the raw text); everything else is
/// its compact JSON form (so `true` / `8` / `["a","b"]` round-trip).
fn value_to_field_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Parse a form row's text back into a typed JSON value, guided by the
/// field's schema `type`. The point is to NOT make every value a string:
///   * `number`/`integer` → a JSON number (falls back to a string if the
///     text isn't numeric, so the schema preflight reports the precise
///     "expected number, got string" rather than a parse panic);
///   * `boolean` → `true`/`false` (case-insensitive), else string;
///   * `array`/`object` → parsed JSON (else string, so malformed JSON is
///     caught by the preflight, not here);
///   * `string` → the text verbatim;
///   * `any`/union → best-effort `serde_json::from_str`, else a string (so
///     an Option<number> typed `8` becomes `8`, while free text stays text).
fn field_value_json(ty: &str, text: &str) -> serde_json::Value {
    use serde_json::Value;
    let t = text.trim();
    match ty {
        "string" => Value::String(text.to_string()),
        "number" | "integer" => serde_json::from_str::<serde_json::Number>(t)
            .map(Value::Number)
            .unwrap_or_else(|_| Value::String(text.to_string())),
        "boolean" => match t.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(text.to_string()),
        },
        "array" | "object" => {
            serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(text.to_string()))
        }
        // "any" / unknown / union (Option) — try JSON, fall back to string.
        _ => serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(text.to_string())),
    }
}

/// Assemble the form rows back into a pretty-printed args JSON object. A row
/// left BLANK is omitted (so an untouched optional field doesn't force a
/// `null` / empty value into the args — the recipe's serde default applies).
/// Blank strings are omitted too; a recipe that genuinely needs an empty
/// string is vanishingly rare and the raw-JSON fallback covers it.
fn assemble_fields(fields: &[EditorField]) -> String {
    let mut map = serde_json::Map::new();
    for f in fields {
        if f.value.trim().is_empty() {
            continue;
        }
        map.insert(f.name.clone(), field_value_json(&f.ty, &f.value));
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".into())
}

/// Entrypoint registered as `blut tui`. The caller (the cookbook binary)
/// supplies the composed cookbook [`blut::framework::cookbook::Catalog`]; the cockpit's recipe
/// catalog comes from it, not a static slice.
/// Why the console/cockpit event loop returned.
pub enum ConsoleOutcome {
    /// The operator quit BLUT.
    Quit,
    /// The operator chose to open a cookbook's TUI from the console selector —
    /// the index into [`blut::framework::Catalog::cookbook_tuis`]. The CLI
    /// launches that TUI, then re-enters the console.
    OpenCookbookTui(usize),
}

/// Open the BLUT engine console (the default surface). Returns whether the
/// operator quit or asked to launch a cookbook's TUI; the CLI owns the
/// console↔cookbook loop so the registry survives across launches.
pub async fn run(registry: std::sync::Arc<blut::framework::Catalog>) -> Result<ConsoleOutcome> {
    run_surface(registry, View::Console).await
}

/// Open a cookbook's built-in training cockpit (the retired surface, now a
/// cookbook's TUI — see [`blut::framework::CookbookTui`]). Owns the terminal
/// for its lifetime; returns when the operator leaves the cockpit.
pub async fn run_cockpit(registry: std::sync::Arc<blut::framework::Catalog>) -> Result<()> {
    run_surface(registry, View::Cockpit).await.map(|_| ())
}

/// The BLUT interactive entry point: open the console, and whenever the operator
/// picks a cookbook's TUI from the selector, launch it and return to the console
/// on exit. The registry is shared (`Arc`) so it survives across launches. Loops
/// until the operator quits BLUT from the console.
pub async fn run_console_loop(registry: std::sync::Arc<blut::framework::Catalog>) -> Result<()> {
    loop {
        match run(registry.clone()).await? {
            ConsoleOutcome::Quit => return Ok(()),
            ConsoleOutcome::OpenCookbookTui(idx) => {
                // Re-detect each time: the list is cheap and stable per registry.
                if let Some(t) = registry.cookbook_tuis().get(idx) {
                    t.run(registry.clone()).await?;
                }
            }
        }
    }
}

/// The one-liner a cookbook binary passes to `blut::cli::run_with_tui` to get
/// the in-process cockpit over its live registry (ADR 0083 M2):
///
/// ```ignore
/// blut::cli::run_with_tui(reg, Some(blut_tui::hook())).await
/// ```
pub fn hook() -> blut::cli::TuiHook {
    blut::cli::TuiHook {
        console: |reg| Box::pin(run_console_loop(reg)),
        check,
    }
}

/// Shared terminal setup/teardown around [`run_app`], parameterised by the
/// surface it opens on.
async fn run_surface(
    registry: std::sync::Arc<blut::framework::Catalog>,
    initial_view: View,
) -> Result<ConsoleOutcome> {
    // Detect NO_COLOR / TERM=dumb / locale once before the first draw so
    // every theme getter returns the right style.
    theme::detect("auto", "auto");
    // Without a terminal, raw mode fails with a bare errno ("No such device or
    // address"); say what is actually wrong and what to run instead.
    {
        use std::io::IsTerminal;
        if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
            anyhow::bail!(
                "the cockpit needs an interactive terminal (stdin and stdout are not \
                 both a TTY); for a headless self-check run `blut tui --check`"
            );
        }
    }
    enable_raw_mode().context("enable raw mode")?;
    let mut stdout = io::stdout();
    // No mouse capture: no mouse event is handled, and capturing the mouse
    // takes the terminal's own text selection away from the operator.
    execute!(stdout, EnterAlternateScreen).context("alt screen")?;
    let backend = CrosstermBackend::new(stdout);
    let mut term = Terminal::new(backend).context("terminal")?;

    let result = run_app(&mut term, registry, initial_view).await;

    // Always restore the terminal, even on error.
    disable_raw_mode().ok();
    execute!(term.backend_mut(), LeaveAlternateScreen).ok();
    term.show_cursor().ok();
    result
}

/// `blut tui --check` (P12 / F6): a REAL self-check in the shipped binary, not a
/// unit-test-only affordance. Builds the App from the live registry and renders
/// every view headless to a `TestBackend`, asserting each produces a non-blank
/// buffer; exits 0 on success. Lets CI / an operator verify the cockpit builds
/// + every view draws without entering raw mode.
pub fn check(registry: impl Into<std::sync::Arc<blut::framework::Catalog>>) -> Result<()> {
    use ratatui::backend::TestBackend;
    let views = [
        View::Console,
        View::Cockpit,
        View::Jobs,
        View::Log,
        View::System,
        View::History,
        View::Leaderboard,
        View::Compare,
        View::Dag,
        View::Lineage,
        View::Artifacts,
        View::Metrics,
        View::Catalog,
        View::Reset,
        View::Queue,
        View::Experiments,
        View::Node,
    ];
    let mut app = App::new(registry);
    app.refresh_jobs();
    let mut term = Terminal::new(TestBackend::new(120, 40)).context("test terminal")?;
    for view in views {
        app.view = view;
        term.draw(|f| draw(f, &mut app))
            .with_context(|| format!("draw view {view:?}"))?;
        let blank = term
            .backend()
            .buffer()
            .content()
            .iter()
            .all(|c| c.symbol().trim().is_empty());
        if blank {
            anyhow::bail!("tui --check: view {view:?} rendered a completely blank buffer");
        }
    }

    // Render every console drill-down tab (Home/Plan/…/Build) so the Build tab's
    // ingredient palette + canvas paint against the LIVE registry, not just the
    // empty-palette unit fixture.
    app.view = View::Console;
    let mut tabs_checked = 0usize;
    for d in ['0', '1', '2', '3', '4', '5', '6', '7'] {
        if let Some(tab) = console::ConsoleTab::from_digit(d, &app.console) {
            app.console_tab = tab;
            term.draw(|f| draw(f, &mut app))
                .with_context(|| format!("draw console tab {tab:?}"))?;
            tabs_checked += 1;
        }
    }
    app.console_tab = console::ConsoleTab::Home;

    // Also render every modal OVERLAY headless so a future break in the recipe
    // Picker, the F2 per-field args form (+ its raw-JSON fallback), or the F3
    // dataset picker is caught by `tui --check`, not just by unit tests.
    app.view = View::Cockpit;
    let mut overlays_checked = 0usize;
    // Recipe picker.
    app.open_picker();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Picker")?;
    // The per-field form + raw fallback + dataset picker need a recipe; only
    // exercise them when the live catalog has one (blut-core's bare registry
    // may be empty — then the overlay paths are covered by the unit fixtures).
    if let Some(recipe) = app.catalog.first().copied() {
        app.open_editor(recipe);
        overlays_checked += render_overlay_check(&mut term, &mut app, "Editor(form)")?;
        // Flip to the raw-JSON fallback and render that surface too.
        if let Overlay::Editor {
            raw_mode,
            raw_buffer,
            fields,
            ..
        } = &mut app.overlay
        {
            *raw_buffer = assemble_fields(fields);
            *raw_mode = true;
        }
        overlays_checked += render_overlay_check(&mut term, &mut app, "Editor(raw)")?;
        // Dataset picker with a synthetic row (no DB touch) so the draw path
        // is exercised even on a box with no registered datasets.
        app.overlay = Overlay::DatasetPicker {
            recipe,
            datasets: vec![DatasetChoice {
                name: "example".into(),
                kind: recipe
                    .input_kinds
                    .first()
                    .copied()
                    .unwrap_or("dataset")
                    .into(),
                source_path: "/path/to/example.jsonl".into(),
                n_examples: 1,
            }],
            cursor: 0,
        };
        overlays_checked += render_overlay_check(&mut term, &mut app, "DatasetPicker")?;
    }
    // The key help.
    app.overlay = Overlay::Help {
        ctx: keymap::Ctx::Overview,
    };
    overlays_checked += render_overlay_check(&mut term, &mut app, "Help")?;
    app.overlay = Overlay::None;
    // The job-cancel and Maintenance confirm modals.
    app.cancel_confirm = Some("20261221-000000-000000000".into());
    overlays_checked += render_overlay_check(&mut term, &mut app, "Cancel(confirm)")?;
    app.cancel_confirm = None;
    app.view = View::Reset;
    app.reset_confirm = RESET_ROWS.first().copied();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Reset(confirm)")?;
    app.reset_confirm = None;
    // The Queue view with rows and its y/N confirm, from a built-in sample:
    // the check never reads this host's queue.
    app.view = View::Queue;
    app.queue = queue_view::QueueView::sample();
    overlays_checked += render_overlay_check(&mut term, &mut app, "Queue(confirm)")?;
    app.queue = queue_view::QueueView::new();
    // Every level of the Experiments view, from its built-in sample: the check
    // never reads this host's experiment ledger.
    app.view = View::Experiments;
    app.exp = exp_view::ExpView::sample()
        .map_err(|e| anyhow::anyhow!("tui --check: the Experiments sample: {e}"))?;
    for level in exp_view::Level::ALL {
        app.exp.level = level;
        overlays_checked +=
            render_overlay_check(&mut term, &mut app, &format!("Experiments({level:?})"))?;
    }
    app.exp = exp_view::ExpView::new();

    println!(
        "blut tui --check: OK ({} views + {tabs_checked} console tabs + {overlays_checked} overlays render)",
        views.len()
    );
    Ok(())
}

/// Render the current frame (whatever overlay is set on `app`) to the test
/// backend and assert it isn't completely blank. Returns 1 so callers can sum
/// a count. Helper for [`check`] so the overlay smoke-checks stay DRY.
fn render_overlay_check(
    term: &mut Terminal<ratatui::backend::TestBackend>,
    app: &mut App,
    label: &str,
) -> Result<usize> {
    term.draw(|f| draw(f, app))
        .with_context(|| format!("draw overlay {label}"))?;
    let blank = term
        .backend()
        .buffer()
        .content()
        .iter()
        .all(|c| c.symbol().trim().is_empty());
    if blank {
        anyhow::bail!("tui --check: overlay {label} rendered a completely blank buffer");
    }
    Ok(1)
}

async fn run_app<B: ratatui::backend::Backend>(
    term: &mut Terminal<B>,
    registry: std::sync::Arc<blut::framework::Catalog>,
    initial_view: View,
) -> Result<ConsoleOutcome> {
    let mut app = App::new(registry);
    app.view = initial_view;
    app.cookbook_mode = initial_view != View::Console;
    app.refresh_jobs();
    app.refresh_log();
    app.start_refresh();

    while !app.quit {
        // Stale status banner cleared after 3 s.
        // A pending y/N keeps its question up.
        if let Some((_, when)) = &app.status_msg
            && app.cancel_confirm.is_none()
            && when.elapsed() > Duration::from_secs(3)
        {
            app.status_msg = None;
        }
        // Periodic auto-refresh: jobs + system + console + log + the ACTIVE
        // view's data, so a running job's DAG / Metrics / Lineage / Artifacts
        // panels stay live without a manual `r`. The reads run on a blocking
        // thread (`start_refresh` stamps `last_refresh`); a finished one is
        // swapped in here, so no frame waits on a disk or GPU probe.
        app.report_outcomes();
        app.poll_refresh();
        if app.last_refresh.elapsed() >= REFRESH_TICK {
            app.start_refresh();
        }

        term.draw(|f| draw(f, &mut app))
            .map_err(|e| anyhow::anyhow!("draw: {e}"))?;

        // Poll with a short deadline so the loop body runs at refresh
        // cadence even when no key is pressed.
        if event::poll(Duration::from_millis(200))
            .map_err(|e| anyhow::anyhow!("event::poll: {e}"))?
            && let Event::Key(k) = event::read().map_err(|e| anyhow::anyhow!("event::read: {e}"))?
        {
            handle_key(&mut app, k);
        }
    }
    Ok(match app.launch_cookbook {
        Some(idx) => ConsoleOutcome::OpenCookbookTui(idx),
        None => ConsoleOutcome::Quit,
    })
}

fn handle_key(app: &mut App, k: event::KeyEvent) {
    // Ctrl-C always quits, regardless of overlay state.
    if k.modifiers.contains(KeyModifiers::CONTROL) && matches!(k.code, KeyCode::Char('c')) {
        app.quit = true;
        return;
    }
    match &mut app.overlay {
        // Any key closes the key help.
        Overlay::Help { .. } => app.overlay = Overlay::None,
        Overlay::CookbookPicker { cursor, items } => match k.code {
            // Esc stays in BLUT (the console is the whole surface).
            KeyCode::Esc => app.overlay = Overlay::None,
            KeyCode::Up | KeyCode::Char('k') => *cursor = cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                let last = items.len().saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Enter => {
                // Copy the index out so the `app.overlay` borrow ends before we
                // mutate `app`; quitting the loop makes run_app return
                // OpenCookbookTui(idx) and the CLI launches that cookbook's TUI.
                let idx = *cursor;
                app.overlay = Overlay::None;
                app.launch_cookbook = Some(idx);
                app.quit = true;
            }
            _ => {}
        },
        Overlay::Editor {
            fields,
            focus,
            raw_mode,
            raw_buffer,
            ..
        } => {
            // Ctrl+R toggles the raw-JSON fallback (F2 keeps a raw escape
            // hatch, but the per-field form is the default). Handled in a
            // method so a parse failure on raw→form can set a status message
            // (needs &mut self, not just the overlay borrow).
            if matches!(k.code, KeyCode::Char('r')) && k.modifiers.contains(KeyModifiers::CONTROL) {
                app.toggle_editor_raw_mode();
                return;
            }
            if *raw_mode {
                // Freeform JSON buffer (the fallback). Same keys as the old
                // single-buffer editor: type / Backspace edit, Enter inserts a
                // newline, Ctrl/Shift+Enter submits, Esc cancels.
                match k.code {
                    KeyCode::Esc => app.overlay = Overlay::None,
                    KeyCode::Enter
                        if k.modifiers.contains(KeyModifiers::CONTROL)
                            || k.modifiers.contains(KeyModifiers::SHIFT) =>
                    {
                        app.submit_editor();
                    }
                    KeyCode::Enter | KeyCode::Char('\n') => raw_buffer.push('\n'),
                    KeyCode::Backspace => {
                        raw_buffer.pop();
                    }
                    KeyCode::Char(c) => raw_buffer.push(c),
                    _ => {}
                }
            } else {
                // Per-field form (DEFAULT). ↑↓/Tab move between rows; typing
                // edits the focused row's value; Backspace deletes a char;
                // Ctrl/Shift+Enter (or plain Enter) submits.
                let n = fields.len();
                match k.code {
                    KeyCode::Esc => app.overlay = Overlay::None,
                    KeyCode::Up => {
                        if n > 0 {
                            *focus = (*focus + n - 1) % n;
                        }
                    }
                    KeyCode::Down | KeyCode::Tab => {
                        if n > 0 {
                            *focus = (*focus + 1) % n;
                        }
                    }
                    KeyCode::BackTab => {
                        if n > 0 {
                            *focus = (*focus + n - 1) % n;
                        }
                    }
                    KeyCode::Enter => app.submit_editor(),
                    KeyCode::Backspace => {
                        if let Some(f) = fields.get_mut(*focus) {
                            f.value.pop();
                        }
                    }
                    KeyCode::Char(c) => {
                        if let Some(f) = fields.get_mut(*focus) {
                            f.value.push(c);
                        }
                    }
                    _ => {}
                }
            }
        }
        Overlay::DatasetPicker {
            recipe,
            datasets,
            cursor,
        } => match k.code {
            // Esc SKIPS the picker → open the editor with no dataset injected
            // (recipe input typed by hand). Matches the "Esc to skip" contract.
            KeyCode::Esc => {
                let recipe = *recipe;
                app.open_editor(recipe);
            }
            KeyCode::Up | KeyCode::Char('k') => *cursor = cursor.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                let last = datasets.len().saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Enter => {
                let recipe = *recipe;
                if let Some(choice) = datasets.get(*cursor).cloned() {
                    app.pick_dataset(recipe, &choice);
                }
            }
            _ => {}
        },
        Overlay::Picker { query, cursor } => match k.code {
            KeyCode::Esc => app.overlay = Overlay::None,
            KeyCode::Up | KeyCode::Char('k') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                *cursor = cursor.saturating_sub(1)
            }
            KeyCode::Down | KeyCode::Char('j') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                // TUI-07: clamp to the last filtered row so Down-past-end
                // stays in range (and Enter never no-ops on a phantom row).
                let last = App::filter_recipes(&app.catalog, query)
                    .len()
                    .saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Up => *cursor = cursor.saturating_sub(1),
            KeyCode::Down => {
                // TUI-07: clamp to the last filtered row.
                let last = App::filter_recipes(&app.catalog, query)
                    .len()
                    .saturating_sub(1);
                *cursor = (*cursor + 1).min(last);
            }
            KeyCode::Backspace => {
                query.pop();
                *cursor = 0;
            }
            KeyCode::Char(c) => {
                query.push(c);
                *cursor = 0;
            }
            KeyCode::Enter => {
                let filtered = App::filter_recipes(&app.catalog, query);
                if let Some(idx) = filtered.get(*cursor) {
                    let recipe = app.catalog[*idx];
                    // F3/U5: route through the kind-filtered dataset picker
                    // (which itself skips straight to the editor when the
                    // recipe has no input_kinds).
                    app.open_dataset_picker(recipe);
                }
            }
            _ => {}
        },
        Overlay::None => handle_key_main(app, k),
    }
}

/// Key handling for the non-overlay (main) state. An open confirm modal takes
/// every key first; the Build tab's canvas takes its own; everything else goes
/// through the keymap ([`keymap::lookup`]), the same table the legend shows.
fn handle_key_main(app: &mut App, k: event::KeyEvent) {
    // An open confirm takes every key: `y` does it, anything else leaves it.
    if let Some(job) = app.cancel_confirm.take() {
        if matches!(k.code, KeyCode::Char('y' | 'Y')) {
            app.start_cancel(job);
        } else {
            app.set_status(format!("did not cancel job {job}"));
        }
        return;
    }
    if let Some(action) = app.reset_confirm.take() {
        if matches!(k.code, KeyCode::Char('y' | 'Y')) {
            app.run_reset(action);
        } else {
            app.set_status(format!("did not run: {}", action.label()));
        }
        return;
    }
    if app.view == View::Queue && queue_view::answer_confirm(app, k) {
        return;
    }
    // On the Build tab, the DAG builder consumes its own keys first (add /
    // wire / delete / validate / write); anything it ignores falls through
    // to the keymap.
    if !app.cookbook_mode
        && app.view == View::Console
        && app.console_tab == console::ConsoleTab::Build
        && app
            .builder
            .handle_key(k.code, &app.ingredients, &app.registry)
    {
        return;
    }
    let ctx = app.key_ctx();
    match keymap::lookup(ctx, &k) {
        Some(action) => perform(app, ctx, action, k),
        None if ctx == keymap::Ctx::Overview => launch_recipe_hotkey(app, k),
        None => {}
    }
}

/// A recipe's own hotkey on the overview: open its dataset picker (which goes
/// straight to the args editor when the recipe takes no input).
fn launch_recipe_hotkey(app: &mut App, k: event::KeyEvent) {
    let KeyCode::Char(c) = k.code else {
        return;
    };
    let menu = App::recipe_menu(&app.catalog);
    if let Some((_, recipe)) = menu.iter().find(|(key, _)| *key == Some(c)) {
        app.open_dataset_picker(recipe);
    }
}

/// Do what the keymap says `action` does in `ctx`.
fn perform(app: &mut App, ctx: keymap::Ctx, action: keymap::Action, k: event::KeyEvent) {
    use keymap::{Action as A, Ctx};
    let exp = matches!(ctx, Ctx::ExpList | Ctx::ExpBoard | Ctx::ExpDetail);
    match action {
        A::Quit => app.quit = true,
        A::Help => app.overlay = Overlay::Help { ctx },
        A::Refresh if ctx == Ctx::Queue => {
            app.queue.reload();
            app.set_status("refreshed");
        }
        A::Refresh if exp => {
            app.exp.refresh(true);
            app.set_status("refreshed");
        }
        A::Refresh => {
            app.refresh_all();
            app.set_status("refreshed");
        }
        A::Up | A::Down => {
            let d = if action == A::Up { -1 } else { 1 };
            match ctx {
                Ctx::Queue => app.queue.move_cursor(d),
                _ if exp => app.exp.move_cursor(d),
                Ctx::Overview | Ctx::Jobs | Ctx::Log => app.move_selection(d),
                _ => app.move_list(d),
            }
        }
        A::Back => {
            if ctx == Ctx::Queue {
                let back = app.queue.back;
                app.set_view(back);
            } else if exp {
                exp_view::up(app);
            } else if !exp_view::back_from_jump(app) {
                app.set_view(app.home_view());
            }
        }
        A::Open => match ctx {
            _ if exp => app.exp.enter(),
            Ctx::Overview | Ctx::Jobs => {
                app.refresh_log();
                app.set_view(View::Log);
            }
            // Drill from a run into its plan DAG.
            Ctx::Runs => app.set_view(View::Dag),
            Ctx::Reset => app.fire_reset(),
            _ => {}
        },
        A::Cancel if ctx == Ctx::Queue => queue_view::ask(app, queue_view::ActionKind::Cancel),
        A::Cancel => app.cancel_selected(),
        A::Pause => queue_view::ask(app, queue_view::ActionKind::Pause),
        A::Unpause => queue_view::ask(app, queue_view::ActionKind::Unpause),
        A::ToggleAll => {
            app.queue.all = !app.queue.all;
            app.queue.reload();
            app.set_status(if app.queue.all {
                "showing finished jobs too"
            } else {
                "showing live jobs only"
            });
        }
        A::RecipePicker => app.open_picker(),
        A::Recipe => launch_recipe_hotkey(app, k),
        A::CookbookPicker => app.open_cookbook_picker(),
        A::Tab => {
            if let KeyCode::Char(c) = k.code
                && let Some(t) = console::ConsoleTab::from_digit(c, &app.console)
            {
                app.console_tab = t;
            }
        }
        A::View(view) => app.set_view(view),
        A::Queue => app.open_queue(),
        A::Experiments => exp_view::open(app),
        A::Mark => app.toggle_mark(),
        A::ExpMetric => {
            let line = app.exp.next_metric();
            app.set_status(line);
        }
        A::ExpSeeds => exp_view::toggle_seeds(app),
        A::ExpQueue => exp_view::open_queue(app),
        A::ExpJump(view) => exp_view::jump(app, view),
    }
}

/// Pure state-transition tests for the cockpit (§5.9). These drive the
/// *key handler* + the pure helper functions directly — no terminal, no
/// raw mode, no live process / filesystem probes. They assert the
/// in-memory `App` state after each synthetic key, the fuzzy-filter
/// ordering, the schema→JSON templates, and the recipe-menu hotkey
/// assignment invariants.
#[cfg(test)]
#[path = "state_tests.rs"]
mod state_tests;

/// V2 validation harness: drive the cockpit headless with POPULATED + adversarial
/// data through every view, every terminal size, and long key sequences, asserting
/// it never panics and never renders a blank frame. The other test modules cover
/// the EMPTY-state drawers; this one fills the per-view caches (runs / artifacts /
/// dag / lineage / metrics / compare) with synthetic engine data — including the
/// nasty cases (NaN/inf metrics, 300-char names, unicode, missing hashes, a 1×1
/// terminal) — so a layout/format/overflow bug surfaces here, not in production.
#[cfg(test)]
#[path = "harness_tests.rs"]
mod harness_tests;

/// The 0.4 polish: cancel through the engine with a confirm, the engine views
/// on both surfaces, `x` vs `c`, no mouse capture, recipe-run exits reported.
#[cfg(test)]
#[path = "polish_tests.rs"]
mod polish_tests;

/// The Queue view (#145) rendered from a fixture snapshot, and its key
/// actions with their confirm step.
#[cfg(test)]
#[path = "queue_view_tests.rs"]
mod queue_view_tests;
