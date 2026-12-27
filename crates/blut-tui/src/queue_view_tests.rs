// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Body of `queue_view_tests` — see its declaration in lib.rs. Mounted via
//! `#[path]` so `super::*` is the crate root, as for `harness_tests`.
//!
//! The Queue view (#145) is driven headless from a fixture snapshot: the
//! golden `QueueSnapshot` of the engine's queue tests
//! (tests/fixtures/queue/snapshot.json, which `blut queue status --json --all`
//! prints for the fixture jobs). Its jobs:
//!
//! - A (queued): a done node, a node held by `gpu_trainer_resident` (first in
//!   the queue) and a pending node;
//! - B (running): a running node, a queued one, a failed one and its
//!   upstream-failed dependant;
//! - C (paused): a paused running node and a node held by its pause;
//! - D (done), shown only with `all`.
//!
//! No test reads this host's queue or runs an engine action: the view's
//! source and runner are swapped for the fixture and a fake, except where a
//! test calls the real runner with a job id the engine refuses before it
//! touches anything.

use super::queue_view::{ActionKind, QueueAction, QueueView, run_action};
use super::test_fixtures::test_registry;
use super::*;

/// The golden snapshot, every job (`--all`).
const SNAPSHOT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/queue/snapshot.json"
));
const JOB_A: &str = "20261201-100000-000000001";
const JOB_B: &str = "20261201-100500-000000002";
const JOB_C: &str = "20261201-101000-000000003";
const JOB_D: &str = "20261130-090000-000000004";

/// The fixture as `snapshot_with` reads it: live jobs, or with `all` every
/// job.
fn fixture(all: bool) -> Result<serde_json::Value, String> {
    let mut snap: serde_json::Value = serde_json::from_str(SNAPSHOT).map_err(|e| e.to_string())?;
    if !all && let Some(jobs) = snap["jobs"].as_array_mut() {
        jobs.retain(|job| matches!(job["state"].as_str(), Some("queued" | "running" | "paused")));
    }
    Ok(snap)
}

fn empty(_all: bool) -> Result<serde_json::Value, String> {
    let mut snap = fixture(false)?;
    snap["jobs"] = serde_json::json!([]);
    snap["pools"] = serde_json::json!([]);
    Ok(snap)
}

fn unreadable(_all: bool) -> Result<serde_json::Value, String> {
    Err("the ledger is unreadable".into())
}

/// Stands in for the engine: says what it would have done.
fn fake_runner(action: &QueueAction) -> Result<String, String> {
    Ok(format!("fake {:?} {}", action.kind, action.target()))
}

/// The `blut queue status` cells of the fixture.
fn cli_rows(all: bool) -> Vec<[String; 7]> {
    let snap = serde_json::from_value(fixture(all).expect("the fixture parses"))
        .expect("the fixture is a QueueSnapshot");
    blut::queue::render::rows(&snap)
}

/// An App on the console (or, with `cookbook`, the cockpit) whose Queue view
/// reads the fixture and runs actions through [`fake_runner`].
fn app(cookbook: bool) -> App {
    super::isolate_datasets_db_for_tests();
    {
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
    }
    let mut app = App::new(test_registry());
    app.cookbook_mode = cookbook;
    app.view = if cookbook {
        View::Cockpit
    } else {
        View::Console
    };
    app.queue.source = fixture;
    app.queue.runner = fake_runner;
    app
}

/// [`app`] with the Queue view opened by its key.
fn opened(cookbook: bool) -> App {
    let mut app = app(cookbook);
    handle_key(&mut app, key('Q'));
    assert_eq!(app.view, View::Queue, "Q opens the Queue view");
    app
}

fn key(c: char) -> event::KeyEvent {
    event::KeyEvent::new(event::KeyCode::Char(c), event::KeyModifiers::NONE)
}

fn code(code: event::KeyCode) -> event::KeyEvent {
    event::KeyEvent::new(code, event::KeyModifiers::NONE)
}

fn status(app: &App) -> String {
    app.status_msg
        .as_ref()
        .map(|(msg, _)| msg.clone())
        .unwrap_or_default()
}

/// The index of the row of `job` (and `node`).
fn row_of(app: &App, job: &str, node: Option<u32>) -> usize {
    app.queue
        .model
        .rows
        .iter()
        .position(|row| row.job == job && row.node == node)
        .unwrap_or_else(|| panic!("a row for {job} node {node:?}"))
}

/// Render the whole frame headless and return its text, one line per row.
fn screen(app: &mut App, w: u16, h: u16) -> String {
    let mut term = Terminal::new(ratatui::backend::TestBackend::new(w, h)).expect("test terminal");
    term.draw(|f| draw(f, app)).expect("draw must not panic");
    let buf = term.backend().buffer();
    let area = buf.area();
    let mut out = String::new();
    for y in 0..area.height {
        for x in 0..area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn the_view_shows_the_snapshot_with_the_cli_columns() {
    let mut app = opened(false);
    let cells: Vec<[String; 7]> = app
        .queue
        .model
        .rows
        .iter()
        .map(|r| r.cells.clone())
        .collect();
    assert_eq!(
        cells,
        cli_rows(false),
        "the cells are `blut queue status`'s"
    );
    assert_eq!(cells.len(), 12, "three live jobs and their nine nodes");
    let held = row_of(&app, JOB_A, Some(1));
    assert_eq!(app.queue.model.rows[held].state, "held");
    assert_eq!(
        app.queue.model.rows[row_of(&app, JOB_C, None)].state,
        "paused"
    );
    app.queue.cursor = held;
    let text = screen(&mut app, 240, 50);
    for column in blut::queue::render::COLUMNS {
        assert!(text.contains(column), "column {column} is shown\n{text}");
    }
    for needle in [
        "blut queue on fixture-host at 2026-12-01 10:15:00Z",
        JOB_A,
        JOB_B,
        JOB_C,
        "1 train fold 1",
        "held #1",
        "held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)",
        "upstream_failed",
        "paused #2",
        "used rss=3.0G",
        "pool licence: 1 of 2 slots used, 0 by legacy holders, 1 free",
        "selected: node 1 of job 20261201-100000-000000001 (held)",
    ] {
        assert!(text.contains(needle), "`{needle}` is shown\n{text}");
    }
    assert!(!text.contains(JOB_D), "a finished job is hidden by default");
}

#[test]
fn a_adds_the_finished_jobs_and_takes_them_away() {
    let mut app = opened(false);
    handle_key(&mut app, key('a'));
    assert!(app.queue.all);
    let cells: Vec<[String; 7]> = app
        .queue
        .model
        .rows
        .iter()
        .map(|r| r.cells.clone())
        .collect();
    assert_eq!(cells, cli_rows(true));
    let text = screen(&mut app, 240, 50);
    assert!(
        text.contains(JOB_D) && text.contains("finished jobs shown"),
        "{text}"
    );
    handle_key(&mut app, key('a'));
    assert!(!app.queue.all);
    assert_eq!(app.queue.model.rows.len(), 12);
}

#[test]
fn q_opens_the_queue_and_esc_or_b_returns_where_it_came_from() {
    // The bare `blut-tui` lands on the console: Q is its way to the queue.
    let mut console = opened(false);
    assert_eq!(console.queue.back, View::Console);
    handle_key(&mut console, key('b'));
    assert_eq!(console.view, View::Console);

    // From a cockpit view, Esc returns to that view.
    let mut cockpit = app(true);
    handle_key(&mut cockpit, key('J'));
    assert_eq!(cockpit.view, View::Jobs);
    handle_key(&mut cockpit, key('Q'));
    assert_eq!(cockpit.view, View::Queue);
    handle_key(&mut cockpit, key('Q'));
    assert_eq!(cockpit.queue.back, View::Jobs, "Q again keeps the way back");
    handle_key(&mut cockpit, code(event::KeyCode::Esc));
    assert_eq!(cockpit.view, View::Jobs);
}

#[test]
fn the_selection_wraps_and_drives_the_per_job_views() {
    let mut app = opened(true);
    assert_eq!(app.queue.cursor, 0);
    handle_key(&mut app, key('k'));
    assert_eq!(app.queue.cursor, 11, "up from the top wraps to the bottom");
    handle_key(&mut app, code(event::KeyCode::Down));
    assert_eq!(app.queue.cursor, 0, "down from the bottom wraps to the top");
    app.queue.cursor = row_of(&app, JOB_C, Some(1));
    assert_eq!(app.current_job_id().as_deref(), Some(JOB_C));
}

#[test]
fn pause_asks_first_and_runs_only_on_y() {
    let mut app = opened(false);
    app.queue.cursor = row_of(&app, JOB_A, Some(1));
    handle_key(&mut app, key('p'));
    let want = QueueAction {
        kind: ActionKind::Pause,
        job: JOB_A.into(),
        node: Some(1),
    };
    assert_eq!(app.queue.confirm, Some(want));
    assert_eq!(
        status(&app),
        format!("pause node 1 of job {JOB_A}? y confirms")
    );
    let text = screen(&mut app, 120, 40);
    assert!(
        text.contains(&format!("Pause node 1 of job {JOB_A}?")),
        "{text}"
    );
    assert!(text.contains("y confirms"), "{text}");

    handle_key(&mut app, key('n'));
    assert_eq!(app.queue.confirm, None);
    assert_eq!(app.queue.in_flight, 0, "nothing ran");
    assert_eq!(status(&app), format!("did not pause node 1 of job {JOB_A}"));

    handle_key(&mut app, key('p'));
    handle_key(&mut app, key('y'));
    assert_eq!(app.queue.confirm, None);
    assert_eq!(status(&app), format!("fake Pause node 1 of job {JOB_A}"));
    assert_eq!(app.queue.in_flight, 0, "the outcome was reported");
}

#[test]
fn a_confirm_takes_every_key() {
    // Cookbook mode, where q quits and Y opens the System view.
    let mut app = opened(true);
    app.queue.cursor = row_of(&app, JOB_B, Some(0));
    handle_key(&mut app, key('p'));
    handle_key(&mut app, key('q'));
    assert!(!app.quit, "q answers the prompt, it does not quit");
    assert_eq!(app.view, View::Queue);
    assert_eq!(status(&app), format!("did not pause node 0 of job {JOB_B}"));

    handle_key(&mut app, key('p'));
    handle_key(&mut app, code(event::KeyCode::Esc));
    assert_eq!(
        app.view,
        View::Queue,
        "Esc answers the prompt, it does not leave"
    );

    handle_key(&mut app, key('p'));
    handle_key(&mut app, key('Y'));
    assert_eq!(app.view, View::Queue, "Y confirms, it does not open System");
    assert_eq!(status(&app), format!("fake Pause node 0 of job {JOB_B}"));
}

#[test]
fn each_key_targets_the_right_job_or_node() {
    let mut app = opened(false);
    let cases = [
        // A job row pauses the whole job.
        (JOB_A, None, 'p', ActionKind::Pause, None),
        (JOB_C, Some(1), 'u', ActionKind::Unpause, Some(1)),
        (JOB_C, None, 'u', ActionKind::Unpause, None),
        // Cancel always stops the whole job.
        (JOB_B, Some(0), 'c', ActionKind::Cancel, None),
        (JOB_B, None, 'c', ActionKind::Cancel, None),
    ];
    for (job, row_node, k, kind, node) in cases {
        app.queue.cursor = row_of(&app, job, row_node);
        handle_key(&mut app, key(k));
        assert_eq!(
            app.queue.confirm,
            Some(QueueAction {
                kind,
                job: job.into(),
                node
            }),
            "{k} on {job} node {row_node:?}"
        );
        handle_key(&mut app, key('n'));
    }
}

#[test]
fn without_rows_there_is_nothing_to_act_on() {
    let mut app = app(false);
    app.queue.source = empty;
    handle_key(&mut app, key('Q'));
    assert!(app.queue.model.rows.is_empty());
    for k in ['p', 'u', 'c'] {
        handle_key(&mut app, key(k));
        assert_eq!(app.queue.confirm, None);
        assert_eq!(status(&app), "no job selected");
    }
    let text = screen(&mut app, 120, 40);
    assert!(
        text.contains("no jobs in the queue (a: also finished jobs)"),
        "{text}"
    );
}

#[test]
fn a_failed_read_keeps_the_last_rows_and_says_why() {
    let mut app = opened(false);
    app.queue.source = unreadable;
    handle_key(&mut app, key('r'));
    assert_eq!(app.queue.model.rows.len(), 12, "the last good rows stay");
    let text = screen(&mut app, 200, 50);
    assert!(
        text.contains("cannot read the queue: the ledger is unreadable"),
        "{text}"
    );
    app.queue.source = fixture;
    handle_key(&mut app, key('r'));
    assert_eq!(app.queue.error, None, "a good read clears the error");
}

#[test]
fn every_size_renders_without_panicking() {
    let sizes = [
        (240u16, 60u16),
        (120, 40),
        (80, 24),
        (40, 12),
        (20, 6),
        (8, 3),
        (1, 1),
    ];
    for (w, h) in sizes {
        let mut app = opened(false);
        app.queue.cursor = 11;
        screen(&mut app, w, h);
        handle_key(&mut app, key('p'));
        screen(&mut app, w, h); // with the confirm open
        handle_key(&mut app, key('n'));
        app.queue.source = unreadable;
        app.queue.reload();
        screen(&mut app, w, h);
        app.queue = QueueView::new();
        screen(&mut app, w, h); // never read
        app.queue = QueueView::sample();
        screen(&mut app, w, h);
    }
}

#[test]
fn the_real_runner_calls_the_engine() {
    // pause_job and unpause_job refuse a job id that names no single job
    // directory before they read or write anything, so their own error is
    // proof that the view reached them.
    for kind in [ActionKind::Pause, ActionKind::Unpause] {
        let action = QueueAction {
            kind,
            job: "../not-a-job".into(),
            node: None,
        };
        let err = run_action(&action).expect_err("the engine refuses the id");
        assert!(err.contains("not a job id"), "{kind:?}: {err}");
    }
}

/// Names the thread it ran on.
fn thread_name(_action: &QueueAction) -> Result<String, String> {
    Ok(std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn in_the_cockpit_an_action_runs_off_the_ui_thread() {
    let mut view = QueueView::new();
    view.runner = thread_name;
    let line = view.start(QueueAction {
        kind: ActionKind::Cancel,
        job: JOB_B.into(),
        node: None,
    });
    assert_eq!(line, format!("cancelling job {JOB_B}..."));
    assert_eq!(view.in_flight, 1);
    let here = std::thread::current().name().map(String::from);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let ran_on = loop {
        if let Some(name) = view.take_outcomes().pop() {
            break name;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the action never reported"
        );
        // The blocking pool is separate from this thread, so a plain sleep
        // does not hold the action up.
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(view.in_flight, 0);
    assert_ne!(Some(ran_on), here, "the action ran on a blocking thread");
}

/// Two outside jobs, as `blut queue status` prints them.
fn two_outside() -> Vec<String> {
    let dir = tempfile::tempdir().expect("temp dir");
    let me = std::process::id();
    let note = |id: &str, cmd: &str| blut::queue::outside::Note {
        id: id.into(),
        pool: "oneoff".into(),
        pid: me,
        command: cmd.split(' ').map(String::from).collect(),
        cwd: Some("/mnt/4tb/tmp/blut-worktrees/outside-view".into()),
        ..Default::default()
    };
    let now = 1_798_059_600_000;
    let wait = blut::queue::outside::Phase::Wait;
    blut::queue::outside::note_at(dir.path(), wait, &note("o1", "cargo test -p one"), now)
        .expect("note");
    blut::queue::outside::note_at(dir.path(), wait, &note("o2", "cargo build -p two"), now)
        .expect("note");
    let jobs = blut::queue::outside::list_at(dir.path(), now + 65_000).expect("list");
    blut::queue::render::outside_table(&jobs, now + 65_000)
        .lines()
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect()
}

#[test]
fn outside_jobs_are_listed_below_the_pools_and_never_selectable() {
    let mut app = app(false);
    app.queue.outside = two_outside;
    handle_key(&mut app, key('Q'));
    assert_eq!(app.queue.model.rows.len(), 12, "the queue's rows only");
    assert_eq!(
        app.queue.model.outside.len(),
        4,
        "heading, header, two jobs"
    );
    let text = screen(&mut app, 240, 50);
    let heading = text
        .find(blut::queue::render::OUTSIDE_HEADING)
        .unwrap_or_else(|| panic!("the outside heading\n{text}"));
    assert!(
        heading > text.find("pool licence").expect("pools"),
        "{text}"
    );
    for needle in [
        "cargo test -p one",
        "cargo build -p two",
        "blut/outside-view",
        "waiting",
        "1m05s",
    ] {
        assert!(text.contains(needle), "`{needle}` is shown\n{text}");
    }
    // The cursor moves over the queue's rows only: no key reaches an outside job.
    for _ in 0..40 {
        handle_key(&mut app, code(event::KeyCode::Down));
    }
    let last = app.queue.selected().expect("a row").clone();
    assert!(
        !last.job.is_empty() && last.job.starts_with("2026"),
        "{last:?}"
    );
    // Without outside jobs there is no section.
    app.queue.outside = super::queue_view::no_outside;
    handle_key(&mut app, key('r'));
    let text = screen(&mut app, 240, 50);
    assert!(
        !text.contains(blut::queue::render::OUTSIDE_HEADING),
        "{text}"
    );
}
