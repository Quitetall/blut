// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.4 polish of the cockpit: cancel goes through the engine in-process
//! (no `current_exe() cancel` child) behind a y/N and reports the engine's
//! answer; the engine views open from the standalone console too; `x` cancels
//! and `c` keeps meaning the cookbook selector; no mouse capture; a recipe run
//! that exits non-zero is reported.

use super::*;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::sync::Mutex;

fn key(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
}

fn job(id: &str, state: JobState) -> JobSummary {
    JobSummary {
        id: id.into(),
        state,
        pid: None,
        output_name: None,
        last_loss: None,
        last_step: None,
        final_loss: None,
    }
}

const RUNNING: &str = "20261201-100000-000000001";
const DONE: &str = "20261201-090000-000000001";

/// The engine console (the standalone binary's surface) on its Jobs view,
/// with a running and a finished job and the first one selected.
fn console_on_jobs() -> App {
    super::isolate_datasets_db_for_tests();
    let mut a = App::new(test_registry());
    assert!(!a.cookbook_mode);
    a.jobs = vec![job(RUNNING, JobState::Running), job(DONE, JobState::Done)];
    a.selected.select(Some(0));
    a.view = View::Jobs;
    a
}

fn status(a: &App) -> String {
    a.status_msg
        .as_ref()
        .map(|(m, _)| m.clone())
        .unwrap_or_default()
}

/// The jobs the fake runner was asked to cancel.
static CANCELLED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn fake_cancel(action: &queue_view::QueueAction) -> Result<String, String> {
    assert_eq!(action.kind, queue_view::ActionKind::Cancel);
    assert_eq!(action.node, None, "a cancel stops the whole job");
    CANCELLED.lock().unwrap().push(action.job.clone());
    Err(format!("cancel job {} failed: engine says no", action.job))
}

// ── (1) cancel: in-process, confirmed, its real result shown ──

#[test]
fn x_asks_first_and_y_cancels_through_the_engine_runner_with_its_answer() {
    let mut a = console_on_jobs();
    a.queue.runner = fake_cancel;
    handle_key(&mut a, key('x'));
    assert_eq!(a.cancel_confirm.as_deref(), Some(RUNNING));
    assert_eq!(status(&a), format!("cancel job {RUNNING}? y confirms"));
    assert!(
        !CANCELLED.lock().unwrap().contains(&RUNNING.to_string()),
        "nothing is cancelled before the y"
    );
    handle_key(&mut a, key('y'));
    assert_eq!(a.cancel_confirm, None);
    assert!(CANCELLED.lock().unwrap().contains(&RUNNING.to_string()));
    // No runtime here, so the runner ran inline and its answer is shown at
    // once: the engine's refusal, not a claimed SIGTERM.
    assert_eq!(
        status(&a),
        format!("cancel job {RUNNING} failed: engine says no")
    );
    assert_eq!(a.view, View::Jobs);
}

#[test]
fn any_other_key_answers_no() {
    let mut a = console_on_jobs();
    a.queue.runner = fake_cancel;
    a.view = View::Log;
    handle_key(&mut a, key('x'));
    assert!(a.cancel_confirm.is_some());
    // `q` would quit anywhere else; under the question it is a no.
    handle_key(&mut a, key('q'));
    assert!(!a.quit, "the answer key does nothing else");
    assert_eq!(a.cancel_confirm, None);
    assert_eq!(status(&a), format!("did not cancel job {RUNNING}"));
    assert_eq!(a.view, View::Log);
}

#[test]
fn a_finished_job_is_not_offered_for_cancel() {
    let mut a = console_on_jobs();
    a.selected.select(Some(1));
    handle_key(&mut a, key('x'));
    assert_eq!(a.cancel_confirm, None);
    assert_eq!(
        status(&a),
        format!("job {DONE} is done — nothing to cancel")
    );
}

#[test]
fn queued_and_paused_jobs_can_be_cancelled() {
    for state in [JobState::Queued, JobState::Paused] {
        let mut a = console_on_jobs();
        a.jobs = vec![job(RUNNING, state)];
        handle_key(&mut a, key('x'));
        assert_eq!(a.cancel_confirm.as_deref(), Some(RUNNING), "{state:?}");
    }
}

#[test]
fn no_cancel_spawns_this_binary() {
    // The old cancel ran `current_exe() cancel <id>`, which in the
    // standalone binary is `blut-tui cancel` (exit 2). No path left does.
    let src = include_str!("lib.rs");
    assert!(
        !src.contains(concat!("\"cancel\"", ",")),
        "a cancel subcommand is spawned"
    );
}

// ── (2) engine views on the standalone console ──

#[test]
fn every_engine_view_opens_from_the_console_and_b_or_esc_come_back() {
    let cases = [
        ('J', View::Jobs),
        ('L', View::Log),
        ('Y', View::System),
        ('H', View::History),
        ('B', View::Leaderboard),
        ('C', View::Compare),
        ('G', View::Dag),
        ('I', View::Lineage),
        ('A', View::Artifacts),
        ('M', View::Metrics),
        ('P', View::Catalog),
        ('X', View::Reset),
    ];
    for back in [KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), key('b')] {
        for (c, want) in cases {
            super::isolate_datasets_db_for_tests();
            let mut a = App::new(test_registry());
            assert_eq!(a.view, View::Console);
            handle_key(&mut a, key(c));
            assert_eq!(a.view, want, "`{c}` on the console");
            handle_key(&mut a, back);
            assert_eq!(a.view, View::Console, "back from {want:?} is the console");
            assert!(!a.quit);
        }
    }
}

#[test]
fn esc_on_the_console_stays_on_the_console() {
    super::isolate_datasets_db_for_tests();
    let mut a = App::new(test_registry());
    handle_key(&mut a, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(
        a.view,
        View::Console,
        "the console has no cockpit to fall into"
    );
    assert!(!a.quit);
}

// ── (3) `x` cancels, `c` is the cookbook selector ──

#[test]
fn c_is_never_cancel_and_x_never_opens_the_selector() {
    // On the console `c` is the cookbook selector; on Jobs it is nothing.
    let mut a = console_on_jobs();
    a.queue.runner = fake_cancel;
    handle_key(&mut a, key('c'));
    assert_eq!(a.cancel_confirm, None, "`c` on Jobs does not cancel");
    a.view = View::Console;
    handle_key(&mut a, key('x'));
    assert_eq!(a.cancel_confirm, None, "`x` on the console does not cancel");
    assert!(matches!(a.overlay, Overlay::None));
    handle_key(&mut a, key('c'));
    assert!(
        status(&a).contains("cookbook"),
        "`c` on the console is the selector: {}",
        status(&a)
    );
}

#[test]
fn the_cockpit_cancels_with_x_and_no_recipe_takes_x_or_c() {
    super::isolate_datasets_db_for_tests();
    let mut a = App::new(test_registry());
    a.cookbook_mode = true;
    a.view = View::Cockpit;
    a.jobs = vec![job(RUNNING, JobState::Running)];
    a.selected.select(Some(0));
    handle_key(&mut a, key('c'));
    assert_eq!(a.cancel_confirm, None);
    handle_key(&mut a, key('x'));
    assert_eq!(a.cancel_confirm.as_deref(), Some(RUNNING));
    let menu = App::recipe_menu(&a.catalog);
    assert!(
        menu.iter().all(|(k, _)| !matches!(k, Some('x' | 'c'))),
        "a recipe hotkey shadows cancel or the selector"
    );
}

#[test]
fn the_key_hints_say_x_cancel() {
    use ratatui::backend::TestBackend;
    for (view, cookbook) in [
        (View::Jobs, false),
        (View::Log, false),
        (View::Cockpit, true),
        (View::Queue, false),
    ] {
        super::isolate_datasets_db_for_tests();
        let mut a = App::new(test_registry());
        a.cookbook_mode = cookbook;
        a.view = view;
        let mut term = Terminal::new(TestBackend::new(200, 30)).unwrap();
        term.draw(|f| draw(f, &mut a)).unwrap();
        let text: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(text.contains("x cancel"), "{view:?}");
        assert!(!text.contains("c cancel"), "{view:?}");
    }
}

// ── (4) no mouse capture ──

#[test]
fn the_terminal_mouse_is_left_alone() {
    let src = include_str!("lib.rs");
    for word in ["Enable", "Disable"] {
        let capture = format!("{word}MouseCapture");
        assert!(
            !src.contains(&capture),
            "{capture} is back: handle the mouse or drop it"
        );
    }
}

// ── recipe runs that fail are reported ──

#[cfg(unix)]
#[test]
fn a_recipe_run_that_exits_non_zero_is_reported() {
    let mut a = console_on_jobs();
    a.recipe_exe = || "false".into();
    a.spawn_recipe("demo", "{}");
    assert_eq!(a.recipe_children.len(), 1);
    let deadline = Instant::now() + Duration::from_secs(30);
    while !a.recipe_children.is_empty() {
        assert!(Instant::now() < deadline, "the child never exited");
        std::thread::sleep(Duration::from_millis(10));
        a.report_outcomes();
    }
    let line = status(&a);
    assert!(line.starts_with("recipe run 'demo' failed ("), "{line}");
}
