// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The periodic refresh reads off the UI thread and drops what the operator
//! has moved away from.

use super::super::{App, JobState, JobSummary, View, isolate_datasets_db_for_tests, test_registry};
use super::*;
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn job(id: &str) -> JobSummary {
    JobSummary {
        id: id.into(),
        state: JobState::Running,
        pid: None,
        output_name: None,
        last_loss: None,
        last_step: None,
        final_loss: None,
    }
}

fn app() -> App {
    isolate_datasets_db_for_tests();
    let mut a = App::new(test_registry());
    a.system_probe = marked_probe;
    a
}

fn marked_probe() -> system::SystemSnapshot {
    system::SystemSnapshot {
        load1: 42.0,
        ..Default::default()
    }
}

fn row(id: &str) -> views::RunRow {
    views::RunRow {
        job_id: id.into(),
        recipe: "demo".into(),
        outcome: "done".into(),
        metric: Some(1.0),
        when: "2026-12-01 10:00".into(),
    }
}

/// A finished gather as if it had read `jobs` with `data` for `view`.
fn gathered(view: View, jobs: Vec<JobSummary>, log: Option<&str>, data: ViewData) -> Gathered {
    Gathered {
        view,
        job: None,
        marked: Vec::new(),
        queue_all: None,
        exp_nav: None,
        jobs: Ok(jobs),
        console: console::ConsoleModel::idle(),
        system: marked_probe(),
        host: crate::host_status::none(),
        log: log.map(|id| (id.to_string(), vec![format!("log of {id}")])),
        data,
    }
}

#[test]
fn a_landed_refresh_fills_the_view_it_was_read_for() {
    let mut a = app();
    a.view = View::History;
    a.selected.select(Some(0));
    a.apply_gathered(gathered(
        View::History,
        vec![job("j2"), job("j1")],
        Some("j2"),
        ViewData::Runs(vec![row("j2")]),
    ));
    assert_eq!(a.jobs.len(), 2);
    assert_eq!(a.runs.len(), 1);
    assert_eq!(a.system.load1, 42.0);
    assert_eq!(a.log_job_id.as_deref(), Some("j2"));
    assert_eq!(a.log_lines, vec!["log of j2".to_string()]);
}

#[test]
fn a_refresh_for_a_view_left_since_is_dropped() {
    let mut a = app();
    a.view = View::Leaderboard;
    a.apply_gathered(gathered(
        View::History,
        vec![job("j1")],
        None,
        ViewData::Runs(vec![row("j1")]),
    ));
    assert!(
        a.runs.is_empty(),
        "History's rows do not land on the Leaderboard"
    );
    assert_eq!(a.jobs.len(), 1, "the jobs list still lands");
}

#[test]
fn a_log_read_for_a_job_no_longer_selected_is_dropped() {
    let mut a = app();
    a.log_lines = vec!["kept".into()];
    a.log_job_id = Some("j1".into());
    a.selected.select(Some(1));
    // The read was for j2; the selection now names j1.
    a.apply_gathered(gathered(
        View::Jobs,
        vec![job("j2"), job("j1")],
        Some("j2"),
        ViewData::None,
    ));
    assert_eq!(a.log_job_id.as_deref(), Some("j1"));
    assert_eq!(a.log_lines, vec!["kept".to_string()]);
}

#[test]
fn a_per_job_panel_read_for_another_job_is_dropped() {
    let mut a = app();
    a.jobs = vec![job("j2"), job("j1")];
    a.view = View::Metrics;
    a.selected.select(Some(0));
    let mut g = gathered(
        View::Metrics,
        vec![job("j2"), job("j1")],
        None,
        ViewData::Metrics(vec![("loss".into(), 0.5)]),
    );
    g.job = Some("j0".into());
    a.apply_gathered(g);
    assert!(a.metrics.is_empty());
}

#[test]
fn an_experiments_read_from_another_level_is_dropped() {
    let mut a = app();
    a.view = View::Experiments;
    let mut sample = exp_view::ExpView::sample().expect("sample");
    sample.level = exp_view::Level::Detail;
    let nav_then = a.exp.nav();
    let mut g = gathered(
        View::Experiments,
        Vec::new(),
        None,
        ViewData::Exp(Box::new(sample.clone())),
    );
    g.exp_nav = Some(nav_then.clone());
    // The operator opened something meanwhile.
    a.exp.list_cursor += 1;
    a.apply_gathered(g);
    assert_ne!(a.exp.level, exp_view::Level::Detail);
    // Unmoved, the same read lands.
    a.exp.list_cursor -= 1;
    let mut g = gathered(
        View::Experiments,
        Vec::new(),
        None,
        ViewData::Exp(Box::new(sample)),
    );
    g.exp_nav = Some(nav_then);
    a.apply_gathered(g);
    assert_eq!(a.exp.level, exp_view::Level::Detail);
}

/// The threads the slow probe ran on.
static PROBED_ON: Mutex<Vec<Option<String>>> = Mutex::new(Vec::new());

fn slow_probe() -> system::SystemSnapshot {
    PROBED_ON
        .lock()
        .unwrap()
        .push(std::thread::current().name().map(String::from));
    std::thread::sleep(Duration::from_millis(300));
    marked_probe()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn the_periodic_refresh_reads_off_the_ui_thread() {
    let mut a = app();
    a.system_probe = slow_probe;
    a.view = View::System;
    let started = Instant::now();
    a.start_refresh();
    let took = started.elapsed();
    assert!(a.refresh_rx.is_some(), "the read is in flight");
    println!("start_refresh returned after {took:?} (the probe sleeps 300ms)");
    // A poll before it lands changes nothing and does not wait.
    a.poll_refresh();
    let here = std::thread::current().name().map(String::from);
    let deadline = Instant::now() + Duration::from_secs(30);
    while a.refresh_rx.is_some() {
        assert!(Instant::now() < deadline, "the refresh never landed");
        std::thread::sleep(Duration::from_millis(10));
        a.poll_refresh();
    }
    assert_eq!(a.system.load1, 42.0, "the landed refresh was applied");
    let probed = PROBED_ON.lock().unwrap().clone();
    assert_eq!(probed.len(), 1);
    assert_ne!(probed[0], here, "the probe ran on a blocking thread");
}

#[test]
fn one_refresh_at_a_time() {
    let mut a = app();
    a.view = View::System;
    // No runtime: the read runs inline and waits in the channel.
    a.start_refresh();
    let first = a.last_refresh;
    a.start_refresh();
    assert_eq!(
        a.last_refresh, first,
        "a second start while one is pending is a no-op"
    );
    a.poll_refresh();
    assert!(a.refresh_rx.is_none());
    assert_eq!(a.system.load1, 42.0);
}
