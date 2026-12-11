// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Body of `exp_view::tests`: see its declaration at the end of exp_view.rs.
//!
//! The view is drawn from its built-in sample ([`ExpView::sample`]) and from
//! the engine's fixture experiment (tests/fixtures/exp, experiment `digits`;
//! tests/exp_view.rs tells its story), read through `blut::exp::view` with
//! [`Sources`] on that fixture, a registry and lineage index that do not
//! exist, no host queue and a fixed time. Nothing here reads this host's
//! ledger, queue, registry or lineage index, and no key opens a per-job view
//! (those read this host's jobs directory).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{Terminal, backend::TestBackend, buffer::Buffer, style::Color};

use super::*;
use crate::test_fixtures::test_registry;

/// The fixture's time base, 2026-12-01T10:00:00Z, and the time it is read at.
const T: u64 = 1_796_119_200;
const NOW_MS: u64 = (T + 3600) * 1000;
/// The fixture's live job: conv's seed 2, training.
const LIVE: &str = "20261201-103000-000000007";

/// The golden board of the fixture (tests/exp_view.rs writes it).
const GOLDEN_BOARD: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/exp/board.json"
));
/// The golden queue snapshot (tests/fixtures/queue), for `Q`.
const QUEUE_SNAPSHOT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/queue/snapshot.json"
));
const QUEUE_RUNNING: &str = "20261201-100500-000000002";
const QUEUE_DONE: &str = "20261130-090000-000000004";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/exp")
}

/// A reader of the fixture ledger with `jobs` as its jobs directory; the
/// registry and the lineage index are paths in `dir` that do not exist.
fn fixture_reader(dir: &Path, jobs: &Path) -> Reader {
    Reader {
        sources: Some(Sources::new(
            fixtures().join("exp-ledger.jsonl"),
            dir.join("lineage.db"),
            dir.join("registry.db"),
            jobs,
        )),
        options: ViewOptions::new().without_queue().at_unix_ms(NOW_MS),
    }
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// The queue fixture as `snapshot_with` reads it: live jobs, or every job.
fn queue_fixture(all: bool) -> Result<serde_json::Value, String> {
    let mut snap: serde_json::Value =
        serde_json::from_str(QUEUE_SNAPSHOT).map_err(|e| e.to_string())?;
    if !all && let Some(jobs) = snap["jobs"].as_array_mut() {
        jobs.retain(|job| matches!(job["state"].as_str(), Some("queued" | "running" | "paused")));
    }
    Ok(snap)
}

fn set_theme(charset: &str) {
    let _theme = crate::theme::test_lock();
    theme::detect("always", charset);
}

/// An App on the console (or, with `cookbook`, the cockpit) whose
/// Experiments view reads with `reader` and whose Queue view reads the queue
/// fixture.
fn app(reader: Reader, cookbook: bool) -> App {
    crate::isolate_datasets_db_for_tests();
    set_theme("unicode");
    let mut app = App::new(test_registry());
    app.cookbook_mode = cookbook;
    app.view = if cookbook {
        View::Cockpit
    } else {
        View::Console
    };
    app.exp.reader = reader;
    app.queue.source = queue_fixture;
    app
}

/// [`app`] showing the sample at `level`, reading the fixture if anything
/// asks.
fn sample_app(dir: &Path, level: Level) -> App {
    let mut app = app(fixture_reader(dir, &fixtures().join("jobs")), false);
    app.exp = ExpView::sample().expect("the sample builds");
    app.exp.reader = fixture_reader(dir, &fixtures().join("jobs"));
    app.exp.level = level;
    app.view = View::Experiments;
    app
}

/// A key through the App's whole key handling.
fn press(app: &mut App, k: KeyEvent) {
    crate::handle_key(app, k);
}

fn key(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
}

fn code(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn status(app: &App) -> String {
    app.status_msg
        .as_ref()
        .map(|(msg, _)| msg.clone())
        .unwrap_or_default()
}

fn render(app: &mut App, w: u16, h: u16) -> Buffer {
    let mut term = Terminal::new(TestBackend::new(w, h)).expect("test terminal");
    term.draw(|f| crate::render::draw(f, app))
        .expect("draw must not panic");
    term.backend().buffer().clone()
}

fn buffer_text(buf: &Buffer) -> String {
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

fn screen(app: &mut App, w: u16, h: u16) -> String {
    buffer_text(&render(app, w, h))
}

/// A cell's text as drawn.
fn shown(cell: &Cell) -> String {
    cell.iter().map(|s| s.content.as_ref()).collect()
}

/// `needles` appear in `line` in this order.
fn in_order(line: &str, needles: &[String]) -> bool {
    let mut at = 0;
    for needle in needles {
        let needle = needle.trim();
        if needle.is_empty() {
            continue;
        }
        match line[at..].find(needle) {
            Some(i) => at += i + needle.len(),
            None => return false,
        }
    }
    true
}

fn is_braille(symbol: &str) -> bool {
    symbol
        .chars()
        .any(|c| ('\u{2801}'..='\u{28FF}').contains(&c))
}

fn index_of(app: &App, arm: &str, trial: Option<&str>) -> usize {
    app.exp
        .board
        .as_ref()
        .expect("a board")
        .rows
        .iter()
        .position(|r| r.key() == (arm.to_string(), trial.map(String::from)))
        .unwrap_or_else(|| panic!("a row for {arm} {trial:?}"))
}

// ── levels and sizes ────────────────────────────────────────────────

#[test]
fn every_level_renders_at_every_size_without_panicking() {
    let dir = tempfile::tempdir().unwrap();
    let sizes = [
        (200u16, 60u16),
        (160, 48),
        (120, 40),
        (80, 24),
        (60, 18),
        (40, 12),
        (30, 8),
        (20, 6),
        (8, 3),
        (2, 2),
        (1, 1),
    ];
    for charset in ["unicode", "ascii"] {
        for mean in [false, true] {
            for level in Level::ALL {
                let mut app = sample_app(dir.path(), level);
                set_theme(charset);
                if let Some(d) = app.exp.detail.as_mut() {
                    d.mean = mean;
                }
                for (w, h) in sizes {
                    let text = screen(&mut app, w, h);
                    if w >= 40 && h >= 12 {
                        assert!(
                            text.contains("Experiments"),
                            "{level:?} at {w}x{h} ({charset}) has no title:\n{text}"
                        );
                    }
                }
            }
        }
    }
    // The empty view and its error states draw too.
    let mut app = sample_app(dir.path(), Level::List);
    app.exp = ExpView::new();
    for level in Level::ALL {
        app.exp.level = level;
        for (w, h) in sizes {
            render(&mut app, w, h);
        }
    }
    app.exp.list_error = Some("x".repeat(500));
    app.exp.board_error = Some("y".repeat(500));
    app.exp.detail = Some(Detail::new("conv".into(), None, false));
    for level in Level::ALL {
        app.exp.level = level;
        for (w, h) in sizes {
            render(&mut app, w, h);
        }
    }
}

#[test]
fn the_board_shows_the_cli_cells() {
    let dir = tempfile::tempdir().unwrap();
    let value: serde_json::Value = serde_json::from_str(GOLDEN_BOARD).unwrap();
    let model = BoardModel::from_json(value.clone()).expect("the golden board parses");
    let board = serde_json::from_value(value).unwrap();
    let cli = blut::exp::render::rows(&board);
    let cells: Vec<[String; 7]> = model.rows.iter().map(|r| r.cells.clone()).collect();
    assert_eq!(cells, cli, "the cells are render::rows");
    let table = blut::exp::render::table(&board);
    assert!(
        table.starts_with(&format!("{}\n\n", model.header.join("\n"))),
        "the header is the lines above render::table's arms"
    );
    assert_eq!(model.champion_arm.as_deref(), Some("conv"));

    let mut app = sample_app(dir.path(), Level::Board);
    app.exp.board = Some(model.clone());
    app.exp.open = Some(("default".into(), "digits".into()));
    app.exp.board_cursor = 0;
    let text = screen(&mut app, 200, 60);
    for line in &model.header {
        assert!(text.contains(line.trim_end()), "header line `{line}` shows");
    }
    for row in &model.rows {
        let want: Vec<String> = board_cells(row).iter().skip(1).map(shown).collect();
        assert!(
            text.lines().any(|line| in_order(line, &want)),
            "a line shows {want:?}:\n{text}"
        );
    }
}

#[test]
fn the_list_and_the_board_come_from_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let reader = fixture_reader(dir.path(), &fixtures().join("jobs"));
    let src = reader.sources.clone().unwrap();
    let opts = reader.options.clone();
    let mut app = app(reader, false);
    press(&mut app, key('E'));
    assert_eq!(app.view, View::Experiments);
    assert_eq!(app.exp.level, Level::List);
    assert_eq!(app.exp.list_error, None);

    let list = blut::exp::view::list(&src, &opts).unwrap();
    let want: Vec<[String; 8]> = list
        .experiments
        .iter()
        .map(blut::exp::render::list_row)
        .collect();
    let got: Vec<[String; 8]> = app.exp.list.rows.iter().map(|r| r.cells.clone()).collect();
    assert_eq!(got, want, "the list's cells are render::list_row");
    let digits = app
        .exp
        .list
        .rows
        .iter()
        .position(|r| r.experiment == "digits")
        .expect("digits is listed");
    // No registry: the recorded champion is not what it points at.
    assert!(app.exp.list.rows[digits].cells[3].contains('!'));
    assert!(!app.exp.list.rows[digits].champion_notes.is_empty());
    let text = screen(&mut app, 200, 60);
    assert!(text.contains("digits"), "{text}");

    app.exp.list_cursor = digits;
    press(&mut app, code(KeyCode::Enter));
    assert_eq!(app.exp.level, Level::Board);
    assert_eq!(app.exp.board_error, None);
    let board = blut::exp::view::board(&src, "digits", &opts.clone().for_tenant("default"))
        .unwrap()
        .unwrap();
    let got: Vec<[String; 7]> = app
        .exp
        .board
        .as_ref()
        .unwrap()
        .rows
        .iter()
        .map(|r| r.cells.clone())
        .collect();
    assert_eq!(got, blut::exp::render::rows(&board));
    let text = screen(&mut app, 200, 60);
    assert!(
        text.contains("experiment  digits (tenant default)"),
        "{text}"
    );
}

// ── keys ────────────────────────────────────────────────────────────

#[test]
fn e_opens_from_the_console_and_the_cockpit_and_esc_b_walk_up() {
    let dir = tempfile::tempdir().unwrap();
    for (cookbook, home) in [(false, View::Console), (true, View::Cockpit)] {
        for back in [code(KeyCode::Esc), key('b')] {
            let mut app = app(
                fixture_reader(dir.path(), &fixtures().join("jobs")),
                cookbook,
            );
            press(&mut app, key('E'));
            assert_eq!(app.view, View::Experiments, "E opens it from {home:?}");
            assert_eq!(app.exp.level, Level::List);
            app.exp.list_cursor = app
                .exp
                .list
                .rows
                .iter()
                .position(|r| r.experiment == "digits")
                .unwrap();
            press(&mut app, code(KeyCode::Enter));
            assert_eq!(app.exp.level, Level::Board);
            app.exp.board_cursor = index_of(&app, "ctrl", None);
            press(&mut app, code(KeyCode::Enter));
            assert_eq!(app.exp.level, Level::Detail);
            assert_eq!(app.exp.detail.as_ref().unwrap().arm, "ctrl");
            // ↓ on the detail is the next arm.
            press(&mut app, key('j'));
            assert_eq!(app.exp.detail.as_ref().unwrap().arm, "wide");
            press(&mut app, key('k'));
            assert_eq!(app.exp.detail.as_ref().unwrap().arm, "ctrl");

            press(&mut app, back);
            assert_eq!(
                app.exp.level,
                Level::Board,
                "the detail goes back to the board"
            );
            press(&mut app, back);
            assert_eq!(
                app.exp.level,
                Level::List,
                "the board goes back to the list"
            );
            press(&mut app, back);
            assert_eq!(app.view, home, "the list goes back where E came from");
            // E again opens where it was left.
            press(&mut app, key('E'));
            assert_eq!(app.view, View::Experiments);
            assert!(!app.quit);
        }
    }
}

#[test]
fn m_switches_the_metric_and_s_the_mean() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Detail);
    let shown = |app: &App| {
        app.exp
            .detail
            .as_ref()
            .and_then(|d| d.shown_metric())
            .map(String::from)
    };
    assert_eq!(shown(&app).as_deref(), Some("loss"));
    assert!(
        screen(&mut app, 200, 60).contains(" loss (1 of 2) · conv seeds against champion base")
    );
    press(&mut app, key('m'));
    assert_eq!(shown(&app).as_deref(), Some("accuracy"));
    assert!(status(&app).contains("accuracy (2 of 2)"));
    assert!(screen(&mut app, 200, 60).contains(" accuracy (2 of 2) · conv seeds"));
    press(&mut app, key('m'));
    assert_eq!(shown(&app).as_deref(), Some("loss"), "m wraps around");

    let text = screen(&mut app, 200, 60);
    assert!(text.contains("conv s0"), "{text}");
    assert!(!text.contains("mean of"));
    press(&mut app, key('s'));
    assert!(app.exp.detail.as_ref().unwrap().mean);
    let text = screen(&mut app, 200, 60);
    assert!(text.contains("conv mean of 2"), "{text}");
    assert!(text.contains("base mean of 2 (champion)"), "{text}");
    assert!(!text.contains("conv s0"));
    press(&mut app, key('s'));
    assert!(!app.exp.detail.as_ref().unwrap().mean);

    // The metric and the toggle stay when the detail moves to another arm.
    press(&mut app, key('m'));
    press(&mut app, key('s'));
    press(&mut app, key('j'));
    let d = app.exp.detail.as_ref().unwrap();
    assert_eq!(d.arm, "wide");
    assert_eq!((d.metric.as_deref(), d.mean), (Some("accuracy"), true));
    // m and s mean nothing on the board.
    app.exp.level = Level::Board;
    press(&mut app, key('m'));
    press(&mut app, key('s'));
    let d = app.exp.detail.as_ref().unwrap();
    assert_eq!((d.metric.as_deref(), d.mean), (Some("accuracy"), true));
}

#[test]
fn the_chart_shows_its_legend_and_ascii_switches_markers() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Detail);
    let buf = render(&mut app, 200, 60);
    let text = buffer_text(&buf);
    for name in [
        "conv s0",
        "conv s1 live",
        "base s0 (champion)",
        "base s1 (champion)",
    ] {
        assert!(text.contains(name), "the legend names {name}:\n{text}");
    }
    let braille: Vec<_> = buf
        .content()
        .iter()
        .filter(|c| is_braille(c.symbol()))
        .collect();
    assert!(!braille.is_empty(), "braille points under unicode");
    assert!(
        braille.iter().any(|c| c.fg == theme::DIM),
        "the champion's seeds are dim"
    );
    assert!(
        braille.iter().any(|c| c.fg == theme::SIGNAL),
        "the challenger's seeds are coloured"
    );
    assert!(braille.iter().all(|c| c.fg != Color::Reset));
    assert!(text.contains("verdicts of conv"));
    assert!(text.contains("WIN, 1 seed"));
    assert!(
        text.contains("blut exp promote|reject digits conv"),
        "{text}"
    );

    set_theme("ascii");
    let buf = render(&mut app, 200, 60);
    let text = buffer_text(&buf);
    assert!(
        !buf.content().iter().any(|c| is_braille(c.symbol())),
        "no braille under ascii"
    );
    assert!(text.contains("* conv s0"), "{text}");
    assert!(text.contains(". base s0 (champion)"), "{text}");
    let stars = buf.content().iter().filter(|c| c.symbol() == "*").count();
    let dots = buf
        .content()
        .iter()
        .filter(|c| c.symbol() == "." && c.fg == theme::DIM)
        .count();
    assert!(stars > 20, "the challenger is drawn with *: {stars}");
    assert!(dots > 20, "the champion is drawn with dim .: {dots}");
}

#[test]
fn holds_show_by_name_and_seeds_by_glyph() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Board);
    let held = index_of(&app, "conv", Some("digits.conv.s2"));
    assert_eq!(
        app.exp.board_cursor, held,
        "the sample selects the held trial"
    );
    let text = screen(&mut app, 200, 60);
    assert!(text.contains("held by: presence.cpu, fair.cap"), "{text}");
    let conv = text
        .lines()
        .find(|line| line.contains("conv") && line.contains("running") && !line.contains("s1"))
        .expect("conv's row");
    assert!(conv.contains("●◐○"), "conv's seeds: {conv}");
    assert!(text.contains("● scored"));
    assert!(text.contains("✕ failed"));
    assert!(text.contains("■ stopped"));
    let wide = text
        .lines()
        .find(|line| line.contains("wide") && line.contains("killed"))
        .expect("wide's row");
    assert!(wide.contains("✕■"), "wide's seeds: {wide}");

    set_theme("ascii");
    let text = screen(&mut app, 200, 60);
    let conv = text
        .lines()
        .find(|line| line.contains("conv") && line.contains("running") && !line.contains("s1"))
        .expect("conv's row");
    assert!(conv.contains("*o."), "conv's seeds in ascii: {conv}");
    assert!(text.contains("* scored"));
    assert!(text.contains("x failed"));
    assert!(text.contains("# stopped"));
    assert!(!text.contains('●'));
}

#[test]
fn q_opens_the_queue_with_the_trial_job_selected() {
    let dir = tempfile::tempdir().unwrap();
    let with_job = |job: &str| {
        let mut app = sample_app(dir.path(), Level::Board);
        let at = app.exp.board_cursor;
        if let Some(board) = app.exp.board.as_mut()
            && let RowKind::Trial { job: j, .. } = &mut board.rows[at].kind
        {
            *j = Some(job.to_string());
        }
        app
    };

    let mut app = with_job(QUEUE_RUNNING);
    press(&mut app, key('Q'));
    assert_eq!(app.view, View::Queue);
    let row = app.queue.selected().expect("a selected row");
    assert_eq!((row.job.as_str(), row.node), (QUEUE_RUNNING, None));
    assert!(!app.queue.all);
    assert_eq!(app.queue.back, View::Experiments);
    assert!(status(&app).contains("selected"));

    // An ended job is found among the finished ones.
    let mut app = with_job(QUEUE_DONE);
    press(&mut app, key('Q'));
    let row = app.queue.selected().expect("a selected row");
    assert_eq!((row.job.as_str(), row.node), (QUEUE_DONE, None));
    assert!(app.queue.all, "finished jobs are shown");

    // A job the queue does not have opens the queue and says so.
    let mut app = with_job("20200101-000000-000000000");
    press(&mut app, key('Q'));
    assert_eq!(app.view, View::Queue);
    assert!(!app.queue.all);
    assert!(
        status(&app).contains("not in this host's queue"),
        "{}",
        status(&app)
    );

    // Esc in the queue comes back to the experiments.
    let mut app = with_job(QUEUE_RUNNING);
    press(&mut app, key('Q'));
    press(&mut app, code(KeyCode::Esc));
    assert_eq!(app.view, View::Experiments);
}

#[test]
fn l_g_and_m_act_on_the_selected_trial_job() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Board);
    app.exp.board_cursor = index_of(&app, "conv", Some("digits.conv.s1"));
    assert_eq!(app.current_job_id().as_deref(), Some(LIVE));
    // An arm row stands for its trial that runs, else its last with a job.
    app.exp.board_cursor = index_of(&app, "conv", None);
    assert_eq!(app.exp.selected_job().as_deref(), Some(LIVE));
    app.exp.board_cursor = index_of(&app, "wide", None);
    assert_eq!(
        app.exp.selected_job().as_deref(),
        Some("20261201-100500-000000005")
    );

    // The view L, G or M opened keeps that job on its refreshes.
    app.exp.board_cursor = index_of(&app, "conv", Some("digits.conv.s1"));
    app.view = View::Dag;
    assert_eq!(app.current_job_id(), None, "not opened from here");
    app.exp.jumped = Some(View::Dag);
    assert_eq!(app.current_job_id().as_deref(), Some(LIVE));
    app.view = View::Experiments;
    app.exp.jumped = None;

    // On the list there is no trial: the keys say so and stay.
    app.exp.level = Level::List;
    assert_eq!(app.exp.selected_job(), None);
    for c in ['L', 'G', 'M'] {
        press(&mut app, key(c));
        assert_eq!(app.view, View::Experiments);
        assert!(status(&app).contains("select a trial"), "{}", status(&app));
    }

    // Esc and b in the view they opened come back here.
    for (to, back) in [
        (View::Log, code(KeyCode::Esc)),
        (View::Dag, key('b')),
        (View::Metrics, code(KeyCode::Esc)),
    ] {
        let mut app = sample_app(dir.path(), Level::Board);
        app.view = to;
        app.exp.jumped = Some(to);
        press(&mut app, back);
        assert_eq!(app.view, View::Experiments, "back from {to:?}");
        assert_eq!(app.exp.jumped, None);
    }
    // Once the user moved on, Esc is that view's own again.
    let mut app = sample_app(dir.path(), Level::Board);
    app.cookbook_mode = true;
    app.view = View::Jobs;
    app.exp.jumped = Some(View::Log);
    press(&mut app, code(KeyCode::Esc));
    assert_eq!(app.view, View::Cockpit);
    assert_eq!(app.exp.jumped, None);
}

#[test]
fn an_unreadable_ledger_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut reader = fixture_reader(dir.path(), &fixtures().join("jobs"));
    if let Some(src) = reader.sources.as_mut() {
        // A directory where the ledger should be.
        src.exp_ledger = dir.path().to_path_buf();
    }
    let mut app = app(reader, false);
    press(&mut app, key('E'));
    assert_eq!(app.view, View::Experiments);
    assert!(app.exp.list_error.is_some());
    let text = screen(&mut app, 120, 40);
    assert!(text.contains("cannot read the experiments"), "{text}");
}

// ── refresh ─────────────────────────────────────────────────────────

#[test]
fn curves_are_read_at_most_every_5s_and_only_when_a_live_log_changes() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = dir.path().join("jobs");
    copy_tree(&fixtures().join("jobs"), &jobs);
    let mut app = app(fixture_reader(dir.path(), &jobs), false);
    press(&mut app, key('E'));
    app.exp.list_cursor = app
        .exp
        .list
        .rows
        .iter()
        .position(|r| r.experiment == "digits")
        .unwrap();
    press(&mut app, code(KeyCode::Enter));
    app.exp.board_cursor = index_of(&app, "ctrl", None);
    press(&mut app, code(KeyCode::Enter));
    let d = app.exp.detail.as_ref().unwrap();
    assert_eq!(d.curves_error, None);
    let curves = d.curves.as_ref().expect("ctrl's curves were read");
    assert_eq!(curves.champion_arm.as_deref(), Some("conv"));
    assert!(
        curves
            .series
            .iter()
            .any(|s| s.champion && s.live && s.job == LIVE)
    );
    assert!(curves.series.iter().any(|s| !s.champion && s.arm == "ctrl"));
    let read_at = d.curves_at.expect("read on opening the arm");
    assert_eq!(app.exp.live_jobs(), vec![LIVE.to_string()]);

    // Under 5 s: not due, whatever the logs do.
    assert_eq!(app.exp.curves_due(read_at + Duration::from_secs(1)), None);
    app.exp.reload();
    assert_eq!(app.exp.detail.as_ref().unwrap().curves_at, Some(read_at));
    // After 5 s, but the live log is as it was: the curves are kept.
    let later = read_at + CURVE_EVERY + Duration::from_secs(1);
    assert_eq!(app.exp.curves_due(later), None);
    // The live log grows: due.
    let log = jobs.join(LIVE).join("status.jsonl");
    let mut text = std::fs::read_to_string(&log).unwrap();
    text.push_str(
        "{\"kind\":\"stage_step\",\"node_idx\":0,\"stage_name\":\"command\",\
         \"update\":{\"step\":600,\"loss\":0.9,\"lr\":0.003},\"at_ms\":1796121420000}\n",
    );
    std::fs::write(&log, text).unwrap();
    assert!(
        app.exp
            .curves_due(read_at + Duration::from_secs(2))
            .is_none()
    );
    assert!(app.exp.curves_due(later).is_some());
    app.exp.read_detail(false, later);
    let d = app.exp.detail.as_ref().unwrap();
    assert_eq!(d.curves_at, Some(later), "read again");
    let live = d
        .curves
        .as_ref()
        .unwrap()
        .series
        .iter()
        .find(|s| s.live && s.metric == "loss")
        .expect("the live loss curve");
    assert_eq!(live.points.last().map(|p| p.0), Some(600.0));
    // And then kept again until the log changes.
    let after = later + CURVE_EVERY + Duration::from_secs(1);
    assert_eq!(app.exp.curves_due(after), None);
    // r reads now.
    press(&mut app, key('r'));
    assert_ne!(app.exp.detail.as_ref().unwrap().curves_at, Some(later));
}

#[test]
fn an_arm_with_nothing_live_is_never_read_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Detail);
    let start = Instant::now();
    let mut detail = Detail::new("wide".into(), None, false);
    let mut curves = app.exp.detail.as_ref().unwrap().curves.clone().unwrap();
    curves.series.retain(|s| !s.live);
    detail.curves = Some(curves);
    detail.curves_at = Some(start);
    app.exp.detail = Some(detail);
    // wide's trials and those of the champion's arm (base) all ended.
    assert!(app.exp.live_jobs().is_empty());
    assert_eq!(app.exp.curves_due(start + Duration::from_secs(3600)), None);
    // conv's are not: its running trial and live curve count.
    app.exp.detail.as_mut().unwrap().arm = "conv".into();
    assert_eq!(app.exp.live_jobs(), vec![LIVE.to_string()]);
}

#[test]
fn verdicts_are_read_again_when_the_arm_verdict_changes() {
    let dir = tempfile::tempdir().unwrap();
    let mut app = sample_app(dir.path(), Level::Detail);
    // The sample's cell matches its board: nothing to read.
    let before = app.exp.detail.as_ref().unwrap().verdicts.clone();
    assert_eq!(before.len(), 1);
    app.exp.read_detail(false, Instant::now());
    assert_eq!(app.exp.detail.as_ref().unwrap().verdicts, before);
    // A new verdict on the board: read (here from the fixture, whose conv has
    // one verdict too, recorded at another time).
    app.exp.detail.as_mut().unwrap().verdicts_for = Some("LOSS".into());
    app.exp.read_detail(false, Instant::now());
    let d = app.exp.detail.as_ref().unwrap();
    assert_eq!(d.verdicts_error, None);
    assert_ne!(d.verdicts, before);
    assert!(d.verdicts.iter().all(|row| row[1] == "conv"));
}

// ── pieces ──────────────────────────────────────────────────────────

#[test]
fn the_sample_parses_as_the_cli_does() {
    let view = ExpView::sample().expect("the sample builds");
    assert_eq!(view.level, Level::Detail);
    assert_eq!(view.list.rows.len(), 2);
    let speech = &view.list.rows[1];
    assert_eq!(speech.cells[3], "c0c0c0c0c0c0! ext");
    assert_eq!(speech.champion_notes.len(), 2);
    let digits = &view.list.rows[0];
    assert_eq!(digits.cells[6], "conv WIN, 1 seed");
    assert_eq!(
        digits.verdict.as_deref(),
        Some("conv WIN, 1 seed, checkpoint level")
    );
    let board = view.board.as_ref().unwrap();
    assert_eq!(board.rows.len(), 3 + 2 + 3 + 2);
    let curves = view.detail.as_ref().unwrap().curves.as_ref().unwrap();
    assert_eq!(curves.series.len(), 8);
    assert_eq!(curves.series.iter().filter(|s| s.champion).count(), 4);
    assert!(!curves.summary.is_empty());
}

#[test]
fn the_mean_reads_each_seed_between_its_points() {
    let series = |points: &[(f64, f64)]| Series {
        arm: "a".into(),
        champion: false,
        seed: 0,
        job: "j".into(),
        metric: "loss".into(),
        live: false,
        points: points.to_vec(),
    };
    let a = series(&[(0.0, 1.0), (10.0, 3.0)]);
    let b = series(&[(5.0, 2.0), (15.0, 4.0)]);
    assert_eq!(
        mean_curve(&[&a, &b]),
        vec![(0.0, 1.0), (5.0, 2.0), (10.0, 3.0), (15.0, 4.0)]
    );
    assert_eq!(value_at(&a.points, 2.5), Some(1.5));
    assert_eq!(value_at(&a.points, 11.0), None);
    assert_eq!(value_at(&[], 1.0), None);
    assert!(mean_curve(&[]).is_empty());
}

#[test]
fn glyphs_switch_with_the_charset() {
    set_theme("unicode");
    let glyphs: Vec<&str> = ["scored", "running", "queued", "failed", "stopped", "later"]
        .iter()
        .map(|s| glyph(s).0)
        .collect();
    assert_eq!(glyphs, ["●", "◐", "○", "✕", "■", "?"]);
    set_theme("ascii");
    let glyphs: Vec<&str> = ["scored", "running", "queued", "failed", "stopped", "later"]
        .iter()
        .map(|s| glyph(s).0)
        .collect();
    assert_eq!(glyphs, ["*", "o", ".", "x", "#", "?"]);
}
