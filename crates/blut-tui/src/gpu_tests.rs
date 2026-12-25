// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Body of `gpu_tests` — see its declaration in lib.rs. Mounted via `#[path]`
//! so `super::*` is the crate root, as for `queue_view_tests`.
//!
//! The GPU handoff view is drawn from the contract fixtures in
//! `tests/fixtures/gpu_handoff/` (what `blut host presence show --json`
//! prints with `gpu_jobs`; `blut-tray`'s tests read the same files), each
//! frame against a golden text file in `tests/goldens/gpu/`
//! (`BLUT_UPDATE_TUI_GOLDENS=1` rewrites them). No test runs a CLI: the read
//! comes from the fixtures and the actions go to a recorder.

use std::sync::Mutex;

use super::gpu::{self, GpuStatus};
use super::test_fixtures::test_registry;
use super::*;

/// Every fixture, by name.
const FIXTURES: &[&str] = &[
    "training",
    "draining",
    "stopping",
    "yours",
    "resuming",
    "idle",
    "unknown",
    "off",
    "no_gpu_jobs",
    "two_jobs",
    "hostile",
    "real_draining",
];

fn fixture(name: &str) -> String {
    let path = format!(
        "{}/../../tests/fixtures/gpu_handoff/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn parsed(name: &str) -> GpuStatus {
    GpuStatus::parse(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The command lines the recorder was given, and the lock that keeps the
/// tests that use it from interleaving.
static RAN: Mutex<Vec<Vec<String>>> = Mutex::new(Vec::new());
static RECORDER: Mutex<()> = Mutex::new(());

fn record(args: &[String]) -> Result<String, String> {
    RAN.lock().unwrap().push(args.to_vec());
    Ok(r#"{"schema":"blut.presence-set-result/v1","state":"present","since_unix_ms":1798059600000,"until_unix_ms":1798070400000}"#.into())
}

fn training_source() -> Result<GpuStatus, String> {
    GpuStatus::parse(&fixture("training"))
}

fn failing_source() -> Result<GpuStatus, String> {
    Err("`blut host presence show` failed (exit status: 1): no such command".into())
}

/// The status bar's presence half as `blut host show` would read it for
/// the fixture, so the frame's two halves agree.
fn participation(name: &str) -> Option<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_str(&fixture(name)).ok()?;
    if v["configured"] != serde_json::json!(true) {
        return None;
    }
    let mut p = serde_json::json!({
        "state": v["state"], "source": v["source"], "profile": v["profile"],
        "wanted": {}, "frozen": 0, "errors": []
    });
    if v["trigger"]["trigger"].is_string() {
        p["trigger"] = v["trigger"].clone();
    }
    Some(p)
}

fn app() -> App {
    super::isolate_datasets_db_for_tests();
    {
        let _theme = crate::theme::test_lock();
        theme::detect("always", "unicode");
    }
    App::new(test_registry())
}

/// An App showing the GPU view over the read of fixture `name`.
fn showing(name: &str) -> App {
    let mut app = app();
    app.view = View::Gpu;
    app.gpu.read = Some(GpuStatus::parse(&fixture(name)));
    app.host.participation = participation(name);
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

/// The whole frame as text, trailing blanks cut.
fn screen(app: &mut App, w: u16, h: u16) -> String {
    let mut term = Terminal::new(ratatui::backend::TestBackend::new(w, h)).expect("test terminal");
    term.draw(|f| draw(f, app)).expect("draw must not panic");
    let buf = term.backend().buffer();
    let area = buf.area();
    let mut out = String::new();
    for y in 0..area.height {
        let line: String = (0..area.width).map(|x| buf[(x, y)].symbol()).collect();
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

fn golden(name: &str, actual: &str) {
    let dir = format!("{}/tests/goldens/gpu", env!("CARGO_MANIFEST_DIR"));
    let path = format!("{dir}/{name}.txt");
    if std::env::var_os("BLUT_UPDATE_TUI_GOLDENS").is_some() {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e} (BLUT_UPDATE_TUI_GOLDENS=1 writes it)"));
    assert!(
        want == actual,
        "{name} differs from its golden {path}; set BLUT_UPDATE_TUI_GOLDENS=1 if the change \
         is intended\n--- golden ---\n{want}--- actual ---\n{actual}--- end ---"
    );
}

fn bar(app: &App) -> String {
    host_status::status_line(&app.host, app.gpu.segment())
        .spans
        .iter()
        .map(|s| s.content.as_ref())
        .collect()
}

// ── every state, drawn ──────────────────────────────────────────────

#[test]
fn every_fixture_draws_its_golden_frame() {
    for name in FIXTURES {
        let mut app = showing(name);
        golden(name, &screen(&mut app, 120, 26));
    }
}

#[test]
fn no_state_panics_at_any_size() {
    for name in FIXTURES {
        for (w, h) in [(200u16, 60u16), (80, 24), (40, 12), (20, 6), (8, 3), (1, 1)] {
            let mut app = showing(name);
            screen(&mut app, w, h);
            handle_key(&mut app, key('t'));
            screen(&mut app, w, h);
        }
    }
}

#[test]
fn a_failed_read_and_no_read_draw_their_golden_frames() {
    let mut app = app();
    app.view = View::Gpu;
    golden("not_read", &screen(&mut app, 120, 16));
    app.gpu.read = Some(failing_source());
    golden("error", &screen(&mut app, 120, 16));
    assert!(bar(&app).ends_with("GPU: ? (U shows why)"), "{}", bar(&app));
}

#[test]
fn the_take_now_confirm_states_the_loss() {
    let mut app = showing("training");
    handle_key(&mut app, key('t'));
    assert!(app.gpu.confirm.is_some(), "t asks first");
    let text = screen(&mut app, 120, 26);
    golden("confirm_now", &text);
    assert!(text.contains("Use the GPU now, for 3 hours?"), "{text}");
    assert!(
        text.contains("Kills job 20261223-180000-000000001"),
        "{text}"
    );
    assert_eq!(
        gpu_view::now_effect(app.gpu.status()),
        "Kills job 20261223-180000-000000001 (node 0) at once (SIGKILL): loses ~12 min of \
         work since its checkpoint at step 4000."
    );
    // Two jobs, one without a checkpoint time.
    assert_eq!(
        gpu_view::now_effect(Some(&parsed("two_jobs"))),
        "Kills 2 GPU jobs at once (SIGKILL): one has no checkpoint time on record and may \
         lose all its work so far."
    );
    // Nothing holds the GPU.
    assert_eq!(
        gpu_view::now_effect(Some(&parsed("yours"))),
        "No GPU job holds the GPU: nothing is lost."
    );
    // Not read: the worst case.
    assert!(gpu_view::now_effect(None).contains("SIGKILL"));
}

#[test]
fn the_status_bar_says_who_has_the_gpu() {
    let cases = [
        ("training", "GPU: training (next checkpoint ~6 min)"),
        (
            "draining",
            "GPU: draining (yours at the checkpoint, ~4 min)",
        ),
        ("stopping", "GPU: training is stopping"),
        ("yours", "GPU: yours until 23:00, 1 job waiting"),
        ("resuming", "GPU: training"),
        ("idle", "GPU: free for training"),
        ("unknown", "GPU: free (presence unknown)"),
        ("no_gpu_jobs", "GPU: yours"),
        ("two_jobs", "GPU: training (next checkpoint ~6 min)"),
        (
            "real_draining",
            "GPU: draining (yours at the checkpoint, <1 min)",
        ),
    ];
    for (name, want) in cases {
        let app = showing(name);
        let line = bar(&app);
        assert!(line.contains(&format!(" · {want} · ")), "{name}: {line}");
    }
    // The segment sits after the profile and its trigger, before the caps.
    let app = showing("stopping");
    assert_eq!(
        bar(&app),
        " presence present · profile game (trigger gamemode) · GPU: training is stopping · no caps"
    );
    // Presence off, and nothing read yet: no segment.
    assert_eq!(showing("off").gpu.segment(), None);
    assert_eq!(app_without_read().gpu.segment(), None);
}

fn app_without_read() -> App {
    let mut app = app();
    app.view = View::Gpu;
    app
}

/// `real_draining.json` is what the engine printed (tests/gpu_release.rs,
/// a fake GPU) while a job drained, its `by` made anonymous.
#[test]
fn the_engine_output_reads_as_the_engine_meant_it() {
    let s = parsed("real_draining");
    assert!(s.configured && s.has_override());
    let j = &s.jobs()[0];
    assert_eq!(s.jobs().len(), 1);
    assert_eq!(j.job, "20261223-184430-237185627");
    assert_eq!((j.node.as_str(), j.gpus.as_str()), ("0", "1 GPU"));
    assert_eq!(j.state, gpu::JobState::Draining);
    assert_eq!(j.release, Some(gpu::Release::NextCheckpoint));
    assert_eq!(
        (j.lose_if_now_secs, j.next_checkpoint_in_secs),
        (Some(1), Some(1))
    );
    assert_eq!(s.override_until_unix_ms, Some(1_798_052_070_663));
}

// ── keys and the command lines they run ─────────────────────────────

fn v(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

#[test]
fn each_key_runs_its_command_line() {
    let _one = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    RAN.lock().unwrap().clear();
    let mut app = app();
    app.gpu.source = Some(training_source);
    app.gpu.runner = record;
    handle_key(&mut app, key('U'));
    assert_eq!(app.view, View::Gpu, "U opens the GPU view");
    assert!(app.gpu.status().is_some(), "opening it reads the status");
    let next = "blut tui: use the GPU at the next checkpoint";
    // n: at the next checkpoint, for 3 hours (the default).
    handle_key(&mut app, key('n'));
    assert_eq!(
        status(&app),
        "asked: use the GPU at the next checkpoint (until 00:00)"
    );
    // d: 1 hour, then until morning, then 3 hours again.
    handle_key(&mut app, key('d'));
    assert_eq!(status(&app), "actions last until morning (08:00)");
    handle_key(&mut app, key('n'));
    handle_key(&mut app, key('d'));
    assert_eq!(status(&app), "actions last for 1 hour");
    // t asks; a key other than y leaves it; y does it.
    handle_key(&mut app, key('t'));
    handle_key(&mut app, code(event::KeyCode::Esc));
    assert_eq!(
        app.view,
        View::Gpu,
        "Esc answered the confirm, it did not go back"
    );
    assert_eq!(status(&app), "did not take the GPU; training keeps it");
    handle_key(&mut app, key('t'));
    handle_key(&mut app, key('y'));
    // g gives it back, a drops the override.
    handle_key(&mut app, key('g'));
    handle_key(&mut app, key('a'));
    let take = |release: &str, dur: &str, reason: &str| {
        v(&[
            "host",
            "presence",
            "set",
            "present",
            "--for",
            dur,
            "--release",
            release,
            "--reason",
            reason,
            "--json",
        ])
    };
    assert_eq!(
        *RAN.lock().unwrap(),
        vec![
            take("next-checkpoint", "3h", next),
            take("next-checkpoint", "11h", next),
            take("now", "1h", "blut tui: use the GPU now"),
            v(&[
                "host",
                "presence",
                "set",
                "away",
                "--for",
                "1h",
                "--reason",
                "blut tui: give the GPU back",
                "--json"
            ]),
            v(&["host", "presence", "clear", "--json"]),
        ]
    );
    // b goes back to where U was pressed.
    handle_key(&mut app, key('b'));
    assert_eq!(app.view, View::Console);
}

#[test]
fn a_failed_action_says_why_and_the_status_is_read_again() {
    fn fail(_: &[String]) -> Result<String, String> {
        Err(
            "`blut host presence set present` failed (exit status: 2): profile game does not exist"
                .into(),
        )
    }
    let mut app = app();
    app.gpu.source = Some(training_source);
    app.gpu.runner = fail;
    gpu_view::open(&mut app);
    app.gpu.source = Some(failing_source);
    handle_key(&mut app, key('n'));
    assert!(
        status(&app).contains("profile game does not exist"),
        "{}",
        status(&app)
    );
    // The failure forced a fresh read, which failed too.
    assert!(matches!(app.gpu.read, Some(Err(_))));
}

#[test]
fn the_default_runner_of_the_tests_runs_nothing() {
    let mut app = showing("training");
    handle_key(&mut app, key('n'));
    assert_eq!(status(&app), "tests run no CLI");
}

// ── the legend comes from the keymap ────────────────────────────────

#[test]
fn the_legend_and_the_action_lines_come_from_the_keymap() {
    let mut app = showing("training");
    let legend = app.legend();
    assert_eq!(legend, keymap::legend(keymap::Ctx::Gpu, app.console_tabs()));
    for (k, label) in [
        ("n", "GPU at next checkpoint"),
        ("t", "GPU now (asks)"),
        ("g", "give GPU back"),
        ("d", "how long"),
        ("a", "automatic"),
        ("b", "back"),
        ("U", "GPU handoff"),
    ] {
        assert!(legend.contains(&format!("{k} {label}")), "{legend}");
    }
    // Every view offers U.
    for ctx in [
        keymap::Ctx::Console,
        keymap::Ctx::Overview,
        keymap::Ctx::Queue,
    ] {
        assert!(keymap::legend(ctx, 8).contains("U GPU handoff"), "{ctx:?}");
    }
    // The view names each action by the key the keymap gives it.
    let text = screen(&mut app, 120, 26);
    for (action, words) in [
        (
            keymap::Action::GpuNext,
            "use the GPU at the next checkpoint",
        ),
        (keymap::Action::GpuNow, "use the GPU now"),
        (keymap::Action::GpuGive, "give the GPU back"),
        (keymap::Action::GpuAuto, "back to automatic"),
        (keymap::Action::GpuFor, "how long"),
    ] {
        let k = keymap::key_of(keymap::Ctx::Gpu, action).expect("bound");
        let found = text.lines().any(|l| {
            l.trim_start_matches('│')
                .trim_start()
                .starts_with(&format!("{k}  {words}"))
        });
        assert!(found, "{k} {words}\n{text}");
    }
    // Esc goes back, never quits.
    assert_eq!(
        keymap::lookup(keymap::Ctx::Gpu, &code(event::KeyCode::Esc)),
        Some(keymap::Action::Back)
    );
}

// ── hostile output ──────────────────────────────────────────────────

#[test]
fn hostile_output_is_cleaned_or_refused() {
    for (text, why) in [
        ("", "no JSON"),
        ("[]", "not an object"),
        (r#"{"configured":true}"#, "no schema"),
        (
            r#"{"schema":"blut.queue/v1","configured":true}"#,
            "schema blut.queue/v1",
        ),
        (r#"{"schema":"blut.presence-show/v1"}"#, "configured"),
        (
            r#"{"schema":"blut.presence-show/v1","configured":true,"gpu_jobs":7}"#,
            "not a list",
        ),
        (
            r#"{"schema":"blut.presence-show/v1","configured":true,"why":1e400}"#,
            "no JSON",
        ),
    ] {
        let err = GpuStatus::parse(text).expect_err(text);
        assert!(err.contains(why), "{text}: {err}");
    }
    let s = parsed("hostile");
    assert_eq!(s.skipped_jobs, 2);
    let mut app = showing("hostile");
    let frame = screen(&mut app, 120, 26);
    assert!(
        !frame.contains('\u{1b}') && !frame.contains('\u{202e}'),
        "{frame:?}"
    );
    // Too many jobs: the first MAX_JOBS are kept.
    let job = r#"{"job":"j","state":"running","preemptible":true}"#;
    let text = format!(
        r#"{{"schema":"blut.presence-show/v1","configured":true,"gpu_jobs":[{}]}}"#,
        vec![job; gpu::MAX_JOBS + 5].join(",")
    );
    let s = GpuStatus::parse(&text).unwrap();
    assert_eq!((s.jobs().len(), s.skipped_jobs), (gpu::MAX_JOBS, 5));
}

/// A stub program in a fresh directory.
fn stub(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blut");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (dir, path)
}

#[test]
fn the_cli_runner_is_bounded() {
    let show = gpu::show_argv();
    let short = std::time::Duration::from_millis(500);
    let (_d, hung) = stub("exec sleep 30");
    let started = std::time::Instant::now();
    let err = gpu::run_bounded(&hung, &show, short).unwrap_err();
    assert!(err.contains("took longer than"), "{err}");
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    let (_d, flood) = stub("head -c 4194304 /dev/zero");
    let err = gpu::run_bounded(&flood, &show, std::time::Duration::from_secs(20)).unwrap_err();
    assert!(err.contains("printed more than"), "{err}");
    let (_d, fails) = stub(r#"printf '\033[2Jerror: no [presence]\n' >&2; exit 2"#);
    let err = gpu::run_bounded(&fails, &show, std::time::Duration::from_secs(10)).unwrap_err();
    assert!(
        err.contains("error: no [presence]") && !err.contains('\u{1b}'),
        "{err:?}"
    );
    let (_d, binary) = stub(r#"printf '\377'"#);
    let err = gpu::run_bounded(&binary, &show, std::time::Duration::from_secs(10)).unwrap_err();
    assert!(err.contains("not UTF-8"), "{err}");
    let (_d, ok) = stub(r#"printf '%s ' "$@""#);
    assert_eq!(
        gpu::run_bounded(&ok, &show, std::time::Duration::from_secs(10)).unwrap(),
        "host presence show --json "
    );
}

#[test]
fn durations_and_morning() {
    let at = |s: &str| -> jiff::ZonedDateTime { format!("2026-12-23T{s}[UTC]").parse().unwrap() };
    assert_eq!(gpu::For::UntilMorning.secs(&at("21:00:00")), 11 * 3600);
    assert_eq!(gpu::For::UntilMorning.secs(&at("07:59:50")), 60);
    assert_eq!(gpu::For::UntilMorning.secs(&at("08:00:00")), 24 * 3600);
    assert_eq!(gpu::for_arg(34_020), "9h27m");
    assert_eq!(gpu::for_arg(45 * 60), "45m");
    assert_eq!(gpu::for_arg(u64::MAX), "24h");
    assert_eq!(gpu::For::Hours(3).next(), gpu::For::UntilMorning);
    assert_eq!(gpu::For::UntilMorning.next(), gpu::For::Hours(1));
}
