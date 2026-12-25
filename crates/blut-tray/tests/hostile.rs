// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Output the tray must survive: not JSON, the wrong JSON, hostile strings
//! and numbers, too many jobs; and a CLI that hangs, floods, fails or prints
//! bytes that are not text. The runner tests use stub programs written to a
//! temporary directory, never a real `blut`.

mod common;

use std::time::{Duration, Instant};

use blut_tray::cli::{Cli, MAX_STDOUT, ProcessCli};
use blut_tray::sni;
use blut_tray::status::{GpuState, JobState, MAX_JOBS, Status};
use blut_tray::view::Icon;
use common::*;

#[test]
fn the_envelope_is_strict() {
    for (text, why) in [
        ("", "no JSON"),
        ("not json", "no JSON"),
        ("[1,2]", "not an object"),
        ("{}", "no schema"),
        (r#"{"schema":7}"#, "no schema"),
        (
            r#"{"schema":"blut.queue/v1","configured":true}"#,
            "schema blut.queue/v1",
        ),
        (r#"{"schema":"blut.presence-show/v1"}"#, "configured"),
        (
            r#"{"schema":"blut.presence-show/v1","configured":"yes"}"#,
            "configured",
        ),
        (
            r#"{"schema":"blut.presence-show/v1","configured":true,"gpu_jobs":{"a":1}}"#,
            "gpu_jobs is not a list",
        ),
        // A number serde_json cannot hold: the whole read fails, cleanly.
        (
            r#"{"schema":"blut.presence-show/v1","configured":true,"since_unix_ms":1e400}"#,
            "no JSON",
        ),
        // Two documents.
        (
            r#"{"schema":"blut.presence-show/v1","configured":false} {}"#,
            "no JSON",
        ),
    ] {
        let err = Status::parse(text).expect_err(text);
        assert!(err.contains(why), "{text}: {err}");
    }
    // Nested past serde_json's depth limit: an error, not a stack overflow.
    let deep = format!(
        r#"{{"schema":"blut.presence-show/v1","configured":true,"why":{}1{}}}"#,
        "[".repeat(10_000),
        "]".repeat(10_000)
    );
    assert!(Status::parse(&deep).is_err());
}

#[test]
fn a_wrong_schema_never_reaches_the_screen_unescaped() {
    let err = Status::parse("{\"schema\":\"evil\\u001b[2J\",\"configured\":true}").unwrap_err();
    assert!(!err.contains('\u{1b}'), "{err:?}");
}

#[test]
fn hostile_strings_and_numbers_are_cleaned_or_dropped() {
    let s = Status::parse(&fixture("hostile")).expect("the hostile fixture is valid JSON");
    // Fields of the wrong type read as absent; numbers out of range as none.
    assert_eq!(s.source, "-");
    assert_eq!(s.override_until_unix_ms, None);
    assert_eq!(s.trigger, None);
    for text in [&s.profile, &s.why] {
        assert!(!text.chars().any(|c| c.is_control()), "{text:?}");
        assert!(!text.contains('\u{202e}'), "{text:?}");
    }
    assert!(s.why.chars().count() <= 121, "cut to the limit: {}", s.why);
    let jobs = s.gpu_jobs.as_ref().unwrap();
    // "not an object" and the entry without a job id are left out.
    assert_eq!(s.skipped_jobs, 2);
    assert_eq!(jobs.len(), 2);
    let evil = &jobs[0];
    assert!(
        !evil.job.chars().any(|c| c.is_control() || c == '\u{202e}'),
        "{:?}",
        evil.job
    );
    assert_eq!(evil.node, "-");
    assert_eq!(evil.gpus, "GPU 0,x");
    assert_eq!(evil.class, "-");
    assert!(!evil.preemptible && !evil.drain, "not booleans: false");
    assert_eq!(evil.state, JobState::Other("exploding".into()));
    assert_eq!(evil.release, None);
    assert_eq!(evil.release_requested_unix_ms, None);
    assert_eq!(evil.step, None);
    assert_eq!(evil.last_checkpoint_step, Some(2), "1.5 rounds");
    assert_eq!(evil.last_checkpoint_unix_ms, None);
    assert_eq!(evil.lose_if_now_secs, None);
    assert_eq!(evil.next_checkpoint_in_secs, None);
    // The good job beside it reads whole, its fractions rounded.
    assert_eq!(jobs[1].lose_if_now_secs, Some(360));
    assert_eq!(jobs[1].next_checkpoint_in_secs, Some(59));
    // Presence `present\e[2J` is no known state; a job runs: training.
    assert_eq!(s.gpu_state(), GpuState::Training);
    // Nothing control-like reaches the view.
    let (mut c, rec) = controller(FakeCli::new(Ok(fixture("hostile"))));
    c.poll();
    let text = rec.last().render();
    assert!(
        !text.chars().any(|c| c.is_control() && c != '\n'),
        "{text:?}"
    );
}

#[test]
fn at_most_max_jobs_are_kept() {
    let job = r#"{"job":"j","node":"n","gpus":[0],"preemptible":true,"drain":true,"state":"running","lose_if_now_secs":1,"next_checkpoint_in_secs":1}"#;
    let many = vec![job; MAX_JOBS + 36].join(",");
    let text = format!(
        r#"{{"schema":"blut.presence-show/v1","configured":true,"state":"away","gpu_jobs":[{many}]}}"#
    );
    let s = Status::parse(&text).unwrap();
    assert_eq!(s.gpu_jobs.as_ref().unwrap().len(), MAX_JOBS);
    assert_eq!(s.skipped_jobs, 36);
    assert!(
        s.job_lines(NOW_MS)
            .last()
            .unwrap()
            .contains("36 unreadable")
    );
}

#[test]
fn menu_labels_escape_underscores_and_the_tooltip_escapes_markup() {
    let text = r#"{"schema":"blut.presence-show/v1","configured":true,"state":"present","source":"live","profile":"my_game","why":"<b>bold</b> & co","gpu_jobs":[]}"#;
    let (mut c, rec) = controller(FakeCli::new(Ok(text.into())));
    c.poll();
    let view = rec.last();
    let outline = sni::menu_outline(&view);
    assert!(
        outline.iter().any(|l| l.contains("profile my__game")),
        "an underscore would be an access key: {outline:?}"
    );
    assert_eq!(
        sni::markup_escape("<b>a</b> & b"),
        "&lt;b&gt;a&lt;/b&gt; &amp; b"
    );
    let tray = sni::SniTray {
        view,
        commands: std::sync::mpsc::channel().0,
    };
    let tip = ksni::Tray::tool_tip(&tray);
    assert!(
        tip.description.contains("&lt;b&gt;bold&lt;/b&gt; &amp; co"),
        "{}",
        tip.description
    );
    assert_eq!(ksni::Tray::icon_name(&tray), Icon::Yours.name());
}

#[test]
fn clicking_the_ksni_menu_sends_the_entry_command() {
    let (mut c, rec) = controller(FakeCli::new(Ok(fixture("training"))));
    c.poll();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut tray = sni::SniTray {
        view: rec.last(),
        commands: tx,
    };
    assert!(sni::click(
        &mut tray,
        &["Use GPU now (lose ~12 min)", "for 3 hours"]
    ));
    assert!(sni::click(&mut tray, &["Open BLUT"]));
    assert!(!sni::click(&mut tray, &["No such entry"]));
    let got: Vec<_> = rx.try_iter().collect();
    assert_eq!(
        got,
        vec![
            blut_tray::view::Command::Presence(blut_tray::action::Action::Take {
                release: blut_tray::status::Release::Now,
                for_: blut_tray::action::For::Hours(3),
            }),
            blut_tray::view::Command::OpenBlut,
        ]
    );
}

// ── the runner, against stub programs ───────────────────────────────

/// A stub `blut` in a fresh directory: a shell script with `body`.
fn stub(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blut");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    (dir, path)
}

fn args(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

#[test]
fn the_runner_passes_the_arguments_and_returns_stdout() {
    let (_d, p) = stub(r#"printf '%s|' "$@"; echo; echo noise >&2"#);
    let cli = ProcessCli::new(p, Duration::from_secs(10));
    let out = cli
        .run(&args(&[
            "host",
            "presence",
            "set",
            "present",
            "--reason",
            "a b; $(x)",
        ]))
        .unwrap();
    assert_eq!(out, "host|presence|set|present|--reason|a b; $(x)|\n");
}

#[test]
fn the_runner_stops_a_hung_cli_at_its_deadline() {
    let (_d, p) = stub("exec sleep 30");
    let cli = ProcessCli::new(p, Duration::from_millis(500));
    let started = Instant::now();
    let err = cli
        .run(&args(&["host", "presence", "show", "--json"]))
        .unwrap_err();
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "{:?}",
        started.elapsed()
    );
    assert!(err.contains("took longer than"), "{err}");
    assert!(err.contains("host presence show"), "{err}");
}

#[test]
fn the_runner_refuses_a_flood_of_output() {
    let (_d, p) = stub(&format!("head -c {} /dev/zero", MAX_STDOUT * 4));
    let cli = ProcessCli::new(p, Duration::from_secs(20));
    let err = cli
        .run(&args(&["host", "presence", "show", "--json"]))
        .unwrap_err();
    assert!(err.contains("printed more than"), "{err}");
}

#[test]
fn the_runner_reports_a_failure_by_its_first_stderr_line_cleaned() {
    let (_d, p) = stub(r#"printf '\n\033[31merror: presence is off\033[0m\nmore\n' >&2; exit 3"#);
    let cli = ProcessCli::new(p, Duration::from_secs(10));
    let err = cli
        .run(&args(&[
            "host", "presence", "set", "present", "--for", "1h",
        ]))
        .unwrap_err();
    assert!(err.contains("host presence set present` failed"), "{err}");
    assert!(err.contains("error: presence is off"), "{err}");
    assert!(!err.contains('\u{1b}') && !err.contains("more"), "{err:?}");
}

#[test]
fn the_runner_refuses_bytes_that_are_not_text() {
    let (_d, p) = stub(r#"printf '\377\376'"#);
    let cli = ProcessCli::new(p, Duration::from_secs(10));
    let err = cli
        .run(&args(&["host", "presence", "show", "--json"]))
        .unwrap_err();
    assert!(err.contains("not UTF-8"), "{err}");
}

#[test]
fn a_missing_cli_is_an_error_the_tray_shows() {
    let dir = tempfile::tempdir().unwrap();
    let cli = ProcessCli::new(dir.path().join("no-such-blut"), Duration::from_secs(5));
    let err = cli
        .run(&args(&["host", "presence", "show", "--json"]))
        .unwrap_err();
    assert!(err.starts_with("cannot run"), "{err}");
}

#[test]
fn the_runner_gives_up_on_output_a_grandchild_holds_open() {
    // The CLI exits but leaves a background child holding stdout.
    let (_d, p) = stub("sleep 5 & echo '{}'; exit 0");
    let cli = ProcessCli::new(p, Duration::from_secs(10));
    let started = Instant::now();
    let err = cli
        .run(&args(&["host", "presence", "show", "--json"]))
        .unwrap_err();
    assert!(err.contains("left its output open"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(10));
}
