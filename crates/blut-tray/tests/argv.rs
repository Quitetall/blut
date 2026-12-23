// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Each menu entry runs exactly the command line the contract names, and
//! nothing runs until an entry is clicked.

mod common;

use blut_tray::action::{Action, For, Morning};
use blut_tray::status::Release;
use blut_tray::view::Command;
use common::*;

fn v(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

const SHOW: &[&str] = &["host", "presence", "show", "--json"];

#[test]
fn a_poll_only_reads() {
    let cli = FakeCli::new(Ok(fixture("training")));
    let (mut c, _) = controller(cli.clone());
    c.poll();
    c.poll();
    assert_eq!(cli.calls(), vec![v(SHOW), v(SHOW)]);
}

#[test]
fn every_menu_entry_runs_its_command_line() {
    // At 21:00 UTC, "until morning" (08:00) is 11 hours away.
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
    let give = |dur: &str| {
        v(&[
            "host",
            "presence",
            "set",
            "away",
            "--for",
            dur,
            "--reason",
            "blut tray: give the GPU back",
            "--json",
        ])
    };
    let next = "blut tray: use the GPU at the next checkpoint";
    let now = "blut tray: use the GPU now";
    let want: Vec<(Vec<&str>, Option<Vec<String>>)> = vec![
        (
            vec!["Use GPU at next checkpoint (~4 min)", "for 1 hour"],
            Some(take("next-checkpoint", "1h", next)),
        ),
        (
            vec!["Use GPU at next checkpoint (~4 min)", "for 3 hours"],
            Some(take("next-checkpoint", "3h", next)),
        ),
        (
            vec![
                "Use GPU at next checkpoint (~4 min)",
                "until morning (08:00)",
            ],
            Some(take("next-checkpoint", "11h", next)),
        ),
        (
            vec!["Use GPU now (lose ~12 min)", "for 1 hour"],
            Some(take("now", "1h", now)),
        ),
        (
            vec!["Use GPU now (lose ~12 min)", "for 3 hours"],
            Some(take("now", "3h", now)),
        ),
        (
            vec!["Use GPU now (lose ~12 min)", "until morning (08:00)"],
            Some(take("now", "11h", now)),
        ),
        (vec!["Give GPU back", "for 1 hour"], Some(give("1h"))),
        (vec!["Give GPU back", "for 3 hours"], Some(give("3h"))),
        (
            vec!["Give GPU back", "until morning (08:00)"],
            Some(give("11h")),
        ),
        (
            vec!["Back to automatic"],
            Some(v(&["host", "presence", "clear", "--json"])),
        ),
        (vec!["Open BLUT"], None),
        (vec!["Refresh"], None),
    ];
    let (mut c, rec) = controller(FakeCli::new(Ok(fixture("draining"))));
    c.poll();
    let view = rec.last();
    let commands = view.commands();
    let paths: Vec<Vec<String>> = commands.iter().map(|(p, _, _)| p.clone()).collect();
    for (path, argv) in want {
        let (_, cmd, enabled) = commands
            .iter()
            .find(|(p, _, _)| p == &path)
            .unwrap_or_else(|| panic!("no entry {path:?} in {paths:?}"));
        assert!(enabled, "{path:?} is greyed out");
        let cli = FakeCli::new(Ok(fixture("draining")));
        let (mut c, _) = controller(cli.clone());
        assert!(c.perform(*cmd), "{path:?} quits");
        let calls = cli.calls();
        match argv {
            // The action, then a read to show what it did.
            Some(argv) => assert_eq!(calls, vec![argv, v(SHOW)], "{path:?}"),
            // Open BLUT and Refresh run no presence command, only the read.
            None => assert_eq!(calls, vec![v(SHOW)], "{path:?}"),
        }
    }
    let (_, quit, _) = commands
        .iter()
        .find(|(p, _, _)| p == &["Quit tray"])
        .expect("Quit tray");
    let cli = FakeCli::new(Ok(fixture("draining")));
    let (mut c, _) = controller(cli.clone());
    assert!(!c.perform(*quit));
    assert!(cli.calls().is_empty(), "quitting runs nothing");
}

#[test]
fn the_outcome_of_an_action_is_shown() {
    let cli = FakeCli::new(Ok(fixture("training")));
    let (mut c, rec) = controller(cli.clone());
    c.perform(Command::Presence(Action::Take {
        release: Release::NextCheckpoint,
        for_: For::Hours(1),
    }));
    let view = rec.last();
    assert!(
        view.details
            .contains(&"last: done: blut tray: use the GPU at the next checkpoint".to_string()),
        "{view:?}"
    );
    *cli.act.lock().unwrap() = Err(
        "`blut host presence set present` failed (exit status: 2): profile game does not exist"
            .into(),
    );
    c.perform(Command::Presence(Action::Take {
        release: Release::Now,
        for_: For::Hours(3),
    }));
    let text = rec.last().render();
    assert!(
        text.contains("last: `blut host presence set present` failed"),
        "{text}"
    );
    c.perform(Command::OpenBlut);
    assert!(rec.last().render().contains("last: opened blut-web open"));
}

#[test]
fn until_morning_follows_the_configured_morning() {
    let at = now();
    let a = Action::GiveBack {
        for_: For::UntilMorning,
    };
    let early = Morning {
        hour: 6,
        minute: 30,
    };
    let argv = a.argv(&at, early, "blut tray");
    assert_eq!(argv[5], "9h30m", "{argv:?}");
    // Just before the morning: at least a minute.
    let late: jiff::ZonedDateTime = "2026-12-24T07:59:40[UTC]".parse().unwrap();
    assert_eq!(a.argv(&late, Morning::default(), "x")[5], "1m");
}

#[test]
fn the_controller_loop_runs_clicks_and_stops_on_quit() {
    let cli = FakeCli::new(Ok(fixture("training")));
    let (c, rec) = controller(cli.clone());
    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(Command::Presence(Action::Automatic)).unwrap();
    tx.send(Command::Quit).unwrap();
    c.run(rx, std::time::Duration::from_secs(60));
    assert_eq!(
        cli.calls(),
        vec![
            v(SHOW),
            v(&["host", "presence", "clear", "--json"]),
            v(SHOW)
        ]
    );
    assert_eq!(rec.views.lock().unwrap().len(), 2);
}
