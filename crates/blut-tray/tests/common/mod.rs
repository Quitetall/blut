// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Test support: the contract fixtures, a fake CLI, a recording surface and
//! a fixed clock. No test runs a real `blut`, opens a D-Bus connection or
//! reads the host.

#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use blut_tray::cli::Cli;
use blut_tray::controller::{Controller, Surface};
use blut_tray::view::TrayView;

/// `blut host presence show --json` as the GPU handoff contract prints it,
/// in the repository's shared fixtures (the TUI's tests read the same files).
pub fn fixture(name: &str) -> String {
    let path = format!(
        "{}/../../tests/fixtures/gpu_handoff/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// Every fixture, by name.
pub const FIXTURES: &[&str] = &[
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

/// 2026-12-23 21:00:00 UTC, the fixtures' "now".
pub const NOW_MS: u64 = 1_798_059_600_000;

pub fn now() -> jiff::ZonedDateTime {
    jiff::Timestamp::from_millisecond(NOW_MS as i64)
        .unwrap()
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
}

/// A CLI that answers `presence show` with `show` and anything else with
/// `act`, and records every command line.
#[derive(Clone)]
pub struct FakeCli {
    pub calls: Arc<Mutex<Vec<Vec<String>>>>,
    pub show: Arc<Mutex<Result<String, String>>>,
    pub act: Arc<Mutex<Result<String, String>>>,
}

impl FakeCli {
    pub fn new(show: Result<String, String>) -> Self {
        FakeCli {
            calls: Arc::default(),
            show: Arc::new(Mutex::new(show)),
            act: Arc::new(Mutex::new(Ok(
                r#"{"schema":"blut.presence-set-result/v1"}"#.into(),
            ))),
        }
    }

    pub fn calls(&self) -> Vec<Vec<String>> {
        self.calls.lock().unwrap().clone()
    }
}

impl Cli for FakeCli {
    fn run(&self, args: &[String]) -> Result<String, String> {
        self.calls.lock().unwrap().push(args.to_vec());
        if args.get(2).map(String::as_str) == Some("show") {
            self.show.lock().unwrap().clone()
        } else {
            self.act.lock().unwrap().clone()
        }
    }
}

/// A surface that keeps every view it was shown.
#[derive(Clone, Default)]
pub struct Recorder {
    pub views: Arc<Mutex<Vec<TrayView>>>,
}

impl Recorder {
    pub fn last(&self) -> TrayView {
        self.views
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("a view was shown")
    }
}

impl Surface for Recorder {
    fn show(&mut self, view: TrayView) {
        self.views.lock().unwrap().push(view);
    }
}

/// A controller over `cli` on the fixed clock in UTC, opening BLUT with a
/// fake that records nothing and says what it would run.
pub fn controller(cli: FakeCli) -> (Controller<FakeCli, Recorder>, Recorder) {
    let rec = Recorder::default();
    let mut c = Controller::new(
        cli,
        rec.clone(),
        jiff::tz::TimeZone::UTC,
        Box::new(|| Ok("blut-web open".into())),
    );
    c.now = Box::new(now);
    (c, rec)
}

/// Compare `actual` with the golden file `tests/goldens/<name>.txt`, or
/// rewrite it when `BLUT_UPDATE_TRAY_GOLDENS` is set.
pub fn golden(name: &str, actual: &str) {
    let path = format!("{}/tests/goldens/{name}.txt", env!("CARGO_MANIFEST_DIR"));
    if std::env::var_os("BLUT_UPDATE_TRAY_GOLDENS").is_some() {
        std::fs::create_dir_all(format!("{}/tests/goldens", env!("CARGO_MANIFEST_DIR"))).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e} (BLUT_UPDATE_TRAY_GOLDENS=1 writes it)"));
    assert!(
        want == actual,
        "{name} differs from its golden {path}; set BLUT_UPDATE_TRAY_GOLDENS=1 if the change \
         is intended\n--- golden ---\n{want}--- actual ---\n{actual}--- end ---"
    );
}
