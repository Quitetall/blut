// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The tray's loop: read, show, act.
//!
//! [`Controller`] reads `presence show --json` through a [`Cli`], turns it
//! into a [`TrayView`] and hands it to a [`Surface`]. A clicked entry comes
//! back as a [`Command`] on a channel; the controller runs it and reads
//! again. The D-Bus tray is one [`Surface`]; tests use another.

use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use crate::action::{Morning, show_argv};
use crate::cli::Cli;
use crate::status::Status;
use crate::view::{Command, Inputs, TrayView};

/// Where a view is shown.
pub trait Surface {
    /// Show `view`, replacing what was shown.
    fn show(&mut self, view: TrayView);
    /// Whether the surface is gone (the desktop's tray host left for good).
    fn closed(&self) -> bool {
        false
    }
}

/// How "Open BLUT" is opened: start the GUI or the TUI, and return the
/// command line it ran, or why it could not.
pub type Opener = Box<dyn Fn() -> Result<String, String> + Send>;

/// The loop's state.
pub struct Controller<C: Cli, S: Surface> {
    pub cli: C,
    pub surface: S,
    pub tz: jiff::tz::TimeZone,
    pub morning: Morning,
    /// The clock: now as a zoned time.
    pub now: Box<dyn Fn() -> jiff::ZonedDateTime + Send>,
    pub opener: Opener,
    /// Who the override reasons name (`blut tray`).
    pub from: String,
    read: Result<Status, String>,
    last: Option<String>,
}

impl<C: Cli, S: Surface> Controller<C, S> {
    pub fn new(cli: C, surface: S, tz: jiff::tz::TimeZone, opener: Opener) -> Self {
        let clock_tz = tz.clone();
        Controller {
            cli,
            surface,
            tz,
            morning: Morning::default(),
            now: Box::new(move || jiff::ZonedDateTime::now().with_time_zone(clock_tz.clone())),
            opener,
            from: "blut tray".into(),
            read: Err("not read yet".into()),
            last: None,
        }
    }

    /// The last read.
    pub fn status(&self) -> &Result<Status, String> {
        &self.read
    }

    /// The view of the last read.
    pub fn view(&self) -> TrayView {
        let now = (self.now)();
        let now_ms = u64::try_from(now.timestamp().as_millisecond()).unwrap_or(0);
        TrayView::of(&Inputs {
            read: &self.read,
            last: self.last.as_deref(),
            now_ms,
            tz: &self.tz,
            morning: self.morning,
        })
    }

    /// Read the status and show it.
    pub fn poll(&mut self) {
        self.read = self
            .cli
            .run(&show_argv())
            .and_then(|out| Status::parse(&out));
        let view = self.view();
        self.surface.show(view);
    }

    /// Run `cmd`, then read and show. `false` when the tray should quit.
    pub fn perform(&mut self, cmd: Command) -> bool {
        match cmd {
            Command::Quit => return false,
            Command::Refresh => {}
            Command::OpenBlut => {
                self.last = Some(match (self.opener)() {
                    Ok(ran) => format!("opened {ran}"),
                    Err(e) => format!("cannot open BLUT: {e}"),
                });
            }
            Command::Presence(action) => {
                let now = (self.now)();
                let argv = action.argv(&now, self.morning, &self.from);
                self.last = Some(match self.cli.run(&argv) {
                    Ok(_) => format!("done: {}", action.reason(&self.from)),
                    Err(e) => e,
                });
            }
        }
        self.poll();
        true
    }

    /// Poll every `interval` and run each command that arrives, until a
    /// [`Command::Quit`], the sender is gone or the surface closes.
    pub fn run(mut self, commands: Receiver<Command>, interval: Duration) {
        self.poll();
        loop {
            if self.surface.closed() {
                return;
            }
            match commands.recv_timeout(interval) {
                Ok(cmd) => {
                    if !self.perform(cmd) {
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) => self.poll(),
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }
}
