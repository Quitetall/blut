// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the tray shows, as plain data: the icon, the tooltip and the menu.
//!
//! [`TrayView::of`] turns the last read into a view. The D-Bus side
//! ([`crate::sni`]) only draws a view and sends back the [`Command`] of the
//! entry clicked, so everything here is testable without a desktop.

use crate::action::{Action, For, Morning};
use crate::status::{GpuState, Loss, Release, Status};
use crate::text::about;

/// The icon, by state. Names from the freedesktop icon naming spec, which
/// Breeze (KDE) and Adwaita both have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Training,
    Draining,
    Yours,
    Away,
    /// Presence is off.
    Off,
    /// The last read failed.
    Error,
}

impl Icon {
    pub fn name(self) -> &'static str {
        match self {
            Icon::Training => "media-playback-start",
            Icon::Draining => "appointment-soon",
            Icon::Yours => "input-gaming",
            Icon::Away => "weather-clear-night",
            Icon::Off => "dialog-information",
            Icon::Error => "dialog-warning",
        }
    }

    fn of(state: GpuState) -> Icon {
        match state {
            GpuState::Training => Icon::Training,
            GpuState::Draining => Icon::Draining,
            GpuState::Yours => Icon::Yours,
            GpuState::Away => Icon::Away,
            GpuState::Off => Icon::Off,
        }
    }
}

/// What a menu entry does when clicked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// A `blut host presence` command line.
    Presence(Action),
    /// Open the GUI, else the TUI.
    OpenBlut,
    /// Read the status again now.
    Refresh,
    /// Leave the tray (the jobs are not touched).
    Quit,
}

/// One menu entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    /// A line of text that does nothing.
    Info(String),
    Separator,
    Item {
        label: String,
        command: Command,
        enabled: bool,
    },
    Submenu {
        label: String,
        entries: Vec<Entry>,
        enabled: bool,
    },
}

/// Everything the tray shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayView {
    pub icon: Icon,
    /// The one-line state, also the menu's first line.
    pub title: String,
    /// The tooltip's lines under the title.
    pub details: Vec<String>,
    pub menu: Vec<Entry>,
}

/// What the view is drawn from.
pub struct Inputs<'a> {
    /// The last read, or why it failed.
    pub read: &'a Result<Status, String>,
    /// What the last action said, if anything.
    pub last: Option<&'a str>,
    pub now_ms: u64,
    pub tz: &'a jiff::tz::TimeZone,
    pub morning: Morning,
}

fn durations(morning: Morning, enabled: bool, make: impl Fn(For) -> Action) -> Vec<Entry> {
    For::CHOICES
        .iter()
        .map(|&for_| Entry::Item {
            label: for_.words(morning),
            command: Command::Presence(make(for_)),
            enabled,
        })
        .collect()
}

impl TrayView {
    pub fn of(i: &Inputs<'_>) -> TrayView {
        let (icon, title, mut details, status) = match i.read {
            Ok(s) => (
                Icon::of(s.gpu_state()),
                s.summary(i.tz),
                {
                    let mut d = vec![s.presence_line()];
                    if !s.why.is_empty() {
                        d.push(s.why.clone());
                    }
                    d.extend(s.job_lines(i.now_ms));
                    d
                },
                Some(s),
            ),
            Err(e) => (
                Icon::Error,
                "GPU: cannot read presence".to_string(),
                vec![e.clone()],
                None,
            ),
        };
        if let Some(last) = i.last {
            details.push(format!("last: {last}"));
        }
        // Off: `presence set` refuses, so the actions are greyed out. A failed
        // read leaves them on: the command that sets may still work.
        let can_act = status.is_none_or(|s| s.configured);
        let next_label = match status.and_then(Status::next_checkpoint_secs) {
            Some(s) => format!("Use GPU at next checkpoint ({})", about(s)),
            None => "Use GPU at next checkpoint".into(),
        };
        let now_label = match status.map(Status::loss_if_now) {
            Some(Loss::About(s)) => format!("Use GPU now (lose {})", about(s)),
            Some(Loss::Unknown) => "Use GPU now (loss unknown)".into(),
            Some(Loss::Nothing) | None => "Use GPU now".into(),
        };
        let mut menu = vec![Entry::Info(title.clone())];
        if let Some(s) = status {
            menu.push(Entry::Info(s.presence_line()));
        }
        if let Some(last) = i.last {
            menu.push(Entry::Info(format!("last: {last}")));
        }
        menu.extend([
            Entry::Separator,
            Entry::Submenu {
                label: next_label,
                entries: durations(i.morning, can_act, |for_| Action::Take {
                    release: Release::NextCheckpoint,
                    for_,
                }),
                enabled: can_act,
            },
            Entry::Submenu {
                label: now_label,
                entries: durations(i.morning, can_act, |for_| Action::Take {
                    release: Release::Now,
                    for_,
                }),
                enabled: can_act,
            },
            Entry::Submenu {
                label: "Give GPU back".into(),
                entries: durations(i.morning, can_act, |for_| Action::GiveBack { for_ }),
                enabled: can_act,
            },
            Entry::Item {
                label: "Back to automatic".into(),
                command: Command::Presence(Action::Automatic),
                enabled: status.is_some_and(Status::has_override),
            },
            Entry::Separator,
            Entry::Item {
                label: "Open BLUT".into(),
                command: Command::OpenBlut,
                enabled: true,
            },
            Entry::Item {
                label: "Refresh".into(),
                command: Command::Refresh,
                enabled: true,
            },
            Entry::Item {
                label: "Quit tray".into(),
                command: Command::Quit,
                enabled: true,
            },
        ]);
        TrayView {
            icon,
            title,
            details,
            menu,
        }
    }

    /// The view as text, one entry per line, submenus indented: what
    /// `blut-tray --once` prints and what tests compare.
    pub fn render(&self) -> String {
        fn entries(out: &mut String, list: &[Entry], depth: usize) {
            let pad = "  ".repeat(depth);
            for e in list {
                match e {
                    Entry::Info(t) => out.push_str(&format!("{pad}{t}\n")),
                    Entry::Separator => out.push_str(&format!("{pad}----\n")),
                    Entry::Item { label, enabled, .. } => out.push_str(&format!(
                        "{pad}[{}] {label}\n",
                        if *enabled { "x" } else { " " }
                    )),
                    Entry::Submenu {
                        label,
                        entries: sub,
                        enabled,
                    } => {
                        out.push_str(&format!(
                            "{pad}[{}] {label} >\n",
                            if *enabled { "x" } else { " " }
                        ));
                        entries(out, sub, depth + 1);
                    }
                }
            }
        }
        let mut out = format!("icon: {}\ntitle: {}\n", self.icon.name(), self.title);
        for d in &self.details {
            out.push_str(&format!("tooltip: {d}\n"));
        }
        out.push_str("menu:\n");
        entries(&mut out, &self.menu, 1);
        out
    }

    /// Every command in the menu with the path of labels that leads to it.
    pub fn commands(&self) -> Vec<(Vec<String>, Command, bool)> {
        fn walk(
            list: &[Entry],
            path: &mut Vec<String>,
            out: &mut Vec<(Vec<String>, Command, bool)>,
        ) {
            for e in list {
                match e {
                    Entry::Item {
                        label,
                        command,
                        enabled,
                    } => {
                        let mut p = path.clone();
                        p.push(label.clone());
                        out.push((p, *command, *enabled));
                    }
                    Entry::Submenu { label, entries, .. } => {
                        path.push(label.clone());
                        walk(entries, path, out);
                        path.pop();
                    }
                    Entry::Info(_) | Entry::Separator => {}
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.menu, &mut Vec::new(), &mut out);
        out
    }
}
