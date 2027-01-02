// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The D-Bus side: a StatusNotifierItem (KDE Plasma's tray, and any desktop
//! with an SNI host) drawn from a [`TrayView`].
//!
//! [`SniTray`] holds the view to draw and the sender its menu entries send
//! their [`Command`] on. A click never runs anything on the D-Bus thread: it
//! only sends, and the controller's thread runs the command.

use std::sync::mpsc::Sender;

use ksni::blocking::TrayMethods as _;
use ksni::menu::{StandardItem, Submenu};

use crate::controller::Surface;
use crate::view::{Command, Entry, Icon, TrayView};

/// A label as dbusmenu reads it: one `_` marks the access key, so each is
/// doubled to show as itself.
pub fn menu_label(text: &str) -> String {
    text.replace('_', "__")
}

/// Text for the tooltip's description, which hosts read as a subset of
/// HTML: `&`, `<` and `>` are escaped.
pub fn markup_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The tray item ksni serves.
pub struct SniTray {
    pub view: TrayView,
    pub commands: Sender<Command>,
}

fn items(entries: &[Entry]) -> Vec<ksni::MenuItem<SniTray>> {
    entries
        .iter()
        .map(|e| match e {
            Entry::Info(text) => StandardItem {
                label: menu_label(text),
                enabled: false,
                ..Default::default()
            }
            .into(),
            Entry::Separator => ksni::MenuItem::Separator,
            Entry::Item {
                label,
                command,
                enabled,
            } => {
                let command = *command;
                StandardItem {
                    label: menu_label(label),
                    enabled: *enabled,
                    // The XDG activation token is for raising a window;
                    // a command opens none itself, so it goes unused.
                    activate: Box::new(move |tray: &mut SniTray, _token: Option<String>| {
                        // The controller is gone only when the tray is
                        // quitting; then there is nobody to run it.
                        let _ = tray.commands.send(command);
                    }),
                    ..Default::default()
                }
                .into()
            }
            Entry::Submenu {
                label,
                entries,
                enabled,
            } => Submenu {
                label: menu_label(label),
                enabled: *enabled,
                submenu: items(entries),
                ..Default::default()
            }
            .into(),
        })
        .collect()
}

impl ksni::Tray for SniTray {
    /// A left click opens the menu, as a right click does.
    const MENU_ON_ACTIVATE: bool = true;

    fn id(&self) -> String {
        "blut-tray".into()
    }

    fn category(&self) -> ksni::Category {
        ksni::Category::SystemServices
    }

    fn title(&self) -> String {
        self.view.title.clone()
    }

    fn icon_name(&self) -> String {
        self.view.icon.name().into()
    }

    fn status(&self) -> ksni::Status {
        match self.view.icon {
            Icon::Error => ksni::Status::NeedsAttention,
            _ => ksni::Status::Active,
        }
    }

    fn attention_icon_name(&self) -> String {
        Icon::Error.name().into()
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        ksni::ToolTip {
            icon_name: self.view.icon.name().into(),
            icon_pixmap: Vec::new(),
            title: self.view.title.clone(),
            description: markup_escape(&self.view.details.join("\n")),
        }
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        items(&self.view.menu)
    }
}

/// The ksni menu of `view`, for tests: (label, enabled, children) per item,
/// `----` for a separator.
pub fn menu_outline(view: &TrayView) -> Vec<String> {
    fn walk(list: &[ksni::MenuItem<SniTray>], depth: usize, out: &mut Vec<String>) {
        for item in list {
            let pad = "  ".repeat(depth);
            match item {
                ksni::MenuItem::Standard(s) => {
                    out.push(format!("{pad}{} enabled={}", s.label, s.enabled))
                }
                ksni::MenuItem::Submenu(s) => {
                    out.push(format!("{pad}{} > enabled={}", s.label, s.enabled));
                    walk(&s.submenu, depth + 1, out);
                }
                ksni::MenuItem::Separator => out.push(format!("{pad}----")),
                other => out.push(format!("{pad}{other:?}")),
            }
        }
    }
    let mut out = Vec::new();
    walk(&items(&view.menu), 0, &mut out);
    out
}

/// Click the menu entry at `path` (labels as the view has them) in ksni's
/// own menu, as the desktop would; `false` when there is no such entry.
pub fn click(tray: &mut SniTray, path: &[&str]) -> bool {
    fn find<'a>(
        list: &'a [ksni::MenuItem<SniTray>],
        path: &[&str],
    ) -> Option<&'a StandardItem<SniTray>> {
        let (first, rest) = path.split_first()?;
        let label = menu_label(first);
        list.iter().find_map(|item| match item {
            ksni::MenuItem::Standard(s) if rest.is_empty() && s.label == label => Some(s),
            ksni::MenuItem::Submenu(s) if !rest.is_empty() && s.label == label => {
                find(&s.submenu, rest)
            }
            _ => None,
        })
    }
    let menu = items(&tray.view.menu);
    match find(&menu, path) {
        Some(item) => {
            (item.activate)(tray, None);
            true
        }
        None => false,
    }
}

/// The desktop's tray, as a [`Surface`].
pub struct SniSurface {
    handle: ksni::blocking::Handle<SniTray>,
}

impl SniSurface {
    /// Register the item on the session bus. Fails without a session bus or
    /// a StatusNotifierWatcher (no tray host on this desktop).
    pub fn spawn(view: TrayView, commands: Sender<Command>) -> Result<Self, String> {
        let handle = SniTray { view, commands }
            .spawn()
            .map_err(|e| format!("cannot show the tray icon: {e}"))?;
        Ok(SniSurface { handle })
    }
}

impl Surface for SniSurface {
    fn show(&mut self, view: TrayView) {
        self.handle.update(|tray| tray.view = view);
    }

    fn closed(&self) -> bool {
        self.handle.is_stopped()
    }
}
