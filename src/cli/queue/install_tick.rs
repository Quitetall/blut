// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue install-tick`: print the user timer that runs `blut queue
//! tick` (docs/HOST_SCHEDULING.md, S2c-tick-freeze), or write it with
//! `--apply` into `$XDG_CONFIG_HOME/systemd/user/`. It never enables the
//! timer and never calls `systemctl`: the owner does. Hidden: it is the
//! timer's plumbing.

use std::path::PathBuf;

use anyhow::{Context as _, anyhow};

/// The units. `contrib/systemd/blut-presence.{service,timer}` are copies of
/// these, byte for byte (tests/presence_tick.rs checks it); the crate
/// package does not ship `contrib/`.
const UNITS: [(&str, &str); 2] = [
    ("blut-presence.service", SERVICE),
    ("blut-presence.timer", TIMER),
];

const SERVICE: &str = r#"# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# One presence tick (docs/HOST_SCHEDULING.md, S2c-tick-freeze): reads
# whether the owner is at the machine, writes presence.json, and freezes or
# thaws `--freezable` batch nodes as [presence.freeze] allows. Launch
# processes tick on their own while they run; this is the backstop for the
# time between launches. Without [presence] in broker.toml it does nothing.
# Started by blut-presence.timer; it has no [Install] section of its own.
#
# Install: `blut queue install-tick --apply` writes this file and
# blut-presence.timer into ~/.config/systemd/user/. Installing enables
# nothing. The owner enables the timer:
# systemctl --user daemon-reload && systemctl --user enable --now blut-presence.timer

[Unit]
Description=blut: presence tick

[Service]
Type=oneshot
ExecStart=%h/.local/bin/blut queue tick
TimeoutStartSec=60
Nice=5
"#;

const TIMER: &str = r#"# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# Runs blut-presence.service every 10 seconds, the default [presence]
# tick_secs (docs/HOST_SCHEDULING.md, S2c-tick-freeze). With a larger
# tick_secs, set OnUnitActiveSec to it. Installing it enables nothing; the
# owner enables it: systemctl --user enable --now blut-presence.timer

[Unit]
Description=blut: presence tick every 10 seconds

[Timer]
OnBootSec=1min
OnUnitActiveSec=10s
AccuracySec=2s
Unit=blut-presence.service

[Install]
WantedBy=timers.target
"#;

/// What the owner runs after `--apply`.
const ENABLE: &str =
    "systemctl --user daemon-reload && systemctl --user enable --now blut-presence.timer";

/// Arguments of `blut queue install-tick`.
#[derive(clap::Args, Debug)]
pub(crate) struct InstallTickArgs {
    /// Write the unit files (default: print them).
    #[arg(long)]
    apply: bool,
}

/// `$XDG_CONFIG_HOME/systemd/user`, else `~/.config/systemd/user`.
fn unit_dir() -> anyhow::Result<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".config"))
        })
        .ok_or_else(|| anyhow!("neither $XDG_CONFIG_HOME nor $HOME is set"))?;
    Ok(config.join("systemd").join("user"))
}

pub(crate) async fn run(
    _reg: &crate::framework::Catalog,
    args: InstallTickArgs,
) -> anyhow::Result<()> {
    let dir = unit_dir()?;
    if !args.apply {
        for (name, body) in UNITS {
            println!("# {}", dir.join(name).display());
            print!("{body}");
            println!();
        }
        println!("# Nothing was written. `blut queue install-tick --apply` writes these files;");
        println!("# it enables nothing. Then the owner runs: {ENABLE}");
        return Ok(());
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    for (name, body) in UNITS {
        let path = dir.join(name);
        let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, body).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| {
            let _ = std::fs::remove_file(&tmp);
            format!("write {}", path.display())
        })?;
        println!("wrote {}", path.display());
    }
    println!("Nothing was enabled. To start the timer, the owner runs: {ENABLE}");
    Ok(())
}
