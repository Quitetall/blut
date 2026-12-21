// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host setup [--apply|--undo] [--json]`: print, apply or undo the
//! user-manager drop-ins `[protect]` asks for (docs/HOST_SCHEDULING.md,
//! S1c-host-setup). Without a flag it prints the plan and changes nothing.
//! `--apply` and `--undo` need `yes` typed at a terminal
//! ([`TtyConsent`](crate::host_setup::apply::TtyConsent)); off a terminal
//! they are refused. The root layer is printed only: blut never runs sudo.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::cli::exit::{CliExit, EXIT_USAGE};
use crate::host_setup::apply::{self, Applied, HostPaths, NoTerminal, TtyConsent, Undone};
use crate::host_setup::{plan, probe};

/// Arguments of `blut host setup`.
#[derive(clap::Args, Debug)]
pub(crate) struct SetupArgs {
    /// Write the changes (default: print the plan).
    #[arg(long, conflicts_with = "undo")]
    apply: bool,
    /// Remove what an earlier `--apply` wrote.
    #[arg(long)]
    undo: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// An absolute directory from `var`, else `fallback` under the home
/// directory.
fn xdg_dir(var: &str, fallback: &[&str]) -> anyhow::Result<PathBuf> {
    if let Some(dir) = std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(dir);
    }
    let mut dir = dirs::home_dir().ok_or_else(|| anyhow::anyhow!("no home directory"))?;
    dir.extend(fallback);
    Ok(dir)
}

/// The user unit directory, blut's state directory and `systemctl`:
/// `$XDG_CONFIG_HOME/systemd/user` (default `~/.config/systemd/user`),
/// `$XDG_STATE_HOME/blut` (default `~/.local/state/blut`), and
/// `$BLUT_SYSTEMCTL` (default `systemctl`).
pub(super) fn host_paths() -> anyhow::Result<HostPaths> {
    let systemctl: OsString = crate::jobs::systemctl_command()
        .get_program()
        .to_os_string();
    Ok(HostPaths {
        unit_dir: xdg_dir("XDG_CONFIG_HOME", &[".config"])?
            .join("systemd")
            .join("user"),
        state_dir: xdg_dir("XDG_STATE_HOME", &[".local", "state"])?.join("blut"),
        systemctl,
    })
}

pub(crate) async fn run(_reg: &crate::framework::Catalog, args: SetupArgs) -> anyhow::Result<()> {
    // Boxed: the probe and the plan would otherwise grow every CLI future
    // that can reach this arm, and a test thread's stack overflowed.
    Box::pin(run_boxed(args)).await
}

async fn run_boxed(args: SetupArgs) -> anyhow::Result<()> {
    let host = host_paths()?;
    if args.undo {
        let undone = tokio::task::spawn_blocking(move || apply::undo(&host, &mut TtyConsent))
            .await?
            .map_err(usage_if_no_terminal)?;
        if args.json {
            crate::cli::json_out::emit("blut.host-setup-undo/v1", &undone)?;
        } else {
            print!("{}", render_undone(&undone));
        }
        return match undone {
            Undone::Declined => Err(CliExit::new(
                crate::cli::exit::EXIT_FAILED,
                "not undone: `yes` was not typed",
            )),
            _ => Ok(()),
        };
    }

    let cfg = crate::config::broker::load()?;
    let probe = probe::collect(&probe::ProbeInputs::host()).await;
    let disk = plan::OnDisk::read(&host.unit_dir, &cfg.protect)?;
    let plan = plan::plan(&probe, &cfg.protect, &disk);
    if !args.apply {
        if args.json {
            // The plan carries its own schema, `blut.host-setup-plan/v1`.
            println!("{}", serde_json::to_string_pretty(&plan)?);
            crate::cli::error_report::note_stdout_json();
        } else {
            print!("{}", plan::render(&plan));
            if plan.has_changes() {
                println!("Dry run: nothing was written. `blut host setup --apply` writes it.");
            }
        }
        return Ok(());
    }

    let systemd_version = probe.systemd_version;
    let plan_sha256 = plan.sha256.clone();
    let applied = tokio::task::spawn_blocking(move || {
        apply::apply(&plan, &host, systemd_version, &mut TtyConsent)
    })
    .await?
    .map_err(usage_if_no_terminal)?;
    if args.json {
        let mut value = serde_json::to_value(&applied)?;
        value["plan_sha256"] = plan_sha256.into();
        crate::cli::json_out::emit("blut.host-setup-apply/v1", &value)?;
    } else {
        print!("{}", render_applied(&applied, &plan_sha256));
    }
    match applied {
        Applied::Declined => Err(CliExit::new(
            crate::cli::exit::EXIT_FAILED,
            "not applied: `yes` was not typed",
        )),
        _ => Ok(()),
    }
}

/// The plan `blut host setup` prints: computed from this host, writing
/// nothing. For `blut init`.
pub(crate) async fn dry_run() -> anyhow::Result<plan::Plan> {
    let host = host_paths()?;
    let cfg = crate::config::broker::load()?;
    let probe = probe::collect(&probe::ProbeInputs::host()).await;
    let disk = plan::OnDisk::read(&host.unit_dir, &cfg.protect)?;
    Ok(plan::plan(&probe, &cfg.protect, &disk))
}

/// Exit 2 when consent was refused for want of a terminal.
fn usage_if_no_terminal(e: anyhow::Error) -> anyhow::Error {
    if e.downcast_ref::<NoTerminal>().is_some() {
        CliExit::wrap(EXIT_USAGE, e)
    } else {
        e
    }
}

fn render_applied(applied: &Applied, plan_sha256: &str) -> String {
    match applied {
        Applied::NothingToDo => {
            "nothing to do: every drop-in already has its text (no reload)\n".into()
        }
        Applied::Declined => "not applied: nothing was written\n".into(),
        Applied::Written {
            files,
            backups,
            manifest,
        } => {
            let mut out = String::new();
            for f in files {
                out.push_str(&format!("wrote {}\n", f.display()));
            }
            for b in backups {
                out.push_str(&format!("kept the earlier file as {}\n", b.display()));
            }
            out.push_str(&format!(
                "recorded in {}\nreloaded the user manager (systemctl --user daemon-reload)\n\
                 applied plan sha256:{plan_sha256}\nundo: {}\n",
                manifest.display(),
                plan::UNDO
            ));
            out
        }
    }
}

fn render_undone(undone: &Undone) -> String {
    match undone {
        Undone::NothingToUndo => "nothing to undo: no host-setup manifest\n".into(),
        Undone::Declined => "not undone: nothing was changed\n".into(),
        Undone::Done {
            removed,
            restored,
            kept,
            reloaded,
        } => {
            let mut out = String::new();
            for p in removed {
                out.push_str(&format!("deleted {}\n", p.display()));
            }
            for p in restored {
                out.push_str(&format!("restored {} from its .blut-prev\n", p.display()));
            }
            for k in kept {
                out.push_str(&format!("kept {}: {}\n", k.path.display(), k.why));
                if let Some(b) = &k.backup {
                    out.push_str(&format!("  its earlier file is still at {}\n", b.display()));
                }
            }
            if *reloaded {
                out.push_str("reloaded the user manager (systemctl --user daemon-reload)\n");
            } else {
                out.push_str("no unit file changed: no reload\n");
            }
            out
        }
    }
}
