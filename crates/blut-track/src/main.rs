// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-track` (reached as `blut track`): mirror runs to trackers.
//!
//! - `run [--once]`: poll every `poll_secs`, or once;
//! - `status [--json]`: what the state holds, with no network;
//! - `sync [--run ROOT] [--all]`: one poll now, also of runs older than the
//!   state (`--all`) or of one run;
//! - `doctor`: check the config, paths, tokens and the `blut` program, with
//!   no network.
//!
//! Exit codes: 0 done; 1 a poll had errors; 2 the config or a flag is wrong.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Result, anyhow};
use blut_track::config::{SinkSpec, TrackConfig, config_path};
use blut_track::sinks::bridge::{BridgeSink, BridgeSpec};
use blut_track::sinks::{Boundary, boundary_of};
use blut_track::source::Paths;
use blut_track::state::{State, state_dir};
use blut_track::{PollOptions, PollReport, Poller};
use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "blut-track",
    version,
    about = "Mirror BLUT runs to trackers (MLflow, W&B, Trackio)."
)]
struct Cli {
    /// track.toml. Default: $BLUT_TRACK_CONFIG, else
    /// $XDG_CONFIG_HOME/blut/track.toml.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Poll every `poll_secs` seconds, or once with --once.
    Run {
        /// Poll once and exit.
        #[arg(long)]
        once: bool,
    },
    /// Show what the state holds.
    Status {
        /// As JSON.
        #[arg(long)]
        json: bool,
    },
    /// Poll once now.
    Sync {
        /// Only this root run (its job id), whenever it started.
        #[arg(long)]
        run: Option<String>,
        /// Also runs that started before the state was made.
        #[arg(long)]
        all: bool,
    },
    /// Check the config, the paths, the tokens and the `blut` program.
    Doctor,
}

/// A usage or config error: exit 2.
#[derive(Debug)]
struct Usage(String);

impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Usage {}

fn env(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("blut-track: {e:#}");
            if e.downcast_ref::<Usage>().is_some() {
                ExitCode::from(2)
            } else {
                ExitCode::from(1)
            }
        }
    }
}

fn load_config(explicit: Option<&Path>) -> Result<(PathBuf, TrackConfig)> {
    let path = config_path(explicit, &env).map_err(Usage)?;
    let config = TrackConfig::load(&path).map_err(Usage)?;
    Ok((path, config))
}

fn paths() -> Result<Paths> {
    Paths::from_env(&env, dirs::data_local_dir()).map_err(|e| anyhow!(e))
}

fn state_root() -> Result<PathBuf> {
    state_dir(&env).map_err(|e| anyhow!(e))
}

fn run(cli: Cli) -> Result<ExitCode> {
    match cli.cmd {
        Cmd::Run { once } => {
            let (_, config) = load_config(cli.config.as_deref())?;
            let every = std::time::Duration::from_secs(config.track.poll_secs);
            let mut poller = Poller::new(config, paths()?, state_root()?).map_err(Usage)?;
            if let Err(warning) = poller.check_sweeper() {
                eprintln!("blut-track: {warning}");
            }
            loop {
                let report = poller
                    .poll_once(&PollOptions::new())
                    .map_err(|e| anyhow!(e))?;
                let ok = print_report(&report);
                if once {
                    return Ok(if ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    });
                }
                std::thread::sleep(every);
            }
        }
        Cmd::Sync { run, all } => {
            let (_, config) = load_config(cli.config.as_deref())?;
            let mut poller = Poller::new(config, paths()?, state_root()?).map_err(Usage)?;
            let mut options = PollOptions::new().backfill(all);
            if let Some(root) = run {
                options = options.only(root);
            }
            let report = poller.poll_once(&options).map_err(|e| anyhow!(e))?;
            Ok(if print_report(&report) {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        Cmd::Status { json } => {
            let dir = state_root()?;
            let state = State::load(&dir).map_err(|e| anyhow!(e))?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&state.map_or(serde_json::Value::Null, |s| {
                        serde_json::to_value(s).unwrap_or_default()
                    }))?
                );
                return Ok(ExitCode::SUCCESS);
            }
            let Some(state) = state else {
                println!("no state in {}: nothing mirrored yet", dir.display());
                return Ok(ExitCode::SUCCESS);
            };
            println!(
                "state {} (runs from {}; last poll {})",
                dir.display(),
                state.since_unix,
                state.last_poll_unix
            );
            for entry in state.entries.values() {
                let what = if let Some(refused) = &entry.refused {
                    format!("refused: {refused}")
                } else if let Some(err) = &entry.last_error {
                    format!("error: {err}")
                } else if entry.closed_for.is_some() {
                    "closed".into()
                } else {
                    "open".into()
                };
                println!(
                    "{} -> {}: {} [{}] points {} linked {} {}",
                    entry.root_run_uid,
                    entry.sink,
                    entry.external_id.as_deref().unwrap_or("-"),
                    what,
                    entry.points_sent,
                    entry.linked,
                    entry.url.as_deref().unwrap_or(""),
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Doctor => doctor(cli.config.as_deref()),
    }
}

/// Print `report`; `true` when it had no errors.
fn print_report(report: &PollReport) -> bool {
    println!(
        "polled {} runs, {} mirrors: {} points in {} requests, {} closed, {} refused by custody",
        report.runs, report.entries, report.points, report.requests, report.closed, report.refused
    );
    for e in &report.errors {
        eprintln!("blut-track: {e}");
    }
    report.errors.is_empty()
}

fn doctor(explicit: Option<&Path>) -> Result<ExitCode> {
    let (path, config) = load_config(explicit)?;
    let mut ok = true;
    println!("config {}: ok", path.display());
    let paths = paths()?;
    for (what, p) in [
        ("run ledger", &paths.run_ledger),
        ("experiment ledger", &paths.exp_ledger),
        ("jobs", &paths.jobs_dir),
    ] {
        println!(
            "{what} {}: {}",
            p.display(),
            if p.exists() { "found" } else { "absent" }
        );
    }
    println!("state {}", state_root()?.display());
    for sink in &config.track.sink {
        match sink {
            SinkSpec::Mlflow {
                name, url, token, ..
            } => {
                let boundary = match boundary_of(url) {
                    Boundary::Local => "loopback",
                    Boundary::OffBox => "off-box: restricted tenants never reach it",
                };
                let token = match token {
                    None => "no token".to_string(),
                    Some(t) if env(&t.name).is_some() => format!("token ${} set", t.name),
                    Some(t) => {
                        ok = false;
                        format!("token ${} NOT set", t.name)
                    }
                };
                println!("sink {name} (mlflow) {url}: {boundary}; {token}");
            }
            SinkSpec::Wandb { .. } | SinkSpec::Trackio { .. } => {
                ok &= doctor_bridge(sink, &state_root()?);
            }
            _ => println!("sink {}: unknown kind", sink.name()),
        }
    }
    if config.track.route.is_empty() {
        println!("no [[track.route]]: only runs whose [track] mirror names a sink are mirrored");
    }
    let blut = &config.track.blut;
    if find_program(blut).is_none() {
        ok = false;
        println!("program {blut}: NOT found; links cannot be recorded");
    } else {
        println!("program {blut}: found");
    }
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

/// A bridge sink: where it sends, its credentials, and whether its Python
/// imports the library. No network.
fn doctor_bridge(sink: &SinkSpec, state_dir: &Path) -> bool {
    let spec = match BridgeSpec::of(sink, state_dir) {
        Ok(spec) => spec,
        Err(e) => {
            println!("sink {}: {e}", sink.name());
            return false;
        }
    };
    let mut ok = true;
    let boundary = match spec.boundary {
        Boundary::Local => "on this machine",
        Boundary::OffBox => "off-box: restricted tenants never reach it",
    };
    let mut creds = Vec::new();
    for (var, secret) in &spec.secrets {
        if env(&secret.name).is_some() {
            creds.push(format!("${} set (as {var})", secret.name));
        } else {
            ok = false;
            creds.push(format!("${} NOT set", secret.name));
        }
    }
    let creds = if creds.is_empty() {
        "no credentials".to_string()
    } else {
        creds.join(", ")
    };
    let python = &spec.python;
    let import = match find_program(python) {
        None => {
            ok = false;
            format!("python {python} NOT found")
        }
        Some(_) => match BridgeSink::probe(&spec) {
            Ok(versions) => versions,
            Err(e) => {
                ok = false;
                format!("{python}: {e}")
            }
        },
    };
    println!(
        "sink {} ({}): {boundary}; {creds}; {import}",
        spec.name,
        spec.kind.as_str()
    );
    ok
}

fn find_program(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    std::env::split_paths(&env("PATH")?)
        .map(|dir| dir.join(name))
        .find(|c| c.is_file())
}
