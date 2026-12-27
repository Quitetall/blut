// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use anyhow::{Result, anyhow};
use blut_notify::custody::{Custodian, Sweeper};
use blut_notify::{Notification, NotificationEnvelope, NotifySink, Payload, SinkBoundary, deliver};
use clap::{Parser, ValueEnum};

#[derive(Parser)]
#[command(name = "blut-notify", about = "BLUT notification custody boundary")]
struct Cli {
    /// Notification rules + sink definitions. When present, tail the status,
    /// SLA and experiment-ledger sources as a daemon; without it, retain the one-envelope stdin mode.
    #[arg(long)]
    config: Option<std::path::PathBuf>,
    /// Process available lines once and exit (daemon/config mode).
    #[arg(long, default_value_t = false)]
    once: bool,
    /// Poll interval in seconds (daemon/config mode).
    #[arg(long, default_value_t = 5)]
    interval: u64,
    #[arg(long)]
    jobs_dir: Option<std::path::PathBuf>,
    #[arg(long)]
    sla: Option<std::path::PathBuf>,
    /// The experiment ledger to tail for `source = "ledger"` rules. Default:
    /// where the engine writes it, `$BLUT_TRAIN_DATA_DIR/exp-ledger.jsonl`
    /// (or `$LAMU_TRAIN_DATA_DIR`), else
    /// `<data_local_dir>/blut/train-data/exp-ledger.jsonl`.
    #[arg(long)]
    ledger: Option<std::path::PathBuf>,
    #[arg(long)]
    cursor: Option<std::path::PathBuf>,
    /// The engine's data directory, which holds `custody-validated.json`.
    /// Default: where the engine keeps it, `$BLUT_TRAIN_DATA_DIR` (or
    /// `$LAMU_TRAIN_DATA_DIR`), else `<data_local_dir>/blut/train-data`.
    #[arg(long)]
    data_dir: Option<std::path::PathBuf>,
    /// The `blut` program a held job runs `export sweep --quick` with, at
    /// most once per poll interval.
    #[arg(long, default_value = "blut")]
    cli: std::path::PathBuf,
    /// Put events' error text in status summaries, and a verdict's reason
    /// text (why it rejected or could not decide, its cautions) in ledger
    /// summaries (daemon/config mode). Both are free-form and can hold paths,
    /// names or credentials: they reach local sinks only, and restricted
    /// data never carries them.
    #[arg(long, default_value_t = false)]
    include_error_text: bool,
    /// Custody declaration for one-envelope stdin mode. An off-box
    /// declaration refuses every envelope: its summary is free text.
    #[arg(long, value_enum, default_value_t = BoundaryArg::OffBox)]
    boundary: BoundaryArg,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BoundaryArg {
    Local,
    OffBox,
}

impl From<BoundaryArg> for SinkBoundary {
    fn from(value: BoundaryArg) -> Self {
        match value {
            BoundaryArg::Local => Self::Local,
            BoundaryArg::OffBox => Self::OffBox,
        }
    }
}

struct StdoutSink(SinkBoundary);

impl NotifySink for StdoutSink {
    fn boundary(&self) -> SinkBoundary {
        self.0
    }

    fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
        let body = match payload {
            Payload::Local(envelope) => {
                serde_json::to_string(envelope).map_err(|error| error.to_string())?
            }
            Payload::OffBox(body) => body.as_str().to_string(),
        };
        println!("{body}");
        Ok(())
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(config_path) = cli.config {
        let config = blut_notify::config::NotifyConfig::load(&config_path)
            .map_err(|error| anyhow!("load {}: {error}", config_path.display()))?;
        let jobs_dir = cli.jobs_dir.unwrap_or_else(default_jobs_dir);
        let sla = cli.sla.unwrap_or_else(default_sla_path);
        let data_dir = cli.data_dir.unwrap_or_else(default_data_dir);
        let ledger = cli
            .ledger
            .unwrap_or_else(|| data_dir.join("exp-ledger.jsonl"));
        let interval = std::time::Duration::from_secs(cli.interval.max(1));
        let cursor = cli
            .cursor
            .unwrap_or_else(|| state_file("notify-cursors.json"));
        let sweeper = Sweeper::new(cli.cli, interval);
        if let Err(warning) = sweeper.check() {
            eprintln!("blut-notify: {warning}");
        }
        let mut notifier = blut_notify::tailer::Notifier::open(config, cursor)
            .map_err(|error| anyhow!(error))?
            .include_error_text(cli.include_error_text)
            .ledger(Some(ledger))
            .custodian(Custodian::new(Some(data_dir)).sweeper(sweeper));
        loop {
            let report = notifier
                .run_once(&jobs_dir, &sla)
                .map_err(|error| anyhow!(error))?;
            if report.lines_read > 0 || cli.once {
                eprintln!(
                    "blut-notify: lines={} matched={} delivered={} custody_refused={} malformed={}",
                    report.lines_read,
                    report.matched,
                    report.delivered,
                    report.custody_refused,
                    report.malformed
                );
            }
            if cli.once {
                return Ok(());
            }
            std::thread::sleep(interval);
        }
    }

    // Payloads arrive on stdin, never argv, so PHI cannot leak through the
    // process list. Tenant's custom Deserialize validates the wire identity.
    let envelope: NotificationEnvelope = serde_json::from_reader(std::io::stdin().lock())
        .map_err(|_| anyhow!("invalid notification envelope"))?;
    let mut sink = StdoutSink(cli.boundary.into());
    deliver(&mut sink, &Notification::local(envelope)).map_err(|error| anyhow!(error))
}

/// `$BLUT_TRAIN_DATA_DIR` (or `$LAMU_TRAIN_DATA_DIR`) when set: the root of a
/// separate BLUT install, whose jobs and `~/.blut` files live under it (the
/// engine's `blut::paths` rule; this crate does not depend on the engine, so
/// it is restated here).
fn state_root() -> Option<std::path::PathBuf> {
    state_root_from(&|name| std::env::var_os(name))
}

/// The `BLUT_*` variable `name`, else its pre-0.4 `LAMU_*` name: the engine's
/// `blut::paths::env_source` rule (a set-but-empty `BLUT_*` name falls back).
fn renamed(env: &Env<'_>, name: &str) -> Option<std::ffi::OsString> {
    let own = env(name);
    if own.as_ref().is_some_and(|v| !v.is_empty()) {
        return own;
    }
    let old = format!("LAMU_{}", name.strip_prefix("BLUT_").unwrap_or(name));
    env(&old).or(own)
}

fn state_root_from(env: &Env<'_>) -> Option<std::path::PathBuf> {
    renamed(env, "BLUT_TRAIN_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// An environment lookup, so path resolution is testable without mutating
/// the process environment.
type Env<'a> = dyn Fn(&str) -> Option<std::ffi::OsString> + 'a;

/// BLUT's state file `name`: under `$BLUT_TRAIN_DATA_DIR` when set, else
/// `$XDG_STATE_HOME/blut/<name>` (`~/.local/state/blut/<name>`), or the
/// pre-0.4 `~/.blut/<name>` while only that exists (the engine's
/// `blut::paths::store_path` rule).
fn state_file(name: &str) -> std::path::PathBuf {
    if let Some(root) = state_root() {
        return root.join(name);
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let state = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".local").join("state"));
    new_or_legacy(state.join("blut").join(name), home.join(".blut").join(name))
}

/// `new`, unless it is absent and the pre-0.4 `legacy` exists (the engine's
/// `blut::paths::store_default` rule: old stores stay in use until
/// until they are moved; `blut doctor` shows how).
fn new_or_legacy(new: std::path::PathBuf, legacy: std::path::PathBuf) -> std::path::PathBuf {
    let exists = |p: &std::path::Path| std::fs::symlink_metadata(p).is_ok();
    if !exists(&new) && exists(&legacy) {
        legacy
    } else {
        new
    }
}

/// The SLA log the engine writes: `$BLUT_SLA_PATH`, else `sla.jsonl` in the
/// BLUT home (`blut::sla::default_sla_path`).
fn default_sla_path() -> std::path::PathBuf {
    std::env::var_os("BLUT_SLA_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| state_file("sla.jsonl"))
}

fn default_data_dir() -> std::path::PathBuf {
    data_dir_from(&|name| std::env::var_os(name), dirs::data_local_dir())
}

/// The engine's `blut::paths::data_dir` rule, which holds the experiment
/// ledger and `custody-validated.json`: `$BLUT_TRAIN_DATA_DIR` (or
/// `$LAMU_TRAIN_DATA_DIR`) when it is set, else
/// `<data_local>/blut/train-data` (or the pre-0.4
/// `<data_local>/lamu/train-data` while only that exists). Unlike the jobs
/// dir, the engine's data dir takes a set-but-empty variable as given (the
/// working directory), and so does this.
fn data_dir_from(env: &Env<'_>, data_local: Option<std::path::PathBuf>) -> std::path::PathBuf {
    renamed(env, "BLUT_TRAIN_DATA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let base = data_local.unwrap_or_else(|| std::path::PathBuf::from(".local/share"));
            new_or_legacy(base.join("blut/train-data"), base.join("lamu/train-data"))
        })
}

fn default_jobs_dir() -> std::path::PathBuf {
    jobs_dir_from(&|name| std::env::var_os(name), dirs::data_local_dir())
}

/// The engine's `blut::paths::jobs_dir` rule: `$BLUT_TRAIN_JOBS_DIR`, else
/// `$BLUT_TRAIN_DATA_DIR/train-jobs`, else `<data_local>/blut/train-jobs`, or
/// the pre-0.4 `<data_local>/lamu/train-jobs` while only that exists
/// (each `BLUT_*` name falls back to its `LAMU_*` name),
/// where `data_local` is `dirs::data_local_dir()` (`$XDG_DATA_HOME` when set,
/// else `~/.local/share` on Linux). It used to be `$HOME/.local/share/...`
/// regardless of `$XDG_DATA_HOME`, so the notifier tailed an empty directory
/// while the engine wrote its jobs elsewhere.
fn jobs_dir_from(env: &Env<'_>, data_local: Option<std::path::PathBuf>) -> std::path::PathBuf {
    renamed(env, "BLUT_TRAIN_JOBS_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| state_root_from(env).map(|root| root.join("train-jobs")))
        .unwrap_or_else(|| {
            let base = data_local.unwrap_or_else(|| std::path::PathBuf::from(".local/share"));
            new_or_legacy(base.join("blut/train-jobs"), base.join("lamu/train-jobs"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn env(
        pairs: &'static [(&'static str, &'static str)],
    ) -> impl Fn(&str) -> Option<std::ffi::OsString> {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.into())
        }
    }

    #[test]
    fn jobs_dir_follows_the_engine_rule() {
        let xdg = Some(PathBuf::from("/xdg/data"));
        assert_eq!(
            jobs_dir_from(&env(&[]), xdg.clone()),
            PathBuf::from("/xdg/data/blut/train-jobs"),
            "the data-local dir ($XDG_DATA_HOME) decides by default"
        );
        assert_eq!(
            jobs_dir_from(&env(&[("LAMU_TRAIN_DATA_DIR", "/root")]), xdg.clone()),
            PathBuf::from("/root/train-jobs")
        );
        assert_eq!(
            jobs_dir_from(&env(&[("LAMU_TRAIN_DATA_DIR", "")]), xdg.clone()),
            PathBuf::from("/xdg/data/blut/train-jobs"),
            "an empty root is unset"
        );
        assert_eq!(
            jobs_dir_from(
                &env(&[
                    ("LAMU_TRAIN_JOBS_DIR", "/jobs"),
                    ("LAMU_TRAIN_DATA_DIR", "/root")
                ]),
                xdg
            ),
            PathBuf::from("/jobs")
        );
    }

    /// 0.4 moved the defaults under `blut/`; a pre-0.4 store stays in use
    /// while the new one is absent, as in the engine.
    #[test]
    fn a_pre_0_4_jobs_dir_stays_in_use_until_moved() {
        let td = tempfile::tempdir().unwrap();
        let data = td.path().to_path_buf();
        std::fs::create_dir_all(data.join("lamu/train-jobs")).unwrap();
        assert_eq!(
            jobs_dir_from(&env(&[]), Some(data.clone())),
            data.join("lamu/train-jobs")
        );
        std::fs::create_dir_all(data.join("blut/train-jobs")).unwrap();
        assert_eq!(
            jobs_dir_from(&env(&[]), Some(data.clone())),
            data.join("blut/train-jobs"),
            "the new location wins once it exists"
        );
    }

    /// POL-discover: the `BLUT_*` names win; the `LAMU_*` names are fallbacks.
    #[test]
    fn blut_names_win_and_lamu_names_fall_back() {
        let xdg = Some(PathBuf::from("/xdg/data"));
        assert_eq!(
            jobs_dir_from(
                &env(&[
                    ("BLUT_TRAIN_JOBS_DIR", "/new"),
                    ("LAMU_TRAIN_JOBS_DIR", "/old")
                ]),
                xdg.clone()
            ),
            PathBuf::from("/new")
        );
        assert_eq!(
            jobs_dir_from(
                &env(&[("BLUT_TRAIN_JOBS_DIR", ""), ("LAMU_TRAIN_JOBS_DIR", "/old")]),
                xdg.clone()
            ),
            PathBuf::from("/old"),
            "an empty BLUT_* name falls back"
        );
        assert_eq!(
            jobs_dir_from(&env(&[("BLUT_TRAIN_DATA_DIR", "/root")]), xdg.clone()),
            PathBuf::from("/root/train-jobs")
        );
        assert_eq!(
            data_dir_from(&env(&[("BLUT_TRAIN_DATA_DIR", "/root")]), xdg),
            PathBuf::from("/root")
        );
    }

    #[test]
    fn data_dir_follows_the_engine_rule() {
        let xdg = Some(PathBuf::from("/xdg/data"));
        assert_eq!(
            data_dir_from(&env(&[]), xdg.clone()),
            PathBuf::from("/xdg/data/blut/train-data")
        );
        assert_eq!(
            data_dir_from(&env(&[("LAMU_TRAIN_DATA_DIR", "/root")]), xdg.clone()),
            PathBuf::from("/root")
        );
        assert_eq!(
            data_dir_from(&env(&[("LAMU_TRAIN_JOBS_DIR", "/jobs")]), xdg),
            PathBuf::from("/xdg/data/blut/train-data"),
            "the jobs dir does not move the data dir"
        );
        assert_eq!(
            data_dir_from(&env(&[("LAMU_TRAIN_DATA_DIR", "")]), None),
            PathBuf::from(""),
            "the engine takes an empty data dir as given"
        );
    }
}
