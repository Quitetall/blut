// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut init`: the first run on a machine, safe to repeat. It writes a
//! default host config if there is none, calibrates this node if it has no
//! speed yet, and prints what `blut host setup` would change, without
//! changing it.
//!
//! Confirmation follows docs/CLI_STANDARD.md: `--yes` applies; at a terminal
//! it asks; on a pipe or with `--json` it prints the plan and changes
//! nothing. A step already done is kept, so a second run changes nothing.

use serde::Serialize;

use super::shared::{self, Confirm};

/// Schema of `blut init --json`.
pub(crate) const INIT_SCHEMA: &str = "blut.init/v1";

/// The host config `blut init` writes when there is none: every section is
/// optional, so it parses to the default (no pools, rules or presence).
pub(crate) const DEFAULT_CONFIG: &str = "\
# blut host config. Every section is optional: this file, as written by
# `blut init`, means no pools, no admission rules and no presence tracking.
#
# Sections (see docs/GENERAL_RUNNER.md and docs/HOST_SCHEDULING.md):
#   [pools.NAME]   slots = N           named slot pools jobs can wait on
#   [[rules]]      metric, cmp, limit  hold jobs while the host is busy
#   [queue]        classes and capacity
#   [presence]     caps while you are at the machine, and while you are away
#   [protect]      what `blut host setup` writes for the queue's slices
#
# A fuller example: contrib/broker.toml.example in the blut repository.
";

/// Arguments of `blut init`.
#[derive(clap::Args, Debug)]
pub(crate) struct InitArgs {
    /// Print the plan and what was done as JSON (schema `blut.init/v1`).
    #[arg(long)]
    json: bool,
}

/// What `init` does to one thing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    /// Already set up: left alone.
    Keep,
    /// Write the default config.
    Write,
    /// Measure this node's speed.
    Calibrate,
    /// Cannot be done here; `detail` says why.
    Skip,
}

#[derive(Debug, Serialize)]
struct Step {
    step: &'static str,
    action: Action,
    detail: String,
    done: bool,
}

#[derive(Debug, Serialize)]
struct Report {
    applied: bool,
    steps: Vec<Step>,
    /// What `blut host setup` would change, or why it cannot say.
    host_setup: serde_json::Value,
}

fn plan_steps() -> Vec<Step> {
    let config = match crate::paths::broker_config_path() {
        Some(path) if path.exists() => Step {
            step: "config",
            action: Action::Keep,
            detail: path.display().to_string(),
            done: false,
        },
        Some(path) => Step {
            step: "config",
            action: Action::Write,
            detail: path.display().to_string(),
            done: false,
        },
        None => Step {
            step: "config",
            action: Action::Skip,
            detail: "no home directory; set BLUT_BROKER_CONFIG".into(),
            done: false,
        },
    };
    let node = match crate::broker::node_identity::local() {
        Ok(identity) => {
            let calibrated = crate::broker::history::read_speeds()
                .map(|speeds| speeds.contains_key(&identity.id))
                .unwrap_or(false);
            Step {
                step: "node",
                action: if calibrated {
                    Action::Keep
                } else {
                    Action::Calibrate
                },
                detail: identity.id,
                done: false,
            }
        }
        Err(e) => Step {
            step: "node",
            action: Action::Skip,
            detail: format!("node identity: {e}"),
            done: false,
        },
    };
    vec![config, node]
}

fn describe(step: &Step) -> String {
    match (step.step, step.action) {
        ("config", Action::Keep) => format!("keep the host config at {}", step.detail),
        ("config", Action::Write) => format!("write a default host config to {}", step.detail),
        ("node", Action::Keep) => format!("keep node {}: already calibrated", step.detail),
        ("node", Action::Calibrate) => {
            format!("calibrate node {} (a few seconds of CPU)", step.detail)
        }
        (name, _) => format!("skip {name}: {}", step.detail),
    }
}

/// Write `DEFAULT_CONFIG` to `path`, never over an existing file.
fn write_config(path: &std::path::Path) -> anyhow::Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(DEFAULT_CONFIG.as_bytes())?;
    Ok(())
}

fn apply(steps: &mut [Step]) -> anyhow::Result<()> {
    for step in steps.iter_mut() {
        match step.action {
            Action::Write => {
                write_config(std::path::Path::new(&step.detail))?;
                step.done = true;
            }
            Action::Calibrate => {
                let speed = crate::broker::calibrate::calibrate_default(
                    &step.detail,
                    crate::broker::calibrate::DEFAULT_RUNS,
                )
                .map_err(|e| anyhow::anyhow!("calibrate: {e}"))?;
                crate::broker::history::record_speed(speed)
                    .map_err(|e| anyhow::anyhow!("record speed: {e}"))?;
                step.done = true;
            }
            Action::Keep | Action::Skip => {}
        }
    }
    Ok(())
}

/// Run `blut init`.
pub(crate) async fn run(
    _reg: &crate::framework::Catalog,
    args: InitArgs,
    flags: &shared::SharedFlags,
) -> anyhow::Result<()> {
    let json = args.json || flags.json;
    let mut steps = tokio::task::spawn_blocking(plan_steps).await?;
    let pending = steps
        .iter()
        .any(|s| matches!(s.action, Action::Write | Action::Calibrate));
    if !json {
        println!("blut init:");
        for step in &steps {
            println!("  {}", describe(step));
        }
    }
    let apply_now = pending
        && match shared::confirm(flags.yes, json, shared::interactive()) {
            Confirm::Apply => true,
            Confirm::Ask => shared::ask("Do this now?")?,
            Confirm::PlanOnly => false,
        };
    if apply_now {
        steps = tokio::task::spawn_blocking(move || apply(&mut steps).map(|()| steps)).await??;
    }
    let host_setup = super::host::setup::dry_run().await;
    if json {
        let host_setup = match &host_setup {
            Ok(plan) => serde_json::to_value(plan)?,
            Err(e) => serde_json::json!({ "error": format!("{e:#}") }),
        };
        return super::json_out::emit(
            INIT_SCHEMA,
            Report {
                applied: apply_now,
                steps,
                host_setup,
            },
        );
    }
    if apply_now {
        println!("done.");
    } else if pending {
        println!("nothing changed; run `blut init --yes` to do it.");
    } else {
        println!("nothing to do: this machine is set up.");
    }
    println!();
    match host_setup {
        Ok(plan) => {
            print!("{}", crate::host_setup::plan::render(&plan));
            if plan.has_changes() {
                println!("Dry run: nothing was written. `blut host setup --apply` writes it.");
            }
        }
        Err(e) => println!("host setup: cannot plan here: {e:#}"),
    }
    println!("\nNext: `blut status`, then `blut run -- echo hi`.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_config_parses_as_the_empty_config() {
        let cfg: crate::config::broker::BrokerConfig =
            toml::from_str(DEFAULT_CONFIG).expect("the default config parses");
        assert!(!cfg.presence.is_enabled());
    }

    #[test]
    fn writing_the_config_never_replaces_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blut").join("broker.toml");
        write_config(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), DEFAULT_CONFIG);
        std::fs::write(&path, "# mine\n").unwrap();
        assert!(write_config(&path).is_err(), "an existing config is kept");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "# mine\n");
    }

    #[test]
    fn a_kept_step_does_nothing() {
        let mut steps = vec![
            Step {
                step: "config",
                action: Action::Keep,
                detail: "/nonexistent/blut/broker.toml".into(),
                done: false,
            },
            Step {
                step: "node",
                action: Action::Skip,
                detail: "no identity".into(),
                done: false,
            },
        ];
        apply(&mut steps).unwrap();
        assert!(steps.iter().all(|s| !s.done));
        assert_eq!(
            describe(&steps[1]),
            "skip node: no identity",
            "a skipped step says why"
        );
    }
}
