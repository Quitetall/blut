// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut schedule`: schedules, the auto-run policy, sensors and SLAs.

use super::*;

/// What `blut schedule policy enable` tells the operator to put in cron. It used to
/// print `<exe> auto`, a verb `blut` does not have, so the advertised cron
/// line failed every 30 minutes into a log nobody reads. The policy is read
/// by the `auto-train-policy` sensor; `sensor eval` exits 0 only when every
/// gate passes, so it chains in front of the recipe the operator picks.
pub(super) fn policy_cron_hint(exe: &str, log_path: &str, policy_override: Option<&str>) -> String {
    let exe = update::shell_join(&[exe.to_string()]);
    let log = update::shell_join(&[log_path.to_string()]);
    // cron starts with a minimal environment: a policy chosen through
    // `$BLUT_TRAIN_POLICY` must be named on the line, or the sensor reads the
    // default policy file instead of the one just enabled.
    let env = policy_override
        .map(|p| {
            format!(
                "BLUT_TRAIN_POLICY={} ",
                update::shell_join(&[p.to_string()])
            )
        })
        .unwrap_or_default();
    format!(
        "# The policy gates the `auto-train-policy` sensor (exit 0 = run now).\n\
         # To act on it every 30 min, add to crontab with your recipe and args:\n\
         */30 * * * * {env}{exe} schedule sensor eval auto-train-policy >> {log} 2>&1 && \
         {exe} recipe run <RECIPE> --args '<JSON>' >> {log} 2>&1\n"
    )
}

pub(super) fn run_sensor_cmd(cmd: SensorCommand) -> Result<()> {
    use crate::sensor;
    match cmd {
        SensorCommand::List { json } => {
            let sensors = sensor::registry();
            if json {
                let arr: Vec<serde_json::Value> = sensors
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "name": s.name(),
                            "description": s.description(),
                            "outcome": s.evaluate(),
                        })
                    })
                    .collect();
                json_out::emit_list("blut.sensors/v1", "sensors", &arr)?;
                return Ok(());
            }
            let (hname, hstatus, hdetail) = ("sensor", "status", "detail");
            println!("{hname:<20} {hstatus:<6} {hdetail}");
            for s in &sensors {
                let o = s.evaluate();
                let detail = if o.reason().is_empty() {
                    s.description()
                } else {
                    o.reason()
                };
                let (name, tag) = (s.name(), o.tag());
                println!("{name:<20} {tag:<6} {detail}");
            }
            Ok(())
        }
        SensorCommand::Eval { name, json } => {
            let s = sensor::find(&name).ok_or_else(|| {
                anyhow!("unknown sensor '{name}' — see `blut schedule sensor list`")
            })?;
            let o = s.evaluate();
            if json {
                json_out::emit(
                    "blut.sensor-eval/v1",
                    serde_json::json!({ "name": s.name(), "outcome": o }),
                )?;
            } else {
                println!("{}: {} {}", s.name(), o.tag(), o.reason());
            }
            // Exit code is the contract: 0 = READY, 1 = SKIP/WAIT — so a
            // cron/daemon can gate a launch on `blut schedule sensor eval <name>`.
            // The outcome is already printed, so the error is silent.
            if matches!(o, crate::sensor::SensorOutcome::Ready) {
                Ok(())
            } else {
                Err(CliExit::silent(exit::EXIT_FAILED))
            }
        }
    }
}

/// `blut schedule sla check` (ADR 0094) — evaluate the rule file over every recorded run
/// and append new breaches to `sla.jsonl`. Exit 1 while any breach is active (a
/// cron/CI alert gate), even when its durable row already exists.
pub(super) fn run_sla_cmd(cmd: SlaCommand) -> Result<()> {
    match cmd {
        SlaCommand::Check { rules, out, json } => {
            let from_env = std::env::var_os("BLUT_SLA_RULES").map(std::path::PathBuf::from);
            let explicit = rules.is_some() || from_env.is_some();
            let rules_path = rules.or(from_env).unwrap_or_else(|| {
                crate::paths::store_path(crate::paths::Store::SlaRules)
                    .unwrap_or_else(|| "sla.toml".into())
            });
            // A rule file you named that is not there is a typo, not "no
            // rules": it used to report 0 breaches and exit 0.
            if explicit && !rules_path.is_file() {
                return Err(anyhow!(
                    "SLA rule file {} does not exist (from --rules or $BLUT_SLA_RULES)",
                    rules_path.display()
                ));
            }
            let out_path = out.unwrap_or_else(crate::sla::default_sla_path);
            let report = crate::sla::check_paths(&rules_path, &out_path)
                .with_context(|| format!("check SLA rules {}", rules_path.display()))?;
            if json {
                json_out::emit_list("blut.sla-check/v1", "breaches", &report.breaches)?;
            } else {
                println!(
                    "sla check: {} rule(s) × {} run(s) → {} active breach(es), {} new row(s) in {}",
                    report.rule_count,
                    report.run_count,
                    report.breaches.len(),
                    report.new_rows,
                    out_path.display()
                );
            }
            if !report.breaches.is_empty() {
                // The breaches are already printed.
                return Err(CliExit::silent(exit::EXIT_FAILED));
            }
            Ok(())
        }
    }
}

pub(super) async fn run_schedule_cmd(
    reg: &crate::framework::Catalog,
    cmd: ScheduleCommand,
) -> Result<()> {
    use crate::schedule;
    match cmd {
        ScheduleCommand::List { json } => {
            let recipes = schedule::list().map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.schedules/v1",
                    serde_json::json!({ "recipes": recipes }),
                );
            }
            if recipes.is_empty() {
                println!("no blut schedules installed.");
            } else {
                println!("installed recipe timers:");
                for r in recipes {
                    println!("  {r}");
                }
            }
            Ok(())
        }
        ScheduleCommand::Install {
            recipe,
            calendar,
            args,
            tenant,
            shared_cache,
            no_cache,
            sync_io,
            experiment,
            json,
        } => {
            // Validate the recipe exists + the args parse before touching
            // systemd, so a typo doesn't leave a broken unit behind.
            let def = recipe::lookup_recipe(reg, &recipe)?;
            // `--calendar` wins; otherwise fall back to the recipe's built-in
            // SCHEDULE (E1↔E5). Neither present → hard error (no silent default).
            let calendar = calendar
                .or_else(|| def.schedule.map(str::to_string))
                .ok_or_else(|| {
                    anyhow!(
                        "recipe '{recipe}' has no built-in SCHEDULE; pass --calendar <OnCalendar>"
                    )
                })?;
            let parsed: serde_json::Value = serde_json::from_str(&args)
                .with_context(|| format!("parse --args as JSON: {args}"))?;
            // Compile now, as `recipe run` will when the timer fires: args
            // that only parsed as JSON used to install a timer that failed
            // every time it ran, visible only in the journal.
            (def.compile_fn)(parsed)
                .map_err(|e| anyhow!("recipe '{recipe}' rejects these --args: {e}"))?;
            // The same up-front tenant checks as `recipe run`: a tenant the
            // quota policy does not know would refuse every firing.
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            crate::config::tenants::TenantQuotaPolicy::load()?
                .fraction_for(&tenant)
                .map_err(|e| anyhow!("{e}"))?;
            let options = schedule::ScheduleOptions {
                tenant: Some(tenant.to_string()),
                shared_cache,
                no_cache,
                sync_io,
                experiment,
            };
            let carried = schedule::install_with(&recipe, &calendar, &args, &options)
                .map_err(|e| anyhow!("{e}"))?;
            eprintln!("installed timer blut-{recipe}.timer (OnCalendar={calendar})");
            eprintln!("runs as: recipe run {recipe} --tenant {tenant} (and the flags given)");
            if carried.is_empty() {
                eprintln!("environment: none of the carried variables is set here");
            } else {
                eprintln!("environment: {}", carried.join(", "));
            }
            eprintln!("inspect: systemctl --user list-timers | grep {recipe}");
            if json {
                return json_out::emit(
                    "blut.schedule-install-result/v1",
                    serde_json::json!({
                        "recipe": recipe,
                        "timer": format!("blut-{recipe}.timer"),
                        "calendar": calendar,
                        "tenant": tenant.to_string(),
                        "environment": carried,
                    }),
                );
            }
            Ok(())
        }
        ScheduleCommand::Uninstall { recipe, json } => {
            schedule::uninstall(&recipe).map_err(|e| anyhow!("{e}"))?;
            eprintln!("removed timer for {recipe}");
            if json {
                return json_out::emit(
                    "blut.schedule-uninstall-result/v1",
                    serde_json::json!({ "recipe": recipe, "removed": true }),
                );
            }
            Ok(())
        }
        ScheduleCommand::Policy { cmd } => run_policy(cmd),
        ScheduleCommand::Sensor { cmd } => run_sensor_cmd(cmd),
        ScheduleCommand::Sla { cmd } => run_sla_cmd(cmd),
        ScheduleCommand::Daemon {
            triggers,
            once,
            interval,
            cli,
        } => crate::sensord::run(triggers, once, interval, cli).await,
    }
}

pub(super) fn run_policy(cmd: PolicyCommand) -> Result<()> {
    use crate::policy;
    let path = policy::policy_path()?;
    let unknown = policy::unknown_keys_at(&path);
    if !unknown.is_empty() {
        eprintln!(
            "warning: {} has key(s) BLUT does not recognise: {}. They are ignored \
             (check for typos), and `policy enable`/`disable` rewrite the file without them.",
            path.display(),
            unknown.join(", ")
        );
    }
    match cmd {
        PolicyCommand::Show { json: true } => {
            let p = policy::load().context("load policy")?;
            json_out::emit(
                "blut.policy/v1",
                serde_json::json!({ "path": path, "policy": p }),
            )?;
        }
        PolicyCommand::Show { json: false } => {
            let p = policy::load().context("load policy")?;
            print!(
                "{}",
                toml::to_string_pretty(&p).map_err(|e| anyhow!("serialize policy: {e}"))?
            );
            let path = policy::policy_path()?;
            eprintln!("# loaded from: {}", path.display());
        }
        PolicyCommand::Enable { json } => {
            let mut p = policy::load().context("load policy")?;
            p.enabled = true;
            policy::validate(&p).context("validate policy")?;
            policy::save(&p).context("save policy")?;
            let path = policy::policy_path()?;
            if !json {
                println!("auto-trigger enabled (policy: {})", path.display());
                println!();
            }
            let exe = std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "blut".into());
            // cron doesn't run through a shell that expands ~ , so
            // resolve the log path to an absolute string before
            // printing. Falls back to /tmp if XDG resolution fails.
            let log_path = crate::paths::under_state_root("train-auto.log").unwrap_or_else(|| {
                crate::paths::Bases::from_env()
                    .state
                    .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
                    .join("blut")
                    .join("train-auto.log")
            });
            // cron's `>>` does not create the directory.
            if let Some(dir) = log_path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let cron = policy_cron_hint(
                &exe,
                &log_path.display().to_string(),
                crate::paths::env_var("BLUT_TRAIN_POLICY").as_deref(),
            );
            if json {
                return json_out::emit(
                    POLICY_RESULT_SCHEMA,
                    serde_json::json!({ "enabled": true, "policy": path, "cron_hint": cron }),
                );
            }
            print!("{cron}");
        }
        PolicyCommand::Disable { json } => {
            let mut p = policy::load().context("load policy")?;
            p.enabled = false;
            policy::save(&p).context("save policy")?;
            if json {
                return json_out::emit(
                    POLICY_RESULT_SCHEMA,
                    serde_json::json!({ "enabled": false, "policy": policy::policy_path()? }),
                );
            }
            println!("auto-trigger disabled");
        }
    }
    Ok(())
}

/// `blut schedule policy enable|disable --json`.
pub(super) const POLICY_RESULT_SCHEMA: &str = "blut.policy-result/v1";

#[cfg(test)]
mod policy_cron_hint_tests {
    use super::{Cli, policy_cron_hint};
    use clap::Parser;

    /// The suggested cron line must call verbs that exist: it used to run
    /// `blut auto`, which is not a subcommand.
    #[test]
    fn the_cron_line_names_real_verbs_and_quotes_paths() {
        let hint = policy_cron_hint("/opt/my tools/blut", "/var/log/a b.log", None);
        assert!(!hint.contains(" auto "), "{hint}");
        assert!(
            hint.contains("'/opt/my tools/blut' schedule sensor eval auto-train-policy"),
            "{hint}"
        );
        assert!(hint.contains("'/var/log/a b.log'"), "{hint}");
        assert!(
            Cli::try_parse_from(["blut", "schedule", "sensor", "eval", "auto-train-policy"])
                .is_ok()
        );
        assert!(
            crate::sensor::registry()
                .iter()
                .any(|s| s.name() == "auto-train-policy")
        );
    }

    /// E2E regression: with `$BLUT_TRAIN_POLICY` set, the printed cron line
    /// evaluated the DEFAULT policy, because cron does not inherit the variable.
    #[test]
    fn the_cron_line_carries_a_policy_override() {
        let hint = policy_cron_hint("blut", "/l.log", Some("/srv/my policy.toml"));
        assert!(
            hint.contains("BLUT_TRAIN_POLICY='/srv/my policy.toml' blut schedule sensor eval"),
            "{hint}"
        );
    }
}
