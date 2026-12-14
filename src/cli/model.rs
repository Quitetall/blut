// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut model …`: the ADR-0090 model registry. Moved here from `cli/mod.rs`
//! by package EX-model-cli.

use anyhow::{Result, anyhow};

use super::{ModelCommand, now_unix};

/// `blut model` — the ADR-0090 model registry, mirroring `blut plan`'s verbs.
/// Sync (no recipe registry needed — a model is an opaque checkpoint hash, not a
/// typechecked PlanSpec). A pointer is `model://<name>@<alias>`.
pub(super) async fn run_model_cmd(cmd: ModelCommand) -> Result<()> {
    use crate::model_registry as mr;
    let parse = |pointer: &str| -> Result<(String, String)> {
        mr::parse_model_uri(pointer)
            .map(|(n, a)| (n.to_string(), a.to_string()))
            .ok_or_else(|| anyhow!("not a `model://<name>@<alias>` URI: {pointer}"))
    };
    match cmd {
        ModelCommand::Register {
            hash,
            name,
            tenant,
            source,
        } => {
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            mr::register(&conn, &hash, &name, &tenant, source.as_deref(), now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            println!("registered {hash} as model '{name}'  (tenant={tenant})");
            Ok(())
        }
        ModelCommand::Promote {
            hash,
            pointer,
            tenant,
            change_id,
            gate_cmd,
            gate_timeout,
        } => {
            let (name, alias) = parse(&pointer)?;
            // Check the candidate BEFORE running any gate: a governance gate can
            // take minutes (or record an approval), and it used to run in full
            // for a hash that was never registered, then be refused anyway.
            {
                let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
                promote_precheck(&conn, &hash, &tenant, &name)?;
            }
            // Governed-alias set: `$BLUT_MODEL_GOVERNED_ALIASES` can only add
            // aliases. The built-in `prod` boundary is never removable.
            let gov_env = std::env::var("BLUT_MODEL_GOVERNED_ALIASES").ok();
            let governed = crate::exp::actor::governed_aliases(gov_env.as_deref());
            let governed: Vec<&str> = governed.iter().map(String::as_str).collect();
            // For a governed alias, RUN the caller-supplied gate (flag or env) and
            // compute a verdict; otherwise the verdict is unused. Fail-closed: a
            // governed alias with no gate/change-id yields NotConfigured → refuse.
            let verdict = if mr::is_governed(&alias, &governed) {
                let gate_spec = gate_cmd.or_else(|| std::env::var("BLUT_MODEL_GATE_CMD").ok());
                governed_gate_preflight(&alias, gate_spec.as_deref(), change_id.as_deref())?;
                match (
                    gate_spec.as_deref().and_then(mr::GateCmd::parse),
                    &change_id,
                ) {
                    (Some(gate), Some(cid)) => {
                        eprintln!("running governance gate for model://{name}@{alias} …");
                        Some(
                            mr::run_gate_async(&gate, &hash, &name, &alias, cid, gate_timeout)
                                .await,
                        )
                    }
                    _ => Some(mr::GateVerdict::NotConfigured),
                }
            } else {
                None
            };
            let mut conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            mr::promote_governed(
                &mut conn,
                &hash,
                &tenant,
                &name,
                &alias,
                &governed,
                verdict.as_ref(),
                now_unix(),
            )
            .map_err(|e| anyhow!("{e}"))?;
            println!("promoted {hash} → model://{name}@{alias}");
            Ok(())
        }
        ModelCommand::Rollback { pointer, tenant } => {
            let (name, alias) = parse(&pointer)?;
            let mut conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            let prev = mr::rollback(&mut conn, &tenant, &name, &alias, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            println!("rolled back model://{name}@{alias} → {prev}");
            Ok(())
        }
        ModelCommand::Resolve { pointer, tenant } => {
            let (name, alias) = parse(&pointer)?;
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            match mr::resolve_pointer(&conn, &tenant, &name, &alias).map_err(|e| anyhow!("{e}"))? {
                Some(hash) => {
                    println!("{hash}");
                    Ok(())
                }
                None => Err(anyhow!(
                    "no pointer model://{name}@{alias} (tenant={tenant})"
                )),
            }
        }
        ModelCommand::History { pointer, tenant } => {
            let (name, alias) = parse(&pointer)?;
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            let hist =
                mr::history_moves(&conn, &tenant, &name, &alias).map_err(|e| anyhow!("{e}"))?;
            if hist.is_empty() {
                println!("no history for model://{name}@{alias} (tenant {tenant})");
            }
            for line in model_history_lines(&hist) {
                println!("{line}");
            }
            Ok(())
        }
    }
}

/// `model history` rows: UTC time, hash, the move's kind (`promote` or
/// `rollback`, as `plan history` prints it) and a `(current)` mark on the last
/// row. Every promote AND every rollback appends a row, so the last row is
/// always where the alias points now.
fn model_history_lines(
    hist: &[(
        crate::model_registry::HistoryEntry,
        crate::registry_db::MoveKind,
    )],
) -> Vec<String> {
    let last = hist.len().saturating_sub(1);
    hist.iter()
        .enumerate()
        .map(|(i, (h, kind))| {
            let current = if i == last { "  (current)" } else { "" };
            format!(
                "{}  {}  {}{current}",
                utc_timestamp(h.moved_at),
                h.model_hash,
                kind.as_str()
            )
        })
        .collect()
}

/// A Unix time as `YYYY-MM-DDTHH:MM:SSZ`, or the raw number when it is out of
/// range (a hand-edited row must still print).
fn utc_timestamp(unix: i64) -> String {
    jiff::Timestamp::from_second(unix)
        .map(|t| t.strftime("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_else(|_| unix.to_string())
}

/// Refuse a promotion whose candidate cannot succeed, before any gate runs:
/// an unregistered hash, or one registered under another tenant or model name.
fn promote_precheck(
    conn: &rusqlite::Connection,
    hash: &str,
    tenant: &str,
    name: &str,
) -> Result<()> {
    let model = crate::model_registry::get_model(conn, hash)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| {
            anyhow!("promote refused — no model {hash} (register it first: `blut model register`)")
        })?;
    if model.tenant != tenant {
        return Err(anyhow!(
            "promote refused — cross-tenant boundary: model tenant '{}' != pointer tenant '{tenant}'",
            model.tenant
        ));
    }
    if model.name != name {
        return Err(anyhow!(
            "promote refused — checkpoint {hash} is model '{}', not '{name}'",
            model.name
        ));
    }
    Ok(())
}

/// Name exactly what a governed promotion is missing. Both "gate given, no
/// --change-id" and "--change-id given, no gate" used to report "none
/// configured", which reads as if the gate flag had been ignored. A gate
/// string with quotes is refused: it is split on whitespace with no shell, so
/// quotes would reach the gate as literal characters.
fn governed_gate_preflight(alias: &str, gate: Option<&str>, change_id: Option<&str>) -> Result<()> {
    let gate = gate.map(str::trim).filter(|g| !g.is_empty());
    match (gate, change_id) {
        (None, None) => Err(anyhow!(
            "promote refused — alias '{alias}' is governed (ADR 0090): it needs a governance \
             gate (--gate-cmd or $BLUT_MODEL_GATE_CMD) and a --change-id"
        )),
        (None, Some(_)) => Err(anyhow!(
            "promote refused — alias '{alias}' is governed: --change-id is set but no gate is \
             (pass --gate-cmd or set $BLUT_MODEL_GATE_CMD)"
        )),
        (Some(_), None) => Err(anyhow!(
            "promote refused — alias '{alias}' is governed: a gate is set but --change-id is missing"
        )),
        (Some(g), Some(_)) if g.contains(['"', '\'']) => Err(anyhow!(
            "promote refused — the gate command is split on whitespace and run without a shell, \
             so quotes would reach it literally: {g}. Put the command in a script and pass its path."
        )),
        (Some(_), Some(_)) => Ok(()),
    }
}


#[cfg(test)]
mod model_promote_cli_tests {
    use super::{governed_gate_preflight, promote_precheck};

    #[test]
    fn a_governed_promotion_names_what_is_missing() {
        // E2E regression: `--gate-cmd true` without `--change-id` said "none
        // configured", as if the gate had been ignored.
        let msg = |g, c| {
            governed_gate_preflight("prod", g, c)
                .unwrap_err()
                .to_string()
        };
        assert!(msg(Some("true"), None).contains("--change-id is missing"));
        assert!(msg(None, Some("CR-1")).contains("no gate"));
        assert!(msg(None, None).contains("--gate-cmd"));
        assert!(msg(Some("gate.sh 'two words'"), Some("CR-1")).contains("quotes"));
        governed_gate_preflight("prod", Some("gate.sh {hash}"), Some("CR-1")).unwrap();
    }

    #[test]
    fn an_unregistered_candidate_is_refused_before_any_gate() {
        // E2E regression: the gate ran in full for a hash that was never
        // registered, and only then was the promotion refused.
        let td = tempfile::tempdir().unwrap();
        let conn = crate::model_registry::open_at(&td.path().join("r.db")).unwrap();
        let hash = "a".repeat(64);
        let err = promote_precheck(&conn, &hash, "default", "demo").unwrap_err();
        assert!(err.to_string().contains("no model"), "{err}");
        crate::model_registry::register(&conn, &hash, "demo", "default", None, 1).unwrap();
        promote_precheck(&conn, &hash, "default", "demo").unwrap();
        assert!(promote_precheck(&conn, &hash, "t2", "demo").is_err());
        assert!(promote_precheck(&conn, &hash, "default", "other").is_err());
    }
}

#[cfg(test)]
mod utc_timestamp_tests {
    #[test]
    fn history_times_read_as_utc_dates() {
        // E2E follow-up: `model history` printed raw Unix seconds.
        assert_eq!(super::utc_timestamp(1_792_797_993), "2026-10-23T23:26:33Z");
        assert_eq!(super::utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(super::utc_timestamp(i64::MAX), i64::MAX.to_string());
    }

    #[test]
    fn model_history_rows_name_the_kind_of_each_move() {
        // E2E follow-up: a promote and a rollback looked alike in the table.
        use crate::model_registry::HistoryEntry;
        use crate::registry_db::MoveKind;
        let row = |hash: &str, at, kind| {
            (
                HistoryEntry {
                    model_hash: hash.to_string(),
                    moved_at: at,
                },
                kind,
            )
        };
        let lines = super::model_history_lines(&[
            row("aa", 0, MoveKind::Promote),
            row("bb", 60, MoveKind::Promote),
            row("aa", 120, MoveKind::Rollback),
        ]);
        assert_eq!(
            lines,
            vec![
                "1970-01-01T00:00:00Z  aa  promote",
                "1970-01-01T00:01:00Z  bb  promote",
                "1970-01-01T00:02:00Z  aa  rollback  (current)",
            ]
        );
    }
}
