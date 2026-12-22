// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Which experiment owns a model name.

use super::*;

// ── which experiment owns a model name ─────────────────────────────────────

/// Claim model `name` of `tenant` for `experiment`, one to one (D3).
/// Idempotent for the same pair. Refused when the name belongs to another
/// experiment, or the experiment already owns another name.
pub fn claim_name(
    conn: &Connection,
    tenant: &str,
    name: &str,
    experiment: &str,
    now_unix: i64,
) -> Result<()> {
    check_tenant(tenant)?;
    if !is_safe_ident(name) {
        return Err(TrainError::other(format!(
            "claim refused — model name '{name}' is not [A-Za-z0-9_.-]"
        )));
    }
    if !is_valid_exp_name(experiment) {
        return Err(TrainError::other(format!(
            "claim refused — '{experiment}' is not an experiment name"
        )));
    }
    let check = |conn: &Connection| -> Result<bool> {
        if let Some(owner) = name_owner(conn, tenant, name)? {
            if owner == experiment {
                return Ok(true);
            }
            return Err(TrainError::other(format!(
                "claim refused — model name '{name}' belongs to experiment '{owner}'"
            )));
        }
        if let Some(held) = claimed_name(conn, tenant, experiment)? {
            return Err(TrainError::other(format!(
                "claim refused — experiment '{experiment}' owns model name '{held}' already"
            )));
        }
        Ok(false)
    };
    if check(conn)? {
        return Ok(());
    }
    match conn.execute(
        "INSERT INTO model_experiments (tenant, name, experiment, claimed_at) \
         VALUES (?1, ?2, ?3, ?4)",
        params![tenant, name, experiment, now_unix],
    ) {
        Ok(_) => Ok(()),
        // A concurrent claim won the race: it is ours only if it is the same.
        Err(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::ConstraintViolation =>
        {
            check(conn).and_then(|same| {
                if same {
                    Ok(())
                } else {
                    Err(TrainError::other(format!(
                        "claim refused — a concurrent claim of '{name}' or '{experiment}' won"
                    )))
                }
            })
        }
        Err(e) => Err(TrainError::other(format!("claim model name: {e}"))),
    }
}

/// The experiment that owns model `name` of `tenant`, if any.
pub fn name_owner(conn: &Connection, tenant: &str, name: &str) -> Result<Option<String>> {
    optional_text(
        conn,
        "model_experiments",
        "SELECT experiment FROM model_experiments WHERE tenant = ?1 AND name = ?2",
        params![tenant, name],
    )
}

/// The model name `experiment` of `tenant` owns, if any.
pub fn claimed_name(conn: &Connection, tenant: &str, experiment: &str) -> Result<Option<String>> {
    optional_text(
        conn,
        "model_experiments",
        "SELECT name FROM model_experiments WHERE tenant = ?1 AND experiment = ?2",
        params![tenant, experiment],
    )
}

/// One text cell, `None` when there is no row, or no `table` at all: a
/// registry an older binary created and that was opened read-only.
fn optional_text(
    conn: &Connection,
    table: &'static str,
    sql: &str,
    args: impl rusqlite::Params,
) -> Result<Option<String>> {
    if !has_table(conn, table)? {
        return Ok(None);
    }
    match conn.query_row(sql, args, |row| row.get::<_, String>(0)) {
        Ok(v) => Ok(Some(v)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(TrainError::other(format!("read {table}: {e}"))),
    }
}

/// Whether `table` exists.
pub(super) fn has_table(conn: &Connection, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        params![table],
        |row| row.get::<_, i64>(0),
    )
    .map(|n| n > 0)
    .map_err(|e| TrainError::other(format!("find table {table}: {e}")))
}
