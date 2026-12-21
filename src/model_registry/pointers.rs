// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading pointers and their trails.

use super::*;

// ── reading pointers and trails ────────────────────────────────────────────

/// One pointer.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointerRow {
    /// Its tenant.
    pub tenant: String,
    /// The model name.
    pub name: String,
    /// The alias.
    pub alias: String,
    /// The checkpoint it points at.
    pub model_hash: String,
    /// When it last moved, in Unix seconds.
    pub updated_at: i64,
}

impl PointerRow {
    /// `model://<name>@<alias>` of `tenant` points at `model_hash`.
    pub fn new(
        tenant: impl Into<String>,
        name: impl Into<String>,
        alias: impl Into<String>,
        model_hash: impl Into<String>,
        updated_at: i64,
    ) -> Self {
        Self {
            tenant: tenant.into(),
            name: name.into(),
            alias: alias.into(),
            model_hash: model_hash.into(),
            updated_at,
        }
    }
}

/// Every pointer, by tenant, name and alias; only those of `tenant` and of
/// `name` when given.
pub fn list_pointers(
    conn: &Connection,
    tenant: Option<&str>,
    name: Option<&str>,
) -> Result<Vec<PointerRow>> {
    let mut stmt = conn
        .prepare(
            "SELECT tenant, name, alias, model_hash, updated_at FROM model_pointers \
             WHERE (?1 IS NULL OR tenant = ?1) AND (?2 IS NULL OR name = ?2) \
             ORDER BY tenant, name, alias",
        )
        .map_err(|e| TrainError::other(format!("model pointers prepare: {e}")))?;
    let rows = stmt
        .query_map(params![tenant, name], |row| {
            Ok(PointerRow {
                tenant: row.get(0)?,
                name: row.get(1)?,
                alias: row.get(2)?,
                model_hash: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })
        .map_err(|e| TrainError::other(format!("model pointers query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model pointers collect: {e}")))
}

/// One row of an alias's trail, with who moved it, why and on what evidence.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoveRecord {
    /// The row's place in the trail; it only grows.
    pub seq: i64,
    /// The checkpoint the alias moved to.
    pub model_hash: String,
    /// When, in Unix seconds.
    pub moved_at: i64,
    /// `promote` or `rollback`, as stored. A kind this binary does not know
    /// counts as a promotion.
    pub kind: String,
    /// Who moved it. `None` for a plain `blut model` move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// Why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The stored evidence: a champion's [`ChampionEvidence`], an arm alias's
    /// `{"status","job_id"}`, or `None`. Text that is not JSON is kept as a
    /// string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<serde_json::Value>,
}

impl MoveRecord {
    /// Row `seq`: the alias moved to `model_hash` at `moved_at`.
    pub fn new(
        seq: i64,
        model_hash: impl Into<String>,
        moved_at: i64,
        kind: impl Into<String>,
    ) -> Self {
        Self {
            seq,
            model_hash: model_hash.into(),
            moved_at,
            kind: kind.into(),
            actor: None,
            reason: None,
            evidence: None,
        }
    }
}

with_fields!(MoveRecord {
    with_actor(actor: Option<String>),
    with_reason(reason: Option<String>),
    with_evidence(evidence: Option<serde_json::Value>),
});

/// A trail row as stored: the evidence is still text.
pub(super) struct RawMove {
    pub(super) seq: i64,
    pub(super) model_hash: String,
    pub(super) moved_at: i64,
    pub(super) kind: String,
    pub(super) actor: Option<String>,
    pub(super) reason: Option<String>,
    pub(super) evidence: Option<String>,
}

/// The rows of one alias's trail, oldest first. A trail from before the
/// `actor`, `reason` and `evidence` columns, opened read-only, reads them as
/// `NULL`.
pub(super) fn raw_moves(
    conn: &Connection,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<Vec<RawMove>> {
    let notes = if crate::registry_db::has_column(conn, "model_pointer_history", "evidence")? {
        "actor, reason, evidence"
    } else {
        "NULL, NULL, NULL"
    };
    let kind = if crate::registry_db::has_column(conn, "model_pointer_history", "kind")? {
        "kind"
    } else {
        "'promote'"
    };
    let mut stmt = conn
        .prepare(&format!(
            "SELECT seq, model_hash, moved_at, {kind}, {notes} FROM model_pointer_history \
             WHERE tenant = ?1 AND name = ?2 AND alias = ?3 ORDER BY seq ASC"
        ))
        .map_err(|e| TrainError::other(format!("model history prepare: {e}")))?;
    let rows = stmt
        .query_map(params![tenant, name, alias], |row| {
            Ok(RawMove {
                seq: row.get(0)?,
                model_hash: row.get(1)?,
                moved_at: row.get(2)?,
                kind: row.get(3)?,
                actor: row.get(4)?,
                reason: row.get(5)?,
                evidence: row.get(6)?,
            })
        })
        .map_err(|e| TrainError::other(format!("model history query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model history collect: {e}")))
}

/// An alias's full trail with each move's actor, reason and evidence, oldest
/// first. [`history`] stays as it is.
pub fn history_records(
    conn: &Connection,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<Vec<MoveRecord>> {
    Ok(raw_moves(conn, tenant, name, alias)?
        .into_iter()
        .map(|raw| MoveRecord {
            seq: raw.seq,
            model_hash: raw.model_hash,
            moved_at: raw.moved_at,
            kind: raw.kind,
            actor: raw.actor,
            reason: raw.reason,
            evidence: raw
                .evidence
                .map(|text| serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text))),
        })
        .collect())
}
