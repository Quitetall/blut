// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Local **model registry** (ADR 0090, increments 1–2) — a named, promotable,
//! rollback-able surface over checkpoint content hashes, sharing the frozen
//! ADR-0085 `~/.blut/registry.db` and mirroring its pattern verb-for-verb.
//!
//! Where the 0085 plan registry binds a name to a PlanSpec provenance
//! fingerprint, this binds a model *name* + a mutable *alias* (`prod`,
//! `staging`, `v7`) to an immutable checkpoint `sha256`. Same audit semantics:
//!
//!   * `models` — IMMUTABLE rows keyed by the checkpoint `model_hash` (a
//!     sha256 the cache/lineage already computed): the name it belongs to, its
//!     tenant, and where it came from. Re-registering the same hash under the
//!     same (tenant, name) is the idempotent no-op; a cross-tenant or
//!     rename collision is refused.
//!   * `model_pointers` — MUTABLE `(tenant, name, alias) → model_hash`.
//!   * `model_pointer_history` — append-only audit trail, each row a
//!     `promote` or a `rollback` (`kind`), so `rollback` walks an alias back
//!     through its promotions like an undo stack, atomically.
//!
//! `model://<name>@<alias>` resolves a pointer to a checkpoint hash; the hash
//! then feeds a recipe's typed args (the artifact itself lives in the cache/fs
//! by that hash — there are no bytes to store here, unlike the plan registry).
//! A Restricted-tenant checkpoint can never be promoted onto another tenant's
//! pointer (ADR 0061/0096 clinical boundary), exactly as in 0085.
//!
//! Increment 2 adds the governance fail-close: promotion to a GOVERNED alias
//! (default `prod`) must clear a governance gate first, so `@prod` can never
//! point at an unvetted checkpoint. The engine stays domain-AGNOSTIC — it never
//! names `pccp_gate.py`; it runs a CALLER-supplied gate command (the LamQuant
//! cookbook wires PCCP via `--gate-cmd` / `$BLUT_MODEL_GATE_CMD`), exactly as
//! ADR-0112 connectors delegate a verb to an external tool. The DB-mutating
//! `promote_governed` stays pure (it takes an already-computed verdict); the
//! impure subprocess runner `run_gate` is separate.
//!
//! 0.4 adds the aliases of experiments (docs/EXPERIMENTS.md, D2 and D3):
//!
//!   * `champion` and `arm.<arm>[.s<seed>]` are reserved ([`classify_alias`]).
//!     [`promote`], [`promote_governed`] and [`rollback`] refuse them; only the
//!     functions below move them, each in one IMMEDIATE transaction.
//!   * `model_experiments` records which experiment owns a model name
//!     ([`claim_name`]); `model_origins` records which job produced a hash and
//!     where it is ([`record_origin`], [`register_arm_model`]).
//!   * A champion move is a compare-and-swap ([`promote_champion`],
//!     [`rollback_champion`]) whose evidence is stored on its history row, in
//!     the nullable `actor`, `reason` and `evidence` columns. No history kind is
//!     added, so older binaries still replay the trail.

use rusqlite::{Connection, params};

use std::collections::{BTreeMap, BTreeSet};

use blut_types::experiment::{
    ARM_ALIAS_PREFIX, CHAMPION_ALIAS, ChampionPins, Decider, Decision, PromotionPolicy, arm_alias,
    arm_seed_alias, is_valid_exp_name, is_valid_seed, parse_trial_id, trial_id,
};
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};
use crate::registry_db::MoveKind;
// Share the ADR-0085 registry DB file + its clinical tenant tags, so `blut plan`
// and `blut model` live in ONE `~/.blut/registry.db` with one boundary policy.
use crate::registry_db::registry_db_path;
pub use crate::registry_db::{RESTRICTED_TENANT, SHARED_TENANT};

const CREATE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS models (
    model_hash   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    tenant       TEXT NOT NULL,
    source       TEXT,
    created_at   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_models_name ON models(name, tenant);
CREATE TABLE IF NOT EXISTS model_pointers (
    tenant       TEXT NOT NULL,
    name         TEXT NOT NULL,
    alias        TEXT NOT NULL,
    model_hash   TEXT NOT NULL,
    updated_at   INTEGER NOT NULL,
    PRIMARY KEY (tenant, name, alias)
);
CREATE TABLE IF NOT EXISTS model_pointer_history (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant       TEXT NOT NULL,
    name         TEXT NOT NULL,
    alias        TEXT NOT NULL,
    model_hash   TEXT NOT NULL,
    moved_at     INTEGER NOT NULL,
    kind         TEXT NOT NULL DEFAULT 'promote',
    actor        TEXT,
    reason       TEXT,
    evidence     TEXT
);
CREATE INDEX IF NOT EXISTS idx_model_history_ptr
    ON model_pointer_history(tenant, name, alias, seq);
CREATE TABLE IF NOT EXISTS model_origins (
    model_hash         TEXT NOT NULL,
    tenant             TEXT NOT NULL,
    name               TEXT NOT NULL,
    job_id             TEXT NOT NULL,
    node_idx           INTEGER,
    artifact_kind      TEXT,
    location           TEXT,
    host               TEXT,
    experiment         TEXT,
    arm                TEXT,
    seed               INTEGER,
    seed_index         INTEGER,
    config_fingerprint TEXT,
    registered_at      INTEGER NOT NULL,
    PRIMARY KEY (model_hash, job_id)
);
CREATE INDEX IF NOT EXISTS idx_model_origins_arm
    ON model_origins(tenant, experiment, arm, seed);
CREATE TABLE IF NOT EXISTS model_experiments (
    tenant       TEXT NOT NULL,
    name         TEXT NOT NULL,
    experiment   TEXT NOT NULL,
    claimed_at   INTEGER NOT NULL,
    PRIMARY KEY (tenant, name),
    UNIQUE (tenant, experiment)
);
";

/// A registered, immutable model checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelReg {
    pub model_hash: String,
    pub name: String,
    pub tenant: String,
    pub source: Option<String>,
    pub created_at: i64,
}

/// One entry in a model pointer's audit trail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryEntry {
    pub model_hash: String,
    pub moved_at: i64,
}

/// Open (create-if-absent) the shared registry DB and ensure the model tables
/// exist. Reuses the ADR-0085 `~/.blut/registry.db` path (`$BLUT_REGISTRY_DB`
/// override), so both registries share one file + one clinical boundary.
pub fn open() -> Result<Connection> {
    open_at(&registry_db_path()?)
}

pub fn open_at(path: &std::path::Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_CREATE,
    )
    .map_err(|e| TrainError::other(format!("open {}: {e}", path.display())))?;
    // Concurrent CLI invocations (two `promote`s, a promote racing a rollback,
    // or a web reader) must WAIT for the writer lock, not fail with a raw
    // "database is locked": without a busy timeout SQLite returns SQLITE_BUSY
    // immediately, before the IMMEDIATE transactions below ever get to serialize.
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
    let _ =
        conn.query_row::<rusqlite::types::Value, _, _>("PRAGMA journal_mode=WAL", [], |r| r.get(0));
    conn.execute_batch(CREATE_SCHEMA)
        .map_err(|e| TrainError::other(format!("create model registry schema: {e}")))?;
    // A registry created before rollbacks walked the history has no `kind`
    // column: add it. Its old rows count as promotions, since the old trail did
    // not record which moves were rollbacks (as the plan trail migrates).
    migrate_history(&conn)?;
    Ok(conn)
}

/// Bring a trail that predates them up to the columns this binary writes.
/// Every one is nullable or defaulted, so an older binary still reads and
/// writes the table (D5).
fn migrate_history(conn: &Connection) -> Result<()> {
    use crate::registry_db::add_column_if_missing;
    const TRAIL: &str = "model_pointer_history";
    add_column_if_missing(conn, TRAIL, "kind", "TEXT NOT NULL DEFAULT 'promote'")?;
    add_column_if_missing(conn, TRAIL, "actor", "TEXT")?;
    add_column_if_missing(conn, TRAIL, "reason", "TEXT")?;
    add_column_if_missing(conn, TRAIL, "evidence", "TEXT")
}

/// Open the registry at `path` for reading. `None` when there is no file; it is
/// never created and never migrated, so a view can look without changing what
/// an older binary shares.
pub fn open_read_only(path: &std::path::Path) -> Result<Option<Connection>> {
    let exists = path
        .try_exists()
        .map_err(|e| TrainError::other(format!("find {}: {e}", path.display())))?;
    if !exists {
        return Ok(None);
    }
    let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| TrainError::other(format!("open {}: {e}", path.display())))?;
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
    Ok(Some(conn))
}

/// A checkpoint hash is a lowercase 64-char sha256 hex (what
/// `datasets_db::compute_file_sha256`'s `{:x}` and the cache both emit). Reject
/// anything else fail-closed — a malformed hash must never enter the registry or
/// an audit row.
fn is_model_hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A pointer `name`/`alias` is a safe identifier `[A-Za-z0-9_.-]`, non-empty —
/// so it can never carry whitespace, slashes, `@`, or control bytes into an
/// audit log, a URI, or a future filesystem context.
fn is_safe_ident(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// Validate a `tenant` tag by the FROZEN ADR-0096 `Tenant` grammar (the single
/// canonical validator: `project[/domain]`, rejects empty segments / `.`/`..`
/// traversal / unsafe chars). A garbled `--tenant` must never create a stray
/// namespace or a garbled audit row — the clinical boundary is only meaningful
/// if a tenant string is well-formed. `Err` fail-closed on a bad tag.
fn check_tenant(tenant: &str) -> Result<()> {
    if crate::tenant::Tenant::parse(tenant).is_none() {
        return Err(TrainError::other(format!(
            "refused — '{tenant}' is not a valid tenant (project[/domain], [A-Za-z0-9_.-])"
        )));
    }
    Ok(())
}

/// Register a checkpoint hash under a model name (immutable candidate row).
/// Idempotent: re-registering the same hash under the SAME (tenant, name) is a
/// no-op. Refused fail-closed if the hash is malformed, the name is unsafe, or
/// the hash was already registered under a different tenant OR a different name
/// (a content hash belongs to exactly one model identity).
pub fn register(
    conn: &Connection,
    model_hash: &str,
    name: &str,
    tenant: &str,
    source: Option<&str>,
    now_unix: i64,
) -> Result<()> {
    check_tenant(tenant)?;
    if !is_model_hash(model_hash) {
        return Err(TrainError::other(format!(
            "register refused — '{model_hash}' is not a lowercase 64-char sha256"
        )));
    }
    if !is_safe_ident(name) {
        return Err(TrainError::other(format!(
            "register refused — model name '{name}' is not [A-Za-z0-9_.-]"
        )));
    }
    if let Some(existing) = get_model(conn, model_hash)? {
        if existing.tenant != tenant {
            return Err(TrainError::other(format!(
                "register refused — checkpoint {model_hash} already registered under tenant \
                 '{}' (not '{tenant}')",
                existing.tenant
            )));
        }
        if existing.name != name {
            return Err(TrainError::other(format!(
                "register refused — checkpoint {model_hash} already registered as model \
                 '{}' (not '{name}')",
                existing.name
            )));
        }
        return Ok(()); // same hash, tenant, name → idempotent no-op
    }
    // Known-absent → plain INSERT so real errors surface. A concurrent same-hash
    // insert races to the PK; treat that lone case as the idempotent no-op only
    // when the winner's (tenant, name) match — else it's the collision we refuse.
    match conn.execute(
        "INSERT INTO models (model_hash, name, tenant, source, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![model_hash, name, tenant, source, now_unix],
    ) {
        Ok(_) => Ok(()),
        Err(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::ConstraintViolation =>
        {
            match get_model(conn, model_hash)? {
                Some(m) if m.tenant == tenant && m.name == name => Ok(()),
                _ => Err(TrainError::other(format!(
                    "register refused — checkpoint {model_hash} already registered under a \
                     different model identity"
                ))),
            }
        }
        Err(e) => Err(TrainError::other(format!("insert model: {e}"))),
    }
}

/// Look up an immutable model row by checkpoint hash.
pub fn get_model(conn: &Connection, model_hash: &str) -> Result<Option<ModelReg>> {
    let r = conn.query_row(
        "SELECT model_hash, name, tenant, source, created_at FROM models WHERE model_hash = ?1",
        params![model_hash],
        |row| {
            Ok(ModelReg {
                model_hash: row.get(0)?,
                name: row.get(1)?,
                tenant: row.get(2)?,
                source: row.get(3)?,
                created_at: row.get(4)?,
            })
        },
    );
    match r {
        Ok(m) => Ok(Some(m)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(TrainError::other(format!("get model: {e}"))),
    }
}

/// Promote `model_hash` onto the pointer `(tenant, name, alias)` — the
/// GOVERNANCE-AWARE default entry point. A governed alias (the
/// [`DEFAULT_GOVERNED_ALIASES`] set) is refused outright here: promoting onto
/// `@prod` requires [`promote_governed`] with a passing [`GateVerdict`], so the
/// "@prod never points at an unvetted checkpoint" invariant holds at the
/// LIBRARY boundary, not just in the CLI — a cookbook binary calling this crate
/// directly cannot bypass it (AUDIT 2026-07: governance used to live only in
/// the `blut model` handler).
pub fn promote(
    conn: &mut Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
    now_unix: i64,
) -> Result<()> {
    promote_governed(
        conn,
        model_hash,
        tenant,
        name,
        alias,
        DEFAULT_GOVERNED_ALIASES,
        None,
        now_unix,
    )
}

/// The ungoverned promote mechanism: registration/tenant/name checks + the
/// pointer upsert + audit append in one IMMEDIATE transaction. Private — every
/// public path goes through [`promote`] (refuses governed aliases) or
/// [`promote_governed`] (requires a passing verdict for them). Fail-closed
/// boundary: the model must be registered AND its own tenant must equal
/// `tenant` — a Restricted checkpoint can never be promoted onto another
/// tenant's pointer (ADR 0061). The name is also verified to match the
/// registered model, so an alias can't be pointed at a hash that belongs to a
/// different model line.
fn promote_unchecked(
    conn: &mut Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
    now_unix: i64,
) -> Result<()> {
    check_promotable(conn, model_hash, tenant, name, alias)?;
    // IMMEDIATE (not DEFERRED): both promote and rollback MUTATE the same pointer,
    // so they take the write lock up front and serialize cleanly — a concurrent
    // double-promote waits instead of surfacing a raw SQLITE_BUSY.
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("promote txn: {e}")))?;
    append_move(
        &tx,
        &PointerKey::new(tenant, name, alias),
        model_hash,
        now_unix,
        MoveKind::Promote,
        &MoveNote::default(),
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("promote commit: {e}")))?;
    Ok(())
}

/// What every pointer move checks first: a well-formed tenant and alias, and a
/// registered model of this tenant and name. A Restricted checkpoint can never
/// be promoted onto another tenant's pointer (ADR 0061), and an alias can't be
/// pointed at a hash that belongs to a different model line.
fn check_promotable(
    conn: &Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<()> {
    check_tenant(tenant)?;
    if !is_safe_ident(alias) {
        return Err(TrainError::other(format!(
            "promote refused — alias '{alias}' is not [A-Za-z0-9_.-]"
        )));
    }
    let m = get_model(conn, model_hash)?
        .ok_or_else(|| TrainError::other(format!("promote refused — no model {model_hash}")))?;
    if m.tenant != tenant {
        return Err(TrainError::other(format!(
            "promote refused — cross-tenant boundary: model tenant '{}' != pointer tenant '{}'",
            m.tenant, tenant
        )));
    }
    if m.name != name {
        return Err(TrainError::other(format!(
            "promote refused — checkpoint {model_hash} is model '{}', not '{name}'",
            m.name
        )));
    }
    Ok(())
}

/// One pointer: `(tenant, name, alias)`.
struct PointerKey<'a> {
    tenant: &'a str,
    name: &'a str,
    alias: &'a str,
}

impl<'a> PointerKey<'a> {
    fn new(tenant: &'a str, name: &'a str, alias: &'a str) -> Self {
        Self {
            tenant,
            name,
            alias,
        }
    }
}

/// Who moved a pointer, why, and on what evidence: the nullable columns of a
/// trail row. All `None` for a plain `promote` or `rollback`.
#[derive(Default)]
struct MoveNote {
    actor: Option<String>,
    reason: Option<String>,
    evidence: Option<String>,
}

/// Point `key` at `model_hash` and append the trail row, inside the caller's
/// transaction. Returns the row's `seq`.
fn append_move(
    tx: &Connection,
    key: &PointerKey<'_>,
    model_hash: &str,
    now_unix: i64,
    kind: MoveKind,
    note: &MoveNote,
) -> Result<i64> {
    let PointerKey {
        tenant,
        name,
        alias,
    } = *key;
    tx.execute(
        "INSERT INTO model_pointers (tenant, name, alias, model_hash, updated_at) \
         VALUES (?1, ?2, ?3, ?4, ?5) \
         ON CONFLICT(tenant, name, alias) DO UPDATE SET model_hash = ?4, updated_at = ?5",
        params![tenant, name, alias, model_hash, now_unix],
    )
    .map_err(|e| TrainError::other(format!("upsert model pointer: {e}")))?;
    tx.execute(
        "INSERT INTO model_pointer_history \
         (tenant, name, alias, model_hash, moved_at, kind, actor, reason, evidence) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            tenant,
            name,
            alias,
            model_hash,
            now_unix,
            kind.as_str(),
            note.actor,
            note.reason,
            note.evidence
        ],
    )
    .map_err(|e| TrainError::other(format!("append model history: {e}")))?;
    Ok(tx.last_insert_rowid())
}

// ── governance: PCCP fail-close on governed aliases (ADR 0090 incr 2) ──────────
//
// Promotion to a GOVERNED alias (default `prod`) must clear a domain governance
// gate first, so `@prod` can never point at an unvetted checkpoint. The engine
// is domain-AGNOSTIC: it never names `pccp_gate.py`. It runs a CALLER-SUPPLIED
// gate command (the LamQuant cookbook / operator wires PCCP via `--gate-cmd` or
// `$BLUT_MODEL_GATE_CMD`), exactly as ADR-0112 connectors delegate a verb to an
// external tool. The DB-mutating `promote_governed` stays PURE — it takes an
// already-computed [`GateVerdict`] (DI) so it is unit-testable without a
// subprocess; the impure gate runner ([`run_gate`]) is separate.

/// The default governed-alias set when none is configured: only `prod`.
pub const DEFAULT_GOVERNED_ALIASES: &[&str] = &["prod"];

/// Is `alias` governed (requires a passing gate before promotion)?
pub fn is_governed(alias: &str, governed: &[&str]) -> bool {
    governed.contains(&alias)
}

/// A checkpoint's verdict from the domain governance gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateVerdict {
    /// The gate ran and PASSED — the checkpoint may enter a governed alias.
    Pass,
    /// The gate ran and REFUSED, or could not be run — fail-closed, with why.
    Fail(String),
    /// No gate was configured for a governed alias — fail-closed (a governed
    /// alias can never be promoted onto without a gate).
    NotConfigured,
}

/// A caller-supplied governance gate command. `args` may contain the
/// placeholders `{hash}`, `{name}`, `{alias}`, `{change_id}`, substituted at run
/// time. The engine never hardcodes a domain gate — the cookbook supplies e.g.
/// `program="python", args=["…/pccp_gate.py","--candidate","{hash}","--model","{name}","--change-id","{change_id}"]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateCmd {
    pub program: String,
    pub args: Vec<String>,
}

impl GateCmd {
    /// Parse a whitespace-split command string (`"python x/pccp_gate.py --candidate {hash}"`)
    /// into a `GateCmd`. Empty ⇒ `None`. This is the `$BLUT_MODEL_GATE_CMD` /
    /// `--gate-cmd` surface; it does NOT invoke a shell, so no metacharacters are
    /// interpreted — the string is a plain argv.
    ///
    /// LIMITATION: split is on whitespace with NO quoting, so a program path or
    /// an argument that itself CONTAINS whitespace is not expressible here — wrap
    /// such a gate in a space-free launcher script and point `--gate-cmd` at that.
    pub fn parse(s: &str) -> Option<Self> {
        let mut it = s.split_whitespace().map(str::to_string);
        let program = it.next()?;
        Some(Self {
            program,
            args: it.collect(),
        })
    }
}

/// Run a governance gate for a candidate and return its verdict. Impure (spawns
/// a subprocess) — kept out of the DB path. Substitutes the placeholders into
/// each arg, runs the command with NO shell (explicit program + argv, so the
/// validated `{hash}`/`{name}`/`{alias}`/`{change_id}` can't inject), and maps
/// exit-0 ⇒ `Pass`, non-zero ⇒ `Fail(stderr)`. A spawn failure is `Fail` too —
/// fail-closed: a gate that can't run never yields `Pass`.
///
/// BLOCKING with NO timeout, retained for API compatibility. New CLI and
/// automated callers use [`run_gate_async`], which bounds and reaps the child.
pub fn run_gate(
    gate: &GateCmd,
    model_hash: &str,
    name: &str,
    alias: &str,
    change_id: &str,
) -> GateVerdict {
    let args = substituted_gate_args(gate, model_hash, name, alias, change_id);
    match std::process::Command::new(&gate.program)
        .args(&args)
        .output()
    {
        Ok(out) if out.status.success() => GateVerdict::Pass,
        Ok(out) => failed_gate_output(&gate.program, &out),
        Err(e) => GateVerdict::Fail(format!("gate `{}` could not run: {e}", gate.program)),
    }
}

/// Run a governance gate asynchronously with a hard wall-clock bound through
/// the engine's shared process-group supervision seam. Timeout/cancellation
/// cannot leave the gate or its descendants running after promotion fails.
pub async fn run_gate_async(
    gate: &GateCmd,
    model_hash: &str,
    name: &str,
    alias: &str,
    change_id: &str,
    timeout: std::time::Duration,
) -> GateVerdict {
    let args = substituted_gate_args(gate, model_hash, name, alias, change_id);
    match crate::python_kill::bounded_output(&gate.program, &args, timeout).await {
        Ok(out) if out.status.success() => GateVerdict::Pass,
        Ok(out) => failed_gate_output(&gate.program, &out),
        Err(error) => GateVerdict::Fail(format!("gate `{}` {error}", gate.program)),
    }
}

fn substituted_gate_args(
    gate: &GateCmd,
    model_hash: &str,
    name: &str,
    alias: &str,
    change_id: &str,
) -> Vec<String> {
    gate.args
        .iter()
        .map(|arg| {
            arg.replace("{hash}", model_hash)
                .replace("{name}", name)
                .replace("{alias}", alias)
                .replace("{change_id}", change_id)
        })
        .collect()
}

fn failed_gate_output(program: &str, output: &std::process::Output) -> GateVerdict {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let tail: String = stderr.trim().chars().take(500).collect();
    GateVerdict::Fail(format!(
        "gate `{program}` exited {} — {tail}",
        output
            .status
            .code()
            .map_or("signal".into(), |code| code.to_string())
    ))
}

/// Promote WITH governance: if `alias` is governed, the supplied `verdict` MUST
/// be `Pass` — else refuse fail-closed (a governed alias like `@prod` can never
/// point at a checkpoint that hasn't cleared the domain gate, ADR 0090). If
/// `alias` is ungoverned, `verdict` is ignored and this is byte-identical to
/// [`promote`]. Pure + DB-only — the caller runs the gate ([`run_gate`]) and
/// passes the verdict in, so this stays unit-testable without a subprocess.
#[allow(clippy::too_many_arguments)]
pub fn promote_governed(
    conn: &mut Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
    governed: &[&str],
    verdict: Option<&GateVerdict>,
    now_unix: i64,
) -> Result<()> {
    refuse_reserved("promote", alias, governed)?;
    if is_governed(alias, governed) {
        match verdict {
            Some(GateVerdict::Pass) => {} // cleared — fall through to promote
            Some(GateVerdict::Fail(why)) => {
                return Err(TrainError::other(format!(
                    "promote refused — governed alias '{alias}' gate did not pass: {why}"
                )));
            }
            Some(GateVerdict::NotConfigured) | None => {
                return Err(TrainError::other(format!(
                    "promote refused — alias '{alias}' is governed (ADR 0090): promotion \
                     requires a passing governance gate (--gate-cmd / $BLUT_MODEL_GATE_CMD) \
                     and --change-id; none configured"
                )));
            }
        }
    }
    promote_unchecked(conn, model_hash, tenant, name, alias, now_unix)
}

/// Roll an alias back one step through its promotion history, atomically (one
/// `BEGIN IMMEDIATE` transaction). Rollbacks walk the history like an undo
/// stack, as `plan rollback` does: each one moves to the promotion before the
/// current one, so promote A, B, C then roll back twice lands on A. A promotion
/// after a rollback starts from where the rollback left the alias (the
/// rolled-back promotions are not reachable again by rolling back), and
/// re-promoting the current target is recorded but is not a new step. Errors
/// when the alias has no target or is at its first promotion. The move is
/// recorded in the trail as a `rollback`. Returns the hash rolled back to.
///
/// It used to read only the two most recent trail entries, so a second
/// rollback returned to the target the first one had left: repeated rollbacks
/// toggled between the last two checkpoints.
pub fn rollback(
    conn: &mut Connection,
    tenant: &str,
    name: &str,
    alias: &str,
    now_unix: i64,
) -> Result<String> {
    refuse_reserved("rollback", alias, &[])?;
    // Take the write lock up front so the stack replay and the writes see ONE
    // snapshot — a concurrent promote/rollback can't stale `prev`.
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("rollback txn: {e}")))?;
    let stack = crate::registry_db::replay_promotion_stack(
        history_moves(&tx, tenant, name, alias)?
            .into_iter()
            .map(|(e, kind)| (e.model_hash, kind)),
    );
    let prev = match stack.as_slice() {
        [] => {
            return Err(TrainError::other(format!(
                "rollback refused — 'model://{name}@{alias}' has no target for tenant '{tenant}'"
            )));
        }
        [only] => {
            return Err(TrainError::other(format!(
                "rollback refused — 'model://{name}@{alias}' is at its first promotion \
                 ({only}); there is nothing earlier to roll back to"
            )));
        }
        [.., prev, _current] => prev.clone(),
    };
    // Defense-in-depth (matches promote): the prior target must belong to THIS
    // tenant + model. promote already blocks a foreign hash from the trail, so
    // this only fails on a corrupted/hand-edited DB — fail closed rather than
    // silently re-point across the clinical boundary (ADR 0061).
    match get_model(&tx, &prev)? {
        Some(m) if m.tenant == tenant && m.name == name => {}
        _ => {
            return Err(TrainError::other(format!(
                "rollback refused — prior target {prev} is not a '{tenant}'/'{name}' model"
            )));
        }
    }
    append_move(
        &tx,
        &PointerKey::new(tenant, name, alias),
        &prev,
        now_unix,
        MoveKind::Rollback,
        &MoveNote::default(),
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("rollback commit: {e}")))?;
    Ok(prev)
}

/// The checkpoint hash an alias currently resolves to (`None` if unset).
pub fn resolve_pointer(
    conn: &Connection,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<Option<String>> {
    let r = conn.query_row(
        "SELECT model_hash FROM model_pointers WHERE tenant = ?1 AND name = ?2 AND alias = ?3",
        params![tenant, name, alias],
        |row| row.get::<_, String>(0),
    );
    match r {
        Ok(h) => Ok(Some(h)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(TrainError::other(format!("resolve model pointer: {e}"))),
    }
}

/// An alias's full audit trail, oldest first.
pub fn history(
    conn: &Connection,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<Vec<HistoryEntry>> {
    let mut stmt = conn
        .prepare(
            "SELECT model_hash, moved_at FROM model_pointer_history \
             WHERE tenant = ?1 AND name = ?2 AND alias = ?3 ORDER BY seq ASC",
        )
        .map_err(|e| TrainError::other(format!("model history prepare: {e}")))?;
    let rows = stmt
        .query_map(params![tenant, name, alias], |row| {
            Ok(HistoryEntry {
                model_hash: row.get(0)?,
                moved_at: row.get(1)?,
            })
        })
        .map_err(|e| TrainError::other(format!("model history query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model history collect: {e}")))
}

/// An alias's audit trail with the kind of each move (`promote` or
/// `rollback`), oldest first. Rows from before the trail recorded kinds read
/// as promotions.
pub(crate) fn history_moves(
    conn: &Connection,
    tenant: &str,
    name: &str,
    alias: &str,
) -> Result<Vec<(HistoryEntry, crate::registry_db::MoveKind)>> {
    let mut stmt = conn
        .prepare(
            "SELECT model_hash, moved_at, kind FROM model_pointer_history \
             WHERE tenant = ?1 AND name = ?2 AND alias = ?3 ORDER BY seq ASC",
        )
        .map_err(|e| TrainError::other(format!("model history prepare: {e}")))?;
    let rows = stmt
        .query_map(params![tenant, name, alias], |row| {
            let kind: String = row.get(2)?;
            Ok((
                HistoryEntry {
                    model_hash: row.get(0)?,
                    moved_at: row.get(1)?,
                },
                crate::registry_db::MoveKind::from_column(&kind),
            ))
        })
        .map_err(|e| TrainError::other(format!("model history query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model history collect: {e}")))
}

/// Parse a `model://<name>@<alias>` URI into `(name, alias)`. Returns `None` for
/// any non-model string (so a dispatcher can fall through) or a name/alias with
/// characters outside `[A-Za-z0-9_.-]`, or a missing `@alias`. Exactly one `@`
/// separates the two (neither part may contain `@`).
pub fn parse_model_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("model://")?;
    let (name, alias) = rest.split_once('@')?;
    if is_safe_ident(name) && is_safe_ident(alias) {
        Some((name, alias))
    } else {
        None
    }
}

/// `model-path://<name>@<alias>` → `(name, alias)`, under the same grammar as
/// [`parse_model_uri`]. The handle resolves to where the checkpoint is on this
/// host (`registry_args`), not to its hash.
pub fn parse_model_path_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("model-path://")?;
    let (name, alias) = rest.split_once('@')?;
    (is_safe_ident(name) && is_safe_ident(alias)).then_some((name, alias))
}

// ── experiments: reserved aliases (0.4, D2 and D3) ───────────────────────────

/// `with_x(value)` methods that set field `x` of a `#[non_exhaustive]` type.
macro_rules! with_fields {
    ($ty:ident { $($method:ident($field:ident: $t:ty)),* $(,)? }) => {
        impl $ty {
            $(
                #[doc = concat!("Set `", stringify!($field), "`.")]
                pub fn $method(mut self, $field: $t) -> Self {
                    self.$field = $field;
                    self
                }
            )*
        }
    };
}

/// What an alias is, and so who may move it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasClass {
    /// `blut model promote` and `rollback` move it, such as `candidate`.
    Open,
    /// Open, but a promotion needs a passing gate, such as `prod`.
    Governed,
    /// `champion`. Only `blut exp` moves it ([`promote_champion`],
    /// [`rollback_champion`]).
    Champion,
    /// `arm.<arm>` (`seed` is `None`) or `arm.<arm>.s<seed>`. Only `blut exp`
    /// moves it ([`register_arm_model`]).
    Arm {
        /// The arm.
        arm: String,
        /// The seed, for `arm.<arm>.s<seed>`.
        seed: Option<u64>,
    },
}

impl AliasClass {
    /// Whether only `blut exp` may move it.
    pub fn is_reserved(&self) -> bool {
        matches!(self, AliasClass::Champion | AliasClass::Arm { .. })
    }
}

/// The class of `alias`, given the `governed` set. `champion` and the
/// `arm.` prefix are reserved whatever `governed` says; an alias under that
/// prefix that is not `arm.<arm>` or `arm.<arm>.s<seed>` (a valid arm name, a
/// seed of at most `i64::MAX` in its plain spelling) is an error.
pub fn classify_alias(alias: &str, governed: &[&str]) -> Result<AliasClass> {
    if alias == CHAMPION_ALIAS {
        return Ok(AliasClass::Champion);
    }
    if let Some(rest) = alias.strip_prefix(ARM_ALIAS_PREFIX) {
        return parse_arm_alias(rest).ok_or_else(|| {
            TrainError::other(format!(
                "'{alias}' is not an arm alias: `{ARM_ALIAS_PREFIX}` is reserved for \
                 `{ARM_ALIAS_PREFIX}<arm>` and `{ARM_ALIAS_PREFIX}<arm>.s<seed>`"
            ))
        });
    }
    Ok(if is_governed(alias, governed) {
        AliasClass::Governed
    } else {
        AliasClass::Open
    })
}

/// `<arm>` or `<arm>.s<seed>` after the `arm.` prefix.
fn parse_arm_alias(rest: &str) -> Option<AliasClass> {
    let (arm, seed) = match rest.split_once('.') {
        None => (rest, None),
        Some((arm, tail)) => {
            let digits = tail.strip_prefix('s')?;
            let seed: u64 = digits.parse().ok()?;
            // `u64::from_str` also takes `+7` and `007`, other spellings.
            if seed.to_string() != digits || !is_valid_seed(seed) {
                return None;
            }
            (arm, Some(seed))
        }
    };
    is_arm_name(arm).then(|| AliasClass::Arm {
        arm: arm.to_string(),
        seed,
    })
}

/// The arm-name grammar, the engine's own `champion-…` arms included.
/// blut-types keeps it private; [`parse_trial_id`] applies it.
fn is_arm_name(arm: &str) -> bool {
    parse_trial_id(&trial_id("x", arm, 0)).is_some()
}

/// Refuse a reserved alias in a verb of `blut model`.
fn refuse_reserved(verb: &str, alias: &str, governed: &[&str]) -> Result<()> {
    let refusal = |why: String| {
        TrainError::other(format!(
            "{verb} refused — {why}; only `blut exp promote|rollback` moves it"
        ))
    };
    match classify_alias(alias, governed) {
        Ok(class) if class.is_reserved() => Err(refusal(format!(
            "alias '{alias}' is reserved for experiments"
        ))),
        Ok(_) => Ok(()),
        Err(e) => Err(refusal(e.to_string())),
    }
}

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
fn has_table(conn: &Connection, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        params![table],
        |row| row.get::<_, i64>(0),
    )
    .map(|n| n > 0)
    .map_err(|e| TrainError::other(format!("find table {table}: {e}")))
}

// ── where a checkpoint came from ───────────────────────────────────────────

/// Which job produced a checkpoint, and where it is. A hash may have several:
/// a deterministic retrain gives the same hash.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOrigin {
    /// The checkpoint.
    pub model_hash: String,
    /// Its tenant.
    pub tenant: String,
    /// Its model name.
    pub name: String,
    /// The job that produced it.
    pub job_id: String,
    /// The plan node whose output it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_idx: Option<u32>,
    /// The artifact kind of that output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<String>,
    /// The directory that holds the output, on `host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    /// The host `location` is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// The experiment the job belonged to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// The arm it trained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// The seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// That seed's place in the arm's list. `0` is the checkpoint `arm.<arm>`
    /// points at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_index: Option<u32>,
    /// The arm's config fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// When it was recorded, in Unix seconds. Set by [`record_origin`].
    #[serde(default)]
    pub registered_at: i64,
}

impl ModelOrigin {
    /// Job `job_id` produced checkpoint `model_hash` of model `name`.
    pub fn new(
        model_hash: impl Into<String>,
        tenant: impl Into<String>,
        name: impl Into<String>,
        job_id: impl Into<String>,
    ) -> Self {
        Self {
            model_hash: model_hash.into(),
            tenant: tenant.into(),
            name: name.into(),
            job_id: job_id.into(),
            node_idx: None,
            artifact_kind: None,
            location: None,
            host: None,
            experiment: None,
            arm: None,
            seed: None,
            seed_index: None,
            config_fingerprint: None,
            registered_at: 0,
        }
    }

    /// The same origin as seed `seed` (number `seed_index`) of `arm` in
    /// `experiment`.
    pub fn with_trial(
        mut self,
        experiment: impl Into<String>,
        arm: impl Into<String>,
        seed: u64,
        seed_index: u32,
    ) -> Self {
        self.experiment = Some(experiment.into());
        self.arm = Some(arm.into());
        self.seed = Some(seed);
        self.seed_index = Some(seed_index);
        self
    }
}

with_fields!(ModelOrigin {
    with_node_idx(node_idx: Option<u32>),
    with_artifact_kind(artifact_kind: Option<String>),
    with_location(location: Option<String>),
    with_host(host: Option<String>),
    with_experiment(experiment: Option<String>),
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_seed_index(seed_index: Option<u32>),
    with_config_fingerprint(config_fingerprint: Option<String>),
});

/// Record where a registered checkpoint came from, at `now_unix`. Idempotent
/// for one `(model_hash, job_id)`: the first record stays, and a second one
/// that names another tenant, name, experiment, arm or seed is refused.
pub fn record_origin(conn: &Connection, origin: &ModelOrigin, now_unix: i64) -> Result<()> {
    check_origin(origin)?;
    let m = get_model(conn, &origin.model_hash)?.ok_or_else(|| {
        TrainError::other(format!(
            "origin refused — no model {}: register it first",
            origin.model_hash
        ))
    })?;
    if m.tenant != origin.tenant || m.name != origin.name {
        return Err(TrainError::other(format!(
            "origin refused — checkpoint {} is model '{}' of tenant '{}', not '{}' of '{}'",
            origin.model_hash, m.name, m.tenant, origin.name, origin.tenant
        )));
    }
    let seed = origin.seed.map(|s| s as i64); // ≤ i64::MAX, checked above
    let inserted = conn
        .execute(
            "INSERT OR IGNORE INTO model_origins (model_hash, tenant, name, job_id, node_idx, \
             artifact_kind, location, host, experiment, arm, seed, seed_index, \
             config_fingerprint, registered_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                origin.model_hash,
                origin.tenant,
                origin.name,
                origin.job_id,
                origin.node_idx,
                origin.artifact_kind,
                origin.location,
                origin.host,
                origin.experiment,
                origin.arm,
                seed,
                origin.seed_index,
                origin.config_fingerprint,
                now_unix
            ],
        )
        .map_err(|e| TrainError::other(format!("record model origin: {e}")))?;
    if inserted == 1 {
        return Ok(());
    }
    let held = origins(conn, &origin.model_hash)?
        .into_iter()
        .find(|o| o.job_id == origin.job_id)
        .ok_or_else(|| TrainError::other("record model origin: the row vanished"))?;
    let same = (
        &held.tenant,
        &held.name,
        &held.experiment,
        &held.arm,
        held.seed,
    ) == (
        &origin.tenant,
        &origin.name,
        &origin.experiment,
        &origin.arm,
        origin.seed,
    );
    if same {
        Ok(())
    } else {
        Err(TrainError::other(format!(
            "origin refused — job {} is recorded as another origin of {}",
            origin.job_id, origin.model_hash
        )))
    }
}

/// The grammar of an origin's fields.
fn check_origin(origin: &ModelOrigin) -> Result<()> {
    let refuse = |why: String| Err(TrainError::other(format!("origin refused — {why}")));
    check_tenant(&origin.tenant)?;
    if !is_model_hash(&origin.model_hash) {
        return refuse(format!(
            "'{}' is not a lowercase 64-char sha256",
            origin.model_hash
        ));
    }
    if !is_safe_ident(&origin.name) {
        return refuse(format!(
            "model name '{}' is not [A-Za-z0-9_.-]",
            origin.name
        ));
    }
    if origin.job_id.is_empty()
        || origin
            .job_id
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '/' || c == '\\')
    {
        return refuse(format!("'{}' is not a job id", origin.job_id));
    }
    if let Some(experiment) = &origin.experiment
        && !is_valid_exp_name(experiment)
    {
        return refuse(format!("'{experiment}' is not an experiment name"));
    }
    if let Some(arm) = &origin.arm
        && !is_arm_name(arm)
    {
        return refuse(format!("'{arm}' is not an arm name"));
    }
    if let Some(seed) = origin.seed
        && !is_valid_seed(seed)
    {
        return refuse(format!("seed {seed} is above i64::MAX"));
    }
    Ok(())
}

/// Every recorded origin of `model_hash`, oldest first. Empty when there is
/// none, or the registry predates origins and was opened read-only.
pub fn origins(conn: &Connection, model_hash: &str) -> Result<Vec<ModelOrigin>> {
    if !has_table(conn, "model_origins")? {
        return Ok(Vec::new());
    }
    let mut stmt = conn
        .prepare(
            "SELECT model_hash, tenant, name, job_id, node_idx, artifact_kind, location, host, \
             experiment, arm, seed, seed_index, config_fingerprint, registered_at \
             FROM model_origins WHERE model_hash = ?1 ORDER BY registered_at ASC, job_id ASC",
        )
        .map_err(|e| TrainError::other(format!("model origins prepare: {e}")))?;
    let rows = stmt
        .query_map(params![model_hash], |row| {
            Ok(ModelOrigin {
                model_hash: row.get(0)?,
                tenant: row.get(1)?,
                name: row.get(2)?,
                job_id: row.get(3)?,
                node_idx: row.get(4)?,
                artifact_kind: row.get(5)?,
                location: row.get(6)?,
                host: row.get(7)?,
                experiment: row.get(8)?,
                arm: row.get(9)?,
                seed: row.get::<_, Option<i64>>(10)?.map(|s| s as u64),
                seed_index: row.get(11)?,
                config_fingerprint: row.get(12)?,
                registered_at: row.get(13)?,
            })
        })
        .map_err(|e| TrainError::other(format!("model origins query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("model origins collect: {e}")))
}

/// Whether `model_hash` has an origin in `arm` of `experiment`.
fn has_arm_origin(
    conn: &Connection,
    model_hash: &str,
    experiment: &str,
    arm: &str,
) -> Result<bool> {
    Ok(origins(conn, model_hash)?
        .iter()
        .any(|o| o.experiment.as_deref() == Some(experiment) && o.arm.as_deref() == Some(arm)))
}

/// The aliases [`register_arm_model`] points at a checkpoint.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmRegistration {
    /// The checkpoint.
    pub model_hash: String,
    /// `arm.<arm>.s<seed>`.
    pub seed_alias: String,
    /// `arm.<arm>`, for the arm's first seed only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_alias: Option<String>,
}

impl ArmRegistration {
    /// `seed_alias` points at `model_hash`.
    pub fn new(model_hash: impl Into<String>, seed_alias: impl Into<String>) -> Self {
        Self {
            model_hash: model_hash.into(),
            seed_alias: seed_alias.into(),
            arm_alias: None,
        }
    }
}

with_fields!(ArmRegistration {
    with_arm_alias(arm_alias: Option<String>),
});

/// The evidence of an arm alias's move: the checkpoint has no verdict yet.
#[derive(Serialize)]
struct ArmEvidence<'a> {
    status: &'a str,
    job_id: &'a str,
}

/// Register a trained checkpoint of a trial and point its arm aliases at it,
/// in one IMMEDIATE transaction:
///
/// - the hash is registered under `origin.name` (idempotently; a hash
///   registered under another name or tenant is refused, as [`register`]
///   refuses it);
/// - the origin is recorded ([`record_origin`]);
/// - `arm.<arm>.s<seed>` points at it, with evidence
///   `{"status":"unverified","job_id":…}`;
/// - `arm.<arm>` points at it only when `origin.seed_index` is 0, so the arm
///   alias is always the checkpoint that can be promoted (D3), whichever seed
///   finishes first.
///
/// The origin must name the experiment, arm, seed and seed index, and the
/// experiment must own the model name ([`claim_name`]). Calling it again for
/// the same origin changes nothing.
pub fn register_arm_model(
    conn: &mut Connection,
    origin: &ModelOrigin,
    now_unix: i64,
) -> Result<ArmRegistration> {
    let refuse = |why: String| TrainError::other(format!("arm registration refused — {why}"));
    check_origin(origin)?;
    let (Some(experiment), Some(arm), Some(seed), Some(seed_index)) = (
        origin.experiment.as_deref(),
        origin.arm.as_deref(),
        origin.seed,
        origin.seed_index,
    ) else {
        return Err(refuse(format!(
            "the origin of {} from job {} names no experiment, arm, seed and seed index",
            origin.model_hash, origin.job_id
        )));
    };
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("arm registration txn: {e}")))?;
    match name_owner(&tx, &origin.tenant, &origin.name)? {
        Some(owner) if owner == experiment => {}
        Some(owner) => {
            return Err(refuse(format!(
                "model name '{}' belongs to experiment '{owner}', not '{experiment}'",
                origin.name
            )));
        }
        None => {
            return Err(refuse(format!(
                "experiment '{experiment}' has not claimed model name '{}'",
                origin.name
            )));
        }
    }
    register(
        &tx,
        &origin.model_hash,
        &origin.name,
        &origin.tenant,
        Some(&format!("job:{}", origin.job_id)),
        now_unix,
    )?;
    record_origin(&tx, origin, now_unix)?;
    let evidence = serde_json::to_string(&ArmEvidence {
        status: "unverified",
        job_id: &origin.job_id,
    })
    .map_err(|e| TrainError::other(format!("encode arm evidence: {e}")))?;
    let seed_alias = arm_seed_alias(arm, seed);
    let whole_arm = (seed_index == 0).then(|| arm_alias(arm));
    for alias in std::iter::once(&seed_alias).chain(whole_arm.as_ref()) {
        if resolve_pointer(&tx, &origin.tenant, &origin.name, alias)?.as_deref()
            == Some(origin.model_hash.as_str())
        {
            continue; // already there: a repeat call is a no-op
        }
        append_move(
            &tx,
            &PointerKey::new(&origin.tenant, &origin.name, alias),
            &origin.model_hash,
            now_unix,
            MoveKind::Promote,
            &MoveNote {
                evidence: Some(evidence.clone()),
                ..MoveNote::default()
            },
        )?;
    }
    tx.commit()
        .map_err(|e| TrainError::other(format!("arm registration commit: {e}")))?;
    Ok(ArmRegistration::new(&origin.model_hash, seed_alias).with_arm_alias(whole_arm))
}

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
struct RawMove {
    seq: i64,
    model_hash: String,
    moved_at: i64,
    kind: String,
    actor: Option<String>,
    reason: Option<String>,
    evidence: Option<String>,
}

/// The rows of one alias's trail, oldest first. A trail from before the
/// `actor`, `reason` and `evidence` columns, opened read-only, reads them as
/// `NULL`.
fn raw_moves(conn: &Connection, tenant: &str, name: &str, alias: &str) -> Result<Vec<RawMove>> {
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

// ── the champion ───────────────────────────────────────────────────────────

/// Why `@champion` moves: what is stored on its trail row (D2), and what
/// [`champion_gate`] judges.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionEvidence {
    /// The experiment that owns the model name.
    pub experiment: String,
    /// The arm the checkpoint came from. `None` only for a bootstrap or repin
    /// of a checkpoint set by bare hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// Its seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The verdict behind the move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_id: Option<String>,
    /// That verdict's decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<Decision>,
    /// What the new champion was scored with.
    pub pins: ChampionPins,
    /// Who or what decided.
    pub decided_by: Decider,
}

impl ChampionEvidence {
    /// `decided_by` made the checkpoint scored with `pins` the champion of
    /// `experiment`.
    pub fn new(experiment: impl Into<String>, pins: ChampionPins, decided_by: Decider) -> Self {
        Self {
            experiment: experiment.into(),
            arm: None,
            seed: None,
            verdict_id: None,
            decision: None,
            pins,
            decided_by,
        }
    }

    /// The same evidence for seed `seed` of `arm`, judged by verdict
    /// `verdict_id` with `decision`.
    pub fn with_verdict(
        mut self,
        arm: impl Into<String>,
        seed: u64,
        verdict_id: impl Into<String>,
        decision: Decision,
    ) -> Self {
        self.arm = Some(arm.into());
        self.seed = Some(seed);
        self.verdict_id = Some(verdict_id.into());
        self.decision = Some(decision);
        self
    }
}

with_fields!(ChampionEvidence {
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_verdict_id(verdict_id: Option<String>),
    with_decision(decision: Option<Decision>),
});

/// Decide whether evidence `ev` may make its checkpoint the champion under
/// `policy`, given the current champion's `pinned` pins. Pure.
///
/// | Decider | Passes when |
/// |---|---|
/// | `Auto` | `policy` is `Auto`, the decision is `Promote`, and the suite is the pinned one |
/// | `Approved` | `policy` is `Approve`, the decision is `Promote`, and the suite is the pinned one |
/// | `Override` | the decision is `Promote`, `Reject` or `Indeterminate` (never `NotComparable`), and the suite is the pinned one |
/// | `Bootstrap` | there is no pinned champion, and a reason is given |
/// | `Repin` | a reason is given ([`promote_champion`] checks the checkpoint is the champion) |
/// | `Rollback`, or a later variant | never: a rollback is [`rollback_champion`] |
///
/// A verdict's evidence also names its arm and verdict id. `policy_hash` is
/// recorded and never compared: scorecards carry no policy.
pub fn champion_gate(
    ev: &ChampionEvidence,
    policy: PromotionPolicy,
    pinned: Option<&ChampionPins>,
) -> GateVerdict {
    let fail = |why: &str| GateVerdict::Fail(why.to_string());
    let needs_reason = |reason: &str, what: &str| {
        if reason.trim().is_empty() {
            fail(&format!("a {what} needs a reason"))
        } else {
            GateVerdict::Pass
        }
    };
    let override_ok = match &ev.decided_by {
        Decider::Bootstrap { reason, .. } => {
            if pinned.is_some() {
                return fail("there is a champion already; a bootstrap sets the first one");
            }
            return needs_reason(reason.as_str(), "bootstrap");
        }
        Decider::Repin { reason, .. } => return needs_reason(reason.as_str(), "repin"),
        Decider::Auto { .. } => {
            if policy != PromotionPolicy::Auto {
                return fail("the policy is `approve`: a person promotes (`blut exp promote`)");
            }
            false
        }
        Decider::Approved { .. } => {
            if policy != PromotionPolicy::Approve {
                return fail("the policy is `auto`: an approval is not how this champion moves");
            }
            false
        }
        Decider::Override { .. } => true,
        Decider::Rollback { .. } => {
            return fail("a rollback is not a promotion; it walks the champion's trail back");
        }
        _ => return fail("this decider is not known to this binary"),
    };
    if ev.arm.is_none() || ev.verdict_id.is_none() {
        return fail("a promotion needs the verdict and the arm it judged");
    }
    match &ev.decision {
        Some(Decision::Promote) => {}
        Some(Decision::Reject { .. } | Decision::Indeterminate { .. }) if override_ok => {}
        Some(Decision::Reject { .. } | Decision::Indeterminate { .. }) => {
            return fail("the verdict is not promote; only an override promotes against it");
        }
        Some(Decision::NotComparable { .. }) => {
            return fail("the verdict is not comparable: nothing can promote on it");
        }
        Some(_) => return fail("the verdict draws no conclusion that promotes"),
        None => return fail("a promotion needs a verdict"),
    }
    let Some(pinned) = pinned else {
        return fail(
            "the champion has no pins (set outside `blut exp`): rescore or roll it back first",
        );
    };
    if ev.pins.suite_hash != pinned.suite_hash {
        return fail(&format!(
            "the verdict's suite {} is not the champion's pinned suite {}",
            ev.pins.suite_hash, pinned.suite_hash
        ));
    }
    GateVerdict::Pass
}

/// What the champion was when a verdict or a person looked at it. A move
/// proceeds only if it is still that ([`promote_champion`]).
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionExpectation {
    /// The champion's checkpoint. `None`: there was no champion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_hash: Option<String>,
    /// [`crate::exp::ids::pins_digest`] of its pins. `None`: it had none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins_digest: Option<String>,
}

impl ChampionExpectation {
    /// The champion was `current_hash` with pins of digest `pins_digest`.
    pub fn new(current_hash: Option<String>, pins_digest: Option<String>) -> Self {
        Self {
            current_hash,
            pins_digest,
        }
    }

    /// What `state` says the champion is now.
    pub fn of(state: Option<&ChampionState>) -> Self {
        Self {
            current_hash: state.map(|s| s.model_hash.clone()),
            pins_digest: state
                .and_then(|s| s.pins.as_ref())
                .map(crate::exp::ids::pins_digest),
        }
    }
}

/// A champion move that was committed.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionMove {
    /// The champion before. `None` for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The champion now.
    pub to: String,
    /// The trail row that records it: `ChampionChanged.registry_seq`.
    pub seq: i64,
}

impl ChampionMove {
    /// The champion moved from `from` to `to` in row `seq`.
    pub fn new(from: Option<String>, to: impl Into<String>, seq: i64) -> Self {
        Self {
            from,
            to: to.into(),
            seq,
        }
    }
}

/// Why a champion move did not happen.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ChampionMoveError {
    /// The champion moved since the caller looked: recompute the verdict
    /// against the champion now.
    #[error(
        "stale verdict — the champion is {} now, not {}; recompute the verdict",
        shown(.found),
        shown(.expected)
    )]
    StaleVerdict {
        /// What the caller saw.
        expected: ChampionExpectation,
        /// What the champion is.
        found: ChampionExpectation,
    },
    /// A rule refused the move; the message says which.
    #[error("champion move refused — {0}")]
    Refused(String),
    /// The registry could not be read or written.
    #[error(transparent)]
    Store(#[from] TrainError),
}

/// The champion an expectation names, for a message.
fn shown(expectation: &ChampionExpectation) -> &str {
    expectation.current_hash.as_deref().unwrap_or("unset")
}

/// `@champion` now.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChampionState {
    /// The checkpoint.
    pub model_hash: String,
    /// What it was scored with. `None` when it is external.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins: Option<ChampionPins>,
    /// The trail row that made it champion: it grows with every move.
    pub generation: i64,
    /// Since when, in Unix seconds.
    pub since: i64,
    /// Who moved it there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// The last move has no evidence: an older binary or a plain promote moved
    /// it (D2). Rescore it or roll it back before submitting.
    pub external: bool,
}

impl ChampionState {
    /// Checkpoint `model_hash` has been champion since `since`, by row
    /// `generation`.
    pub fn new(model_hash: impl Into<String>, generation: i64, since: i64) -> Self {
        Self {
            model_hash: model_hash.into(),
            pins: None,
            generation,
            since,
            actor: None,
            external: true,
        }
    }
}

with_fields!(ChampionState {
    with_pins(pins: Option<ChampionPins>),
    with_actor(actor: Option<String>),
    with_external(external: bool),
});

/// The champion of model `name` of `tenant`, from its pointer and the last
/// row of its trail. `None` when there is none. Evidence that does not parse
/// is an error, never a champion without pins.
pub fn current_champion(
    conn: &Connection,
    tenant: &str,
    name: &str,
) -> Result<Option<ChampionState>> {
    let pointer = conn.query_row(
        "SELECT model_hash, updated_at FROM model_pointers \
         WHERE tenant = ?1 AND name = ?2 AND alias = ?3",
        params![tenant, name, CHAMPION_ALIAS],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
    );
    let (hash, updated_at) = match pointer {
        Ok(p) => p,
        Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
        Err(e) => return Err(TrainError::other(format!("read champion pointer: {e}"))),
    };
    let last = raw_moves(conn, tenant, name, CHAMPION_ALIAS)?.pop();
    let Some(last) = last.filter(|row| row.model_hash == hash) else {
        // A pointer that its trail does not explain: treat it as moved outside.
        return Ok(Some(ChampionState::new(hash, 0, updated_at)));
    };
    let mut state = ChampionState::new(hash, last.seq, last.moved_at).with_actor(last.actor);
    if let Some(text) = last.evidence {
        let ev = parse_champion_evidence(&text, last.seq)?;
        state = state.with_pins(Some(ev.pins)).with_external(false);
    }
    Ok(Some(state))
}

fn parse_champion_evidence(text: &str, seq: i64) -> Result<ChampionEvidence> {
    serde_json::from_str(text).map_err(|e| {
        TrainError::other(format!(
            "champion trail row {seq} has evidence this binary cannot read: {e}"
        ))
    })
}

/// The actor and reason a decider names, for the trail row's columns.
fn decider_note(decider: &Decider) -> (Option<String>, Option<String>) {
    match decider {
        Decider::Approved { actor, reason }
        | Decider::Override { actor, reason }
        | Decider::Bootstrap { actor, reason }
        | Decider::Repin { actor, reason }
        | Decider::Rollback { actor, reason } => (Some(actor.clone()), Some(reason.clone())),
        _ => (None, None),
    }
}

/// Make `model_hash` the champion of model `name` of `tenant`, in one
/// IMMEDIATE transaction. In order:
///
/// 1. the model is registered under this tenant and name, and the name
///    belongs to `ev.experiment` ([`claim_name`]);
/// 2. when the evidence names an arm, the hash has an origin in that arm of
///    the experiment, so it is the checkpoint the verdict judged;
/// 3. the champion is still what `expectation` says, else
///    [`ChampionMoveError::StaleVerdict`];
/// 4. [`champion_gate`] passes against the current pins; a bootstrap needs
///    no champion at all, and a repin keeps the checkpoint;
/// 5. when `champion` is in `governed` (`$BLUT_MODEL_GOVERNED_ALIASES`, see
///    `exp::actor::governed_aliases`), `operator_gate` is a pass;
/// 6. the pointer moves, and the trail row stores the decider's actor and
///    reason and the whole evidence.
///
/// The staleness check comes before the gate, so a champion that moved is
/// reported as stale rather than as a suite mismatch with the new one.
#[allow(clippy::too_many_arguments)]
pub fn promote_champion(
    conn: &mut Connection,
    model_hash: &str,
    tenant: &str,
    name: &str,
    ev: &ChampionEvidence,
    policy: PromotionPolicy,
    expectation: &ChampionExpectation,
    governed: &[&str],
    operator_gate: Option<&GateVerdict>,
    now_unix: i64,
) -> std::result::Result<ChampionMove, ChampionMoveError> {
    let refuse = ChampionMoveError::Refused;
    check_tenant(tenant).map_err(|e| refuse(e.to_string()))?;
    if !is_model_hash(model_hash) {
        return Err(refuse(format!(
            "'{model_hash}' is not a lowercase 64-char sha256"
        )));
    }
    if let Some(seed) = ev.seed
        && !is_valid_seed(seed)
    {
        return Err(refuse(format!("seed {seed} is above i64::MAX")));
    }
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("champion txn: {e}")))?;
    match get_model(&tx, model_hash)? {
        Some(m) if m.tenant == tenant && m.name == name => {}
        Some(m) => {
            return Err(refuse(format!(
                "checkpoint {model_hash} is model '{}' of tenant '{}', not '{name}' of '{tenant}'",
                m.name, m.tenant
            )));
        }
        None => return Err(refuse(format!("no model {model_hash}: register it first"))),
    }
    match name_owner(&tx, tenant, name)? {
        Some(owner) if owner == ev.experiment => {}
        Some(owner) => {
            return Err(refuse(format!(
                "model name '{name}' belongs to experiment '{owner}', not '{}'",
                ev.experiment
            )));
        }
        None => {
            return Err(refuse(format!(
                "experiment '{}' has not claimed model name '{name}'",
                ev.experiment
            )));
        }
    }
    if let Some(arm) = &ev.arm
        && !has_arm_origin(&tx, model_hash, &ev.experiment, arm)?
    {
        return Err(refuse(format!(
            "{model_hash} has no origin in arm '{arm}' of experiment '{}': it is not the \
             checkpoint the verdict judged",
            ev.experiment
        )));
    }
    let current = current_champion(&tx, tenant, name)?;
    let found = ChampionExpectation::of(current.as_ref());
    if found != *expectation {
        return Err(ChampionMoveError::StaleVerdict {
            expected: expectation.clone(),
            found,
        });
    }
    let pinned = current.as_ref().and_then(|c| c.pins.as_ref());
    if let GateVerdict::Fail(why) = champion_gate(ev, policy, pinned) {
        return Err(refuse(why));
    }
    match &ev.decided_by {
        Decider::Bootstrap { .. } if current.is_some() => {
            return Err(refuse(
                "there is a champion already; a bootstrap sets the first one".into(),
            ));
        }
        Decider::Repin { .. }
            if current.as_ref().map(|c| c.model_hash.as_str()) != Some(model_hash) =>
        {
            return Err(refuse(format!(
                "a repin scores the champion again; {model_hash} is not the champion"
            )));
        }
        _ => {}
    }
    if is_governed(CHAMPION_ALIAS, governed) {
        match operator_gate {
            Some(GateVerdict::Pass) => {}
            Some(GateVerdict::Fail(why)) => {
                return Err(refuse(format!("the operator's gate did not pass: {why}")));
            }
            Some(GateVerdict::NotConfigured) | None => {
                return Err(refuse(
                    "`champion` is governed: its move needs a passing gate \
                     (--gate-cmd / $BLUT_MODEL_GATE_CMD)"
                        .into(),
                ));
            }
        }
    }
    let evidence = serde_json::to_string(ev)
        .map_err(|e| TrainError::other(format!("encode champion evidence: {e}")))?;
    let (actor, reason) = decider_note(&ev.decided_by);
    let seq = append_move(
        &tx,
        &PointerKey::new(tenant, name, CHAMPION_ALIAS),
        model_hash,
        now_unix,
        MoveKind::Promote,
        &MoveNote {
            actor,
            reason,
            evidence: Some(evidence),
        },
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("champion commit: {e}")))?;
    Ok(ChampionMove::new(
        current.map(|c| c.model_hash),
        model_hash,
        seq,
    ))
}

/// Roll `@champion` of model `name` of `tenant` back one step, in one
/// IMMEDIATE transaction. The trail replays as an undo stack, as [`rollback`]
/// replays it; a re-promotion of the same checkpoint (a repin) is not a step,
/// but its pins are the ones that step holds. The rollback row copies the
/// evidence of the row that restored checkpoint last had, and records `actor`
/// and `reason`. Refused when there is no champion or it is at its first
/// promotion.
pub fn rollback_champion(
    conn: &mut Connection,
    tenant: &str,
    name: &str,
    actor: &str,
    reason: &str,
    now_unix: i64,
) -> std::result::Result<ChampionMove, ChampionMoveError> {
    let refuse = ChampionMoveError::Refused;
    check_tenant(tenant).map_err(|e| refuse(e.to_string()))?;
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("champion rollback txn: {e}")))?;
    let rows = raw_moves(&tx, tenant, name, CHAMPION_ALIAS)?;
    let stack = crate::registry_db::replay_promotion_stack_tagged(rows.iter().map(|row| {
        (
            row.model_hash.clone(),
            MoveKind::from_column(&row.kind),
            row.seq,
        )
    }));
    let ((prev, prev_seq), current) = match stack.as_slice() {
        [] => {
            return Err(refuse(format!(
                "'model://{name}@{CHAMPION_ALIAS}' has no champion for tenant '{tenant}'"
            )));
        }
        [(only, _)] => {
            return Err(refuse(format!(
                "'model://{name}@{CHAMPION_ALIAS}' is at its first champion ({only}); there is \
                 nothing earlier to roll back to"
            )));
        }
        [.., prev, (current, _)] => (prev.clone(), current.clone()),
    };
    if resolve_pointer(&tx, tenant, name, CHAMPION_ALIAS)?.as_deref() != Some(current.as_str()) {
        return Err(refuse(format!(
            "'model://{name}@{CHAMPION_ALIAS}' does not point where its trail ends ({current})"
        )));
    }
    match get_model(&tx, &prev)? {
        Some(m) if m.tenant == tenant && m.name == name => {}
        _ => {
            return Err(refuse(format!(
                "prior champion {prev} is not a '{tenant}'/'{name}' model"
            )));
        }
    }
    let evidence = rows
        .iter()
        .find(|row| row.seq == prev_seq)
        .and_then(|row| row.evidence.clone());
    let seq = append_move(
        &tx,
        &PointerKey::new(tenant, name, CHAMPION_ALIAS),
        &prev,
        now_unix,
        MoveKind::Rollback,
        &MoveNote {
            actor: Some(actor.to_string()),
            reason: Some(reason.to_string()),
            evidence,
        },
    )?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("champion rollback commit: {e}")))?;
    Ok(ChampionMove::new(Some(current), prev, seq))
}

/// Every checkpoint on a champion's promotion stack, of every model: each
/// current champion and every target a rollback could restore. Arm aliases
/// are not included; the cache keeps their checkpoints by other rules.
pub fn champion_stack_hashes(conn: &Connection) -> Result<BTreeSet<String>> {
    let kind = if crate::registry_db::has_column(conn, "model_pointer_history", "kind")? {
        "kind"
    } else {
        "'promote'"
    };
    let mut stmt = conn
        .prepare(&format!(
            "SELECT tenant, name, model_hash, {kind} FROM model_pointer_history \
             WHERE alias = ?1 ORDER BY tenant, name, seq"
        ))
        .map_err(|e| TrainError::other(format!("champion trails prepare: {e}")))?;
    let rows = stmt
        .query_map(params![CHAMPION_ALIAS], |row| {
            Ok((
                (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
                (row.get::<_, String>(2)?, row.get::<_, String>(3)?),
            ))
        })
        .map_err(|e| TrainError::other(format!("champion trails query: {e}")))?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("champion trails collect: {e}")))?;
    let mut trails: BTreeMap<(String, String), Vec<(String, MoveKind)>> = BTreeMap::new();
    for (key, (hash, kind)) in rows {
        trails
            .entry(key)
            .or_default()
            .push((hash, MoveKind::from_column(&kind)));
    }
    let mut hashes: BTreeSet<String> = trails
        .into_values()
        .flat_map(crate::registry_db::replay_promotion_stack)
        .collect();
    // A champion pointer without a trail (hand-edited) is still a champion.
    for pointer in list_pointers(conn, None, None)? {
        if pointer.alias == CHAMPION_ALIAS {
            hashes.insert(pointer.model_hash);
        }
    }
    Ok(hashes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const HASH_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn db() -> Connection {
        // A private in-memory DB per test — no shared file, no env.
        let c = Connection::open_in_memory().unwrap();
        c.execute_batch(CREATE_SCHEMA).unwrap();
        c
    }

    /// Promote onto a GOVERNED alias with a passing verdict — the test-side
    /// shorthand for the vetted path (`promote` itself refuses governed aliases).
    fn promote_pass(
        c: &mut Connection,
        hash: &str,
        tenant: &str,
        name: &str,
        alias: &str,
        t: i64,
    ) -> Result<()> {
        promote_governed(
            c,
            hash,
            tenant,
            name,
            alias,
            DEFAULT_GOVERNED_ALIASES,
            Some(&GateVerdict::Pass),
            t,
        )
    }

    #[test]
    fn register_validates_hash_and_name() {
        let c = db();
        assert!(register(&c, "nothex", "enc", SHARED_TENANT, None, 1).is_err());
        assert!(register(&c, HASH_A, "bad name", SHARED_TENANT, None, 1).is_err());
        assert!(register(&c, HASH_A, "enc-v1", SHARED_TENANT, None, 1).is_ok());
    }

    #[test]
    fn register_is_idempotent_but_refuses_collisions() {
        let c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        // Same hash+tenant+name → idempotent.
        assert!(register(&c, HASH_A, "enc", SHARED_TENANT, None, 2).is_ok());
        // Same hash, different NAME → refused (a hash is one model identity).
        assert!(register(&c, HASH_A, "dec", SHARED_TENANT, None, 3).is_err());
        // Same hash, different TENANT → refused (ADR 0061 boundary).
        assert!(register(&c, HASH_A, "enc", RESTRICTED_TENANT, None, 4).is_err());
    }

    #[test]
    fn garbled_tenant_is_refused() {
        // ADR 0096 tenant grammar: a stray/garbled tenant must never create a
        // namespace or a garbled audit row.
        let mut c = db();
        assert!(register(&c, HASH_A, "enc", "with space", None, 1).is_err());
        assert!(register(&c, HASH_A, "enc", "../evil", None, 1).is_err());
        // A well-formed project/domain tenant is accepted.
        assert!(register(&c, HASH_A, "enc", "research/prod", None, 1).is_ok());
        assert!(promote(&mut c, HASH_A, "bad tenant", "enc", "staging", 2).is_err());
    }

    #[test]
    fn promote_resolve_rollback_roundtrip() {
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        register(&c, HASH_B, "enc", SHARED_TENANT, None, 2).unwrap();
        // Promote A→@prod, then B→@prod.
        promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap();
        promote_pass(&mut c, HASH_B, SHARED_TENANT, "enc", "prod", 20).unwrap();
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .as_deref(),
            Some(HASH_B)
        );
        // Rollback pops @prod back to A.
        let rolled = rollback(&mut c, SHARED_TENANT, "enc", "prod", 30).unwrap();
        assert_eq!(rolled, HASH_A);
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .as_deref(),
            Some(HASH_A)
        );
        // History is the full audit trail, oldest first: A, B, A.
        let h: Vec<String> = history(&c, SHARED_TENANT, "enc", "prod")
            .unwrap()
            .into_iter()
            .map(|e| e.model_hash)
            .collect();
        assert_eq!(h, vec![HASH_A, HASH_B, HASH_A]);
    }

    #[test]
    fn aliases_are_independent() {
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        register(&c, HASH_B, "enc", SHARED_TENANT, None, 2).unwrap();
        promote(&mut c, HASH_A, SHARED_TENANT, "enc", "staging", 10).unwrap();
        promote_pass(&mut c, HASH_B, SHARED_TENANT, "enc", "prod", 11).unwrap();
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "staging")
                .unwrap()
                .as_deref(),
            Some(HASH_A)
        );
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .as_deref(),
            Some(HASH_B)
        );
    }

    #[test]
    fn promote_refuses_cross_tenant_and_wrong_name() {
        let mut c = db();
        register(&c, HASH_A, "enc", RESTRICTED_TENANT, None, 1).unwrap();
        // A restricted checkpoint can't be promoted onto a shared-tenant pointer.
        assert!(promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).is_err());
        // Nor onto a pointer whose name doesn't match the registered model.
        assert!(promote_pass(&mut c, HASH_A, RESTRICTED_TENANT, "other", "prod", 11).is_err());
        // The matching promote succeeds.
        assert!(promote_pass(&mut c, HASH_A, RESTRICTED_TENANT, "enc", "prod", 12).is_ok());
    }

    /// `model rollback` walks the promotion history like an undo stack, as
    /// `plan rollback` does. It used to read the two most recent trail
    /// entries, so repeated rollbacks toggled between the last two targets.
    #[test]
    fn rollback_walks_the_promotion_history() {
        const HASH_C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
        const HASH_D: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
        let mut c = db();
        for (i, h) in [HASH_A, HASH_B, HASH_C, HASH_D].iter().enumerate() {
            register(&c, h, "enc", SHARED_TENANT, None, i as i64).unwrap();
        }
        let t = SHARED_TENANT;
        let at = |c: &Connection| resolve_pointer(c, t, "enc", "staging").unwrap();

        // Nothing to roll back: no target, then a single promotion.
        let err = rollback(&mut c, t, "enc", "staging", 10)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no target"), "{err}");
        promote(&mut c, HASH_A, t, "enc", "staging", 11).unwrap();
        let err = rollback(&mut c, t, "enc", "staging", 12)
            .unwrap_err()
            .to_string();
        assert!(err.contains("nothing earlier"), "{err}");
        assert_eq!(
            at(&c).as_deref(),
            Some(HASH_A),
            "a refused rollback moves nothing"
        );

        // A, B, C then two rollbacks: C → B → A, then refused.
        promote(&mut c, HASH_B, t, "enc", "staging", 13).unwrap();
        promote(&mut c, HASH_C, t, "enc", "staging", 14).unwrap();
        assert_eq!(rollback(&mut c, t, "enc", "staging", 15).unwrap(), HASH_B);
        assert_eq!(rollback(&mut c, t, "enc", "staging", 16).unwrap(), HASH_A);
        assert_eq!(at(&c).as_deref(), Some(HASH_A));
        assert!(rollback(&mut c, t, "enc", "staging", 17).is_err());

        // A promotion after a rollback continues from there: [A, D]; rolling
        // back returns to A, and B/C are not reachable by rollback any more.
        promote(&mut c, HASH_D, t, "enc", "staging", 18).unwrap();
        assert_eq!(rollback(&mut c, t, "enc", "staging", 19).unwrap(), HASH_A);
        assert!(rollback(&mut c, t, "enc", "staging", 20).is_err());

        // Re-promoting the current target is recorded but is not a new step.
        promote(&mut c, HASH_B, t, "enc", "staging", 21).unwrap();
        promote(&mut c, HASH_B, t, "enc", "staging", 22).unwrap();
        assert_eq!(rollback(&mut c, t, "enc", "staging", 23).unwrap(), HASH_A);

        // Every move stays in the audit trail with its kind: 6 promotions and 4
        // rollbacks (refused rollbacks record nothing).
        let kinds: Vec<&str> = history_moves(&c, t, "enc", "staging")
            .unwrap()
            .into_iter()
            .map(|(_, k)| k.as_str())
            .collect();
        assert_eq!(
            kinds,
            [
                "promote", "promote", "promote", "rollback", "rollback", "promote", "rollback",
                "promote", "promote", "rollback"
            ]
        );
        assert_eq!(history(&c, t, "enc", "staging").unwrap().len(), 10);
    }

    /// A registry created before model moves recorded their kind gains the
    /// column on open; its old rows count as promotions, and a rollback walks
    /// them as such.
    #[test]
    fn an_old_registry_gains_the_move_kind_on_open() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("registry.db");
        {
            let old = Connection::open(&path).unwrap();
            old.execute_batch(&format!(
                "CREATE TABLE models (model_hash TEXT PRIMARY KEY, name TEXT NOT NULL,
                    tenant TEXT NOT NULL, source TEXT, created_at INTEGER NOT NULL);
                 CREATE TABLE model_pointers (tenant TEXT NOT NULL, name TEXT NOT NULL,
                    alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL, PRIMARY KEY (tenant, name, alias));
                 CREATE TABLE model_pointer_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,
                    name TEXT NOT NULL, alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    moved_at INTEGER NOT NULL);
                 INSERT INTO models VALUES ('{HASH_A}', 'enc', 'default', NULL, 1),
                    ('{HASH_B}', 'enc', 'default', NULL, 2);
                 INSERT INTO model_pointers VALUES ('default', 'enc', 'staging', '{HASH_B}', 4);
                 INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at)
                    VALUES ('default', 'enc', 'staging', '{HASH_A}', 3),
                           ('default', 'enc', 'staging', '{HASH_B}', 4);"
            ))
            .unwrap();
        }
        let mut c = open_at(&path).unwrap();
        let kinds: Vec<_> = history_moves(&c, "default", "enc", "staging")
            .unwrap()
            .into_iter()
            .map(|(_, k)| k)
            .collect();
        assert_eq!(
            kinds,
            [
                crate::registry_db::MoveKind::Promote,
                crate::registry_db::MoveKind::Promote
            ]
        );
        assert_eq!(
            rollback(&mut c, "default", "enc", "staging", 5).unwrap(),
            HASH_A
        );
        assert!(rollback(&mut c, "default", "enc", "staging", 6).is_err());
        // Reopening is idempotent.
        drop(c);
        open_at(&path).unwrap();
    }

    #[test]
    fn rollback_without_prior_is_refused() {
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        promote_pass(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap();
        // Only ONE entry in the trail → no prior to roll back to.
        assert!(rollback(&mut c, SHARED_TENANT, "enc", "prod", 20).is_err());
    }

    /// AUDIT REGRESSION (2026-07): governance is a LIBRARY invariant, not a CLI
    /// courtesy. The bare `promote()` used to skip the governed-alias check —
    /// any cookbook binary calling the crate directly could point `@prod` at an
    /// unvetted hash. Now `promote()` itself refuses a governed alias.
    #[test]
    fn bare_promote_refuses_governed_alias_at_the_library_boundary() {
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        let err = promote(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", 10).unwrap_err();
        assert!(
            err.to_string().contains("governed"),
            "bare promote to @prod must cite governance: {err}"
        );
        assert!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .is_none(),
            "the refused promote must not create the pointer"
        );
        // Ungoverned aliases are unaffected.
        promote(&mut c, HASH_A, SHARED_TENANT, "enc", "staging", 11).unwrap();
    }

    #[test]
    fn governed_alias_requires_passing_gate() {
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        let gov = DEFAULT_GOVERNED_ALIASES; // ["prod"]

        // Governed alias + no verdict → refused fail-closed (can't promote @prod
        // without a gate).
        assert!(
            promote_governed(&mut c, HASH_A, SHARED_TENANT, "enc", "prod", gov, None, 10).is_err()
        );
        assert!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .is_none(),
            "a refused governed promote must not create the pointer"
        );
        // Governed alias + NotConfigured → refused.
        assert!(
            promote_governed(
                &mut c,
                HASH_A,
                SHARED_TENANT,
                "enc",
                "prod",
                gov,
                Some(&GateVerdict::NotConfigured),
                11
            )
            .is_err()
        );
        // Governed alias + Fail → refused, error carries the reason.
        let err = promote_governed(
            &mut c,
            HASH_A,
            SHARED_TENANT,
            "enc",
            "prod",
            gov,
            Some(&GateVerdict::Fail("PRD 0.31 < floor 0.42".into())),
            12,
        )
        .unwrap_err();
        assert!(err.to_string().contains("PRD 0.31 < floor 0.42"));
        // Governed alias + Pass → promotes.
        promote_governed(
            &mut c,
            HASH_A,
            SHARED_TENANT,
            "enc",
            "prod",
            gov,
            Some(&GateVerdict::Pass),
            13,
        )
        .unwrap();
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "prod")
                .unwrap()
                .as_deref(),
            Some(HASH_A)
        );
    }

    #[test]
    fn ungoverned_alias_ignores_verdict() {
        // An ungoverned alias (`staging`) promotes regardless of the verdict —
        // byte-identical to plain `promote`, even with a Fail verdict passed in.
        let mut c = db();
        register(&c, HASH_A, "enc", SHARED_TENANT, None, 1).unwrap();
        promote_governed(
            &mut c,
            HASH_A,
            SHARED_TENANT,
            "enc",
            "staging",
            DEFAULT_GOVERNED_ALIASES,
            Some(&GateVerdict::Fail("irrelevant".into())),
            10,
        )
        .unwrap();
        assert_eq!(
            resolve_pointer(&c, SHARED_TENANT, "enc", "staging")
                .unwrap()
                .as_deref(),
            Some(HASH_A)
        );
    }

    #[test]
    fn gate_cmd_parse_and_run() {
        assert_eq!(GateCmd::parse("   "), None);
        let g = GateCmd::parse("python gate.py --candidate {hash}").unwrap();
        assert_eq!(g.program, "python");
        assert_eq!(g.args, vec!["gate.py", "--candidate", "{hash}"]);

        // `true` exits 0 ⇒ Pass; `false` exits 1 ⇒ Fail; a missing binary ⇒ Fail
        // (fail-closed: a gate that can't run never yields Pass).
        let pass = GateCmd {
            program: "true".into(),
            args: vec![],
        };
        assert_eq!(
            run_gate(&pass, HASH_A, "enc", "prod", "chg-1"),
            GateVerdict::Pass
        );
        let fail = GateCmd {
            program: "false".into(),
            args: vec![],
        };
        assert!(matches!(
            run_gate(&fail, HASH_A, "enc", "prod", "chg-1"),
            GateVerdict::Fail(_)
        ));
        let missing = GateCmd {
            program: "blut-no-such-gate-xyz".into(),
            args: vec![],
        };
        assert!(matches!(
            run_gate(&missing, HASH_A, "enc", "prod", "chg-1"),
            GateVerdict::Fail(_)
        ));
    }

    #[test]
    fn parse_model_uri_grammar() {
        assert_eq!(
            parse_model_uri("model://enc-v1@prod"),
            Some(("enc-v1", "prod"))
        );
        assert_eq!(parse_model_uri("model://enc@v7"), Some(("enc", "v7")));
        assert_eq!(parse_model_uri("registry://plan@prod"), None); // wrong scheme
        assert_eq!(parse_model_uri("model://enc"), None); // no @alias
        assert_eq!(parse_model_uri("model://enc@"), None); // empty alias
        assert_eq!(parse_model_uri("model://a b@prod"), None); // unsafe name
        assert_eq!(parse_model_uri("model://enc@pr od"), None); // unsafe alias
    }

    #[test]
    fn a_promote_waits_for_a_concurrent_writer_instead_of_failing() {
        // E2E regression: twelve concurrent `blut model promote` calls on one
        // alias — eleven failed with "promote txn: database is locked",
        // because the connection had no busy timeout.
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("registry.db");
        let mut holder = open_at(&path).unwrap();
        register(&holder, HASH_A, "enc", "default", None, 1).unwrap();
        let mut waiter = open_at(&path).unwrap();
        let tx = holder
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .unwrap();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let promoter = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            promote(&mut waiter, HASH_A, "default", "enc", "staging", 2)
        });
        started_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        tx.commit().unwrap();
        promoter
            .join()
            .unwrap()
            .expect("the second writer waits for the lock and then promotes");
        assert_eq!(
            resolve_pointer(&holder, "default", "enc", "staging")
                .unwrap()
                .as_deref(),
            Some(HASH_A)
        );
    }

    /// What 0.3's `blut model promote … @champion` did: the plain promote
    /// path, with no actor, reason or evidence. The champion it leaves is
    /// external, and the next champion move must start from it.
    #[test]
    fn a_champion_moved_by_the_plain_promote_path_is_external() {
        let mut c = db();
        register(&c, HASH_A, "enc", "default", None, 1).unwrap();
        promote_unchecked(&mut c, HASH_A, "default", "enc", CHAMPION_ALIAS, 2).unwrap();
        let state = current_champion(&c, "default", "enc").unwrap().unwrap();
        assert_eq!(state.model_hash, HASH_A);
        assert!(state.external);
        assert_eq!((state.pins, state.actor), (None, None));
        assert!(state.generation > 0);
        assert_eq!(
            ChampionExpectation::of(current_champion(&c, "default", "enc").unwrap().as_ref()),
            ChampionExpectation::new(Some(HASH_A.into()), None)
        );
        assert!(champion_stack_hashes(&c).unwrap().contains(HASH_A));
    }

    /// Evidence this binary cannot read fails closed: it is never taken for a
    /// champion without pins.
    #[test]
    fn unreadable_champion_evidence_is_an_error() {
        let mut c = db();
        register(&c, HASH_A, "enc", "default", None, 1).unwrap();
        promote_unchecked(&mut c, HASH_A, "default", "enc", CHAMPION_ALIAS, 2).unwrap();
        c.execute(
            "UPDATE model_pointer_history SET evidence = '{\"pins\": 7}'",
            [],
        )
        .unwrap();
        assert!(current_champion(&c, "default", "enc").is_err());
        // The raw trail still reads, so `model history` can show it.
        let rows = history_records(&c, "default", "enc", CHAMPION_ALIAS).unwrap();
        assert_eq!(rows[0].evidence, Some(serde_json::json!({"pins": 7})));
    }

    /// A registry an older binary created, opened read-only: the new reads
    /// see no origins, no claims and no notes, and change nothing.
    #[test]
    fn the_new_reads_work_on_an_old_registry_opened_read_only() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("registry.db");
        {
            let old = Connection::open(&path).unwrap();
            old.execute_batch(&format!(
                "CREATE TABLE models (model_hash TEXT PRIMARY KEY, name TEXT NOT NULL,
                    tenant TEXT NOT NULL, source TEXT, created_at INTEGER NOT NULL);
                 CREATE TABLE model_pointers (tenant TEXT NOT NULL, name TEXT NOT NULL,
                    alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL, PRIMARY KEY (tenant, name, alias));
                 CREATE TABLE model_pointer_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,
                    name TEXT NOT NULL, alias TEXT NOT NULL, model_hash TEXT NOT NULL,
                    moved_at INTEGER NOT NULL, kind TEXT NOT NULL DEFAULT 'promote');
                 INSERT INTO models VALUES ('{HASH_A}', 'enc', 'default', NULL, 1);
                 INSERT INTO model_pointers VALUES ('default', 'enc', 'champion', '{HASH_A}', 4);
                 INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at)
                    VALUES ('default', 'enc', 'champion', '{HASH_A}', 4);"
            ))
            .unwrap();
        }
        let before = std::fs::read(&path).unwrap();
        let c = open_read_only(&path).unwrap().unwrap();
        assert!(origins(&c, HASH_A).unwrap().is_empty());
        assert_eq!(name_owner(&c, "default", "enc").unwrap(), None);
        let rows = history_records(&c, "default", "enc", CHAMPION_ALIAS).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].evidence, None);
        let state = current_champion(&c, "default", "enc").unwrap().unwrap();
        assert!(state.external);
        assert_eq!(
            champion_stack_hashes(&c)
                .unwrap()
                .into_iter()
                .collect::<Vec<_>>(),
            [HASH_A]
        );
        assert_eq!(list_pointers(&c, Some("default"), None).unwrap().len(), 1);
        drop(c);
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn parse_model_path_uri_grammar() {
        assert_eq!(
            parse_model_path_uri("model-path://enc@arm.x.s3"),
            Some(("enc", "arm.x.s3"))
        );
        assert_eq!(parse_model_path_uri("model://enc@prod"), None);
        assert_eq!(parse_model_path_uri("model-path://enc"), None);
        assert_eq!(parse_model_path_uri("model-path://enc@a@b"), None);
    }
}
