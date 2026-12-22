// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut model …`: the ADR-0090 model registry. Moved here from `cli/mod.rs`
//! by package EX-model-cli, which adds `list`, `show` and `--json` on
//! `resolve` and `history`.
//!
//! Text output of `resolve` and `history` is unchanged (GOLD's
//! `model_resolve_history_v1.txt`); the experiment facts (alias class, status,
//! actor, evidence) are only in the JSON and in the new verbs.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Result, anyhow};
use blut_types::experiment::ExpRecord;
use serde::Serialize;

use super::{ModelCommand, now_unix};
use crate::exp::aliases::{self, ModelStatus};
use crate::exp::ledger::{ExpLedger, ExpLedgerRead};
use crate::model_registry::{self as mr, AliasClass, ModelOrigin, MoveRecord};

/// `blut model` — the ADR-0090 model registry, mirroring `blut plan`'s verbs.
/// Sync (no recipe registry needed — a model is an opaque checkpoint hash, not a
/// typechecked PlanSpec). A pointer is `model://<name>@<alias>`.
pub(super) async fn run_model_cmd(cmd: ModelCommand) -> Result<()> {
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
            json,
        } => {
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            mr::register(&conn, &hash, &name, &tenant, source.as_deref(), now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return super::json_out::emit(
                    "blut.model-register-result/v1",
                    serde_json::json!({ "hash": hash, "name": name, "tenant": tenant }),
                );
            }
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
            json,
        } => {
            let (name, alias) = parse(&pointer)?;
            // Governed-alias set: `$BLUT_MODEL_GOVERNED_ALIASES` can only add
            // aliases. The built-in `prod` boundary is never removable.
            let governed = governed_aliases();
            let governed: Vec<&str> = governed.iter().map(String::as_str).collect();
            // Check the alias and the candidate BEFORE running any gate: a
            // governance gate can take minutes (or record an approval), and it
            // used to run in full for a hash that was never registered, or for
            // an alias only `blut exp` may move, then be refused anyway.
            {
                let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
                promote_precheck(&conn, &hash, &tenant, &name, &alias, &governed)?;
            }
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
            if json {
                return super::json_out::emit(
                    "blut.model-promote-result/v1",
                    serde_json::json!({
                        "pointer": format!("model://{name}@{alias}"),
                        "hash": hash,
                        "tenant": tenant,
                    }),
                );
            }
            println!("promoted {hash} → model://{name}@{alias}");
            Ok(())
        }
        ModelCommand::Rollback {
            pointer,
            tenant,
            json,
        } => {
            let (name, alias) = parse(&pointer)?;
            let mut conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            let prev = mr::rollback(&mut conn, &tenant, &name, &alias, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return super::json_out::emit(
                    "blut.model-rollback-result/v1",
                    serde_json::json!({
                        "pointer": format!("model://{name}@{alias}"),
                        "hash": prev,
                        "tenant": tenant,
                    }),
                );
            }
            println!("rolled back model://{name}@{alias} → {prev}");
            Ok(())
        }
        ModelCommand::Resolve {
            pointer,
            tenant,
            json,
        } => {
            let (name, alias) = parse(&pointer)?;
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            match mr::resolve_pointer(&conn, &tenant, &name, &alias).map_err(|e| anyhow!("{e}"))? {
                Some(hash) => resolved(&conn, &tenant, &name, &alias, &hash, json),
                None => Err(anyhow!(
                    "no pointer model://{name}@{alias} (tenant={tenant})"
                )),
            }
        }
        ModelCommand::History {
            pointer,
            tenant,
            json,
        } => {
            let (name, alias) = parse(&pointer)?;
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            if json {
                return history_json(&conn, &tenant, &name, &alias);
            }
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
        ModelCommand::List {
            tenant,
            name,
            experiment,
            json,
        } => {
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            let rows = list_rows(
                &conn,
                &read_ledger()?,
                tenant.as_deref(),
                name.as_deref(),
                experiment.as_deref(),
            )?;
            if json {
                return super::json_out::emit("blut.models/v1", ListOut { pointers: rows });
            }
            if rows.is_empty() {
                println!("no model pointers");
            }
            for line in list_lines(&rows) {
                println!("{line}");
            }
            Ok(())
        }
        ModelCommand::Show {
            model,
            tenant,
            json,
        } => {
            let conn = mr::open().map_err(|e| anyhow!("{e}"))?;
            let hash = if model.starts_with("model://") {
                let (name, alias) = parse(&model)?;
                mr::resolve_pointer(&conn, &tenant, &name, &alias)
                    .map_err(|e| anyhow!("{e}"))?
                    .ok_or_else(|| anyhow!("no pointer model://{name}@{alias} (tenant={tenant})"))?
            } else {
                model
            };
            let shown = show(&conn, &read_ledger()?, &lineage_db_path()?, &hash)?;
            if json {
                return super::json_out::emit("blut.model/v1", &shown);
            }
            for line in show_lines(&shown) {
                println!("{line}");
            }
            Ok(())
        }
    }
}

/// The aliases that need a gate to move, from `$BLUT_MODEL_GOVERNED_ALIASES`
/// ([`crate::exp::actor::governed_aliases`]).
fn governed_aliases() -> Vec<String> {
    let raw = std::env::var("BLUT_MODEL_GOVERNED_ALIASES").ok();
    crate::exp::actor::governed_aliases(raw.as_deref())
}

/// An alias's class as a word: `governed`, `champion`, `arm` or `open`. An
/// alias under `arm.` that is not a valid arm alias is still `arm`: only
/// `blut exp` writes there.
fn class_word(alias: &str, governed: &[String]) -> &'static str {
    let governed: Vec<&str> = governed.iter().map(String::as_str).collect();
    match mr::classify_alias(alias, &governed) {
        Ok(AliasClass::Governed) => "governed",
        Ok(AliasClass::Champion) => "champion",
        Ok(AliasClass::Arm { .. }) | Err(_) => "arm",
        Ok(_) => "open",
    }
}

/// The experiment ledger of this host. A missing file is an empty ledger.
fn read_ledger() -> Result<ExpLedgerRead> {
    let path = crate::paths::exp_ledger_path().map_err(|e| anyhow!("{e}"))?;
    ExpLedger::at(&path)
        .read()
        .map_err(|e| anyhow!("read {}: {e}", path.display()))
}

fn lineage_db_path() -> Result<std::path::PathBuf> {
    Ok(crate::paths::data_dir()
        .map_err(|e| anyhow!("{e}"))?
        .join("lineage.db"))
}

fn status_of(
    conn: &rusqlite::Connection,
    ledger: &ExpLedgerRead,
    hash: &str,
) -> Result<ModelStatus> {
    aliases::model_status(conn, ledger, hash).map_err(|e| anyhow!("{e}"))
}

// ── resolve ─────────────────────────────────────────────────────────

#[derive(Serialize)]
struct ResolveOut<'a> {
    tenant: &'a str,
    name: &'a str,
    alias: &'a str,
    model_hash: &'a str,
    class: &'static str,
    status: String,
}

/// Print a resolved pointer: the hash alone, or with `--json` its class and
/// status. An arm alias at a checkpoint no verdict has judged warns on stderr,
/// so a script that uses it sees that it is unverified.
fn resolved(
    conn: &rusqlite::Connection,
    tenant: &str,
    name: &str,
    alias: &str,
    hash: &str,
    json: bool,
) -> Result<()> {
    let class = class_word(alias, &governed_aliases());
    if !json && class != "arm" {
        println!("{hash}");
        return Ok(());
    }
    let status = match read_ledger().and_then(|ledger| status_of(conn, &ledger, hash)) {
        Ok(status) => status,
        Err(e) if json => return Err(e),
        Err(e) => {
            eprintln!("warning: model://{name}@{alias}: status unknown: {e:#}");
            println!("{hash}");
            return Ok(());
        }
    };
    if class == "arm" && !status.is_verified() {
        eprintln!(
            "warning: model://{name}@{alias} is {status}: no verdict has judged checkpoint {}",
            short(hash)
        );
    }
    if json {
        return super::json_out::emit(
            "blut.model-resolve/v1",
            ResolveOut {
                tenant,
                name,
                alias,
                model_hash: hash,
                class,
                status: status.to_string(),
            },
        );
    }
    println!("{hash}");
    Ok(())
}

// ── history ─────────────────────────────────────────────────────────

#[derive(Serialize)]
struct HistoryOut<'a> {
    tenant: &'a str,
    name: &'a str,
    alias: &'a str,
    moves: Vec<HistoryMove>,
}

/// One trail row in `history --json`.
#[derive(Serialize)]
struct HistoryMove {
    seq: i64,
    at: String,
    at_unix: i64,
    model_hash: String,
    kind: String,
    current: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    actor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence: Option<serde_json::Value>,
}

fn history_json(conn: &rusqlite::Connection, tenant: &str, name: &str, alias: &str) -> Result<()> {
    let records = mr::history_records(conn, tenant, name, alias).map_err(|e| anyhow!("{e}"))?;
    super::json_out::emit(
        "blut.model-history/v1",
        HistoryOut {
            tenant,
            name,
            alias,
            moves: history_moves_json(records),
        },
    )
}

fn history_moves_json(records: Vec<MoveRecord>) -> Vec<HistoryMove> {
    let last = records.len().saturating_sub(1);
    records
        .into_iter()
        .enumerate()
        .map(|(i, r)| HistoryMove {
            seq: r.seq,
            at: utc_timestamp(r.moved_at),
            at_unix: r.moved_at,
            model_hash: r.model_hash,
            kind: r.kind,
            current: i == last,
            actor: r.actor,
            reason: r.reason,
            evidence: r.evidence.as_ref().map(evidence_summary),
        })
        .collect()
}

/// The parts of a trail row's evidence a reader scans: who decided and on
/// which verdict for a champion move (its pins reduced to the suite), the
/// status and job of an arm alias. Evidence of another shape is kept whole.
fn evidence_summary(evidence: &serde_json::Value) -> serde_json::Value {
    let Some(fields) = evidence.as_object() else {
        return evidence.clone();
    };
    let mut out = serde_json::Map::new();
    for key in [
        "experiment",
        "arm",
        "seed",
        "verdict_id",
        "status",
        "job_id",
    ] {
        if let Some(value) = fields.get(key) {
            out.insert(key.to_string(), value.clone());
        }
    }
    for key in ["decision", "decided_by"] {
        if let Some(tag) = fields.get(key).and_then(variant_tag) {
            out.insert(key.to_string(), serde_json::Value::String(tag));
        }
    }
    if let Some(suite) = fields.get("pins").and_then(|p| p.get("suite_hash")) {
        out.insert("suite_hash".to_string(), suite.clone());
    }
    if out.is_empty() {
        return evidence.clone();
    }
    serde_json::Value::Object(out)
}

/// The variant of an externally tagged enum: `"promote"` or
/// `{"reject": {…}}` both name theirs.
fn variant_tag(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(tag) => Some(tag.clone()),
        serde_json::Value::Object(map) if map.len() == 1 => map.keys().next().cloned(),
        _ => None,
    }
}

// ── list ────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct ListOut {
    pointers: Vec<ListRow>,
}

/// One pointer in `model list`.
#[derive(Debug, Serialize)]
struct ListRow {
    tenant: String,
    name: String,
    alias: String,
    model_hash: String,
    updated: String,
    updated_at: i64,
    class: &'static str,
    status: String,
    /// The newest origin: `<experiment>:<arm>.s<seed>`, else `job:<id>`.
    #[serde(skip_serializing_if = "Option::is_none")]
    origin: Option<String>,
    /// The experiment that owns the model name.
    #[serde(skip_serializing_if = "Option::is_none")]
    experiment: Option<String>,
}

fn list_rows(
    conn: &rusqlite::Connection,
    ledger: &ExpLedgerRead,
    tenant: Option<&str>,
    name: Option<&str>,
    experiment: Option<&str>,
) -> Result<Vec<ListRow>> {
    let governed = governed_aliases();
    let pointers = mr::list_pointers(conn, tenant, name).map_err(|e| anyhow!("{e}"))?;
    let mut owners: BTreeMap<(String, String), Option<String>> = BTreeMap::new();
    let mut rows = Vec::new();
    for p in pointers {
        let key = (p.tenant.clone(), p.name.clone());
        let owner = match owners.get(&key) {
            Some(owner) => owner.clone(),
            None => {
                let owner = mr::name_owner(conn, &p.tenant, &p.name).map_err(|e| anyhow!("{e}"))?;
                owners.insert(key, owner.clone());
                owner
            }
        };
        if experiment.is_some() && owner.as_deref() != experiment {
            continue;
        }
        let origins = mr::origins(conn, &p.model_hash).map_err(|e| anyhow!("{e}"))?;
        rows.push(ListRow {
            class: class_word(&p.alias, &governed),
            status: status_of(conn, ledger, &p.model_hash)?.to_string(),
            origin: origins.last().map(origin_label),
            updated: utc_timestamp(p.updated_at),
            updated_at: p.updated_at,
            experiment: owner,
            tenant: p.tenant,
            name: p.name,
            alias: p.alias,
            model_hash: p.model_hash,
        });
    }
    Ok(rows)
}

/// `<experiment>:<arm>.s<seed>` for a trial's checkpoint, else `job:<id>`.
fn origin_label(origin: &ModelOrigin) -> String {
    match (&origin.experiment, &origin.arm, origin.seed) {
        (Some(exp), Some(arm), Some(seed)) => format!("{exp}:{arm}.s{seed}"),
        _ => format!("job:{}", origin.job_id),
    }
}

/// The first 12 characters of a hash.
fn short(hash: &str) -> &str {
    hash.get(..12).unwrap_or(hash)
}

/// The `model list` table: a header, then one row per pointer, columns
/// padded to their widest cell.
fn list_lines(rows: &[ListRow]) -> Vec<String> {
    if rows.is_empty() {
        return Vec::new();
    }
    let header = [
        "NAME", "ALIAS", "HASH", "UPDATED", "CLASS", "STATUS", "ORIGIN",
    ];
    let cells: Vec<[String; 7]> = rows
        .iter()
        .map(|r| {
            let name = if r.tenant == "default" {
                r.name.clone()
            } else {
                format!("{}/{}", r.tenant, r.name)
            };
            [
                name,
                r.alias.clone(),
                short(&r.model_hash).to_string(),
                r.updated.clone(),
                r.class.to_string(),
                r.status.clone(),
                r.origin.clone().unwrap_or_else(|| "-".to_string()),
            ]
        })
        .collect();
    table(&header, &cells)
}

fn table<const N: usize>(header: &[&str; N], cells: &[[String; N]]) -> Vec<String> {
    let mut widths = header.map(str::len);
    for row in cells {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |row: Vec<&str>| {
        row.iter()
            .zip(widths)
            .map(|(cell, w)| format!("{cell:<w$}"))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_string()
    };
    std::iter::once(line(header.to_vec()))
        .chain(
            cells
                .iter()
                .map(|row| line(row.iter().map(String::as_str).collect())),
        )
        .collect()
}

// ── show ────────────────────────────────────────────────────────────

/// `model show`.
#[derive(Debug, Serialize)]
struct ShowOut {
    model_hash: String,
    tenant: String,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    registered_at: i64,
    status: String,
    /// The hash of the checkpoint's model card, when the lineage index can
    /// build one (`blut lineage card`).
    #[serde(skip_serializing_if = "Option::is_none")]
    card_hash: Option<String>,
    pointers: Vec<ShowPointer>,
    origins: Vec<ModelOrigin>,
    verdicts: Vec<VerdictCite>,
}

#[derive(Debug, Serialize)]
struct ShowPointer {
    pointer: String,
    alias: String,
    class: &'static str,
    updated_at: i64,
}

/// A verdict that cites the checkpoint, as the champion it was judged
/// against or through one of the challenger's scorecards.
#[derive(Debug, Serialize)]
struct VerdictCite {
    verdict_id: String,
    experiment: String,
    arm: String,
    /// `champion` or `challenger`.
    role: &'static str,
    decision: String,
    look: u32,
    at_unix: i64,
}

fn show(
    conn: &rusqlite::Connection,
    ledger: &ExpLedgerRead,
    lineage_db: &std::path::Path,
    hash: &str,
) -> Result<ShowOut> {
    let model = mr::get_model(conn, hash)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("no model {hash} in the registry"))?;
    let governed = governed_aliases();
    let pointers = mr::list_pointers(conn, Some(&model.tenant), Some(&model.name))
        .map_err(|e| anyhow!("{e}"))?
        .into_iter()
        .filter(|p| p.model_hash == hash)
        .map(|p| ShowPointer {
            pointer: format!("model://{}@{}", p.name, p.alias),
            class: class_word(&p.alias, &governed),
            alias: p.alias,
            updated_at: p.updated_at,
        })
        .collect();
    let card_hash = match crate::lineage_db::LineageDb::open_read_only_at(lineage_db)
        .map_err(|e| anyhow!("{e}"))?
    {
        Some(db) => {
            // The hash of the card `blut lineage card` exports: the same
            // builder, through the same boundary.
            let mut stores = crate::export::Stores::from_env().map_err(|e| anyhow!("{e}"))?;
            stores.lineage = lineage_db.to_path_buf();
            let boundary =
                crate::export::ExportBoundary::open(&db, &stores).map_err(|e| anyhow!("{e}"))?;
            match boundary.card(hash).map_err(|e| anyhow!("{e}"))? {
                crate::export::Found::Shown(card) => Some(card.card.card_hash),
                _ => None,
            }
        }
        None => None,
    };
    Ok(ShowOut {
        status: status_of(conn, ledger, hash)?.to_string(),
        origins: mr::origins(conn, hash).map_err(|e| anyhow!("{e}"))?,
        verdicts: verdicts_citing(ledger, &model.tenant, hash),
        model_hash: model.model_hash,
        tenant: model.tenant,
        name: model.name,
        source: model.source,
        registered_at: model.created_at,
        card_hash,
        pointers,
    })
}

/// Every verdict of `tenant` that judged `hash`, oldest first.
fn verdicts_citing(ledger: &ExpLedgerRead, tenant: &str, hash: &str) -> Vec<VerdictCite> {
    let scorecards: BTreeSet<&str> = ledger
        .records
        .iter()
        .filter_map(|record| match record {
            ExpRecord::ScorecardRecorded(s)
                if s.tenant == tenant && s.scorecard.subject.model_id() == hash =>
            {
                Some(s.scorecard_id.as_str())
            }
            _ => None,
        })
        .collect();
    ledger
        .records
        .iter()
        .filter_map(|record| match record {
            ExpRecord::VerdictRecorded(v) if v.tenant == tenant => {
                let role = if v.verdict.champion_model_id == hash {
                    "champion"
                } else if v
                    .verdict
                    .challenger_scorecards
                    .iter()
                    .any(|id| scorecards.contains(id.as_str()))
                {
                    "challenger"
                } else {
                    return None;
                };
                let decision = ModelStatus::Verdict(v.verdict.decision.clone()).to_string();
                Some(VerdictCite {
                    verdict_id: v.verdict_id.clone(),
                    experiment: v.experiment.clone(),
                    arm: v.verdict.arm.clone(),
                    role,
                    decision: decision
                        .strip_prefix("verdict:")
                        .unwrap_or(&decision)
                        .to_string(),
                    look: v.verdict.look,
                    at_unix: v.at_unix,
                })
            }
            _ => None,
        })
        .collect()
}

fn show_lines(s: &ShowOut) -> Vec<String> {
    let mut out = vec![
        format!("model       {}", s.model_hash),
        format!("name        {}  (tenant {})", s.name, s.tenant),
        format!("source      {}", s.source.as_deref().unwrap_or("-")),
        format!("registered  {}", utc_timestamp(s.registered_at)),
        format!("status      {}", s.status),
        format!("card_hash   {}", s.card_hash.as_deref().unwrap_or("-")),
        "pointers:".to_string(),
    ];
    if s.pointers.is_empty() {
        out.push("  (none)".to_string());
    }
    for p in &s.pointers {
        out.push(format!("  {}  ({})", p.pointer, p.class));
    }
    out.push("origins:".to_string());
    if s.origins.is_empty() {
        out.push("  (none)".to_string());
    }
    for o in &s.origins {
        let mut line = format!("  job {}", o.job_id);
        if let (Some(exp), Some(arm), Some(seed)) = (&o.experiment, &o.arm, o.seed) {
            line.push_str(&format!("  {exp}:{arm}.s{seed}"));
        }
        if let Some(location) = &o.location {
            match &o.host {
                Some(host) => line.push_str(&format!("  {host}:{location}")),
                None => line.push_str(&format!("  {location}")),
            }
        }
        out.push(line);
    }
    out.push("verdicts:".to_string());
    if s.verdicts.is_empty() {
        out.push("  (none)".to_string());
    }
    for v in &s.verdicts {
        out.push(format!(
            "  {}  {}/{}  {}  {}  look {}",
            v.verdict_id, v.experiment, v.arm, v.role, v.decision, v.look
        ));
    }
    out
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

/// Refuse a promotion that cannot succeed, before any gate runs: an alias
/// only `blut exp` moves (`champion`, `arm.*`), an unregistered hash, or one
/// registered under another tenant or model name.
fn promote_precheck(
    conn: &rusqlite::Connection,
    hash: &str,
    tenant: &str,
    name: &str,
    alias: &str,
    governed: &[&str],
) -> Result<()> {
    let why = match mr::classify_alias(alias, governed) {
        Ok(class) if class.is_reserved() => {
            Some(format!("alias '{alias}' is reserved for experiments"))
        }
        Ok(_) => None,
        Err(e) => Some(e.to_string()),
    };
    if let Some(why) = why {
        return Err(anyhow!(
            "promote refused — {why}; only `blut exp promote|rollback` moves it"
        ));
    }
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
        let check =
            |tenant, name, alias| promote_precheck(&conn, &hash, tenant, name, alias, &["prod"]);
        let err = check("default", "demo", "candidate").unwrap_err();
        assert!(err.to_string().contains("no model"), "{err}");
        crate::model_registry::register(&conn, &hash, "demo", "default", None, 1).unwrap();
        check("default", "demo", "candidate").unwrap();
        check("default", "demo", "prod").unwrap();
        assert!(check("t2", "demo", "candidate").is_err());
        assert!(check("default", "other", "candidate").is_err());
    }

    #[test]
    fn a_reserved_alias_is_refused_before_any_gate() {
        // EX-alias-core follow-up: with `champion` governed, the gate ran
        // before `promote_governed` refused the alias.
        let td = tempfile::tempdir().unwrap();
        let conn = crate::model_registry::open_at(&td.path().join("r.db")).unwrap();
        let hash = "a".repeat(64);
        crate::model_registry::register(&conn, &hash, "demo", "default", None, 1).unwrap();
        for alias in ["champion", "arm.conv", "arm.conv.s7", "arm.Bad Name"] {
            let err = promote_precheck(
                &conn,
                &hash,
                "default",
                "demo",
                alias,
                &["prod", "champion"],
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("`blut exp promote|rollback`"),
                "{alias}: {err}"
            );
        }
    }

    #[test]
    fn evidence_summaries_keep_the_decision_and_drop_the_pins() {
        use serde_json::json;
        let champion = json!({
            "experiment": "digits", "arm": "conv", "seed": 7,
            "verdict_id": "sha256:v", "decision": "promote",
            "pins": {"suite_hash": "sha256:suite", "scorecard_ids": ["a", "b"]},
            "decided_by": {"approved": {"actor": "me", "reason": "win"}},
        });
        assert_eq!(
            super::evidence_summary(&champion),
            json!({
                "experiment": "digits", "arm": "conv", "seed": 7,
                "verdict_id": "sha256:v", "decision": "promote",
                "decided_by": "approved", "suite_hash": "sha256:suite",
            })
        );
        let reject = json!({"experiment": "e", "decision": {"reject": {"reasons": []}},
            "pins": {"suite_hash": "s"}, "decided_by": {"override": {}}});
        assert_eq!(super::evidence_summary(&reject)["decision"], "reject");
        let arm = json!({"status": "unverified", "job_id": "job-1"});
        assert_eq!(super::evidence_summary(&arm), arm);
        assert_eq!(super::evidence_summary(&json!("text")), json!("text"));
    }

    #[test]
    fn the_list_table_pads_columns_and_trims_the_last() {
        let lines = super::table(
            &["NAME", "ALIAS"],
            &[
                ["digits".to_string(), "champion".to_string()],
                ["x".to_string(), "arm.conv".to_string()],
            ],
        );
        assert_eq!(
            lines,
            vec!["NAME    ALIAS", "digits  champion", "x       arm.conv"]
        );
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
