// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Promotion to a governed alias: the gate it must clear first.

use super::*;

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
