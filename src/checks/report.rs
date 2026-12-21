// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading a job's check breaches back (ADR 0091: `blut results --checks`).

use super::*;

// ── report (ADR 0091: `blut results --checks`) ────────────────────────

/// One data-quality breach replayed from a run's `status.jsonl` — either a
/// fail-closed BLOCK (a `checks`-domain `StageFailed`) or an advisory WARN (a
/// `StageStep` `checks_breach` that the DAG continued past).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Breach {
    pub node_idx: u32,
    pub stage: String,
    pub code: String,
    /// `"block"` (the node failed, downstream skipped) or `"warn"` (advisory,
    /// the DAG continued).
    pub disposition: String,
    pub detail: String,
}

impl Breach {
    /// The breach category. Codes prefixed `DATA_QUALITY` fold into
    /// `"DataQuality"` — the tag `blut results --checks | grep DataQuality` matches
    /// (ADR 0091 gate); everything else is `"Assertion"`.
    pub fn category(&self) -> &'static str {
        if self.code.starts_with("DATA_QUALITY") {
            "DataQuality"
        } else {
            "Assertion"
        }
    }
}

/// Scan `StageEvent`s for checks breaches: a `StageFailed` in the `checks`
/// domain (fail-closed BLOCK) and a `StageStep` carrying a `checks_breach`
/// payload (advisory WARN). The pure core, shared by the CLI reader and tests.
pub fn scan_breaches(events: impl IntoIterator<Item = StageEvent>) -> Vec<Breach> {
    let mut out = Vec::new();
    for ev in events {
        match ev {
            StageEvent::StageFailed {
                node_idx,
                stage_name,
                failure: Some(f),
                ..
            } if f.domain == DOMAIN => {
                out.push(Breach {
                    node_idx,
                    stage: stage_name,
                    code: f.code,
                    disposition: "block".to_string(),
                    detail: f.message,
                });
            }
            StageEvent::StageStep {
                node_idx,
                stage_name,
                update,
            } => {
                if let Some(b) = update.get("checks_breach") {
                    out.push(Breach {
                        node_idx,
                        stage: stage_name,
                        code: b
                            .get("code")
                            .and_then(|c| c.as_str())
                            .unwrap_or("")
                            .to_string(),
                        disposition: "warn".to_string(),
                        detail: b
                            .get("detail")
                            .and_then(|d| d.as_str())
                            .unwrap_or("")
                            .to_string(),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// Replay a job's `status.jsonl` for its checks breaches (the reader
/// `blut results --checks <job>` uses). Tolerant of unparseable lines, exactly like
/// [`crate::framework::lineage::job_failure`].
pub fn report_job(job: &str) -> anyhow::Result<Vec<Breach>> {
    let id = crate::jobs::resolve_job_id(job).map_err(|e| anyhow::anyhow!("{e}"))?;
    let events = crate::jobs::read_status_lines(&id)?
        .into_iter()
        .filter_map(|l| serde_json::from_str::<StageEvent>(&l).ok());
    Ok(scan_breaches(events))
}

/// Render breaches as a grep-friendly report. Each line leads with the breach
/// CATEGORY (`DataQuality` / `Assertion`) so `blut results --checks | grep
/// DataQuality` finds the data-quality breaches (ADR 0091 gate).
pub fn render_report(breaches: &[Breach]) -> String {
    if breaches.is_empty() {
        return "no checks breaches recorded\n".to_string();
    }
    use std::fmt::Write as _;
    let mut s = String::new();
    for b in breaches {
        let _ = writeln!(
            s,
            "[{}] {} @{} (node {}) {} — {}",
            b.category(),
            b.disposition.to_uppercase(),
            b.stage,
            b.node_idx,
            b.code,
            b.detail
        );
    }
    s
}
