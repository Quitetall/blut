// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue gc`: remove stale leases and tickets from the host ledger (general runner, #138).

use anyhow::anyhow;

use crate::broker::ledger::GcReport;

/// Arguments of `blut queue gc`.
#[derive(clap::Args, Debug)]
pub(crate) struct GcArgs {
    /// List what would be removed without removing anything.
    #[arg(long)]
    dry_run: bool,
    /// Print what was (or would be) removed as JSON.
    #[arg(long)]
    json: bool,
}

/// Run `blut queue gc`: remove the ledger entries of this boot whose process
/// is gone and whose node has no running unit. Entries of an earlier boot are
/// kept for recovery.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: GcArgs) -> anyhow::Result<()> {
    let report = crate::broker::ledger::gc(args.dry_run).map_err(|e| anyhow!("queue gc: {e}"))?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.queue-gc-result/v1",
            serde_json::json!({ "dry_run": args.dry_run, "report": report }),
        );
    }
    print!("{}", render(&report, args.dry_run));
    Ok(())
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The output of `blut queue gc`.
fn render(report: &GcReport, dry_run: bool) -> String {
    let verb = if dry_run { "would remove" } else { "removed" };
    let mut out = String::new();
    for entry in &report.dead {
        out.push_str(&format!(
            "{verb} {} {} node {} ({})\n",
            entry.kind, entry.job_id, entry.node_idx, entry.stage
        ));
    }
    out.push_str(&format!(
        "{} {}; {} from an earlier boot kept; {} live\n",
        plural(report.dead.len(), "dead entry", "dead entries"),
        if dry_run {
            "would be removed"
        } else {
            "removed"
        },
        plural(report.previous_boot, "entry", "entries"),
        report.live
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::ledger::GcEntry;

    #[test]
    fn dry_run_and_real_shapes() {
        let report = GcReport {
            dead: vec![GcEntry {
                kind: "lease",
                job_id: "job-a".into(),
                node_idx: 2,
                stage: "train".into(),
            }],
            previous_boot: 1,
            live: 3,
        };
        assert_eq!(
            render(&report, true),
            "would remove lease job-a node 2 (train)\n\
             1 dead entry would be removed; 1 entry from an earlier boot kept; 3 live\n"
        );
        assert_eq!(
            render(&GcReport::default(), false),
            "0 dead entries removed; 0 entries from an earlier boot kept; 0 live\n"
        );
    }
}
