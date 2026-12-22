// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue footprint`: the recorded per-stage resource footprints.

use super::*;

pub(crate) fn run_footprint_cmd(cmd: FootprintCommand) -> Result<()> {
    let store = crate::broker::FootprintStore::load();
    let path = crate::config::footprint_store_path();
    match cmd {
        FootprintCommand::List { json } => {
            let entries = store.entries_snapshot();
            if json {
                // {key: {ram_gb, source, n_samples}} — greppable for tooling.
                let obj: serde_json::Map<String, serde_json::Value> = entries
                    .into_iter()
                    .map(|(k, e)| {
                        (
                            k,
                            serde_json::json!({
                                "ram_gb": e.ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                                "source": format!("{:?}", e.source),
                                "n_samples": e.n_samples,
                            }),
                        )
                    })
                    .collect();
                json_out::emit(
                    "blut.footprints/v1",
                    serde_json::json!({ "path": path, "footprints": obj }),
                )?;
                return Ok(());
            }
            println!("footprint store: {}", path.display());
            if entries.is_empty() {
                println!("(empty)");
                return Ok(());
            }
            println!("{:<40} {:>8}  {:<13} n", "key", "ram", "source");
            for (k, e) in entries {
                println!(
                    "{:<40} {:>6.1}G  {:<13} {}",
                    k,
                    e.ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    format!("{:?}", e.source),
                    e.n_samples
                );
            }
            Ok(())
        }
        FootprintCommand::Forget { key, recipe, json } => {
            let mut store = store;
            let forgot = |n: usize| {
                json_out::emit(
                    "blut.footprint-forget-result/v1",
                    serde_json::json!({ "forgot": n }),
                )
            };
            match (key, recipe) {
                (Some(_), Some(_)) => Err(anyhow!("pass EITHER a <key> OR --recipe, not both")),
                (Some(k), None) => {
                    let removed = store.forget(&k)?;
                    if json {
                        return forgot(usize::from(removed));
                    }
                    if removed {
                        println!("forgot calibration entry: {k}");
                    } else {
                        println!("no entry for key: {k} (nothing to forget)");
                    }
                    Ok(())
                }
                (None, Some(r)) => {
                    let n = store.forget_recipe(&r)?;
                    if json {
                        return forgot(n);
                    }
                    println!(
                        "forgot {n} calibration entr{} for recipe '{r}'",
                        if n == 1 { "y" } else { "ies" }
                    );
                    Ok(())
                }
                (None, None) => Err(anyhow!("specify a <key> or --recipe <name> to forget")),
            }
        }
    }
}
