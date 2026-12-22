// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cache`: show, prune and count hits in the shared stage cache.

use super::*;

/// The `cache prune` cap in GiB: `--max-gb`, else `$BLUT_CACHE_MAX_GB` (or
/// `$LAMU_CACHE_MAX_GB`; `env` is the variable that was set and its value),
/// else 50. A negative or non-finite cap is refused: cast to bytes it was 0,
/// so `--max-gb=-1` or `--max-gb NaN` deleted the whole shared cache and then
/// reported the cap it had been given. An unparseable variable is refused
/// too, instead of quietly meaning 50.
pub(super) fn resolve_prune_cap_gb(
    flag: Option<f64>,
    env: Option<(String, std::ffi::OsString)>,
) -> Result<f64> {
    let (cap, source) = match (flag, env) {
        (Some(cap), _) => (cap, "--max-gb".to_string()),
        (None, Some((name, raw))) => {
            let text = raw.to_str().unwrap_or("").trim().to_string();
            let cap = text.parse::<f64>().map_err(|_| {
                anyhow!(
                    "{name}={raw:?} is not a number of GiB; set it to e.g. 50, \
                     or unset it for the 50 GiB default"
                )
            })?;
            (cap, name)
        }
        (None, None) => (50.0, String::new()),
    };
    if !cap.is_finite() || cap < 0.0 {
        return Err(anyhow!(
            "{source} {cap} is not a usable cache cap: give a size in GiB, 0 or more \
             (0 empties the cache)"
        ));
    }
    Ok(cap)
}

/// A byte count in the largest binary unit that keeps it at or above 1.
/// `cache prune` printed "pruned 0.00 GiB" after deleting a whole small cache.
pub(super) fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// How long `blut cache prune` keeps a code snapshot that nothing uses.
pub(super) const CODE_SNAPSHOT_MAX_AGE: std::time::Duration =
    std::time::Duration::from_secs(30 * 24 * 3600);

pub(super) fn run_cache_cmd(cmd: CacheCommand) -> Result<()> {
    use crate::framework::CacheHandle;
    let global = CacheHandle::default_global_path()
        .ok_or_else(|| anyhow!("could not determine global cache path"))?;
    match cmd {
        CacheCommand::Show { json: true } => {
            let size = if global.exists() {
                Some(dir_size_bytes(&global)?)
            } else {
                None
            };
            json_out::emit(
                "blut.cache/v1",
                json_out::without_nulls(serde_json::json!({
                    "path": global,
                    "exists": size.is_some(),
                    "size_bytes": size,
                })),
            )
        }
        CacheCommand::Show { json: false } => {
            println!("global cache: {}", global.display());
            if !global.exists() {
                println!("(not created yet)");
                return Ok(());
            }
            let size = dir_size_bytes(&global)?;
            println!("size: {}", human_bytes(size));
            Ok(())
        }
        CacheCommand::Prune {
            max_gb,
            checkpoint_max_age_hours,
            json,
        } => {
            // Resolution order: --max-gb flag → $BLUT_CACHE_MAX_GB (or
            // $LAMU_CACHE_MAX_GB) → 50 GiB default.
            let cap_gb =
                resolve_prune_cap_gb(max_gb, crate::paths::env_source("BLUT_CACHE_MAX_GB"))?;
            let cap_bytes = (cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
            let protected = crate::exp::retention::protected_content_ids()
                .context("find the checkpoints experiments still need")?;
            let snapshots = crate::exp::retention::protected_snapshot_ids()
                .context("find the code snapshots experiments still need")?;
            let report =
                crate::framework::cache::lru_prune_protected(&global, cap_bytes, &protected)
                    .with_context(|| format!("lru_prune {}", global.display()))?;
            if !json {
                println!(
                    "pruned {} from {} (cap {cap_gb:.2} GiB)",
                    human_bytes(report.freed_bytes),
                    global.display(),
                );
            }
            if !json && !report.cap_met && report.kept_protected > 0 {
                println!(
                    "kept {} protected checkpoints ({}); cap not met",
                    report.kept_protected,
                    human_bytes(report.kept_protected_bytes),
                );
            }
            let freed =
                crate::snapshot::code::prune_unprotected(&snapshots, CODE_SNAPSHOT_MAX_AGE)?;
            if freed > 0 && !json {
                println!("removed {} of unused code snapshots", human_bytes(freed));
            }
            let root =
                crate::framework::stage_checkpoint::checkpoints_root_for_jobs(&paths::jobs_dir()?);
            let slots = crate::framework::stage_checkpoint::collect_slots(
                &root,
                std::time::Duration::from_secs(checkpoint_max_age_hours.saturating_mul(3600)),
            )
            .with_context(|| format!("collect checkpoint slots under {}", root.display()))?;
            if json {
                return json_out::emit(
                    "blut.cache-prune-result/v1",
                    serde_json::json!({
                        "cache": global,
                        "cap_gb": cap_gb,
                        "freed_bytes": report.freed_bytes,
                        "cap_met": report.cap_met,
                        "kept_protected": report.kept_protected,
                        "kept_protected_bytes": report.kept_protected_bytes,
                        "code_snapshot_bytes_freed": freed,
                        "checkpoints": {
                            "root": root,
                            "removed": slots.removed.len(),
                            "bytes_freed": slots.bytes_freed,
                            "kept_in_use": slots.kept_locked.len(),
                            "kept_live": slots.kept_live.len(),
                            "kept_recent": slots.kept_recent.len(),
                        },
                    }),
                );
            }
            println!(
                "checkpoint slots: removed {} ({}) from {}; kept {} in use, {} with a live \
                 trainer, {} used in the last {checkpoint_max_age_hours} h",
                slots.removed.len(),
                human_bytes(slots.bytes_freed),
                root.display(),
                slots.kept_locked.len(),
                slots.kept_live.len(),
                slots.kept_recent.len(),
            );
            Ok(())
        }
        CacheCommand::Stats { id, json } => {
            let stats = crate::framework::lineage::cache_stats(&id).map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit("blut.cache-stats/v1", &stats)?;
                return Ok(());
            }
            let (th, tm) = stats.totals();
            println!(
                "{:<32} {:>6} {:>6} {:>7}",
                "ingredient", "hits", "miss", "hit%"
            );
            for (stage, (h, m)) in &stats.per_stage {
                let pct = if h + m == 0 {
                    0.0
                } else {
                    *h as f64 * 100.0 / (*h + *m) as f64
                };
                println!("{stage:<32} {h:>6} {m:>6} {pct:>6.1}%");
            }
            let tpct = if th + tm == 0 {
                0.0
            } else {
                th as f64 * 100.0 / (th + tm) as f64
            };
            println!("{:<32} {th:>6} {tm:>6} {tpct:>6.1}%", "TOTAL");
            Ok(())
        }
    }
}

/// Iterative dir-size walk with a bounded depth limit. Replaces
/// the prior recursive impl per Brian's Programming Bible Rule 19
/// (bound or eliminate recursion). The cache root has shallow
/// structure (`<cache_root>/<hex>/output.bin`); depth 16 is two
/// orders of magnitude beyond what any sane cache layout produces.
/// Anything deeper is corruption or a symlink loop and gets
/// surfaced as an error rather than stack-overflowed.
pub(super) fn dir_size_bytes(path: &std::path::Path) -> Result<u64> {
    const MAX_DEPTH: u32 = 16;
    let mut total: u64 = 0;
    let mut stack: Vec<(std::path::PathBuf, u32)> = vec![(path.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        debug_assert!(depth <= MAX_DEPTH, "dir_size_bytes depth invariant");
        if depth > MAX_DEPTH {
            return Err(anyhow!(
                "dir_size_bytes: depth {depth} exceeds MAX_DEPTH {MAX_DEPTH} at {}",
                dir.display()
            ));
        }
        for entry in
            std::fs::read_dir(&dir).with_context(|| format!("read_dir {}", dir.display()))?
        {
            let entry = entry?;
            let m = entry.metadata()?;
            if m.is_dir() {
                stack.push((entry.path(), depth + 1));
            } else {
                total = total.saturating_add(m.len());
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod cache_prune_cap_tests {
    use super::resolve_prune_cap_gb;

    /// `--max-gb=-1` and `--max-gb NaN` cast to a 0-byte cap and emptied the
    /// whole shared cache.
    #[test]
    fn a_negative_or_non_finite_cap_is_refused() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let err = resolve_prune_cap_gb(Some(bad), None).expect_err("must refuse");
            assert!(err.to_string().contains("--max-gb"), "{err}");
        }
        assert_eq!(resolve_prune_cap_gb(Some(0.0), None).unwrap(), 0.0);
        assert_eq!(resolve_prune_cap_gb(Some(12.5), None).unwrap(), 12.5);
    }

    /// A garbage `$BLUT_CACHE_MAX_GB` quietly meant 50 GiB; the flag still
    /// wins over the variable, and no setting at all is the 50 GiB default.
    #[test]
    fn the_env_cap_is_validated_and_the_flag_wins() {
        let var = |name: &str, v: &str| Some((name.to_string(), std::ffi::OsString::from(v)));
        let err =
            resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", "fifty")).expect_err("must refuse");
        assert!(err.to_string().contains("BLUT_CACHE_MAX_GB"), "{err}");
        let err =
            resolve_prune_cap_gb(None, var("LAMU_CACHE_MAX_GB", "fifty")).expect_err("must refuse");
        assert!(err.to_string().contains("LAMU_CACHE_MAX_GB"), "{err}");
        assert!(resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", "-3")).is_err());
        assert_eq!(
            resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", " 7 ")).unwrap(),
            7.0
        );
        assert_eq!(
            resolve_prune_cap_gb(Some(1.0), var("BLUT_CACHE_MAX_GB", "fifty")).unwrap(),
            1.0
        );
        assert_eq!(resolve_prune_cap_gb(None, None).unwrap(), 50.0);
    }
}
