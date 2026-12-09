// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue pools`: the configured pools and their use (general runner, #138).

use anyhow::anyhow;
use blut_types::queue::PoolUsage;

/// Arguments of `blut queue pools`.
#[derive(clap::Args, Debug)]
pub(crate) struct PoolsArgs {
    /// Print the pools as JSON.
    #[arg(long)]
    json: bool,
}

/// Run `blut queue pools`: every `[pools.<name>]` of `broker.toml` with the
/// slots live ledger leases hold and the legacy `heavy` slots held outside
/// the ledger.
pub(crate) async fn run(_reg: &crate::framework::Registry, args: PoolsArgs) -> anyhow::Result<()> {
    let pools = crate::broker::ledger::pool_usage().map_err(|e| anyhow!("queue pools: {e}"))?;
    print!("{}", render(&pools, args.json)?);
    Ok(())
}

/// The output of `blut queue pools`.
fn render(pools: &[PoolUsage], json: bool) -> anyhow::Result<String> {
    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(pools)?));
    }
    if pools.is_empty() {
        return Ok("no pools configured ([pools.<name>] in broker.toml)\n".to_string());
    }
    let width = pools
        .iter()
        .map(|p| p.name.len())
        .max()
        .unwrap_or(0)
        .max("POOL".len());
    let mut out = format!(
        "{:<width$}  {:>5}  {:>4}  {:>6}  {:>4}\n",
        "POOL", "SLOTS", "USED", "LEGACY", "FREE"
    );
    for pool in pools {
        let free = pool
            .capacity
            .saturating_sub(pool.used)
            .saturating_sub(pool.legacy_used);
        out.push_str(&format!(
            "{:<width$}  {:>5}  {:>4}  {:>6}  {:>4}\n",
            pool.name, pool.capacity, pool.used, pool.legacy_used, free
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_json_shapes() {
        let mut disk = PoolUsage::new("4tb", 2);
        disk.legacy_used = 2;
        let mut licence = PoolUsage::new("licence", 3);
        licence.used = 1;
        let pools = [disk, licence];
        assert_eq!(
            render(&pools, false).unwrap(),
            "POOL     SLOTS  USED  LEGACY  FREE\n\
             4tb          2     0       2     0\n\
             licence      3     1       0     2\n"
        );
        let json: serde_json::Value = serde_json::from_str(&render(&pools, true).unwrap()).unwrap();
        assert_eq!(
            json,
            serde_json::json!([
                {"name": "4tb", "capacity": 2, "used": 0, "legacy_used": 2},
                {"name": "licence", "capacity": 3, "used": 1, "legacy_used": 0}
            ])
        );
        assert_eq!(render(&[], true).unwrap(), "[]\n");
        assert!(
            render(&[], false)
                .unwrap()
                .starts_with("no pools configured")
        );
    }
}
