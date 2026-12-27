// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-metrics` binary — reached as `blut metrics` via the ADR 0083
//! external-subcommand dispatch. Tails engine telemetry records and serves an
//! OpenMetrics scrape endpoint; optionally forwards spans to an OTLP collector.
//!
//! This process owns ALL network I/O for telemetry. The engine only writes
//! records to `status.jsonl` (ADR 0034), which is why a slow or dead collector
//! can never back-pressure stage execution.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use blut_metrics::custody::Sweeper;
use blut_metrics::{Pass, Stages, data_dir_from};
use clap::Parser;

// ADR 0097.
#[derive(Parser, Debug)]
#[command(
    name = "blut-metrics",
    about = "BLUT telemetry: an OpenMetrics scrape endpoint and OTLP span forwarder over job status records"
)]
struct Args {
    /// status.jsonl file(s) to tail. Repeatable.
    #[arg(long = "status", required = true)]
    status: Vec<std::path::PathBuf>,
    /// Scrape bind address. Loopback by default — a metrics endpoint is an
    /// export surface and should be opted onto a network deliberately.
    #[arg(long, default_value = "127.0.0.1:9464")]
    bind: std::net::SocketAddr,
    /// Re-read cadence, milliseconds.
    #[arg(long, default_value_t = 1000)]
    interval_ms: u64,
    /// The engine's data directory, which holds the sweep's
    /// `custody-validated.json`. Defaults to `$BLUT_TRAIN_DATA_DIR` (or
    /// `$LAMU_TRAIN_DATA_DIR`), else `<data_local_dir>/blut/train-data`, as
    /// the engine resolves it.
    #[arg(long)]
    data_dir: Option<std::path::PathBuf>,
    /// A stage name the `stage` label may carry. Repeatable; any other stage
    /// label is dropped from the scrape.
    #[arg(long = "stage")]
    stages: Vec<String>,
    /// The `blut` a held job runs `export sweep --quick` with, at most once
    /// per interval.
    #[arg(long, default_value = "blut")]
    cli: std::path::PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let data_dir = args
        .data_dir
        .clone()
        .or_else(|| data_dir_from(&|name| std::env::var_os(name), dirs::data_local_dir()))
        .context("no data directory: name it with --data-dir or $BLUT_TRAIN_DATA_DIR")?;
    let stages = Stages::new(args.stages.clone());
    // The latest pass, judged again at each scrape (EMIT-S6).
    let store = Arc::new(Mutex::new(Pass::default()));

    // Re-read from the top each pass: the store is idempotent for gauges and
    // max-merges counters, so a re-read cannot corrupt a series. Simple and
    // correct beats an offset cursor for a scrape-driven exporter.
    let tail = {
        let store = store.clone();
        let paths = args.status.clone();
        let interval = std::time::Duration::from_millis(args.interval_ms.max(50));
        // A sweep at most once per interval, and at most once a second.
        let mut sweeper = Sweeper::new(
            args.cli.clone(),
            interval.max(std::time::Duration::from_secs(1)),
        );
        if let Err(warning) = sweeper.check() {
            tracing::warn!("{warning}");
        }
        tokio::spawn(async move {
            loop {
                // Only a job JobCustody::of_record admits is scraped, and
                // only its job, stage and metric names (docs/EXPORT_BOUNDARY.md
                // §8, §9). A sweep may block, so the pass runs off the
                // runtime's async threads.
                let fresh = tokio::task::block_in_place(|| {
                    blut_metrics::scrape_pass(&paths, &data_dir, &stages, Some(&mut sweeper))
                });
                if let Ok(mut guard) = store.lock() {
                    *guard = fresh;
                }
                tokio::time::sleep(interval).await;
            }
        })
    };

    let app = blut_metrics::router(store);
    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("bind {}", args.bind))?;
    tracing::info!("blut-metrics serving OpenMetrics on http://{}", args.bind);
    axum::serve(listener, app).await.context("serve")?;
    tail.abort();
    Ok(())
}
