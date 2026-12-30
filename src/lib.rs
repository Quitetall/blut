// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! BLUT — Basically Less Unsound Training (affectionately, Brian Lam's
//! Universal Trainer).
//!
//! A standalone, domain-agnostic Rust framework for orchestrating ML workflows
//! via typed stages, plans, and recipes. Compile-time DAG enforcement
//! via PhantomData on `Plan<Out>` — wrong stage wiring = `cargo build`
//! error, not runtime panic.
//!
//! Public surface:
//!
//!   - [`prelude`] — `use blut::prelude::*;` for the preview surface API.md
//!     lists (traits, plan and executor types, errors, `register_recipe!`).
//!   - `framework::*` — Artifact / Stage / Plan / Executor + cache.
//!   - built-in policy/check/connector stages shared by downstream cookbooks.
//!   - CLI/TUI orchestration seams used by cookbook-owned binaries.
//!
//! Domain training stages (materialize, train, convert, register, evaluate)
//! and their recipes live in downstream cookbook crates.
//!
//! The library has no upward dependency on any host application;
//! integration with an outer tool is via the CLI driver's stdio
//! contract.

// Production code is unsafe-free EXCEPT one narrow place: mmap
// in framework::artifact::hash_file_mmap. Tests also use unsafe
// std::env::set_var for hermetic env injection. The combination:
// deny by default (so audit grep stays easy), allow per-call-site
// with #[allow(unsafe_code)] + SAFETY comment, plus tests get
// blanket allow.
#![cfg_attr(not(test), deny(unsafe_code))]

pub mod artifacts;
pub mod auto_tune;
pub mod backends;
pub mod broker;
pub mod cancel_origin;
pub mod catalog;
pub mod checks;
pub mod cli;
/// Cloud compute queue (ADR 0082 / 0067 T3.1) — the P2P data plane over an
/// object store. Gated behind the `cloud` feature (which implies `p2p`).
#[cfg(feature = "cloud")]
pub mod cloud;
pub mod commands;
pub mod config;
pub mod connectors;
pub mod containment;
pub mod cookbooks;
pub mod cost;
mod cron_schedule;
pub mod dataset_registry;
pub mod dataset_sources;
pub mod datasets_db;
pub mod error;
pub mod exp;
pub mod experiment_registry;
pub mod framework;
pub(crate) mod fslock;
pub mod host_identity;
pub(crate) mod host_setup;
pub mod hpo;
mod human_duration;
pub(crate) mod job_retention;
pub mod jobs;
pub(crate) mod jsonl_ledger;
pub mod lineage_db;
pub mod lineage_report;
pub mod model_registry;
/// P2P distributed compute — trust model, encryption, task dispatch.
/// Gated behind the `p2p` feature.
#[cfg(feature = "p2p")]
pub mod p2p;

pub mod paths;
pub mod pause;
pub mod policy;
pub mod prelude;
pub mod protocol;
pub mod python_kill;
pub mod queue;
/// Highly-available scheduler state via embedded Raft (ADR 0106) — leader
/// election plus replicated dispatch decisions, so losing the coordinator
/// mid-DAG cannot lose the in-flight table or re-dispatch running work.
/// Gated behind the `raft` feature (which implies `p2p`).
#[cfg(feature = "raft")]
pub mod raft;
pub mod rbac;
pub mod recipes;
pub mod registry;
pub mod registry_args;
pub mod registry_db;
pub(crate) mod run_facts;
pub mod run_ledger;
pub(crate) mod run_record;
pub mod runs;
pub mod schedule;
pub mod scheduler_lock;
pub(crate) mod secret_names;
pub mod secrets;
pub mod sensor;
pub mod sensord;
pub mod sla;
pub(crate) mod snapshot;
pub mod spec;
pub(crate) mod ssh;
pub mod tenant;
pub mod trigger;
pub mod trust;
// The interactive ratatui cockpit moved to the `crates/blut-tui` SIDECAR
// (ADR 0083 M2). The engine keeps only the seams: `cli::TuiHook` (attach an
// in-process cockpit) and `framework::CookbookTui` (a cookbook's bespoke TUI).

// ENGINE CARVE (v1.0): the generic-LLM cookbook — concrete `ingredients`,
// the `backend` trait + concrete backends (`backends::{lamu,hf_trainer}`),
// `convert`, and `conversations` — moved to the `blut-backends` crate.
// `backends` here keeps ONLY the abstract `TrainingBackend` trait (the
// intended public backend-identity seam). The engine RETAINS `spec` /
// `protocol` / `python_kill` because the framework's job-persistence
// layer (`jobs.rs`) reads the on-disk `TrainSpec` / `StatusUpdate`
// schema and uses the subprocess-group lifecycle primitives.

/// Process-wide lock for tests that mutate environment variables.
/// Multiple test modules touch `LAMU_TRAIN_*` env vars; without a
/// shared mutex parallel test execution races on the global env.
#[cfg(test)]
pub(crate) static TEST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Bound for a test's "this must finish" wait. It is a hang guard, not a
/// latency assertion: generous enough that a debug build on a saturated host
/// still finishes, so tripping it means a real hang. A test that asserts
/// promptness keeps its own, tighter bound.
/// Whether a read-only (0o555) directory refuses a new file here. Root, or a
/// process with `CAP_DAC_OVERRIDE`, writes into it anyway, so a test that
/// forces a write failure that way cannot set up its failure and returns
/// early when this is false.
#[cfg(all(test, unix))]
pub(crate) fn read_only_dirs_are_enforced() -> bool {
    use std::os::unix::fs::PermissionsExt;
    let Ok(dir) = tempfile::tempdir() else {
        return true;
    };
    let ro = dir.path().join("ro");
    if std::fs::create_dir(&ro).is_err()
        || std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).is_err()
    {
        return true;
    }
    let refused = std::fs::write(ro.join("probe"), b"").is_err();
    let _ = std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755));
    refused
}

#[cfg(test)]
pub(crate) const TEST_HANG_GUARD: std::time::Duration = std::time::Duration::from_secs(60);

pub use error::TrainError;
