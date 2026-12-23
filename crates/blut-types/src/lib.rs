// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! blut-types (ADR 0083) — the wasm32-safe KEYSTONE: pure-serde wire types the
//! engine and its (Rust-end-to-end) web/notify sidecars share. NO tokio,
//! rusqlite, filesystem, or engine dep — a required `cargo check --target
//! wasm32-unknown-unknown -p blut-types` CI job keeps that invariant green.
//!
//! The engine RE-EXPORTS these at their old paths, so moving a type here is
//! zero-churn downstream (ADR 0083 §2).

// `#[derive(Classified)]` names `::blut_types::cloud::Classified`, so the
// derive also works on this crate's own types.
extern crate self as blut_types;

#[macro_use]
mod builder;

pub mod admission;
pub mod cloud;
pub mod cookbook;
pub mod cost;
pub mod envelope;
pub mod experiment;
pub mod gpu;
pub mod history;
pub mod partition;
pub mod queue;
pub mod report;
pub mod sched;
pub mod secrets;
pub mod semantics;
pub mod sla;
pub mod telemetry;
pub mod tenant;
pub mod trace;
pub mod track;
pub mod trust;
