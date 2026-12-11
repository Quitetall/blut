// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cookbooks from a manifest, format v0.1: a folder with a
//! `blut-cookbook.toml` that says how to run its programs (docs/EXPERIMENTS.md,
//! D15 to D20).
//!
//! A cookbook depends on nothing of BLUT, and BLUT loads none of its code. Its
//! nodes are data: a plan that names one is lowered to the engine's own stages
//! `node` and `node_gpu` ([`crate::commands::node`]), which start the program as
//! a command node does. Cookbooks that are compiled in use the
//! [`Cookbook`](crate::framework::cookbook::Cookbook) trait instead.
//!
//! [`install::read_installed`] works; the rest is written by the packages
//! CF-manifest and CF-catalog.

pub mod argv;
pub mod check;
pub mod install;
pub mod lower;
pub mod manifest;
pub mod schema;
