// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Experiments: champion vs challenger (docs/EXPERIMENTS.md).
//!
//! The wire types are in [`blut_types::experiment`] and the statistics in
//! `blut-stats`. This module keeps the records and runs the trials. What every
//! part shares is here already:
//!
//! - [`ledger`]: the file `exp-ledger.jsonl`;
//! - [`ids`]: the content ids of scorecards, verdicts, suites and policies;
//! - [`fingerprint`]: the fingerprint of a config;
//! - [`marker`]: `trial.json` in a job directory.
//!
//! The other modules are written by the packages docs/EXPERIMENTS.md §8 names.
//! They are declared here so that no package edits this file.

pub mod actor;
pub mod fingerprint;
pub mod ids;
pub mod ledger;
pub mod marker;
pub mod retention;

pub mod aliases;
pub mod arms;
pub mod budget;
pub mod champion;
pub mod diagnose;
pub mod diff;
pub mod driver;
pub mod generate;
pub mod items_store;
pub mod parent;
pub mod preflight;
pub mod reconcile;
pub mod render;
pub mod scaffold;
pub mod scorecard;
pub mod script_suite;
pub mod spec;
pub mod stop;
pub mod submit;
pub mod target;
pub mod trial;
pub mod unit;
pub mod verdict;
pub mod view;
