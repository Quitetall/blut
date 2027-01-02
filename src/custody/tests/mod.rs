// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge's tests (docs/EXPORT_BOUNDARY.md §15): a fake
//! [`crate::custody::Authorities`] over a real temporary filesystem.
//!
//! - `world`: the filesystem, the fake stores, and the helpers that judge
//!   text in it;
//! - `engine_fields`: the fields the engine alone reads (node ids, edges,
//!   scheduling metadata) and the same text where a command reads it;
//! - `acceptance`: the conformance corpus, the open controls and the rest of
//!   the package's acceptance tests;
//! - `findings`: one test per finding the resolver closes;
//! - `properties`: the property tests;
//! - `review`: one test per gap the resolver's adversarial review found;
//! - `repair`: the tests of the first repair round (R1);
//! - `repair2`: the tests of the second repair round (R2);
//! - `spec_rows`: the rows of the review of the judge against its spec.

mod acceptance;
mod engine_fields;
mod fake;
mod final_round;
mod findings;
mod fix_resolver;
mod properties;
// R1's one test names files by bytes that are not UTF-8: Unix only.
#[cfg(unix)]
mod repair;
mod repair2;
mod review;
mod spec_rows;
mod world;
