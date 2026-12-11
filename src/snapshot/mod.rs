// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Snapshots of a project: its code is copied, its environment and its data are
//! identified (docs/EXPERIMENTS.md, D18). Written by package SA-snapshot.
//!
//! The store is a directory of its own, never part of the stage cache: the
//! cache can write through to a remote tier, and source code must not leave the
//! machine.

pub(crate) mod code;
pub(crate) mod data;
pub(crate) mod env;
pub(crate) mod script;

/// The directory of the snapshot store.
#[allow(dead_code)] // read by SA-snapshot
pub(crate) fn store_root() -> crate::error::Result<std::path::PathBuf> {
    crate::paths::code_store_dir()
}
