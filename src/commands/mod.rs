// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Generic command nodes (#137, P137): any host command as a plan node, and
//! the command DAG TOML that lowers to a PlanSpec (`dag_file`). Registered
//! into every CLI registry by `register`; a no-op until P137.

pub mod dag_file;

/// Register the command-node stages into `_reg`. No-op until P137.
pub fn register(_reg: &mut crate::framework::Registry) {}
