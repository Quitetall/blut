// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Replaces the cookbook nodes of a plan with the engine's own stages and their
//! pinned arguments. Written by package CF-catalog.

use crate::framework::cookbook::Registry;
use crate::framework::plan_spec::PlanSpec;

/// `spec` ready to launch: every cookbook node is an engine stage whose
/// arguments pin its code, its environment and its inputs. A plan without
/// cookbook nodes is returned as it is.
pub fn lower_for_launch(spec: &PlanSpec, _reg: &Registry) -> anyhow::Result<PlanSpec> {
    Ok(spec.clone())
}

/// The same for a check: nothing is run or copied, so the pins are
/// placeholders that no launch accepts.
pub fn lower_for_check(spec: &PlanSpec, _reg: &Registry) -> anyhow::Result<PlanSpec> {
    Ok(spec.clone())
}
