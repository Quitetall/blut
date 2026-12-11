// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A suite that is a scoring function in the project. Written by package
//! SA-score.

use std::path::Path;

use blut_types::cookbook::SmokeSpec;
use blut_types::experiment::{EvalSubject, ExperimentSpec, SuitePins};
use serde_json::Value;

use crate::framework::Registry;

/// Freeze the suite of `spec`, whose spec file is in `dir`.
#[allow(dead_code)] // read by EX-spec
pub(crate) fn pins(
    _reg: &Registry,
    _spec: &ExperimentSpec,
    _dir: &Path,
) -> anyhow::Result<SuitePins> {
    anyhow::bail!("not implemented (SA-score)")
}

/// The arguments of the node that scores `subject` with the frozen suite
/// `pins` ([`NodeArgs`](blut_types::cookbook::NodeArgs)), as JSON.
#[allow(dead_code)] // read by EX-trial
pub(crate) fn eval_args(
    _spec: &ExperimentSpec,
    _pins: &SuitePins,
    _subject: &EvalSubject,
    _smoke: Option<&SmokeSpec>,
) -> anyhow::Result<Value> {
    anyhow::bail!("not implemented (SA-score)")
}

/// The text of the scoring helper this binary holds, when `sha256` is its
/// digest. `None` means another build made the plan.
#[allow(dead_code)] // read by SA-node
pub(crate) fn helper_source(_sha256: &str) -> Option<&'static str> {
    None
}
