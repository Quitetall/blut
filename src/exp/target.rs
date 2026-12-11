// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A script as an experiment's target or as an arm: freezes its code, its
//! environment and its data. Written by package SA-script.

use std::path::Path;

use blut_types::experiment::{
    ArgDelta, ArmSpec, ExperimentSpec, ResolvedArm, ResolvedTarget, SuitePins,
};
use serde_json::Value;

use crate::framework::Registry;

/// Where the code, environment and data ids come from.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Freeze {
    /// Nowhere: the ids are placeholders, for a check that must run nothing.
    Offline,
    /// Snapshots of the project as it is now.
    Snapshot,
    /// The parent's, so only the seed differs. For a replicate.
    Parent,
}

/// What a target is resolved from.
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, Copy)]
pub(crate) struct TargetInput<'a> {
    /// The experiment.
    pub(crate) spec: &'a ExperimentSpec,
    /// The directory of its spec file.
    pub(crate) dir: &'a Path,
    /// The arm. `None` is the experiment's own target.
    pub(crate) arm: Option<&'a ArmSpec>,
    /// What the arm starts from.
    pub(crate) parent: Option<&'a ResolvedArm>,
    /// Where the ids come from.
    pub(crate) freeze: Freeze,
}

/// A resolved target.
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TargetOutput {
    /// What it trains.
    pub(crate) target: ResolvedTarget,
    /// The arguments of the engine stage that runs it
    /// ([`NodeArgs`](blut_types::cookbook::NodeArgs)), as JSON.
    pub(crate) args: Value,
    /// What differs from the parent.
    pub(crate) deltas: Vec<ArgDelta>,
    /// What could not be checked.
    pub(crate) unchecked: Vec<String>,
    /// What a person should know.
    pub(crate) warnings: Vec<String>,
}

/// Resolve `input`. The error lists everything that is wrong.
#[allow(dead_code)] // read by EX-arms
pub(crate) fn resolve(
    _reg: &Registry,
    _input: &TargetInput<'_>,
) -> Result<TargetOutput, Vec<String>> {
    Err(vec!["not implemented (SA-script)".to_string()])
}

/// The inputs other than code and arguments in which `arm` differs from
/// `champion`: data files and package versions.
#[allow(dead_code)] // read by EX-score
pub(crate) fn changed(_arm: &ResolvedArm, _champion: &ResolvedArm) -> Vec<String> {
    Vec::new()
}

/// What makes a comparison on `suite` doubtful, in finished sentences, such as
/// a test file that `arm` was also trained on.
#[allow(dead_code)] // read by EX-score
pub(crate) fn cautions(_arm: &ResolvedArm, _suite: &SuitePins) -> Vec<String> {
    Vec::new()
}
