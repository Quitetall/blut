// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Runs one trial to its end: the body of its systemd unit, and of
//! `blut exp submit --foreground`. Written by package EX-driver.

use blut_types::experiment::TrialOutcome;

use crate::framework::Registry;

/// Run the jobs trial `trial_id` of `exp` still needs, record how each ended
/// and reach a verdict when it was the last one.
#[allow(dead_code)] // read by EX-submit
pub(crate) async fn run_trial(
    _reg: &Registry,
    _exp: &str,
    _trial_id: &str,
) -> anyhow::Result<TrialOutcome> {
    anyhow::bail!("not implemented (EX-driver)")
}
