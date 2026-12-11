// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Checks an arm before its first trial: static checks, then a short run that
//! goes through the normal queue. It never records a score. Written by package
//! SA-preflight.

use blut_types::experiment::{PreflightOutcome, PreflightRecord, ResolvedArm, SuitePins};

use super::ledger::ExpLedgerRead;
use crate::framework::Registry;

/// How long the smoke run waits for a GPU.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms, EX-driver
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuWait {
    /// So many seconds, then the preflight is skipped.
    Secs(u64),
    /// Until there is one.
    Unlimited,
    /// Not at all: the checks run and the smoke run does not.
    NoGpu,
}

/// An arm as it was submitted. With it, nothing is read from the project: the
/// files there may hold the next idea.
#[allow(dead_code)] // read by EX-driver
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FrozenArm {
    /// The arm.
    pub(crate) resolved: ResolvedArm,
    /// The suite its trials are scored with.
    pub(crate) suite_pins: Option<SuitePins>,
}

/// How to run a preflight.
#[allow(dead_code)] // read by EX-arms, EX-driver
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreflightRequest {
    /// How long to wait for a GPU.
    pub(crate) wait: GpuWait,
    /// Run it although a pass is on record.
    pub(crate) force: bool,
    /// Running time of the smoke run, instead of the experiment's.
    pub(crate) run_secs: Option<u32>,
    /// The submitted arm, instead of the files on disk.
    pub(crate) frozen: Option<FrozenArm>,
}

/// Check `arm` of `exp` and record what was found.
#[allow(dead_code)] // read by EX-arms, EX-driver, EX-submit
pub(crate) async fn run(
    _reg: &Registry,
    _exp: &str,
    arm: &str,
    _req: PreflightRequest,
) -> anyhow::Result<PreflightRecord> {
    let outcome = PreflightOutcome::Skipped {
        reason: "not implemented (SA-preflight)".to_string(),
    };
    let host = crate::host_identity::hostname();
    Ok(PreflightRecord::new(arm, "", "", host, outcome))
}

/// The newest preflight on record for a config, a suite and a host.
#[allow(dead_code)] // read by EX-driver, EX-submit
pub(crate) fn latest<'a>(
    _read: &'a ExpLedgerRead,
    _exp: &str,
    _fingerprint: &str,
    _suite_hash: &str,
    _host: &str,
) -> Option<&'a PreflightRecord> {
    None
}
