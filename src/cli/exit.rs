// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Process exit codes for CLI errors (general runner; docs/GENERAL_RUNNER.md).
//!
//! An error carries its exit code as a [`CliExit`] somewhere in its chain.
//! [`run`](super::run) exits with that code after every drop has run; every
//! other error keeps exit code 1. Codes in use: 2 for a usage error, 75
//! (`EX_TEMPFAIL`) for a node the host did not admit within `--wait`.

use std::fmt;

/// Exit code of a usage error (bad flags or arguments).
pub const EXIT_USAGE: i32 = 2;
/// Exit code of a run whose node the host did not admit within `--wait`.
pub const EXIT_NOT_ADMITTED: i32 = 75;

/// An error that sets the process exit code. Display and Debug are the inner
/// error's, so messages are unchanged.
pub struct CliExit {
    code: i32,
    source: anyhow::Error,
}

impl CliExit {
    /// Attach exit code `code` to `err`.
    pub fn wrap(code: i32, err: anyhow::Error) -> anyhow::Error {
        anyhow::Error::new(CliExit { code, source: err })
    }

    /// An error with message `msg` and exit code `code`. Returns the
    /// `anyhow::Error` callers propagate, not a bare `CliExit`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(code: i32, msg: impl fmt::Display) -> anyhow::Error {
        Self::wrap(code, anyhow::anyhow!("{msg}"))
    }

    /// The exit code.
    pub fn code(&self) -> i32 {
        self.code
    }

    /// The error it wraps. [`source`](std::error::Error::source) skips it,
    /// so a walk of the chain does not see that error itself.
    pub(crate) fn inner(&self) -> &anyhow::Error {
        &self.source
    }
}

impl fmt::Display for CliExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.source, f)
    }
}

impl fmt::Debug for CliExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.source, f)
    }
}

impl std::error::Error for CliExit {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.source()
    }
}

/// The exit code `err` asks for: the first [`CliExit`] in its chain, else 1.
pub fn exit_code_of(err: &anyhow::Error) -> i32 {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<CliExit>())
        .map_or(1, CliExit::code)
}

/// The [`CliExit`] in `err`'s chain, if any.
pub(crate) fn cli_exit_in(err: &anyhow::Error) -> Option<i32> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<CliExit>())
        .map(CliExit::code)
}

/// A plan-run error: exit code 75 when a node was not admitted by the host.
pub(crate) fn plan_exit(err: anyhow::Error) -> anyhow::Error {
    let not_admitted = err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<crate::framework::PlanError>(),
            Some(crate::framework::PlanError::NotAdmitted { .. })
        )
    });
    if not_admitted && cli_exit_in(&err).is_none() {
        CliExit::wrap(EXIT_NOT_ADMITTED, err)
    } else {
        err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_errors_exit_1_and_wrapped_ones_their_code() {
        assert_eq!(exit_code_of(&anyhow::anyhow!("boom")), 1);
        let wrapped = CliExit::wrap(75, anyhow::anyhow!("held"));
        assert_eq!(exit_code_of(&wrapped), 75);
        assert_eq!(wrapped.to_string(), "held", "the message is unchanged");
        let deeper = wrapped.context("plan run");
        assert_eq!(exit_code_of(&deeper), 75, "found anywhere in the chain");
        assert_eq!(exit_code_of(&CliExit::new(2, "bad flag")), 2);
    }

    #[test]
    fn not_admitted_plan_errors_exit_75() {
        let held = anyhow::Error::from(crate::framework::PlanError::NotAdmitted {
            node_idx: 1,
            stage: "s".into(),
            waited: std::time::Duration::from_secs(0),
            holds: Vec::new(),
        })
        .context("execute plan");
        assert_eq!(exit_code_of(&plan_exit(held)), EXIT_NOT_ADMITTED);
        let other = plan_exit(anyhow::anyhow!("stage failed"));
        assert_eq!(exit_code_of(&other), 1);
    }
}
