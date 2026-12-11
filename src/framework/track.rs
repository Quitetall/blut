// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The built-in tracker's place in a stage: the variables the engine sets for
//! every process, and where the lines a trainer prints go.
//!
//! Both are inert until package EX-track-store fills them in: no line is
//! consumed, and no launch sets a variable.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Takes a stage's output lines, and holds the environment the engine gives its
/// processes.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct MetricSink {
    env: Arc<Vec<(String, String)>>,
    /// Where recorded lines go. `None` records nothing.
    #[allow(dead_code)] // read by EX-track-store
    writer: Option<Arc<TrackWriter>>,
}

/// Writes a job's metric points. Nothing makes one yet.
#[derive(Debug)]
struct TrackWriter;

/// What [`MetricSink::feed_line`] did with a line.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Fed {
    /// Nothing: it is ordinary output.
    Passthrough,
    /// It was recorded.
    Consumed,
    /// It is a status update for the stage to report.
    Status(serde_json::Value),
    /// It is the trainer's own error report.
    Error(serde_json::Value),
}

impl MetricSink {
    /// A sink that sets `env` and records nothing.
    pub(crate) fn with_env(env: Arc<Vec<(String, String)>>) -> Self {
        Self { env, writer: None }
    }

    /// A sink for a stage's unit test: no variables, and nothing is recorded.
    pub fn for_test() -> Self {
        Self::default()
    }

    /// The variables the engine sets for a process of this stage. They are set
    /// last, so nothing a plan declares can replace one.
    pub fn run_env(&self) -> &[(String, String)] {
        &self.env
    }

    /// Offer one whole line of the process's output, without its newline.
    pub fn feed_line(&self, _line: &str) -> Fed {
        Fed::Passthrough
    }
}

/// The last value of each metric the trainer of `job_dir` summed up its run
/// with. Finite numbers only.
#[allow(dead_code)] // read by EX-runrec
pub(crate) fn summary_values(_job_dir: &Path) -> BTreeMap<String, f64> {
    BTreeMap::new()
}
