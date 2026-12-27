// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut node-exec` keeps on its own host when it refuses a node, or
//! withholds its output, because this host's stores do not judge it Open
//! (docs/EXPORT_BOUNDARY.md §4.3).
//!
//! The submitter is told only the reason codes and where to look: the
//! reasons, with the leaf each is about, stay on the host that judged them,
//! in [`REFUSAL_RECORD`] in the node's own job directory there
//! (`<job_id>.n<node_idx>`). `blut export why <job_id>.n<node_idx>` on that
//! host prints them. A job directory holding one is always withheld.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::custody::Verdict;

/// The file in a node's job directory that says why this host refused it.
pub(crate) const REFUSAL_RECORD: &str = "node-exec-refused.json";

/// Its schema.
const SCHEMA: &str = "blut.node-exec-refused/v1";

/// What was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Refused {
    /// The node, before it ran.
    Node,
    /// The node's output (or its events), after it ran.
    Output,
}

/// Why this host refused a node another host sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Refusal {
    /// [`SCHEMA`].
    pub schema: String,
    /// The submitter's job id.
    pub job_id: String,
    /// The node's index in the submitter's plan.
    pub node_idx: u32,
    /// The node's stage.
    pub stage: String,
    /// What was refused.
    pub refused: Refused,
    /// This host's reasons; each pointer is into `args`.
    pub reasons: Vec<crate::custody::Reason>,
    /// The node's args, as the submitter sent them.
    pub args: serde_json::Value,
}

impl Refusal {
    /// The refusal of node `node_idx` of `job_id` (`stage`, `args`) for
    /// `verdict`.
    pub(crate) fn new(
        job_id: &str,
        node_idx: u32,
        stage: &str,
        refused: Refused,
        verdict: &Verdict,
        args: &serde_json::Value,
    ) -> Self {
        Self {
            schema: SCHEMA.to_string(),
            job_id: job_id.to_string(),
            node_idx,
            stage: stage.to_string(),
            refused,
            reasons: verdict.reasons().to_vec(),
            args: args.clone(),
        }
    }

    /// Write it into the node's job directory `dir`.
    pub(crate) fn write_in(&self, dir: &Path) -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        crate::framework::cache::write_atomic(&dir.join(REFUSAL_RECORD), &bytes)
    }

    /// The refusal in the job directory `dir`: `None` when it holds none,
    /// `Some(Err)` when the one it holds cannot be read.
    pub(crate) fn read_in(dir: &Path) -> Option<std::io::Result<Self>> {
        let bytes = match std::fs::read(dir.join(REFUSAL_RECORD)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => return Some(Err(error)),
        };
        Some(
            serde_json::from_slice::<Self>(&bytes)
                .map_err(std::io::Error::other)
                .and_then(|refusal| {
                    if refusal.schema == SCHEMA {
                        Ok(refusal)
                    } else {
                        Err(std::io::Error::other(format!(
                            "unknown schema {}",
                            refusal.schema
                        )))
                    }
                }),
        )
    }
}
