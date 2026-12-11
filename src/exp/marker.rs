// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `<job>/trial.json`: which trial a job belongs to.

use std::path::Path;

use blut_types::experiment::{TRIAL_MARKER_SCHEMA, TrialMarker};

use crate::error::{Result, TrainError};

/// The marker's file name in a job directory.
pub const TRIAL_MARKER_FILE: &str = "trial.json";

/// Write the marker of the job at `job_dir`, atomically: a reader sees the
/// whole file or none.
pub fn write_trial_marker(job_dir: &Path, marker: &TrialMarker) -> Result<()> {
    let path = job_dir.join(TRIAL_MARKER_FILE);
    let body = serde_json::to_vec_pretty(marker)
        .map_err(|e| TrainError::other(format!("encode {TRIAL_MARKER_FILE}: {e}")))?;
    crate::framework::cache::write_atomic(&path, &body)
        .map_err(|source| TrainError::Io { path, source })
}

/// The marker of the job at `job_dir`. `None` for a job that belongs to no
/// trial; an unreadable one, or one of another schema, is an error.
pub fn read_trial_marker(job_dir: &Path) -> Result<Option<TrialMarker>> {
    let path = job_dir.join(TRIAL_MARKER_FILE);
    let body = match std::fs::read(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let marker: TrialMarker = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("parse {}: {e}", path.display())))?;
    if marker.schema != TRIAL_MARKER_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', not {TRIAL_MARKER_SCHEMA}",
            path.display(),
            marker.schema
        )));
    }
    Ok(Some(marker))
}
