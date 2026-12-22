// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running a plan from the editor (package gui-run, docs/GUI.md §4): the
//! file's checked version is copied to a snapshot in the state dir and run
//! as `<cli> plan run SNAPSHOT --json`, detached, through the same queue,
//! admission and run ledger as a person typing it.
//!
//! Seam stubs: both routes answer 501 until gui-run lands. gui-run owns this
//! directory and `../security.rs`; add files beside this one as needed.

use axum::response::{IntoResponse, Response};

use super::ApiError;

const PACKAGE: &str = "gui-run";

/// `POST /api/plan/run` ([`super::types::RunRequest`] →
/// [`super::types::RunAccepted`]).
pub(crate) async fn start() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `GET /api/plan/runs/{launch}` ([`super::types::RunStatus`]).
pub(crate) async fn status() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}
