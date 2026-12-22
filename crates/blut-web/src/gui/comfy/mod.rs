// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! ComfyUI (package gui-comfy, docs/GUI.md §5): import a workflow (UI or
//! API format) as a PlanSpec, export a PlanSpec as an API-format prompt or
//! refuse naming what cannot be expressed, and delegate a prompt to a
//! ComfyUI server as the contained stage `comfy.prompt`
//! (`blut-web comfy run`).
//!
//! Seam stubs: both routes answer 501 and every `blut-web comfy` command
//! exits 2 until gui-comfy lands. gui-comfy owns this directory and
//! `crates/blut-web/cookbooks/comfy/`; add files beside this one as needed.

use axum::response::{IntoResponse, Response};

use super::ApiError;

pub mod cli;

const PACKAGE: &str = "gui-comfy";

/// `POST /api/comfy/import` ([`super::types::ImportRequest`] →
/// [`super::types::Imported`]).
pub(crate) async fn import() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `POST /api/comfy/export` ([`super::types::ExportRequest`] →
/// [`super::types::Exported`], or 422 with a diagnostic per refusal).
pub(crate) async fn export() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}
