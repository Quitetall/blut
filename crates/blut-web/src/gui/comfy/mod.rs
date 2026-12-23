// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! ComfyUI (package gui-comfy, docs/GUI.md §5): import a workflow (UI or
//! API format) as a PlanSpec, export a PlanSpec as an API-format prompt or
//! refuse naming what cannot be expressed, and delegate a prompt to a
//! ComfyUI server as the contained stage `comfy.prompt`
//! (`blut-web comfy run`).
//!
//! - [`convert`]: the conversions, with no I/O.
//! - [`client`]: the ComfyUI client, used only by `blut-web comfy run` and
//!   `object-info`. The routes here never call ComfyUI, so the web server
//!   opens no request to an address a client chose.
//! - [`cli`]: the `blut-web comfy` commands.
//! - `stream`: the server's JSON read as it is parsed, never built as a
//!   value, for the client and `object-info`.
//! - The `comfy` manifest cookbook (`crates/blut-web/cookbooks/comfy`)
//!   declares the stage, whose program is `blut-web comfy run`.
//!
//! Both routes read and write nothing but the workspace files they are
//! named, through [`super::workspace::Workspace`]: an import returns the plan
//! and the editor saves it through its own route.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use super::types::{Diagnostic, ExportRequest, ImportRequest};
use super::{ApiError, GuiState};

pub mod cli;
pub mod client;
pub mod convert;
mod stream;

/// `POST /api/comfy/import` ([`super::types::ImportRequest`] →
/// [`super::types::Imported`]): 422 with a diagnostic per problem when the
/// workflow cannot be imported (the first [`convert::MAX_DIAGNOSTICS`], and
/// one that counts the rest).
pub(crate) async fn import(
    State(gui): State<Arc<GuiState>>,
    body: Result<Json<ImportRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(rejection) => return bad_body(&rejection),
    };
    // Small files, but file system calls: off the async workers.
    let answer = tokio::task::spawn_blocking(move || import_blocking(&gui, &request)).await;
    match answer {
        Ok(Ok(imported)) => Json(imported).into_response(),
        Ok(Err(error)) => error.into_response(),
        Err(e) => {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, format!("import: {e}")).into_response()
        }
    }
}

fn import_blocking(
    gui: &GuiState,
    request: &ImportRequest,
) -> Result<super::types::Imported, ApiError> {
    let (bytes, _) = gui.workspace.read(&request.path)?;
    let info = match &request.object_info {
        None => None,
        Some(path) => {
            let (bytes, _) = gui.workspace.read(path)?;
            let info = convert::ObjectInfo::parse(&bytes).map_err(|why| {
                refused(
                    Diagnostic::error(format!("{path}: {why}"))
                        .at_field("object_info")
                        .into(),
                )
            })?;
            Some(info)
        }
    };
    convert::import(
        &request.path,
        &bytes,
        info.as_ref(),
        request.server.as_deref(),
    )
    .map_err(refused)
}

/// `POST /api/comfy/export` ([`super::types::ExportRequest`] →
/// [`super::types::Exported`], or 422 with a diagnostic per refusal, the
/// first [`convert::MAX_DIAGNOSTICS`] and one that counts the rest).
pub(crate) async fn export(body: Result<Json<ExportRequest>, JsonRejection>) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(rejection) => return bad_body(&rejection),
    };
    match convert::export(&request.spec) {
        Ok(exported) => Json(exported).into_response(),
        Err(problems) => refused(problems).into_response(),
    }
}

/// 422, counting every problem and listing the first ones (a body bounded
/// however many there are).
fn refused(problems: convert::Diagnostics) -> ApiError {
    let n = problems.total();
    ApiError::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        format!(
            "refused: {n} problem{} (see diagnostics)",
            if n == 1 { "" } else { "s" }
        ),
    )
    .with_diagnostics(problems.into_vec())
}

/// A body that is not the request's JSON, answered like every GUI error,
/// with axum's message cut ([`super::types::bounded`]): it holds serde's,
/// which quotes a string it did not expect in full, up to 7 times its
/// length.
fn bad_body(rejection: &JsonRejection) -> Response {
    ApiError::new(rejection.status(), super::types::bounded(rejection)).into_response()
}
