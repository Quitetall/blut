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
//!
//! And both share the editor's slots ([`super::editor::slots`]), because
//! what they cost is what the editor's work costs. A request's body is read
//! as bytes in an intake slot, at most [`IMPORT_BODY_LIMIT`] or
//! [`EXPORT_BODY_LIMIT`] of it, and parsed, converted and rendered only in a
//! work slot, on the blocking pool: a `serde_json` value of nested arrays
//! takes about 60 times their text, and a prompt rendered as pretty JSON can
//! be a hundred times its compact size (the render is bounded too,
//! [`convert`]). A request that finds no free slot is refused (503).

use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use super::editor::{parse_body, read_body};
use super::types::{Diagnostic, ExportRequest, ImportRequest, MAX_FILE_BYTES};
use super::{ApiError, GuiState};

pub mod cli;
pub mod client;
pub mod convert;
mod stream;

/// The largest body `POST /api/comfy/import` reads: its request is three
/// short strings.
pub const IMPORT_BODY_LIMIT: usize = 64 * 1024;

/// The largest body `POST /api/comfy/export` reads: a plan the editor holds,
/// which the page sends as it is (a file of at most [`MAX_FILE_BYTES`]), and
/// the request around it.
pub const EXPORT_BODY_LIMIT: usize = MAX_FILE_BYTES + 64 * 1024;

/// `POST /api/comfy/import` ([`super::types::ImportRequest`] →
/// [`super::types::Imported`]): 422 with a diagnostic per problem when the
/// workflow cannot be imported (the first [`convert::MAX_DIAGNOSTICS`], and
/// one that counts the rest).
pub(crate) async fn import(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let body = read_body(&gui, request, IMPORT_BODY_LIMIT).await?;
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let request: ImportRequest = parse_body(&body)?;
        drop(body);
        let imported = import_blocking(&gui, &request)?;
        Ok(Json(imported).into_response())
    })
    .await?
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
/// first [`convert::MAX_DIAGNOSTICS`] and one that counts the rest). The
/// answer is the prompt, at most [`convert::MAX_PROMPT_BYTES`] as compact
/// JSON, and its pretty text, at most [`MAX_FILE_BYTES`] (escaped in the
/// answer to at most twice that); a prompt whose text would be longer is
/// refused.
pub(crate) async fn export(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let body = read_body(&gui, request, EXPORT_BODY_LIMIT).await?;
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let request: ExportRequest = parse_body(&body)?;
        drop(body);
        match convert::export(&request.spec) {
            Ok(exported) => Ok(Json(exported).into_response()),
            Err(problems) => Err(refused(problems)),
        }
    })
    .await?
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
