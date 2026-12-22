// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The plan editor (package gui-editor, docs/GUI.md §3): open, check, edit,
//! save, and the `/plan` page.
//!
//! Seam stubs: every route answers 501 until gui-editor lands, and the page
//! only shows whether the editor is on and the token works. gui-editor owns
//! this directory; add files beside this one as needed.

use std::sync::LazyLock;

use axum::response::{IntoResponse, Response};

use super::ApiError;
use crate::pages::{Page, Scripts};

const PACKAGE: &str = "gui-editor";

/// `GET /api/plan/files`: the workspace's plan, script and workflow files.
pub(crate) async fn list_files() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `GET /api/plan/file?path=`: a file's text, version, kind and, for a
/// PlanSpec, its parse and graph layout.
pub(crate) async fn open_file() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `PUT /api/plan/file`: write JSON text over the version the editor read.
pub(crate) async fn save_file() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `POST /api/plan/apply`: apply graph edits to a plan, writing nothing.
pub(crate) async fn apply() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `POST /api/plan/check`: `<cli> plan check <text> --json`, verbatim.
pub(crate) async fn check() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `GET /api/plan/catalog`: `<cli> catalog export --json`, for the stage
/// palette.
pub(crate) async fn catalog() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// `POST /api/plan/star`: evaluate a `.star` file with `blut-dsl`, out of
/// process, for a read-only view.
pub(crate) async fn star() -> Response {
    ApiError::not_implemented(PACKAGE).into_response()
}

/// The page, served with the nav and policy every page shares.
static PAGE: LazyLock<Page> =
    LazyLock::new(|| Page::new(include_str!("page.html"), Scripts::InlineOnly));

/// `GET /plan`: the editor page. Static and data-free like every page; it
/// is served whether or not the editor is on, and says which.
pub(crate) async fn page() -> Response {
    PAGE.respond()
}
