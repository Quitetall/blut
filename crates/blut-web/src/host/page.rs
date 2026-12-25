// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `GET /host`: the Computer page itself. Static, with no data in it: its
//! scripts ask `/api/host` for everything they show. A module of its own, so
//! the export boundary's static analysis (crates/blut-web/tests/
//! export_matrix.rs) holds it to reading no store.

use std::sync::LazyLock;

use axum::response::Response;

use crate::pages::{Page, Scripts};

static PAGE: LazyLock<Page> =
    LazyLock::new(|| Page::new(include_str!("page.html"), Scripts::InlineOnly));

/// `GET /host`.
pub async fn page() -> Response {
    PAGE.respond()
}

/// The page's template, for tests that run its scripts.
pub fn template() -> &'static str {
    include_str!("page.html")
}
