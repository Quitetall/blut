// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The experiment pages of the web sidecar (EX-web, ADR 0093 v1): six
//! read-only routes under `/api/exp` and the `/exp` page.
//!
//! - `GET /api/exp`, `/api/exp/{exp}`, `/api/exp/{exp}/runs`,
//!   `/api/exp/{exp}/arms/{arm}/curves`, `/api/exp/{exp}/arms/{arm}/scorecard`
//!   and `/api/exp/{exp}/verdicts` are token-gated like every `/api` read.
//!   Each serves the typed export form of its view (docs/EXPORT_BOUNDARY.md
//!   §7.4, `crates/blut-types/src/cloud/experiment.rs`), as JSON or as
//!   HTML drawn from that value ([`crate::Rendered`]). Until those forms
//!   are here, an experiment view has no cloud type, so nothing of it
//!   leaves: each route refuses with the one fixed text (503).
//! - There is no write route: promote, reject and cancel stay `blut exp`
//!   verbs.
//! - `GET /exp?e=<exp>&arm=<arm>` is a static page with no data in it, served
//!   without a token like the dashboard shell. Its script reads the
//!   fragments every 5 s with the bearer token typed into the shared nav
//!   (see [`crate::pages`]), and inserts them. The policy
//!   every page shares lets only its own script and style run.

use std::sync::LazyLock;

use axum::response::Response;

use crate::CloudResponse;
use crate::pages::{Page, Scripts};

/// Every `/api/exp` route: an experiment view's typed form, which the
/// views' builders make; until then, refused.
pub(crate) async fn api() -> Response {
    CloudResponse::refused()
}

// ── the page ────────────────────────────────────────────────────────

/// The page. Static: it names no experiment; its script reads which one from
/// the address. Served with the nav and policy every page shares.
static PAGE: LazyLock<Page> =
    LazyLock::new(|| Page::new(include_str!("exp_page.html"), Scripts::InlineOnly));

/// `GET /exp`: the page, whatever the query.
pub(crate) async fn page() -> Response {
    PAGE.respond()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages::{base64, inline_blocks};
    use sha2::{Digest as _, Sha256};

    #[test]
    fn the_policy_hashes_the_page_s_own_script_and_style() {
        let html = PAGE.html();
        assert_eq!(inline_blocks(html, "script").len(), 1, "one inline script");
        assert_eq!(inline_blocks(html, "style").len(), 1, "one inline style");
        assert!(!html.contains("<script src"), "no other script");
        let script = inline_blocks(html, "script")[0];
        assert!(script.contains("setTimeout(loop, 5000"), "polls every 5 s");
        assert!(
            PAGE.csp().contains(&format!(
                "script-src 'sha256-{}'",
                base64(&Sha256::digest(script.as_bytes()))
            )),
            "{}",
            PAGE.csp()
        );
        assert!(PAGE.csp().starts_with("default-src 'none';"));
        // No inline handler, which the policy would block anyway.
        assert!(!html.contains(" onclick=") && !html.contains(" onload="));
    }
}
