// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The experiment pages of the web sidecar (EX-web, ADR 0093 v1): six
//! read-only routes under `/api/exp` and the `/exp` page.
//!
//! - `GET /api/exp`, `/api/exp/{exp}`, `/api/exp/{exp}/runs`,
//!   `/api/exp/{exp}/arms/{arm}/curves`, `/api/exp/{exp}/arms/{arm}/scorecard`
//!   and `/api/exp/{exp}/verdicts` are token-gated like every `/api` read.
//!   Each serves what `blut::exp::view` returns: `format=json` (the default)
//!   its JSON form, `format=html` a fragment from [`crate::exp_render`].
//!   `tenant=T` keeps one tenant; `metric=M` picks one curve metric.
//! - Each reads through `view::*` with [`ViewOptions::export`] on a blocking
//!   thread. The web is an export surface: an experiment whose tenant is
//!   restricted or does not parse reads as absent, so it gets the same 404 as
//!   an experiment that does not exist, and the list leaves it out. A
//!   `tenant=` that is restricted or does not parse is that 404 too.
//! - Experiment and arm names must pass `is_valid_exp_name`, else 400. There
//!   is no write route: promote, reject and cancel stay `blut exp` verbs.
//! - `GET /exp?e=<exp>&arm=<arm>` is a static page with no data in it, served
//!   without a token like the dashboard shell. Its script reads the
//!   fragments every 5 s with the bearer token typed into the shared nav
//!   (see [`crate::pages`]), and inserts them. The policy
//!   every page shares lets only its own script and style run.

use std::sync::LazyLock;

use crate::pages::{Page, Scripts};
use crate::{err, exp_render};
use axum::Json;
use axum::extract::{Path as AxPath, Query};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use blut::exp::view::{self, Sources, ViewOptions};
use blut_types::experiment::is_valid_exp_name;
use serde::Serialize;

/// The 404 of an experiment the web does not show.
const NO_EXPERIMENT: &str = "no such experiment";
/// The 404 of an experiment or arm the web does not show: one text for both,
/// so a hidden experiment's arm reads like an absent one.
const NO_ARM: &str = "no such experiment or arm";
/// The longest `metric=` accepted.
const MAX_METRIC_LEN: usize = 256;

/// A fragment is never a page: nothing in it runs if it is opened directly.
const FRAGMENT_CSP: &str = "default-src 'none'; frame-ancestors 'none'; sandbox";

/// The query of every `/api/exp` route.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct ViewQuery {
    /// `json` (the default) or `html`.
    format: Option<String>,
    /// Only this tenant's experiments.
    tenant: Option<String>,
}

/// The query of the curves route.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct CurvesQuery {
    format: Option<String>,
    tenant: Option<String>,
    /// One metric; else the experiment's display curves, else every metric.
    metric: Option<String>,
}

/// The two forms every route serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Html,
}

fn format_of(raw: Option<&str>) -> Result<Format, Box<Response>> {
    match raw {
        None | Some("json") => Ok(Format::Json),
        Some("html") => Ok(Format::Html),
        Some(_) => Err(Box::new(err(
            StatusCode::BAD_REQUEST,
            "format is json or html",
        ))),
    }
}

/// The view options of a request: an export, of one tenant when `tenant` is
/// given. `None`: the tenant is restricted or does not parse, so nothing of
/// it is shown.
fn options_of(tenant: Option<&str>) -> Option<ViewOptions> {
    match tenant {
        None => Some(ViewOptions::export()),
        Some(raw) => blut::tenant::Tenant::parse(raw)
            .filter(|t| !t.is_restricted())
            .map(|t| ViewOptions::export().for_tenant(t.to_string())),
    }
}

/// Check a route's names, then its format and tenant, before anything is
/// read: a bad name or format is a 400, a tenant the web does not show is
/// `absent`'s 404.
fn checked(
    names: &[&str],
    format: Option<&str>,
    tenant: Option<&str>,
    absent: &str,
) -> Result<(Format, ViewOptions), Box<Response>> {
    if !names.iter().all(|name| is_valid_exp_name(name)) {
        return Err(Box::new(err(
            StatusCode::BAD_REQUEST,
            "invalid experiment or arm name",
        )));
    }
    let format = format_of(format)?;
    let opts = options_of(tenant).ok_or_else(|| Box::new(err(StatusCode::NOT_FOUND, absent)))?;
    Ok((format, opts))
}

/// Run `read` over this host's stores on a blocking thread: the views read
/// the ledger, the host queue, the lineage index and the registry.
async fn read<T, F>(read: F) -> Result<T, Box<Response>>
where
    F: FnOnce(&Sources) -> blut::error::Result<T> + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(move || Sources::from_env().and_then(|src| read(&src))).await
    {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(Box::new(err(StatusCode::INTERNAL_SERVER_ERROR, e))),
        Err(e) => Err(Box::new(err(StatusCode::INTERNAL_SERVER_ERROR, e))),
    }
}

/// `value`'s JSON form.
fn json<T: Serialize>(value: &T) -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Json(value)).into_response()
}

/// An HTML fragment.
fn fragment(html: String) -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::CONTENT_SECURITY_POLICY, FRAGMENT_CSP),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        html,
    )
        .into_response()
}

/// `value` as JSON, or as the fragment `html` makes of it.
fn respond<T: Serialize>(value: &T, format: Format, html: impl FnOnce(&T) -> String) -> Response {
    match format {
        Format::Json => json(value),
        Format::Html => fragment(html(value)),
    }
}

/// `GET /api/exp`: every experiment the web shows.
pub(crate) async fn api_list(Query(q): Query<ViewQuery>) -> Response {
    let (format, opts) = match checked(&[], q.format.as_deref(), q.tenant.as_deref(), NO_EXPERIMENT)
    {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    match read(move |src| view::list(src, &opts)).await {
        Ok(list) => respond(&list, format, exp_render::list_html),
        Err(response) => *response,
    }
}

/// `GET /api/exp/{exp}`: the board (`blut exp board --json`).
pub(crate) async fn api_board(AxPath(exp): AxPath<String>, Query(q): Query<ViewQuery>) -> Response {
    let (format, opts) = match checked(
        &[&exp],
        q.format.as_deref(),
        q.tenant.as_deref(),
        NO_EXPERIMENT,
    ) {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    match read(move |src| view::board(src, &exp, &opts)).await {
        Ok(Some(board)) => respond(&board, format, exp_render::board_html),
        Ok(None) => err(StatusCode::NOT_FOUND, NO_EXPERIMENT),
        Err(response) => *response,
    }
}

/// `GET /api/exp/{exp}/runs`: the board's arms and their trials.
pub(crate) async fn api_runs(AxPath(exp): AxPath<String>, Query(q): Query<ViewQuery>) -> Response {
    let (format, opts) = match checked(
        &[&exp],
        q.format.as_deref(),
        q.tenant.as_deref(),
        NO_EXPERIMENT,
    ) {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    match read(move |src| view::board(src, &exp, &opts)).await {
        Ok(Some(board)) => match format {
            Format::Json => json(&board.arms),
            Format::Html => fragment(exp_render::runs_html(&board)),
        },
        Ok(None) => err(StatusCode::NOT_FOUND, NO_EXPERIMENT),
        Err(response) => *response,
    }
}

/// `GET /api/exp/{exp}/arms/{arm}/curves`: the arm's training curves beside
/// the champion arm's.
pub(crate) async fn api_curves(
    AxPath((exp, arm)): AxPath<(String, String)>,
    Query(q): Query<CurvesQuery>,
) -> Response {
    let (format, opts) = match checked(
        &[&exp, &arm],
        q.format.as_deref(),
        q.tenant.as_deref(),
        NO_ARM,
    ) {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    if let Some(metric) = &q.metric
        && (metric.is_empty()
            || metric.len() > MAX_METRIC_LEN
            || metric.chars().any(char::is_control))
    {
        return err(StatusCode::BAD_REQUEST, "invalid metric name");
    }
    let metric = q.metric;
    match read(move |src| view::curves(src, &exp, &arm, metric.as_deref(), &opts)).await {
        Ok(Some(curves)) => respond(&curves, format, exp_render::curves_html),
        Ok(None) => err(StatusCode::NOT_FOUND, NO_ARM),
        Err(response) => *response,
    }
}

/// `GET /api/exp/{exp}/arms/{arm}/scorecard`: the arm's scorecard beside
/// the champion's.
pub(crate) async fn api_scorecard(
    AxPath((exp, arm)): AxPath<(String, String)>,
    Query(q): Query<ViewQuery>,
) -> Response {
    let (format, opts) = match checked(
        &[&exp, &arm],
        q.format.as_deref(),
        q.tenant.as_deref(),
        NO_ARM,
    ) {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    match read(move |src| view::scorecard_diff(src, &exp, &arm, &opts)).await {
        Ok(Some(diff)) => respond(&diff, format, exp_render::scorecard_html),
        Ok(None) => err(StatusCode::NOT_FOUND, NO_ARM),
        Err(response) => *response,
    }
}

/// `GET /api/exp/{exp}/verdicts`: every verdict and champion move.
pub(crate) async fn api_verdicts(
    AxPath(exp): AxPath<String>,
    Query(q): Query<ViewQuery>,
) -> Response {
    let (format, opts) = match checked(
        &[&exp],
        q.format.as_deref(),
        q.tenant.as_deref(),
        NO_EXPERIMENT,
    ) {
        Ok(checked) => checked,
        Err(response) => return *response,
    };
    match read(move |src| view::verdicts(src, &exp, &opts)).await {
        Ok(Some(history)) => respond(&history, format, exp_render::verdicts_html),
        Ok(None) => err(StatusCode::NOT_FOUND, NO_EXPERIMENT),
        Err(response) => *response,
    }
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

    #[test]
    fn formats_and_tenants_are_checked_before_anything_is_read() {
        assert_eq!(format_of(None).unwrap(), Format::Json);
        assert_eq!(format_of(Some("html")).unwrap(), Format::Html);
        assert!(format_of(Some("xml")).is_err());
        assert!(options_of(None).unwrap().export);
        let lab = options_of(Some("lab")).unwrap();
        assert!(lab.export);
        assert_eq!(lab.for_tenant.as_deref(), Some("lab"));
        for hidden in ["clinical/icu", "Restricted", "bad/ten/ant", "../x"] {
            assert!(options_of(Some(hidden)).is_none(), "{hidden:?}");
        }
        let default = options_of(Some("")).unwrap();
        assert_eq!(default.for_tenant.as_deref(), Some("default"));
        let bad = checked(&["ok", "a b"], None, None, NO_ARM).unwrap_err();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        let hidden = checked(&["ok"], None, Some("clinical/icu"), NO_EXPERIMENT).unwrap_err();
        assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    }
}
