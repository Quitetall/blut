// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The queue view of the web sidecar (#145, P145-ui): `GET /api/queue` and
//! the `/queue` page. Both are read-only; pausing and cancelling stay CLI
//! verbs (`blut pause`, `blut cancel`), which the text form's footer names.
//!
//! - `GET /api/queue` (token-gated like every `/api` read) serves
//!   `blut::queue::snapshot_with` as `QueueSnapshot` JSON (`blut.queue/v1`),
//!   or with `format=text` the frame `blut queue view` prints. `all=true`
//!   adds the last finished jobs and `job=ID` (an id or a unique prefix)
//!   selects one job, as `blut queue status --all --job` do.
//! - The web is an export surface: a job whose tenant is restricted, or whose
//!   tenant marker does not parse, is left out of the response, as from
//!   `GET /api/jobs`, and `job=` never matches one (no such job is a 404, a
//!   prefix of several exportable jobs a 400). Pool usage is aggregate counts
//!   and stays.
//! - `GET /queue` is a static page with no data in it, served like the
//!   dashboard shell with the nav, token box and content security policy
//!   every page shares ([`crate::pages`]). Its script reads the text form
//!   every two seconds with that token.

use std::sync::LazyLock;

use axum::Json;
use axum::extract::Query;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use blut_types::queue::QueueSnapshot;

use crate::pages::{Page, Scripts};
use crate::{err, exportable_job_dir, valid_name};

/// The query of `GET /api/queue`.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct QueueQuery {
    /// Also the last finished jobs.
    all: Option<bool>,
    /// One job: its id or a unique prefix of one.
    job: Option<String>,
    /// `json` (the default) or `text`.
    format: Option<String>,
}

/// The two forms `GET /api/queue` serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Text,
}

/// `GET /api/queue`: this host's queue, read-only.
pub(crate) async fn api_queue(Query(q): Query<QueueQuery>) -> Response {
    // Every parameter is checked before anything is read.
    let format = match q.format.as_deref() {
        None | Some("json") => Format::Json,
        Some("text") => Format::Text,
        Some(_) => return err(StatusCode::BAD_REQUEST, "format is json or text"),
    };
    if let Some(job) = &q.job
        && !valid_name(job)
    {
        return err(StatusCode::BAD_REQUEST, "invalid job id");
    }
    let all = q.all.unwrap_or(false);
    // Reading lists and folds the job directories and the ledger: blocking
    // work.
    let read = tokio::task::spawn_blocking(move || read_exported(all, q.job.as_deref())).await;
    match read {
        Ok(Ok(snap)) => respond(&snap, format),
        Ok(Err(Unread::Job(status, msg))) => err(status, msg),
        Ok(Err(Unread::Engine(e))) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Why [`read_exported`] served nothing.
#[derive(Debug)]
enum Unread {
    /// `job` named no exportable job, or several.
    Job(StatusCode, String),
    /// The engine could not read the queue.
    Engine(blut::error::TrainError),
}

/// The exported snapshot: every job `all` selects, or the one job `job`
/// names, without the jobs the web may not show.
///
/// `job` is matched here, among the exportable jobs only, and the engine is
/// then asked for that exact id. The engine's own matching would see the
/// restricted jobs too, and its error for an ambiguous prefix lists every id
/// that matched.
fn read_exported(all: bool, job: Option<&str>) -> Result<QueueSnapshot, Unread> {
    let mut opts = blut::queue::SnapshotOptions::new().with_all(all);
    if let Some(query) = job {
        opts = opts.with_job(exportable_job(query)?);
    }
    blut::queue::snapshot_with(opts)
        .map(exported)
        .map_err(Unread::Engine)
}

/// The id of the one exportable job that `query` names: its id, or a prefix
/// of exactly one exportable id.
fn exportable_job(query: &str) -> Result<String, Unread> {
    let ids: Vec<String> = blut::jobs::list_jobs()
        .map_err(Unread::Engine)?
        .into_iter()
        .map(|job| job.id)
        .filter(|id| exportable_job_dir(id).is_ok())
        .collect();
    if ids.iter().any(|id| id == query) {
        return Ok(query.to_string());
    }
    let mut matches = ids.into_iter().filter(|id| id.starts_with(query));
    match (matches.next(), matches.next()) {
        (Some(id), None) => Ok(id),
        (None, _) => Err(Unread::Job(StatusCode::NOT_FOUND, "no such job".into())),
        (Some(_), Some(_)) => Err(Unread::Job(
            StatusCode::BAD_REQUEST,
            format!("'{query}' is a prefix of several jobs; give more of the id"),
        )),
    }
}

/// `snap` without the jobs the web may not show (fail-closed: a job whose
/// tenant cannot be read is left out too).
fn exported(mut snap: QueueSnapshot) -> QueueSnapshot {
    snap.jobs
        .retain(|job| exportable_job_dir(&job.job_id).is_ok());
    snap
}

/// The response body of `snap` in `format`.
fn respond(snap: &QueueSnapshot, format: Format) -> Response {
    match format {
        Format::Json => Json(snap).into_response(),
        Format::Text => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            blut::queue::render::frame(snap, None),
        )
            .into_response(),
    }
}

/// `GET /queue`: the page. Static, with no data in it, served with the nav
/// and policy every page shares.
pub(crate) async fn page() -> Response {
    PAGE.respond()
}

static PAGE: LazyLock<Page> = LazyLock::new(|| Page::new(PAGE_TEMPLATE, Scripts::InlineOnly));

/// The queue page. Its script fills the `<pre>` with `textContent`, so
/// nothing in a snapshot is ever parsed as HTML.
const PAGE_TEMPLATE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="referrer" content="no-referrer">
<title>BLUT queue</title>
<style>
/*blut:nav-css*/
body { font-family: monospace; background: #101418; color: #cfd8dc; margin: 0; }
.page { padding: 1em 1.5em; }
header { display: flex; gap: 1em; align-items: center; flex-wrap: wrap; }
h1 { font-size: 1.2em; margin: 0; }
#error { color: #ef9a9a; min-height: 1.2em; }
pre { white-space: pre; overflow-x: auto; }
</style>
</head>
<body>
<!--blut:nav-->
<div class="page">
<header>
  <h1>queue</h1>
  <span>read-only; every 2 s</span>
  <label><input id="all" type="checkbox"> also finished jobs</label>
</header>
<p id="error"></p>
<pre id="queue">reading the queue...</pre>
</div>
<script>
"use strict";
//blut:token-js
const pre = document.getElementById("queue");
const error = document.getElementById("error");
const all = document.getElementById("all");
async function read() {
  const headers = {};
  if (token.value) headers["Authorization"] = "Bearer " + token.value;
  const url = "/api/queue?format=text" + (all.checked ? "&all=true" : "");
  try {
    const res = await fetch(url, { headers: headers, cache: "no-store" });
    const body = await res.text();
    if (res.ok) {
      pre.textContent = body;
      error.textContent = "";
    } else {
      error.textContent = "HTTP " + res.status + " " + body;
    }
  } catch (e) {
    error.textContent = String(e);
  }
}
read();
setInterval(read, 2000);
all.addEventListener("change", read);
token.addEventListener("change", read);
</script>
</body>
</html>
"#;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use axum::body::Body;
    use axum::http::Request;
    use blut_types::admission::QueueClass;
    use blut_types::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode};
    use tower::util::ServiceExt;

    use super::*;

    const SECRET: &str = "queue-viewer-secret";

    /// A router with one viewer token. Every request here is refused or
    /// answered before a snapshot would be read, so no test reads this
    /// host's queue.
    fn router() -> axum::Router {
        let store = blut::rbac::TokenStore::parse(&format!(
            "[[token]]\nid=\"v\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"shared\"\n",
            blut::rbac::hash_token(SECRET)
        ))
        .expect("a valid token store");
        crate::build_router(crate::AppState {
            tokens: Some(Arc::new(store)),
            lineage_path: None,
            cli: PathBuf::from("/bin/false"),
            audit_path: std::env::temp_dir().join("blut-web-queue-test-audit.jsonl"),
            triggers: Arc::new(blut::trigger::TriggerConfig::default()),
        })
    }

    async fn get(uri: &str, token: Option<&str>) -> (StatusCode, String, String) {
        let mut req = Request::get(uri);
        if let Some(token) = token {
            req = req.header("authorization", format!("Bearer {token}"));
        }
        let res = router()
            .oneshot(req.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = res.status();
        let kind = res
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        let body = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, kind, String::from_utf8_lossy(&body).into_owned())
    }

    #[tokio::test]
    async fn the_page_is_served_without_a_token_and_holds_no_data() {
        let (status, kind, body) = get("/queue", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(kind, "text/html; charset=utf-8");
        assert!(body.contains("/api/queue?format=text"), "{body}");
        assert!(body.contains("textContent"), "{body}");
        assert!(
            !body.contains("innerHTML"),
            "the page never parses data as HTML"
        );
    }

    #[tokio::test]
    async fn the_api_needs_a_token_when_a_store_is_configured() {
        let (status, _, _) = get("/api/queue", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = get("/api/queue?format=text", Some("not-a-token")).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn bad_parameters_are_refused_before_anything_is_read() {
        for uri in [
            "/api/queue?format=xml",
            "/api/queue?job=../etc",
            "/api/queue?job=-rf",
        ] {
            let (status, _, body) = get(uri, Some(SECRET)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        }
        let (status, _, _) = get("/api/queue?all=maybe", Some(SECRET)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "all is a boolean");
    }

    /// A fixture snapshot: one job with a held node.
    fn fixture() -> QueueSnapshot {
        let mut node = QueueNode::new(0, "command", NodeQueueState::Held);
        node.label = Some("train".into());
        node.queue_position = Some(1);
        let mut job = QueueJob::new("job-1", QueueClass::Ci, JobQueueState::Queued);
        job.nodes = vec![node];
        QueueSnapshot::empty("box", 1_796_119_200_000).with_job(job)
    }

    #[tokio::test]
    async fn the_response_is_the_snapshot_json_or_its_view_frame() {
        let snap = fixture();
        let res = respond(&snap, Format::Json);
        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        let back: QueueSnapshot = serde_json::from_slice(&body).unwrap();
        assert_eq!(back, snap, "the JSON is the snapshot");

        let res = respond(&snap, Format::Text);
        assert_eq!(
            res.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/plain; charset=utf-8"
        );
        let body = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&body),
            blut::queue::render::frame(&snap, None),
            "the text is the `blut queue view` frame"
        );
    }
}
