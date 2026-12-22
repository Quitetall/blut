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
//! - The web is an export surface: a job the export boundary withholds is
//!   left out of the response, as from `GET /api/jobs`, and `job=` never
//!   matches one (no such job is a 404, a prefix of several exportable jobs a
//!   400). A node's queue position is its rank among the waiting nodes the
//!   boundary shows, and a queue hold says what is ahead without counting it
//!   (D7). What is left passes the boundary's redaction, which replaces a
//!   withheld job inside a hold's text (`after:<job>`, `waits for job
//!   <job>`) and a restricted project. Pool usage is aggregate capacity and
//!   stays (D7, an owner decision). An engine error is the one fixed refusal
//!   text.
//! - `GET /queue` is a static page with no data in it, served like the
//!   dashboard shell with the nav, token box and content security policy
//!   every page shares ([`crate::pages`]). Its script reads the text form
//!   every two seconds with that token.

use std::sync::LazyLock;

use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use blut_types::queue::QueueSnapshot;

use crate::pages::{Page, Scripts};
use crate::{AppState, err, valid_name};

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
pub(crate) async fn api_queue(
    State(state): State<AppState>,
    Query(q): Query<QueueQuery>,
) -> Response {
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
    let Ok(stores) = crate::stores(&state) else {
        return crate::refused();
    };
    // Reading lists and folds the job directories and the ledger: blocking
    // work.
    let read = tokio::task::spawn_blocking(move || {
        crate::with_boundary(&stores, |b| read_exported(b, all, q.job.as_deref(), format))
    })
    .await;
    match read {
        Ok(Ok(Ok(response))) => response,
        Ok(Ok(Err(Unread::Job(status, msg)))) => err(status, msg),
        _ => crate::refused(),
    }
}

/// Why [`read_exported`] served nothing.
#[derive(Debug)]
enum Unread {
    /// `job` named no exportable job, or several.
    Job(StatusCode, &'static str),
}

/// The exported snapshot in `format`: every job `all` selects, or the one
/// job `job` names, without the jobs the boundary withholds, through its
/// redaction.
///
/// `job` is matched here, among the exportable jobs only, and the engine is
/// then asked for that exact id. The engine's own matching would see the
/// withheld jobs too, and its error for an ambiguous prefix lists every id
/// that matched.
fn read_exported(
    b: &blut::export::ExportBoundary<'_>,
    all: bool,
    job: Option<&str>,
    format: Format,
) -> blut::error::Result<Result<Response, Unread>> {
    let mut opts = blut::queue::SnapshotOptions::new().with_all(all);
    if let Some(query) = job {
        match exportable_job(b, query)? {
            Ok(id) => opts = opts.with_job(id),
            Err(unread) => return Ok(Err(unread)),
        }
    }
    let mut snap = blut::queue::snapshot_with(opts)?;
    let mut kept = Vec::new();
    for job in snap.jobs.drain(..) {
        if b.allows(blut::export::Subject::Job(&job.job_id))? {
            kept.push(job);
        }
    }
    snap.jobs = kept;
    // Positions rank the waiting nodes the boundary shows (D7).
    let ranks = crate::visible_ranks(b)?;
    for job in &mut snap.jobs {
        for node in &mut job.nodes {
            if node.queue_position.is_some() {
                node.queue_position = ranks.get(&(job.job_id.clone(), node.idx)).copied();
            }
        }
    }
    respond(b, &snap, format).map(Ok)
}

/// The id of the one exportable job that `query` names: its id, or a prefix
/// of exactly one exportable id.
fn exportable_job(
    b: &blut::export::ExportBoundary<'_>,
    query: &str,
) -> blut::error::Result<Result<String, Unread>> {
    let mut ids = Vec::new();
    for job in blut::jobs::list_jobs()? {
        if job.id.starts_with(query) && b.allows(blut::export::Subject::Job(&job.id))? {
            ids.push(job.id);
        }
    }
    if ids.iter().any(|id| id == query) {
        return Ok(Ok(query.to_string()));
    }
    let mut matches = ids.into_iter();
    Ok(match (matches.next(), matches.next()) {
        (Some(id), None) => Ok(id),
        (None, _) => Err(Unread::Job(StatusCode::NOT_FOUND, "no such job")),
        (Some(_), Some(_)) => Err(Unread::Job(
            StatusCode::BAD_REQUEST,
            "that is a prefix of several jobs; give more of the id",
        )),
    })
}

/// The response body of `snap` in `format`, through the boundary.
fn respond(
    b: &blut::export::ExportBoundary<'_>,
    snap: &QueueSnapshot,
    format: Format,
) -> blut::error::Result<Response> {
    match format {
        Format::Json => {
            let text = serde_json::to_string(snap)
                .map_err(|e| blut::error::TrainError::other(e.to_string()))?;
            Ok((
                [(header::CONTENT_TYPE, "application/json")],
                b.redact_json_text(&text)?,
            )
                .into_response())
        }
        Format::Text => Ok((
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            b.scrub(&blut::queue::render::frame(snap, None))?,
        )
            .into_response()),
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
        let td = tempfile::tempdir().unwrap();
        let stores = blut::export::Stores::under(td.path());
        let (json, text) = crate::with_boundary(&stores, |b| {
            Ok((
                respond(b, &snap, Format::Json)?,
                respond(b, &snap, Format::Text)?,
            ))
        })
        .unwrap();
        assert_eq!(json.status(), StatusCode::OK);
        let body = axum::body::to_bytes(json.into_body(), 1 << 20)
            .await
            .unwrap();
        let back: QueueSnapshot = serde_json::from_slice(&body).unwrap();
        assert_eq!(back, snap, "the JSON is the snapshot");

        assert_eq!(
            text.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/plain; charset=utf-8"
        );
        let body = axum::body::to_bytes(text.into_body(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&body),
            blut::queue::render::frame(&snap, None),
            "the text is the `blut queue view` frame"
        );
    }
}
