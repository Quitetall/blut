// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The queue view of the web sidecar (#145, P145-ui): `GET /api/queue` and
//! the `/queue` page. Both are read-only; pausing and cancelling stay CLI
//! verbs (`blut pause`, `blut cancel`), which the text form's footer names.
//!
//! - `GET /api/queue` (token-gated like every `/api` read) serves the host
//!   queue as [`QueueCloud`] (docs/EXPORT_BOUNDARY.md §8), drawn from the
//!   rows of `blut::queue::snapshot_with` the boundary admits, or with
//!   `format=text` a frame drawn from that value. `all=true` adds the last
//!   finished jobs and `job=ID` (an id or a unique prefix) selects one job,
//!   as `blut queue status --all --job` do. The finished jobs are the last
//!   ones admitted (`blut::queue::snapshot_admitted`): a withheld job takes
//!   no place among them.
//! - A job the boundary withholds is not in it, and `job=` never matches
//!   one (no such job is a 404, a prefix of several admitted jobs a 400). A
//!   hold leaves typed, never as its rule or reason text, with a reading
//!   and a limit only when they are a sensor's of this host (a capacity or
//!   presence cap sums every live lease, its limit beside the jobs shown
//!   counts the withheld ones' use, and a `host` hold is another host's); a
//!   dependency names the job it waits for only when that job is admitted.
//!   A node's position is its rank among the waiting nodes shown, and a
//!   pool's `used` counts the slots granted to the running nodes of the
//!   jobs shown (O6); its capacity does not leave (R2.7). Nothing
//!   counts what was left out, and no estimate leaves (it is drawn from
//!   every live job and every past run). An engine error is the one fixed
//!   refusal.
//! - `GET /queue` is a static page with no data in it, served like the
//!   dashboard shell with the nav, token box and content security policy
//!   every page shares ([`crate::pages`]). Its script reads the text form
//!   every two seconds with that token.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use blut::export::token::{self, Open};
use blut::export::{Admissible, ExportBoundary, Subject};
use blut_types::admission::{HoldKind, HoldReason};
use blut_types::cloud::queue::{
    CloudHold, CloudJob, CloudNode, CloudPool, GrantRow, HoldRow, JobRow, NodeRow, Pools,
    QueueCloud, Resources,
};
use blut_types::cloud::{Admitted, Agg, Label, Template};
use blut_types::queue::{NodeQueueState, QueueJob, QueueNode};

use crate::pages::{Page, Scripts};
use crate::{AppState, CloudResponse, Rendered, valid_name};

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

/// The rule prefix of a dependency hold (`after:<job>`, the engine's
/// `broker::after::AFTER_RULE`).
const AFTER_RULE: &str = "after:";

const NO_SUCH_JOB: Template = blut_types::template!("no such job");

/// `GET /api/queue`: this host's queue, read-only.
pub(crate) async fn api_queue(
    State(state): State<AppState>,
    query: Result<Query<QueueQuery>, QueryRejection>,
) -> Response {
    // Every parameter is checked before anything is read.
    let Ok(Query(q)) = query else {
        return CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("invalid query"),
        );
    };
    let text = match q.format.as_deref() {
        None | Some("json") => false,
        Some("text") => true,
        Some(_) => {
            return CloudResponse::error(
                StatusCode::BAD_REQUEST,
                blut_types::template!("format is json or text"),
            );
        }
    };
    if let Some(job) = &q.job
        && !valid_name(job)
    {
        return CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("invalid job id"),
        );
    }
    let all = q.all.unwrap_or(false);
    // Reading lists and folds the job directories and the ledger: blocking
    // work, on the boundary's thread.
    let read = crate::on_boundary(&state, move |_, b| {
        Ok(match read_cloud(b, all, q.job.as_deref())? {
            Ok(cloud) if text => match Rendered::text(&cloud, frame) {
                Ok(rendered) => CloudResponse::rendered(rendered),
                Err(_) => CloudResponse::refused(),
            },
            Ok(cloud) => CloudResponse::json(&cloud),
            Err(answer) => answer,
        })
    })
    .await;
    read.unwrap_or_else(|refused| refused)
}

/// A job of the snapshot: admitted for itself.
struct QJob(QueueJob);

impl JobRow for QJob {
    fn job(&self) -> &QueueJob {
        &self.0
    }
}

impl Admissible for QJob {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(&self.0.job_id)]
    }
}

/// A node, a hold, a grant or a place in the waiting order: admitted for
/// its job.
struct Of<T> {
    job: String,
    row: T,
}

impl<T> Admissible for Of<T> {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(&self.job)]
    }
}

impl NodeRow for Of<QueueNode> {
    fn node(&self) -> &QueueNode {
        &self.row
    }
}

impl HoldRow for Of<HoldReason> {
    fn hold(&self) -> &HoldReason {
        &self.row
    }
}

impl GrantRow for Of<u32> {
    fn slots(&self) -> u32 {
        self.row
    }
}

/// The queue as an export shows it: every job `all` selects, or the one
/// admitted job `job` names, each admitted, or the answer that `job` names
/// none or several.
///
/// `job` is matched here, among the admitted jobs only, and the engine is
/// then asked for that exact id. The engine's own matching would see the
/// withheld jobs too, and its error for an ambiguous prefix lists every id
/// that matched.
fn read_cloud(
    b: &ExportBoundary<'_>,
    all: bool,
    job: Option<&str>,
) -> blut::error::Result<Result<QueueCloud<Open<token::Job>>, Response>> {
    let mut opts = blut::queue::SnapshotOptions::new().with_all(all);
    if let Some(query) = job {
        match admitted_match(b, query)? {
            Ok(id) => opts = opts.with_job(id),
            Err(answer) => return Ok(Err(answer)),
        }
    }
    // The local readers, each row admitted as it is read. The finished jobs
    // `all` adds are windowed over the admitted ones (EMIT-2): windowed
    // first, how many fewer than the window were shown would count the
    // withheld jobs among the recent ones.
    #[allow(clippy::disallowed_methods)]
    let snap = blut::queue::snapshot_admitted(opts, &mut |id| Ok(b.admit_job(id)?.is_some()))?;
    #[allow(clippy::disallowed_methods)]
    let order = blut::queue::waiting_order()?;
    let pools = Pools::of(snap.pools.iter().map(|p| p.name.clone()));
    let resources = Resources::with_pools(pools.clone());
    let stages = crate::stage_vocabulary();
    // The waiting nodes shown, in the host's order: a position ranks among
    // these only.
    let mut waiting = Vec::new();
    let mut places = Vec::new();
    for (place, (job, node)) in order.into_iter().enumerate() {
        if let Some(row) = b.admit(Of {
            job: job.clone(),
            row: place,
        })? {
            waiting.push(row);
            places.push((job, node));
        }
    }
    let mut grants: BTreeMap<String, Vec<Admitted<Of<u32>>>> = BTreeMap::new();
    let mut jobs = Vec::new();
    for mut job in snap.jobs {
        let Some(id) = b.admit_job(&job.job_id)? else {
            continue;
        };
        let nodes = std::mem::take(&mut job.nodes);
        let job_id = job.job_id.clone();
        let Some(job_row) = b.admit(QJob(job))? else {
            continue;
        };
        let mut shown = Vec::new();
        for mut node in nodes {
            if node.state == NodeQueueState::Running
                && let Some(grant) = &node.granted
            {
                for (pool, slots) in &grant.pools {
                    if let Some(row) = b.admit(Of {
                        job: job_id.clone(),
                        row: *slots,
                    })? {
                        grants.entry(pool.clone()).or_default().push(row);
                    }
                }
            }
            let position = match node.queue_position {
                Some(_) => places
                    .iter()
                    .position(|(j, n)| *j == job_id && *n == node.idx)
                    .and_then(|at| Agg::rank(&waiting, |w: &Of<usize>| w.row, at)),
                None => None,
            };
            let holds = std::mem::take(&mut node.held_by);
            let Some(node_row) = b.admit(Of {
                job: job_id.clone(),
                row: node,
            })?
            else {
                continue;
            };
            let mut held_by = Vec::new();
            for hold in holds {
                let after = match hold.rule.strip_prefix(AFTER_RULE) {
                    Some(dep) if hold.kind == HoldKind::Dependency => b.admit_job(dep)?,
                    _ => None,
                };
                if let Some(row) = b.admit(Of {
                    job: job_id.clone(),
                    row: hold,
                })? {
                    held_by.push(CloudHold::of(&row, &resources, after));
                }
            }
            shown.push(CloudNode::of(&node_row, &stages, held_by, position));
        }
        jobs.push(CloudJob::of(id, &job_row, shown));
    }
    let pools_shown = snap
        .pools
        .iter()
        .filter_map(|pool| {
            let name = Label::lookup(&pools, &pool.name)?;
            let used = grants.get(&pool.name).map_or(&[][..], Vec::as_slice);
            Some(CloudPool::of(name, used))
        })
        .collect();
    Ok(Ok(QueueCloud::new(jobs, pools_shown)))
}

/// The id of the one admitted job that `query` names: its id, or a prefix
/// of exactly one admitted id.
fn admitted_match(
    b: &ExportBoundary<'_>,
    query: &str,
) -> blut::error::Result<Result<String, Response>> {
    let ids: Vec<String> = crate::admitted_jobs(b)?
        .into_iter()
        .map(|(id, _)| id.as_str().to_string())
        .filter(|id| id.starts_with(query))
        .collect();
    if ids.iter().any(|id| id == query) {
        return Ok(Ok(query.to_string()));
    }
    let mut matches = ids.into_iter();
    Ok(match (matches.next(), matches.next()) {
        (Some(id), None) => Ok(id),
        (None, _) => Err(CloudResponse::not_found(NO_SUCH_JOB)),
        (Some(_), Some(_)) => Err(CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("that is a prefix of several jobs; give more of the id"),
        )),
    })
}

/// The text form of `queue`: a table of its jobs' nodes and one of its
/// pools, drawn from the value alone.
fn frame(queue: &QueueCloud<Open<token::Job>>) -> String {
    let mut rows = Vec::new();
    for job in &queue.jobs {
        for node in &job.nodes {
            let held: Vec<String> = node
                .held_by
                .iter()
                .map(|hold| {
                    let mut text = hold.kind.as_str().to_string();
                    if let Some(resource) = &hold.resource {
                        let _ = write!(text, " {}", resource.as_str());
                    }
                    if let Some(after) = &hold.after {
                        let _ = write!(text, " after {}", after.as_str());
                    }
                    if let Some(waits) = &hold.waits {
                        let _ = write!(text, " ({})", waits.as_str());
                    }
                    text
                })
                .collect();
            let mut state = node.state.as_str().to_string();
            if let Some(position) = &node.position {
                let _ = write!(state, " #{}", position.get());
            }
            rows.push(vec![
                job.job.as_str().to_string(),
                match &node.stage {
                    Some(stage) => format!("{} {}", node.idx.get(), stage.as_str()),
                    None => node.idx.get().to_string(),
                },
                state,
                if held.is_empty() {
                    "-".into()
                } else {
                    held.join("; ")
                },
                node.elapsed_ms
                    .map(|ms| blut::queue::render::elapsed(ms.get()))
                    .unwrap_or_else(|| "-".into()),
            ]);
        }
    }
    let mut out = String::from("blut queue\n\n");
    if rows.is_empty() {
        out.push_str("no jobs in the queue\n");
    } else {
        out.push_str(&align(
            &["JOB", "NODE", "STATE", "HELD BY", "ELAPSED"],
            &rows,
        ));
    }
    if !queue.pools.is_empty() {
        let rows: Vec<Vec<String>> = queue
            .pools
            .iter()
            .map(|pool| vec![pool.name.as_str().to_string(), pool.used.get().to_string()])
            .collect();
        out.push('\n');
        out.push_str(&align(&["POOL", "USED"], &rows));
    }
    out.push('\n');
    out.push_str(blut::queue::render::FOOTER);
    out.push('\n');
    out
}

/// `rows` under `header`, each column as wide as its widest cell.
fn align(header: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }
    let line = |cells: Vec<&str>| {
        let mut text = String::new();
        for (i, (cell, w)) in cells.iter().zip(&widths).enumerate() {
            if i > 0 {
                text.push_str("  ");
            }
            text.push_str(cell);
            text.extend(std::iter::repeat_n(
                ' ',
                w.saturating_sub(cell.chars().count()),
            ));
        }
        format!("{}\n", text.trim_end())
    };
    let mut out = line(header.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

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
    use axum::http::header;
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
}
