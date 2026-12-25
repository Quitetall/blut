// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! blut-web (ADR 0083 M2, increment 1) — the READ-ONLY web sidecar.
//!
//! Serves JSON views over exactly the stores the TUI reads: the job registry,
//! per-job `status.jsonl`, the lineage SQLite (provenance graphs, model cards,
//! run diffs — via the wasm-safe `blut-types` wire types the future Leptos UI
//! shares), the model registry, and the dataset catalog.
//!
//! Custody posture (fail-closed, ADR 0061/0095):
//! * **The web is an EXPORT surface**: every read passes the one export
//!   boundary, [`blut::export::ExportBoundary`], built for the request from
//!   this host's stores ([`with_boundary`] — one function, not a knob). Every
//!   job, artifact, run, model, experiment and cost row a response names has
//!   passed `allows`, and the JSON passes `redact` on the way out. Unknown
//!   and withheld read alike (one 404 text per route), and a store that
//!   cannot be read refuses the response with one fixed text (503).
//! * **Auth**: with a token store (`$XDG_CONFIG_HOME/blut/web-tokens.toml`, the ADR 0095
//!   sha256-hashed store), every request needs `Authorization: Bearer <token>`
//!   resolving to a principal — else 401. Without a store the server refuses
//!   to bind anything but loopback (dev mode, warned loudly).
//! * **Mutations (increment 2 — the exec bridge)**: `POST /api/jobs` (run a
//!   recipe) and `POST /api/jobs/{id}/cancel` pass `rbac::enforce` (Operator
//!   floor, allow AND deny audited to `audit.jsonl` BEFORE dispatch) and then
//!   shell out to the CLI — one enforcement path for human and API, never a
//!   reach into engine internals (ADR 0083 §4). Without a token store every
//!   mutation is anonymous ⇒ denied (viewer-only), even on loopback.
//! * **The plan editor (0.5, [`gui`], docs/GUI.md)**: off unless the server
//!   is started with `--workspace`. Its routes sit behind their own guard
//!   (host, origin, the per-launch token or a store token); it writes only
//!   inside the workspace and checks and runs plans through the same CLI.

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Path as AxPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

mod exp;
mod exp_render;
pub mod gui;
pub mod host;
mod pages;
pub mod program;
mod queue;

/// The stores this server reads: this host's, as every command resolves
/// them ([`blut::export::Stores::from_env`]), with the lineage index at
/// `lineage_path` when the state names one.
#[allow(clippy::result_large_err)] // an axum Response IS the error surface here
fn stores(state: &AppState) -> Result<blut::export::Stores, Response> {
    let mut stores = blut::export::Stores::from_env().map_err(|_| refused())?;
    if let Some(path) = &state.lineage_path {
        stores.lineage = path.clone();
    }
    Ok(stores)
}

/// The one response of a refused export: a store could not be read, or a
/// judgement failed. Details stay in local tracing.
fn refused() -> Response {
    err(
        StatusCode::SERVICE_UNAVAILABLE,
        blut::export::EXPORT_REFUSED,
    )
}

/// Run `view` with the export boundary of this request. The web is an
/// EXPORT (ADR 0061): every read goes through here, unconditionally. One
/// function, not a knob, so "make it configurable" has to touch, and justify
/// itself against, ADR 0061 here.
pub fn with_boundary<T>(
    stores: &blut::export::Stores,
    view: impl FnOnce(&blut::export::ExportBoundary<'_>) -> blut::error::Result<T>,
) -> blut::error::Result<T> {
    let lineage = match stores.open_lineage()? {
        Some(db) => db,
        None => blut::lineage_db::LineageDb::empty()?,
    };
    let boundary = blut::export::ExportBoundary::open(&lineage, stores)?;
    view(&boundary)
}

/// [`with_boundary`] for a handler, on a blocking thread (a boundary reads
/// the registries and the index and judges what the view names; none of
/// that belongs on the async runtime): a refusal is [`refused`].
async fn exported<T: Send + 'static>(
    state: &AppState,
    view: impl FnOnce(&blut::export::ExportBoundary<'_>) -> blut::error::Result<T> + Send + 'static,
) -> Result<T, Response> {
    let stores = stores(state)?;
    match tokio::task::spawn_blocking(move || with_boundary(&stores, view)).await {
        Ok(Ok(value)) => Ok(value),
        _ => Err(refused()),
    }
}

/// `value` as JSON, through the boundary's redaction of it as its type
/// serializes it ([`blut::export::ExportBoundary::export_json`]): the CLI's
/// `--json` of the same view, compact.
fn export_json<T: serde::Serialize>(
    boundary: &blut::export::ExportBoundary<'_>,
    value: &T,
) -> blut::error::Result<Response> {
    let text = boundary.export_json(value)?;
    Ok((
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        text,
    )
        .into_response())
}

/// `text` as plain text, through the boundary's scrub.
fn export_text(
    boundary: &blut::export::ExportBoundary<'_>,
    text: &str,
    content_type: &'static str,
) -> blut::error::Result<Response> {
    let text = boundary.scrub(text)?;
    Ok(([(axum::http::header::CONTENT_TYPE, content_type)], text).into_response())
}

/// The rank of each waiting node of this host's queue among the waiting
/// nodes of the jobs the boundary allows (the first is 1): an exported queue
/// position, which counts no withheld job (D7).
pub(crate) fn visible_ranks(
    b: &blut::export::ExportBoundary<'_>,
) -> blut::error::Result<std::collections::HashMap<(String, u32), u32>> {
    let mut ranks = std::collections::HashMap::new();
    let mut rank = 0u32;
    for (job, node) in blut::queue::waiting_order()? {
        if b.allows(blut::export::Subject::Job(&job))? {
            rank += 1;
            ranks.insert((job, node), rank);
        }
    }
    Ok(ranks)
}

/// One 404 text per kind of thing, for what is unknown and what is withheld.
const NO_SUCH_JOB: &str = "no such job";
const UNKNOWN_ARTIFACT: &str = "unknown artifact";
const UNKNOWN_RUN: &str = "unknown run";
const NO_SUCH_POINTER: &str = "no such pointer";

/// Hard cap on `?tail=` for status streams (bounded responses, no file slurp).
const STATUS_TAIL_CAP: usize = 1000;

/// Poll cadence for the SSE live-tail of `status.jsonl` (ADR 0093). The file
/// IS the bus: we re-read it and emit only newly-appended complete lines, so a
/// writer that appends whole JSON lines can never hand a subscriber a partial
/// record. Kept modest — a dashboard tail, not a low-latency data path.
const SSE_POLL: std::time::Duration = std::time::Duration::from_millis(300);

/// Cap on an unterminated trailing line held by the SSE tail. A status writer
/// emits whole JSON lines, so this only trips on a pathological producer; the
/// cap keeps one bad stream from growing a subscriber's buffer without bound.
const MAX_SSE_PENDING_LINE: usize = 1024 * 1024;

/// The embedded dashboard (ADR 0083: one binary, zero deploy steps) — the
/// Leptos+WASM bundle staged by build.rs (`ui/dist` when built via
/// `scripts/build_ui.sh`, else a self-describing stub page). Static assets
/// carry no data, so they are served without auth; every data read/mutation
/// still goes through the token-gated `/api`.
static UI: include_dir::Dir<'_> = include_dir::include_dir!("$OUT_DIR/ui_dist");

#[derive(Clone)]
pub struct AppState {
    /// Parsed ADR-0095 token store; `None` = loopback-only dev mode.
    pub tokens: Option<Arc<blut::rbac::TokenStore>>,
    /// Lineage DB override (tests); `None` = `lineage.db` in `blut::paths::data_dir`.
    pub lineage_path: Option<PathBuf>,
    /// The CLI binary the exec bridge shells out to. Recipe launches need a
    /// cookbook binary (only it knows the recipes), so operators point this at
    /// theirs (`--cli lqt`); `cancel` works with the bare engine CLI too.
    /// With the GUI on, the binary resolves it at start-up
    /// ([`program::resolve_here`]): it is then canonical, every symlink
    /// followed once, the file the GUI's runs start too, and the bridge
    /// starts the GUI's own copy through the GUI's
    /// [`Launcher`](program::Launcher) ([`build_app`]). Without the GUI it
    /// is the name given, looked up each time it starts, as in 0.4.
    pub cli: PathBuf,
    /// The ADR-0095 `audit.jsonl` every mutation is enforced against.
    pub audit_path: PathBuf,
    /// Shared ADR-0094 trigger configuration. A webhook route is closed unless
    /// its trigger has an explicit `webhook_secret` reference here.
    pub triggers: Arc<blut::trigger::TriggerConfig>,
}

/// How the exec bridge starts the CLI. With the GUI on ([`build_app`] with
/// a [`gui::GuiState`]), it is the GUI's: its CLI, resolved at start-up,
/// through its [`Launcher`](program::Launcher), so a launch or a cancel
/// runs outside the workspace with the environment a run gets
/// (docs/GUI.md §2, item 8), wherever blut-web was started. Without it,
/// [`AppState::cli`] by the name given, in blut-web's own directory and
/// environment, as in 0.4: there is no workspace to keep it out of.
#[derive(Clone, Default)]
struct Bridge(Option<Arc<BridgeGui>>);

struct BridgeGui {
    cli: PathBuf,
    launcher: program::Launcher,
}

impl Bridge {
    /// The program the bridge starts.
    fn cli<'a>(&'a self, state: &'a AppState) -> &'a std::path::Path {
        match &self.0 {
            Some(gui) => &gui.cli,
            None => &state.cli,
        }
    }

    /// A command for the CLI (see [`Bridge`]).
    fn command(&self, state: &AppState) -> std::io::Result<std::process::Command> {
        match &self.0 {
            Some(gui) => gui.launcher.command(&gui.cli),
            None => Ok(std::process::Command::new(&state.cli)),
        }
    }
}

/// The principal the token middleware resolved for this request (`None` =
/// anonymous — possible only in loopback dev mode, and viewer-scoped).
#[derive(Clone)]
struct MaybePrincipal(Option<blut::rbac::Principal>);

fn err(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (
        status,
        Json(serde_json::json!({ "error": msg.to_string() })),
    )
        .into_response()
}

async fn require_token(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut request: axum::extract::Request,
    next: Next,
) -> Response {
    let principal = if let Some(store) = &state.tokens {
        let presented = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        match presented.and_then(|secret| store.resolve(secret)) {
            Some(p) => Some(p), // any resolved principal may READ (Viewer floor)
            None => return err(StatusCode::UNAUTHORIZED, "missing or unknown bearer token"),
        }
    } else {
        None // loopback dev mode: anonymous = viewer scope (mutations denied)
    };
    request.extensions_mut().insert(MaybePrincipal(principal));
    next.run(request).await
}

/// Authorise + audit a bridge mutation (`rbac::enforce`) against `target`,
/// the tenant the mutation acts in: the audit row is written for allow AND
/// deny BEFORE anything is dispatched, and an audit write failure is itself
/// a deny. A launch targets `default`, the tenant the launched `recipe run`
/// runs under; a cancel targets the job's own tenant, and only a job the
/// export boundary allows can be named at all (ADR 0061/0096).
#[allow(clippy::result_large_err)] // an axum Response IS the error surface here
fn enforce_bridge(
    state: &AppState,
    principal: Option<&blut::rbac::Principal>,
    action: blut::rbac::Action,
    target: &blut::tenant::Tenant,
) -> Result<(), Response> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let decision = blut::rbac::enforce(principal, action, target, &state.audit_path, now);
    if decision.allowed {
        Ok(())
    } else {
        Err(err(StatusCode::FORBIDDEN, decision.reason))
    }
}

async fn healthz() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "ok": true, "service": "blut-web" }))
}

/// Whether the export boundary allows the job `id`: refused (400) when the
/// id could not name a job directory, a 404 when the job is unknown or
/// withheld.
pub(crate) async fn exportable_job(state: &AppState, id: &str) -> Result<PathBuf, Response> {
    if !valid_name(id) {
        return Err(err(StatusCode::BAD_REQUEST, "invalid job id"));
    }
    let dir = stores(state)?.jobs.join(id);
    let job = id.to_string();
    let allowed = exported(state, move |b| b.allows(blut::export::Subject::Job(&job))).await?;
    if !allowed || !dir.is_dir() {
        return Err(err(StatusCode::NOT_FOUND, NO_SUCH_JOB));
    }
    Ok(dir)
}

/// Whether a status line says it carries restricted data: a `data_class`
/// that is `Restricted`, or that names no class (fail closed). `Public` and
/// `Internal` may leave the box, as `custody_allows_off_box` rules.
fn restricted_line(line: &serde_json::Value) -> bool {
    line.get("data_class").is_some_and(|class| {
        class
            .as_str()
            .map(blut_types::trust::DataClass::from_marker)
            .is_none_or(|class| class == blut_types::trust::DataClass::Restricted)
    })
}

async fn jobs(State(state): State<AppState>) -> Response {
    let listed = exported(&state, |b| {
        let mut list = blut::jobs::list_jobs()?;
        let mut kept = Vec::new();
        for job in list.drain(..) {
            if b.allows(blut::export::Subject::Job(&job.id))? {
                kept.push(job);
            }
        }
        export_json(b, &kept)
    })
    .await;
    listed.unwrap_or_else(|response| response)
}

#[derive(serde::Deserialize)]
struct TailQuery {
    tail: Option<usize>,
}

async fn job_status(
    State(state): State<AppState>,
    AxPath(id): AxPath<String>,
    Query(q): Query<TailQuery>,
) -> Response {
    let dir = match exportable_job(&state, &id).await {
        Ok(d) => d,
        Err(response) => return response,
    };
    let path = dir.join("status.jsonl");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => return err(StatusCode::NOT_FOUND, "no status stream for job"),
    };
    let n = q.tail.unwrap_or(100).min(STATUS_TAIL_CAP);
    let lines: Vec<serde_json::Value> = text
        .lines()
        .rev()
        .filter_map(|l| serde_json::from_str(l).ok())
        .filter(|line| !restricted_line(line))
        .take(n)
        .collect();
    let lines: Vec<_> = lines.into_iter().rev().collect();
    exported(&state, move |b| {
        export_json(b, &serde_json::json!({ "job": id, "events": lines }))
    })
    .await
    .unwrap_or_else(|response| response)
}

/// SSE live-tail of a job's `status.jsonl` (ADR 0093 read-only v1). Emits every
/// complete line already present, then each newly-appended line as it lands, as
/// `text/event-stream` `data:` frames. Purely a reader — it opens no write path
/// into the engine; the client dropping the connection drops the stream.
async fn job_events(State(state): State<AppState>, AxPath(id): AxPath<String>) -> Response {
    let dir = match exportable_job(&state, &id).await {
        Ok(d) => d,
        Err(response) => return response,
    };
    let Ok(stores) = stores(&state) else {
        return refused();
    };
    let path = dir.join("status.jsonl");
    if !path.is_file() {
        return err(StatusCode::NOT_FOUND, "no status stream for job");
    }
    let stream = async_stream::stream! {
        // INCREMENTAL byte-offset tail. The previous line-count approach
        // re-read the WHOLE file every poll: a long run's status.jsonl reaches
        // several MB, so a single subscriber cost tens of MB/s of pure re-read
        // forever (measured ~19 MB/s against a 5.8 MB file at this cadence),
        // and it never stopped once the job finished. Now we seek to the last
        // position and read only what was appended.
        //
        // `carry` holds bytes AFTER the last newline — a writer caught
        // mid-append never hands a subscriber half a JSON record. Bytes are
        // only decoded once a line is complete, so a multi-byte character
        // split across two reads is reassembled rather than mangled. A file
        // that SHRANK (rotated/truncated) resets to the top, as before.
        let mut offset: u64 = 0;
        let mut carry: Vec<u8> = Vec::new();
        // Set when a record exceeded the cap: its remaining bytes, up to and
        // including the next newline, belong to a record already abandoned.
        let mut oversized = false;
        loop {
            if let Ok(mut f) = std::fs::File::open(&path) {
                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                if len < offset {
                    offset = 0; // rotated/truncated — re-emit from the top
                    carry.clear();
                }
                if len > offset {
                    use std::io::{Read as _, Seek as _, SeekFrom};
                    if f.seek(SeekFrom::Start(offset)).is_ok() {
                        let mut buf = Vec::new();
                        if let Ok(n) = f.take(len - offset).read_to_end(&mut buf) {
                            offset += n as u64;
                            carry.extend_from_slice(&buf);
                            let mut complete = Vec::new();
                            while let Some(nl) = carry.iter().position(|&b| b == b'\n') {
                                let raw: Vec<u8> = carry.drain(..=nl).collect();
                                // The tail of a record we already abandoned for
                                // exceeding the cap: drop it WHOLE. Emitting it
                                // would hand the subscriber a fragment — exactly
                                // what carrying bytes exists to prevent.
                                if oversized {
                                    oversized = false;
                                    continue;
                                }
                                let line = String::from_utf8_lossy(&raw);
                                let line = line.trim_end_matches(['\n', '\r']);
                                if !line.is_empty() {
                                    complete.push(line.to_string());
                                }
                            }
                            // Every batch is judged by a boundary built for it,
                            // from the stores as they are now, on a blocking
                            // thread: a job withheld since the stream began
                            // ends it. The boundary is dropped before anything
                            // is yielded.
                            let judged = if complete.is_empty() {
                                Ok(Vec::new())
                            } else {
                                let (stores, id) = (stores.clone(), id.clone());
                                let batch = tokio::task::spawn_blocking(move || {
                                    with_boundary(&stores, |b| {
                                        if !b.allows(blut::export::Subject::Job(&id))? {
                                            return Ok(None);
                                        }
                                        let mut out = Vec::new();
                                        for line in &complete {
                                            let Ok(value) =
                                                serde_json::from_str::<serde_json::Value>(line)
                                            else {
                                                continue;
                                            };
                                            if restricted_line(&value) {
                                                continue;
                                            }
                                            out.push(b.redact_json_text(line)?);
                                        }
                                        Ok(Some(out))
                                    })
                                })
                                .await;
                                match batch {
                                    Ok(Ok(Some(lines))) => Ok(lines),
                                    _ => Err(()),
                                }
                            };
                            match judged {
                                Ok(lines) => {
                                    for line in lines {
                                        yield Ok::<_, std::convert::Infallible>(
                                            axum::response::sse::Event::default().data(line),
                                        );
                                    }
                                }
                                Err(()) => return,
                            }
                            // A writer that never terminates a line must not
                            // grow this buffer without bound. Abandon the record
                            // and skip through its terminator.
                            if carry.len() > MAX_SSE_PENDING_LINE {
                                oversized = true;
                                carry.clear();
                            }
                        }
                    }
                }
            }
            tokio::time::sleep(SSE_POLL).await;
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

#[derive(serde::Deserialize)]
struct GraphQuery {
    format: Option<String>,
}

async fn lineage_graph(
    State(state): State<AppState>,
    AxPath(hash): AxPath<String>,
    Query(q): Query<GraphQuery>,
) -> Response {
    exported(&state, move |b| {
        Ok(match b.graph(&hash)? {
            blut::export::Found::Shown(graph) => match q.format.as_deref() {
                Some("dot") => export_text(b, &graph.to_dot(), "text/plain; charset=utf-8")?,
                _ => export_json(b, &graph)?,
            },
            _ => err(StatusCode::NOT_FOUND, UNKNOWN_ARTIFACT),
        })
    })
    .await
    .unwrap_or_else(|response| response)
}

/// `GET /api/lineage/card/{hash}`: the card `blut lineage card` exports,
/// licences included (one builder, [`blut::export::ExportBoundary::card`]).
async fn lineage_card(State(state): State<AppState>, AxPath(hash): AxPath<String>) -> Response {
    exported(&state, move |b| {
        Ok(match b.card(&hash)? {
            blut::export::Found::Shown(card) => export_json(b, &card)?,
            _ => err(StatusCode::NOT_FOUND, UNKNOWN_ARTIFACT),
        })
    })
    .await
    .unwrap_or_else(|response| response)
}

async fn lineage_diff(
    State(state): State<AppState>,
    AxPath((a, b_id)): AxPath<(String, String)>,
) -> Response {
    exported(&state, move |b| {
        Ok(match b.diff(&a, &b_id)? {
            blut::export::Found::Shown(diff) => export_json(b, &diff)?,
            _ => err(StatusCode::NOT_FOUND, UNKNOWN_RUN),
        })
    })
    .await
    .unwrap_or_else(|response| response)
}

#[derive(serde::Deserialize)]
struct ModelQuery {
    tenant: Option<String>,
}

/// `GET /api/models/{name}/{alias}[?tenant=<t>]` — the pointer's hash + audit
/// trail. The tenant defaults to `default`, the tenant `blut model` writes to;
/// records from the older `shared` default stay reachable with
/// `?tenant=shared`. The pointer is served only when the export boundary
/// allows its model in that tenant, and each history entry likewise; else the
/// same 404 as an absent pointer (ADR 0061/0096).
async fn model_pointer(
    State(state): State<AppState>,
    AxPath((name, alias)): AxPath<(String, String)>,
    Query(q): Query<ModelQuery>,
) -> Response {
    let tenant = match q.tenant.as_deref() {
        None => blut::tenant::Tenant::default(),
        Some(raw) => match blut::tenant::Tenant::parse(raw) {
            Some(t) => t,
            None => return err(StatusCode::BAD_REQUEST, "invalid tenant"),
        },
    };
    let tenant = tenant.to_string();
    let Ok(stores) = stores(&state) else {
        return refused();
    };
    let shown = exported(&state, move |b| {
        if !b.allows(blut::export::Subject::Tenant(&tenant))? {
            return Ok(None);
        }
        // READ-ONLY: a GET never creates `registry.db` or adds tables to it.
        // No file, or a file only the plan registry has used, has no pointers.
        let Some(conn) = blut::model_registry::open_read_only(&stores.models)? else {
            return Ok(None);
        };
        let has_pointers = conn
            .prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'model_pointers'")
            .and_then(|mut stmt| stmt.exists([]))
            .map_err(|e| blut::error::TrainError::other(e.to_string()))?;
        if !has_pointers {
            return Ok(None);
        }
        let Some(resolved) = blut::model_registry::resolve_pointer(&conn, &tenant, &name, &alias)?
        else {
            return Ok(None);
        };
        let model = |hash: &str| {
            b.allows(blut::export::Subject::Model {
                tenant: &tenant,
                hash,
            })
        };
        if !model(&resolved)? {
            return Ok(None);
        }
        let mut history = Vec::new();
        for h in blut::model_registry::history(&conn, &tenant, &name, &alias)? {
            if model(&h.model_hash)? {
                history.push(serde_json::json!({ "hash": h.model_hash, "moved_at": h.moved_at }));
            }
        }
        export_json(
            b,
            &serde_json::json!({
                "pointer": format!("model://{name}@{alias}"),
                "tenant": tenant,
                "hash": resolved,
                "history": history,
            }),
        )
        .map(Some)
    })
    .await;
    match shown {
        Ok(Some(response)) => response,
        Ok(None) => err(StatusCode::NOT_FOUND, NO_SUCH_POINTER),
        Err(response) => response,
    }
}

// ── cost dashboards (ADR 0098) ─────────────────────────────────────

/// `GET /api/cost` — spend rolled up per run, per tenant, and per provider,
/// plus a linear burn forecast when `?progress=` is supplied.
///
/// Custody: this is an EXPORT surface, so a row is summed only when the
/// export boundary allows its tenant and, when the row names a job, that
/// job. Nothing says how many rows were left out. The rollup ARITHMETIC comes
/// from `blut_types::cost`, the implementation the engine's budget guard
/// uses, but over the rows an export may show: where the boundary withholds
/// a job of an open tenant (a run that read restricted data, or one it
/// cannot judge), the dashboard's total for that tenant is below the spend
/// the guard (ADR 0098) counts, which includes it.
async fn cost_report(State(state): State<AppState>, Query(q): Query<CostQuery>) -> Response {
    exported(&state, move |b| {
        let ledger = blut::cost::default_ledger_path();
        let rows = blut::cost::read_ledger(&ledger);
        let mut exportable = Vec::new();
        for row in rows {
            let names_job = blut::export::looks_like_job_id(&row.run_id);
            if b.allows(blut::export::Subject::Tenant(&row.tenant))?
                && (!names_job || b.allows(blut::export::Subject::Job(&row.run_id))?)
            {
                exportable.push(row);
            }
        }
        let summary = blut::cost::rollup(&exportable);
        let cap = match q.cap_cents {
            Some(cents) if cents > 0 => {
                blut::cost::BudgetCap(blut::cost::Micros::from_cents(cents))
            }
            // Absent cap reads as REFUSE_ALL, matching the guard (ADR 0098).
            _ => blut::cost::BudgetCap::REFUSE_ALL,
        };
        let forecast = q
            .progress
            .map(|p| blut::cost::forecast(summary.total, p, cap));
        export_json(
            b,
            &serde_json::json!({
                "rollup": summary,
                "forecast": forecast,
            }),
        )
    })
    .await
    .unwrap_or_else(|response| response)
}

#[derive(serde::Deserialize)]
struct CostQuery {
    progress: Option<f64>,
    cap_cents: Option<i64>,
}

// ── webhook ingress (ADR 0094) ─────────────────────────────────────

/// `POST /api/events/{trigger}` — signed, replay-safe webhook ingress. The HMAC
/// covers `<unix-seconds>.<raw-body>` and arrives as
/// `X-Blut-Signature: sha256=<hex>` plus `X-Blut-Timestamp`. The trigger's key
/// is a `SecretRef` in the same configuration sensord consumes.
async fn webhook_event(
    State(state): State<AppState>,
    AxPath(trigger): AxPath<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if !blut::trigger::safe_component(&trigger) {
        return err(StatusCode::BAD_REQUEST, "invalid trigger name");
    }
    // The body must be a JSON object (a well-formed event), bounded in size by
    // axum's default request-body limit.
    let parsed: Result<serde_json::Value, _> = serde_json::from_slice(&body);
    let payload = match parsed {
        Ok(v) if v.is_object() => v,
        _ => return err(StatusCode::BAD_REQUEST, "event body must be a JSON object"),
    };
    let Some(binding) = state.triggers.binding(&trigger) else {
        return err(StatusCode::NOT_FOUND, "webhook trigger is not configured");
    };
    let Some(secret_ref) = binding.webhook_secret.as_ref() else {
        return err(
            StatusCode::NOT_FOUND,
            "webhook ingress is disabled for trigger",
        );
    };
    let Some(tenant) = blut::tenant::Tenant::parse(&binding.tenant) else {
        return err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "invalid trigger custody configuration",
        );
    };
    if tenant.is_restricted() && binding.data_class != blut_types::trust::DataClass::Restricted {
        return err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "restricted trigger must be classified Restricted",
        );
    }

    let timestamp = match headers
        .get("x-blut-timestamp")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<i64>().ok())
    {
        Some(value) => value,
        None => {
            return err(
                StatusCode::UNAUTHORIZED,
                "missing or invalid webhook timestamp",
            );
        }
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    if now.abs_diff(timestamp) > state.triggers.webhook_max_skew_secs {
        return err(
            StatusCode::UNAUTHORIZED,
            "webhook timestamp is outside the replay window",
        );
    }
    let presented_hex = match headers
        .get("x-blut-signature")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("sha256="))
    {
        Some(value) if value.len() == 64 => value,
        _ => {
            return err(
                StatusCode::UNAUTHORIZED,
                "missing or invalid webhook signature",
            );
        }
    };
    let mut presented = [0_u8; 32];
    if faster_hex::hex_decode(presented_hex.as_bytes(), &mut presented).is_err() {
        return err(
            StatusCode::UNAUTHORIZED,
            "missing or invalid webhook signature",
        );
    }
    use blut::secrets::{EnvResolver, ResolveCtx, SecretResolver as _};
    let secret = match EnvResolver.resolve(secret_ref, ResolveCtx::remote()) {
        Ok(secret) => secret,
        Err(_) => return err(StatusCode::UNAUTHORIZED, "webhook credential unavailable"),
    };
    use hmac::{Hmac, Mac as _};
    let mut mac = match Hmac::<sha2::Sha256>::new_from_slice(secret.expose().as_bytes()) {
        Ok(mac) => mac,
        Err(_) => return err(StatusCode::UNAUTHORIZED, "webhook credential unavailable"),
    };
    mac.update(timestamp.to_string().as_bytes());
    mac.update(b".");
    mac.update(&body);
    if mac.verify_slice(&presented).is_err() {
        return err(StatusCode::UNAUTHORIZED, "webhook signature mismatch");
    }

    let dir = binding
        .dir
        .clone()
        .unwrap_or_else(|| blut::trigger::spool_dir(&trigger));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    #[cfg(unix)]
    if let Err(error) = std::fs::set_permissions(
        &dir,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o700),
    ) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, error);
    }
    // Content-address the accepted event identity so an identical replay for
    // this exact custody binding lands on the same name. Domain separation
    // prevents two triggers sharing a custom spool directory from colliding.
    let digest = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"blut.webhook.event.v1");
        let data_class = format!("{:?}", binding.data_class);
        for part in [
            trigger.as_bytes(),
            binding.tenant.as_bytes(),
            data_class.as_bytes(),
            body.as_ref(),
        ] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
        faster_hex::hex_string(&h.finalize())
    };
    let file = dir.join(format!("{digest}.json"));
    let event = serde_json::json!({
        "trigger": trigger,
        "tenant": tenant,
        "data_class": binding.data_class,
        "signed_unix": timestamp,
        "received_unix": now,
        "payload": payload,
    });
    let encoded = match serde_json::to_vec(&event) {
        Ok(encoded) => encoded,
        Err(error) => return err(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let replayed = match options.open(&file) {
        Ok(mut output) => {
            use std::io::Write as _;
            if let Err(error) = output.write_all(&encoded).and_then(|()| output.sync_all()) {
                let _ = std::fs::remove_file(&file);
                return err(StatusCode::INTERNAL_SERVER_ERROR, error);
            }
            false
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => true,
        Err(error) => return err(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "spooled": !replayed,
            "replayed": replayed,
            "trigger": trigger,
            "event": digest,
        })),
    )
        .into_response()
}

// ── the exec bridge (ADR 0083 §4) ──────────────────────────────────

/// A launched job is a generated identifier; a recipe name comes from a
/// cookbook catalog. Both share one conservative charset — refuse anything
/// path-ish or flag-ish before it can reach an argv.
fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

#[derive(serde::Deserialize)]
struct RunRequest {
    recipe: String,
    /// Recipe args, forwarded verbatim as `--args <json>`. Must be an object.
    #[serde(default)]
    args: Option<serde_json::Value>,
}

/// The launch `body` asks for, judged as axum's `Json` judges one: refused
/// (415) unless it is sent as JSON, (400) when it is not JSON, and (422)
/// when it is not a launch, with serde's message cut short. Called only for
/// a principal that may launch: a `serde_json` value takes 60 to 120 times
/// its text, so no one else makes the bridge parse a body.
fn launch_request(headers: &HeaderMap, body: &[u8]) -> Result<RunRequest, Response> {
    let json = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .map(|m| m.trim().to_ascii_lowercase())
        .is_some_and(|m| {
            m == "application/json" || (m.starts_with("application/") && m.ends_with("+json"))
        });
    if !json {
        return Err(err(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "send the launch as application/json",
        ));
    }
    serde_json::from_slice(body).map_err(|e| {
        let status = match e.classify() {
            serde_json::error::Category::Data => StatusCode::UNPROCESSABLE_ENTITY,
            _ => StatusCode::BAD_REQUEST,
        };
        err(
            status,
            format!("bad launch request: {}", gui::types::bounded(&e)),
        )
    })
}

async fn run_recipe(
    State(state): State<AppState>,
    axum::Extension(MaybePrincipal(principal)): axum::Extension<MaybePrincipal>,
    axum::Extension(bridge): axum::Extension<Bridge>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(deny) = enforce_bridge(
        &state,
        principal.as_ref(),
        blut::rbac::Action::Run,
        &blut::tenant::Tenant::default(),
    ) {
        return deny;
    }
    let req = match launch_request(&headers, &body) {
        Ok(req) => req,
        Err(refused) => return refused,
    };
    drop(body);
    if !valid_name(&req.recipe) {
        return err(StatusCode::BAD_REQUEST, "invalid recipe name");
    }
    let args = req.args.unwrap_or_else(|| serde_json::json!({}));
    if !args.is_object() {
        return err(StatusCode::BAD_REQUEST, "args must be a JSON object");
    }
    // The launch custody: a launch from the web runs in `default`, and may
    // not carry a restriction marker or read restricted data (an argument
    // naming a restricted record's path or bytes, or a withheld run). A
    // relative path names one in the folder the CLI runs in: the GUI's
    // launcher's, else this server's.
    let launch_dir = match bridge.command(&state) {
        Ok(cmd) => cmd.get_current_dir().map(std::path::Path::to_path_buf),
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                format!("exec {} failed: {e}", bridge.cli(&state).display()),
            );
        }
    };
    let judged = args.clone();
    let restricted = exported(&state, move |b| match &launch_dir {
        Some(dir) => b.launch_restricted_in_dir(&blut::tenant::Tenant::default(), &judged, dir),
        None => b.launch_restricted(&judged),
    })
    .await;
    match restricted {
        Ok(false) => {}
        Ok(true) => {
            return err(
                StatusCode::FORBIDDEN,
                "this launch reads restricted data; run it on this host's CLI",
            );
        }
        Err(response) => return response,
    }
    // Launch DETACHED through the CLI — the run must outlive this server, and
    // args travel as one argv element (never a shell), so there is nothing to
    // inject into. Output goes to a per-launch log beside the audit trail.
    let launch_dir = state
        .audit_path
        .parent()
        .map(|d| d.join("web-launches"))
        .unwrap_or_else(|| PathBuf::from("web-launches"));
    if let Err(e) = std::fs::create_dir_all(&launch_dir) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let log_path = launch_dir.join(format!("{stamp}-{}.log", req.recipe));
    let log = match std::fs::File::create(&log_path) {
        Ok(f) => f,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let log_err = match log.try_clone() {
        Ok(f) => f,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let mut cmd = match bridge.command(&state) {
        Ok(cmd) => cmd,
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                format!("exec {} failed: {e}", bridge.cli(&state).display()),
            );
        }
    };
    cmd.arg("recipe")
        .arg("run")
        .arg(&req.recipe)
        .arg("--args")
        .arg(args.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0); // survive this server's exit / signals
    }
    match cmd.spawn() {
        Ok(child) => (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({
                "spawned": true,
                "recipe": req.recipe,
                "pid": child.id(),
            })),
        )
            .into_response(),
        Err(_) => err(StatusCode::BAD_GATEWAY, "the launch could not be started"),
    }
}

#[derive(serde::Deserialize)]
struct CancelRequest {
    /// Grace period before SIGKILL, e.g. `"10s"` (the CLI's default).
    grace: Option<String>,
}

async fn cancel_job(
    State(state): State<AppState>,
    AxPath(id): AxPath<String>,
    axum::Extension(MaybePrincipal(principal)): axum::Extension<MaybePrincipal>,
    axum::Extension(bridge): axum::Extension<Bridge>,
    body: Option<Json<CancelRequest>>,
) -> Response {
    if !valid_name(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid job id");
    }
    let grace = body.and_then(|Json(b)| b.grace);
    if let Some(g) = &grace
        && (g.is_empty() || !g.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        return err(StatusCode::BAD_REQUEST, "invalid grace duration");
    }
    // The job is resolved here, among the jobs the boundary allows: its id,
    // or a prefix of exactly one. The CLI's own matching would see the
    // withheld jobs too, and its errors name them.
    let wanted = id.clone();
    let resolved = exported(&state, move |b| {
        let id = wanted;
        let mut matches = Vec::new();
        for job in blut::jobs::list_jobs()? {
            if (job.id == id || job.id.starts_with(&id))
                && b.allows(blut::export::Subject::Job(&job.id))?
            {
                if job.id == id {
                    matches = vec![job.id];
                    break;
                }
                matches.push(job.id);
            }
        }
        // The tenant the one match runs in.
        let tenant = match matches.as_slice() {
            [one] => b.job_tenant(one)?,
            _ => None,
        };
        Ok((matches, tenant))
    })
    .await;
    let (job, target) = match resolved {
        Ok((matches, Some(tenant))) if matches.len() == 1 => {
            (matches.into_iter().next().unwrap_or_default(), tenant)
        }
        Ok((matches, _)) if matches.len() > 1 => {
            // Audited like every attempt, then refused.
            if let Err(deny) = enforce_bridge(
                &state,
                principal.as_ref(),
                blut::rbac::Action::Cancel,
                &blut::tenant::Tenant::default(),
            ) {
                return deny;
            }
            return err(
                StatusCode::BAD_REQUEST,
                "that is a prefix of several jobs; give more of the id",
            );
        }
        Ok(_) => {
            // Unknown or withheld: the attempt is audited, then the same 404.
            if let Err(deny) = enforce_bridge(
                &state,
                principal.as_ref(),
                blut::rbac::Action::Cancel,
                &blut::tenant::Tenant::default(),
            ) {
                return deny;
            }
            return err(StatusCode::NOT_FOUND, NO_SUCH_JOB);
        }
        Err(response) => return response,
    };
    // Authorised against the job's own tenant (an allowed job's is never
    // restricted).
    if let Err(deny) = enforce_bridge(
        &state,
        principal.as_ref(),
        blut::rbac::Action::Cancel,
        &target,
    ) {
        return deny;
    }
    // The CLI the bridge starts, as a launch does (see [`Bridge`]).
    let mut cmd = match bridge.command(&state) {
        Ok(cmd) => tokio::process::Command::from(cmd),
        Err(e) => {
            return err(
                StatusCode::BAD_GATEWAY,
                format!("exec {} failed: {e}", bridge.cli(&state).display()),
            );
        }
    };
    cmd.arg("cancel").arg(&job);
    if let Some(g) = grace {
        cmd.arg("--grace").arg(g);
    }
    // The CLI's output is never relayed: it is a local view (C7).
    match cmd.output().await {
        Ok(out) => {
            let ok = out.status.success();
            let status = if ok {
                StatusCode::OK
            } else {
                StatusCode::BAD_GATEWAY
            };
            (
                status,
                Json(serde_json::json!({
                    "ok": ok,
                    "job": job,
                    "message": if ok { "cancel requested" } else { "the cancel did not complete" },
                })),
            )
                .into_response()
        }
        Err(_) => err(StatusCode::BAD_GATEWAY, "the cancel could not be started"),
    }
}

// ── the embedded dashboard ─────────────────────────────────────────

/// The dashboard shell (the embedded `index.html`, the Leptos bundle's or the
/// API-only stub), with the nav and policy every page shares.
static DASHBOARD: std::sync::LazyLock<pages::Page> = std::sync::LazyLock::new(|| {
    let shell = UI
        .get_file("index.html")
        .and_then(|f| f.contents_utf8())
        .unwrap_or_default();
    pages::Page::new(shell, pages::Scripts::SelfWasm)
});

async fn ui_index() -> Response {
    DASHBOARD.respond()
}

async fn ui_asset(AxPath(path): AxPath<String>) -> Response {
    if path == "index.html" {
        return ui_index().await;
    }
    // The embedded dir is a closed set baked at compile time; include_dir's
    // lookup is by exact relative path, so nothing traversal-ish resolves.
    let Some(file) = UI.get_file(&path) else {
        return err(StatusCode::NOT_FOUND, "no such asset");
    };
    let mime = match path.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css",
        _ => "application/octet-stream",
    };
    ([(axum::http::header::CONTENT_TYPE, mime)], file.contents()).into_response()
}

/// The read side and the exec bridge, which starts [`AppState::cli`] by the
/// name given, as in 0.4 (no GUI: see [`build_app`]).
pub fn build_router(state: AppState) -> Router {
    router(state, Bridge::default())
}

fn router(state: AppState, bridge: Bridge) -> Router {
    Router::new()
        .route("/api/jobs", get(jobs).post(run_recipe))
        .route("/api/jobs/{id}/status", get(job_status))
        .route("/api/jobs/{id}/events", get(job_events))
        .route("/api/jobs/{id}/cancel", post(cancel_job))
        .route("/api/events/{trigger}", post(webhook_event))
        .route("/api/cost", get(cost_report))
        .route("/events/{trigger}", post(webhook_event))
        .route("/api/lineage/graph/{hash}", get(lineage_graph))
        .route("/api/lineage/card/{hash}", get(lineage_card))
        .route("/api/lineage/diff/{a}/{b}", get(lineage_diff))
        .route("/api/models/{name}/{alias}", get(model_pointer))
        .route("/api/queue", get(queue::api_queue))
        .route("/api/exp", get(exp::api_list))
        .route("/api/exp/{exp}", get(exp::api_board))
        .route("/api/exp/{exp}/runs", get(exp::api_runs))
        .route("/api/exp/{exp}/arms/{arm}/curves", get(exp::api_curves))
        .route(
            "/api/exp/{exp}/arms/{arm}/scorecard",
            get(exp::api_scorecard),
        )
        .route("/api/exp/{exp}/verdicts", get(exp::api_verdicts))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_token))
        // Unauthenticated below: liveness + the embedded dashboard SHELL
        // (static assets carry no data; every read/mutation is `/api`).
        .route("/healthz", get(healthz))
        .route("/", get(ui_index))
        .route("/queue", get(queue::page))
        .route("/exp", get(exp::page))
        .route("/plan", get(gui::editor::page))
        .route("/host", get(host::page::page))
        .route("/{*path}", get(ui_asset))
        .layer(axum::Extension(bridge))
        .with_state(state)
}

/// The whole server: [`build_router`]'s read side and exec bridge, plus the
/// 0.5 GUI routes when `gui` is given (`--workspace`), or the routes that
/// say the GUI is off (docs/GUI.md). With the GUI, the exec bridge starts
/// the GUI's CLI through the GUI's launcher, as the GUI's runs do.
pub fn build_app(state: AppState, gui: Option<gui::GuiState>) -> Router {
    build_app_with(state, gui, None)
}

/// [`build_app`], and the Computer page's controls ([`host`]): on with the
/// GUI, behind its guard, or on alone when `computer` is given
/// (`--computer`); else the routes that say they are off.
pub fn build_app_with(
    state: AppState,
    gui: Option<gui::GuiState>,
    computer: Option<host::Computer>,
) -> Router {
    match gui {
        Some(gui) => {
            let bridge = Bridge(Some(Arc::new(BridgeGui {
                cli: gui.cli.clone(),
                launcher: gui.launcher.clone(),
            })));
            let gui = Arc::new(gui);
            let computer = computer.unwrap_or_else(|| host::Computer::of_gui(&state, gui.clone()));
            router(state, bridge)
                .merge(gui::router(gui))
                .merge(host::router(Arc::new(computer)))
        }
        None => {
            let host = match computer {
                Some(computer) => host::router(Arc::new(computer)),
                None => host::off_router(),
            };
            build_router(state).merge(gui::off_router()).merge(host)
        }
    }
}

/// Serve `app` on `listener`, recording each connection's peer address for
/// the GUI guard, which accepts a loopback host name only from a loopback
/// peer (docs/GUI.md §2).
pub async fn serve(listener: tokio::net::TcpListener, app: Router) -> std::io::Result<()> {
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::util::ServiceExt;

    fn state(tokens: Option<blut::rbac::TokenStore>) -> AppState {
        AppState {
            tokens: tokens.map(Arc::new),
            lineage_path: None,
            cli: PathBuf::from("blut"),
            audit_path: std::env::temp_dir().join("blut-web-test-audit.jsonl"),
            triggers: Arc::new(blut::trigger::TriggerConfig::default()),
        }
    }

    /// A store with one operator and one viewer token whose SECRETS are the
    /// strings below (hashes precomputed via `rbac::hash_token`).
    fn two_role_store() -> (blut::rbac::TokenStore, &'static str, &'static str) {
        let op_secret = "op-secret-token";
        let view_secret = "view-secret-token";
        let toml = format!(
            "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"shared\"\n\
             [[token]]\nid=\"view\"\nhash=\"{}\"\nrole=\"viewer\"\ntenant=\"shared\"\n",
            blut::rbac::hash_token(op_secret),
            blut::rbac::hash_token(view_secret),
        );
        (
            blut::rbac::TokenStore::parse(&toml).expect("valid store"),
            op_secret,
            view_secret,
        )
    }

    #[test]
    fn every_read_passes_the_one_boundary() {
        // ADR 0061 tripwire: making this configurable must consciously edit
        // this test and argue with the clinical hard-block. A boundary over
        // an empty home allows an unknown artifact by name (D9) and shows it
        // nowhere: every view finds nothing.
        let td = tempfile::tempdir().unwrap();
        let stores = blut::export::Stores::under(td.path());
        let found = with_boundary(&stores, |b| {
            assert!(b.allows(blut::export::Subject::Hash(&"a".repeat(64)))?);
            b.graph(&"a".repeat(64))
        })
        .unwrap();
        assert_eq!(found, blut::export::Found::NotFound);
    }

    #[tokio::test]
    async fn healthz_is_open_even_with_tokens_configured() {
        let store = blut::rbac::TokenStore::parse(
            r#"[[token]]
id = "t1"
hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
role = "viewer"
tenant = "shared"
"#,
        )
        .expect("valid store");
        let app = build_router(state(Some(store)));
        let res = app
            .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn api_requires_a_resolvable_bearer_token_when_store_present() {
        let store = blut::rbac::TokenStore::parse(
            r#"[[token]]
id = "t1"
hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
role = "viewer"
tenant = "shared"
"#,
        )
        .expect("valid store");
        let app = build_router(state(Some(store)));
        // No token → 401, fail-closed.
        let res = app
            .clone()
            .oneshot(Request::get("/api/jobs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        // A wrong token → 401 (anonymous, never a fallthrough).
        let res = app
            .oneshot(
                Request::get("/api/jobs")
                    .header("authorization", "Bearer nope")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn unknown_artifact_is_404_not_500() {
        let td = tempfile::tempdir().unwrap();
        let mut st = state(None);
        st.lineage_path = Some(td.path().join("lineage.db"));
        let app = build_router(st);
        let res = app
            .oneshot(
                Request::get("/api/lineage/graph/deadbeef")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn anonymous_mutation_is_denied_and_audited() {
        // Loopback dev mode (no token store): reads are open, mutations are
        // NOT — rbac treats anonymous as viewer, and the deny is on the record.
        let td = tempfile::tempdir().unwrap();
        let audit = td.path().join("audit.jsonl");
        let mut st = state(None);
        st.audit_path = audit.clone();
        let app = build_router(st);
        let res = app
            .oneshot(
                Request::post("/api/jobs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"recipe":"anything"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
        let log = std::fs::read_to_string(&audit).expect("deny was audited");
        assert!(log.contains(r#""allowed":false"#) && log.contains(r#""action":"run""#));
    }

    #[tokio::test]
    async fn viewer_token_cannot_mutate_operator_can() {
        let (store, op, view) = two_role_store();
        let td = tempfile::tempdir().unwrap();
        let mut st = state(Some(store));
        st.audit_path = td.path().join("audit.jsonl");
        // The lineage index of an empty data directory: no job is known.
        st.lineage_path = Some(td.path().join("lineage.db"));
        st.cli = PathBuf::from("/bin/echo");
        let app = build_router(st);

        // Viewer: authenticated, but under the Operator floor → 403.
        let res = app
            .clone()
            .oneshot(
                Request::post("/api/jobs/j123/cancel")
                    .header("authorization", format!("Bearer {view}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);

        // Operator: allowed, but no job the export shows is `j123`: the same
        // 404 as for a withheld one, and nothing of the CLI's is relayed.
        let res = app
            .oneshot(
                Request::post("/api/jobs/j123/cancel")
                    .header("authorization", format!("Bearer {op}"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"grace":"30s"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
        // Both decisions are on the audit record.
        let log = std::fs::read_to_string(td.path().join("audit.jsonl")).unwrap();
        assert!(log.contains(r#""allowed":false"#) && log.contains(r#""allowed":true"#));
    }

    #[tokio::test]
    async fn bridge_refuses_flaggy_or_pathish_names() {
        let (store, op, _) = two_role_store();
        let td = tempfile::tempdir().unwrap();
        let mut st = state(Some(store));
        st.audit_path = td.path().join("audit.jsonl");
        let app = build_router(st);
        for bad in ["--force", "a/b", "", "x;y"] {
            let res = app
                .clone()
                .oneshot(
                    Request::post("/api/jobs")
                        .header("authorization", format!("Bearer {op}"))
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::json!({ "recipe": bad }).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::BAD_REQUEST, "name {bad:?}");
        }
    }

    /// A launch is authorized before its body is parsed: a principal that
    /// may not run anything is refused (403) whatever it sends, so it cannot
    /// make the bridge parse a body (a `serde_json` value takes 60 to 120
    /// times its text). Before, the body was parsed first, and a body that
    /// was not a launch was a 400 or 422 for anyone.
    #[tokio::test]
    async fn a_launch_is_authorized_before_its_body_is_parsed() {
        let (store, op, view) = two_role_store();
        let td = tempfile::tempdir().unwrap();
        for (tokens, bearer) in [(Some(store), Some(view)), (None, None)] {
            let mut st = state(tokens);
            st.audit_path = td.path().join("audit.jsonl");
            let app = build_router(st);
            for body in [
                "not json",
                r#"{"recipe": 7}"#,
                r#"{"recipe":"x","args":[[[[]]]]}"#,
            ] {
                let mut req = Request::post("/api/jobs").header("content-type", "application/json");
                if let Some(bearer) = bearer {
                    req = req.header("authorization", format!("Bearer {bearer}"));
                }
                let res = app
                    .clone()
                    .oneshot(req.body(Body::from(body)).unwrap())
                    .await
                    .unwrap();
                assert_eq!(res.status(), StatusCode::FORBIDDEN, "{bearer:?}: {body}");
            }
        }
        // An operator's body that is not a launch is still refused as one.
        let (store, _, _) = two_role_store();
        let mut st = state(Some(store));
        st.audit_path = td.path().join("audit.jsonl");
        let app = build_router(st);
        for (body, status) in [
            ("not json", StatusCode::BAD_REQUEST),
            (r#"{"recipe": 7}"#, StatusCode::UNPROCESSABLE_ENTITY),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::post("/api/jobs")
                        .header("authorization", format!("Bearer {op}"))
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), status, "{body}");
        }
        let res = app
            .oneshot(
                Request::post("/api/jobs")
                    .header("authorization", format!("Bearer {op}"))
                    .body(Body::from(r#"{"recipe":"x"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[tokio::test]
    async fn dashboard_shell_is_served_at_root_without_auth() {
        // Even with tokens configured, "/" serves the embedded SHELL (static
        // assets carry no data — every read/mutation is the token-gated /api).
        let (store, _, _) = two_role_store();
        let app = build_router(state(Some(store)));
        let res = app
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(
            res.headers()[axum::http::header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/html")
        );
        let body = axum::body::to_bytes(res.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        // Real bundle and stub both title themselves BLUT.
        assert!(String::from_utf8_lossy(&body).contains("BLUT"));
    }

    #[tokio::test]
    async fn unknown_ui_asset_is_404() {
        let app = build_router(state(None));
        let res = app
            .oneshot(
                Request::get("/no-such-file.js")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn job_id_path_traversal_is_refused() {
        let app = build_router(state(None));
        let res = app
            .oneshot(
                Request::get("/api/jobs/..%2F..%2Fetc/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }
}
