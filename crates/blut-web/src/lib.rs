// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! blut-web (ADR 0083 M2, increment 1) — the READ-ONLY web sidecar.
//!
//! Serves views over the stores the TUI reads: the job registry, per-job
//! `status.jsonl`, the model registry, the cost ledger and the host queue.
//!
//! Custody posture (docs/EXPORT_BOUNDARY.md §7, §8):
//! * **The web is an EXPORT surface, on an allowlist.** Every route is in
//!   one table (`routes::ROUTES`) with the class `WEB_ROUTES` gives it,
//!   and every answer carries a stamp ([`stamp`]): an export's comes only from
//!   [`CloudResponse`], over a value whose type is a cloud class, drawn from
//!   ids and rows the boundary admitted ([`with_boundary`]). An answer
//!   without a stamp is 500 `export refused`. Unknown and withheld read
//!   alike (one 404 text per route), nothing counts what was withheld, and
//!   a store that cannot be read refuses with one fixed text (503).
//! * **Auth**: with a token store (`$XDG_CONFIG_HOME/blut/web-tokens.toml`, the ADR 0095
//!   sha256-hashed store), every request needs `Authorization: Bearer <token>`
//!   resolving to a principal — else 401. Without a store the server refuses
//!   to bind anything but loopback (dev mode, warned loudly).
//! * **Mutations (increment 2 — the exec bridge)**: `POST /api/jobs` (run a
//!   recipe) and `POST /api/jobs/{id}/cancel` pass `rbac::enforce` (Operator
//!   floor, allow AND deny audited to `audit.jsonl` BEFORE dispatch) and then
//!   shell out to the CLI — one enforcement path for human and API, never a
//!   reach into engine internals (ADR 0083 §4). A launch is judged first and
//!   run with `--require-open`; no CLI output is relayed. Without a token
//!   store every mutation is anonymous ⇒ denied (viewer-only), even on
//!   loopback.
//! * **The plan editor (0.5, [`gui`], docs/GUI.md)**: off unless the server
//!   is started with `--workspace`. Its routes sit behind their own guard
//!   (host, origin, the per-launch token or a store token); it writes only
//!   inside the workspace and checks and runs plans through the same CLI.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::rejection::QueryRejection;
use axum::extract::{Path as AxPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use blut::export::token::{self, Open};
use blut::export::{Admissible, ExportBoundary, Stores, Subject};
use blut_types::cloud::queue::Stages;
use blut_types::cloud::{
    Admitted, Agg, ExportLine, Grammar, Ident, Label, Measure, Name, Template, Vocabulary, Word,
};

mod exp;
pub mod gui;
pub mod host;
mod pages;
pub mod program;
mod queue;
mod routes;
pub mod stamp;

pub use stamp::{CloudResponse, Rendered};

use stamp::CloudEvent;

/// The stores this server reads: this host's, as every command resolves
/// them ([`blut::export::Stores::from_env`]), with the lineage index at
/// `lineage_path` when the state names one.
#[allow(clippy::result_large_err)] // an axum Response IS the error surface here
fn stores(state: &AppState) -> Result<Stores, Response> {
    let mut stores = Stores::from_env().map_err(|_| CloudResponse::refused())?;
    if let Some(path) = &state.lineage_path {
        stores.lineage = path.clone();
    }
    Ok(stores)
}

/// Run `view` with the export boundary of this request. The web is an
/// EXPORT (ADR 0061): every read goes through here, unconditionally. One
/// function, not a knob, so "make it configurable" has to touch, and justify
/// itself against, ADR 0061 here.
pub fn with_boundary<T>(
    stores: &Stores,
    view: impl FnOnce(&ExportBoundary<'_>) -> blut::error::Result<T>,
) -> blut::error::Result<T> {
    let lineage = match stores.open_lineage()? {
        Some(db) => db,
        None => blut::lineage_db::LineageDb::empty()?,
    };
    let boundary = ExportBoundary::open(&lineage, stores)?;
    view(&boundary)
}

/// [`with_boundary`] for a handler, on a blocking thread (a boundary reads
/// the registries and the index and judges what the view names; none of
/// that belongs on the async runtime): a refusal is
/// [`CloudResponse::refused`].
async fn on_boundary<T: Send + 'static>(
    state: &AppState,
    view: impl FnOnce(&Stores, &ExportBoundary<'_>) -> blut::error::Result<T> + Send + 'static,
) -> Result<T, Response> {
    let stores = stores(state)?;
    match tokio::task::spawn_blocking(move || with_boundary(&stores, |b| view(&stores, b))).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => {
            tracing::warn!("export refused: {error}");
            Err(CloudResponse::refused())
        }
        Err(_) => Err(CloudResponse::refused()),
    }
}

/// The launch judge (docs/EXPORT_BOUNDARY.md §3) as the web asks it:
/// whether a launch in `default` with the inputs `inputs` from `origin`,
/// run in the folder `base`, is Open. The one place the web judges a
/// launch (`POST /api/jobs`, the GUI's runs, a remote GUI's workspace
/// answers): `custody::judge_launch`, asking the boundary about every read
/// (`ExportBoundary::judge_launch_from`). A launch the web starts is judged
/// again by the CLI it runs in, whose verdict is the authority (§4.1).
pub(crate) fn launch_is_open(
    boundary: &ExportBoundary<'_>,
    origin: blut::custody::Origin,
    inputs: &serde_json::Value,
    base: &Path,
) -> blut::error::Result<bool> {
    let judged = boundary.judge_launch_from(
        &blut::tenant::Tenant::default(),
        origin,
        inputs.clone(),
        base,
    );
    Ok(matches!(judged.verdict, blut::custody::Verdict::Open))
}

/// The exit code `recipe run` and `plan run` refuse a launch that is not
/// Open with, when given `--require-open` (docs/EXPORT_BOUNDARY.md §4.1):
/// `EX_NOPERM`.
pub(crate) const EXIT_NOT_OPEN: i32 = 77;

/// The flag that makes the CLI refuse a launch that is not Open.
pub(crate) const REQUIRE_OPEN: &str = "--require-open";

/// How long a launch is watched for the CLI's verdict ([`cli_verdict`])
/// before it is answered as not judged yet: the judge's own deadline
/// (docs/EXPORT_BOUNDARY.md §3.6, 30 s) and the CLI's start and compile
/// before it.
pub(crate) const LAUNCH_VERDICT_WAIT: std::time::Duration = std::time::Duration::from_secs(45);

/// How often a launch's exit and log are looked at while it is judged.
const VERDICT_POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// How much of a launch's log, from its start, is searched for the verdict
/// line: the CLI prints it before anything runs.
const VERDICT_WINDOW: u64 = 64 * 1024;

/// What the CLI said of a launch it judged with `--require-open`
/// (docs/EXPORT_BOUNDARY.md §3.5, §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CliVerdict {
    /// It printed `custody: open`, or it ended with success.
    Open,
    /// It printed `custody: restricted …`, or exited [`EXIT_NOT_OPEN`].
    Refused,
    /// It exited with another code, or by a signal, before it said.
    Failed,
    /// It said nothing within the wait, and runs on.
    Pending,
}

/// Wait at most `limit` for the CLI started as `child`, whose stdout and
/// stderr go to `log`, to give its verdict on the launch: its `custody:`
/// line (every launch prints one on stderr before anything runs), or its
/// exit, which decides when it came first. The answer of a launch is this
/// verdict, never a guess that it started: a refusal that takes the judge
/// its whole deadline is still a refusal.
pub(crate) async fn cli_verdict(
    child: &mut tokio::process::Child,
    log: &Path,
    limit: std::time::Duration,
) -> std::io::Result<CliVerdict> {
    let deadline = tokio::time::Instant::now() + limit;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(match status.code() {
                Some(0) => CliVerdict::Open,
                Some(EXIT_NOT_OPEN) => CliVerdict::Refused,
                _ => CliVerdict::Failed,
            });
        }
        if let Some(verdict) = verdict_line(log).await {
            return Ok(verdict);
        }
        if tokio::time::Instant::now() >= deadline {
            return Ok(CliVerdict::Pending);
        }
        tokio::time::sleep(VERDICT_POLL).await;
    }
}

/// The verdict line the CLI has printed in `log` (`custody: open` or
/// `custody: restricted (…)`), if it has printed one.
async fn verdict_line(log: &Path) -> Option<CliVerdict> {
    use tokio::io::AsyncReadExt as _;
    let file = tokio::fs::File::open(log).await.ok()?;
    let mut head = Vec::new();
    file.take(VERDICT_WINDOW)
        .read_to_end(&mut head)
        .await
        .ok()?;
    String::from_utf8_lossy(&head).lines().find_map(|line| {
        let line = line.trim_end();
        if line == "custody: open" {
            Some(CliVerdict::Open)
        } else if line.starts_with("custody: restricted") {
            Some(CliVerdict::Refused)
        } else {
            None
        }
    })
}

/// The one answer a webhook request gets until its signature verifies
/// against its trigger's key: it names nothing of the configuration.
const WEBHOOK_REFUSED: &str = "webhook request refused";

/// The most bytes of a webhook body read. A longer body cannot be verified,
/// so it gets [`WEBHOOK_REFUSED`] like any other unverified request.
const WEBHOOK_BODY_MAX: usize = 256 * 1024;

/// The refusal of a launch that is not Open: it names nothing.
pub(crate) const LAUNCH_REFUSED: Template =
    blut_types::template!("this launch reads restricted data; run it on this host's CLI");

/// One 404 text per kind of thing, for what is unknown and what is withheld.
const NO_SUCH_JOB: Template = blut_types::template!("no such job");
const NO_STATUS: Template = blut_types::template!("no status stream for job");
const NO_SUCH_POINTER: Template = blut_types::template!("no such pointer");
const INVALID_JOB_ID: Template = blut_types::template!("invalid job id");
const INVALID_QUERY: Template = blut_types::template!("invalid query");
const NOT_PERMITTED: Template = blut_types::template!("not permitted");
const NOT_STARTED: Template = blut_types::template!("the launch could not be started");

/// Cap on the `?tail=` of a status read.
const STATUS_TAIL_CAP: usize = 1000;

/// How often the event stream looks for appended lines.
const SSE_POLL: std::time::Duration = std::time::Duration::from_millis(300);

/// A status record longer than this is abandoned whole.
const MAX_SSE_PENDING_LINE: usize = 1024 * 1024;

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
pub(crate) struct Bridge(Option<Arc<BridgeGui>>);

pub(crate) struct BridgeGui {
    cli: PathBuf,
    launcher: program::Launcher,
}

impl Bridge {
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

/// An error answer of a route that holds no tenant data (the webhook, the
/// static assets), stamped by its route's class.
fn err(status: StatusCode, msg: impl std::fmt::Display) -> Response {
    (
        status,
        Json(serde_json::json!({ "error": msg.to_string() })),
    )
        .into_response()
}

pub(crate) async fn require_token(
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
            None => {
                return stamp::no_tenant_error(
                    StatusCode::UNAUTHORIZED,
                    blut_types::template!("missing or unknown bearer token"),
                );
            }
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
/// export boundary admits can be named at all (ADR 0061/0096). A denial is
/// 403 with fixed text: the reason stays in the audit row.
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
    // Anonymous (no token store: loopback only) is a viewer and may change
    // nothing: refused here, before an audit row is written, so a request
    // made on another page's behalf costs no disk (W1).
    let Some(principal) = principal else {
        return Err(CloudResponse::error(StatusCode::FORBIDDEN, NOT_PERMITTED));
    };
    let decision = blut::rbac::enforce(Some(principal), action, target, &state.audit_path, now);
    if decision.allowed {
        Ok(())
    } else {
        Err(CloudResponse::error(StatusCode::FORBIDDEN, NOT_PERMITTED))
    }
}

pub(crate) async fn healthz() -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        r#"{"ok":true,"service":"blut-web"}"#,
    )
        .into_response()
}

// ── the readers no export calls (docs/EXPORT_BOUNDARY.md §7.1) ─────

/// The jobs on this host, each admitted by `boundary` or left out: the
/// one place the web reads the job list, which is local
/// (`clippy.toml`'s `disallowed-methods`).
fn admitted_jobs(
    boundary: &ExportBoundary<'_>,
) -> blut::error::Result<Vec<(Open<token::Job>, Admitted<JobRow>)>> {
    #[allow(clippy::disallowed_methods)] // each summary is admitted here
    let summaries = blut::jobs::list_jobs()?;
    let mut out = Vec::new();
    for summary in summaries {
        let Some(job) = boundary.admit_job(&summary.id)? else {
            continue;
        };
        // The numbers the list shows are drawn from no line an export
        // withholds (G2): the local summary's read every line.
        #[allow(clippy::disallowed_methods)] // of the job admitted above
        let progress = blut::jobs::open_progress(&summary.id);
        if let Some(row) = boundary.admit(JobRow(summary, progress))? {
            out.push((job, row));
        }
    }
    Ok(out)
}

/// The stage names an export may show. Empty until a vocabulary is drawn
/// from the stage catalog: until then no stage name leaves.
fn stage_vocabulary() -> Stages {
    Stages::default()
}

// ── jobs ───────────────────────────────────────────────────────────

/// A job's summary, with the numbers an export may draw from its status
/// lines ([`blut::jobs::open_progress`]): admitted for its job.
struct JobRow(blut::jobs::JobSummary, blut::jobs::ProgressNumbers);

impl Admissible for JobRow {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(&self.0.id)]
    }
}

/// `GET /api/jobs`.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct JobList {
    jobs: Vec<JobEntry>,
}

#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct JobEntry {
    id: Open<token::Job>,
    state: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_step: Option<Measure<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_loss: Option<Measure<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    final_loss: Option<Measure<f32>>,
}

impl JobEntry {
    /// The entry of the admitted `row`: its state, and its numbers as no
    /// restricted line gives them (G2).
    fn of(id: Open<token::Job>, row: &Admitted<JobRow>) -> Self {
        let JobRow(summary, progress) = row.row();
        Self {
            id,
            state: job_state_word(summary.state),
            last_step: progress
                .last_step
                .map(|_| row.measure(|r: &JobRow| r.1.last_step.unwrap_or_default())),
            last_loss: progress
                .last_loss
                .map(|_| row.measure(|r: &JobRow| r.1.last_loss.unwrap_or_default())),
            final_loss: progress
                .final_loss
                .map(|_| row.measure(|r: &JobRow| r.1.final_loss.unwrap_or_default())),
        }
    }
}

fn job_state_word(state: blut::jobs::JobState) -> Word {
    use blut::jobs::JobState;
    match state {
        JobState::Running => blut_types::word!("running"),
        JobState::Done => blut_types::word!("done"),
        JobState::Failed => blut_types::word!("failed"),
        JobState::Cancelled => blut_types::word!("cancelled"),
        JobState::Queued => blut_types::word!("queued"),
        JobState::Paused => blut_types::word!("paused"),
        _ => blut_types::word!("unknown"),
    }
}

pub(crate) async fn jobs(State(state): State<AppState>) -> Response {
    on_boundary(&state, |_, b| {
        let jobs = admitted_jobs(b)?
            .into_iter()
            .map(|(id, row)| JobEntry::of(id, &row))
            .collect();
        Ok(CloudResponse::json(&JobList { jobs }))
    })
    .await
    .unwrap_or_else(|refused| refused)
}

/// Whether a status line says it carries restricted data: a `data_class`
/// that is `Restricted`, or that names no class (fail closed), on the line
/// or on the trainer update a `stage_step` line forwards. Such a line is
/// withheld whole ([`blut_types::trust::line_marked_restricted`]).
fn restricted_line(line: &serde_json::Value) -> bool {
    blut_types::trust::line_marked_restricted(line)
}

/// The export lines of the status lines `lines` of the admitted `job`.
fn export_lines<'a>(
    job: &Open<token::Job>,
    lines: impl Iterator<Item = &'a str>,
    stages: &Stages,
) -> Vec<ExportLine<Open<token::Job>, Stages>> {
    lines
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| !restricted_line(line))
        .filter_map(|line| ExportLine::of(job.clone(), &line, stages))
        .collect()
}

#[derive(serde::Deserialize)]
pub(crate) struct TailQuery {
    tail: Option<usize>,
}

/// `GET /api/jobs/{id}/status`.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct JobStatus {
    job: Open<token::Job>,
    events: Vec<ExportLine<Open<token::Job>, Stages>>,
}

pub(crate) async fn job_status(
    State(state): State<AppState>,
    AxPath(id): AxPath<String>,
    query: Result<Query<TailQuery>, QueryRejection>,
) -> Response {
    let Ok(Query(q)) = query else {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_QUERY);
    };
    if !valid_name(&id) {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_JOB_ID);
    }
    let n = q.tail.unwrap_or(100).min(STATUS_TAIL_CAP);
    on_boundary(&state, move |stores, b| {
        let dir = stores.jobs.join(&id);
        let Some(job) = b.admit_job(&id)?.filter(|_| dir.is_dir()) else {
            return Ok(CloudResponse::not_found(NO_SUCH_JOB));
        };
        let Ok(text) = std::fs::read_to_string(dir.join("status.jsonl")) else {
            return Ok(CloudResponse::not_found(NO_STATUS));
        };
        let mut events = export_lines(&job, text.lines().rev(), &stage_vocabulary());
        events.truncate(n);
        events.reverse();
        Ok(CloudResponse::json(&JobStatus { job, events }))
    })
    .await
    .unwrap_or_else(|refused| refused)
}

/// The incremental tail of one job's `status.jsonl` behind
/// `GET /api/jobs/{id}/events`.
struct Tail {
    stores: Stores,
    id: String,
    path: PathBuf,
    /// Bytes read so far.
    offset: u64,
    /// Bytes after the last newline: a writer caught mid-append never hands
    /// a subscriber half a record.
    carry: Vec<u8>,
    /// Set when a record exceeded the cap: its remaining bytes, up to and
    /// including the next newline, belong to a record already abandoned.
    oversized: bool,
}

impl Tail {
    /// The complete lines appended since the last read.
    fn read_appended(&mut self) -> Vec<String> {
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut complete = Vec::new();
        let Ok(mut f) = std::fs::File::open(&self.path) else {
            return complete;
        };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < self.offset {
            self.offset = 0; // rotated/truncated — re-emit from the top
            self.carry.clear();
        }
        if len <= self.offset || f.seek(SeekFrom::Start(self.offset)).is_err() {
            return complete;
        }
        let mut buf = Vec::new();
        let Ok(n) = f.take(len - self.offset).read_to_end(&mut buf) else {
            return complete;
        };
        self.offset += n as u64;
        self.carry.extend_from_slice(&buf);
        while let Some(nl) = self.carry.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.carry.drain(..=nl).collect();
            if self.oversized {
                self.oversized = false;
                continue;
            }
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches(['\n', '\r']);
            if !line.is_empty() {
                complete.push(line.to_string());
            }
        }
        if self.carry.len() > MAX_SSE_PENDING_LINE {
            self.oversized = true;
            self.carry.clear();
        }
        complete
    }

    /// The events of the next batch of appended lines, the job admitted
    /// again for it by a boundary built from the stores as they are now:
    /// `None`, which ends the stream, once it is withheld or a judgement
    /// fails.
    async fn next_batch(mut self) -> Option<(Self, Vec<CloudEvent>)> {
        loop {
            let complete = self.read_appended();
            if !complete.is_empty() {
                let (stores, id) = (self.stores.clone(), self.id.clone());
                let batch = tokio::task::spawn_blocking(move || {
                    with_boundary(&stores, |b| {
                        let Some(job) = b.admit_job(&id)? else {
                            return Ok(None);
                        };
                        let lines = export_lines(
                            &job,
                            complete.iter().map(String::as_str),
                            &stage_vocabulary(),
                        );
                        Ok(Some(
                            lines
                                .iter()
                                .filter_map(|line| CloudEvent::of(line).ok())
                                .collect::<Vec<_>>(),
                        ))
                    })
                })
                .await;
                return match batch {
                    Ok(Ok(Some(events))) => Some((self, events)),
                    _ => None,
                };
            }
            tokio::time::sleep(SSE_POLL).await;
        }
    }
}

/// SSE live-tail of a job's `status.jsonl` (ADR 0093 read-only v1): every
/// complete line already present, then each appended line as it lands, as
/// export lines. INCREMENTAL byte-offset tail: a long run's status file
/// reaches several MB, and a re-read per poll cost tens of MB/s.
pub(crate) async fn job_events(
    State(state): State<AppState>,
    AxPath(id): AxPath<String>,
) -> Response {
    if !valid_name(&id) {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_JOB_ID);
    }
    let opened = on_boundary(&state, move |stores, b| {
        let path = stores.jobs.join(&id).join("status.jsonl");
        if b.admit_job(&id)?.is_none() || !stores.jobs.join(&id).is_dir() {
            return Ok(Err(CloudResponse::not_found(NO_SUCH_JOB)));
        }
        if !path.is_file() {
            return Ok(Err(CloudResponse::not_found(NO_STATUS)));
        }
        Ok(Ok(Tail {
            stores: stores.clone(),
            id,
            path,
            offset: 0,
            carry: Vec::new(),
            oversized: false,
        }))
    })
    .await;
    match opened {
        Ok(Ok(tail)) => CloudResponse::events(tail, Tail::next_batch),
        Ok(Err(answer)) | Err(answer) => answer,
    }
}

// ── lineage ────────────────────────────────────────────────────────

/// `GET /api/lineage/{graph,card,diff}/…`: the lineage views' typed forms
/// are the views' builders (docs/EXPORT_BOUNDARY.md §7.4). Until they are
/// here, nothing of a lineage view leaves: its local form is no cloud type.
pub(crate) async fn lineage_view() -> Response {
    CloudResponse::refused()
}

// ── model pointers ─────────────────────────────────────────────────

#[derive(serde::Deserialize)]
pub(crate) struct ModelQuery {
    tenant: Option<String>,
}

/// The grammar of a model pointer: `model://NAME@ALIAS`, each part an
/// [`Ident`].
struct PointerUri;

impl Grammar for PointerUri {
    fn admits(text: &str) -> bool {
        text.strip_prefix("model://")
            .and_then(|rest| rest.split_once('@'))
            .is_some_and(|(name, alias)| Ident::admits(name) && Ident::admits(alias))
    }
}

/// A move of a pointer: admitted for the model it moved to.
struct Moved {
    tenant: String,
    entry: blut::model_registry::HistoryEntry,
}

impl Admissible for Moved {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Model {
            tenant: &self.tenant,
            hash: &self.entry.model_hash,
        }]
    }
}

/// `GET /api/models/{name}/{alias}`.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct Pointer {
    pointer: Name<PointerUri>,
    tenant: Open<token::Tenant>,
    hash: Open<token::Model>,
    history: Vec<PointerMove>,
}

#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct PointerMove {
    hash: Open<token::Model>,
    moved_at: Measure<i64>,
}

/// `GET /api/models/{name}/{alias}[?tenant=<t>]` — the pointer's hash + audit
/// trail. The tenant defaults to `default`, the tenant `blut model` writes to;
/// records from the older `shared` default stay reachable with
/// `?tenant=shared`. The pointer is served only when the boundary admits its
/// tenant and its model, and each history entry likewise; else the same 404
/// as an absent pointer (ADR 0061/0096).
pub(crate) async fn model_pointer(
    State(state): State<AppState>,
    AxPath((name, alias)): AxPath<(String, String)>,
    query: Result<Query<ModelQuery>, QueryRejection>,
) -> Response {
    let Ok(Query(q)) = query else {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_QUERY);
    };
    let tenant = match q.tenant.as_deref() {
        None => blut::tenant::Tenant::default(),
        Some(raw) => match blut::tenant::Tenant::parse(raw) {
            Some(t) => t,
            None => {
                return CloudResponse::error(
                    StatusCode::BAD_REQUEST,
                    blut_types::template!("invalid tenant"),
                );
            }
        },
    }
    .to_string();
    let shown = on_boundary(&state, move |stores, b| {
        let Some(pointer) = Name::<PointerUri>::parse(&format!("model://{name}@{alias}")) else {
            return Ok(None);
        };
        let Some(open_tenant) = b.admit_tenant(&tenant) else {
            return Ok(None);
        };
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
        let Some(hash) = b.admit_model(&tenant, &resolved)? else {
            return Ok(None);
        };
        let mut history = Vec::new();
        for entry in blut::model_registry::history(&conn, &tenant, &name, &alias)? {
            let Some(moved_to) = b.admit_model(&tenant, &entry.model_hash)? else {
                continue;
            };
            let moved = Moved {
                tenant: tenant.clone(),
                entry,
            };
            if let Some(row) = b.admit(moved)? {
                history.push(PointerMove {
                    hash: moved_to,
                    moved_at: row.measure(|m: &Moved| m.entry.moved_at),
                });
            }
        }
        Ok(Some(Pointer {
            pointer,
            tenant: open_tenant,
            hash,
            history,
        }))
    })
    .await;
    match shown {
        Ok(Some(pointer)) => CloudResponse::json(&pointer),
        Ok(None) => CloudResponse::not_found(NO_SUCH_POINTER),
        Err(refused) => refused,
    }
}

// ── cost dashboards (ADR 0098) ─────────────────────────────────────

/// The providers a cost row may name on an export.
struct Providers;

impl Providers {
    const KNOWN: &'static [&'static str] = &[
        blut::cost::LOCAL_PROVIDER,
        "aws",
        "gcp",
        "azure",
        "lambda",
        "runpod",
        "vast",
        "modal",
        "slurm",
        "k8s",
        "ray",
    ];
}

impl Vocabulary for Providers {
    fn contains(&self, word: &str) -> bool {
        Self::KNOWN.contains(&word)
    }
}

/// A ledger row: admitted for its tenant and its job.
struct CostLine(blut::cost::CostRow);

impl Admissible for CostLine {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![
            Subject::Tenant(&self.0.tenant),
            Subject::Job(&self.0.run_id),
        ]
    }
}

fn micros(line: &CostLine) -> i64 {
    line.0.micros.0
}

/// The spend a forecast is drawn from: every admitted line, so it is
/// admitted for every one of their subjects.
struct Spend {
    lines: Vec<(String, String)>,
    forecast: blut::cost::Forecast,
}

impl Admissible for Spend {
    fn subjects(&self) -> Vec<Subject<'_>> {
        self.lines
            .iter()
            .flat_map(|(tenant, run)| [Subject::Tenant(tenant), Subject::Job(run)])
            .collect()
    }
}

/// `GET /api/cost`.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct Cost {
    rollup: CostRollup,
    forecast: Option<CostForecast>,
}

#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct CostRollup {
    by_run: std::collections::BTreeMap<Open<token::Job>, Agg<i64>>,
    by_tenant: std::collections::BTreeMap<Open<token::Tenant>, Agg<i64>>,
    by_provider: std::collections::BTreeMap<Label<Providers>, Agg<i64>>,
    total: Agg<i64>,
    rows: Agg<u64>,
}

#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct CostForecast {
    spent: Measure<i64>,
    projected_total: Option<Measure<i64>>,
    progress: Measure<f64>,
    projected_over_cap: Measure<bool>,
}

/// Sums of `rows`, sorted by `key`, per run of equal keys: each named by
/// `name` of its first row, and left out when that is `None`.
fn grouped<K: Ord + Clone, N: Ord>(
    rows: &mut [Admitted<CostLine>],
    key: fn(&CostLine) -> K,
    mut name: impl FnMut(&CostLine) -> blut::error::Result<Option<N>>,
) -> blut::error::Result<std::collections::BTreeMap<N, Agg<i64>>> {
    rows.sort_by_key(|row| key(row.row()));
    let mut out = std::collections::BTreeMap::new();
    let mut start = 0;
    while start < rows.len() {
        let first = key(rows[start].row());
        let end = start
            + rows[start..]
                .iter()
                .take_while(|row| key(row.row()) == first)
                .count();
        if let Some(named) = name(rows[start].row())? {
            out.insert(named, Agg::sum(&rows[start..end], micros));
        }
        start = end;
    }
    Ok(out)
}

/// `GET /api/cost` — spend rolled up per run, per tenant, and per provider,
/// plus a linear burn forecast when `?progress=` is supplied.
///
/// Custody: an EXPORT, so a row is summed only when the boundary admits its
/// tenant and its job; a row whose run id is not a job's names nothing the
/// boundary can admit, and is dropped. Nothing says how many rows were left
/// out. The arithmetic is `blut_types::cost`'s, the engine's budget guard's,
/// over the admitted rows: where the boundary withholds a job of an open
/// tenant, the dashboard's total for that tenant is below the spend the
/// guard (ADR 0098) counts.
pub(crate) async fn cost_report(
    State(state): State<AppState>,
    query: Result<Query<CostQuery>, QueryRejection>,
) -> Response {
    let Ok(Query(q)) = query else {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_QUERY);
    };
    on_boundary(&state, move |_, b| {
        let ledger = blut::cost::default_ledger_path();
        let mut rows = Vec::new();
        for row in blut::cost::read_ledger(&ledger) {
            if !blut::export::looks_like_job_id(&row.run_id) {
                continue;
            }
            if let Some(admitted) = b.admit(CostLine(row))? {
                rows.push(admitted);
            }
        }
        let total = Agg::sum(&rows, micros);
        let count = Agg::count(&rows, |_| true);
        let by_run = grouped(
            &mut rows,
            |l| l.0.run_id.clone(),
            |l| b.admit_job(&l.0.run_id),
        )?;
        let by_tenant = grouped(
            &mut rows,
            |l| l.0.tenant.clone(),
            |l| Ok(b.admit_tenant(&l.0.tenant)),
        )?;
        let by_provider = grouped(
            &mut rows,
            |l| l.0.provider.clone(),
            |l| Ok(Label::lookup(&Providers, &l.0.provider)),
        )?;
        let forecast = match q.progress {
            Some(progress) if !rows.is_empty() => {
                let cap = match q.cap_cents {
                    Some(cents) if cents > 0 => {
                        blut::cost::BudgetCap(blut::cost::Micros::from_cents(cents))
                    }
                    // Absent cap reads as REFUSE_ALL, matching the guard (ADR 0098).
                    _ => blut::cost::BudgetCap::REFUSE_ALL,
                };
                let spent = blut::cost::Micros(total.get());
                let spend = Spend {
                    lines: rows
                        .iter()
                        .map(|r| (r.row().0.tenant.clone(), r.row().0.run_id.clone()))
                        .collect(),
                    forecast: blut::cost::forecast(spent, progress, cap),
                };
                b.admit(spend)?.map(|spend| CostForecast {
                    spent: spend.measure(|s: &Spend| s.forecast.spent.0),
                    projected_total: spend.row().forecast.projected_total.map(|_| {
                        spend.measure(|s: &Spend| {
                            s.forecast.projected_total.map(|m| m.0).unwrap_or_default()
                        })
                    }),
                    progress: spend.measure(|s: &Spend| s.forecast.progress),
                    projected_over_cap: spend.measure(|s: &Spend| s.forecast.projected_over_cap),
                })
            }
            _ => None,
        };
        Ok(CloudResponse::json(&Cost {
            rollup: CostRollup {
                by_run,
                by_tenant,
                by_provider,
                total,
                rows: count,
            },
            forecast,
        }))
    })
    .await
    .unwrap_or_else(|refused| refused)
}

#[derive(serde::Deserialize)]
pub(crate) struct CostQuery {
    progress: Option<f64>,
    cap_cents: Option<i64>,
}

// ── webhook ingress (ADR 0094) ─────────────────────────────────────

/// `POST /api/events/{trigger}` — signed, replay-safe webhook ingress. The HMAC
/// covers `<unix-seconds>.<raw-body>` and arrives as
/// `X-Blut-Signature: sha256=<hex>` plus `X-Blut-Timestamp`. The trigger's key
/// is a `SecretRef` in the same configuration sensord consumes. At most
/// [`WEBHOOK_BODY_MAX`] bytes of the body are read, and the body is parsed
/// only once the signature over those raw bytes verifies.
pub(crate) async fn webhook_event(
    State(state): State<AppState>,
    AxPath(trigger): AxPath<String>,
    headers: HeaderMap,
    body: axum::body::Body,
) -> Response {
    if !blut::trigger::safe_component(&trigger) {
        return err(StatusCode::BAD_REQUEST, "invalid trigger name");
    }
    // Until the signature verifies, every answer is the same one: whether
    // the trigger is configured, enabled, classified or keyed, how far a
    // request got, and whether its body is an event, is the owner's
    // configuration or a stage passed, which an unsigned request may not
    // probe (R2.6, LG-2.5). A trigger with no key is verified against a
    // throwaway one, so the time taken says no more. The body is not parsed
    // before then, so an unsigned request costs a bounded read and a MAC.
    let refused = || err(StatusCode::UNAUTHORIZED, WEBHOOK_REFUSED);
    let Ok(body) = axum::body::to_bytes(body, WEBHOOK_BODY_MAX).await else {
        return refused();
    };
    let timestamp = headers
        .get("x-blut-timestamp")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<i64>().ok());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    let mut presented = [0_u8; 32];
    let signed = headers
        .get("x-blut-signature")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("sha256="))
        .is_some_and(|hex| {
            hex.len() == 64 && faster_hex::hex_decode(hex.as_bytes(), &mut presented).is_ok()
        });
    let binding = state.triggers.binding(&trigger);
    use blut::secrets::{EnvResolver, ResolveCtx, SecretResolver as _};
    let secret = binding
        .and_then(|binding| binding.webhook_secret.as_ref())
        .and_then(|secret_ref| EnvResolver.resolve(secret_ref, ResolveCtx::remote()).ok());
    use hmac::{Hmac, Mac as _};
    let key: &[u8] = secret
        .as_ref()
        .map_or(b"blut.webhook.unkeyed", |secret| secret.expose().as_bytes());
    let verified = match Hmac::<sha2::Sha256>::new_from_slice(key) {
        Ok(mut mac) => {
            mac.update(timestamp.unwrap_or_default().to_string().as_bytes());
            mac.update(b".");
            mac.update(&body);
            mac.verify_slice(&presented).is_ok()
        }
        Err(_) => false,
    };
    let (Some(binding), Some(_), Some(timestamp), true, true) =
        (binding, secret.as_ref(), timestamp, signed, verified)
    else {
        return refused();
    };
    if now.abs_diff(timestamp) > state.triggers.webhook_max_skew_secs {
        return refused();
    }
    // Verified: the body must be a JSON object (a well-formed event).
    let payload = match serde_json::from_slice::<serde_json::Value>(&body) {
        Ok(value) if value.is_object() => value,
        _ => return err(StatusCode::BAD_REQUEST, "event body must be a JSON object"),
    };
    // Signed with the trigger's own key: its configuration may be named.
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
pub(crate) struct RunRequest {
    recipe: String,
    /// Recipe args, forwarded verbatim as `--args <json>`. Must be an object.
    #[serde(default)]
    args: Option<serde_json::Value>,
}

/// What a launch answers: fixed text, never the CLI's output.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct Launched {
    launch: Template,
}

/// The launch `body` asks for, judged as axum's `Json` judges one: refused
/// (415) unless it is sent as JSON, (400) when it is not JSON, and (422)
/// when it is not a launch, each with fixed text (the route is an export:
/// none of serde's message, which quotes the body, is answered). Called
/// only for a principal that may launch: a `serde_json` value takes 60 to
/// 120 times its text, so no one else makes the bridge parse a body.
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
        return Err(CloudResponse::error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            blut_types::template!("send the launch as application/json"),
        ));
    }
    serde_json::from_slice(body).map_err(|e| match e.classify() {
        serde_json::error::Category::Data => CloudResponse::error(
            StatusCode::UNPROCESSABLE_ENTITY,
            blut_types::template!("not a run request"),
        ),
        _ => CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("not a run request"),
        ),
    })
}

/// `POST /api/jobs`: run a recipe. Authorized before its body is parsed
/// ([`launch_request`]). Judged first, with the folder the CLI runs in as
/// the base its relative paths name files under, then run as `recipe run
/// --require-open`, so the CLI's own judgement is the authority: the answer
/// waits for its verdict ([`cli_verdict`]), and its refusal
/// ([`EXIT_NOT_OPEN`]) is 403 with fixed text. A CLI that says nothing
/// within [`LAUNCH_VERDICT_WAIT`] is answered 202 `judging`, never
/// `started`. No CLI output is relayed (its log stays beside the audit
/// trail).
pub(crate) async fn run_recipe(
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
        return CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("invalid recipe name"),
        );
    }
    let args = req.args.unwrap_or_else(|| serde_json::json!({}));
    if !args.is_object() {
        return CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("args must be a JSON object"),
        );
    }
    let Ok(mut cmd) = bridge.command(&state) else {
        return CloudResponse::error(StatusCode::BAD_GATEWAY, NOT_STARTED);
    };
    // The base: the folder the CLI runs in, the GUI's launcher's or this
    // server's.
    let base = match cmd.get_current_dir() {
        Some(dir) => dir.to_path_buf(),
        None => match std::env::current_dir() {
            Ok(dir) => dir,
            Err(_) => return CloudResponse::refused(),
        },
    };
    let judged = serde_json::json!({ "recipe": req.recipe, "args": args });
    match on_boundary(&state, move |_, b| {
        launch_is_open(b, blut::custody::Origin::RecipeArgs, &judged, &base)
    })
    .await
    {
        Ok(true) => {}
        Ok(false) => return CloudResponse::error(StatusCode::FORBIDDEN, LAUNCH_REFUSED),
        Err(refused) => return refused,
    }
    // Launch DETACHED through the CLI — the run must outlive this server, and
    // args travel as one argv element (never a shell), so there is nothing to
    // inject into. Output goes to a per-launch log beside the audit trail.
    let logs = state
        .audit_path
        .parent()
        .map(|d| d.join("web-launches"))
        .unwrap_or_else(|| PathBuf::from("web-launches"));
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // A log of its own, never one another launch writes to: the verdict is
    // read from it.
    let mut nonce = [0u8; 8];
    if getrandom::getrandom(&mut nonce).is_err() {
        return CloudResponse::error(StatusCode::INTERNAL_SERVER_ERROR, NOT_STARTED);
    }
    let log_path = logs.join(format!(
        "{started}-{}-{}.log",
        faster_hex::hex_string(&nonce),
        req.recipe
    ));
    let log = std::fs::create_dir_all(&logs)
        .and_then(|()| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&log_path)
        })
        .and_then(|log| Ok((log.try_clone()?, log)));
    let Ok((log, log_err)) = log else {
        return CloudResponse::error(StatusCode::INTERNAL_SERVER_ERROR, NOT_STARTED);
    };
    cmd.arg("recipe")
        .arg("run")
        .arg(&req.recipe)
        .arg("--args")
        .arg(args.to_string())
        .arg(REQUIRE_OPEN)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0); // survive this server's exit / signals
    }
    let Ok(mut child) = tokio::process::Command::from(cmd).spawn() else {
        return CloudResponse::error(StatusCode::BAD_GATEWAY, NOT_STARTED);
    };
    // The CLI judges the launch before it starts anything, and says so.
    let verdict = cli_verdict(&mut child, &log_path, LAUNCH_VERDICT_WAIT).await;
    if !matches!(child.try_wait(), Ok(Some(_))) {
        // Reap it when it ends; it outlives this answer.
        tokio::spawn(async move {
            let _ = child.wait().await;
        });
    }
    let launched =
        |launch: Template| CloudResponse::json_with(StatusCode::ACCEPTED, &Launched { launch });
    match verdict {
        Ok(CliVerdict::Refused) => CloudResponse::error(StatusCode::FORBIDDEN, LAUNCH_REFUSED),
        Ok(CliVerdict::Failed) => CloudResponse::error(
            StatusCode::BAD_GATEWAY,
            blut_types::template!("the launch failed; its log is on this host"),
        ),
        Err(_) => CloudResponse::error(StatusCode::BAD_GATEWAY, NOT_STARTED),
        Ok(CliVerdict::Open) => launched(blut_types::template!("started")),
        Ok(CliVerdict::Pending) => launched(blut_types::template!("judging")),
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct CancelRequest {
    /// Grace period before SIGKILL, e.g. `"10s"` (the CLI's default).
    grace: Option<String>,
}

/// What a cancel answers: the admitted job and fixed text.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct Cancelled {
    job: Open<token::Job>,
    message: Template,
}

/// `POST /api/jobs/{id}/cancel`: the job is resolved among the jobs the
/// boundary admits (its id, or a prefix of exactly one): the CLI's own
/// matching would see the withheld jobs too, and its errors name them.
pub(crate) async fn cancel_job(
    State(state): State<AppState>,
    AxPath(id): AxPath<String>,
    axum::Extension(MaybePrincipal(principal)): axum::Extension<MaybePrincipal>,
    axum::Extension(bridge): axum::Extension<Bridge>,
    body: Option<Json<CancelRequest>>,
) -> Response {
    if principal.is_none() {
        // Anonymous changes nothing: refused before the boundary is built
        // or an audit row written ([`enforce_bridge`]).
        return CloudResponse::error(StatusCode::FORBIDDEN, NOT_PERMITTED);
    }
    if !valid_name(&id) {
        return CloudResponse::error(StatusCode::BAD_REQUEST, INVALID_JOB_ID);
    }
    let grace = body.and_then(|Json(b)| b.grace);
    if let Some(g) = &grace
        && (g.is_empty() || !g.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        return CloudResponse::error(
            StatusCode::BAD_REQUEST,
            blut_types::template!("invalid grace duration"),
        );
    }
    let resolved = on_boundary(&state, move |_, b| {
        let mut matches = Vec::new();
        for (job, _) in admitted_jobs(b)? {
            if job.as_str() == id {
                matches = vec![job];
                break;
            }
            if job.as_str().starts_with(&id) {
                matches.push(job);
            }
        }
        // The tenant the one match runs in.
        let tenant = match matches.as_slice() {
            [one] => b.job_tenant(one.as_str())?,
            _ => None,
        };
        Ok((matches, tenant))
    })
    .await;
    let (job, target) = match resolved {
        Ok((mut matches, Some(tenant))) if matches.len() == 1 => (matches.remove(0), tenant),
        Ok((matches, _)) => {
            // Audited like every attempt, then refused.
            if let Err(deny) = enforce_bridge(
                &state,
                principal.as_ref(),
                blut::rbac::Action::Cancel,
                &blut::tenant::Tenant::default(),
            ) {
                return deny;
            }
            return if matches.len() > 1 {
                CloudResponse::error(
                    StatusCode::BAD_REQUEST,
                    blut_types::template!("that is a prefix of several jobs; give more of the id"),
                )
            } else {
                CloudResponse::not_found(NO_SUCH_JOB)
            };
        }
        Err(refused) => return refused,
    };
    // Authorised against the job's own tenant (an admitted job's is never
    // restricted).
    if let Err(deny) = enforce_bridge(
        &state,
        principal.as_ref(),
        blut::rbac::Action::Cancel,
        &target,
    ) {
        return deny;
    }
    let Ok(cmd) = bridge.command(&state) else {
        return CloudResponse::error(StatusCode::BAD_GATEWAY, NOT_STARTED);
    };
    let mut cmd = tokio::process::Command::from(cmd);
    cmd.arg("cancel").arg(job.as_str());
    if let Some(g) = grace {
        cmd.arg("--grace").arg(g);
    }
    // The CLI's output is never relayed: it is a local view (C7).
    match cmd.output().await {
        Ok(out) if out.status.success() => CloudResponse::json(&Cancelled {
            job,
            message: blut_types::template!("cancel requested"),
        }),
        Ok(_) => CloudResponse::json_with(
            StatusCode::BAD_GATEWAY,
            &Cancelled {
                job,
                message: blut_types::template!("the cancel did not complete"),
            },
        ),
        Err(_) => CloudResponse::error(
            StatusCode::BAD_GATEWAY,
            blut_types::template!("the cancel could not be started"),
        ),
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

pub(crate) async fn ui_index() -> Response {
    DASHBOARD.respond()
}

pub(crate) async fn ui_asset(AxPath(path): AxPath<String>) -> Response {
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
/// name given, as in 0.4 (no GUI: its routes say it is off; see
/// [`build_app`]).
pub fn build_router(state: AppState) -> Router {
    routes::app(state, Bridge::default(), None, None)
}

/// The whole server: [`build_router`]'s read side and exec bridge, plus the
/// 0.5 GUI routes when `gui` is given (`--workspace`), or the routes that
/// say the GUI is off (docs/GUI.md). With the GUI, the exec bridge starts
/// the GUI's CLI through the GUI's launcher, as the GUI's runs do. Every
/// route is `routes::ROUTES`'s.
pub fn build_app(state: AppState, gui: Option<gui::GuiState>) -> Router {
    build_app_with(state, gui, None)
}

/// [`build_app`], and the Computer page's controls ([`host`]): on with the
/// GUI, behind its guard, or on alone when `computer` is given
/// (`--computer`); else the routes that say they are off. Given beside a
/// GUI that clients on other machines may use, `computer` serves the typed
/// answers, whatever it was built with (O18).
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
            let computer = match computer {
                Some(computer) => computer.beside(&gui),
                None => host::Computer::of_gui(&state, gui.clone()),
            };
            routes::app(state, bridge, Some(gui), Some(Arc::new(computer)))
        }
        None => routes::app(state, Bridge::default(), None, computer.map(Arc::new)),
    }
}

/// Serve `app` on `listener`, recording the bound address for the site
/// check of every route (`routes::site_guard`) and each connection's peer
/// address for it and the GUI guard, which accepts a loopback host name only from a loopback
/// peer (docs/GUI.md §2). An answer without a stamp is refused here too,
/// whatever was added to `app` after it was built.
pub async fn serve(listener: tokio::net::TcpListener, app: Router) -> std::io::Result<()> {
    let local = listener.local_addr()?;
    axum::serve(
        listener,
        routes::served(app, local).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::util::ServiceExt;

    pub(crate) fn state(tokens: Option<blut::rbac::TokenStore>) -> AppState {
        AppState {
            tokens: tokens.map(Arc::new),
            lineage_path: None,
            cli: PathBuf::from("blut"),
            audit_path: std::env::temp_dir().join("blut-web-test-audit.jsonl"),
            triggers: Arc::new(blut::trigger::TriggerConfig::default()),
        }
    }

    /// R2.6: before the signature was checked, a webhook request learned
    /// the owner's configuration from the answer: 404 for a trigger not
    /// configured or not enabled, 500 for one with a bad tenant or a
    /// restricted one misclassified, 401 for one whose key is missing.
    /// Until a request verifies against its trigger's key, every trigger,
    /// and none, answers the same bytes.
    #[tokio::test]
    async fn an_unverified_webhook_request_learns_nothing_of_the_configuration() {
        let config = blut::trigger::TriggerConfig::parse(
            r#"
[[trigger]]
name = "off.v1"
plan = "p"
tenant = "shared"

[[trigger]]
name = "unkeyed.v1"
plan = "p"
tenant = "shared"
webhook_secret = { name = "BLUT_R26_NEVER_SET_KEY" }

[[trigger]]
name = "badtenant.v1"
plan = "p"
tenant = "Not a tenant!"
webhook_secret = { name = "BLUT_R26_NEVER_SET_KEY" }

[[trigger]]
name = "misclassed.v1"
plan = "p"
tenant = "clinical"
data_class = "Internal"
webhook_secret = { name = "BLUT_R26_NEVER_SET_KEY" }
"#,
        )
        .unwrap();
        let mut app_state = state(None);
        app_state.triggers = Arc::new(config);
        let app = build_router(app_state);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let mut answers = Vec::new();
        for trigger in [
            "absent.v1",
            "off.v1",
            "unkeyed.v1",
            "badtenant.v1",
            "misclassed.v1",
        ] {
            for (timestamp, signature) in [
                (None, None),
                (Some(now.to_string()), None),
                (
                    Some(now.to_string()),
                    Some(format!("sha256={}", "0".repeat(64))),
                ),
                (
                    Some("1".to_string()),
                    Some(format!("sha256={}", "0".repeat(64))),
                ),
            ] {
                let mut request = Request::post(format!("/events/{trigger}"))
                    .header("content-type", "application/json");
                if let Some(timestamp) = &timestamp {
                    request = request.header("x-blut-timestamp", timestamp);
                }
                if let Some(signature) = &signature {
                    request = request.header("x-blut-signature", signature);
                }
                let response = app
                    .clone()
                    .oneshot(request.body(Body::from(r#"{"kind":"x"}"#)).unwrap())
                    .await
                    .unwrap();
                let status = response.status();
                let body = axum::body::to_bytes(response.into_body(), 1 << 16)
                    .await
                    .unwrap();
                answers.push((trigger, status, body));
            }
        }
        let (_, status, body) = answers[0].clone();
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(&body[..], br#"{"error":"webhook request refused"}"#);
        for (trigger, other_status, other_body) in &answers {
            assert_eq!(
                (*other_status, other_body),
                (status, &body),
                "{trigger} answered differently"
            );
        }
    }

    /// LG-2.5: a webhook body was parsed before the signature was checked,
    /// so a body that was not a JSON object got 400 where a well-formed one
    /// got 401: the split told an unsigned caller a stage was passed, and any
    /// caller could make the server parse up to axum's 2 MiB limit. The body
    /// is now read (at most `WEBHOOK_BODY_MAX` bytes) and parsed only once its
    /// signature verifies. An unsigned or wrongly signed request answers the
    /// same bytes whatever its body: an event, not JSON, not an object,
    /// empty, or longer than the bound.
    #[tokio::test]
    async fn an_unverified_webhook_request_answers_alike_whatever_its_body() {
        use hmac::{Hmac, Mac as _};
        let config = blut::trigger::TriggerConfig::parse(
            r#"
[[trigger]]
name = "unkeyed.v1"
plan = "p"
tenant = "shared"
webhook_secret = { name = "BLUT_LG25_NEVER_SET_KEY" }
"#,
        )
        .unwrap();
        let mut app_state = state(None);
        app_state.triggers = Arc::new(config);
        let app = build_router(app_state);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .to_string();
        let bodies: Vec<Vec<u8>> = vec![
            br#"{"kind":"x"}"#.to_vec(),
            b"not json".to_vec(),
            b"[1,2]".to_vec(),
            Vec::new(),
            vec![b'x'; super::WEBHOOK_BODY_MAX + 1],
            format!(r#"{{"kind":"x","pad":"{}"}}"#, "a".repeat(3 << 20)).into_bytes(),
        ];
        let mut answers = 0;
        for trigger in ["absent.v1", "unkeyed.v1"] {
            for body in &bodies {
                let mut mac = Hmac::<sha2::Sha256>::new_from_slice(b"not-the-key").unwrap();
                mac.update(now.as_bytes());
                mac.update(b".");
                mac.update(body);
                let wrong = faster_hex::hex_string(&mac.finalize().into_bytes());
                for signature in [
                    None,
                    Some(format!("sha256={}", "0".repeat(64))),
                    Some(format!("sha256={wrong}")),
                ] {
                    let mut request = Request::post(format!("/events/{trigger}"))
                        .header("content-type", "application/json")
                        .header("x-blut-timestamp", &now);
                    if let Some(signature) = &signature {
                        request = request.header("x-blut-signature", signature);
                    }
                    let response = app
                        .clone()
                        .oneshot(request.body(Body::from(body.clone())).unwrap())
                        .await
                        .unwrap();
                    let status = response.status();
                    let text = axum::body::to_bytes(response.into_body(), 1 << 16)
                        .await
                        .unwrap();
                    let case = format!("{trigger}, {signature:?}, a body of {} bytes", body.len());
                    assert_eq!(status, StatusCode::UNAUTHORIZED, "{case}");
                    assert_eq!(
                        &text[..],
                        br#"{"error":"webhook request refused"}"#,
                        "{case}"
                    );
                    answers += 1;
                }
            }
        }
        assert_eq!(answers, 36);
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

    /// The local readers fail clippy in this crate: each is in
    /// `clippy.toml`'s `disallowed-methods`, and every `#[allow]` of one
    /// sits at an admission site, beside a call it admits row by row.
    #[test]
    fn local_only_readers_fail_clippy_in_blut_web() {
        let toml = include_str!("../clippy.toml");
        for reader in [
            "blut::jobs::list_jobs",
            "blut::jobs::read_status",
            "blut::jobs::read_status_lines",
            "blut::jobs::tail_log",
            "blut::jobs::read_tenant",
            "blut::queue::snapshot",
            "blut::queue::snapshot_with",
            "blut::queue::snapshot_admitted",
            "blut::queue::waiting_order",
            "blut::jobs::open_progress",
            "blut::lineage_db::LineageDb::runs_for_experiment_tenant",
            "blut::lineage_db::LineageDb::top_runs_by_metric",
            "blut::lineage_db::LineageDb::metric_series",
            "blut::lineage_db::LineageDb::final_metrics",
            "blut::lineage_db::LineageDb::params",
            "blut::lineage_db::LineageDb::graph_upstream",
            "blut::lineage_db::LineageDb::model_card",
            "blut::lineage_db::LineageDb::run_diff",
            "blut::lineage_db::LineageDb::all_runs",
        ] {
            assert!(
                toml.contains(&format!("path = \"{reader}\"")),
                "{reader} is not disallowed"
            );
        }
        let sites: Vec<(&str, &str)> = vec![
            ("lib.rs", include_str!("lib.rs")),
            ("queue.rs", include_str!("queue.rs")),
        ];
        let mut allows = 0;
        for (file, text) in sites {
            let code = text.split("#[cfg(test)]").next().unwrap();
            let lines: Vec<&str> = code.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                if line.contains("allow(clippy::disallowed_methods)") {
                    allows += 1;
                    let next = lines.get(i + 1).copied().unwrap_or_default();
                    assert!(
                        next.contains("list_jobs()")
                            || next.contains("open_progress(&summary.id)")
                            || next.contains("snapshot_with(")
                            || next.contains("snapshot_admitted(")
                            || next.contains("waiting_order()"),
                        "{file}:{}: an allow that admits nothing: {next}",
                        i + 1
                    );
                }
            }
        }
        assert_eq!(allows, 4, "the admission sites");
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
    async fn a_lineage_view_refuses_until_it_has_a_cloud_type() {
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
        // No lineage view has a cloud type yet: each refuses, with the one
        // fixed text, never a 500.
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(res.into_body(), 1 << 16)
            .await
            .unwrap();
        assert_eq!(&body[..], br#"{"error":"export refused"}"#);
    }

    #[tokio::test]
    async fn anonymous_mutation_is_refused_before_the_boundary_or_the_audit() {
        // Loopback dev mode (no token store): reads are open, mutations are
        // NOT. Anonymous is a viewer, so the refusal is certain: it is made
        // before an audit row is written or the export boundary is built,
        // so a page that makes the browser post here in a loop costs
        // neither disk nor store reads (W1).
        let td = tempfile::tempdir().unwrap();
        let audit = td.path().join("audit.jsonl");
        let mut st = state(None);
        st.audit_path = audit.clone();
        // A lineage store that cannot be opened: a cancel that built the
        // boundary would answer 503, not 403.
        let blocker = td.path().join("not-a-dir");
        std::fs::write(&blocker, b"").unwrap();
        st.lineage_path = Some(blocker.join("lineage.db"));
        let app = build_router(st);
        for req in [
            Request::post("/api/jobs")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"recipe":"anything"}"#))
                .unwrap(),
            Request::post("/api/jobs/j123/cancel")
                .body(Body::empty())
                .unwrap(),
        ] {
            let res = app.clone().oneshot(req).await.unwrap();
            assert_eq!(res.status(), StatusCode::FORBIDDEN);
        }
        assert!(!audit.exists(), "an anonymous refusal writes no audit row");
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
