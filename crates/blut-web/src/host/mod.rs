// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Computer page (docs/GUI.md, "The Computer page"): who has this
//! machine's GPU, and the buttons that take it from training or give it
//! back. It reads and changes presence through the same CLI a person types
//! (`blut host presence show | set | clear`) and never links the engine's
//! executor.
//!
//! | Route | Does |
//! |---|---|
//! | `GET /host` | the page ([`page`]): static, served whether or not its controls are on |
//! | `GET /api/host/session` | who the token is, and whether it may change presence |
//! | `GET /api/host/presence` | `<cli> host presence show --json`, read into [`view::PresenceView`], its GPU jobs through the export boundary |
//! | `POST /api/host/presence` | one [`view::ChangeRequest`]: `take` (`set present --for DUR --release MODE`), `give-back` (`set away --for DUR`) or `automatic` (`clear`) |
//!
//! **Off unless asked for.** The `/api/host` routes are on with the GUI
//! (`--workspace`), behind its guard and its launch token, or alone with
//! `--computer` ([`Computer::standalone`]), loopback only, with a launch token
//! of their own. Off, they answer 404 with how to turn them on ([`OFF`]).
//! `blut-web open` ([`open`]) starts a server with `--computer` when none is
//! up and opens the page with its token.
//!
//! **The guard** is the GUI's ([`security::guard_with`]): the host name, the
//! fetch metadata and the origin, then the launch token (the local operator)
//! or a store token. A change authorizes `host_presence` (operator) with
//! `rbac::enforce`, audited allow or deny, before the body is read; then it
//! takes one of [`CONCURRENT_INTAKE`] intake slots and reads at most
//! [`BODY_LIMIT`] bytes of JSON within [`BODY_TIMEOUT`] (408 after), and
//! only then takes the one slot the CLI runs in. Only a few reads and one
//! change run at once; a request that finds no free slot is refused (503).
//!
//! **No count of what is withheld.** The view drops the host-wide count of
//! frozen nodes, which counts jobs the boundary withholds. What else it
//! serves is host configuration (caps, release mode), readings (idle time,
//! the lock, a trigger's metric) and the override, none drawn from jobs, and
//! the GPU jobs the boundary allows.
//!
//! **The CLI's answer is untrusted.** It is read within a time and size limit
//! ([`cli`]), parsed into typed structs and served only as they serialize
//! ([`view`]), with `<`, `>` and `&` escaped; a CLI failure answers a fixed
//! text and its stderr stays in the local log.
//!
//! **The web is an export surface.** A GPU job names a job, so the view is
//! served through the export boundary: a job the boundary withholds is left
//! out, uncounted (D7), and the rest of the view passes its redaction. The
//! page says so in a fixed sentence, whether or not a job was left out.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use blut::rbac::{Action, Principal};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::gui::security::{self, Access, AccessConfig, GuiPrincipal, LaunchToken};
use crate::gui::{ApiError, GuiState};

pub mod cli;
pub mod open;
pub mod page;
pub mod view;

/// What every `/api/host` route answers when the controls are off.
pub const OFF: &str = "the Computer page's controls are off: start blut-web with --computer \
                       (or --workspace), or run `blut-web open`";

/// The largest request body a change reads.
pub const BODY_LIMIT: usize = 1024;

/// How long a change's body has to arrive.
pub const BODY_TIMEOUT: Duration = Duration::from_secs(5);

/// Presence reads at once.
pub const CONCURRENT_READS: usize = 4;

/// Change requests whose bodies are read at once.
pub const CONCURRENT_INTAKE: usize = 4;

/// Presence changes at once.
pub const CONCURRENT_CHANGES: usize = 1;

/// At most `n` of one kind of work at once; a request that finds none free
/// is refused, not queued.
#[derive(Debug, Clone)]
struct Slots {
    what: &'static str,
    semaphore: Arc<Semaphore>,
}

impl Slots {
    fn new(what: &'static str, n: usize) -> Self {
        Self {
            what,
            semaphore: Arc::new(Semaphore::new(n)),
        }
    }

    fn take(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        self.semaphore.clone().try_acquire_owned().map_err(|_| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "blut-web is busy with {} already; try again in a moment",
                    self.what
                ),
            )
        })
    }
}

/// Whose guard and whose CLI the routes use.
enum Mode {
    /// The GUI's: its access rules, and its CLI started through its launcher.
    Gui(Arc<GuiState>),
    /// Their own (`--computer` without the GUI): loopback only, and the CLI
    /// started by the name given, as the exec bridge does without the GUI.
    Alone(Box<Access>),
}

/// Everything the `/api/host` routes need. Built once at start-up.
pub struct Computer {
    app: crate::AppState,
    mode: Mode,
    audit_path: PathBuf,
    state_dir: PathBuf,
    reads: Slots,
    intake: Slots,
    changes: Slots,
    timeout: Duration,
    body_timeout: Duration,
}

impl std::fmt::Debug for Computer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Computer")
            .field("gui", &matches!(self.mode, Mode::Gui(_)))
            .field("audit_path", &self.audit_path)
            .field("state_dir", &self.state_dir)
            .finish_non_exhaustive()
    }
}

/// Create `dir` if needed, private to this user, and canonical.
fn private_dir(dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    dir.canonicalize()
}

impl Computer {
    /// The controls without the GUI (`--computer`), for a server whose read
    /// side is `app`, bound to `bind`, with the launch token `token`.
    /// Refused on an address that is not loopback: they change who has this
    /// machine's GPU. Their private files (the launch URL) go to `web-gui/`
    /// beside the audit log, as the GUI's do.
    pub fn standalone(
        app: &crate::AppState,
        bind: SocketAddr,
        token: LaunchToken,
    ) -> Result<Self, String> {
        if !bind.ip().is_loopback() {
            return Err(format!(
                "refusing to serve the Computer page's controls on {bind}: they change who has \
                 this machine's GPU. Bind a loopback address (the default is 127.0.0.1:7838)"
            ));
        }
        let access = Access::new(
            &AccessConfig {
                bind,
                allow_remote: false,
                public_origin: None,
            },
            app.tokens.clone(),
            token,
        )?;
        let dir = app
            .audit_path
            .parent()
            .map(|d| d.join("web-gui"))
            .unwrap_or_else(|| PathBuf::from("web-gui"));
        let state_dir =
            private_dir(&dir).map_err(|e| format!("state dir {}: {e}", dir.display()))?;
        Ok(Self::new(app, Mode::Alone(Box::new(access)), state_dir))
    }

    /// The controls with the GUI: its guard, its launch token, its CLI.
    pub fn of_gui(app: &crate::AppState, gui: Arc<GuiState>) -> Self {
        let state_dir = gui.state_dir.clone();
        let mut computer = Self::new(app, Mode::Gui(gui.clone()), state_dir);
        computer.audit_path = gui.audit_path.clone();
        computer
    }

    fn new(app: &crate::AppState, mode: Mode, state_dir: PathBuf) -> Self {
        Self {
            app: app.clone(),
            mode,
            audit_path: app.audit_path.clone(),
            state_dir,
            reads: Slots::new("presence reads", CONCURRENT_READS),
            intake: Slots::new("change requests", CONCURRENT_INTAKE),
            changes: Slots::new("a presence change", CONCURRENT_CHANGES),
            timeout: cli::TIMEOUT,
            body_timeout: BODY_TIMEOUT,
        }
    }

    /// This, with the CLI given `timeout` instead of [`cli::TIMEOUT`].
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// This, with a change's body given `timeout` to arrive instead of
    /// [`BODY_TIMEOUT`].
    pub fn with_body_timeout(mut self, timeout: Duration) -> Self {
        self.body_timeout = timeout;
        self
    }

    /// The access rules of the routes.
    pub fn access(&self) -> &Access {
        match &self.mode {
            Mode::Gui(gui) => &gui.access,
            Mode::Alone(access) => access,
        }
    }

    /// The private directory the launch URL is written to.
    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    /// The page's URL with the launch token in its fragment.
    pub fn launch_url(&self) -> String {
        self.access().url_for("/host")
    }

    /// Tell the operator how to open the page: [`open::announce`].
    pub fn announce(&self, port: u16) -> std::io::Result<PathBuf> {
        open::announce(&self.state_dir, self.access(), port)
    }

    /// A command for the CLI: the GUI's, through its launcher, or `--cli`
    /// by the name given.
    fn command(&self) -> Result<std::process::Command, ApiError> {
        match &self.mode {
            Mode::Gui(gui) => gui
                .launcher
                .command(&gui.cli)
                .map_err(|_| ApiError::new(StatusCode::BAD_GATEWAY, cli::Failed::Start.text())),
            Mode::Alone(_) => Ok(std::process::Command::new(&self.app.cli)),
        }
    }
}

async fn guard(State(computer): State<Arc<Computer>>, request: Request, next: Next) -> Response {
    security::guard_with(computer.access(), request, next).await
}

/// The `/api/host` routes, behind the guard.
pub fn router(computer: Arc<Computer>) -> Router {
    Router::new()
        .route("/api/host/session", get(session))
        .route("/api/host/presence", get(show).post(change))
        .route_layer(axum::middleware::from_fn_with_state(
            computer.clone(),
            guard,
        ))
        .with_state(computer)
}

async fn off() -> Response {
    ApiError::new(StatusCode::NOT_FOUND, OFF).into_response()
}

/// Every `/api/host` route, answering [`OFF`].
pub fn off_router() -> Router {
    Router::new().route("/api/host/{*rest}", any(off))
}

/// Whether `principal` may change presence (no audit row: the change itself
/// is audited).
fn may_change(principal: &Principal) -> bool {
    blut::rbac::authorize(
        Some(principal),
        Action::HostPresence,
        &blut::tenant::Tenant::default(),
    )
    .allowed
}

/// `GET /api/host/session`: who the token is, and whether it may change
/// presence. The page asks first, to tell a wrong token from controls that
/// are off.
async fn session(
    axum::Extension(GuiPrincipal(principal)): axum::Extension<GuiPrincipal>,
) -> Response {
    axum::Json(serde_json::json!({
        "principal": principal.token_id,
        "role": principal.role.as_str(),
        "may_change": may_change(&principal),
    }))
    .into_response()
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// `body` (JSON text) as an answer, with `<`, `>` and `&` escaped.
fn json_text(status: StatusCode, body: &str) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        view::markup_safe(body),
    )
        .into_response()
}

/// `GET /api/host/presence`.
async fn show(State(computer): State<Arc<Computer>>) -> Response {
    let read = read_view(&computer).await;
    let now = now_unix_ms();
    // The boundary first: a host whose stores refuse every export refuses
    // this view whatever the CLI said, and a failed read is answered only
    // when the stores can be read.
    crate::exported(&computer.app, move |b| {
        let mut view = match read {
            Ok(view) => view,
            Err(e) => return Ok(e.into_response()),
        };
        let mut kept = Vec::new();
        for job in std::mem::take(&mut view.gpu_jobs.0) {
            if b.allows(blut::export::Subject::Job(job.job.as_str()))? {
                kept.push(job);
            }
        }
        view.gpu_jobs.0 = kept;
        view.now_unix_ms = Some(now);
        Ok(json_text(StatusCode::OK, &b.export_json(&view)?))
    })
    .await
    .unwrap_or_else(|response| response)
}

/// `<cli> host presence show --json`, in a read slot, as a view.
async fn read_view(computer: &Computer) -> Result<view::PresenceView, ApiError> {
    let _slot = computer.reads.take()?;
    let args = ["host", "presence", "show", "--json"].map(std::ffi::OsString::from);
    let ran = cli::run(computer.command()?, &args, computer.timeout)
        .await
        .map_err(|f| ApiError::new(StatusCode::BAD_GATEWAY, f.text()))?;
    if ran.code != Some(0) {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "`host presence show` failed; blut-web's log says why",
        ));
    }
    view::parse_show(&ran.stdout).map_err(|u| ApiError::new(StatusCode::BAD_GATEWAY, u.0))
}

/// `POST /api/host/presence`.
async fn change(
    State(computer): State<Arc<Computer>>,
    axum::Extension(GuiPrincipal(principal)): axum::Extension<GuiPrincipal>,
    request: Request,
) -> Response {
    match change_presence(&computer, &principal, request).await {
        Ok(response) => response,
        Err(e) => e.into_response(),
    }
}

async fn change_presence(
    computer: &Computer,
    principal: &Principal,
    request: Request,
) -> Result<Response, ApiError> {
    // Authorized and audited before anything else, the body included.
    let now = i64::try_from(now_unix_ms() / 1000).unwrap_or(i64::MAX);
    let decision = blut::rbac::enforce(
        Some(principal),
        Action::HostPresence,
        &blut::tenant::Tenant::default(),
        &computer.audit_path,
        now,
    );
    if !decision.allowed {
        return Err(ApiError::new(StatusCode::FORBIDDEN, decision.reason));
    }
    // An intake slot before the body is read, so a flood holds nothing,
    // and the body within `body_timeout`, so a stalled one holds its intake
    // slot that long at most and never the CLI's.
    let request: view::ChangeRequest = {
        let _intake = computer.intake.take()?;
        tokio::time::timeout(computer.body_timeout, json_body(request))
            .await
            .map_err(|_| {
                ApiError::new(
                    StatusCode::REQUEST_TIMEOUT,
                    "the request body did not arrive in time",
                )
            })??
    };
    // The CLI's slot, only around the CLI, itself within its time limit.
    let _slot = computer.changes.take()?;
    let reason = format!("blut-web Computer page ({})", principal.token_id);
    let argv = request
        .argv(&reason)
        .map_err(|view::BadRequest(why)| ApiError::new(StatusCode::BAD_REQUEST, why))?;
    let ran = cli::run(computer.command()?, &argv, computer.timeout)
        .await
        .map_err(|f| ApiError::new(StatusCode::BAD_GATEWAY, f.text()))?;
    if ran.code != Some(0) {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            "the CLI refused the change; blut-web's log says why",
        ));
    }
    let changed = view::parse_changed(&request, &ran.stdout)
        .map_err(|u| ApiError::new(StatusCode::BAD_GATEWAY, u.0))?;
    tracing::info!(
        target: "blut_web::host",
        principal = %principal.token_id,
        action = changed.action,
        "presence changed"
    );
    let text = serde_json::to_string(&changed)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "could not answer"))?;
    Ok(json_text(StatusCode::OK, &text))
}

/// The request body as a [`view::ChangeRequest`]: `application/json`, at
/// most [`BODY_LIMIT`] bytes. The refusals name nothing the client sent.
async fn json_body(request: Request) -> Result<view::ChangeRequest, ApiError> {
    let is_json = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"));
    if !is_json {
        return Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "send the request body as application/json",
        ));
    }
    let bytes = axum::body::to_bytes(request.into_body(), BODY_LIMIT)
        .await
        .map_err(|e| {
            if e.into_inner()
                .downcast_ref::<http_body_util::LengthLimitError>()
                .is_some()
            {
                ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("the request body is over {BODY_LIMIT} bytes"),
                )
            } else {
                ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "the request body could not be read",
                )
            }
        })?;
    serde_json::from_slice(&bytes).map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "the request body is not a change the Computer page makes",
        )
    })
}
