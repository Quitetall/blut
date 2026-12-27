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
//! | `GET /api/host/presence` | `<cli> host presence show --json`, read into [`view::PresenceView`] and served whole to the launch token on a server only this machine reaches ([`local`]), else as it leaves the box ([`cloud::PresenceCloud`]) |
//! | `POST /api/host/presence` | one [`view::ChangeRequest`]: `take` (`set present --for DUR --release MODE`), `give-back` (`set away --for DUR`) or `automatic` (`clear`) |
//! | `GET /api/host/outside` | the slot wrappers' outside jobs (`blut::queue::outside`), to the owner only ([`local::outside`]); anyone else gets [`OUTSIDE_LOCAL_ONLY`], with nothing read |
//!
//! **Off unless asked for.** The `/api/host` routes are on with the GUI
//! (`--workspace`), behind its guard and its launch token, or alone with
//! `--computer` ([`Computer::standalone`]), loopback only, with a launch token
//! of their own, for this machine only: there is no `--allow-remote-gui`
//! without `--workspace`, and no proxy may stand in front of them. Off, they
//! answer 404 with how to turn them on ([`OFF`]). Like every route, they
//! are mounted from the route table (`crate::routes::ROUTES`) with the
//! class `WEB_ROUTES` gives them.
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
//! serves is host configuration (caps, release mode), readings and the
//! override, none drawn from jobs, and the GPU jobs the boundary admits.
//!
//! **The CLI's answer is untrusted.** It is read within a time and size limit
//! ([`cli`]) and parsed into typed structs ([`view`]); a CLI failure answers
//! a fixed text and its stderr stays in the local log.
//!
//! **Local to the owner on this machine, the allowlist to anyone else**
//! (owner decision O18, docs/EXPORT_BOUNDARY.md §8, §11). Whether a client
//! on another machine can reach the server is decided once, at start-up,
//! from its bind and `--allow-remote-gui` (`gui::remote_clients`), never
//! from a request: a [`Computer`] holds a [`ThisMachineOnly`] only on a
//! loopback bind without the flag, and never when it is served beside a GUI
//! that other machines may use. A request can only narrow what it gets.
//!
//! - The owner ([`local::Owner`]: the launch token, which the guard marks
//!   [`ByLaunchToken`], on a server holding a [`ThisMachineOnly`], in a
//!   request with no proxy header, [`local::PROXY_HEADERS`]) gets a local
//!   view ([`local`]): the view and a change's answer are served whole,
//!   free text and every GPU job included, and the stores are not asked.
//! - Anyone else (a store token, whatever its id or role; a request a proxy
//!   forwarded; any client of a server with another bind or
//!   `--allow-remote-gui`) gets the export: `/api/host/presence` is an
//!   export route, and each answer is a cloud value ([`cloud`]) answered
//!   through `CloudResponse`. A job leaves only when the boundary admits
//!   it, and is left out, uncounted (D7), when it does not; the host's
//!   numbers leave from a row admitted for the `default` tenant the page
//!   acts in; names leave only as names of a closed grammar, and free text
//!   (a `why`, the override's `by` and `reason`, a profile's summary)
//!   never. Where the stores refuse, the view and a change are refused
//!   (503) before anything else.
//!
//! Every refusal is fixed text, on either server. The page reads which
//! answer it got (`"local": true`) and says, in a fixed sentence, either
//! that it shows everything or that a job it may not name is left out.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use blut::rbac::{Action, Principal};
use blut_types::cloud::Template;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::CloudResponse;
use crate::gui::security::{self, Access, AccessConfig, ByLaunchToken, GuiPrincipal, LaunchToken};
use crate::gui::{ApiError, GuiState, ThisMachineOnly};

pub mod cli;
pub mod cloud;
pub mod local;
pub mod open;
pub mod page;
pub mod view;

/// What every `/api/host` route answers when the controls are off.
pub const OFF: &str = "the Computer page's controls are off: start blut-web with --computer \
                       (or --workspace), or run `blut-web open`";

/// What `GET /api/host/outside` answers anyone but the owner on a server
/// only this machine reaches: outside jobs (command lines, folders) never
/// leave the machine, so there is no typed form of them at all.
pub const OUTSIDE_LOCAL_ONLY: Template =
    blut_types::template!("outside jobs are a local view of this machine's owner");

/// The largest request body a change reads.
pub const BODY_LIMIT: usize = 1024;

// The refusal of a larger body names this limit in fixed text.
const _: () = assert!(BODY_LIMIT == 1024, "the 413 text says 1024 bytes");

/// How long a change's body has to arrive.
pub const BODY_TIMEOUT: Duration = Duration::from_secs(5);

/// Presence reads at once.
pub const CONCURRENT_READS: usize = 4;

/// Change requests whose bodies are read at once.
pub const CONCURRENT_INTAKE: usize = 4;

/// Presence changes at once.
pub const CONCURRENT_CHANGES: usize = 1;

/// A refusal of the presence route, an export ([`cloud`]): its status and
/// fixed text, answered through [`CloudResponse`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Refusal(StatusCode, Template);

impl Refusal {
    fn answer(self) -> Response {
        CloudResponse::error(self.0, self.1)
    }
}

/// At most `n` of one kind of work at once; a request that finds none free
/// is refused (503, `busy`), not queued.
#[derive(Debug, Clone)]
struct Slots {
    busy: Template,
    semaphore: Arc<Semaphore>,
}

impl Slots {
    fn new(busy: Template, n: usize) -> Self {
        Self {
            busy,
            semaphore: Arc::new(Semaphore::new(n)),
        }
    }

    fn take(&self) -> Result<OwnedSemaphorePermit, Refusal> {
        self.semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|_| Refusal(StatusCode::SERVICE_UNAVAILABLE, self.busy))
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
    /// That no client on another machine can reach the server: the page is
    /// then a local view ([`local`]). `None`, the typed answers
    /// ([`cloud`]), whenever that was not decided so.
    this_machine: Option<ThisMachineOnly>,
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
            .field("this_machine_only", &self.this_machine.is_some())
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
    /// machine's GPU. They serve this machine only: their guard takes
    /// loopback names only, which a proxy on this machine would get round,
    /// so there is no `--allow-remote-gui` for them (`main` refuses it
    /// without `--workspace`); a page other machines may use is the GUI's.
    /// Their private files (the launch URL) go to `web-gui/` beside the
    /// audit log, as the GUI's do.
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
        // The one place a standalone server's reach is decided: from its
        // bind, never from a request. It takes no --allow-remote-gui.
        #[allow(clippy::disallowed_methods)]
        let this_machine = ThisMachineOnly::of(false, bind);
        Ok(Self::new(
            app,
            Mode::Alone(Box::new(access)),
            state_dir,
            this_machine,
        ))
    }

    /// The controls with the GUI: its guard, its launch token, its CLI, and
    /// its reach: a local view only where no client on another machine may
    /// use the GUI.
    pub fn of_gui(app: &crate::AppState, gui: Arc<GuiState>) -> Self {
        let state_dir = gui.state_dir.clone();
        let this_machine = gui.this_machine.filter(|_| !gui.remote);
        let mut computer = Self::new(app, Mode::Gui(gui.clone()), state_dir, this_machine);
        computer.audit_path = gui.audit_path.clone();
        computer
    }

    /// This, served on the same listener as `gui`: the typed answers
    /// whenever clients on other machines may use the GUI, whatever this
    /// was built with.
    pub(crate) fn beside(mut self, gui: &GuiState) -> Self {
        if gui.remote || gui.this_machine.is_none() {
            self.this_machine = None;
        }
        self
    }

    /// Whether the page is a local view here ([`local`]): no client on
    /// another machine can reach the server.
    pub fn is_local(&self) -> bool {
        self.this_machine.is_some()
    }

    fn new(
        app: &crate::AppState,
        mode: Mode,
        state_dir: PathBuf,
        this_machine: Option<ThisMachineOnly>,
    ) -> Self {
        Self {
            app: app.clone(),
            mode,
            this_machine,
            audit_path: app.audit_path.clone(),
            state_dir,
            reads: Slots::new(
                blut_types::template!(
                    "blut-web is busy with presence reads already; try again in a moment"
                ),
                CONCURRENT_READS,
            ),
            intake: Slots::new(
                blut_types::template!(
                    "blut-web is busy with change requests already; try again in a moment"
                ),
                CONCURRENT_INTAKE,
            ),
            changes: Slots::new(
                blut_types::template!(
                    "blut-web is busy with a presence change already; try again in a moment"
                ),
                CONCURRENT_CHANGES,
            ),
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
    fn command(&self) -> Result<std::process::Command, Refusal> {
        match &self.mode {
            Mode::Gui(gui) => gui
                .launcher
                .command(&gui.cli)
                .map_err(|_| Refusal(StatusCode::BAD_GATEWAY, cli::Failed::Start.template())),
            Mode::Alone(_) => Ok(std::process::Command::new(&self.app.cli)),
        }
    }
}

/// The guard of the `/api/host` routes: the GUI's rules, or their own
/// (the route table layers it, `crate::routes`).
pub(crate) async fn guard(
    State(computer): State<Arc<Computer>>,
    request: Request,
    next: Next,
) -> Response {
    security::guard_with(computer.access(), request, next).await
}

/// What every `/api/host` route answers when the controls are off: [`OFF`].
pub(crate) async fn off() -> Response {
    ApiError::new(StatusCode::NOT_FOUND, OFF).into_response()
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
pub(crate) async fn session(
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

/// `GET /api/host/presence`: the whole view for the owner on a server only
/// this machine reaches ([`local::presence`]), else the view as it leaves
/// ([`cloud::PresenceCloud`]).
pub(crate) async fn show(
    State(computer): State<Arc<Computer>>,
    launch: Option<axum::Extension<ByLaunchToken>>,
    headers: HeaderMap,
) -> Response {
    let owner = local::Owner::of(computer.this_machine, launch.map(|l| l.0), &headers);
    let read = read_view(&computer).await;
    let now = now_unix_ms();
    if let Some(owner) = owner {
        return match read {
            Err(refusal) => refusal.answer(),
            Ok(view) => local::presence(owner, view, now),
        };
    }
    // The boundary first: a host whose stores refuse every export refuses
    // this view whatever the CLI said, and a failed read is answered only
    // when the stores can be read.
    crate::on_boundary(&computer.app, move |_, b| {
        Ok(match read {
            Err(refusal) => refusal.answer(),
            Ok(view) => match cloud::PresenceCloud::of(b, view, now)? {
                Some(cloud) => CloudResponse::json(&cloud),
                None => CloudResponse::refused(),
            },
        })
    })
    .await
    .unwrap_or_else(|refused| refused)
}

/// `GET /api/host/outside`: the slot wrappers' outside jobs, read-only.
/// The [`local::Owner`] gets them whole ([`local::outside`]); anyone else
/// (a store token, a request a proxy forwarded, any client of a server
/// other machines may reach) gets [`OUTSIDE_LOCAL_ONLY`] (404), or the
/// fixed refusal where the stores refuse, and no outside job is read: the
/// export boundary has none to admit.
pub(crate) async fn outside(
    State(computer): State<Arc<Computer>>,
    launch: Option<axum::Extension<ByLaunchToken>>,
    headers: HeaderMap,
) -> Response {
    let Some(owner) = local::Owner::of(computer.this_machine, launch.map(|l| l.0), &headers) else {
        // As every export: where the stores refuse, the one fixed refusal
        // first; else the same answer whatever the stores hold.
        return crate::on_boundary(&computer.app, |_, _| {
            Ok(CloudResponse::error(
                StatusCode::NOT_FOUND,
                OUTSIDE_LOCAL_ONLY,
            ))
        })
        .await
        .unwrap_or_else(|refused| refused);
    };
    let Ok(_slot) = computer.reads.take() else {
        return CloudResponse::error(
            StatusCode::SERVICE_UNAVAILABLE,
            blut_types::template!("busy; try again"),
        );
    };
    tokio::task::spawn_blocking(move || local::outside(owner))
        .await
        .unwrap_or_else(|_| CloudResponse::refused())
}

/// `<cli> host presence show --json`, in a read slot, as a view.
async fn read_view(computer: &Computer) -> Result<view::PresenceView, Refusal> {
    let _slot = computer.reads.take()?;
    let args = ["host", "presence", "show", "--json"].map(std::ffi::OsString::from);
    let ran = cli::run(computer.command()?, &args, computer.timeout)
        .await
        .map_err(|f| Refusal(StatusCode::BAD_GATEWAY, f.template()))?;
    if ran.code != Some(0) {
        return Err(Refusal(
            StatusCode::BAD_GATEWAY,
            blut_types::template!("`host presence show` failed; blut-web's log says why"),
        ));
    }
    view::parse_show(&ran.stdout).map_err(|u| Refusal(StatusCode::BAD_GATEWAY, u.0))
}

/// `POST /api/host/presence`: one change, answered whole to the owner on a
/// server only this machine reaches ([`local::changed`]), else as it leaves
/// ([`cloud::ChangedCloud`]).
pub(crate) async fn change(
    State(computer): State<Arc<Computer>>,
    axum::Extension(GuiPrincipal(principal)): axum::Extension<GuiPrincipal>,
    launch: Option<axum::Extension<ByLaunchToken>>,
    request: Request,
) -> Response {
    let owner = local::Owner::of(
        computer.this_machine,
        launch.map(|l| l.0),
        request.headers(),
    );
    change_presence(&computer, &principal, owner, request)
        .await
        .unwrap_or_else(|refused| refused)
}

#[allow(clippy::result_large_err)] // an axum Response IS the error surface here
async fn change_presence(
    computer: &Computer,
    principal: &Principal,
    owner: Option<local::Owner>,
    request: Request,
) -> Result<Response, Response> {
    // Authorized and audited before anything else, the body included. The
    // reason of a denial stays in the audit row.
    let now = i64::try_from(now_unix_ms() / 1000).unwrap_or(i64::MAX);
    let decision = blut::rbac::enforce(
        Some(principal),
        Action::HostPresence,
        &blut::tenant::Tenant::default(),
        &computer.audit_path,
        now,
    );
    if !decision.allowed {
        return Err(CloudResponse::error(
            StatusCode::FORBIDDEN,
            blut_types::template!("not permitted"),
        ));
    }
    // An intake slot before the body is read, so a flood holds nothing,
    // and the body within `body_timeout`, so a stalled one holds its intake
    // slot that long at most and never the CLI's.
    let request: view::ChangeRequest = {
        let _intake = computer.intake.take().map_err(Refusal::answer)?;
        tokio::time::timeout(computer.body_timeout, json_body(request))
            .await
            .map_err(|_| {
                CloudResponse::error(
                    StatusCode::REQUEST_TIMEOUT,
                    blut_types::template!("the request body did not arrive in time"),
                )
            })?
            .map_err(Refusal::answer)?
    };
    // Its answer leaves as the view does: where the stores refuse, the
    // change is refused before the CLI runs. A local answer leaves nothing
    // and asks no store.
    if owner.is_none() {
        crate::on_boundary(&computer.app, |_, _| Ok(())).await?;
    }
    // The CLI's slot, only around the CLI, itself within its time limit.
    let _slot = computer.changes.take().map_err(Refusal::answer)?;
    let reason = format!("blut-web Computer page ({})", principal.token_id);
    let argv = request
        .argv(&reason)
        .map_err(|view::BadRequest(why)| CloudResponse::error(StatusCode::BAD_REQUEST, why))?;
    let command = computer.command().map_err(Refusal::answer)?;
    let ran = cli::run(command, &argv, computer.timeout)
        .await
        .map_err(|f| CloudResponse::error(StatusCode::BAD_GATEWAY, f.template()))?;
    if ran.code != Some(0) {
        return Err(CloudResponse::error(
            StatusCode::BAD_GATEWAY,
            blut_types::template!("the CLI refused the change; blut-web's log says why"),
        ));
    }
    let changed = view::parse_changed(&request, &ran.stdout)
        .map_err(|u| CloudResponse::error(StatusCode::BAD_GATEWAY, u.0))?;
    tracing::info!(
        target: "blut_web::host",
        principal = %principal.token_id,
        action = changed.action.as_str(),
        "presence changed"
    );
    if let Some(owner) = owner {
        return Ok(local::changed(owner, changed));
    }
    crate::on_boundary(&computer.app, move |_, b| {
        Ok(match cloud::ChangedCloud::of(b, changed)? {
            Some(cloud) => CloudResponse::json(&cloud),
            None => CloudResponse::refused(),
        })
    })
    .await
}

/// The request body as a [`view::ChangeRequest`]: `application/json`, at
/// most [`BODY_LIMIT`] bytes. The refusals name nothing the client sent.
async fn json_body(request: Request) -> Result<view::ChangeRequest, Refusal> {
    let is_json = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"));
    if !is_json {
        return Err(Refusal(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            blut_types::template!("send the request body as application/json"),
        ));
    }
    let bytes = axum::body::to_bytes(request.into_body(), BODY_LIMIT)
        .await
        .map_err(|e| {
            if e.into_inner()
                .downcast_ref::<http_body_util::LengthLimitError>()
                .is_some()
            {
                Refusal(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    blut_types::template!("the request body is over 1024 bytes"),
                )
            } else {
                Refusal(
                    StatusCode::BAD_REQUEST,
                    blut_types::template!("the request body could not be read"),
                )
            }
        })?;
    serde_json::from_slice(&bytes).map_err(|_| {
        Refusal(
            StatusCode::BAD_REQUEST,
            blut_types::template!("the request body is not a change the Computer page makes"),
        )
    })
}
