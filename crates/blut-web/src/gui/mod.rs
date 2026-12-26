// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The 0.5 GUI (docs/GUI.md): a visual PlanSpec editor in this sidecar, with
//! ComfyUI import, export and delegation. The engine gains no HTTP server;
//! checking and running go through the same CLI a person types.
//!
//! It is off unless blut-web is started with `--workspace DIR`. Then
//! the server's route table (`routes::ROUTES`) serves the routes below,
//! every one behind [`security::guard`] (host, origin, launch or store
//! token), and the `/plan` page is the editor. Off, every GUI route answers
//! a 404 that says how to turn it on.
//!
//! | Route | Package | Handler |
//! |---|---|---|
//! | `GET /api/gui/session` | gui-run | [`security::session`] |
//! | `GET /api/plan/files` | gui-editor | `editor::list_files` |
//! | `GET /api/plan/file?path=` | gui-editor | `editor::open_file` |
//! | `PUT /api/plan/file` | gui-editor | `editor::save_file` |
//! | `POST /api/plan/apply` | gui-editor | `editor::apply` |
//! | `POST /api/plan/check` | gui-editor | `editor::check` |
//! | `GET /api/plan/catalog` | gui-editor | `editor::catalog` |
//! | `POST /api/plan/star` | gui-editor | `editor::star` |
//! | `POST /api/plan/run` | gui-run | `run::start` |
//! | `GET /api/plan/runs/{launch}` | gui-run | `run::status` |
//! | `POST /api/comfy/import` | gui-comfy | `comfy::import` |
//! | `POST /api/comfy/export` | gui-comfy | `comfy::export` |
//!
//! Each package fills in its own directory (`editor/`, `run/`, `comfy/`);
//! this file, [`types`] and [`workspace`] are the seams between them.

use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

pub mod comfy;
pub mod editor;
pub mod run;
pub mod security;
pub mod types;
pub mod workspace;

use types::Diagnostic;

/// How the GUI was asked for on the command line.
#[derive(Debug, Clone)]
pub struct GuiConfig {
    /// `--workspace`: the one directory the editor reads and writes.
    pub workspace: PathBuf,
    /// The listener's address, after binding.
    pub bind: std::net::SocketAddr,
    /// `--allow-remote-gui`.
    pub allow_remote: bool,
    /// `--public-origin`.
    pub public_origin: Option<String>,
    /// `--dsl`: the `blut-dsl` binary that evaluates `.star` files, out of
    /// process (starlark must never link into a process that links the
    /// engine; crates/blut-dsl explains why). Resolved by [`programs`].
    pub dsl: PathBuf,
}

/// Everything a GUI route needs. Built once at start-up.
#[derive(Debug)]
pub struct GuiState {
    /// The files the editor may touch.
    pub workspace: workspace::Workspace,
    /// The launch token, the accepted hosts and origins, and the token store.
    pub access: security::Access,
    /// The CLI every check and run shells out to (`--cli`, as the exec
    /// bridge uses it): it must be the binary whose cookbooks the plans name.
    /// Canonical (every symlink followed at start-up) and outside the
    /// workspace ([`programs`]).
    pub cli: PathBuf,
    /// The `blut-dsl` binary: canonical and outside the workspace, or, when
    /// it was not found at start-up, the bare name given, which
    /// [`crate::program::Launcher`] refuses to start.
    pub dsl: PathBuf,
    /// The rbac audit log every write and run is enforced against.
    pub audit_path: PathBuf,
    /// A private directory (0700) beside the audit log for this server's
    /// own files: the launch URL, run snapshots and logs, check scratch.
    /// Canonical, and never inside the workspace.
    pub state_dir: PathBuf,
    /// How many tools and plans the editor works on at once
    /// ([`editor::slots`]).
    pub editor: editor::slots::Capacity,
    /// Starts every program the GUI starts, and the exec bridge's: a run,
    /// a check, a catalog export, `blut-dsl`, a recipe launch, a cancel
    /// (docs/GUI.md §2, item 8). Made from this process's environment and
    /// working directory here, with `state_dir` where a program runs when
    /// blut-web was started in the workspace.
    pub launcher: crate::program::Launcher,
    /// Whether clients on other machines may use the GUI: it was started
    /// with `--allow-remote-gui`, or bound to an address that is not
    /// loopback (which [`security::Access::new`] refuses without it). Then
    /// every answer of a workspace route is judged before it leaves
    /// (`crate::stamp::mint_workspace`, O9), and the session names no
    /// workspace or tenant ([`security::session`]).
    ///
    /// The bind alone cannot say: behind a TLS proxy on this machine (the
    /// deployment docs/GUI.md §2, item 7 recommends) the bind is loopback
    /// and every remote client reaches it as a loopback peer.
    pub remote: bool,
    /// That no client on another machine can reach this GUI: `Some`
    /// exactly when [`remote`](Self::remote) is false, both decided once
    /// from [`remote_clients`] in [`GuiState::new`].
    pub(crate) this_machine: Option<ThisMachineOnly>,
}

impl GuiState {
    /// The GUI for a server whose read side is `app`, started with `cfg`.
    /// Refuses an unsafe combination of options (see
    /// [`security::Access::new`]), a workspace that is not a directory, a
    /// `--cli` or `--dsl` [`programs`] refuses, and an environment
    /// [`crate::program::Launcher::new`] refuses. `app.cli` is resolved here
    /// too, from this process's directory and `PATH`, so a caller that
    /// passes it unresolved gets the file the binary would start, never one
    /// in the workspace.
    pub fn new(
        app: &crate::AppState,
        cfg: GuiConfig,
        token: security::LaunchToken,
    ) -> Result<Self, String> {
        let access = security::Access::new(
            &security::AccessConfig {
                bind: cfg.bind,
                allow_remote: cfg.allow_remote,
                public_origin: cfg.public_origin,
            },
            app.tokens.clone(),
            token,
        )?;
        let workspace = workspace::Workspace::open(&cfg.workspace)
            .map_err(|e| format!("workspace {}: {e}", cfg.workspace.display()))?;
        let programs = programs(workspace.root(), &app.cli, &cfg.dsl)?;
        let state_dir = app
            .audit_path
            .parent()
            .map(|d| d.join("web-gui"))
            .unwrap_or_else(|| PathBuf::from("web-gui"));
        // Canonical, so every path under it (a run's snapshot, which the CLI
        // is handed with the workspace as its working directory) names the
        // same file in any directory: a relative `--audit` would otherwise
        // send the CLI to a path inside the workspace.
        let state_dir = private_dir(&state_dir)
            .and_then(|()| state_dir.canonicalize())
            .map_err(|e| format!("state dir {}: {e}", state_dir.display()))?;
        // By identity, not by name: the workspace, or a directory in it,
        // mounted elsewhere is the workspace.
        if crate::program::leads_in(&state_dir, workspace.root()) {
            return Err(format!(
                "the state dir {} is inside the workspace; keep the audit log out of it",
                state_dir.display()
            ));
        }
        let launcher = crate::program::Launcher::from_env(workspace.root(), &state_dir)?;
        // The one place a GUI's reach is decided: from its flag and its
        // bind, never from a request.
        #[allow(clippy::disallowed_methods)]
        let this_machine = ThisMachineOnly::of(cfg.allow_remote, cfg.bind);
        Ok(Self {
            workspace,
            access,
            cli: programs.cli,
            dsl: programs.dsl,
            audit_path: app.audit_path.clone(),
            state_dir,
            editor: editor::slots::Capacity::default(),
            launcher,
            remote: this_machine.is_none(),
            this_machine,
        })
    }
}

/// Whether clients on other machines may reach a GUI started with
/// `--allow-remote-gui` as `allow_remote` and bound to `bind`
/// ([`GuiState::remote`]): with the flag, on any bind; without it, only on
/// a bind that is not loopback, which [`security::Access::new`] refuses.
/// A loopback bind with the flag is the TLS-proxy deployment, whose remote
/// clients arrive as loopback peers.
fn remote_clients(allow_remote: bool, bind: std::net::SocketAddr) -> bool {
    allow_remote || !bind.ip().is_loopback()
}

/// That no client on another machine can reach a server: it is bound to a
/// loopback address and was not started with `--allow-remote-gui`
/// ([`remote_clients`] is false). An answer for the box owner alone, such
/// as the Computer page's whole view (docs/EXPORT_BOUNDARY.md §11, O18),
/// is made only with one, and only for a request the launch token admitted
/// ([`security::ByLaunchToken`], `crate::stamp::LocalResponse`).
///
/// It is decided once per server, at start-up, from the server's own flag
/// and bind ([`ThisMachineOnly::of`]), never from a request: a `Host`, an
/// `Origin` or a peer address can be anything behind a proxy. A request
/// can only lose the local view (a proxy's headers do,
/// `crate::host::local::PROXY_HEADERS`), never gain it. Where the decision
/// cannot be made there is none, and the typed answer is served.
#[derive(Debug, Clone, Copy)]
pub struct ThisMachineOnly(());

impl ThisMachineOnly {
    /// `Some` exactly when [`remote_clients`] says no client on another
    /// machine may reach a server started with `--allow-remote-gui` as
    /// `allow_remote` and bound to `bind`. In blut-web's
    /// `disallowed-methods`: only a server's start-up decides it
    /// ([`GuiState::new`], `host::Computer::standalone`).
    pub(crate) fn of(allow_remote: bool, bind: std::net::SocketAddr) -> Option<Self> {
        (!remote_clients(allow_remote, bind)).then_some(Self(()))
    }
}

/// The programs a GUI starts: `--cli` and `--dsl`, resolved (see
/// [`programs`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Programs {
    /// The CLI, canonical.
    pub cli: PathBuf,
    /// `blut-dsl`, canonical; or the bare name given, when it was not found.
    pub dsl: PathBuf,
    /// Why `blut-dsl` was not found, when it was not: `.star` files are not
    /// evaluated until it is installed and blut-web restarted.
    pub dsl_missing: Option<String>,
}

/// `cli` and `dsl` for a GUI whose workspace has the canonical root `root`
/// (docs/GUI.md §2, item 8), each resolved from this process's working
/// directory and `PATH` ([`crate::program::resolve_here`]):
///
/// - a `cli` that does not resolve is refused: every check and run needs it;
/// - a `dsl` that does not resolve is refused when it is a path; a bare name
///   (the default `blut-dsl`, installed separately) is kept, with why, in
///   [`Programs::dsl_missing`];
/// - either one is refused when the file it leads to lies inside the
///   workspace, which the editor writes to. That file is what starts, so a
///   symlink on the way, in the workspace or not, decides nothing later.
pub fn programs(root: &Path, cli: &Path, dsl: &Path) -> Result<Programs, String> {
    let outside = |flag: &str, program: PathBuf| {
        if crate::program::inside(&program, root) {
            Err(format!(
                "{flag} {} is inside the workspace {}, which the editor writes to; \
                 install it outside the workspace, or give a workspace that does not \
                 hold it",
                program.display(),
                root.display()
            ))
        } else {
            Ok(program)
        }
    };
    let cli = crate::program::resolve_here(cli)
        .map_err(|e| format!("--cli {}: {e}", cli.display()))
        .and_then(|found| outside("--cli", found))?;
    let (dsl, dsl_missing) = match crate::program::resolve_here(dsl) {
        Ok(found) => (outside("--dsl", found)?, None),
        Err(e) if crate::program::is_bare(dsl) => (
            dsl.to_path_buf(),
            Some(format!("--dsl {}: {e}", dsl.display())),
        ),
        Err(e) => return Err(format!("--dsl {}: {e}", dsl.display())),
    };
    Ok(Programs {
        cli,
        dsl,
        dsl_missing,
    })
}

/// Create `dir` if needed and make it private to this user.
fn private_dir(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// The error body of every GUI route: `{"error": …}` like the rest of
/// blut-web, plus every [`Diagnostic`] when there are any.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
    pub diagnostics: Vec<Diagnostic>,
}

impl ApiError {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            diagnostics: Vec::new(),
        }
    }

    /// This error, with `diagnostics`.
    pub fn with_diagnostics(mut self, diagnostics: Vec<Diagnostic>) -> Self {
        self.diagnostics = diagnostics;
        self
    }

    /// A route whose package has not landed yet.
    pub fn not_implemented(package: &str) -> Self {
        Self::new(
            StatusCode::NOT_IMPLEMENTED,
            format!("not implemented yet (package {package}, docs/GUI.md)"),
        )
    }
}

impl From<workspace::Refusal> for ApiError {
    fn from(refusal: workspace::Refusal) -> Self {
        Self::new(refusal.status(), refusal.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut body = serde_json::json!({ "error": self.message });
        if !self.diagnostics.is_empty() {
            body["diagnostics"] = serde_json::json!(self.diagnostics);
        }
        (self.status, axum::Json(body)).into_response()
    }
}

/// The message every GUI route answers with when the GUI is off.
pub const OFF: &str = "the editor is off: start blut-web with --workspace DIR (docs/GUI.md)";

/// What every GUI route answers when the GUI is off ([`OFF`]); the route
/// table mounts it ([`crate::routes`]).
pub(crate) async fn off() -> Response {
    ApiError::new(StatusCode::NOT_FOUND, OFF).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O18: only a loopback bind without `--allow-remote-gui` is this
    /// machine's alone; the flag on a loopback bind (a TLS proxy on this
    /// machine) and any other bind, the wildcard included, are not.
    #[test]
    #[allow(clippy::disallowed_methods)]
    fn only_a_loopback_bind_without_the_flag_is_this_machines_alone() {
        for (allow_remote, bind, alone) in [
            (false, "127.0.0.1:7838", true),
            (false, "[::1]:7838", true),
            (true, "127.0.0.1:7838", false),
            (true, "[::1]:7838", false),
            (false, "0.0.0.0:7838", false),
            (false, "[::]:7838", false),
            (false, "192.0.2.10:7838", false),
            (true, "192.0.2.10:7838", false),
        ] {
            let bind: std::net::SocketAddr = bind.parse().unwrap();
            assert_eq!(
                ThisMachineOnly::of(allow_remote, bind).is_some(),
                alone,
                "allow_remote {allow_remote}, bind {bind}"
            );
            assert_eq!(remote_clients(allow_remote, bind), !alone);
        }
    }
}
