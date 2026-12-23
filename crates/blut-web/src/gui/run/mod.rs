// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running a plan from the editor (package gui-run, docs/GUI.md §4): the
//! file's checked version is copied to a snapshot in the state dir and run
//! as `<cli> plan run SNAPSHOT --json --tenant default`, detached, through
//! the same typecheck, tenant quota, queue, admission and run ledger as a
//! person typing it. This module never touches executor internals.
//!
//! `POST /api/plan/run {path, sha256, dry_run}`:
//!
//! 1. Authorize `run` and audit it, allow or deny, before anything else
//!    ([`super::security::enforce`]). A viewer gets 403 and nothing more.
//! 2. Read the file through the [`Workspace`](super::workspace::Workspace),
//!    so a path that is not a plain workspace-relative `.json` name, or that
//!    leads out of the root, is refused. A file that is no longer version
//!    `sha256` is a 409, and nothing is copied or started.
//! 3. Judge the launch on the export boundary, as the exec bridge's
//!    `POST /api/jobs` does (docs/EXPORT_BOUNDARY.md): the whole PlanSpec,
//!    every node's args and every expansion template's included, may carry
//!    no restriction marker and name no restricted read (a path, a hash, a
//!    job). One that does is refused (403) and nothing is copied or
//!    started; a file that is not JSON is a 422; stores the boundary cannot
//!    read refuse it (503). The plan is parsed and judged in one of the
//!    editor's `work` slots ([`super::editor::slots`]; 503 when none is
//!    free), as every plan parsed in process is: a `serde_json` value of
//!    nested arrays takes about 60 times their text.
//! 4. Copy the bytes that were compared to
//!    `<state dir>/runs/<launch>.planspec.json` (0600, created fresh). That
//!    is what runs, so the file can be edited on while the run goes.
//! 5. Start the CLI, the canonical path [`GuiState::new`](super::GuiState::new)
//!    resolved at start-up outside the workspace (the
//!    [`Launcher`](crate::program::Launcher) starts nothing else, so the
//!    working directory never picks the file), with the workspace root as
//!    its working directory, stdin closed and stdout and stderr in
//!    `<launch>.log` (0600). Its environment is the launcher's: no search
//!    or loader list leads into the workspace or to a relative entry, each
//!    entry is the canonical path checked at start-up, no variable that
//!    names a program, script or directory of code, nor the home or an XDG
//!    base directory, leads into the workspace, nor does a place programs
//!    find code in by default that docs/GUI.md §2 item 8 lists, none of
//!    those but the home directory contains it, a relative path in a
//!    variable is absolute, and a command line is not passed
//!    ([`crate::program::Kind`]), so no program, library, module or script
//!    it looks up is found in the workspace by way of a variable the
//!    launcher names. A variable it does not name is passed as it is. The
//!    snapshot it is handed is absolute (the state dir is canonical):
//!    - a **dry run** is `plan run SNAPSHOT --dry-run --tenant default`,
//!      waited for (at most [`DRY_RUN_LIMIT`]) and answered 200 with its
//!      [`RunStatus`];
//!    - a **real run** is `plan run SNAPSHOT --json --tenant default` in its
//!      own process group, so it outlives this server and its signals, and
//!      is answered 202 with [`RunAccepted`]. A waiter task records its exit
//!      code in `<launch>.exit`.
//!
//! `GET /api/plan/runs/{launch}` reads those files back: the job id once the
//! CLI printed `job    <id>` (or its `blut.run-result/v1` line names one),
//! the exit code once it was recorded, and the log's last lines. The page
//! then follows the job itself over `/api/jobs/{id}/events`.
//!
//! The status, and a dry run's answer, is an export (`export_status`): a
//! launch whose plan the boundary would refuse now, or whose job it
//! withholds, reads as a launch that does not exist (404); the log's lines
//! pass the boundary's scrub; and until the CLI names its job no line is
//! shown, unless it already exited. Each judges the plan again, in a `work`
//! slot: a status asked for when none is free is refused (503), and a dry
//! run's answer waits for one.
//!
//! Nothing here sees the launch token: it is in no argv, environment, file
//! or answer of a run.

use std::collections::HashSet;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};

use super::security::{GuiPrincipal, enforce};
use super::types::{RunAccepted, RunRequest, RunState, RunStatus};
use super::{ApiError, GuiState};

/// How long a dry run may take before it is killed and answered 504.
pub const DRY_RUN_LIMIT: Duration = Duration::from_secs(120);
/// The most log lines a status answer carries.
pub const TAIL_LINES: usize = 40;
/// A longer log line is cut to this many characters in a status answer.
const MAX_LINE_CHARS: usize = 2000;
/// How much of the log's start is searched for the job line, and how much of
/// its end is shown: a status read is bounded whatever the log's size.
const LOG_WINDOW: u64 = 64 * 1024;
/// The schema of the line `plan run --json` ends its stdout with.
const RUN_RESULT_SCHEMA: &str = "blut.run-result/v1";
/// The exit code recorded for a CLI that could not be started (the shell's
/// "command not found").
const EXIT_NOT_STARTED: i32 = 127;
/// The exit code recorded for a dry run killed at [`DRY_RUN_LIMIT`] (the
/// code `timeout(1)` uses).
const EXIT_TIMED_OUT: i32 = 124;

/// Launches whose waiter task runs in this process. A launch that is not
/// here and has no exit file was started by an earlier server, whose waiter
/// went with it: its end is then read from the log.
static WAITING: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

fn waiting() -> std::sync::MutexGuard<'static, HashSet<String>> {
    // The set holds plain strings; a panic elsewhere cannot leave it torn.
    WAITING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The files of one launch, under `<state dir>/runs/`.
struct Launch {
    id: String,
    dir: PathBuf,
}

impl Launch {
    fn new(dir: PathBuf, id: String) -> Self {
        Self { id, dir }
    }

    fn snapshot(&self) -> PathBuf {
        self.dir.join(format!("{}.planspec.json", self.id))
    }

    fn log(&self) -> PathBuf {
        self.dir.join(format!("{}.log", self.id))
    }

    fn exit(&self) -> PathBuf {
        self.dir.join(format!("{}.exit", self.id))
    }
}

/// `<state dir>/runs`, created private (0700) when missing. A symlink there
/// is refused: the run files never leave the state dir.
fn runs_dir(gui: &GuiState) -> std::io::Result<PathBuf> {
    let dir = gui.state_dir.join("runs");
    match std::fs::symlink_metadata(&dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => {
            return Err(std::io::Error::other(format!(
                "{} is not a directory",
                dir.display()
            )));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        Err(e) => return Err(e),
    }
    Ok(dir)
}

/// A new file at `path`, private (0600) and never one that was there
/// already, nor a symlink planted at the name.
fn create_private(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path)
}

/// A fresh launch id: the start second, then 64 random bits in hex.
fn new_launch_id() -> std::io::Result<String> {
    let mut bytes = [0u8; 8];
    getrandom::getrandom(&mut bytes).map_err(std::io::Error::other)?;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(format!("{secs}-{}", faster_hex::hex_string(&bytes)))
}

/// Whether `id` has the form of a launch id this module makes: the start
/// second, a dash, and 16 lower-case hex digits. Checked before a launch id
/// from a URL is joined onto any directory.
pub fn valid_launch_id(id: &str) -> bool {
    let Some((secs, rand)) = id.split_once('-') else {
        return false;
    };
    (1..=20).contains(&secs.len())
        && secs.bytes().all(|b| b.is_ascii_digit())
        && rand.len() == 16
        && rand.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether `id` can be a job id: what the CLI prints, and what
/// `/api/jobs/{id}` accepts.
fn valid_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('-')
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The exit code of `status`; a signal is reported as the shell does,
/// 128 plus its number.
fn exit_code(status: ExitStatus) -> Option<i32> {
    if let Some(code) = status.code() {
        return Some(code);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        status.signal().map(|s| 128 + s)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Record `code` as the launch's exit code, atomically: the status route
/// never reads half a number.
fn record_exit(launch: &Launch, code: i32) -> std::io::Result<()> {
    let tmp = launch.dir.join(format!("{}.exit.tmp", launch.id));
    let _ = std::fs::remove_file(&tmp);
    let mut file = create_private(&tmp)?;
    writeln!(file, "{code}")?;
    file.sync_all()?;
    std::fs::rename(&tmp, launch.exit())
}

fn read_exit(launch: &Launch) -> Option<i32> {
    std::fs::read_to_string(launch.exit())
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Wait for `child` at most `limit`. Past it, kill the child, reap it and
/// answer `None`.
pub async fn wait_bounded(
    child: &mut tokio::process::Child,
    limit: Duration,
) -> std::io::Result<Option<ExitStatus>> {
    match tokio::time::timeout(limit, child.wait()).await {
        Ok(status) => status.map(Some),
        Err(_) => {
            child.start_kill()?;
            child.wait().await?;
            Ok(None)
        }
    }
}

/// The argv after `<cli>` for a run of `snapshot`.
pub fn cli_args(snapshot: &Path, dry_run: bool) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> =
        vec!["plan".into(), "run".into(), snapshot.as_os_str().to_owned()];
    args.push(if dry_run { "--dry-run" } else { "--json" }.into());
    args.push("--tenant".into());
    args.push(blut::tenant::Tenant::default().to_string().into());
    args
}

/// Start the CLI on `launch`'s snapshot. See the module documentation.
fn spawn_cli(
    gui: &GuiState,
    launch: &Launch,
    dry_run: bool,
) -> std::io::Result<tokio::process::Child> {
    let log = create_private(&launch.log())?;
    let log_err = log.try_clone()?;
    // The canonical CLI, from the workspace: relative paths in the plan
    // mean what they mean to a person who runs it there. The launcher has
    // made the environment decide nothing by that directory: no search
    // list leads into the workspace, a relative path in it is absolute,
    // and a command line is not passed.
    let mut cmd = gui.launcher.command_in(&gui.cli, gui.workspace.root())?;
    cmd.args(cli_args(&launch.snapshot(), dry_run))
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(log_err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // Its own process group: a run outlives this server, and the
        // server's Ctrl-C or SIGTERM is not its signal.
        cmd.process_group(0);
    }
    let mut cmd = tokio::process::Command::from(cmd);
    // A dry run nobody waits for any more (the client went away) is
    // stopped; a real run is owned by its waiter and outlives everything.
    cmd.kill_on_drop(dry_run);
    cmd.spawn()
}

/// Record a CLI that could not be started: its error in the log, exit 127.
fn record_spawn_failure(launch: &Launch, cli: &Path, e: &std::io::Error) {
    let line = format!("blut-web: could not start {}: {e}\n", cli.display());
    let written = std::fs::OpenOptions::new()
        .append(true)
        .open(launch.log())
        .or_else(|_| create_private(&launch.log()))
        .and_then(|mut f| f.write_all(line.as_bytes()));
    if let Err(e) = written.and_then(|()| record_exit(launch, EXIT_NOT_STARTED)) {
        tracing::warn!("gui run {}: record the failed start: {e}", launch.id);
    }
}

fn internal(what: &str, e: impl std::fmt::Display) -> ApiError {
    ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, format!("{what}: {e}"))
}

/// Refuse a body that does not say it is JSON. The guard already requires a
/// bearer header, which no form or plain cross-site request can carry; this
/// keeps the route from parsing anything else as a request at all.
fn require_json(headers: &HeaderMap) -> Result<(), ApiError> {
    let json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"));
    if json {
        Ok(())
    } else {
        Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "send the run request as application/json",
        ))
    }
}

/// `POST /api/plan/run` ([`RunRequest`] → [`RunAccepted`], or a dry run's
/// [`RunStatus`]).
pub(crate) async fn start(
    State(gui): State<Arc<GuiState>>,
    Extension(GuiPrincipal(principal)): Extension<GuiPrincipal>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Authorized and audited first, whatever the body holds.
    if let Err(denied) = enforce(&gui, &principal, blut::rbac::Action::Run) {
        return denied.into_response();
    }
    match start_authorized(&gui, &principal.token_id, &headers, &body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn start_authorized(
    gui: &GuiState,
    actor: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<Response, ApiError> {
    require_json(headers)?;
    let request: RunRequest = serde_json::from_slice(body).map_err(|e| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            format!("not a run request: {}", super::types::bounded(&e)),
        )
    })?;
    let sha = request.sha256.to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "sha256 must be the 64 hex digits of the version that was checked",
        ));
    }
    super::workspace::check_syntax(&request.path)?;
    if !request.path.ends_with(".json") {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "only a .json PlanSpec runs: save the script as JSON first",
        ));
    }
    let (bytes, version) = gui.workspace.read(&request.path)?;
    if version.sha256 != sha {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!(
                "{} is no longer the version that was checked (it is now {}): \
                 open and check it again before running it",
                request.path, version.sha256
            ),
        ));
    }
    // The launch custody, before anything is copied or started. The plan is
    // parsed only in a work slot, which the judgement keeps to its end.
    let slot = gui.editor.work.take()?;
    let (bytes, judged) = on_boundary(move |b| {
        let _slot = slot;
        let judged = match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(plan) => Ok(b.launch_restricted(&plan)?),
            Err(e) => Err(super::types::bounded(&e)),
        };
        Ok((bytes, judged))
    })
    .await?;
    match judged {
        Err(why) => {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("{} is not JSON: {why}", request.path),
            ));
        }
        Ok(true) => return Err(launch_refused()),
        Ok(false) => {}
    }

    let dir = runs_dir(gui).map_err(|e| internal("the runs dir", e))?;
    let launch = Launch::new(
        dir,
        new_launch_id().map_err(|e| internal("a launch id", e))?,
    );
    // The bytes that were compared are the bytes that run.
    let mut snapshot =
        create_private(&launch.snapshot()).map_err(|e| internal("the run snapshot", e))?;
    snapshot
        .write_all(&bytes)
        .and_then(|()| snapshot.sync_all())
        .map_err(|e| internal("the run snapshot", e))?;
    drop(snapshot);

    tracing::info!(
        "gui run {}: {} runs {} ({}){}",
        launch.id,
        actor,
        request.path,
        version.sha256,
        if request.dry_run { ", dry run" } else { "" }
    );
    let mut child = match spawn_cli(gui, &launch, request.dry_run) {
        Ok(child) => child,
        Err(e) => {
            record_spawn_failure(&launch, &gui.cli, &e);
            return Err(ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!("could not start {}: {e}", gui.cli.display()),
            ));
        }
    };

    if request.dry_run {
        let code = match wait_bounded(&mut child, DRY_RUN_LIMIT).await {
            Ok(Some(status)) => exit_code(status),
            Ok(None) => {
                record_exit(&launch, EXIT_TIMED_OUT).map_err(|e| internal("the exit code", e))?;
                return Err(ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    format!(
                        "the dry run did not finish in {} s and was stopped",
                        DRY_RUN_LIMIT.as_secs()
                    ),
                ));
            }
            Err(e) => return Err(internal("wait for the dry run", e)),
        };
        if let Some(code) = code {
            record_exit(&launch, code).map_err(|e| internal("the exit code", e))?;
        }
        // The answer is the status export, as `GET /api/plan/runs/{launch}`
        // gives it, in a work slot (it parses the plan). The dry run has
        // run, so its answer waits for one rather than be lost. A plan the
        // boundary refuses now was refused above a moment ago.
        let slot = gui.editor.work.wait().await;
        return match on_boundary(move |b| {
            let _slot = slot;
            export_status(b, &launch)
        })
        .await?
        {
            Some(status) => Ok(Json(status).into_response()),
            None => Err(launch_refused()),
        };
    }

    let pid = child.id();
    waiting().insert(launch.id.clone());
    let launch_id = launch.id.clone();
    tokio::spawn(async move {
        let code = match child.wait().await {
            Ok(status) => exit_code(status),
            Err(e) => {
                tracing::warn!("gui run {}: wait: {e}", launch.id);
                None
            }
        };
        if let Some(code) = code
            && let Err(e) = record_exit(&launch, code)
        {
            tracing::warn!("gui run {}: record exit {code}: {e}", launch.id);
        }
        waiting().remove(&launch.id);
    });
    Ok((StatusCode::ACCEPTED, Json(RunAccepted { launch_id, pid })).into_response())
}

/// Up to [`LOG_WINDOW`] bytes of `path`: from its start, or (`tail`) from
/// its end, dropping the first line when it was cut.
fn read_window(path: &Path, tail: bool) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let start = if tail {
        len.saturating_sub(LOG_WINDOW)
    } else {
        0
    };
    file.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    file.take(LOG_WINDOW).read_to_end(&mut bytes)?;
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    if tail
        && start > 0
        && let Some(nl) = text.find('\n')
    {
        text.drain(..=nl);
    }
    Ok(text)
}

/// The job the CLI named with its `job    <id>` line.
fn job_line(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix("job")?;
        if !rest.starts_with([' ', '\t']) {
            return None;
        }
        let id = rest.trim();
        valid_job_id(id).then(|| id.to_string())
    })
}

/// The `blut.run-result/v1` line `plan run --json` ended with, if it did:
/// whether there is one, and the job it names.
fn run_result(text: &str) -> Option<Option<String>> {
    text.lines().rev().find_map(|line| {
        let value: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        (value.get("schema")?.as_str()? == RUN_RESULT_SCHEMA).then(|| {
            value
                .get("job_id")
                .and_then(|j| j.as_str())
                .filter(|j| valid_job_id(j))
                .map(str::to_string)
        })
    })
}

/// The last [`TAIL_LINES`] lines of `text`, each cut to [`MAX_LINE_CHARS`].
fn tail_lines(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(TAIL_LINES)..]
        .iter()
        .map(|line| match line.char_indices().nth(MAX_LINE_CHARS) {
            Some((at, _)) => format!("{}…", &line[..at]),
            None => (*line).to_string(),
        })
        .collect()
}

/// Where `launch` is, from its files.
fn read_status(launch: &Launch) -> RunStatus {
    let head = read_window(&launch.log(), false).unwrap_or_default();
    let tail = read_window(&launch.log(), true).unwrap_or_default();
    let result = run_result(&tail);
    let job_id = job_line(&head).or_else(|| result.clone().flatten());
    let exit_code = read_exit(launch);
    let state = if exit_code.is_some()
        // The CLI printed its last line and no waiter of this process will
        // record more: the server that started it is gone.
        || (result.is_some() && !waiting().contains(&launch.id))
    {
        RunState::Exited
    } else if job_id.is_some() {
        RunState::Running
    } else {
        RunState::Starting
    };
    RunStatus {
        launch_id: launch.id.clone(),
        state,
        job_id,
        exit_code,
        log_tail: tail_lines(&tail),
    }
}

/// The 404 of a launch that does not exist, or that the export boundary
/// withholds: one text for both.
const NO_SUCH_LAUNCH: &str = "no such launch";

/// The refusal of a launch whose plan reads restricted data, in the words
/// the exec bridge's `POST /api/jobs` uses: it names nothing.
fn launch_refused() -> ApiError {
    ApiError::new(
        StatusCode::FORBIDDEN,
        "this launch reads restricted data; run it on this host's CLI",
    )
}

/// Run `judge` with the export boundary over this host's stores
/// ([`crate::with_boundary`]), on a blocking thread. A store it cannot read
/// or a judgement that fails refuses with the one fixed text (503).
async fn on_boundary<T: Send + 'static>(
    judge: impl FnOnce(&blut::export::ExportBoundary<'_>) -> blut::error::Result<T> + Send + 'static,
) -> Result<T, ApiError> {
    let judged = tokio::task::spawn_blocking(move || {
        let stores = blut::export::Stores::from_env()?;
        crate::with_boundary(&stores, judge)
    })
    .await;
    match judged {
        Ok(Ok(value)) => Ok(value),
        _ => Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            blut::export::EXPORT_REFUSED,
        )),
    }
}

/// `launch`'s status as an export may show it (docs/EXPORT_BOUNDARY.md), or
/// `None` when the boundary withholds it or there is no such launch:
///
/// - its log must be a plain file, never one reached through a symlink;
/// - the plan it runs (its snapshot) is judged as a launch is: one that
///   carries a restriction marker or names a restricted read is withheld,
///   and so is one that cannot be read, is not a plain file of at most
///   [`MAX_FILE_BYTES`](super::types::MAX_FILE_BYTES), or is not JSON;
/// - the job it named must be one the boundary allows;
/// - until it names its job the boundary cannot judge what it printed, so
///   no line is shown, unless the CLI already exited (a dry run, or a launch
///   it refused before minting a job): those lines describe the plan the
///   boundary judged;
/// - every line shown passes the boundary's scrub.
fn export_status(
    boundary: &blut::export::ExportBoundary<'_>,
    launch: &Launch,
) -> blut::error::Result<Option<RunStatus>> {
    if !std::fs::symlink_metadata(launch.log()).is_ok_and(|meta| meta.is_file()) {
        return Ok(None);
    }
    let plain = std::fs::symlink_metadata(launch.snapshot())
        .is_ok_and(|meta| meta.is_file() && meta.len() <= super::types::MAX_FILE_BYTES as u64);
    let Some(snapshot) = plain
        .then(|| std::fs::read(launch.snapshot()).ok())
        .flatten()
    else {
        return Ok(None);
    };
    let Ok(plan) = serde_json::from_slice::<serde_json::Value>(&snapshot) else {
        return Ok(None);
    };
    if boundary.launch_restricted(&plan)? {
        return Ok(None);
    }
    let mut status = read_status(launch);
    match &status.job_id {
        Some(job) => {
            if !boundary.allows(blut::export::Subject::Job(job))? {
                return Ok(None);
            }
        }
        None if status.state != RunState::Exited => status.log_tail.clear(),
        None => {}
    }
    for line in &mut status.log_tail {
        *line = boundary.scrub(line)?;
    }
    Ok(Some(status))
}

/// `GET /api/plan/runs/{launch}` ([`RunStatus`], through [`export_status`]).
/// Judging the launch parses its plan, so it runs in one of the editor's
/// `work` slots, and a status asked for when none is free is refused (503),
/// which the page asks again after.
pub(crate) async fn status(
    State(gui): State<Arc<GuiState>>,
    AxPath(launch): AxPath<String>,
) -> Response {
    if !valid_launch_id(&launch) {
        return ApiError::new(StatusCode::BAD_REQUEST, "invalid launch id").into_response();
    }
    let launch = Launch::new(gui.state_dir.join("runs"), launch);
    let slot = match gui.editor.work.take() {
        Ok(slot) => slot,
        Err(busy) => return busy.into_response(),
    };
    // The boundary first: where the stores refuse, a launch that exists and
    // one that does not are refused alike.
    match on_boundary(move |b| {
        let _slot = slot;
        export_status(b, &launch)
    })
    .await
    {
        Ok(Some(status)) => Json(status).into_response(),
        Ok(None) => ApiError::new(StatusCode::NOT_FOUND, NO_SUCH_LAUNCH).into_response(),
        Err(refused) => refused.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_ids_are_fresh_and_only_their_own_form_is_accepted() {
        let a = new_launch_id().unwrap();
        let b = new_launch_id().unwrap();
        assert_ne!(a, b);
        assert!(valid_launch_id(&a), "{a}");
        for bad in [
            "",
            "1",
            "-0123456789abcdef",
            "1-0123456789abcde",
            "1-0123456789abcdeF",
            "1-0123456789abcdef0",
            "../1-0123456789abcdef",
            "1-0123456789abcdef/..",
            "1-0123456789abcde.",
            "x1-0123456789abcdef",
            "123456789012345678901-0123456789abcdef",
        ] {
            assert!(!valid_launch_id(bad), "{bad}");
        }
    }

    #[test]
    fn the_job_line_and_the_run_result_name_the_job() {
        let log = "recipe p\njob    20261222-064300-1\ndir    /x\nstage a ok\n";
        assert_eq!(job_line(log).as_deref(), Some("20261222-064300-1"));
        assert_eq!(job_line("jobs   3\njob\n"), None);
        assert_eq!(job_line("job    ../../etc\n"), None, "not a job id");
        let done = format!(
            "noise\n{{\"schema\":\"{RUN_RESULT_SCHEMA}\",\"job_id\":\"j-1\",\"state\":\"done\"}}\n"
        );
        assert_eq!(run_result(&done), Some(Some("j-1".to_string())));
        let refused = format!(
            "{{\"schema\":\"{RUN_RESULT_SCHEMA}\",\"state\":\"not_started\",\"error\":\"no\"}}\n"
        );
        assert_eq!(run_result(&refused), Some(None));
        assert_eq!(run_result("{\"schema\":\"blut.other/v1\"}\n"), None);
        assert_eq!(run_result("job    x\n"), None);
    }

    #[test]
    fn the_tail_is_bounded_in_lines_and_width() {
        let text: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let tail = tail_lines(&text);
        assert_eq!(tail.len(), TAIL_LINES);
        assert_eq!(tail.last().unwrap(), "line 99");
        let wide = "é".repeat(MAX_LINE_CHARS + 5);
        let cut = tail_lines(&wide);
        assert_eq!(cut[0].chars().count(), MAX_LINE_CHARS + 1);
        assert!(cut[0].ends_with('…'));
    }

    #[test]
    fn a_long_log_is_read_in_bounded_windows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.log");
        let mut text = String::from("job    j-7\n");
        while text.len() < 3 * LOG_WINDOW as usize {
            text.push_str("a stage wrote this line\n");
        }
        text.push_str("the last line\n");
        std::fs::write(&path, &text).unwrap();
        let head = read_window(&path, false).unwrap();
        let tail = read_window(&path, true).unwrap();
        assert!(head.len() as u64 <= LOG_WINDOW && tail.len() as u64 <= LOG_WINDOW);
        assert_eq!(job_line(&head).as_deref(), Some("j-7"));
        assert!(tail.starts_with("a stage wrote"), "the cut line is dropped");
        assert!(tail.ends_with("the last line\n"));
    }

    #[test]
    fn the_cli_argv_is_plan_run_on_the_snapshot_in_tenant_default() {
        let snap = Path::new("/state/runs/1-0123456789abcdef.planspec.json");
        let argv = |dry| -> Vec<String> {
            cli_args(snap, dry)
                .into_iter()
                .map(|a| a.into_string().unwrap())
                .collect()
        };
        assert_eq!(
            argv(false),
            [
                "plan",
                "run",
                "/state/runs/1-0123456789abcdef.planspec.json",
                "--json",
                "--tenant",
                "default"
            ]
        );
        assert_eq!(
            argv(true),
            [
                "plan",
                "run",
                "/state/runs/1-0123456789abcdef.planspec.json",
                "--dry-run",
                "--tenant",
                "default"
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dry_run_past_its_limit_is_killed() {
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let started = std::time::Instant::now();
        let status = wait_bounded(&mut child, Duration::from_millis(200))
            .await
            .unwrap();
        assert!(status.is_none(), "timed out, not finished");
        assert!(started.elapsed() < Duration::from_secs(10));
        // Reaped: there is no process left to wait for.
        assert!(child.try_wait().unwrap().is_some());

        let mut quick = tokio::process::Command::new("true").spawn().unwrap();
        let status = wait_bounded(&mut quick, Duration::from_secs(10))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(exit_code(status), Some(0));
    }

    /// E12: the status export judges a launch's plan and its job on the
    /// boundary, scrubs its lines, and shows none before it names its job
    /// unless it already exited.
    #[test]
    fn a_status_is_judged_and_scrubbed_on_the_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let open = "20261201-000000-000000001";
        let clinical = "20261201-000000-000000002";
        for (job, tenant) in [(open, "default"), (clinical, "clinical/icu")] {
            let job_dir = root.join("train-jobs").join(job);
            std::fs::create_dir_all(&job_dir).unwrap();
            std::fs::write(job_dir.join("tenant"), tenant).unwrap();
        }
        let stores = blut::export::Stores::under(root);
        let db = blut::lineage_db::LineageDb::empty().unwrap();
        let boundary = blut::export::ExportBoundary::open(&db, &stores).unwrap();
        let runs = root.join("runs");
        std::fs::create_dir_all(&runs).unwrap();
        let leave = |id: &str, plan: &str, log: &str, exit: Option<i32>| {
            let launch = Launch::new(runs.clone(), id.to_string());
            std::fs::write(launch.snapshot(), plan).unwrap();
            std::fs::write(launch.log(), log).unwrap();
            if let Some(code) = exit {
                std::fs::write(launch.exit(), format!("{code}\n")).unwrap();
            }
            launch
        };
        let plan = r#"{"name":"p","nodes":[{"stage":"s","args":{"lr":1}}]}"#;
        let status = |launch: &Launch| export_status(&boundary, launch).unwrap();

        // An open job: shown, a withheld job's id scrubbed where it stands.
        let shown = status(&leave(
            "1-0000000000000001",
            plan,
            &format!("job    {open}\nwaits for job {clinical}\n"),
            Some(0),
        ))
        .unwrap();
        assert_eq!(shown.job_id.as_deref(), Some(open));
        assert_eq!(
            shown.log_tail,
            [
                format!("job    {open}"),
                "waits for job [withheld]".to_string()
            ]
        );
        // A withheld job: the launch is withheld whole.
        let job = leave(
            "1-0000000000000002",
            plan,
            &format!("job    {clinical}\n"),
            Some(0),
        );
        assert_eq!(status(&job), None);
        // A plan with a marker in an expansion template: withheld.
        let marked = r#"{"name":"p","nodes":[],"expansions":[{"parent":0,
            "template":{"name":"t","nodes":[{"stage":"s","args":{"restricted":true}}]}}]}"#;
        assert_eq!(
            status(&leave("1-0000000000000003", marked, "x\n", Some(0))),
            None
        );
        // No job named yet and running: no line.
        let starting = status(&leave(
            "1-0000000000000004",
            plan,
            &format!("recipe p\nresolving {clinical}\n"),
            None,
        ))
        .unwrap();
        assert_eq!(starting.state, RunState::Starting);
        assert!(starting.log_tail.is_empty(), "{:?}", starting.log_tail);
        // Exited without a job (a dry run): its lines, scrubbed.
        let dry = status(&leave(
            "1-0000000000000005",
            plan,
            &format!("would launch p\nafter:{clinical}\n"),
            Some(0),
        ))
        .unwrap();
        assert_eq!(dry.log_tail, ["would launch p", "after:[withheld]"]);
        // A snapshot that is gone, or not JSON, cannot be judged: withheld.
        let gone = leave("1-0000000000000006", plan, "x\n", Some(0));
        std::fs::remove_file(gone.snapshot()).unwrap();
        assert_eq!(status(&gone), None);
        assert_eq!(
            status(&leave("1-0000000000000007", "{", "x\n", Some(0))),
            None
        );
        // No log: no such launch.
        let no_log = leave("1-0000000000000008", plan, "x\n", Some(0));
        std::fs::remove_file(no_log.log()).unwrap();
        assert_eq!(status(&no_log), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_signal_is_reported_as_128_plus_its_number() {
        use std::os::unix::process::ExitStatusExt as _;
        assert_eq!(exit_code(ExitStatus::from_raw(9)), Some(137));
        assert_eq!(exit_code(ExitStatus::from_raw(3 << 8)), Some(3));
    }
}
