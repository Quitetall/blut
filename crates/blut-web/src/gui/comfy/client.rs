// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The ComfyUI client behind `blut-web comfy run` and `object-info`
//! (docs/GUI.md §5, "Delegate"). Plain HTTP/1.1 over hyper, which axum
//! already pulls in: no TLS stack (Q6) and no second HTTP library. Only the
//! `comfy` commands use it; no web route calls ComfyUI, so the server never
//! opens a request to an address a client chose.
//!
//! [`run`] submits one API-format prompt and waits for it:
//!
//! 1. `POST /prompt {prompt, client_id}`. A 400 is ComfyUI refusing the
//!    prompt: its node errors are the failure ([`RunError::Refused`]).
//! 2. `GET /history/{prompt_id}`, after 0.1 s and then at doubling intervals
//!    up to 2 s, until `status.completed` is true, or `status_str` is `error`
//!    ([`RunError::Execution`]).
//! 3. `GET /view?filename&subfolder&type` for each output file, into
//!    `<out>/<node id>/<file name>`. The server is not trusted for names:
//!    every node must be one of the prompt's and every file name a plain base
//!    name ([`is_plain_name`]: no path, no leading `-`, no character that
//!    reorders text or only hides), all checked before the first file is
//!    fetched. Nor for amounts: one run fetches at most
//!    [`Limits::max_files`] files (also checked before the first) and
//!    [`Limits::max_bytes`] bytes over all of them.
//! 4. `<out>/comfy-result.json` ([`RESULT_SCHEMA`]): the server, the prompt
//!    id, and each file with its size and SHA-256.
//!
//! A run that fails once fetching has begun (a limit, an error, the timeout,
//! a stop) removes every file and directory it made in `<out>`, so no output
//! is left without its record.
//!
//! When the timeout passes, or the process is told to stop, a prompt still
//! queued is deleted from the queue and a running one is interrupted
//! (`POST /interrupt` naming it). Text from the server is escaped wherever it
//! is printed, and cut short before it is escaped; a refusal lists at most
//! [`MAX_ERROR_LINES`] node errors and counts the rest, so what a server says
//! costs a bounded amount to print.

use std::collections::HashSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::Duration;

use http_body_util::{BodyExt as _, Full, Limited};
use hyper::body::Bytes;
use hyper::{Method, Request, StatusCode, Uri, header};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio::time::Instant;

use super::convert::is_plain_name;

/// The schema of `comfy-result.json`.
pub const RESULT_SCHEMA: &str = "blut.comfy-result/v1";
/// The file [`run`] writes into its output directory.
pub const RESULT_FILE: &str = "comfy-result.json";

/// How long a connection may take to open.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// How long one JSON request may take.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// How long each step of stopping a prompt may take.
const STOP_TIMEOUT: Duration = Duration::from_secs(5);
/// The first wait before asking for the prompt's history, and the longest.
const FIRST_POLL: Duration = Duration::from_millis(100);
const LONGEST_POLL: Duration = Duration::from_secs(2);
/// The largest JSON answer read (`/history` echoes the prompt; a full
/// `/object_info` is a few MiB).
const MAX_JSON_BYTES: usize = 64 * 1024 * 1024;
/// The most output files one run fetches ([`Limits::max_files`]).
pub const MAX_OUTPUT_FILES: usize = 10_000;
/// The most bytes one run fetches, over all its output files
/// ([`Limits::max_bytes`]).
pub const MAX_RUN_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// How much one run fetches at most. The server is not trusted for how many
/// output files it reports or how large they are: past either limit the run
/// fails, and what it fetched is removed. `Limits::default()` is
/// [`MAX_OUTPUT_FILES`] and [`MAX_RUN_BYTES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The most output files.
    pub max_files: usize,
    /// The most bytes, over all the output files.
    pub max_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_files: MAX_OUTPUT_FILES,
            max_bytes: MAX_RUN_BYTES,
        }
    }
}

// ── the server's address ────────────────────────────────────────────

/// A ComfyUI server: `http://HOST[:PORT]`, with nothing after the address
/// but an optional `/`. Plain HTTP only (docs/GUI.md §7, Q6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerUrl {
    authority: String,
}

impl ServerUrl {
    /// Read `text`, or say what is wrong with it.
    pub fn parse(text: &str) -> Result<Self, String> {
        let bad = |why: &str| Err(format!("server {text:?}: {why}"));
        if text.starts_with("https://") {
            return bad(
                "https is not supported: ComfyUI is reached over plain HTTP on this machine or \
                 a LAN; use a tunnel to reach it from further away (docs/GUI.md §7, Q6)",
            );
        }
        let Some(rest) = text.strip_prefix("http://") else {
            return bad("expected http://HOST[:PORT]");
        };
        let authority = rest.strip_suffix('/').unwrap_or(rest);
        if authority.is_empty()
            || authority
                .chars()
                .any(|c| matches!(c, '/' | '?' | '#' | '@') || c.is_whitespace() || c.is_control())
        {
            return bad(
                "expected http://HOST[:PORT], with no path, query, user name or space in it",
            );
        }
        let parsed: hyper::http::uri::Authority = match authority.parse() {
            Ok(parsed) => parsed,
            Err(_) => return bad("expected http://HOST[:PORT]"),
        };
        // A `:` after the host (and after an IPv6 literal's `]`) must start a
        // port that parses.
        let after_host = authority
            .rfind(']')
            .map_or(authority, |i| &authority[i + 1..]);
        if parsed.host().is_empty() || (after_host.contains(':') && parsed.port_u16().is_none()) {
            return bad("expected http://HOST[:PORT]");
        }
        if parsed.port_u16() == Some(0) {
            return bad("port 0 is not a server's port");
        }
        Ok(Self {
            authority: authority.to_string(),
        })
    }

    fn uri(&self, path_and_query: &str) -> Result<Uri, RunError> {
        format!("http://{}{path_and_query}", self.authority)
            .parse()
            .map_err(|e| RunError::Usage(format!("cannot make a request URI: {e}")))
    }
}

impl std::fmt::Display for ServerUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "http://{}", self.authority)
    }
}

/// `text` percent-encoded for a URL's path segment or query value: every
/// byte but the unreserved ones (RFC 3986 §2.3).
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// The most bytes of escaped server text [`shown`] gives, before its `…`.
const SHOWN_BYTES: usize = 2000;

/// `text` from the server, escaped for a terminal or a log: control
/// characters, quotes and backslashes are written as escapes, and text whose
/// escaped form passes [`SHOWN_BYTES`] is cut there. Only the part that is
/// kept is escaped, so the cost goes with what is shown, not with `text`.
fn shown(text: &str) -> String {
    let mut out = String::new();
    for c in text.escape_debug() {
        if out.len() + c.len_utf8() > SHOWN_BYTES {
            out.push('…');
            break;
        }
        out.push(c);
    }
    out
}

/// Keeps the first `limit` bytes written to it, and fails past them.
struct Prefix {
    kept: Vec<u8>,
    limit: usize,
}

impl std::io::Write for Prefix {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let room = self.limit - self.kept.len();
        if buf.len() > room {
            self.kept.extend_from_slice(&buf[..room]);
            return Err(std::io::Error::other("the prefix is full"));
        }
        self.kept.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A JSON value from the server as one escaped line. Only as much of it is
/// written out as [`shown`] can keep: every character escapes to at least
/// its own bytes, so a prefix one character longer than [`SHOWN_BYTES`]
/// (after a character cut in two is dropped) is always cut with its `…`.
fn shown_json(value: &Value) -> String {
    match value {
        Value::String(s) => shown(s),
        other => {
            let mut prefix = Prefix {
                kept: Vec::new(),
                limit: SHOWN_BYTES + 4,
            };
            // Stopped at the limit, the error is the cut: what was kept is shown.
            let _ = serde_json::to_writer(&mut prefix, other);
            let text = match std::str::from_utf8(&prefix.kept) {
                Ok(text) => text,
                Err(e) => std::str::from_utf8(&prefix.kept[..e.valid_up_to()]).unwrap_or_default(),
            };
            shown(text)
        }
    }
}

// ── failures ────────────────────────────────────────────────────────

/// Why [`run`] (or [`object_info`]) did not finish. Every message already
/// escapes what the server said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    /// The request itself is wrong (exit 2).
    Usage(String),
    /// ComfyUI refused the prompt with HTTP 400; its node errors (exit 2, a
    /// refusal).
    Refused(String),
    /// ComfyUI ran the prompt and reported an error (exit 1).
    Execution(String),
    /// The server could not be reached (exit 75, try again later).
    Unreachable(String),
    /// The server answered outside the protocol, or named an output that is
    /// refused (exit 1).
    Protocol(String),
    /// The outputs could not be written here (exit 1).
    Local(String),
    /// The timeout passed; `stopped` says whether the prompt was then
    /// deleted from the queue or interrupted (exit 1, saying it timed out).
    Timeout { stopped: bool },
    /// The process was told to stop (exit 130).
    Cancelled,
}

impl RunError {
    /// The exit code `blut-web comfy run` ends with.
    pub fn exit_code(&self) -> u8 {
        match self {
            RunError::Usage(_) => super::cli::EXIT_USAGE,
            RunError::Refused(_) => super::cli::EXIT_REFUSED,
            RunError::Execution(_) | RunError::Local(_) | RunError::Protocol(_) => {
                super::cli::EXIT_FAILED
            }
            RunError::Unreachable(_) => super::cli::EXIT_UNREACHABLE,
            RunError::Timeout { .. } => super::cli::EXIT_TIMEOUT,
            RunError::Cancelled => super::cli::EXIT_CANCELLED,
        }
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Usage(why) => write!(f, "{why}"),
            RunError::Refused(errors) => write!(f, "ComfyUI refused the prompt:\n{errors}"),
            RunError::Execution(why) => write!(f, "ComfyUI reported an error: {why}"),
            RunError::Unreachable(why) => write!(f, "cannot reach the ComfyUI server: {why}"),
            RunError::Protocol(why) => write!(f, "unexpected answer from the server: {why}"),
            RunError::Local(why) => write!(f, "cannot write the outputs: {why}"),
            RunError::Timeout { stopped: true } => {
                f.write_str("the timeout passed; the prompt was stopped on the server")
            }
            RunError::Timeout { stopped: false } => f.write_str("the timeout passed"),
            RunError::Cancelled => f.write_str("cancelled; the prompt was stopped on the server"),
        }
    }
}

impl std::error::Error for RunError {}

/// A failure to write `path` here. Its file name is the server's, and its
/// directory the caller's: neither is printed raw, so the path is [`shown`]
/// like all text from the server.
fn local(context: &str, path: &Path, e: std::io::Error) -> RunError {
    RunError::Local(format!(
        "{context} {}: {e}",
        shown(&path.display().to_string())
    ))
}

// ── HTTP ────────────────────────────────────────────────────────────

/// One server, over one connection pool.
struct Http {
    server: ServerUrl,
    client: Client<HttpConnector, Full<Bytes>>,
}

impl Http {
    fn new(server: &ServerUrl) -> Self {
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(CONNECT_TIMEOUT));
        Self {
            server: server.clone(),
            client: Client::builder(TokioExecutor::new()).build(connector),
        }
    }

    async fn send(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<hyper::Response<hyper::body::Incoming>, RunError> {
        let mut request = Request::builder()
            .method(method)
            .uri(self.server.uri(path)?);
        let body = match body {
            Some(json) => {
                request = request.header(header::CONTENT_TYPE, "application/json");
                Full::new(Bytes::from(serde_json::to_vec(json).unwrap_or_default()))
            }
            None => Full::new(Bytes::new()),
        };
        let request = request
            .body(body)
            .map_err(|e| RunError::Usage(format!("cannot make the request: {e}")))?;
        self.client.request(request).await.map_err(|e| {
            if e.is_connect() {
                RunError::Unreachable(format!("{}: {}", self.server, error_chain(&e)))
            } else {
                RunError::Protocol(format!("{path}: {}", error_chain(&e)))
            }
        })
    }

    /// A JSON request; the status and the answer (`Value::Null` when the
    /// body is empty).
    async fn json(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<(StatusCode, Value), RunError> {
        let exchange = async {
            let response = self.send(method, path, body).await?;
            let status = response.status();
            let bytes = Limited::new(response.into_body(), MAX_JSON_BYTES)
                .collect()
                .await
                .map_err(|e| RunError::Protocol(format!("{path}: reading the answer: {e}")))?
                .to_bytes();
            if bytes.iter().all(u8::is_ascii_whitespace) {
                return Ok((status, Value::Null));
            }
            let value = serde_json::from_slice(&bytes).map_err(|e| {
                RunError::Protocol(format!(
                    "{path}: HTTP {status}, and the answer is not JSON: {e}"
                ))
            })?;
            Ok((status, value))
        };
        tokio::time::timeout(REQUEST_TIMEOUT, exchange)
            .await
            .map_err(|_| {
                RunError::Protocol(format!(
                    "{path}: no answer within {}s",
                    REQUEST_TIMEOUT.as_secs()
                ))
            })?
    }

    /// Fetch `path` into the new file `to`, taking its bytes from `budget`;
    /// its size and SHA-256. `to` is noted in `made` as soon as it exists,
    /// so a run that fails (here or later) removes it.
    async fn download(
        &self,
        path: &str,
        to: &Path,
        budget: &mut Budget,
        made: &mut Made,
    ) -> Result<(u64, String), RunError> {
        let response = self.send(Method::GET, path, None).await?;
        let status = response.status();
        if status != StatusCode::OK {
            return Err(RunError::Protocol(format!(
                "{path}: HTTP {status} for an output file"
            )));
        }
        // A new file only: never through a link, never over another output.
        // Created and noted with no `.await` between, so a run stopped at any
        // point still knows the file is its own.
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(to)
            .map_err(|e| local("create", to, e))?;
        made.files.push(to.to_path_buf());
        let mut file = tokio::fs::File::from_std(file);
        let mut body = response.into_body();
        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        while let Some(frame) = body.frame().await {
            let frame =
                frame.map_err(|e| RunError::Protocol(format!("{path}: reading the file: {e}")))?;
            if let Ok(data) = frame.into_data() {
                // Taken before it is written: nothing past the limit is.
                budget.take(data.len() as u64, path)?;
                total += data.len() as u64;
                hasher.update(&data);
                file.write_all(&data)
                    .await
                    .map_err(|e| local("write", to, e))?;
            }
        }
        file.flush().await.map_err(|e| local("write", to, e))?;
        file.sync_all().await.map_err(|e| local("sync", to, e))?;
        Ok((total, faster_hex::hex_string(&hasher.finalize())))
    }
}

/// An error and its causes, on one line.
fn error_chain(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

// ── run ─────────────────────────────────────────────────────────────

/// What [`run`] is asked to do.
#[derive(Debug, Clone)]
pub struct RunRequest {
    pub server: ServerUrl,
    /// The API-format prompt.
    pub prompt: Value,
    /// How long the whole run may take: submitting, waiting and fetching.
    pub timeout: Duration,
    /// The directory the outputs and [`RESULT_FILE`] go to. Created if it
    /// does not exist.
    pub out: PathBuf,
    /// How much the run fetches at most (`blut-web comfy run` uses
    /// `Limits::default()`).
    pub limits: Limits,
}

/// One output file, as `comfy-result.json` lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FetchedFile {
    /// The prompt node that wrote it.
    pub node: String,
    /// Its name on the server, which is also its name here.
    pub filename: String,
    /// Where the server keeps it, relative to its `type` folder.
    pub subfolder: String,
    /// `output`, `temp` or `input`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Where it is, relative to the output directory: `<node>/<filename>`.
    pub path: String,
    pub bytes: u64,
    /// Lower-case hex SHA-256 of its bytes.
    pub sha256: String,
}

/// `comfy-result.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunResult {
    /// [`RESULT_SCHEMA`].
    pub schema: String,
    pub server: String,
    pub prompt_id: String,
    pub files: Vec<FetchedFile>,
}

/// Submit `request.prompt` to `request.server`, wait for it, and fetch its
/// outputs (see the module documentation). `cancel` finishing means the
/// process was told to stop: the prompt is stopped on the server and the run
/// ends with [`RunError::Cancelled`].
pub async fn run(
    request: &RunRequest,
    cancel: impl Future<Output = ()>,
) -> Result<RunResult, RunError> {
    let deadline = Instant::now() + request.timeout;
    let Some(nodes) = request.prompt.as_object().filter(|n| !n.is_empty()) else {
        return Err(RunError::Usage(
            "the prompt must be a JSON object of node id to node, with at least one node".into(),
        ));
    };
    if let Some(bad) = nodes.keys().find(|id| !is_plain_name(id)) {
        return Err(RunError::Usage(format!(
            "prompt node id {bad:?} is not a plain name; it would name an output folder"
        )));
    }
    let http = Http::new(&request.server);
    let mut cancel = std::pin::pin!(cancel);

    // 1. Submit. A timeout or a stop before the server named the prompt has
    // nothing to stop: the id is not known.
    let prompt_id = tokio::select! {
        submitted = submit(&http, &request.prompt) => submitted?,
        () = tokio::time::sleep_until(deadline) => return Err(RunError::Timeout { stopped: false }),
        () = &mut cancel => return Err(RunError::Cancelled),
    };
    eprintln!("blut-web comfy run: queued prompt {}", shown(&prompt_id));

    // 2. Wait.
    let entry = tokio::select! {
        done = wait(&http, &prompt_id) => done?,
        () = tokio::time::sleep_until(deadline) => {
            let stopped = stop(&http, &prompt_id).await;
            return Err(RunError::Timeout { stopped });
        }
        () = &mut cancel => {
            stop(&http, &prompt_id).await;
            return Err(RunError::Cancelled);
        }
    };

    // 3. Fetch. The prompt is done, so there is nothing left to stop. What
    // the fetch makes is noted in `made`, outside its future, so that a
    // timeout or a stop, which drop the future mid-file, can remove it too.
    let mut made = Made::default();
    let fetched = tokio::select! {
        fetched = fetch(&http, nodes, &entry, &request.out, request.limits, &mut made) => fetched,
        () = tokio::time::sleep_until(deadline) => Err(RunError::Timeout { stopped: false }),
        () = &mut cancel => Err(RunError::Cancelled),
    };

    // 4. Record. A run that fails from step 3 on leaves nothing in `out`: no
    // output stays without its record.
    let recorded = fetched.and_then(|files| {
        let result = RunResult {
            schema: RESULT_SCHEMA.to_string(),
            server: request.server.to_string(),
            prompt_id,
            files,
        };
        write_result(&request.out, &result).map(|()| result)
    });
    if recorded.is_err() {
        made.remove();
    }
    recorded
}

/// `POST /prompt`; the prompt id.
async fn submit(http: &Http, prompt: &Value) -> Result<String, RunError> {
    let mut id = [0u8; 16];
    getrandom::getrandom(&mut id).map_err(|e| RunError::Local(format!("make a client id: {e}")))?;
    let body = json!({"prompt": prompt, "client_id": faster_hex::hex_string(&id)});
    let (status, answer) = http.json(Method::POST, "/prompt", Some(&body)).await?;
    if status == StatusCode::BAD_REQUEST {
        return Err(RunError::Refused(node_errors(&answer)));
    }
    if status != StatusCode::OK {
        return Err(RunError::Protocol(format!(
            "/prompt: HTTP {status}: {}",
            shown_json(&answer)
        )));
    }
    if let Some(errors) = answer.get("node_errors").and_then(Value::as_object)
        && !errors.is_empty()
    {
        // Queued, but some outputs were left out as invalid.
        eprintln!(
            "blut-web comfy run: ComfyUI queued the prompt without some outputs:\n{}",
            node_errors(&answer)
        );
    }
    match answer.get("prompt_id").and_then(Value::as_str) {
        Some(id) if !id.is_empty() && id.len() <= 256 && !id.chars().any(char::is_control) => {
            Ok(id.to_string())
        }
        _ => Err(RunError::Protocol(format!(
            "/prompt: no usable prompt_id in {}",
            shown_json(&answer)
        ))),
    }
}

/// The most node errors a refusal ([`RunError::Refused`]) lists, one line
/// each; the rest are counted.
pub const MAX_ERROR_LINES: usize = 50;

/// ComfyUI's validation errors, one line each, escaped: the first
/// [`MAX_ERROR_LINES`], then how many more there are. A node's id and class
/// are escaped once for all its lines, and an error past the limit is only
/// counted, so the work and the text are bounded however many errors the
/// server reports.
fn node_errors(answer: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(error) = answer.get("error") {
        let message = error.get("message").map(shown_json).unwrap_or_default();
        let details = error.get("details").map(shown_json).unwrap_or_default();
        lines.push(if details.is_empty() {
            message
        } else {
            format!("{message}: {details}")
        });
    }
    let mut listed = 0;
    let mut more = 0;
    if let Some(nodes) = answer.get("node_errors").and_then(Value::as_object) {
        for (node, report) in nodes {
            let errors = report
                .get("errors")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice);
            let room = MAX_ERROR_LINES - listed;
            more += errors.len().saturating_sub(room);
            let errors = &errors[..errors.len().min(room)];
            if errors.is_empty() {
                continue;
            }
            let node = shown(node);
            let class = report.get("class_type").map(shown_json).unwrap_or_default();
            for error in errors {
                let message = error.get("message").map(shown_json).unwrap_or_default();
                let details = error.get("details").map(shown_json).unwrap_or_default();
                lines.push(format!(
                    "  node {node} ({class}): {message}{}",
                    if details.is_empty() {
                        String::new()
                    } else {
                        format!(": {details}")
                    }
                ));
            }
            listed += errors.len();
        }
    }
    if more > 0 {
        lines.push(format!(
            "  and {more} more node error{}, not listed",
            if more == 1 { "" } else { "s" }
        ));
    }
    if lines.is_empty() {
        lines.push(shown_json(answer));
    }
    lines.join("\n")
}

/// Poll `/history/{id}` until the prompt completes; its history entry.
async fn wait(http: &Http, prompt_id: &str) -> Result<Value, RunError> {
    let path = format!("/history/{}", encode(prompt_id));
    let mut delay = FIRST_POLL;
    loop {
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(LONGEST_POLL);
        let (status, answer) = http.json(Method::GET, &path, None).await?;
        if status != StatusCode::OK {
            return Err(RunError::Protocol(format!(
                "{path}: HTTP {status}: {}",
                shown_json(&answer)
            )));
        }
        let Some(entry) = answer.get(prompt_id) else {
            continue; // Still queued or running.
        };
        let state = entry.get("status");
        if state
            .and_then(|s| s.get("status_str"))
            .and_then(Value::as_str)
            == Some("error")
        {
            return Err(RunError::Execution(execution_error(entry)));
        }
        if state
            .and_then(|s| s.get("completed"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            return Ok(entry.clone());
        }
    }
}

/// What a failed history entry says went wrong, escaped.
fn execution_error(entry: &Value) -> String {
    let messages = entry
        .get("status")
        .and_then(|s| s.get("messages"))
        .and_then(Value::as_array);
    for message in messages.into_iter().flatten() {
        let (Some(kind), Some(data)) = (message.get(0).and_then(Value::as_str), message.get(1))
        else {
            continue;
        };
        match kind {
            "execution_error" => {
                let field = |key: &str| data.get(key).map(shown_json).unwrap_or_default();
                return format!(
                    "node {} ({}): {}: {}",
                    field("node_id"),
                    field("node_type"),
                    field("exception_type"),
                    field("exception_message")
                );
            }
            "execution_interrupted" => {
                return "the prompt was interrupted on the server".to_string();
            }
            _ => {}
        }
    }
    "the prompt's status is error".to_string()
}

/// Stop the prompt `id`: delete it from the queue while it waits, interrupt
/// it while it runs (naming it, so another prompt is never interrupted).
/// When the queue cannot be read, interrupt naming it. Whether a stop was
/// sent and accepted. Failures are reported and otherwise ignored: the run
/// is ending anyway.
async fn stop(http: &Http, prompt_id: &str) -> bool {
    let in_list = |queue: &Value, list: &str| {
        queue
            .get(list)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|item| item.get(1).and_then(Value::as_str) == Some(prompt_id))
    };
    let queue = tokio::time::timeout(STOP_TIMEOUT, http.json(Method::GET, "/queue", None)).await;
    let (path, body) = match queue {
        Ok(Ok((StatusCode::OK, queue))) if in_list(&queue, "queue_pending") => {
            ("/queue", json!({"delete": [prompt_id]}))
        }
        Ok(Ok((StatusCode::OK, queue))) if !in_list(&queue, "queue_running") => {
            // Neither waiting nor running: it has just ended.
            return false;
        }
        _ => ("/interrupt", json!({"prompt_id": prompt_id})),
    };
    match tokio::time::timeout(STOP_TIMEOUT, http.json(Method::POST, path, Some(&body))).await {
        Ok(Ok((StatusCode::OK, _))) => true,
        Ok(Ok((status, _))) => {
            eprintln!("blut-web comfy run: POST {path} answered HTTP {status}");
            false
        }
        Ok(Err(e)) => {
            eprintln!("blut-web comfy run: POST {path}: {e}");
            false
        }
        Err(_) => {
            eprintln!("blut-web comfy run: POST {path}: no answer");
            false
        }
    }
}

/// One output the server reported.
struct Output {
    node: String,
    filename: String,
    subfolder: String,
    kind: String,
}

/// The output files a history entry lists, checked: every node is one of
/// the prompt's, every file name a plain base name, no two files of a node
/// share a name, and there are at most `max_files`. Linear in the entry's
/// size, and it stops at the first file past `max_files`.
fn outputs(
    nodes: &serde_json::Map<String, Value>,
    entry: &Value,
    max_files: usize,
) -> Result<Vec<Output>, RunError> {
    let mut found: Vec<Output> = Vec::new();
    let mut names: HashSet<(&str, &str)> = HashSet::new();
    let Some(by_node) = entry.get("outputs") else {
        return Ok(found);
    };
    let Some(by_node) = by_node.as_object() else {
        return Err(RunError::Protocol(format!(
            "the history's outputs are not an object: {}",
            shown_json(by_node)
        )));
    };
    for (node, lists) in by_node {
        if !nodes.contains_key(node) {
            return Err(RunError::Protocol(format!(
                "the server reported outputs of node {}, which is not in the prompt",
                shown(node)
            )));
        }
        // Each list (`images`, `gifs`, `audio`, …) holds file descriptions;
        // anything else (text, flags) is not a file.
        for item in lists
            .as_object()
            .into_iter()
            .flat_map(|o| o.values())
            .filter_map(Value::as_array)
            .flatten()
        {
            let Some(filename) = item.get("filename").and_then(Value::as_str) else {
                continue;
            };
            if !is_plain_name(filename) {
                return Err(RunError::Protocol(format!(
                    "the server named an output of node {} \"{}\", which is not a plain file \
                     name; refused",
                    shown(node),
                    shown(filename)
                )));
            }
            if !names.insert((node.as_str(), filename)) {
                return Err(RunError::Protocol(format!(
                    "two outputs of node {} are both named \"{}\"",
                    shown(node),
                    shown(filename)
                )));
            }
            if found.len() == max_files {
                return Err(RunError::Protocol(format!(
                    "the server reported more than {max_files} output files, the most one run \
                     fetches; refused before fetching any"
                )));
            }
            let text = |key: &str, default: &str| {
                item.get(key)
                    .and_then(Value::as_str)
                    .unwrap_or(default)
                    .to_string()
            };
            found.push(Output {
                node: node.clone(),
                filename: filename.to_string(),
                subfolder: text("subfolder", ""),
                kind: text("type", "output"),
            });
        }
    }
    Ok(found)
}

/// What one run may still fetch, of [`Limits::max_bytes`].
struct Budget {
    limit: u64,
    left: u64,
}

impl Budget {
    fn new(limit: u64) -> Self {
        Self { limit, left: limit }
    }

    /// Take `bytes` of the output `path`, or fail: the run is over its limit.
    fn take(&mut self, bytes: u64, path: &str) -> Result<(), RunError> {
        self.left = self.left.checked_sub(bytes).ok_or_else(|| {
            RunError::Protocol(format!(
                "{path}: the output files come to more than {} bytes, the most one run fetches; \
                 what was fetched is removed",
                self.limit
            ))
        })?;
        Ok(())
    }
}

/// The files and directories a run made, in the order it made them.
#[derive(Debug, Default)]
struct Made {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}

impl Made {
    /// Create `dir` and its missing parents, noting each one made.
    fn create_dirs(&mut self, dir: &Path) -> Result<(), RunError> {
        let mut missing = Vec::new();
        let mut at = Some(dir);
        while let Some(path) = at.filter(|p| !p.as_os_str().is_empty() && !p.is_dir()) {
            missing.push(path);
            at = path.parent();
        }
        for path in missing.into_iter().rev() {
            match std::fs::create_dir(path) {
                Ok(()) => self.dirs.push(path.to_path_buf()),
                // Made by someone else meanwhile: not ours to remove.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && path.is_dir() => {}
                Err(e) => return Err(local("create", path, e)),
            }
        }
        Ok(())
    }

    /// Remove what was made: the files, then the directories, deepest first.
    /// A directory is removed only when empty, so nothing else is. The run
    /// is failing already, so a failure here is reported and passed over.
    fn remove(&self) {
        for file in self.files.iter().rev() {
            if let Err(e) = std::fs::remove_file(file)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!(
                    "blut-web comfy run: cannot remove the partial output {}: {e}",
                    shown(&file.display().to_string())
                );
            }
        }
        for dir in self.dirs.iter().rev() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Fetch every output file into `out`, at most `limits`, noting in `made`
/// each file and directory it makes.
async fn fetch(
    http: &Http,
    nodes: &serde_json::Map<String, Value>,
    entry: &Value,
    out: &Path,
    limits: Limits,
    made: &mut Made,
) -> Result<Vec<FetchedFile>, RunError> {
    let wanted = outputs(nodes, entry, limits.max_files)?;
    made.create_dirs(out)?;
    let mut budget = Budget::new(limits.max_bytes);
    let mut files = Vec::with_capacity(wanted.len());
    for output in wanted {
        let dir = out.join(&output.node);
        made.create_dirs(&dir)?;
        let query = format!(
            "/view?filename={}&subfolder={}&type={}",
            encode(&output.filename),
            encode(&output.subfolder),
            encode(&output.kind)
        );
        let (bytes, sha256) = http
            .download(&query, &dir.join(&output.filename), &mut budget, made)
            .await?;
        files.push(FetchedFile {
            path: format!("{}/{}", output.node, output.filename),
            node: output.node,
            filename: output.filename,
            subfolder: output.subfolder,
            kind: output.kind,
            bytes,
            sha256,
        });
    }
    Ok(files)
}

/// Write `result` to `<out>/comfy-result.json`, atomically.
fn write_result(out: &Path, result: &RunResult) -> Result<(), RunError> {
    std::fs::create_dir_all(out).map_err(|e| local("create", out, e))?;
    let mut text = serde_json::to_string_pretty(result).expect("a run result serializes");
    text.push('\n');
    let target = out.join(RESULT_FILE);
    let temp = out.join(format!(".{RESULT_FILE}.tmp"));
    let written = std::fs::write(&temp, text)
        .map_err(|e| local("write", &temp, e))
        .and_then(|()| std::fs::rename(&temp, &target).map_err(|e| local("rename", &target, e)));
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// `GET /object_info`: the server's node definitions.
pub async fn object_info(server: &ServerUrl) -> Result<Value, RunError> {
    let http = Http::new(server);
    let (status, answer) = http.json(Method::GET, "/object_info", None).await?;
    if status != StatusCode::OK || !answer.is_object() {
        return Err(RunError::Protocol(format!(
            "/object_info: HTTP {status}, not an object of node definitions"
        )));
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_urls() {
        for good in [
            "http://127.0.0.1:8188",
            "http://127.0.0.1:8188/",
            "http://localhost",
            "http://gpu-box.lan:8188",
            "http://[::1]:8188",
        ] {
            let url = ServerUrl::parse(good).unwrap_or_else(|e| panic!("{good}: {e}"));
            assert_eq!(url.to_string(), good.trim_end_matches('/'));
        }
        for bad in [
            "https://gpu-box:8188",
            "127.0.0.1:8188",
            "http://",
            "http:///x",
            "http://host:8188/api",
            "http://host:8188?x=1",
            "http://user@host:8188",
            "http://host:99999",
            "http://host:0",
            "http://host:",
            "http://ho st:8188",
            "ftp://host",
        ] {
            assert!(ServerUrl::parse(bad).is_err(), "{bad} was accepted");
        }
        let https = ServerUrl::parse("https://x").unwrap_err();
        assert!(https.contains("Q6"), "{https}");
    }

    #[test]
    fn encoding_keeps_only_unreserved_bytes() {
        assert_eq!(encode("ComfyUI_00001_.png"), "ComfyUI_00001_.png");
        assert_eq!(encode("a b&c=d/../é"), "a%20b%26c%3Dd%2F..%2F%C3%A9");
        assert_eq!(encode(""), "");
    }

    #[test]
    fn server_text_is_escaped() {
        assert_eq!(shown("ok"), "ok");
        assert_eq!(shown("a\u{1b}[2Jb\nc\u{9b}"), "a\\u{1b}[2Jb\\nc\\u{9b}");
        assert!(shown(&"x".repeat(5000)).ends_with('…'));
        assert_eq!(shown_json(&json!([1, "a\u{1b}"])), "[1,\\\"a\\\\u001b\\\"]");
        // Cut by the bytes of the escaped text, whatever the characters.
        for long in [
            "x".repeat(5000),
            "\u{20000}".repeat(5000),
            "\u{e0001}".repeat(5000),
        ] {
            let cut = shown(&long);
            assert!(cut.len() <= SHOWN_BYTES + '…'.len_utf8(), "{}", cut.len());
            assert!(cut.ends_with('…'));
            let json = shown_json(&json!([long]));
            assert!(json.len() <= SHOWN_BYTES + '…'.len_utf8(), "{}", json.len());
            assert!(json.ends_with('…'), "{json}");
        }
    }

    /// Text far longer than what is shown costs what is shown: only the
    /// part kept is escaped (or, for a JSON value, written out). Each call
    /// below escaped all of its 4 MiB of text, or wrote out all of its
    /// million-item list, before it was cut, a minute or more for the lot in
    /// a debug build; now it takes milliseconds.
    #[test]
    fn only_what_is_shown_of_server_text_is_escaped() {
        let text = "\u{e0001}".repeat(1 << 20);
        let value = Value::Array(vec![Value::String("\u{e0001}".into()); 1 << 20]);
        let start = std::time::Instant::now();
        for _ in 0..500 {
            assert!(shown(&text).ends_with('…'));
            assert!(shown_json(&value).ends_with('…'));
            let took = start.elapsed();
            assert!(took < Duration::from_secs(10), "took {took:?}");
        }
    }

    /// One line per node error up to [`MAX_ERROR_LINES`], then a count: a
    /// node with a long id and thousands of errors is neither written out
    /// nor escaped once per error.
    #[test]
    fn node_errors_list_at_most_their_limit_and_count_the_rest() {
        let node = "\u{20000}".repeat(10_000);
        let errors: Vec<Value> = (0..10_000)
            .map(|i| json!({"message": format!("bad {i}")}))
            .collect();
        // "7" first both in the order written and in key order.
        let answer = json!({
            "node_errors": {
                "7": {"class_type": "K", "errors": [{"message": "also bad"}]},
                node: {"class_type": "C".repeat(5000), "errors": errors}
            }
        });
        let start = std::time::Instant::now();
        let text = node_errors(&answer);
        let took = start.elapsed();
        let head = |s: &str| s.chars().take(200).collect::<String>();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), MAX_ERROR_LINES + 1, "{}", head(&text));
        assert_eq!(lines[0], "  node 7 (K): also bad");
        assert!(lines[1].ends_with("…): bad 0"), "{}", head(lines[1]));
        assert_eq!(
            lines[MAX_ERROR_LINES],
            format!(
                "  and {} more node errors, not listed",
                10_001 - MAX_ERROR_LINES
            )
        );
        assert!(
            text.len() < MAX_ERROR_LINES * 3 * SHOWN_BYTES,
            "{}",
            text.len()
        );
        assert!(took < Duration::from_secs(10), "took {took:?}");
        // One more is "error", not "errors".
        let errors: Vec<Value> = (0..=MAX_ERROR_LINES).map(|_| json!({})).collect();
        let text = node_errors(&json!({"node_errors": {"1": {"errors": errors}}}));
        assert!(
            text.ends_with("and 1 more node error, not listed"),
            "{text}"
        );
    }

    #[test]
    fn node_errors_name_each_node_and_escape_it() {
        let answer = json!({
            "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation", "details": ""},
            "node_errors": {"4": {"errors": [{"type": "value_not_in_list",
                "message": "Value not in list", "details": "ckpt_name: 'x\u{1b}[31m.safetensors' not in []",
                "extra_info": {}}], "dependent_outputs": ["9"], "class_type": "CheckpointLoaderSimple"}}
        });
        let text = node_errors(&answer);
        assert!(
            text.starts_with("Prompt outputs failed validation"),
            "{text}"
        );
        assert!(
            text.contains("node 4 (CheckpointLoaderSimple): Value not in list: ckpt_name"),
            "{text}"
        );
        assert!(!text.contains('\u{1b}'), "{text}");
    }

    fn prompt_nodes() -> serde_json::Map<String, Value> {
        json!({"9": {"class_type": "SaveImage", "inputs": {}}, "10": {"class_type": "SaveImage", "inputs": {}}})
            .as_object()
            .unwrap()
            .clone()
    }

    fn images(node: &str, names: &[String]) -> Value {
        let list: Vec<Value> = names.iter().map(|n| json!({"filename": n})).collect();
        json!({"outputs": {node: {"images": list}}})
    }

    #[test]
    fn outputs_are_counted_and_a_name_twice_in_one_node_is_refused() {
        let nodes = prompt_nodes();
        let names: Vec<String> = (0..5).map(|i| format!("f{i}.png")).collect();
        assert_eq!(outputs(&nodes, &images("9", &names), 5).unwrap().len(), 5);
        let err = outputs(&nodes, &images("9", &names), 4)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("more than 4 output files"), "{err}");

        let twice = ["a.png".to_string(), "b.png".into(), "a.png".into()];
        let err = outputs(&nodes, &images("9", &twice), 10)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("both named \"a.png\""), "{err}");
        // The same name in two nodes is two files.
        let entry = json!({"outputs": {
            "9": {"images": [{"filename": "a.png"}]},
            "10": {"images": [{"filename": "a.png", "subfolder": "s", "type": "temp"}]}}});
        let found = outputs(&nodes, &entry, 10).unwrap();
        assert_eq!(found.len(), 2);
        let ten = found.iter().find(|o| o.node == "10").unwrap();
        assert_eq!(
            (
                ten.filename.as_str(),
                ten.subfolder.as_str(),
                ten.kind.as_str()
            ),
            ("a.png", "s", "temp")
        );
    }

    #[test]
    fn the_byte_budget_is_for_the_whole_run() {
        let mut budget = Budget::new(10);
        budget.take(4, "/view?a").unwrap();
        budget.take(6, "/view?b").unwrap();
        let err = budget.take(1, "/view?c").unwrap_err().to_string();
        assert!(
            err.contains("/view?c") && err.contains("more than 10 bytes"),
            "{err}"
        );
        assert_eq!(Limits::default().max_bytes, MAX_RUN_BYTES);
        assert_eq!(Limits::default().max_files, MAX_OUTPUT_FILES);
    }

    #[test]
    fn exit_codes() {
        assert_eq!(RunError::Usage(String::new()).exit_code(), 2);
        assert_eq!(RunError::Refused(String::new()).exit_code(), 2);
        assert_eq!(RunError::Execution(String::new()).exit_code(), 1);
        assert_eq!(RunError::Local(String::new()).exit_code(), 1);
        assert_eq!(RunError::Unreachable(String::new()).exit_code(), 75);
        assert_eq!(RunError::Protocol(String::new()).exit_code(), 1);
        assert_eq!(RunError::Timeout { stopped: true }.exit_code(), 1);
        assert_eq!(RunError::Cancelled.exit_code(), 130);
    }
}
