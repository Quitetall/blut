// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The ComfyUI client behind `blut-web comfy run` and `object-info`
//! (docs/GUI.md §5, "Delegate"). Plain HTTP/1.1 over hyper, which axum
//! already pulls in: no TLS stack (Q6) and no second HTTP library. Only the
//! `comfy` commands use it; no web route calls ComfyUI, so the server never
//! opens a request to an address a client chose.
//!
//! [`run`] sends a prompt, which inside a job is that job's data: the
//! `comfy.prompt` cookbook node runs `blut-web comfy run`. So it sends only
//! where its [`Reach`] lets it (docs/EXPORT_BOUNDARY.md §10, EMIT-3): to a
//! server on this machine ([`ServerUrl::on_this_machine`]: a loopback
//! address, or `localhost`, connected to only at the loopback addresses it
//! resolves to), unless the engine told the process that its job's custody
//! lets bytes leave this machine (`BLUT_MAY_LEAVE_BOX=1`,
//! [`Reach::from_env`]). Anything else is refused ([`RunError::Stays`])
//! before a connection is opened. `object-info` sends no job's data, and
//! asks any server.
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
//!    name ([`is_plain_name`]: no path, no character that reorders text or
//!    only hides, and, in what shows of it, no leading `-`, no blank at
//!    either end, no trailing `.`, no Windows device name), no two names of
//!    a node may look alike ([`look_alike_key`]), and each path must be one
//!    entry in its folder, all checked before the first file is fetched.
//!    Nor for amounts: one run fetches at most [`Limits::max_files`] files
//!    (also checked before the first) and [`Limits::max_bytes`] bytes over
//!    all of them.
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
//!
//! No answer is parsed into a [`serde_json::Value`], which can take a
//! hundred times the bytes of its text: each is read once, as it is parsed,
//! keeping only what the client uses (the prompt id, the first node errors,
//! the prompt's status and output files, whether it is queued), and each
//! request reads at most its own number of bytes. The answers to
//! `POST /interrupt` and to deleting from the queue are not read at all:
//! only their status is used. What one answer costs is its bytes and what
//! is kept.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::OsStr;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use http_body_util::{BodyExt as _, Full};
use hyper::body::Bytes;
use hyper::{Method, Request, StatusCode, Uri, header};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::connect::dns::{GaiResolver, Name};
use hyper_util::rt::TokioExecutor;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::ser::CompactFormatter;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;
use tokio::time::Instant;

use super::convert::{is_plain_name, look_alike_key};
use super::stream::{self, Field, IsObject, Leaf, LeafPick, Lenient, Pick, Sink, Transcode};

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
/// The most bytes read of an answer to `POST /prompt`. ComfyUI gives an
/// error for each bad input, and a value-not-in-list error quotes every
/// choice the server has, so a refusal can run to MiB; a message lists only
/// the first [`MAX_ERROR_LINES`] errors.
const MAX_PROMPT_ANSWER: usize = 8 * 1024 * 1024;
/// The most bytes read of a `/history/{id}` answer: the prompt it echoes (at
/// most 128 KiB, one command-line argument) and the descriptions of up to
/// [`MAX_OUTPUT_FILES`] files.
const MAX_HISTORY_ANSWER: usize = 16 * 1024 * 1024;
/// The most bytes read of a `/queue` answer, which holds each waiting
/// prompt whole, or of an `/object_info` answer, a few MiB for a full
/// server.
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

    /// Whether this names a server on this machine: a loopback address
    /// (`127.0.0.0/8`, `::1`, or `::ffff:127.x.y.z`), or the name
    /// `localhost`, which [`Http`] connects to only at the loopback
    /// addresses it resolves to. Any other name may resolve anywhere, and
    /// an address in another form (`127.1`, `0.0.0.0`) is not taken for
    /// one.
    pub fn on_this_machine(&self) -> bool {
        let Ok(parsed) = self.authority.parse::<hyper::http::uri::Authority>() else {
            return false;
        };
        let host = parsed.host();
        let bare = host
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(host);
        match bare.parse::<IpAddr>() {
            Ok(ip) => ip.to_canonical().is_loopback(),
            Err(_) => {
                let name = bare.strip_suffix('.').unwrap_or(bare);
                name.eq_ignore_ascii_case("localhost")
            }
        }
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

impl Prefix {
    /// What was kept, without a character cut in two at its end.
    fn text(&self) -> &str {
        match std::str::from_utf8(&self.kept) {
            Ok(text) => text,
            Err(e) => std::str::from_utf8(&self.kept[..e.valid_up_to()]).unwrap_or_default(),
        }
    }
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

/// A whole answer as [`shown`] shows it, as the server wrote it, JSON or
/// not. Every character escapes to at least its own bytes, so a prefix a
/// character longer than [`SHOWN_BYTES`] is always cut with its `…`, and
/// only that prefix is read.
fn shown_answer(answer: &[u8]) -> String {
    if answer.iter().all(u8::is_ascii_whitespace) {
        return "an empty answer".to_string();
    }
    let prefix = &answer[..answer.len().min(SHOWN_BYTES + 4)];
    shown(&String::from_utf8_lossy(prefix))
}

/// A JSON value from the server as [`shown`] shows it, made as the value
/// is read: a string escaped and cut, any other value written out as
/// compact JSON only until it passes what is shown, then escaped and cut.
/// Nothing of the value is held but what is shown.
struct Shown;

impl Shown {
    /// What `write` writes as compact JSON, cut and escaped. Every character
    /// escapes to at least its own bytes, so a prefix one character longer
    /// than [`SHOWN_BYTES`] is always cut with its `…`.
    fn compact<E>(
        write: impl FnOnce(Transcode<'_, '_, Prefix, CompactFormatter>) -> Result<(), E>,
    ) -> Result<String, E> {
        let mut prefix = Prefix {
            kept: Vec::new(),
            limit: SHOWN_BYTES + 4,
        };
        let mut sink = Sink::new(&mut prefix, CompactFormatter);
        write(Transcode(&mut sink))?;
        // A write that failed is the cut: what was kept is shown.
        let _ = sink.finish();
        Ok(shown(prefix.text()))
    }
}

impl<'de> DeserializeSeed<'de> for Shown {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Shown {
    type Value = String;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
        Ok(shown(v))
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<String, E> {
        Self::compact(|t| t.visit_bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<String, E> {
        Self::compact(|t| t.visit_i64(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<String, E> {
        Self::compact(|t| t.visit_u64(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<String, E> {
        Self::compact(|t| t.visit_f64(v))
    }

    fn visit_unit<E: de::Error>(self) -> Result<String, E> {
        Self::compact(|t| t.visit_unit())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<String, A::Error> {
        Self::compact(|t| t.visit_seq(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<String, A::Error> {
        Self::compact(|t| t.visit_map(map))
    }
}

// ── where it may send ───────────────────────────────────────────────

/// Where [`run`] may send its prompt (docs/EXPORT_BOUNDARY.md §10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reach {
    /// Only to a server on this machine ([`ServerUrl::on_this_machine`]).
    /// What a run is unless told otherwise.
    #[default]
    ThisMachine,
    /// To any server: the job's custody lets its data leave this machine.
    AnyHost,
}

impl Reach {
    /// What the engine told this process ([`ENV_MAY_LEAVE_BOX`]): any host
    /// only when it is exactly `1`, which BLUT sets on a node only when its
    /// job's tenant and effective custody let bytes leave this machine.
    /// Unset (a shell), `0` or anything else: this machine only.
    pub fn from_env() -> Self {
        Self::told(std::env::var_os(ENV_MAY_LEAVE_BOX).as_deref())
    }

    /// The reach a value of [`ENV_MAY_LEAVE_BOX`] gives ([`Reach::from_env`]).
    fn told(value: Option<&OsStr>) -> Self {
        match value {
            Some(value) if value == "1" => Reach::AnyHost,
            _ => Reach::ThisMachine,
        }
    }

    /// Whether a connection to `ip` stays within this reach.
    fn admits(self, ip: IpAddr) -> bool {
        match self {
            Reach::ThisMachine => ip.to_canonical().is_loopback(),
            Reach::AnyHost => true,
        }
    }
}

/// The variable the engine sets on every command it starts, `1` when the
/// job's data may leave this machine (`blut::commands::stage`).
pub const ENV_MAY_LEAVE_BOX: &str = blut::commands::stage::ENV_MAY_LEAVE_BOX;

/// Resolves a server's name for [`Http`] as the system does, keeping only
/// the addresses its [`Reach`] admits: under [`Reach::ThisMachine`] only
/// loopback ones, so a name is checked at the addresses connected to, not
/// by its spelling alone (a `localhost` the system looks up in DNS under a
/// search domain resolves elsewhere). A name with none left is not found.
/// An address literal is never resolved: [`ServerUrl::on_this_machine`]
/// checks it before.
#[derive(Clone)]
struct Resolver {
    system: GaiResolver,
    reach: Reach,
}

impl tower_service::Service<Name> for Resolver {
    type Response = std::vec::IntoIter<SocketAddr>;
    type Error = std::io::Error;
    type Future = Pin<Box<dyn Future<Output = std::io::Result<Self::Response>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.system.poll_ready(cx)
    }

    fn call(&mut self, name: Name) -> Self::Future {
        let reach = self.reach;
        let found = self.system.call(name);
        Box::pin(async move { within(reach, found.await?).map(Vec::into_iter) })
    }
}

/// The addresses of `found` that `reach` admits, or not found when none is.
fn within(
    reach: Reach,
    found: impl Iterator<Item = SocketAddr>,
) -> std::io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = found.filter(|a| reach.admits(a.ip())).collect();
    if addrs.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "the name resolves to no address this run may reach",
        ));
    }
    Ok(addrs)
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
    /// The server is not on this machine, and the prompt may not leave it
    /// ([`Reach::ThisMachine`]); nothing was sent (exit 77, not Open).
    Stays(String),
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
            RunError::Stays(_) => super::cli::EXIT_STAYS,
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
            RunError::Stays(why) => write!(f, "{why}"),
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

/// One server, over one connection pool, reached only within its
/// [`Reach`].
struct Http {
    server: ServerUrl,
    client: Client<HttpConnector<Resolver>, Full<Bytes>>,
}

impl Http {
    /// A client of `server`, or [`RunError::Stays`] when `reach` does not
    /// let a request go to it: under [`Reach::ThisMachine`], a server not
    /// [`ServerUrl::on_this_machine`] is refused before anything opens, and
    /// a name is connected to only at the loopback addresses it resolves
    /// to ([`Resolver`]).
    fn new(server: &ServerUrl, reach: Reach) -> Result<Self, RunError> {
        if reach == Reach::ThisMachine && !server.on_this_machine() {
            return Err(RunError::Stays(format!(
                "the ComfyUI server {server} is not on this machine, and nothing said this \
                 prompt may leave it: give a loopback address or localhost. Inside a job, BLUT \
                 sets {ENV_MAY_LEAVE_BOX}=1 only when the job's custody lets its data leave \
                 this machine (docs/EXPORT_BOUNDARY.md §10); from a shell, set it yourself to \
                 send the prompt to another machine"
            )));
        }
        let mut connector = HttpConnector::new_with_resolver(Resolver {
            system: GaiResolver::new(),
            reach,
        });
        connector.set_connect_timeout(Some(CONNECT_TIMEOUT));
        #[expect(
            clippy::disallowed_methods,
            reason = "the ComfyUI client, an EGRESS entry (export::surfaces)"
        )]
        let client = Client::builder(TokioExecutor::new()).build(connector);
        Ok(Self {
            server: server.clone(),
            client,
        })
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

    /// A request, and its answer's bytes: at most `max` of them, all within
    /// [`REQUEST_TIMEOUT`]. The answer is not parsed here: each caller reads
    /// from it only what it uses.
    async fn fetch(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
        max: usize,
    ) -> Result<(StatusCode, Vec<u8>), RunError> {
        let exchange = async {
            let response = self.send(method, path, body).await?;
            let status = response.status();
            // Room for the length the server gives, within `max`; without
            // one, the answer is read in growing steps.
            let length = response
                .headers()
                .get(header::CONTENT_LENGTH)
                .and_then(|value| value.to_str().ok()?.parse::<usize>().ok())
                .unwrap_or(0);
            let mut bytes = Vec::with_capacity(length.min(max));
            let mut body = response.into_body();
            while let Some(frame) = body.frame().await {
                let frame = frame
                    .map_err(|e| RunError::Protocol(format!("{path}: reading the answer: {e}")))?;
                if let Ok(data) = frame.into_data() {
                    if data.len() > max - bytes.len() {
                        return Err(RunError::Protocol(format!(
                            "{path}: the answer is longer than {max} bytes, the most read of it"
                        )));
                    }
                    bytes.extend_from_slice(&data);
                }
            }
            Ok((status, bytes))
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
    /// Where the prompt may go (`blut-web comfy run` uses
    /// [`Reach::from_env`]).
    pub reach: Reach,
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
    let http = Http::new(&request.server, request.reach)?;
    let mut cancel = std::pin::pin!(cancel);

    // 1. Submit. A timeout or a stop before the server named the prompt has
    // nothing to stop: the id is not known.
    let prompt_id = tokio::select! {
        submitted = submit(&http, &request.prompt) => submitted?,
        () = tokio::time::sleep_until(deadline) => return Err(RunError::Timeout { stopped: false }),
        () = &mut cancel => return Err(RunError::Cancelled),
    };
    eprintln!("blut-web comfy run: queued prompt {}", shown(&prompt_id));

    // 2. Wait. The outputs it reports are checked before any is fetched.
    let wanted = tokio::select! {
        done = wait(&http, &prompt_id, nodes, request.limits.max_files) => done?,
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
        fetched = fetch(&http, wanted, &request.out, request.limits.max_bytes, &mut made) => fetched,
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
    let (status, bytes) = http
        .fetch(Method::POST, "/prompt", Some(&body), MAX_PROMPT_ANSWER)
        .await?;
    if status != StatusCode::OK && status != StatusCode::BAD_REQUEST {
        return Err(RunError::Protocol(format!(
            "/prompt: HTTP {status}: {}",
            shown_answer(&bytes)
        )));
    }
    let answer = stream::read(&bytes, Lenient(PromptAnswerPick)).map_err(|e| {
        RunError::Protocol(format!(
            "/prompt: HTTP {status}, and the answer is not JSON: {e}"
        ))
    })?;
    if status == StatusCode::BAD_REQUEST {
        return Err(RunError::Refused(answer.node_errors(&bytes)));
    }
    if answer.nodes > 0 {
        // Queued, but some outputs were left out as invalid.
        eprintln!(
            "blut-web comfy run: ComfyUI queued the prompt without some outputs:\n{}",
            answer.node_errors(&bytes)
        );
    }
    match answer.prompt_id {
        Leaf::Str(id) if !id.is_empty() && id.len() <= 256 && !id.chars().any(char::is_control) => {
            Ok(id)
        }
        _ => Err(RunError::Protocol(format!(
            "/prompt: no usable prompt_id in {}",
            shown_answer(&bytes)
        ))),
    }
}

/// The most node errors a refusal ([`RunError::Refused`]) lists, one line
/// each; the rest are counted.
pub const MAX_ERROR_LINES: usize = 50;

/// What the client reads of an answer to `POST /prompt`: the prompt id and
/// ComfyUI's validation errors, as the lines a message lists. The first
/// [`MAX_ERROR_LINES`] node errors are kept, each [`Shown`] as it is read,
/// and the rest only counted, so what is held is bounded however many
/// errors the server reports.
#[derive(Default)]
struct PromptAnswer {
    prompt_id: Leaf,
    /// `error`, as one line, when the answer has one.
    error: Option<String>,
    /// How many nodes `node_errors` names.
    nodes: usize,
    /// A line for each node error listed.
    lines: Vec<String>,
    /// How many node errors are not listed.
    more: usize,
}

impl PromptAnswer {
    /// The validation errors, one line each: `error`, the node errors
    /// listed, and how many more there are. When the answer holds none of
    /// these, it is shown as the server wrote it (`answer`, its bytes).
    fn node_errors(&self, answer: &[u8]) -> String {
        let mut lines: Vec<String> = self.error.iter().chain(&self.lines).cloned().collect();
        if self.more > 0 {
            lines.push(format!(
                "  and {} more node error{}, not listed",
                self.more,
                if self.more == 1 { "" } else { "s" }
            ));
        }
        if lines.is_empty() {
            lines.push(shown_answer(answer));
        }
        lines.join("\n")
    }
}

/// Reads a [`PromptAnswer`].
struct PromptAnswerPick;

impl<'de> Pick<'de> for PromptAnswerPick {
    type Value = PromptAnswer;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<PromptAnswer, A::Error> {
        let mut answer = PromptAnswer::default();
        while let Some(field) = map.next_key_seed(Field(&["prompt_id", "error", "node_errors"]))? {
            match field {
                Some(0) => answer.prompt_id = map.next_value_seed(Lenient(LeafPick))?,
                Some(1) => answer.error = Some(map.next_value_seed(Lenient(MessagePick))?.line()),
                Some(_) => {
                    // A key given twice counts once, its last value, as in
                    // a parsed object.
                    answer.nodes = 0;
                    answer.lines.clear();
                    answer.more = 0;
                    map.next_value_seed(Lenient(NodeErrorsPick(&mut answer)))?;
                }
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(answer)
    }
}

/// An error's `message` and `details`, each [`Shown`].
#[derive(Default)]
struct Message {
    message: String,
    details: String,
}

impl Message {
    /// `message: details`, or the message alone when there are no details.
    fn line(&self) -> String {
        if self.details.is_empty() {
            self.message.clone()
        } else {
            format!("{}: {}", self.message, self.details)
        }
    }
}

/// Reads a [`Message`].
struct MessagePick;

impl<'de> Pick<'de> for MessagePick {
    type Value = Message;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Message, A::Error> {
        let mut message = Message::default();
        while let Some(field) = map.next_key_seed(Field(&["message", "details"]))? {
            match field {
                Some(0) => message.message = map.next_value_seed(Shown)?,
                Some(_) => message.details = map.next_value_seed(Shown)?,
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(message)
    }
}

/// Reads `node_errors` into a [`PromptAnswer`]: a line for each error while
/// there is room, a count past it. A node's id is escaped once, for all its
/// lines, and only when it has a line.
struct NodeErrorsPick<'a>(&'a mut PromptAnswer);

impl<'de> Pick<'de> for NodeErrorsPick<'_> {
    type Value = ();

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let answer = self.0;
        while let Some(node) = map.next_key::<String>()? {
            answer.nodes += 1;
            let room = MAX_ERROR_LINES - answer.lines.len();
            let report = map.next_value_seed(Lenient(ReportPick { room }))?;
            answer.more += report.unlisted;
            if report.errors.is_empty() {
                continue;
            }
            let node = shown(&node);
            for error in &report.errors {
                answer.lines.push(format!(
                    "  node {node} ({}): {}",
                    report.class,
                    error.line()
                ));
            }
        }
        Ok(())
    }
}

/// One node's report in `node_errors`: its class, [`Shown`], its first
/// errors, and how many more it has.
#[derive(Default)]
struct Report {
    class: String,
    errors: Vec<Message>,
    unlisted: usize,
}

/// Reads a [`Report`], keeping at most `room` errors.
struct ReportPick {
    room: usize,
}

impl<'de> Pick<'de> for ReportPick {
    type Value = Report;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Report, A::Error> {
        let mut report = Report::default();
        while let Some(field) = map.next_key_seed(Field(&["class_type", "errors"]))? {
            match field {
                Some(0) => report.class = map.next_value_seed(Shown)?,
                Some(_) => {
                    (report.errors, report.unlisted) =
                        map.next_value_seed(Lenient(ErrorsPick { room: self.room }))?;
                }
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(report)
    }
}

/// A node's `errors`: the first `room` of them, and how many more.
struct ErrorsPick {
    room: usize,
}

impl<'de> Pick<'de> for ErrorsPick {
    type Value = (Vec<Message>, usize);

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(Vec<Message>, usize), A::Error> {
        let mut listed = Vec::new();
        let mut more = 0;
        loop {
            if listed.len() < self.room {
                match seq.next_element_seed(Lenient(MessagePick))? {
                    Some(error) => listed.push(error),
                    None => break,
                }
            } else if seq.next_element::<IgnoredAny>()?.is_some() {
                more += 1;
            } else {
                break;
            }
        }
        Ok((listed, more))
    }
}

/// Poll `/history/{id}` until the prompt completes; its output files,
/// checked ([`OutputsSeed`]).
async fn wait(
    http: &Http,
    prompt_id: &str,
    nodes: &Map<String, Value>,
    max_files: usize,
) -> Result<Vec<Output>, RunError> {
    let path = format!("/history/{}", encode(prompt_id));
    let mut delay = FIRST_POLL;
    loop {
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(LONGEST_POLL);
        let (status, bytes) = http
            .fetch(Method::GET, &path, None, MAX_HISTORY_ANSWER)
            .await?;
        if status != StatusCode::OK {
            return Err(RunError::Protocol(format!(
                "{path}: HTTP {status}: {}",
                shown_answer(&bytes)
            )));
        }
        let history = HistoryPick {
            prompt_id,
            nodes,
            max_files,
        };
        let progress = stream::read(&bytes, Lenient(history)).map_err(|e| {
            RunError::Protocol(format!(
                "{path}: HTTP {status}, and the answer is not JSON: {e}"
            ))
        })?;
        match progress {
            Progress::Waiting => {}
            Progress::Failed(why) => return Err(RunError::Execution(why)),
            Progress::Done(outputs) => return outputs,
        }
    }
}

/// Where a prompt is, as its `/history/{id}` answer says.
#[derive(Default)]
enum Progress {
    /// Not in the history: still queued or running.
    #[default]
    Waiting,
    /// Its status is `error`; what went wrong, escaped.
    Failed(String),
    /// It completed: its output files, checked, or why they are refused.
    Done(Result<Vec<Output>, RunError>),
}

/// Reads a `/history/{id}` answer: of all it holds, only the entry of
/// `prompt_id`, and of that only its status and its output files.
struct HistoryPick<'a> {
    prompt_id: &'a str,
    nodes: &'a Map<String, Value>,
    max_files: usize,
}

impl<'de> Pick<'de> for HistoryPick<'_> {
    type Value = Progress;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Progress, A::Error> {
        let mut progress = Progress::Waiting;
        let ours = std::slice::from_ref(&self.prompt_id);
        while let Some(field) = map.next_key_seed(Field(ours))? {
            if field.is_some() {
                let entry = EntryPick {
                    nodes: self.nodes,
                    max_files: self.max_files,
                };
                progress = map.next_value_seed(Lenient(entry))?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(progress)
    }
}

/// Reads one prompt's history entry.
struct EntryPick<'a> {
    nodes: &'a Map<String, Value>,
    max_files: usize,
}

impl<'de> Pick<'de> for EntryPick<'_> {
    type Value = Progress;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Progress, A::Error> {
        let mut status = Status::default();
        let mut outputs = Ok(Vec::new());
        while let Some(field) = map.next_key_seed(Field(&["status", "outputs"]))? {
            match field {
                Some(0) => status = map.next_value_seed(Lenient(StatusPick))?,
                Some(_) => {
                    outputs = map.next_value_seed(OutputsSeed {
                        nodes: self.nodes,
                        max_files: self.max_files,
                    })?;
                }
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        // An error is reported before the outputs are looked at.
        Ok(if status.status_str.as_str() == Some("error") {
            Progress::Failed(
                status
                    .failure
                    .unwrap_or_else(|| "the prompt's status is error".to_string()),
            )
        } else if status.completed == Leaf::Bool(true) {
            Progress::Done(outputs)
        } else {
            Progress::Waiting
        })
    }
}

/// An entry's `status`: `status_str`, `completed`, and what the first
/// failure among its `messages` says.
#[derive(Default)]
struct Status {
    status_str: Leaf,
    completed: Leaf,
    failure: Option<String>,
}

/// Reads a [`Status`].
struct StatusPick;

impl<'de> Pick<'de> for StatusPick {
    type Value = Status;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Status, A::Error> {
        let mut status = Status::default();
        while let Some(field) =
            map.next_key_seed(Field(&["status_str", "completed", "messages"]))?
        {
            match field {
                Some(0) => status.status_str = map.next_value_seed(Lenient(LeafPick))?,
                Some(1) => status.completed = map.next_value_seed(Lenient(LeafPick))?,
                Some(_) => status.failure = map.next_value_seed(Lenient(MessagesPick))?,
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(status)
    }
}

/// A status's `messages`: what the first failure among them says, an
/// `execution_error` or an `execution_interrupted`. The messages after it
/// are read and dropped.
struct MessagesPick;

impl<'de> Pick<'de> for MessagesPick {
    type Value = Option<String>;

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Option<String>, A::Error> {
        while let Some(failure) = seq.next_element_seed(Lenient(StatusMessagePick))? {
            if failure.is_some() {
                stream::skip_rest(seq)?;
                return Ok(failure);
            }
        }
        Ok(None)
    }
}

/// One status message, `[kind, data]`: what it says went wrong, when it is
/// a failure.
struct StatusMessagePick;

impl<'de> Pick<'de> for StatusMessagePick {
    type Value = Option<String>;

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Option<String>, A::Error> {
        let kind = seq
            .next_element_seed(Lenient(LeafPick))?
            .unwrap_or_default();
        let failure = match kind.as_str() {
            Some("execution_error") => seq
                .next_element_seed(Lenient(ExecutionErrorPick))?
                .map(|error| error.line()),
            Some("execution_interrupted") => seq
                .next_element::<IgnoredAny>()?
                .map(|_| "the prompt was interrupted on the server".to_string()),
            _ => None,
        };
        stream::skip_rest(seq)?;
        Ok(failure)
    }
}

/// An `execution_error`'s data, each field [`Shown`].
#[derive(Default)]
struct ExecutionError {
    node_id: String,
    node_type: String,
    exception_type: String,
    exception_message: String,
}

impl ExecutionError {
    fn line(&self) -> String {
        format!(
            "node {} ({}): {}: {}",
            self.node_id, self.node_type, self.exception_type, self.exception_message
        )
    }
}

/// Reads an [`ExecutionError`].
struct ExecutionErrorPick;

impl<'de> Pick<'de> for ExecutionErrorPick {
    type Value = ExecutionError;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<ExecutionError, A::Error> {
        let mut error = ExecutionError::default();
        let fields = [
            "node_id",
            "node_type",
            "exception_type",
            "exception_message",
        ];
        while let Some(field) = map.next_key_seed(Field(&fields))? {
            let slot = match field {
                Some(0) => &mut error.node_id,
                Some(1) => &mut error.node_type,
                Some(2) => &mut error.exception_type,
                Some(_) => &mut error.exception_message,
                None => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
            };
            *slot = map.next_value_seed(Shown)?;
        }
        Ok(error)
    }
}

/// Stop the prompt `id`: delete it from the queue while it waits, interrupt
/// it while it runs (naming it, so another prompt is never interrupted).
/// When the queue cannot be read, interrupt naming it. Whether a stop was
/// sent and accepted. Failures are reported and otherwise ignored: the run
/// is ending anyway.
async fn stop(http: &Http, prompt_id: &str) -> bool {
    let queue = tokio::time::timeout(
        STOP_TIMEOUT,
        http.fetch(Method::GET, "/queue", None, MAX_JSON_BYTES),
    )
    .await;
    let queued = match queue {
        Ok(Ok((StatusCode::OK, bytes))) => stream::read(&bytes, Lenient(QueuePick(prompt_id))).ok(),
        _ => None,
    };
    let (path, body) = match queued {
        Some(queued) if queued.pending => ("/queue", json!({"delete": [prompt_id]})),
        // Neither waiting nor running: it has just ended.
        Some(queued) if !queued.running => return false,
        _ => ("/interrupt", json!({"prompt_id": prompt_id})),
    };
    // Only the status is used: the answer is not read.
    match tokio::time::timeout(STOP_TIMEOUT, http.send(Method::POST, path, Some(&body))).await {
        Ok(Ok(response)) if response.status() == StatusCode::OK => true,
        Ok(Ok(response)) => {
            eprintln!(
                "blut-web comfy run: POST {path} answered HTTP {}",
                response.status()
            );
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

/// Whether a prompt is waiting or running, as `/queue` says.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Queued {
    pending: bool,
    running: bool,
}

/// Reads a `/queue` answer, which lists each prompt waiting or running as
/// `[number, id, prompt, …]`: whether the prompt with this id is among
/// either. Nothing else is kept.
struct QueuePick<'a>(&'a str);

impl<'de> Pick<'de> for QueuePick<'_> {
    type Value = Queued;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Queued, A::Error> {
        let mut queued = Queued::default();
        while let Some(field) = map.next_key_seed(Field(&["queue_pending", "queue_running"]))? {
            match field {
                Some(0) => queued.pending = map.next_value_seed(Lenient(ListsPrompt(self.0)))?,
                Some(_) => queued.running = map.next_value_seed(Lenient(ListsPrompt(self.0)))?,
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(queued)
    }
}

/// Whether a list of queue items holds the prompt with this id.
struct ListsPrompt<'a>(&'a str);

impl<'de> Pick<'de> for ListsPrompt<'_> {
    type Value = bool;

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let mut found = false;
        while let Some(this) = seq.next_element_seed(Lenient(IsPrompt(self.0)))? {
            found |= this;
        }
        Ok(found)
    }
}

/// Whether a queue item, `[number, id, …]`, is the prompt with this id.
struct IsPrompt<'a>(&'a str);

impl<'de> Pick<'de> for IsPrompt<'_> {
    type Value = bool;

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let is = seq.next_element::<IgnoredAny>()?.is_some()
            && seq.next_element_seed(Lenient(Equals(self.0)))? == Some(true);
        stream::skip_rest(seq)?;
        Ok(is)
    }
}

/// Whether a value is this string; nothing is copied.
struct Equals<'a>(&'a str);

impl<'de> Pick<'de> for Equals<'_> {
    type Value = bool;

    fn str<E: de::Error>(self, text: &str) -> Result<bool, E> {
        Ok(text == self.0)
    }
}

/// One output the server reported.
struct Output {
    node: String,
    filename: String,
    subfolder: String,
    kind: String,
}

/// A history entry's `outputs`, checked as it is read: every node is one of
/// the prompt's, every file name a plain base name, no two files of a node
/// share a name or look alike ([`look_alike_key`]), and there are at most
/// `max_files`. Each list of a node (`images`, `gifs`, `audio`, …) holds
/// file descriptions; anything else (text, flags) is not a file. Past the
/// first problem the rest is read and dropped, so what is kept is at most
/// `max_files` descriptions however much the server lists. Linear in the
/// answer's size.
struct OutputsSeed<'a> {
    nodes: &'a Map<String, Value>,
    max_files: usize,
}

impl OutputsSeed<'_> {
    /// `outputs` is not an object: refused, shown as it is.
    fn not_an_object<E>(shown: String) -> Result<Result<Vec<Output>, RunError>, E> {
        Ok(Err(RunError::Protocol(format!(
            "the history's outputs are not an object: {shown}"
        ))))
    }
}

impl<'de> DeserializeSeed<'de> for OutputsSeed<'_> {
    type Value = Result<Vec<Output>, RunError>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OutputsSeed<'_> {
    type Value = Result<Vec<Output>, RunError>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("an object of node id to outputs")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut found = Found {
            files: Vec::new(),
            names: HashMap::new(),
            max_files: self.max_files,
            problem: None,
        };
        while let Some(node) = map.next_key::<String>()? {
            if found.problem.is_none() && !self.nodes.contains_key(&node) {
                found.problem = Some(RunError::Protocol(format!(
                    "the server reported outputs of node {}, which is not in the prompt",
                    shown(&node)
                )));
            }
            if found.problem.is_some() {
                map.next_value::<IgnoredAny>()?;
                continue;
            }
            map.next_value_seed(Lenient(NodeOutputs {
                node: &node,
                found: &mut found,
            }))?;
        }
        Ok(match found.problem {
            Some(problem) => Err(problem),
            None => Ok(found.files),
        })
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_bool(v)?)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_i64(v)?)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_u64(v)?)
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_f64(v)?)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_str(v)?)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Self::not_an_object(Shown.visit_unit()?)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        Self::not_an_object(Shown.visit_seq(seq)?)
    }
}

/// The output files found so far, the names each node has used (by node
/// and [`look_alike_key`], each the first name with that key), and the first
/// problem.
struct Found {
    files: Vec<Output>,
    names: HashMap<(String, String), String>,
    max_files: usize,
    problem: Option<RunError>,
}

impl Found {
    /// Take the file `item` describes, of `node`, or note why it is refused.
    /// A description without a file name is not a file.
    fn add(&mut self, node: &str, item: Item) {
        let Leaf::Str(filename) = item.filename else {
            return;
        };
        if !is_plain_name(&filename) {
            self.problem = Some(RunError::Protocol(format!(
                "the server named an output of node {} \"{}\", which is not a plain file name; \
                 refused",
                shown(node),
                shown(&filename)
            )));
            return;
        }
        // Two names of one node with one key would sit in one folder
        // looking the same: `a.png` beside `a.png`, or `a\u{fe0f}.png`.
        match self
            .names
            .entry((node.to_string(), look_alike_key(&filename)))
        {
            Entry::Occupied(first) if *first.get() == filename => {
                self.problem = Some(RunError::Protocol(format!(
                    "two outputs of node {} are both named \"{}\"",
                    shown(node),
                    shown(&filename)
                )));
                return;
            }
            Entry::Occupied(first) => {
                self.problem = Some(RunError::Protocol(format!(
                    "two outputs of node {} are named \"{}\" and \"{}\", which look the same; \
                     refused",
                    shown(node),
                    shown(first.get()),
                    shown(&filename)
                )));
                return;
            }
            Entry::Vacant(slot) => {
                slot.insert(filename.clone());
            }
        }
        if self.files.len() == self.max_files {
            self.problem = Some(RunError::Protocol(format!(
                "the server reported more than {} output files, the most one run fetches; \
                 refused before fetching any",
                self.max_files
            )));
            return;
        }
        self.files.push(Output {
            node: node.to_string(),
            filename,
            subfolder: item.subfolder.into_str().unwrap_or_default(),
            kind: item.kind.into_str().unwrap_or_else(|| "output".to_string()),
        });
    }
}

/// One node's outputs: an object of lists.
struct NodeOutputs<'a> {
    node: &'a str,
    found: &'a mut Found,
}

impl<'de> Pick<'de> for NodeOutputs<'_> {
    type Value = ();

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key::<IgnoredAny>()?.is_some() {
            map.next_value_seed(Lenient(FileList {
                node: self.node,
                found: &mut *self.found,
            }))?;
        }
        Ok(())
    }
}

/// One list of a node's outputs, whose items may describe files.
struct FileList<'a> {
    node: &'a str,
    found: &'a mut Found,
}

impl<'de> Pick<'de> for FileList<'_> {
    type Value = ();

    fn seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while self.found.problem.is_none() {
            match seq.next_element_seed(Lenient(ItemPick))? {
                Some(item) => self.found.add(self.node, item),
                None => return Ok(()),
            }
        }
        stream::skip_rest(seq)
    }
}

/// An item of an output list: a file's description, when it has a
/// `filename`.
#[derive(Default)]
struct Item {
    filename: Leaf,
    subfolder: Leaf,
    kind: Leaf,
}

/// Reads an [`Item`].
struct ItemPick;

impl<'de> Pick<'de> for ItemPick {
    type Value = Item;

    fn map<A: MapAccess<'de>>(self, mut map: A) -> Result<Item, A::Error> {
        let mut item = Item::default();
        while let Some(field) = map.next_key_seed(Field(&["filename", "subfolder", "type"]))? {
            let slot = match field {
                Some(0) => &mut item.filename,
                Some(1) => &mut item.subfolder,
                Some(_) => &mut item.kind,
                None => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
            };
            *slot = map.next_value_seed(Lenient(LeafPick))?;
        }
        Ok(item)
    }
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

/// Fetch each of the `wanted` output files into `out`, at most `max_bytes`
/// over all of them, noting in `made` each file and directory it makes.
async fn fetch(
    http: &Http,
    wanted: Vec<Output>,
    out: &Path,
    max_bytes: u64,
    made: &mut Made,
) -> Result<Vec<FetchedFile>, RunError> {
    let paths = output_paths(&wanted, out)?;
    made.create_dirs(out)?;
    let mut budget = Budget::new(max_bytes);
    let mut files = Vec::with_capacity(wanted.len());
    for (output, (dir, to)) in wanted.into_iter().zip(paths) {
        made.create_dirs(&dir)?;
        let query = format!(
            "/view?filename={}&subfolder={}&type={}",
            encode(&output.filename),
            encode(&output.subfolder),
            encode(&output.kind)
        );
        let (bytes, sha256) = http.download(&query, &to, &mut budget, made).await?;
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

/// Where each of the `wanted` outputs goes in `out`: its node's folder and
/// its file, each checked to be one entry in its folder before anything is
/// made. The names passed `is_plain_name` already, and this holds however
/// the system reads them.
fn output_paths(wanted: &[Output], out: &Path) -> Result<Vec<(PathBuf, PathBuf)>, RunError> {
    wanted
        .iter()
        .map(|output| {
            let dir = child(out, &output.node)?;
            let to = child(&dir, &output.filename)?;
            Ok((dir, to))
        })
        .collect()
}

/// `parent` joined with `name`, when that is one entry inside `parent`;
/// otherwise a refusal. A node id or a file name joined here is a plain name
/// already, which on Windows has no `:`; this is checked on the path itself
/// too, on every system, because `Path::join` with a name a system reads as
/// more than one entry (on Windows `C:x`, a path on drive C) gives a path
/// that is not inside `parent` at all.
fn child(parent: &Path, name: &str) -> Result<PathBuf, RunError> {
    let path = parent.join(name);
    if path.parent() == Some(parent) && path.file_name() == Some(OsStr::new(name)) {
        Ok(path)
    } else {
        Err(RunError::Protocol(format!(
            "the output name \"{}\" is not one entry inside {}; refused before fetching any \
             file",
            shown(name),
            shown(&parent.display().to_string())
        )))
    }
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

/// `GET /object_info`: the server's node definitions, the bytes it sent,
/// checked to be one JSON object. They are not parsed into a value, which
/// could take a hundred times their size: `object-info` writes them out as
/// it reads them ([`super::cli::print_object_info`]).
///
/// It sends no job's data (the request names nothing but the path), so it
/// asks any server: an operator's command, which no node runs.
pub async fn object_info(server: &ServerUrl) -> Result<Vec<u8>, RunError> {
    let http = Http::new(server, Reach::AnyHost)?;
    let (status, answer) = http
        .fetch(Method::GET, "/object_info", None, MAX_JSON_BYTES)
        .await?;
    if status != StatusCode::OK || stream::read(&answer, IsObject).is_err() {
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

    /// An output of `node` named `filename`, as a server lists it.
    fn output(node: &str, filename: &str) -> Output {
        Output {
            node: node.into(),
            filename: filename.into(),
            subfolder: String::new(),
            kind: "output".into(),
        }
    }

    /// Each output's folder and file are one entry inside `--out` and inside
    /// that folder, or the run is refused before anything is made. The check
    /// is on the joined path, so it holds for a name the system reads as more
    /// than one entry even if a plain name let one through. Here such names
    /// are `..`, `a/b` and an absolute path, which a plain name refuses; on
    /// Windows a drive (`C:x`) is one too, tried in the test below.
    #[test]
    fn each_output_path_is_one_entry_in_its_folder() {
        let out = Path::new("outputs");
        let paths = output_paths(&[output("9", "a.png"), output("12", "b c.png")], out).unwrap();
        assert_eq!(
            paths,
            vec![
                (out.join("9"), out.join("9").join("a.png")),
                (out.join("12"), out.join("12").join("b c.png")),
            ]
        );
        for (node, filename) in [
            ("..", "a.png"),
            (".", "a.png"),
            ("a/b", "a.png"),
            ("/etc", "a.png"),
            ("", "a.png"),
            ("9", ".."),
            ("9", "x/../../y"),
            ("9", "/etc/passwd"),
            ("9", ""),
        ] {
            let err =
                output_paths(&[output("9", "ok.png"), output(node, filename)], out).unwrap_err();
            let shown = err.to_string();
            assert!(
                matches!(err, RunError::Protocol(_)),
                "{node:?} {filename:?}"
            );
            assert!(shown.contains("is not one entry inside"), "{shown}");
        }
    }

    /// On Windows a name with a drive (`C:x`) joins to a path on that drive,
    /// outside `--out`: a plain name has no `:` there, and the joined path is
    /// refused too. Run only on Windows, where `Path` reads a drive.
    #[cfg(windows)]
    #[test]
    fn on_windows_a_drive_in_an_output_name_is_refused_twice() {
        let out = Path::new("outputs");
        for (node, filename) in [("C:", "a.png"), ("9", "C:evil.exe"), ("9", "C:")] {
            assert!(
                output_paths(&[output(node, filename)], out).is_err(),
                "{node:?} {filename:?}"
            );
            assert!(
                !is_plain_name(node) || !is_plain_name(filename),
                "{node:?} {filename:?}"
            );
        }
        for name in ["a.png:x", "12:3", "x::$DATA"] {
            assert!(!is_plain_name(name), "{name:?}");
        }
    }

    #[test]
    fn encoding_keeps_only_unreserved_bytes() {
        assert_eq!(encode("ComfyUI_00001_.png"), "ComfyUI_00001_.png");
        assert_eq!(encode("a b&c=d/../é"), "a%20b%26c%3Dd%2F..%2F%C3%A9");
        assert_eq!(encode(""), "");
    }

    /// `value`, as the server would send it, [`Shown`].
    fn shown_json(value: &Value) -> String {
        stream::read(&serde_json::to_vec(value).unwrap(), Shown).unwrap()
    }

    /// The refusal an answer to `POST /prompt` gives.
    fn node_errors(answer: &Value) -> String {
        let bytes = serde_json::to_vec(answer).unwrap();
        stream::read(&bytes, Lenient(PromptAnswerPick))
            .unwrap()
            .node_errors(&bytes)
    }

    /// What a `/history/{id}` answer of `answer` says of the prompt `p`.
    fn progress(nodes: &Map<String, Value>, answer: &Value, max_files: usize) -> Progress {
        let bytes = serde_json::to_vec(answer).unwrap();
        let history = HistoryPick {
            prompt_id: "p",
            nodes,
            max_files,
        };
        stream::read(&bytes, Lenient(history)).unwrap()
    }

    /// The output files a completed history entry lists, checked.
    fn outputs(
        nodes: &Map<String, Value>,
        entry: &Value,
        max_files: usize,
    ) -> Result<Vec<Output>, RunError> {
        let mut entry = entry.clone();
        entry["status"] = json!({"completed": true});
        match progress(nodes, &json!({"p": entry}), max_files) {
            Progress::Done(outputs) => outputs,
            _ => panic!("the entry did not complete"),
        }
    }

    #[test]
    fn server_text_is_escaped() {
        assert_eq!(shown("ok"), "ok");
        assert_eq!(shown("a\u{1b}[2Jb\nc\u{9b}"), "a\\u{1b}[2Jb\\nc\\u{9b}");
        assert!(shown(&"x".repeat(5000)).ends_with('…'));
        assert_eq!(shown_json(&json!([1, "a\u{1b}"])), "[1,\\\"a\\\\u001b\\\"]");
        assert_eq!(
            shown_json(&json!({"k": [null, true, -2, 2.5]})),
            "{\\\"k\\\":[null,true,-2,2.5]}"
        );
        assert_eq!(shown_json(&json!("a\nb")), "a\\nb");
        assert_eq!(shown_answer(b"  \n"), "an empty answer");
        assert_eq!(shown_answer(b"<h1>502\x1b</h1>"), "<h1>502\\u{1b}</h1>");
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
    /// part kept is escaped. Each call below escaped all of its 4 MiB of
    /// text before it was cut, a minute or more for the lot in a debug
    /// build; now it takes milliseconds. A JSON value is read once, and
    /// written out only as far as it is shown; an answer is shown from its
    /// first bytes alone.
    #[test]
    fn only_what_is_shown_of_server_text_is_escaped() {
        let text = "\u{e0001}".repeat(1 << 20);
        let start = std::time::Instant::now();
        for _ in 0..500 {
            assert!(shown(&text).ends_with('…'));
            assert!(shown_answer(text.as_bytes()).ends_with('…'));
            let took = start.elapsed();
            assert!(took < Duration::from_secs(10), "took {took:?}");
        }
        let value = Value::Array(vec![Value::String("\u{e0001}".into()); 1 << 20]);
        let json = shown_json(&value);
        assert!(json.ends_with('…'), "{json}");
        assert!(json.len() <= SHOWN_BYTES + '…'.len_utf8(), "{}", json.len());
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
        // Read in one pass, in the server's order: the summary still comes
        // first, and a class after its errors still names them.
        let bytes = br#"{"node_errors": {"4": {"errors": [{"message": "m"}], "class_type": "C"}},
            "prompt_id": 7, "error": {"message": "first", "details": ""}}"#;
        let answer = stream::read(bytes, Lenient(PromptAnswerPick)).unwrap();
        assert_eq!(answer.node_errors(bytes), "first\n  node 4 (C): m");
        assert_eq!((answer.nodes, answer.prompt_id), (1, Leaf::Other));
        // Nothing to list: the answer as the server wrote it.
        let bytes = br#"{"node_errors": {}, "other": "x\u001b"}"#;
        let answer = stream::read(bytes, Lenient(PromptAnswerPick)).unwrap();
        assert_eq!(
            answer.node_errors(bytes),
            r#"{\"node_errors\": {}, \"other\": \"x\\u001b\"}"#
        );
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
        // Or a name that looks the same: they would sit side by side in one
        // folder.
        let alike = ["a.png".to_string(), "a\u{fe0f}.png".into()];
        let err = outputs(&nodes, &images("9", &alike), 10)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("which look the same"), "{err}");
        // Each named as `shown` escapes it, so the message shows where
        // they differ.
        assert!(err.contains("\"a.png\" and \"a\\u{fe0f}.png\""), "{err}");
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

    /// Of a history answer only the prompt's entry is read. Its status is
    /// looked at before its outputs, and the first failure among its
    /// messages is what is said; whatever else the server put there is read
    /// and dropped.
    #[test]
    fn a_history_answer_says_where_the_prompt_is() {
        let nodes = prompt_nodes();
        for answer in [
            json!({}),
            json!([]),
            json!({"q": {"status": {"completed": true}}}),
            json!({"p": 7}),
            json!({"p": {"status": {"completed": false}}}),
            json!({"p": {"status": {"completed": "true"}}}),
        ] {
            assert!(
                matches!(progress(&nodes, &answer, 10), Progress::Waiting),
                "{answer}"
            );
        }
        let failed = |status: Value| match progress(
            &nodes,
            &json!({"p": {"outputs": {"../x": {}}, "status": status}}),
            10,
        ) {
            Progress::Failed(why) => why,
            _ => panic!("not failed"),
        };
        let messages = json!([
            ["execution_start", {}], "junk", [], [7, {}], ["execution_error"],
            ["execution_error", {"node_id": "3", "node_type": "K\u{1b}", "exception_type": "E",
              "exception_message": ["m"], "traceback": [[1, 2]]}],
            ["execution_interrupted", {}]
        ]);
        assert_eq!(
            failed(json!({"status_str": "error", "messages": messages})),
            "node 3 (K\\u{1b}): E: [\\\"m\\\"]"
        );
        assert_eq!(
            failed(json!({"status_str": "error", "messages": [["execution_interrupted", 0]]})),
            "the prompt was interrupted on the server"
        );
        assert_eq!(
            failed(json!({"status_str": "error", "completed": true, "messages": {}})),
            "the prompt's status is error"
        );
        assert_eq!(
            failed(json!({"status_str": "error", "messages": [["execution_error", 5]]})),
            "node  (): : "
        );

        // Outputs that are not an object are refused, shown as they are;
        // text, flags and descriptions without a file name are not files.
        let err = outputs(&nodes, &json!({"outputs": [1, "a"]}), 10)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("not an object: [1,\\\"a\\\"]"), "{err}");
        let entry = json!({"outputs": {"9": {
            "text": ["hi", 3], "animated": [true], "x": 1,
            "images": [{"subfolder": "s"}, 5, {"filename": 7}, {"filename": "a.png", "type": 2}]}}});
        let found = outputs(&nodes, &entry, 10).unwrap();
        assert_eq!(found.len(), 1);
        let file = &found[0];
        assert_eq!((file.node.as_str(), file.filename.as_str()), ("9", "a.png"));
        assert_eq!(
            (file.subfolder.as_str(), file.kind.as_str()),
            ("", "output")
        );
    }

    /// Of a queue answer only whether the prompt waits or runs is read.
    #[test]
    fn a_queue_answer_says_whether_the_prompt_waits_or_runs() {
        let queued = |answer: Value| {
            let bytes = serde_json::to_vec(&answer).unwrap();
            stream::read(&bytes, Lenient(QueuePick("p"))).unwrap()
        };
        let waiting = json!({"queue_running": [[1, "q", {}]],
            "queue_pending": [[2, "p", {"9": {"inputs": [1, 2]}}, {}, ["9"]]]});
        assert_eq!(
            queued(waiting),
            Queued {
                pending: true,
                running: false
            }
        );
        assert_eq!(
            queued(json!({"queue_running": [[1, "p"]], "queue_pending": []})),
            Queued {
                pending: false,
                running: true
            }
        );
        for nowhere in [
            json!({"queue_running": ["p", [], [1], [1, 2], {"1": "p"}], "queue_pending": 3}),
            json!([]),
            json!(null),
        ] {
            assert_eq!(queued(nowhere.clone()), Queued::default(), "{nowhere}");
        }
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
        assert_eq!(RunError::Stays(String::new()).exit_code(), 77);
        assert_eq!(RunError::Protocol(String::new()).exit_code(), 1);
        assert_eq!(RunError::Timeout { stopped: true }.exit_code(), 1);
        assert_eq!(RunError::Cancelled.exit_code(), 130);
    }

    /// EMIT-3: a server on this machine is a loopback address or the name
    /// `localhost`. Any other name may resolve anywhere, and an address in
    /// another form is not taken for a loopback one.
    #[test]
    fn servers_on_this_machine() {
        for here in [
            "http://127.0.0.1:8188",
            "http://127.8.9.10",
            "http://[::1]:8188",
            "http://[::ffff:127.0.0.1]:8188",
            "http://localhost:8188",
            "http://LocalHost",
            "http://localhost.:8188",
        ] {
            assert!(ServerUrl::parse(here).unwrap().on_this_machine(), "{here}");
        }
        for there in [
            "http://192.0.2.1:8188",
            "http://0.0.0.0:8188",
            "http://[::]:8188",
            "http://[fe80::1]:8188",
            "http://127.1:8188",
            "http://gpu-box.lan:8188",
            "http://localhost.example:8188",
            "http://127.0.0.1.nip.io:8188",
        ] {
            assert!(
                !ServerUrl::parse(there).unwrap().on_this_machine(),
                "{there}"
            );
        }
    }

    /// EMIT-3: only `BLUT_MAY_LEAVE_BOX=1` lets a run reach another
    /// machine; unset (a shell), `0`, or any other spelling of yes does not.
    #[test]
    fn only_exactly_1_lets_a_run_leave_this_machine() {
        assert_eq!(Reach::told(Some(OsStr::new("1"))), Reach::AnyHost);
        for value in [
            None,
            Some("0"),
            Some(""),
            Some("yes"),
            Some("true"),
            Some(" 1"),
            Some("1\n"),
        ] {
            assert_eq!(
                Reach::told(value.map(OsStr::new)),
                Reach::ThisMachine,
                "{value:?}"
            );
        }
        assert_eq!(Reach::default(), Reach::ThisMachine);
    }

    /// EMIT-3: a run that may not leave this machine refuses a server on
    /// another one before anything opens (exit 77), an address or a name
    /// alike (no name is looked up); the same request with any reach goes
    /// on to the network (here, a documentation address: unreachable or
    /// out of time, never refused).
    #[tokio::test]
    async fn a_run_within_this_machine_opens_nothing_to_another() {
        for server in ["http://192.0.2.1:8188", "http://gpu-box.invalid:8188"] {
            let mut request = RunRequest {
                server: ServerUrl::parse(server).unwrap(),
                prompt: json!({"9": {"class_type": "SaveImage", "inputs": {}}}),
                timeout: Duration::from_secs(1),
                out: PathBuf::from("/nonexistent/blut-comfy-out"),
                limits: Limits::default(),
                reach: Reach::ThisMachine,
            };
            let started = std::time::Instant::now();
            let err = run(&request, std::future::pending()).await.unwrap_err();
            assert!(matches!(err, RunError::Stays(_)), "{server}: {err:?}");
            assert_eq!(err.exit_code(), 77);
            assert!(err.to_string().contains("not on this machine"), "{err}");
            assert!(started.elapsed() < Duration::from_millis(500), "{server}");
            // The control, without a name lookup that could outlast the test.
            if server.contains("192.0.2.1") {
                request.reach = Reach::AnyHost;
                let err = run(&request, std::future::pending()).await.unwrap_err();
                assert!(!matches!(err, RunError::Stays(_)), "{server}: {err:?}");
            }
        }
    }

    /// EMIT-3: a name is connected to only at the addresses the run may
    /// reach: within this machine the loopback ones, and none left is not
    /// found (a `localhost` some resolver answers from DNS). `localhost`
    /// as this system resolves it is on this machine.
    #[tokio::test]
    async fn a_name_is_connected_to_only_where_the_run_may_reach() {
        let found: Vec<SocketAddr> = [
            "192.0.2.1:8188",
            "127.0.0.1:8188",
            "[2001:db8::1]:8188",
            "[::1]:8188",
            "[::ffff:127.0.0.1]:8188",
        ]
        .iter()
        .map(|a| a.parse().unwrap())
        .collect();
        let kept = within(Reach::ThisMachine, found.clone().into_iter()).unwrap();
        assert_eq!(kept, [found[1], found[3], found[4]]);
        assert_eq!(
            within(Reach::AnyHost, found.clone().into_iter()).unwrap(),
            found
        );
        let elsewhere = within(Reach::ThisMachine, [found[0], found[2]].into_iter()).unwrap_err();
        assert_eq!(elsewhere.kind(), std::io::ErrorKind::NotFound);

        let mut resolver = Resolver {
            system: GaiResolver::new(),
            reach: Reach::ThisMachine,
        };
        let name: Name = "localhost".parse().unwrap();
        std::future::poll_fn(|cx| tower_service::Service::poll_ready(&mut resolver, cx))
            .await
            .unwrap();
        let addrs: Vec<SocketAddr> = tower_service::Service::call(&mut resolver, name)
            .await
            .unwrap()
            .collect();
        assert!(!addrs.is_empty());
        assert!(
            addrs.iter().all(|a| a.ip().to_canonical().is_loopback()),
            "{addrs:?}"
        );
    }

    /// A name joined into a folder must stay one entry in it, whatever the
    /// system reads in the name: checked on the path, after `Path::join`.
    #[test]
    fn a_name_joined_into_a_folder_stays_one_entry_in_it() {
        let out = Path::new("out");
        assert_eq!(child(out, "a.png").unwrap(), out.join("a.png"));
        // One entry as a path: whether a `:` may be in a name is
        // `is_plain_name`'s to say.
        assert!(child(out, "12:3").is_ok());
        for name in ["", ".", "..", "a/b", "a/", "/etc", "../x"] {
            assert!(child(out, name).is_err(), "{name:?}");
        }
        #[cfg(windows)]
        for name in ["C:evil.exe", "C:", "\\\\?\\C:\\x", "a\\b"] {
            assert!(child(out, name).is_err(), "{name:?}");
        }
    }
}
