// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stamps (docs/EXPORT_BOUNDARY.md §7.1): every answer this server gives
//! carries one, and a middleware over the whole app (`require`) turns an
//! answer without one into 500 `export refused`.
//!
//! - [`CloudStamp`]: an export. Only [`CloudResponse`] makes one, from a
//!   value whose type is [`Classified`] (checked by the Gatekeeper in debug
//!   builds), from [`Rendered`] text drawn from such a value, or from fixed
//!   text ([`Template`]).
//! - [`WorkspaceStamp`]: an answer of the GUI's workspace routes (class
//!   `Workspace`, O9), from `mint_workspace`: local without
//!   `--allow-remote-gui`, and judged by the launch judge with it, on any
//!   bind (a loopback one behind a TLS proxy on this machine included).
//! - [`NoTenantStamp`]: an answer that holds no tenant data: a route the
//!   table classifies `NoTenantData` (`mint_no_tenant`), an
//!   authentication refusal (`mint_guarded`), or fixed text.
//! - [`LocalStamp`]: an answer for the box owner alone (a local view,
//!   docs/EXPORT_BOUNDARY.md §11), on a server no client on another
//!   machine can reach. Only [`LocalResponse`] makes one, and only with a
//!   [`ThisMachineOnly`], which only such a server has, and a
//!   [`ByLaunchToken`], which only a request the launch token admitted
//!   has (O18).
//!
//! The stamps have no public constructor: only this module mints one, so a
//! handler that answers with anything else (`axum::Json` of a store's rows)
//! is refused by `require`, wherever it is mounted. The middleware that
//! mint a stamp for whatever a route answers (`mint_*`) are the crate's
//! own, and only the route table layers them: a test reads every other
//! source file as code and refuses one that builds, merges or layers a
//! router or names a `mint_*` middleware
//! (`routes::tests::every_route_comes_from_the_table`).

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use blut_types::cloud::gatekeeper::{self, EmitError};
use blut_types::cloud::{Classified, Template};

use crate::gui::ThisMachineOnly;
use crate::gui::security::ByLaunchToken;

/// Only this module makes a stamp.
#[derive(Clone, Copy, Debug)]
struct Minted;

/// An export: drawn from cloud types ([`CloudResponse`]).
#[derive(Clone, Copy, Debug)]
pub struct CloudStamp(Minted);

/// An answer of the GUI's workspace (class `Workspace`, O9).
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceStamp(Minted);

/// An answer that holds no tenant data.
#[derive(Clone, Copy, Debug)]
pub struct NoTenantStamp(Minted);

/// An answer for the box owner alone, on a server no other machine can
/// reach ([`LocalResponse`]).
#[derive(Clone, Copy, Debug)]
pub struct LocalStamp(Minted);

/// Whether `response` carries a stamp.
pub fn stamped(response: &Response) -> bool {
    let ext = response.extensions();
    ext.get::<CloudStamp>().is_some()
        || ext.get::<WorkspaceStamp>().is_some()
        || ext.get::<NoTenantStamp>().is_some()
        || ext.get::<LocalStamp>().is_some()
}

fn with<S: Clone + Send + Sync + 'static>(mut response: Response, stamp: S) -> Response {
    response.extensions_mut().insert(stamp);
    response
}

/// The body of every error answer: fixed text.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct ErrorBody {
    error: Template,
}

fn error_body(status: StatusCode, text: Template) -> Response {
    // An `ErrorBody` holds one class: it always serializes.
    let body = gatekeeper::to_string(&ErrorBody { error: text }).unwrap_or_default();
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

/// The text of a refused export, as the engine words it.
pub const EXPORT_REFUSED: Template = Template::EXPORT_REFUSED;

/// How an export answers.
pub struct CloudResponse;

impl CloudResponse {
    /// `value` as JSON, 200.
    pub fn json<T: Classified + ?Sized>(value: &T) -> Response {
        Self::json_with(StatusCode::OK, value)
    }

    /// `value` as JSON with `status`. A value the Gatekeeper refuses (a
    /// naked leaf, in a debug build) is [`CloudResponse::refused`].
    pub fn json_with<T: Classified + ?Sized>(status: StatusCode, value: &T) -> Response {
        match gatekeeper::to_string(value) {
            Ok(body) => with(
                (
                    status,
                    [
                        (header::CONTENT_TYPE, "application/json"),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                    body,
                )
                    .into_response(),
                CloudStamp(Minted),
            ),
            Err(error) => {
                tracing::warn!("export refused: {error}");
                Self::refused()
            }
        }
    }

    /// Text drawn from a cloud value ([`Rendered`]), 200.
    pub fn rendered(rendered: Rendered) -> Response {
        with(
            (
                [
                    (header::CONTENT_TYPE, rendered.media.content_type()),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                rendered.text,
            )
                .into_response(),
            CloudStamp(Minted),
        )
    }

    /// A 404 with fixed text: what an export answers for what is unknown
    /// and for what it withholds alike.
    pub fn not_found(text: Template) -> Response {
        Self::error(StatusCode::NOT_FOUND, text)
    }

    /// An error with fixed text.
    pub fn error(status: StatusCode, text: Template) -> Response {
        with(error_body(status, text), CloudStamp(Minted))
    }

    /// The one answer of a refused export (503): a store could not be read,
    /// or a judgement failed. Details stay in local tracing.
    pub fn refused() -> Response {
        Self::error(StatusCode::SERVICE_UNAVAILABLE, EXPORT_REFUSED)
    }

    /// A server-sent event stream of cloud values. `step` is called with
    /// the stream's state and answers the events of its next batch and the
    /// next state, or `None` to end the stream.
    pub fn events<T, F, Fut>(state: T, mut step: F) -> Response
    where
        T: Send + 'static,
        F: FnMut(T) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Option<(T, Vec<CloudEvent>)>> + Send + 'static,
    {
        let stream = async_stream::stream! {
            let mut state = state;
            while let Some((next, events)) = step(state).await {
                state = next;
                for event in events {
                    yield Ok::<_, Infallible>(event.0);
                }
            }
        };
        with(
            axum::response::sse::Sse::new(stream)
                .keep_alive(axum::response::sse::KeepAlive::default())
                .into_response(),
            CloudStamp(Minted),
        )
    }
}

/// How a local view answers (docs/EXPORT_BOUNDARY.md §11): for the box
/// owner alone, on a server no client on another machine can reach. It
/// takes the [`ThisMachineOnly`] such a server holds, which a server that
/// clients on other machines may reach has none of, so its answer is
/// never served there; and the [`ByLaunchToken`] of a request the launch
/// token admitted, so a store token (a principal the owner handed out)
/// never gets it either. In blut-web's `disallowed-methods`: each call
/// carries an `#[allow]` saying why it is local.
pub struct LocalResponse;

impl LocalResponse {
    /// `value` as JSON, 200, with `<`, `>` and `&` written as escapes
    /// (`host::view::markup_safe`), so text in it never reads as markup.
    pub fn json<T: serde::Serialize + ?Sized>(
        _: ThisMachineOnly,
        _: ByLaunchToken,
        value: &T,
    ) -> Response {
        match serde_json::to_string(value) {
            Ok(body) => with(
                (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, "application/json"),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                    crate::host::view::markup_safe(&body),
                )
                    .into_response(),
                LocalStamp(Minted),
            ),
            Err(error) => {
                tracing::warn!("a local answer did not serialize: {error}");
                CloudResponse::refused()
            }
        }
    }
}

/// One server-sent event: a cloud value's JSON.
pub struct CloudEvent(axum::response::sse::Event);

impl CloudEvent {
    /// The event of `value`.
    pub fn of<T: Classified + ?Sized>(value: &T) -> Result<Self, EmitError> {
        let json = gatekeeper::to_string(value)?;
        Ok(Self(axum::response::sse::Event::default().data(json)))
    }
}

/// What a rendered answer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Media {
    Html,
    Text,
}

impl Media {
    fn content_type(self) -> &'static str {
        match self {
            Self::Html => "text/html; charset=utf-8",
            Self::Text => "text/plain; charset=utf-8",
        }
    }
}

/// Text drawn from a cloud value by a function pointer: the HTML fragment
/// of an experiment view, the queue's text frame. A function pointer
/// captures nothing, so the text holds only what the value and the code's
/// own literals hold.
pub struct Rendered {
    text: String,
    media: Media,
}

impl Rendered {
    /// HTML drawn from `value` by `render`.
    pub fn html<T: Classified + ?Sized>(
        value: &T,
        render: fn(&T) -> String,
    ) -> Result<Self, EmitError> {
        Self::of(value, render, Media::Html)
    }

    /// Plain text drawn from `value` by `render`.
    pub fn text<T: Classified + ?Sized>(
        value: &T,
        render: fn(&T) -> String,
    ) -> Result<Self, EmitError> {
        Self::of(value, render, Media::Text)
    }

    fn of<T: Classified + ?Sized>(
        value: &T,
        render: fn(&T) -> String,
        media: Media,
    ) -> Result<Self, EmitError> {
        gatekeeper::check(value).map_err(EmitError::Naked)?;
        Ok(Self {
            text: render(value),
            media,
        })
    }
}

/// An answer with no tenant data in it, with fixed text: an authentication
/// refusal, this server's fallback.
pub fn no_tenant_error(status: StatusCode, text: Template) -> Response {
    with(error_body(status, text), NoTenantStamp(Minted))
}

/// The middleware of a route the table classifies `NoTenantData`: its
/// answer is stamped as the class says. The class is held to the code by
/// the export matrix (no such handler reaches a store). Only the route
/// table layers it (`routes::tests::every_route_comes_from_the_table`).
pub(crate) async fn mint_no_tenant(request: Request, next: Next) -> Response {
    with(next.run(request).await, NoTenantStamp(Minted))
}

/// The answer of a route this server does not have.
pub(crate) async fn not_found() -> Response {
    no_tenant_error(
        StatusCode::NOT_FOUND,
        blut_types::template!("no such route"),
    )
}

/// The answer of a method a route does not take.
pub(crate) async fn method_not_allowed() -> Response {
    no_tenant_error(
        StatusCode::METHOD_NOT_ALLOWED,
        blut_types::template!("method not allowed"),
    )
}

/// The middleware over the whole app: an answer without a stamp is 500
/// `export refused`. A handler outside the route table, or one that
/// answers with anything but [`CloudResponse`] on an export route, never
/// reaches the client. Its own refusal is fixed text, stamped so: the
/// middleware may wrap an app it already wraps (`serve` does).
pub(crate) async fn require(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    if stamped(&response) {
        response
    } else {
        tracing::warn!("an unstamped answer was refused (docs/EXPORT_BOUNDARY.md §7.1)");
        let mut refused = error_body(StatusCode::INTERNAL_SERVER_ERROR, EXPORT_REFUSED);
        refused
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        with(refused, NoTenantStamp(Minted))
    }
}

/// Whether a request reached its route past an authentication guard: a
/// guard's own refusal never does (`mint_guarded`).
#[derive(Clone, Debug, Default)]
pub(crate) struct Reached(Arc<AtomicBool>);

/// The middleware just inside a guard: marks the request as having reached
/// its route.
pub(crate) async fn reached(request: Request, next: Next) -> Response {
    if let Some(reached) = request.extensions().get::<Reached>() {
        reached.0.store(true, Ordering::SeqCst);
    }
    next.run(request).await
}

/// Run `guard` with a [`Reached`] probe: an answer of a request that never
/// reached its route is the guard's own refusal, which holds no tenant
/// data, and is stamped so. An answer of a route is left as it is, for
/// `require` to judge. Only the route table calls it.
pub(crate) async fn mint_guarded<F, Fut>(mut request: Request, guard: F) -> Response
where
    F: FnOnce(Request) -> Fut,
    Fut: std::future::Future<Output = Response>,
{
    let probe = Reached::default();
    request.extensions_mut().insert(probe.clone());
    let response = guard(request).await;
    if probe.0.load(Ordering::SeqCst) {
        response
    } else {
        with(response, NoTenantStamp(Minted))
    }
}

/// The largest workspace answer judged; a larger one is refused.
const MAX_WORKSPACE_ANSWER: usize = 16 * 1024 * 1024;

/// The middleware of a route the table classifies `Workspace` (O9).
/// Without `--allow-remote-gui` (which a bind other machines reach needs)
/// every client is on this machine, and the answer is local. With it
/// ([`GuiState::remote`](crate::gui::GuiState::remote)), on any bind, the
/// answer is judged by the launch judge over the file it is of and its
/// content ([`workspace_judged`]), with the workspace as base, and is
/// refused (403) unless Open: behind a TLS proxy on this machine the bind
/// is loopback, and so is every remote client's peer address (EMIT-1).
pub(crate) async fn mint_workspace(
    State(gui): State<Arc<crate::gui::GuiState>>,
    request: Request,
    next: Next,
) -> Response {
    if !gui.remote {
        return with(next.run(request).await, WorkspaceStamp(Minted));
    }
    // The request names the file: its query, and its body, which is read
    // here and handed on as it came.
    let (parts, body) = request.into_parts();
    let Ok(sent) = axum::body::to_bytes(body, MAX_WORKSPACE_ANSWER).await else {
        return workspace_refused();
    };
    let asked = parts.uri.clone();
    let request = Request::from_parts(parts, axum::body::Body::from(sent.clone()));
    let response = next.run(request).await;
    let (parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, MAX_WORKSPACE_ANSWER).await else {
        return workspace_refused();
    };
    let Ok(mut judged) = workspace_judged(&asked, &sent, &bytes) else {
        return workspace_refused();
    };
    let mut digests = Vec::new();
    take_file_digests(&mut judged, &mut digests);
    let root = gui.workspace.root().to_path_buf();
    let open = tokio::task::spawn_blocking(move || {
        let stores = blut::export::Stores::from_env()?;
        crate::with_boundary(&stores, |b| {
            for digest in &digests {
                if !digest_unrestricted(b, digest)? {
                    return Ok(false);
                }
            }
            crate::launch_is_open(b, blut::custody::Origin::PlanSpec, &judged, &root)
        })
    })
    .await;
    match open {
        Ok(Ok(true)) => with(
            Response::from_parts(parts, axum::body::Body::from(bytes)),
            WorkspaceStamp(Minted),
        ),
        _ => workspace_refused(),
    }
}

fn workspace_refused() -> Response {
    with(
        error_body(StatusCode::FORBIDDEN, crate::LAUNCH_REFUSED),
        WorkspaceStamp(Minted),
    )
}

/// What a remote GUI's workspace answer is judged over (O9): the file it is
/// of, named by the request's query (`query`) and its JSON body (`body`,
/// when it has one), and its content (`answer`). Each is judged as JSON
/// leaves, and a string that holds a JSON document (a plan file's text, a
/// converted workflow) as that document's own leaves ([`parsed_leaves`]):
/// the launch judge classifies leaves (docs/EXPORT_BOUNDARY.md §3.3), and a
/// whole document in one leaf is a run of words that are not tokens. The
/// route's own path names no file and is not judged. A document anywhere
/// in them with a key twice in one object is [`DuplicateKey`], which
/// refuses the answer (AL-W3).
fn workspace_judged(
    asked: &axum::http::Uri,
    sent: &[u8],
    answer: &[u8],
) -> Result<serde_json::Value, DuplicateKey> {
    let query = match axum::extract::Query::<Vec<(String, String)>>::try_from_uri(asked) {
        Ok(axum::extract::Query(pairs)) => {
            let mut query = serde_json::Map::new();
            for (key, value) in pairs {
                let value = parsed_leaves(serde_json::Value::String(value), 0)?;
                match query.get_mut(&key) {
                    Some(serde_json::Value::Array(values)) => values.push(value),
                    Some(first) => *first = serde_json::Value::Array(vec![first.take(), value]),
                    None => {
                        query.insert(key, value);
                    }
                }
            }
            serde_json::Value::Object(query)
        }
        Err(_) => serde_json::Value::String(asked.query().unwrap_or_default().to_string()),
    };
    let mut judged = serde_json::Map::new();
    judged.insert("query".into(), query);
    if !sent.is_empty() {
        judged.insert("body".into(), leaves(sent)?);
    }
    judged.insert("answer".into(), leaves(answer)?);
    Ok(serde_json::Value::Object(judged))
}

/// Take out of `judged` the digest of the workspace file a remote answer
/// is of, into `out`: the `sha256` of the route's own `FileVersion`
/// (`{path, sha256, bytes}`) at `/answer/version`, which the route computed
/// from bytes the answer holds and the judge would read as content. The
/// launch judge reads a 64-hex leaf no store knows as an unknown hash
/// (§3.3 item 3, D9), as every workspace file's digest is, so the digest is
/// asked of the stores alone ([`digest_unrestricted`]). Nothing else is
/// taken (AL-W4): an object of that shape in the file's content, the query
/// or the body is the file's own, and its leaves are judged as they are.
fn take_file_digests(value: &mut serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    let Some(Value::Object(members)) = value.pointer_mut("/answer/version") else {
        return;
    };
    let version = members.len() == 3
        && members.contains_key("path")
        && members.get("bytes").is_some_and(Value::is_u64)
        && members
            .get("sha256")
            .and_then(Value::as_str)
            .is_some_and(|hex| {
                hex.len() == 64
                    && hex
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            });
    if version && let Some(Value::String(digest)) = members.remove("sha256") {
        out.push(digest);
    }
}

/// Whether the workspace file digest `digest` may be shown (AL-W4): the
/// boundary allows it ([`blut::export::ExportBoundary::allows`]), or no
/// store knows it at all ([`blut::export::ExportBoundary::knows_hash`]), as
/// a file made in the workspace is known to none. A digest a store knows
/// and the boundary withholds refuses the answer: the bytes of a withheld
/// job's artifact or of a restricted record copied into the workspace, and
/// a content id that only cache hits hold.
fn digest_unrestricted(
    boundary: &blut::export::ExportBoundary<'_>,
    digest: &str,
) -> blut::error::Result<bool> {
    Ok(boundary.allows(blut::export::Subject::Hash(digest))? || !boundary.knows_hash(digest)?)
}

/// `bytes` as JSON leaves ([`parsed_leaves`]), or as one text leaf when
/// they are not JSON.
fn leaves(bytes: &[u8]) -> Result<serde_json::Value, DuplicateKey> {
    match json_document(bytes)? {
        Some(value) => parsed_leaves(value, 0),
        None => Ok(serde_json::Value::String(
            String::from_utf8_lossy(bytes).into_owned(),
        )),
    }
}

/// How many documents deep a text inside a text is opened.
const MAX_NESTED_DOCUMENTS: usize = 8;

/// `value`, with every string that holds a JSON object or array replaced by
/// that document, opened the same way, `depth` documents deep so far.
fn parsed_leaves(
    value: serde_json::Value,
    depth: usize,
) -> Result<serde_json::Value, DuplicateKey> {
    use serde_json::Value;
    Ok(match value {
        Value::String(text) if depth < MAX_NESTED_DOCUMENTS => {
            let lead = text.trim_start();
            if (lead.starts_with('{') || lead.starts_with('['))
                && let Some(document) = json_document(text.as_bytes())?
            {
                return parsed_leaves(document, depth + 1);
            }
            Value::String(text)
        }
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| parsed_leaves(item, depth))
                .collect::<Result<_, _>>()?,
        ),
        Value::Object(members) => Value::Object(
            members
                .into_iter()
                .map(|(key, member)| Ok((key, parsed_leaves(member, depth)?)))
                .collect::<Result<_, _>>()?,
        ),
        other => other,
    })
}

/// A JSON document with a key twice in one object (AL-W3). serde_json keeps
/// the last value and drops the first, while a reader of the same bytes may
/// keep the first, and an answer sends them all: such a document has no one
/// reading for the judge, so it is never judged Open.
#[derive(Debug)]
pub(crate) struct DuplicateKey;

/// `bytes` as a JSON document, or `None` when they are not JSON. A key twice
/// in one object, spelled alike or not (`"path"`, `"p\u0061th"`), is
/// [`DuplicateKey`]. Every document a judge in this crate reads is read
/// here.
pub(crate) fn json_document(bytes: &[u8]) -> Result<Option<serde_json::Value>, DuplicateKey> {
    use serde::de::DeserializeSeed as _;
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Ok(None);
    };
    // The same bytes, walked again: the walk fails on the first object
    // that holds a key twice. Anything else that stops it refuses too.
    let mut walk = serde_json::Deserializer::from_slice(bytes);
    match UniqueKeys.deserialize(&mut walk).and_then(|()| walk.end()) {
        Ok(()) => Ok(Some(value)),
        Err(_) => Err(DuplicateKey),
    }
}

/// A walk of a JSON document that fails on an object with a key twice.
struct UniqueKeys;

impl<'de> serde::de::DeserializeSeed<'de> for UniqueKeys {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for UniqueKeys {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_i128<E>(self, _: i128) -> Result<(), E> {
        Ok(())
    }

    fn visit_u128<E>(self, _: u128) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(UniqueKeys)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = std::collections::BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key) {
                return Err(serde::de::Error::custom("a key twice in one object"));
            }
            map.next_value_seed(UniqueKeys)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A workspace answer's own digest of the file it is of is asked of the
    /// stores alone; any other 64-hex text stays a leaf the judge reads.
    #[test]
    fn only_a_file_versions_digest_is_taken_out_of_a_workspace_answer() {
        let digest = "ab".repeat(32);
        let other = "cd".repeat(32);
        let mut judged = json!({
            "answer": {
                "version": {"path": "plan.json", "sha256": digest, "bytes": 3},
                "files": [{"path": "a.json", "sha256": other, "bytes": 1}],
                "text": {"sha256": other, "path": "x", "bytes": 1, "more": 1},
                "short": {"path": "p", "sha256": "ab", "bytes": 1},
            },
            "query": {"path": "x", "sha256": other, "bytes": 1},
            "body": {"version": {"path": "plan.json", "sha256": other, "bytes": 3}},
        });
        let mut digests = Vec::new();
        take_file_digests(&mut judged, &mut digests);
        // AL-W4: only the route's own version at `/answer/version`; an
        // object of its shape anywhere else is the file's or the request's
        // own, and is judged.
        assert_eq!(digests, std::slice::from_ref(&digest));
        assert_eq!(
            judged,
            json!({
                "answer": {
                    "version": {"path": "plan.json", "bytes": 3},
                    "files": [{"path": "a.json", "sha256": other, "bytes": 1}],
                    "text": {"sha256": other, "path": "x", "bytes": 1, "more": 1},
                    "short": {"path": "p", "sha256": "ab", "bytes": 1},
                },
                "query": {"path": "x", "sha256": other, "bytes": 1},
                "body": {"version": {"path": "plan.json", "sha256": other, "bytes": 3}},
            })
        );
        // A version that is not the route's shape keeps its digest.
        let mut odd = json!({"answer": {"version": {"path": "p", "sha256": digest, "bytes": "3"}}});
        let mut none = Vec::new();
        take_file_digests(&mut odd, &mut none);
        assert!(none.is_empty());
    }

    /// Finding 5 (O9): a remote GUI's workspace answer is judged as the
    /// file it names (the request's query and body) and its content, each
    /// as JSON leaves: a string that holds a JSON document (a plan file's
    /// text) is judged as that document's own leaves, and the route's own
    /// path is no file and is not judged.
    #[test]
    fn a_workspace_answer_is_judged_as_its_name_and_its_parsed_leaves() {
        let prompt = json!({"1": {"class_type": "LoadEEG", "inputs": {"file": "/srv/ward.edf"}}});
        let uri: axum::http::Uri = "/api/plan/file?path=plans%2Fwf.json".parse().unwrap();
        let answer = json!({
            "path": "plans/wf.json",
            "text": format!("{prompt}\n"),
            "sha256": "ab".repeat(32),
        });
        assert_eq!(
            workspace_judged(&uri, b"", answer.to_string().as_bytes()).unwrap(),
            json!({
                "query": {"path": "plans/wf.json"},
                "answer": {"path": "plans/wf.json", "text": prompt, "sha256": "ab".repeat(32)},
            })
        );

        // A POST: its JSON body names the file, and a text it carries is
        // judged as the document it holds.
        let uri: axum::http::Uri = "/api/comfy/import".parse().unwrap();
        let sent = json!({"path": "wf.json", "text": prompt.to_string()}).to_string();
        let imported = json!({"spec": {"nodes": [{"args": {"prompt": prompt}}]}, "text": "[1, {\"a\": \"b c\"}]"});
        assert_eq!(
            workspace_judged(&uri, sent.as_bytes(), imported.to_string().as_bytes()).unwrap(),
            json!({
                "query": {},
                "body": {"path": "wf.json", "text": prompt},
                "answer": {"spec": {"nodes": [{"args": {"prompt": prompt}}]}, "text": [1, {"a": "b c"}]},
            })
        );

        // An answer that is not JSON is one text leaf; text that only
        // looks like JSON stays text.
        assert_eq!(
            workspace_judged(&uri, b"", b"{not json").unwrap(),
            json!({"query": {}, "answer": "{not json"})
        );
    }

    /// AL-W3: a JSON document with a key twice in one object has no one
    /// reading: the judge's parser keeps the last value, and the bytes the
    /// answer sends (or a reader of the file) hold the first too. Every
    /// such document is refused, wherever it is: the answer, a text the
    /// answer holds, the body, a query value, and however the key is
    /// spelled. A key in two objects is no duplicate.
    #[test]
    fn a_document_with_a_key_twice_is_refused() {
        let uri: axum::http::Uri = "/api/plan/file?path=plans%2Fwf.json".parse().unwrap();
        let twice = r#"{"path":"/data/clinical/x","path":"/open"}"#;
        assert!(workspace_judged(&uri, b"", twice.as_bytes()).is_err());
        let nested = json!({"path": "plans/wf.json", "text": twice}).to_string();
        assert!(workspace_judged(&uri, b"", nested.as_bytes()).is_err());
        let deeper = json!({"text": json!({"nodes": [{"args": {"text": twice}}]}).to_string()});
        assert!(workspace_judged(&uri, b"", deeper.to_string().as_bytes()).is_err());
        let spelled = r#"{"args":[{"path":"/data/clinical/x","p\u0061th":"/open"}]}"#;
        assert!(workspace_judged(&uri, b"", spelled.as_bytes()).is_err());
        assert!(workspace_judged(&uri, twice.as_bytes(), b"{}").is_err());
        let query: axum::http::Uri = "/api/plan/check?text=%7B%22a%22%3A1%2C%22a%22%3A2%7D"
            .parse()
            .unwrap();
        assert!(workspace_judged(&query, b"", b"{}").is_err());

        let apart = r#"{"a":{"path":"/open"},"b":{"path":"/open"},"c":[{"k":1},{"k":2}]}"#;
        assert_eq!(
            workspace_judged(&uri, b"", apart.as_bytes()).unwrap(),
            json!({"query": {"path": "plans/wf.json"}, "answer": serde_json::from_str::<serde_json::Value>(apart).unwrap()})
        );
    }
}
