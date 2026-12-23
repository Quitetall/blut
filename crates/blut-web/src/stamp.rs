// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stamps (docs/EXPORT_BOUNDARY.md §7.1): every answer this server gives
//! carries one, and a middleware over the whole app ([`require`]) turns an
//! answer without one into 500 `export refused`.
//!
//! - [`CloudStamp`]: an export. Only [`CloudResponse`] makes one, from a
//!   value whose type is [`Classified`] (checked by the Gatekeeper in debug
//!   builds), from [`Rendered`] text drawn from such a value, or from fixed
//!   text ([`Template`]).
//! - [`WorkspaceStamp`]: an answer of the GUI's workspace routes (class
//!   `Workspace`, O9), from [`workspace`]: local on a loopback bind, and
//!   judged by the launch judge with `--allow-remote-gui`.
//! - [`NoTenantStamp`]: an answer that holds no tenant data: a route the
//!   table classifies `NoTenantData` ([`no_tenant`]), an authentication
//!   refusal, or this server's own fallback.
//!
//! The stamps have no public constructor: only this module mints one, so a
//! handler that answers with anything else (`axum::Json` of a store's rows)
//! is refused by [`require`], wherever it is mounted.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use blut_types::cloud::gatekeeper::{self, EmitError};
use blut_types::cloud::{Classified, Template};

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

/// Whether `response` carries a stamp.
pub fn stamped(response: &Response) -> bool {
    let ext = response.extensions();
    ext.get::<CloudStamp>().is_some()
        || ext.get::<WorkspaceStamp>().is_some()
        || ext.get::<NoTenantStamp>().is_some()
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
        if cfg!(debug_assertions) {
            gatekeeper::check(value).map_err(EmitError::Naked)?;
        }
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
/// the export matrix (no such handler reaches a store).
pub async fn no_tenant(request: Request, next: Next) -> Response {
    with(next.run(request).await, NoTenantStamp(Minted))
}

/// The answer of a route this server does not have.
pub async fn not_found() -> Response {
    no_tenant_error(
        StatusCode::NOT_FOUND,
        blut_types::template!("no such route"),
    )
}

/// The answer of a method a route does not take.
pub async fn method_not_allowed() -> Response {
    no_tenant_error(
        StatusCode::METHOD_NOT_ALLOWED,
        blut_types::template!("method not allowed"),
    )
}

/// The middleware over the whole app: an answer without a stamp is 500
/// `export refused`. A handler outside the route table, or one that
/// answers with anything but [`CloudResponse`] on an export route, never
/// reaches the client.
pub async fn require(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    if stamped(&response) {
        response
    } else {
        tracing::warn!("an unstamped answer was refused (docs/EXPORT_BOUNDARY.md §7.1)");
        let mut refused = error_body(StatusCode::INTERNAL_SERVER_ERROR, EXPORT_REFUSED);
        refused
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        refused
    }
}

/// Whether a request reached its route past an authentication guard: a
/// guard's own refusal never does ([`guarded`]).
#[derive(Clone, Debug, Default)]
pub struct Reached(Arc<AtomicBool>);

/// The middleware just inside a guard: marks the request as having reached
/// its route.
pub async fn reached(request: Request, next: Next) -> Response {
    if let Some(reached) = request.extensions().get::<Reached>() {
        reached.0.store(true, Ordering::SeqCst);
    }
    next.run(request).await
}

/// Run `guard` with a [`Reached`] probe: an answer of a request that never
/// reached its route is the guard's own refusal, which holds no tenant
/// data, and is stamped so. An answer of a route is left as it is, for
/// [`require`] to judge.
pub async fn guarded<F, Fut>(mut request: Request, guard: F) -> Response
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

/// The middleware of a route the table classifies `Workspace` (O9). On a
/// loopback bind every peer is this machine's, and the answer is local.
/// Otherwise (`--allow-remote-gui`) the answer is judged by the launch
/// judge, over the request's path and query (the file's name) and the
/// answer's content, with the workspace as base, and is refused (403) unless
/// Open.
pub async fn workspace(
    State(gui): State<Arc<crate::gui::GuiState>>,
    request: Request,
    next: Next,
) -> Response {
    if !gui.remote {
        return with(next.run(request).await, WorkspaceStamp(Minted));
    }
    let asked = request.uri().to_string();
    let response = next.run(request).await;
    let (parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, MAX_WORKSPACE_ANSWER).await else {
        return workspace_refused();
    };
    let answer = serde_json::from_slice::<serde_json::Value>(&bytes)
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&bytes).into()));
    let judged = serde_json::json!({ "request": asked, "answer": answer });
    let root = gui.workspace.root().to_path_buf();
    let open = tokio::task::spawn_blocking(move || {
        let stores = blut::export::Stores::from_env()?;
        crate::with_boundary(&stores, |b| crate::launch_is_open(b, &judged, &root))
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
