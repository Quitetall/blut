// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The plan editor (package gui-editor, docs/GUI.md §3): open, check, edit,
//! save, and the `/plan` page.
//!
//! | Route | Does |
//! |---|---|
//! | `GET /api/plan/files` | the workspace's `.json` and `.star` files |
//! | `GET /api/plan/file?path=` | a file's text, version and kind; for a plan, its parse, structural diagnostics and layout |
//! | `PUT /api/plan/file` | write JSON text over the version the editor read (`plan_edit`, audited) |
//! | `POST /api/plan/apply` | apply [`ops::EditOp`]s to a buffer, writing nothing |
//! | `POST /api/plan/check` | `<cli> plan check SCRATCH --json`, its verdict as it is |
//! | `GET /api/plan/catalog` | `<cli> catalog export --json`, for the stage palette |
//! | `POST /api/plan/star` | a `.star` script evaluated by `blut-dsl`, out of process |
//!
//! Every route sits behind [`super::security::guard`]. Opening, checking and
//! evaluating need any admitted principal; saving calls
//! [`security::enforce`] with `PlanEdit` first (as a run does with `Run`),
//! so a viewer token can read and check but not write, and the allow or deny
//! row is in `audit.jsonl` before the file is touched.
//!
//! Save keeps bytes stable (docs/GUI.md §3): the editor sends the bytes to
//! write, which are the typed bytes from the raw view and
//! [`types::canonical_text`] after a graph edit; bytes the file already holds
//! are not written again.
//!
//! Every answer is bounded, not only every request. A buffer over
//! [`MAX_FILE_BYTES`] is refused (413) before it is parsed. A plan is
//! rendered through a byte budget: a canonical text over [`MAX_FILE_BYTES`]
//! (which no file could hold) is a 413 from `apply` and `star`, and no graph
//! view, with a diagnostic saying why, from `open` and `save`. The
//! structural check reports at most [`structure::MAX_DIAGNOSTICS`]
//! problems, and a tool's output is read only up to its limit (`tool.rs`).
//! An `apply` carries at most [`ops::MAX_OPS`] edits.
//!
//! And only a few run at once ([`slots`]): at most
//! [`slots::CONCURRENT_TOOLS`] tools, and [`slots::CONCURRENT_WORK`] plans
//! parsed, checked, edited and rendered in process, on the blocking pool. A
//! request's body is read first, as bytes and at most `BODY_LIMIT` of them
//! (twice a file and 64 KiB), in one of [`slots::CONCURRENT_INTAKE`] intake
//! slots, at most [`slots::INTAKE_PER_PRINCIPAL`] of them one token's,
//! within [`slots::BODY_TIMEOUT`] and, after [`slots::BODY_GRACE`], at no
//! less than [`slots::BODY_RATE`] (408 otherwise), so slow clients hold a
//! few bodies at most and no other slot, and no one client holds them all.
//! Nothing in it is parsed, and no workspace file is read, until the
//! request holds its slot: a request that finds none free is refused (503)
//! then, having cost no more than its body. Parsing can cost many times the
//! text parsed (a `serde_json` value of nested objects takes about 120
//! times their text, of nested arrays about 60), so it is work that only a
//! slot may do, and a slot's parse is bounded by the limits on what it
//! parses: a buffer of at most [`MAX_FILE_BYTES`] and edits of at most
//! [`ops::MAX_EDIT_BYTES`], about 270 MiB as values at the most. What is
//! only passed on is never parsed: an `apply`'s edits are counted and
//! measured as the text sent before any is parsed, and moved into the plan
//! once they are, and a script's `args` go to `blut-dsl` as sent.

use std::ffi::OsString;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use blut::framework::plan_spec::PlanSpec;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use super::security::{self, GuiPrincipal};
use super::types::{self, Diagnostic, FileKind, FileVersion, MAX_FILE_BYTES, OverBudget};
use super::{ApiError, GuiState, workspace};
use crate::pages::{Page, Scripts};

pub mod layout;
pub mod ops;
pub mod slots;
pub mod structure;
mod tool;

use layout::Layout;

/// The largest request body an editor route reads: a file of
/// [`MAX_FILE_BYTES`] as a JSON string, plus the request around it. JSON
/// text escapes to at most twice its length (a quote, a backslash, or one of
/// the whitespace characters JSON allows raw), so a file the editor opened
/// can always be sent back.
const BODY_LIMIT: usize = 2 * MAX_FILE_BYTES + 64 * 1024;

/// Read the request body as bytes, refusing (as an [`ApiError`]) a body
/// that is not `application/json` or is over `limit` bytes (the editor's
/// routes pass [`BODY_LIMIT`]). The body is read in an intake slot
/// ([`slots::Capacity::take_intake`], 503 when none is free or the
/// request's principal holds its share), within
/// [`slots::Capacity::body_timeout`] and, after
/// [`slots::Capacity::body_grace`], at no less than
/// [`slots::Capacity::body_rate`] (408 otherwise), so a flood of slow
/// bodies holds no more than a few of them, a stalled one holds its slot
/// for the grace period at most, and no one client holds every slot.
/// Nothing in it is parsed: a route takes its slot next, then calls
/// [`parse_body`]. The ComfyUI routes read their bodies here too.
pub(in crate::gui) async fn read_body(
    gui: &GuiState,
    request: Request,
    limit: usize,
) -> Result<Bytes, ApiError> {
    use axum::body::HttpBody as _;
    use http_body_util::BodyExt as _;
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
    let principal = request
        .extensions()
        .get::<GuiPrincipal>()
        .map(|admitted| admitted.0.token_id.clone());
    let _intake = gui.editor.take_intake(principal.as_deref())?;
    let over = || {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("the request body is over {limit} bytes"),
        )
    };
    let mut body = request.into_body();
    if body.size_hint().lower() > limit as u64 {
        return Err(over());
    }
    let capacity = &gui.editor;
    let started = tokio::time::Instant::now();
    let end = started + capacity.body_timeout;
    let mut frames: Vec<Bytes> = Vec::new();
    let mut received = 0usize;
    loop {
        // By the grace period and a second for each `body_rate` bytes
        // received, more must have come.
        let paced = started
            + capacity.body_grace
            + Duration::from_secs_f64(received as f64 / capacity.body_rate.max(1) as f64);
        let deadline = paced.min(end);
        let frame = match tokio::time::timeout_at(deadline, body.frame()).await {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            Err(_) if deadline == end => {
                return Err(ApiError::new(
                    StatusCode::REQUEST_TIMEOUT,
                    format!(
                        "the request body did not arrive within {} ms",
                        capacity.body_timeout.as_millis()
                    ),
                ));
            }
            Err(_) => {
                return Err(ApiError::new(
                    StatusCode::REQUEST_TIMEOUT,
                    format!(
                        "the request body arrived at under {} bytes a second after its first {} ms",
                        capacity.body_rate,
                        capacity.body_grace.as_millis()
                    ),
                ));
            }
        };
        let frame = frame.map_err(|e| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                format!("could not read the request body: {e}"),
            )
        })?;
        if let Ok(data) = frame.into_data() {
            received += data.len();
            if received > limit {
                return Err(over());
            }
            frames.push(data);
        }
    }
    Ok(match frames.len() {
        0 => Bytes::new(),
        1 => frames.swap_remove(0),
        _ => {
            let mut whole = Vec::with_capacity(received);
            for frame in frames {
                whole.extend_from_slice(&frame);
            }
            Bytes::from(whole)
        }
    })
}

/// `body` (from [`read_body`]) as JSON `T`, which may borrow from it, or a
/// refusal (422) with serde's message, cut by [`types::bounded`]. Call it
/// only while holding the slot the work needs.
pub(in crate::gui) fn parse_body<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| {
        ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("bad request body: {}", types::bounded(&e)),
        )
    })
}

/// A plan as the editor shows it.
#[derive(Debug, Clone, Serialize)]
pub struct PlanView {
    pub spec: PlanSpec,
    pub layout: Layout,
    /// Each node's `args` as pretty JSON, exactly as serde writes them. The
    /// page fills its node panel from these and sends them back as typed,
    /// because a browser's `JSON.parse` rounds an integer past 2^53 (a seed)
    /// and turns `1.0` into `1`.
    pub node_args: Vec<String>,
}

impl PlanView {
    /// The view of `spec`, or [`OverBudget`] when its nodes' args, as pretty
    /// JSON, pass [`MAX_FILE_BYTES`] together. Each is rendered through what
    /// is left of that budget, so a deeply nested value is never rendered
    /// whole.
    fn new(spec: PlanSpec) -> Result<Self, OverBudget> {
        let mut left = MAX_FILE_BYTES;
        let mut node_args = Vec::with_capacity(spec.nodes.len());
        for node in &spec.nodes {
            let args = types::pretty_within(&node.args, left).map_err(|_| OverBudget {
                budget: MAX_FILE_BYTES,
            })?;
            left -= args.len();
            node_args.push(args);
        }
        let layout = layout::layout(&spec);
        Ok(Self {
            spec,
            layout,
            node_args,
        })
    }
}

/// `spec`'s canonical text and view, or [`OverBudget`] when the text is
/// over [`MAX_FILE_BYTES`]: no file could hold it, and the editor would not
/// render it. The text bounds the rest of an answer: the spec as compact
/// JSON is no longer than it, each node's args are no longer than their
/// place in it, and the layout is two numbers for each node, which takes
/// dozens of bytes of the text.
fn render(spec: PlanSpec) -> Result<(String, PlanView), OverBudget> {
    let text = types::canonical_text_within(&spec, MAX_FILE_BYTES)?;
    let view = PlanView::new(spec)?;
    Ok((text, view))
}

/// The refusal (413) of a plan that [`render`] refused, with the plan's
/// structural `diagnostics` after [`over_limit`]'s, as [`view_of`] lists
/// them: the raw view shows a refused buffer's diagnostics, not the error,
/// and a plan too large to show is still one whose problems can be fixed in
/// its text.
fn too_large(diagnostics: Vec<Diagnostic>) -> ApiError {
    ApiError::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        format!(
            "the plan's canonical text is over the {MAX_FILE_BYTES}-byte limit, \
             so the editor cannot show it as a graph or save it"
        ),
    )
    .with_diagnostics(with_over_limit(diagnostics))
}

/// The diagnostic, listed first, of a plan [`render`] refused.
fn over_limit() -> Diagnostic {
    Diagnostic::error(format!(
        "the plan's canonical text is over the {MAX_FILE_BYTES}-byte limit, \
         so there is no graph view: edit the text"
    ))
}

/// `diagnostics` with [`over_limit`] first.
fn with_over_limit(mut diagnostics: Vec<Diagnostic>) -> Vec<Diagnostic> {
    diagnostics.insert(0, over_limit());
    diagnostics
}

/// Refuse (413) a buffer over [`MAX_FILE_BYTES`] before it is parsed: no
/// file can hold it.
fn within_file_limit(text: &str) -> Result<(), ApiError> {
    if text.len() > MAX_FILE_BYTES {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("the plan is over the {MAX_FILE_BYTES}-byte limit"),
        ));
    }
    Ok(())
}

/// Whether `text` is exactly `spec`'s canonical text. The rendering stops
/// at `text`'s length.
fn is_canonical_text(spec: &PlanSpec, text: &str) -> bool {
    types::canonical_text_within(spec, text.len()).is_ok_and(|canonical| canonical == text)
}

/// A file's text as the editor opens it.
struct Viewed {
    /// The plan, when the text is one whose canonical text the editor
    /// renders.
    plan: Option<PlanView>,
    /// Whether the text is its plan's canonical text; `None` when it is not
    /// a plan.
    canonical: Option<bool>,
    /// The plan's structural problems, or why the text is not one or has no
    /// view.
    diagnostics: Vec<Diagnostic>,
}

/// `text` (at most [`MAX_FILE_BYTES`], as a workspace file is) as a plan.
/// A plan [`render`] refuses keeps its structural diagnostics and gets one
/// more, first, saying why there is no graph; its text can still be edited.
fn view_of(text: &str) -> Viewed {
    match structure::parse(text) {
        Ok(spec) => {
            let diagnostics = structure::check(&spec);
            match render(spec) {
                Ok((canonical, plan)) => Viewed {
                    plan: Some(plan),
                    canonical: Some(canonical == text),
                    diagnostics,
                },
                // The canonical text is longer than any file, so it is not
                // this one.
                Err(_) => Viewed {
                    plan: None,
                    canonical: Some(false),
                    diagnostics: with_over_limit(diagnostics),
                },
            }
        }
        Err(diagnostics) => Viewed {
            plan: None,
            canonical: None,
            diagnostics,
        },
    }
}

/// Whether the editor may write `path` (by its extension).
fn writable(path: &str) -> bool {
    path.rsplit_once('.')
        .is_some_and(|(_, ext)| workspace::WRITABLE.contains(&ext))
}

/// The last `max` bytes of `text` (on a character boundary), for an error.
fn tail(text: &str, max: usize) -> &str {
    let text = text.trim_end();
    let mut start = text.len().saturating_sub(max);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// How a tool exited, for a message.
fn exit_text(code: Option<i32>) -> String {
    code.map_or_else(|| "by a signal".to_string(), |c| c.to_string())
}

/// `GET /api/plan/files`: the workspace's plan, script and workflow files.
pub(crate) async fn list_files(State(gui): State<Arc<GuiState>>) -> Result<Response, ApiError> {
    let listing = gui.workspace.list()?;
    Ok(Json(listing).into_response())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PathQuery {
    path: String,
}

/// The answer to `GET /api/plan/file`.
#[derive(Debug, Serialize)]
pub struct Opened {
    pub version: FileVersion,
    pub kind: FileKind,
    /// Whether the editor may save to this path (`.star` is read-only).
    pub writable: bool,
    pub text: String,
    /// For a plan: whether `text` is exactly `canonical_text` of it. When
    /// it is not, the first graph-view save reformats the file, and the
    /// page says so beforehand.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canonical: Option<bool>,
    /// The plan, when the text parses as one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanView>,
    /// Structural problems of a plan, or why the text is not one.
    pub diagnostics: Vec<Diagnostic>,
}

/// `GET /api/plan/file?path=`: a file's text, version, kind and, for a
/// PlanSpec, its parse and graph layout.
pub(crate) async fn open_file(
    State(gui): State<Arc<GuiState>>,
    query: Result<Query<PathQuery>, QueryRejection>,
) -> Result<Response, ApiError> {
    let Query(PathQuery { path }) =
        query.map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, types::bounded(&e)))?;
    let slot = gui.editor.work.take()?;
    let (bytes, version) = gui.workspace.read(&path)?;
    slot.run_blocking(move || {
        let kind = types::sniff(&path, &bytes);
        let text = String::from_utf8(bytes).map_err(|_| {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "the file is not UTF-8 text",
            )
        })?;
        let Viewed {
            plan,
            canonical,
            diagnostics,
        } = match kind {
            FileKind::PlanSpec | FileKind::OtherJson => view_of(&text),
            FileKind::Unknown => {
                let why = serde_json::from_str::<serde::de::IgnoredAny>(&text)
                    .err()
                    .map(|e| format!("not JSON: {}", types::bounded(&e)))
                    .unwrap_or_else(|| "not a file the editor knows".to_string());
                Viewed {
                    plan: None,
                    canonical: None,
                    diagnostics: vec![Diagnostic::error(why)],
                }
            }
            FileKind::Starlark | FileKind::ComfyUi | FileKind::ComfyApi => Viewed {
                plan: None,
                canonical: None,
                diagnostics: Vec::new(),
            },
        };
        Ok(Json(Opened {
            writable: writable(&path),
            version,
            kind,
            text,
            canonical,
            plan,
            diagnostics,
        })
        .into_response())
    })
    .await?
}

/// `PUT /api/plan/file`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SaveRequest {
    path: String,
    /// The bytes to write, as text. They must parse as JSON; they need not
    /// be a valid PlanSpec.
    text: String,
    /// The version the editor read and means to replace. Absent: create a
    /// new file, refused if one is there.
    #[serde(default)]
    base_sha256: Option<String>,
}

/// The answer to `PUT /api/plan/file`.
#[derive(Debug, Serialize)]
pub struct Saved {
    /// The file's version now.
    pub version: FileVersion,
    /// `false` when the file already held these bytes and nothing was
    /// written.
    pub written: bool,
    pub kind: FileKind,
    /// Whether the text is the canonical text of the plan it parses to;
    /// absent when it is not a plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub canonical: Option<bool>,
    /// Structural problems of the plan saved, or why the text is not one.
    pub diagnostics: Vec<Diagnostic>,
}

/// `PUT /api/plan/file`: write JSON text over the version the editor read.
pub(crate) async fn save_file(
    State(gui): State<Arc<GuiState>>,
    axum::Extension(GuiPrincipal(principal)): axum::Extension<GuiPrincipal>,
    request: Request,
) -> Result<Response, ApiError> {
    // Authorize (and audit) before the body is even read.
    security::enforce(&gui, &principal, blut::rbac::Action::PlanEdit)?;
    let body = read_body(&gui, request, BODY_LIMIT).await?;
    // The slot is taken before the body is parsed or anything is written,
    // so a busy server refuses a save whole rather than write it and fail
    // to answer.
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let req: SaveRequest = parse_body(&body)?;
        drop(body);
        if let Err(e) = serde_json::from_str::<serde::de::IgnoredAny>(&req.text) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!(
                    "the text is not JSON, so it was not saved: {}",
                    types::bounded(&e)
                ),
            ));
        }
        let (version, written) =
            gui.workspace
                .write(&req.path, req.text.as_bytes(), req.base_sha256.as_deref())?;
        let kind = types::sniff(&req.path, req.text.as_bytes());
        let (canonical, diagnostics) = match kind {
            FileKind::PlanSpec | FileKind::OtherJson => {
                let viewed = view_of(&req.text);
                (viewed.canonical, viewed.diagnostics)
            }
            _ => (None, Vec::new()),
        };
        if written {
            tracing::info!(
                target: "blut_web::gui",
                principal = %principal.token_id,
                path = %version.path,
                sha256 = %version.sha256,
                "plan file saved"
            );
        }
        Ok(Json(Saved {
            version,
            written,
            kind,
            canonical,
            diagnostics,
        })
        .into_response())
    })
    .await?
}

/// `POST /api/plan/apply`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ApplyRequest<'a> {
    /// The buffer: a PlanSpec's JSON text.
    text: String,
    /// The edits ([`ops::EditOp`]), in order, as the JSON text sent: counted
    /// and measured, and the buffer's size checked, before any is parsed,
    /// since an edit's args parse to many times their text. None: parse and
    /// lay out only, the structural check the raw view runs as it is typed.
    #[serde(default, borrow)]
    ops: Sent<'a>,
}

/// An `apply`'s edits as sent: the first [`ops::MAX_OPS`], each as its JSON
/// text borrowed from the body, and how many there were. Each past the cap
/// is read past and only counted, so counting a list of millions holds
/// nothing.
#[derive(Debug, Default)]
struct Sent<'a> {
    kept: Vec<&'a RawValue>,
    count: usize,
}

impl Sent<'_> {
    /// Refuse (413) more than [`ops::MAX_OPS`] edits, or edits longer
    /// together than [`ops::MAX_EDIT_BYTES`], before any is parsed.
    fn within_limits(&self) -> Result<(), ApiError> {
        if self.count > ops::MAX_OPS {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "{} edits in one request; at most {} are applied at once",
                    self.count,
                    ops::MAX_OPS
                ),
            ));
        }
        let bytes: usize = self.kept.iter().map(|op| op.get().len()).sum();
        if bytes > ops::MAX_EDIT_BYTES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "the edits are {bytes} bytes of JSON; at most {} are applied at once",
                    ops::MAX_EDIT_BYTES
                ),
            ));
        }
        Ok(())
    }

    /// Each edit parsed, or a refusal (422) naming the first that is not
    /// one.
    fn parse(&self) -> Result<Vec<ops::EditOp>, ApiError> {
        self.kept
            .iter()
            .enumerate()
            .map(|(i, op)| {
                serde_json::from_str::<ops::EditOp>(op.get()).map_err(|e| {
                    ApiError::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("bad request body: edit {i}: {}", types::bounded(&e)),
                    )
                })
            })
            .collect()
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Sent<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit<'a>(std::marker::PhantomData<&'a ()>);

        impl<'de: 'a, 'a> serde::de::Visitor<'de> for Visit<'a> {
            type Value = Sent<'a>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a list of edits")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut sent = Sent::default();
                loop {
                    let more = if sent.kept.len() < ops::MAX_OPS {
                        seq.next_element::<&'a RawValue>()?
                            .map(|op| sent.kept.push(op))
                            .is_some()
                    } else {
                        seq.next_element::<serde::de::IgnoredAny>()?.is_some()
                    };
                    if !more {
                        return Ok(sent);
                    }
                    sent.count += 1;
                }
            }
        }

        deserializer.deserialize_seq(Visit(std::marker::PhantomData))
    }
}

/// The answer to `POST /api/plan/apply`.
#[derive(Debug, Serialize)]
pub struct Edited {
    /// `canonical_text` of the edited plan: what a graph-view save writes.
    pub text: String,
    /// Whether the text sent was already its plan's canonical text. The raw
    /// view, which keeps the bytes typed, sends no edits and reads this to
    /// know whether a graph edit would reformat the file.
    pub canonical: bool,
    pub plan: PlanView,
    /// Structural problems of the edited plan.
    pub diagnostics: Vec<Diagnostic>,
    /// What the edits removed besides what they named.
    pub notes: Vec<Diagnostic>,
}

/// `POST /api/plan/apply`: apply graph edits to a plan, writing nothing.
/// A buffer over [`MAX_FILE_BYTES`], more than [`ops::MAX_OPS`] edits, edits
/// over [`ops::MAX_EDIT_BYTES`] together, or an edited plan whose canonical
/// text is over [`MAX_FILE_BYTES`], is refused (413); the last with the
/// edited plan's structural diagnostics, as `open` lists them. The body is
/// parsed, and the edits counted and measured before any is parsed, only in
/// a `work` slot.
pub(crate) async fn apply(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let body = read_body(&gui, request, BODY_LIMIT).await?;
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let (text, edits) = {
            let ApplyRequest { text, ops: sent } = parse_body(&body)?;
            within_file_limit(&text)?;
            sent.within_limits()?;
            (text, sent.parse()?)
        };
        drop(body);
        let spec = structure::parse(&text).map_err(|d| {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "the buffer is not a PlanSpec",
            )
            .with_diagnostics(d)
        })?;
        let canonical = is_canonical_text(&spec, &text);
        drop(text);
        let edited = ops::apply(spec, edits).map_err(|d| {
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "the edit was refused")
                .with_diagnostics(d)
        })?;
        let diagnostics = structure::check(&edited.spec);
        let (text, plan) = match render(edited.spec) {
            Ok(rendered) => rendered,
            Err(_) => return Err(too_large(diagnostics)),
        };
        Ok(Json(Edited {
            text,
            canonical,
            plan,
            diagnostics,
            notes: edited.notes,
        })
        .into_response())
    })
    .await?
}

/// `POST /api/plan/check`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CheckRequest {
    /// The buffer, checked as it is (saved or not).
    text: String,
}

/// The answer to `POST /api/plan/check`.
#[derive(Debug, Serialize)]
pub struct Checked {
    /// The CLI's `blut.plan-check/v1` verdict, as it printed it, but for its
    /// `error`, which is cut as every parse message is
    /// ([`types::bounded`]): the CLI's refusal quotes the buffer, up to 7
    /// times its length.
    pub verdict: serde_json::Value,
    /// The CLI's exit code (0: accepted); `null` when a signal ended it.
    pub exit_code: Option<i32>,
    /// The CLI's stderr: its human diagnostic on a refusal.
    pub stderr: String,
}

/// `POST /api/plan/check`: `<cli> plan check <scratch> --json`, its verdict
/// as printed but for the error, which is cut ([`Checked::verdict`]). The
/// buffer goes to a private scratch file in the state dir (never the
/// workspace), removed when the CLI is done.
pub(crate) async fn check(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let body = read_body(&gui, request, BODY_LIMIT).await?;
    // Held until the answer is made: it bounds the bodies and verdicts
    // parsed at once as well as the CLIs running.
    let slot = gui.editor.tools.take()?;
    let req: CheckRequest = parse_body(&body)?;
    drop(body);
    within_file_limit(&req.text)?;
    let scratch = tool::Scratch::write(
        &gui.state_dir,
        "check",
        "planspec.json",
        req.text.as_bytes(),
    )
    .map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("could not write the scratch file: {e}"),
        )
    })?;
    let args: Vec<OsString> = vec![
        "plan".into(),
        "check".into(),
        scratch.path().into(),
        "--json".into(),
    ];
    let ran = tool::run(&slot, &gui.launcher, &gui.cli, &args, &tool::CLI).await;
    drop(scratch);
    let ran = ran?;
    let Ok(mut verdict) = serde_json::from_slice::<serde_json::Value>(&ran.stdout) else {
        return Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!(
                "{} plan check gave no verdict (exit {}): {}",
                gui.cli.display(),
                exit_text(ran.code),
                tail(&ran.stderr, 2000)
            ),
        ));
    };
    drop(ran.stdout);
    // The refusal quotes the buffer back: 14.7 MB of verdict for 2 MiB of
    // U+007F. Read whole, so the verdict is kept, and cut here.
    if let Some(error) = verdict.get_mut("error")
        && let Some(message) = error.as_str()
    {
        *error = serde_json::Value::String(types::bounded(&message));
    }
    Ok(Json(Checked {
        verdict,
        exit_code: ran.code,
        stderr: ran.stderr,
    })
    .into_response())
}

/// `GET /api/plan/catalog`: `<cli> catalog export --json`, for the stage
/// palette.
pub(crate) async fn catalog(State(gui): State<Arc<GuiState>>) -> Result<Response, ApiError> {
    let args: Vec<OsString> = vec!["catalog".into(), "export".into(), "--json".into()];
    let slot = gui.editor.tools.take()?;
    let ran = tool::run(&slot, &gui.launcher, &gui.cli, &args, &tool::CLI).await?;
    let manifest = ran
        .success()
        .then(|| serde_json::from_slice::<serde_json::Value>(&ran.stdout).ok())
        .flatten()
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!(
                    "{} catalog export failed (exit {}): {}",
                    gui.cli.display(),
                    exit_text(ran.code),
                    tail(&ran.stderr, 2000)
                ),
            )
        })?;
    Ok(Json(manifest).into_response())
}

/// `POST /api/plan/star`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StarRequest<'a> {
    /// Workspace-relative path of a `.star` script.
    path: String,
    /// The script's `build(args)` argument, a JSON object of at most
    /// [`MAX_ARGS_BYTES`]. Default `{}`. Kept as the JSON text sent,
    /// borrowed from the body, and handed to `blut-dsl` as it is: parsed
    /// here, a value of nested objects would take about 120 times its text.
    #[serde(default, borrow)]
    args: Option<&'a RawValue>,
}

/// The most bytes of `args` a `star` request carries; more is refused
/// (413). They are one argument of `blut-dsl`'s command line, and Linux
/// takes at most 128 KiB in one (`MAX_ARG_STRLEN`): past that the script
/// could not be started at all.
pub const MAX_ARGS_BYTES: usize = 64 * 1024;

/// The answer to `POST /api/plan/star`.
#[derive(Debug, Serialize)]
pub struct Evaluated {
    /// The script's version that was evaluated.
    pub version: FileVersion,
    /// `canonical_text` of the plan it produced, ready to save as `.json`.
    pub text: String,
    pub plan: PlanView,
    pub diagnostics: Vec<Diagnostic>,
}

/// `POST /api/plan/star`: evaluate a `.star` file with `blut-dsl`, out of
/// process, for a read-only view. The script is read through the workspace
/// and evaluated from a scratch copy, so the version reported is the one
/// evaluated (`blut-dsl` is hermetic: a script has no `load`). `blut-dsl`
/// runs under [`tool::DSL`]'s limits: a plan it prints over
/// [`MAX_FILE_BYTES`] stops it and is refused (413) unread, as `args` over
/// [`MAX_ARGS_BYTES`] are before it starts. The body is parsed, the script
/// read and `blut-dsl` run in a `tools` slot, and the plan it printed is
/// read and rendered in a `work` slot.
pub(crate) async fn star(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let body = read_body(&gui, request, BODY_LIMIT).await?;
    let slot = gui.editor.tools.take()?;
    let (path, args) = {
        let req: StarRequest<'_> = parse_body(&body)?;
        if !req.path.ends_with(".star") {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "only a .star script is evaluated here",
            ));
        }
        // A value that is JSON text and starts with `{` is an object.
        let args = req.args.map_or("{}", RawValue::get);
        if !args.starts_with('{') {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "args must be a JSON object",
            ));
        }
        if args.len() > MAX_ARGS_BYTES {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("args is over {MAX_ARGS_BYTES} bytes of JSON"),
            ));
        }
        (req.path, OsString::from(args))
    };
    drop(body);
    let (bytes, version) = gui.workspace.read(&path)?;
    let scratch = tool::Scratch::write(&gui.state_dir, "star", "star", &bytes).map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("could not write the scratch file: {e}"),
        )
    })?;
    drop(bytes);
    let argv: Vec<OsString> = vec![scratch.path().into(), "--args".into(), args];
    let ran = tool::run(&slot, &gui.launcher, &gui.dsl, &argv, &tool::DSL).await;
    let scratch_name = scratch.path().display().to_string();
    drop(scratch);
    drop(slot);
    let ran = ran?;
    // The script's messages name the file the user knows, not the copy.
    let stderr = ran.stderr.replace(&scratch_name, &path);
    if !ran.success() {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "{} refused the script (exit {})",
                gui.dsl.display(),
                exit_text(ran.code)
            ),
        )
        .with_diagnostics(vec![Diagnostic::error(tail(&stderr, 4000).to_string())]));
    }
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let printed = String::from_utf8_lossy(&ran.stdout);
        let spec = structure::parse(&printed).map_err(|d| {
            ApiError::new(
                StatusCode::BAD_GATEWAY,
                format!(
                    "{} printed something that is not a PlanSpec",
                    gui.dsl.display()
                ),
            )
            .with_diagnostics(d)
        })?;
        let diagnostics = structure::check(&spec);
        let (text, plan) = match render(spec) {
            Ok(rendered) => rendered,
            Err(_) => return Err(too_large(diagnostics)),
        };
        Ok(Json(Evaluated {
            version,
            text,
            plan,
            diagnostics,
        })
        .into_response())
    })
    .await?
}

/// The page, served with the nav and policy every page shares.
static PAGE: LazyLock<Page> =
    LazyLock::new(|| Page::new(include_str!("page.html"), Scripts::InlineOnly));

/// `GET /plan`: the editor page. Static and data-free like every page; it
/// is served whether or not the editor is on, and says which.
pub(crate) async fn page() -> Response {
    PAGE.respond()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_the_end_on_a_character_boundary() {
        assert_eq!(tail("abc\n", 10), "abc");
        assert_eq!(tail("abcdef", 3), "def");
        assert_eq!(tail("aé", 1), "");
        assert_eq!(tail("aéb", 2), "b");
    }

    #[test]
    fn only_json_is_writable() {
        assert!(writable("a/b.json"));
        assert!(!writable("a/b.star"));
        assert!(!writable("noext"));
    }

    #[test]
    fn the_page_builds_its_dom_without_html_strings() {
        let page = include_str!("page.html");
        for banned in [
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
        ] {
            assert!(!page.contains(banned), "the page uses {banned}");
        }
    }

    /// A run's status the server cannot give just now (503: the stores the
    /// export boundary judges it by refused; or no answer) is asked for
    /// again, less often each time and at a bounded interval; any other
    /// refusal ends the polling.
    #[test]
    fn the_run_status_is_asked_for_again_while_the_server_cannot_give_it() {
        let page = include_str!("page.html");
        let at = page.find("async function pollRun(").expect("pollRun");
        let body = &page[at..at + page[at..].find("\n}\n").expect("its end")];
        let again = body.find("r.status === 503").expect("a 503 is told apart");
        let ends = body.find("if (!r.ok)").expect("any other refusal");
        assert!(again < ends, "{body}");
        let branch = &body[again..ends];
        for needed in ["r.status === 0", "setTimeout(pollRun,", "15000", "return;"] {
            assert!(branch.contains(needed), "{needed}: {branch}");
        }
        assert!(!branch.contains("class: \"bad\""), "{branch}");
    }
}
