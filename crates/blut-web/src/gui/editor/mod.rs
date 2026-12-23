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
//! request that finds no free slot is refused (503) before it does anything.

use std::ffi::OsString;
use std::sync::{Arc, LazyLock};

use axum::Json;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, Request, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use blut::framework::plan_spec::PlanSpec;
use serde::{Deserialize, Serialize};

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

/// Read the request body as JSON `T`, refusing (as an [`ApiError`]) a body
/// that is not `application/json`, is over [`BODY_LIMIT`], or does not
/// parse.
async fn json_body<T: serde::de::DeserializeOwned>(request: Request) -> Result<T, ApiError> {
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
            let inner = e.into_inner();
            if inner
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
                    format!("could not read the request body: {inner}"),
                )
            }
        })?;
    serde_json::from_slice(&bytes).map_err(|e| {
        ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("bad request body: {e}"),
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

/// The refusal (413) of a plan that [`render`] refused.
fn too_large(_: OverBudget) -> ApiError {
    ApiError::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        format!(
            "the plan's canonical text is over the {MAX_FILE_BYTES}-byte limit, \
             so the editor cannot show it as a graph or save it"
        ),
    )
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
            let mut diagnostics = structure::check(&spec);
            match render(spec) {
                Ok((canonical, plan)) => Viewed {
                    plan: Some(plan),
                    canonical: Some(canonical == text),
                    diagnostics,
                },
                Err(_) => {
                    diagnostics.insert(
                        0,
                        Diagnostic::error(format!(
                            "the plan's canonical text is over the {MAX_FILE_BYTES}-byte limit, \
                             so there is no graph view: edit the text"
                        )),
                    );
                    // The canonical text is longer than any file, so it is
                    // not this one.
                    Viewed {
                        plan: None,
                        canonical: Some(false),
                        diagnostics,
                    }
                }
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
        query.map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.body_text()))?;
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
                    .map(|e| format!("not JSON: {e}"))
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
    let req: SaveRequest = json_body(request).await?;
    // The slot is taken before anything is written, so a busy server
    // refuses a save whole rather than write it and fail to answer.
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        if let Err(e) = serde_json::from_str::<serde::de::IgnoredAny>(&req.text) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("the text is not JSON, so it was not saved: {e}"),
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
pub(crate) struct ApplyRequest {
    /// The buffer: a PlanSpec's JSON text.
    text: String,
    /// The edits, in order. None: parse and lay out only, the structural
    /// check the raw view runs as it is typed.
    #[serde(default)]
    ops: Vec<ops::EditOp>,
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
/// A buffer over [`MAX_FILE_BYTES`], more than [`ops::MAX_OPS`] edits, or an
/// edited plan whose canonical text is over [`MAX_FILE_BYTES`], is refused
/// (413).
pub(crate) async fn apply(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let req: ApplyRequest = json_body(request).await?;
    within_file_limit(&req.text)?;
    if req.ops.len() > ops::MAX_OPS {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "{} edits in one request; at most {} are applied at once",
                req.ops.len(),
                ops::MAX_OPS
            ),
        ));
    }
    let slot = gui.editor.work.take()?;
    slot.run_blocking(move || {
        let spec = structure::parse(&req.text).map_err(|d| {
            ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "the buffer is not a PlanSpec",
            )
            .with_diagnostics(d)
        })?;
        let canonical = is_canonical_text(&spec, &req.text);
        let edited = ops::apply(spec, &req.ops).map_err(|d| {
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "the edit was refused")
                .with_diagnostics(d)
        })?;
        let diagnostics = structure::check(&edited.spec);
        let (text, plan) = render(edited.spec).map_err(too_large)?;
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
    /// The CLI's `blut.plan-check/v1` verdict, as it printed it.
    pub verdict: serde_json::Value,
    /// The CLI's exit code (0: accepted); `null` when a signal ended it.
    pub exit_code: Option<i32>,
    /// The CLI's stderr: its human diagnostic on a refusal.
    pub stderr: String,
}

/// `POST /api/plan/check`: `<cli> plan check <scratch> --json`, verbatim.
/// The buffer goes to a private scratch file in the state dir (never the
/// workspace), removed when the CLI is done.
pub(crate) async fn check(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let req: CheckRequest = json_body(request).await?;
    within_file_limit(&req.text)?;
    // Held until the answer is made: it bounds the verdicts parsed at once
    // as well as the CLIs running.
    let slot = gui.editor.tools.take()?;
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
    let Ok(verdict) = serde_json::from_slice::<serde_json::Value>(&ran.stdout) else {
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
pub(crate) struct StarRequest {
    /// Workspace-relative path of a `.star` script.
    path: String,
    /// The script's `build(args)` argument, a JSON object. Default `{}`.
    #[serde(default)]
    args: Option<serde_json::Value>,
}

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
/// [`MAX_FILE_BYTES`] stops it and is refused (413) unread. It runs in a
/// `tools` slot, and the plan it printed is read and rendered in a `work`
/// slot.
pub(crate) async fn star(
    State(gui): State<Arc<GuiState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let req: StarRequest = json_body(request).await?;
    if !req.path.ends_with(".star") {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "only a .star script is evaluated here",
        ));
    }
    let args = req.args.unwrap_or_else(|| serde_json::json!({}));
    if !args.is_object() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "args must be a JSON object",
        ));
    }
    let (bytes, version) = gui.workspace.read(&req.path)?;
    let slot = gui.editor.tools.take()?;
    let scratch = tool::Scratch::write(&gui.state_dir, "star", "star", &bytes).map_err(|e| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("could not write the scratch file: {e}"),
        )
    })?;
    let argv: Vec<OsString> = vec![
        scratch.path().into(),
        "--args".into(),
        args.to_string().into(),
    ];
    let ran = tool::run(&slot, &gui.launcher, &gui.dsl, &argv, &tool::DSL).await;
    let scratch_name = scratch.path().display().to_string();
    drop(scratch);
    drop(slot);
    let ran = ran?;
    // The script's messages name the file the user knows, not the copy.
    let stderr = ran.stderr.replace(&scratch_name, &req.path);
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
        let (text, plan) = render(spec).map_err(too_large)?;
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
