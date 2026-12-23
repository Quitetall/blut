// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The wire types and helpers the three GUI packages share (docs/GUI.md §6).
//!
//! Only what crosses a package boundary lives here: the editor page calls the
//! run and ComfyUI routes, so their request and response shapes are fixed
//! here; every package reports problems as [`Diagnostic`]s; and a saved plan's
//! text is [`canonical_text`] whoever wrote it. A type one package uses alone
//! belongs in that package's own directory.
//!
//! Changing anything here changes a contract between packages: say so in the
//! commit, and change docs/GUI.md with it.

use blut::framework::plan_spec::PlanSpec;
use serde::{Deserialize, Serialize};

/// The stage id of a delegated ComfyUI prompt: node `prompt` of the `comfy`
/// manifest cookbook (crates/blut-web/cookbooks/comfy, package gui-comfy).
/// Its arguments are [`ComfyPromptArgs`].
pub const COMFY_STAGE: &str = "comfy.prompt";

/// The largest file the editor reads or writes. The editor's routes read a
/// request body of up to twice this plus 64 KiB, because a file sent back as
/// a JSON string grows by at most twice its length; so a file the editor
/// opened can always be saved again.
pub const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

/// A file's version as the editor saw it: the path it was named by, and the
/// SHA-256 of its bytes. A save or a run names the version it means, and is
/// refused (409) when the file on disk is no longer that version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileVersion {
    /// Workspace-relative, `/`-separated (see [`super::workspace`]).
    pub path: String,
    /// Lower-case hex SHA-256 of the file's bytes.
    pub sha256: String,
    /// The file's length in bytes.
    pub bytes: u64,
}

/// What a workspace file holds, judged from its name and its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    /// A `.json` PlanSpec: an object with a string `name` and a `nodes`
    /// array whose elements name a `stage`.
    PlanSpec,
    /// A `.star` script: shown, evaluated out of process by `blut-dsl`, never
    /// written.
    Starlark,
    /// A ComfyUI workflow in the UI format (`nodes` and `links` arrays).
    ComfyUi,
    /// A ComfyUI prompt in the API format (an object of nodes, each with a
    /// string `class_type`).
    ComfyApi,
    /// Any other JSON.
    OtherJson,
    /// Not JSON, or not a kind the editor knows.
    Unknown,
}

/// The kind of the workspace file `path` holding `bytes`.
///
/// The shape tests are coarse on purpose: they pick the view to open a file
/// in. Parsing (the PlanSpec schema, the ComfyUI formats) says whether the
/// file is valid.
pub fn sniff(path: &str, bytes: &[u8]) -> FileKind {
    if path.ends_with(".star") {
        return FileKind::Starlark;
    }
    match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(value) => sniff_value(path, &value),
        Err(_) => FileKind::Unknown,
    }
}

/// [`sniff`] of a file already parsed as JSON, `value`: a caller that holds
/// the parsed file does not parse it a second time, nor hold two copies.
pub fn sniff_value(path: &str, value: &serde_json::Value) -> FileKind {
    if path.ends_with(".star") {
        return FileKind::Starlark;
    }
    let Some(object) = value.as_object() else {
        return FileKind::OtherJson;
    };
    let nodes = object.get("nodes").and_then(|n| n.as_array());
    if let Some(nodes) = nodes {
        if object.get("name").is_some_and(|n| n.is_string())
            && nodes
                .iter()
                .all(|n| n.get("stage").is_some_and(|s| s.is_string()))
        {
            return FileKind::PlanSpec;
        }
        if object.get("links").is_some_and(|l| l.is_array()) {
            return FileKind::ComfyUi;
        }
    }
    if !object.is_empty()
        && object
            .values()
            .all(|node| node.get("class_type").is_some_and(|c| c.is_string()))
    {
        return FileKind::ComfyApi;
    }
    FileKind::OtherJson
}

/// The text the editor writes for `spec`: pretty JSON in the struct's field
/// order, with one trailing newline.
///
/// It is a fixpoint: parsing this text and rendering it again gives the same
/// bytes, so a plan saved by the editor round-trips byte for byte. A file
/// written by hand in another layout keeps its bytes until it is edited in
/// the graph view (docs/GUI.md §3).
pub fn canonical_text(spec: &PlanSpec) -> String {
    // A PlanSpec is plain data (string-keyed maps, no non-finite floats from
    // a parse), so serializing cannot fail; the engine's `canonical_bytes`
    // makes the same assumption.
    let mut text = serde_json::to_string_pretty(spec).expect("a PlanSpec serializes to JSON");
    text.push('\n');
    text
}

/// Whether `text` is exactly the canonical text of the plan it parses to.
/// `None` when it is not a PlanSpec.
pub fn is_canonical(text: &str) -> Option<bool> {
    let spec: PlanSpec = serde_json::from_str(text).ok()?;
    Some(canonical_text(&spec) == text)
}

/// How bad a [`Diagnostic`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The action was refused, or the plan will not check.
    Error,
    /// Allowed, but worth reading.
    Warning,
}

/// One problem, pinned to a node and a field when it has one. Every package
/// reports every problem at once as a list of these, never the first alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    pub severity: Severity,
    /// The node's index in the plan, or the ComfyUI node's id as a number
    /// when the problem is in an imported workflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<u64>,
    /// The field, such as `retry` or `inputs.seed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    pub message: String,
}

impl Diagnostic {
    /// An error about the whole plan or file.
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            node: None,
            field: None,
            message: message.into(),
        }
    }

    /// A warning about the whole plan or file.
    pub fn warning(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            ..Self::error(message)
        }
    }

    /// This diagnostic, about node `node`.
    pub fn at_node(mut self, node: u64) -> Self {
        self.node = Some(node);
        self
    }

    /// This diagnostic, about field `field`.
    pub fn at_field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }
}

// ── run (package gui-run; the editor page calls it) ─────────────────────

/// `POST /api/plan/run`: run the workspace file `path` as it is at version
/// `sha256`, through `<cli> plan run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunRequest {
    /// Workspace-relative path of a PlanSpec file.
    pub path: String,
    /// The version the caller checked and means to run.
    pub sha256: String,
    /// Check, admit and compile, then stop (`plan run --dry-run`).
    #[serde(default)]
    pub dry_run: bool,
}

/// The 202 answer to a [`RunRequest`] that started a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunAccepted {
    /// This launch, for `GET /api/plan/runs/{launch_id}`.
    pub launch_id: String,
    /// The CLI process, while it runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
}

/// Where a launch is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    /// The CLI runs, and has not named its job yet.
    Starting,
    /// The CLI named its job, which the queue and `/api/jobs` show.
    Running,
    /// The CLI exited.
    Exited,
}

/// `GET /api/plan/runs/{launch_id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunStatus {
    pub launch_id: String,
    pub state: RunState,
    /// The job id, once the CLI printed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// The CLI's exit code, once it exited.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// The last lines of the CLI's output.
    #[serde(default)]
    pub log_tail: Vec<String>,
}

// ── ComfyUI (package gui-comfy; the editor page calls it) ───────────────

/// The two ComfyUI workflow formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComfyFormat {
    /// What the ComfyUI editor saves: nodes with positions and widgets,
    /// and links.
    Ui,
    /// What `POST /prompt` takes: nodes by id, each with `class_type` and
    /// `inputs`.
    Api,
}

/// `POST /api/comfy/import`: read a workspace file holding a ComfyUI
/// workflow and convert it to a PlanSpec. Nothing is written; the editor
/// saves the result through its own save route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportRequest {
    /// Workspace-relative path of the workflow.
    pub path: String,
    /// Workspace-relative path of a saved `/object_info`, which names the
    /// widget values of a UI-format workflow that does not name them itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_info: Option<String>,
    /// The ComfyUI server the plan will delegate to. Default
    /// `http://127.0.0.1:8188`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<String>,
}

/// The answer to an [`ImportRequest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Imported {
    pub source_format: ComfyFormat,
    pub spec: PlanSpec,
    /// `canonical_text(&spec)`, ready to save.
    pub text: String,
    /// What the conversion dropped or assumed (a muted node, a note).
    #[serde(default)]
    pub warnings: Vec<Diagnostic>,
}

/// `POST /api/comfy/export`: convert a PlanSpec to a ComfyUI API-format
/// prompt. A plan that cannot be expressed is refused (422) with one
/// [`Diagnostic`] per thing that cannot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportRequest {
    pub spec: PlanSpec,
}

/// The answer to an [`ExportRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exported {
    /// The API-format prompt.
    pub prompt: serde_json::Value,
    /// The prompt as pretty JSON with a trailing newline, ready to save.
    pub text: String,
}

/// The arguments of a [`COMFY_STAGE`] node, as the `comfy` cookbook declares
/// them (`{args}` hands each to `blut-web comfy run` as `--name value`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComfyPromptArgs {
    /// `http://host:port` of the ComfyUI server.
    pub server: String,
    /// The API-format prompt, inline, so it is part of the node's cache key.
    pub prompt: serde_json::Value,
    /// Seconds to wait for the prompt to finish.
    pub timeout: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::plan_spec::{ConditionGateSpec, MapSpec, SpecNode};
    use blut::framework::{RetryPolicy, StageTimeout};
    use std::time::Duration;

    /// A plan that sets every optional field a node or a plan has.
    fn full_plan() -> PlanSpec {
        let mut first = SpecNode::new("make", serde_json::json!({"z": 1, "a": [1.5, "x"]}));
        first.retry = Some(RetryPolicy::transient(3, Duration::from_secs(2)));
        first.timeout = Some(StageTimeout {
            soft: Some(Duration::from_millis(1500)),
            hard: None,
        });
        first.priority = Some(-4);
        first.pure = true;
        let template = PlanSpec {
            name: "per-item".into(),
            nodes: vec![SpecNode::new("score", serde_json::Value::Null)],
            edges: vec![],
            expansions: vec![],
            condition_gates: vec![],
            version: 1,
        };
        PlanSpec {
            name: "full".into(),
            nodes: vec![
                first,
                SpecNode::new("decide", serde_json::json!({})),
                SpecNode::new(
                    "train",
                    serde_json::json!({"lr": 0.001, "nested": {"b": 2, "a": 1}}),
                ),
            ],
            edges: vec![(0, 1), (0, 2)],
            expansions: vec![MapSpec {
                parent: 0,
                template,
                label: Some("fan".into()),
            }],
            condition_gates: vec![ConditionGateSpec {
                condition: 1,
                target: 2,
                when: true,
            }],
            version: 1,
        }
    }

    #[test]
    fn canonical_text_is_a_fixpoint() {
        let text = canonical_text(&full_plan());
        assert!(text.ends_with("}\n") && !text.ends_with("\n\n"));
        let again: PlanSpec = serde_json::from_str(&text).unwrap();
        assert_eq!(canonical_text(&again), text, "render(parse(render)) moved");
        assert_eq!(is_canonical(&text), Some(true));
    }

    #[test]
    fn a_hand_written_layout_is_valid_but_not_canonical() {
        let compact = r#"{"name":"x","nodes":[{"stage":"s","args":{}}],"edges":[],"version":1}"#;
        assert_eq!(is_canonical(compact), Some(false));
        assert_eq!(is_canonical("not json"), None);
        // Its canonical text is canonical.
        let spec: PlanSpec = serde_json::from_str(compact).unwrap();
        assert_eq!(is_canonical(&canonical_text(&spec)), Some(true));
    }

    #[test]
    fn sniff_tells_the_kinds_apart() {
        let plan = canonical_text(&full_plan());
        assert_eq!(sniff("a/plan.json", plan.as_bytes()), FileKind::PlanSpec);
        assert_eq!(
            sniff("p.json", br#"{"name":"empty","nodes":[]}"#),
            FileKind::PlanSpec
        );
        assert_eq!(sniff("x.star", b"not json at all"), FileKind::Starlark);
        let ui =
            br#"{"last_node_id":2,"nodes":[{"id":1,"type":"KSampler"}],"links":[],"version":0.4}"#;
        assert_eq!(sniff("wf.json", ui), FileKind::ComfyUi);
        let api = br#"{"3":{"class_type":"KSampler","inputs":{"seed":5,"model":["4",0]}},
                      "4":{"class_type":"CheckpointLoaderSimple","inputs":{}}}"#;
        assert_eq!(sniff("prompt.json", api), FileKind::ComfyApi);
        assert_eq!(sniff("o.json", br#"{"a":1}"#), FileKind::OtherJson);
        assert_eq!(sniff("o.json", b"{}"), FileKind::OtherJson);
        assert_eq!(sniff("o.json", b"[1,2]"), FileKind::OtherJson);
        assert_eq!(sniff("o.json", b"{nope"), FileKind::Unknown);
    }

    #[test]
    fn diagnostics_serialize_without_empty_pins() {
        let d = Diagnostic::error("no ComfyUI equivalent")
            .at_node(2)
            .at_field("retry");
        assert_eq!(
            serde_json::to_value(&d).unwrap(),
            serde_json::json!({"severity":"error","node":2,"field":"retry","message":"no ComfyUI equivalent"})
        );
        assert_eq!(
            serde_json::to_value(Diagnostic::warning("w")).unwrap(),
            serde_json::json!({"severity":"warning","message":"w"})
        );
    }

    #[test]
    fn run_requests_refuse_unknown_fields() {
        let ok: RunRequest = serde_json::from_str(r#"{"path":"p.json","sha256":"ab"}"#).unwrap();
        assert!(!ok.dry_run);
        assert!(
            serde_json::from_str::<RunRequest>(
                r#"{"path":"p.json","sha256":"ab","cli":"/bin/sh"}"#
            )
            .is_err()
        );
    }
}
