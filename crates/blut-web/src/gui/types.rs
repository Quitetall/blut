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

/// The largest file the editor reads or writes, and the largest plan text it
/// renders ([`canonical_text_within`]). The editor's routes read a request
/// body of up to twice this plus 64 KiB, because a file sent back as a JSON
/// string grows by at most twice its length; so a file the editor opened can
/// always be saved again.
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
///
/// The text is not bounded: indentation grows with nesting, so a small plan
/// can render to many times its size. Code that renders a plan it was sent
/// uses [`canonical_text_within`].
pub fn canonical_text(spec: &PlanSpec) -> String {
    canonical_text_within(spec, usize::MAX).expect("no text reaches usize::MAX bytes")
}

/// [`canonical_text`], or [`OverBudget`] once the text, its newline
/// included, would pass `budget` bytes. Rendering stops there, so a plan
/// whose text would be huge costs no more than `budget`.
pub fn canonical_text_within(spec: &PlanSpec, budget: usize) -> Result<String, OverBudget> {
    let mut text =
        pretty_within(spec, budget.saturating_sub(1)).map_err(|_| OverBudget { budget })?;
    text.push('\n');
    Ok(text)
}

/// Whether `text` is exactly the canonical text of the plan it parses to.
/// `None` when it is not a PlanSpec. The rendering stops at `text`'s length,
/// so the answer costs no more than the text it is about.
pub fn is_canonical(text: &str) -> Option<bool> {
    let spec: PlanSpec = serde_json::from_str(text).ok()?;
    Some(canonical_text_within(&spec, text.len()).is_ok_and(|canonical| canonical == text))
}

/// A rendering refused because its text would pass its byte budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverBudget {
    /// The budget, in bytes.
    pub budget: usize,
}

impl std::fmt::Display for OverBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the text is over the {}-byte limit", self.budget)
    }
}

impl std::error::Error for OverBudget {}

/// `value` as pretty JSON in serde's layout (what `to_string_pretty`
/// writes), or [`OverBudget`] once the text would pass `budget` bytes. The
/// serializer writes into a buffer that refuses the first write past the
/// budget, so nothing past it is ever held.
pub fn pretty_within<T: Serialize + ?Sized>(
    value: &T,
    budget: usize,
) -> Result<String, OverBudget> {
    let mut sink = Bounded {
        bytes: Vec::new(),
        budget,
        over: false,
    };
    let written = serde_json::to_writer_pretty(&mut sink, value);
    if sink.over {
        return Err(OverBudget { budget });
    }
    // What the editor renders is plain data (string-keyed maps, no
    // non-finite floats from a parse), so serializing cannot fail otherwise;
    // the engine's `canonical_bytes` makes the same assumption.
    written.expect("plain data serializes to JSON");
    Ok(String::from_utf8(sink.bytes).expect("serde_json writes UTF-8"))
}

/// A writer that holds at most `budget` bytes and fails the write that
/// would pass it.
struct Bounded {
    bytes: Vec<u8>,
    budget: usize,
    over: bool,
}

impl std::io::Write for Bounded {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > self.budget - self.bytes.len() {
            self.over = true;
            return Err(std::io::Error::other("over the byte budget"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The most bytes of a parse message an answer carries: half from its start
/// and half from its end ([`bounded`]).
///
/// serde quotes a string it did not expect in full, escaped as Rust's `Debug`
/// writes it (`\u{7f}` for the one byte of U+007F), and the answer escapes
/// that again, so a whole message could be seven times the text it is about.
pub const MAX_MESSAGE_BYTES: usize = 1024;

/// `message` as written, or, when it is over [`MAX_MESSAGE_BYTES`], its
/// first and last `MAX_MESSAGE_BYTES / 2` bytes (on character boundaries)
/// with a note between of how many were left out. The end of serde's message
/// says what was expected and where ("expected a sequence at line 1 column
/// 9"), so it is kept. Nothing past the kept bytes is held while the message
/// is written. Every GUI answer that carries a parse message (of a plan, a
/// file, a request body or a tool's verdict) carries it through this.
pub fn bounded(message: &impl std::fmt::Display) -> String {
    bounded_to(message, MAX_MESSAGE_BYTES)
}

/// [`bounded`], keeping at most `max` bytes of `message` instead of
/// [`MAX_MESSAGE_BYTES`].
pub fn bounded_to(message: &impl std::fmt::Display, max: usize) -> String {
    let mut kept = Kept {
        half: max / 2,
        head: String::new(),
        head_closed: false,
        tail: std::collections::VecDeque::new(),
        total: 0,
    };
    std::fmt::write(&mut kept, format_args!("{message}")).expect("Kept never refuses a write");
    let mut tail = Vec::from(kept.tail);
    // The tail was cut by bytes: start it on a character boundary.
    let start = tail
        .iter()
        .position(|&b| (b as i8) >= -0x40)
        .unwrap_or(tail.len());
    tail.drain(..start);
    let tail = String::from_utf8(tail).expect("a UTF-8 message, cut on a boundary");
    let left_out = kept.total - kept.head.len() - tail.len();
    let mut text = kept.head;
    if left_out > 0 {
        text.push_str(&format!(" [... {left_out} bytes left out ...] "));
    }
    text.push_str(&tail);
    text
}

/// What [`bounded_to`] keeps of a message as it is written.
struct Kept {
    /// How many bytes each end keeps.
    half: usize,
    /// Its first bytes, up to `half`.
    head: String,
    /// Set once a byte did not fit in `head`: every later byte goes to the
    /// tail, so `head` is the message's start.
    head_closed: bool,
    /// Its last bytes, up to `half`.
    tail: std::collections::VecDeque<u8>,
    /// Every byte written.
    total: usize,
}

impl std::fmt::Write for Kept {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.total += s.len();
        let mut rest = s;
        if !self.head_closed {
            let mut end = (self.half - self.head.len()).min(rest.len());
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            self.head.push_str(&rest[..end]);
            rest = &rest[end..];
            self.head_closed = !rest.is_empty();
        }
        // Only the last `half` bytes of this piece can be kept: a piece is
        // often the whole message, as large as the text it quotes.
        let keep = rest.len().saturating_sub(self.half);
        self.tail.extend(&rest.as_bytes()[keep..]);
        let excess = self.tail.len().saturating_sub(self.half);
        self.tail.drain(..excess);
        Ok(())
    }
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
    fn a_short_message_is_kept_whole_and_a_long_one_cut_on_character_boundaries() {
        assert_eq!(bounded(&"short"), "short");
        let exact = "x".repeat(MAX_MESSAGE_BYTES);
        assert_eq!(bounded(&exact), exact);
        // Two-byte characters, the cut falling inside one at each end.
        let long = format!("a{}b", "é".repeat(MAX_MESSAGE_BYTES));
        let cut = bounded(&long);
        let (head, rest) = cut.split_once(" [... ").unwrap();
        let (note, tail) = rest.split_once(" ...] ").unwrap();
        assert_eq!(head, format!("a{}", "é".repeat(255)));
        assert_eq!(tail, format!("{}b", "é".repeat(255)));
        let left_out: usize = note
            .strip_suffix(" bytes left out")
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(head.len() + left_out + tail.len(), long.len());
        // Another size keeps that many.
        let cut = bounded_to(&"x".repeat(100), 10);
        assert_eq!(cut, "xxxxx [... 90 bytes left out ...] xxxxx");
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
    fn a_rendering_within_its_budget_is_the_whole_text_and_one_past_it_is_refused() {
        let text = canonical_text(&full_plan());
        let n = text.len();
        assert_eq!(
            canonical_text_within(&full_plan(), n).as_deref(),
            Ok(&*text)
        );
        assert_eq!(
            canonical_text_within(&full_plan(), n - 1),
            Err(OverBudget { budget: n - 1 })
        );
        let value = serde_json::json!({"a": [1, {"b": null}], "c": "\"q\"\n"});
        let pretty = serde_json::to_string_pretty(&value).unwrap();
        assert_eq!(pretty_within(&value, pretty.len()).as_deref(), Ok(&*pretty));
        assert!(pretty_within(&value, pretty.len() - 1).is_err());
        assert!(pretty_within(&value, 0).is_err());
    }

    /// Indentation grows with depth: 120 nested arrays are 241 bytes of
    /// compact JSON and about 29 KB of pretty JSON. The budget stops the
    /// rendering instead of paying for it.
    #[test]
    fn a_deeply_nested_value_is_refused_at_its_budget() {
        let compact = format!("{}{}", "[".repeat(120), "]".repeat(120));
        let value: serde_json::Value = serde_json::from_str(&compact).unwrap();
        let pretty = serde_json::to_string_pretty(&value).unwrap();
        assert!(pretty.len() > 100 * compact.len(), "{}", pretty.len());
        assert_eq!(
            pretty_within(&value, 4 * compact.len()),
            Err(OverBudget {
                budget: 4 * compact.len()
            })
        );
        // A plan whose canonical text is past the budget is not canonical,
        // and finding that out stops at the text's own length.
        let text =
            format!("{{\"name\":\"deep\",\"nodes\":[{{\"stage\":\"s\",\"args\":{compact}}}]}}");
        assert_eq!(is_canonical(&text), Some(false));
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
