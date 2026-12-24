// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! ComfyUI workflows to and from PlanSpecs (docs/GUI.md §5). Nothing here
//! does I/O: the routes and `blut-web comfy` read the files and hand over
//! their bytes.
//!
//! A ComfyUI prompt is one BLUT node, [`COMFY_STAGE`], whose `prompt`
//! argument is the API-format prompt (Q8: never one BLUT node per ComfyUI
//! node). [`import`] makes that one-node plan from a workflow in either
//! format; [`export`] gives the prompt back, or refuses with one
//! [`Diagnostic`] per thing a prompt cannot express, all at once.
//!
//! The UI format (what the ComfyUI editor saves: `nodes` and `links`, links
//! as arrays in version 0.4 and as objects in version 1) is converted to the
//! API format (what `POST /prompt` takes) as the editor does when it queues a
//! prompt:
//!
//! - **Widget values.** A node's `widgets_values` are named by the inputs
//!   that carry a `widget.name` (newer editors list every widget there), or
//!   else by a saved `/object_info` ([`ObjectInfo`]). The editor saves a
//!   `control_after_generate` value (`fixed`, `randomize`, …) after a seed and
//!   an upload value after an upload widget; those are skipped. A linked input
//!   replaces the widget value of the same name.
//! - **UI-only nodes.** A `Reroute` is followed to the node that feeds it, a
//!   `PrimitiveNode`'s value is written into each input it feeds, `Note` and
//!   `MarkdownNote` are dropped, and a muted node (mode 2) is dropped with a
//!   warning, together with every input it fed (ComfyUI drops those too).
//! - **Refused, naming the node:** widget values that cannot be named, a
//!   bypassed node (mode 4), a subgraph and a group node.
//!
//! **Size.** A prompt is at most [`MAX_PROMPT_BYTES`] as compact JSON, and
//! that is enforced while it is built, not after: each value is measured
//! before it is copied into the prompt, by counting the bytes its JSON would
//! have without writing them. A primitive's value fed to thousands of inputs
//! is refused at the limit, never copied thousands of times first. A prompt
//! is measured before its nodes are checked, so one over the limit makes no
//! message per node. The text an answer carries (an import's canonical
//! text, an export's pretty prompt) is rendered through a byte budget of
//! [`MAX_FILE_BYTES`], a file the editor can save, and refused past it:
//! indentation grows with nesting, so a prompt under the limit as compact
//! JSON can be a hundred times it as pretty text. A name from the file (a
//! node's class or id, an input's name) is quoted, escaped and cut to
//! [`NAME_BYTES`] of escaped text in a message, so messages do not copy it
//! once per problem, and a character that escapes long (`\u{e0001}`)
//! cannot make the cut text grow.
//! And a refusal, or a list of warnings, keeps its first [`MAX_DIAGNOSTICS`]
//! and counts the rest ([`Diagnostics`]): a file of many small faults (a
//! node with a hundred thousand bad inputs) makes a bounded list.
//!
//! **Time** goes with the size of the files, however they are shaped: each
//! link is followed through its reroutes once, whatever number of inputs it
//! feeds, and a saved `/object_info`'s names are looked up by hash, once per
//! class, never by a scan per input, per node or per name.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io;

use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use serde::Serialize;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

use super::client::ServerUrl;
use crate::gui::types::{
    COMFY_STAGE, ComfyFormat, ComfyPromptArgs, Diagnostic, Exported, FileKind, Imported,
    MAX_FILE_BYTES, Severity, canonical_text_within, pretty_within, sniff_value,
};

/// The largest prompt, as compact JSON, that an import accepts. The prompt
/// reaches `blut-web comfy run` as one command-line argument, and Linux caps
/// one argument at 128 KiB (docs/GUI.md §7, Q7).
pub const MAX_PROMPT_BYTES: usize = 120 * 1024;

/// The server an imported plan delegates to unless told otherwise.
pub const DEFAULT_SERVER: &str = "http://127.0.0.1:8188";

/// Seconds an imported plan waits for its prompt (the `comfy` cookbook's
/// default for `timeout`).
pub const DEFAULT_TIMEOUT: u64 = 3600;

/// The values the editor saves after a widget with `control_after_generate`.
const CONTROL_VALUES: &[&str] = &["fixed", "increment", "decrement", "randomize"];
/// Node classes that only annotate the canvas.
const NOTE_CLASSES: &[&str] = &["Note", "MarkdownNote"];
const REROUTE: &str = "Reroute";
const PRIMITIVE: &str = "PrimitiveNode";
/// LiteGraph's "never": the node is muted.
const MODE_MUTED: u64 = 2;
/// ComfyUI's bypass: the node passes its inputs through.
const MODE_BYPASS: u64 = 4;
/// The arguments of a [`COMFY_STAGE`] node.
const PROMPT_ARGS: &[&str] = &["prompt", "server", "timeout"];

/// The most diagnostics of one kind (the problems of a refusal, or the
/// warnings of an import) that are kept; the rest are counted.
pub const MAX_DIAGNOSTICS: usize = 100;

/// The most bytes of a name from the file that a message holds, escaped.
pub const NAME_BYTES: usize = 80;

/// The diagnostics of one kind that an import or an export makes: the
/// first [`MAX_DIAGNOSTICS`], and a count of the rest. A file can hold a
/// fault for every few bytes of it, and each message is longer than the
/// bytes that caused it, so a list of them all could be many times the
/// file; this one is bounded whatever the file holds.
///
/// It derefs to the diagnostics kept. [`Diagnostics::total`] counts them
/// all, and [`Diagnostics::into_vec`] gives what is shown: those kept and,
/// when there were more, one more that says how many.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostics {
    severity: Severity,
    kept: Vec<Diagnostic>,
    more: usize,
}

impl Diagnostics {
    /// An empty list of errors.
    pub fn errors() -> Self {
        Self {
            severity: Severity::Error,
            kept: Vec::new(),
            more: 0,
        }
    }

    /// An empty list of warnings.
    pub fn warnings() -> Self {
        Self {
            severity: Severity::Warning,
            ..Self::errors()
        }
    }

    /// Add `d`: kept while fewer than [`MAX_DIAGNOSTICS`] are, else counted.
    pub fn push(&mut self, d: Diagnostic) {
        if self.kept.len() < MAX_DIAGNOSTICS {
            self.kept.push(d);
        } else {
            self.more += 1;
        }
    }

    /// How many there were, kept or not.
    pub fn total(&self) -> usize {
        self.kept.len() + self.more
    }

    /// Whether there were none.
    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }

    /// How many were counted and not kept.
    pub fn omitted(&self) -> usize {
        self.more
    }

    /// The diagnostics kept and, when some were not, one more saying how
    /// many: what a refusal or an import shows.
    pub fn into_vec(self) -> Vec<Diagnostic> {
        let mut list = self.kept;
        if self.more > 0 {
            let (noun, plural) = match self.severity {
                Severity::Error => ("problem", "problems"),
                Severity::Warning => ("warning", "warnings"),
            };
            let message = format!(
                "and {} more {}, not listed: only the first {MAX_DIAGNOSTICS} are",
                self.more,
                if self.more == 1 { noun } else { plural }
            );
            list.push(Diagnostic {
                severity: self.severity,
                ..Diagnostic::error(message)
            });
        }
        list
    }
}

impl std::ops::Deref for Diagnostics {
    type Target = [Diagnostic];

    fn deref(&self) -> &[Diagnostic] {
        &self.kept
    }
}

impl From<Diagnostic> for Diagnostics {
    /// A list of one, of `d`'s kind.
    fn from(d: Diagnostic) -> Self {
        Self {
            severity: d.severity,
            kept: vec![d],
            more: 0,
        }
    }
}

/// `text`, a name from the file, quoted and escaped as `{:?}` writes it,
/// and cut after at most [`NAME_BYTES`] of escaped text, with `…` where it
/// was cut. The bound is on the escaped bytes, so a character that escapes
/// long (`\u{e0001}`, nine bytes for its four) cannot make the cut text
/// grow, and only the part kept is escaped. One long name named in many
/// messages is not copied whole into each.
fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(NAME_BYTES + 8);
    out.push('"');
    for c in text.chars() {
        let before = out.len();
        // `{:?}` of a string escapes as `char::escape_debug` does, except
        // that it leaves a single quote as it is.
        if c == '\'' {
            out.push(c);
        } else {
            out.extend(c.escape_debug());
        }
        if out.len() - 1 > NAME_BYTES {
            out.truncate(before);
            out.push('…');
            break;
        }
    }
    out.push('"');
    out
}

/// Whether `name` is a plain base name, one that names a single file here
/// and on Windows alike: at most 255 bytes, free of `/`, `\` and every
/// [refused character](is_refused_in_a_name), such as a text-direction
/// override that makes `invoice\u{202e}fdp.exe` look like `invoiceexe.pdf`,
/// not starting with one of the [invisible characters a name
/// keeps](is_kept_invisible) (a joiner or selector there joins or selects
/// nothing), and with rules for its ends, held by what shows of it (its
/// [`look_alike_key`], the name without those invisible characters, with
/// each [blank](is_blank) as a space), so an invisible character cannot hide
/// an end: what shows is not empty, does not start with `-` (a file name
/// read as an option), does not start or end with a blank (`a.png ` and
/// `a.png \u{fe0f}` would sit beside `a.png` looking the same), does not end
/// with `.` (which also refuses `.` and `..`; Windows drops a trailing dot,
/// so `x.exe.` would be written as `x.exe`), and is not a name Windows reads
/// as a device (`NUL`, `con.txt`, `COM1`). On Windows a plain name has no
/// `:` either: there `C:x` is a path on drive C, outside any folder it is
/// joined to, and `a.png:x` a hidden stream of `a.png`. Elsewhere a `:` is
/// plain, and ComfyUI names the nodes inside a group node with one (`12:3`).
/// Node ids name output folders and the server names output files, so both
/// must be plain names.
///
/// A plain name can still look like another name. Letters and punctuation of
/// other scripts can look like Latin ones (a Cyrillic `\u{435}` for `e`, the
/// one-dot leader `\u{2024}` for `.`, so `invoice\u{2024}pdf` seems to end in
/// `.pdf` and has no extension at all), an accented letter can be written
/// composed or decomposed, and a joiner or a variation selector can sit
/// inside a name where it changes nothing. What a plain name cannot do is
/// reorder its own text, as an override does, hold a character that only
/// hides, or show a blank at either end. And two outputs of one node cannot
/// differ only in the joiners and selectors or in which blank they use:
/// `comfy run` compares their [`look_alike_key`]s.
pub fn is_plain_name(name: &str) -> bool {
    is_plain_name_on(name, cfg!(windows))
}

/// [`is_plain_name`] as it is on Windows (`windows`) or elsewhere, so each
/// can be tested on the other.
fn is_plain_name_on(name: &str, windows: bool) -> bool {
    if name.len() > 255
        || name.starts_with(is_kept_invisible)
        || name
            .chars()
            .any(|c| c == '/' || c == '\\' || (windows && c == ':') || is_refused_in_a_name(c))
    {
        return false;
    }
    // The rules for the ends, held by what shows, hold for the name too:
    // what shows keeps every character of it but the invisible ones it
    // keeps, and maps a blank only to a space.
    let shown = look_alike_key(name);
    !shown.is_empty()
        && !shown.starts_with(['-', ' '])
        && !shown.ends_with([' ', '.'])
        && !is_device_name(&shown)
}

/// Whether `c` draws as blank space: whitespace (`char::is_whitespace`, from
/// the space and the no-break space to the ideographic space), the Braille
/// blank (U+2800) and the musical null notehead (U+1D159). The last two are
/// neither whitespace nor default-ignorable, so no other rule here takes
/// them; text needs them (Braille's word space, music), so a [plain
/// name](is_plain_name) keeps them inside it, like a space, and refuses them
/// at either end.
pub fn is_blank(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{2800}' | '\u{1D159}')
}

/// Whether Windows reads `name` as a device, not a file: `CON`, `PRN`,
/// `AUX`, `NUL`, `COM0` to `COM9` and `LPT0` to `LPT9` (and `COM` or `LPT`
/// with a superscript 1, 2 or 3), `CONIN$` and `CONOUT$`, in any case, with
/// spaces after it or not, and alone or before a `.` or `:` (`nul.txt`,
/// `CON.tar.gz`). A file written under such a name goes to the device (`CON`
/// is the console). They are refused on every system: ComfyUI never makes
/// one (its outputs end in a counter and an extension), and a folder of
/// outputs can be copied anywhere.
fn is_device_name(name: &str) -> bool {
    let stem = name
        .split(['.', ':'])
        .next()
        .unwrap_or(name)
        .trim_end_matches(' ');
    let numbered = |device: &str| {
        // `get` is `None` unless 3 is a character boundary, so the slice
        // after it is one too.
        stem.get(..3)
            .is_some_and(|head| head.eq_ignore_ascii_case(device))
            && matches!(
                &stem[3..],
                "0" | "1"
                    | "2"
                    | "3"
                    | "4"
                    | "5"
                    | "6"
                    | "7"
                    | "8"
                    | "9"
                    | "\u{b9}"
                    | "\u{b2}"
                    | "\u{b3}"
            )
    };
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
        || numbered("COM")
        || numbered("LPT")
}

/// Whether `c` is one of the invisible characters a [plain
/// name](is_plain_name) keeps because ordinary text needs them: the
/// zero-width non-joiner and joiner (U+200C, U+200D), the variation
/// selectors (U+FE00–U+FE0F, U+E0100–U+E01EF), the Mongolian free variation
/// selectors and vowel separator (U+180B–U+180F) and the combining grapheme
/// joiner (U+034F). Every other default-ignorable character is
/// [refused](is_refused_in_a_name).
pub fn is_kept_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{034F}'
            | '\u{180B}'..='\u{180F}'
            | '\u{200C}'..='\u{200D}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

/// `name` as a reader sees it, near enough to tell two names apart: without
/// the [invisible characters it keeps](is_kept_invisible), and with each
/// [blank](is_blank) as a space. Two plain names with one key differ only
/// where nothing shows (`a.png` and `a\u{fe0f}.png`) or in which blank they
/// use (`a b.png`, `a\u{a0}b.png` and `a\u{2800}b.png`), so `comfy run`
/// refuses two outputs of one node with one key, and [`is_plain_name`]
/// holds the rules for a name's ends by it. It is not Unicode's confusable
/// skeleton (UTS #39): letters of two scripts that look alike, and an accent
/// composed and decomposed, give two keys.
pub fn look_alike_key(name: &str) -> String {
    name.chars()
        .filter(|&c| !is_kept_invisible(c))
        .map(|c| if is_blank(c) { ' ' } else { c })
        .collect()
}

/// Whether `c` is refused in a [plain name](is_plain_name):
///
/// - a control character, or a line or paragraph separator;
/// - a character that reorders the text around it: the bidirectional marks,
///   embeddings, overrides and isolates (U+061C, U+200E, U+200F,
///   U+202A–U+202E, U+2066–U+2069);
/// - an invisible character that no script's spelling needs: Unicode's
///   default-ignorable code points (the zero-width space, the word joiner
///   and the invisible operators, the soft hyphen, the Hangul and Khmer
///   fillers, the deprecated format characters, the tag characters, the
///   byte-order mark, and those not yet assigned), and the interlinear
///   annotation marks.
///
/// Every [unsafe character](super::cli::is_unsafe) is refused but two, the
/// zero-width non-joiner and joiner. They and the other default-ignorable
/// joiners and selectors that ordinary text needs are allowed
/// ([`is_kept_invisible`]): the zero-width non-joiner and joiner (Persian and
/// Indic spelling, emoji sequences such as the astronaut U+1F469 U+200D
/// U+1F680), the variation selectors (emoji and ideographic variants), the
/// Mongolian free variation selectors and vowel separator and the combining
/// grapheme joiner. ComfyUI names an output after the prefix a person typed,
/// so such a name is a person's text; where it is printed here it is escaped
/// like all text from the server.
pub fn is_refused_in_a_name(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{061C}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{200B}'
                | '\u{200E}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{3164}'
                | '\u{FEFF}'
                | '\u{FFA0}'
                | '\u{FFF0}'..='\u{FFFB}'
                | '\u{1BCA0}'..='\u{1BCA3}'
                | '\u{1D173}'..='\u{1D17A}'
                | '\u{E0000}'..='\u{E00FF}'
                | '\u{E01F0}'..='\u{E0FFF}'
        )
}

// ── import ──────────────────────────────────────────────────────────

/// The one-node PlanSpec that delegates the ComfyUI workflow in `bytes` (the
/// file `path`, UI or API format) to `server` (default [`DEFAULT_SERVER`]).
/// `info` names the widget values of a UI-format workflow that does not name
/// them itself. Every problem is reported at once, the first
/// [`MAX_DIAGNOSTICS`] of them with a count of the rest.
pub fn import(
    path: &str,
    bytes: &[u8],
    info: Option<&ObjectInfo>,
    server: Option<&str>,
) -> Result<Imported, Diagnostics> {
    let server = ServerUrl::parse(server.unwrap_or(DEFAULT_SERVER))
        .map_err(|why| Diagnostic::error(why).at_field("server"))?;
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|e| Diagnostic::error(format!("the file is not JSON: {e}")))?;
    // The file is parsed once: its kind is read from the parsed value.
    let (source_format, prompt, warnings) = match sniff_value(path, &value) {
        FileKind::ComfyUi => {
            let (prompt, warnings) = ui_to_api(&value, info)?;
            (ComfyFormat::Ui, prompt, warnings)
        }
        // Taken as it is: the parsed file becomes the prompt, uncopied.
        FileKind::ComfyApi => {
            let prompt = match value {
                Value::Object(nodes) => nodes,
                _ => Map::new(),
            };
            (ComfyFormat::Api, prompt, Diagnostics::warnings())
        }
        FileKind::PlanSpec => {
            return Err(Diagnostic::error(
                "this file is a PlanSpec already: open it in the editor, or export it",
            )
            .into());
        }
        _ => {
            return Err(Diagnostic::error(
                "not a ComfyUI workflow: expected the UI format (`nodes` and `links`) or the \
                 API format (an object of nodes, each with a `class_type`)",
            )
            .into());
        }
    };
    let prompt = Value::Object(prompt);
    // Measured first, by counting bytes without writing them, and refused
    // before anything else is made from it: `check_prompt` makes a message
    // for every bad node and input, and a file many times over the limit
    // holds many. (The count can pass the file's size: `1e9` is written back
    // as `1000000000.0`.)
    let size = compact_len(&prompt, usize::MAX).unwrap_or(usize::MAX);
    if size > MAX_PROMPT_BYTES {
        return Err(too_big(Some(size)).into());
    }
    let mut errors = Diagnostics::errors();
    check_prompt(&prompt, &mut |problem| errors.push(problem.in_workflow()));
    if !errors.is_empty() {
        return Err(errors);
    }
    let args = ComfyPromptArgs {
        server: server.to_string(),
        prompt,
        timeout: DEFAULT_TIMEOUT,
    };
    let args = serde_json::to_value(&args).expect("the comfy.prompt arguments serialize");
    let spec = PlanSpec {
        name: plan_name(path),
        nodes: vec![SpecNode::new(COMFY_STAGE, args)],
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    };
    // Rendered through a budget: the prompt is at most `MAX_PROMPT_BYTES` as
    // compact JSON, but indentation grows with nesting, and 120 KiB of nested
    // arrays is some 15 MB of pretty text. A text over the limit of a file
    // could not be saved, so it is refused, never rendered whole.
    let text = canonical_text_within(&spec, MAX_FILE_BYTES).map_err(|_| {
        Diagnostic::error(format!(
            "the plan's canonical text is over the {MAX_FILE_BYTES}-byte limit of a file, so it \
             could not be saved: the prompt nests too deep"
        ))
    })?;
    Ok(Imported {
        source_format,
        spec,
        text,
        warnings: warnings.into_vec(),
    })
}

/// The plan's name: the file's name without its directory and `.json`.
fn plan_name(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = file.strip_suffix(".json").unwrap_or(file);
    if stem.is_empty() {
        "comfy".to_string()
    } else {
        stem.to_string()
    }
}

/// The refusal of a prompt over [`MAX_PROMPT_BYTES`], with its size when it
/// was measured to the end.
fn too_big(size: Option<usize>) -> Diagnostic {
    let size = match size {
        Some(size) => format!("{size} bytes, over"),
        None => "over".to_string(),
    };
    Diagnostic::error(format!(
        "the prompt is {size} the {MAX_PROMPT_BYTES}-byte limit (as compact JSON): it reaches \
         the ComfyUI client as one command-line argument, and Linux caps one at 128 KiB \
         (docs/GUI.md §7, Q7)"
    ))
}

/// Counts the bytes written to it and fails once they pass `limit`, so a
/// value is measured without building its text, and no further than needed.
pub(super) struct Counter {
    written: usize,
    limit: usize,
}

impl Counter {
    /// A counter that fails past `limit` bytes.
    pub(super) fn new(limit: usize) -> Self {
        Self { written: 0, limit }
    }
}

impl io::Write for Counter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.written = self.written.saturating_add(buf.len());
        if self.written > self.limit {
            return Err(io::Error::other("over the limit"));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The size of `value` as compact JSON, or `None` when that is over `limit`.
fn compact_len<T: Serialize + ?Sized>(value: &T, limit: usize) -> Option<usize> {
    let mut counter = Counter::new(limit);
    serde_json::to_writer(&mut counter, value).ok()?;
    Some(counter.written)
}

/// What is left of [`MAX_PROMPT_BYTES`] while a UI-format workflow is
/// converted. Each part of the prompt (a node id, a class, a title, an input
/// name or value) is taken from it before the part is copied. The parts'
/// sizes add up to less than the prompt's, so a workflow is refused here only
/// when its prompt would be refused anyway.
struct Budget {
    left: usize,
    /// Spent: nothing more is copied.
    over: bool,
}

impl Budget {
    fn new() -> Self {
        Self {
            left: MAX_PROMPT_BYTES,
            over: false,
        }
    }

    /// Take `bytes`. False, then and from then on, once they do not fit.
    fn take(&mut self, bytes: usize) -> bool {
        match self.left.checked_sub(bytes) {
            Some(left) if !self.over => {
                self.left = left;
                true
            }
            _ => {
                self.over = true;
                false
            }
        }
    }

    /// Take the compact JSON size of `value`, measured no further than what
    /// is left.
    fn take_json<T: Serialize + ?Sized>(&mut self, value: &T) -> bool {
        if self.over {
            return false;
        }
        match compact_len(value, self.left) {
            Some(size) => self.take(size),
            None => {
                self.over = true;
                false
            }
        }
    }
}

// ── export ──────────────────────────────────────────────────────────

/// The API-format prompt of `spec`, which must be exactly one
/// [`COMFY_STAGE`] node with no BLUT knob set; otherwise one diagnostic per
/// thing a prompt cannot express (the first [`MAX_DIAGNOSTICS`], with a
/// count of the rest).
pub fn export(spec: &PlanSpec) -> Result<Exported, Diagnostics> {
    let mut errors = Diagnostics::errors();

    // The plan: any field beyond one node is something ComfyUI cannot hold.
    // Every field is named, with no `..`, so a field added to PlanSpec later
    // does not compile here until it is refused by name too: none is dropped.
    // Read from the typed plan: a `Value` copy of it would be many times the
    // body that sent it, which may be a file and more.
    let PlanSpec {
        name: _,
        nodes,
        edges,
        expansions,
        condition_gates,
        version: _,
    } = spec;
    for (field, count) in [
        ("edges", edges.len()),
        ("expansions", expansions.len()),
        ("condition_gates", condition_gates.len()),
    ] {
        if count > 0 {
            errors.push(
                Diagnostic::error(format!(
                    "`{field}` is not empty ({count}); a single ComfyUI prompt has none"
                ))
                .at_field(field),
            );
        }
    }
    match nodes.len() {
        1 => {}
        0 => errors.push(
            Diagnostic::error(format!(
                "the plan has no node; a ComfyUI prompt is exactly one {COMFY_STAGE} node"
            ))
            .at_field("nodes"),
        ),
        n => errors.push(
            Diagnostic::error(format!(
                "the plan has {n} nodes; ComfyUI runs one prompt, which is exactly one \
                 {COMFY_STAGE} node"
            ))
            .at_field("nodes"),
        ),
    }

    let mut prompt = None;
    for (i, node) in nodes.iter().enumerate() {
        let at = i as u64;
        // The knobs, named the same way: every field beyond the stage and its
        // arguments is a knob, refused when it is set.
        let SpecNode {
            stage,
            args,
            retry,
            timeout,
            priority,
            pure,
            needs,
            launch,
            cache,
        } = node;
        if stage != COMFY_STAGE {
            errors.push(
                Diagnostic::error(format!(
                    "node {i} is stage {}, not {COMFY_STAGE}; ComfyUI cannot run it",
                    quoted(stage)
                ))
                .at_node(at)
                .at_field("stage"),
            );
            continue;
        }
        for (field, set) in [
            ("retry", retry.is_some()),
            ("timeout", timeout.is_some()),
            ("priority", priority.is_some()),
            ("pure", *pure),
            ("needs", needs.is_some()),
            ("launch", launch.is_some()),
            ("cache", cache.is_some()),
        ] {
            if set {
                errors.push(
                    Diagnostic::error(format!(
                        "node {i} sets `{field}`, which ComfyUI has no equivalent for; remove \
                         it to export (nothing is dropped silently)"
                    ))
                    .at_node(at)
                    .at_field(field),
                );
            }
        }
        if let Some(found) = prompt_arg(args, at, &mut errors) {
            // Measured before it is checked, as on import: a prompt over the
            // limit could not run (it travels as one argument), and checking
            // it would make a message per bad node and input.
            let size = compact_len(found, usize::MAX).unwrap_or(usize::MAX);
            if size > MAX_PROMPT_BYTES {
                errors.push(too_big(Some(size)).at_node(at).at_field("args.prompt"));
            } else {
                check_prompt(found, &mut |problem| errors.push(problem.in_plan(at)));
                prompt = Some((at, found));
            }
        }
    }
    match prompt {
        Some((at, prompt)) if errors.is_empty() => {
            // Rendered through a budget, as on import: indentation grows with
            // nesting, so a prompt under `MAX_PROMPT_BYTES` can be a hundred
            // times that as pretty text. The text, its newline included, is at
            // most a file the editor can save.
            match pretty_within(prompt, MAX_FILE_BYTES - 1) {
                Ok(mut text) => {
                    text.push('\n');
                    Ok(Exported {
                        prompt: prompt.clone(),
                        text,
                    })
                }
                Err(_) => Err(Diagnostic::error(format!(
                    "the prompt as pretty JSON is over the {MAX_FILE_BYTES}-byte limit of a \
                     file, so it could not be saved: it nests too deep"
                ))
                .at_node(at)
                .at_field("args.prompt")
                .into()),
            }
        }
        _ => Err(errors),
    }
}

/// The `prompt` argument of the `args` of [`COMFY_STAGE`] node `at`, when
/// they are in order; otherwise each problem with them goes to `errors`.
fn prompt_arg<'a>(args: &'a Value, at: u64, errors: &mut Diagnostics) -> Option<&'a Value> {
    let Some(object) = args.as_object() else {
        errors.push(
            Diagnostic::error(format!(
                "the arguments are not an object holding `prompt`: {}",
                short(args)
            ))
            .at_node(at)
            .at_field("args"),
        );
        return None;
    };
    let mut fine = true;
    for k in object.keys().filter(|k| !PROMPT_ARGS.contains(&k.as_str())) {
        fine = false;
        errors.push(
            Diagnostic::error(format!(
                "{} is not an argument of {COMFY_STAGE} ({}); remove it to export",
                quoted(k),
                PROMPT_ARGS.join(", ")
            ))
            .at_node(at)
            .at_field(format!("args.{k}")),
        );
    }
    let prompt = object.get("prompt");
    if prompt.is_none() {
        fine = false;
        errors.push(
            Diagnostic::error(format!("{COMFY_STAGE} needs its `prompt` argument"))
                .at_node(at)
                .at_field("args.prompt"),
        );
    }
    prompt.filter(|_| fine)
}

/// `value` as compact JSON, cut short for a message.
fn short(value: &Value) -> String {
    let text = serde_json::to_string(value).unwrap_or_default();
    match text.char_indices().nth(80) {
        Some((cut, _)) => format!("{}…", &text[..cut]),
        None => text,
    }
}

// ── the API format ──────────────────────────────────────────────────

/// One problem with an API-format prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Problem<'a> {
    /// The prompt's node id, when the problem is in one node: borrowed, and
    /// [`quoted`] (cut short) only where a message names it.
    node: Option<&'a str>,
    /// The field inside that node, such as `inputs.seed`.
    field: Option<String>,
    message: String,
}

impl Problem<'_> {
    /// As a diagnostic about an imported workflow: pinned to the ComfyUI
    /// node's id when it is a number.
    fn in_workflow(self) -> Diagnostic {
        let mut d = Diagnostic::error(match self.node {
            Some(id) => format!("ComfyUI node {}: {}", quoted(id), self.message),
            None => self.message,
        });
        if let Some(id) = self.node.and_then(|id| id.parse::<u64>().ok()) {
            d = d.at_node(id);
        }
        if let Some(field) = self.field {
            d = d.at_field(field);
        }
        d
    }

    /// As a diagnostic about the `prompt` argument of plan node `index`.
    fn in_plan(self, index: u64) -> Diagnostic {
        let message = match self.node {
            Some(id) => format!("prompt node {}: {}", quoted(id), self.message),
            None => format!("the prompt: {}", self.message),
        };
        let field = match &self.field {
            Some(field) => format!("args.prompt.{field}"),
            None => "args.prompt".to_string(),
        };
        Diagnostic::error(message).at_node(index).at_field(field)
    }
}

/// Whether `value` is how a prompt writes a link: `["node id", slot]`.
fn is_link(value: &Value) -> bool {
    matches!(value.as_array().map(Vec::as_slice), Some([Value::String(_), slot]) if slot.is_u64())
}

/// Everything wrong with an API-format prompt's shape, each problem handed
/// to `report`: it must be an object of nodes, each with a plain-name id, a
/// `class_type` and an object of `inputs`, whose links name nodes of the
/// prompt. The values themselves are ComfyUI's to judge.
///
/// Its problems grow with the prompt, so it is given only a prompt within
/// [`MAX_PROMPT_BYTES`]: [`import`] and [`export`] measure first, and hand
/// the problems on to a [`Diagnostics`], which keeps a bounded number.
fn check_prompt<'a>(prompt: &'a Value, report: &mut dyn FnMut(Problem<'a>)) {
    // The node id is borrowed, not copied into each problem: a node with a
    // long id and many inputs would otherwise copy the id into every one.
    let problem = |node: Option<&'a str>, field: Option<&str>, message: String| Problem {
        node,
        field: field.map(str::to_string),
        message,
    };
    let Some(nodes) = prompt.as_object() else {
        report(problem(
            None,
            None,
            format!(
                "an API-format prompt is an object of node id to node, not {}",
                short(prompt)
            ),
        ));
        return;
    };
    if nodes.is_empty() {
        report(problem(None, None, "the prompt has no node".to_string()));
        return;
    }
    for (id, node) in nodes {
        if !is_plain_name(id) {
            report(problem(
                Some(id),
                None,
                "the node id is not a plain name (no `/`, `\\`, `..`, leading `-`, blank at \
                 either end, trailing `.`, Windows device name, `:` on Windows, control \
                 character, text-direction character or invisible character, and no joiner or \
                 selector first or hiding an end): it names the folder the node's outputs are \
                 fetched into"
                    .to_string(),
            ));
        }
        let Some(node) = node.as_object() else {
            report(problem(
                Some(id),
                None,
                format!("a node is an object, not {}", short(node)),
            ));
            continue;
        };
        match node.get("class_type") {
            Some(Value::String(class)) if !class.is_empty() => {}
            _ => report(problem(
                Some(id),
                Some("class_type"),
                "the node has no `class_type`".to_string(),
            )),
        }
        let Some(inputs) = node.get("inputs").and_then(Value::as_object) else {
            report(problem(
                Some(id),
                Some("inputs"),
                "the node has no object of `inputs`".to_string(),
            ));
            continue;
        };
        for (name, value) in inputs {
            if is_link(value) {
                let from = value[0].as_str().unwrap_or_default();
                if !nodes.contains_key(from) {
                    report(problem(
                        Some(id),
                        Some(&format!("inputs.{name}")),
                        format!(
                            "the input links to node {}, which is not in the prompt",
                            quoted(from)
                        ),
                    ));
                }
            }
        }
    }
}

// ── /object_info ────────────────────────────────────────────────────

/// A saved `/object_info` (`blut-web comfy object-info`): a ComfyUI server's
/// node definitions, as far as naming widget values needs them. Each class
/// keeps the order of its widgets, from `input_order` when the server gives
/// one and else from the order of the file's own keys.
#[derive(Debug, Clone, Default)]
pub struct ObjectInfo {
    classes: HashMap<String, ClassInfo>,
}

#[derive(Debug, Clone, Default)]
struct ClassInfo {
    display_name: Option<String>,
    widgets: Vec<Widget>,
    /// The widgets' names, made once per class: a workflow may hold many
    /// nodes of a class with many widgets, and each node looks names up.
    names: HashSet<String>,
}

/// One widget of a node, in the order its value is saved.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Widget {
    name: String,
    after: After,
}

/// A value the editor saves after a widget's own, that is not an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum After {
    Nothing,
    /// `control_after_generate`: `fixed`, `increment`, `decrement` or
    /// `randomize`.
    Control,
    /// The upload button of an `image_upload` (or other `*_upload`) widget.
    Upload,
}

impl ObjectInfo {
    /// Read a saved `/object_info`. A class whose definition is not in the
    /// expected shape simply names no widget.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let root: Ordered =
            serde_json::from_slice(bytes).map_err(|e| format!("the file is not JSON: {e}"))?;
        let Ordered::Object(classes) = root else {
            return Err("a saved /object_info is a JSON object of node class to definition".into());
        };
        Ok(Self {
            classes: classes
                .iter()
                .map(|(class, def)| (class.clone(), ClassInfo::from_def(def)))
                .collect(),
        })
    }

    /// How many node classes it describes.
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    /// Whether it describes no class.
    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The widget names of `class`, in order, when it describes the class.
    pub fn widget_names(&self, class: &str) -> Option<Vec<&str>> {
        self.classes
            .get(class)
            .map(|c| c.widgets.iter().map(|w| w.name.as_str()).collect())
    }
}

impl ClassInfo {
    fn from_def(def: &Ordered) -> Self {
        let display_name = def
            .get("display_name")
            .and_then(Ordered::as_str)
            .map(str::to_string);
        let order = def.get("input_order").map(Ordered::to_value);
        let mut widgets = Vec::new();
        for section in ["required", "optional"] {
            let specs: Vec<(&str, Value)> = def
                .get("input")
                .and_then(|i| i.get(section))
                .map(|s| {
                    s.entries()
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.to_value()))
                        .collect()
                })
                .unwrap_or_default();
            // Each name is looked up by hash, not by a scan of the specs, so
            // a class with many inputs costs time in proportion to its size.
            // The first spec of a name is the one used, as a scan finds it.
            let mut by_name: HashMap<&str, &Value> = HashMap::with_capacity(specs.len());
            for (k, v) in &specs {
                by_name.entry(*k).or_insert(v);
            }
            let names: Vec<&str> = match order
                .as_ref()
                .and_then(|o| o.get(section))
                .and_then(Value::as_array)
            {
                Some(list) => list.iter().filter_map(Value::as_str).collect(),
                None => specs.iter().map(|(k, _)| *k).collect(),
            };
            for name in names {
                if let Some(after) = by_name.get(name).and_then(|spec| widget_kind(spec)) {
                    widgets.push(Widget {
                        name: name.to_string(),
                        after,
                    });
                }
            }
        }
        let names = widgets.iter().map(|w| w.name.clone()).collect();
        Self {
            display_name,
            widgets,
            names,
        }
    }
}

/// Whether the input definition `[type, options]` is a widget, and what the
/// editor saves after its value. A type in capitals other than the widget
/// types (`MODEL`, `LATENT`, …) is a socket, and so is a widget type with
/// `forceInput`.
fn widget_kind(spec: &Value) -> Option<After> {
    let ty = spec.get(0)?;
    let options = spec.get(1).and_then(Value::as_object);
    let flag = |key: &str| options.and_then(|o| o.get(key)).and_then(Value::as_bool) == Some(true);
    let widget = match ty {
        Value::Array(_) => true,
        Value::String(t) => {
            matches!(t.as_str(), "INT" | "FLOAT" | "STRING" | "BOOLEAN" | "COMBO")
                && !flag("forceInput")
        }
        _ => false,
    };
    if !widget {
        return None;
    }
    let upload = options.is_some_and(|o| {
        o.iter()
            .any(|(k, v)| k.ends_with("_upload") && v.as_bool() == Some(true))
    });
    Some(
        if flag("control_after_generate") || ty.as_str() == Some("INT") {
            After::Control
        } else if upload {
            After::Upload
        } else {
            After::Nothing
        },
    )
}

/// `values` named by `widgets`, skipping the pseudo-values the editor saves
/// after some widgets. `None` unless every value is accounted for. Nothing
/// is copied: the names and values are borrowed.
///
/// A pseudo-value is skipped only while there are more values than widgets
/// and the next value has its shape, so an INT whose control the definition
/// does not declare (older servers add one to every seed) is handled, and a
/// value is never dropped when the counts already match.
fn name_values<'w, 'v>(
    widgets: &'w [Widget],
    values: &'v [Value],
) -> Option<Vec<(&'w str, &'v Value)>> {
    let mut extra = values.len().checked_sub(widgets.len())?;
    let mut named = Vec::with_capacity(widgets.len());
    let mut at = 0;
    for widget in widgets {
        named.push((widget.name.as_str(), values.get(at)?));
        at += 1;
        let next = values.get(at);
        let skip = extra > 0
            && match widget.after {
                After::Control => next
                    .and_then(Value::as_str)
                    .is_some_and(|v| CONTROL_VALUES.contains(&v)),
                After::Upload => next.is_some_and(Value::is_string),
                After::Nothing => false,
            };
        if skip {
            at += 1;
            extra -= 1;
        }
    }
    (at == values.len()).then_some(named)
}

// ── the UI format ───────────────────────────────────────────────────

/// What a UI node becomes in the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// A node ComfyUI runs.
    Real,
    Reroute,
    Primitive,
    Note,
    Muted,
    Bypassed,
    Subgraph,
    Group,
}

/// One node of a UI-format workflow.
struct UiNode<'a> {
    id: u64,
    class: &'a str,
    mode: u64,
    title: Option<&'a str>,
    raw: &'a Map<String, Value>,
}

impl<'a> UiNode<'a> {
    fn parse(raw: &'a Value) -> Result<Self, String> {
        let Some(raw) = raw.as_object() else {
            return Err(format!("a node is an object, not {}", short(raw)));
        };
        let id = match raw.get("id") {
            Some(Value::Number(n)) => n.as_u64(),
            Some(Value::String(s)) => s.parse().ok(),
            _ => None,
        }
        .ok_or_else(|| "the node's `id` is not a non-negative whole number".to_string())?;
        let class = raw
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("node {id} has no `type`"))?;
        Ok(Self {
            id,
            class,
            mode: raw.get("mode").and_then(Value::as_u64).unwrap_or(0),
            title: raw.get("title").and_then(Value::as_str),
            raw,
        })
    }

    fn role(&self, subgraphs: &BTreeSet<&str>) -> Role {
        if NOTE_CLASSES.contains(&self.class) {
            Role::Note
        } else if self.class == REROUTE {
            Role::Reroute
        } else if self.class == PRIMITIVE {
            Role::Primitive
        } else if self.mode == MODE_MUTED {
            Role::Muted
        } else if self.mode == MODE_BYPASS {
            Role::Bypassed
        } else if subgraphs.contains(self.class) {
            Role::Subgraph
        } else if self.class.starts_with("workflow>") || self.class.starts_with("workflow/") {
            Role::Group
        } else {
            Role::Real
        }
    }

    fn inputs(&self) -> &'a [Value] {
        self.raw
            .get("inputs")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn widgets_values(&self) -> Option<&'a Value> {
        self.raw.get("widgets_values").filter(|v| !v.is_null())
    }

    /// The widgets the node's own inputs name (`widget.name`), in order.
    fn named_widgets(&self) -> Vec<Widget> {
        self.inputs()
            .iter()
            .filter_map(|input| {
                let name = input.get("widget")?.get("name")?.as_str()?;
                let int = input.get("type").and_then(Value::as_str) == Some("INT");
                Some(Widget {
                    name: name.to_string(),
                    after: if int { After::Control } else { After::Nothing },
                })
            })
            .collect()
    }

    /// The node's class, quoted, escaped and cut short, for a message.
    fn what(&self) -> String {
        quoted(self.class)
    }

    fn error(&self, message: impl fmt::Display) -> Diagnostic {
        Diagnostic::error(format!(
            "ComfyUI node {} ({}): {message}",
            self.id,
            self.what()
        ))
        .at_node(self.id)
    }

    fn warning(&self, message: impl fmt::Display) -> Diagnostic {
        Diagnostic::warning(format!(
            "ComfyUI node {} ({}): {message}",
            self.id,
            self.what()
        ))
        .at_node(self.id)
    }
}

/// Where a linked input's value comes from.
enum Source<'a> {
    /// Output `slot` of node `id`.
    Link(u64, u64),
    /// A primitive's value, written in place (borrowed: it is copied only
    /// once it fits in the prompt's [`Budget`]).
    Value(&'a Value),
    /// A muted node: the input is left out.
    Muted(u64),
    /// A node that is refused on its own; it is reported there.
    Refused,
}

/// A UI-format workflow, indexed.
struct Ui<'a> {
    nodes: BTreeMap<u64, (UiNode<'a>, Role)>,
    /// Link id → where it ends ([`follow_links`]). A link that is not here is
    /// not in the workflow's links.
    ends: HashMap<u64, End>,
}

/// Where a link leads, through any number of reroutes. It is the same for
/// every input the link feeds, so each link is followed once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// Output `slot` of a node ComfyUI runs: `(node, slot)`.
    Real(u64, u64),
    /// A primitive, whose value the input takes.
    Primitive(u64),
    /// A muted node: the input is left out.
    Muted(u64),
    /// A node that is refused on its own; it is reported there.
    Refused,
    /// A link that is not in the workflow's links.
    NoLink(u64),
    /// A node that is not in the workflow.
    NoNode(u64),
    /// A note, which has no output.
    Note(u64),
    /// A reroute that nothing feeds.
    Unconnected(u64),
    /// A loop of reroutes.
    Loop,
}

/// Where each of `links` ends. Each link is followed once: a chain that
/// meets a link already followed takes its end, and a loop is known by a link
/// met twice in one chain. The time goes with the number of links, however
/// many inputs share a chain of reroutes or a loop.
fn follow_links(
    nodes: &BTreeMap<u64, (UiNode<'_>, Role)>,
    links: &HashMap<u64, (u64, u64)>,
) -> HashMap<u64, End> {
    let mut ends: HashMap<u64, End> = HashMap::with_capacity(links.len());
    let mut chain = Vec::new();
    let mut in_chain = HashSet::new();
    for &start in links.keys() {
        chain.clear();
        in_chain.clear();
        let mut link = start;
        let end = loop {
            if let Some(&end) = ends.get(&link) {
                break end;
            }
            if !in_chain.insert(link) {
                break End::Loop;
            }
            chain.push(link);
            let Some(&(origin, slot)) = links.get(&link) else {
                break End::NoLink(link);
            };
            let Some((from, role)) = nodes.get(&origin) else {
                break End::NoNode(origin);
            };
            match role {
                Role::Real => break End::Real(origin, slot),
                Role::Primitive => break End::Primitive(origin),
                Role::Muted => break End::Muted(origin),
                Role::Bypassed | Role::Subgraph | Role::Group => break End::Refused,
                Role::Note => break End::Note(origin),
                Role::Reroute => {
                    let upstream = from
                        .inputs()
                        .first()
                        .and_then(|i| i.get("link"))
                        .and_then(Value::as_u64);
                    match upstream {
                        Some(next) => link = next,
                        None => break End::Unconnected(origin),
                    }
                }
            }
        };
        for &link in &chain {
            ends.insert(link, end);
        }
    }
    ends
}

/// One link of either version: `[id, origin, slot, target, slot, type]`
/// (0.4) or `{id, origin_id, origin_slot, …}` (1).
fn parse_link(raw: &Value) -> Result<(u64, u64, u64), String> {
    let field = |array_at: usize, key: &str| match raw {
        Value::Array(a) => a.get(array_at).and_then(Value::as_u64),
        Value::Object(o) => o.get(key).and_then(Value::as_u64),
        _ => None,
    };
    match (
        field(0, "id"),
        field(1, "origin_id"),
        field(2, "origin_slot"),
    ) {
        (Some(id), Some(origin), Some(slot)) => Ok((id, origin, slot)),
        _ => Err(format!(
            "not a link: expected [id, origin, slot, target, slot, type] or an object with \
             id, origin_id and origin_slot, got {}",
            short(raw)
        )),
    }
}

/// An API-format prompt, and the warnings about how it was made.
pub type Converted = (Map<String, Value>, Diagnostics);

/// Convert a UI-format workflow to an API-format prompt, as the ComfyUI
/// editor does when it queues one (see the module documentation). Returns
/// the prompt and the warnings, or every error (each list the first
/// [`MAX_DIAGNOSTICS`], with a count of the rest).
pub fn ui_to_api(workflow: &Value, info: Option<&ObjectInfo>) -> Result<Converted, Diagnostics> {
    let mut errors = Diagnostics::errors();
    let mut warnings = Diagnostics::warnings();
    let (Some(raw_nodes), Some(raw_links)) = (
        workflow.get("nodes").and_then(Value::as_array),
        workflow.get("links").and_then(Value::as_array),
    ) else {
        return Err(Diagnostic::error(
            "a UI-format workflow is an object with a `nodes` and a `links` array",
        )
        .into());
    };
    let subgraphs: BTreeSet<&str> = workflow
        .get("definitions")
        .and_then(|d| d.get("subgraphs"))
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(|s| s.get("id").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default();

    let mut nodes = BTreeMap::new();
    for (i, raw) in raw_nodes.iter().enumerate() {
        match UiNode::parse(raw) {
            Ok(node) => {
                let id = node.id;
                let role = node.role(&subgraphs);
                if nodes.insert(id, (node, role)).is_some() {
                    errors
                        .push(Diagnostic::error(format!("two nodes have the id {id}")).at_node(id));
                }
            }
            Err(why) => errors.push(Diagnostic::error(format!("nodes[{i}]: {why}"))),
        }
    }
    let mut links = HashMap::new();
    for (i, raw) in raw_links.iter().enumerate() {
        match parse_link(raw) {
            Ok((id, origin, slot)) => {
                links.insert(id, (origin, slot));
            }
            Err(why) => errors.push(Diagnostic::error(format!("links[{i}]: {why}"))),
        }
    }
    let ends = follow_links(&nodes, &links);
    let ui = Ui { nodes, ends };

    let mut prompt = Map::new();
    let mut budget = Budget::new();
    for (node, role) in ui.nodes.values() {
        match role {
            Role::Reroute | Role::Primitive => {}
            Role::Note => warnings.push(node.warning("a note is not part of the prompt; dropped")),
            Role::Muted => warnings.push(node.warning(
                "the node is muted (mode 2), so it is dropped, as ComfyUI drops it, with every \
                 input it feeds",
            )),
            Role::Bypassed => errors.push(node.error(
                "the node is bypassed (mode 4), which a prompt cannot express; turn it on or \
                 remove it in ComfyUI, then save the workflow again",
            )),
            Role::Subgraph => errors.push(node.error(
                "the node is a subgraph, which cannot be imported yet; unpack it in ComfyUI, \
                 then save the workflow again",
            )),
            Role::Group => errors.push(node.error(
                "the node is a group node, which cannot be imported; convert it back to nodes \
                 in ComfyUI, then save the workflow again",
            )),
            // Converted first, borrowing every value, so that a widget value
            // a link replaces is never counted; then copied part by part
            // while the budget lasts.
            Role::Real => {
                if let Some(converted) = ui.convert(node, info, &mut errors, &mut warnings) {
                    let id = node.id.to_string();
                    if let Some(converted) = converted.build(&id, &mut budget) {
                        prompt.insert(id, converted);
                    }
                }
            }
        }
    }
    if budget.over {
        errors.push(too_big(None));
    }
    if errors.is_empty() {
        Ok((prompt, warnings))
    } else {
        Err(errors)
    }
}

/// An API-format node that still borrows its values from the workflow.
struct ApiNode<'a> {
    class: &'a str,
    title: Option<&'a str>,
    inputs: BTreeMap<Cow<'a, str>, Cow<'a, Value>>,
}

impl ApiNode<'_> {
    /// The node as prompt JSON, when it fits in what is left of `budget`
    /// (with its id, `id`). Each part is taken from the budget before it is
    /// copied, so nothing past the budget is ever copied.
    fn build(self, id: &str, budget: &mut Budget) -> Option<Value> {
        let head = budget.take(id.len())
            && budget.take_json(self.class)
            && self.title.is_none_or(|title| budget.take_json(title));
        if !head {
            return None;
        }
        let mut inputs = Map::new();
        for (name, value) in self.inputs {
            if !(budget.take(name.len()) && budget.take_json(&*value)) {
                return None;
            }
            inputs.insert(name.into_owned(), value.into_owned());
        }
        let mut out = Map::new();
        out.insert("inputs".into(), Value::Object(inputs));
        out.insert("class_type".into(), Value::String(self.class.to_string()));
        if let Some(title) = self.title {
            let mut meta = Map::new();
            meta.insert("title".into(), Value::String(title.to_string()));
            out.insert("_meta".into(), Value::Object(meta));
        }
        Some(Value::Object(out))
    }
}

impl<'a> Ui<'a> {
    /// The API-format node for `node`, its values still borrowed; `None`
    /// when it has errors, which go to `errors`.
    fn convert(
        &self,
        node: &UiNode<'a>,
        info: Option<&'a ObjectInfo>,
        errors: &mut Diagnostics,
        warnings: &mut Diagnostics,
    ) -> Option<ApiNode<'a>> {
        let mut fine = true;
        let mut error = |d: Diagnostic| {
            fine = false;
            errors.push(d);
        };
        let mut inputs = BTreeMap::new();
        match self.widget_values(node, info, warnings) {
            Ok(named) => inputs.extend(
                named
                    .into_iter()
                    .map(|(name, value)| (name, Cow::Borrowed(value))),
            ),
            Err(d) => error(d),
        }
        for input in node.inputs() {
            let link = match input.get("link") {
                None | Some(Value::Null) => continue,
                Some(link) => link.as_u64(),
            };
            let Some(name) = input.get("name").and_then(Value::as_str) else {
                error(node.error("an input has no `name`").at_field("inputs"));
                continue;
            };
            let Some(link) = link else {
                error(
                    node.error(format!(
                        "input {}: its `link` is not a link id",
                        quoted(name)
                    ))
                    .at_field(format!("inputs.{name}")),
                );
                continue;
            };
            match self.resolve(node, name, link) {
                Ok(Source::Link(from, slot)) => {
                    inputs.insert(
                        Cow::Borrowed(name),
                        Cow::Owned(Value::Array(vec![
                            Value::String(from.to_string()),
                            Value::from(slot),
                        ])),
                    );
                }
                Ok(Source::Value(value)) => {
                    inputs.insert(Cow::Borrowed(name), Cow::Borrowed(value));
                }
                Ok(Source::Muted(from)) => {
                    inputs.remove(name);
                    warnings.push(
                        node.warning(format!(
                            "input {} comes from muted node {from}, so it is left out",
                            quoted(name)
                        ))
                        .at_field(format!("inputs.{name}")),
                    );
                }
                Ok(Source::Refused) => {}
                Err(d) => error(d),
            }
        }
        if !fine {
            return None;
        }
        let title = node.title.or_else(|| {
            info.and_then(|i| i.classes.get(node.class))
                .and_then(|c| c.display_name.as_deref())
        });
        Some(ApiNode {
            class: node.class,
            title,
            inputs,
        })
    }

    /// The node's widget values, by name, borrowed.
    fn widget_values(
        &self,
        node: &UiNode<'a>,
        info: Option<&'a ObjectInfo>,
        warnings: &mut Diagnostics,
    ) -> Result<Vec<(Cow<'a, str>, &'a Value)>, Diagnostic> {
        let from_info = info.and_then(|i| i.classes.get(node.class));
        match node.widgets_values() {
            None => Ok(Vec::new()),
            Some(Value::Array(values)) if values.is_empty() => Ok(Vec::new()),
            Some(Value::Array(values)) => {
                // The node's own names are read from its inputs here, once.
                if let Some(named) = name_values(&node.named_widgets(), values) {
                    return Ok(named
                        .into_iter()
                        .map(|(name, value)| (Cow::Owned(name.to_string()), value))
                        .collect());
                }
                if let Some(named) = from_info.and_then(|c| name_values(&c.widgets, values)) {
                    return Ok(named
                        .into_iter()
                        .map(|(name, value)| (Cow::Borrowed(name), value))
                        .collect());
                }
                let why = match (info, from_info) {
                    (None, _) => "the node does not name its widgets, and no saved /object_info \
                                  was given"
                        .to_string(),
                    (Some(_), None) => format!(
                        "the node does not name its widgets, and the saved /object_info does \
                         not describe class {}",
                        node.what()
                    ),
                    (Some(_), Some(class)) => format!(
                        "the node does not name its widgets, and the saved /object_info gives \
                         class {} {} widgets",
                        node.what(),
                        class.widgets.len()
                    ),
                };
                Err(node
                    .error(format!(
                        "its {} widget values cannot be named: {why}. Save the server's node \
                         definitions with `blut-web comfy object-info --server URL > \
                         object_info.json` and import with them",
                        values.len()
                    ))
                    .at_field("widgets_values"))
            }
            // Some custom nodes save their widget values by name. The class's
            // names are a set made once per class, never per node: the time
            // goes with the node's own inputs and values.
            Some(Value::Object(by_name)) => {
                let own = node.named_widgets();
                let own: HashSet<&str> = own.iter().map(|w| w.name.as_str()).collect();
                let class = from_info.map(|c| &c.names);
                let any_known = !own.is_empty() || class.is_some_and(|names| !names.is_empty());
                let mut named = Vec::new();
                for (name, value) in by_name {
                    let known = own.contains(name.as_str())
                        || class.is_some_and(|names| names.contains(name.as_str()));
                    if !any_known || known {
                        named.push((Cow::Borrowed(name.as_str()), value));
                    } else {
                        warnings.push(
                            node.warning(format!(
                                "saved value {} is not one of its widgets; dropped",
                                quoted(name)
                            ))
                            .at_field(format!("widgets_values.{name}")),
                        );
                    }
                }
                Ok(named)
            }
            Some(other) => Err(node
                .error(format!(
                    "`widgets_values` is neither a list nor an object: {}",
                    short(other)
                ))
                .at_field("widgets_values")),
        }
    }

    /// Where the input `name` of `node`, fed by link `link`, comes from:
    /// through any number of reroutes, to a real node or a primitive. The
    /// link was followed once, for every input it feeds ([`follow_links`]).
    fn resolve(&self, node: &UiNode<'a>, name: &str, link: u64) -> Result<Source<'a>, Diagnostic> {
        let field = || format!("inputs.{name}");
        // Quoted, escaped and cut short once, for whichever message names it.
        let input = quoted(name);
        // A node an end names is one of `nodes`: it was found there.
        let at = |id: u64| &self.nodes.get(&id).expect("an end names a node it found").0;
        match self.ends.get(&link).copied().unwrap_or(End::NoLink(link)) {
            End::Real(origin, slot) => Ok(Source::Link(origin, slot)),
            End::Muted(origin) => Ok(Source::Muted(origin)),
            End::Refused => Ok(Source::Refused),
            End::Primitive(origin) => {
                let from = at(origin);
                from.widgets_values()
                    .and_then(|v| v.get(0))
                    .map(Source::Value)
                    .ok_or_else(|| {
                        from.error(format!(
                            "the primitive has no value to give input {input} of node {}",
                            node.id
                        ))
                    })
            }
            End::NoLink(missing) => Err(node
                .error(format!(
                    "input {input} uses link {missing}, which is not in the workflow's links"
                ))
                .at_field(field())),
            End::NoNode(origin) => Err(node
                .error(format!(
                    "input {input} comes from node {origin}, which is not in the workflow"
                ))
                .at_field(field())),
            End::Note(origin) => Err(node
                .error(format!(
                    "input {input} comes from a note (node {origin}), which has no output"
                ))
                .at_field(field())),
            End::Unconnected(reroute) => Err(at(reroute).error(format!(
                "the reroute feeding input {input} of node {} is not connected to anything",
                node.id
            ))),
            End::Loop => Err(node
                .error(format!("input {input} goes through a loop of reroutes"))
                .at_field(field())),
        }
    }
}

// ── an order-keeping JSON reader ────────────────────────────────────

/// A JSON value whose objects keep their keys in the file's order.
/// `serde_json::Value` sorts them, and an `/object_info` from a server that
/// predates `input_order` gives the widget order only by the order of its
/// keys.
#[derive(Debug, Clone)]
enum Ordered {
    Object(Vec<(String, Ordered)>),
    Other(Value),
}

impl Ordered {
    fn get(&self, key: &str) -> Option<&Ordered> {
        self.entries()
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn entries(&self) -> &[(String, Ordered)] {
        match self {
            Ordered::Object(entries) => entries,
            Ordered::Other(_) => &[],
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Ordered::Other(Value::String(s)) => Some(s),
            _ => None,
        }
    }

    fn to_value(&self) -> Value {
        match self {
            Ordered::Object(entries) => Value::Object(
                entries
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_value()))
                    .collect(),
            ),
            Ordered::Other(value) => value.clone(),
        }
    }
}

impl<'de> Deserialize<'de> for Ordered {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(OrderedVisitor)
    }
}

struct OrderedVisitor;

impl<'de> Visitor<'de> for OrderedVisitor {
    type Value = Ordered;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::Bool(v)))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::from(v)))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::from(v)))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::from(v)))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::String(v.to_string())))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::String(v)))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::Null))
    }

    fn visit_none<E: de::Error>(self) -> Result<Ordered, E> {
        Ok(Ordered::Other(Value::Null))
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Ordered, D::Error> {
        Ordered::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Ordered, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<Ordered>()? {
            items.push(item.to_value());
        }
        Ok(Ordered::Other(Value::Array(items)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Ordered, A::Error> {
        let mut entries = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Ordered>()? {
            entries.push((key, value));
        }
        Ok(Ordered::Object(entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn widgets(spec: &[(&str, After)]) -> Vec<Widget> {
        spec.iter()
            .map(|(name, after)| Widget {
                name: name.to_string(),
                after: *after,
            })
            .collect()
    }

    #[test]
    fn plain_names() {
        for good in [
            "9",
            "ComfyUI_00001_.png",
            ".hidden",
            "a b.png",
            "a-b.png",
            "é.png",
            // What a person may type as ComfyUI's filename prefix: Persian
            // with the zero-width non-joiner its spelling needs, emoji
            // joined by the zero-width joiner (the astronaut), with the
            // emoji variation selector (the heart, the rainbow flag), a
            // Devanagari conjunct held apart by a joiner, and Mongolian
            // with its vowel separator.
            "\u{645}\u{6cc}\u{200c}\u{62e}\u{648}\u{627}\u{647}\u{645}_00001_.png",
            "\u{1f469}\u{200d}\u{1f680}_00001_.png",
            "\u{2764}\u{fe0f}.png",
            "\u{1f3f3}\u{fe0f}\u{200d}\u{1f308}.png",
            "\u{915}\u{94d}\u{200d}\u{937}.png",
            "\u{182c}\u{1820}\u{1837}\u{180e}\u{1820}.png",
            // A space of any kind inside a name, as a person may type one
            // (the ideographic space between Japanese words), and the other
            // blanks: Braille's word space, the musical null notehead.
            "a\u{a0}b.png",
            "\u{732b}\u{3000}\u{753b}\u{50cf}_00001_.png",
            "\u{281e}\u{2800}\u{2811}.png",
            "a\u{1d159}b.png",
            // A selector or a joiner after what it selects or joins, at the
            // end of a name too (an emoji with no extension), or after a
            // space inside one.
            "\u{2764}\u{fe0f}",
            "a.png\u{fe0f}",
            "a \u{fe0f}b.png",
            // Close to a device name, and not one.
            "CONSOLE.png",
            "COM10.png",
            "con_00001_.png",
            "NULL",
            "lpt.png",
            "x.y.png",
        ] {
            assert!(is_plain_name(good), "{good}");
        }
        for bad in [
            "",
            ".",
            "..",
            "../x.png",
            "a/b",
            "a\\b",
            "x\u{1b}[2J",
            "nul\0",
            "c1\u{9b}2J",
            // Read as an option by whatever is given the name.
            "-rf",
            "--help",
            // A text-direction override: shown as `invoiceexe.pdf`.
            "invoice\u{202e}fdp.exe",
            // Isolates, the Arabic letter mark, zero-width characters, the
            // byte-order mark and the line separator.
            "x\u{2066}y",
            "x\u{61c}y",
            "a\u{200b}b.png",
            "a\u{2060}b",
            "\u{feff}z",
            "a\u{2028}b",
            "a\u{fff9}b",
            // Characters that only hide: next to `a.png`, each of these
            // names would look the same. The soft hyphen, tag characters,
            // the Hangul fillers, a deprecated format character, an
            // invisible operator, a Khmer inherent vowel, a shorthand
            // format control and a musical one.
            "a\u{ad}.png",
            "a\u{e0041}.png",
            "\u{e0001}a.png",
            "a\u{e007f}.png",
            "a\u{3164}.png",
            "a\u{ffa0}.png",
            "\u{115f}a.png",
            "a\u{206a}.png",
            "a\u{2062}.png",
            "a\u{17b4}.png",
            "a\u{1bca0}.png",
            "a\u{1d173}.png",
            // A space at either end: next to `a.png`, each looks the same.
            "a.png ",
            " a.png",
            "a.png\u{a0}",
            "\u{3000}a.png",
            "a.png\u{2003}",
            // And so does a space with an invisible character a name keeps
            // between it and the end, and a blank that is not whitespace
            // (the Braille blank, the musical null notehead) at an end.
            "a.png \u{fe0f}",
            "a.png\u{a0}\u{200d}",
            "a.png \u{34f}",
            "a.png\u{3000}\u{e01ef}\u{180b}",
            "\u{200c} a.png",
            "\u{fe0f}\u{3000}a.png",
            "a.png\u{2800}",
            "\u{2800}a.png",
            "a.png\u{1d159}",
            // An invisible character a name keeps, first: it joins or
            // selects nothing, and `\u{200d}.png` shows as `.png`. A name of
            // nothing else shows as nothing.
            "\u{fe0f}",
            "\u{200d}\u{200c}",
            "\u{200d}.png",
            "\u{34f}-rf",
            // A trailing dot or a device that an invisible character hides.
            "x.exe.\u{fe0f}",
            "NUL\u{200d}",
            // A trailing dot, which Windows drops: `x.exe.` is written as
            // `x.exe`.
            "x.exe.",
            "a.",
            // Devices on Windows, in any case, alone or before a `.` or `:`.
            "NUL",
            "nul",
            "Nul.txt",
            "CON.tar.gz",
            "con .txt",
            "AUX",
            "PRN.png",
            "COM0",
            "com9.png",
            "LPT1",
            "lpt\u{b9}",
            "COM\u{b3}.png",
            "CONIN$",
            "conout$.txt",
            "NUL:x",
        ] {
            assert!(!is_plain_name(bad), "{bad:?}");
            assert!(!is_plain_name_on(bad, true), "{bad:?}");
            assert!(!is_plain_name_on(bad, false), "{bad:?}");
        }
        assert!(!is_plain_name(&"x".repeat(256)));
    }

    /// On Windows a `:` makes a name more than a name: `C:x` is a path on
    /// drive C, which `Path::join` puts in place of the folder it joins, and
    /// `a.png:x` a hidden stream of `a.png`. Elsewhere it is plain, and
    /// ComfyUI names a group node's inner nodes with one.
    #[test]
    fn a_colon_is_refused_on_windows_only() {
        for name in ["C:evil.exe", "C:", "a.png:ads", "12:3", "x::$DATA"] {
            assert!(!is_plain_name_on(name, true), "{name}");
            assert!(is_plain_name_on(name, false), "{name}");
        }
        assert_eq!(is_plain_name("12:3"), !cfg!(windows));
    }

    /// The look-alike key drops what a plain name keeps but nothing shows,
    /// and reads every space as one; it tells apart what does show, and is
    /// no confusable skeleton: a Cyrillic `е` is not an `e`.
    #[test]
    fn names_that_differ_only_where_nothing_shows_have_one_key() {
        for (a, b) in [
            ("a.png", "a\u{fe0f}.png"),
            ("a.png", "a\u{200d}\u{200c}.png"),
            ("a.png", "a\u{34f}.png"),
            ("a.png", "a\u{180b}.png"),
            ("a.png", "a.png\u{e01ef}"),
            ("a b.png", "a\u{a0}b.png"),
            ("a b.png", "a\u{3000}b.png"),
            ("a b.png", "a\u{2800}b.png"),
            ("a b.png", "a\u{1d159}b.png"),
            ("a b.png", "a \u{fe0f}b.png"),
        ] {
            assert_eq!(look_alike_key(a), look_alike_key(b), "{a:?} {b:?}");
        }
        for (a, b) in [
            ("a.png", "b.png"),
            ("ab.png", "a b.png"),
            ("A.png", "a.png"),
            ("e.png", "\u{435}.png"),
        ] {
            assert_ne!(look_alike_key(a), look_alike_key(b), "{a:?} {b:?}");
        }
        // What the key drops is exactly what a plain name keeps of the
        // invisible characters.
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            if is_kept_invisible(c) {
                assert!(!is_refused_in_a_name(c), "U+{:04X}", u32::from(c));
            }
        }
        for c in [
            '\u{34f}',
            '\u{180b}',
            '\u{180f}',
            '\u{200c}',
            '\u{200d}',
            '\u{fe00}',
            '\u{fe0f}',
            '\u{e0100}',
            '\u{e01ef}',
        ] {
            assert!(is_kept_invisible(c), "U+{:04X}", u32::from(c));
        }
    }

    /// No invisible character a name keeps can hide a blank, a dot or a
    /// device at either end of a name, stand first, or make up a name: each
    /// of these looks like `a.png`, `.png`, `x.exe.` or nothing. Every kept
    /// invisible character is tried with every blank a name may hold.
    #[test]
    fn an_invisible_character_cannot_hide_an_end() {
        let all = || (0..=0x10_FFFF).filter_map(char::from_u32);
        let kept: Vec<char> = all().filter(|&c| is_kept_invisible(c)).collect();
        let blanks: Vec<char> = all()
            .filter(|&c| is_blank(c) && !is_refused_in_a_name(c))
            .collect();
        assert!(kept.len() > 250 && blanks.len() > 15, "{kept:?} {blanks:?}");
        for &k in &kept {
            for name in [
                format!("{k}"),
                format!("{k}{k}"),
                format!("{k}.png"),
                format!("{k}a.png"),
                format!("x.exe.{k}"),
                format!("NUL{k}"),
                format!("CON{k}.txt"),
            ] {
                assert!(!is_plain_name(&name), "{name:?}");
            }
            for &b in &blanks {
                for name in [
                    format!("a.png{b}{k}"),
                    format!("a.png{b}{k}{k}"),
                    format!("{b}{k}a.png"),
                    format!("{k}{b}a.png"),
                ] {
                    assert!(!is_plain_name(&name), "{name:?}");
                }
                // Inside a name, either is plain, and the key reads the
                // pair as one space.
                let inside = format!("a{b}{k}b.png");
                assert!(is_plain_name(&inside), "{inside:?}");
                assert_eq!(look_alike_key(&inside), "a b.png", "{inside:?}");
            }
        }
        for &b in &blanks {
            for name in [format!("a.png{b}"), format!("{b}a.png")] {
                assert!(!is_plain_name(&name), "{name:?}");
            }
        }
    }

    /// A plain name refuses every character a terminal is not shown raw
    /// (`cli::is_unsafe`) but the two joiners, which ordinary text needs and
    /// which are escaped wherever a name is printed.
    #[test]
    fn a_plain_name_refuses_what_is_unsafe_to_print_but_the_joiners() {
        use super::super::cli::is_unsafe;
        let joiners = ['\u{200c}', '\u{200d}'];
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            if is_unsafe(c) && !joiners.contains(&c) {
                assert!(is_refused_in_a_name(c), "U+{:04X}", u32::from(c));
            }
        }
        for c in joiners {
            assert!(is_unsafe(c) && !is_refused_in_a_name(c));
            assert!(is_plain_name(&format!("a{c}b.png")));
        }
    }

    /// `name_values`, copied for comparing.
    fn named(widgets: &[Widget], values: &[Value]) -> Option<Vec<(String, Value)>> {
        name_values(widgets, values).map(|named| {
            named
                .into_iter()
                .map(|(name, value)| (name.to_string(), value.clone()))
                .collect()
        })
    }

    #[test]
    fn a_control_value_is_skipped_only_when_there_is_one_too_many() {
        let ws = widgets(&[("seed", After::Control), ("steps", After::Control)]);
        assert_eq!(
            named(&ws, &[json!(5), json!("randomize"), json!(20)]),
            Some(vec![("seed".into(), json!(5)), ("steps".into(), json!(20))])
        );
        // The counts match: nothing is skipped, even a value shaped like one.
        let ws2 = widgets(&[("seed", After::Control), ("mode", After::Nothing)]);
        assert_eq!(
            named(&ws2, &[json!(5), json!("fixed")]),
            Some(vec![
                ("seed".into(), json!(5)),
                ("mode".into(), json!("fixed"))
            ])
        );
        // Too few or too many values: unnamed.
        assert_eq!(named(&ws, &[json!(5)]), None);
        assert_eq!(named(&ws2, &[json!(5), json!("x"), json!("y")]), None);
        // An upload value after an upload widget.
        let ws3 = widgets(&[("image", After::Upload)]);
        assert_eq!(
            named(&ws3, &[json!("cat.png"), json!("image")]),
            Some(vec![("image".into(), json!("cat.png"))])
        );
    }

    #[test]
    fn sizes_are_counted_without_writing_and_stop_at_the_limit() {
        let value = json!({"a": "xyz", "b": [1, 2]});
        let exact = serde_json::to_string(&value).unwrap().len();
        assert_eq!(compact_len(&value, exact), Some(exact));
        assert_eq!(compact_len(&value, exact - 1), None);
        assert_eq!(compact_len("ab", 4), Some(4));
        assert_eq!(compact_len("abc", 4), None);

        let mut budget = Budget::new();
        assert!(budget.take(MAX_PROMPT_BYTES - 4));
        assert!(budget.take_json("ab"));
        assert!(!budget.over);
        assert!(!budget.take(1));
        // Spent for good, even for something that would fit.
        assert!(budget.over && !budget.take(0) && !budget.take_json(""));
    }

    /// A name in a message is quoted and escaped as `{:?}` writes it, and
    /// cut by the bytes of its escaped text: however the name is made, the
    /// message holds at most [`NAME_BYTES`] of it.
    #[test]
    fn names_in_messages_are_quoted_escaped_and_cut_by_bytes() {
        for short in [
            "short",
            "it's \"q\"",
            "a\u{1b}[2J\n",
            "e\u{301}\u{202e}",
            "é\\",
        ] {
            assert_eq!(quoted(short), format!("{short:?}"));
        }
        for c in ['x', 'é', '\u{20000}', '\u{e0001}', '\u{1b}', '"'] {
            let long: String = std::iter::repeat_n(c, 200).collect();
            let shown = quoted(&long);
            // The quotes, at most `NAME_BYTES` of the name, and the `…`.
            assert!(shown.len() <= NAME_BYTES + 2 + '…'.len_utf8(), "{shown}");
            assert!(shown.ends_with("…\""), "{shown}");
            // Never cut inside an escape.
            assert!(
                format!("{long:?}").starts_with(shown.trim_end_matches("…\"")),
                "{shown}"
            );
        }
        // Exactly `NAME_BYTES` is not cut.
        let full = "x".repeat(NAME_BYTES);
        assert_eq!(quoted(&full), format!("{full:?}"));
    }

    /// The first `MAX_DIAGNOSTICS` are kept, the rest counted, and what is
    /// shown says how many more there were, in the list's own kind.
    #[test]
    fn diagnostics_keep_their_first_and_count_the_rest() {
        let mut errors = Diagnostics::errors();
        for i in 0..MAX_DIAGNOSTICS + 7 {
            errors.push(Diagnostic::error(format!("e{i}")));
        }
        assert_eq!(errors.len(), MAX_DIAGNOSTICS);
        assert_eq!(errors.total(), MAX_DIAGNOSTICS + 7);
        assert_eq!(errors.omitted(), 7);
        let shown = errors.into_vec();
        assert_eq!(shown.len(), MAX_DIAGNOSTICS + 1);
        let last = shown.last().unwrap();
        assert_eq!(last.severity, Severity::Error);
        assert!(
            last.message.starts_with("and 7 more problems, not listed"),
            "{last:?}"
        );

        let mut warnings = Diagnostics::warnings();
        for _ in 0..=MAX_DIAGNOSTICS {
            warnings.push(Diagnostic::warning("w"));
        }
        let shown = warnings.into_vec();
        let last = shown.last().unwrap();
        assert_eq!(last.severity, Severity::Warning);
        assert!(last.message.starts_with("and 1 more warning,"), "{last:?}");

        // Under the limit, nothing is added.
        let one: Diagnostics = Diagnostic::error("x").into();
        assert_eq!((one.total(), one.into_vec().len()), (1, 1));
        assert!(Diagnostics::errors().is_empty());
    }

    /// A UI node whose input `text` is linked keeps its old widget value in
    /// `widgets_values`; the prompt holds the link. That stale value never
    /// counts against the limit, however large.
    #[test]
    fn a_widget_value_a_link_replaces_is_not_counted() {
        let stale = "s".repeat(MAX_PROMPT_BYTES - 100);
        let kept = "k".repeat(MAX_PROMPT_BYTES / 2);
        let workflow = json!({
            "nodes": [
                {"id": 1, "type": "Source", "widgets_values": [kept],
                 "inputs": [{"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": null}]},
                {"id": 2, "type": "Sink", "widgets_values": [stale],
                 "inputs": [{"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": 7}]}
            ],
            "links": [[7, 1, 0, 2, 0, "STRING"]]
        });
        let (prompt, warnings) = ui_to_api(&workflow, None).unwrap();
        assert!(warnings.is_empty(), "{warnings:#?}");
        assert_eq!(prompt["2"]["inputs"]["text"], json!(["1", 0]));
        assert_eq!(prompt["1"]["inputs"]["text"], json!(kept));
    }

    /// A primitive's value fed to many inputs is refused at the limit, with
    /// the limit's message and nothing else.
    #[test]
    fn a_primitive_fed_to_many_inputs_is_refused_at_the_limit() {
        let value = "v".repeat(MAX_PROMPT_BYTES / 4);
        let fan_out = |n: usize| {
            let inputs: Vec<Value> = (0..n)
                .map(|i| json!({"name": format!("in{i}"), "type": "STRING", "link": 1}))
                .collect();
            json!({
                "nodes": [
                    {"id": 1, "type": "PrimitiveNode", "widgets_values": [value]},
                    {"id": 2, "type": "Sink", "inputs": inputs}
                ],
                "links": [[1, 1, 0, 2, 0, "STRING"]]
            })
        };
        let (prompt, _) = ui_to_api(&fan_out(3), None).unwrap();
        assert_eq!(prompt["2"]["inputs"]["in2"], json!(value));
        let errors = ui_to_api(&fan_out(5), None).unwrap_err();
        assert_eq!(errors.len(), 1, "{errors:#?}");
        assert!(errors[0].message.contains("Q7"), "{errors:#?}");
    }

    /// Each link's end, through reroutes: a chain to a real node, a primitive,
    /// a note, a muted node, a link or a node that is not there, a reroute
    /// that nothing feeds, and a loop, which every link into it shares.
    #[test]
    fn links_are_followed_through_reroutes_to_their_ends() {
        let raw = [
            json!({"id": 1, "type": "Real"}),
            json!({"id": 2, "type": "Reroute", "inputs": [{"link": 1}]}),
            json!({"id": 3, "type": "Reroute", "inputs": [{"link": 2}]}),
            json!({"id": 4, "type": "PrimitiveNode", "widgets_values": [5]}),
            json!({"id": 5, "type": "Note"}),
            json!({"id": 6, "type": "Reroute", "inputs": [{"link": 99}]}),
            json!({"id": 7, "type": "Reroute"}),
            json!({"id": 8, "type": "Reroute", "inputs": [{"link": 9}]}),
            json!({"id": 9, "type": "Reroute", "inputs": [{"link": 8}]}),
            json!({"id": 10, "type": "Real", "mode": 2}),
            json!({"id": 11, "type": "Real", "mode": 4}),
            json!({"id": 12, "type": "Reroute", "inputs": [{"link": 8}]}),
        ];
        let subgraphs = BTreeSet::new();
        let nodes: BTreeMap<u64, (UiNode<'_>, Role)> = raw
            .iter()
            .map(|r| {
                let node = UiNode::parse(r).unwrap();
                let role = node.role(&subgraphs);
                (node.id, (node, role))
            })
            .collect();
        // Link n leaves node n, except link 10 (from a node that is not
        // there) and link 13 (slot 1 of muted node 10).
        let mut links: HashMap<u64, (u64, u64)> = (1..=12).map(|n| (n, (n, 0))).collect();
        links.insert(10, (77, 0));
        links.insert(13, (10, 1));
        links.insert(14, (11, 0));
        let ends = follow_links(&nodes, &links);
        for (link, end) in [
            (1, End::Real(1, 0)),
            (2, End::Real(1, 0)),
            (3, End::Real(1, 0)),
            (4, End::Primitive(4)),
            (5, End::Note(5)),
            (6, End::NoLink(99)),
            (7, End::Unconnected(7)),
            (8, End::Loop),
            (9, End::Loop),
            (10, End::NoNode(77)),
            (12, End::Loop),
            (13, End::Muted(10)),
            (14, End::Refused),
        ] {
            assert_eq!(ends.get(&link), Some(&end), "link {link}");
        }
    }

    #[test]
    fn object_info_keeps_the_file_order_without_input_order() {
        // Keys out of alphabetical order, no input_order (an older server).
        let text = br#"{
          "Old": {"input": {"required": {
             "zeta": ["INT", {"default": 0}],
             "model": ["MODEL"],
             "alpha": [["a", "b"], {}],
             "forced": ["FLOAT", {"forceInput": true}]
          }, "optional": {"beta": ["BOOLEAN", {"default": true}]}},
          "display_name": "Old Node"},
          "New": {"input": {"required": {"b": ["STRING", {}], "a": ["COMBO", {"options": ["x"]}]}},
                  "input_order": {"required": ["a", "b"]}}
        }"#;
        let info = ObjectInfo::parse(text).unwrap();
        assert_eq!(info.len(), 2);
        assert_eq!(info.widget_names("Old").unwrap(), ["zeta", "alpha", "beta"]);
        assert_eq!(info.widget_names("New").unwrap(), ["a", "b"]);
        assert_eq!(info.widget_names("Missing"), None);
        assert!(ObjectInfo::parse(b"[1]").is_err());
        assert!(ObjectInfo::parse(b"{nope").is_err());
    }

    #[test]
    fn widget_kinds() {
        assert_eq!(widget_kind(&json!(["MODEL"])), None);
        assert_eq!(widget_kind(&json!(["INT", {"forceInput": true}])), None);
        assert_eq!(widget_kind(&json!(["INT", {}])), Some(After::Control));
        assert_eq!(
            widget_kind(&json!([["a"], {"control_after_generate": true}])),
            Some(After::Control)
        );
        assert_eq!(
            widget_kind(&json!([["a.png"], {"image_upload": true}])),
            Some(After::Upload)
        );
        assert_eq!(widget_kind(&json!(["STRING", {}])), Some(After::Nothing));
    }

    #[test]
    fn a_link_to_a_missing_node_and_a_bad_id_are_problems() {
        let prompt = json!({
            "1": {"class_type": "A", "inputs": {"x": ["2", 0], "y": ["1", 0], "list": ["a", "b"]}},
            "../2": {"class_type": "B", "inputs": {}},
            "3": {"inputs": {}},
            "4": 5
        });
        let mut problems = Vec::new();
        check_prompt(&prompt, &mut |p| problems.push(p));
        let text: Vec<String> = problems
            .iter()
            .map(|p| format!("{:?} {:?} {}", p.node, p.field, p.message))
            .collect();
        assert_eq!(problems.len(), 4, "{text:#?}");
        assert!(text.iter().any(|t| t.contains("inputs.x")), "{text:#?}");
        assert!(text.iter().any(|t| t.contains("\"../2\"")), "{text:#?}");
        assert!(text.iter().any(|t| t.contains("class_type")), "{text:#?}");
        assert!(text.iter().any(|t| t.contains("\"4\"")), "{text:#?}");
        for prompt in [json!({}), json!([1])] {
            let mut count = 0;
            check_prompt(&prompt, &mut |_| count += 1);
            assert_eq!(count, 1, "{prompt}");
        }
    }

    #[test]
    fn plan_names() {
        assert_eq!(plan_name("flows/txt2img.api.json"), "txt2img.api");
        assert_eq!(plan_name("wf"), "wf");
        assert_eq!(plan_name("dir/.json"), "comfy");
    }
}
