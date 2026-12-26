// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web comfy …` (package gui-comfy, docs/GUI.md §5): the same
//! conversions as the GUI routes for a person at a shell, and `run`, the
//! program behind the `comfy.prompt` cookbook node.
//!
//! Exit codes, each a code of BLUT's one table (docs/CLI_STANDARD.md §5,
//! `blut::cli::EXIT_TABLE`), so a caller reads them as it reads `blut`'s.
//!
//! Of `run` and `object-info`: 0 the prompt finished and its outputs were
//! fetched (or the definitions were printed); 1 ComfyUI reported an execution
//! error, the server answered outside the protocol (including an output file
//! name that is not a plain base name), the outputs could not be written
//! here, or the timeout passed (a queued prompt is deleted and a running one
//! interrupted first; the message says it timed out); 2 a usage error, or
//! ComfyUI refused the prompt (HTTP 400, its node errors printed); 75 the
//! server could not be reached, try again later; 77 (`run` only) the server
//! is not on this machine and the prompt may not leave it, nothing sent
//! (`client::Reach`: only `BLUT_MAY_LEAVE_BOX=1`, which BLUT sets on a node
//! whose job's custody lets data leave this machine, lets it); 130
//! cancelled by SIGTERM or SIGINT (the prompt is stopped the same way).
//!
//! Of `import` and `export`: 0 the result is on stdout (warnings on stderr);
//! 1 refused, with every problem on stderr; 2 a usage error, such as a file
//! that cannot be read.
//!
//! A problem names what the file holds (an input's name, an argument's, a
//! field serde did not expect), so every line printed for one goes through
//! [`printable`]: a file cannot move the cursor, recolour or clear the
//! terminal, or forge a line. The JSON `import`, `export` and `object-info`
//! print holds the file's or the server's strings, so it goes through
//! [`write_printable_json`], which writes the same characters as JSON
//! escapes. A refusal lists its first problems and counts the rest
//! ([`convert::Diagnostics`]).
//!
//! `object-info` prints the server's node definitions as it reads them,
//! never parsed into a value (which can take a hundred times the answer's
//! bytes) and never built as one string (pretty-printing a deeply nested
//! answer multiplies its size by the depth). It measures them first, by
//! writing nowhere, and refuses, printing nothing, past
//! [`MAX_OBJECT_INFO_TEXT`].

use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use blut::cli as table;
use blut::framework::plan_spec::PlanSpec;
use serde_json::ser::{Formatter, PrettyFormatter};

use super::client::{self, Reach, RunError, RunRequest, ServerUrl};
use super::convert::{self, Counter, DEFAULT_SERVER, Diagnostics, ObjectInfo};
use super::stream::{self, Object, Sink, Transcode};
use crate::gui::types::{Diagnostic, MAX_FILE_BYTES, Severity};

/// The most bytes `blut-web comfy object-info` prints: four times the
/// largest answer the client reads (64 MiB), and many times a real server's
/// node definitions, which are a few MiB. Past it, nothing is printed.
pub const MAX_OBJECT_INFO_TEXT: usize = 256 * 1024 * 1024;

/// `code`, a code of the engine's exit table, as a process exit status.
const fn status(code: i32) -> u8 {
    match code {
        0..=255 => code as u8,
        _ => panic!("an exit status is 0 to 255"),
    }
}

/// The prompt finished and its outputs were fetched.
pub const EXIT_OK: u8 = status(table::EXIT_OK);
/// Refused (import, export); ComfyUI reported an execution error, answered
/// outside the protocol, or the outputs could not be written here (run).
pub const EXIT_FAILED: u8 = status(table::EXIT_FAILED);
/// Usage error.
pub const EXIT_USAGE: u8 = status(table::EXIT_USAGE);
/// ComfyUI refused the prompt: a refusal, which retrying does not change.
pub const EXIT_REFUSED: u8 = status(table::EXIT_USAGE);
/// The server could not be reached: temporarily unavailable, try again later.
pub const EXIT_UNREACHABLE: u8 = status(table::EXIT_NOT_ADMITTED);
/// The timeout passed: the command failed (the message says it timed out).
pub const EXIT_TIMEOUT: u8 = status(table::EXIT_FAILED);
/// The server is not on this machine, and the prompt may not leave it
/// (`client::Reach`): refused, as a launch that is not Open is.
pub const EXIT_STAYS: u8 = status(table::EXIT_NOT_OPEN);
/// Cancelled.
pub const EXIT_CANCELLED: u8 = status(table::EXIT_INTERRUPTED);

/// Every exit of `blut-web comfy`, with what it means here.
pub const EXITS: &[(u8, &str)] = &[
    (EXIT_OK, "the prompt finished and its outputs were fetched"),
    (EXIT_FAILED, "ComfyUI reported an execution error"),
    (EXIT_USAGE, "usage error"),
    (EXIT_REFUSED, "ComfyUI refused the prompt"),
    (EXIT_UNREACHABLE, "the server could not be reached"),
    (EXIT_TIMEOUT, "the timeout passed"),
    (
        EXIT_STAYS,
        "the server is not on this machine, and the prompt may not leave it",
    ),
    (EXIT_CANCELLED, "cancelled"),
];

/// `blut-web comfy` subcommands.
#[derive(clap::Subcommand, Debug)]
pub enum ComfyCommand {
    /// Submit an API-format prompt to a ComfyUI server, wait for it, and
    /// fetch its outputs into a directory. The `comfy.prompt` node runs this.
    /// The server must be on this machine (a loopback address or
    /// localhost) unless BLUT_MAY_LEAVE_BOX=1: BLUT sets it on a node only
    /// when the job's custody lets its data leave this machine.
    Run {
        /// `http://host:port` of the ComfyUI server.
        #[arg(long)]
        server: String,
        /// The API-format prompt, as JSON text.
        #[arg(long)]
        prompt: String,
        /// Seconds to wait for the prompt to finish.
        #[arg(long, default_value_t = 3600)]
        timeout: u64,
        /// Directory for the outputs and `comfy-result.json`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Convert a ComfyUI workflow (UI or API format) to a PlanSpec, printed
    /// on stdout.
    Import {
        /// The workflow JSON file.
        workflow: PathBuf,
        /// A saved `/object_info`, to name the widget values of a UI-format
        /// workflow that does not name them itself.
        #[arg(long)]
        object_info: Option<PathBuf>,
        /// The server the plan will delegate to.
        #[arg(long, default_value = DEFAULT_SERVER)]
        server: String,
    },
    /// Convert a PlanSpec to an API-format prompt on stdout, or refuse,
    /// naming every node and field that has no ComfyUI equivalent.
    Export {
        /// The PlanSpec JSON file.
        spec: PathBuf,
    },
    /// Print a ComfyUI server's `/object_info` (its node definitions), to
    /// save for importing UI-format workflows.
    ObjectInfo {
        /// `http://host:port` of the ComfyUI server.
        #[arg(long)]
        server: String,
    },
}

/// Run `cmd`.
pub async fn main(cmd: ComfyCommand) -> ExitCode {
    let code = match cmd {
        ComfyCommand::Run {
            server,
            prompt,
            timeout,
            out,
        } => run(&server, &prompt, timeout, out).await,
        ComfyCommand::Import {
            workflow,
            object_info,
            server,
        } => import(&workflow, object_info.as_deref(), &server),
        ComfyCommand::Export { spec } => export(&spec),
        ComfyCommand::ObjectInfo { server } => object_info(&server).await,
    };
    ExitCode::from(code)
}

async fn run(server: &str, prompt: &str, timeout: u64, out: PathBuf) -> u8 {
    let server = match ServerUrl::parse(server) {
        Ok(server) => server,
        Err(why) => return usage("run", &why),
    };
    let prompt: serde_json::Value = match serde_json::from_str(prompt) {
        Ok(prompt) => prompt,
        Err(e) => return usage("run", &format!("--prompt is not JSON: {e}")),
    };
    if timeout == 0 {
        return usage("run", "--timeout must be at least 1 second");
    }
    let request = RunRequest {
        server,
        prompt,
        timeout: Duration::from_secs(timeout),
        out,
        limits: client::Limits::default(),
        reach: Reach::from_env(),
    };
    match client::run(&request, stop_signal()).await {
        Ok(result) => {
            println!(
                "prompt {} finished: {} file(s) in {}",
                result.prompt_id.escape_debug(),
                result.files.len(),
                request.out.display()
            );
            EXIT_OK
        }
        Err(e) => {
            eprintln!("blut-web comfy run: {e}");
            e.exit_code()
        }
    }
}

/// Finishes when the process gets SIGTERM (how BLUT stops a stage) or
/// SIGINT; never, where those cannot be listened for.
async fn stop_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let (Ok(mut term), Ok(mut int)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::interrupt()),
        ) {
            tokio::select! {
                _ = term.recv() => {}
                _ = int.recv() => {}
            }
            return;
        }
    }
    std::future::pending::<()>().await
}

fn import(workflow: &Path, object_info: Option<&Path>, server: &str) -> u8 {
    let bytes = match read(workflow) {
        Ok(bytes) => bytes,
        Err(why) => return usage("import", &why),
    };
    let info = match object_info {
        None => None,
        Some(path) => match read(path).and_then(|bytes| {
            ObjectInfo::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
        }) {
            Ok(info) => Some(info),
            Err(why) => return usage("import", &why),
        },
    };
    let name = workflow.to_string_lossy();
    match convert::import(&name, &bytes, info.as_ref(), Some(server)) {
        Ok(imported) => {
            report("import", &imported.warnings);
            print_json("import", &imported.text)
        }
        Err(problems) => refused("import", problems),
    }
}

fn export(path: &Path) -> u8 {
    let bytes = match read(path) {
        Ok(bytes) => bytes,
        Err(why) => return usage("export", &why),
    };
    let spec: PlanSpec = match serde_json::from_slice(&bytes) {
        Ok(spec) => spec,
        Err(e) => {
            return usage(
                "export",
                &format!("{} is not a PlanSpec: {e}", path.display()),
            );
        }
    };
    match convert::export(&spec) {
        Ok(exported) => print_json("export", &exported.text),
        Err(problems) => refused("export", problems),
    }
}

/// `text`, JSON, on stdout through [`write_printable_json`].
fn print_json(command: &str, text: &str) -> u8 {
    let mut out = io::stdout().lock();
    match write_printable_json(&mut out, text).and_then(|()| out.flush()) {
        Ok(()) => EXIT_OK,
        Err(e) => {
            eprintln!("blut-web comfy {command}: writing to stdout: {e}");
            EXIT_FAILED
        }
    }
}

async fn object_info(server: &str) -> u8 {
    let server = match ServerUrl::parse(server) {
        Ok(server) => server,
        Err(why) => return usage("object-info", &why),
    };
    let printed = match client::object_info(&server).await {
        Ok(info) => print_object_info(&info, &mut io::stdout().lock(), MAX_OBJECT_INFO_TEXT),
        Err(e) => Err(e),
    };
    match printed {
        Ok(()) => EXIT_OK,
        Err(e) => {
            eprintln!("blut-web comfy object-info: {e}");
            e.exit_code()
        }
    }
}

/// Write `info`, the text of a server's `/object_info` (one JSON object), to
/// `out` as pretty JSON and a newline, each [unsafe character](is_unsafe)
/// in it a JSON escape. It is written as it is read: never parsed into a
/// value, which could take a hundred times its bytes, and never built as
/// one string, since two spaces of indent per level make an answer nested a
/// hundred deep a hundred times larger. Its members keep the server's
/// order. It is measured first, by writing nowhere, and refused before a
/// byte is written when it is not one JSON object or comes to more than
/// `limit` bytes.
pub fn print_object_info(
    info: &[u8],
    out: &mut impl io::Write,
    limit: usize,
) -> Result<(), RunError> {
    let not_definitions = |e: serde_json::Error| {
        RunError::Protocol(format!(
            "/object_info: not an object of node definitions: {e}"
        ))
    };
    if write_pretty(info, &mut Counter::new(limit))
        .map_err(not_definitions)?
        .is_err()
    {
        return Err(RunError::Protocol(format!(
            "/object_info: the node definitions come to more than {limit} bytes as printed \
             JSON; refused, and nothing was printed"
        )));
    }
    let mut out = io::BufWriter::with_capacity(64 * 1024, out);
    write_pretty(info, &mut out)
        .map_err(not_definitions)?
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush())
        .map_err(|e| RunError::Local(format!("writing to stdout: {e}")))
}

/// `text`, one JSON object, written to `out` as pretty JSON through
/// [`Printable`] as it is read. The outer result is the reading's, the
/// inner one the writing's: after a failed write the text is still read to
/// its end, so a measure that passes its limit still checks the JSON.
fn write_pretty(text: &[u8], out: &mut impl io::Write) -> serde_json::Result<io::Result<()>> {
    let mut sink = Sink::new(out, Printable(PrettyFormatter::new()));
    stream::read(text, Object(Transcode(&mut sink)))?;
    Ok(sink.finish())
}

/// serde_json's pretty formatter, but each [unsafe character](is_unsafe) in
/// a string is written as a JSON escape, as [`write_printable_json`] writes
/// it. A string reaches the formatter in fragments, between the escapes of
/// the quote, the backslash and the controls below U+0020, so the
/// characters left are all here.
struct Printable(PrettyFormatter<'static>);

impl Formatter for Printable {
    fn begin_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.begin_array(w)
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.end_array(w)
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.0.begin_array_value(w, first)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.end_array_value(w)
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.begin_object(w)
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.end_object(w)
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.0.begin_object_key(w, first)
    }

    fn end_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.end_object_key(w)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.begin_object_value(w)
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.0.end_object_value(w)
    }

    fn write_string_fragment<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        write_printable_json(w, fragment)
    }
}

/// The bytes of `path`, at most the editor's file limit.
fn read(path: &Path) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > MAX_FILE_BYTES as u64 {
        return Err(format!(
            "{}: {len} bytes is over the {MAX_FILE_BYTES}-byte limit",
            path.display()
        ));
    }
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// A usage error. `why` may quote a file (serde names a field it did not
/// expect), so it is made [`printable`].
fn usage(command: &str, why: &str) -> u8 {
    eprintln!("blut-web comfy {command}: {}", printable(why));
    EXIT_USAGE
}

/// Whether `c` must not reach a terminal as it is: a control character, a
/// line or paragraph separator, or one of these invisible formatting
/// characters: the bidirectional marks, embeddings, overrides and isolates,
/// which reorder the text around them; the zero-width characters, the word
/// joiner and the invisible operators; the byte-order mark and the
/// interlinear annotation marks. Other invisible characters (the soft
/// hyphen, the tag characters, the fillers) are printed as they are: they
/// neither move the cursor nor reorder text. The same set as the engine's
/// `p2p::peer_text`, which this crate does not build. A plain name refuses
/// more ([`super::convert::is_refused_in_a_name`]).
pub fn is_unsafe(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{061C}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2069}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

/// `text` for a terminal: each [unsafe character](is_unsafe) written as
/// `\u{XX}`, everything else as it is (quotes too, so a message that quotes
/// a name with `{:?}` reads the same). Borrowed when there is nothing to
/// escape.
pub fn printable(text: &str) -> Cow<'_, str> {
    if !text.chars().any(is_unsafe) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if is_unsafe(c) {
            let _ = write!(out, "\\u{{{:x}}}", c as u32);
        } else {
            out.push(c);
        }
    }
    Cow::Owned(out)
}

/// Write `text`, JSON that serde_json wrote (or a fragment of one of its
/// strings), to `out` for a terminal: each [unsafe character](is_unsafe) but
/// the newline as the JSON escape `\uXXXX`, so the text parses to the same
/// value. serde_json escapes only the controls below U+0020, the quote and
/// the backslash, and leaves the rest of a string as it is (U+009B, the
/// 8-bit CSI, and the text-direction overrides among them). Outside its
/// strings it writes no unsafe character but the newlines of pretty
/// printing, and inside them it escapes every newline, so each other unsafe
/// character is inside a string, where the escape means the same character.
/// Every unsafe character is below U+10000, so one `\uXXXX` writes it. The
/// runs between them are written as they are: nothing is copied.
pub fn write_printable_json<W: ?Sized + io::Write>(out: &mut W, text: &str) -> io::Result<()> {
    let mut start = 0;
    for (at, c) in text.char_indices() {
        if c != '\n' && is_unsafe(c) {
            out.write_all(&text.as_bytes()[start..at])?;
            write!(out, "\\u{:04x}", c as u32)?;
            start = at + c.len_utf8();
        }
    }
    out.write_all(&text.as_bytes()[start..])
}

/// `d` on one line, such as `error: node 3, inputs.seed: …`. The field and
/// the message carry text from the file, so both are made [`printable`].
pub fn line(d: &Diagnostic) -> String {
    let severity = match d.severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
    };
    let mut place = Vec::new();
    if let Some(node) = d.node {
        place.push(format!("node {node}"));
    }
    if let Some(field) = &d.field {
        place.push(printable(field).into_owned());
    }
    let message = printable(&d.message);
    if place.is_empty() {
        format!("{severity}: {message}")
    } else {
        format!("{severity}: {}: {message}", place.join(", "))
    }
}

fn report(command: &str, diagnostics: &[Diagnostic]) {
    for d in diagnostics {
        eprintln!("blut-web comfy {command}: {}", line(d));
    }
}

/// Every problem, counted, then listed: the first ones and how many more.
fn refused(command: &str, problems: Diagnostics) -> u8 {
    let n = problems.total();
    eprintln!(
        "blut-web comfy {command}: refused, {n} problem{}:",
        if n == 1 { "" } else { "s" }
    );
    report(command, &problems.into_vec());
    EXIT_FAILED
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    /// A problem's field and message carry names from the file: each
    /// control or text-direction character in them is printed escaped.
    #[test]
    fn a_diagnostic_line_escapes_what_the_file_put_in_it() {
        let d = Diagnostic::error("`k\u{1b}[2J` is not an argument \"q\"\u{202e}")
            .at_node(3)
            .at_field("args.k\u{1b}]0;x\u{7}\nforged");
        let shown = line(&d);
        assert_eq!(
            shown,
            "error: node 3, args.k\\u{1b}]0;x\\u{7}\\u{a}forged: `k\\u{1b}[2J` is not an \
             argument \"q\"\\u{202e}"
        );
        assert!(!shown.chars().any(is_unsafe), "{shown}");
        // Plain text, accents and quotes included, is left as it is.
        let plain =
            Diagnostic::warning("node \"é\" (\"KSampler\"): dropped").at_field("inputs.seed");
        assert_eq!(
            line(&plain),
            "warning: inputs.seed: node \"é\" (\"KSampler\"): dropped"
        );
        assert!(matches!(printable("ok"), Cow::Borrowed("ok")));
        // Controls above ASCII (CSI is U+009B) and the separators, too.
        assert_eq!(printable("a\u{9b}b\u{2028}"), "a\\u{9b}b\\u{2028}");
    }

    /// `text` as [`write_printable_json`] writes it.
    fn printable_json(text: &str) -> String {
        let mut out = Vec::new();
        write_printable_json(&mut out, text).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// The value as `object-info` prints it, within `limit`.
    fn printed(value: &Value, limit: usize) -> Result<String, RunError> {
        let mut out = Vec::new();
        print_object_info(&serde_json::to_vec(value).unwrap(), &mut out, limit)?;
        Ok(String::from_utf8(out).unwrap())
    }

    /// JSON printed on stdout keeps its newlines and its meaning: every
    /// other unsafe character, which serde_json leaves in its strings, is
    /// written as a JSON escape, so the text parses to the same value.
    /// `object-info` writes the same escapes as it serializes.
    #[test]
    fn printed_json_escapes_what_serde_json_leaves_and_means_the_same() {
        let value = serde_json::json!({
            "a\u{9b}2J\u{202e}B": ["\u{1b}[31m", "\u{200b}\u{2028}\u{7f}\u{feff}\u{61c}"],
            "plain": "é \" \\ \n"
        });
        let pretty = serde_json::to_string_pretty(&value).unwrap();
        for text in [pretty.clone(), serde_json::to_string(&value).unwrap()] {
            let shown = printable_json(&text);
            assert!(
                !shown.chars().any(|c| c != '\n' && is_unsafe(c)),
                "{shown:?}"
            );
            assert!(shown.contains("a\\u009b2J\\u202eB"), "{shown}");
            let again: serde_json::Value = serde_json::from_str(&shown).unwrap();
            assert_eq!(again, value);
        }
        // `object-info` prints the same text as escaping the pretty text.
        assert_eq!(
            printed(&value, MAX_OBJECT_INFO_TEXT).unwrap(),
            format!("{}\n", printable_json(&pretty))
        );
        // Nothing to escape: the text as it is, newlines included.
        let plain = serde_json::to_string_pretty(&serde_json::json!({"a": "é"})).unwrap();
        assert_eq!(printable_json(&plain), plain);
    }

    /// Pretty-printing multiplies an answer nested deep by its depth. What
    /// `object-info` would print is measured first, and past its limit
    /// nothing is printed at all; at the limit it is printed in full.
    #[test]
    fn object_info_is_measured_before_it_is_printed() {
        let mut deep = serde_json::json!([0, 0, 0, "\u{202e}"]);
        for _ in 0..100 {
            deep = serde_json::json!([deep]);
        }
        let deep = serde_json::json!({"Node": deep});
        let compact = serde_json::to_string(&deep).unwrap().len();
        let text = printed(&deep, MAX_OBJECT_INFO_TEXT).unwrap();
        assert!(text.len() > 50 * compact, "{} from {compact}", text.len());
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), deep);

        let mut out = Vec::new();
        let deep_text = serde_json::to_vec(&deep).unwrap();
        let err = print_object_info(&deep_text, &mut out, text.len() - 2).unwrap_err();
        assert!(matches!(err, RunError::Protocol(_)), "{err}");
        assert!(err.to_string().contains("nothing was printed"), "{err}");
        assert!(out.is_empty(), "{} bytes printed", out.len());
        // The limit counts the text, not its final newline.
        assert_eq!(printed(&deep, text.len() - 1).unwrap(), text);
    }

    /// The text is printed as the server wrote it, member by member, in its
    /// order and with every member it gives; what is not one JSON object is
    /// refused before anything is printed.
    #[test]
    fn object_info_prints_the_servers_text_in_its_order_and_refuses_other_json() {
        let text = br#"{"Zeta": {"input": {}}, "Alpha": [1, 2.5, null], "Zeta": "again"}"#;
        let mut out = Vec::new();
        print_object_info(text, &mut out, MAX_OBJECT_INFO_TEXT).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{\n  \"Zeta\": {\n    \"input\": {}\n  },\n  \"Alpha\": [\n    1,\n    2.5,\n    \
             null\n  ],\n  \"Zeta\": \"again\"\n}\n"
        );
        for not in ["[1]", "{\"a\": 1", "{} {}", "7", ""] {
            let mut out = Vec::new();
            let err =
                print_object_info(not.as_bytes(), &mut out, MAX_OBJECT_INFO_TEXT).unwrap_err();
            assert!(err.to_string().contains("not an object"), "{err}");
            assert!(out.is_empty());
        }
    }

    /// docs/CLI_STANDARD.md §5: one table. No exit of `blut-web comfy` means
    /// something the table does not say (3 is "not ready", not "refused";
    /// there is no 4 or 124).
    #[test]
    fn every_exit_is_a_code_of_the_one_table() {
        for (code, meaning) in EXITS {
            assert!(
                table::EXIT_TABLE
                    .iter()
                    .any(|(c, _)| *c == i32::from(*code)),
                "exit {code} ({meaning}) is not in blut's exit table"
            );
        }
        // Retrying a refused prompt cannot help; retrying an unreachable
        // server may.
        assert_eq!(i32::from(EXIT_REFUSED), table::EXIT_USAGE);
        assert_eq!(i32::from(EXIT_UNREACHABLE), table::EXIT_NOT_ADMITTED);
        assert_eq!(i32::from(EXIT_TIMEOUT), table::EXIT_FAILED);
        assert_eq!(i32::from(EXIT_CANCELLED), table::EXIT_INTERRUPTED);
        // A prompt that may not leave is refused as a launch that is not
        // Open is: retrying cannot help.
        assert_eq!(i32::from(EXIT_STAYS), table::EXIT_NOT_OPEN);
    }
}
