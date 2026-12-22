// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web comfy …` (package gui-comfy, docs/GUI.md §5): the same
//! conversions as the GUI routes for a person at a shell, and `run`, the
//! program behind the `comfy.prompt` cookbook node.
//!
//! Exit codes of `run` and `object-info`: 0 the prompt finished and its
//! outputs were fetched (or the definitions were printed); 1 ComfyUI reported
//! an execution error, or the outputs could not be written here; 2 a usage
//! error; 3 ComfyUI refused the prompt (HTTP 400, its node errors printed);
//! 4 the server could not be reached or answered outside the protocol
//! (including an output file name that is not a plain base name); 124 the
//! timeout passed (a queued prompt is deleted and a running one interrupted
//! first); 130 cancelled by SIGTERM or SIGINT (the prompt is stopped the same
//! way).
//!
//! Exit codes of `import` and `export`: 0 the result is on stdout (warnings
//! on stderr); 1 refused, with every problem on stderr; 2 a usage error, such
//! as a file that cannot be read.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use blut::framework::plan_spec::PlanSpec;

use super::client::{self, RunRequest, ServerUrl};
use super::convert::{self, DEFAULT_SERVER, ObjectInfo};
use crate::gui::types::{Diagnostic, MAX_FILE_BYTES, Severity};

/// Refused (import, export), or ComfyUI reported an error (run).
pub const EXIT_FAILED: u8 = 1;
/// Usage error.
pub const EXIT_USAGE: u8 = 2;
/// ComfyUI refused the prompt.
pub const EXIT_REFUSED: u8 = 3;
/// The server could not be reached.
pub const EXIT_UNREACHABLE: u8 = 4;
/// The timeout passed.
pub const EXIT_TIMEOUT: u8 = 124;
/// Cancelled.
pub const EXIT_CANCELLED: u8 = 130;

/// `blut-web comfy` subcommands.
#[derive(clap::Subcommand, Debug)]
pub enum ComfyCommand {
    /// Submit an API-format prompt to a ComfyUI server, wait for it, and
    /// fetch its outputs into a directory. The `comfy.prompt` node runs this.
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
    };
    match client::run(&request, stop_signal()).await {
        Ok(result) => {
            println!(
                "prompt {} finished: {} file(s) in {}",
                result.prompt_id.escape_debug(),
                result.files.len(),
                request.out.display()
            );
            0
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
            print!("{}", imported.text);
            0
        }
        Err(problems) => refused("import", &problems),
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
        Ok(exported) => {
            print!("{}", exported.text);
            0
        }
        Err(problems) => refused("export", &problems),
    }
}

async fn object_info(server: &str) -> u8 {
    let server = match ServerUrl::parse(server) {
        Ok(server) => server,
        Err(why) => return usage("object-info", &why),
    };
    match client::object_info(&server).await {
        Ok(info) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&info).expect("a JSON value serializes")
            );
            0
        }
        Err(e) => {
            eprintln!("blut-web comfy object-info: {e}");
            e.exit_code()
        }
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

fn usage(command: &str, why: &str) -> u8 {
    eprintln!("blut-web comfy {command}: {why}");
    EXIT_USAGE
}

/// `d` on one line, such as `error: node 3, inputs.seed: …`.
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
        place.push(field.clone());
    }
    if place.is_empty() {
        format!("{severity}: {}", d.message)
    } else {
        format!("{severity}: {}: {}", place.join(", "), d.message)
    }
}

fn report(command: &str, diagnostics: &[Diagnostic]) {
    for d in diagnostics {
        eprintln!("blut-web comfy {command}: {}", line(d));
    }
}

fn refused(command: &str, problems: &[Diagnostic]) -> u8 {
    let n = problems.len();
    eprintln!(
        "blut-web comfy {command}: refused, {n} problem{}:",
        if n == 1 { "" } else { "s" }
    );
    report(command, problems);
    EXIT_FAILED
}
