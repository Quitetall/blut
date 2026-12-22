// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web comfy …` (package gui-comfy, docs/GUI.md §5): the same
//! conversions as the GUI routes for a person at a shell, and `run`, the
//! program behind the `comfy.prompt` cookbook node.
//!
//! Exit codes of `run`: 0 the prompt finished and its outputs were fetched;
//! 1 ComfyUI reported an execution error; 2 a usage error (and, until
//! gui-comfy lands, every command); 3 ComfyUI refused the prompt (HTTP 400,
//! its node errors printed); 4 the server could not be reached or answered
//! outside the protocol; 124 the timeout passed (the prompt is interrupted
//! first); 130 cancelled.

use std::path::PathBuf;
use std::process::ExitCode;

/// Usage error.
pub const EXIT_USAGE: u8 = 2;
/// ComfyUI refused the prompt.
pub const EXIT_REFUSED: u8 = 3;
/// The server could not be reached.
pub const EXIT_UNREACHABLE: u8 = 4;
/// The timeout passed.
pub const EXIT_TIMEOUT: u8 = 124;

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
        #[arg(long, default_value = "http://127.0.0.1:8188")]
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
    let name = match cmd {
        ComfyCommand::Run { .. } => "run",
        ComfyCommand::Import { .. } => "import",
        ComfyCommand::Export { .. } => "export",
        ComfyCommand::ObjectInfo { .. } => "object-info",
    };
    eprintln!("blut-web comfy {name}: not implemented yet (package gui-comfy, docs/GUI.md)");
    ExitCode::from(EXIT_USAGE)
}
