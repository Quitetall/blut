// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web comfy …` (package gui-comfy, docs/GUI.md §5): the same
//! conversions as the GUI routes for a person at a shell, and `run`, the
//! program behind the `comfy.prompt` cookbook node.
//!
//! Exit codes, each a code of BLUT's one table (docs/CLI_STANDARD.md §5,
//! `blut::cli::EXIT_TABLE`), so a caller reads them as it reads `blut`'s:
//! 0 the prompt finished and its outputs were fetched; 1 ComfyUI reported an
//! execution error, the server answered outside the protocol, or the timeout
//! passed (the prompt is interrupted first); 2 a usage error, or ComfyUI
//! refused the prompt (HTTP 400, its node errors printed), and until
//! gui-comfy lands every command; 75 the server could not be reached, try
//! again later; 130 cancelled.

use std::path::PathBuf;
use std::process::ExitCode;

use blut::cli as table;

/// `code`, a code of the engine's exit table, as a process exit status.
const fn status(code: i32) -> u8 {
    match code {
        0..=255 => code as u8,
        _ => panic!("an exit status is 0 to 255"),
    }
}

/// The prompt finished and its outputs were fetched.
pub const EXIT_OK: u8 = status(table::EXIT_OK);
/// ComfyUI reported an execution error, or answered outside the protocol.
pub const EXIT_FAILED: u8 = status(table::EXIT_FAILED);
/// Usage error.
pub const EXIT_USAGE: u8 = status(table::EXIT_USAGE);
/// ComfyUI refused the prompt: a refusal, which retrying does not change.
pub const EXIT_REFUSED: u8 = status(table::EXIT_USAGE);
/// The server could not be reached: temporarily unavailable, try again later.
pub const EXIT_UNREACHABLE: u8 = status(table::EXIT_NOT_ADMITTED);
/// The timeout passed: the command failed (the message says it timed out).
pub const EXIT_TIMEOUT: u8 = status(table::EXIT_FAILED);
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
    (EXIT_CANCELLED, "cancelled"),
];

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

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
