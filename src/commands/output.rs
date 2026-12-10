// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The output of a command node (#137): its exit code, where its logs are,
//! and the size and SHA-256 digest of each output it declared.
//!
//! Every field has a serde default so later fields (the captured output
//! bytes of #143) can be added.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::framework::artifact::{Artifact, ContentHash};

/// The artifact kind of a command node's output.
pub const COMMAND_OUTPUT_KIND: &str = "command_output";

/// One declared output after the command exited.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputFile {
    /// The path as declared (relative to the node's `cwd` unless absolute).
    pub path: String,
    /// Size in bytes (a directory: the sum of its files).
    pub size: u64,
    /// Hex SHA-256 of the file's bytes; for a directory, of its sorted
    /// `(relative path, file digest)` list.
    pub sha256: String,
}

impl OutputFile {
    /// An output record.
    pub fn new(path: impl Into<String>, size: u64, sha256: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            size,
            sha256: sha256.into(),
        }
    }
}

/// What a command node produced.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CommandOutput {
    /// The command's exit code (one of its success codes).
    pub exit_code: i32,
    /// The attempt's log directory, relative to the job directory
    /// (`logs/<node_idx>-<stage>/attempt-<n>`).
    pub log_dir: String,
    /// The declared outputs, in declaration order.
    pub outputs: Vec<OutputFile>,
}

impl CommandOutput {
    /// An output with this exit code and log directory and no files.
    pub fn new(exit_code: i32, log_dir: impl Into<String>) -> Self {
        Self {
            exit_code,
            log_dir: log_dir.into(),
            outputs: Vec::new(),
        }
    }

    /// Set the declared outputs.
    pub fn with_outputs(mut self, outputs: Vec<OutputFile>) -> Self {
        self.outputs = outputs;
        self
    }
}

impl Artifact for CommandOutput {
    const KIND: &'static str = COMMAND_OUTPUT_KIND;
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        // Field order is fixed by the struct, so the JSON bytes are stable.
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        ContentHash::of_bytes(&bytes)
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }

    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_output_round_trips_through_the_erased_form() {
        let out =
            CommandOutput::new(0, "logs/0-command/attempt-1").with_outputs(vec![OutputFile::new(
                "a.txt",
                1,
                "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
            )]);
        let erased = out.encode_erased().unwrap();
        assert_eq!(erased.kind, COMMAND_OUTPUT_KIND);
        let back = CommandOutput::decode_erased(erased).unwrap();
        assert_eq!(back, out);
        assert_eq!(back.content_hash(), out.content_hash());
        assert_ne!(
            CommandOutput::new(1, "x").content_hash(),
            CommandOutput::new(0, "x").content_hash()
        );
    }

    #[test]
    fn missing_json_fields_default() {
        let out: CommandOutput = serde_json::from_str(r#"{"exit_code": 3}"#).unwrap();
        assert_eq!(out, CommandOutput::new(3, ""));
    }
}
