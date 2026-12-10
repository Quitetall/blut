// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The output of a command node (#137): its exit code, where its logs are,
//! the size and SHA-256 digest of each output it declared, and (#143) the
//! bytes of those outputs, so a cache hit can put them back.
//!
//! The captured bytes travel in the artifact payload (bincode), as
//! [`OutputBlob`]s sorted by path; there is no archive format. Outputs larger
//! than the command cache's cap, or holding a symlink, are not captured:
//! [`CommandOutput::captured`] is then `false`, and a cache hit on that output
//! runs the node again.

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

/// The bytes of one output file, captured for the command cache (#143).
#[non_exhaustive]
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputBlob {
    /// Where the file goes: a declared output, or a file inside a declared
    /// output directory (`<declared>/<path inside>`), `/`-separated. Relative
    /// to the node's `cwd` unless the output was declared absolute.
    pub rel_path: String,
    /// `0o755` when any execute bit was set, else `0o644`.
    pub mode: u32,
    /// The file's bytes.
    #[serde(with = "raw_bytes")]
    pub bytes: Vec<u8>,
}

impl OutputBlob {
    /// A blob for `rel_path`. `mode` is normalised: `0o755` when any
    /// execute bit is set, else `0o644`.
    pub fn new(rel_path: impl Into<String>, mode: u32, bytes: Vec<u8>) -> Self {
        Self {
            rel_path: rel_path.into(),
            mode: normalise_mode(mode),
            bytes,
        }
    }
}

/// `0o755` when any execute bit is set, else `0o644`.
pub(crate) fn normalise_mode(mode: u32) -> u32 {
    if mode & 0o111 != 0 { 0o755 } else { 0o644 }
}

impl std::fmt::Debug for OutputBlob {
    /// The bytes are summarised: a blob may hold megabytes.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputBlob")
            .field("rel_path", &self.rel_path)
            .field("mode", &format_args!("{:#o}", self.mode))
            .field("bytes", &format_args!("<{} bytes>", self.bytes.len()))
            .finish()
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
    /// The bytes of every declared output, sorted by
    /// [`rel_path`](OutputBlob::rel_path), when [`captured`](Self::captured).
    pub blobs: Vec<OutputBlob>,
    /// Whether `blobs` hold every declared output. `false` when the outputs
    /// were over the cache's size cap or held a symlink (or none were
    /// declared): a cache hit on such an output runs the node again.
    pub captured: bool,
}

impl CommandOutput {
    /// An output with this exit code and log directory and no files.
    pub fn new(exit_code: i32, log_dir: impl Into<String>) -> Self {
        Self {
            exit_code,
            log_dir: log_dir.into(),
            outputs: Vec::new(),
            blobs: Vec::new(),
            captured: false,
        }
    }

    /// Set the declared outputs.
    pub fn with_outputs(mut self, outputs: Vec<OutputFile>) -> Self {
        self.outputs = outputs;
        self
    }

    /// Set the captured output bytes (sorted by path here) and mark the
    /// outputs captured.
    pub fn with_blobs(mut self, mut blobs: Vec<OutputBlob>) -> Self {
        blobs.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        self.blobs = blobs;
        self.captured = true;
        self
    }

    /// Everything but the blobs: the hashed header of
    /// [`content_hash`](Artifact::content_hash) and
    /// [`portable_identity`](Artifact::portable_identity).
    fn header(&self) -> Header<'_> {
        Header {
            exit_code: self.exit_code,
            log_dir: &self.log_dir,
            outputs: &self.outputs,
        }
    }
}

/// [`CommandOutput`] without its blobs: the fields #137 hashed, in the same
/// order, so an output without blobs hashes as it did then.
#[derive(Serialize)]
struct Header<'a> {
    exit_code: i32,
    log_dir: &'a str,
    outputs: &'a [OutputFile],
}

/// Domain tag of the blob section of [`CommandOutput`]'s content hash.
const BLOBS_TAG: &[u8] = b"blut.command_output.blobs/v1";

impl Artifact for CommandOutput {
    const KIND: &'static str = COMMAND_OUTPUT_KIND;
    /// 2 since #143 added `blobs` and `captured` (the bincode layout changed).
    const SCHEMA: u32 = 2;
    const INLINE: bool = true;

    /// SHA-256 of the header's JSON and, once outputs were captured, of each
    /// blob's path, mode and bytes, length-prefixed. Blob bytes are hashed
    /// as bytes, never through JSON.
    fn content_hash(&self) -> ContentHash {
        use sha2::{Digest, Sha256};
        // Field order is fixed by the struct, so the JSON bytes are stable.
        let header = serde_json::to_vec(&self.header()).unwrap_or_default();
        if !self.captured && self.blobs.is_empty() {
            return ContentHash::of_bytes(&header);
        }
        let mut h = Sha256::new();
        h.update(&header);
        h.update([0u8]);
        h.update(BLOBS_TAG);
        h.update([u8::from(self.captured)]);
        h.update((self.blobs.len() as u64).to_le_bytes());
        for blob in &self.blobs {
            h.update((blob.rel_path.len() as u64).to_le_bytes());
            h.update(blob.rel_path.as_bytes());
            h.update(blob.mode.to_le_bytes());
            h.update((blob.bytes.len() as u64).to_le_bytes());
            h.update(&blob.bytes);
        }
        ContentHash(h.finalize().into())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }

    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }

    /// The header plus each blob's path, mode, size and SHA-256: the default
    /// would spell every byte of every blob out as a JSON number.
    fn portable_identity(&self) -> Result<serde_json::Value, serde_json::Error> {
        let mut identity = serde_json::to_value(self.header())?;
        let blobs: Vec<serde_json::Value> = self
            .blobs
            .iter()
            .map(|blob| {
                serde_json::json!({
                    "rel_path": blob.rel_path,
                    "mode": blob.mode,
                    "size": blob.bytes.len(),
                    "sha256": ContentHash::of_bytes(&blob.bytes).to_hex(),
                })
            })
            .collect();
        if let Some(fields) = identity.as_object_mut() {
            fields.insert("blobs".into(), serde_json::Value::Array(blobs));
            fields.insert("captured".into(), serde_json::Value::Bool(self.captured));
        }
        Ok(identity)
    }
}

/// Serde for a blob's bytes: one byte string in bincode (copied whole, not
/// read one byte at a time), an array of numbers in JSON.
mod raw_bytes {
    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        deserializer.deserialize_byte_buf(BytesVisitor)
    }

    struct BytesVisitor;

    impl<'de> Visitor<'de> for BytesVisitor {
        type Value = Vec<u8>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("bytes")
        }

        fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Vec<u8>, E> {
            Ok(v.to_vec())
        }

        fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Vec<u8>, E> {
            Ok(v)
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<u8>, A::Error> {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
            while let Some(byte) = seq.next_element::<u8>()? {
                out.push(byte);
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CommandOutput {
        CommandOutput::new(0, "logs/0-command/attempt-1").with_outputs(vec![OutputFile::new(
            "a.txt",
            1,
            "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
        )])
    }

    #[test]
    fn an_output_round_trips_through_the_erased_form() {
        let out = sample();
        let erased = out.encode_erased().unwrap();
        assert_eq!(erased.kind, COMMAND_OUTPUT_KIND);
        assert_eq!(erased.schema, 2);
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

    /// An output without blobs hashes as #137 hashed it: the JSON of its
    /// three fields, in struct order. The digest is the one #137 produced.
    #[test]
    fn an_output_without_blobs_keeps_the_137_hash() {
        let json = concat!(
            r#"{"exit_code":0,"log_dir":"logs/0-command/attempt-1","outputs":"#,
            r#"[{"path":"a.txt","size":1,"#,
            r#""sha256":"ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"}]}"#
        );
        let hash = sample().content_hash();
        assert_eq!(hash, ContentHash::of_bytes(json.as_bytes()));
        assert_eq!(
            hash.to_hex(),
            "1e859e38953a5f4c1cde31bae5f4479e4ab8cb5d618afa2048fb4eb2091d76a8"
        );
    }

    #[test]
    fn blobs_round_trip_as_one_byte_string_and_reach_the_hash() {
        let blob = OutputBlob::new("a.txt", 0o664, b"a".to_vec());
        assert_eq!(blob.mode, 0o644);
        assert_eq!(OutputBlob::new("run.sh", 0o700, Vec::new()).mode, 0o755);
        let out = sample().with_blobs(vec![
            OutputBlob::new("z/b", 0o644, vec![0, 255, 7]),
            blob.clone(),
        ]);
        assert!(out.captured);
        assert_eq!(out.blobs[0].rel_path, "a.txt", "blobs are sorted by path");

        let erased = out.encode_erased().unwrap();
        // bincode: the three bytes of `z/b` follow their u64 length.
        assert!(
            erased
                .payload
                .windows(11)
                .any(|w| w == [3, 0, 0, 0, 0, 0, 0, 0, 0, 255, 7]),
            "{:?}",
            erased.payload
        );
        let back = CommandOutput::decode_erased(erased).unwrap();
        assert_eq!(back, out);

        let json: CommandOutput =
            serde_json::from_value(serde_json::to_value(&out).unwrap()).unwrap();
        assert_eq!(json, out, "JSON round-trips too");

        let mut changed = out.clone();
        changed.blobs[1].bytes[0] = 1;
        assert_ne!(changed.content_hash(), out.content_hash());
        let mut moded = out.clone();
        moded.blobs[0].mode = 0o755;
        assert_ne!(moded.content_hash(), out.content_hash());
        assert_ne!(out.content_hash(), sample().content_hash());
        let mut captured_empty = sample();
        captured_empty.captured = true;
        assert_ne!(sample().content_hash(), captured_empty.content_hash());
    }

    #[test]
    fn the_identity_and_debug_form_never_spell_out_the_bytes() {
        let out = sample().with_blobs(vec![OutputBlob::new("a.txt", 0o644, vec![b'a'; 4096])]);
        let identity = out.portable_identity().unwrap();
        assert_eq!(identity["blobs"][0]["size"], 4096);
        assert_eq!(identity["captured"], true);
        assert!(identity.to_string().len() < 1024, "{identity}");
        let debug = format!("{out:?}");
        assert!(debug.contains("<4096 bytes>"), "{debug}");
        assert!(debug.len() < 1024, "{debug}");
    }
}
