// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cache proofs and the canonical JSON they are written in.

use super::*;

/// Durable proof tying a completed stage to the cache entry that made it
/// skippable. Written inside the current job's stage dir on both hits and
/// misses so lineage remains complete for all-cache-hit jobs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheProof {
    pub key: InvocationKey,
    pub entry_path: PathBuf,
}

impl CacheProof {
    pub fn write_to(&self, path: &Path) -> std::io::Result<()> {
        let body = serde_json::to_vec(self).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("serialize cache proof: {e}"),
            )
        })?;
        write_atomic(path, &body)
    }

    pub fn read_from(path: &Path) -> std::io::Result<Self> {
        let body = read_file_capped(path, MAX_CACHE_PROOF_BYTES)?;
        serde_json::from_slice(&body).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("parse cache proof: {e}"),
            )
        })
    }

    pub fn is_live(&self) -> bool {
        let Some(base) = self.entry_path.ancestors().nth(3) else {
            return false;
        };
        let store = BlockingObjectStore::filesystem(base);
        let record_key = ObjectKey::CacheInvocation(self.key);
        if store.filesystem_path(record_key).as_deref() != Some(self.entry_path.as_path()) {
            return false;
        }
        let Some(record) = store
            .get(record_key)
            .ok()
            .flatten()
            .and_then(|body| deserialize_capped::<CacheRecord>(&body, MAX_CACHE_RECORD_BYTES).ok())
            .filter(|record| {
                record.version == CACHE_RECORD_VERSION && record.invocation_key == self.key
            })
        else {
            return false;
        };
        store
            .get(ObjectKey::Artifact(record.content_id))
            .ok()
            .flatten()
            .and_then(|body| decode_stored(body).ok())
            .is_some_and(|stored| stored.manifest.content_id == record.content_id)
    }
}

/// Produce a canonical JSON form: object keys sorted
/// lexicographically, recursively. Used as part of the cache key
/// so two args dicts with the same fields in different orders
/// hash identically.
///
/// Performance: streams directly into the output String, no
/// intermediate `Value` tree. Sorts object keys via `Vec` + `sort`
/// rather than `BTreeMap` to avoid allocating a separate map per
/// object. For a typical ~500-byte recipe-args dict, ~3-4× faster
/// than the previous "build canonical Value, then to_string" path
/// because we skip the intermediate clones + Map round-trip.
pub(super) fn canonical_json(value: &serde_json::Value) -> String {
    let mut out = String::with_capacity(256);
    write_canonical(value, &mut out);
    out
}

pub(super) fn write_canonical(value: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            // Reuse serde_json's number formatter — handles ints,
            // floats, scientific notation correctly.
            out.push_str(&n.to_string());
        }
        Value::String(s) => {
            // serde_json::to_string on a Value::String emits a
            // properly-escaped JSON literal (quotes + escapes).
            // Cheaper than reimplementing the escape state machine
            // here; the allocation is amortized across the whole
            // canonical buffer.
            if let Ok(rendered) = serde_json::to_string(s) {
                out.push_str(&rendered);
            } else {
                // Unreachable: serializing a &str cannot fail.
                out.push_str("\"\"");
            }
        }
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            // Borrow keys; sort references; no per-entry clone.
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(rendered) = serde_json::to_string(k.as_str()) {
                    out.push_str(&rendered);
                }
                out.push(':');
                write_canonical(&map[*k], out);
            }
            out.push('}');
        }
    }
}
