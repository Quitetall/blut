// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The backstop over what a view emits (docs/EXPORT_BOUNDARY.md §2.7). The
//! structural filtering of each view is the defence; this catches an
//! identifier a view carried through a free-form field.
//!
//! Every string a view emits is scrubbed the same way, a JSON value or a key
//! or running text: a string that is wholly a withheld identifier is
//! replaced; inside a longer string, a withheld absolute path (or a path in
//! a withheld job directory), a withheld 64-hex hash, job id or hex prefix,
//! a restricted tenant label and the name of a withheld registry record are
//! replaced where they stand (`after:<job>`, `waits for job <job>`,
//! `--data=/srv/ward.edf`). An object member whose key names something
//! withheld is dropped whole. JSON keeps its key order, and nothing but the
//! replaced strings changes.

use serde::de::{DeserializeOwned, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{ExportBoundary, Subject, refused};
use crate::error::Result;
use crate::lineage_db::bridge::{is_hex64, is_job_id, paths_in};

/// What a withheld identifier is replaced with.
pub const WITHHELD: &str = "[withheld]";

impl ExportBoundary<'_> {
    /// Scrub every string of `value` (module docs), and drop every object
    /// member whose key names something withheld.
    pub fn redact(&self, value: &mut serde_json::Value) -> Result<()> {
        self.redact_value(value).map(|_| ())
    }

    /// `value` through [`redact`](Self::redact): what an export of it may
    /// show, as the same type. Refused when the redacted value no longer
    /// reads as `T`.
    pub fn redact_typed<T: Serialize + DeserializeOwned>(&self, value: &T) -> Result<T> {
        let mut tree = serde_json::to_value(value).map_err(refused)?;
        self.redact_value(&mut tree)?;
        serde_json::from_value(tree).map_err(refused)
    }

    /// [`redact`](Self::redact) over serialized JSON, keeping its key order
    /// and its layout (pretty when it was): only the strings it replaces and
    /// the members it drops change. Refused when `json` is not JSON.
    pub fn redact_json_text(&self, json: &str) -> Result<String> {
        let mut tree: Tree = serde_json::from_str(json).map_err(refused)?;
        if !self.redact_tree(&mut tree)? {
            return Ok(json.to_string());
        }
        if json.contains('\n') {
            serde_json::to_string_pretty(&tree).map_err(refused)
        } else {
            serde_json::to_string(&tree).map_err(refused)
        }
    }

    /// `text` with every identifier an export may not name replaced (module
    /// docs).
    pub fn scrub(&self, text: &str) -> Result<String> {
        Ok(self.scrub_text(text)?.unwrap_or_else(|| text.to_string()))
    }

    fn redact_value(&self, value: &mut serde_json::Value) -> Result<bool> {
        Ok(match value {
            serde_json::Value::Object(object) => {
                let mut changed = false;
                let keys: Vec<String> = object.keys().cloned().collect();
                for key in keys {
                    if self.scrub_text(&key)?.is_some() {
                        object.remove(&key);
                        changed = true;
                    } else if let Some(value) = object.get_mut(&key) {
                        changed |= self.redact_value(value)?;
                    }
                }
                changed
            }
            serde_json::Value::Array(values) => {
                let mut changed = false;
                for value in values {
                    changed |= self.redact_value(value)?;
                }
                changed
            }
            serde_json::Value::String(text) => match self.scrub_text(text)? {
                Some(scrubbed) => {
                    *text = scrubbed;
                    true
                }
                None => false,
            },
            _ => false,
        })
    }

    fn redact_tree(&self, tree: &mut Tree) -> Result<bool> {
        Ok(match tree {
            Tree::Map(members) => {
                let mut changed = false;
                let mut kept = Vec::with_capacity(members.len());
                for (key, mut value) in members.drain(..) {
                    if self.scrub_text(&key)?.is_some() {
                        changed = true;
                        continue;
                    }
                    changed |= self.redact_tree(&mut value)?;
                    kept.push((key, value));
                }
                *members = kept;
                changed
            }
            Tree::List(values) => {
                let mut changed = false;
                for value in values {
                    changed |= self.redact_tree(value)?;
                }
                changed
            }
            Tree::Text(text) => match self.scrub_text(text)? {
                Some(scrubbed) => {
                    *text = scrubbed;
                    true
                }
                None => false,
            },
            Tree::Scalar(_) => false,
        })
    }

    /// `text` scrubbed, or `None` when nothing in it is withheld.
    fn scrub_text(&self, text: &str) -> Result<Option<String>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        if self.leaf_withheld(trimmed)? {
            return Ok(Some(WITHHELD.to_string()));
        }
        // A JSON pointer (`$/args/~1srv~1ward.edf`) spells a `/` inside a
        // key as `~1`: each of its segments, unescaped, may be a path.
        if text.contains("~1") {
            for segment in text.split('/') {
                let unescaped = segment.replace("~1", "/").replace("~0", "~");
                for range in paths_in(&unescaped) {
                    if self.path_withheld(&unescaped[range])? {
                        return Ok(Some(WITHHELD.to_string()));
                    }
                }
            }
        }
        let mut changed = false;
        let mut out = String::with_capacity(text.len());
        let mut last = 0;
        for range in paths_in(text) {
            changed |= self.scrub_tokens(&text[last..range.start], false, &mut out)?;
            let path = &text[range.clone()];
            if self.path_withheld(path)? {
                out.push_str(WITHHELD);
                changed = true;
            } else {
                changed |= self.scrub_tokens(path, true, &mut out)?;
            }
            last = range.end;
        }
        changed |= self.scrub_tokens(&text[last..], false, &mut out)?;
        let uncounted = uncount_queue_holds(&out);
        changed |= uncounted != out;
        Ok(changed.then_some(uncounted))
    }

    /// Append `segment` to `out`, each token in it (a run of ASCII letters,
    /// digits, `_`, `-` and `.`) or [`WITHHELD`] for it; whether one was
    /// withheld. When `segment` is a path the boundary shows, a token that is
    /// a whole component of it does not withhold the name of the record at
    /// that component's own path: that record is withheld for what it holds
    /// elsewhere, and its path is the start of one an export may show
    /// ([`path_withheld`](Self::path_withheld)).
    fn scrub_tokens(&self, segment: &str, shown_path: bool, out: &mut String) -> Result<bool> {
        let mut changed = false;
        let mut start = 0;
        let mut in_token = false;
        let token_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
        for (at, c) in segment
            .char_indices()
            .chain(std::iter::once((segment.len(), '\0')))
        {
            if at < segment.len() && token_char(c) {
                if !in_token {
                    start = at;
                    in_token = true;
                }
                continue;
            }
            if in_token {
                in_token = false;
                let token = &segment[start..at];
                let component = shown_path
                    && segment[..start].ends_with('/')
                    && (at == segment.len() || segment[at..].starts_with('/'));
                let withheld = self.token_withheld(token, component.then_some(&segment[..at]))?;
                out.push_str(if withheld { WITHHELD } else { token });
                changed |= withheld;
            }
            if at < segment.len() {
                out.push(c);
            }
        }
        Ok(changed)
    }

    /// Whether the whole string `text` names something withheld: a hash
    /// (`sha256:` or not), a job, a restricted tenant label, or a registry
    /// record by its name, id, path or a source id it declares.
    fn leaf_withheld(&self, text: &str) -> Result<bool> {
        self.leaf_withheld_at(text, None)
    }

    /// [`leaf_withheld`](Self::leaf_withheld), but where `text` is the last
    /// component of the path `at` an export shows, the record at `at` does
    /// not withhold it ([`scrub_tokens`](Self::scrub_tokens)).
    fn leaf_withheld_at(&self, text: &str, at: Option<&str>) -> Result<bool> {
        let hash = super::judge::normal_hash(text);
        if is_hex64(&hash) {
            return Ok(!self.allows(Subject::Hash(&hash))?);
        }
        if is_job_id(text) || self.memo.borrow().jobs.contains_key(text) {
            return Ok(!self.allows(Subject::Job(text))?);
        }
        if restricted_label(text) {
            return Ok(true);
        }
        for &index in self.registry.records_named(text) {
            if at.is_some_and(|at| self.record_lies_at(index, at)) {
                continue;
            }
            if !self.record_allowed(index)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether `token` names something withheld, whole or in part (a job id
    /// joined by `.` or `_`, a hash or the prefix of one); `at` as
    /// [`leaf_withheld_at`](Self::leaf_withheld_at) has it.
    fn token_withheld(&self, token: &str, at: Option<&str>) -> Result<bool> {
        if self.leaf_withheld_at(token, at)? {
            return Ok(true);
        }
        // A job id may be joined to other text by `.` or `_`.
        for part in token.split(['.', '_']) {
            if is_job_id(part) && !self.allows(Subject::Job(part))? {
                return Ok(true);
            }
        }
        // Hex runs inside the token, 8 or more characters: a hash, or the
        // prefix of one (a rendered view shows 12 characters).
        for run in token
            .split(|c: char| !c.is_ascii_hexdigit())
            .filter(|run| run.len() >= 8)
        {
            if is_hex64(run) {
                if !self.allows(Subject::Hash(run))? {
                    return Ok(true);
                }
                continue;
            }
            if run.len() < 64 && self.prefix_withheld(run)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the hex run `run` begins a hash an export withholds and no
    /// hash it may show: any hash the index, the model registry, the dataset
    /// registry or this boundary knows. Memoized.
    fn prefix_withheld(&self, run: &str) -> Result<bool> {
        let run = run.to_ascii_lowercase();
        if let Some(known) = self.memo.borrow().prefixes.get(&run) {
            return Ok(*known);
        }
        let mut known = self
            .lineage
            .known_hashes_with_prefix(&run)
            .map_err(refused)?;
        known.extend(self.models.hashes_with_prefix(&run));
        known.extend(self.registry.shas_with_prefix(&run));
        known.extend(
            self.memo
                .borrow()
                .hashes
                .keys()
                .filter(|hash| hash.starts_with(&run))
                .cloned(),
        );
        known.sort();
        known.dedup();
        let (mut withheld, mut shown) = (false, false);
        for hash in &known {
            if self.hash_verdict(hash)?.name_ok {
                shown = true;
            } else {
                withheld = true;
            }
        }
        let verdict = withheld && !shown;
        self.memo.borrow_mut().prefixes.insert(run, verdict);
        Ok(verdict)
    }
}

/// Whether `text` is a tenant label that is restricted, or one with a
/// restricted project and a domain.
fn restricted_label(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    crate::tenant::Tenant::parse(text).is_some_and(|t| t.is_restricted())
}

/// `text` without the count of a queue hold (`behind 3 higher-priority
/// node(s)`): the work ahead includes work the export withholds (D7).
fn uncount_queue_holds(text: &str) -> String {
    let (head, tail) = crate::broker::queue_policy::QUEUE_HOLD_TEXT;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(head) {
        let after = &rest[at + head.len()..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after[digits..].starts_with(tail) {
            out.push_str(&rest[..at]);
            out.push_str(crate::broker::queue_policy::QUEUE_HOLD_UNCOUNTED);
            rest = &after[digits + tail.len()..];
        } else {
            out.push_str(&rest[..at + head.len()]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// A JSON document that keeps its members in order (the engine's
/// `serde_json` sorts a map's keys), so a redacted export reads as the view
/// wrote it.
enum Tree {
    Scalar(serde_json::Value),
    Text(String),
    List(Vec<Tree>),
    Map(Vec<(String, Tree)>),
}

impl<'de> Deserialize<'de> for Tree {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(TreeVisitor)
    }
}

struct TreeVisitor;

impl<'de> Visitor<'de> for TreeVisitor {
    type Value = Tree;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(serde_json::Value::Bool(v)))
    }

    fn visit_i64<E>(self, v: i64) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(serde_json::Value::Number(v.into())))
    }

    fn visit_u64<E>(self, v: u64) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(serde_json::Value::Number(v.into())))
    }

    fn visit_f64<E>(self, v: f64) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(
            serde_json::Number::from_f64(v)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
        ))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Tree, E> {
        Ok(Tree::Text(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Tree, E> {
        Ok(Tree::Text(v))
    }

    fn visit_unit<E>(self) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(serde_json::Value::Null))
    }

    fn visit_none<E>(self) -> std::result::Result<Tree, E> {
        Ok(Tree::Scalar(serde_json::Value::Null))
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Tree, D::Error> {
        Tree::deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Tree, A::Error> {
        let mut out = Vec::new();
        while let Some(value) = seq.next_element()? {
            out.push(value);
        }
        Ok(Tree::List(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Tree, A::Error> {
        let mut out = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Tree>()? {
            out.push((key, value));
        }
        Ok(Tree::Map(out))
    }
}

impl Serialize for Tree {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Scalar(value) => value.serialize(serializer),
            Self::Text(text) => serializer.serialize_str(text),
            Self::List(values) => serializer.collect_seq(values),
            Self::Map(members) => {
                let mut map = serializer.serialize_map(Some(members.len()))?;
                for (key, value) in members {
                    map.serialize_entry(key, value)?;
                }
                map.end()
            }
        }
    }
}

#[cfg(test)]
mod unit {
    #[test]
    fn a_queue_hold_loses_its_count_only() {
        assert_eq!(
            super::uncount_queue_holds("behind 3 higher-priority node(s); behind you"),
            format!(
                "{}; behind you",
                crate::broker::queue_policy::QUEUE_HOLD_UNCOUNTED
            )
        );
        assert_eq!(
            super::uncount_queue_holds("behind 3 cars"),
            "behind 3 cars".to_string()
        );
    }
}
