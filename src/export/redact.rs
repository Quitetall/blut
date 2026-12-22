// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The backstop over what a view emits (docs/EXPORT_BOUNDARY.md §2.7). The
//! structural filtering of each view is the defence; this catches an
//! identifier a view carried through a free-form field.

use super::{ExportBoundary, Subject};
use crate::error::Result;
use crate::lineage_db::bridge::{is_hex64, is_job_id};

/// What a withheld identifier is replaced with.
pub const WITHHELD: &str = "[withheld]";

impl ExportBoundary<'_> {
    /// Replace every string leaf of `value` an export may not name: a
    /// withheld 64-hex hash (either case), a withheld job id, the name or
    /// path of a withheld registry record, and a restricted tenant label.
    pub fn redact(&self, value: &mut serde_json::Value) -> Result<()> {
        let mut pending = vec![value];
        while let Some(value) = pending.pop() {
            match value {
                serde_json::Value::Object(object) => pending.extend(object.values_mut()),
                serde_json::Value::Array(values) => pending.extend(values.iter_mut()),
                serde_json::Value::String(text) if self.leaf_withheld(text)? => {
                    *text = WITHHELD.to_string();
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Whether the whole string `text` names something withheld.
    fn leaf_withheld(&self, text: &str) -> Result<bool> {
        let trimmed = text.trim();
        if is_hex64(trimmed) {
            return Ok(!self.allows(Subject::Hash(trimmed))?);
        }
        if is_job_id(trimmed) || self.memo.borrow().jobs.contains_key(trimmed) {
            return Ok(!self.allows(Subject::Job(trimmed))?);
        }
        if restricted_label(trimmed) {
            return Ok(true);
        }
        if self.withheld_record_strings()?.iter().any(|s| s == trimmed) {
            return Ok(true);
        }
        Ok(false)
    }

    /// The names and paths of the registry records the boundary withholds.
    fn withheld_record_strings(&self) -> Result<std::rc::Rc<Vec<String>>> {
        if let Some(strings) = &self.memo.borrow().record_strings {
            return Ok(strings.clone());
        }
        let mut out = Vec::new();
        for record in &self.registry.records {
            if !self.allows(Subject::Dataset(&record.record))? {
                let r = &record.record;
                out.push(r.name.clone());
                if let Some((base, _)) = r.name.split_once('@') {
                    out.push(base.to_string());
                }
                out.push(r.id.clone());
                out.push(r.source_path.display().to_string());
                out.push(record.path.display().to_string());
                if let Ok(Some(sources)) =
                    crate::dataset_sources::from_metadata(r.metadata.as_deref())
                {
                    out.extend(sources.into_iter().map(|s| s.id));
                }
            }
        }
        out.retain(|s| !s.is_empty());
        out.sort();
        out.dedup();
        let out = std::rc::Rc::new(out);
        self.memo.borrow_mut().record_strings = Some(out.clone());
        Ok(out)
    }

    /// `text` with every identifier an export may not name replaced: what
    /// [`redact`](Self::redact) replaces, inside running text, and any run
    /// of 8 or more hex characters that begins a hash withheld in this
    /// boundary and no hash it showed.
    pub fn scrub(&self, text: &str) -> Result<String> {
        let mut text = text.to_string();
        // Paths and names first, longest first, so a path is replaced whole.
        let mut strings: Vec<String> = self.withheld_record_strings()?.as_ref().clone();
        strings.sort_by_key(|s| std::cmp::Reverse(s.len()));
        // Paths only: a name is matched as a whole token below, so a short
        // name never eats part of a longer word.
        for s in strings.iter().filter(|s| s.contains('/')) {
            if text.contains(s.as_str()) {
                text = text.replace(s.as_str(), WITHHELD);
            }
        }
        let mut out = String::with_capacity(text.len());
        let mut token = String::new();
        for c in text.chars() {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                token.push(c);
            } else {
                self.flush_token(&mut token, &mut out)?;
                out.push(c);
            }
        }
        self.flush_token(&mut token, &mut out)?;
        Ok(out)
    }

    fn flush_token(&self, token: &mut String, out: &mut String) -> Result<()> {
        if token.is_empty() {
            return Ok(());
        }
        let withheld = self.token_withheld(token)?;
        out.push_str(if withheld { WITHHELD } else { token.as_str() });
        token.clear();
        Ok(())
    }

    fn token_withheld(&self, token: &str) -> Result<bool> {
        if self.leaf_withheld(token)? {
            return Ok(true);
        }
        // A job id may be joined to other text by `-` or `.`.
        for part in token.split(['.', '_']) {
            if is_job_id(part) && !self.allows(Subject::Job(part))? {
                return Ok(true);
            }
        }
        // Hex runs inside the token, 8 or more characters.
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
            let run = run.to_ascii_lowercase();
            let memo = self.memo.borrow();
            let begins = |name_ok: bool| {
                memo.hashes
                    .iter()
                    .any(|(hash, v)| v.name_ok == name_ok && hash.starts_with(&run))
            };
            if begins(false) && !begins(true) {
                return Ok(true);
            }
        }
        Ok(false)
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

impl ExportBoundary<'_> {
    /// [`redact`](Self::redact) over serialized JSON, keeping its key
    /// order: every string leaf the boundary withholds is replaced where it
    /// appears. Refused when `json` is not JSON.
    pub fn redact_json_text(&self, json: &str) -> Result<String> {
        let value: serde_json::Value = serde_json::from_str(json).map_err(super::refused)?;
        let mut withheld = Vec::new();
        let mut pending = vec![&value];
        while let Some(value) = pending.pop() {
            match value {
                serde_json::Value::Object(object) => pending.extend(object.values()),
                serde_json::Value::Array(values) => pending.extend(values),
                serde_json::Value::String(text) if self.leaf_withheld(text)? => {
                    withheld.push(text.clone());
                }
                _ => {}
            }
        }
        if withheld.is_empty() {
            return Ok(json.to_string());
        }
        withheld.sort_by_key(|s| std::cmp::Reverse(s.len()));
        withheld.dedup();
        let marker = serde_json::to_string(WITHHELD).map_err(super::refused)?;
        let mut out = json.to_string();
        for text in withheld {
            let encoded = serde_json::to_string(&text).map_err(super::refused)?;
            out = out.replace(&encoded, &marker);
        }
        Ok(out)
    }
}
