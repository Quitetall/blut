// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The backstop over what a view emits (docs/EXPORT_BOUNDARY.md §2.7). The
//! structural filtering of each view is the defence; this catches an
//! identifier a view carried through a free-form field.
//!
//! Every string a view emits is scrubbed the same way, a JSON value or a key
//! or running text. A string that is wholly a withheld identifier is
//! replaced. Inside a longer string, these are replaced where they stand:
//!
//! - the path, name or id of a registry record an export withholds, spaces
//!   and delimiters included (`--data=/srv/EEG Exports/rec.edf`, `trained
//!   on Ward 7 ICU`), and any path inside such a record's directory;
//! - any other absolute path a withheld record or a withheld job's
//!   directory holds;
//! - a withheld job id, also glued into a longer token (`after:<job>`,
//!   `blut-<job>-0`, `l-<job>`);
//! - a withheld hash, also with more hex glued on, and the 8-to-63-character
//!   prefix of one;
//! - a restricted tenant label with its domain (`clinical/icu`).
//!
//! A record's name before `@` and the source ids it declares may be shared
//! with other records: such a string is withheld only when no record it
//! names may be shown (`tuh` and `tuh@v3` stay beside a withheld `tuh@v1`).
//! The bare words `clinical` and `restricted` are a tenant label only where
//! they stand alone as a value; as a key or inside text they are words (a
//! catalog entry's `clinical` field, a licence's name). A view serialized
//! from its type keeps the type's own words, its field and variant names
//! ([`super::tree`]): they name nothing, whatever a record is called.
//!
//! An object member whose key names something withheld is dropped whole.
//! JSON keeps its key order, and nothing but the replaced strings changes.

use std::collections::HashSet;
use std::ops::Range;

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::snapshot::Naming;
use super::tree::Tree;
use super::{ExportBoundary, Subject, refused};
use crate::error::Result;
use crate::lineage_db::bridge::{is_hex64, is_job_id, paths_in};
use crate::lineage_report::{LicensedModelCard, ModelCard};

/// What a withheld identifier is replaced with.
pub const WITHHELD: &str = "[withheld]";

/// Whether `c` can be part of an identifier token: an ASCII letter or digit,
/// `_`, `-`, `.` or `@` (`tuh@v3`, `blut-<job>-0`).
pub(super) fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '@')
}

/// Where a string stands, for the bare words `clinical` and `restricted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// A whole value, or a whole text: a bare restricted project is a
    /// tenant label.
    Value,
    /// An object member's key, or a word inside running text: a bare
    /// restricted project is a word.
    Word,
}

impl ExportBoundary<'_> {
    /// Scrub every string of `value` (module docs), and drop every object
    /// member whose key names something withheld.
    pub fn redact(&self, value: &mut serde_json::Value) -> Result<()> {
        self.redact_value(value).map(|_| ())
    }

    /// `value` through [`redact`](Self::redact): what an export of it may
    /// show, as the same type. The type's own field and variant names are
    /// kept. Refused when the redacted value no longer reads as `T`.
    pub fn redact_typed<T: Serialize + DeserializeOwned>(&self, value: &T) -> Result<T> {
        let mut tree = Tree::of(value).map_err(refused)?;
        self.redact_tree(&mut tree)?;
        let json = serde_json::to_value(&tree).map_err(refused)?;
        serde_json::from_value(json).map_err(refused)
    }

    /// `value` as compact JSON, through [`redact`](Self::redact) with the
    /// type's own field and variant names kept: what `serde_json` writes
    /// for it, but for the strings replaced and the members dropped.
    pub fn export_json<T: Serialize + ?Sized>(&self, value: &T) -> Result<String> {
        let mut tree = Tree::of(value).map_err(refused)?;
        self.redact_tree(&mut tree)?;
        serde_json::to_string(&tree).map_err(refused)
    }

    /// [`export_json`](Self::export_json), pretty-printed.
    pub fn export_json_pretty<T: Serialize + ?Sized>(&self, value: &T) -> Result<String> {
        let mut tree = Tree::of(value).map_err(refused)?;
        self.redact_tree(&mut tree)?;
        serde_json::to_string_pretty(&tree).map_err(refused)
    }

    /// [`redact`](Self::redact) over serialized JSON, keeping its key order
    /// and its layout (pretty when it was): only the strings it replaces and
    /// the members it drops change. Refused when `json` is not JSON. Every
    /// string and key of text is data: a typed value goes through
    /// [`export_json`](Self::export_json).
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
        Ok(self
            .scrub_text(text, Place::Value, &HashSet::new())?
            .unwrap_or_else(|| text.to_string()))
    }

    /// [`scrub`](Self::scrub) over `text` rendered from `value`, which
    /// passed [`redact_typed`](Self::redact_typed): a word `value`'s type
    /// spells (a field or variant name it holds, such as a trial's role)
    /// is kept where it stands.
    pub fn scrub_rendered<T: Serialize + ?Sized>(&self, text: &str, value: &T) -> Result<String> {
        let spared = Tree::of(value).map_err(refused)?.words();
        Ok(self
            .scrub_text(text, Place::Value, &spared)?
            .unwrap_or_else(|| text.to_string()))
    }

    /// A model card as an export shows it: redacted in the shape it is
    /// printed, its `card_hash` taken over the content shown, so an
    /// exported card verifies and its hash depends on nothing withheld.
    pub(crate) fn model_card_as_shown(&self, card: &ModelCard) -> Result<ModelCard> {
        let shown = self.redact_typed(card)?;
        let mut out = ModelCard::new(shown.content);
        out.pointers = shown.pointers;
        Ok(out)
    }

    /// A licensed card as an export shows it
    /// ([`model_card_as_shown`](Self::model_card_as_shown)), its
    /// `licences_hash` too.
    pub(crate) fn card_as_shown(&self, card: &LicensedModelCard) -> Result<LicensedModelCard> {
        let shown = self.redact_typed(card)?;
        let mut model = ModelCard::new(shown.card.content);
        model.pointers = shown.card.pointers;
        Ok(LicensedModelCard::new(model, shown.licences))
    }

    fn redact_value(&self, value: &mut serde_json::Value) -> Result<bool> {
        let none = HashSet::new();
        Ok(match value {
            serde_json::Value::Object(object) => {
                let mut changed = false;
                let keys: Vec<String> = object.keys().cloned().collect();
                for key in keys {
                    if self.scrub_text(&key, Place::Word, &none)?.is_some() {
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
            serde_json::Value::String(text) => match self.scrub_text(text, Place::Value, &none)? {
                Some(scrubbed) => {
                    *text = scrubbed;
                    true
                }
                None => false,
            },
            _ => false,
        })
    }

    /// Scrub every string of `tree` and drop every member whose key names
    /// something withheld; the type's own words are kept. Whether anything
    /// changed.
    fn redact_tree(&self, tree: &mut Tree) -> Result<bool> {
        let none = HashSet::new();
        Ok(match tree {
            Tree::Map(members) => {
                let mut changed = false;
                let mut kept = Vec::with_capacity(members.len());
                for (key, mut value) in members.drain(..) {
                    if !key.word && self.scrub_text(&key.text, Place::Word, &none)?.is_some() {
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
            Tree::Text(text) => match self.scrub_text(text, Place::Value, &none)? {
                Some(scrubbed) => {
                    *text = scrubbed;
                    true
                }
                None => false,
            },
            _ => false,
        })
    }

    /// `text` scrubbed, or `None` when nothing in it is withheld. A word in
    /// `spared` is kept.
    fn scrub_text(
        &self,
        text: &str,
        place: Place,
        spared: &HashSet<String>,
    ) -> Result<Option<String>> {
        let trimmed = text.trim();
        if trimmed.is_empty() || spared.contains(trimmed) {
            return Ok(None);
        }
        if self.whole_withheld(trimmed, place)? {
            return Ok(Some(WITHHELD.to_string()));
        }
        // A JSON pointer (`$/args/~1srv~1ward.edf`) spells a `/` inside a
        // key as `~1`: each of its segments, unescaped, may be a path.
        if text.contains("~1") {
            for segment in text.split('/') {
                let unescaped = segment.replace("~1", "/").replace("~0", "~");
                if unescaped.contains('/')
                    && (self.replace_phrases(&unescaped)?.is_some()
                        || self.replace_paths(&unescaped)?.is_some())
                {
                    return Ok(Some(WITHHELD.to_string()));
                }
            }
        }
        let phrased = self.replace_phrases(text)?;
        let text1 = phrased.as_deref().unwrap_or(text);
        let pathed = self.replace_paths(text1)?;
        let text2 = pathed.as_deref().unwrap_or(text1);
        let tokened = self.replace_tokens(text2, spared)?;
        let text3 = tokened.as_deref().unwrap_or(text2);
        let uncounted = uncount_queue_holds(text3);
        let changed = phrased.is_some() || pathed.is_some() || tokened.is_some();
        Ok((changed || uncounted != text3).then_some(uncounted))
    }

    /// Whether the whole string `text` names something withheld: a hash
    /// (`sha256:` or not), a job, a restricted tenant label, or a registry
    /// record (by its name, id or path, or by a name it shares,
    /// [`name_withheld`](Self::name_withheld)).
    fn whole_withheld(&self, text: &str, place: Place) -> Result<bool> {
        let hash = super::judge::normal_hash(text);
        if is_hex64(&hash) {
            return Ok(!self.allows(Subject::Hash(&hash))?);
        }
        if is_job_id(text) || self.memo.borrow().jobs.contains_key(text) {
            return Ok(!self.allows(Subject::Job(text))?);
        }
        if restricted_label(text, place) {
            return Ok(true);
        }
        self.name_withheld(text)
    }

    /// Whether `text` names a registry record an export withholds: the
    /// record's own name, id or path; or a name it shares (the name before
    /// `@`, a declared source id) that no record an export may show
    /// shares.
    fn name_withheld(&self, text: &str) -> Result<bool> {
        let (mut shared_withheld, mut shown) = (false, false);
        for &(index, naming) in self.registry.records_named(text) {
            if self.record_allowed(index)? {
                shown = true;
            } else if naming == Naming::Identity {
                return Ok(true);
            } else {
                shared_withheld = true;
            }
        }
        Ok(shared_withheld && !shown)
    }

    /// `text` with every withheld registry string that is not one token (a
    /// path, a name with a space or a delimiter) replaced where it stands,
    /// longest first; a path followed by more of a path is replaced with
    /// it. `None` when nothing is.
    fn replace_phrases(&self, text: &str) -> Result<Option<String>> {
        if text.chars().all(is_token_char) {
            return Ok(None);
        }
        let mut candidates: Vec<&str> = Vec::new();
        for run in text.split(|c: char| !is_token_char(c)) {
            if run.is_empty() {
                continue;
            }
            for first in [run, run.trim_end_matches('.')] {
                candidates.extend(self.registry.phrases_from(first).iter().map(String::as_str));
            }
        }
        candidates.extend(self.registry.bare_phrases().iter().map(String::as_str));
        candidates.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        candidates.dedup();
        let mut taken: Vec<Range<usize>> = Vec::new();
        for phrase in candidates {
            // A path may follow any character (`-i/srv/x`, `file:///srv/x`);
            // a name begins a word.
            let path = phrase.starts_with('/');
            let mut verdict = None;
            for (at, _) in text.match_indices(phrase) {
                let mut end = at + phrase.len();
                if (!path && !starts_word(text, at))
                    || !ends_word(text, end)
                    || taken.iter().any(|r| r.start < end && at < r.end)
                {
                    continue;
                }
                let withheld = match verdict {
                    Some(withheld) => withheld,
                    None => *verdict.insert(self.name_withheld(phrase)?),
                };
                if !withheld {
                    break;
                }
                if path
                    && let Some(rest) = paths_in(&text[end..]).first()
                    && rest.start == 0
                {
                    end += rest.end;
                }
                taken.push(at..end);
            }
        }
        Ok(splice(text, taken))
    }

    /// `text` with every absolute path an export withholds replaced
    /// ([`path_withheld`](Self::path_withheld)). `None` when none is.
    fn replace_paths(&self, text: &str) -> Result<Option<String>> {
        let mut taken = Vec::new();
        for range in paths_in(text) {
            if self.path_withheld(&text[range.clone()])? {
                taken.push(range);
            }
        }
        Ok(splice(text, taken))
    }

    /// `text` with every token an export withholds replaced, and every
    /// restricted tenant label with its domain. A word in `spared` and the
    /// marker [`WITHHELD`] are kept. `None` when nothing is replaced.
    fn replace_tokens(&self, text: &str, spared: &HashSet<String>) -> Result<Option<String>> {
        let spans = token_spans(text);
        let mut taken = Vec::new();
        let mut i = 0;
        while i < spans.len() {
            let span = spans[i].clone();
            if let Some(end) = label_end(text, &span) {
                taken.push(span.start..end);
                while i < spans.len() && spans[i].start < end {
                    i += 1;
                }
                continue;
            }
            i += 1;
            let token = &text[span.clone()];
            // A token at the end of a sentence keeps its `.`.
            let bare = token.trim_end_matches('.');
            let marker = token == "withheld"
                && text[..span.start].ends_with('[')
                && text[span.end..].starts_with(']');
            if marker || bare.is_empty() || spared.contains(token) || spared.contains(bare) {
                continue;
            }
            if self.token_withheld(bare)? {
                taken.push(span.start..span.start + bare.len());
            } else if bare.len() < token.len() && self.token_withheld(token)? {
                taken.push(span);
            }
        }
        Ok(splice(text, taken))
    }

    fn token_withheld(&self, token: &str) -> Result<bool> {
        if self.whole_withheld(token, Place::Word)? {
            return Ok(true);
        }
        // A registry record's own string is judged whole: `tuh@v3` of a
        // record an export may show is not split at `@`.
        if !self.registry.records_named(token).is_empty() {
            return Ok(false);
        }
        if token.contains('@') {
            for part in token.split('@') {
                let part = part.trim_end_matches('.');
                if !part.is_empty() && self.whole_withheld(part, Place::Word)? {
                    return Ok(true);
                }
            }
        }
        // A job id inside a longer token: `<job>.log`, `blut-<job>-0`,
        // `l-<job>`.
        for job in job_ids_in(token) {
            if !self.allows(Subject::Job(job))? {
                return Ok(true);
            }
        }
        // Hex runs inside the token, 8 or more characters: a hash, a hash
        // with more hex glued on, or the prefix of one (a rendered view
        // shows 12 characters).
        for run in token
            .split(|c: char| !c.is_ascii_hexdigit())
            .filter(|run| run.len() >= 8)
        {
            if run.len() >= 64 {
                for start in 0..=run.len() - 64 {
                    if !self.allows(Subject::Hash(&run[start..start + 64]))? {
                        return Ok(true);
                    }
                }
                continue;
            }
            if self.prefix_withheld(run)? {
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

/// Whether `text` is a restricted tenant label: a restricted project with a
/// domain (`clinical/icu`), or, standing alone as a value, a bare
/// restricted project (`clinical`).
fn restricted_label(text: &str, place: Place) -> bool {
    if text.is_empty() {
        return false;
    }
    crate::tenant::Tenant::parse(text)
        .is_some_and(|t| t.is_restricted() && (place == Place::Value || t.domain().is_some()))
}

/// The end of the restricted tenant label that begins with the token at
/// `span` and continues with `/` and a domain (`clinical/icu`), if one does.
fn label_end(text: &str, span: &Range<usize>) -> Option<usize> {
    let rest = text[span.end..].strip_prefix('/')?;
    let len = rest
        .find(|c: char| !is_token_char(c) || c == '@')
        .unwrap_or(rest.len());
    let domain = rest[..len].trim_end_matches('.');
    if domain.is_empty() {
        return None;
    }
    let end = span.end + 1 + domain.len();
    restricted_label(&text[span.start..end], Place::Word).then_some(end)
}

/// The byte ranges of the tokens of `text`: maximal runs of
/// [`is_token_char`].
fn token_spans(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = None;
    for (at, c) in text.char_indices() {
        match (is_token_char(c), start) {
            (true, None) => start = Some(at),
            (false, Some(s)) => {
                out.push(s..at);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push(s..text.len());
    }
    out
}

/// The job ids inside `token`, wherever they start.
fn job_ids_in(token: &str) -> impl Iterator<Item = &str> {
    (0..token.len().saturating_sub(24))
        .filter_map(move |at| token.get(at..at + 25))
        .filter(|window| is_job_id(window))
}

/// Whether a word may begin at byte `at` of `text`: no token character
/// before it.
fn starts_word(text: &str, at: usize) -> bool {
    text[..at]
        .chars()
        .next_back()
        .is_none_or(|c| !is_token_char(c))
}

/// Whether a word or a path component may end at byte `end` of `text`: what
/// follows is no token character, or only `.`s before one (the end of a
/// sentence).
fn ends_word(text: &str, end: usize) -> bool {
    text[end..]
        .split(|c: char| !is_token_char(c))
        .next()
        .is_none_or(|run| run.chars().all(|c| c == '.'))
}

/// `text` with each range of `taken` replaced by [`WITHHELD`]; `None` when
/// `taken` is empty. The ranges do not overlap.
fn splice(text: &str, mut taken: Vec<Range<usize>>) -> Option<String> {
    if taken.is_empty() {
        return None;
    }
    taken.sort_by_key(|r| r.start);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for range in taken {
        out.push_str(&text[last..range.start]);
        out.push_str(WITHHELD);
        last = range.end;
    }
    out.push_str(&text[last..]);
    Some(out)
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

    #[test]
    fn a_job_id_is_found_wherever_it_starts_in_a_token() {
        let job = "20260101-000000-000000009";
        for token in [
            job.to_string(),
            format!("blut-{job}-0"),
            format!("l-{job}"),
            format!("{job}.log"),
            format!("x_{job}_y"),
        ] {
            assert_eq!(super::job_ids_in(&token).collect::<Vec<_>>(), [job]);
        }
        assert_eq!(super::job_ids_in("20260101-000000").count(), 0);
    }

    #[test]
    fn a_label_runs_to_the_end_of_its_domain() {
        let text = "tenant Clinical/ICU. and clinical alone, restricted/x@y";
        let ends: Vec<_> = super::token_spans(text)
            .iter()
            .filter_map(|s| super::label_end(text, s).map(|e| &text[s.start..e]))
            .collect();
        assert_eq!(ends, ["Clinical/ICU", "restricted/x"]);
    }

    #[test]
    fn word_edges_allow_a_sentence_end_only() {
        let text = "on Ward 7 ICU. Ward 7 ICU2 Ward 7 ICU.edf";
        assert!(super::ends_word(text, 13));
        assert!(!super::ends_word(text, 25));
        assert!(!super::ends_word(text, text.len() - 4));
        assert!(super::starts_word(text, 3));
        assert!(!super::starts_word("xWard", 1));
    }
}
