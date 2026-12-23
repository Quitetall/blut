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
//!   on Ward 7 ICU`);
//! - a path inside such a record's directory, and any other absolute path a
//!   withheld record or a withheld job's directory holds, to the end of its
//!   argument: a file name may hold spaces and brackets, so it runs to a
//!   quote, a line end, a markup bracket, a closing bracket it did not open,
//!   or white space before another argument (a flag, a path, a URL);
//! - a withheld job id, also glued into a longer token (`after:<job>`,
//!   `blut-<job>-0`, `l-<job>`);
//! - a withheld hash, and its first 8 or more characters, wherever they
//!   stand in a run of hex (`<hash>00`, `00<hash>`, `<prefix>00`), 12 or
//!   more after other hex (`00<prefix>`);
//! - a restricted tenant label with its domain (`clinical/icu`), also after
//!   an `@` (`alice@clinical/icu`).
//!
//! A path inside a directory withheld only for the restricted records it
//! holds is judged on its own: an open file there is shown, and so is the
//! directory's name where it is that path's own component.
//!
//! A path may be written many ways, and every way is read as the one the
//! registry records (`Projection`): percent-encoded (`EEG%20Exports`),
//! shell-escaped (`EEG\ Exports`), as a `file://` URL, with `//`, `/./` or
//! `/x/..` in it. What is replaced is the text as it was written, and that
//! text is read as written too: reading folds `/x/..` across the whole of
//! what follows the last `/`, and must not fold away a withheld path or job
//! id a later `..` follows.
//!
//! A record's name before `@` and the source ids it declares may be shared
//! with other records: such a string is withheld only when no record it
//! names may be shown (`tuh` and `tuh@v3` stay beside a withheld `tuh@v1`).
//! The bare words `clinical` and `restricted` are a tenant label where they
//! stand whole as data, a value or a map's key; inside text they are words
//! (a licence's name). A view serialized from its type keeps the type's own
//! words, its field and variant names, a flattened struct's field names and
//! an internally tagged enum's tag ([`super::tree`]): they name nothing,
//! whatever a record is called.
//!
//! An object member whose key names something withheld is dropped whole.
//! JSON keeps its key order, and nothing but the replaced strings changes.

use std::collections::{BTreeSet, HashSet};
use std::ops::Range;

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::snapshot::{Naming, canonical};
use super::tree::Tree;
use super::{ExportBoundary, Subject, refused};
use crate::custody::Authorities;
use crate::error::Result;
use crate::lineage_db::bridge::{is_hex64, is_job_id};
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
    /// A whole string of data: a value, a map's key, a whole text. A bare
    /// restricted project is a tenant label.
    Value,
    /// A word inside running text: a bare restricted project is a word.
    Word,
}

impl ExportBoundary<'_> {
    /// Scrub every string of `value` (module docs), and drop every object
    /// member whose key names something withheld. Every key of an untyped
    /// value is data: a typed value goes through
    /// [`redact_typed`](Self::redact_typed) or
    /// [`export_json`](Self::export_json).
    pub fn redact(&self, value: &mut serde_json::Value) -> Result<()> {
        self.redact_value(value).map(|_| ())
    }

    /// `value` through [`redact`](Self::redact): what an export of it may
    /// show, as the same type. The type's own words are kept (module docs).
    /// Refused when the redacted value no longer reads as `T`.
    pub fn redact_typed<T: Serialize + DeserializeOwned>(&self, value: &T) -> Result<T> {
        let mut tree = Tree::of(value).map_err(refused)?;
        self.redact_tree(&mut tree)?;
        let json = serde_json::to_value(&tree).map_err(refused)?;
        serde_json::from_value(json).map_err(refused)
    }

    /// `value` as compact JSON, through [`redact`](Self::redact) with the
    /// type's own words kept: what `serde_json` writes for it, but for the
    /// strings replaced and the members dropped.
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

    /// What an export of `value` rendered as text shows: `value` through
    /// [`redact_typed`](Self::redact_typed), rendered by `render`, and the
    /// rendering scrubbed with the words of the value's type kept where they
    /// stand (a trial's role, a queue node's state). The redacted value is
    /// what is rendered: no data is left in it that spells such a word and
    /// names something withheld, so keeping the words keeps nothing else.
    pub fn export_rendered<T: Serialize + DeserializeOwned>(
        &self,
        value: &T,
        render: impl FnOnce(&T) -> String,
    ) -> Result<String> {
        let shown = self.redact_typed(value)?;
        let spared = Tree::of(&shown).map_err(refused)?.words();
        let text = render(&shown);
        Ok(self
            .scrub_text(&text, Place::Value, &spared)?
            .unwrap_or(text))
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
                    if self.scrub_text(&key, Place::Value, &none)?.is_some() {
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
    /// something withheld; the type's own words are kept, and every other
    /// key is judged whole, as data. Whether anything changed.
    fn redact_tree(&self, tree: &mut Tree) -> Result<bool> {
        let none = HashSet::new();
        Ok(match tree {
            Tree::Map(members) => {
                let mut changed = false;
                let mut kept = Vec::with_capacity(members.len());
                for (key, mut value) in members.drain(..) {
                    if !key.word && self.scrub_text(&key.text, Place::Value, &none)?.is_some() {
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
        let view = Projection::of(text);
        if self.whole_withheld(trimmed, place)?
            || (view.text != text && self.whole_withheld(view.text.trim(), place)?)
        {
            return Ok(Some(WITHHELD.to_string()));
        }
        // A JSON pointer (`$/args/~1srv~1ward.edf`) spells a `/` inside a
        // key as `~1`: each of its segments, unescaped, may be a path.
        if text.contains("~1") {
            for segment in text.split('/') {
                let unescaped = segment.replace("~1", "/").replace("~0", "~");
                if unescaped.contains('/')
                    && (!self.withheld_in(&unescaped, spared)?.is_empty()
                        || !self
                            .withheld_in(&Projection::of(&unescaped).text, spared)?
                            .is_empty())
                {
                    return Ok(Some(WITHHELD.to_string()));
                }
            }
        }
        // The text as written is read too: the projection reads all after a
        // path's last `/` as one component, so a later `..` folds away a
        // withheld path or job id before it (`--data=<dir> && cd ../..`).
        let mut taken = view.original(self.withheld_in(&view.text, spared)?);
        if view.text != text {
            taken.extend(self.withheld_in(text, spared)?);
            taken = merged(taken);
        }
        let spliced = splice(text, taken);
        let replaced = spliced.as_deref().unwrap_or(text);
        let uncounted = uncount_queue_holds(replaced);
        Ok((spliced.is_some() || uncounted != replaced).then_some(uncounted))
    }

    /// Whether the whole string `text` names something withheld: a hash an
    /// authority knows (`sha256:` or not), a job, a restricted tenant label, or a registry
    /// record (by its name, id or path, or by a name it shares,
    /// [`name_withheld`](Self::name_withheld)).
    fn whole_withheld(&self, text: &str, place: Place) -> Result<bool> {
        self.whole_withheld_at(text, place, None)
    }

    /// [`whole_withheld`](Self::whole_withheld), but where `text` is the last
    /// component of the path `at` an export shows, the record at `at` does
    /// not withhold it ([`take_tokens`](Self::take_tokens)).
    fn whole_withheld_at(&self, text: &str, place: Place, at: Option<&str>) -> Result<bool> {
        let hash = super::judge::normal_hash(text);
        if is_hex64(&hash) {
            return self.known_hash_withheld(&hash);
        }
        if is_job_id(text) || self.memo.borrow().jobs.contains_key(text) {
            return Ok(!self.allows(Subject::Job(text))?);
        }
        if restricted_label(text, place) {
            return Ok(true);
        }
        self.name_withheld(text, at)
    }

    /// Whether `text` names a registry record an export withholds: the
    /// record's own name, id or path; or a name it shares (the name before
    /// `@`, a declared source id) that no record an export may show
    /// shares. Where `text` is the last component of the path `at` an export
    /// shows, the record at `at` does not withhold it: that record is
    /// withheld for what it holds elsewhere, and its path is the start of one
    /// an export may show ([`path_withheld`](Self::path_withheld)).
    fn name_withheld(&self, text: &str, at: Option<&str>) -> Result<bool> {
        let (mut shared_withheld, mut shown) = (false, false);
        for (index, naming) in self.registry.records_named(text) {
            if at.is_some_and(|at| self.record_lies_at(index, at)) {
                continue;
            }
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

    /// The ranges of `text` an export withholds (module docs), as they are
    /// found: they may overlap.
    fn withheld_in(&self, text: &str, spared: &HashSet<String>) -> Result<Vec<Range<usize>>> {
        let mut taken = Vec::new();
        self.take_phrases(text, &mut taken)?;
        let shown = self.take_paths(text, &mut taken)?;
        self.take_tokens(text, spared, &shown, &mut taken)?;
        Ok(taken)
    }

    /// Take every withheld registry string of `text` that is not one token
    /// (a path, a name with a space or a delimiter), longest first; a
    /// directory's with the path inside it that follows ([`child_end`]).
    /// A path inside a directory withheld only for the restricted records it
    /// holds is judged on its own ([`path_withheld`](Self::path_withheld)):
    /// an open file there is shown, the directory's path with it.
    fn take_phrases(&self, text: &str, taken: &mut Vec<Range<usize>>) -> Result<()> {
        if text.chars().all(is_token_char) {
            return Ok(());
        }
        let mut candidates: Vec<String> = self
            .registry
            .spellings()
            .filter(|phrase| !phrase.chars().all(is_token_char) && text.contains(phrase.as_str()))
            .collect();
        candidates.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        candidates.dedup();
        for phrase in &candidates {
            let phrase = phrase.as_str();
            // A path may follow any character (`-i/srv/x`, `x=/srv/x`); a
            // name begins a word.
            let path = phrase.starts_with('/');
            let mut verdict = None;
            for (at, _) in text.match_indices(phrase) {
                let end = at + phrase.len();
                if (!path && !starts_word(text, at))
                    || !ends_word(text, end)
                    || taken.iter().any(|r| r.start < end && at < r.end)
                {
                    continue;
                }
                let withheld = match verdict {
                    Some(withheld) => withheld,
                    None => *verdict.insert(self.name_withheld(phrase, None)?),
                };
                if !withheld {
                    break;
                }
                if path && text[end..].starts_with('/') {
                    let child = child_end(text, at, end);
                    if self.covers_inside_of(phrase)? || self.path_withheld(&text[at..child])? {
                        taken.push(at..child);
                    }
                } else {
                    taken.push(at..end);
                }
            }
        }
        Ok(())
    }

    /// Whether a withheld record the path `phrase` names withholds every
    /// path inside its own ([`record_covers`](Self::record_covers)), also one
    /// written to step out of it again (`<dir>/../x`).
    fn covers_inside_of(&self, phrase: &str) -> Result<bool> {
        for (index, _) in self.registry.records_named(phrase) {
            if self.record_covers(index)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Take every absolute path of `text` an export withholds
    /// ([`path_withheld`](Self::path_withheld)), to the end of its argument
    /// ([`child_end`]): the path found stops at the first space. The paths
    /// it shows, for [`take_tokens`](Self::take_tokens).
    fn take_paths(&self, text: &str, taken: &mut Vec<Range<usize>>) -> Result<Vec<Range<usize>>> {
        let mut shown = Vec::new();
        for range in paths_in(text) {
            if taken
                .iter()
                .any(|r| r.start <= range.start && range.start < r.end)
            {
                continue;
            }
            if self.path_withheld(&text[range.clone()])? {
                taken.push(range.start..child_end(text, range.start, range.end));
            } else {
                shown.push(range);
            }
        }
        Ok(shown)
    }

    /// Take every token of `text` an export withholds, and every restricted
    /// tenant label with its domain. A word in `spared` and the marker
    /// [`WITHHELD`] are kept. A token that is a whole component of a path in
    /// `shown` (an export shows it) does not withhold the name of the record
    /// at that component's own path ([`name_withheld`](Self::name_withheld)).
    fn take_tokens(
        &self,
        text: &str,
        spared: &HashSet<String>,
        shown: &[Range<usize>],
        taken: &mut Vec<Range<usize>>,
    ) -> Result<()> {
        let spans = token_spans(text);
        let mut i = 0;
        while i < spans.len() {
            let span = spans[i].clone();
            i += 1;
            // A label begins the token, or follows its last `@`
            // (`alice@clinical/icu`).
            let label = text[span.clone()]
                .rfind('@')
                .map_or(span.start, |at| span.start + at + 1);
            if label < span.end
                && let Some(end) = label_end(text, &(label..span.end))
            {
                taken.push(label..end);
                while i < spans.len() && spans[i].start < end {
                    i += 1;
                }
                continue;
            }
            if taken
                .iter()
                .any(|r| r.start <= span.start && span.end <= r.end)
            {
                continue;
            }
            let token = &text[span.clone()];
            // A token at the end of a sentence keeps its `.`.
            let bare = token.trim_end_matches('.');
            let marker = token == "withheld"
                && text[..span.start].ends_with('[')
                && text[span.end..].starts_with(']');
            if marker || bare.is_empty() || spared.contains(token) || spared.contains(bare) {
                continue;
            }
            let bare_end = span.start + bare.len();
            let at = shown
                .iter()
                .find(|path| {
                    path.start < span.start
                        && bare_end <= path.end
                        && text[..span.start].ends_with('/')
                        && (bare_end == path.end || text[bare_end..].starts_with('/'))
                })
                .map(|path| &text[path.start..bare_end]);
            if self.token_withheld(bare, at)? {
                taken.push(span.start..bare_end);
            } else if bare.len() < token.len() && self.token_withheld(token, None)? {
                taken.push(span);
            }
        }
        Ok(())
    }

    /// Whether `token` names something withheld, whole or in part (a name
    /// after `@`, a job id inside it, a hash or the prefix of one); `at` as
    /// [`whole_withheld_at`](Self::whole_withheld_at) has it.
    fn token_withheld(&self, token: &str, at: Option<&str>) -> Result<bool> {
        if self.whole_withheld_at(token, Place::Word, at)? {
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
        // Hex runs inside the token, 8 or more characters.
        for run in token
            .split(|c: char| !c.is_ascii_hexdigit())
            .filter(|run| run.len() >= 8)
        {
            if self.hex_withheld(run)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the hex run `run` holds a hash an export withholds, or its
    /// first 8 or more characters at the start of the run, or 12 or more
    /// after other hex: a hash, a hash with more hex glued on either side, a
    /// rendered view's 12-character prefix. A prefix is withheld when a hash
    /// it begins is withheld and no hash it begins may be shown. The hashes
    /// judged are those an authority knows (the index, the model registry,
    /// the dataset registry, this boundary's judgements) whose first 8
    /// characters occur in the run (the index's through its indexes, but an
    /// edge's input: [`Authorities::hashes_known_with_prefix`] of each 8
    /// characters of it).
    ///
    /// A run that is a whole hash an authority knows (an artifact, an
    /// edge's input or output, a registered record or model) is judged by
    /// itself first, by indexed look-ups of it alone: withheld unless the
    /// predicate allows it. Such a hash holds another's prefix only by
    /// chance: 12 characters after other hex, or a shared start, which it
    /// begins too. A whole hash no authority knows is no subject of the
    /// predicate here (a digest over emitted content, such as a card's
    /// hash); it is judged by the prefixes it holds.
    fn hex_withheld(&self, run: &str) -> Result<bool> {
        let run = run.to_ascii_lowercase();
        if is_hex64(&run) && self.hash_known(&run)? {
            return Ok(!self.allows(Subject::Hash(&run))?);
        }
        let mut known = Vec::new();
        for at in 0..=run.len().saturating_sub(8) {
            if let Some(head) = run.get(at..at + 8) {
                known.extend(self.hashes_known_with_prefix(head)?);
            }
        }
        let judged: Vec<String> = self
            .memo
            .borrow()
            .hashes
            .keys()
            .filter(|hash| hash.get(..8).is_some_and(|head| run.contains(head)))
            .cloned()
            .collect();
        known.extend(judged);
        for hash in &mut known {
            hash.make_ascii_lowercase();
        }
        known.retain(|hash| {
            hash.get(..8)
                .is_some_and(|head| head.bytes().all(|b| b.is_ascii_hexdigit()))
        });
        known.sort();
        known.dedup();
        // The prefixes of them the run holds: from each place a hash's first
        // 8 characters stand, as far as the run agrees with it.
        let mut prefixes = BTreeSet::new();
        for hash in &known {
            let head = &hash[..8];
            let mut from = 0;
            while let Some(found) = run[from..].find(head) {
                let at = from + found;
                let agree = run.as_bytes()[at..]
                    .iter()
                    .zip(hash.as_bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                // After other hex, a rendered prefix's 12 characters: 8
                // would agree with some hash by chance in a long run.
                let least = if at == 0 { 8 } else { 12 };
                if agree >= least {
                    prefixes.insert(&run[at..at + agree]);
                }
                from = at + 1;
            }
        }
        for prefix in prefixes {
            let (mut withheld, mut shown) = (false, false);
            for hash in known.iter().filter(|hash| hash.starts_with(prefix)) {
                if self.hash_verdict(hash)?.name_ok {
                    shown = true;
                } else {
                    withheld = true;
                }
            }
            if withheld && !shown {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether an export withholds the absolute path `raw`: reading it
    /// would read what is withheld ([`path_fails`](Self::path_fails)).
    fn path_withheld(&self, raw: &str) -> Result<bool> {
        Ok(self.path_fails(std::path::Path::new(raw), None)?.is_some())
    }

    /// Whether the record `index` lies at the path `at`, as written or
    /// canonical.
    fn record_lies_at(&self, index: usize, at: &str) -> bool {
        let at = std::path::Path::new(at);
        self.registry.records_at(at).contains(&index)
            || self.registry.records_at(&canonical(at)).contains(&index)
    }

    /// Whether the whole hash `hash` (lowercase) is one an authority knows
    /// and the predicate withholds. A hash no authority knows is no subject
    /// here: a digest over emitted content, such as a card's hash.
    fn known_hash_withheld(&self, hash: &str) -> Result<bool> {
        Ok(self.hash_known(hash)? && !self.allows(Subject::Hash(hash))?)
    }

    /// Whether an authority knows the hash `hash` (lowercase): it holds it
    /// ([`hash_held`](Self::hash_held)), or the index records it as an
    /// edge's input.
    fn hash_known(&self, hash: &str) -> Result<bool> {
        Ok(self.hash_held(hash)? || !self.lineage.consumers_of(hash).map_err(refused)?.is_empty())
    }

    /// Whether an authority holds the hash `hash` (lowercase): the model
    /// registry, the dataset registry, or the index as an artifact or an
    /// edge's output. Indexed look-ups of `hash` alone.
    fn hash_held(&self, hash: &str) -> Result<bool> {
        Ok(!self.models.tenants_of(hash).is_empty()
            || self.registry.records_with_sha(hash).next().is_some()
            || !self.lineage.producers_of(hash).map_err(refused)?.is_empty())
    }
}

/// Whether `c` ends an absolute path inside running text.
fn ends_path(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '"' | '\''
                | '`'
                | ','
                | ';'
                | ':'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '<'
                | '>'
                | '|'
                | '='
        )
}

/// Whether `text` ends with the ASCII `suffix`, any case.
fn ends_with_ci(text: &str, suffix: &str) -> bool {
    text.len() >= suffix.len()
        && text.as_bytes()[text.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Whether a word may start right after `before`.
fn word_starts_after(before: &str) -> bool {
    before.chars().next_back().is_none_or(ends_path)
}

/// Whether the `/` that follows `before` starts an absolute path because of
/// a prefix that names one: `file://`, `file://localhost`, `@` or a glued
/// short flag (`-i/srv/x.edf`), each at the start of a word.
fn prefixed_path_start(before: &str) -> bool {
    for prefix in ["file://", "file://localhost"] {
        if ends_with_ci(before, prefix) {
            return word_starts_after(&before[..before.len() - prefix.len()]);
        }
    }
    match before.as_bytes() {
        [.., b'@'] => word_starts_after(&before[..before.len() - 1]),
        [.., b'-', flag] if flag.is_ascii_alphabetic() => {
            word_starts_after(&before[..before.len() - 2])
        }
        _ => false,
    }
}

/// The byte ranges of the absolute paths inside `text`: a `/` at the start
/// of a word, after a run of slashes that starts one other than after `:`,
/// or after a prefix ([`prefixed_path_start`]), up to the next delimiter;
/// trailing `.` and `,` are not part of a path.
fn paths_in(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut prev: Option<char> = None;
    let mut slash_run_starts_word = false;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if c != '/' {
            prev = Some(c);
            continue;
        }
        if prev != Some('/') {
            slash_run_starts_word = prev.is_none_or(|p| ends_path(p) && p != ':');
        }
        let starts = chars
            .peek()
            .is_some_and(|&(_, next)| next != '/' && !ends_path(next))
            && (prev.is_none_or(ends_path)
                || (prev == Some('/') && slash_run_starts_word)
                || prefixed_path_start(&text[..at]));
        if !starts {
            prev = Some(c);
            continue;
        }
        let mut end = text.len();
        let mut last = c;
        while let Some(&(i, next)) = chars.peek() {
            if ends_path(next) {
                end = i;
                break;
            }
            last = next;
            chars.next();
        }
        let path = text[at..end].trim_end_matches(['.', ',']);
        if path.len() > 1 {
            out.push(at..at + path.len());
        }
        prev = Some(last);
    }
    out
}

/// Whether `text` is a restricted tenant label: a restricted project with a
/// domain (`clinical/icu`), or, standing whole as data, a bare restricted
/// project (`clinical`).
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

/// The end of the withheld path that begins at `start` of `text`, where it
/// runs on at `end` (a directory's child, a path cut at a space). A file
/// name may hold spaces and brackets, so the path runs to the end of its
/// argument: up to a quote (`'` only when one opened it), a line end, a
/// markup bracket, a closing bracket it did not open, or white space or a
/// list separator before another argument ([`starts_argument`]). A
/// sentence's end is not part of it.
fn child_end(text: &str, start: usize, end: usize) -> usize {
    let quoted = text[..start].ends_with('\'');
    let mut depth = 0usize;
    let mut stop = text.len();
    for (i, c) in text[end..].char_indices() {
        let at = end + i;
        let rest = &text[at + c.len_utf8()..];
        let ends = match c {
            '"' | '`' | '<' | '>' | '|' => true,
            '\'' => quoted,
            '(' | '[' | '{' => {
                depth += 1;
                false
            }
            ')' | ']' | '}' => match depth.checked_sub(1) {
                Some(open) => {
                    depth = open;
                    false
                }
                None => true,
            },
            ',' | ';' | ':' | '=' => starts_argument(rest),
            c if c.is_control() => true,
            c if c.is_whitespace() => starts_argument(rest.trim_start()),
            _ => false,
        };
        if ends {
            stop = at;
            break;
        }
    }
    let path = text[end..stop]
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':'));
    end + path.len()
}

/// Whether `rest` is empty or begins another argument: a flag (`--x`, `-x`),
/// a path (`/x`, `~/x`), a URL (`https://x`).
fn starts_argument(rest: &str) -> bool {
    let mut chars = rest.chars();
    match chars.next() {
        None | Some('/') => true,
        Some('~') => matches!(chars.next(), None | Some('/')),
        Some('-') => match chars.next() {
            Some('-') => chars.next().is_some_and(|c| c.is_ascii_alphabetic()),
            Some(c) if c.is_ascii_alphabetic() => {
                chars.next().is_none_or(|c| !c.is_ascii_alphabetic())
            }
            _ => false,
        },
        Some(c) if c.is_ascii_alphabetic() => rest.find("://").is_some_and(|at| {
            rest[..at]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        }),
        _ => false,
    }
}

/// A text as the backstop reads it for identifiers, and where each of its
/// bytes came from. A path can be written many ways; each is read as the
/// registry records it:
///
/// - percent-encoded bytes decoded (`EEG%20Exports`, `clinical%2Ficu`);
/// - a character escaped with `\` unescaped (`EEG\ Exports`);
/// - a `file://` URL read as its path;
/// - `//` read as `/` (but a URL's `://`), `/./` as `/`, and `/x/..` folded
///   away, as the registry's lexical form of a path reads them.
///
/// What is found in it is replaced in the text as written
/// ([`original`](Self::original)).
struct Projection {
    text: String,
    /// The bytes of the original each byte of `text` stands for.
    from: Vec<Range<usize>>,
}

impl Projection {
    fn of(original: &str) -> Self {
        let units = decoded(original);
        let mut out = Self {
            text: String::with_capacity(original.len()),
            from: Vec::with_capacity(original.len()),
        };
        let is = |k: usize, c: char| units.get(k).is_some_and(|u| u.0 == c);
        let mut k = 0;
        while k < units.len() {
            let (c, range) = (units[k].0, units[k].1.clone());
            if file_url_at(&units, k) {
                k += 7;
                continue;
            }
            if c == '/' {
                if out.text.ends_with('/') && !out.text.ends_with(":/") {
                    if let Some(last) = out.from.last_mut() {
                        last.end = range.end;
                    }
                    k += 1;
                    continue;
                }
                if is(k + 1, '.') && is(k + 2, '/') {
                    out.push(c, range);
                    k += 2;
                    continue;
                }
                if is(k + 1, '.')
                    && is(k + 2, '.')
                    && units
                        .get(k + 3)
                        .is_none_or(|u| u.0 == '/' || u.0.is_whitespace())
                    && out.pop_component()
                {
                    k += 3;
                    continue;
                }
            }
            out.push(c, range);
            k += 1;
        }
        out
    }

    fn push(&mut self, c: char, range: Range<usize>) {
        self.text.push(c);
        for _ in 0..c.len_utf8() {
            self.from.push(range.clone());
        }
    }

    /// Drop the last component of the path `text` ends with, `..` folding
    /// it: whether there was one.
    fn pop_component(&mut self) -> bool {
        let Some(slash) = self.text.rfind('/') else {
            return false;
        };
        let component = &self.text[slash + 1..];
        if component.is_empty()
            || component == "."
            || component == ".."
            || component
                .chars()
                .any(|c| c.is_control() || matches!(c, '"' | '\'' | '`' | '<' | '>'))
        {
            return false;
        }
        self.text.truncate(slash);
        self.from.truncate(slash);
        true
    }

    /// The ranges of the original the ranges `taken` of the projection
    /// stand for ([`merged`]).
    fn original(&self, taken: Vec<Range<usize>>) -> Vec<Range<usize>> {
        merged(
            taken
                .into_iter()
                .filter(|r| r.start < r.end)
                .map(|r| self.from[r.start].start..self.from[r.end - 1].end)
                .collect(),
        )
    }
}

/// `ranges` in order, those that overlap or touch merged, empty ones
/// dropped.
fn merged(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.retain(|r| r.start < r.end);
    ranges.sort_by_key(|r| r.start);
    let mut out: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match out.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => out.push(range),
        }
    }
    out
}

/// Whether a `file://` URL of an absolute path begins at unit `k`.
fn file_url_at(units: &[(char, Range<usize>)], k: usize) -> bool {
    (k == 0 || !is_token_char(units[k - 1].0))
        && units.get(k..k + 7).is_some_and(|scheme| {
            scheme
                .iter()
                .map(|u| u.0.to_ascii_lowercase())
                .eq("file://".chars())
        })
        && units.get(k + 7).is_some_and(|u| u.0 == '/')
}

/// The characters of `text` with percent-encoded bytes decoded (as far as
/// they are UTF-8) and a character escaped by `\` unescaped, each with the
/// bytes of `text` it was written as.
fn decoded(text: &str) -> Vec<(char, Range<usize>)> {
    let bytes = text.as_bytes();
    let hex = |b: u8| (b as char).to_digit(16);
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let (mut raw, mut ends) = (Vec::new(), Vec::new());
            let mut j = i;
            while let (Some(&b'%'), Some(high), Some(low)) = (
                bytes.get(j),
                bytes.get(j + 1).and_then(|&b| hex(b)),
                bytes.get(j + 2).and_then(|&b| hex(b)),
            ) {
                raw.push((high * 16 + low) as u8);
                j += 3;
                ends.push(j);
            }
            let valid = match std::str::from_utf8(&raw) {
                Ok(valid) => valid,
                Err(e) => std::str::from_utf8(&raw[..e.valid_up_to()]).unwrap_or_default(),
            };
            if !valid.is_empty() {
                let (mut at, mut n) = (i, 0);
                for c in valid.chars() {
                    n += c.len_utf8();
                    out.push((c, at..ends[n - 1]));
                    at = ends[n - 1];
                }
                i = at;
                continue;
            }
        } else if bytes[i] == b'\\'
            && let Some(c) = text[i + 1..].chars().next()
            && (c == ' ' || c.is_ascii_punctuation())
        {
            out.push((c, i..i + 1 + c.len_utf8()));
            i += 1 + c.len_utf8();
            continue;
        }
        let c = text[i..].chars().next().unwrap_or_default();
        out.push((c, i..i + c.len_utf8()));
        i += c.len_utf8();
    }
    out
}

/// `text` with each range of `taken` replaced by [`WITHHELD`]; `None` when
/// `taken` is empty. The ranges are in order and do not overlap.
fn splice(text: &str, taken: Vec<Range<usize>>) -> Option<String> {
    if taken.is_empty() {
        return None;
    }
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
    use super::Projection;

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

    /// Every way of writing a path reads as the path, and what is found in
    /// it maps back to the text as written.
    #[test]
    fn a_projection_reads_a_path_as_the_registry_records_it() {
        for (written, read) in [
            (
                "/srv/EEG%20Exports/rec%20(1).edf",
                "/srv/EEG Exports/rec (1).edf",
            ),
            (
                r"/srv/EEG\ Exports/rec\ (1).edf",
                "/srv/EEG Exports/rec (1).edf",
            ),
            ("loading file:///srv/x.edf", "loading /srv/x.edf"),
            ("FILE:///srv/x.edf", "/srv/x.edf"),
            ("/srv//EEG Exports///rec.edf", "/srv/EEG Exports/rec.edf"),
            ("//srv/x", "/srv/x"),
            ("/srv/./x/./y", "/srv/x/y"),
            ("/srv/open/../icu/x", "/srv/icu/x"),
            ("/srv/a b/../c", "/srv/c"),
            ("https://host/x", "https://host/x"),
            ("profile://x", "profile://x"),
            ("100% sure, %zz, %C3%A9t%C3%A9", "100% sure, %zz, été"),
            ("tenant clinical%2Ficu", "tenant clinical/icu"),
            ("a\\b and \\n", "a\\b and \\n"),
            ("wait... 1..10", "wait... 1..10"),
        ] {
            let view = Projection::of(written);
            assert_eq!(view.text, read, "{written}");
            assert_eq!(view.from.len(), view.text.len(), "{written}");
        }
        // A range of the projection maps back to what was written.
        let written = "--data=file:///srv/EEG%20Exports//a/./b x";
        let view = Projection::of(written);
        let at = view.text.find("/srv").unwrap();
        let end = view.text.find(" x").unwrap();
        let ranges = view.original(std::iter::once(at..end).collect());
        assert_eq!(
            ranges
                .iter()
                .map(|r| &written[r.clone()])
                .collect::<Vec<_>>(),
            ["/srv/EEG%20Exports//a/./b"]
        );
    }

    /// A withheld directory's child runs to the end of its argument, spaces
    /// and brackets included, and no further.
    #[test]
    fn a_child_runs_to_the_end_of_its_argument() {
        let cut = |text: &str| {
            let at = text.find("/d").unwrap();
            let end = super::child_end(text, at, at + 2);
            text[at..end].to_string()
        };
        for (text, child) in [
            (
                "--data=/d/Jane Doe 1999-01-01.edf",
                "/d/Jane Doe 1999-01-01.edf",
            ),
            (
                "--data=/d/Patient 002/rec (1).edf --epochs 3",
                "/d/Patient 002/rec (1).edf",
            ),
            ("x /d/a b.edf -i /open/y", "/d/a b.edf"),
            ("x /d/a b.edf /open/y", "/d/a b.edf"),
            ("x /d/a b.edf, /open/y", "/d/a b.edf"),
            ("x=/d/a b.edf:/open/y", "/d/a b.edf"),
            ("trained on /d/a b.edf.", "/d/a b.edf"),
            ("(see /d/a b.edf) then", "/d/a b.edf"),
            ("<td>/d/a b.edf</td>", "/d/a b.edf"),
            ("\"/d/a b.edf\": 1", "/d/a b.edf"),
            ("'/d/Jane's file.edf' x", "/d/Jane"),
            ("/d/Jane's file.edf", "/d/Jane's file.edf"),
            ("/d/a b.edf\nnext line", "/d/a b.edf"),
            ("/d/a -Doe.edf", "/d/a -Doe.edf"),
            ("/d/a b see https://x", "/d/a b see"),
        ] {
            assert_eq!(cut(text), child, "{text}");
        }
    }
}
