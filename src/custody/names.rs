// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Registry names in running text (docs/EXPORT_BOUNDARY.md §3.3 item 5).
//!
//! [`NameIndex`] finds every spelling of every record
//! ([`super::record_spellings`]: its name, its name before `@`, its id,
//! each source id it declares and its path's base name) in one pass over
//! the text, with an Aho-Corasick automaton:
//!
//! - without case: ASCII letters, and any other letter whose lower case is
//!   one character of the same length, are folded;
//! - at word boundaries: a spelling that begins (ends) with a letter or a
//!   digit matches only where the text has no letter or digit just before
//!   (after) it, so `_`, `-`, `.` and `/` are boundaries;
//! - names of several words (`Ward 7 ICU`) included.
//!
//! An [`super::Authorities`] answers `names_in` with it; the launch judge
//! makes each match a record read.

use std::collections::{BTreeMap, VecDeque};

use super::NameMatch;
use crate::datasets_db::DatasetRecord;

/// Every spelling of a set of records, ready to search text for.
#[derive(Clone, Debug)]
pub struct NameIndex {
    nodes: Vec<Node>,
    /// Each pattern's record id, its length in bytes, and whether its first
    /// and last characters are letters or digits.
    patterns: Vec<Pattern>,
}

#[derive(Clone, Debug)]
struct Pattern {
    record_id: String,
    len: usize,
    word_start: bool,
    word_end: bool,
}

#[derive(Clone, Debug, Default)]
struct Node {
    next: BTreeMap<u8, u32>,
    fail: u32,
    /// The patterns that end here, through the failure links included.
    out: Vec<u32>,
}

impl Default for NameIndex {
    /// The index of no names.
    fn default() -> Self {
        Self::new(std::iter::empty::<(String, String)>())
    }
}

impl NameIndex {
    /// The index of `spellings`, each `(record id, spelling)`. An empty
    /// spelling is left out.
    pub fn new<I, S, T>(spellings: I) -> Self
    where
        I: IntoIterator<Item = (S, T)>,
        S: Into<String>,
        T: AsRef<str>,
    {
        let mut index = Self {
            nodes: vec![Node::default()],
            patterns: Vec::new(),
        };
        for (record_id, spelling) in spellings {
            let spelling = spelling.as_ref();
            if spelling.is_empty() {
                continue;
            }
            let folded = fold(spelling);
            let mut at = 0usize;
            for &b in folded.as_bytes() {
                at = match index.nodes[at].next.get(&b) {
                    Some(&n) => n as usize,
                    None => {
                        index.nodes.push(Node::default());
                        let n = index.nodes.len() - 1;
                        index.nodes[at].next.insert(b, n as u32);
                        n
                    }
                };
            }
            let first = spelling.chars().next();
            let last = spelling.chars().next_back();
            index.patterns.push(Pattern {
                record_id: record_id.into(),
                len: folded.len(),
                word_start: first.is_some_and(char::is_alphanumeric),
                word_end: last.is_some_and(char::is_alphanumeric),
            });
            let id = (index.patterns.len() - 1) as u32;
            index.nodes[at].out.push(id);
        }
        index.link();
        index
    }

    /// The index of every spelling of each of `records`.
    pub fn of_records<'a>(records: impl IntoIterator<Item = &'a DatasetRecord>) -> Self {
        Self::new(records.into_iter().flat_map(|record| {
            super::record_spellings(record)
                .into_iter()
                .map(|spelling| (record.id.clone(), spelling))
        }))
    }

    /// The failure links, breadth first.
    fn link(&mut self) {
        let mut queue = VecDeque::new();
        let roots: Vec<u32> = self.nodes[0].next.values().copied().collect();
        for child in roots {
            self.nodes[child as usize].fail = 0;
            queue.push_back(child);
        }
        while let Some(at) = queue.pop_front() {
            let edges: Vec<(u8, u32)> = self.nodes[at as usize]
                .next
                .iter()
                .map(|(b, n)| (*b, *n))
                .collect();
            for (b, child) in edges {
                let mut fail = self.nodes[at as usize].fail;
                let target = loop {
                    if let Some(&n) = self.nodes[fail as usize].next.get(&b) {
                        break n;
                    }
                    if fail == 0 {
                        break 0;
                    }
                    fail = self.nodes[fail as usize].fail;
                };
                self.nodes[child as usize].fail = target;
                let inherited = self.nodes[target as usize].out.clone();
                self.nodes[child as usize].out.extend(inherited);
                queue.push_back(child);
            }
        }
    }

    /// Every spelling found in `text`, as a byte span of `text`, at word
    /// boundaries and without case.
    pub fn find(&self, text: &str) -> Vec<NameMatch> {
        let folded = fold(text);
        debug_assert_eq!(folded.len(), text.len());
        let mut found = Vec::new();
        let mut at = 0u32;
        for (i, &b) in folded.as_bytes().iter().enumerate() {
            loop {
                if let Some(&n) = self.nodes[at as usize].next.get(&b) {
                    at = n;
                    break;
                }
                if at == 0 {
                    break;
                }
                at = self.nodes[at as usize].fail;
            }
            for &id in &self.nodes[at as usize].out {
                let pattern = &self.patterns[id as usize];
                let end = i + 1;
                let start = end - pattern.len;
                let before = text[..start].chars().next_back();
                let after = text[end..].chars().next();
                if (pattern.word_start && before.is_some_and(char::is_alphanumeric))
                    || (pattern.word_end && after.is_some_and(char::is_alphanumeric))
                {
                    continue;
                }
                found.push(NameMatch {
                    start,
                    end,
                    record_id: pattern.record_id.clone(),
                });
            }
        }
        found
    }
}

/// `text` with each character folded to lower case where that keeps its
/// length in bytes, so byte offsets agree with `text`.
fn fold(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii() {
                return c.to_ascii_lowercase();
            }
            let mut lower = c.to_lowercase();
            match (lower.next(), lower.next()) {
                (Some(l), None) if l.len_utf8() == c.len_utf8() => l,
                _ => c,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(index: &NameIndex, text: &str) -> Vec<(String, String)> {
        index
            .find(text)
            .into_iter()
            .map(|m| (text[m.start..m.end].to_string(), m.record_id))
            .collect()
    }

    fn rows(rows: &[(&str, &str)]) -> Vec<(String, String)> {
        rows.iter()
            .map(|(span, id)| (span.to_string(), id.to_string()))
            .collect()
    }

    #[test]
    fn finds_names_without_case_at_word_boundaries() {
        let index = NameIndex::new([
            ("w", "Ward 7 ICU"),
            ("w", "ward7-icu.edf"),
            ("t", "train"),
            ("u", "Ärzte"),
            ("a", "@v1"),
        ]);
        assert_eq!(
            spans(&index, "trained on Ward 7 ICU."),
            rows(&[("Ward 7 ICU", "w")])
        );
        assert_eq!(
            spans(&index, "read WARD 7 icu first"),
            rows(&[("WARD 7 icu", "w")])
        );
        assert_eq!(spans(&index, "Ward 7 ICUs"), rows(&[]));
        assert_eq!(
            spans(&index, "split=train, my_train/x"),
            rows(&[("train", "t"), ("train", "t")])
        );
        assert_eq!(spans(&index, "retrain trainer"), rows(&[]));
        assert_eq!(
            spans(&index, "/srv/ward7-icu.edf"),
            rows(&[("ward7-icu.edf", "w")])
        );
        assert_eq!(spans(&index, "die ÄRZTE"), rows(&[("ÄRZTE", "u")]));
        // A spelling that begins with a mark needs no boundary there.
        assert_eq!(spans(&index, "tuh@v1"), rows(&[("@v1", "a")]));
    }

    #[test]
    fn overlapping_spellings_are_each_found() {
        let index = NameIndex::new([("a", "ward"), ("b", "ward 7"), ("c", "7")]);
        let mut found = spans(&index, "ward 7");
        found.sort();
        assert_eq!(found, rows(&[("7", "c"), ("ward", "a"), ("ward 7", "b")]));
    }
}
