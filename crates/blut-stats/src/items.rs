// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The table of per-item scores and what makes two of them pair.
//!
//! An [`ItemTable`] is one items file (`blut.items/v1`, docs/SCORECARD.md),
//! checked: ids sorted in byte order and unique, every number finite, no
//! negative weight, and the same metrics on every line.

use std::collections::BTreeMap;

use blut_types::experiment::ItemLine;

use crate::StatsError;

/// One items file, by column.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ItemTable {
    ids: Vec<String>,
    clusters: Vec<Option<String>>,
    weights: Vec<Option<f64>>,
    scores: BTreeMap<String, Vec<Option<f64>>>,
}

impl ItemTable {
    /// Parse an items file: one JSON [`ItemLine`] per line. A final newline is
    /// optional; an empty line elsewhere is refused.
    pub fn parse_jsonl(bytes: &[u8]) -> Result<Self, StatsError> {
        let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
        let mut lines = Vec::new();
        if !body.is_empty() {
            for (n, line) in body.split(|&b| b == b'\n').enumerate() {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                let parsed: ItemLine = serde_json::from_slice(line)
                    .map_err(|e| StatsError::items(n + 1, format!("not an item line: {e}")))?;
                lines.push(parsed);
            }
        }
        Self::from_lines(lines)
    }

    /// The table of `lines`, with the same checks as [`ItemTable::parse_jsonl`].
    pub fn from_lines(lines: Vec<ItemLine>) -> Result<Self, StatsError> {
        let names: Vec<String> = lines
            .first()
            .map(|line| line.scores.keys().cloned().collect())
            .unwrap_or_default();
        let mut table = Self {
            ids: Vec::with_capacity(lines.len()),
            clusters: Vec::with_capacity(lines.len()),
            weights: Vec::with_capacity(lines.len()),
            scores: names
                .iter()
                .map(|name| (name.clone(), Vec::with_capacity(lines.len())))
                .collect(),
        };
        for (index, line) in lines.into_iter().enumerate() {
            let n = index + 1;
            if let Some(previous) = table.ids.last() {
                if line.id == *previous {
                    return Err(StatsError::items(n, format!("item {} twice", line.id)));
                }
                if line.id < *previous {
                    return Err(StatsError::items(
                        n,
                        format!("item {} after {previous}: ids must be sorted", line.id),
                    ));
                }
            }
            if let Some(weight) = line.weight {
                if !weight.is_finite() {
                    return Err(StatsError::items(n, "a weight is not finite"));
                }
                if weight < 0.0 {
                    return Err(StatsError::items(n, "a weight is negative"));
                }
            }
            if line.scores.len() != names.len() || !line.scores.keys().eq(names.iter()) {
                return Err(StatsError::items(
                    n,
                    "its metrics differ from the first line's",
                ));
            }
            for (name, score) in line.scores {
                if score.is_some_and(|s| !s.is_finite()) {
                    return Err(StatsError::items(n, format!("{name} is not finite")));
                }
                if let Some(column) = table.scores.get_mut(&name) {
                    column.push(score);
                }
            }
            table.ids.push(line.id);
            table.clusters.push(line.cluster);
            table.weights.push(line.weight);
        }
        Ok(table)
    }

    /// How many items it has.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The item ids, sorted.
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// Each item's cluster.
    pub fn clusters(&self) -> &[Option<String>] {
        &self.clusters
    }

    /// Each item's weight.
    pub fn weights(&self) -> &[Option<f64>] {
        &self.weights
    }

    /// The metrics it has scores for.
    pub fn metrics(&self) -> impl Iterator<Item = &str> {
        self.scores.keys().map(String::as_str)
    }

    /// The scores of `metric`, one per item; `None` is an item that could not
    /// be scored.
    pub fn scores(&self, metric: &str) -> Option<&[Option<f64>]> {
        self.scores.get(metric).map(Vec::as_slice)
    }

    /// A table built directly from columns, for the simulations, which build
    /// thousands. The caller keeps the invariants.
    #[cfg(test)]
    pub(crate) fn from_columns(
        ids: Vec<String>,
        clusters: Vec<Option<String>>,
        weights: Vec<Option<f64>>,
        scores: BTreeMap<String, Vec<Option<f64>>>,
    ) -> Self {
        Self {
            ids,
            clusters,
            weights,
            scores,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(text: &str) -> Result<ItemTable, StatsError> {
        ItemTable::parse_jsonl(text.as_bytes())
    }

    #[test]
    fn the_contract_example_parses() {
        let text = include_str!("../../../tests/contract/items_v1.example.jsonl");
        let t = table(text).unwrap();
        assert_eq!(t.len(), 4);
        assert_eq!(t.ids()[0], "doc-00000");
        assert_eq!(t.clusters()[2].as_deref(), Some("b"));
        assert_eq!(t.weights()[2], Some(8.0));
        assert_eq!(t.scores("judge").unwrap()[1], None);
        assert_eq!(
            t.metrics().collect::<Vec<_>>(),
            ["accuracy", "judge", "nll"]
        );
    }

    #[test]
    fn bad_files_are_refused() {
        let ok = "{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n";
        assert!(table(ok).is_ok());
        assert!(table("").unwrap().is_empty());
        for (bad, why) in [
            (
                "{\"id\":\"b\",\"scores\":{\"m\":1.0}}\n{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n",
                "sorted",
            ),
            (
                "{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n",
                "twice",
            ),
            (
                "{\"id\":\"a\",\"scores\":{\"m\":1.0},\"weight\":-1.0}\n",
                "negative",
            ),
            (
                "{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n{\"id\":\"b\",\"scores\":{\"n\":1.0}}\n",
                "metrics",
            ),
            ("{\"id\":\"a\",\"scores\":{\"m\":1e999}}\n", "item line"),
            ("{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n\n", "item line"),
        ] {
            let err = table(bad).unwrap_err().to_string();
            assert!(err.contains(why), "{bad:?}: {err}");
        }
    }
}
