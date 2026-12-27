// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The vocabularies of the export views' labels (docs/EXPORT_BOUNDARY.md
//! §7.1, §7.2). The source guard holds every `impl Vocabulary` to this file.
//!
//! - [`Recorded`]: the words an admitted row recorded. A stage, kind,
//!   recipe or outcome of an admitted artifact or run, a record's name,
//!   version, kind, modality or dtype: the catalog's stages, recipes and
//!   kinds as the admitted rows name them.
//! - [`RunTokens`]: the leaves an Open run's custody inputs class as
//!   `token`.

use std::collections::BTreeSet;

use blut_types::cloud::{Admitted, Label, Vocabulary};

/// The words an admitted row recorded, drawn from it by a function that
/// captures nothing.
pub struct Recorded(BTreeSet<String>);

impl Recorded {
    /// The words `words` draws from `row`.
    pub fn of<R>(row: &Admitted<R>, words: fn(&R) -> Vec<&str>) -> Self {
        Self(words(row.row()).into_iter().map(str::to_string).collect())
    }

    /// `text` as a label, when the row recorded it and it is one word with
    /// no id-shaped part.
    pub fn label(&self, text: &str) -> Option<Label<Self>> {
        Label::lookup(self, text)
    }
}

impl Vocabulary for Recorded {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

/// The leaves an Open run's custody inputs class as `token`
/// (`custody::record::LeafClass::Token`).
pub struct RunTokens(BTreeSet<String>);

impl RunTokens {
    /// The vocabulary of `tokens`, the token leaves of one run's custody
    /// inputs.
    pub(super) fn of(tokens: BTreeSet<String>) -> Self {
        Self(tokens)
    }

    /// `text` as a label, when the run recorded it as a token and it is one
    /// word with no id-shaped part.
    pub fn label(&self, text: &str) -> Option<Label<Self>> {
        Label::lookup(self, text)
    }
}

impl Vocabulary for RunTokens {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}
