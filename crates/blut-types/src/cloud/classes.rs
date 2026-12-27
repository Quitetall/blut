// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The classes of what an export may carry (docs/EXPORT_BOUNDARY.md §7.1).
//!
//! A value leaves the box only as one of these classes, or as a structure
//! of them that `#[derive(Classified)]` checked field by field. None can be
//! built from text a store or a run handed over:
//!
//! - [`Word`] and [`Template`] hold a [`Literal`]'s text, a `const` fixed
//!   when the code is compiled ([`word!`](crate::word),
//!   [`template!`](crate::template)): no run-time text, leaked or not;
//! - [`Label`] is a lookup in a [`Vocabulary`] its owner built, of a single
//!   word that is not id-shaped;
//! - [`Name`] is a text its [`Grammar`] admits;
//! - [`Measure`], [`Agg`] and [`Digest`] are numbers and hashes drawn from
//!   [`Admitted`] rows through function pointers, so a summary cannot
//!   capture a value from outside the admitted rows; a row's digest is the
//!   one fingerprint its type declares ([`Fingerprinted`]);
//! - the admitted ids, `Open<K>` (`blut::export::token`) and
//!   [`SidecarJob`](crate::trust::SidecarJob), are minted by the boundary
//!   and by `JobCustody::of_record` only; an [`ExportLine`](super::ExportLine)
//!   names its job by one of them ([`AdmittedJob`]).
//!
//! What the types cannot hold to one crate, the source guard in
//! `blut::export::token` does (docs/EXPORT_BOUNDARY.md §15): only that
//! module mints an [`Admitted`] row, and only the listed files implement
//! [`Classified`], [`AdmittedJob`] or [`Vocabulary`], or serialize a class
//! by its tag.
//!
//! No class implements `Deserialize`: a class is minted, never read back,
//! so a reader cannot launder text into one. Each serializes as the JSON of
//! its content, wrapped for the [`Gatekeeper`](super::gatekeeper) in a
//! newtype struct named by its [`ClassTag`].

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;

use serde::{Serialize, Serializer};
use sha2::{Digest as _, Sha256};

/// A type an export may emit: every leaf it serializes is inside a class.
///
/// `#[derive(Classified)]` implements it for a struct or enum whose every
/// serialized field is `Classified`, and refuses a field serialized `with`
/// a function of its own. A manual implementation is allowed only in the
/// files the source guard lists (docs/EXPORT_BOUNDARY.md §15).
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a class an export may emit",
    label = "no class",
    note = "an export emits only classes (Word, Template, Label, Name, Measure, Agg, Digest, an \
            admitted id) and structures of them: docs/EXPORT_BOUNDARY.md §7.1"
)]
pub trait Classified: Serialize {}

impl<T: Classified + ?Sized> Classified for &T {}
impl<T: Classified + ?Sized> Classified for Box<T> {}
impl<T: Classified> Classified for Option<T> {}
impl<T: Classified> Classified for Vec<T> {}
impl<T: Classified> Classified for [T] {}
impl<T: Classified> Classified for BTreeSet<T> {}
impl<K: Classified, V: Classified> Classified for BTreeMap<K, V> {}
impl Classified for () {}

/// Which class a value is, as the [`Gatekeeper`](super::gatekeeper) reads
/// it from the newtype struct a class serializes through.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassTag {
    Open,
    Sidecar,
    Word,
    Template,
    Label,
    Name,
    Measure,
    Agg,
    Digest,
}

impl ClassTag {
    const ALL: [Self; 9] = [
        Self::Open,
        Self::Sidecar,
        Self::Word,
        Self::Template,
        Self::Label,
        Self::Name,
        Self::Measure,
        Self::Agg,
        Self::Digest,
    ];

    /// The newtype struct name the class serializes through.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Open => "$blut::class::Open",
            Self::Sidecar => "$blut::class::SidecarJob",
            Self::Word => "$blut::class::Word",
            Self::Template => "$blut::class::Template",
            Self::Label => "$blut::class::Label",
            Self::Name => "$blut::class::Name",
            Self::Measure => "$blut::class::Measure",
            Self::Agg => "$blut::class::Agg",
            Self::Digest => "$blut::class::Digest",
        }
    }

    /// The class a newtype struct name names, if any.
    pub fn of_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tag| tag.name() == name)
    }
}

/// Serialize `value` as the class `tag`. For a class's own `Serialize`
/// impl only; the source guard holds its callers to the listed files.
#[doc(hidden)]
pub fn serialize_class<S, T>(tag: ClassTag, value: &T, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
    T: Serialize + ?Sized,
{
    serializer.serialize_newtype_struct(tag.name(), value)
}

/// Text fixed when the code is compiled: the only source of a [`Word`] or a
/// [`Template`]. `TEXT` is a `const`, which no run-time text can become,
/// leaked to `'static` or not; [`word!`](crate::word) and
/// [`template!`](crate::template) implement it for a string literal.
pub trait Literal {
    /// The text.
    const TEXT: &'static str;
}

/// The [`Word`](crate::cloud::Word) of a string literal.
#[macro_export]
macro_rules! word {
    ($text:literal) => {{
        struct WordText;
        impl $crate::cloud::Literal for WordText {
            const TEXT: &'static str = $text;
        }
        $crate::cloud::Word::of::<WordText>()
    }};
}

/// The [`Template`](crate::cloud::Template) of a string literal.
#[macro_export]
macro_rules! template {
    ($text:literal) => {{
        struct TemplateText;
        impl $crate::cloud::Literal for TemplateText {
            const TEXT: &'static str = $text;
        }
        $crate::cloud::Template::of::<TemplateText>()
    }};
}

/// A code literal: an enum variant's name, a field's fixed value
/// ([`word!`](crate::word)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Word(&'static str);

impl Word {
    /// The word `L` fixes.
    pub const fn of<L: Literal>() -> Self {
        Self(L::TEXT)
    }

    /// Its text.
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl Serialize for Word {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Word, self.0, serializer)
    }
}

impl Classified for Word {}

/// Fixed text an export shows in place of what it leaves out or refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Template(&'static str);

impl Template {
    /// What is left out of an admitted value (a read that is content-open
    /// but not name-open, a token that names a withheld record).
    pub const WITHHELD: Self = Self("withheld");
    /// Multi-word argument text (§7.2).
    pub const TEXT: Self = Self("text");
    /// A refusal of a whole view.
    pub const EXPORT_REFUSED: Self = Self("export refused");
    /// A refused request.
    pub const REFUSED: Self = Self("refused");
    /// A held line or job.
    pub const HELD: Self = Self("held");
    /// A failure whose text stays on the box.
    pub const FAILED: Self = Self("failed");
    /// A dependency hold whose job is not shown (§8).
    pub const EARLIER_JOB: Self = Self("waits for an earlier job");

    /// The template `L` fixes ([`template!`](crate::template)).
    pub const fn of<L: Literal>() -> Self {
        Self(L::TEXT)
    }

    /// Its text.
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl Serialize for Template {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Template, self.0, serializer)
    }
}

impl Classified for Template {}

/// A closed set of words its owner built from configuration or the
/// catalog: the stages, recipes and kinds of the catalog; the configured
/// hosts, pools, sinks and providers; an Open run's recorded tokens. The
/// type is also the [`Label`]'s meaning, so build one only from such a
/// source; the source guard holds implementations to the files it lists.
pub trait Vocabulary {
    /// Whether `word` is in the vocabulary.
    fn contains(&self, word: &str) -> bool;
}

/// A word of the vocabulary `V`: one word (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`,
/// at most 64 bytes) with no id-shaped part ([`id_shaped`]), whatever the
/// vocabulary holds.
pub struct Label<V> {
    text: String,
    vocabulary: PhantomData<fn() -> V>,
}

impl<V: Vocabulary> Label<V> {
    /// `text` as a label of `vocabulary`, when it is one word that is not
    /// id-shaped and the vocabulary holds it.
    pub fn lookup(vocabulary: &V, text: &str) -> Option<Self> {
        (label_word(text) && vocabulary.contains(text)).then(|| Self {
            text: text.to_string(),
            vocabulary: PhantomData,
        })
    }
}

/// One word a label may be: `[A-Za-z0-9_][A-Za-z0-9_.+-]*`, 1 to 64 bytes,
/// no id-shaped part. Text with a space, a path or an id never is.
fn label_word(text: &str) -> bool {
    let mut bytes = text.bytes();
    text.len() <= 64
        && bytes
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
        && !id_shaped(text)
}

impl<V> Label<V> {
    /// Its text.
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl<V> Clone for Label<V> {
    fn clone(&self) -> Self {
        Self {
            text: self.text.clone(),
            vocabulary: PhantomData,
        }
    }
}

impl<V> std::fmt::Debug for Label<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Label").field(&self.text).finish()
    }
}

impl<V> PartialEq for Label<V> {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl<V> Eq for Label<V> {}

impl<V> PartialOrd for Label<V> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<V> Ord for Label<V> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.text.cmp(&other.text)
    }
}

impl<V> Serialize for Label<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Label, self.text.as_str(), serializer)
    }
}

impl<V> Classified for Label<V> {}

/// The grammar a [`Name`] must match.
pub trait Grammar {
    /// Whether `text` is a name of this grammar.
    fn admits(text: &str) -> bool;
}

/// A name of an admitted subject that matches its grammar `G` (an
/// experiment, an arm, a model pointer, a metric name, a parameter key).
pub struct Name<G> {
    text: String,
    grammar: PhantomData<fn() -> G>,
}

impl<G: Grammar> Name<G> {
    /// `text` as a name, when `G` admits it.
    pub fn parse(text: &str) -> Option<Self> {
        G::admits(text).then(|| Self {
            text: text.to_string(),
            grammar: PhantomData,
        })
    }
}

impl<G> Name<G> {
    /// Its text.
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl<G> Clone for Name<G> {
    fn clone(&self) -> Self {
        Self {
            text: self.text.clone(),
            grammar: PhantomData,
        }
    }
}

impl<G> std::fmt::Debug for Name<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Name").field(&self.text).finish()
    }
}

impl<G> PartialEq for Name<G> {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl<G> Eq for Name<G> {}

impl<G> PartialOrd for Name<G> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<G> Ord for Name<G> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.text.cmp(&other.text)
    }
}

impl<G> Serialize for Name<G> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Name, self.text.as_str(), serializer)
    }
}

impl<G> Classified for Name<G> {}

/// The grammar of metric names and parameter keys (O10):
/// `^[A-Za-z_][A-Za-z0-9_]{0,31}([./-][A-Za-z0-9_]{1,31}){0,3}$`, at most 64
/// bytes, with no id-shaped part ([`id_shaped`]).
#[derive(Clone, Copy, Debug)]
pub struct Ident;

impl Grammar for Ident {
    fn admits(text: &str) -> bool {
        o10(text) && !id_shaped(text)
    }
}

/// The O10 pattern itself.
fn o10(text: &str) -> bool {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = text.as_bytes();
    if bytes.len() > 64
        || !bytes
            .first()
            .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
    {
        return false;
    }
    let mut parts = 0;
    let mut run = 1; // the first byte of the head
    for &b in &bytes[1..] {
        if word(b) {
            run += 1;
            if run > 31 + usize::from(parts == 0) {
                return false;
            }
        } else if matches!(b, b'.' | b'/' | b'-') {
            if run == 0 {
                return false;
            }
            parts += 1;
            if parts > 3 {
                return false;
            }
            run = 0;
        } else {
            return false;
        }
    }
    run > 0
}

/// Whether `text` holds an id-shaped part: a run of 8 or more digits (a job
/// id's date, a timestamp) or of 12 or more hex digits (a hash prefix).
pub fn id_shaped(text: &str) -> bool {
    let (mut digits, mut hex) = (0usize, 0usize);
    for b in text.bytes() {
        digits = if b.is_ascii_digit() { digits + 1 } else { 0 };
        hex = if b.is_ascii_hexdigit() { hex + 1 } else { 0 };
        if digits >= 8 || hex >= 12 {
            return true;
        }
    }
    false
}

mod number {
    pub trait Sealed {}
}

/// A plain number a [`Measure`] or an [`Agg`] may hold: an integer, a
/// float or a bool. Sealed: never a string.
pub trait Number: number::Sealed + Serialize + Copy {}

macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl number::Sealed for $t {}
        impl Number for $t {}
    )*};
}

numbers!(
    u8, u16, u32, u64, usize, i8, i16, i32, i64, isize, f32, f64, bool
);

/// A row the boundary let through: only the engine's export boundary
/// (`ExportBoundary::admit`, through `blut::export::token`) mints one, after
/// it allowed every subject the row names. Numbers and digests leave only
/// from such rows.
pub struct Admitted<R> {
    row: R,
}

/// A row that records one fingerprint of its own (an admitted run's
/// recorded content id): the only digest [`Admitted::digest`] draws from it.
/// The row's type picks the field once, so no caller picks another hash of
/// the row.
pub trait Fingerprinted {
    /// The fingerprint, when the row records one.
    fn fingerprint(&self) -> Option<&str>;
}

impl<R> Admitted<R> {
    /// Mint an admitted row. For `blut::export::token` only, which mints
    /// one for `ExportBoundary::admit` after the predicate allowed the
    /// row's subjects; the source guard holds every other caller out
    /// (docs/EXPORT_BOUNDARY.md §15).
    #[doc(hidden)]
    pub fn admitted_by_the_boundary(row: R) -> Self {
        Self { row }
    }

    /// The row.
    pub fn row(&self) -> &R {
        &self.row
    }

    /// A number of this row.
    pub fn measure<T: Number>(&self, of: fn(&R) -> T) -> Measure<T> {
        Measure(of(&self.row))
    }
}

impl<R: Fingerprinted> Admitted<R> {
    /// The fingerprint the row recorded ([`Fingerprinted`]), as a
    /// [`Digest`]: `None` unless it is 64 lowercase hex digits.
    pub fn digest(&self) -> Option<Digest> {
        self.row
            .fingerprint()
            .filter(|hex| is_sha256_hex(hex))
            .map(|hex| Digest(hex.to_string()))
    }
}

impl<R: std::fmt::Debug> std::fmt::Debug for Admitted<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Admitted").field(&self.row).finish()
    }
}

/// A number of one admitted row.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Measure<T>(T);

impl<T: Number> Measure<T> {
    /// A number of an admitted status line (`ExportLine`).
    pub(crate) fn of_line(value: T) -> Self {
        Self(value)
    }

    /// The number.
    pub fn get(self) -> T {
        self.0
    }
}

impl<T: Number> Serialize for Measure<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Measure, &self.0, serializer)
    }
}

impl<T: Number> Classified for Measure<T> {}

/// A count, sum, maximum or rank over admitted rows only. Nothing counts
/// what was left out (§7.4).
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Agg<T>(T);

impl<T: Number> Agg<T> {
    /// The sum of `of` over `rows`.
    pub fn sum<R>(rows: &[Admitted<R>], of: fn(&R) -> T) -> Self
    where
        T: std::iter::Sum<T>,
    {
        Self(rows.iter().map(|row| of(&row.row)).sum())
    }

    /// The largest `of` over `rows`; `None` when there are none.
    pub fn max<R>(rows: &[Admitted<R>], of: fn(&R) -> T) -> Option<Self>
    where
        T: PartialOrd,
    {
        rows.iter()
            .map(|row| of(&row.row))
            .fold(None, |best: Option<T>, value| match best {
                Some(best) if best >= value => Some(best),
                _ => Some(value),
            })
            .map(Self)
    }

    /// The aggregate's value.
    pub fn get(self) -> T {
        self.0
    }
}

impl Agg<u64> {
    /// How many of `rows` `of` holds for.
    pub fn count<R>(rows: &[Admitted<R>], of: fn(&R) -> bool) -> Self {
        Self(rows.iter().filter(|row| of(&row.row)).count() as u64)
    }

    /// The 1-based rank of `rows[index]` among `rows`, ordered by `key`
    /// (ties keep their order); `None` when there is no such row.
    pub fn rank<R, K: Ord>(rows: &[Admitted<R>], key: fn(&R) -> K, index: usize) -> Option<Self> {
        let at = key(&rows.get(index)?.row);
        let ahead = rows
            .iter()
            .enumerate()
            .filter(|(i, row)| {
                let k = key(&row.row);
                k < at || (k == at && *i < index)
            })
            .count();
        Some(Self(ahead as u64 + 1))
    }
}

impl<T: Number> Serialize for Agg<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Agg, &self.0, serializer)
    }
}

impl<T: Number> Classified for Agg<T> {}

/// A SHA-256 (64 lowercase hex digits) over emitted content, or an admitted
/// run's recorded fingerprint.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest(String);

impl Digest {
    /// The SHA-256 of `value`'s JSON: a hash of what is emitted.
    pub fn of<T: Classified + ?Sized>(value: &T) -> Result<Self, serde_json::Error> {
        let bytes = serde_json::to_vec(value)?;
        Ok(Self(faster_hex::hex_string(&Sha256::digest(&bytes))))
    }

    /// The SHA-256 of `domain` followed by `value`'s JSON: a hash of what is
    /// emitted, in a hash domain a local type shares (a model card's,
    /// docs/EXPORT_BOUNDARY.md §7.5), so the two agree when they hash the
    /// same JSON. `domain` is a code literal.
    pub fn of_in<T: Classified + ?Sized>(
        domain: &'static [u8],
        value: &T,
    ) -> Result<Self, serde_json::Error> {
        let bytes = serde_json::to_vec(value)?;
        let mut hasher = Sha256::new();
        hasher.update(domain);
        hasher.update(&bytes);
        Ok(Self(faster_hex::hex_string(&hasher.finalize())))
    }

    /// Its hex.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Digest, self.0.as_str(), serializer)
    }
}

impl Classified for Digest {}

/// Whether `text` is 64 lowercase hex digits.
fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Serialize for crate::trust::SidecarJob {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Sidecar, self.id(), serializer)
    }
}

impl Classified for crate::trust::SidecarJob {}

/// An admitted job id: `Open<Job>` (the engine's boundary) or a
/// [`SidecarJob`](crate::trust::SidecarJob) (`JobCustody::of_record`). What
/// an [`ExportLine`](super::ExportLine) names its job by; the source guard
/// holds its implementations to those two.
pub trait AdmittedJob: Classified {}

impl AdmittedJob for crate::trust::SidecarJob {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_o10_grammar() {
        for good in [
            "loss",
            "eval/loss",
            "train.lr",
            "a-b.c/d",
            "_x",
            "lr_1e5",
            &format!("a{}", "z".repeat(31)),
            &format!("{}.{}", "z".repeat(32), "y".repeat(31)),
        ] {
            assert!(Ident::admits(good), "{good}");
        }
        for bad in [
            "",
            "1loss",
            "a b",
            "a//b",
            "a/b/c/d/e",
            "a.",
            "loss@v1",
            "Ward 7",
            &format!("a{}", "z".repeat(32)),
            &format!("a.{}", "z".repeat(32)),
            "a.b.c.d.e",
            "x-20261223-000000-000000001",
            "run_deadbeefcafe",
            "../x",
        ] {
            assert!(!Ident::admits(bad), "{bad}");
        }
        assert!(Name::<Ident>::parse("eval/loss").is_some());
        assert!(Name::<Ident>::parse("patient alice").is_none());
    }

    struct Stages;
    impl Vocabulary for Stages {
        fn contains(&self, word: &str) -> bool {
            matches!(word, "train" | "eval")
        }
    }

    #[test]
    fn labels_come_from_their_vocabulary() {
        assert_eq!(
            Label::lookup(&Stages, "train").map(|l| l.as_str().to_string()),
            Some("train".into())
        );
        assert!(Label::lookup(&Stages, "patient-001").is_none());
        // Whatever a vocabulary holds, a label is one word that is no id.
        struct Anything;
        impl Vocabulary for Anything {
            fn contains(&self, _: &str) -> bool {
                true
            }
        }
        for good in [
            "train",
            "eval_lml",
            "tinyclf.fit_and_score",
            "a100-80gb",
            "1e-4",
        ] {
            assert!(Label::lookup(&Anything, good).is_some(), "{good}");
        }
        for bad in [
            "patient Alice ward 7",
            "Ward 7",
            "",
            "/srv/data/ward7",
            "ward7/rec.edf",
            "20261223-000000-000000001",
            "deadbeefcafe00",
            "run_12345678",
            "-flag",
            "a\tb",
            &"x".repeat(65),
        ] {
            assert!(Label::lookup(&Anything, bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn words_and_templates_are_literals() {
        const KIND: Word = crate::word!("stage_end");
        assert_eq!(KIND.as_str(), "stage_end");
        assert_eq!(crate::template!("withheld"), Template::WITHHELD);
        struct Fixed;
        impl Literal for Fixed {
            const TEXT: &'static str = "held";
        }
        assert_eq!(Word::of::<Fixed>().as_str(), "held");
    }

    struct Run {
        content_id: String,
        input: String,
    }
    impl Fingerprinted for Run {
        fn fingerprint(&self) -> Option<&str> {
            Some(&self.content_id)
        }
    }

    #[test]
    fn aggregates_draw_only_on_admitted_rows() {
        let rows: Vec<Admitted<(u64, f64)>> = [(3, 0.5), (1, 2.0), (2, 1.0)]
            .into_iter()
            .map(Admitted::admitted_by_the_boundary)
            .collect();
        assert_eq!(Agg::sum(&rows, |r| r.0).get(), 6);
        assert_eq!(Agg::max(&rows, |r| r.1).map(Agg::get), Some(2.0));
        assert_eq!(Agg::count(&rows, |r| r.0 > 1).get(), 2);
        assert_eq!(Agg::rank(&rows, |r| r.0, 0).map(Agg::get), Some(3));
        assert_eq!(Agg::rank(&rows, |r| r.0, 9), None);
        assert_eq!(rows[1].measure(|r| r.0).get(), 1);
        let empty: Vec<Admitted<(u64, f64)>> = Vec::new();
        assert_eq!(Agg::max(&empty, |r| r.1), None);
        // A row's digest is the fingerprint its type declares, never
        // another hash it holds.
        let run = Admitted::admitted_by_the_boundary(Run {
            content_id: "a".repeat(64),
            input: "b".repeat(64),
        });
        assert_eq!(
            run.digest().map(|d| d.as_str().to_string()),
            Some("a".repeat(64))
        );
        assert_eq!(run.row().input.len(), 64);
        let text = Admitted::admitted_by_the_boundary(Run {
            content_id: "patient alice".into(),
            input: String::new(),
        });
        assert!(text.digest().is_none());
    }

    #[test]
    fn classes_serialize_as_their_content() {
        let json = serde_json::to_string(&(
            crate::word!("held"),
            Template::WITHHELD,
            Agg::count(&[Admitted::admitted_by_the_boundary(1u8)], |_| true),
        ))
        .unwrap();
        assert_eq!(json, r#"["held","withheld",1]"#);
        let digest = Digest::of(&crate::word!("x")).unwrap();
        assert_eq!(digest.as_str().len(), 64);
    }
}
