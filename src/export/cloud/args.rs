// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The arguments of an Open run, as an export shows them
//! (docs/EXPORT_BOUNDARY.md §7.2): [`CloudArgs`], built from the run's
//! custody inputs leaf by leaf.
//!
//! - A number or a boolean is a [`Measure`].
//! - A token is a label of the run's recorded tokens ([`RunTokens`]),
//!   unless it now holds a spelling of a record the boundary does not
//!   allow, as a word and without case (as the launch judge finds registry
//!   names, [`NameIndex`]), or is a job id: then it is `withheld`. The check
//!   is a lookup in the stores as they are now. A label is never id-shaped,
//!   so a token that could name a hash (a hex run of 12 or more) is
//!   `withheld` whatever the stores hold, and a shorter hex token names none
//!   (the launch judge reads it as inert, §3.3 item 3): no store is asked
//!   about it, so its answer never says whether a withheld hash begins with
//!   it (§15).
//! - Multi-word text is the fixed word `text`.
//! - A read is the admitted id of what it names, or `withheld`.
//! - An object member whose key the launch judge did not class as a token
//!   (at `<member>~key`: a key it found reads in, text, or one it did not
//!   class), whose key is not a parameter key (`Ident`), or whose key
//!   matches what a token is withheld for, is left out; an environment
//!   value, which custody never stores, is left out.
//!
//! A run with no custody record, or whose record is not Open, has no
//! arguments to show. A run whose index row holds arguments that are none of
//! its custody inputs is hidden ([`for_run`] answers `Hidden`, `hidden`
//! says so): the index and the record disagree about what it was given, so
//! no view names it (`admit_run`).

use std::collections::{BTreeMap, BTreeSet};

use blut_types::cloud::{Classified, Ident, Label, Measure, Name, Template, Word};
use serde::Serialize;

use super::vocab::RunTokens;
use super::{Judge, Slot};
use crate::custody::record::{InputEntry, InputsFile, read_inputs, read_record};
use crate::custody::{LeafClass, NameIndex, Origin, Read};
use crate::error::Result;
use crate::export::admit::Admissible;
use crate::export::token::{self, Open};
use crate::export::{Subject, refused};

/// The arguments of an Open run: each custody input but environment
/// values, in the order the launch recorded them.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct CloudArgs {
    /// The inputs.
    pub inputs: Vec<Input>,
}

/// One input of the run.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Input {
    /// Where it came from: the kind of its origin only.
    pub origin: Word,
    /// The value.
    pub value: Arg,
}

/// One value, leaf by leaf.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(untagged)]
pub enum Arg {
    /// `null`.
    Null(()),
    /// A boolean.
    Flag(Measure<bool>),
    /// A whole number.
    Int(Measure<i64>),
    /// A whole number past `i64`.
    Uint(Measure<u64>),
    /// Any other number.
    Real(Measure<f64>),
    /// A token of the run.
    Token(Label<RunTokens>),
    /// `text` or `withheld`.
    Fixed(Template),
    /// What one read names, admitted, or `withheld`.
    Read(Slot<Named>),
    /// What several reads in one leaf name.
    Reads(Vec<Slot<Named>>),
    /// An array.
    List(Vec<Arg>),
    /// An object, by parameter key.
    Object(BTreeMap<Name<Ident>, Arg>),
}

/// What a read names, admitted.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(untagged)]
pub enum Named {
    /// A path.
    Path(Open<token::Path>),
    /// A registry record.
    Record(Open<token::Record>),
    /// Another job.
    Run(Open<token::Job>),
    /// A content hash.
    Hash(Open<token::Hash>),
    /// A registered model.
    Model(Open<token::Model>),
}

/// What [`for_run`] found.
#[derive(Clone, Debug, PartialEq)]
pub enum RunArgs {
    /// The run's arguments.
    Shown(CloudArgs),
    /// The run records no custody inputs it may show: none at all (a
    /// legacy job), or a record that is not Open.
    None,
    /// The index's arguments are none of its custody inputs: the run is
    /// hidden.
    Hidden,
}

/// A number of one leaf of a run's inputs, about that run.
struct Number<'a> {
    job: &'a str,
    value: Num,
}

#[derive(Clone, Copy)]
enum Num {
    Flag(bool),
    Int(i64),
    Uint(u64),
    Real(f64),
}

impl Admissible for Number<'_> {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(self.job)]
    }
}

/// What a run's custody records of its inputs, as an export reads it.
enum Custody {
    /// The inputs of an Open record, which the index's arguments agree
    /// with.
    Inputs(InputsFile),
    /// No inputs it may show ([`RunArgs::None`]).
    None,
    /// The index's arguments are none of them ([`RunArgs::Hidden`]).
    Hidden,
}

/// What the custody of `job`, whose index row recorded `index_args`
/// (`RunRow::args_json`), records of its inputs.
fn custody<J: Judge>(judge: &J, job: &str, index_args: Option<&str>) -> Result<Custody> {
    let unrecorded = || match index_args {
        Some(_) => Custody::Hidden,
        None => Custody::None,
    };
    let Some(dir) = judge.job_dir(job) else {
        return Ok(unrecorded());
    };
    let Some(record) = read_record(&dir).map_err(refused)? else {
        return Ok(unrecorded());
    };
    if record.verdict != blut_types::trust::VerdictWord::Open {
        return Ok(Custody::None);
    }
    let inputs = read_inputs(&dir, &record).map_err(refused)?;
    if let Some(raw) = index_args {
        let index: serde_json::Value = serde_json::from_str(raw).map_err(refused)?;
        let digest = canonical(&index);
        let agrees = inputs
            .inputs
            .iter()
            .filter(|entry| !matches!(entry.origin, Origin::Env { .. }))
            .any(|entry| canonical(&entry.value) == digest);
        if !agrees {
            return Ok(Custody::Hidden);
        }
    }
    Ok(Custody::Inputs(inputs))
}

/// Whether the run `job` is hidden: its index row holds arguments that are
/// none of its custody inputs ([`RunArgs::Hidden`]).
pub(crate) fn hidden<J: Judge>(judge: &J, job: &str) -> Result<bool> {
    let row = judge.lineage().get_run(job).map_err(refused)?;
    let Some(index_args) = row.and_then(|row| row.args_json) else {
        return Ok(false);
    };
    Ok(matches!(
        custody(judge, job, Some(&index_args))?,
        Custody::Hidden
    ))
}

/// The arguments of the admitted run `job`, whose index row recorded
/// `index_args` (`RunRow::args_json`).
pub fn for_run<J: Judge>(
    judge: &J,
    job: &Open<token::Job>,
    tenant: &str,
    index_args: Option<&str>,
) -> Result<RunArgs> {
    let inputs = match custody(judge, job.as_str(), index_args)? {
        Custody::Inputs(inputs) => inputs,
        Custody::None => return Ok(RunArgs::None),
        Custody::Hidden => return Ok(RunArgs::Hidden),
    };
    let tokens: BTreeSet<String> = inputs
        .leaves
        .iter()
        .filter(|(_, class)| matches!(class, LeafClass::Token))
        .filter_map(|(pointer, _)| leaf_text(&inputs.inputs, pointer))
        .collect();
    let builder = Builder {
        judge,
        job: job.as_str(),
        tenant,
        tokens: RunTokens::of(tokens),
        leaves: &inputs.leaves,
        withheld: withheld_spellings(judge)?,
    };
    let mut out = Vec::new();
    for (index, entry) in inputs.inputs.iter().enumerate() {
        if matches!(entry.origin, Origin::Env { .. }) {
            continue;
        }
        out.push(Input {
            origin: origin_word(&entry.origin),
            value: builder.arg(&entry.value, &format!("/{index}"))?,
        });
    }
    Ok(RunArgs::Shown(CloudArgs { inputs: out }))
}

/// `value` as canonical JSON (keys sorted, no whitespace).
fn canonical(value: &serde_json::Value) -> Vec<u8> {
    crate::framework::CacheHandle::canonical_json_bytes(value)
}

/// The text of the string leaf at `pointer` (`/<entry index><pointer>`).
fn leaf_text(inputs: &[InputEntry], pointer: &str) -> Option<String> {
    let rest = pointer.strip_prefix('/')?;
    let (index, inner) = match rest.find('/') {
        Some(at) => (&rest[..at], &rest[at..]),
        None => (rest, ""),
    };
    let entry = inputs.get(index.parse::<usize>().ok()?)?;
    entry.value.pointer(inner)?.as_str().map(str::to_string)
}

/// Every spelling of a registry record the boundary does not allow (§7.2),
/// to be found in a text as the launch judge and the sweep find registry
/// names (§3.3 item 5): without case and at word boundaries, so a token or a
/// key that holds one as a word (`ward7_eeg`, `data/ward7`) names it. Each
/// spelling is also indexed lowercased, for a letter whose lower case the
/// index does not fold (the Kelvin sign's is `k`).
pub(crate) fn withheld_spellings<J: Judge>(judge: &J) -> Result<NameIndex> {
    let mut spellings = Vec::new();
    for record in judge.records() {
        if judge.admit_record(&record)?.is_none() {
            for spelling in crate::custody::record_spellings(&record) {
                let lower = spelling.to_lowercase();
                spellings.push((record.id.clone(), lower));
                spellings.push((record.id.clone(), spelling));
            }
        }
    }
    Ok(NameIndex::new(spellings))
}

/// The word of an origin's kind.
fn origin_word(origin: &Origin) -> Word {
    match origin {
        Origin::RecipeArgs => blut_types::word!("recipe-args"),
        Origin::Node { .. } => blut_types::word!("node"),
        Origin::Template { .. } => blut_types::word!("template"),
        Origin::Marker { .. } => blut_types::word!("marker"),
        Origin::PlanSpec => blut_types::word!("plan-spec"),
        Origin::HpoTrial { .. } => blut_types::word!("hpo-trial"),
        Origin::HpoChoice { .. } => blut_types::word!("hpo-choice"),
        Origin::HpoSpace => blut_types::word!("hpo-space"),
        Origin::Overlay { .. } => blut_types::word!("overlay"),
        Origin::LaunchOptions => blut_types::word!("launch-options"),
        Origin::Cluster => blut_types::word!("cluster"),
        Origin::Env { .. } => blut_types::word!("env"),
        Origin::Config { .. } => blut_types::word!("config"),
        Origin::Spawn { .. } => blut_types::word!("spawn"),
        Origin::Delta { .. } => blut_types::word!("delta"),
        Origin::Resume { .. } => blut_types::word!("resume"),
    }
}

struct Builder<'a, J> {
    judge: &'a J,
    job: &'a str,
    tenant: &'a str,
    tokens: RunTokens,
    leaves: &'a BTreeMap<String, LeafClass>,
    withheld: NameIndex,
}

impl<J: Judge> Builder<'_, J> {
    fn arg(&self, value: &serde_json::Value, pointer: &str) -> Result<Arg> {
        use serde_json::Value;
        Ok(match value {
            Value::Null => Arg::Null(()),
            Value::Bool(b) => self.number(Num::Flag(*b))?,
            Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => self.number(Num::Int(i))?,
                (None, Some(u), _) => self.number(Num::Uint(u))?,
                (None, None, Some(f)) => self.number(Num::Real(f))?,
                (None, None, None) => Arg::Fixed(Template::WITHHELD),
            },
            Value::String(text) => self.string(text, pointer)?,
            Value::Array(values) => {
                let mut out = Vec::with_capacity(values.len());
                for (i, v) in values.iter().enumerate() {
                    out.push(self.arg(v, &format!("{pointer}/{i}"))?);
                }
                Arg::List(out)
            }
            Value::Object(members) => {
                let mut out = BTreeMap::new();
                for (key, v) in members {
                    let escaped = key.replace('~', "~0").replace('/', "~1");
                    let member = format!("{pointer}/{escaped}");
                    // A key leaves only as the token the judge classed it
                    // (G7): one it found reads in, or text, or did not
                    // class, is left out with its value, as that text as a
                    // value would not leave either. A token key is checked
                    // as a token is: the text a token is withheld for does
                    // not leave as a key either.
                    let key_class = self
                        .leaves
                        .get(&crate::custody::judge::key_pointer(&member));
                    if !matches!(key_class, Some(LeafClass::Token)) {
                        continue;
                    }
                    let Some(name) = Name::<Ident>::parse(key) else {
                        continue;
                    };
                    if self.names_withheld(key)? {
                        continue;
                    }
                    out.insert(name, self.arg(v, &member)?);
                }
                Arg::Object(out)
            }
        })
    }

    /// A number of the run, admitted under its job.
    fn number(&self, value: Num) -> Result<Arg> {
        let Some(row) = self.judge.admit(Number {
            job: self.job,
            value,
        })?
        else {
            return Ok(Arg::Fixed(Template::WITHHELD));
        };
        Ok(match value {
            Num::Flag(_) => Arg::Flag(row.measure(|n| matches!(n.value, Num::Flag(true)))),
            Num::Int(_) => Arg::Int(row.measure(|n| match n.value {
                Num::Int(i) => i,
                _ => 0,
            })),
            Num::Uint(_) => Arg::Uint(row.measure(|n| match n.value {
                Num::Uint(u) => u,
                _ => 0,
            })),
            Num::Real(_) => Arg::Real(row.measure(|n| match n.value {
                Num::Real(f) => f,
                _ => 0.0,
            })),
        })
    }

    /// A string leaf, by its class. A leaf the record does not class is
    /// `withheld`.
    fn string(&self, text: &str, pointer: &str) -> Result<Arg> {
        Ok(match self.leaves.get(pointer) {
            Some(LeafClass::Token) => match self.token(text)? {
                Some(label) => Arg::Token(label),
                None => Arg::Fixed(Template::WITHHELD),
            },
            Some(LeafClass::Text) => Arg::Fixed(Template::TEXT),
            // An engine-owned field that names something: never shown.
            Some(LeafClass::Engine) => Arg::Fixed(Template::WITHHELD),
            Some(LeafClass::Reads { reads }) => {
                let mut named = Vec::with_capacity(reads.len());
                for read in reads {
                    named.push(Slot::of(self.read(read)?));
                }
                match named.len() {
                    1 => Arg::Read(named.remove(0)),
                    _ => Arg::Reads(named),
                }
            }
            None => Arg::Fixed(Template::WITHHELD),
        })
    }

    /// A token, unless it now names a withheld record, a job or a hash
    /// (§7.2).
    fn token(&self, text: &str) -> Result<Option<Label<RunTokens>>> {
        if self.names_withheld(text)? {
            return Ok(None);
        }
        Ok(self.tokens.label(text))
    }

    /// Whether `text` now holds, as a word and without case, a spelling of a
    /// record the boundary does not allow, or is a job id (§7.2). Whether a
    /// hash begins with it is never asked: a token that could name one is
    /// id-shaped, and no label is.
    fn names_withheld(&self, text: &str) -> Result<bool> {
        if !self.withheld.find(text).is_empty() {
            return Ok(true);
        }
        let db = self.judge.lineage();
        Ok(db.get_run(text).map_err(refused)?.is_some() || self.judge.job_dir(text).is_some())
    }

    /// What `read` names, when the boundary admits it.
    fn read(&self, read: &Read) -> Result<Option<Named>> {
        Ok(match read {
            Read::Path { value, .. } | Read::Write { value, .. } => {
                self.judge.admit_path(value)?.map(Named::Path)
            }
            Read::Record { value } => {
                let record = self
                    .judge
                    .records()
                    .into_iter()
                    .find(|r| r.id == *value || r.name == *value);
                match record {
                    Some(record) => self.judge.admit_record(&record)?.map(Named::Record),
                    None => None,
                }
            }
            Read::Run { value } => self.judge.admit_job(value)?.map(Named::Run),
            Read::Hash { value } => self.judge.admit_hash(value)?.map(Named::Hash),
            Read::Model { value } => self
                .judge
                .admit_model(self.tenant, value)?
                .map(Named::Model),
            // No URL leaves the box.
            Read::Url { .. } => None,
        })
    }
}
