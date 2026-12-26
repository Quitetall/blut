// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The difference of two runs an export shows (`GET
//! /api/lineage/diff/{a}/{b}`, docs/EXPORT_BOUNDARY.md §8).
//!
//! Both runs must be admitted, in one tenant, with their rows admitted; any
//! other pair is `NotFound`, whatever the reason. The fields of
//! `blut_types::report::RunDiff` that differ, over what is shown: words the
//! rows recorded, fingerprints, the input hashes (the inputs of the run's
//! edges whose input and output are both admitted; any other is left out,
//! with no placeholder, so the list counts nothing withheld), the arguments
//! as [`CloudArgs`] leaf by leaf, and the headline metrics.

use std::collections::BTreeMap;

use blut_types::cloud::{Classified, Digest, Grammar, Ident, Measure, Name, id_shaped};
use serde::Serialize;

use super::args::{self, Arg, CloudArgs, RunArgs};
use super::{Judge, Metric, Ran, Recorded, Term};
use crate::error::Result;
use crate::export::token::{Hash, Job, Open};
use crate::export::{Found, refused};

/// `[a, b]`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Pair<T>(pub T, pub T);

/// One argument leaf that differs.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct ArgDelta {
    /// Where: the input's index, then each key and array index.
    pub path: Name<ArgPath>,
    /// Its value in run `a`.
    pub a: Option<Arg>,
    /// Its value in run `b`.
    pub b: Option<Arg>,
}

/// `[name, a, b]`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct MetricDelta(
    pub Name<Ident>,
    pub Option<Measure<f64>>,
    pub Option<Measure<f64>>,
);

/// The difference of two admitted runs.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Diff {
    /// Run `a`.
    pub run_a: Open<Job>,
    /// Run `b`.
    pub run_b: Open<Job>,
    /// Their recipes, when they differ.
    pub recipe: Option<Pair<Option<Term>>>,
    /// Their configuration fingerprints, when they differ.
    pub config_fingerprint: Option<Pair<Option<Digest>>>,
    /// Their input hashes, when what is shown of them differs.
    pub input_hashes: Option<Pair<Vec<Open<Hash>>>>,
    /// The argument leaves that differ.
    pub arg_deltas: Vec<ArgDelta>,
    /// Their gate outcomes, when they differ.
    pub gate_outcome: Option<Pair<Option<Term>>>,
    /// The headline metrics that differ.
    pub metric_deltas: Vec<MetricDelta>,
}

/// The grammar of an argument's path: `/`-separated parts, each a
/// parameter key (`Ident`) or an index of at most 6 digits, at most 256
/// bytes, with no id-shaped part.
#[derive(Clone, Copy, Debug)]
pub struct ArgPath;

impl Grammar for ArgPath {
    fn admits(text: &str) -> bool {
        text.len() <= 256
            && text.split('/').all(|part| {
                Ident::admits(part)
                    || (!part.is_empty()
                        && part.len() <= 6
                        && part.bytes().all(|b| b.is_ascii_digit()))
            })
            && !id_shaped(text)
    }
}

/// One admitted run's side of a diff.
struct Side {
    job: Open<Job>,
    tenant: String,
    recipe: Option<Term>,
    fingerprint: Option<Digest>,
    outcome: Option<Term>,
    inputs: Vec<Open<Hash>>,
    args: BTreeMap<String, Arg>,
    metrics: BTreeMap<Name<Ident>, Measure<f64>>,
}

/// Run `job`'s side, when the boundary admits it and its row, and it is
/// not hidden.
fn side<J: Judge>(judge: &J, job: &str) -> Result<Option<Side>> {
    let db = judge.lineage();
    let Some(row) = db.get_run(job).map_err(refused)? else {
        return Ok(None);
    };
    let Some(open) = judge.admit_job(job)? else {
        return Ok(None);
    };
    let Some(run) = judge.admit(Ran(row))? else {
        return Ok(None);
    };
    let r = &run.row().0;
    let args = match args::for_run(judge, &open, &r.tenant, r.args_json.as_deref())? {
        RunArgs::Shown(args) => leaves(&args),
        RunArgs::None => BTreeMap::new(),
        RunArgs::Hidden => return Ok(None),
    };
    // An input is shown as the graph shows an edge: only when both its ends
    // are (§8). A withheld input, or one whose edge made a withheld output,
    // is left out: a placeholder would count it, and an input shown only on
    // such an edge would say the run made something withheld.
    let mut inputs: Vec<Open<Hash>> = Vec::new();
    for (input, output) in db.edges_of_run(job).map_err(refused)? {
        if judge.admit_hash(&output)?.is_none() {
            continue;
        }
        if let Some(input) = judge.admit_hash(&input)?
            && !inputs.contains(&input)
        {
            inputs.push(input);
        }
    }
    // Only rows drawn from no line marked restricted (§9, EMIT-S1).
    let mut metrics = BTreeMap::new();
    for (name, value) in db.open_headline_metrics(job).map_err(refused)? {
        let Some(name) = judge.admit_name::<Ident>(&name) else {
            continue;
        };
        if let Some(row) = judge.admit(Metric {
            job: job.to_string(),
            value,
        })? {
            metrics.insert(name, row.measure(|m| m.value));
        }
    }
    let words = Recorded::of(&run, Ran::words);
    Ok(Some(Side {
        recipe: words.label(&r.recipe),
        fingerprint: run.digest(),
        outcome: r.outcome.as_deref().and_then(|o| words.label(o)),
        tenant: r.tenant.clone(),
        job: open,
        inputs,
        args,
        metrics,
    }))
}

/// Every leaf of `args` by its path ([`ArgPath`]).
fn leaves(args: &CloudArgs) -> BTreeMap<String, Arg> {
    fn walk(arg: &Arg, path: String, out: &mut BTreeMap<String, Arg>) {
        match arg {
            Arg::List(values) => {
                for (i, v) in values.iter().enumerate() {
                    walk(v, format!("{path}/{i}"), out);
                }
            }
            Arg::Object(members) => {
                for (key, v) in members {
                    walk(v, format!("{path}/{}", key.as_str()), out);
                }
            }
            leaf => {
                out.insert(path, leaf.clone());
            }
        }
    }
    let mut out = BTreeMap::new();
    for (i, input) in args.inputs.iter().enumerate() {
        walk(&input.value, i.to_string(), &mut out);
    }
    out
}

/// The difference of runs `a` and `b`: `NotFound` unless the boundary
/// admits both, their rows and their tenant is one.
pub fn build<J: Judge>(judge: &J, a: &str, b: &str) -> Result<Found<Diff>> {
    let (Some(x), Some(y)) = (side(judge, a)?, side(judge, b)?) else {
        return Ok(Found::NotFound);
    };
    let same_tenant = matches!(
        (crate::tenant::Tenant::parse(&x.tenant), crate::tenant::Tenant::parse(&y.tenant)),
        (Some(p), Some(q)) if p == q
    );
    if !same_tenant {
        return Ok(Found::NotFound);
    }
    fn differ<T: PartialEq + Clone>(x: &T, y: &T) -> Option<Pair<T>> {
        (x != y).then(|| Pair(x.clone(), y.clone()))
    }
    let mut arg_deltas = Vec::new();
    let paths: std::collections::BTreeSet<&String> = x.args.keys().chain(y.args.keys()).collect();
    for path in paths {
        let (va, vb) = (x.args.get(path), y.args.get(path));
        if va == vb {
            continue;
        }
        let Some(path) = Name::<ArgPath>::parse(path) else {
            continue;
        };
        arg_deltas.push(ArgDelta {
            path,
            a: va.cloned(),
            b: vb.cloned(),
        });
    }
    let names: std::collections::BTreeSet<&Name<Ident>> =
        x.metrics.keys().chain(y.metrics.keys()).collect();
    let mut metric_deltas = Vec::new();
    for name in names {
        let (va, vb) = (x.metrics.get(name).copied(), y.metrics.get(name).copied());
        // Bit-compare: no float-cmp lint, and NaN compares consistently.
        if va.map(|m| m.get().to_bits()) != vb.map(|m| m.get().to_bits()) {
            metric_deltas.push(MetricDelta(name.clone(), va, vb));
        }
    }
    Ok(Found::Shown(Diff {
        recipe: differ(&x.recipe, &y.recipe),
        config_fingerprint: differ(&x.fingerprint, &y.fingerprint),
        input_hashes: differ(&x.inputs, &y.inputs),
        arg_deltas,
        gate_outcome: differ(&x.outcome, &y.outcome),
        metric_deltas,
        run_a: x.job,
        run_b: y.job,
    }))
}
