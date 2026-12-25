// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The provenance chain an export shows (`lineage trace`,
//! docs/EXPORT_BOUNDARY.md §8).
//!
//! The query picks the most recently produced admitted artifact among the
//! admitted hashes it names. The walk goes upstream one input at a time (the
//! primary input of a fan-in) and ends at the first hop the boundary
//! withholds, with no placeholder. Each step shows its run only when the
//! boundary admits the run, and the run's arguments as [`CloudArgs`]. No
//! sidecar path, host, build commit or free text is shown.

use std::collections::HashSet;

use blut_types::cloud::{Classified, Digest, Measure};
use serde::Serialize;

use super::args::{self, CloudArgs, RunArgs};
use super::graph::{Node, described};
use super::{Judge, Ran, Recorded, Rendered, Term, candidates};
use crate::error::Result;
use crate::export::token::{Experiment, Hash, Job, Open, Tenant};
use crate::export::{Found, refused};

/// The chain of admitted artifacts upstream of the one asked about.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Trace {
    /// The steps, the queried artifact first.
    pub steps: Vec<Step>,
    /// How many admitted artifacts the query matched.
    #[serde(skip)]
    pub matched: usize,
}

/// One admitted artifact of the chain.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Step {
    /// The artifact: its stage, kind and job as a graph node shows them.
    pub artifact: Node,
    /// The run that produced it, when the boundary admits it.
    pub run: Option<Run>,
}

/// An admitted run.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Run {
    /// Its job.
    pub job_id: Open<Job>,
    /// Its tenant.
    pub tenant: Open<Tenant>,
    /// Its recipe.
    pub recipe: Option<Term>,
    /// Its configuration fingerprint.
    pub config_fingerprint: Option<Digest>,
    /// Its outcome.
    pub outcome: Option<Term>,
    /// Its experiment, when the boundary admits it.
    pub experiment: Option<Open<Experiment>>,
    /// When it started, in Unix seconds.
    pub started_unix: Option<Measure<i64>>,
    /// When it ended.
    pub ended_unix: Option<Measure<i64>>,
    /// The RAM it had, in GiB.
    pub ram_gib: Option<Measure<i64>>,
    /// The VRAM it had, in MiB.
    pub vram_mib: Option<Measure<i64>>,
    /// Its arguments, when it records custody inputs it may show
    /// ([`args::for_run`]); `withheld` never appears here.
    pub args: Option<CloudArgs>,
}

/// What a run row is, admitted, for any view that shows a run: `None` when
/// the boundary withholds the job or its tenant, or the run is hidden
/// ([`RunArgs::Hidden`]).
pub(crate) fn admitted_run<J: Judge>(judge: &J, job: &str) -> Result<Option<Run>> {
    let Some(row) = judge.lineage().get_run(job).map_err(refused)? else {
        return Ok(None);
    };
    let Some(job_id) = judge.admit_job(&row.job_id)? else {
        return Ok(None);
    };
    let Some(tenant) = judge.admit_tenant(&row.tenant) else {
        return Ok(None);
    };
    let experiment = match &row.experiment {
        Some(name) => judge.admit_experiment(&row.tenant, name),
        None => None,
    };
    let Some(row) = judge.admit(Ran(row))? else {
        return Ok(None);
    };
    let args = match args::for_run(
        judge,
        &job_id,
        &row.row().0.tenant,
        row.row().0.args_json.as_deref(),
    )? {
        RunArgs::Shown(args) => Some(args),
        RunArgs::None => None,
        RunArgs::Hidden => return Ok(None),
    };
    let words = Recorded::of(&row, Ran::words);
    let r = &row.row().0;
    Ok(Some(Run {
        job_id,
        tenant,
        recipe: words.label(&r.recipe),
        config_fingerprint: row.digest(),
        outcome: r.outcome.as_deref().and_then(|o| words.label(o)),
        experiment,
        started_unix: r
            .started_unix
            .map(|_| row.measure(|r| r.0.started_unix.unwrap_or(0))),
        ended_unix: r
            .ended_unix
            .map(|_| row.measure(|r| r.0.ended_unix.unwrap_or(0))),
        ram_gib: r.ram_gib.map(|_| row.measure(|r| r.0.ram_gib.unwrap_or(0))),
        vram_mib: r
            .vram_mib
            .map(|_| row.measure(|r| r.0.vram_mib.unwrap_or(0))),
        args,
    }))
}

impl Trace {
    /// The text `lineage trace` prints.
    pub fn render(
        &self,
    ) -> std::result::Result<Rendered, blut_types::cloud::gatekeeper::EmitError> {
        Rendered::of(self, text)
    }
}

/// The text of `trace`.
fn text(trace: &Trace) -> String {
    let short = |h: &str| h.get(..16).unwrap_or(h).to_string();
    let word = |t: &Option<Term>| t.as_ref().map_or("?", |t| t.as_str()).to_string();
    let Some(first) = trace.steps.first() else {
        return String::new();
    };
    let mut s = format!(
        "provenance trace for {} — {} hop(s), upstream:\n",
        short(first.artifact.content_hash.as_str()),
        trace.steps.len()
    );
    for (i, step) in trace.steps.iter().enumerate() {
        let a = &step.artifact;
        s.push_str(&format!(
            "  [{i}] {} :: {} = {}\n",
            word(&a.stage_name),
            word(&a.kind),
            short(a.content_hash.as_str())
        ));
        if let Some(run) = &step.run {
            // `?` for unrecorded hardware — NOT `0` (which reads as "zero RAM").
            let ram = run
                .ram_gib
                .map_or_else(|| "?".to_string(), |g| format!("{}G", g.get()));
            let vram = run
                .vram_mib
                .map_or_else(|| "?".to_string(), |m| format!("{}M", m.get()));
            s.push_str(&format!(
                "      job={} recipe={} ram={ram} vram={vram} outcome={}\n",
                run.job_id.as_str(),
                word(&run.recipe),
                word(&run.outcome),
            ));
        }
    }
    s
}

/// The provenance chain of the most recently produced admitted artifact
/// `q` names: `NotFound` for what the index does not know and for what the
/// boundary withholds alike.
pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Trace>> {
    let db = judge.lineage();
    // The most recent: produced last, artifact rows only (an edge output
    // with no artifact row has nothing to trace).
    let mut best: Option<(i64, Open<Hash>)> = None;
    let mut matched = 0usize;
    for hash in candidates(judge, q)? {
        let Some(at) = db.newest_produced(hash.as_str()).map_err(refused)? else {
            continue;
        };
        matched += 1;
        if best
            .as_ref()
            .is_none_or(|(t, h)| at > *t || (at == *t && hash < *h))
        {
            best = Some((at, hash));
        }
    }
    let Some((_, root)) = best else {
        return Ok(Found::NotFound);
    };
    let steps = walk(judge, root)?;
    Ok(if steps.is_empty() {
        Found::NotFound
    } else {
        Found::Shown(Trace { steps, matched })
    })
}

/// The chain upstream of `root`, one input at a time, ending at the first
/// hop the boundary withholds or that no artifact row holds.
fn walk<J: Judge>(judge: &J, root: Open<Hash>) -> Result<Vec<Step>> {
    let db = judge.lineage();
    let mut steps = Vec::new();
    let mut seen = HashSet::new();
    let mut current = root;
    while seen.insert(current.as_str().to_string()) {
        let Some(artifact) = db.artifact_by_hash(current.as_str()).map_err(refused)? else {
            break;
        };
        let job = artifact.job_id.clone();
        let next = db
            .inputs_for_output(current.as_str())
            .map_err(refused)?
            .into_iter()
            .next();
        let artifact = described(judge, current, Some(artifact))?;
        let run = match &artifact.job_id {
            Some(_) => admitted_run(judge, &job)?,
            None => None,
        };
        steps.push(Step { artifact, run });
        // The first withheld hop ends the walk: it is not drawn.
        match next {
            Some(input) => match judge.admit_hash(&input)? {
                Some(open) => current = open,
                None => break,
            },
            None => break,
        }
    }
    Ok(steps)
}
