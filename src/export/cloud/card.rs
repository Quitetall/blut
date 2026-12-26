// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The model card an export shows: `lineage card`, `GET
//! /api/lineage/card/{hash}` and `exp card` (docs/EXPORT_BOUNDARY.md §7.5).
//!
//! One builder ([`build_card`]). It reads the card's parts with the
//! unfiltered walkers and admits each: the model's hash, its run and the
//! run's final metrics, the data sources of the graph upstream of it (cut at
//! the first withheld hop, `graph::upstream`), and the licences of
//! the records the boundary allows. The card is then hashed once, on the
//! shape that is emitted, in the local card's hash domains
//! (`blut.model-card.v1`, `blut.model-card-licences.v1`): its JSON parses as
//! a `blut_types::report::LicensedModelCard` that verifies, and whose hashes
//! equal the local card's when nothing was left out.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use blut_types::cloud::experiment::Pointer;
use blut_types::cloud::{Classified, Digest, Grammar, Ident, Measure, Name, Template, id_shaped};
use serde::Serialize;

use super::graph::{Edge, Graph, upstream};
use super::{Judge, Metric, Ran, Recorded, Rendered, Term, resolve};
use crate::dataset_sources::SourceLicence;
use crate::error::Result;
use crate::export::token::{self, Hash, Job, Open};
use crate::export::{ExportBoundary, Found, Stores, refused};

/// The hash domain of a card's content (`CardContent::content_hash`).
const CARD_DOMAIN: &[u8] = b"blut.model-card.v1";
/// The hash domain of a card's licences (`LicensedModelCard`).
const LICENCES_DOMAIN: &[u8] = b"blut.model-card-licences.v1";

/// What a card says about its model, hashed into `card_hash`: the fields of
/// `blut_types::report::CardContent`, in its order.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Content {
    /// The model.
    pub model_hash: Open<Hash>,
    /// The run that produced it.
    pub job_id: Option<Open<Job>>,
    /// Its recipe.
    pub recipe: Option<Term>,
    /// Its configuration fingerprint.
    pub config_fingerprint: Option<Digest>,
    /// Its gate outcome.
    pub gate_outcome: Option<Term>,
    /// The sources it was built from, as far as the export shows them.
    pub data_sources: Vec<Open<Hash>>,
    /// The run's final metrics, by name.
    pub metrics: Vec<MetricValue>,
    /// The experiment that measured it (`exp card`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experiment: Option<Experiment>,
}

/// `[name, value]`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct MetricValue(pub Name<Ident>, pub Measure<f64>);

/// The experiment section of an `exp card`
/// (`blut_types::experiment::CardExperiment`).
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Experiment {
    /// The experiment.
    pub experiment: Open<token::Experiment>,
    /// The arm.
    pub arm: Name<Ident>,
    /// The seed.
    pub seed: Measure<u64>,
    /// The scorecard the champion pointer was set from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scorecard_id: Option<Digest>,
    /// Its suite.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suite_hash: Option<Digest>,
    /// The verdicts that judged the arm.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub verdicts: Vec<Verdict>,
}

/// A verdict of the arm.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Verdict {
    /// Its id.
    pub verdict_id: Digest,
    /// What it decided: the kind of its decision.
    pub decision: blut_types::cloud::Word,
    /// The champion it was judged against.
    pub champion_hash: Open<token::Model>,
}

/// A licence and the sources that declare it.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Licence {
    /// The licence's name.
    pub licence: Said<LicenceName>,
    /// `<record>/<source id>`, sorted.
    pub sources: Vec<Said<SourceRef>>,
}

/// The licences of a card (`blut_types::report::CardLicences`).
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Licences {
    /// Each licence declared upstream by a record the boundary allows.
    pub licences: Vec<Licence>,
    /// The shown sources no declaration covers.
    pub undeclared: Vec<Open<Hash>>,
}

/// A name its grammar admits, or the fixed word `text`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(untagged, bound = "")]
pub enum Said<G> {
    /// The name.
    Name(Name<G>),
    /// `text`.
    Text(Template),
}

impl<G: Grammar> Said<G> {
    fn of(text: &str) -> Self {
        Name::parse(text).map_or(Self::Text(Template::TEXT), Self::Name)
    }
}

/// The grammar of a licence's name: words of `[A-Za-z0-9._+()-]`, one
/// space apart, at most 128 bytes, with no id-shaped part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LicenceName;

impl Grammar for LicenceName {
    fn admits(text: &str) -> bool {
        text.len() <= 128
            && !text.is_empty()
            && text.split(' ').all(|word| {
                !word.is_empty()
                    && word
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._+()-".contains(&b))
            })
            && !id_shaped(text)
    }
}

/// The grammar of a licence's source: `<record name>/<source id>`, each a
/// word of `[A-Za-z0-9_][A-Za-z0-9_.+@-]*`, at most 160 bytes, with no
/// id-shaped part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceRef;

impl Grammar for SourceRef {
    fn admits(text: &str) -> bool {
        let word = |w: &str| {
            let mut bytes = w.bytes();
            bytes
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
                && bytes.all(|b| b.is_ascii_alphanumeric() || b"_.+@-".contains(&b))
        };
        text.len() <= 160
            && text
                .split_once('/')
                .is_some_and(|(record, id)| word(record) && word(id))
            && !id_shaped(text)
    }
}

/// A model card an export shows: the JSON of a
/// `blut_types::report::LicensedModelCard`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Card {
    /// The model.
    pub model_hash: Open<Hash>,
    /// The run that produced it.
    pub job_id: Option<Open<Job>>,
    /// Its recipe.
    pub recipe: Option<Term>,
    /// Its configuration fingerprint.
    pub config_fingerprint: Option<Digest>,
    /// Its gate outcome.
    pub gate_outcome: Option<Term>,
    /// The sources it was built from, as far as the export shows them.
    pub data_sources: Vec<Open<Hash>>,
    /// The run's final metrics, by name.
    pub metrics: Vec<MetricValue>,
    /// The experiment that measured it (`exp card`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experiment: Option<Experiment>,
    /// The hash of the content above, in the card domain.
    pub card_hash: Digest,
    /// The pointers at the model (`exp card`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pointers: Vec<Name<Pointer>>,
    /// The licences declared upstream.
    pub licences: Licences,
    /// The hash of `[card_hash, licences]`, in the licences domain.
    pub licences_hash: Digest,
}

/// `[card_hash, licences]`: what `licences_hash` hashes.
#[derive(Serialize, Classified)]
struct Hashed<'a>(&'a Digest, &'a Licences);

impl Card {
    /// The card of `content`, its `pointers` and `licences`, hashed.
    fn of(content: Content, pointers: Vec<Name<Pointer>>, licences: Licences) -> Result<Self> {
        let card_hash = Digest::of_in(CARD_DOMAIN, &content).map_err(refused)?;
        let licences_hash =
            Digest::of_in(LICENCES_DOMAIN, &Hashed(&card_hash, &licences)).map_err(refused)?;
        let Content {
            model_hash,
            job_id,
            recipe,
            config_fingerprint,
            gate_outcome,
            data_sources,
            metrics,
            experiment,
        } = content;
        Ok(Self {
            model_hash,
            job_id,
            recipe,
            config_fingerprint,
            gate_outcome,
            data_sources,
            metrics,
            experiment,
            card_hash,
            pointers,
            licences,
            licences_hash,
        })
    }

    /// Whether `card_hash` and `licences_hash` are the hashes of what the
    /// card holds: the check a reader of its JSON makes.
    pub fn verify(&self) -> bool {
        let content = Content {
            model_hash: self.model_hash.clone(),
            job_id: self.job_id.clone(),
            recipe: self.recipe.clone(),
            config_fingerprint: self.config_fingerprint.clone(),
            gate_outcome: self.gate_outcome.clone(),
            data_sources: self.data_sources.clone(),
            metrics: self.metrics.clone(),
            experiment: self.experiment.clone(),
        };
        Card::of(content, Vec::new(), self.licences.clone()).is_ok_and(|card| {
            card.card_hash == self.card_hash && card.licences_hash == self.licences_hash
        })
    }

    /// The text `lineage card` and `exp card` print.
    pub fn render(
        &self,
    ) -> std::result::Result<Rendered, blut_types::cloud::gatekeeper::EmitError> {
        Rendered::of(self, text)
    }
}

/// A name, or the fixed word that stands for text.
fn said<G>(s: &Said<G>) -> String {
    match s {
        Said::Name(name) => name.as_str().to_string(),
        Said::Text(t) => t.as_str().to_string(),
    }
}

/// The text of `card`.
fn text(card: &Card) -> String {
    use std::fmt::Write as _;
    let or_dash = |t: Option<&str>| t.unwrap_or("-").to_string();
    let short = |h: &str| h.get(..12).unwrap_or(h).to_string();
    let mut s = String::new();
    let _ = writeln!(s, "model     : {}", card.model_hash.as_str());
    let _ = writeln!(s, "card_hash : {}", card.card_hash.as_str());
    if let Some(job) = &card.job_id {
        let _ = writeln!(s, "run       : {}", job.as_str());
    }
    let _ = writeln!(
        s,
        "recipe    : {}",
        or_dash(card.recipe.as_ref().map(|r| r.as_str()))
    );
    let _ = writeln!(
        s,
        "config_fp : {}",
        or_dash(card.config_fingerprint.as_ref().map(|d| d.as_str()))
    );
    let _ = writeln!(
        s,
        "gate      : {}",
        or_dash(card.gate_outcome.as_ref().map(|g| g.as_str()))
    );
    let _ = writeln!(s, "data ({}):", card.data_sources.len());
    for d in &card.data_sources {
        let _ = writeln!(s, "  {}", short(d.as_str()));
    }
    let _ = writeln!(s, "metrics ({}):", card.metrics.len());
    for MetricValue(name, value) in &card.metrics {
        let _ = writeln!(s, "  {} = {}", name.as_str(), value.get());
    }
    if let Some(e) = &card.experiment {
        let _ = writeln!(
            s,
            "experiment: {} arm {} seed {}",
            e.experiment.as_str(),
            e.arm.as_str(),
            e.seed.get()
        );
        if let (Some(card), Some(suite)) = (&e.scorecard_id, &e.suite_hash) {
            let _ = writeln!(
                s,
                "  scorecard {} on suite {}",
                card.as_str(),
                suite.as_str()
            );
        }
        for v in &e.verdicts {
            let _ = writeln!(
                s,
                "  verdict {}: {} against {}",
                v.verdict_id.as_str(),
                v.decision.as_str(),
                short(v.champion_hash.as_str())
            );
        }
    }
    if !card.pointers.is_empty() {
        let _ = writeln!(s, "pointers:");
        for pointer in &card.pointers {
            let _ = writeln!(s, "  {}", pointer.as_str());
        }
    }
    let l = &card.licences;
    let _ = writeln!(s, "licences ({}):", l.licences.len());
    for entry in &l.licences {
        let sources: Vec<String> = entry.sources.iter().map(said).collect();
        let _ = writeln!(s, "  {}: {}", said(&entry.licence), sources.join(", "));
    }
    let _ = writeln!(s, "undeclared ({}):", l.undeclared.len());
    for h in &l.undeclared {
        let _ = writeln!(s, "  {}", short(h.as_str()));
    }
    s
}

/// The content of the card of `root`, drawn from the graph upstream of it
/// and from one run: `origin` (a job and the tenant it must be in, from the
/// model registry) when the index holds its run in that tenant and the
/// boundary admits it, or else the job of `root`'s artifact row.
fn content<J: Judge>(
    judge: &J,
    root: &Open<Hash>,
    graph: &Graph,
    origin: Option<(&str, &str)>,
) -> Result<Content> {
    let mut data_sources: Vec<Open<Hash>> = graph
        .sources()
        .into_iter()
        .filter(|s| *s != root)
        .cloned()
        .collect();
    data_sources.sort();
    let mut content = Content {
        model_hash: root.clone(),
        job_id: None,
        recipe: None,
        config_fingerprint: None,
        gate_outcome: None,
        data_sources,
        metrics: Vec::new(),
        experiment: None,
    };
    if let Some((job, tenant)) = origin
        && fill(judge, &mut content, job, Some(tenant))?
    {
        return Ok(content);
    }
    let own = judge
        .lineage()
        .artifact_by_hash(root.as_str())
        .map_err(refused)?;
    if let Some(artifact) = own {
        fill(judge, &mut content, &artifact.job_id, None)?;
    }
    Ok(content)
}

/// Fill `content`'s run part from `job`, when the boundary admits it and
/// its run is not hidden ([`super::admit_run`]): its id, its run's recipe,
/// fingerprint and outcome, and its final metrics, none drawn from a line
/// marked restricted (§9). With `tenant`, only a run the index holds in that
/// tenant counts. Whether it filled anything.
fn fill<J: Judge>(
    judge: &J,
    content: &mut Content,
    job: &str,
    tenant: Option<&str>,
) -> Result<bool> {
    let db = judge.lineage();
    let row = db.get_run(job).map_err(refused)?;
    if let Some(tenant) = tenant
        && !row.as_ref().is_some_and(|r| same_tenant(&r.tenant, tenant))
    {
        return Ok(false);
    }
    let Some(job_id) = super::admit_run(judge, job)? else {
        return Ok(false);
    };
    content.job_id = Some(job_id);
    if let Some(row) = row
        && let Some(run) = judge.admit(Ran(row))?
    {
        let words = Recorded::of(&run, Ran::words);
        let r = &run.row().0;
        content.recipe = words.label(&r.recipe);
        content.config_fingerprint = run.digest();
        content.gate_outcome = r.outcome.as_deref().and_then(|o| words.label(o));
    }
    let mut metrics = Vec::new();
    for (name, value) in db.open_final_metrics(job).map_err(refused)? {
        let Some(name) = judge.admit_name::<Ident>(&name) else {
            continue;
        };
        let Some(row) = judge.admit(Metric {
            job: job.to_string(),
            value,
        })?
        else {
            continue;
        };
        metrics.push(MetricValue(name, row.measure(|m| m.value)));
    }
    metrics.sort_by(|a, b| a.0.cmp(&b.0));
    content.metrics = metrics;
    Ok(true)
}

/// Whether a run's tenant `run_tenant` is `tenant`. A tenant that does not
/// parse is no tenant, so it is never the same.
fn same_tenant(run_tenant: &str, tenant: &str) -> bool {
    matches!(
        (crate::tenant::Tenant::parse(run_tenant), crate::tenant::Tenant::parse(tenant)),
        (Some(run), Some(experiment)) if run == experiment
    )
}

/// The licences declared over the shown `graph`, by the records the
/// boundary allows (`dataset_sources::licences_over`, over admitted
/// content).
fn licences<J: Judge>(judge: &J, graph: &Graph) -> Result<Licences> {
    let mut inputs: HashMap<&str, Vec<&Open<Hash>>> = HashMap::new();
    for Edge(from, to) in &graph.edges {
        inputs.entry(to.as_str()).or_default().push(from);
    }
    let mut declared: HashSet<&str> = HashSet::new();
    let mut by_licence: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for node in &graph.nodes {
        let hash = node.content_hash.as_str();
        for record in judge.records_of_content(hash)? {
            if judge.admit_record(&record)?.is_none() {
                continue;
            }
            let Some(sources) = crate::dataset_sources::from_metadata(record.metadata.as_deref())?
            else {
                continue;
            };
            declared.insert(hash);
            for SourceLicence { id, licence, .. } in sources {
                by_licence
                    .entry(licence)
                    .or_default()
                    .insert(format!("{}/{id}", record.name));
            }
        }
    }
    // Upstream from the model, stopping at declarations: an input reached
    // this way reaches the model by a path no declaration covers.
    let mut undeclared: BTreeSet<&Open<Hash>> = BTreeSet::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut stack: Vec<&Open<Hash>> = vec![&graph.root];
    while let Some(node) = stack.pop() {
        if !seen.insert(node.as_str()) || declared.contains(node.as_str()) {
            continue;
        }
        match inputs.get(node.as_str()) {
            Some(parents) => stack.extend(parents.iter().copied()),
            None => {
                undeclared.insert(node);
            }
        }
    }
    Ok(Licences {
        licences: by_licence
            .into_iter()
            .map(|(licence, sources)| Licence {
                licence: Said::of(&licence),
                sources: sources.iter().map(|s| Said::of(s)).collect(),
            })
            .collect(),
        undeclared: undeclared.into_iter().cloned().collect(),
    })
}

/// The card of the admitted model hash `root`: its content, `experiment`
/// and `pointers`, and the licences declared upstream. `origin` is the job
/// the model registry says produced it and the tenant that job must be in
/// (`content`). Also whether the index knows `root` (an artifact row, or
/// an edge into it).
pub fn build_card<J: Judge>(
    judge: &J,
    root: &Open<Hash>,
    origin: Option<(&str, &str)>,
    experiment: Option<Experiment>,
    pointers: Vec<Name<Pointer>>,
) -> Result<(Card, bool)> {
    let (graph, known) = upstream(judge, root)?;
    let mut content = content(judge, root, &graph, origin)?;
    content.experiment = experiment;
    let licences = licences(judge, &graph)?;
    Ok((Card::of(content, pointers, licences)?, known))
}

/// The card of what `q` names (`lineage card`, the web card): `NotFound`
/// for what the index does not know and for what the boundary withholds
/// alike.
pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Card>> {
    let root = match resolve(judge, q)? {
        Found::Shown(root) => root,
        Found::Ambiguous(list) => return Ok(Found::Ambiguous(list)),
        Found::NotFound => return Ok(Found::NotFound),
    };
    let (card, known) = build_card(judge, &root, None, None, Vec::new())?;
    Ok(if known {
        Found::Shown(card)
    } else {
        Found::NotFound
    })
}

/// The hash of the card [`build`] exports for `hash`, for a local view that
/// shows it (`blut model show`): `None` when no card is exported, because
/// the index holds none, the boundary withholds or does not know `hash`,
/// or the stores refuse to be judged (logged, as every refusal is). A local
/// view does not fail for want of an export.
pub fn exported_card_hash(stores: &Stores, hash: &str) -> Option<String> {
    let card = || -> Result<Option<String>> {
        let Some(lineage) = stores.open_lineage()? else {
            return Ok(None);
        };
        Ok(
            match build(&ExportBoundary::open(&lineage, stores)?, hash)? {
                Found::Shown(card) => Some(card.card_hash.as_str().to_string()),
                Found::Ambiguous(_) | Found::NotFound => None,
            },
        )
    };
    card().unwrap_or_else(|error| {
        tracing::debug!("no exported card hash for {hash}: {error}");
        None
    })
}
