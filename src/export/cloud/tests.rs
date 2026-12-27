// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The typed export views over a fake boundary that withholds chosen
//! subjects (docs/EXPORT_BOUNDARY.md §15).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut_types::cloud::Admitted;
use blut_types::cloud::gatekeeper::{check, to_value};

use super::*;
use crate::custody::record::{Launch, record_launch};
use crate::custody::{Judgement, LaunchBase, LaunchInputs, LeafClass, Origin, Read, Verdict};
use crate::export::admit::{admit_unjudged, mint_unjudged};
use crate::lineage_db::{ArtifactRow, EdgeRow, MetricRow};

/// A boundary that allows everything but the subjects named withheld: a
/// job, hash, record id or name, tenant or path, as text.
pub(crate) struct Fake {
    pub(crate) db: LineageDb,
    pub(crate) withheld: BTreeSet<String>,
    pub(crate) records: Vec<DatasetRecord>,
    pub(crate) jobs: Option<PathBuf>,
}

impl Fake {
    pub(crate) fn new(db: LineageDb) -> Self {
        Self {
            db,
            withheld: BTreeSet::new(),
            records: Vec::new(),
            jobs: None,
        }
    }

    pub(crate) fn withhold(&mut self, subject: &str) {
        self.withheld.insert(subject.to_string());
    }

    fn shown(&self, text: &str) -> bool {
        !self.withheld.contains(text)
    }

    fn allows(&self, subject: Subject<'_>) -> bool {
        match subject {
            Subject::Hash(hash) => self.shown(hash),
            Subject::Job(job) => self.shown(job),
            Subject::Dataset(record) => self.shown(&record.id) && self.shown(&record.name),
            Subject::Model { tenant, hash } => self.shown(tenant) && self.shown(hash),
            Subject::Experiment { tenant } => self.shown(tenant),
            Subject::Tenant(tenant) => self.shown(tenant),
        }
    }
}

impl Judge for Fake {
    fn lineage(&self) -> &LineageDb {
        &self.db
    }

    fn admit_job(&self, job: &str) -> Result<Option<Open<token::Job>>> {
        Ok(self.shown(job).then(|| mint_unjudged(job)))
    }

    fn admit_hash(&self, hash: &str) -> Result<Option<Open<token::Hash>>> {
        Ok(self.shown(hash).then(|| mint_unjudged(hash)))
    }

    fn admit_record(&self, record: &DatasetRecord) -> Result<Option<Open<token::Record>>> {
        Ok(self
            .allows(Subject::Dataset(record))
            .then(|| mint_unjudged(&record.id)))
    }

    fn admit_model(&self, tenant: &str, hash: &str) -> Result<Option<Open<token::Model>>> {
        Ok(self
            .allows(Subject::Model { tenant, hash })
            .then(|| mint_unjudged(hash)))
    }

    fn admit_tenant(&self, label: &str) -> Option<Open<token::Tenant>> {
        self.shown(label).then(|| mint_unjudged(label))
    }

    fn admit_experiment(&self, tenant: &str, name: &str) -> Option<Open<token::Experiment>> {
        (self.shown(tenant) && self.shown(name)).then(|| mint_unjudged(name))
    }

    fn admit_name<G: blut_types::cloud::Grammar>(
        &self,
        text: &str,
    ) -> Option<blut_types::cloud::Name<G>> {
        let withheld = args::withheld_spellings(self).ok()?;
        withheld
            .find(text)
            .is_empty()
            .then(|| blut_types::cloud::Name::parse(text))
            .flatten()
    }

    fn admit_path(&self, path: &Path) -> Result<Option<Open<token::Path>>> {
        let text = path.display().to_string();
        Ok(self.shown(&text).then(|| mint_unjudged(&text)))
    }

    fn admit<R: Admissible>(&self, row: R) -> Result<Option<Admitted<R>>> {
        let subjects = row.subjects();
        let allowed = !subjects.is_empty() && subjects.iter().all(|s| self.allows(*s));
        drop(subjects);
        Ok(allowed.then(|| admit_unjudged(row)))
    }

    fn records(&self) -> Vec<DatasetRecord> {
        self.records.clone()
    }

    fn records_of_content(&self, hash: &str) -> Result<Vec<DatasetRecord>> {
        let mut shas = vec![hash.to_string()];
        if self.db.bridge_present()? {
            shas.extend(self.db.recorded_file_digests(hash)?);
        }
        Ok(self
            .records
            .iter()
            .filter(|r| shas.contains(&r.sha256))
            .cloned()
            .collect())
    }

    fn content_ids_of(&self, record: &DatasetRecord) -> Result<Vec<String>> {
        let mut out = vec![record.sha256.clone()];
        if self.db.bridge_present()? {
            out.extend(self.db.content_ids_holding(&record.sha256)?);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn job_dir(&self, job: &str) -> Option<PathBuf> {
        let dir = self.jobs.as_ref()?.join(job);
        dir.is_dir().then_some(dir)
    }
}

pub(crate) fn h(c: char) -> String {
    c.to_string().repeat(64)
}

const JOB: &str = "20270101-000000-000000001";
const OTHER: &str = "20270101-000000-000000002";
const PROSE: &str = "20270101-000000-000000003";
const TENANT: &str = "research/dev";

fn run(job: &str) -> RunRow {
    RunRow {
        job_id: job.into(),
        recipe: "train_joint".into(),
        config_fingerprint: Some(h('f')),
        git_sha: Some("0123456789abcdef0123456789abcdef01234567".into()),
        started_unix: Some(100),
        ended_unix: Some(200),
        outcome: Some("ok".into()),
        host: Some("ward7-gpu".into()),
        tenant: TENANT.into(),
        ram_gib: Some(64),
        ..RunRow::default()
    }
}

fn artifact(job: &str, idx: i64, stage: &str, hash: &str) -> ArtifactRow {
    ArtifactRow {
        job_id: job.into(),
        stage_idx: idx,
        stage_name: stage.into(),
        content_hash: hash.into(),
        kind: "checkpoint".into(),
        schema_ver: 1,
        sidecar_path: Some("/srv/ward 7/sidecar.json".into()),
        produced_unix: Some(100 + idx),
    }
}

fn edge(job: &str, to_idx: i64, input: &str, output: &str) -> EdgeRow {
    EdgeRow {
        job_id: job.into(),
        to_idx,
        input_hash: input.into(),
        output_hash: output.into(),
    }
}

fn record(name: &str, sha: &str, meta: serde_json::Value) -> DatasetRecord {
    DatasetRecord {
        id: format!("id-{name}"),
        name: name.into(),
        kind: "abir".into(),
        source_path: PathBuf::from("/srv/data").join(name),
        sha256: sha.into(),
        n_examples: 1,
        n_tokens: None,
        created_at: 1000,
        metadata: Some(meta.to_string()),
    }
}

/// `src ─► mid ─► leaf`, written by one run with final metrics.
fn chain() -> (Fake, [String; 3]) {
    let db = LineageDb::empty().unwrap();
    let (src, mid, leaf) = (h('a'), h('b'), h('c'));
    db.record_run(&run(JOB)).unwrap();
    db.record_artifact(&artifact(JOB, 0, "gen", &src)).unwrap();
    db.record_artifact(&artifact(JOB, 1, "encode", &mid))
        .unwrap();
    db.record_artifact(&artifact(JOB, 2, "train", &leaf))
        .unwrap();
    db.record_edge(&edge(JOB, 1, &src, &mid)).unwrap();
    db.record_edge(&edge(JOB, 2, &mid, &leaf)).unwrap();
    db.record_metrics(&[
        MetricRow {
            job_id: JOB.into(),
            node_idx: 2,
            step: -1,
            metric: "eval/loss".into(),
            value: 0.25,
            wall_unix: None,
            restricted: false,
        },
        MetricRow {
            job_id: JOB.into(),
            node_idx: 2,
            step: -1,
            metric: "acc".into(),
            value: 0.75,
            wall_unix: None,
            restricted: false,
        },
    ])
    .unwrap();
    (Fake::new(db), [src, mid, leaf])
}

/// A withheld hop ends the walk of the graph and of the trace: neither the
/// hop nor anything upstream of it is drawn, no edge touches it, and no
/// placeholder stands in for it. A withheld root is not found.
#[test]
fn trace_and_graph_cut_at_the_first_withheld_hop_with_no_placeholder() {
    let (mut fake, [src, mid, leaf]) = chain();
    let Found::Shown(whole) = graph::build(&fake, &leaf).unwrap() else {
        panic!("the whole graph is shown");
    };
    assert_eq!(whole.nodes.len(), 3);
    assert_eq!(whole.edges.len(), 2);
    let Found::Shown(trace) = trace::build(&fake, &leaf).unwrap() else {
        panic!("the whole trace is shown");
    };
    assert_eq!(trace.steps.len(), 3);

    fake.withhold(&mid);
    let Found::Shown(cut) = graph::build(&fake, &leaf).unwrap() else {
        panic!("the root is shown");
    };
    let hashes: Vec<&str> = cut.nodes.iter().map(|n| n.content_hash.as_str()).collect();
    assert_eq!(hashes, [leaf.as_str()]);
    assert!(cut.edges.is_empty());
    let json = to_value(&cut).unwrap().to_string();
    let dot = cut.to_dot().unwrap();
    for text in [json.as_str(), dot.as_str()] {
        assert!(!text.contains(&mid) && !text.contains(&src), "{text}");
        assert!(!text.contains("withheld"), "no placeholder: {text}");
    }
    let Found::Shown(trace) = trace::build(&fake, &leaf).unwrap() else {
        panic!("the root is traced");
    };
    let steps: Vec<&str> = trace
        .steps
        .iter()
        .map(|s| s.artifact.content_hash.as_str())
        .collect();
    assert_eq!(steps, [leaf.as_str()]);
    let json = to_value(&trace).unwrap().to_string();
    assert!(!json.contains(&mid) && !json.contains("withheld"), "{json}");

    fake.withhold(&leaf);
    assert_eq!(graph::build(&fake, &leaf).unwrap(), Found::NotFound);
    assert_eq!(trace::build(&fake, &leaf).unwrap(), Found::NotFound);
    assert_eq!(graph::build(&fake, &h('9')).unwrap(), Found::NotFound);
}

/// The registry the local card reads, holding `records`.
fn registry(dir: &Path, records: &[DatasetRecord]) -> rusqlite::Connection {
    let conn = crate::datasets_db::open_at(&dir.join("datasets.db")).unwrap();
    for record in records {
        crate::datasets_db::add(&conn, record).unwrap();
    }
    conn
}

/// Every exported card verifies, and its hashes are the local card's when
/// nothing is left out. Leaving a source out changes them; the card still
/// verifies.
#[test]
fn every_exported_card_verifies_and_equals_the_local_card_hash_when_nothing_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, [src, _, leaf]) = chain();
    fake.records = vec![
        record(
            "tuh@v3",
            &src,
            serde_json::json!({"sources": [{"id": "tuh-eeg", "licence": "Restricted Health Data License 1.0"}]}),
        ),
        record(
            "chb@v1",
            &src,
            serde_json::json!({"sources": [{"id": "chb", "licence": "ODC-By-1.0"}]}),
        ),
    ];
    let datasets = registry(dir.path(), &fake.records);
    let local = crate::dataset_sources::model_card_with_licences(
        crate::lineage_db::LocalOnly::box_owner(),
        &fake.db,
        &datasets,
        &leaf,
    )
    .unwrap()
    .unwrap();
    assert!(local.verify());

    let Found::Shown(card) = card::build(&fake, &leaf).unwrap() else {
        panic!("the card is shown");
    };
    let parsed: crate::lineage_report::LicensedModelCard =
        serde_json::from_value(to_value(&card).unwrap()).unwrap();
    assert!(parsed.verify(), "{parsed:#?}");
    assert_eq!(parsed, local, "nothing is left out");
    assert_eq!(card.card_hash.as_str(), local.card.card_hash);
    assert_eq!(card.licences_hash.as_str(), local.licences_hash);

    // A record the boundary withholds declares nothing in the export.
    fake.withhold("tuh@v3");
    let Found::Shown(card) = card::build(&fake, &leaf).unwrap() else {
        panic!("the card is shown");
    };
    let parsed: crate::lineage_report::LicensedModelCard =
        serde_json::from_value(to_value(&card).unwrap()).unwrap();
    assert!(parsed.verify());
    assert_eq!(parsed.card.card_hash, local.card.card_hash);
    assert_ne!(parsed.licences_hash, local.licences_hash);
    let json = to_value(&card).unwrap().to_string();
    assert!(
        !json.contains("tuh") && !json.contains("Restricted"),
        "{json}"
    );

    // The run withheld: the card names neither it nor its numbers.
    fake.withhold(JOB);
    let Found::Shown(card) = card::build(&fake, &leaf).unwrap() else {
        panic!("the model is still shown");
    };
    let parsed: crate::lineage_report::LicensedModelCard =
        serde_json::from_value(to_value(&card).unwrap()).unwrap();
    assert!(parsed.verify());
    assert_eq!(parsed.card.content.job_id, None);
    assert!(parsed.card.content.metrics.is_empty());
    assert_ne!(parsed.card.card_hash, local.card.card_hash);
}

/// The open version of a corpus keeps its own name when a sibling version
/// declaring the same source is withheld, and its entry keeps every field,
/// `clinical: false` included. Its licence text leaves whole.
#[test]
fn catalog_cloud_keeps_an_open_versions_name_when_a_sibling_is_withheld() {
    let (mut fake, [src, mid, leaf]) = chain();
    let source =
        serde_json::json!([{"id": "tuh-eeg", "licence": "Restricted Health Data License"}]);
    fake.records = vec![
        record(
            "tuh@v1",
            &h('d'),
            serde_json::json!({"restricted": true, "sources": source}),
        ),
        record(
            "tuh@v3",
            &src,
            serde_json::json!({"modality": "eeg", "fs": 256.0, "channels": 21, "dtype": "i16",
                               "sources": source}),
        ),
    ];
    fake.withhold("tuh@v1");
    let entries = catalog::entries(&fake).unwrap();
    assert_eq!(entries.len(), 1);
    let json = to_value(&entries[0].entry).unwrap();
    assert_eq!(
        json,
        serde_json::json!({
            "name": "tuh",
            "version": "v3",
            "kind": "abir",
            "hash": src,
            "schema": {"modality": "eeg", "fs": 256.0, "channels": 21, "dtype": "i16"},
            "clinical": false,
            "produced_by": "gen",
            "consumers": [mid],
            "ingest_unix": 1000,
        })
    );
    // It parses as the local entry.
    let local: crate::catalog::CatalogEntry = serde_json::from_value(json).unwrap();
    assert!(!local.clinical);
    let query = crate::catalog::CatalogQuery::parse("modality:eeg fs:256").unwrap();
    assert!(entries[0].matches(&query, &[]));

    let Found::Shown(card) = card::build(&fake, &leaf).unwrap() else {
        panic!("the card is shown");
    };
    let card = to_value(&card).unwrap();
    assert_eq!(
        card["licences"]["licences"],
        serde_json::json!([{"licence": "Restricted Health Data License",
                            "sources": ["tuh@v3/tuh-eeg"]}])
    );
}

/// The custody record of an Open launch of `job` in `jobs`, with `values`
/// and their leaves' classes.
fn launched(
    jobs: &Path,
    index: &LineageDb,
    job: &str,
    values: Vec<(Origin, serde_json::Value)>,
    mut leaves: BTreeMap<String, LeafClass>,
) {
    // Each object key the test did not class is a token, as the launch
    // judge classes a plain key (at `<member>~key`).
    fn keys(value: &serde_json::Value, pointer: &str, out: &mut BTreeMap<String, LeafClass>) {
        match value {
            serde_json::Value::Object(members) => {
                for (key, v) in members {
                    let member = format!("{pointer}/{}", key.replace('~', "~0").replace('/', "~1"));
                    out.entry(crate::custody::judge::key_pointer(&member))
                        .or_insert(LeafClass::Token);
                    keys(v, &member, out);
                }
            }
            serde_json::Value::Array(values) => {
                for (i, v) in values.iter().enumerate() {
                    keys(v, &format!("{pointer}/{i}"), out);
                }
            }
            _ => {}
        }
    }
    for (i, (_, value)) in values.iter().enumerate() {
        keys(value, &format!("/{i}"), &mut leaves);
    }
    launched_classed(jobs, index, job, values, leaves);
}

/// [`launched`] with exactly the leaf classes `leaves`, keys included.
fn launched_classed(
    jobs: &Path,
    index: &LineageDb,
    job: &str,
    values: Vec<(Origin, serde_json::Value)>,
    leaves: BTreeMap<String, LeafClass>,
) {
    let tenant = crate::tenant::Tenant::parse(TENANT).unwrap();
    let base = LaunchBase {
        cwd: "/work".into(),
        env_digest: "e".repeat(64),
        host_id: "h".into(),
        ..LaunchBase::default()
    };
    let inputs = LaunchInputs {
        values,
        ..Default::default()
    };
    let judgement = Judgement {
        verdict: Verdict::Open,
        grants: Vec::new(),
        reads: Vec::new(),
        leaves,
    };
    let launch = Launch {
        job_id: job,
        tenant: &tenant,
        base: &base,
        inputs: &inputs,
        judgement: &judgement,
        restriction_epoch: 1,
        minted_unix: 1_700_000_000,
    };
    record_launch(&jobs.join(job), &launch, index).unwrap();
}

/// The fixture of the argument tests: run `JOB` launched with tokens,
/// numbers, prose and reads, `OTHER` an indexed run of recipe `finetune`.
fn argued() -> (Fake, tempfile::TempDir, serde_json::Value) {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, _) = chain();
    fake.jobs = Some(dir.path().to_path_buf());
    let mut other = run(OTHER);
    other.recipe = "finetune".into();
    fake.db.record_run(&other).unwrap();
    fake.records = vec![
        record("tuh@v1", &h('d'), serde_json::json!({"restricted": true})),
        record("chb@v1", &h('e'), serde_json::json!({})),
    ];
    fake.withhold("tuh@v1");
    fake.withhold("/srv/ward 7/x.edf");
    let args = serde_json::json!({
        "lr": 0.5,
        "epochs": 3,
        "amp": true,
        "optimizer": "soap",
        "corpus": "TUH",
        "after": OTHER,
        "note": "patient Alice, ward 7",
        "data": "/srv/open/a.edf",
        "ward": "/srv/ward 7/x.edf",
        "pin": "chb@v1",
        "Ward 7 ICU": 1,
    });
    let leaves: BTreeMap<String, LeafClass> = [
        ("/0/optimizer", LeafClass::Token),
        ("/0/corpus", LeafClass::Token),
        ("/0/after", LeafClass::Token),
        ("/0/note", LeafClass::Text),
        (
            "/0/data",
            LeafClass::Reads {
                reads: vec![Read::Path {
                    value: "/srv/open/a.edf".into(),
                    stat: None,
                }],
            },
        ),
        (
            "/0/ward",
            LeafClass::Reads {
                reads: vec![Read::Path {
                    value: "/srv/ward 7/x.edf".into(),
                    stat: None,
                }],
            },
        ),
        (
            "/0/pin",
            LeafClass::Reads {
                reads: vec![Read::Record {
                    value: "id-chb@v1".into(),
                }],
            },
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    launched(
        dir.path(),
        &fake.db,
        JOB,
        vec![
            (Origin::RecipeArgs, args.clone()),
            (
                Origin::Env {
                    name: "API_TOKEN".into(),
                },
                serde_json::json!("secret-value"),
            ),
        ],
        leaves,
    );
    (fake, dir, args)
}

/// An Open run's tokens, numbers and admitted reads leave; prose leaves as
/// `text`; a token naming a withheld record or a job, and a withheld read,
/// as `withheld`; a key that is no parameter key and the environment are
/// left out. Index arguments that are none of the custody inputs hide the
/// run.
#[test]
fn cloud_args_emit_an_open_runs_tokens_numbers_and_admitted_reads() {
    let (fake, _dir, args) = argued();
    let job = mint_unjudged(JOB);
    let args::RunArgs::Shown(shown) = args::for_run(&fake, &job, TENANT, None).unwrap() else {
        panic!("the arguments are shown");
    };
    let json = to_value(&shown).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"inputs": [{"origin": "recipe-args", "value": {
            "lr": 0.5,
            "epochs": 3,
            "amp": true,
            "optimizer": "soap",
            "corpus": "withheld",
            "after": "withheld",
            "note": "text",
            "data": "/srv/open/a.edf",
            "ward": "withheld",
            "pin": "id-chb@v1",
        }}]})
    );
    let text = json.to_string();
    assert!(
        !text.contains("secret") && !text.contains("Alice"),
        "{text}"
    );

    // The index's arguments agree with the custody inputs: shown.
    let agreed = args.to_string();
    assert!(matches!(
        args::for_run(&fake, &job, TENANT, Some(&agreed)).unwrap(),
        args::RunArgs::Shown(_)
    ));
    // They do not: the run is hidden, in a trace too.
    let other = serde_json::json!({"lr": 0.5}).to_string();
    assert_eq!(
        args::for_run(&fake, &job, TENANT, Some(&other)).unwrap(),
        args::RunArgs::Hidden
    );
    let mut row = run(JOB);
    row.args_json = Some(other);
    fake.db.record_run(&row).unwrap();
    assert_eq!(trace::admitted_run(&fake, JOB).unwrap(), None);
    // A run with no custody record has no arguments to show.
    assert_eq!(
        args::for_run(&fake, &mint_unjudged(OTHER), TENANT, None).unwrap(),
        args::RunArgs::None
    );
}

/// No builder emits a naked leaf, whatever the boundary withholds: the
/// Gatekeeper passes every view's output.
#[test]
fn no_view_emits_a_naked_leaf() {
    let (mut fake, _dir, _) = argued();
    let [src, mid, leaf] = [h('a'), h('b'), h('c')];
    fake.records.push(record(
        "tuh@v3",
        &src,
        serde_json::json!({"modality": "eeg", "fs": 256.0,
                           "sources": [{"id": "tuh-eeg", "licence": "CC-BY-4.0"}]}),
    ));
    let mut row = run(PROSE);
    row.recipe = "two words".into();
    fake.db.record_run(&row).unwrap();
    for withheld in [None, Some(mid.as_str()), Some(src.as_str()), Some(OTHER)] {
        if let Some(subject) = withheld {
            fake.withhold(subject);
        }
        if let Found::Shown(graph) = graph::build(&fake, &leaf).unwrap() {
            check(&graph).unwrap();
        }
        if let Found::Shown(trace) = trace::build(&fake, &leaf).unwrap() {
            check(&trace).unwrap();
        }
        if let Found::Shown(card) = card::build(&fake, &leaf).unwrap() {
            check(&card).unwrap();
        }
        for other in [OTHER, PROSE] {
            if let Found::Shown(diff) = diff::build(&fake, JOB, other).unwrap() {
                check(&diff).unwrap();
            }
        }
        for projected in catalog::entries(&fake).unwrap() {
            check(&projected.entry).unwrap();
        }
        if let args::RunArgs::Shown(args) =
            args::for_run(&fake, &mint_unjudged(JOB), TENANT, None).unwrap()
        {
            check(&args).unwrap();
        }
    }
}

/// AL-V4: an object key is checked as a token is. A key that is a spelling
/// of a record the boundary withholds is left out with its value, in the
/// arguments and in a diff's paths: the text a value is `withheld` for does
/// not leave as a key.
#[test]
fn a_key_naming_a_withheld_record_is_left_out_as_its_value_is_withheld() {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, _) = chain();
    fake.jobs = Some(dir.path().to_path_buf());
    fake.db.record_run(&run(OTHER)).unwrap();
    fake.records = vec![record(
        "ward7@v1",
        &h('d'),
        serde_json::json!({"clinical": true}),
    )];
    fake.withhold("ward7@v1");
    let args = serde_json::json!({"ward7": {"lr": 0.5}, "x": "ward7", "keep": {"lr": 0.5}});
    let leaves = [("/0/x".to_string(), LeafClass::Token)]
        .into_iter()
        .collect();
    launched(
        dir.path(),
        &fake.db,
        JOB,
        vec![(Origin::RecipeArgs, args)],
        leaves,
    );
    let args::RunArgs::Shown(shown) =
        args::for_run(&fake, &mint_unjudged(JOB), TENANT, None).unwrap()
    else {
        panic!("the arguments are shown");
    };
    assert_eq!(
        to_value(&shown).unwrap(),
        serde_json::json!({"inputs": [{"origin": "recipe-args", "value": {
            "keep": {"lr": 0.5},
            "x": "withheld",
        }}]})
    );
    let Found::Shown(diff) = diff::build(&fake, JOB, OTHER).unwrap() else {
        panic!("both runs are shown");
    };
    let text = to_value(&diff).unwrap().to_string();
    assert!(text.contains("0/keep/lr"), "the diff has paths: {text}");
    assert!(!text.to_lowercase().contains("ward7"), "{text}");
}

/// AL-V4: a token or a key that holds a withheld record's spelling as a
/// word (at word boundaries, without case: as the launch judge and the sweep
/// find registry names, docs/EXPORT_BOUNDARY.md §3.3 item 5) is withheld as
/// one that is the spelling whole: `ward7_eeg`, `WARD7.v2`, the key
/// `data/ward7`. A word that only holds the letters (`reward7`) leaves.
#[test]
fn a_token_or_key_holding_a_withheld_records_name_as_a_word_is_withheld() {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, _) = chain();
    fake.jobs = Some(dir.path().to_path_buf());
    fake.db.record_run(&run(OTHER)).unwrap();
    fake.records = vec![record(
        "ward7@v1",
        &h('d'),
        serde_json::json!({"clinical": true}),
    )];
    fake.withhold("ward7@v1");
    let args = serde_json::json!({
        "data/ward7": 1, "ward7_lr": {"lr": 0.5}, "keep": {"lr": 0.5},
        "x": "ward7_eeg", "y": "WARD7.v2", "z": "reward7",
    });
    let leaves = ["/0/x", "/0/y", "/0/z"]
        .into_iter()
        .map(|p| (p.to_string(), LeafClass::Token))
        .collect();
    launched(
        dir.path(),
        &fake.db,
        JOB,
        vec![(Origin::RecipeArgs, args)],
        leaves,
    );
    let args::RunArgs::Shown(shown) =
        args::for_run(&fake, &mint_unjudged(JOB), TENANT, None).unwrap()
    else {
        panic!("the arguments are shown");
    };
    assert_eq!(
        to_value(&shown).unwrap(),
        serde_json::json!({"inputs": [{"origin": "recipe-args", "value": {
            "keep": {"lr": 0.5},
            "x": "withheld",
            "y": "withheld",
            "z": "reward7",
        }}]})
    );
    let Found::Shown(diff) = diff::build(&fake, JOB, OTHER).unwrap() else {
        panic!("both runs are shown");
    };
    let text = to_value(&diff).unwrap().to_string();
    assert!(text.contains("0/keep/lr"), "the diff has paths: {text}");
    assert!(
        !text.to_lowercase().replace("reward7", "").contains("ward7"),
        "{text}"
    );
}

/// A token's answer never says whether a withheld hash begins with it
/// (§7.2, §15): a hex token too short to name a hash leaves as itself,
/// whatever the index holds, here a withheld hash it begins that the index
/// knows only as an edge's input; one long enough to name a hash is
/// `withheld` whether or not any store holds one it begins.
#[test]
fn a_hex_token_answers_alike_whatever_hash_it_begins() {
    let shown = |held: bool| {
        let dir = tempfile::tempdir().unwrap();
        let (mut fake, _) = chain();
        fake.jobs = Some(dir.path().to_path_buf());
        if held {
            let held = format!("abcdef0123{}", "4".repeat(54));
            fake.db
                .record_edge(&edge(OTHER, 0, &held, &h('7')))
                .unwrap();
            fake.withhold(&held);
        }
        let args = serde_json::json!({
            "tag": "AbCdEf0123",
            "free": "fedcba9876",
            "long": "abcdef012344",
        });
        let leaves = ["/0/tag", "/0/free", "/0/long"]
            .into_iter()
            .map(|p| (p.to_string(), LeafClass::Token))
            .collect();
        launched(
            dir.path(),
            &fake.db,
            JOB,
            vec![(Origin::RecipeArgs, args)],
            leaves,
        );
        let args::RunArgs::Shown(shown) =
            args::for_run(&fake, &mint_unjudged(JOB), TENANT, None).unwrap()
        else {
            panic!("the arguments are shown");
        };
        to_value(&shown).unwrap()
    };
    let want = serde_json::json!({"inputs": [{"origin": "recipe-args", "value": {
        "tag": "AbCdEf0123",
        "free": "fedcba9876",
        "long": "withheld",
    }}]});
    assert_eq!(shown(false), want);
    assert_eq!(shown(true), want);
}

/// AL-V3: a hidden run (the index's arguments are none of its custody
/// inputs) is in no view. The card names neither its job nor its recipe,
/// fingerprint or metrics; no graph node or trace step names its job, and
/// no catalog entry its stage. Before it is hidden, each does.
#[test]
fn a_hidden_run_is_named_by_no_view() {
    let (mut fake, _dir, _) = argued();
    let [src, _, leaf] = [h('a'), h('b'), h('c')];
    fake.records
        .push(record("open@v1", &src, serde_json::json!({})));
    let views = |fake: &Fake| {
        let Found::Shown(card) = card::build(fake, &leaf).unwrap() else {
            panic!("the card is shown");
        };
        let Found::Shown(graph) = graph::build(fake, &leaf).unwrap() else {
            panic!("the graph is shown");
        };
        let Found::Shown(trace) = trace::build(fake, &leaf).unwrap() else {
            panic!("the trace is shown");
        };
        let entries: Vec<serde_json::Value> = catalog::entries(fake)
            .unwrap()
            .iter()
            .map(|p| to_value(&p.entry).unwrap())
            .collect();
        (card, graph, trace, entries)
    };
    let (card, graph, trace, entries) = views(&fake);
    assert!(card.job_id.is_some() && card.recipe.is_some() && !card.metrics.is_empty());
    assert!(graph.nodes.iter().all(|n| n.job_id.is_some()));
    assert!(trace.steps.iter().all(|s| s.run.is_some()));
    let open = entries.iter().find(|e| e["name"] == "open").unwrap();
    assert_eq!(open["produced_by"], "gen");

    let mut row = run(JOB);
    row.args_json = Some(serde_json::json!({"lr": 0.5}).to_string());
    fake.db.record_run(&row).unwrap();
    let (card, graph, trace, entries) = views(&fake);
    assert_eq!(
        (&card.job_id, &card.recipe, &card.config_fingerprint),
        (&None, &None, &None)
    );
    assert!(card.metrics.is_empty());
    assert!(graph.nodes.iter().all(|n| n.job_id.is_none()));
    assert!(
        trace
            .steps
            .iter()
            .all(|s| s.run.is_none() && s.artifact.job_id.is_none())
    );
    let open = entries.iter().find(|e| e["name"] == "open").unwrap();
    assert!(open["produced_by"].is_null(), "{open}");
    for text in [
        to_value(&card).unwrap().to_string(),
        to_value(&graph).unwrap().to_string(),
        to_value(&trace).unwrap().to_string(),
    ] {
        assert!(!text.contains(JOB), "{text}");
    }
}

/// A diff shows the differences of two admitted runs. An input is shown as
/// the graph shows an edge, only when both of its ends are admitted: a
/// withheld input, and an admitted one whose edge made a withheld output,
/// are left out with no placeholder, so what is shown counts nothing
/// withheld (§1, §8). A withheld run is not found.
#[test]
fn a_diff_shows_only_the_inputs_of_edges_it_may_draw() {
    let (mut fake, _dir, _) = argued();
    let shown = |fake: &Fake| {
        let Found::Shown(diff) = diff::build(fake, JOB, OTHER).unwrap() else {
            panic!("both runs are shown");
        };
        to_value(&diff).unwrap()
    };
    let before = shown(&fake);
    assert_eq!(
        before["recipe"],
        serde_json::json!(["train_joint", "finetune"])
    );
    fake.db
        .record_edge(&edge(OTHER, 0, &h('9'), &h('8')))
        .unwrap();
    fake.db
        .record_edge(&edge(OTHER, 1, &h('a'), &h('6')))
        .unwrap();
    fake.withhold(&h('9'));
    fake.withhold(&h('6'));
    assert_eq!(shown(&fake), before);
    // An edge whose ends are both admitted is drawn.
    fake.db
        .record_edge(&edge(OTHER, 2, &h('a'), &h('5')))
        .unwrap();
    let after = shown(&fake);
    assert_eq!(after["input_hashes"][1], serde_json::json!([h('a')]));
    for hidden in [h('9'), h('6')] {
        assert!(!after.to_string().contains(&hidden), "{after}");
    }
    fake.withhold(OTHER);
    assert_eq!(diff::build(&fake, JOB, OTHER).unwrap(), Found::NotFound);
}

/// The views no longer scrub: the redaction module, its tree walker, the
/// old views and `Visibility` are gone, and nothing that ships names their
/// functions (X19, X20, X25, E11).
#[test]
fn redact_rs_and_visibility_export_are_gone() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for gone in [
        "src/export/redact.rs",
        "src/export/tree.rs",
        "src/export/views.rs",
    ] {
        assert!(!root.join(gone).exists(), "{gone}");
    }
    let watch = crate::export::token::source_guard::Watch {
        idents: &[
            "redact",
            "redact_typed",
            "redact_json_text",
            "scrub",
            "scrub_rendered",
            "export_rendered",
            "export_json",
            "export_json_pretty",
            "card_as_shown",
            "model_card_as_shown",
            "Visibility",
            "TraceView",
        ],
        ..Default::default()
    };
    // Names that mean something else where they stand: blut-gha's
    // `Visibility` is a repository's, and a cloud location's `redact` hides
    // a URL's credentials.
    let other_meaning = |file: &str, what: &str| match what {
        "Visibility" => file.starts_with("crates/blut-gha/"),
        "redact" => {
            file.starts_with("crates/blut-store-s3/")
                || ["src/cloud/location.rs", "src/cli/cloud.rs"].contains(&file)
        }
        _ => false,
    };
    let mut found = Vec::new();
    for (file, ast) in crate::export::token::source_guard::sources() {
        for what in crate::export::token::source_guard::uses(&ast, watch) {
            if !other_meaning(&file, &what) {
                found.push(format!("{file}: {what}"));
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// The lineage walkers skip the boundary, so they take a capability only a
/// local view makes (docs/EXPORT_BOUNDARY.md §11): `LocalOnly::box_owner`
/// is called, outside tests, only in the local views listed here, and the
/// web sidecar names neither it nor `LocalOnly`. A file that needs one adds
/// itself to the list, where review sees it.
#[test]
fn only_a_local_view_makes_the_walkers_capability() {
    use crate::export::token::source_guard::{Watch, sources, uses};
    const LOCAL_VIEWS: &[&str] = &["src/cli/lineage.rs"];
    let watch = Watch {
        idents: &["box_owner", "LocalOnly"],
        ..Default::default()
    };
    // The scan sees a call: the guard can fail.
    let planted =
        syn::parse_file("fn leak() { let _ = blut::lineage_db::LocalOnly::box_owner(); }").unwrap();
    assert!(uses(&planted, watch).contains("box_owner"));
    let mut found = Vec::new();
    let mut minted = Vec::new();
    for (file, ast) in sources() {
        let named = uses(&ast, watch);
        if file.starts_with("crates/blut-web/") && !named.is_empty() {
            found.push(format!("{file}: {named:?}"));
        }
        if named.contains("box_owner") {
            minted.push(file.clone());
            if !LOCAL_VIEWS.contains(&file.as_str()) {
                found.push(format!("{file}: box_owner"));
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
    assert_eq!(minted, LOCAL_VIEWS, "every listed view makes one");
}

/// G7: an object key leaves only as the token the launch judge classed it
/// (its leaf at `<member>~key`). A key the judge found a read in (an
/// unregistered path under an open root, `cohort/sub_jd.edf`), a key it
/// classed as text, and a key it classed not at all are left out with
/// their values: the same text as a value would be `withheld` or `text`.
#[test]
fn a_key_leaves_only_as_the_token_the_judge_classed_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, _) = chain();
    fake.jobs = Some(dir.path().to_path_buf());
    let args = serde_json::json!({
        "cohort/sub_jd.edf": 1,
        "note": {"lr": 0.5},
        "bare": 2,
        "keep": {"lr": 0.5},
    });
    let read = Read::Write {
        value: "/srv/open".into(),
        rest: "cohort/sub_jd.edf".into(),
    };
    let leaves: BTreeMap<String, LeafClass> = [
        (
            "/0/cohort~1sub_jd.edf~key",
            LeafClass::Reads { reads: vec![read] },
        ),
        ("/0/note~key", LeafClass::Text),
        ("/0/keep~key", LeafClass::Token),
        ("/0/keep/lr~key", LeafClass::Token),
    ]
    .into_iter()
    .map(|(p, c)| (p.to_string(), c))
    .collect();
    launched_classed(
        dir.path(),
        &fake.db,
        JOB,
        vec![(Origin::RecipeArgs, args)],
        leaves,
    );
    let args::RunArgs::Shown(shown) =
        args::for_run(&fake, &mint_unjudged(JOB), TENANT, None).unwrap()
    else {
        panic!("the arguments are shown");
    };
    assert_eq!(
        to_value(&shown).unwrap(),
        serde_json::json!({"inputs": [{"origin": "recipe-args", "value": {
            "keep": {"lr": 0.5},
        }}]})
    );
}

/// An engine-owned field the judge found naming something (`Engine`: a
/// node id that spells an unregistered withheld path) restricts nothing,
/// but never leaves: it is `withheld`, and its text is no run token. One
/// that names nothing leaves as the token it is.
#[test]
fn cloud_args_withhold_an_engine_owned_field_that_names_something() {
    let dir = tempfile::tempdir().unwrap();
    let (mut fake, _) = chain();
    fake.jobs = Some(dir.path().to_path_buf());
    let named = serde_json::json!({"node_id": "ward7", "argv": ["uname"]});
    let plain = serde_json::json!({"node_id": "remote", "argv": ["uname"]});
    let leaves: BTreeMap<String, LeafClass> = [
        ("/0/node_id", LeafClass::Engine),
        ("/0/argv/0", LeafClass::Token),
        ("/1/node_id", LeafClass::Token),
        ("/1/argv/0", LeafClass::Token),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    launched(
        dir.path(),
        &fake.db,
        JOB,
        vec![
            (Origin::Node { id: "0".into() }, named),
            (Origin::Node { id: "1".into() }, plain),
        ],
        leaves,
    );
    let job = mint_unjudged(JOB);
    let args::RunArgs::Shown(shown) = args::for_run(&fake, &job, TENANT, None).unwrap() else {
        panic!("the arguments are shown");
    };
    let json = to_value(&shown).unwrap();
    assert_eq!(json["inputs"][0]["value"]["node_id"], "withheld", "{json}");
    assert_eq!(json["inputs"][0]["value"]["argv"][0], "uname", "{json}");
    assert_eq!(json["inputs"][1]["value"]["node_id"], "remote", "{json}");
    assert!(!json.to_string().contains("ward7"), "{json}");

    // The same text as a token elsewhere leaves there, never at the
    // engine-owned field.
    let echo = serde_json::json!({"node_id": "b", "argv": ["echo", "ward7"]});
    let leaves: BTreeMap<String, LeafClass> = [
        ("/0/node_id", LeafClass::Engine),
        ("/0/argv/0", LeafClass::Token),
        ("/1/node_id", LeafClass::Token),
        ("/1/argv/0", LeafClass::Token),
        ("/1/argv/1", LeafClass::Token),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    launched(
        dir.path(),
        &fake.db,
        OTHER,
        vec![
            (
                Origin::Node { id: "0".into() },
                serde_json::json!({"node_id": "ward7", "argv": ["uname"]}),
            ),
            (Origin::Node { id: "1".into() }, echo),
        ],
        leaves,
    );
    let other = mint_unjudged(OTHER);
    let args::RunArgs::Shown(shown) = args::for_run(&fake, &other, TENANT, None).unwrap() else {
        panic!("the arguments are shown");
    };
    let json = to_value(&shown).unwrap();
    assert_eq!(json["inputs"][0]["value"]["node_id"], "withheld", "{json}");
    assert_eq!(json["inputs"][1]["value"]["argv"][1], "ward7", "{json}");
}
