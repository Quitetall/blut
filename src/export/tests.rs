// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The allow predicate (docs/EXPORT_BOUNDARY.md §6), the sweep (§9) and the
//! owner's acts (§12), against a real index, registry and job directories
//! in a temporary data directory. Every surface is held to the predicate by
//! the export matrix (`crates/blut-web/tests/export_matrix.rs`).

use std::path::{Path, PathBuf};

use super::*;
use crate::custody::record::{Launch, append_log, read_log, record_launch};
use crate::custody::{
    Grant, Judgement, LaunchBase, LaunchInputs, LogEntry, Origin, Read, Reason, ReasonCode,
    Verdict, VerdictWord,
};
use crate::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, RunRow};

mod epoch;
mod repair;
mod repair2;
mod state;
mod state_review;

/// A 64-hex hash of `c` repeated.
fn h(c: char) -> String {
    c.to_string().repeat(64)
}

/// The tenant the open jobs run in.
const DEV: &str = "research/dev";

/// The `n`th job id minted after the marker cutover.
fn job(n: u32) -> String {
    format!("20261224-000000-{n:09}")
}

/// The `n`th job id minted before it: a legacy job.
fn legacy(n: u32) -> String {
    format!("20261101-000000-{n:09}")
}

fn restricted(code: ReasonCode) -> Verdict {
    Verdict::Restricted(vec![Reason {
        code,
        origin: None,
        pointer: "/inputs/0".into(),
    }])
}

/// The judge `blut export rejudge` would run were the current judge to
/// find the job Open, its grants and reads as launched.
fn open_judge(
    rejudging: &crate::custody::attest::Rejudging<'_>,
) -> crate::error::Result<Judgement> {
    Ok(Judgement {
        verdict: Verdict::Open,
        grants: rejudging.record.grants.clone(),
        reads: rejudging.record.reads.clone(),
        leaves: Default::default(),
    })
}

/// A data directory with its stores.
struct World {
    dir: tempfile::TempDir,
    stores: Stores,
    db: LineageDb,
}

impl World {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let stores = Stores::under(dir.path());
        std::fs::create_dir_all(&stores.jobs).unwrap();
        let db = LineageDb::open_at(&stores.lineage).unwrap();
        Self { dir, stores, db }
    }

    /// A file `rel` with `body`, its parents made: its canonical path.
    fn file(&self, rel: &str, body: &str) -> PathBuf {
        let path = self.dir.path().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        std::fs::canonicalize(path).unwrap()
    }

    fn boundary(&self) -> ExportBoundary<'_> {
        ExportBoundary::open(&self.db, &self.stores).unwrap()
    }

    fn allows_job(&self, job: &str) -> bool {
        self.boundary().allows(Subject::Job(job)).unwrap()
    }

    fn allows_hash(&self, hash: &str) -> bool {
        self.boundary().allows(Subject::Hash(hash)).unwrap()
    }

    fn record_allowed(&self, record: &crate::datasets_db::DatasetRecord) -> bool {
        self.boundary().allows(Subject::Dataset(record)).unwrap()
    }

    fn reasons(&self, id: &str) -> Vec<Withholding> {
        self.boundary().why(id).unwrap()
    }

    fn job_dir(&self, job: &str) -> PathBuf {
        self.stores.jobs.join(job)
    }

    fn run_row(&self, job: &str, tenant: &str, args: Option<&str>) {
        self.db
            .record_run(&RunRow {
                job_id: job.into(),
                recipe: "r".into(),
                tenant: tenant.into(),
                args_json: args.map(str::to_string),
                ..Default::default()
            })
            .unwrap();
    }

    /// A job launched in [`DEV`] with `args`, whose judge found `verdict`,
    /// `grants` and `reads`: its run row and its v2 custody record.
    fn launch(
        &self,
        job: &str,
        verdict: Verdict,
        grants: Vec<Grant>,
        reads: Vec<Read>,
        args: serde_json::Value,
    ) {
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, args);
        let judgement = Judgement {
            verdict,
            grants,
            reads,
            leaves: Default::default(),
        };
        self.launch_judged(job, DEV, &inputs, judgement);
    }

    /// A job launched in `tenant` with `inputs`, which its judge found
    /// `judgement`: its run row and its v2 custody record.
    fn launch_judged(&self, job: &str, tenant: &str, inputs: &LaunchInputs, judgement: Judgement) {
        self.run_row(job, tenant, None);
        let tenant = crate::tenant::Tenant::parse(tenant).unwrap();
        let base = LaunchBase::default();
        record_launch(
            &self.job_dir(job),
            &Launch {
                job_id: job,
                tenant: &tenant,
                base: &base,
                inputs,
                judgement: &judgement,
                restriction_epoch: 0,
                minted_unix: 1,
            },
            &self.db,
        )
        .unwrap();
    }

    /// Index the job directory of `job` as ingest does, then prune it: only
    /// the index's mirror of its record is left.
    fn ingest_and_prune(&self, job: &str) {
        crate::lineage_db::mirror_job_custody(&self.db, &self.job_dir(job));
        self.prune(job);
    }

    /// Prune the job directory of `job`.
    fn prune(&self, job: &str) {
        std::fs::remove_dir_all(self.job_dir(job)).unwrap();
    }

    /// The scope a launch of `job` is judged in.
    fn scope(&self, job: &str) -> crate::custody::JobScope {
        crate::custody::JobScope {
            job_id: job.into(),
            job_dir: self.job_dir(job),
        }
    }

    /// A model `hash` registered under `tenant`.
    fn model(&self, hash: &str, tenant: &str) {
        crate::model_registry::open_at(&self.stores.models)
            .unwrap()
            .execute(
                "INSERT INTO models (model_hash, name, tenant, created_at) VALUES (?1, 'm', ?2, 1)",
                rusqlite::params![hash, tenant],
            )
            .unwrap();
    }

    /// A binding of the bytes `sha` into `tenant`, its record `record_id`.
    fn pin(&self, tenant: &str, sha: &str, record_id: &str, clinical: bool) {
        self.registry()
            .execute(
                "INSERT INTO dataset_refs VALUES (?1, 'n', ?2, ?3, ?4, ?5, 1)",
                rusqlite::params![tenant, sha, record_id, sha, clinical],
            )
            .unwrap();
    }

    /// The run ledger's `RunStarted` of `job` in `tenant`.
    fn ledger(&self, job: &str, tenant: &str) {
        let line = serde_json::json!({
            "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": job,
            "recipe": "r", "intent": "probe", "started_unix": 1,
            "tenant": tenant, "identity": { "blut_job_id": job },
        });
        std::fs::write(&self.stores.run_ledger, format!("{line}\n")).unwrap();
    }

    fn add_url_root(&self, prefix: &str) {
        crate::custody::roots::add(
            &self.registry(),
            crate::custody::roots::RootKind::Url,
            prefix,
            None,
        )
        .unwrap();
    }

    /// An Open job that read nothing.
    fn open_job(&self, job: &str) {
        self.launch(job, Verdict::Open, vec![], vec![], serde_json::json!({}));
    }

    /// A Restricted job: its arguments carried a marker.
    fn clinical_job(&self, job: &str) {
        self.launch(
            job,
            restricted(ReasonCode::Marker),
            vec![],
            vec![],
            serde_json::json!({"clinical": true}),
        );
    }

    /// The artifact `hash` that `job` computed at stage `idx`, its files
    /// `files` (`None`: the file list is unknown).
    fn art(&self, job: &str, idx: i64, hash: &str, files: Option<&[&str]>) {
        let stage = self
            .job_dir(job)
            .join("stages")
            .join(format!("{idx}-train"));
        self.db
            .record_artifact(&ArtifactRow {
                job_id: job.into(),
                stage_idx: idx,
                stage_name: "train".into(),
                content_hash: hash.into(),
                kind: "ckpt".into(),
                schema_ver: 1,
                sidecar_path: Some(
                    stage
                        .join("output.metadata.json")
                        .to_string_lossy()
                        .into_owned(),
                ),
                produced_unix: Some(1000 + idx),
            })
            .unwrap();
        if let Some(files) = files {
            let rows: Vec<FileDigestRow> = files
                .iter()
                .enumerate()
                .map(|(i, sha)| FileDigestRow::new(format!("f{i}"), *sha))
                .collect();
            self.db.record_artifact_digests(hash, &rows).unwrap();
        }
    }

    fn edge(&self, job: &str, input: &str, output: &str) {
        self.db
            .record_edge(&EdgeRow {
                job_id: job.into(),
                to_idx: 1,
                input_hash: input.into(),
                output_hash: output.into(),
            })
            .unwrap();
    }

    fn registry(&self) -> rusqlite::Connection {
        crate::datasets_db::open_at(&self.stores.datasets).unwrap()
    }

    /// A registry record `name` of the bytes `sha` at `path`, registered at
    /// `created_at`, with `metadata`.
    fn record(
        &self,
        name: &str,
        sha: &str,
        path: &Path,
        created_at: i64,
        metadata: Option<&str>,
    ) -> crate::datasets_db::DatasetRecord {
        let record = crate::datasets_db::DatasetRecord {
            id: format!("id-{name}"),
            name: name.into(),
            kind: "jsonl".into(),
            source_path: path.to_path_buf(),
            sha256: sha.into(),
            n_examples: 1,
            n_tokens: None,
            created_at,
            metadata: metadata.map(str::to_string),
        };
        crate::datasets_db::add(&self.registry(), &record).unwrap();
        record
    }

    /// Run `sql` on the registry as another process would: raw SQLite, no
    /// sweep after it.
    fn raw_registry_write(&self, sql: &str, params: impl rusqlite::Params) {
        rusqlite::Connection::open(&self.stores.datasets)
            .unwrap()
            .execute(sql, params)
            .unwrap();
    }

    fn add_root(&self, root: &Path) {
        crate::custody::roots::add(
            &self.registry(),
            crate::custody::roots::RootKind::Path,
            root.to_str().unwrap(),
            None,
        )
        .unwrap();
    }
}

fn codes(reasons: &[Withholding]) -> Vec<ReasonCode> {
    reasons.iter().map(|r| r.code).collect()
}

/// G4, X23: a job without a v2 record is withheld, whatever its legacy
/// markers say: one indexed with no arguments and no directory, one whose
/// directory holds the old `internal` custody word, and one launched under
/// the round-2 markers and `launch-args.json`. The owner's attestation opens
/// one, and the log keeps it.
#[test]
fn a_job_without_a_v2_record_is_withheld() {
    let w = World::new();
    // Indexed only, its arguments NULL, no directory.
    let bare = legacy(1);
    w.run_row(&bare, "", None);
    // The old custody word, written by a legacy launch.
    let worded = legacy(2);
    w.run_row(&worded, "", Some("{}"));
    std::fs::create_dir_all(w.job_dir(&worded)).unwrap();
    std::fs::write(w.job_dir(&worded).join("custody"), "internal").unwrap();
    // Round 2: a tenant marker, the word and the judged arguments.
    let round2 = job(3);
    w.run_row(&round2, DEV, Some("{}"));
    std::fs::create_dir_all(w.job_dir(&round2)).unwrap();
    std::fs::write(w.job_dir(&round2).join("tenant"), DEV).unwrap();
    std::fs::write(w.job_dir(&round2).join("custody"), "internal").unwrap();
    std::fs::write(
        w.job_dir(&round2).join("launch-args.json"),
        r#"{"args":{},"source":{}}"#,
    )
    .unwrap();
    for job in [&bare, &worded, &round2] {
        assert!(!w.allows_job(job), "{job} has no v2 record");
        assert_eq!(codes(&w.reasons(job)), [ReasonCode::Unjudgeable], "{job}");
    }
    assert_eq!(
        w.boundary().audit().unwrap().jobs.len(),
        3,
        "the audit lists them"
    );

    // The owner opens one; the note stays in its log.
    let opened =
        crate::custody::attest::attest(&w.stores, &worded, "reviewed by hand", "owner").unwrap();
    assert_eq!(opened, VerdictWord::Open);
    assert!(w.allows_job(&worded), "{:?}", w.reasons(&worded));
    assert!(
        read_log(&w.job_dir(&worded))
            .unwrap()
            .iter()
            .any(|entry| matches!(
                entry,
                LogEntry::Attested { note, by, .. } if note == "reviewed by hand" && by == "owner"
            ))
    );
    assert!(!w.allows_job(&bare) && !w.allows_job(&round2));
    // An attestation needs a note, and a directory to keep it in.
    assert!(crate::custody::attest::attest(&w.stores, &round2, " ", "owner").is_err());
    assert!(crate::custody::attest::attest(&w.stores, &bare, "n", "owner").is_err());
}

/// Every grant a record rests on is checked again at each export: a record
/// marked clinical after the launch, an open root removed and a job grant
/// whose job was revoked each withhold the job at the next export.
#[test]
fn grants_revalidate_now() {
    let w = World::new();
    // A record grant.
    let corpus_path = w.file("corpus.jsonl", "{}\n");
    let corpus = w.record("corpus", &h('c'), &corpus_path, 1, None);
    let by_record = job(1);
    w.launch(
        &by_record,
        Verdict::Open,
        vec![Grant::Record {
            id: corpus.id.clone(),
            sha256: h('c'),
        }],
        vec![Read::Record {
            value: corpus.id.clone(),
        }],
        serde_json::json!({"data": "dataset://corpus@v1"}),
    );
    // A root grant.
    let root_file = w.file("open/a.txt", "a");
    let root = root_file.parent().unwrap().to_path_buf();
    w.add_root(&root);
    let by_root = job(2);
    w.launch(
        &by_root,
        Verdict::Open,
        vec![Grant::Root(root.clone())],
        vec![Read::Path {
            value: root_file.clone(),
            stat: None,
        }],
        serde_json::json!({"data": root_file}),
    );
    // A job grant.
    let upstream = job(3);
    w.open_job(&upstream);
    let by_job = job(4);
    w.launch(
        &by_job,
        Verdict::Open,
        vec![Grant::Job(upstream.clone())],
        vec![Read::Run {
            value: upstream.clone(),
        }],
        serde_json::json!({"from": format!("run://{upstream}")}),
    );
    for job in [&by_record, &by_root, &upstream, &by_job] {
        assert!(w.allows_job(job), "{job}: {:?}", w.reasons(job));
    }

    w.raw_registry_write(
        "UPDATE datasets SET metadata = '{\"clinical\":true}' WHERE id = ?1",
        [&corpus.id],
    );
    assert!(!w.allows_job(&by_record));
    assert!(
        w.reasons(&by_record)
            .iter()
            .any(|r| r.code == ReasonCode::RestrictedRecord && r.pointer == "/grants/0")
    );

    crate::custody::roots::remove(
        &w.registry(),
        crate::custody::roots::RootKind::Path,
        root.to_str().unwrap(),
    )
    .unwrap();
    assert!(!w.allows_job(&by_root));
    assert!(w.reasons(&by_root).iter().any(|r| r.pointer == "/grants/0"));

    append_log(
        &w.job_dir(&upstream),
        &LogEntry::Revoked {
            at_unix: 2,
            epoch: 1,
            reasons: vec![Reason {
                code: ReasonCode::RestrictedRecord,
                origin: None,
                pointer: "/reads/0".into(),
            }],
        },
    )
    .unwrap();
    assert!(!w.allows_job(&upstream));
    assert!(!w.allows_job(&by_job));
    assert!(
        w.reasons(&by_job)
            .iter()
            .any(|r| r.code == ReasonCode::WithheldJob && r.pointer == "/grants/0")
    );
}

/// G5, X26: an open directory record that holds a clinical record is
/// withheld, and so is a job that read the directory; an open file beside
/// the clinical folder is still allowed, and so is a job that read it.
#[test]
fn an_open_directory_record_holding_a_clinical_record_is_withheld() {
    let w = World::new();
    let beside = w.file("site/open.txt", "open");
    let ward_file = w.file("site/ward/x.edf", "x");
    let site = beside.parent().unwrap().to_path_buf();
    let ward = ward_file.parent().unwrap().to_path_buf();
    let site_record = w.record("site", &h('1'), &site, 1, None);
    let ward_record = w.record("ward", &h('2'), &ward, 1, Some(r#"{"clinical":true}"#));
    let open_record = w.record("open", &h('3'), &beside, 1, None);
    assert!(!w.record_allowed(&site_record), "it holds the ward");
    assert!(!w.record_allowed(&ward_record));
    assert!(
        w.record_allowed(&open_record),
        "the site holds it but does not cover it: {:?}",
        w.reasons(&open_record.id)
    );

    let reads_file = job(1);
    w.launch(
        &reads_file,
        Verdict::Open,
        vec![Grant::Record {
            id: open_record.id.clone(),
            sha256: h('3'),
        }],
        vec![Read::Path {
            value: beside.clone(),
            stat: None,
        }],
        // Arguments that spell no record: the path itself spells the
        // withheld `site`, which a launch reads by name (§3.3 item 5) and
        // the name rule withholds (§6.2 item 8).
        serde_json::json!({}),
    );
    let reads_dir = job(2);
    w.launch(
        &reads_dir,
        Verdict::Open,
        vec![],
        vec![Read::Path {
            value: site.clone(),
            stat: None,
        }],
        serde_json::json!({"data": site}),
    );
    assert!(w.allows_job(&reads_file), "{:?}", w.reasons(&reads_file));
    assert!(!w.allows_job(&reads_dir));
    assert_eq!(w.reasons(&reads_dir)[0].pointer, "/reads/0");
}

/// X12: a record its judge wrote below the accepted floor is withheld
/// until the owner rejudges it with the current judge.
#[test]
fn a_record_below_min_accepted_judge_is_withheld_until_rejudged() {
    let w = World::new();
    let old = job(1);
    w.open_job(&old);
    assert!(w.allows_job(&old));
    // The record as an older judge wrote it, and its mirror.
    let path = w.job_dir(&old).join(crate::custody::CUSTODY_RECORD);
    let mut record: crate::custody::CustodyRecordV2 =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    record.judge = 0;
    let bytes = serde_json::to_vec(&record).unwrap();
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let digest = faster_hex::hex_string(&<sha2::Sha256 as sha2::Digest>::digest(&bytes));
    rusqlite::Connection::open(&w.stores.lineage)
        .unwrap()
        .execute(
            "UPDATE custody_records SET judge = 0, record_digest = ?2 WHERE job_id = ?1",
            rusqlite::params![old, digest],
        )
        .unwrap();
    assert!(!w.allows_job(&old));
    assert_eq!(codes(&w.reasons(&old)), [ReasonCode::Unjudgeable]);
    assert_eq!(w.reasons(&old)[0].pointer, "/judge");

    // The records-only judge does not vouch for it.
    let kept = crate::custody::attest::rejudge(
        &w.stores,
        &old,
        "owner",
        &mut crate::custody::attest::recorded_judge,
    )
    .unwrap();
    assert_eq!(kept, VerdictWord::Restricted);
    assert!(!w.allows_job(&old));

    // The current judge finds it Open, and its grants hold: allowed.
    let opened =
        crate::custody::attest::rejudge(&w.stores, &old, "owner", &mut open_judge).unwrap();
    assert_eq!(opened, VerdictWord::Open);
    assert!(w.allows_job(&old), "{:?}", w.reasons(&old));
}

/// X29: the output of a clinical job, registered once inside its job
/// directory and again as a copy outside it, is withheld both times and as
/// bytes.
#[test]
fn a_clinical_jobs_output_registered_twice_is_withheld() {
    let w = World::new();
    let clinical = job(1);
    w.clinical_job(&clinical);
    let file_sha = h('f');
    w.art(&clinical, 0, &h('a'), Some(&[&file_sha]));
    let inside = w.file(
        &format!("train-jobs/{clinical}/stages/0-train/model.bin"),
        "m",
    );
    let copy = w.file("exports/model.bin", "m");
    let first = w.record("model-in-job", &file_sha, &inside, 10, None);
    let second = w.record("model-copy", &file_sha, &copy, 20, None);
    assert!(!w.record_allowed(&first));
    assert!(!w.record_allowed(&second));
    assert!(!w.allows_hash(&file_sha));
    assert!(!w.allows_hash(&h('a')));
}

/// X29: a clinical job's copy of bytes an open record already held, outside
/// any stage, does not taint the open record or its bytes.
#[test]
fn a_clinical_copy_of_an_earlier_open_record_does_not_taint_it() {
    let w = World::new();
    let sha = h('5');
    let open_path = w.file("corpus/open.jsonl", "o");
    let open = w.record("open", &sha, &open_path, 10, None);
    let clinical = job(1);
    w.clinical_job(&clinical);
    let copy_path = w.file(&format!("train-jobs/{clinical}/copy/open.jsonl"), "o");
    let copy = w.record("open-copy", &sha, &copy_path, 20, None);
    assert!(w.record_allowed(&open), "{:?}", w.reasons(&open.id));
    assert!(w.allows_hash(&sha), "{:?}", w.reasons(&sha));
    assert!(
        !w.record_allowed(&copy),
        "it lies in a withheld job's directory"
    );
}

/// E3, D9: a hash no authority knows is withheld, content and name.
#[test]
fn an_unknown_hash_is_withheld() {
    let w = World::new();
    assert!(!w.allows_hash(&h('9')));
    let verdict = w.boundary().hash_verdict(&h('9')).unwrap();
    assert!(verdict.content_restricted && !verdict.name_ok);
    assert_eq!(codes(&w.reasons(&h('9'))), [ReasonCode::UnknownHash]);
}

/// E3: a cache hit reused bytes another job computed; its row alone never
/// makes them content-open, so a job that read them is withheld too.
#[test]
fn cache_hit_rows_never_make_content_open() {
    let w = World::new();
    let reuser = job(1);
    w.open_job(&reuser);
    w.art(&reuser, 0, &h('a'), Some(&[&h('b')]));
    assert!(w.allows_hash(&h('a')), "computed by an allowed job");
    w.db.mark_artifact_reused(&reuser, 0, true).unwrap();
    assert!(!w.allows_hash(&h('a')));
    assert_eq!(codes(&w.reasons(&h('a'))), [ReasonCode::UnknownHash]);
    let reader = job(2);
    w.open_job(&reader);
    w.edge(&reader, &h('a'), &h('c'));
    w.art(&reader, 1, &h('c'), Some(&[]));
    assert!(
        !w.allows_job(&reader),
        "J6: its edge input is not content-open"
    );
}

/// E3, D2: an artifact whose file list is unknown is neither content-open
/// nor nameable, though the job that computed it is allowed.
#[test]
fn an_unknown_file_list_is_neither_content_open_nor_nameable() {
    let w = World::new();
    let producer = job(1);
    w.open_job(&producer);
    w.art(&producer, 0, &h('d'), None);
    assert!(w.allows_job(&producer));
    let verdict = w.boundary().hash_verdict(&h('d')).unwrap();
    assert!(verdict.content_restricted && !verdict.name_ok);
    w.art(&producer, 1, &h('e'), Some(&[&h('0')]));
    assert!(w.allows_hash(&h('e')), "{:?}", w.reasons(&h('e')));
}

/// §9: a registry write by another process (raw SQLite) bumps the epoch;
/// the sweep revokes exactly the Open jobs it affects (a read under the new
/// record's path, a grant of a record now clinical, inputs that spell the
/// newly registered name, and transitively a job granted one of those),
/// and writes `custody-validated.json` last. A sweep that stops before then
/// leaves the validation stale.
#[test]
fn the_sweep_revokes_exactly_the_affected_open_jobs() {
    use crate::custody::sweep::{
        Mode, migrate, revoke_without_validating, sweep, validation_is_fresh,
    };
    let w = World::new();
    let root_file = w.file("open/data/a.txt", "a");
    let root = root_file.parent().unwrap().parent().unwrap().to_path_buf();
    w.add_root(&root);
    let corpus_path = w.file("corpus.jsonl", "{}\n");
    let corpus = w.record("corpus", &h('c'), &corpus_path, 1, None);
    let (by_path, by_grant, by_name, transitive, unrelated) =
        (job(1), job(2), job(3), job(4), job(5));
    w.launch(
        &by_path,
        Verdict::Open,
        vec![Grant::Root(root.clone())],
        vec![Read::Path {
            value: root_file.clone(),
            stat: None,
        }],
        serde_json::json!({"data": root_file}),
    );
    w.launch(
        &by_grant,
        Verdict::Open,
        vec![Grant::Record {
            id: corpus.id.clone(),
            sha256: h('c'),
        }],
        vec![Read::Record {
            value: corpus.id.clone(),
        }],
        serde_json::json!({"data": "corpus"}),
    );
    w.launch(
        &by_name,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "fine-tune on Wardname next"}),
    );
    w.launch(
        &transitive,
        Verdict::Open,
        vec![Grant::Job(by_grant.clone())],
        vec![Read::Run {
            value: by_grant.clone(),
        }],
        serde_json::json!({}),
    );
    w.open_job(&unrelated);
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.validated, "{first:?}");
    assert!(first.swept.revoked.is_empty(), "{first:?}");
    assert!(validation_is_fresh(&w.stores));

    // Another process writes the registry.
    let epoch = || {
        let conn = rusqlite::Connection::open(&w.stores.datasets).unwrap();
        crate::custody::schema::restriction_epoch(&conn, crate::custody::schema::Store::Registry)
            .unwrap()
            .unwrap()
    };
    let before = epoch();
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardname', 'dir', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [root.join("data").to_str().unwrap(), h('e').as_str()],
    );
    w.raw_registry_write(
        "UPDATE datasets SET metadata = '{\"clinical\":true}' WHERE id = ?1",
        [&corpus.id],
    );
    assert!(epoch() > before);
    assert!(!validation_is_fresh(&w.stores));

    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    let mut revoked = swept.revoked.clone();
    revoked.sort();
    let mut expected = vec![by_path, by_grant, by_name, transitive];
    expected.sort();
    assert_eq!(revoked, expected);
    assert!(swept.validated && !swept.full, "{swept:?}");
    assert!(validation_is_fresh(&w.stores));
    assert!(w.allows_job(&unrelated));
    for job in &expected {
        assert!(!w.allows_job(job), "{job}");
        assert!(
            read_log(&w.job_dir(job))
                .unwrap()
                .iter()
                .any(|e| matches!(e, LogEntry::Revoked { .. })),
            "{job}"
        );
    }

    // A crash before step 4 leaves the validation stale.
    w.raw_registry_write(
        "UPDATE datasets SET n_examples = 2 WHERE id = ?1",
        [&corpus.id],
    );
    revoke_without_validating(&w.stores).unwrap();
    assert!(!validation_is_fresh(&w.stores));
}

/// §5.3: neither attest nor rejudge ever loosens a `marker`, `tenant`,
/// `restricted-record` or `withheld-job` reason, a restricted tenant, or a
/// job withheld for one of them.
#[test]
fn attest_and_rejudge_never_loosen_marker_tenant_restricted_record_or_withheld_job() {
    let w = World::new();
    for (n, code) in [
        ReasonCode::Marker,
        ReasonCode::Tenant,
        ReasonCode::RestrictedRecord,
        ReasonCode::WithheldJob,
    ]
    .into_iter()
    .enumerate()
    {
        let id = job(n as u32 + 1);
        w.launch(&id, restricted(code), vec![], vec![], serde_json::json!({}));
        let log = read_log(&w.job_dir(&id)).unwrap();
        assert!(
            crate::custody::attest::attest(&w.stores, &id, "trust me", "owner").is_err(),
            "{code:?}"
        );
        assert_eq!(read_log(&w.job_dir(&id)).unwrap(), log, "nothing written");
        let after =
            crate::custody::attest::rejudge(&w.stores, &id, "owner", &mut open_judge).unwrap();
        assert_eq!(after, VerdictWord::Restricted, "{code:?}");
        assert!(!w.allows_job(&id), "{code:?}");
    }
    // A legacy job of a restricted tenant.
    let ward = legacy(9);
    w.run_row(&ward, "clinical/icu", None);
    std::fs::create_dir_all(w.job_dir(&ward)).unwrap();
    std::fs::write(w.job_dir(&ward).join("tenant"), "clinical/icu").unwrap();
    assert!(crate::custody::attest::attest(&w.stores, &ward, "n", "owner").is_err());
    assert!(!w.allows_job(&ward));
}

/// `blut export why` gives each reason's code and the JSON pointer into the
/// job's custody.json it rests on.
#[test]
fn export_why_lists_reasons_with_json_pointers() {
    let w = World::new();
    let corpus_path = w.file("corpus.jsonl", "{}\n");
    let corpus = w.record(
        "corpus",
        &h('c'),
        &corpus_path,
        1,
        Some(r#"{"clinical":true}"#),
    );
    let id = job(1);
    w.launch(
        &id,
        Verdict::Open,
        vec![Grant::Record {
            id: corpus.id.clone(),
            sha256: h('c'),
        }],
        vec![Read::Record {
            value: corpus.id.clone(),
        }],
        serde_json::json!({}),
    );
    let reasons = w.reasons(&id);
    let pointers: Vec<&str> = reasons.iter().map(|r| r.pointer.as_str()).collect();
    assert_eq!(pointers, ["/grants/0", "/reads/0"], "{reasons:?}");
    assert!(
        reasons
            .iter()
            .all(|r| r.code == ReasonCode::RestrictedRecord && r.detail.contains(&corpus.id))
    );
    assert_eq!(codes(&w.reasons(&corpus.id)), [ReasonCode::Marker]);
    assert_eq!(codes(&w.reasons(&job(7))), [ReasonCode::UnknownJob]);
}

/// `blut export audit` lists every withheld job, hash and record.
#[test]
fn export_audit_lists_every_withheld_job_hash_and_record() {
    let w = World::new();
    let clinical = job(1);
    w.clinical_job(&clinical);
    w.art(&clinical, 0, &h('a'), Some(&[]));
    let open = job(2);
    w.open_job(&open);
    w.art(&open, 0, &h('b'), Some(&[]));
    let ward_path = w.file("ward.jsonl", "w");
    w.record("ward", &h('7'), &ward_path, 1, Some(r#"{"clinical":true}"#));
    let fine_path = w.file("fine.jsonl", "f");
    w.record("fine", &h('3'), &fine_path, 1, None);
    let audit = w.boundary().audit().unwrap();
    let ids = |rows: &[(String, Vec<Withholding>)]| -> Vec<String> {
        rows.iter().map(|(id, _)| id.clone()).collect()
    };
    assert_eq!(ids(&audit.jobs), [clinical]);
    assert_eq!(ids(&audit.hashes), [h('a')]);
    assert_eq!(ids(&audit.records), ["id-ward"]);
    assert!(audit.jobs[0].1.iter().any(|r| r.code == ReasonCode::Marker));
}

/// No code reads a run's arguments for what it read at export: the
/// scanners that did are gone (§6.2), and nothing calls them.
#[test]
fn no_export_code_parses_arguments() {
    let symbols = [
        "reads_in_args",
        "reads_in_text",
        "scan_job_reads",
        "record_run_scan",
        "run_scan(",
        ".run_reads(",
        "any_pin_read",
        "names_registry_handle",
        "registry_handles",
        "PathBase",
        "ReadKind",
        "RunRead",
        "job_dir_args",
        "launch_restricted_at",
        "record_legacy_custody",
        "relative_tail",
    ];
    // `symbol` as a whole identifier: `names_registry_handles` is not
    // `names_registry_handle`.
    let names = |text: &str, symbol: &str| {
        let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
        text.match_indices(symbol).any(|(at, _)| {
            let before = text[..at].chars().next_back();
            let after = text[at + symbol.len()..].chars().next();
            !(symbol.starts_with(ident) && before.is_some_and(ident))
                && !(symbol.ends_with(ident) && after.is_some_and(ident))
        })
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let this = root.join("src/export/tests.rs");
    let mut found = Vec::new();
    let mut pending = vec![root.join("src"), root.join("crates"), root.join("tests")];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") || path == this {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for symbol in symbols {
                if names(&text, symbol) {
                    found.push(format!("{} uses {symbol}", path.display()));
                }
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// §12: `blut export migrate` rewrites every legacy custody word to
/// `restricted`, leaves a v2 job's alone, validates the stores, and does
/// nothing more the second time.
#[test]
fn migrate_is_idempotent_and_rewrites_old_custody_words_to_restricted() {
    let w = World::new();
    let words = [
        ("internal", legacy(1)),
        ("public", legacy(2)),
        ("restricted", legacy(3)),
    ];
    for (word, job) in &words {
        std::fs::create_dir_all(w.job_dir(job)).unwrap();
        std::fs::write(w.job_dir(job).join("custody"), word).unwrap();
    }
    let v2 = job(4);
    w.open_job(&v2);
    let first = crate::custody::sweep::migrate(&w.stores).unwrap();
    assert_eq!(first.rewritten, [legacy(1), legacy(2)]);
    assert!(first.swept.validated);
    for (_, job) in &words {
        assert_eq!(
            std::fs::read_to_string(w.job_dir(job).join("custody")).unwrap(),
            "restricted"
        );
    }
    assert_eq!(
        std::fs::read_to_string(w.job_dir(&v2).join("custody")).unwrap(),
        crate::custody::CUSTODY_WORD_V2
    );
    let second = crate::custody::sweep::migrate(&w.stores).unwrap();
    assert!(second.rewritten.is_empty());
    assert!(second.swept.validated && second.swept.revoked.is_empty());
    assert!(w.allows_job(&v2));
}

/// The predicate's `names_in` finds a record by every spelling (§3.3).
#[test]
fn the_boundary_finds_every_spelling_of_a_record() {
    let w = World::new();
    let path = w.file("corpus/tuh.jsonl", "t");
    let record = w.record("tuh_eeg", &h('7'), &path, 1, None);
    let boundary = w.boundary();
    assert_eq!(
        crate::custody::conformance::names_in_misses(&boundary, &record),
        Vec::<String>::new()
    );
}

/// A launch is judged before its job exists: a scope with no directory owns
/// no path, so a write anywhere is judged by the stores.
#[test]
fn a_scope_without_a_job_directory_owns_nothing() {
    use crate::custody::{Answer, Authorities, JobScope};
    let w = World::new();
    let scope = JobScope {
        job_id: String::new(),
        job_dir: PathBuf::new(),
    };
    assert_eq!(
        w.boundary()
            .write_target(w.dir.path(), "out/model.bin", &scope)
            .unwrap(),
        Answer::Withheld(ReasonCode::UnknownPath)
    );
}

// ── review fixes (AL-P*, AL-G*) ──────────────────────────────────────

/// A job that read nothing launched Open, then spawned a sub-plan whose
/// runtime inputs name `read` at leaf `/0/data`: its `spawn-1.json`.
fn spawn(w: &World, job: &str, value: serde_json::Value, read: Read) {
    let mut inputs = LaunchInputs::default();
    inputs.push(Origin::Spawn { seq: 1 }, value);
    let mut leaves = std::collections::BTreeMap::new();
    leaves.insert(
        "/0/data".to_string(),
        crate::custody::LeafClass::Reads { reads: vec![read] },
    );
    let seq = crate::custody::record::write_runtime_inputs(
        &w.job_dir(job),
        crate::custody::record::RuntimeInputs::Spawn,
        &inputs,
        &leaves,
    )
    .unwrap();
    assert_eq!(seq, 1);
}

/// The spawn gate's tightening of `job` for its first spawn.
fn tighten(w: &World, job: &str, code: ReasonCode) {
    append_log(
        &w.job_dir(job),
        &LogEntry::Tightened {
            at_unix: 2,
            cause: crate::custody::Cause::Spawn { seq: 1 },
            reasons: vec![Reason {
                code,
                origin: Some(Origin::Spawn { seq: 1 }),
                pointer: "/0/data".into(),
            }],
        },
    )
    .unwrap();
}

/// The reasons of the last `Rejudged` entry in the log of `job`.
fn last_rejudged(w: &World, job: &str) -> (VerdictWord, Vec<Reason>) {
    match read_log(&w.job_dir(job)).unwrap().last() {
        Some(LogEntry::Rejudged {
            verdict, reasons, ..
        }) => (*verdict, reasons.clone()),
        other => panic!("{other:?}"),
    }
}

/// AL-P1: the records-only judge `blut export rejudge` runs cannot tell
/// whether a runtime tightening's cause is gone, so it keeps the job
/// Restricted with the log's reasons, and the job stays withheld.
#[test]
fn a_rejudge_by_the_records_only_judge_keeps_a_runtime_tightening() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    let elsewhere = w.file("scratch/notes.txt", "n");
    spawn(
        &w,
        &id,
        serde_json::json!({"data": elsewhere}),
        Read::Path {
            value: elsewhere.clone(),
            stat: None,
        },
    );
    tighten(&w, &id, ReasonCode::UnknownPath);
    assert!(!w.allows_job(&id));
    let after = crate::custody::attest::rejudge(
        &w.stores,
        &id,
        "owner",
        &mut crate::custody::attest::recorded_judge,
    )
    .unwrap();
    assert_eq!(after, VerdictWord::Restricted);
    assert!(!w.allows_job(&id), "{:?}", w.reasons(&id));
    let (verdict, reasons) = last_rejudged(&w, &id);
    assert_eq!(verdict, VerdictWord::Restricted);
    assert!(
        reasons
            .iter()
            .any(|r| r.code == ReasonCode::UnknownPath && r.pointer == "/log/0/0/data"),
        "{reasons:?}"
    );
    // Rerunning it does not wear the tightening off.
    crate::custody::attest::rejudge(
        &w.stores,
        &id,
        "owner",
        &mut crate::custody::attest::recorded_judge,
    )
    .unwrap();
    assert!(!w.allows_job(&id));
}

/// AL-P1: a rejudge reruns its judge over the runtime additions too, and
/// revalidates the reads they name: a spawn that read what is clinical now
/// keeps the job Restricted even when the judge finds it Open, and the
/// export withholds it for that read. A stray file among the runtime
/// additions refuses the rejudge, and writes nothing.
#[test]
fn a_rejudge_and_an_export_revalidate_the_reads_of_runtime_additions() {
    let w = World::new();
    let ward_file = w.file("ward/x.edf", "x");
    let ward = ward_file.parent().unwrap().to_path_buf();
    // The spawn's gate found its read open: it lies in an open root.
    w.add_root(&ward);
    let id = job(1);
    w.open_job(&id);
    spawn(
        &w,
        &id,
        serde_json::json!({"data": ward_file}),
        Read::Path {
            value: ward_file.clone(),
            stat: None,
        },
    );
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
    w.record("ward", &h('2'), &ward, 1, Some(r#"{"clinical":true}"#));
    let pointer = "/runtime/spawn-1/0/data/reads/0";
    assert!(!w.allows_job(&id));
    assert!(
        w.reasons(&id)
            .iter()
            .any(|r| r.code == ReasonCode::RestrictedRecord && r.pointer == pointer),
        "{:?}",
        w.reasons(&id)
    );
    let mut saw_spawn = false;
    let mut judge = |r: &crate::custody::attest::Rejudging<'_>| {
        saw_spawn |= r
            .inputs
            .values
            .iter()
            .any(|(origin, _)| *origin == Origin::Spawn { seq: 1 });
        open_judge(r)
    };
    let after = crate::custody::attest::rejudge(&w.stores, &id, "owner", &mut judge).unwrap();
    assert!(saw_spawn, "the judge reran over the spawn's inputs");
    assert_eq!(after, VerdictWord::Restricted);
    let (_, reasons) = last_rejudged(&w, &id);
    assert!(reasons.iter().any(|r| r.pointer == pointer), "{reasons:?}");

    let stray = w
        .job_dir(&id)
        .join(crate::custody::CUSTODY_INPUTS_DIR)
        .join("notes.txt");
    std::fs::write(&stray, "x").unwrap();
    let log = read_log(&w.job_dir(&id)).unwrap();
    assert!(crate::custody::attest::rejudge(&w.stores, &id, "owner", &mut open_judge).is_err());
    assert_eq!(read_log(&w.job_dir(&id)).unwrap(), log, "nothing written");
    assert!(
        w.reasons(&id)
            .iter()
            .any(|r| r.code == ReasonCode::Store && r.pointer == "/runtime")
    );
}

/// AL-P2: a URL read that climbs out of its open prefix (`..`, `%2e%2e`)
/// is no URL under it, at launch or at export.
#[test]
fn a_url_that_climbs_out_of_its_open_prefix_is_withheld() {
    use crate::custody::{Answer, Authorities};
    let w = World::new();
    let prefix = "https://data.example.org/open";
    w.add_url_root(prefix);
    for (n, url) in [
        "https://data.example.org/open/../clinical/rec.edf",
        "https://data.example.org/open/%2e%2e/clinical/rec.edf",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            w.boundary().url(url).unwrap(),
            Answer::Withheld(ReasonCode::UnknownRemote),
            "{url}"
        );
        let id = job(n as u32 + 1);
        w.launch(
            &id,
            Verdict::Open,
            vec![Grant::Url(prefix.into())],
            vec![Read::Url { value: url.into() }],
            serde_json::json!({"data": url}),
        );
        assert!(!w.allows_job(&id), "{url}");
    }
    assert_eq!(
        w.boundary()
            .url("https://DATA.example.org/open/rec.edf")
            .unwrap(),
        Answer::Open(Grant::Url(prefix.into()))
    );
}

/// The regression the env digest made: an Open job handed a URL through
/// the environment keeps it only as `sha256:<hex>` (§5.2). It stays allowed
/// while its URL grants hold, from its directory and from the mirror once
/// pruned, and a full sweep leaves it; a removed prefix withholds it.
#[test]
fn an_environment_url_under_a_declared_prefix_stays_allowed() {
    let w = World::new();
    let prefix = "https://data.example.org/open";
    w.add_url_root(prefix);
    let url = "https://data.example.org/open/rec.edf";
    let mut inputs = LaunchInputs::default();
    inputs.push(Origin::RecipeArgs, serde_json::json!({}));
    inputs.push(
        Origin::Env {
            name: "DATA_URL".into(),
        },
        serde_json::json!(url),
    );
    let mut leaves = std::collections::BTreeMap::new();
    leaves.insert(
        "/1".to_string(),
        crate::custody::LeafClass::Reads {
            reads: vec![Read::Url { value: url.into() }],
        },
    );
    let (kept, pruned) = (job(1), job(2));
    for id in [&kept, &pruned] {
        w.launch_judged(
            id,
            DEV,
            &inputs,
            Judgement {
                verdict: Verdict::Open,
                grants: vec![Grant::Url(prefix.into())],
                reads: vec![Read::Url { value: url.into() }],
                leaves: leaves.clone(),
            },
        );
    }
    let stored =
        std::fs::read_to_string(w.job_dir(&kept).join(crate::custody::CUSTODY_RECORD)).unwrap();
    assert!(!stored.contains(url), "the URL is kept as its digest");
    w.ingest_and_prune(&pruned);
    for id in [&kept, &pruned] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }
    let swept = crate::custody::sweep::sweep(&w.stores, crate::custody::sweep::Mode::Full).unwrap();
    assert!(swept.revoked.is_empty(), "{swept:?}");
    crate::custody::roots::remove(&w.registry(), crate::custody::roots::RootKind::Url, prefix)
        .unwrap();
    for id in [&kept, &pruned] {
        assert!(!w.allows_job(id), "{id}");
    }
}

/// The regression the hash grant's mirror made: a hash granted through no
/// job (the bytes of an allowed record) mirrors an empty `job`, which the
/// mirror rule does not read as a withheld job, so a pruned job stays
/// allowed and a full sweep leaves it.
#[test]
fn a_hash_granted_through_no_job_stays_allowed_once_pruned() {
    let w = World::new();
    let corpus_path = w.file("corpus.jsonl", "{}\n");
    w.record("corpus", &h('c'), &corpus_path, 1, None);
    let id = job(1);
    w.launch(
        &id,
        Verdict::Open,
        vec![Grant::Hash {
            h: h('c'),
            via_job: String::new(),
        }],
        vec![Read::Hash { value: h('c') }],
        serde_json::json!({"data": h('c')}),
    );
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
    w.ingest_and_prune(&id);
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
    let swept = crate::custody::sweep::sweep(&w.stores, crate::custody::sweep::Mode::Full).unwrap();
    assert!(swept.revoked.is_empty(), "{swept:?}");
    assert!(w.allows_job(&id));
}

/// AL-P4: the name rule reads each string of the inputs as it was given,
/// not their JSON text: a name after a newline or a tab, a key, or one
/// spelled with a percent escape is found, as one after `; ` always was.
#[test]
fn the_sweep_finds_a_withheld_name_however_the_inputs_spell_it() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    let spelled = [
        serde_json::json!({"note": "first line\nWardname next"}),
        serde_json::json!({"note": "first\tWardname"}),
        serde_json::json!({"note": "first; Wardname"}),
        serde_json::json!({"Wardname": 1}),
        serde_json::json!({"url": "https://h/x?q=%57ardname"}),
    ];
    let mut named = Vec::new();
    for (n, args) in spelled.into_iter().enumerate() {
        let id = job(n as u32 + 1);
        w.launch(&id, Verdict::Open, vec![], vec![], args);
        named.push(id);
    }
    let unrelated = job(9);
    w.launch(
        &unrelated,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "nWardnames"}),
    );
    assert!(migrate(&w.stores).unwrap().swept.validated);
    let ward = w.file("ward/x.edf", "x");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardname', 'edf', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [ward.to_str().unwrap(), h('e').as_str()],
    );
    let mut revoked = sweep(&w.stores, Mode::Quick).unwrap().revoked;
    revoked.sort();
    assert_eq!(revoked, named);
    assert!(w.allows_job(&unrelated));
}

/// AL-P6: an Open job whose custody inputs cannot be checked for a newly
/// withheld name is revoked, not skipped: a stray file among its runtime
/// additions. A pruned directory whose inputs ingest never mirrored cannot
/// be checked for any name, so it is withheld at once and the first sweep
/// revokes it (G14, AL-P13). A pruned job whose inputs ingest mirrored is
/// checked from the mirror.
#[test]
fn the_sweep_revokes_a_job_whose_inputs_it_cannot_check() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    let (stray, unmirrored, mirrored_named, mirrored_clean, readable) =
        (job(1), job(2), job(3), job(4), job(5));
    for id in [&stray, &unmirrored, &readable] {
        w.open_job(id);
    }
    w.launch(
        &mirrored_named,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "train on\nWardname"}),
    );
    w.launch(
        &mirrored_clean,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "nothing"}),
    );
    w.ingest_and_prune(&mirrored_named);
    w.ingest_and_prune(&mirrored_clean);
    w.prune(&unmirrored);
    let migrated = migrate(&w.stores).unwrap();
    assert!(migrated.swept.validated, "{migrated:?}");
    assert_eq!(
        migrated.swept.revoked,
        std::slice::from_ref(&unmirrored),
        "{migrated:?}"
    );
    assert!(!w.allows_job(&unmirrored));
    for id in [&stray, &mirrored_named, &mirrored_clean, &readable] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }
    let inputs_dir = w.job_dir(&stray).join(crate::custody::CUSTODY_INPUTS_DIR);
    std::fs::create_dir_all(&inputs_dir).unwrap();
    std::fs::write(inputs_dir.join("spawn-x.json"), "{}").unwrap();
    let ward = w.file("ward/x.edf", "x");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardname', 'edf', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [ward.to_str().unwrap(), h('e').as_str()],
    );
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    let mut revoked = swept.revoked.clone();
    revoked.sort();
    assert_eq!(revoked, [stray, mirrored_named.clone()], "{swept:?}");
    assert!(swept.validated);
    assert!(!w.allows_job(&unmirrored));
    assert!(w.allows_job(&mirrored_clean));
    assert!(w.allows_job(&readable));
    assert!(!w.allows_job(&mirrored_named));
}

/// AL-P5, G8: the quick sweep follows what a change reaches beyond the
/// rows it names: (a) a record re-judged by a change inside it, which a job
/// read by handle; (b) an artifact whose file is newly registered clinical
/// elsewhere, which a job consumed as an edge input; (c) the output of a
/// job a runtime gate tightened, which another consumed. A binding, which
/// it cannot map, makes the sweep full.
#[test]
fn the_quick_sweep_follows_records_artifacts_and_tightened_jobs() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    // (a)
    let beside = w.file("site/open.txt", "open");
    let site = beside.parent().unwrap().to_path_buf();
    let site_record = w.record("site", &h('1'), &site, 1, None);
    let by_handle = job(1);
    w.launch(
        &by_handle,
        Verdict::Open,
        vec![Grant::Record {
            id: site_record.id.clone(),
            sha256: h('1'),
        }],
        vec![Read::Record {
            value: site_record.id.clone(),
        }],
        serde_json::json!({"data": "dataset://site@v1"}),
    );
    // (b)
    let producer = job(2);
    w.open_job(&producer);
    let file_sha = h('f');
    w.art(&producer, 0, &h('a'), Some(&[&file_sha]));
    let consumer = job(3);
    w.open_job(&consumer);
    w.edge(&consumer, &h('a'), &h('b'));
    w.art(&consumer, 1, &h('b'), Some(&[]));
    // (c)
    let upstream = job(4);
    w.open_job(&upstream);
    w.art(&upstream, 0, &h('c'), Some(&[]));
    let downstream = job(5);
    w.open_job(&downstream);
    w.edge(&downstream, &h('c'), &h('d'));
    w.art(&downstream, 1, &h('d'), Some(&[]));
    let unrelated = job(6);
    w.open_job(&unrelated);
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.revoked.is_empty(), "{first:?}");
    for id in [&by_handle, &consumer, &downstream] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }

    let ward = w.file("site/ward/x.edf", "x");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'ward', 'dir', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [ward.parent().unwrap().to_str().unwrap(), h('2').as_str()],
    );
    let copy = w.file("elsewhere/model.bin", "m");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-copy', 'copy', 'bin', ?1, ?2, 1, NULL, 3, \
         '{\"clinical\":true}')",
        [copy.to_str().unwrap(), file_sha.as_str()],
    );
    tighten(&w, &upstream, ReasonCode::UnknownPath);
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(!swept.full && swept.validated, "{swept:?}");
    let mut revoked = swept.revoked.clone();
    revoked.sort();
    assert_eq!(
        revoked,
        [
            by_handle.clone(),
            consumer.clone(),
            upstream,
            downstream.clone()
        ],
        "{swept:?}"
    );
    for id in [&by_handle, &consumer, &downstream] {
        assert!(!w.allows_job(id), "{id}");
    }
    assert!(w.allows_job(&unrelated));

    w.pin("clinical/icu", &h('9'), "id-x", true);
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.full && swept.validated, "{swept:?}");
}

/// AL-P7: a file record registered from a sha its caller computed, then
/// rewritten before the write, is no record grant for a launch: the stat
/// cache holds no identity for it, and the live bytes are hashed again.
#[test]
fn a_file_rewritten_after_it_was_hashed_is_drifted_at_launch() {
    use crate::custody::{Answer, Authorities};
    let w = World::new();
    let path = w.file("corpus/rec.jsonl", "{\"a\":1}\n");
    let sha = crate::datasets_db::compute_file_sha256(&path).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(&path, "{\"b\":2}\n").unwrap();
    w.record("rec", &sha, &path, 1, None);
    assert_eq!(
        w.boundary().path(&path, &w.scope(&job(1))).unwrap(),
        Answer::Withheld(ReasonCode::Drifted)
    );
    let kept = w.file("corpus/kept.jsonl", "{\"c\":3}\n");
    let kept_sha = crate::datasets_db::compute_file_sha256(&kept).unwrap();
    let record = w.record("kept", &kept_sha, &kept, 1, None);
    assert_eq!(
        w.boundary().path(&kept, &w.scope(&job(1))).unwrap(),
        Answer::Open(Grant::Record {
            id: record.id,
            sha256: kept_sha,
        })
    );
}

/// AL-P8: the sweep finds an Open job by the reads its runtime additions
/// name, not only by its launch's: a path read at runtime inside a folder
/// registered clinical since (from the job directory, and from the index
/// once it is pruned), a path read through an open root removed since, a
/// run read at runtime whose job a runtime gate tightened since, and a hash
/// read at runtime whose bytes were registered clinical since. No input of
/// theirs spells a withheld record, so the name rule cannot find them.
#[test]
fn the_sweep_revokes_a_job_by_what_its_runtime_additions_read() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    let rec = w.file("site/sub/x.edf", "x");
    let sub = rec.parent().unwrap().to_path_buf();
    w.add_root(sub.parent().unwrap());
    let public = w.file("pub/y.csv", "y");
    w.add_root(public.parent().unwrap());
    let corpus = w.file("corpus.jsonl", "{}\n");
    w.record("corpus", &h('b'), &corpus, 1, None);
    let (by_path, pruned, by_root, by_run, by_hash, upstream, unrelated) =
        (job(1), job(2), job(3), job(4), job(5), job(6), job(7));
    for id in [
        &by_path, &pruned, &by_root, &by_run, &by_hash, &upstream, &unrelated,
    ] {
        w.open_job(id);
    }
    for id in [&by_path, &pruned] {
        let read = Read::Path {
            value: rec.clone(),
            stat: None,
        };
        spawn(&w, id, serde_json::json!({"data": "x.edf"}), read);
    }
    let read = Read::Path {
        value: public.clone(),
        stat: None,
    };
    spawn(&w, &by_root, serde_json::json!({"data": "y.csv"}), read);
    let read = Read::Run {
        value: upstream.clone(),
    };
    spawn(&w, &by_run, serde_json::json!({"data": "last"}), read);
    let read = Read::Hash { value: h('b') };
    spawn(&w, &by_hash, serde_json::json!({"data": "ckpt"}), read);
    w.ingest_and_prune(&pruned);
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.revoked.is_empty(), "{first:?}");
    for id in [&by_path, &pruned, &by_root, &by_run, &by_hash, &unrelated] {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }

    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardsite', 'dir', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [sub.to_str().unwrap(), h('2').as_str()],
    );
    w.raw_registry_write(
        "DELETE FROM open_roots WHERE kind = 'path' AND value = ?1",
        [public.parent().unwrap().to_str().unwrap()],
    );
    let copy = w.file("elsewhere/copy.bin", "c");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-copy', 'copy', 'bin', ?1, ?2, 1, NULL, 3, \
         '{\"clinical\":true}')",
        [copy.to_str().unwrap(), h('b').as_str()],
    );
    tighten(&w, &upstream, ReasonCode::UnknownPath);
    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(!swept.full && swept.validated, "{swept:?}");
    let mut revoked = swept.revoked.clone();
    revoked.sort();
    assert_eq!(
        revoked,
        [
            by_path.clone(),
            pruned.clone(),
            by_root.clone(),
            by_run.clone(),
            by_hash.clone(),
            upstream
        ],
        "{swept:?}"
    );
    for id in [&by_path, &by_root, &by_run, &by_hash] {
        assert!(
            read_log(&w.job_dir(id))
                .unwrap()
                .iter()
                .any(|entry| matches!(entry, LogEntry::Revoked { .. })),
            "{id}"
        );
    }
    assert!(w.allows_job(&unrelated));
}

/// AL-P9: a job made Restricted reaches what rests on it even when the
/// sweep that revoked it stopped before it got there. The index holds the
/// job pending until its dependents are re-judged, so the next sweep finds
/// them: after a revocation a crash cut short, a rejudge that found the job
/// Restricted, and an ingest that mirrored a runtime gate's tightening, the
/// three ways a job leaves Open in the mirror without a sweep seeing it.
#[test]
fn a_job_made_restricted_reaches_its_dependents_at_the_next_sweep() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    let (crashed, rejudged, ingested) = (job(1), job(2), job(3));
    let mut dependents = Vec::new();
    for (n, root) in [&crashed, &rejudged, &ingested].into_iter().enumerate() {
        w.open_job(root);
        let output = char::from(b'a' + n as u8).to_string().repeat(64);
        w.art(root, 0, &output, Some(&[]));
        let by_grant = job(10 + n as u32);
        w.launch(
            &by_grant,
            Verdict::Open,
            vec![Grant::Job(root.clone())],
            vec![Read::Run {
                value: root.clone(),
            }],
            serde_json::json!({"resume": root}),
        );
        let consumer = job(20 + n as u32);
        w.open_job(&consumer);
        w.edge(&consumer, &output, &h('f'));
        dependents.push(by_grant);
        dependents.push(consumer);
    }
    let unrelated = job(30);
    w.open_job(&unrelated);
    let first = migrate(&w.stores).unwrap();
    assert!(first.swept.revoked.is_empty(), "{first:?}");
    for id in dependents.iter().chain([&crashed, &rejudged, &ingested]) {
        assert!(w.allows_job(id), "{id}: {:?}", w.reasons(id));
    }

    // A sweep revoked `crashed` and stopped before its dependents.
    append_log(
        &w.job_dir(&crashed),
        &LogEntry::Revoked {
            at_unix: 2,
            epoch: 1,
            reasons: vec![Reason {
                code: ReasonCode::RestrictedRecord,
                origin: None,
                pointer: "/inputs".into(),
            }],
        },
    )
    .unwrap();
    w.db.set_custody_effective(&crashed, VerdictWord::Restricted)
        .unwrap();
    // The owner's rejudge found `rejudged` Restricted.
    let mut judge = |_: &crate::custody::attest::Rejudging<'_>| {
        Ok(Judgement {
            verdict: restricted(ReasonCode::UnknownPath),
            grants: Vec::new(),
            reads: Vec::new(),
            leaves: Default::default(),
        })
    };
    let after = crate::custody::attest::rejudge(&w.stores, &rejudged, "owner", &mut judge);
    assert_eq!(after.unwrap(), VerdictWord::Restricted);
    // A runtime gate tightened `ingested`, and ingest mirrored its log.
    tighten(&w, &ingested, ReasonCode::UnknownPath);
    crate::lineage_db::mirror_job_custody(&w.db, &w.job_dir(&ingested));

    let swept = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(swept.validated, "{swept:?}");
    let mut revoked = swept.revoked.clone();
    revoked.sort();
    let mut expected = dependents.clone();
    expected.sort();
    assert_eq!(revoked, expected, "{swept:?}");
    for id in &dependents {
        assert!(!w.allows_job(id), "{id}");
    }
    assert!(w.allows_job(&unrelated));
    let again = sweep(&w.stores, Mode::Quick).unwrap();
    assert!(
        again.revoked.is_empty(),
        "nothing is left pending: {again:?}"
    );
}

/// AL-P10: the name rule decodes every percent escape it can and keeps one
/// it cannot as written, so a bad escape elsewhere in a string no longer
/// hides a withheld name in it, nor does an escape of an escape.
#[test]
fn the_name_rule_reads_through_a_bad_percent_escape() {
    use crate::custody::sweep::{Mode, migrate, sweep};
    let w = World::new();
    let spelled = [
        serde_json::json!({"note": "on %57ardname%ZZ"}),
        serde_json::json!({"note": "100% on %57ardname"}),
        serde_json::json!({"note": "on %2557ardname"}),
        serde_json::json!({"url": "https://h/x?q=%57ardname&r=%"}),
        serde_json::json!({"%57ardname%": 1}),
        serde_json::json!({"note": "on %57%61rdname\u{0}%FF"}),
    ];
    let mut named = Vec::new();
    for (n, args) in spelled.into_iter().enumerate() {
        let id = job(n as u32 + 1);
        w.launch(&id, Verdict::Open, vec![], vec![], args);
        named.push(id);
    }
    let unrelated = job(9);
    w.launch(
        &unrelated,
        Verdict::Open,
        vec![],
        vec![],
        serde_json::json!({"note": "on %57ardnames%ZZ"}),
    );
    assert!(migrate(&w.stores).unwrap().swept.validated);
    let ward = w.file("ward/x.edf", "x");
    w.raw_registry_write(
        "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, n_tokens, \
         created_at, metadata) VALUES ('id-ward', 'wardname', 'edf', ?1, ?2, 1, NULL, 2, \
         '{\"clinical\":true}')",
        [ward.to_str().unwrap(), h('e').as_str()],
    );
    let mut revoked = sweep(&w.stores, Mode::Quick).unwrap().revoked;
    revoked.sort();
    assert_eq!(revoked, named);
    assert!(w.allows_job(&unrelated));
}

/// A clinical folder `ward7` under `root`, its file `rec.edf`, and a
/// symlink `link` to it.
#[cfg(unix)]
fn linked_ward(w: &World) -> (PathBuf, PathBuf) {
    let file = w.file("srv/ward7/rec.edf", "eeg");
    let ward = file.parent().unwrap().to_path_buf();
    w.file("srv/open/x.txt", "x");
    w.record("ward7", &h('7'), &ward, 1, Some(r#"{"clinical":true}"#));
    let link = w.dir.path().join("home/link");
    std::fs::create_dir_all(link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&ward, &link).unwrap();
    (ward, link)
}

/// Whether the launch judge (§3) finds a launch of the recipe args `args`,
/// run in the world's folder in an open tenant, not Open, asking the
/// boundary `b` about every read.
fn launch_restricted(w: &World, b: &ExportBoundary<'_>, args: serde_json::Value) -> bool {
    let launch = LaunchBase {
        cwd: w.dir.path().to_path_buf(),
        home: None,
        workspace: None,
        node_cwds: Vec::new(),
        env_names: Vec::new(),
        env_digest: String::new(),
        host_id: "test".into(),
    };
    let env = crate::custody::StageEnv::default();
    let scope = w.scope(&job(999));
    let base = crate::custody::judge::JudgeBase {
        launch: &launch,
        env: &env,
        scope: &scope,
        bounds: crate::custody::judge::Bounds::DEFAULT,
    };
    let tenant = crate::tenant::Tenant::parse(DEV).unwrap();
    let inputs = LaunchInputs {
        values: vec![(Origin::RecipeArgs, args)],
        ..Default::default()
    };
    let judged = crate::custody::judge::judge_launch(&base, &inputs, &tenant, b);
    !matches!(judged.verdict, Verdict::Open)
}

/// AL-G1: a glob or `..` below a symlink into a clinical folder, or below a
/// `..` that resolves into one, answers with the restriction it reaches,
/// so the launch is Restricted.
#[cfg(unix)]
#[test]
fn a_glob_or_dots_into_a_clinical_folder_restricts_a_launch() {
    use crate::custody::{Answer, Authorities};
    let w = World::new();
    let (ward, link) = linked_ward(&w);
    let b = w.boundary();
    let scope = w.scope(&job(1));
    assert_eq!(
        b.write_target(&link, "*.edf", &scope).unwrap(),
        Answer::Withheld(ReasonCode::RestrictedRecord)
    );
    let dotted = ward.parent().unwrap().join("open/../ward7");
    assert_eq!(
        b.write_target(&dotted, "x*.edf", &scope).unwrap(),
        Answer::Withheld(ReasonCode::RestrictedRecord)
    );
    assert_eq!(
        b.path(&dotted.join("rec.edf"), &scope).unwrap(),
        Answer::Withheld(ReasonCode::RestrictedRecord)
    );
    for data in [
        format!("{}/*.edf", link.display()),
        format!("{}/x*.edf", dotted.display()),
    ] {
        assert!(
            launch_restricted(&w, &b, serde_json::json!({ "data": data })),
            "{data}"
        );
    }
    // An open folder's file is read open. A glob below it is not: under the
    // allowlist a glob outside a span is unjudgeable (§3.3, §3.4), so the
    // interim gate's open answer for `open/*.txt` no longer holds.
    let open = ward.parent().unwrap().join("open");
    w.add_root(&open);
    let b = w.boundary();
    assert!(!launch_restricted(
        &w,
        &b,
        serde_json::json!({ "data": open.join("x.txt") })
    ));
    assert!(launch_restricted(
        &w,
        &b,
        serde_json::json!({ "data": format!("{}/*.txt", open.display()) })
    ));
}

/// AL-G2, AL-G3: a path inside a leaf (`--data=/x`), every URL in a leaf,
/// and a `file` URL with a host are judged, any scheme case.
#[cfg(unix)]
#[test]
fn every_path_and_url_inside_a_leaf_is_judged_at_launch() {
    let w = World::new();
    let (_, link) = linked_ward(&w);
    let rec = link.join("rec.edf");
    // An open URL is one an owner-declared prefix covers (§3.3 item 2).
    w.add_url_root("https://open.example/");
    let b = w.boundary();
    for leaf in [
        format!("--data={}", rec.display()),
        format!("a:{}", rec.display()),
        format!("--in \"{}\"", rec.display()),
        format!("https://open.example/a file://{}", rec.display()),
        format!("file://localhost{}", rec.display()),
        format!("FILE://{}", rec.display()),
        "file://otherhost/srv/x.edf".to_string(),
    ] {
        assert!(
            launch_restricted(&w, &b, serde_json::json!({ "argv": leaf })),
            "{leaf}"
        );
    }
    for leaf in ["https://open.example/a".to_string(), "--lr=0.1".to_string()] {
        assert!(
            !launch_restricted(&w, &b, serde_json::json!({ "argv": leaf })),
            "{leaf}"
        );
    }
}

/// G9 (residual): `blut artifact inspect <prefix>` resolves a hash prefix
/// against the artifact sidecars in the job directories
/// (`lineage::find_by_hash_prefix`), a running job's included, and a
/// running job's artifacts are in no index yet. A hex run of 12 to 63
/// digits that begins the hash of a running Restricted job's sidecar is a
/// read of that hash, so the launch is Restricted, and the answer is the
/// same for every prefix length and either case. A hex run that begins no
/// hash the stores or the sidecars hold stays inert (§3.3 item 3).
#[test]
fn a_hash_prefix_of_a_running_jobs_sidecar_restricts_a_launch() {
    use crate::custody::Authorities;
    let w = World::new();
    let running = job(7);
    w.clinical_job(&running);
    let id = crate::framework::artifact::ArtifactContentId::from_bytes([0xc3; 32]);
    let hash = id.to_hex();
    let stage = w.job_dir(&running).join("stages/0-train");
    std::fs::create_dir_all(&stage).unwrap();
    crate::framework::artifact::ArtifactMetadata::new("ckpt", 1, id)
        .write_to(&stage.join("output.metadata.json"))
        .unwrap();
    // The index does not know it: the job has not finished.
    assert!(
        w.db.hashes_known_with_prefix(&hash[..12])
            .unwrap()
            .is_empty()
    );
    let b = w.boundary();
    assert_eq!(
        b.hashes_known_with_prefix(&hash[..12]).unwrap(),
        vec![hash.clone()]
    );
    for prefix in [
        hash[..12].to_string(),
        hash[..40].to_string(),
        hash[..63].to_ascii_uppercase(),
    ] {
        let argv = serde_json::json!({ "argv": ["blut", "artifact", "inspect", prefix] });
        assert!(launch_restricted(&w, &b, argv), "{prefix}");
    }
    for inert in ["0123456789ab", "c3c3c3c3c3c2"] {
        let argv = serde_json::json!({ "argv": ["git", "checkout", inert] });
        assert!(!launch_restricted(&w, &b, argv), "{inert}");
    }
}

/// AL-G5..G9 and the STRUCTURAL rule: the launch judge that replaced
/// `launch_legacy` extracts no "plausible" path from free text. Every `/`
/// must lie inside an open span and every word must fit the word grammar
/// (§3.3), so none of the ways the interim gate cut a path short makes a
/// launch Open: a `//` path in a flag value (G5), a path cut at `:`, `=`,
/// `|`, `&` or `<` (G6), a path only its full remainder names (G7), a
/// `file:` URL cut at `?`, `#`, a quote or `;` (G8), a relative path inside
/// a leaf (G9), and text with a separator, a `~`, a scheme or a name that
/// exists under the working directory that names nothing open (STRUCTURAL).
/// The open controls stay Open.
#[cfg(unix)]
#[test]
fn the_launch_judge_leaves_no_path_a_delimiter_cut_short() {
    let w = World::new();
    let (ward, link) = linked_ward(&w);
    let rec = ward.join("rec.edf");
    let spaced = w.file("srv/EEG Exports/Patient 001/rec.edf", "eeg");
    let exports = spaced.parent().unwrap().parent().unwrap().to_path_buf();
    w.record(
        "exports",
        &h('8'),
        &exports,
        1,
        Some(r#"{"clinical":true}"#),
    );
    let open = ward.parent().unwrap().join("open");
    w.add_root(&open);
    w.add_url_root("https://open.example/");
    let b = w.boundary();
    let (r, s, l) = (rec.display(), spaced.display(), link.display());
    let rel = rec
        .strip_prefix(w.dir.path().canonicalize().unwrap())
        .unwrap();
    let rel = rel.display();
    let cases = [
        // G5: a `//` path inside a flag value.
        format!("--data=/{r}"),
        format!("x=//{r}"),
        format!("-i//{r}"),
        // G6: cut at a delimiter a word may hold.
        format!("-v {r}:/data"),
        format!("-v {}:/data", ward.display()),
        format!("{}=x", ward.display()),
        format!("{r}|cat"),
        format!("{r}&x"),
        format!("x<{r}"),
        format!("{r}>out"),
        // G7: only the full remainder, past a space, names it.
        format!("--data={s}"),
        format!("--data={}/Patient 001", exports.display()),
        format!("--in {}", exports.display()),
        format!("trained on {s} last week"),
        // G8: a `file:` URL cut at `?`, `#`, a quote or `;`.
        format!("file://{r}?x=1"),
        format!("file://{r}#frag"),
        format!("'file://{r}'"),
        format!("\"file://{r}\""),
        format!("file://{r};x"),
        format!("file://localhost{r}?x"),
        format!("file:{r}#x"),
        format!("file://{}", s.to_string().replace(' ', "%20")),
        // G9: a relative path inside a leaf, from the working directory.
        format!("--x={rel}"),
        format!("--x=./{rel}"),
        format!("a,{rel}"),
        format!("k:{rel}"),
        "--x=srv/ward7".to_string(),
        "srv".to_string(),
        // STRUCTURAL: a separator, a `~`, a scheme or an existing name that
        // nothing open covers.
        format!("--data={l}/rec.edf"),
        "nowhere/../srv/ward7/rec.edf".to_string(),
        "~/x".to_string(),
        "s3://bucket/key".to_string(),
        "https://other.example/x".to_string(),
        format!("{}/*.edf", open.display()),
    ];
    let mut failures = Vec::new();
    for leaf in &cases {
        for args in [
            serde_json::json!({ "argv": leaf }),
            serde_json::json!({ "data": [leaf] }),
        ] {
            if !launch_restricted(&w, &b, args.clone()) {
                failures.push(args.to_string());
            }
        }
    }
    assert!(failures.is_empty(), "judged Open: {failures:#?}");
    let controls = [
        "--lr=0.1".to_string(),
        "loguniform(1e-5,1e-2)".to_string(),
        format!("--data={}", open.join("x.txt").display()),
        format!("-i{}", open.join("x.txt").display()),
        "https://open.example/a".to_string(),
        // Prose that begins no entry of the working directory (`train`
        // would read `train-jobs`, the job store beside it: R2.4).
        "fit the model".to_string(),
    ];
    for leaf in &controls {
        assert!(
            !launch_restricted(&w, &b, serde_json::json!({ "argv": leaf })),
            "{leaf}"
        );
    }
}

/// AL-G4: bytes that are a clinical record and also unknown (a cache hit
/// is their only producer) answer with the restriction, which every
/// reader of the answer treats as one.
#[test]
fn unknown_bytes_that_are_a_clinical_record_answer_with_the_restriction() {
    use crate::custody::{Answer, Authorities};
    let w = World::new();
    let reuser = job(1);
    w.open_job(&reuser);
    let file_sha = h('f');
    w.art(&reuser, 0, &h('a'), Some(&[&file_sha]));
    w.db.mark_artifact_reused(&reuser, 0, true).unwrap();
    let ward = w.file("ward.edf", "w");
    w.record("ward", &file_sha, &ward, 1, Some(r#"{"clinical":true}"#));
    let b = w.boundary();
    assert_eq!(
        b.hash(&h('a')).unwrap(),
        Answer::Withheld(ReasonCode::RestrictedRecord)
    );
    assert!(launch_restricted(
        &w,
        &b,
        serde_json::json!({ "ckpt": h('a') })
    ));
}

/// A record registered through a symlinked folder, before its own folder
/// exists, is found at its real path: a write below either spelling of it
/// is withheld, not granted by the open root it lies in.
#[cfg(unix)]
#[test]
fn a_write_into_a_record_registered_through_a_symlink_is_withheld() {
    use crate::custody::{Answer, Authorities};
    let w = World::new();
    let real = w
        .file("x/real/keep.txt", "k")
        .parent()
        .unwrap()
        .to_path_buf();
    let link = w.dir.path().join("x/link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    w.add_root(&real);
    w.record(
        "ward7",
        &h('7'),
        &link.join("ward7"),
        1,
        Some(r#"{"clinical":true}"#),
    );
    let b = w.boundary();
    let scope = w.scope(&job(1));
    for ancestor in [&link, &real] {
        assert_eq!(
            b.write_target(ancestor, "ward7/out.edf", &scope).unwrap(),
            Answer::Withheld(ReasonCode::RestrictedRecord),
            "{}",
            ancestor.display()
        );
    }
    assert_eq!(
        b.write_target(&real, "other/out.edf", &scope).unwrap(),
        Answer::Open(Grant::Root(real.clone()))
    );
}

// ── the predicate's earlier coverage, ported to v2 records ───────────

/// Two jobs, each of which made its output from the other's: a cycle,
/// which withholds both and their outputs.
#[test]
fn a_cycle_withholds() {
    let w = World::new();
    let (one, two) = (job(1), job(2));
    w.open_job(&one);
    w.open_job(&two);
    w.art(&one, 0, &h('a'), Some(&[]));
    w.art(&two, 0, &h('b'), Some(&[]));
    w.edge(&one, &h('b'), &h('a'));
    w.edge(&two, &h('a'), &h('b'));
    assert!(!w.allows_hash(&h('a')));
    assert!(!w.allows_hash(&h('b')));
    assert!(!w.allows_job(&one));
    assert!(!w.allows_job(&two));
}

/// A job reads its own outputs (one stage's output is the next stage's
/// input): that is no cycle. Its own output that the registry restricts
/// withholds it.
#[test]
fn a_job_reading_its_own_outputs_is_allowed() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    w.art(&id, 0, &h('a'), Some(&[]));
    w.art(&id, 1, &h('b'), Some(&[&h('f')]));
    w.art(&id, 2, &h('c'), Some(&[]));
    w.edge(&id, &h('a'), &h('b'));
    w.edge(&id, &h('b'), &h('c'));
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
    assert!(w.allows_hash(&h('c')));
    let ward = w.file("ward.edf", "w");
    w.record("ward", &h('f'), &ward, 1, Some(r#"{"clinical":true}"#));
    assert!(!w.allows_hash(&h('b')));
}

/// The tenant rule: a label is open only when it parses canonically and
/// names no restricted project.
#[test]
fn the_tenant_rule_is_canonical_and_fail_closed() {
    for (label, ok) in [
        ("", true),
        ("default", true),
        ("research/dev", true),
        ("clinical", false),
        ("Restricted/x", false),
        ("a/b/c", false),
        (" research", false),
        ("research ", false),
    ] {
        assert_eq!(tenant_allowed(label), ok, "{label:?}");
    }
}

/// J1: the run ledger's `RunStarted` tenant is a third source, which must
/// agree with the record, the marker and the index.
#[test]
fn the_run_ledger_tenant_must_agree() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    w.art(&id, 0, &h('d'), Some(&[]));
    assert!(
        w.allows_job(&id),
        "no ledger record: the other sources agree"
    );
    w.ledger(&id, "clinical/prod");
    assert!(!w.allows_job(&id), "the run ledger says clinical");
    assert!(!w.allows_hash(&h('d')));
    w.ledger(&id, DEV);
    assert!(w.allows_job(&id), "{:?}", w.reasons(&id));
}

/// J1: the index tenant and the marker must agree with the record.
#[test]
fn a_marker_or_index_tenant_that_disagrees_withholds() {
    let w = World::new();
    let by_marker = job(1);
    w.open_job(&by_marker);
    std::fs::write(w.job_dir(&by_marker).join("tenant"), "clinical/prod").unwrap();
    assert!(!w.allows_job(&by_marker));
    let by_index = job(2);
    w.open_job(&by_index);
    rusqlite::Connection::open(&w.stores.lineage)
        .unwrap()
        .execute(
            "UPDATE runs SET tenant = 'clinical/prod' WHERE job_id = ?1",
            [&by_index],
        )
        .unwrap();
    assert!(!w.allows_job(&by_index));
}

/// D5: a job minted from the marker cutover on needs its tenant marker; a
/// job minted before it falls back to the record and the index.
#[test]
fn a_job_minted_after_the_cutover_needs_a_marker() {
    let w = World::new();
    let (late, early) = (job(1), legacy(1));
    for id in [&late, &early] {
        w.open_job(id);
        std::fs::remove_file(w.job_dir(id).join("tenant")).unwrap();
    }
    assert!(!w.allows_job(&late));
    assert!(
        w.reasons(&late)
            .iter()
            .any(|r| r.code == ReasonCode::Tenant && r.pointer == "/tenant")
    );
    assert!(w.allows_job(&early), "{:?}", w.reasons(&early));
}

/// D6: with no registry, a custody record that names a record refuses the
/// whole view; one that names none does not.
#[test]
fn a_missing_registry_refuses_when_a_record_names_a_record() {
    let w = World::new();
    let id = job(1);
    w.open_job(&id);
    assert!(ExportBoundary::open(&w.db, &w.stores).is_ok());
    let pinned = job(2);
    w.launch(
        &pinned,
        Verdict::Open,
        vec![Grant::Record {
            id: "id-gone".into(),
            sha256: h('1'),
        }],
        vec![Read::Record {
            value: "id-gone".into(),
        }],
        serde_json::json!({}),
    );
    assert!(!w.stores.datasets.exists());
    let error = ExportBoundary::open(&w.db, &w.stores).err().unwrap();
    assert_eq!(error.to_string(), EXPORT_REFUSED);
    w.registry();
    assert!(ExportBoundary::open(&w.db, &w.stores).is_ok());
}

/// A registry that is not a database refuses every view.
#[test]
fn an_unreadable_registry_refuses() {
    let w = World::new();
    std::fs::write(&w.stores.datasets, b"this is not sqlite at all, not at all").unwrap();
    let error = ExportBoundary::open(&w.db, &w.stores).err().unwrap();
    assert_eq!(error.to_string(), EXPORT_REFUSED);
}

/// A model is allowed only in the one open tenant that registered it, and
/// a model registered under a restricted tenant is withheld by name.
#[test]
fn a_model_is_allowed_only_in_its_own_tenant() {
    let w = World::new();
    let producer = job(1);
    w.open_job(&producer);
    w.art(&producer, 0, &h('b'), Some(&[]));
    w.model(&h('b'), DEV);
    let (b_hash, c_hash) = (h('b'), h('c'));
    let b = w.boundary();
    let model = |tenant: &str, hash: &str| b.allows(Subject::Model { tenant, hash }).unwrap();
    assert!(model(DEV, &b_hash));
    assert!(!model("default", &b_hash));
    assert!(!model(DEV, &c_hash));
    drop(b);
    w.model(&h('c'), "clinical/prod");
    let producer2 = job(2);
    w.open_job(&producer2);
    w.art(&producer2, 0, &h('c'), Some(&[]));
    assert!(!w.allows_hash(&h('c')), "named under a restricted tenant");
}

/// D3: a binding of bytes into a restricted tenant withholds their name,
/// but does not taint a job that read them.
#[test]
fn a_second_producer_withholds_by_name_but_does_not_taint() {
    let w = World::new();
    let open = job(1);
    w.open_job(&open);
    w.art(&open, 0, &h('a'), Some(&[]));
    let clinical = job(2);
    w.clinical_job(&clinical);
    w.art(&clinical, 0, &h('a'), Some(&[]));
    let verdict = w.boundary().hash_verdict(&h('a')).unwrap();
    assert!(
        !verdict.name_ok,
        "every producer must be allowed to name it"
    );
    assert!(
        !verdict.content_restricted,
        "an allowed job computed it: content-open"
    );
    let reader = job(3);
    w.open_job(&reader);
    w.edge(&reader, &h('a'), &h('c'));
    w.art(&reader, 1, &h('c'), Some(&[]));
    assert!(w.allows_job(&reader), "{:?}", w.reasons(&reader));
}

/// D3: a pin of bytes into a restricted tenant withholds them by name
/// only.
#[test]
fn a_pin_into_a_restricted_tenant_withholds_by_name_only() {
    let w = World::new();
    let producer = job(1);
    w.open_job(&producer);
    w.art(&producer, 0, &h('a'), Some(&[&h('f')]));
    let file = w.file("pinned.jsonl", "p");
    w.record("pinned", &h('f'), &file, 1, None);
    w.pin("clinical/prod", &h('f'), "id-pinned", true);
    let verdict = w.boundary().hash_verdict(&h('a')).unwrap();
    assert!(!verdict.name_ok);
    assert!(!verdict.content_restricted, "a pin does not taint");
    assert!(w.allows_job(&producer));
}

/// Each spelling of restricted metadata counts, and metadata that does not
/// parse withholds.
#[test]
fn every_restricted_metadata_spelling_counts() {
    for (n, metadata) in [
        r#"{"restricted":true}"#,
        r#"{"tenant":"clinical/icu"}"#,
        r#"{"restricted":"yes"}"#,
        r#"{"clinical":null}"#,
        "not json",
    ]
    .into_iter()
    .enumerate()
    {
        let w = World::new();
        let path = w.file(&format!("r{n}.jsonl"), "r");
        let record = w.record("rec", &h('5'), &path, 1, Some(metadata));
        assert!(!w.record_allowed(&record), "{metadata}");
        assert!(!w.allows_hash(&h('5')), "{metadata}");
    }
}

/// A warm boundary answers as a cold one.
#[test]
fn a_memoized_boundary_answers_as_a_cold_one() {
    let w = World::new();
    let open = job(1);
    w.open_job(&open);
    w.art(&open, 0, &h('a'), Some(&[]));
    let clinical = job(2);
    w.clinical_job(&clinical);
    w.art(&clinical, 0, &h('c'), Some(&[]));
    w.edge(&clinical, &h('a'), &h('c'));
    let ids = [
        h('a'),
        h('b'),
        h('c'),
        h('e'),
        open.clone(),
        clinical.clone(),
    ];
    let warm = w.boundary();
    let answer = |b: &ExportBoundary<'_>, id: &str| {
        if id.len() == 64 {
            b.allows(Subject::Hash(id)).unwrap()
        } else {
            b.allows(Subject::Job(id)).unwrap()
        }
    };
    let first: Vec<bool> = ids.iter().map(|i| answer(&warm, i)).collect();
    let again: Vec<bool> = ids.iter().map(|i| answer(&warm, i)).collect();
    let cold: Vec<bool> = ids.iter().map(|i| answer(&w.boundary(), i)).collect();
    assert_eq!(first, again);
    assert_eq!(first, cold);
}

/// The open directory `all` holds a clinical folder `ward` and an open
/// folder `beside`; `ward-v2` is another record of the ward's path.
struct Nested {
    w: World,
    all: PathBuf,
    ward: PathBuf,
    beside: PathBuf,
    records: Vec<(crate::datasets_db::DatasetRecord, bool)>,
}

fn nested() -> Nested {
    let w = World::new();
    let x = w.file("eegall/ward7/x.edf", "eeg");
    let y = w.file("eegall/open/y.edf", "eeg");
    let ward = x.parent().unwrap().to_path_buf();
    let beside = y.parent().unwrap().to_path_buf();
    let all = ward.parent().unwrap().to_path_buf();
    let mut records = Vec::new();
    for (name, path, sha, metadata, allowed) in [
        (
            "eegall",
            all.clone(),
            '1',
            Some(r#"{"modality":"eeg"}"#),
            false,
        ),
        (
            "ward7",
            ward.clone(),
            '2',
            Some(r#"{"clinical":true}"#),
            false,
        ),
        ("x", x.clone(), '3', None, false),
        ("y", y.clone(), '4', None, true),
        ("ward7-v2", ward.clone(), '6', None, false),
    ] {
        let record = w.record(name, &h(sha), &path, 1, metadata);
        records.push((record, allowed));
    }
    Nested {
        w,
        all,
        ward,
        beside,
        records,
    }
}

/// A record is judged by the path rule: an open directory that holds a
/// clinical record, an open record inside a clinical directory and another
/// record of the clinical directory are withheld, names and bytes, and a
/// job that read them is withheld; the open record beside them is allowed.
#[test]
fn a_record_at_inside_or_around_a_restricted_record_is_withheld() {
    let n = nested();
    let b = n.w.boundary();
    for (record, allowed) in &n.records {
        assert_eq!(
            b.allows(Subject::Dataset(record)).unwrap(),
            *allowed,
            "{}",
            record.name
        );
    }
    for (sha, allowed) in [
        ('1', false),
        ('2', false),
        ('3', false),
        ('4', true),
        ('6', false),
    ] {
        assert_eq!(b.allows(Subject::Hash(&h(sha))).unwrap(), allowed, "{sha}");
    }
    drop(b);
    for (n_job, (path, allowed)) in [
        (&n.all, false),
        (&n.ward, false),
        (&n.ward.join("x.edf"), false),
        (&n.beside, true),
    ]
    .into_iter()
    .enumerate()
    {
        let id = job(n_job as u32 + 1);
        n.w.launch(
            &id,
            Verdict::Open,
            vec![],
            vec![Read::Path {
                value: path.clone(),
                stat: None,
            }],
            // Arguments that spell no record: each path spells the withheld
            // `eegall`, which the name rule withholds (§6.2 item 8); this
            // judges the recorded read alone.
            serde_json::json!({}),
        );
        assert_eq!(n.w.allows_job(&id), allowed, "{}", path.display());
    }
}

/// Clinical bytes under another name and path are clinical data: a copy
/// of the clinical directory's bytes, of a file inside it, and of the open
/// directory that holds it are withheld; an open file inside that last copy
/// stays allowed, as only bytes that are restricted whole restrict what
/// lies inside them.
#[test]
fn the_bytes_of_a_restricted_record_are_restricted_under_any_path() {
    let n = nested();
    let mut records = Vec::new();
    for (name, rel, sha, allowed) in [
        ("ward-copy", "copies/ward.edf", '2', false),
        ("x-copy", "copies/x.edf", '3', false),
        ("all-copy", "copies/all/held.edf", '1', false),
        ("z", "copies/all/open/z.edf", '5', true),
    ] {
        let path = n.w.file(rel, "eeg");
        let path = if name == "all-copy" {
            path.parent().unwrap().to_path_buf()
        } else {
            path
        };
        let record =
            n.w.record(name, &h(sha), &path, 1, Some(r#"{"modality":"eeg"}"#));
        records.push((record, allowed));
    }
    let b = n.w.boundary();
    for (record, allowed) in &records {
        assert_eq!(
            b.allows(Subject::Dataset(record)).unwrap(),
            *allowed,
            "{}",
            record.name
        );
    }
}

/// A read at or around the job directories (the folder that holds them,
/// the data directory) reads every job directory: withheld when one is a
/// withheld job's, as a read inside it is. A job beside it is not.
#[test]
fn a_read_at_or_around_the_job_directories_reads_every_run_in_them() {
    for around in [false, true] {
        let w = World::new();
        let read = if around {
            w.dir.path().to_path_buf()
        } else {
            w.stores.jobs.clone()
        };
        let (reader, quiet) = (job(1), job(2));
        w.launch(
            &reader,
            Verdict::Open,
            vec![],
            vec![Read::Path {
                value: read.clone(),
                stat: None,
            }],
            serde_json::json!({ "data": read }),
        );
        w.open_job(&quiet);
        assert!(w.allows_job(&reader), "{:?}", w.reasons(&reader));
        let clinical = job(3);
        w.clinical_job(&clinical);
        assert!(!w.allows_job(&reader), "{}", read.display());
        assert!(w.allows_job(&quiet));
    }
}

/// A restricted record inside a job's artifact directory restricts the
/// artifact, and withholds a job that consumed it.
#[test]
fn a_record_inside_an_artifact_directory_restricts_it() {
    let w = World::new();
    let producer = job(1);
    w.open_job(&producer);
    w.art(&producer, 5, &h('d'), Some(&[]));
    let consumer = job(2);
    w.open_job(&consumer);
    w.edge(&consumer, &h('d'), &h('b'));
    w.art(&consumer, 1, &h('b'), Some(&[]));
    assert!(w.allows_hash(&h('d')));
    let data = w.file(
        &format!("train-jobs/{producer}/stages/5-train/icu.edf"),
        "eeg",
    );
    w.record("icu", &h('7'), &data, 1, Some(r#"{"clinical":true}"#));
    let verdict = w.boundary().hash_verdict(&h('d')).unwrap();
    assert!(!verdict.name_ok && verdict.content_restricted);
    assert!(!w.allows_job(&consumer), "J6");
}

// ── views and sidecars over the predicate ──────────────────────────────

/// A catalog entry keeps its `clinical` field (G16): the redaction took the
/// bare word `clinical` for a tenant label and dropped the field.
#[test]
fn a_catalog_entry_keeps_its_clinical_field() {
    let w = World::new();
    let path = w.file("open/set.jsonl", "open");
    w.record("open-set", &h('5'), &path, 1, Some(r#"{"modality":"eeg"}"#));
    let b = w.boundary();
    let entries: Vec<cloud::CatalogEntry> =
        b.catalog().unwrap().into_iter().map(|p| p.entry).collect();
    let catalog = blut_types::cloud::gatekeeper::to_string(&entries).unwrap();
    assert!(catalog.contains(r#""clinical":false"#), "{catalog}");
}

/// The open model card of a run whose recipe names a withheld job: the
/// exported card verifies, and its hash is the same whichever job is
/// withheld (G17): it is built of what the boundary admits and hashed
/// once. It was hashed before a redaction replaced the job, so it failed its
/// own verification, and its hash told the two apart.
#[test]
fn an_exported_card_verifies_and_hashes_nothing_withheld() {
    let card_of = |withheld: &str| {
        let w = World::new();
        w.clinical_job(withheld);
        // An Open job whose recipe names the withheld one.
        let model = job(1);
        w.db.record_run(&RunRow {
            job_id: model.clone(),
            recipe: format!("train --after {withheld}"),
            tenant: DEV.into(),
            ..Default::default()
        })
        .unwrap();
        w.db.record_open_custody(&w.job_dir(&model)).unwrap();
        w.art(&model, 1, &h('b'), Some(&[]));
        assert!(!w.allows_job(withheld));
        let b = w.boundary();
        let Found::Shown(card) = b.card(&h('b')).unwrap() else {
            panic!("no card: {:?}", w.reasons(&h('b')));
        };
        card
    };
    let a = card_of(&job(9));
    let b = card_of(&job(8));
    assert!(a.verify() && b.verify());
    // The recipe is not a word the run recorded as one: it is not built.
    assert!(a.recipe.is_none(), "{a:?}");
    assert_eq!(a.card_hash, b.card_hash);
    assert_eq!(a.licences_hash, b.licences_hash);
}

/// An SLA breach names its job id and tenant, and notify may post it off
/// the box only when the predicate admits the job: an Open job is admitted;
/// one whose read is now a clinical record, one launched Restricted, one in
/// a restricted tenant and one with no v2 record are not.
///
/// The judgement is `admitted`; every judged breach is written Restricted,
/// so a notifier from before `admitted`, which acts on `data_class` alone,
/// never sends one off the box.
#[test]
fn an_sla_breach_is_judged_by_the_boundary_and_the_recorded_custody() {
    use blut_types::trust::DataClass;
    let w = World::new();
    let open = job(41);
    let tainted = job(42);
    let recorded = job(43);
    let clinical = job(44);
    let unrecorded = job(45);
    w.open_job(&open);
    // Open at launch; what it read is a clinical record now.
    let read = w.file("site/eeg.edf", "x");
    w.launch(
        &tainted,
        Verdict::Open,
        vec![],
        vec![Read::Path {
            value: read.clone(),
            stat: None,
        }],
        serde_json::json!({"data": read}),
    );
    w.record("ward", &h('5'), &read, 2, Some(r#"{"clinical":true}"#));
    w.clinical_job(&recorded);
    w.launch_judged(
        &clinical,
        "clinical/prod",
        &LaunchInputs::default(),
        Judgement {
            verdict: Verdict::Open,
            grants: vec![],
            reads: vec![],
            leaves: Default::default(),
        },
    );
    w.run_row(&unrecorded, DEV, None);
    assert!(w.allows_job(&open), "{:?}", w.reasons(&open));
    for job in [&tainted, &recorded, &clinical, &unrecorded] {
        assert!(!w.allows_job(job), "{job}");
    }
    let class = |stores: Option<&Stores>| {
        let mut breaches: Vec<crate::sla::SlaBreach> =
            [&open, &tainted, &recorded, &clinical, &unrecorded]
                .into_iter()
                .map(|job| crate::sla::SlaBreach {
                    rule: "cap".into(),
                    kind: crate::sla::SlaKind::MaxRuntime,
                    job_id: job.clone(),
                    tenant: DEV.into(),
                    data_class: DataClass::Internal,
                    observed_secs: 2,
                    limit_secs: 1,
                    summary: format!("max_runtime breach on job {job}"),
                    detected_unix: 10,
                    admitted: true,
                })
                .collect();
        crate::sla::judge_breaches(&w.db, stores, &mut breaches);
        assert!(
            breaches
                .iter()
                .all(|b| b.data_class == DataClass::Restricted),
            "what an older notifier acts on"
        );
        breaches
            .into_iter()
            .map(|b| (b.job_id, b.admitted))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        class(Some(&w.stores)),
        [
            (open.clone(), true),
            (tainted.clone(), false),
            (recorded.clone(), false),
            (clinical.clone(), false),
            (unrecorded.clone(), false),
        ]
    );
    // No stores to judge by: every breach stays on the box.
    assert!(class(None).iter().all(|(_, admitted)| !admitted));
}

/// A node another host sent, which `blut node-exec` here refused (or whose
/// output it withheld) for this host's stores, keeps why in its job
/// directory here: `blut export why <job>.n<idx>` prints each reason, its
/// pointer into the node's args, and the directory stays withheld. A record
/// that cannot be read is a `store` reason.
#[test]
fn a_node_exec_refusal_is_why_its_directory_is_withheld() {
    use crate::ssh::refusal::{REFUSAL_RECORD, Refusal, Refused};
    let w = World::new();
    let id = format!("{}.n0", job(1));
    let dir = w.job_dir(&id);
    std::fs::create_dir_all(&dir).unwrap();
    let verdict = Verdict::Restricted(vec![
        Reason {
            code: ReasonCode::Unresolvable,
            origin: Some(Origin::Node {
                id: "command".into(),
            }),
            pointer: "/cwd".into(),
        },
        Reason {
            code: ReasonCode::RestrictedRecord,
            origin: Some(Origin::Env {
                name: "DATA".into(),
            }),
            pointer: String::new(),
        },
    ]);
    Refusal::new(
        &job(1),
        0,
        "command",
        Refused::Node,
        &verdict,
        &serde_json::json!({ "cwd": "/dev/shm/w" }),
    )
    .write_in(&dir)
    .unwrap();
    let reasons = w.reasons(&id);
    let summary: Vec<(ReasonCode, &str)> = reasons
        .iter()
        .map(|reason| (reason.code, reason.pointer.as_str()))
        .collect();
    assert_eq!(
        summary,
        [
            (ReasonCode::Unresolvable, "/args/cwd"),
            (ReasonCode::RestrictedRecord, "env:DATA"),
        ]
    );
    assert!(
        reasons[0]
            .detail
            .contains("refused to run node 0 (command)"),
        "{reasons:?}"
    );
    assert!(!w.allows_job(&id));

    std::fs::write(dir.join(REFUSAL_RECORD), b"{not json").unwrap();
    let reasons = w.reasons(&id);
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert_eq!(reasons[0].code, ReasonCode::Store);
    assert!(!w.allows_job(&id));
}
