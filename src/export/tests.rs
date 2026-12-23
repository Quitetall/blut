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
        self.run_row(job, DEV, None);
        let tenant = crate::tenant::Tenant::parse(DEV).unwrap();
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, args);
        let judgement = Judgement {
            verdict,
            grants,
            reads,
            leaves: Default::default(),
        };
        let base = LaunchBase::default();
        record_launch(
            &self.job_dir(job),
            &Launch {
                job_id: job,
                tenant: &tenant,
                base: &base,
                inputs: &inputs,
                judgement: &judgement,
                restriction_epoch: 0,
                minted_unix: 1,
            },
            &self.db,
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
        serde_json::json!({"data": beside}),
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
