// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The world the judge is tested in: a temporary filesystem `{T}` and fake
//! stores over it.
//!
//! ```text
//! {T}/work/                  the launch's working directory, an open root
//!   train.py, cfg/           an open file; configs the tests write
//!   links/ward  -> srv/ward7                 links into what is withheld
//!   links/clin  -> srv/clin/EEG Exports
//!   links/lastrun -> jobs/{J1}
//!   links/gone  -> srv/ward7/new.edf         dangling
//!   links/gonejob -> jobs/{J1}/new.bin       dangling
//! {T}/srv/pub/               an open root: y.edf, rec 1.edf, EEG Exports/x.edf
//! {T}/srv/open/              an open root that holds a clinical folder:
//!   notes.txt, icu/rec.edf (clinical directory record), loop -> loop,
//!   locked/x.edf (locked is mode 000)
//! {T}/srv/ward7/             a clinical directory record ("Ward 7 ICU@v2"):
//!   rec.edf, 001, inner/
//! {T}/srv/clin/EEG Exports/Patient (1)/k=v:night 1.edf
//!                            a clinical file record ("Night Study")
//! {T}/srv/links/inward -> srv/ward7/inner
//! {T}/srv/deleted/           a deleted record's folder (gone.edf is registered)
//! {T}/other/z.txt            a file no grant covers
//! {T}/jobs/{J1}/model.bin    a job that is not Open
//! {T}/jobs/{J2}/model.bin    an Open job
//! {T}/jobs/{OWN}             the job judged (not created yet)
//! {T}/home/u/                the launch home: ward, clin, lastrun links
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::fake::Fake;
use crate::custody::{
    Answer, Bounds, Grant, JobScope, JudgeBase, Judgement, LaunchBase, LaunchInputs, NameIndex,
    Origin, Read, ReasonCode, Verdict, judge_launch,
};
use crate::datasets_db::DatasetRecord;
use crate::tenant::Tenant;

/// The job judged.
pub(super) const OWN: &str = "20270301-090000-000000007";
/// A job that is not Open.
pub(super) const J1: &str = "20270101-120000-000000001";
/// An Open job.
pub(super) const J2: &str = "20270101-120000-000000002";
/// A job no one knows.
pub(super) const J9: &str = "20270202-020202-000000009";
/// The clinical directory record.
pub(super) const WARD_ID: &str = "3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f";
/// The clinical file record.
pub(super) const CLIN_ID: &str = "8d0c6f4e-2a1b-4c3d-8e9f-77aa88bb99cc";
/// The clinical folder inside an open root.
pub(super) const ICU_ID: &str = "5b6c7d8e-9f0a-4b1c-8d2e-44dd55ee66ff";
/// The clinical file record, below `{T}`.
pub(super) const CLIN_REL: &str = "srv/clin/EEG Exports/Patient (1)/k=v:night 1.edf";

/// A withheld hash: the bytes of a clinical record.
pub(super) fn withheld_hash() -> String {
    "c0ffee11".repeat(8)
}

/// A content-open hash.
pub(super) fn open_hash() -> String {
    "0be2".repeat(16)
}

/// The world.
pub(super) struct World {
    _tmp: tempfile::TempDir,
    /// `{T}`, canonical.
    pub t: PathBuf,
    pub launch: LaunchBase,
    pub env: BTreeMap<String, String>,
    pub scope: JobScope,
    pub fake: Fake,
}

impl Drop for World {
    fn drop(&mut self) {
        // Let the temporary directory be removed.
        set_mode(&self.t.join("srv/open/locked"), 0o755);
    }
}

fn set_mode(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
}

/// A record as the registry keeps it.
fn record(id: &str, name: &str, path: &Path) -> DatasetRecord {
    DatasetRecord {
        id: id.into(),
        name: name.into(),
        kind: "edf".into(),
        source_path: path.to_path_buf(),
        sha256: "0".repeat(64),
        n_examples: 1,
        n_tokens: None,
        created_at: 0,
        metadata: None,
    }
}

impl World {
    pub fn new() -> Self {
        let tmp = tempfile::tempdir().expect("a temporary directory");
        let t = std::fs::canonicalize(tmp.path()).expect("its canonical path");
        let dir = |rel: &str| std::fs::create_dir_all(t.join(rel)).expect("a directory");
        let file = |rel: &str| {
            let path = t.join(rel);
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("a directory");
            std::fs::write(&path, b"x").expect("a file");
        };
        let link = |target: &str, at: &str| {
            #[cfg(unix)]
            std::os::unix::fs::symlink(t.join(target), t.join(at)).expect("a symlink");
            #[cfg(not(unix))]
            let _ = (target, at);
        };
        file("work/train.py");
        dir("work/cfg");
        dir("work/links");
        file("srv/pub/y.edf");
        file("srv/pub/rec 1.edf");
        file("srv/pub/EEG Exports/x.edf");
        file("srv/open/notes.txt");
        file("srv/open/icu/rec.edf");
        file("srv/open/locked/x.edf");
        file("srv/ward7/rec.edf");
        file("srv/ward7/001");
        dir("srv/ward7/inner");
        file(CLIN_REL);
        dir("srv/links");
        dir("srv/deleted");
        file("other/z.txt");
        file(&format!("jobs/{J1}/model.bin"));
        file(&format!("jobs/{J2}/model.bin"));
        dir("home/u");
        link("srv/ward7", "work/links/ward");
        link("srv/clin/EEG Exports", "work/links/clin");
        link(&format!("jobs/{J1}"), "work/links/lastrun");
        link("srv/ward7/new.edf", "work/links/gone");
        link(&format!("jobs/{J1}/new.bin"), "work/links/gonejob");
        link("srv/open/loop", "srv/open/loop");
        link("srv/ward7/inner", "srv/links/inward");
        link("srv/ward7", "home/u/ward");
        link("srv/clin", "home/u/clin");
        link(&format!("jobs/{J1}"), "home/u/lastrun");
        set_mode(&t.join("srv/open/locked"), 0o000);

        let ward = t.join("srv/ward7");
        let clin = t.join(CLIN_REL);
        let icu = t.join("srv/open/icu");
        let records = [
            record(WARD_ID, "Ward 7 ICU@v2", &ward),
            record(CLIN_ID, "Night Study", &clin),
            record(ICU_ID, "ICU Pilot", &icu),
        ];
        let withheld_record = Answer::Withheld(ReasonCode::RestrictedRecord);
        let fake = Fake {
            open_roots: vec![t.join("work"), t.join("srv/pub"), t.join("srv/open")],
            allowed: Vec::new(),
            withheld: vec![
                (ward.clone(), ReasonCode::RestrictedRecord),
                (clin, ReasonCode::RestrictedRecord),
                (icu, ReasonCode::RestrictedRecord),
                (t.join("srv/deleted/gone.edf"), ReasonCode::RestrictedRecord),
            ],
            drifted: Vec::new(),
            jobs: BTreeMap::from([
                (J1.to_string(), (t.join("jobs").join(J1), false)),
                (J2.to_string(), (t.join("jobs").join(J2), true)),
            ]),
            hashes: BTreeMap::from([
                (withheld_hash(), withheld_record.clone()),
                (
                    open_hash(),
                    Answer::Open(Grant::Hash {
                        h: open_hash(),
                        via_job: J2.into(),
                    }),
                ),
            ]),
            records: BTreeMap::from([
                (WARD_ID.to_string(), withheld_record.clone()),
                (CLIN_ID.to_string(), withheld_record.clone()),
                (ICU_ID.to_string(), withheld_record),
            ]),
            url_prefixes: vec!["https://open.example.org/".into()],
            handles: vec![
                (
                    "dataset://".into(),
                    "ward7-icu".into(),
                    vec![Read::Record {
                        value: WARD_ID.into(),
                    }],
                ),
                (
                    "dataset://".into(),
                    "pubset".into(),
                    vec![Read::Path {
                        value: t.join("srv/pub/y.edf"),
                        stat: None,
                    }],
                ),
                (
                    "model://".into(),
                    withheld_hash(),
                    vec![Read::Model {
                        value: withheld_hash(),
                    }],
                ),
                (
                    "model-path://".into(),
                    "ward-model".into(),
                    vec![Read::Model {
                        value: withheld_hash(),
                    }],
                ),
                (
                    "run://".into(),
                    J1.into(),
                    vec![Read::Run { value: J1.into() }],
                ),
                (
                    "run://".into(),
                    J2.into(),
                    vec![Read::Run { value: J2.into() }],
                ),
            ],
            names: NameIndex::of_records(&records),
            broken: false,
            write_errors: Vec::new(),
        };
        let env = BTreeMap::from([
            ("DATA".to_string(), path_text(&ward)),
            (
                "CLIN".to_string(),
                path_text(&t.join("srv/clin/EEG Exports/Patient (1)")),
            ),
            ("JOB1".to_string(), path_text(&t.join("jobs").join(J1))),
            (
                "OUT".to_string(),
                path_text(&t.join("jobs").join(OWN).join("out")),
            ),
            ("PUB".to_string(), path_text(&t.join("srv/pub"))),
        ]);
        let launch = LaunchBase {
            cwd: t.join("work"),
            home: Some(t.join("home/u")),
            workspace: None,
            node_cwds: Vec::new(),
            env_names: env.keys().cloned().collect(),
            env_digest: String::new(),
            host_id: "test".into(),
        };
        let scope = JobScope {
            job_id: OWN.into(),
            job_dir: t.join("jobs").join(OWN),
        };
        Self {
            _tmp: tmp,
            t,
            launch,
            env,
            scope,
            fake,
        }
    }

    /// `text` with `{T}`, the job ids and the hashes filled in.
    pub fn fill(&self, text: &str) -> String {
        text.replace("{T}", &path_text(&self.t))
            .replace("{OWN}", OWN)
            .replace("{J1}", J1)
            .replace("{J2}", J2)
            .replace("{J9}", J9)
            .replace("{H}", &withheld_hash())
            .replace("{HOPEN}", &open_hash())
    }

    /// Judge `inputs` with the default bounds.
    pub fn judge(&self, inputs: &LaunchInputs) -> Judgement {
        self.judge_with(&self.launch, inputs, Bounds::DEFAULT)
    }

    /// Judge `inputs` against `launch`, within `bounds`.
    pub fn judge_with(
        &self,
        launch: &LaunchBase,
        inputs: &LaunchInputs,
        bounds: Bounds,
    ) -> Judgement {
        let tenant = Tenant::parse("research/prod").expect("an open tenant");
        let env = crate::custody::StageEnv::from(self.env.clone());
        let base = JudgeBase {
            launch,
            env: &env,
            scope: &self.scope,
            bounds,
        };
        judge_launch(&base, inputs, &tenant, &self.fake)
    }

    /// Judge one recipe-args string, filled in.
    pub fn text(&self, text: &str) -> Judgement {
        self.judge(&args(Value::String(self.fill(text))))
    }
}

/// `value` as the recipe args.
pub(super) fn args(value: Value) -> LaunchInputs {
    LaunchInputs {
        values: vec![(Origin::RecipeArgs, value)],
        ..Default::default()
    }
}

/// `path` as text.
pub(super) fn path_text(path: &Path) -> String {
    path.to_str().expect("a UTF-8 path").to_string()
}

/// The reason codes of a judgement.
pub(super) fn codes(judgement: &Judgement) -> Vec<ReasonCode> {
    let mut codes: Vec<ReasonCode> = judgement
        .verdict
        .reasons()
        .iter()
        .map(|reason| reason.code)
        .collect();
    codes.sort();
    codes.dedup();
    codes
}

/// Whether the judgement is Open.
pub(super) fn open(judgement: &Judgement) -> bool {
    judgement.verdict == Verdict::Open
}

/// Whether a read of the judgement reaches `path` or below it.
pub(super) fn reaches(judgement: &Judgement, path: &Path) -> bool {
    judgement.reads.iter().any(|read| match read {
        Read::Path { value, .. } => value.starts_with(path),
        Read::Write { value, rest } => {
            value.starts_with(path) || value.join(rest).starts_with(path)
        }
        Read::Record { .. }
        | Read::Run { .. }
        | Read::Hash { .. }
        | Read::Model { .. }
        | Read::Url { .. } => false,
    })
}

/// Whether the judgement reads `read`.
pub(super) fn has_read(judgement: &Judgement, read: &Read) -> bool {
    judgement.reads.contains(read)
}
