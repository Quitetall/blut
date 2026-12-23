// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A job's custody files (docs/EXPORT_BOUNDARY.md §5): the only writer of
//! `custody.json`, `custody-inputs.json`, the `tenant` marker and the
//! `custody` word ([`record_launch`]), the runtime inputs, the log, and
//! their readers.
//!
//! The record and the inputs are created once (`O_EXCL`), mode 0444; a
//! second write is refused. The inputs are content-addressed: the record
//! holds their digest, and a reader refuses inputs whose bytes do not hash
//! to it. The log is append-only.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::{
    CUSTODY_INPUTS, CUSTODY_INPUTS_DIR, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_LOG, CUSTODY_RECORD,
    CUSTODY_SCHEMA_V2, CUSTODY_WORD_V2, CustodyReceipt, CustodyRecordV2, JUDGE_VERSION, Judgement,
    LaunchBase, LaunchInputs, LeafClass, LogEntry, Origin, RESOLVER_VERSION, Verdict,
};
use crate::error::{Result, TrainError};
use crate::tenant::Tenant;

/// One launch, judged, as [`record_launch`] records it.
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub job_id: &'a str,
    pub tenant: &'a Tenant,
    pub base: &'a LaunchBase,
    pub inputs: &'a LaunchInputs,
    pub judgement: &'a Judgement,
    /// The registry's restriction epoch the judgement read (§5.5).
    pub restriction_epoch: u64,
    pub minted_unix: i64,
}

/// One value of a stored argument set, with its origin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputEntry {
    pub origin: Origin,
    pub value: serde_json::Value,
}

/// `custody-inputs.json`, or one runtime addition under
/// `custody-inputs.d/` (§5.2): the values judged, and each leaf's class by
/// `/<entry index><JSON pointer into its value>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputsFile {
    pub schema: String,
    pub job_id: String,
    pub inputs: Vec<InputEntry>,
    pub leaves: BTreeMap<String, LeafClass>,
}

/// Which runtime addition a file under `custody-inputs.d/` is (§4.2, §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RuntimeInputs {
    Spawn,
    Delta,
    Resume,
}

impl RuntimeInputs {
    const ALL: [Self; 3] = [Self::Spawn, Self::Delta, Self::Resume];

    fn stem(self) -> &'static str {
        match self {
            Self::Spawn => "spawn",
            Self::Delta => "delta",
            Self::Resume => "resume",
        }
    }
}

/// Record a judged launch in its job directory `job_dir`, whose name must
/// be the job id, before anything of it runs (§4.1). In order:
///
/// 1. `custody-inputs.json`, canonical JSON, created once, mode 0444;
/// 2. `custody.json`, holding the inputs' digest, created once, mode 0444;
/// 3. the `tenant` marker and the `custody` word `v2`, each atomically.
///
/// Any failure refuses the launch: a record already there, a directory that
/// is not the job's, a Restricted verdict without reasons.
pub fn record_launch(job_dir: &Path, launch: &Launch<'_>) -> Result<CustodyReceipt> {
    if job_dir.file_name().and_then(|name| name.to_str()) != Some(launch.job_id) {
        return Err(TrainError::other(format!(
            "custody: {} is not the directory of job {}",
            job_dir.display(),
            launch.job_id
        )));
    }
    let judgement = launch.judgement;
    if matches!(&judgement.verdict, Verdict::Restricted(reasons) if reasons.is_empty()) {
        return Err(TrainError::other(
            "custody: a Restricted verdict must give its reasons",
        ));
    }
    std::fs::create_dir_all(job_dir).map_err(|source| io(job_dir, source))?;
    let inputs = InputsFile {
        schema: CUSTODY_INPUTS_SCHEMA_V2.to_string(),
        job_id: launch.job_id.to_string(),
        inputs: launch
            .inputs
            .values
            .iter()
            .map(|(origin, value)| InputEntry {
                origin: origin.clone(),
                value: value.clone(),
            })
            .collect(),
        leaves: judgement.leaves.clone(),
    };
    let inputs_bytes = canonical_bytes(&inputs)?;
    create_once(&job_dir.join(CUSTODY_INPUTS), &inputs_bytes)?;
    let record = CustodyRecordV2 {
        schema: CUSTODY_SCHEMA_V2.to_string(),
        judge: JUDGE_VERSION,
        resolver: RESOLVER_VERSION,
        job_id: launch.job_id.to_string(),
        tenant: launch.tenant.to_string(),
        minted_unix: launch.minted_unix,
        verdict: judgement.verdict.word(),
        reasons: judgement.verdict.reasons().to_vec(),
        base: launch.base.clone(),
        inputs_digest: sha256_hex(&inputs_bytes),
        grants: judgement.grants.clone(),
        reads: judgement.reads.clone(),
        restriction_epoch: launch.restriction_epoch,
    };
    let record_bytes = canonical_bytes(&record)?;
    create_once(&job_dir.join(CUSTODY_RECORD), &record_bytes)?;
    replace(
        &job_dir.join(blut_types::trust::TENANT_MARKER),
        launch.tenant.to_string().as_bytes(),
    )?;
    replace(
        &job_dir.join(blut_types::trust::CUSTODY_MARKER),
        CUSTODY_WORD_V2.as_bytes(),
    )?;
    Ok(CustodyReceipt {
        job_id: launch.job_id.to_string(),
        record_digest: sha256_hex(&record_bytes),
        verdict: record.verdict,
    })
}

/// The v2 record of the job in `job_dir`: `None` when it has none (a
/// legacy job). An error when it cannot be trusted: unreadable, an unknown
/// schema or field, another job's, or inputs that do not hash to its
/// `inputs_digest`.
pub fn read_record(job_dir: &Path) -> Result<Option<CustodyRecordV2>> {
    let path = job_dir.join(CUSTODY_RECORD);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(io(&path, source)),
    };
    let record = CustodyRecordV2::parse(&text)
        .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display())))?;
    if job_dir.file_name().and_then(|name| name.to_str()) != Some(record.job_id.as_str()) {
        return Err(TrainError::other(format!(
            "custody: {} records another job",
            path.display()
        )));
    }
    read_inputs(job_dir, &record)?;
    Ok(Some(record))
}

/// The inputs `record` was judged on, refused unless their bytes hash to
/// its `inputs_digest` and they are its job's.
pub fn read_inputs(job_dir: &Path, record: &CustodyRecordV2) -> Result<InputsFile> {
    let path = job_dir.join(CUSTODY_INPUTS);
    let bytes = std::fs::read(&path).map_err(|source| io(&path, source))?;
    if sha256_hex(&bytes) != record.inputs_digest {
        return Err(TrainError::other(format!(
            "custody: {} does not match its record's digest",
            path.display()
        )));
    }
    let inputs = parse_inputs(&path, &bytes)?;
    if inputs.job_id != record.job_id {
        return Err(TrainError::other(format!(
            "custody: {} holds another job's inputs",
            path.display()
        )));
    }
    Ok(inputs)
}

/// Record a runtime addition to the inputs (`custody-inputs.d/<kind>-N.json`,
/// N from 1, the first free): created once, mode 0444. Returns N.
pub fn write_runtime_inputs(
    job_dir: &Path,
    kind: RuntimeInputs,
    inputs: &LaunchInputs,
    leaves: &BTreeMap<String, LeafClass>,
) -> Result<u32> {
    let job_id = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| TrainError::other(format!("custody: {} names no job", job_dir.display())))?;
    let file = InputsFile {
        schema: CUSTODY_INPUTS_SCHEMA_V2.to_string(),
        job_id: job_id.to_string(),
        inputs: inputs
            .values
            .iter()
            .map(|(origin, value)| InputEntry {
                origin: origin.clone(),
                value: value.clone(),
            })
            .collect(),
        leaves: leaves.clone(),
    };
    let bytes = canonical_bytes(&file)?;
    let dir = job_dir.join(CUSTODY_INPUTS_DIR);
    std::fs::create_dir_all(&dir).map_err(|source| io(&dir, source))?;
    for seq in 1..=u32::MAX {
        let path = dir.join(format!("{}-{seq}.json", kind.stem()));
        match create_once(&path, &bytes) {
            Ok(()) => return Ok(seq),
            Err(TrainError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(TrainError::other("custody: no free runtime inputs number"))
}

/// Every runtime addition of the job in `job_dir`, by kind and N. A file
/// under `custody-inputs.d/` that is not one, or another job's, is an
/// error.
pub fn read_runtime_inputs(job_dir: &Path) -> Result<Vec<(RuntimeInputs, u32, InputsFile)>> {
    let dir = job_dir.join(CUSTODY_INPUTS_DIR);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(io(&dir, source)),
    };
    let job_id = job_dir.file_name().and_then(|name| name.to_str());
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| io(&dir, source))?;
        let path = entry.path();
        let name = entry.file_name();
        let parsed = name.to_str().and_then(|name| {
            let stem = name.strip_suffix(".json")?;
            let (kind, seq) = stem.rsplit_once('-')?;
            let kind = RuntimeInputs::ALL.into_iter().find(|k| k.stem() == kind)?;
            let seq: u32 = seq
                .parse()
                .ok()
                .filter(|n| *n > 0 && !seq.starts_with('0'))?;
            Some((kind, seq))
        });
        let Some((kind, seq)) = parsed else {
            return Err(TrainError::other(format!(
                "custody: {} is not a runtime inputs file",
                path.display()
            )));
        };
        let bytes = std::fs::read(&path).map_err(|source| io(&path, source))?;
        let file = parse_inputs(&path, &bytes)?;
        if Some(file.job_id.as_str()) != job_id {
            return Err(TrainError::other(format!(
                "custody: {} holds another job's inputs",
                path.display()
            )));
        }
        found.push((kind, seq, file));
    }
    found.sort_by_key(|(kind, seq, _)| (*kind, *seq));
    Ok(found)
}

/// Append `entry` to the job's custody log, one line, with `O_APPEND`.
pub fn append_log(job_dir: &Path, entry: &LogEntry) -> Result<()> {
    let path = job_dir.join(CUSTODY_LOG);
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .map_err(|source| io(&path, source))?;
    file.write_all(&line)
        .and_then(|()| file.sync_data())
        .map_err(|source| io(&path, source))
}

/// The job's custody log; empty when it has none. Any line that does not
/// parse is an error (the reader fails closed).
pub fn read_log(job_dir: &Path) -> Result<Vec<LogEntry>> {
    let path = job_dir.join(CUSTODY_LOG);
    match std::fs::read_to_string(&path) {
        Ok(text) => blut_types::trust::parse_log(&text)
            .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(io(&path, source)),
    }
}

/// The job's effective custody (§5.3) from its record and its log.
pub fn effective_in(job_dir: &Path) -> Result<blut_types::trust::VerdictWord> {
    let record = read_record(job_dir)?;
    let log = read_log(job_dir)?;
    Ok(super::effective(record.as_ref(), &log))
}

fn parse_inputs(path: &Path, bytes: &[u8]) -> Result<InputsFile> {
    let file: InputsFile = serde_json::from_slice(bytes)
        .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display())))?;
    if file.schema != CUSTODY_INPUTS_SCHEMA_V2 {
        return Err(TrainError::other(format!(
            "custody: {} has an unknown schema",
            path.display()
        )));
    }
    Ok(file)
}

/// `value` as canonical JSON: every object's keys sorted, no whitespace.
fn canonical_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    fn sort(value: serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(object) => {
                let sorted: BTreeMap<String, serde_json::Value> =
                    object.into_iter().map(|(k, v)| (k, sort(v))).collect();
                serde_json::Value::Object(sorted.into_iter().collect())
            }
            serde_json::Value::Array(values) => {
                serde_json::Value::Array(values.into_iter().map(sort).collect())
            }
            other => other,
        }
    }
    Ok(serde_json::to_vec(&sort(serde_json::to_value(value)?))?)
}

fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// Create `path` with `bytes`, refusing one already there (`O_EXCL`), mode
/// 0444. A write that fails part-way removes what it wrote.
fn create_once(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o444);
    let mut file = options.open(path).map_err(|source| io(path, source))?;
    if let Err(source) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(io(path, source));
    }
    Ok(())
}

/// Replace `path` with `bytes` atomically (a temporary file, then rename).
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes).map_err(|source| io(&tmp, source))?;
    std::fs::rename(&tmp, path).map_err(|source| io(path, source))
}

fn io(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custody::{Grant, Read, Reason, ReasonCode, StatIdentity, VerdictWord};

    const JOB: &str = "20270101-000000-000000001";

    fn judgement(verdict: Verdict) -> Judgement {
        Judgement {
            verdict,
            grants: vec![Grant::OwnJob, Grant::Root("/usr".into())],
            reads: vec![Read::Path {
                value: "/usr/share/x".into(),
                stat: Some(StatIdentity {
                    dev: 1,
                    ino: 2,
                    size: 3,
                    mtime_ns: 4,
                }),
            }],
            leaves: [
                ("/0/data".to_string(), LeafClass::Reads { reads: vec![] }),
                ("/0/lr".to_string(), LeafClass::Token),
            ]
            .into(),
        }
    }

    fn inputs() -> LaunchInputs {
        let mut inputs = LaunchInputs::default();
        inputs.push(
            Origin::RecipeArgs,
            serde_json::json!({"z": 1, "data": "/usr/share/x", "a": {"y": 2, "b": 3}}),
        );
        inputs.push(
            Origin::Env {
                name: "HOME".into(),
            },
            serde_json::json!("/home/x"),
        );
        inputs
    }

    fn launch<'a>(
        tenant: &'a Tenant,
        base: &'a LaunchBase,
        inputs: &'a LaunchInputs,
        judgement: &'a Judgement,
    ) -> Launch<'a> {
        Launch {
            job_id: JOB,
            tenant,
            base,
            inputs,
            judgement,
            restriction_epoch: 9,
            minted_unix: 1_700_000_000,
        }
    }

    /// custody.json, its inputs and the runtime files are written and read
    /// back; a digest mismatch, a second write and an unknown schema are
    /// refused.
    #[test]
    fn custody_record_round_trips() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join(JOB);
        let tenant = Tenant::parse("research/dev").unwrap();
        let base = LaunchBase {
            cwd: "/work".into(),
            env_names: vec!["HOME".into()],
            env_digest: "e".repeat(64),
            host_id: "h".into(),
            ..LaunchBase::default()
        };
        let inputs = inputs();
        let open = judgement(Verdict::Open);
        let receipt = record_launch(&dir, &launch(&tenant, &base, &inputs, &open)).unwrap();
        assert_eq!(receipt.job_id(), JOB);
        assert_eq!(receipt.verdict(), VerdictWord::Open);

        // The record reads back, with its digest and the markers.
        let record = read_record(&dir).unwrap().unwrap();
        assert_eq!(record.verdict, VerdictWord::Open);
        assert_eq!(record.tenant, "research/dev");
        assert_eq!(record.restriction_epoch, 9);
        assert_eq!(record.base, base);
        assert_eq!(record.reads, open.reads);
        let bytes = std::fs::read(dir.join(CUSTODY_RECORD)).unwrap();
        assert_eq!(receipt.record_digest(), sha256_hex(&bytes));
        let stored = read_inputs(&dir, &record).unwrap();
        assert_eq!(stored.inputs.len(), 2);
        assert_eq!(stored.inputs[0].origin, Origin::RecipeArgs);
        assert_eq!(stored.inputs[1].value, serde_json::json!("/home/x"));
        assert_eq!(stored.leaves, open.leaves);
        // Canonical: keys sorted at every depth.
        let text = std::fs::read_to_string(dir.join(CUSTODY_INPUTS)).unwrap();
        assert!(
            text.contains(r#"{"a":{"b":3,"y":2},"data":"/usr/share/x","z":1}"#),
            "{text}"
        );
        let marker = |name| std::fs::read_to_string(dir.join(name)).unwrap();
        assert_eq!(marker(blut_types::trust::TENANT_MARKER), "research/dev");
        assert_eq!(marker(blut_types::trust::CUSTODY_MARKER), CUSTODY_WORD_V2);
        #[cfg(unix)]
        for name in [CUSTODY_RECORD, CUSTODY_INPUTS] {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(dir.join(name))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o444, "{name}");
        }

        // A second write is refused, and leaves the first.
        let restricted = judgement(Verdict::Restricted(vec![Reason {
            code: ReasonCode::UnknownPath,
            origin: Some(Origin::RecipeArgs),
            pointer: "/data".into(),
        }]));
        let again = record_launch(&dir, &launch(&tenant, &base, &inputs, &restricted));
        assert!(matches!(again, Err(TrainError::Io { ref source, .. })
            if source.kind() == std::io::ErrorKind::AlreadyExists));
        assert_eq!(
            read_record(&dir).unwrap().unwrap().verdict,
            VerdictWord::Open
        );

        // Runtime inputs: numbered from 1, each created once.
        let mut spawn = LaunchInputs::default();
        spawn.push(Origin::Spawn { seq: 1 }, serde_json::json!({"lr": 0.1}));
        let leaves = BTreeMap::from([("/0/lr".to_string(), LeafClass::Text)]);
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Spawn, &spawn, &leaves).unwrap(),
            1
        );
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Spawn, &spawn, &leaves).unwrap(),
            2
        );
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Resume, &spawn, &leaves).unwrap(),
            1
        );
        let runtime = read_runtime_inputs(&dir).unwrap();
        let kinds: Vec<_> = runtime.iter().map(|(kind, seq, _)| (*kind, *seq)).collect();
        assert_eq!(
            kinds,
            [
                (RuntimeInputs::Spawn, 1),
                (RuntimeInputs::Spawn, 2),
                (RuntimeInputs::Resume, 1)
            ]
        );
        assert_eq!(runtime[0].2.inputs[0].origin, Origin::Spawn { seq: 1 });
        assert_eq!(runtime[0].2.leaves, leaves);

        // The log appends and reads back; its effective custody tightens.
        assert_eq!(effective_in(&dir).unwrap(), VerdictWord::Open);
        append_log(
            &dir,
            &LogEntry::Tightened {
                at_unix: 1,
                cause: blut_types::trust::Cause::Node { node: "3".into() },
                reasons: restricted.verdict.reasons().to_vec(),
            },
        )
        .unwrap();
        assert_eq!(read_log(&dir).unwrap().len(), 1);
        assert_eq!(effective_in(&dir).unwrap(), VerdictWord::Restricted);

        // A digest mismatch: the inputs changed after the record.
        let inputs_path = dir.join(CUSTODY_INPUTS);
        set_writable(&inputs_path);
        std::fs::write(&inputs_path, text.replace("/usr/share/x", "/usr/share/y")).unwrap();
        let error = read_record(&dir).unwrap_err().to_string();
        assert!(error.contains("digest"), "{error}");

        // An unknown schema, and a record in another job's directory.
        let other = root.path().join("20270101-000000-000000002");
        std::fs::create_dir(&other).unwrap();
        let v3 = String::from_utf8(bytes.clone())
            .unwrap()
            .replace(CUSTODY_SCHEMA_V2, "blut.custody/v3");
        std::fs::write(other.join(CUSTODY_RECORD), v3).unwrap();
        assert!(
            read_record(&other)
                .unwrap_err()
                .to_string()
                .contains("schema")
        );
        std::fs::write(other.join(CUSTODY_RECORD), &bytes).unwrap();
        assert!(
            read_record(&other)
                .unwrap_err()
                .to_string()
                .contains("another job")
        );

        // No record: a legacy job. A bad log line fails the log.
        let legacy = root.path().join("20270101-000000-000000003");
        std::fs::create_dir(&legacy).unwrap();
        assert_eq!(read_record(&legacy).unwrap(), None);
        assert_eq!(effective_in(&legacy).unwrap(), VerdictWord::Restricted);
        std::fs::write(legacy.join(CUSTODY_LOG), "{\"entry\":\"nope\"}\n").unwrap();
        assert!(read_log(&legacy).is_err());
        // A stray file under custody-inputs.d is refused.
        std::fs::write(dir.join(CUSTODY_INPUTS_DIR).join("spawn-01.json"), "{}").unwrap();
        assert!(read_runtime_inputs(&dir).is_err());
    }

    #[test]
    fn record_launch_refuses_what_it_cannot_record() {
        let root = tempfile::tempdir().unwrap();
        let tenant = Tenant::default();
        let base = LaunchBase::default();
        let inputs = inputs();
        let open = judgement(Verdict::Open);
        // A directory that is not the job's.
        let wrong = root.path().join("elsewhere");
        assert!(record_launch(&wrong, &launch(&tenant, &base, &inputs, &open)).is_err());
        assert!(!wrong.join(CUSTODY_RECORD).exists());
        // A Restricted verdict without its reasons.
        let dir = root.path().join(JOB);
        let silent = judgement(Verdict::Restricted(vec![]));
        assert!(record_launch(&dir, &launch(&tenant, &base, &inputs, &silent)).is_err());
        assert!(!dir.join(CUSTODY_INPUTS).exists());
    }

    fn set_writable(path: &Path) {
        let mut permissions = std::fs::metadata(path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        std::fs::set_permissions(path, permissions).unwrap();
    }
}
