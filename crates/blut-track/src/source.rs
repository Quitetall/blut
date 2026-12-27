// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the sidecar reads: files the engine already writes.
//!
//! - `run-ledger.jsonl`: `run_started` and `run_ended`, through private serde
//!   structs that ignore fields they do not know (never `deny_unknown_fields`:
//!   a newer engine adds optional fields);
//! - `exp-ledger.jsonl`: `tracker_linked`;
//! - `<job>/track/metrics.jsonl` and `<job>/track/params.jsonl`, from a byte
//!   offset, whole lines only.
//!
//! Paths follow the engine's `blut::paths` rules, so a sidecar run with the
//! engine's environment reads the engine's files.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{BufRead as _, Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

use blut_types::experiment::{TrackHints, TrackerLinked};
use blut_types::track::TrackLine;
use serde::Deserialize;
use serde_json::Value;

/// Where the engine's files are.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    /// `run-ledger.jsonl`.
    pub run_ledger: PathBuf,
    /// `exp-ledger.jsonl`.
    pub exp_ledger: PathBuf,
    /// The jobs directory: `<jobs>/<job id>/track/…`.
    pub jobs_dir: PathBuf,
    /// The data directory, which holds both ledgers and the sweep's
    /// `custody-validated.json`.
    pub data_dir: PathBuf,
}

/// `new`, unless it is absent and the pre-0.4 `legacy` exists (the engine's
/// `blut::paths::store_default` rule).
fn new_or_legacy(new: PathBuf, legacy: PathBuf) -> PathBuf {
    let exists = |p: &std::path::Path| std::fs::symlink_metadata(p).is_ok();
    if !exists(&new) && exists(&legacy) {
        legacy
    } else {
        new
    }
}

impl Paths {
    /// The engine's rule: `$BLUT_TRAIN_DATA_DIR` (else
    /// `<data_local>/blut/train-data`) holds both ledgers; jobs are under
    /// `$BLUT_TRAIN_JOBS_DIR`, else `$BLUT_TRAIN_DATA_DIR/train-jobs`, else
    /// `<data_local>/blut/train-jobs`. Each default is the pre-0.4
    /// `<data_local>/lamu/...` one instead while only that exists. Each
    /// `BLUT_*` name falls back to its pre-0.4 `LAMU_*` name when unset or
    /// empty.
    pub fn from_env(
        env: &dyn Fn(&str) -> Option<OsString>,
        data_local: Option<PathBuf>,
    ) -> Result<Self, String> {
        let renamed = |name: &str| {
            let own = env(name);
            if own.as_ref().is_some_and(|v| !v.is_empty()) {
                return own;
            }
            env(&name.replacen("BLUT_", "LAMU_", 1)).or(own)
        };
        let data = match renamed("BLUT_TRAIN_DATA_DIR") {
            Some(dir) => PathBuf::from(dir),
            None => {
                let base = data_local
                    .clone()
                    .ok_or("no data directory: set $BLUT_TRAIN_DATA_DIR")?;
                new_or_legacy(base.join("blut/train-data"), base.join("lamu/train-data"))
            }
        };
        let jobs = match renamed("BLUT_TRAIN_JOBS_DIR") {
            Some(dir) => PathBuf::from(dir),
            None => match renamed("BLUT_TRAIN_DATA_DIR").filter(|d| !d.is_empty()) {
                Some(root) => PathBuf::from(root).join("train-jobs"),
                None => {
                    let base = data_local.ok_or("no jobs directory: set $BLUT_TRAIN_JOBS_DIR")?;
                    new_or_legacy(base.join("blut/train-jobs"), base.join("lamu/train-jobs"))
                }
            },
        };
        Ok(Self {
            run_ledger: data.join("run-ledger.jsonl"),
            exp_ledger: data.join("exp-ledger.jsonl"),
            jobs_dir: jobs,
            data_dir: data,
        })
    }

    /// The track directory of job `job_id`.
    pub fn track_dir(&self, job_id: &str) -> PathBuf {
        self.jobs_dir.join(job_id).join("track")
    }
}

// ── the run ledger ──────────────────────────────────────────────────

#[derive(Deserialize)]
struct Kind {
    kind: String,
}

#[derive(Deserialize)]
struct IdentityLine {
    #[serde(default)]
    blut_job_id: String,
}

#[derive(Deserialize)]
struct RunStartedLine {
    run_uid: String,
    #[serde(default)]
    recipe: String,
    #[serde(default)]
    intent: Option<String>,
    started_unix: i64,
    #[serde(default)]
    tenant: Option<String>,
    #[serde(default)]
    experiment: Option<String>,
    #[serde(default)]
    seed: Option<i64>,
    identity: IdentityLine,
    #[serde(default)]
    arm: Option<String>,
    #[serde(default)]
    trial: Option<String>,
    #[serde(default)]
    parent_run_uid: Option<String>,
    #[serde(default)]
    attempt: Option<u32>,
    #[serde(default)]
    track: Option<TrackHints>,
}

#[derive(Deserialize)]
struct RunEndedLine {
    run_uid: String,
    ended_unix: i64,
    outcome: String,
}

/// One attempt's start.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    /// Its `run_uid`: the job id, then `<job>~a<n>`.
    pub run_uid: String,
    /// 1 for the first attempt.
    pub attempt: u32,
    /// When it started.
    pub started_unix: i64,
    /// How it ended: the run ledger's outcome and when, once it has.
    pub ended: Option<(String, i64)>,
}

/// A run: its first attempt and the ones that continue it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// `parent_run_uid`, else `run_uid`: the job id (D12).
    pub root_run_uid: String,
    /// The job directory's name.
    pub job_id: String,
    /// As written; empty is the `default` tenant.
    pub tenant: String,
    /// The recipe.
    pub recipe: String,
    /// The intent, when recorded.
    pub intent: Option<String>,
    /// The experiment, arm, trial and seed, when it belongs to one.
    pub experiment: Option<String>,
    /// The arm.
    pub arm: Option<String>,
    /// The trial.
    pub trial: Option<String>,
    /// The seed.
    pub seed: Option<i64>,
    /// Where a mirror files it, from the latest attempt that says.
    pub track: TrackHints,
    /// The attempts, in ledger order.
    pub attempts: Vec<Attempt>,
}

impl Run {
    /// When the first attempt started.
    pub fn started_unix(&self) -> i64 {
        self.attempts.first().map_or(0, |a| a.started_unix)
    }

    /// The latest attempt.
    pub fn latest(&self) -> &Attempt {
        self.attempts.last().expect("a run has an attempt")
    }

    /// Whether its latest attempt has ended.
    pub fn ended(&self) -> bool {
        self.latest().ended.is_some()
    }
}

/// What the run ledger holds, by root run.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct RunLedgerRead {
    /// The runs, by root run uid.
    pub runs: BTreeMap<String, Run>,
    /// Lines that do not read.
    pub malformed: usize,
}

/// Fold `run-ledger.jsonl`. A missing file is an empty ledger; a line that
/// does not read is counted and skipped.
pub fn read_run_ledger(path: &Path) -> Result<RunLedgerRead, String> {
    let text = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(RunLedgerRead::default()),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    let mut read = RunLedgerRead::default();
    let mut root_of: BTreeMap<String, String> = BTreeMap::new();
    for line in text.split(|b| *b == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let Ok(kind) = serde_json::from_slice::<Kind>(line) else {
            read.malformed += 1;
            continue;
        };
        match kind.kind.as_str() {
            "run_started" => {
                let Ok(s) = serde_json::from_slice::<RunStartedLine>(line) else {
                    read.malformed += 1;
                    continue;
                };
                let root = s
                    .parent_run_uid
                    .clone()
                    .filter(|p| !p.is_empty())
                    .unwrap_or_else(|| s.run_uid.clone());
                root_of.insert(s.run_uid.clone(), root.clone());
                let attempt = Attempt {
                    run_uid: s.run_uid.clone(),
                    attempt: s.attempt.unwrap_or(1),
                    started_unix: s.started_unix,
                    ended: None,
                };
                match read.runs.get_mut(&root) {
                    Some(run) => {
                        if let Some(track) = s.track {
                            run.track = track;
                        }
                        if !run.attempts.iter().any(|a| a.run_uid == s.run_uid) {
                            run.attempts.push(attempt);
                        }
                    }
                    None => {
                        let job_id = if s.identity.blut_job_id.is_empty() {
                            root.clone()
                        } else {
                            s.identity.blut_job_id
                        };
                        read.runs.insert(
                            root.clone(),
                            Run {
                                root_run_uid: root,
                                job_id,
                                tenant: s.tenant.unwrap_or_default(),
                                recipe: s.recipe,
                                intent: s.intent,
                                experiment: s.experiment,
                                arm: s.arm,
                                trial: s.trial,
                                seed: s.seed,
                                track: s.track.unwrap_or_default(),
                                attempts: vec![attempt],
                            },
                        );
                    }
                }
            }
            "run_ended" => {
                let Ok(e) = serde_json::from_slice::<RunEndedLine>(line) else {
                    read.malformed += 1;
                    continue;
                };
                let Some(root) = root_of.get(&e.run_uid) else {
                    continue;
                };
                if let Some(attempt) = read
                    .runs
                    .get_mut(root)
                    .and_then(|run| run.attempts.iter_mut().find(|a| a.run_uid == e.run_uid))
                {
                    attempt.ended = Some((e.outcome, e.ended_unix));
                }
            }
            _ => {}
        }
    }
    Ok(read)
}

// ── the experiment ledger ───────────────────────────────────────────

/// The `tracker_linked` lines of `exp-ledger.jsonl`, oldest first. Other
/// kinds and lines that do not read are skipped.
pub fn read_links(path: &Path) -> Result<Vec<TrackerLinked>, String> {
    let text = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    Ok(text
        .split(|b| *b == b'\n')
        .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
        .filter(|v| v.get("kind").and_then(Value::as_str) == Some("tracker_linked"))
        .filter_map(|v| serde_json::from_value::<TrackerLinked>(v).ok())
        .collect())
}

/// The external id `links` give (tenant, root run, sink), if any. The first
/// link counts: `blut exp link` refuses a second one.
pub fn linked_id<'a>(
    links: &'a [TrackerLinked],
    tenant: &str,
    root: &str,
    sink: &str,
) -> Option<&'a TrackerLinked> {
    let tenant = canonical_tenant(tenant);
    links
        .iter()
        .find(|l| l.tenant == tenant && l.root_run_uid == root && l.sink == sink)
}

/// The tenant as `blut exp link` records it: empty is `default`.
pub fn canonical_tenant(tenant: &str) -> String {
    if tenant.trim().is_empty() {
        "default".into()
    } else {
        tenant.to_string()
    }
}

// ── the track files ─────────────────────────────────────────────────

/// One whole line of a track file.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TrackItem {
    /// The record, or `None` for a line that does not read.
    pub line: Option<TrackLine>,
    /// The byte offset just past this line: the cursor once it is delivered.
    pub end: u64,
}

/// Up to `max` whole lines of `path` from byte `offset`. A missing file is
/// empty; a last line without its newline is left for the next read.
pub fn read_track(path: &Path, offset: u64, max: usize) -> Result<Vec<TrackItem>, String> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("open {}: {e}", path.display())),
    };
    let len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    if offset >= len {
        return Ok(Vec::new());
    }
    let mut reader = std::io::BufReader::new(file);
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek {}: {e}", path.display()))?;
    let mut items = Vec::new();
    let mut pos = offset;
    let mut buf = Vec::new();
    while items.len() < max {
        buf.clear();
        let n = reader
            .by_ref()
            .take(64 << 20)
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 || buf.last() != Some(&b'\n') {
            break;
        }
        pos += n as u64;
        let body = &buf[..buf.len() - 1];
        let line = if body.iter().all(u8::is_ascii_whitespace) {
            None
        } else {
            serde_json::from_slice::<TrackLine>(body).ok()
        };
        items.push(TrackItem { line, end: pos });
    }
    Ok(items)
}

/// The size of `path`, 0 when it is missing.
pub fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn write(path: &Path, text: &str) {
        std::fs::File::create(path)
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
    }

    #[test]
    fn attempts_fold_under_their_root_and_unknown_fields_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run-ledger.jsonl");
        write(
            &path,
            concat!(
                r#"{"kind":"run_started","schema":"x","run_uid":"J","recipe":"r","intent":"probe","started_unix":5,"tenant":"research","identity":{"blut_job_id":"J"},"track":{"project":"p"},"future":1}"#,
                "\n",
                r#"{"kind":"run_ended","schema":"x","run_uid":"J","ended_unix":9,"duration_secs":4,"outcome":"failed","tier":"draft","identity":{"blut_job_id":"J"}}"#,
                "\n",
                "not json\n",
                r#"{"kind":"run_started","schema":"x","run_uid":"J~a2","recipe":"r","intent":"probe","started_unix":10,"identity":{"blut_job_id":"J"},"parent_run_uid":"J","attempt":2}"#,
                "\n",
                r#"{"kind":"promoted","run_uid":"J"}"#,
                "\n",
            ),
        );
        let read = read_run_ledger(&path).unwrap();
        assert_eq!(read.malformed, 1);
        let run = &read.runs["J"];
        assert_eq!(run.attempts.len(), 2);
        assert_eq!(run.latest().run_uid, "J~a2");
        assert_eq!(run.latest().attempt, 2);
        assert!(!run.ended());
        assert_eq!(run.attempts[0].ended, Some(("failed".into(), 9)));
        assert_eq!(run.track.project.as_deref(), Some("p"));
        assert_eq!(run.tenant, "research");
        assert_eq!(run.job_id, "J");
    }

    #[test]
    fn track_reads_whole_lines_from_an_offset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metrics.jsonl");
        let a = r#"{"kind":"metric","v":1,"seq":1,"at_ms":1,"node_idx":0,"stage":"s","source":"metric","values":{"loss":1.0}}"#;
        write(&path, &format!("{a}\ngarbage\n{a}"));
        let items = read_track(&path, 0, 100).unwrap();
        assert_eq!(items.len(), 2, "the torn last line waits");
        assert!(items[0].line.is_some());
        assert!(items[1].line.is_none());
        let rest = read_track(&path, items[1].end, 100).unwrap();
        assert!(rest.is_empty());
        assert_eq!(read_track(&path, 0, 1).unwrap().len(), 1);
        assert!(
            read_track(&dir.path().join("none"), 0, 9)
                .unwrap()
                .is_empty()
        );
    }
}
