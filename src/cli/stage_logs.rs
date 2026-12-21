// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut logs` shows of a job's stages: the stdout and stderr logs each
//! command writes under `<job>/logs/<idx>-<stage>/attempt-<n>/`, the latest
//! attempt of each stage.
//!
//! - Printed raw when one log has output; with more than one, each is headed
//!   `==> <idx>-<stage> <stream> (attempt <n>) <==`, as `tail` heads files.
//! - `--stage` picks stages by node index, `<idx>-<stage>`, stage name, the
//!   node's label or its node id (from the job's `plan.json`).
//! - `--tail N` keeps each log's last N lines.
//! - `--json` prints one object per line (JSON Lines):
//!   `{"schema": "blut.log-line/v1", "node_idx", "stage", "attempt", "stream", "line"}`.
//! - `--follow` prints what the logs gain until the job ends.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result, anyhow};

use crate::jobs::{self, JobState};

/// How often `--follow` reads the logs again.
const FOLLOW_POLL: Duration = Duration::from_millis(250);

/// One log of one stage's latest attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StageLog {
    pub(super) node_idx: u32,
    pub(super) stage: String,
    pub(super) attempt: u32,
    /// `stdout` or `stderr`.
    pub(super) stream: &'static str,
    pub(super) path: PathBuf,
}

impl StageLog {
    /// `<idx>-<stage>`, the name of the stage's log directory.
    fn dir_name(&self) -> String {
        format!("{}-{}", self.node_idx, self.stage)
    }

    fn header(&self) -> String {
        format!(
            "==> {} {} (attempt {}) <==\n",
            self.dir_name(),
            self.stream,
            self.attempt
        )
    }
}

/// `<idx>-<stage>` → its parts.
fn parse_stage_dir(name: &str) -> Option<(u32, String)> {
    let (idx, stage) = name.split_once('-')?;
    let idx = idx.parse().ok()?;
    (!stage.is_empty()).then(|| (idx, stage.to_string()))
}

/// The newest `attempt-<n>` directory under `dir`.
fn latest_attempt(dir: &Path) -> Option<u32> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            entry.file_type().ok()?.is_dir().then_some(())?;
            entry
                .file_name()
                .to_str()?
                .strip_prefix("attempt-")?
                .parse::<u32>()
                .ok()
        })
        .max()
}

/// The logs of every stage's latest attempt in `job_dir`, by node index,
/// stdout before stderr. A job whose stages wrote no logs has none.
pub(super) fn stage_logs(job_dir: &Path) -> Result<Vec<StageLog>> {
    let logs_dir = job_dir.join("logs");
    let entries = match std::fs::read_dir(&logs_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", logs_dir.display())),
    };
    let mut stages = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", logs_dir.display()))?;
        let Some((node_idx, stage)) = entry.file_name().to_str().and_then(parse_stage_dir) else {
            continue;
        };
        let Some(attempt) = latest_attempt(&entry.path()) else {
            continue;
        };
        stages.push((node_idx, stage, attempt, entry.path()));
    }
    stages.sort();
    let mut logs = Vec::new();
    for (node_idx, stage, attempt, dir) in stages {
        for stream in ["stdout", "stderr"] {
            let path = dir
                .join(format!("attempt-{attempt}"))
                .join(format!("{stream}.log"));
            if path.is_file() {
                logs.push(StageLog {
                    node_idx,
                    stage: stage.clone(),
                    attempt,
                    stream,
                    path,
                });
            }
        }
    }
    Ok(logs)
}

/// Each node's label and node id from the job's `plan.json`, by index.
fn node_names(job_dir: &Path) -> BTreeMap<u32, Vec<String>> {
    let mut names: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(job_dir.join("plan.json")) else {
        return names;
    };
    let Ok(graph) = serde_json::from_str::<serde_json::Value>(&text) else {
        return names;
    };
    for node in graph["nodes"].as_array().into_iter().flatten() {
        let Some(idx) = node["idx"].as_u64().and_then(|i| u32::try_from(i).ok()) else {
            continue;
        };
        let entry = names.entry(idx).or_default();
        if let Some(label) = node["label"].as_str() {
            entry.push(label.to_string());
        }
        let node_id = node["args_summary"]
            .as_str()
            .into_iter()
            .flat_map(str::split_whitespace)
            .find_map(|word| word.strip_prefix("node_id="));
        if let Some(node_id) = node_id {
            entry.push(node_id.to_string());
        }
    }
    names
}

/// Whether `wanted` names the stage of `log`.
fn names_stage(log: &StageLog, wanted: &str, names: &BTreeMap<u32, Vec<String>>) -> bool {
    wanted == log.stage
        || wanted == log.dir_name()
        || wanted.parse::<u32>().is_ok_and(|idx| idx == log.node_idx)
        || names
            .get(&log.node_idx)
            .is_some_and(|names| names.iter().any(|name| name == wanted))
}

/// The logs of the stages `wanted` names, or all of them.
pub(super) fn select(job_dir: &Path, logs: Vec<StageLog>, wanted: Option<&str>) -> Vec<StageLog> {
    let Some(wanted) = wanted else {
        return logs;
    };
    let names = node_names(job_dir);
    logs.into_iter()
        .filter(|log| names_stage(log, wanted, &names))
        .collect()
}

/// The error for a `--stage` that names none of the job's logged stages.
pub(super) fn no_such_stage(id: &str, wanted: &str, all: &[StageLog]) -> anyhow::Error {
    let mut stages: Vec<String> = all.iter().map(StageLog::dir_name).collect();
    stages.dedup();
    if stages.is_empty() {
        anyhow!("--stage {wanted}: no stage of {id} has written a log yet")
    } else {
        anyhow!(
            "--stage {wanted}: no stage of {id} by that name; its logged stages are {}",
            stages.join(", ")
        )
    }
}

/// The last `tail` lines of `bytes` (all of them when `tail` is 0).
fn tail_lines(bytes: &[u8], tail: usize) -> &[u8] {
    if tail == 0 {
        return bytes;
    }
    // A final newline ends the last line; it does not start another.
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    let mut seen = 0;
    for (at, byte) in body.iter().enumerate().rev() {
        if *byte == b'\n' {
            seen += 1;
            if seen == tail {
                return &bytes[at + 1..];
            }
        }
    }
    bytes
}

/// The schema of one `blut logs --stage --json` line.
pub(super) const LOG_LINE_SCHEMA: &str = "blut.log-line/v1";

/// `--json`: one object per line of `bytes`, from `log`.
fn json_lines(log: &StageLog, bytes: &[u8], out: &mut Vec<u8>) {
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    if body.is_empty() && bytes.is_empty() {
        return;
    }
    for line in body.split(|b| *b == b'\n') {
        let line = String::from_utf8_lossy(line.strip_suffix(b"\r").unwrap_or(line));
        let object = serde_json::json!({
            "schema": LOG_LINE_SCHEMA,
            "node_idx": log.node_idx,
            "stage": log.stage,
            "attempt": log.attempt,
            "stream": log.stream,
            "line": line,
        });
        out.extend_from_slice(object.to_string().as_bytes());
        out.push(b'\n');
    }
}

/// What `blut logs` prints of `logs`: see the module docs. `None` when every
/// log is empty.
pub(super) fn render(logs: &[StageLog], tail: usize, json: bool) -> Result<Option<Vec<u8>>> {
    let mut bodies = Vec::new();
    for log in logs {
        let bytes =
            std::fs::read(&log.path).with_context(|| format!("read {}", log.path.display()))?;
        if !bytes.is_empty() {
            bodies.push((log, bytes));
        }
    }
    if bodies.is_empty() {
        return Ok(None);
    }
    let headed = bodies.len() > 1;
    let mut out = Vec::new();
    for (i, (log, bytes)) in bodies.iter().enumerate() {
        let shown = tail_lines(bytes, tail);
        if json {
            json_lines(log, shown, &mut out);
            continue;
        }
        if headed {
            if i > 0 {
                out.push(b'\n');
            }
            out.extend_from_slice(log.header().as_bytes());
        }
        out.extend_from_slice(shown);
        if headed && !shown.ends_with(b"\n") {
            out.push(b'\n');
        }
    }
    Ok(Some(out))
}

/// Write `bytes` to stdout. A reader that went away (`| head`) ends the
/// output, not with an error.
fn write_stdout(bytes: &[u8]) -> Result<bool> {
    let mut out = std::io::stdout().lock();
    match out.write_all(bytes).and_then(|()| out.flush()) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(e).context("write to stdout"),
    }
}

/// Print `logs`, or say there is nothing to print. `Ok(false)` when there
/// was nothing.
pub(super) fn print(logs: &[StageLog], tail: usize, json: bool) -> Result<bool> {
    match render(logs, tail, json)? {
        Some(bytes) => {
            write_stdout(&bytes)?;
            Ok(true)
        }
        None => Ok(false),
    }
}

/// Whether nothing drives job `id` any more: its state is final, or no live
/// process drives it.
fn job_ended(id: &str) -> bool {
    let final_state = matches!(
        jobs::read_state(id),
        Ok(JobState::Done | JobState::Failed | JobState::Cancelled)
    );
    final_state || jobs::live_driver(id).is_none()
}

/// One file `--follow` reads: how far it has been printed, and (`--json`)
/// the start of a line not yet ended.
#[derive(Default)]
struct Followed {
    offset: u64,
    partial: Vec<u8>,
}

/// The bytes `path` gained past `offset`.
fn read_from(path: &Path, offset: u64) -> Result<Vec<u8>> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len <= offset {
        return Ok(Vec::new());
    }
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("seek {}", path.display()))?;
    let mut buf = Vec::new();
    file.take(len - offset)
        .read_to_end(&mut buf)
        .with_context(|| format!("read {}", path.display()))?;
    Ok(buf)
}

/// `blut logs --follow`: print what the selected logs hold, then what they
/// gain, until the job ends. A new attempt of a stage is followed from its
/// start. `tail` applies to what the logs hold when it starts.
pub(super) async fn follow(
    id: &str,
    job_dir: &Path,
    wanted: Option<&str>,
    tail: usize,
    json: bool,
) -> Result<()> {
    let mut files: BTreeMap<PathBuf, Followed> = BTreeMap::new();
    let mut last_printed: Option<PathBuf> = None;
    // Whether the text printed so far ends a line (true before any).
    let mut at_line_start = true;
    let mut first_pass = true;
    let mut any_matched = false;
    loop {
        // Read the state before the logs: output written before the job
        // ended is then always read once more after it is seen to end.
        let ended = job_ended(id);
        let all = stage_logs(job_dir)?;
        let logs = select(job_dir, all.clone(), wanted);
        any_matched |= !logs.is_empty();
        let mut gains = Vec::new();
        for log in &logs {
            let state = files.entry(log.path.clone()).or_default();
            let mut gained = read_from(&log.path, state.offset)?;
            state.offset += gained.len() as u64;
            if first_pass && tail > 0 {
                gained = tail_lines(&gained, tail).to_vec();
            }
            gains.push((log, gained));
        }
        // Headed once more than one log has had output, as `render` heads.
        let headed = files.values().filter(|f| f.offset > 0).count() > 1;
        let mut out = Vec::new();
        for (log, gained) in gains {
            if json {
                let state = files.entry(log.path.clone()).or_default();
                let mut pending = std::mem::take(&mut state.partial);
                pending.extend_from_slice(&gained);
                let complete = match pending.iter().rposition(|b| *b == b'\n') {
                    _ if ended => pending.len(),
                    Some(at) => at + 1,
                    None => 0,
                };
                state.partial = pending.split_off(complete);
                json_lines(log, &pending, &mut out);
                continue;
            }
            if gained.is_empty() {
                continue;
            }
            if headed && last_printed.as_deref() != Some(log.path.as_path()) {
                if !at_line_start {
                    out.push(b'\n');
                }
                if last_printed.is_some() {
                    out.push(b'\n');
                }
                out.extend_from_slice(log.header().as_bytes());
            }
            out.extend_from_slice(&gained);
            at_line_start = gained.ends_with(b"\n");
            last_printed = Some(log.path.clone());
        }
        if !out.is_empty() && !write_stdout(&out)? {
            return Ok(());
        }
        first_pass = false;
        if ended {
            if let Some(wanted) = wanted
                && !any_matched
            {
                return Err(no_such_stage(id, wanted, &all));
            }
            return Ok(());
        }
        tokio::time::sleep(FOLLOW_POLL).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A job directory with `logs/<dir>/attempt-<n>/<stream>.log` files.
    fn job(files: &[(&str, u32, &str, &[u8])]) -> tempfile::TempDir {
        let td = tempfile::tempdir().unwrap();
        for (dir, attempt, stream, body) in files {
            let at = td
                .path()
                .join("logs")
                .join(dir)
                .join(format!("attempt-{attempt}"));
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join(format!("{stream}.log")), body).unwrap();
        }
        td
    }

    fn rendered(logs: &[StageLog], tail: usize, json: bool) -> String {
        String::from_utf8(render(logs, tail, json).unwrap().unwrap()).unwrap()
    }

    /// One log with output prints raw: `blut logs` of `blut run -- echo hi`
    /// is `hi`.
    #[test]
    fn one_log_prints_raw() {
        let td = job(&[
            ("0-command", 1, "stdout", b"hi\n"),
            ("0-command", 1, "stderr", b""),
        ]);
        let logs = stage_logs(td.path()).unwrap();
        assert_eq!(logs.len(), 2);
        assert_eq!(rendered(&logs, 0, false), "hi\n");
    }

    /// Several logs with output are headed; stages run in index order, the
    /// latest attempt only, stdout first.
    #[test]
    fn several_logs_are_headed_in_order_from_the_latest_attempt() {
        let td = job(&[
            ("10-b", 1, "stdout", b"ten\n"),
            ("2-a", 1, "stdout", b"old attempt\n"),
            ("2-a", 2, "stdout", b"two"),
            ("2-a", 2, "stderr", b"warn\n"),
            ("junk", 1, "stdout", b"not a stage\n"),
        ]);
        let logs = stage_logs(td.path()).unwrap();
        assert_eq!(
            rendered(&logs, 0, false),
            "==> 2-a stdout (attempt 2) <==\ntwo\n\n\
             ==> 2-a stderr (attempt 2) <==\nwarn\n\n\
             ==> 10-b stdout (attempt 1) <==\nten\n"
        );
    }

    #[test]
    fn nothing_written_renders_nothing() {
        let td = job(&[("0-command", 1, "stdout", b"")]);
        assert!(
            render(&stage_logs(td.path()).unwrap(), 0, false)
                .unwrap()
                .is_none()
        );
        let none = tempfile::tempdir().unwrap();
        assert!(stage_logs(none.path()).unwrap().is_empty());
    }

    #[test]
    fn tail_keeps_the_last_lines_of_each_log() {
        assert_eq!(tail_lines(b"a\nb\nc\n", 2), b"b\nc\n");
        assert_eq!(tail_lines(b"a\nb\nc", 2), b"b\nc");
        assert_eq!(tail_lines(b"a\nb\n", 5), b"a\nb\n");
        assert_eq!(tail_lines(b"a\nb\n", 0), b"a\nb\n");
        let td = job(&[("0-command", 1, "stdout", b"1\n2\n3\n")]);
        assert_eq!(rendered(&stage_logs(td.path()).unwrap(), 1, false), "3\n");
    }

    #[test]
    fn json_is_one_object_per_line() {
        let td = job(&[
            ("0-command", 1, "stdout", b"hi\nthere"),
            ("0-command", 1, "stderr", b"oops\r\n"),
        ]);
        let lines: Vec<serde_json::Value> = rendered(&stage_logs(td.path()).unwrap(), 0, true)
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(
            lines,
            vec![
                serde_json::json!({"schema": "blut.log-line/v1", "node_idx": 0, "stage": "command", "attempt": 1, "stream": "stdout", "line": "hi"}),
                serde_json::json!({"schema": "blut.log-line/v1", "node_idx": 0, "stage": "command", "attempt": 1, "stream": "stdout", "line": "there"}),
                serde_json::json!({"schema": "blut.log-line/v1", "node_idx": 0, "stage": "command", "attempt": 1, "stream": "stderr", "line": "oops"}),
            ]
        );
    }

    /// `--stage` takes the index, the directory name, the stage name, the
    /// node's label and its node id.
    #[test]
    fn stage_is_picked_by_index_name_label_or_node_id() {
        let td = job(&[
            ("0-command", 1, "stdout", b"first\n"),
            ("1-command", 1, "stdout", b"second\n"),
            ("2-train", 1, "stdout", b"third\n"),
        ]);
        std::fs::write(
            td.path().join("plan.json"),
            r#"{"name":"p","nodes":[
                {"idx":0,"stage_name":"command","args_summary":"cwd=/w node_id=prep","label":"make data"},
                {"idx":1,"stage_name":"command","args_summary":"cwd=/w node_id=eval"},
                {"idx":2,"stage_name":"train","args_summary":""}],"edges":[]}"#,
        )
        .unwrap();
        let all = stage_logs(td.path()).unwrap();
        let picked = |wanted: &str| {
            select(td.path(), all.clone(), Some(wanted))
                .iter()
                .map(StageLog::dir_name)
                .collect::<Vec<_>>()
        };
        assert_eq!(picked("1"), ["1-command"]);
        assert_eq!(picked("2-train"), ["2-train"]);
        assert_eq!(picked("train"), ["2-train"]);
        assert_eq!(picked("command"), ["0-command", "1-command"]);
        assert_eq!(picked("make data"), ["0-command"]);
        assert_eq!(picked("eval"), ["1-command"]);
        assert!(picked("nope").is_empty());
        let error = no_such_stage("J", "nope", &all).to_string();
        assert!(error.contains("0-command, 1-command, 2-train"), "{error}");
    }
}
