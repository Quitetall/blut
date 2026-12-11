// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Append-only JSONL files that several processes write: the I/O shared by the
//! run ledger ([`crate::run_ledger`]) and the experiment ledger
//! ([`crate::exp::ledger`]).
//!
//! WRITES take an exclusive advisory lock ([`crate::fslock`]) for the whole
//! append. `O_APPEND` alone is atomic only up to `PIPE_BUF` (4096 bytes), and a
//! record with a long argument list is longer. A file whose last line has no
//! newline was cut off mid-write: appending to it would join two records into
//! one unreadable line, so it is refused.
//!
//! READS are lenient and say so. A line that does not parse is skipped and
//! counted:
//!
//! - `unknown`: it is an object whose `kind` this version does not know, so a
//!   later version wrote it. Nothing is wrong with the file;
//! - `malformed`: anything else. The record has a hole in it.

use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{Result, TrainError};

/// A record of a JSONL ledger: an enum tagged by `kind`.
pub(crate) trait LedgerRecord: Serialize + DeserializeOwned {
    /// Every `kind` this version can read.
    const KNOWN_KINDS: &'static [&'static str];
}

/// What a whole ledger holds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct JsonlRead<T> {
    pub(crate) records: Vec<T>,
    /// Lines that are broken.
    pub(crate) malformed: usize,
    /// Lines of a kind this version does not know.
    pub(crate) unknown: usize,
}

impl<T> Default for JsonlRead<T> {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            malformed: 0,
            unknown: 0,
        }
    }
}

/// One JSONL ledger of `T` records.
#[derive(Debug, Clone)]
pub(crate) struct JsonlLedger<T> {
    path: PathBuf,
    record: PhantomData<fn(T) -> T>,
}

impl<T: LedgerRecord> JsonlLedger<T> {
    /// The ledger at `path`. Nothing is opened or created.
    pub(crate) fn at(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            record: PhantomData,
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Append one record. Creates the file and its directory if absent.
    ///
    /// On a platform without `flock` or `LockFileEx` this degrades to
    /// `O_APPEND`.
    pub(crate) fn append(&self, record: &T) -> Result<()> {
        let line = to_line(record)?;
        let mut file = self.open_locked()?;
        write_lines(&mut file, &line)
    }

    /// Read the ledger, let `decide` choose what to append to it, and append
    /// that, all under one lock, so no other writer comes between. With an
    /// error, or no records, nothing is written.
    ///
    /// Refused on a platform without cross-process locks: what `decide` read
    /// could be stale by the time it is acted on.
    pub(crate) fn update<R>(
        &self,
        decide: impl FnOnce(JsonlRead<T>) -> Result<(Vec<T>, R)>,
    ) -> Result<R> {
        #[cfg(not(any(unix, windows)))]
        {
            let _ = decide;
            Err(TrainError::other(
                "checked ledger append requires cross-process locking unavailable on this platform",
            ))
        }

        #[cfg(any(unix, windows))]
        {
            let mut file = self.open_locked()?;
            file.seek(SeekFrom::Start(0))
                .map_err(|e| TrainError::other(format!("seek ledger: {e}")))?;
            let (records, result) = decide(read_records(BufReader::new(&mut *file))?)?;
            let lines = records.iter().map(to_line).collect::<Result<String>>()?;
            write_lines(&mut file, &lines)?;
            Ok(result)
        }
    }

    /// Read every record. A missing file is an empty ledger: the normal state
    /// before the first write.
    pub(crate) fn read(&self) -> Result<JsonlRead<T>> {
        let file = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(JsonlRead::default()),
            Err(e) => {
                return Err(TrainError::other(format!(
                    "open ledger {}: {e}",
                    self.path.display()
                )));
            }
        };
        read_records(BufReader::new(file))
    }

    /// Open (creating) and lock the file, and check that its last line is
    /// whole.
    fn open_locked(&self) -> Result<crate::fslock::Guard> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                TrainError::other(format!("create ledger dir {}: {e}", parent.display()))
            })?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| TrainError::other(format!("open ledger {}: {e}", self.path.display())))?;
        let mut file = crate::fslock::lock_exclusive(file)
            .map_err(|error| TrainError::other(format!("lock ledger: {error}")))?;
        reject_unterminated_tail(&mut *file)?;
        Ok(file)
    }
}

/// `record` as one line, newline included.
fn to_line<T: Serialize>(record: &T) -> Result<String> {
    let mut line = serde_json::to_string(record)
        .map_err(|e| TrainError::other(format!("serialize ledger record: {e}")))?;
    line.push('\n');
    Ok(line)
}

fn write_lines(file: &mut crate::fslock::Guard, lines: &str) -> Result<()> {
    file.write_all(lines.as_bytes())
        .map_err(|e| TrainError::other(format!("append to ledger: {e}")))?;
    file.flush()
        .map_err(|e| TrainError::other(format!("flush ledger: {e}")))
}

fn reject_unterminated_tail(file: &mut (impl Read + Seek)) -> Result<()> {
    let len = file
        .seek(SeekFrom::End(0))
        .map_err(|e| TrainError::other(format!("seek ledger end: {e}")))?;
    if len == 0 {
        return Ok(());
    }

    file.seek(SeekFrom::End(-1))
        .map_err(|e| TrainError::other(format!("seek ledger tail: {e}")))?;
    let mut tail = [0_u8; 1];
    file.read_exact(&mut tail)
        .map_err(|e| TrainError::other(format!("read ledger tail: {e}")))?;
    if tail[0] != b'\n' {
        return Err(TrainError::other(
            "ledger has an unterminated final line; refusing append",
        ));
    }
    Ok(())
}

fn read_records<T: LedgerRecord>(reader: impl BufRead) -> Result<JsonlRead<T>> {
    let mut out = JsonlRead::default();
    for line in reader.lines() {
        let line = line.map_err(|e| TrainError::other(format!("read ledger line: {e}")))?;
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<T>(&line) {
            Ok(record) => out.records.push(record),
            Err(_) if is_unknown_kind(&line, T::KNOWN_KINDS) => out.unknown += 1,
            Err(_) => out.malformed += 1,
        }
    }
    Ok(out)
}

/// Whether `line`, which is no known record, is a whole one of another kind.
fn is_unknown_kind(line: &str, known: &[&str]) -> bool {
    serde_json::from_str::<serde_json::Value>(line)
        .ok()
        .and_then(|value| {
            value
                .get("kind")?
                .as_str()
                .map(|kind| !known.contains(&kind))
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum Toy {
        Added { n: u32 },
        Closed,
    }

    impl LedgerRecord for Toy {
        const KNOWN_KINDS: &'static [&'static str] = &["added", "closed"];
    }

    fn toy() -> (tempfile::TempDir, JsonlLedger<Toy>) {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonlLedger::at(dir.path().join("sub").join("toy.jsonl"));
        (dir, ledger)
    }

    #[test]
    fn a_missing_file_is_empty_and_the_first_append_creates_it() {
        let (_dir, ledger) = toy();
        assert_eq!(ledger.read().unwrap(), JsonlRead::default());
        assert!(!ledger.path().exists(), "reading creates nothing");
        ledger.append(&Toy::Added { n: 1 }).unwrap();
        assert_eq!(ledger.read().unwrap().records, [Toy::Added { n: 1 }]);
    }

    #[test]
    fn a_later_version_s_kind_is_not_a_broken_line() {
        let (_dir, ledger) = toy();
        ledger.append(&Toy::Closed).unwrap();
        let mut text = std::fs::read_to_string(ledger.path()).unwrap();
        text.push_str("{\"kind\":\"from_the_future\",\"n\":1}\n"); // unknown
        text.push_str("{\"kind\":\"added\"}\n"); // known kind, no `n`
        text.push_str("{\"kind\":7}\n"); // not a string
        text.push_str("{\"n\":1}\n"); // no kind
        text.push_str("[1]\n"); // not an object
        text.push_str("{\"kind\":\"from_the\n"); // cut off
        text.push_str("\n"); // blank lines are nothing
        std::fs::write(ledger.path(), text).unwrap();
        let read = ledger.read().unwrap();
        assert_eq!(
            (read.records.len(), read.unknown, read.malformed),
            (1, 1, 5)
        );
    }

    #[test]
    fn an_unterminated_tail_refuses_every_append() {
        let (_dir, ledger) = toy();
        ledger.append(&Toy::Closed).unwrap();
        let mut bytes = std::fs::read(ledger.path()).unwrap();
        bytes.pop();
        std::fs::write(ledger.path(), &bytes).unwrap();
        for result in [
            ledger.append(&Toy::Closed),
            ledger.update(|_| Ok((vec![Toy::Closed], ()))),
        ] {
            let error = result.expect_err("refused").to_string();
            assert!(error.contains("unterminated final line"), "{error}");
        }
        assert_eq!(std::fs::read(ledger.path()).unwrap(), bytes);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn update_appends_what_was_decided_or_nothing() {
        let (_dir, ledger) = toy();
        ledger.append(&Toy::Added { n: 1 }).unwrap();
        let count = ledger
            .update(|read| {
                let n = read.records.len() as u32;
                Ok((vec![Toy::Added { n: n + 1 }, Toy::Closed], n))
            })
            .unwrap();
        assert_eq!(count, 1);
        let before = std::fs::read(ledger.path()).unwrap();
        assert_eq!(ledger.read().unwrap().records.len(), 3);

        ledger.update(|_| Ok((Vec::new(), ()))).unwrap();
        ledger
            .update(|_| Err::<(Vec<Toy>, ()), _>(TrainError::other("no")))
            .expect_err("the decision is refused");
        assert_eq!(std::fs::read(ledger.path()).unwrap(), before);
    }
}
