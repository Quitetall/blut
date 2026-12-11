// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `exp-ledger.jsonl`: every experiment record, only ever appended (D1).
//!
//! It is a file of its own, beside `run-ledger.jsonl`, because binaries built
//! on older engines share that one and refuse to write to it while it holds a
//! kind they do not know. The I/O is the same ([`crate::jsonl_ledger`]).

use std::path::{Path, PathBuf};

use blut_types::experiment::ExpRecord;

use crate::error::Result;
use crate::jsonl_ledger::{JsonlLedger, JsonlRead, LedgerRecord};

impl LedgerRecord for ExpRecord {
    const KNOWN_KINDS: &'static [&'static str] = ExpRecord::KNOWN_KINDS;
}

/// Every record of the ledger, and how many lines were not records.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpLedgerRead {
    /// The records, oldest first.
    pub records: Vec<ExpRecord>,
    /// Broken lines: the record has a hole in it.
    pub malformed: usize,
    /// Lines of a kind that a later version wrote.
    pub unknown: usize,
}

impl From<JsonlRead<ExpRecord>> for ExpLedgerRead {
    fn from(read: JsonlRead<ExpRecord>) -> Self {
        Self {
            records: read.records,
            malformed: read.malformed,
            unknown: read.unknown,
        }
    }
}

/// The experiment ledger at one path.
#[derive(Debug, Clone)]
pub struct ExpLedger {
    inner: JsonlLedger<ExpRecord>,
}

impl ExpLedger {
    /// The ledger at `path`. Nothing is opened or created.
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self {
            inner: JsonlLedger::at(path),
        }
    }

    /// Where the ledger is: [`crate::paths::exp_ledger_path`].
    pub fn default_path() -> Result<PathBuf> {
        crate::paths::exp_ledger_path()
    }

    /// Its path.
    pub fn path(&self) -> &Path {
        self.inner.path()
    }

    /// Append one record under an exclusive lock. Creates the file and its
    /// directory if absent.
    pub fn append(&self, record: &ExpRecord) -> Result<()> {
        self.inner.append(record)
    }

    /// Append `record` if `validate` accepts the ledger as it is then. Both
    /// happen under one lock, so of two writers that each check for the other's
    /// record exactly one appends.
    pub fn append_checked<F>(&self, record: &ExpRecord, validate: F) -> Result<()>
    where
        F: FnOnce(&ExpLedgerRead) -> Result<()>,
    {
        self.update(|read| {
            validate(read)?;
            Ok((vec![record.clone()], ()))
        })
    }

    /// The general form of [`append_checked`](Self::append_checked): `decide`
    /// reads the ledger and returns the records to append, none or several,
    /// and what to tell the caller.
    pub fn update<F, R>(&self, decide: F) -> Result<R>
    where
        F: FnOnce(&ExpLedgerRead) -> Result<(Vec<ExpRecord>, R)>,
    {
        self.inner.update(|read| decide(&read.into()))
    }

    /// Read every record. A missing file is an empty ledger.
    pub fn read(&self) -> Result<ExpLedgerRead> {
        self.inner.read().map(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TrainError;
    use blut_types::experiment::{ModelClaimed, TrialApproved};

    fn ledger() -> (tempfile::TempDir, ExpLedger) {
        let dir = tempfile::tempdir().unwrap();
        let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
        (dir, ledger)
    }

    fn claim(by: &str) -> ExpRecord {
        ModelClaimed::new("default", "digits", 1, "digits", by).into()
    }

    /// Two processes claim one model name at the same time. Each refuses when
    /// it sees a claim, so exactly one may win, whichever comes first.
    #[cfg(any(unix, windows))]
    #[test]
    fn of_two_checked_appends_exactly_one_wins() {
        let (_dir, ledger) = ledger();
        for round in 0..20 {
            let _ = std::fs::remove_file(ledger.path());
            let barrier = std::sync::Barrier::new(2);
            let wins: usize = std::thread::scope(|scope| {
                let contend = |by: &'static str| {
                    let (ledger, barrier) = (&ledger, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        ledger.append_checked(&claim(by), |read| {
                            if read
                                .records
                                .iter()
                                .any(|r| r.kind_name() == "model_claimed")
                            {
                                return Err(TrainError::other("claimed already"));
                            }
                            Ok(())
                        })
                    })
                };
                let threads = [contend("a"), contend("b")];
                threads
                    .into_iter()
                    .map(|t| t.join().unwrap().is_ok())
                    .filter(|won| *won)
                    .count()
            });
            assert_eq!(wins, 1, "round {round}");
            assert_eq!(ledger.read().unwrap().records.len(), 1, "round {round}");
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn several_records_are_appended_in_one_step() {
        let (_dir, ledger) = ledger();
        let before = ledger
            .update(|read| {
                let approved = TrialApproved::new("default", "digits", 2, "digits.conv.s0", "me");
                Ok((vec![claim("me"), approved.into()], read.records.len()))
            })
            .unwrap();
        assert_eq!(before, 0);
        let kinds: Vec<_> = ledger
            .read()
            .unwrap()
            .records
            .iter()
            .map(ExpRecord::kind_name)
            .collect();
        assert_eq!(kinds, ["model_claimed", "trial_approved"]);
    }
}
