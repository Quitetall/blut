// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the allow predicate and the sweep ask the lineage index
//! (docs/EXPORT_BOUNDARY.md §5.6, §6, §9): the custody mirror of each job,
//! the reads and grants it records, which jobs computed a hash, and which
//! hashes the index knows by a prefix.
//!
//! The mirror tables are written by `crate::custody::schema::mirror` alone;
//! this file only reads them, apart from [`LineageDb::set_custody_effective`],
//! which the sweep uses to revoke a job whose directory is gone. It also
//! keeps `custody_inputs`: the strings of each job's custody inputs and the
//! reads of its runtime additions, which ingest mirrors so the sweep's name
//! rule and the predicate still read them once the directory is pruned
//! (§9).

use super::*;

/// One job's row of `custody_records`: its v2 record as the index mirrors it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CustodyRow {
    pub(crate) schema: String,
    pub(crate) judge: u32,
    pub(crate) verdict: crate::custody::VerdictWord,
    pub(crate) effective: crate::custody::VerdictWord,
    pub(crate) tenant: String,
    pub(crate) record_digest: String,
    pub(crate) inputs_digest: String,
}

/// A verdict as the mirror spells it; any other word is Restricted.
fn word(text: &str) -> crate::custody::VerdictWord {
    match text {
        "open" => crate::custody::VerdictWord::Open,
        _ => crate::custody::VerdictWord::Restricted,
    }
}

impl LineageDb {
    /// Mirror an Open v2 record that reads and is granted nothing for
    /// `job`, in the tenant its run row names (`default` without one), and
    /// its empty custody inputs, as ingest mirrors a job before its
    /// directory is pruned, for a job whose directory is not on this host:
    /// how a fixture stands up a job the allowlist opens (§6.2). A job
    /// whose directory is here is judged by the record in it instead.
    #[doc(hidden)]
    pub fn mirror_open_custody(&self, job: &str) -> Result<()> {
        let tenant = match self.get_run(job)? {
            Some(run) if !run.tenant.is_empty() => run.tenant,
            _ => "default".to_string(),
        };
        let record = crate::custody::CustodyRecordV2 {
            schema: crate::custody::CUSTODY_SCHEMA_V2.into(),
            judge: crate::custody::JUDGE_VERSION,
            resolver: crate::custody::RESOLVER_VERSION,
            job_id: job.into(),
            tenant,
            minted_unix: 0,
            verdict: crate::custody::VerdictWord::Open,
            reasons: Vec::new(),
            base: Default::default(),
            inputs_digest: "0".repeat(64),
            grants: Vec::new(),
            reads: Vec::new(),
            restriction_epoch: 0,
        };
        let digest =
            faster_hex::hex_string(&<sha2::Sha256 as sha2::Digest>::digest(job.as_bytes()));
        self.mirror_custody(&record, &digest, crate::custody::VerdictWord::Open)?;
        self.mirror_custody_inputs(job, &[], &[], &Default::default())
    }

    /// Write an Open v2 record that reads and is granted nothing into the
    /// job directory `job_dir` (named for its job), in the tenant its run
    /// row names, and mirror it and its empty custody inputs here, as
    /// ingest mirrors them: how a fixture stands up a job, with its
    /// directory, that the allowlist opens (§6.2). Without the inputs, the
    /// sweep could not check a job it finds no directory for (an id not
    /// shaped as a job id) and would revoke it when a record is withheld.
    #[doc(hidden)]
    pub fn record_open_custody(&self, job_dir: &Path) -> Result<()> {
        let job = job_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| TrainError::other("a job directory is named for its job"))?;
        let tenant = match self.get_run(job)? {
            Some(run) if !run.tenant.is_empty() => run.tenant,
            _ => "default".to_string(),
        };
        let tenant = crate::tenant::Tenant::parse(&tenant)
            .ok_or_else(|| TrainError::other(format!("tenant {tenant} does not parse")))?;
        let judgement = crate::custody::Judgement {
            verdict: crate::custody::Verdict::Open,
            grants: Vec::new(),
            reads: Vec::new(),
            leaves: Default::default(),
        };
        crate::custody::record::record_launch(
            job_dir,
            &crate::custody::record::Launch {
                job_id: job,
                tenant: &tenant,
                base: &Default::default(),
                inputs: &Default::default(),
                judgement: &judgement,
                restriction_epoch: 0,
                minted_unix: 0,
            },
            self,
        )?;
        self.mirror_custody_inputs(job, &[], &[], &Default::default())
    }

    /// Mirror the custody inputs of the job directory `job_dir` (whose
    /// record this index mirrors), as ingest mirrors them before the
    /// directory is pruned (§9): how a fixture stands up a job its launch
    /// judged whose directory is not on this host. Without them the sweep's
    /// name rule cannot check the job, and revokes it when a record is
    /// withheld.
    #[doc(hidden)]
    pub fn mirror_custody_inputs_of(&self, job_dir: &Path) -> Result<()> {
        let record = crate::custody::record::read_record(job_dir)?
            .ok_or_else(|| TrainError::other("the job directory holds no custody record"))?;
        let texts = crate::custody::sweep::input_strings(job_dir)?;
        let reads = crate::custody::sweep::runtime_reads(job_dir)?;
        let env = crate::custody::sweep::env_names(job_dir)?;
        self.mirror_custody_inputs(&record.job_id, &texts, &reads, &env)
    }

    /// Whether the index carries the custody tables: one an older binary
    /// wrote, opened read-only, does not, and then holds no record.
    fn custody_tables_present(&self) -> Result<bool> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'
                 AND name IN ('custody_records', 'custody_reads', 'custody_grants')",
                [],
                |r| r.get::<_, i64>(0),
            )
            .map(|n| n == 3)
            .map_err(|e| TrainError::other(format!("look up custody tables: {e}")))
    }

    /// The mirror of `job_id`'s custody record; `None` when the index holds
    /// none.
    pub(crate) fn custody_row(&self, job_id: &str) -> Result<Option<CustodyRow>> {
        if !self.custody_tables_present()? {
            return Ok(None);
        }
        self.conn
            .prepare_cached(
                "SELECT schema, judge, verdict, effective, tenant, record_digest, inputs_digest
                 FROM custody_records WHERE job_id = ?1",
            )
            .and_then(|mut stmt| {
                stmt.query_row(params![job_id], |r| {
                    Ok(CustodyRow {
                        schema: r.get(0)?,
                        judge: u32::try_from(r.get::<_, i64>(1)?).unwrap_or(0),
                        verdict: word(&r.get::<_, String>(2)?),
                        effective: word(&r.get::<_, String>(3)?),
                        tenant: r.get(4)?,
                        record_digest: r.get(5)?,
                        inputs_digest: r.get(6)?,
                    })
                })
                .optional()
            })
            .map_err(|e| TrainError::other(format!("custody record of {job_id}: {e}")))
    }

    /// Every job the custody mirror holds, with its effective custody.
    pub(crate) fn custody_jobs(&self) -> Result<Vec<(String, crate::custody::VerdictWord)>> {
        if !self.custody_tables_present()? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached("SELECT job_id, effective FROM custody_records ORDER BY job_id")
            .map_err(|e| TrainError::other(format!("custody jobs: {e}")))?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, word(&r.get::<_, String>(1)?)))
            })
            .map_err(|e| TrainError::other(format!("custody jobs: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("custody jobs: {e}")))
    }

    /// The `(kind, value)` rows of `table` (`custody_reads` or
    /// `custody_grants`) for `job_id`, sorted.
    fn custody_pairs(&self, table: &str, job_id: &str) -> Result<Vec<(String, String)>> {
        if !self.custody_tables_present()? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached(&format!(
                "SELECT kind, value FROM {table} WHERE job_id = ?1 ORDER BY kind, value"
            ))
            .map_err(|e| TrainError::other(format!("{table} of {job_id}: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| Ok((r.get(0)?, r.get(1)?)))
            .map_err(|e| TrainError::other(format!("{table} of {job_id}: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("{table} of {job_id}: {e}")))
    }

    /// The reads the mirror records for `job_id`, as `(kind, value)`: a
    /// write target's value is its ancestor joined with the rest.
    pub(crate) fn custody_reads_of(&self, job_id: &str) -> Result<Vec<(String, String)>> {
        self.custody_pairs("custody_reads", job_id)
    }

    /// The grants the mirror records for `job_id`, as `(kind, value)`.
    pub(crate) fn custody_grants_of(&self, job_id: &str) -> Result<Vec<(String, String)>> {
        self.custody_pairs("custody_grants", job_id)
    }

    /// The jobs whose effective custody the mirror holds Open and that read
    /// a path at, inside or around `path` (a prefix query over the path and
    /// write reads, compared at component boundaries).
    pub(crate) fn open_jobs_reading_near(&self, path: &str) -> Result<Vec<String>> {
        if !self.custody_tables_present()? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT r.job_id FROM custody_reads r
                 JOIN custody_records c ON c.job_id = r.job_id
                 WHERE c.effective = 'open' AND r.kind IN ('path', 'write') AND (
                   r.value = ?1
                   OR substr(r.value, 1, length(?1) + 1) = ?1 || '/'
                   OR substr(?1, 1, length(r.value) + 1) = r.value || '/'
                   OR r.value = '/' OR ?1 = '/')
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("jobs reading near: {e}")))?;
        let rows = stmt
            .query_map(params![path], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("jobs reading near: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("jobs reading near: {e}")))
    }

    /// The jobs whose effective custody the mirror holds Open and that
    /// record a grant or a read of `kind` (`custody_grants` kinds: `record`,
    /// `sha256`, `root`, `url`, `job`, `hash`; read kinds: `record`, `run`,
    /// `hash`, `model`, `url`) with `value`.
    pub(crate) fn open_jobs_naming(&self, kind: &str, value: &str) -> Result<Vec<String>> {
        if !self.custody_tables_present()? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT job_id FROM custody_grants WHERE kind = ?1 AND value = ?2
                 UNION
                 SELECT job_id FROM custody_reads WHERE kind = ?1 AND value = ?2",
            )
            .map_err(|e| TrainError::other(format!("jobs naming {kind}: {e}")))?;
        let rows = stmt
            .query_map(params![kind, value], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("jobs naming {kind}: {e}")))?;
        let jobs = rows
            .collect::<rusqlite::Result<Vec<String>>>()
            .map_err(|e| TrainError::other(format!("jobs naming {kind}: {e}")))?;
        let mut open = Vec::new();
        for job in jobs {
            if self
                .custody_row(&job)?
                .is_some_and(|row| row.effective == crate::custody::VerdictWord::Open)
            {
                open.push(job);
            }
        }
        open.sort();
        Ok(open)
    }

    /// Whether any mirrored record reads or is granted a registry record by
    /// id: with no registry, nothing could judge it (D6).
    pub(crate) fn custody_names_a_record(&self) -> Result<bool> {
        if !self.custody_tables_present()? {
            return Ok(false);
        }
        self.conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM custody_reads WHERE kind = 'record')
                     OR EXISTS(SELECT 1 FROM custody_grants WHERE kind IN ('record', 'sha256'))",
                [],
                |r| r.get(0),
            )
            .map_err(|e| TrainError::other(format!("custody names a record: {e}")))
    }

    /// Set the mirror's effective custody of `job_id` (the sweep revokes a
    /// job so, and a job whose directory is gone only so). A job set
    /// Restricted that the mirror held Open is left pending in the same
    /// transaction, until a sweep has re-judged what rests on it
    /// ([`custody_pending`](Self::custody_pending)): a crash before the
    /// sweep reaches its dependents leaves them for the next one.
    pub(crate) fn set_custody_effective(
        &self,
        job_id: &str,
        effective: crate::custody::VerdictWord,
    ) -> Result<()> {
        let text = match effective {
            crate::custody::VerdictWord::Open => "open",
            crate::custody::VerdictWord::Restricted => "restricted",
        };
        let fail = |e: rusqlite::Error| TrainError::other(format!("set custody of {job_id}: {e}"));
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )
        .map_err(fail)?;
        crate::custody::schema::leave_pending(&tx, job_id, effective)?;
        tx.execute(
            "UPDATE custody_records SET effective = ?2 WHERE job_id = ?1",
            params![job_id, text],
        )
        .map_err(fail)?;
        tx.commit().map_err(fail)
    }

    /// The jobs left pending (§9): each one the mirror stopped holding
    /// Open whose dependents no sweep has re-judged since. Sorted. None
    /// in an index without the table.
    pub(crate) fn custody_pending(&self) -> Result<Vec<String>> {
        let fail = |e: rusqlite::Error| TrainError::other(format!("pending custody: {e}"));
        let present: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table'
                 AND name = 'custody_pending')",
                [],
                |r| r.get(0),
            )
            .map_err(fail)?;
        if !present {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached("SELECT job_id FROM custody_pending ORDER BY 1")
            .map_err(fail)?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(fail)?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(fail)
    }

    /// Clear the jobs in `jobs` from the pending set: a sweep has re-judged
    /// what rests on each.
    pub(crate) fn settle_custody_pending(&self, jobs: &[String]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let fail = |e: rusqlite::Error| TrainError::other(format!("settle pending custody: {e}"));
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )
        .map_err(fail)?;
        for job in jobs {
            tx.execute(
                "DELETE FROM custody_pending WHERE job_id = ?1",
                params![job],
            )
            .map_err(fail)?;
        }
        tx.commit().map_err(fail)
    }

    /// The jobs that computed `hash` (docs/EXPORT_BOUNDARY.md §6.3): an
    /// artifact row that was not a cache hit (`reused = 0`), or an edge
    /// that wrote it. A cache hit reused bytes another job computed, so it
    /// never makes them content-open; [`producers_of`](Self::producers_of)
    /// counts it as a producer for the name rule. Sorted.
    pub(crate) fn computing_producers_of(&self, hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT job_id FROM artifacts WHERE content_hash = ?1 AND reused = 0
                 UNION
                 SELECT job_id FROM lineage_edges WHERE output_hash = ?1
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("computing producers: {e}")))?;
        let rows = stmt
            .query_map(params![hash.to_ascii_lowercase()], |r| {
                r.get::<_, String>(0)
            })
            .map_err(|e| TrainError::other(format!("computing producers: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("computing producers: {e}")))
    }

    /// Every hash the index names that starts with the lowercase hex
    /// `prefix`: artifacts, edge outputs and edge inputs. Sorted, distinct.
    pub(crate) fn hashes_known_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Vec::new());
        }
        let prefix = prefix.to_ascii_lowercase();
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT content_hash FROM artifacts
                 WHERE content_hash >= ?1 AND content_hash < ?1 || 'g'
                 UNION
                 SELECT output_hash FROM lineage_edges
                 WHERE output_hash >= ?1 AND output_hash < ?1 || 'g'
                 UNION
                 SELECT input_hash FROM lineage_edges
                 WHERE input_hash >= ?1 AND input_hash < ?1 || 'g'
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("known hashes: {e}")))?;
        let rows = stmt
            .query_map(params![prefix], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("known hashes: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("known hashes: {e}")))
    }

    /// Every content hash the index holds an artifact row of, for `blut
    /// export audit`. Sorted, distinct.
    pub(crate) fn artifact_hashes(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT DISTINCT content_hash FROM artifacts ORDER BY 1")
            .map_err(|e| TrainError::other(format!("artifact hashes: {e}")))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("artifact hashes: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("artifact hashes: {e}")))
    }
}

impl LineageDb {
    /// The content hashes of the artifacts `job_id` wrote or served, for
    /// the output rule of an attested legacy job. Sorted, distinct.
    pub(crate) fn artifact_hashes_of(&self, job_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT content_hash FROM artifacts WHERE job_id = ?1 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("artifacts of {job_id}: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("artifacts of {job_id}: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("artifacts of {job_id}: {e}")))
    }
}

impl LineageDb {
    /// When `content_hash` was first produced here: the earliest
    /// `produced_unix` of its artifact rows. `None` when it has none, or
    /// when any row does not record it.
    pub(crate) fn first_produced(&self, content_hash: &str) -> Result<Option<i64>> {
        self.conn
            .prepare_cached(
                "SELECT CASE WHEN COUNT(*) = COUNT(produced_unix) THEN MIN(produced_unix) END
                 FROM artifacts WHERE content_hash = ?1",
            )
            .and_then(|mut stmt| {
                stmt.query_row(params![content_hash.to_ascii_lowercase()], |r| {
                    r.get::<_, Option<i64>>(0)
                })
            })
            .map_err(|e| TrainError::other(format!("first produced: {e}")))
    }

    /// Mirror the custody inputs of `job_id` (module docs): `texts`, every
    /// string its launch and runtime inputs hold, and `reads`, the reads
    /// its runtime additions name, each at its `<file><leaf>/reads/<i>`.
    /// Mirroring again replaces them. A job whose directory is pruned and
    /// whose inputs were never mirrored cannot be checked by the sweep's
    /// name rule, and is revoked when a record is withheld (§9).
    pub(crate) fn mirror_custody_inputs(
        &self,
        job_id: &str,
        texts: &[String],
        reads: &[(String, crate::custody::Read)],
        env: &crate::custody::sweep::EnvNames,
    ) -> Result<()> {
        let fail =
            |e: rusqlite::Error| TrainError::other(format!("mirror inputs of {job_id}: {e}"));
        self.conn.execute_batch(CUSTODY_INPUTS).map_err(fail)?;
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )
        .map_err(fail)?;
        tx.execute(
            "INSERT OR REPLACE INTO custody_inputs (job_id, texts, reads) VALUES (?1, ?2, ?3)",
            params![
                job_id,
                serde_json::to_string(texts)?,
                serde_json::to_string(reads)?
            ],
        )
        .map_err(fail)?;
        tx.execute(
            "INSERT OR REPLACE INTO custody_env (job_id, env) VALUES (?1, ?2)",
            params![job_id, serde_json::to_string(env)?],
        )
        .map_err(fail)?;
        tx.commit().map_err(fail)
    }

    /// What ingest or the prune mirrored of `job_id`'s stage environment:
    /// its names and those whose values were judged (§6.2 item 7). `None`
    /// when none was mirrored (an older binary mirrored the inputs alone).
    pub(crate) fn custody_env(
        &self,
        job_id: &str,
    ) -> Result<Option<crate::custody::sweep::EnvNames>> {
        let fail = |e: rusqlite::Error| TrainError::other(format!("environment of {job_id}: {e}"));
        let present: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table'
                 AND name = 'custody_env')",
                [],
                |r| r.get(0),
            )
            .map_err(fail)?;
        if !present {
            return Ok(None);
        }
        let row: Option<String> = self
            .conn
            .query_row(
                "SELECT env FROM custody_env WHERE job_id = ?1",
                params![job_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(fail)?;
        row.map(|env| serde_json::from_str(&env).map_err(TrainError::from))
            .transpose()
    }

    /// The mirrored custody inputs of `job_id`: its strings and its runtime
    /// reads; `None` when none were mirrored.
    fn custody_inputs(&self, job_id: &str) -> Result<Option<MirroredInputs>> {
        let fail = |e: rusqlite::Error| TrainError::other(format!("inputs of {job_id}: {e}"));
        let present: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table'
                 AND name = 'custody_inputs')",
                [],
                |r| r.get(0),
            )
            .map_err(fail)?;
        if !present {
            return Ok(None);
        }
        let row: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT texts, reads FROM custody_inputs WHERE job_id = ?1",
                params![job_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(fail)?;
        row.map(|(texts, reads)| Ok((serde_json::from_str(&texts)?, serde_json::from_str(&reads)?)))
            .transpose()
    }

    /// The strings of `job_id`'s custody inputs, as ingest mirrored them;
    /// `None` when it mirrored none.
    pub(crate) fn custody_input_texts(&self, job_id: &str) -> Result<Option<Vec<String>>> {
        Ok(self.custody_inputs(job_id)?.map(|(texts, _)| texts))
    }

    /// The reads of `job_id`'s runtime additions, as ingest mirrored them;
    /// `None` when it mirrored none.
    pub(crate) fn custody_runtime_reads(
        &self,
        job_id: &str,
    ) -> Result<Option<Vec<(String, crate::custody::Read)>>> {
        Ok(self.custody_inputs(job_id)?.map(|(_, reads)| reads))
    }

    /// The jobs whose effective custody the mirror holds Open and whose
    /// lineage edges read `hash` (§6.2 item 6). Sorted.
    pub(crate) fn open_jobs_consuming(&self, hash: &str) -> Result<Vec<String>> {
        if !self.custody_tables_present()? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT e.job_id FROM lineage_edges e
                 JOIN custody_records c ON c.job_id = e.job_id
                 WHERE e.input_hash = ?1 AND c.effective = 'open' ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("jobs consuming {hash}: {e}")))?;
        let rows = stmt
            .query_map(params![hash.to_ascii_lowercase()], |r| {
                r.get::<_, String>(0)
            })
            .map_err(|e| TrainError::other(format!("jobs consuming {hash}: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("jobs consuming {hash}: {e}")))
    }

    /// The hashes `job_id` produced: its artifacts and the outputs of its
    /// lineage edges. Sorted, distinct.
    pub(crate) fn outputs_of(&self, job_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT lower(content_hash) FROM artifacts WHERE job_id = ?1
                 UNION
                 SELECT lower(output_hash) FROM lineage_edges WHERE job_id = ?1
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("outputs of {job_id}: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("outputs of {job_id}: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("outputs of {job_id}: {e}")))
    }
}

/// A job's mirrored custody inputs: its strings, and its runtime reads at
/// their pointers.
type MirroredInputs = (Vec<String>, Vec<(String, crate::custody::Read)>);

/// The custody inputs mirror (module docs). Created by its writer; a
/// reader finds none until then.
const CUSTODY_INPUTS: &str = "
CREATE TABLE IF NOT EXISTS custody_inputs (
    job_id TEXT PRIMARY KEY,
    texts  TEXT NOT NULL,
    reads  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS custody_env (
    job_id TEXT PRIMARY KEY,
    env    TEXT NOT NULL
);
";
