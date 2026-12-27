// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The allow predicate (docs/EXPORT_BOUNDARY.md §6): an allowlist. A job is
//! allowed when its launch wrote a v2 custody record whose effective custody
//! is Open, its tenant sources agree on one open tenant, every grant behind
//! its verdict still holds against the stores as they are now, its recorded
//! reads stay clean, and its edge inputs are content-open (§6.2). A hash is
//! content-open through a computing producer that is allowed, or, with no
//! producer, an allowed record or open model of its bytes; name-open when
//! every producer is allowed too (§6.3). A dataset record is allowed when
//! the registry, its location and the artifacts holding its bytes all allow
//! it (§6.4).
//!
//! Nothing here reads arguments for what a run read: that is the record its
//! launch wrote. The name rule (§6.2 item 8) only searches the strings its
//! launch judged (its custody inputs) for the names of records withheld
//! now. What no authority knows is withheld. Each judgement is memoized on
//! the boundary; one met again while it is still being judged is a cycle,
//! which withholds.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::snapshot::canonical;
use super::{ExportBoundary, HashVerdict, Withholding, refused, safe_job_component};
use crate::custody::{CustodyRecordV2, Grant, LogEntry, Read, ReasonCode, VerdictWord};
use crate::datasets_db::DatasetRecord;
use crate::error::Result;
use crate::lineage_db::custody::CustodyRow;
use crate::tenant::Tenant;

/// Whether a bare tenant label may leave the box: empty (the flat default
/// namespace), or one that parses, is canonical and is not restricted. A
/// non-canonical or unparseable label is restricted (fail closed).
pub(crate) fn tenant_label_internal(label: &str) -> bool {
    if label.is_empty() {
        return true;
    }
    match Tenant::parse(label) {
        Some(tenant) => tenant.to_string() == label && !tenant.is_restricted(),
        None => false,
    }
}

/// `hash` as the boundary keys it: trimmed, without a `sha256:` prefix
/// (experiment and model records spell content ids so), lowercase.
pub(crate) fn normal_hash(hash: &str) -> String {
    let hash = hash.trim();
    let bare = match hash.get(..7) {
        Some(prefix) if prefix.eq_ignore_ascii_case("sha256:") => &hash[7..],
        _ => hash,
    };
    bare.to_ascii_lowercase()
}

/// Whether a job id was minted before tenant markers were required: the
/// sidecars' rule ([`blut_types::trust::minted_before_marker_cutover`]).
pub(crate) fn minted_before_cutover(job: &str) -> bool {
    blut_types::trust::minted_before_marker_cutover(job)
}

/// One reason, at a JSON pointer into the job's `custody.json`.
pub(super) fn why(
    code: ReasonCode,
    pointer: impl Into<String>,
    detail: impl Into<String>,
) -> Withholding {
    Withholding {
        code,
        pointer: pointer.into(),
        detail: detail.into(),
    }
}

/// The reason to answer with of `reasons`: the first that no owner act
/// loosens (a restriction), else the first. Bytes that are a clinical
/// record and also unknown are withheld for the restriction (AL-G4).
pub(super) fn most_severe(reasons: &[Withholding]) -> Option<&Withholding> {
    reasons
        .iter()
        .find(|reason| !reason.code.loosenable())
        .or_else(|| reasons.first())
}

/// `path` as spelled, then canonical when that differs: the forms the
/// predicate judges a read by.
fn path_forms(path: &Path) -> Vec<PathBuf> {
    let canonical_path = canonical(path);
    let mut forms = vec![path.to_path_buf()];
    if canonical_path != path {
        forms.push(canonical_path);
    }
    forms
}

/// Whether `value` is an environment value's URL as the record keeps it:
/// `sha256:<hex>` of its text (§5.2), which no prefix can match again.
fn hidden_url(value: &str) -> bool {
    value
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// A tenant label as the records spell the flat namespace: empty is
/// `default`.
fn label(tenant: &str) -> String {
    if tenant.is_empty() {
        "default".to_string()
    } else {
        tenant.to_string()
    }
}

/// What the predicate holds of one job's custody.
enum Custody {
    /// The v2 record in the job directory, its log, and whether the index
    /// mirror holds it revoked.
    Dir {
        record: Box<CustodyRecordV2>,
        log: Vec<LogEntry>,
        dir: PathBuf,
        revoked: bool,
    },
    /// The index mirror only: the job directory is pruned.
    Mirror(CustodyRow),
    /// No v2 record: a legacy job, and its directory's log.
    Legacy { log: Vec<LogEntry> },
}

/// The two judgements of one hash (§6.3): why it is not content-open, and
/// why, beyond that, it may not be named. Both empty: name-open.
#[derive(Clone, Debug, Default)]
pub(super) struct HashJudgement {
    pub(super) content: Vec<Withholding>,
    pub(super) name: Vec<Withholding>,
}

/// The judgement of one registry record (§6.4): why it is withheld. Whether
/// its withholding covers every path inside it is
/// [`ExportBoundary::record_covers`]: an open directory withheld only for
/// the restricted records it holds does not, so an open file beside them
/// stays open (X26).
#[derive(Clone, Debug, Default)]
pub(super) struct RecordJudgement {
    pub(super) reasons: Vec<Withholding>,
}

impl ExportBoundary<'_> {
    // ------------------------------------------------------------------
    // Jobs (§6.2)
    // ------------------------------------------------------------------

    /// Why the job `job` is withheld, memoized; empty when it is allowed.
    pub(crate) fn job_reasons(&self, job: &str) -> Result<Rc<Vec<Withholding>>> {
        if let Some(reasons) = self.memo().borrow().jobs.get(job) {
            return Ok(Rc::clone(reasons));
        }
        if !self
            .memo()
            .borrow_mut()
            .jobs_in_progress
            .insert(job.to_string())
        {
            return Ok(Rc::new(vec![why(
                ReasonCode::WithheldJob,
                "",
                "it depends on itself (a cycle)",
            )]));
        }
        let computed = self.compute_job(job);
        let mut memo = self.memo().borrow_mut();
        memo.jobs_in_progress.remove(job);
        let reasons = Rc::new(computed?);
        memo.jobs.insert(job.to_string(), Rc::clone(&reasons));
        Ok(reasons)
    }

    /// Whether the job `job` is allowed (§6.2).
    pub(crate) fn job_allowed(&self, job: &str) -> Result<bool> {
        Ok(self.job_reasons(job)?.is_empty())
    }

    /// The tenant of the job `job` when it is allowed: the one its records
    /// agree on.
    pub(crate) fn allowed_job_tenant(&self, job: &str) -> Result<Option<String>> {
        if !self.job_allowed(job)? {
            return Ok(None);
        }
        let custody = self.custody_of(job)?;
        Ok(match custody {
            Ok(Custody::Dir { record, .. }) => Some(record.tenant.clone()),
            Ok(Custody::Mirror(row)) => Some(row.tenant),
            Ok(Custody::Legacy { .. }) => self
                .lineage
                .get_run(job)
                .map_err(refused)?
                .map(|run| label(&run.tenant)),
            Err(_) => None,
        })
    }

    /// The reasons `blut node-exec` kept when this host refused, or
    /// withheld the output of, the node another host sent into the job
    /// directory of `job` (`crate::ssh::refusal`): `None` when it holds no
    /// such record. The pointers are into the record's `args` (`env:NAME`
    /// for an environment value the node is handed). Such a
    /// directory is always withheld; a record that cannot be read is a
    /// `store` reason.
    fn node_exec_refusal(&self, job: &str) -> Option<Vec<Withholding>> {
        use crate::ssh::refusal::{Refusal, Refused};
        let dir = self.job_dir(job)?;
        let refusal = match Refusal::read_in(&dir)? {
            Ok(refusal) => refusal,
            Err(error) => {
                tracing::debug!("node-exec refusal of {job}: {error}");
                return Some(vec![why(
                    ReasonCode::Store,
                    "",
                    "its node-exec refusal record cannot be read",
                )]);
            }
        };
        let what = match refusal.refused {
            Refused::Node => "refused to run",
            Refused::Output => "withheld the output of",
        };
        let detail = format!(
            "node-exec on this host {what} node {} ({}) of job {}, sent from another host",
            refusal.node_idx, refusal.stage, refusal.job_id
        );
        let mut out: Vec<Withholding> = refusal
            .reasons
            .iter()
            .map(|reason| {
                // A leaf of the args, or of an environment value the node
                // is handed by name, or the whole node.
                let pointer = match &reason.origin {
                    Some(crate::custody::Origin::Env { name }) => {
                        format!("env:{name}{}", reason.pointer)
                    }
                    Some(_) => format!("/args{}", reason.pointer),
                    None => reason.pointer.clone(),
                };
                why(reason.code, pointer, detail.clone())
            })
            .collect();
        if out.is_empty() {
            out.push(why(ReasonCode::WithheldJob, "", detail));
        }
        Some(out)
    }

    /// The job directory of `job`, when the id can name one and it exists.
    pub(super) fn job_dir(&self, job: &str) -> Option<PathBuf> {
        let dir = self.jobs_dir.join(job);
        (safe_job_component(job) && dir.is_dir()).then_some(dir)
    }

    /// The custody record the stores hold for `job`, or why none can be
    /// trusted.
    fn custody_of(&self, job: &str) -> Result<std::result::Result<Custody, Withholding>> {
        let row = self.lineage.custody_row(job).map_err(refused)?;
        let Some(dir) = self.job_dir(job) else {
            return Ok(match row {
                Some(row) => Ok(Custody::Mirror(row)),
                None if self.lineage.get_run(job).map_err(refused)?.is_some() => {
                    Ok(Custody::Legacy { log: Vec::new() })
                }
                None => Err(why(ReasonCode::UnknownJob, "", "no store knows this job")),
            });
        };
        let log = match crate::custody::record::read_log(&dir) {
            Ok(log) => log,
            Err(error) => {
                tracing::debug!("custody log of {job}: {error}");
                return Ok(Err(why(
                    ReasonCode::Store,
                    "",
                    "its custody log does not parse",
                )));
            }
        };
        match crate::custody::record::read_record(&dir) {
            Err(error) => {
                tracing::debug!("custody record of {job}: {error}");
                Ok(Err(why(
                    ReasonCode::Store,
                    "",
                    "its custody record cannot be trusted",
                )))
            }
            Ok(None) if row.is_some() => Ok(Err(why(
                ReasonCode::Store,
                "",
                "the index mirrors a custody record its directory does not hold",
            ))),
            Ok(None) => Ok(Ok(Custody::Legacy { log })),
            Ok(Some(record)) => {
                let path = dir.join(crate::custody::CUSTODY_RECORD);
                let bytes = std::fs::read(&path).map_err(refused)?;
                let digest =
                    faster_hex::hex_string(&<sha2::Sha256 as sha2::Digest>::digest(&bytes));
                if row.as_ref().is_some_and(|row| row.record_digest != digest) {
                    return Ok(Err(why(
                        ReasonCode::Store,
                        "",
                        "its custody record and the index mirror differ",
                    )));
                }
                let revoked = row
                    .as_ref()
                    .is_some_and(|row| row.effective != VerdictWord::Open);
                Ok(Ok(Custody::Dir {
                    record: Box::new(record),
                    log,
                    dir,
                    revoked,
                }))
            }
        }
    }

    fn compute_job(&self, job: &str) -> Result<Vec<Withholding>> {
        if !safe_job_component(job) {
            return Ok(vec![why(ReasonCode::UnknownJob, "", "not a job id")]);
        }
        if let Some(refused) = self.node_exec_refusal(job) {
            return Ok(refused);
        }
        let custody = match self.custody_of(job)? {
            Ok(custody) => custody,
            Err(reason) => return Ok(vec![reason]),
        };
        let run = self.lineage.get_run(job).map_err(refused)?;
        let mut out = Vec::new();
        match &custody {
            Custody::Legacy { log } => {
                // G4, X23: no v2 record is no custody; only the owner's
                // attestation opens it (§12).
                if crate::custody::effective(None, log) != VerdictWord::Open {
                    out.push(why(
                        ReasonCode::Unjudgeable,
                        "",
                        "a legacy job: its launch wrote no v2 custody record \
                         (`blut export attest` may open it)",
                    ));
                    return Ok(out);
                }
                self.tenant_rule(job, None, run.as_ref(), &mut out)?;
                self.inputs_rule(job, &mut out)?;
                self.outputs_rule(job, &mut out)?;
            }
            Custody::Dir {
                record,
                log,
                dir,
                revoked,
            } => {
                self.args_rule(dir, record, run.as_ref(), &mut out)?;
                if crate::custody::effective(Some(record), log) != VerdictWord::Open {
                    effective_reasons(record, log, &mut out);
                } else if *revoked {
                    out.push(why(
                        ReasonCode::WithheldJob,
                        "/verdict",
                        "the index mirror holds it restricted (revoked)",
                    ));
                }
                self.tenant_rule(job, Some(&record.tenant), run.as_ref(), &mut out)?;
                self.env_rule(dir, record, &mut out);
                out.extend(self.revalidate(job, &record.grants, &record.reads)?);
                match crate::custody::sweep::runtime_reads(dir) {
                    Ok(reads) => out.extend(self.runtime_reads_fail(job, &reads)?),
                    Err(error) => {
                        tracing::debug!("runtime custody inputs of {job}: {error}");
                        out.push(why(
                            ReasonCode::Store,
                            "/runtime",
                            "its runtime custody inputs cannot be read",
                        ));
                    }
                }
                self.inputs_rule(job, &mut out)?;
                if !self.names_off() {
                    match crate::custody::sweep::input_strings(dir) {
                        Ok(texts) => self.names_rule(&texts, &mut out)?,
                        Err(error) => {
                            tracing::debug!("custody inputs of {job}: {error}");
                            out.push(why(
                                ReasonCode::Store,
                                "/inputs",
                                "its custody inputs cannot be read to check them for withheld \
                                 names",
                            ));
                        }
                    }
                }
            }
            Custody::Mirror(row) => {
                if row.effective != VerdictWord::Open {
                    out.push(why(
                        ReasonCode::WithheldJob,
                        "/verdict",
                        "the index mirror holds its effective custody restricted",
                    ));
                }
                if row.judge < blut_types::trust::MIN_ACCEPTED_JUDGE {
                    out.push(why(
                        ReasonCode::Unjudgeable,
                        "/judge",
                        "its judge is below the accepted floor",
                    ));
                }
                if row.schema != blut_types::trust::CUSTODY_SCHEMA_V2 {
                    out.push(why(ReasonCode::Store, "/schema", "an unknown schema"));
                }
                self.tenant_rule(job, Some(&row.tenant), run.as_ref(), &mut out)?;
                self.mirror_rule(job, &mut out)?;
                self.inputs_rule(job, &mut out)?;
                // Items 1, 7 and 8 from what ingest or the prune mirrored
                // of the directory (STATE-3, STATE-2).
                match self.lineage.custody_input_texts(job).map_err(refused)? {
                    Some(texts) => {
                        mirror_args_rule(run.as_ref(), &texts, &mut out);
                        self.names_rule(&texts, &mut out)?;
                    }
                    None => out.push(why(
                        ReasonCode::Store,
                        "/inputs",
                        "its directory is pruned, and its custody inputs were never mirrored",
                    )),
                }
                self.mirror_env_rule(job, &mut out)?;
            }
        }
        Ok(out)
    }

    /// §6.2 item 8, the name rule (§9): no record the predicate withholds
    /// is spelled in the strings of the job's custody inputs (`texts`:
    /// launch and runtime, keys too, each as given and percent-decoded), as
    /// the launch judge finds a registry name in running text (§3.3 item
    /// 5). The launch judge made each name it found then a record read,
    /// which item 5 revalidates; this finds a name that came to be a
    /// withheld record's later (registered, or withheld, since). It was the
    /// sweep's alone, so the predicate allowed such a job until a sweep ran
    /// (STATE-2).
    ///
    /// The records are judged by every rule but the name rule
    /// ([`without_names`](Self::without_names)), as the sweep's name rule
    /// judged them: two jobs whose inputs spell each other's records (a
    /// base name every stage writes) are no cycle, which would withhold
    /// both. A record withheld only because its job's own inputs spell a
    /// withheld name withholds a job spelling it once a sweep has revoked
    /// that job, which reaches it (§9).
    fn names_rule(&self, texts: &[String], out: &mut Vec<Withholding>) -> Result<()> {
        if self.names_off() {
            return Ok(());
        }
        let spelled = self.records_spelled_in(texts);
        let withheld = self.without_names(|| {
            let mut withheld = Vec::new();
            for index in spelled {
                if !self.record_allowed(index)? {
                    withheld.push(index);
                }
            }
            Ok(withheld)
        })?;
        for index in withheld {
            out.push(why(
                ReasonCode::RestrictedRecord,
                "/inputs",
                format!(
                    "its inputs name the withheld record {}",
                    self.registry.records[index].record.id
                ),
            ));
        }
        Ok(())
    }

    /// The registry records whose spellings ([`crate::custody::record_spellings`])
    /// `texts` hold, each text as given and percent-decoded
    /// ([`crate::custody::sweep::decodings`]), without case and at word
    /// boundaries: as given, lowercased and folded ([`super::snapshot::fold`],
    /// `ß` as `ss`), so it finds whatever the launch judge's
    /// `RegistrySnapshot::names_in` finds. One pass over each text with an
    /// automaton built once per boundary. By snapshot index.
    pub(super) fn records_spelled_in(&self, texts: &[String]) -> std::collections::BTreeSet<usize> {
        let index = self.spelling_index();
        let mut out = std::collections::BTreeSet::new();
        for text in texts {
            for form in crate::custody::sweep::decodings(text) {
                let folded = super::snapshot::fold(&form);
                for found in index.find(&form).into_iter().chain(index.find(&folded)) {
                    if let Ok(at) = found.record_id.parse::<usize>() {
                        out.insert(at);
                    }
                }
            }
        }
        out
    }

    /// The ids of the registry records `texts` spell
    /// ([`records_spelled_in`](Self::records_spelled_in)): what the sweep
    /// finds a job by when a record is newly withheld.
    pub(crate) fn record_ids_spelled_in(&self, texts: &[String]) -> Vec<String> {
        let mut out: Vec<String> = self
            .records_spelled_in(texts)
            .into_iter()
            .map(|index| self.registry.records[index].record.id.clone())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Every spelling of every registry record, keyed by its snapshot
    /// index, as given, lowercased and folded: built on first use.
    fn spelling_index(&self) -> Rc<crate::custody::NameIndex> {
        if let Some(index) = &self.memo().borrow().spellings {
            return Rc::clone(index);
        }
        let mut spellings = Vec::new();
        for (at, entry) in self.registry.records.iter().enumerate() {
            for spelling in crate::custody::record_spellings(&entry.record) {
                spellings.push((at.to_string(), super::snapshot::fold(&spelling)));
                spellings.push((at.to_string(), spelling.to_lowercase()));
                spellings.push((at.to_string(), spelling));
            }
        }
        let index = Rc::new(crate::custody::NameIndex::new(spellings));
        self.memo().borrow_mut().spellings = Some(Rc::clone(&index));
        index
    }

    /// §6.2 item 1: when the index recorded the run's arguments, they are
    /// among the inputs its launch was judged on.
    fn args_rule(
        &self,
        dir: &Path,
        record: &CustodyRecordV2,
        run: Option<&crate::lineage_db::RunRow>,
        out: &mut Vec<Withholding>,
    ) -> Result<()> {
        let Some(raw) = run.and_then(|run| run.args_json.as_deref()) else {
            return Ok(());
        };
        let Ok(args) = serde_json::from_str::<serde_json::Value>(raw) else {
            out.push(why(
                ReasonCode::Store,
                "/inputs_digest",
                "the index's run arguments do not parse",
            ));
            return Ok(());
        };
        let inputs = match crate::custody::record::read_inputs(dir, record) {
            Ok(inputs) => inputs,
            Err(_) => {
                out.push(why(
                    ReasonCode::Store,
                    "/inputs_digest",
                    "its recorded inputs cannot be read",
                ));
                return Ok(());
            }
        };
        if !inputs.inputs.iter().any(|entry| entry.value == args) {
            out.push(why(
                ReasonCode::Store,
                "/inputs_digest",
                "the index's run arguments are not among the inputs its launch judged",
            ));
        }
        Ok(())
    }

    /// §6.2 item 3 (J1): the record's tenant, the tenant marker, the run
    /// ledger's and the index's agree on one open label; a job minted from
    /// the marker cutover on carries its marker (D5).
    fn tenant_rule(
        &self,
        job: &str,
        record: Option<&str>,
        run: Option<&crate::lineage_db::RunRow>,
        out: &mut Vec<Withholding>,
    ) -> Result<()> {
        let mut sources: Vec<String> = Vec::new();
        if let Some(tenant) = record {
            sources.push(tenant.to_string());
        }
        if let Some(dir) = self.job_dir(job) {
            match std::fs::read_to_string(dir.join(blut_types::trust::TENANT_MARKER)) {
                Ok(body) => sources.push(body.trim_end_matches(['\n', '\r']).to_string()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    if !minted_before_cutover(job) {
                        out.push(why(
                            ReasonCode::Tenant,
                            "/tenant",
                            "its tenant marker is missing",
                        ));
                    }
                }
                Err(_) => out.push(why(
                    ReasonCode::Store,
                    "/tenant",
                    "its tenant marker cannot be read",
                )),
            }
        }
        if let Some(tenant) = self.ledger_tenant(job)? {
            sources.push(label(&tenant));
        }
        if let Some(run) = run {
            sources.push(label(&run.tenant));
        }
        match sources.first() {
            None => out.push(why(
                ReasonCode::Tenant,
                "/tenant",
                "no record names its tenant",
            )),
            Some(first) if sources.iter().any(|t| t != first) => out.push(why(
                ReasonCode::Tenant,
                "/tenant",
                "its records disagree on its tenant",
            )),
            Some(first) if first.is_empty() || !tenant_label_internal(first) => out.push(why(
                ReasonCode::Tenant,
                "/tenant",
                "its tenant is restricted or not canonical",
            )),
            Some(_) => {}
        }
        Ok(())
    }

    /// The tenant the run ledger's `RunStarted` of `job` names; every
    /// attempt must name the same one.
    fn ledger_tenant(&self, job: &str) -> Result<Option<String>> {
        if self.memo().borrow().ledger.is_none() {
            let mut tenants = std::collections::HashMap::new();
            let read = crate::run_ledger::RunLedger::at(&self.run_ledger)
                .read()
                .map_err(refused)?;
            for record in &read.records {
                if let crate::run_ledger::Record::RunStarted {
                    identity, tenant, ..
                } = record
                    && !identity.blut_job_id.is_empty()
                {
                    let slot = tenants
                        .entry(identity.blut_job_id.clone())
                        .or_insert_with(|| tenant.clone());
                    if slot != tenant {
                        *slot = "\0disagree".to_string();
                    }
                }
            }
            self.memo().borrow_mut().ledger = Some(tenants);
        }
        Ok(self
            .memo()
            .borrow()
            .ledger
            .as_ref()
            .and_then(|tenants| tenants.get(job).cloned()))
    }

    /// §6.2 item 4: why `grant` no longer holds, if it does not.
    fn grant_fails(&self, job: &str, grant: &Grant) -> Result<Option<Withholding>> {
        Ok(match grant {
            Grant::Record { id, sha256 } => match self.registry.by_id(id) {
                None => Some(why(
                    ReasonCode::UnknownHandle,
                    "",
                    format!("the record {id} it was granted is gone"),
                )),
                Some(index) => {
                    let record = &self.registry.records[index].record;
                    if !record.sha256.eq_ignore_ascii_case(sha256) {
                        Some(why(
                            ReasonCode::Drifted,
                            "",
                            format!("the record {id} holds other bytes now"),
                        ))
                    } else if !self.record_allowed(index)? {
                        Some(why(
                            ReasonCode::RestrictedRecord,
                            "",
                            format!("the record {id} is withheld now"),
                        ))
                    } else {
                        None
                    }
                }
            },
            Grant::Root(root) => (!self.root_declared(root)).then(|| {
                why(
                    ReasonCode::UnknownPath,
                    "",
                    "its open root is no longer declared",
                )
            }),
            Grant::Url(prefix) => (!self.registry.urls.contains(prefix)).then(|| {
                why(
                    ReasonCode::UnknownRemote,
                    "",
                    "its open URL prefix is no longer declared",
                )
            }),
            Grant::Job(other) => self.other_job_fails(job, other)?,
            Grant::Hash { h, via_job } => {
                let judged = self.hash_judgement(h)?;
                if let Some(first) = most_severe(&judged.content) {
                    Some(why(
                        first.code,
                        "",
                        format!("{h} is no longer content-open: {}", first.detail),
                    ))
                } else if via_job.is_empty() {
                    None
                } else {
                    self.other_job_fails(job, via_job)?
                }
            }
            Grant::OwnJob => None,
        })
    }

    /// Why the `grants` and `reads` a judge just found for `job` do not
    /// hold against the stores now (§6.2 items 4 and 5), each at its
    /// pointer: what `blut export rejudge` checks before an Open entry.
    pub(crate) fn revalidate(
        &self,
        job: &str,
        grants: &[Grant],
        reads: &[Read],
    ) -> Result<Vec<Withholding>> {
        let mut out = Vec::new();
        for (i, grant) in grants.iter().enumerate() {
            if let Some(reason) = self.grant_fails(job, grant)? {
                out.push(Withholding {
                    pointer: format!("/grants/{i}"),
                    ..reason
                });
            }
        }
        let url_granted = grants.iter().any(|grant| matches!(grant, Grant::Url(_)));
        for (i, read) in reads.iter().enumerate() {
            if let Some(reason) = self.read_fails(job, read, url_granted)? {
                out.push(Withholding {
                    pointer: format!("/reads/{i}"),
                    ..reason
                });
            }
        }
        Ok(out)
    }

    /// Why the path `path` a runtime addition of `job` read is not open
    /// now: it is not clean (§6.2 item 5), or no grant covers it now. A
    /// runtime addition records no grants (§5.2), so the grant its gate
    /// found is found again at every export, as a launch's recorded grants
    /// are revalidated (§6.2 item 4): the job's own directory or an Open
    /// job's, an allowed record at it or an allowed directory record around
    /// it, or an open root (§3.4). A file record's bytes are not hashed
    /// again, as a launch's record grant's are not. Without this, a path a
    /// job read at runtime through an open root stayed open after the owner
    /// removed the root (AL-P8).
    fn runtime_path_fails(&self, job: &str, path: &Path) -> Result<Option<Withholding>> {
        if let Some(reason) = self.path_fails(path, Some(job))? {
            return Ok(Some(reason));
        }
        let real = canonical(path);
        for form in [path, real.as_path()] {
            if !form.is_absolute() {
                continue;
            }
            // `path_fails` passed, so a job whose directory holds it is
            // this one or Open.
            if self.owning_job(form).is_some() || self.root_of(form).is_some() {
                return Ok(None);
            }
            for &index in self.registry.records_at(form) {
                if self.record_allowed(index)? {
                    return Ok(None);
                }
            }
            for at in super::snapshot::around(form) {
                for &index in self.registry.records_at(at) {
                    if self.registry.records[index].dir && self.record_allowed(index)? {
                        return Ok(None);
                    }
                }
            }
        }
        Ok(Some(why(
            ReasonCode::UnknownPath,
            "",
            "no grant covers it now: no open root, allowed record or Open job's directory",
        )))
    }

    /// Why the job `job` may not use the job `other`, if it may not.
    fn other_job_fails(&self, job: &str, other: &str) -> Result<Option<Withholding>> {
        if other == job || self.job_allowed(other)? {
            return Ok(None);
        }
        Ok(Some(why(
            ReasonCode::WithheldJob,
            "",
            format!("the job {other} is withheld"),
        )))
    }

    /// Whether `root` is an open root: a built-in one or one the owner
    /// declared.
    pub(super) fn root_declared(&self, root: &Path) -> bool {
        let canonical = canonical(root);
        crate::custody::roots::builtin_roots()
            .iter()
            .chain(&self.registry.roots)
            .any(|declared| declared == root || *declared == canonical)
    }

    /// The open root `path` lies at or inside, if any.
    pub(super) fn root_of(&self, path: &Path) -> Option<PathBuf> {
        crate::custody::roots::builtin_roots()
            .iter()
            .chain(&self.registry.roots)
            .find(|root| path.starts_with(root))
            .cloned()
    }

    /// The open URL prefix `url` begins with, at a boundary, if any.
    pub(super) fn url_prefix_of(&self, url: &str) -> Option<String> {
        self.registry
            .urls
            .iter()
            .filter(|prefix| crate::custody::roots::url_under(url, prefix))
            .max_by_key(|prefix| prefix.len())
            .cloned()
    }

    /// §6.2 item 5: why the recorded `read` is no longer clean, if it is not.
    /// An environment value's URL is kept only as its digest (§5.2): it is
    /// clean while the record holds a URL grant (`url_granted`), each of
    /// which is revalidated on its own; the launch found it under one.
    fn read_fails(&self, job: &str, read: &Read, url_granted: bool) -> Result<Option<Withholding>> {
        Ok(match read {
            Read::Path { value, .. } => self.path_fails(value, Some(job))?,
            Read::Write { value, rest } => self.path_fails(&value.join(rest), Some(job))?,
            Read::Record { value } => self.record_read_fails(value)?,
            Read::Run { value } => self.other_job_fails(job, value)?,
            Read::Hash { value } | Read::Model { value } => self.hash_read_fails(job, value)?,
            Read::Url { value } if url_granted && hidden_url(value) => None,
            Read::Url { value } => self.url_prefix_of(value).is_none().then(|| {
                why(
                    ReasonCode::UnknownRemote,
                    "",
                    "no declared open URL prefix holds it now",
                )
            }),
        })
    }

    fn record_read_fails(&self, id: &str) -> Result<Option<Withholding>> {
        Ok(match self.registry.by_id(id) {
            None => Some(why(
                ReasonCode::UnknownHandle,
                "",
                format!("the record {id} is gone"),
            )),
            Some(index) if !self.record_allowed(index)? => Some(why(
                ReasonCode::RestrictedRecord,
                "",
                format!("the record {id} is withheld"),
            )),
            Some(_) => None,
        })
    }

    /// Why the job `job` may not read the bytes `hash`: they are its own
    /// output, or content-open. Its own output is one it computed (an
    /// artifact row that was no cache hit, or an edge it wrote): a cache
    /// hit served it bytes another job computed, which never makes them
    /// its own or content-open (§6.3, STATE-4).
    fn hash_read_fails(&self, job: &str, hash: &str) -> Result<Option<Withholding>> {
        let hash = normal_hash(hash);
        if self
            .lineage
            .computing_producers_of(&hash)
            .map_err(refused)?
            .iter()
            .any(|p| p == job)
        {
            return Ok(None);
        }
        let judged = self.hash_judgement(&hash)?;
        Ok(most_severe(&judged.content).map(|first| {
            why(
                first.code,
                "",
                format!("{hash} is not content-open: {}", first.detail),
            )
        }))
    }

    /// Why reading `path` reads what is withheld, if it does (§3.4, §6.2
    /// item 5): a record the predicate withholds lies at or inside it, a
    /// record whose withholding covers its inside lies around it, or it is
    /// at, inside or around the directory of a job that is not Open (other
    /// than `job`'s own).
    pub(super) fn path_fails(&self, path: &Path, job: Option<&str>) -> Result<Option<Withholding>> {
        for form in &path_forms(path) {
            let at: Vec<usize> = self
                .registry
                .records_at(form)
                .iter()
                .copied()
                .chain(self.registry.records_inside(form))
                .collect();
            for index in at {
                if !self.record_allowed(index)? {
                    return Ok(Some(why(
                        ReasonCode::RestrictedRecord,
                        "",
                        format!(
                            "the withheld record {} lies at or inside it",
                            self.registry.records[index].record.id
                        ),
                    )));
                }
            }
            let around: Vec<usize> = self.registry.records_around(form).collect();
            for index in around {
                if self.record_covers(index)? {
                    return Ok(Some(why(
                        ReasonCode::RestrictedRecord,
                        "",
                        format!(
                            "it lies inside the withheld record {}",
                            self.registry.records[index].record.id
                        ),
                    )));
                }
            }
            if let Some(reason) = self.job_dirs_fail(form, job)? {
                return Ok(Some(reason));
            }
        }
        Ok(None)
    }

    /// Why `path` is at, inside or around the directory of a job that is
    /// not Open, other than `job`, if it is: a directory under any spelling
    /// the jobs root has had ([`job_of`](Self::job_of)).
    fn job_dirs_fail(&self, path: &Path, job: Option<&str>) -> Result<Option<Withholding>> {
        let check = |other: &str| -> Result<Option<Withholding>> {
            if Some(other) == job || self.job_allowed(other)? {
                return Ok(None);
            }
            Ok(Some(why(
                ReasonCode::WithheldJob,
                "",
                format!("the directory of the withheld job {other}"),
            )))
        };
        for other in self.jobs_at_or_around(path)? {
            if let Some(reason) = check(&other)? {
                return Ok(Some(reason));
            }
        }
        Ok(None)
    }

    /// The jobs whose directories a read of `path`, in this one spelling,
    /// reads as the predicate places it: the job holding it, or else each
    /// job whose directory it holds ([`job_dirs_fail`](Self::job_dirs_fail)
    /// withholds the read when one of them is not Open).
    fn jobs_at_or_around(&self, path: &Path) -> Result<Vec<String>> {
        match self.job_of(path) {
            Some(owner) => Ok(vec![owner]),
            None => self.job_dirs_around(path),
        }
    }

    /// Every job whose directory a read of `path` reads as the predicate
    /// places it ([`path_fails`](Self::path_fails)): for `path` as spelled
    /// and canonical, the job holding it or each job whose directory it
    /// holds. A read spelled inside one job's directory that resolves into
    /// another's reads both. Distinct, sorted. An error when the stores'
    /// own jobs root cannot be listed.
    pub(crate) fn jobs_read_by(&self, path: &Path) -> Result<Vec<String>> {
        let mut jobs = Vec::new();
        for form in &path_forms(path) {
            jobs.extend(self.jobs_at_or_around(form)?);
        }
        jobs.sort();
        jobs.dedup();
        Ok(jobs)
    }

    /// The job whose directory `path` is in (not the jobs root itself),
    /// under the jobs root as the stores name it, given or canonical: the
    /// directory a grant names.
    pub(super) fn owning_job(&self, path: &Path) -> Option<String> {
        let rel = path
            .strip_prefix(&self.jobs_dir)
            .or_else(|_| path.strip_prefix(&self.jobs_dir_given))
            .ok()?;
        match rel.components().next()? {
            std::path::Component::Normal(job) => Some(job.to_string_lossy().into_owned()),
            _ => None,
        }
    }

    /// Every spelling of the jobs root: the stores' own, given and
    /// canonical, then each the root has had on this host.
    fn job_roots(&self) -> impl Iterator<Item = &PathBuf> + '_ {
        [&self.jobs_dir, &self.jobs_dir_given]
            .into_iter()
            .chain(&self.old_job_roots)
    }

    /// The job whose directory `path` is in, and the rest of `path` inside
    /// it, under any spelling the jobs root has had ([`job_roots`]), or, by
    /// its shape, under any folder named `train-jobs`: a path recorded
    /// before the jobs root moved still names its job (§6.4). What lies
    /// there is withheld with that job; a grant names only
    /// [`owning_job`](Self::owning_job)'s.
    ///
    /// [`job_roots`]: Self::job_roots
    fn job_and_rest(&self, path: &Path) -> Option<(String, PathBuf)> {
        use std::path::Component;
        for root in self.job_roots() {
            if let Ok(rel) = path.strip_prefix(root) {
                let mut parts = rel.components();
                if let Some(Component::Normal(job)) = parts.next() {
                    return Some((job.to_string_lossy().into_owned(), parts.as_path().into()));
                }
            }
        }
        let parts: Vec<Component<'_>> = path.components().collect();
        parts
            .windows(2)
            .enumerate()
            .find_map(|(at, pair)| match pair {
                [Component::Normal(folder), Component::Normal(job)]
                    if *folder == "train-jobs"
                        && job.to_str().is_some_and(super::looks_like_job_id) =>
                {
                    let rest: PathBuf = parts[at + 2..].iter().collect();
                    Some((job.to_string_lossy().into_owned(), rest))
                }
                _ => None,
            })
    }

    /// The job whose directory `path` is in, under any spelling of the
    /// jobs root ([`job_and_rest`](Self::job_and_rest)).
    pub(super) fn job_of(&self, path: &Path) -> Option<String> {
        self.job_and_rest(path).map(|(job, _)| job)
    }

    /// The names of the job directories a read of `path` reads: those of
    /// each spelling of the jobs root that `path` is or holds. The stores'
    /// own root counts under either spelling; another spelling the root
    /// has had on this host counts only when it is there (§6.4).
    fn job_dirs_around(&self, path: &Path) -> Result<Vec<String>> {
        let own = [&self.jobs_dir, &self.jobs_dir_given]
            .into_iter()
            .any(|root| root.starts_with(path));
        let roots = own.then_some(&self.jobs_dir).into_iter().chain(
            self.old_job_roots
                .iter()
                .filter(|root| root.starts_with(path)),
        );
        let mut dirs = Vec::new();
        for root in roots {
            dirs.extend(self.job_dirs_in(root)?);
        }
        dirs.sort();
        dirs.dedup();
        Ok(dirs)
    }

    /// The names of the directories in the jobs root spelled `root`, read
    /// once. The stores' own root must read; another spelling that is not
    /// a directory holds none.
    fn job_dirs_in(&self, root: &Path) -> Result<Vec<String>> {
        if let Some(dirs) = self.memo().borrow().job_dirs.get(root) {
            return Ok(dirs.clone());
        }
        let mut dirs = Vec::new();
        match std::fs::read_dir(root) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry.map_err(refused)?;
                    if entry.path().is_dir() {
                        dirs.push(entry.file_name().to_string_lossy().into_owned());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) if root != self.jobs_dir && e.kind() == std::io::ErrorKind::NotADirectory => {}
            Err(e) => return Err(refused(format!("read the job directories: {e}"))),
        }
        self.memo()
            .borrow_mut()
            .job_dirs
            .insert(root.to_path_buf(), dirs.clone());
        Ok(dirs)
    }

    /// §6.2 item 7: each variable of the launch's stage environment
    /// (`base.env_names`) now on the owner's `judged_env` list had its value
    /// judged, at launch or by a runtime gate. A stage may read one it was
    /// not handed by name, and only its digest is kept, so a value never
    /// judged cannot be judged now.
    fn env_rule(&self, dir: &Path, record: &CustodyRecordV2, out: &mut Vec<Withholding>) {
        if !record
            .base
            .env_names
            .iter()
            .any(|name| self.registry.judged_env.contains(name))
        {
            return;
        }
        match crate::custody::sweep::judged_env_names(dir, record) {
            Ok(judged) => self.env_held_unjudged(&record.base.env_names, &judged, out),
            Err(error) => {
                tracing::debug!("custody inputs of {}: {error}", record.job_id);
                out.push(why(
                    ReasonCode::Store,
                    "/base/env_names",
                    "its custody inputs cannot be read to tell which variables it judged",
                ));
            }
        }
    }

    /// Item 7 for a job only the index mirror holds (STATE-3): what ingest
    /// or the prune mirrored of its stage environment's names and of the
    /// names its gates judged (`LineageDb::custody_env`). A mirror without
    /// them (written by an older binary) cannot be checked, and withholds
    /// the job while the owner judges any variable.
    fn mirror_env_rule(&self, job: &str, out: &mut Vec<Withholding>) -> Result<()> {
        if self.registry.judged_env.is_empty() {
            return Ok(());
        }
        match self.lineage.custody_env(job).map_err(refused)? {
            Some(env) => {
                let judged: std::collections::BTreeSet<String> = env.judged.into_iter().collect();
                self.env_held_unjudged(&env.held, &judged, out);
            }
            None => out.push(why(
                ReasonCode::Unjudgeable,
                "/base/env_names",
                "the owner judges environment variables, and its directory is pruned with its \
                 stage environment never mirrored: whether it held one unjudged cannot be checked",
            )),
        }
        Ok(())
    }

    /// Item 7's reasons: each name of `held` (a stage environment's) now on
    /// the owner's `judged_env` list that is not among `judged`.
    fn env_held_unjudged(
        &self,
        held: &[String],
        judged: &std::collections::BTreeSet<String>,
        out: &mut Vec<Withholding>,
    ) {
        for name in held
            .iter()
            .filter(|name| self.registry.judged_env.contains(*name))
        {
            if !judged.contains(name) {
                out.push(why(
                    ReasonCode::Unjudgeable,
                    "/base/env_names",
                    format!(
                        "its stage environment held {name}, which the owner now judges, and its \
                         launch never judged its value"
                    ),
                ));
            }
        }
    }

    /// §6.2 item 6 (J6): every edge input the run recorded is content-open,
    /// or one of its own outputs.
    fn inputs_rule(&self, job: &str, out: &mut Vec<Withholding>) -> Result<()> {
        for input in self.lineage.input_hashes_for_run(job).map_err(refused)? {
            if let Some(reason) = self.hash_read_fails(job, &input)? {
                out.push(why(
                    reason.code,
                    "",
                    format!("edge input: {}", reason.detail),
                ));
            }
        }
        Ok(())
    }

    /// §6.2, an attested legacy job: every output it produced passes the
    /// record and location rules of §6.3.
    fn outputs_rule(&self, job: &str, out: &mut Vec<Withholding>) -> Result<()> {
        for hash in self.lineage.artifact_hashes_of(job).map_err(refused)? {
            for reason in self.bytes_rule(&hash)? {
                out.push(why(
                    reason.code,
                    "",
                    format!("output {hash}: {}", reason.detail),
                ));
            }
        }
        Ok(())
    }

    /// The grants and reads of a job only the index mirror holds (its
    /// directory is pruned): each still holds.
    fn mirror_rule(&self, job: &str, out: &mut Vec<Withholding>) -> Result<()> {
        let grants = self.lineage.custody_grants_of(job).map_err(refused)?;
        let shas: Vec<&str> = grants
            .iter()
            .filter(|(kind, _)| kind == "sha256")
            .map(|(_, v)| v.as_str())
            .collect();
        let mut granted_shas = Vec::new();
        for (kind, value) in &grants {
            let failed = match kind.as_str() {
                "record" => match self.registry.by_id(value) {
                    None => Some(why(
                        ReasonCode::UnknownHandle,
                        "",
                        format!("the record {value} it was granted is gone"),
                    )),
                    Some(index) => {
                        let sha = self.registry.records[index]
                            .record
                            .sha256
                            .to_ascii_lowercase();
                        granted_shas.push(sha.clone());
                        if !shas.iter().any(|s| s.eq_ignore_ascii_case(&sha)) {
                            Some(why(
                                ReasonCode::Drifted,
                                "",
                                format!("the record {value} holds other bytes now"),
                            ))
                        } else if !self.record_allowed(index)? {
                            Some(why(
                                ReasonCode::RestrictedRecord,
                                "",
                                format!("the record {value} is withheld now"),
                            ))
                        } else {
                            None
                        }
                    }
                },
                "sha256" | "self" => None,
                "root" => (!self.root_declared(Path::new(value))).then(|| {
                    why(
                        ReasonCode::UnknownPath,
                        "",
                        "its open root is no longer declared",
                    )
                }),
                "url" => (!self.registry.urls.contains(value)).then(|| {
                    why(
                        ReasonCode::UnknownRemote,
                        "",
                        "its open URL prefix is no longer declared",
                    )
                }),
                // A hash grant through no job (its bytes are an allowed
                // record's or model's) mirrors an empty `job` row.
                "job" if value.is_empty() => None,
                "job" => self.other_job_fails(job, value)?,
                "hash" => most_severe(&self.hash_judgement(value)?.content)
                    .map(|first| why(first.code, "", first.detail.clone())),
                other => Some(why(
                    ReasonCode::Store,
                    "",
                    format!("an unknown grant kind {other}"),
                )),
            };
            if let Some(reason) = failed {
                out.push(reason);
            }
        }
        for sha in shas {
            if !granted_shas.iter().any(|s| s.eq_ignore_ascii_case(sha)) {
                out.push(why(
                    ReasonCode::Drifted,
                    "",
                    "a granted record's bytes are no longer its record's",
                ));
            }
        }
        let url_granted = grants.iter().any(|(kind, _)| kind == "url");
        for (kind, value) in self.lineage.custody_reads_of(job).map_err(refused)? {
            let read = match kind.as_str() {
                "path" => Read::Path {
                    value: value.into(),
                    stat: None,
                },
                "write" => Read::Path {
                    value: value.into(),
                    stat: None,
                },
                "record" => Read::Record { value },
                "run" => Read::Run { value },
                "hash" => Read::Hash { value },
                "model" => Read::Model { value },
                "url" => Read::Url { value },
                other => {
                    out.push(why(
                        ReasonCode::Store,
                        "",
                        format!("an unknown read kind {other}"),
                    ));
                    continue;
                }
            };
            if let Some(reason) = self.read_fails(job, &read, url_granted)? {
                out.push(reason);
            }
        }
        // §6.2 item 5: a runtime addition that cannot be read withholds the
        // job. Ingest, and a prune, mirror them before the directory goes;
        // none mirrored (ingest failed, the run was killed and its directory
        // pruned) is no evidence it read nothing (G14, AL-P13).
        match self.lineage.custody_runtime_reads(job).map_err(refused)? {
            Some(reads) => out.extend(self.runtime_reads_fail(job, &reads)?),
            None => out.push(why(
                ReasonCode::Store,
                "/runtime",
                "its directory is pruned, and its runtime custody inputs were never mirrored",
            )),
        }
        Ok(())
    }

    /// Why the reads of a job's runtime additions (`custody-inputs.d/`,
    /// §5.2) are no longer open, each at `/runtime/<file><leaf>`. They
    /// carry no grants, so an environment URL among them is not clean, and
    /// a path among them must be covered now by a grant the launch judge
    /// would find ([`runtime_path_fails`](Self::runtime_path_fails)).
    pub(crate) fn runtime_reads_fail(
        &self,
        job: &str,
        reads: &[(String, Read)],
    ) -> Result<Vec<Withholding>> {
        let mut out = Vec::new();
        for (at, read) in reads {
            let failed = match read {
                Read::Path { value, .. } => self.runtime_path_fails(job, value)?,
                Read::Write { value, rest } => self.runtime_path_fails(job, &value.join(rest))?,
                Read::Record { .. }
                | Read::Run { .. }
                | Read::Hash { .. }
                | Read::Model { .. }
                | Read::Url { .. } => self.read_fails(job, read, false)?,
            };
            if let Some(reason) = failed {
                out.push(Withholding {
                    pointer: format!("/runtime/{at}"),
                    ..reason
                });
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------
    // Hashes (§6.3)
    // ------------------------------------------------------------------

    /// The judgements of `hash`, memoized. A hash met again while it is
    /// still being judged is a cycle, which withholds.
    pub(super) fn hash_judgement(&self, hash: &str) -> Result<Rc<HashJudgement>> {
        let hash = normal_hash(hash);
        if let Some(judged) = self.memo().borrow().hashes.get(&hash) {
            return Ok(Rc::clone(judged));
        }
        if !self
            .memo()
            .borrow_mut()
            .hashes_in_progress
            .insert(hash.clone())
        {
            let cycle = why(
                ReasonCode::WithheldJob,
                "",
                "it depends on itself (a cycle)",
            );
            return Ok(Rc::new(HashJudgement {
                content: vec![cycle],
                name: Vec::new(),
            }));
        }
        let computed = self.compute_hash(&hash);
        let mut memo = self.memo().borrow_mut();
        memo.hashes_in_progress.remove(&hash);
        let judged = Rc::new(computed?);
        memo.hashes.insert(hash, Rc::clone(&judged));
        Ok(judged)
    }

    /// The judgement of `hash` as the views read it.
    pub(crate) fn hash_verdict(&self, hash: &str) -> Result<HashVerdict> {
        let judged = self.hash_judgement(hash)?;
        Ok(HashVerdict {
            name_ok: judged.content.is_empty() && judged.name.is_empty(),
            content_restricted: !judged.content.is_empty(),
        })
    }

    /// The bytes of `hash` in the registry's domain: `hash` itself and the
    /// SHA-256 of each file any scan recorded of it, and its current file
    /// list (`None` when it is unknown).
    pub(super) fn bytes_of(&self, hash: &str) -> Result<(Vec<String>, Option<Vec<String>>)> {
        let digests = if self.bridge {
            self.lineage.file_digests(hash).map_err(refused)?
        } else {
            None
        };
        let mut shas = vec![hash.to_string()];
        if self.bridge {
            shas.extend(self.lineage.recorded_file_digests(hash).map_err(refused)?);
        }
        shas.sort();
        shas.dedup();
        Ok((shas, digests))
    }

    /// The stage directories the artifact rows of `hash` were written to.
    fn artifact_dirs(&self, hash: &str) -> Result<Vec<PathBuf>> {
        Ok(self
            .lineage
            .artifact_rows(hash)
            .map_err(refused)?
            .into_iter()
            .filter_map(|row| row.sidecar_path)
            .filter_map(|sidecar| Path::new(&sidecar).parent().map(canonical))
            .collect())
    }

    /// Why no registry record of the bytes of `hash` may be read: one is
    /// restricted data whole, by the registry or by its location (X29), or
    /// an artifact directory of it holds restricted data.
    fn bytes_rule(&self, hash: &str) -> Result<Vec<Withholding>> {
        let mut out = Vec::new();
        let (shas, _) = self.bytes_of(hash)?;
        for sha in &shas {
            if self.registry.whole_restricted(sha) {
                out.push(why(
                    ReasonCode::RestrictedRecord,
                    "",
                    format!("a registry record of its bytes {sha} is restricted data"),
                ));
            } else if self.location_tainted(sha)? {
                out.push(why(
                    ReasonCode::RestrictedRecord,
                    "",
                    format!("its bytes {sha} lie in the directory of a job that is not Open"),
                ));
            }
        }
        for dir in self.artifact_dirs(hash)? {
            if self.registry.restricted_near(&dir) {
                out.push(why(
                    ReasonCode::RestrictedRecord,
                    "",
                    "its artifact directory holds restricted data",
                ));
            }
        }
        Ok(out)
    }

    /// AL-W4: why bytes a scan recorded as a file of each of `holders`
    /// ([`holders`](Self::holders)) may not be shown: the file of a
    /// withheld artifact (a withheld job's output, copied anywhere) is
    /// withheld with it. `None` when every artifact that holds them is
    /// allowed; a registry record or model of the same bytes is judged
    /// beside this, never replaced by it.
    fn holders_fail(&self, holders: &[String]) -> Result<Option<Withholding>> {
        for holder in holders {
            if !self.hash_verdict(holder)?.name_ok {
                return Ok(Some(why(
                    ReasonCode::WithheldJob,
                    "",
                    format!("its bytes are a file of {holder}, which is withheld"),
                )));
            }
        }
        Ok(None)
    }

    /// The content ids whose artifact files a scan recorded the bytes
    /// `sha256` among (`artifact_digests`); none without the bridge.
    fn holders(&self, sha256: &str) -> Result<Vec<String>> {
        if !self.bridge {
            return Ok(Vec::new());
        }
        self.lineage.content_ids_holding(sha256).map_err(refused)
    }

    /// Whether any store knows `hash` (AL-W4): the lineage index as an
    /// artifact, an edge's input or output, or the file digest a scan
    /// recorded of an artifact; the dataset registry as a record's or a
    /// binding's bytes; the model registry as a model. A hash no store
    /// knows says nothing of any data here; one a store knows is shown
    /// only as the boundary allows it ([`ExportBoundary::allows`]).
    ///
    /// The file digests of an artifact whose file list is not known are
    /// known to no store, though its files hold them: while a job that is
    /// not allowed holds such an artifact, every hash counts as known
    /// (fail closed). That is judged once per boundary, and only for a
    /// hash no store names: one indexed pass over `artifacts` and a
    /// verdict of each job holding an artifact with no known list, until
    /// one is withheld (`unlisted_withheld`).
    pub fn knows_hash(&self, hash: &str) -> Result<bool> {
        let hash = normal_hash(hash);
        if hash.is_empty() || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(false);
        }
        // Without a usable digest bridge, an index of artifacts cannot say
        // which bytes their files hold: as far as anyone can tell, it knows
        // every hash (fail closed).
        if !self.bridge && self.lineage.holds_artifacts().map_err(refused)? {
            return Ok(true);
        }
        Ok(!self
            .lineage
            .hashes_known_with_prefix(&hash)
            .map_err(refused)?
            .is_empty()
            || !self.holders(&hash)?.is_empty()
            || !self.registry.shas_with_prefix(&hash).is_empty()
            || !self.models.tenants_of(&hash).is_empty()
            || self.unlisted_withheld()?)
    }

    /// Whether a job that is not allowed holds an artifact whose file list
    /// is not known (`knows_hash`). Judged once per boundary.
    fn unlisted_withheld(&self) -> Result<bool> {
        if !self.bridge {
            return Ok(false);
        }
        if let Some(known) = self.memo().borrow().unlisted_withheld {
            return Ok(known);
        }
        let mut withheld = false;
        for job in self
            .lineage
            .jobs_holding_unlisted_artifacts()
            .map_err(refused)?
        {
            if !self.job_allowed(&job)? {
                withheld = true;
                break;
            }
        }
        self.memo().borrow_mut().unlisted_withheld = Some(withheld);
        Ok(withheld)
    }

    fn compute_hash(&self, hash: &str) -> Result<HashJudgement> {
        let computing = self.lineage.computing_producers_of(hash).map_err(refused)?;
        let producers = self.lineage.producers_of(hash).map_err(refused)?;
        let mut judged = HashJudgement::default();
        // Content-open needs one route (§6.3).
        if !computing.is_empty() {
            let mut any = false;
            for job in &computing {
                if self.job_allowed(job)? {
                    any = true;
                    break;
                }
            }
            if !any {
                judged.content.push(why(
                    ReasonCode::WithheldJob,
                    "",
                    "no job that computed it is allowed",
                ));
            }
        } else if !producers.is_empty() {
            judged.content.push(why(
                ReasonCode::UnknownHash,
                "",
                "only cache hits hold it: no job here computed it",
            ));
        } else {
            // AL-W4: the bytes of a file of produced artifacts, open only
            // as every one of them is.
            let holders = self.holders(hash)?;
            if !holders.is_empty() {
                judged.content.extend(self.holders_fail(&holders)?);
            }
            let records: Vec<usize> = self.registry.indices_with_sha(hash).collect();
            let tenants = self.models.tenants_of(hash);
            let mut record_open = false;
            for &index in &records {
                if self.record_allowed(index)? {
                    record_open = true;
                    break;
                }
            }
            let model_open =
                !tenants.is_empty() && tenants.iter().all(|t| tenant_label_internal(t));
            // A record or model of the bytes is judged as well: open
            // artifacts holding them never stand in for a withheld record.
            let judged_by_registries =
                holders.is_empty() || !records.is_empty() || !tenants.is_empty();
            if judged_by_registries && !record_open && !model_open {
                judged
                    .content
                    .push(if records.is_empty() && tenants.is_empty() {
                        why(ReasonCode::UnknownHash, "", "no authority knows it")
                    } else {
                        why(
                            ReasonCode::RestrictedRecord,
                            "",
                            "its registry record or model is withheld",
                        )
                    });
            }
        }
        judged.content.extend(self.bytes_rule(hash)?);
        // D2: a produced artifact's file list is known.
        if !producers.is_empty() && self.bytes_of(hash)?.1.is_none() {
            judged
                .content
                .push(why(ReasonCode::UnknownHash, "", "its file list is unknown"));
        }
        // Name-open, beyond that.
        for job in &producers {
            if !self.job_allowed(job)? {
                judged.name.push(why(
                    ReasonCode::WithheldJob,
                    "",
                    format!("its producer {job} is withheld"),
                ));
            }
        }
        for sha in self.bytes_of(hash)?.0 {
            if self.registry.pin_restricted(&sha) {
                judged.name.push(why(
                    ReasonCode::RestrictedRecord,
                    "",
                    format!("a binding of its bytes {sha} is restricted"),
                ));
            }
        }
        for tenant in self.models.tenants_of(hash) {
            if !tenant_label_internal(tenant) {
                judged.name.push(why(
                    ReasonCode::Tenant,
                    "",
                    "the model registry holds it under a restricted tenant",
                ));
            }
        }
        Ok(judged)
    }

    /// X29: whether the bytes `sha256` lie, as a registry record, in the
    /// directory of a job that is not Open, and no allowed record of them
    /// outside every job directory was registered before that one. A
    /// clinical copy of bytes that were already open reveals nothing.
    fn location_tainted(&self, sha256: &str) -> Result<bool> {
        let sha = sha256.to_ascii_lowercase();
        if let Some(&known) = self.memo().borrow().tainted.get(&sha) {
            return Ok(known);
        }
        let records: Vec<usize> = self.registry.indices_with_sha(&sha).collect();
        let mut tainted = false;
        for &index in &records {
            let entry = &self.registry.records[index];
            let Some(owner) = self
                .job_of(&entry.path)
                .or_else(|| self.job_of(&entry.given))
            else {
                continue;
            };
            if self.job_allowed(&owner)? {
                continue;
            }
            let earlier_open = records.iter().any(|&other| {
                let open = &self.registry.records[other];
                open.record.created_at < entry.record.created_at
                    && self.statically_open(other)
                    && self.job_of(&open.path).is_none()
                    && self.job_of(&open.given).is_none()
            });
            if !earlier_open {
                tainted = true;
                break;
            }
        }
        self.memo().borrow_mut().tainted.insert(sha, tainted);
        Ok(tainted)
    }

    /// Whether the registry alone allows the record `index`: its metadata,
    /// its bytes and their bindings.
    fn statically_open(&self, index: usize) -> bool {
        let entry = &self.registry.records[index];
        !entry.restricted
            && !entry.bytes_restricted
            && !self.registry.pin_restricted(&entry.record.sha256)
    }

    // ------------------------------------------------------------------
    // Dataset records (§6.4)
    // ------------------------------------------------------------------

    /// The judgement of the snapshot's record `index`, memoized.
    pub(super) fn record_judgement(&self, index: usize) -> Result<Rc<RecordJudgement>> {
        if let Some(judged) = self.memo().borrow().records.get(&index) {
            return Ok(Rc::clone(judged));
        }
        if !self.memo().borrow_mut().records_in_progress.insert(index) {
            return Ok(Rc::new(RecordJudgement {
                reasons: vec![why(
                    ReasonCode::RestrictedRecord,
                    "",
                    "it depends on itself (a cycle)",
                )],
            }));
        }
        let computed = self.compute_record(index);
        let mut memo = self.memo().borrow_mut();
        memo.records_in_progress.remove(&index);
        let judged = Rc::new(computed?);
        memo.records.insert(index, Rc::clone(&judged));
        Ok(judged)
    }

    /// Whether an export may name the snapshot's record `index`.
    pub(super) fn record_allowed(&self, index: usize) -> Result<bool> {
        Ok(self.record_judgement(index)?.reasons.is_empty())
    }

    /// Whether the record `index` is withheld for what it is, not only for
    /// what it holds: then so is every path inside it. Memoized apart from
    /// the whole judgement, and never from what lies inside it, so a holder
    /// and an open record inside it are judged the same in any order (a
    /// warm boundary answers as a cold one). A cycle covers.
    pub(super) fn record_covers(&self, index: usize) -> Result<bool> {
        if let Some(&covers) = self.memo().borrow().covers.get(&index) {
            return Ok(covers);
        }
        if !self.memo().borrow_mut().covers_in_progress.insert(index) {
            return Ok(true);
        }
        let computed = self.covering_reasons(index);
        let mut memo = self.memo().borrow_mut();
        memo.covers_in_progress.remove(&index);
        let covers = !computed?.is_empty();
        memo.covers.insert(index, covers);
        Ok(covers)
    }

    /// Why the record `index` is withheld for what it is (§6.4): its
    /// metadata, its bytes restricted whole, a restricted binding, a
    /// covering record around it, the withheld job whose directory holds
    /// it, where its bytes lie, or a withheld artifact holding them. Each
    /// covers what lies inside it.
    fn covering_reasons(&self, index: usize) -> Result<Vec<Withholding>> {
        let entry = &self.registry.records[index];
        let sha = entry.record.sha256.to_ascii_lowercase();
        let mut out = Vec::new();
        if entry.restricted {
            out.push(why(
                ReasonCode::Marker,
                "",
                "its metadata is restricted, or cannot be read",
            ));
        } else if entry.whole {
            out.push(why(
                ReasonCode::RestrictedRecord,
                "",
                "its bytes are restricted data: it lies inside a restricted record, is a \
                 directory at one, or holds its bytes",
            ));
        }
        if self.registry.pin_restricted(&sha) {
            out.push(why(
                ReasonCode::RestrictedRecord,
                "",
                "a binding of its bytes is restricted",
            ));
        }
        'paths: for path in [&entry.path, &entry.given] {
            let around: Vec<usize> = self.registry.records_around(path).collect();
            for other in around {
                if other != index && self.record_covers(other)? {
                    out.push(why(
                        ReasonCode::RestrictedRecord,
                        "",
                        "it lies inside a withheld record",
                    ));
                    break 'paths;
                }
            }
        }
        for path in [&entry.path, &entry.given] {
            if self.job_of(path).is_some()
                && let Some(reason) = self.job_dirs_fail(path, None)?
            {
                out.push(reason);
                break;
            }
        }
        if self.location_tainted(&sha)? {
            out.push(why(
                ReasonCode::RestrictedRecord,
                "",
                "its bytes lie in the directory of a job that is not Open",
            ));
        }
        // Every artifact holding its bytes is name-open, but one first
        // produced after the record was registered: it copied them.
        for cid in self.content_ids_at(&entry.record, &entry.path)? {
            if let Some(first) = self.lineage.first_produced(&cid).map_err(refused)?
                && entry.record.created_at < first
                && self.job_of(&entry.path).is_none()
            {
                continue;
            }
            if !self.hash_verdict(&cid)?.name_ok {
                out.push(why(
                    ReasonCode::WithheldJob,
                    "",
                    format!("the artifact {cid} holding its bytes is withheld"),
                ));
            }
        }
        Ok(out)
    }

    /// The judgement of the record `index` (§6.4): what it is
    /// ([`covering_reasons`](Self::covering_reasons)), and what it holds: an
    /// open directory that holds a withheld record, or lies at or around
    /// the job directories, is withheld without covering what lies inside.
    fn compute_record(&self, index: usize) -> Result<RecordJudgement> {
        let entry = &self.registry.records[index];
        let mut judged = RecordJudgement {
            reasons: self.covering_reasons(index)?,
        };
        if !entry.restricted && !entry.whole && entry.bytes_restricted {
            judged.reasons.push(why(
                ReasonCode::RestrictedRecord,
                "",
                "it holds restricted data",
            ));
        }
        'paths: for path in [&entry.path, &entry.given] {
            let inside: Vec<usize> = self.registry.records_inside(path).collect();
            for other in inside {
                if other != index && !self.record_allowed(other)? {
                    judged.reasons.push(why(
                        ReasonCode::RestrictedRecord,
                        "",
                        "a withheld record lies inside it",
                    ));
                    break 'paths;
                }
            }
        }
        // At or around the job directories: what lies in them is judged by
        // its own job.
        for path in [&entry.path, &entry.given] {
            if self.job_of(path).is_none()
                && let Some(reason) = self.job_dirs_fail(path, None)?
            {
                judged.reasons.push(reason);
                break;
            }
        }
        Ok(judged)
    }

    /// The content ids whose files or artifact directory hold `record`'s
    /// bytes or path.
    pub(crate) fn content_ids_of(&self, record: &DatasetRecord) -> Result<Vec<String>> {
        let path = match self.registry.index_of(record) {
            Some(i) => self.registry.records[i].path.clone(),
            None => canonical(&record.source_path),
        };
        self.content_ids_at(record, &path)
    }

    fn content_ids_at(&self, record: &DatasetRecord, path: &Path) -> Result<Vec<String>> {
        let mut out = if self.bridge {
            self.lineage
                .content_ids_holding(&record.sha256)
                .map_err(refused)?
        } else {
            Vec::new()
        };
        if let Some((job, rest)) = self.job_and_rest(path)
            && let Ok(rel) = rest.strip_prefix("stages")
            && let Some(std::path::Component::Normal(stage)) = rel.components().next()
            && let Some(idx) = stage
                .to_str()
                .and_then(|s| s.split('-').next())
                .and_then(|d| d.parse::<i64>().ok())
            && let Some(hash) = self.lineage.artifact_at(&job, idx).map_err(refused)?
        {
            out.push(hash);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// The id of every dataset record the predicate withholds.
    pub(crate) fn withheld_record_ids(&self) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for index in 0..self.registry.records.len() {
            if !self.record_allowed(index)? {
                out.push(self.registry.records[index].record.id.clone());
            }
        }
        Ok(out)
    }

    /// The ids of the registry records a change at `path` may re-judge
    /// (§9): those at, inside or around it, as given and canonical.
    pub(crate) fn records_near(&self, path: &Path) -> Vec<String> {
        let mut forms = vec![path.to_path_buf()];
        let real = canonical(path);
        if real != path {
            forms.push(real);
        }
        let mut out: Vec<String> = Vec::new();
        for form in &forms {
            let indices = self
                .registry
                .records_at(form)
                .iter()
                .copied()
                .chain(self.registry.records_inside(form))
                .chain(self.registry.records_around(form));
            out.extend(indices.map(|i| self.registry.records[i].record.id.clone()));
        }
        out.sort();
        out.dedup();
        out
    }

    /// The id, bytes and path of each registry record that holds the bytes
    /// `sha256` (any case).
    pub(crate) fn records_holding(&self, sha256: &str) -> Vec<(String, String, PathBuf)> {
        self.registry
            .records_with_sha(sha256)
            .map(|entry| {
                (
                    entry.record.id.clone(),
                    entry.record.sha256.to_ascii_lowercase(),
                    entry.path.clone(),
                )
            })
            .collect()
    }

    /// The bytes and path of the registry record `id`, if it holds one.
    pub(crate) fn record_by_id(&self, id: &str) -> Option<(String, PathBuf)> {
        self.registry.by_id(id).map(|index| {
            let entry = &self.registry.records[index];
            (entry.record.sha256.to_ascii_lowercase(), entry.path.clone())
        })
    }

    /// The jobs whose directories hold `path`, under any spelling of the
    /// jobs root, as spelled and canonical: two when a path spelled inside
    /// one job's directory resolves into another's. Distinct, sorted.
    pub(crate) fn jobs_holding(&self, path: &Path) -> Vec<String> {
        let mut jobs: Vec<String> = path_forms(path)
            .iter()
            .filter_map(|form| self.job_of(form))
            .collect();
        jobs.sort();
        jobs.dedup();
        jobs
    }

    /// The directory of `job` under every spelling of the jobs root, each
    /// as it is spelled and canonical: what a read inside it names.
    pub(crate) fn job_dir_spellings(&self, job: &str) -> Vec<PathBuf> {
        if !safe_job_component(job) {
            return Vec::new();
        }
        let mut out: Vec<PathBuf> = Vec::new();
        for root in self.job_roots() {
            let dir = root.join(job);
            let real = canonical(&dir);
            out.push(dir);
            out.push(real);
        }
        out.sort();
        out.dedup();
        out
    }

    /// The ids of the registry records in the directory of `job`, under
    /// any spelling of the jobs root ([`job_of`](Self::job_of)).
    pub(crate) fn records_in_job(&self, job: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .registry
            .records
            .iter()
            .filter(|entry| {
                [&entry.path, &entry.given]
                    .iter()
                    .any(|path| self.job_of(path).as_deref() == Some(job))
            })
            .map(|entry| entry.record.id.clone())
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Every spelling of the dataset record `id` when the predicate
    /// withholds it ([`crate::custody::record_spellings`]); `None` when it
    /// is allowed or gone.
    pub(crate) fn withheld_record_spellings(&self, id: &str) -> Result<Option<Vec<String>>> {
        let Some(index) = self.registry.by_id(id) else {
            return Ok(None);
        };
        if self.record_allowed(index)? {
            return Ok(None);
        }
        Ok(Some(crate::custody::record_spellings(
            &self.registry.records[index].record,
        )))
    }

    /// Whether an export may name `record` (§6.4). A record the snapshot
    /// does not hold is unknown, and withheld.
    pub(crate) fn dataset_allowed(&self, record: &DatasetRecord) -> Result<bool> {
        match self.registry.index_of(record) {
            Some(index) => self.record_allowed(index),
            None => Ok(false),
        }
    }

    // ------------------------------------------------------------------
    // Models (§6.5)
    // ------------------------------------------------------------------

    pub(crate) fn model_allowed(&self, tenant: &str, hash: &str) -> Result<bool> {
        let registered = self.models.tenants_of(hash);
        let mine = !registered.is_empty() && registered.iter().all(|t| t == tenant);
        let tenant_ok = !tenant.is_empty() && tenant_label_internal(tenant);
        Ok(tenant_ok && mine && self.hash_verdict(hash)?.name_ok)
    }
}

/// §6.2 item 1 for a job only the index mirror holds (STATE-3): its
/// custody inputs went with its directory, so the index's run arguments
/// are held to what ingest or the prune mirrored of them (`texts`): every
/// string the arguments hold, keys included, is one of the strings its
/// launch and runtime inputs held. Arguments that do not parse, or that
/// hold a string none of them held, withhold the job, as arguments that
/// are none of its inputs withhold one with its directory.
fn mirror_args_rule(
    run: Option<&crate::lineage_db::RunRow>,
    texts: &[String],
    out: &mut Vec<Withholding>,
) {
    let Some(raw) = run.and_then(|run| run.args_json.as_deref()) else {
        return;
    };
    let Ok(args) = serde_json::from_str::<serde_json::Value>(raw) else {
        out.push(why(
            ReasonCode::Store,
            "/inputs_digest",
            "the index's run arguments do not parse",
        ));
        return;
    };
    let judged: std::collections::HashSet<&str> = texts.iter().map(String::as_str).collect();
    let unjudged = || {
        why(
            ReasonCode::Store,
            "/inputs_digest",
            "the index's run arguments hold a string none of the inputs its launch judged held",
        )
    };
    let mut pending: Vec<&serde_json::Value> = vec![&args];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::String(text) if !judged.contains(text.as_str()) => {
                out.push(unjudged());
                return;
            }
            serde_json::Value::Array(items) => pending.extend(items),
            serde_json::Value::Object(map) => {
                for (key, item) in map {
                    if !judged.contains(key.as_str()) {
                        out.push(unjudged());
                        return;
                    }
                    pending.push(item);
                }
            }
            _ => {}
        }
    }
}

/// Why a v2 record's effective custody is not Open (§5.3): its reasons,
/// each tightening's, and the judge floor.
fn effective_reasons(record: &CustodyRecordV2, log: &[LogEntry], out: &mut Vec<Withholding>) {
    let before = out.len();
    for reason in &record.reasons {
        out.push(why(reason.code, reason.pointer.clone(), "the launch judge"));
    }
    let mut judge = record.judge;
    for entry in log {
        let (what, reasons) = match entry {
            LogEntry::Tightened { reasons, .. } => ("tightened at runtime", reasons),
            LogEntry::Revoked { reasons, .. } => ("revoked by the sweep", reasons),
            LogEntry::Resumed {
                verdict: VerdictWord::Restricted,
                reasons,
                ..
            } => ("restricted on resume", reasons),
            LogEntry::Rejudged {
                verdict,
                judge: by,
                reasons,
                ..
            } => {
                judge = *by;
                if *verdict == VerdictWord::Open {
                    continue;
                }
                ("rejudged restricted", reasons)
            }
            LogEntry::Resumed { .. } | LogEntry::Attested { .. } => continue,
        };
        for reason in reasons {
            out.push(why(reason.code, reason.pointer.clone(), what));
        }
    }
    if judge < blut_types::trust::MIN_ACCEPTED_JUDGE {
        out.push(why(
            ReasonCode::Unjudgeable,
            "/judge",
            format!(
                "judged by judge {judge}, below the accepted floor {} \
                 (`blut export rejudge` reruns the current judge)",
                blut_types::trust::MIN_ACCEPTED_JUDGE
            ),
        ));
    }
    if out.len() == before {
        out.push(why(
            ReasonCode::WithheldJob,
            "/verdict",
            "its effective custody is restricted",
        ));
    }
}
