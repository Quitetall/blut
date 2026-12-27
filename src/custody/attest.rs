// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The owner's acts on a job's custody (docs/EXPORT_BOUNDARY.md §5.3,
//! §12): `blut export attest` and `blut export rejudge`. Each appends one
//! entry to the job's `custody.log.jsonl`; neither ever loosens a `marker`,
//! `tenant`, `restricted-record` or `withheld-job` reason, a `drifted`,
//! `unresolvable` or `store` one, or a tightening that gives no reasons
//! (`blut_types::trust::effective` holds to that whatever the log says).
//! Both are local CLI only, never the web.

use std::path::{Path, PathBuf};

use super::record::{append_log, read_inputs, read_log, read_record, read_runtime_inputs};
use super::{
    CustodyRecordV2, Judgement, LaunchBase, LaunchInputs, LogEntry, Read, Reason, ReasonCode,
    Verdict, VerdictWord,
};
use crate::error::{Result, TrainError};
use crate::export::{ExportBoundary, Stores};
use crate::lineage_db::LineageDb;
use crate::tenant::Tenant;

/// What a rejudge reruns the judge over: the inputs and bases the launch
/// persisted (§5.2), its runtime additions (`custody-inputs.d/`) after
/// them, and the log, whose tightenings the judge must find no longer
/// hold before it may answer Open.
pub struct Rejudging<'a> {
    pub job_id: &'a str,
    pub tenant: &'a Tenant,
    pub base: &'a LaunchBase,
    pub inputs: &'a LaunchInputs,
    pub record: &'a CustodyRecordV2,
    pub log: &'a [LogEntry],
}

/// The job directory of `job` under `stores`, which must exist.
fn job_dir(stores: &Stores, job: &str) -> Result<PathBuf> {
    if !crate::export::looks_like_job_id(job) {
        return Err(TrainError::other(format!("{job} is not a job id")));
    }
    let dir = stores.jobs.join(job);
    if !dir.is_dir() {
        return Err(TrainError::other(format!(
            "{job} has no job directory here: its custody log lives there"
        )));
    }
    Ok(dir)
}

/// The tenant the job in `dir` names: its record's, else its marker's, else
/// the flat namespace's (a legacy job minted before markers).
fn tenant_of(dir: &Path, record: Option<&CustodyRecordV2>) -> Result<String> {
    if let Some(record) = record {
        return Ok(record.tenant.clone());
    }
    let path = dir.join(blut_types::trust::TENANT_MARKER);
    match std::fs::read_to_string(&path) {
        Ok(text) => Ok(text.trim_end_matches(['\n', '\r']).to_string()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok("default".into()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The lineage index of `stores` for writing, when it exists.
fn lineage(stores: &Stores) -> Result<Option<LineageDb>> {
    match stores.lineage.try_exists() {
        Ok(true) => LineageDb::open_at(&stores.lineage).map(Some),
        Ok(false) => Ok(None),
        Err(source) => Err(TrainError::Io {
            path: stores.lineage.clone(),
            source,
        }),
    }
}

/// `blut export attest <job> --open --note TEXT`: open `job` on the owner's
/// word (§5.3). It may open a legacy job (no v2 record), or a v2 record
/// whose reasons are all `unknown-*`, `unjudgeable` or `bound`, in an open
/// tenant. Anything else is refused, and nothing is written. The entry,
/// with its note and who wrote it, stays in the job's log.
pub fn attest(stores: &Stores, job: &str, note: &str, by: &str) -> Result<VerdictWord> {
    if note.trim().is_empty() {
        return Err(TrainError::other(
            "an attestation needs --note: why the job may open",
        ));
    }
    let dir = job_dir(stores, job)?;
    let record = read_record(&dir)?;
    let mut log = read_log(&dir)?;
    let tenant = tenant_of(&dir, record.as_ref())?;
    if !crate::export::tenant_allowed(&tenant) || tenant.is_empty() {
        return Err(TrainError::other(format!(
            "attest {job}: its tenant '{tenant}' is restricted or not canonical; an attestation \
             never opens it"
        )));
    }
    let entry = LogEntry::Attested {
        at_unix: now_unix(),
        note: note.to_string(),
        by: by.to_string(),
    };
    log.push(entry.clone());
    if super::effective(record.as_ref(), &log) != VerdictWord::Open {
        return Err(TrainError::other(format!(
            "attest {job}: its record or log holds a reason an owner act never loosens \
             (marker, tenant, restricted-record, withheld-job, drifted, unresolvable or store), \
             or a tightening; nothing was written (`blut export why {job}` lists them)"
        )));
    }
    append_log(&dir, &entry)?;
    tracing::info!("custody: {job} attested open by {by}: {note}");
    if record.is_some()
        && let Some(lineage) = lineage(stores)?
    {
        lineage.set_custody_effective(job, VerdictWord::Open)?;
    }
    Ok(VerdictWord::Open)
}

/// The legacy jobs (no v2 record) a bulk attestation would open: minted
/// before `before` (`YYYYMMDD`), in `tenant` when given. `blut export attest
/// --before DATE --tenant T` prints them, and writes only with `--yes`.
pub fn attest_candidates(
    stores: &Stores,
    before: &str,
    tenant: Option<&str>,
) -> Result<Vec<String>> {
    let before: String = before.chars().filter(char::is_ascii_digit).collect();
    if before.len() != 8 {
        return Err(TrainError::other(
            "--before takes a date: YYYYMMDD or YYYY-MM-DD",
        ));
    }
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(&stores.jobs) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(source) => {
            return Err(TrainError::Io {
                path: stores.jobs.clone(),
                source,
            });
        }
    };
    for entry in entries.flatten() {
        let job = entry.file_name().to_string_lossy().into_owned();
        let dir = entry.path();
        if !crate::export::looks_like_job_id(&job) || !dir.is_dir() || job[..8] >= *before {
            continue;
        }
        if dir.join(super::CUSTODY_RECORD).exists() {
            continue;
        }
        if let Some(tenant) = tenant
            && tenant_of(&dir, None)? != tenant
        {
            continue;
        }
        out.push(job);
    }
    out.sort();
    Ok(out)
}

/// The judge `blut export rejudge` reruns until the launch judge is wired
/// in: it re-derives nothing from the leaves, so it can vouch only for a
/// record whose own verdict was Open by an accepted judge, and whose log
/// holds no tightening the last `Rejudged{open}` did not cover (one
/// appended while it judged included): whether a tightening's cause still
/// holds is what it cannot tell (AL-P1). Its
/// grants and reads are then revalidated by [`rejudge`]. Any other record
/// stays Restricted with its reasons and the log's, each log reason at
/// `/log/<entry><pointer>`.
pub fn recorded_judge(rejudging: &Rejudging<'_>) -> Result<Judgement> {
    let record = rejudging.record;
    let mut reasons = record.reasons.clone();
    if record.judge < blut_types::trust::MIN_ACCEPTED_JUDGE {
        reasons.push(Reason {
            code: ReasonCode::Unjudgeable,
            origin: None,
            pointer: "/judge".into(),
        });
    }
    let log = rejudging.log;
    let since = log
        .iter()
        .enumerate()
        .rev()
        .find_map(|(at, entry)| match entry {
            LogEntry::Rejudged {
                verdict: VerdictWord::Open,
                covers,
                ..
            } => Some(usize::try_from(*covers).unwrap_or(usize::MAX).min(at)),
            _ => None,
        })
        .unwrap_or(0);
    for (at, entry) in log.iter().enumerate().skip(since) {
        let held = match entry {
            LogEntry::Tightened { reasons, .. }
            | LogEntry::Revoked { reasons, .. }
            | LogEntry::Resumed {
                verdict: VerdictWord::Restricted,
                reasons,
                ..
            }
            | LogEntry::Rejudged {
                verdict: VerdictWord::Restricted,
                reasons,
                ..
            } => reasons,
            LogEntry::Resumed { .. } | LogEntry::Rejudged { .. } | LogEntry::Attested { .. } => {
                continue;
            }
        };
        for reason in held {
            reasons.push(Reason {
                code: reason.code,
                origin: reason.origin.clone(),
                pointer: format!("/log/{at}{}", reason.pointer),
            });
        }
        if held.is_empty() {
            // A tightening that gives no reasons may be anything.
            reasons.push(Reason {
                code: ReasonCode::WithheldJob,
                origin: None,
                pointer: format!("/log/{at}"),
            });
        }
    }
    let verdict = if reasons.is_empty() {
        Verdict::Open
    } else {
        Verdict::Restricted(reasons)
    };
    Ok(Judgement {
        verdict,
        grants: record.grants.clone(),
        reads: record.reads.clone(),
        leaves: Default::default(),
    })
}

/// `blut export rejudge <job>` (§5.3): rerun `judge` over the inputs and
/// bases the launch persisted, its runtime additions after them, and
/// append `Rejudged` with its verdict. An Open verdict stands only when
/// every grant and read it rests on holds against the stores now, every
/// read a runtime addition names does too, and every path read keeps the
/// stat identity recorded; otherwise the entry is Restricted with why. A
/// runtime addition that cannot be read refuses, and nothing is written.
/// The job's effective custody after it, which `effective` never loosens
/// past a reason of a kind no owner act loosens. A job it stops holding
/// Open marks the validation stale (§5.7), so the sidecars hold until a
/// sweep validates again.
pub fn rejudge(
    stores: &Stores,
    job: &str,
    by: &str,
    judge: &mut dyn FnMut(&Rejudging<'_>) -> Result<Judgement>,
) -> Result<VerdictWord> {
    let dir = job_dir(stores, job)?;
    let Some(record) = read_record(&dir)? else {
        return Err(TrainError::other(format!(
            "rejudge {job}: a legacy job persisted no inputs to judge (`blut export attest` \
             may open it)"
        )));
    };
    let stored = read_inputs(&dir, &record)?;
    let runtime = read_runtime_inputs(&dir)?;
    let runtime_reads = super::sweep::runtime_reads(&dir)?;
    let log = read_log(&dir)?;
    let mut inputs = LaunchInputs::default();
    for entry in stored
        .inputs
        .into_iter()
        .chain(runtime.into_iter().flat_map(|(_, _, file)| file.inputs))
    {
        inputs.push_staged(entry.origin, entry.value, entry.stage.as_deref());
    }
    let tenant = Tenant::parse(&record.tenant)
        .ok_or_else(|| TrainError::other(format!("rejudge {job}: its tenant does not parse")))?;
    let judgement = judge(&Rejudging {
        job_id: job,
        tenant: &tenant,
        base: &record.base,
        inputs: &inputs,
        record: &record,
        log: &log,
    })?;
    let index = lineage(stores)?;
    let held_open = super::effective(Some(&record), &log) == VerdictWord::Open
        || match &index {
            Some(lineage) => lineage
                .custody_row(job)?
                .is_some_and(|row| row.effective == VerdictWord::Open),
            None => false,
        };
    let (verdict, reasons) = match judgement.verdict {
        Verdict::Restricted(reasons) => (VerdictWord::Restricted, reasons),
        Verdict::Open => {
            let mut reasons = Vec::new();
            let recorded = record
                .reads
                .iter()
                .enumerate()
                .map(|(i, read)| (format!("/reads/{i}"), read));
            let added = runtime_reads
                .iter()
                .map(|(at, read)| (format!("/runtime/{at}"), read));
            for (pointer, read) in recorded.chain(added) {
                if let Read::Path {
                    value,
                    stat: Some(then),
                } = read
                {
                    let now = std::fs::metadata(value)
                        .ok()
                        .map(|meta| crate::datasets_db::stat_identity(&meta));
                    if now != Some(*then) {
                        reasons.push(Reason {
                            code: ReasonCode::Drifted,
                            origin: None,
                            pointer,
                        });
                    }
                }
            }
            let empty;
            let lineage = match &index {
                Some(lineage) => lineage,
                None => {
                    empty = LineageDb::empty()?;
                    &empty
                }
            };
            let boundary = ExportBoundary::open(lineage, stores)?;
            let failed = boundary
                .revalidate(job, &judgement.grants, &judgement.reads)?
                .into_iter()
                .chain(boundary.runtime_reads_fail(job, &runtime_reads)?);
            for failed in failed {
                reasons.push(Reason {
                    code: failed.code,
                    origin: None,
                    pointer: failed.pointer,
                });
            }
            if reasons.is_empty() {
                (VerdictWord::Open, reasons)
            } else {
                (VerdictWord::Restricted, reasons)
            }
        }
    };
    append_log(
        &dir,
        &LogEntry::Rejudged {
            at_unix: now_unix(),
            verdict,
            judge: super::JUDGE_VERSION,
            by: by.to_string(),
            covers: u32::try_from(log.len()).unwrap_or(u32::MAX),
            reasons,
        },
    )?;
    let effective = super::effective(Some(&record), &read_log(&dir)?);
    if let Some(lineage) = &index {
        lineage.set_custody_effective(job, effective)?;
    }
    if held_open && effective == VerdictWord::Restricted {
        // What rests on the job may rest on restricted data now, and no
        // store file changed to tell the sidecars (G15): the validation is
        // made stale, as after a runtime tightening, so every sidecar holds
        // until a sweep re-judges what rests on it (the command runs one).
        super::sweep::mark_stale(stores)?;
    }
    Ok(effective)
}

/// Every job with a v2 record under `stores`, for `blut export rejudge
/// --all`.
pub fn rejudgeable(stores: &Stores) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(&stores.jobs) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(source) => {
            return Err(TrainError::Io {
                path: stores.jobs.clone(),
                source,
            });
        }
    };
    for entry in entries.flatten() {
        let job = entry.file_name().to_string_lossy().into_owned();
        if crate::export::looks_like_job_id(&job)
            && entry.path().join(super::CUSTODY_RECORD).exists()
        {
            out.push(job);
        }
    }
    out.sort();
    Ok(out)
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
