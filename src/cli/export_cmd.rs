// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut export`: the box owner's commands on the export boundary
//! (docs/EXPORT_BOUNDARY.md §12): why something is withheld, an audit of
//! everything withheld, the owner's acts that may open a job (attest,
//! rejudge), the sweep, the migration and the open roots, and which names
//! may leave (`names`, which the track sidecar asks before a metric name or
//! a parameter key leaves the machine). Every one is local; none is a web
//! route, and none prints anything an export would carry.

use super::*;

#[derive(Subcommand, Debug)]
pub(super) enum ExportCommand {
    /// Why a job, hash or dataset record is withheld, with reason codes.
    ///
    /// Each reason names the JSON pointer into the job's custody.json it
    /// rests on.
    Why {
        /// A job id, a content hash, or a dataset record's id or name.
        id: String,
    },
    /// List every withheld job, artifact hash and dataset record.
    Audit,
    /// Which of the names on stdin, one per line, an export may show.
    ///
    /// A name may leave when it is a plain name (letters, digits, `_`, `.`,
    /// `/`, `-`; not an id) and no spelling of a record the allowlist
    /// withholds is found in it, as a word and without case: the rule every
    /// export holds a chosen name to. The track sidecar asks it before a
    /// metric name or a parameter key leaves the machine, and sends nothing
    /// when it gets no answer. Stores that cannot be read answer nothing.
    Names {
        /// Print `{"schema": "blut.export-names/v1", "open": [...]}`.
        #[arg(long)]
        json: bool,
    },
    /// Rerun the judge over a job's persisted inputs and record its verdict.
    Rejudge {
        /// The job (omit with --all).
        job: Option<String>,
        /// Every job with a v2 custody record.
        #[arg(long, conflicts_with = "job")]
        all: bool,
    },
    /// Open a job on the owner's word, with a note kept in its log.
    ///
    /// A legacy job, or one withheld only for reasons an owner may loosen.
    /// With --before, every legacy job minted before a date, listed first
    /// and written only with --yes.
    Attest {
        /// The job (omit with --before).
        job: Option<String>,
        /// Required: the attestation opens the job.
        #[arg(long)]
        open: bool,
        /// Why the job may open (kept in its custody log).
        #[arg(long)]
        note: String,
        /// Every legacy job minted before this date (YYYYMMDD).
        #[arg(long, conflicts_with = "job")]
        before: Option<String>,
        /// With --before: only jobs of this tenant.
        #[arg(long, requires = "before")]
        tenant: Option<String>,
    },
    /// Revoke the Open jobs registry changes affect; validate the stores.
    Sweep {
        /// Only the jobs the changes since the last validation affect.
        #[arg(long)]
        quick: bool,
    },
    /// Install the custody tables and mark every legacy job restricted.
    ///
    /// Then validate the stores for the sidecars. Running it again changes
    /// nothing more.
    Migrate,
    /// Manage the folders and URL prefixes a launch may read openly.
    OpenRoot {
        #[command(subcommand)]
        cmd: OpenRootCommand,
    },
}

#[derive(Subcommand, Debug)]
pub(super) enum OpenRootCommand {
    /// Declare an open root.
    Add {
        /// An absolute folder, or with --url a URL prefix.
        value: String,
        /// The value is a URL prefix.
        #[arg(long)]
        url: bool,
        /// Why it is open.
        #[arg(long)]
        note: Option<String>,
    },
    /// Remove an open root.
    Rm {
        /// The folder or URL prefix, as listed.
        value: String,
        /// The value is a URL prefix.
        #[arg(long)]
        url: bool,
    },
    /// List the open roots, the built-in ones first.
    List,
}

/// Who an owner act is by: the login running it.
fn actor() -> String {
    std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .unwrap_or_else(|_| "owner".into())
}

/// A reason code as the records spell it (`restricted-record`).
fn code_word(code: crate::custody::ReasonCode) -> String {
    serde_json::to_value(code)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{code:?}"))
}

/// The lines `blut export why` prints for `reasons`: one per reason, its
/// code, its JSON pointer (`-` for the whole) and what failed.
pub(super) fn why_lines(id: &str, reasons: &[crate::export::Withholding]) -> String {
    if reasons.is_empty() {
        return format!("{id}: allowed\n");
    }
    let mut text = format!("{id}: withheld\n");
    for reason in reasons {
        let pointer = if reason.pointer.is_empty() {
            "-"
        } else {
            reason.pointer.as_str()
        };
        text.push_str(&format!(
            "  {:<18} {:<14} {}\n",
            code_word(reason.code),
            pointer,
            reason.detail
        ));
    }
    text
}

/// The text `blut export audit` prints.
pub(super) fn audit_lines(audit: &crate::export::Audit) -> String {
    let mut text = String::new();
    for (title, rows) in [
        ("jobs", &audit.jobs),
        ("hashes", &audit.hashes),
        ("records", &audit.records),
    ] {
        text.push_str(&format!("withheld {title}: {}\n", rows.len()));
        for (id, reasons) in rows {
            let codes: Vec<String> = reasons.iter().map(|r| code_word(r.code)).collect();
            text.push_str(&format!("  {id}  {}\n", codes.join(",")));
        }
    }
    text
}

/// The schema of `blut export names --json`.
pub(crate) const EXPORT_NAMES_SCHEMA: &str = "blut.export-names/v1";

/// The most bytes of names `blut export names` reads.
const NAMES_INPUT_MAX: u64 = 4 << 20;

/// The names of `asked` an export may show, sorted and once each: those
/// [`crate::export::ExportBoundary::admit_name`] admits as a parameter key
/// or metric name (`Name<Ident>`; docs/EXPORT_BOUNDARY.md §9, G1). The
/// withheld spellings are read first, so stores that cannot be read refuse
/// the whole answer rather than admit nothing by name.
fn open_names<'a>(
    boundary: &crate::export::ExportBoundary<'_>,
    asked: impl IntoIterator<Item = &'a str>,
) -> crate::error::Result<Vec<String>> {
    boundary.withheld_names()?;
    let open: std::collections::BTreeSet<String> = asked
        .into_iter()
        .filter_map(|name| boundary.admit_name::<blut_types::cloud::Ident>(name))
        .map(|name| name.as_str().to_string())
        .collect();
    Ok(open.into_iter().collect())
}

/// The boundary over this host's stores, for a local view: a refusal says
/// why (the owner's own command), never the bare export refusal.
fn local_boundary<T>(
    f: impl FnOnce(&crate::export::ExportBoundary<'_>) -> crate::error::Result<T>,
) -> Result<T> {
    let local =
        |error: crate::error::TrainError| anyhow!("{}", crate::export::refusal_reason(&error));
    let stores = crate::export::Stores::from_env().map_err(local)?;
    let lineage = match stores.open_lineage().map_err(local)? {
        Some(db) => db,
        None => crate::lineage_db::LineageDb::empty().map_err(local)?,
    };
    let boundary = crate::export::ExportBoundary::open(&lineage, &stores).map_err(local)?;
    f(&boundary).map_err(local)
}

pub(super) fn run_export_cmd(cmd: ExportCommand, yes: bool) -> Result<()> {
    let stores = || crate::export::Stores::from_env().map_err(|e| anyhow!("{e}"));
    match cmd {
        ExportCommand::Why { id } => {
            let reasons = local_boundary(|b| b.why(&id))?;
            print!("{}", why_lines(&id, &reasons));
        }
        ExportCommand::Audit => {
            let audit = local_boundary(|b| b.audit())?;
            print!("{}", audit_lines(&audit));
        }
        ExportCommand::Names { json } => {
            use std::io::Read as _;
            let mut asked = String::new();
            std::io::stdin()
                .lock()
                .take(NAMES_INPUT_MAX)
                .read_to_string(&mut asked)
                .map_err(|e| anyhow!("read the names on stdin: {e}"))?;
            let open = local_boundary(|b| open_names(b, asked.lines()))?;
            if json {
                super::json_out::emit_list(EXPORT_NAMES_SCHEMA, "open", &open)?;
            } else {
                for name in &open {
                    println!("{name}");
                }
            }
        }
        ExportCommand::Rejudge { job, all } => {
            let stores = stores()?;
            let jobs = match (job, all) {
                (Some(job), false) => vec![job],
                (None, true) => {
                    crate::custody::attest::rejudgeable(&stores).map_err(|e| anyhow!("{e}"))?
                }
                _ => return Err(anyhow!("give a job, or --all")),
            };
            let by = actor();
            let mut restricted = false;
            for job in jobs {
                let effective = crate::custody::attest::rejudge(
                    &stores,
                    &job,
                    &by,
                    &mut crate::custody::attest::recorded_judge,
                )
                .map_err(|e| anyhow!("{e}"))?;
                let word = match effective {
                    crate::custody::VerdictWord::Open => "open",
                    crate::custody::VerdictWord::Restricted => {
                        restricted = true;
                        "restricted"
                    }
                };
                println!("{job}: {word}");
            }
            if restricted {
                // G15: re-judge what rests on the jobs found restricted
                // and validate again; until then the sidecars hold.
                crate::custody::sweep::sweep(&stores, crate::custody::sweep::Mode::Quick).map_err(
                    |e| {
                        anyhow!(
                            "{e}; the sidecars hold until `blut export sweep` validates the stores"
                        )
                    },
                )?;
            }
        }
        ExportCommand::Attest {
            job,
            open,
            note,
            before,
            tenant,
        } => {
            if !open {
                return Err(anyhow!("an attestation opens a job: pass --open"));
            }
            let stores = stores()?;
            let by = actor();
            let jobs = match (job, before) {
                (Some(job), None) => vec![job],
                (None, Some(before)) => {
                    let jobs = crate::custody::attest::attest_candidates(
                        &stores,
                        &before,
                        tenant.as_deref(),
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                    if !yes {
                        for job in &jobs {
                            println!("would open {job}");
                        }
                        println!(
                            "{} legacy job(s); nothing was written: pass --yes to open them",
                            jobs.len()
                        );
                        return Ok(());
                    }
                    jobs
                }
                _ => return Err(anyhow!("give a job, or --before DATE")),
            };
            for job in jobs {
                crate::custody::attest::attest(&stores, &job, &note, &by)
                    .map_err(|e| anyhow!("{e}"))?;
                println!("{job}: attested open");
            }
            let swept = crate::custody::sweep::sweep(&stores, crate::custody::sweep::Mode::Quick)
                .map_err(|e| anyhow!("{e}"))?;
            print_swept(&swept);
        }
        ExportCommand::Sweep { quick } => {
            let mode = if quick {
                crate::custody::sweep::Mode::Quick
            } else {
                crate::custody::sweep::Mode::Full
            };
            let swept =
                crate::custody::sweep::sweep(&stores()?, mode).map_err(|e| anyhow!("{e}"))?;
            print_swept(&swept);
        }
        ExportCommand::Migrate => {
            let migrated =
                crate::custody::sweep::migrate(&stores()?).map_err(|e| anyhow!("{e}"))?;
            println!(
                "custody tables and triggers installed; {} legacy custody word(s) rewritten \
                 to restricted",
                migrated.rewritten.len()
            );
            print_swept(&migrated.swept);
        }
        ExportCommand::OpenRoot { cmd } => run_open_root(&stores()?, cmd)?,
    }
    Ok(())
}

fn print_swept(swept: &crate::custody::sweep::Swept) {
    for job in &swept.revoked {
        println!("revoked {job}");
    }
    println!(
        "swept {} job(s){}; {}",
        swept.checked,
        if swept.full { " (full)" } else { "" },
        if swept.validated {
            "the stores are validated for the sidecars"
        } else {
            "the stores are NOT validated: the sidecars hold (run `blut export migrate`)"
        }
    );
}

fn run_open_root(stores: &crate::export::Stores, cmd: OpenRootCommand) -> Result<()> {
    use crate::custody::roots::{self, RootKind};
    let kind = |url: bool| if url { RootKind::Url } else { RootKind::Path };
    match cmd {
        OpenRootCommand::Add { value, url, note } => {
            let value = roots::normalize(
                kind(url),
                &value,
                &[stores.jobs.clone(), stores.data.clone()],
            )
            .map_err(|e| anyhow!("{e}"))?;
            let conn = crate::datasets_db::open_at(&stores.datasets).map_err(|e| anyhow!("{e}"))?;
            roots::add(&conn, kind(url), &value, note.as_deref()).map_err(|e| anyhow!("{e}"))?;
            crate::custody::sweep::after_write(&conn);
            println!("open root {value} added");
        }
        OpenRootCommand::Rm { value, url } => {
            let conn = crate::datasets_db::open_at(&stores.datasets).map_err(|e| anyhow!("{e}"))?;
            let removed = roots::remove(&conn, kind(url), &value).map_err(|e| anyhow!("{e}"))?;
            if !removed {
                return Err(anyhow!("no open root {value}"));
            }
            crate::custody::sweep::after_write(&conn);
            println!("open root {value} removed");
        }
        OpenRootCommand::List => {
            let conn = crate::datasets_db::open_read_only_at(&stores.datasets)
                .map_err(|e| anyhow!("{e}"))?;
            for root in roots::list(conn.as_ref()).map_err(|e| anyhow!("{e}"))? {
                let kind = match root.kind {
                    RootKind::Path => "path",
                    RootKind::Url => "url",
                };
                let origin = if root.builtin { "built-in" } else { "declared" };
                match root.note {
                    Some(note) => println!("{kind}\t{origin}\t{}\t{note}", root.value),
                    None => println!("{kind}\t{origin}\t{}", root.value),
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the track sidecar asks before a name leaves (owner decision
    /// 2026-12-26): a plain name leaves; one that holds a withheld record's
    /// spelling as a word, in any case, does not, nor one that is no plain
    /// name. Each open name is answered once, sorted.
    #[test]
    fn export_names_admits_only_open_plain_names() {
        let dir = tempfile::tempdir().unwrap();
        let stores = crate::export::Stores::under(dir.path());
        std::fs::create_dir_all(&stores.jobs).unwrap();
        let lineage = crate::lineage_db::LineageDb::open_at(&stores.lineage).unwrap();
        let ward = dir.path().join("srv/ward7");
        std::fs::create_dir_all(&ward).unwrap();
        std::fs::write(ward.join("rec.edf"), "eeg").unwrap();
        let record = crate::datasets_db::DatasetRecord {
            id: "id-ward7".into(),
            name: "ward7".into(),
            kind: "jsonl".into(),
            source_path: std::fs::canonicalize(&ward).unwrap(),
            sha256: "7".repeat(64),
            n_examples: 1,
            n_tokens: None,
            created_at: 1,
            metadata: Some(r#"{"clinical":true}"#.into()),
        };
        let registry = crate::datasets_db::open_at(&stores.datasets).unwrap();
        crate::datasets_db::add(&registry, &record).unwrap();
        drop(registry);
        let boundary = crate::export::ExportBoundary::open(&lineage, &stores).unwrap();
        let asked = [
            "train/loss",
            "ward7_loss",
            "data/WARD7",
            "Ward7.v2",
            "reward7",
            "lr",
            "lr",
            "two words",
            "20261201-100100-000000001",
        ];
        assert_eq!(
            open_names(&boundary, asked).unwrap(),
            ["lr", "reward7", "train/loss"]
        );
    }
}
