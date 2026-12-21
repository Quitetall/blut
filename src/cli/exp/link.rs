// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp link`: records where a tracker mirrors a run. `blut-track` calls
//! it. Written by package EX-sinks-core.
//!
//! A link is one `tracker_linked` line in `exp-ledger.jsonl`, keyed by
//! (tenant, root run, sink): a `plan resume` attempt `<job>~a2` continues the
//! tracker run of `<job>` (D12). The check and the append happen under the
//! ledger's lock ([`ExpLedger::update`]), so two callers cannot both link:
//!
//! - the same (tenant, root run, sink, external id) is a no-op;
//! - another external id for the same (tenant, root run, sink) is refused.

use anyhow::Result;
use blut_types::experiment::{ExpRecord, TrackerLinked};
use serde_json::{Value, json};

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::error::TrainError;
use crate::exp::ledger::{ExpLedger, ExpLedgerRead};
use crate::framework::Catalog;
use crate::tenant::Tenant;

/// Arguments of `exp link`.
#[derive(clap::Args, Debug)]
pub(crate) struct LinkArgs {
    /// The run, as the run ledger names it (a resumed attempt ends in `~a<n>`).
    #[arg(long)]
    run_uid: String,
    /// Its first attempt, the job id. Default: `--run-uid` without `~a<n>`.
    #[arg(long)]
    root_run_uid: Option<String>,
    /// The configured sink, as `track.toml` names it.
    #[arg(long)]
    sink: String,
    /// What kind of tracker the sink is, e.g. `mlflow`.
    #[arg(long)]
    sink_kind: String,
    /// The run's id in the tracker.
    #[arg(long)]
    external_id: String,
    /// The run's page in the tracker.
    #[arg(long)]
    url: Option<String>,
    /// The experiment the run belongs to.
    #[arg(long)]
    experiment: Option<String>,
    /// The owning tenant.
    #[arg(long, default_value = "default")]
    tenant: String,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

/// What `exp link` did.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Linked {
    /// The link as it stands in the ledger.
    pub(crate) record: TrackerLinked,
    /// Whether this call appended it; `false` when it was there already.
    pub(crate) appended: bool,
}

impl Linked {
    fn to_json(&self) -> Value {
        json!({
            "appended": self.appended,
            "link": self.record,
        })
    }
}

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

pub(crate) async fn run(_reg: &Catalog, args: LinkArgs) -> Result<()> {
    let ledger = ExpLedger::at(ExpLedger::default_path()?);
    let linked = link(&ledger, &args, crate::exp::champion::now_unix())?;
    if args.json {
        crate::cli::json_out::emit("blut.exp-link-result/v1", linked.to_json())?;
    } else if linked.appended {
        println!(
            "linked {} to {} run {}",
            linked.record.run_uid, linked.record.sink, linked.record.external_id
        );
    } else {
        println!(
            "{} is linked to {} run {} already",
            linked.record.root_run_uid, linked.record.sink, linked.record.external_id
        );
    }
    Ok(())
}

/// A sink, sink kind or run id: what `track.toml` and the run ledger allow.
fn plain(what: &str, value: &str) -> Result<()> {
    let ok = !value.is_empty()
        && value.len() <= 256
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~'));
    if ok {
        Ok(())
    } else {
        Err(usage(format!("--{what} {value:?} is not a plain name")))
    }
}

/// The root of `run_uid`: without a trailing `~a<n>`.
fn root_of(run_uid: &str) -> &str {
    match run_uid.rsplit_once("~a") {
        Some((root, n))
            if !root.is_empty() && !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) =>
        {
            root
        }
        _ => run_uid,
    }
}

/// Record `args` in `ledger`, at `now` (Unix seconds).
pub(crate) fn link(ledger: &ExpLedger, args: &LinkArgs, now: i64) -> Result<Linked> {
    let tenant = Tenant::parse(&args.tenant)
        .ok_or_else(|| usage(format!("--tenant {} is not a tenant", args.tenant)))?
        .to_string();
    plain("run-uid", &args.run_uid)?;
    let root = args
        .root_run_uid
        .clone()
        .unwrap_or_else(|| root_of(&args.run_uid).to_string());
    plain("root-run-uid", &root)?;
    if args.run_uid != root && root_of(&args.run_uid) != root {
        return Err(usage(format!(
            "--run-uid {} is not an attempt of --root-run-uid {root}",
            args.run_uid
        )));
    }
    plain("sink", &args.sink)?;
    plain("sink-kind", &args.sink_kind)?;
    let external_id = args.external_id.trim();
    if external_id.is_empty()
        || external_id.len() > 512
        || external_id.chars().any(char::is_control)
    {
        return Err(usage("--external-id must be non-empty text"));
    }
    if let Some(url) = &args.url
        && (url.len() > 2048 || url.chars().any(char::is_control))
    {
        return Err(usage("--url must be one line"));
    }
    if let Some(exp) = &args.experiment {
        plain("experiment", exp)?;
    }
    let record = TrackerLinked::new(
        tenant,
        now,
        args.run_uid.clone(),
        args.sink.clone(),
        args.sink_kind.clone(),
        external_id,
    )
    .with_root_run_uid(root)
    .with_experiment(args.experiment.clone())
    .with_url(args.url.clone());
    Ok(ledger.update(|read| decide(read, record))?)
}

/// The link already in `read` for `record`'s (tenant, root run, sink), if any.
fn existing<'a>(read: &'a ExpLedgerRead, record: &TrackerLinked) -> Option<&'a TrackerLinked> {
    read.records.iter().find_map(|r| match r {
        ExpRecord::TrackerLinked(l)
            if l.tenant == record.tenant
                && l.root_run_uid == record.root_run_uid
                && l.sink == record.sink =>
        {
            Some(l)
        }
        _ => None,
    })
}

fn decide(
    read: &ExpLedgerRead,
    record: TrackerLinked,
) -> crate::error::Result<(Vec<ExpRecord>, Linked)> {
    match existing(read, &record) {
        Some(earlier) if earlier.external_id == record.external_id => Ok((
            Vec::new(),
            Linked {
                record: earlier.clone(),
                appended: false,
            },
        )),
        Some(earlier) => Err(TrainError::other(format!(
            "{} is linked to {} run {} already; refusing to link it to {}",
            record.root_run_uid, record.sink, earlier.external_id, record.external_id
        ))),
        None => Ok((
            vec![record.clone().into()],
            Linked {
                record,
                appended: true,
            },
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::exit::exit_code_of;

    fn ledger() -> (tempfile::TempDir, ExpLedger) {
        let dir = tempfile::tempdir().unwrap();
        let ledger = ExpLedger::at(dir.path().join("exp-ledger.jsonl"));
        (dir, ledger)
    }

    fn args(run_uid: &str, external_id: &str) -> LinkArgs {
        LinkArgs {
            run_uid: run_uid.into(),
            root_run_uid: None,
            sink: "lab".into(),
            sink_kind: "mlflow".into(),
            external_id: external_id.into(),
            url: Some("http://127.0.0.1:5000/#/experiments/1/runs/abc".into()),
            experiment: Some("lr".into()),
            tenant: "research".into(),
            json: true,
        }
    }

    fn links(ledger: &ExpLedger) -> Vec<TrackerLinked> {
        ledger
            .read()
            .unwrap()
            .records
            .into_iter()
            .filter_map(|r| match r {
                ExpRecord::TrackerLinked(l) => Some(l),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_same_link_twice_is_one_record() {
        let (_dir, ledger) = ledger();
        let first = link(&ledger, &args("20261210-120000-1", "abc"), 10).unwrap();
        assert!(first.appended);
        assert_eq!(first.record.root_run_uid, "20261210-120000-1");
        assert_eq!(first.record.tenant, "research");
        let again = link(&ledger, &args("20261210-120000-1", "abc"), 20).unwrap();
        assert!(!again.appended);
        assert_eq!(again.record.at_unix, 10, "the earlier record is reported");
        assert_eq!(links(&ledger).len(), 1);
    }

    #[test]
    fn a_resumed_attempt_shares_its_roots_link() {
        let (_dir, ledger) = ledger();
        link(&ledger, &args("20261210-120000-1", "abc"), 10).unwrap();
        let attempt = link(&ledger, &args("20261210-120000-1~a2", "abc"), 20).unwrap();
        assert!(!attempt.appended);
        assert_eq!(links(&ledger).len(), 1);
    }

    #[test]
    fn another_external_id_for_the_same_sink_is_refused() {
        let (_dir, ledger) = ledger();
        link(&ledger, &args("20261210-120000-1", "abc"), 10).unwrap();
        let err = link(&ledger, &args("20261210-120000-1~a2", "def"), 20).unwrap_err();
        assert!(format!("{err:#}").contains("refusing"), "{err:#}");
        assert_eq!(exit_code_of(&err), 1);
        assert_eq!(links(&ledger).len(), 1);
        // Another sink, or another tenant, is another link.
        let mut other = args("20261210-120000-1", "def");
        other.sink = "lab2".into();
        assert!(link(&ledger, &other, 30).unwrap().appended);
        let mut other = args("20261210-120000-1", "def");
        other.tenant = "research/vision".into();
        assert!(link(&ledger, &other, 30).unwrap().appended);
        assert_eq!(links(&ledger).len(), 3);
    }

    #[test]
    fn bad_arguments_are_usage_errors_and_write_nothing() {
        let (_dir, ledger) = ledger();
        let mut bad = args("20261210-120000-1", "abc");
        bad.tenant = "a/b/c".into();
        assert_eq!(exit_code_of(&link(&ledger, &bad, 1).unwrap_err()), 2);
        let mut bad = args("20261210-120000-1", "abc");
        bad.sink = "no spaces".into();
        assert_eq!(exit_code_of(&link(&ledger, &bad, 1).unwrap_err()), 2);
        let mut bad = args("20261210-120000-1~a2", "abc");
        bad.root_run_uid = Some("20261210-999999-9".into());
        assert_eq!(exit_code_of(&link(&ledger, &bad, 1).unwrap_err()), 2);
        let bad = args("20261210-120000-1", "  ");
        assert_eq!(exit_code_of(&link(&ledger, &bad, 1).unwrap_err()), 2);
        assert!(links(&ledger).is_empty());
    }

    #[test]
    fn root_of_strips_only_an_attempt_suffix() {
        assert_eq!(root_of("job~a2"), "job");
        assert_eq!(root_of("job~a12"), "job");
        assert_eq!(root_of("job"), "job");
        assert_eq!(root_of("job~ax"), "job~ax");
        assert_eq!(root_of("~a2"), "~a2");
    }

    #[test]
    fn json_names_whether_it_appended() {
        let (_dir, ledger) = ledger();
        let linked = link(&ledger, &args("20261210-120000-1", "abc"), 10).unwrap();
        let value = linked.to_json();
        assert_eq!(value["appended"], true);
        assert_eq!(value["link"]["external_id"], "abc");
        assert_eq!(value["link"]["sink_kind"], "mlflow");
        assert_eq!(value["link"]["experiment"], "lr");
    }
}
