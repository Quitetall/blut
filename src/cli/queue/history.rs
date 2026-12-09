// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue history`: the run-duration history estimates are built from (general runner, #141).
//!
//! It ingests the jobs that finished since the last ingest, then prints one
//! row per repository and workload: how many recorded runs ended done,
//! failed or cancelled, and the estimate the done ones give.

use std::collections::BTreeMap;

use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::queue::Estimate;
use serde::Serialize;

use crate::broker::history;

/// Schema tag of `blut queue history --json`.
const HISTORY_SCHEMA: &str = "blut.queue-history/v1";

/// Arguments of `blut queue history`.
#[derive(clap::Args, Debug)]
pub(crate) struct HistoryArgs {
    /// Only this repository, as recorded: the git remote URL the job was
    /// launched under, else its checkout path.
    #[arg(long)]
    pub repo: Option<String>,
    /// Only this workload: a node's label, else its stage name.
    #[arg(long)]
    pub workload: Option<String>,
    /// Print JSON.
    #[arg(long)]
    pub json: bool,
    /// Drop the history and rebuild it from the job directories first.
    /// Samples of jobs whose directories are gone are lost.
    #[arg(long)]
    pub rebuild: bool,
}

/// `blut queue history --json`.
#[derive(Debug, Serialize)]
struct HistoryView {
    schema: &'static str,
    keys: Vec<KeyView>,
}

/// One repository and workload.
#[derive(Debug, Serialize)]
struct KeyView {
    #[serde(skip_serializing_if = "Option::is_none")]
    repo: Option<String>,
    workload: String,
    done: u32,
    failed: u32,
    cancelled: u32,
    /// The estimate from this key's own done samples.
    estimate: Estimate,
    last_finished_unix_ms: u64,
}

/// Run `blut queue history`.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    args: HistoryArgs,
) -> anyhow::Result<()> {
    let jobs_dir = crate::paths::jobs_dir()?;
    if args.rebuild {
        history::rebuild(&jobs_dir)?;
    } else {
        history::ingest(&jobs_dir)?;
    }
    let samples = history::read_samples()?;
    let view = summarize(&samples, args.repo.as_deref(), args.workload.as_deref());
    if args.json {
        println!("{}", serde_json::to_string_pretty(&view)?);
    } else {
        print_table(&view.keys);
    }
    Ok(())
}

fn summarize(
    samples: &[DurationSample],
    repo: Option<&str>,
    workload: Option<&str>,
) -> HistoryView {
    let mut keys: BTreeMap<(Option<&str>, &str), KeyView> = BTreeMap::new();
    for sample in samples {
        if repo.is_some_and(|r| sample.repo.as_deref() != Some(r))
            || workload.is_some_and(|w| sample.workload != w)
        {
            continue;
        }
        let key = keys
            .entry((sample.repo.as_deref(), sample.workload.as_str()))
            .or_insert_with(|| KeyView {
                repo: sample.repo.clone(),
                workload: sample.workload.clone(),
                done: 0,
                failed: 0,
                cancelled: 0,
                estimate: Estimate::default(),
                last_finished_unix_ms: 0,
            });
        match sample.outcome {
            SampleOutcome::Done => key.done += 1,
            SampleOutcome::Failed => key.failed += 1,
            SampleOutcome::Cancelled => key.cancelled += 1,
            _ => {}
        }
        key.last_finished_unix_ms = key.last_finished_unix_ms.max(sample.finished_unix_ms);
    }
    let keys = keys
        .into_values()
        .map(|mut key| {
            key.estimate = history::key_estimate(samples, key.repo.as_deref(), &key.workload);
            key
        })
        .collect();
    HistoryView {
        schema: HISTORY_SCHEMA,
        keys,
    }
}

fn print_table(keys: &[KeyView]) {
    if keys.is_empty() {
        println!("no duration history yet: it grows as jobs finish");
        return;
    }
    let rows: Vec<[String; 4]> = keys
        .iter()
        .map(|key| {
            [
                key.workload.clone(),
                key.repo.clone().unwrap_or_else(|| "-".into()),
                format!("{}/{}/{}", key.done, key.failed, key.cancelled),
                describe(&key.estimate),
            ]
        })
        .collect();
    let header = ["WORKLOAD", "REPO", "DONE/FAILED/CANCELLED", "ESTIMATE"];
    let mut widths = header.map(str::len);
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let line = |cells: [&str; 4]| {
        format!(
            "{:<w0$}  {:<w1$}  {:<w2$}  {}",
            cells[0],
            cells[1],
            cells[2],
            cells[3],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
        )
    };
    println!("{}", line(header));
    for row in &rows {
        println!("{}", line([&row[0], &row[1], &row[2], &row[3]]));
    }
}

fn describe(estimate: &Estimate) -> String {
    match estimate {
        Estimate::Known {
            samples,
            median_ms,
            p80_ms,
            ..
        } => format!(
            "median {}, p80 {} ({samples} samples)",
            fmt_ms(*median_ms),
            fmt_ms(*p80_ms)
        ),
        other => other.to_string(),
    }
}

fn fmt_ms(ms: u64) -> String {
    match ms {
        0..1_000 => format!("{ms}ms"),
        1_000..60_000 => format!("{:.1}s", ms as f64 / 1000.0),
        _ => crate::human_duration::format_secs(ms.saturating_add(500) / 1000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_durations_print_at_a_readable_precision() {
        assert_eq!(fmt_ms(250), "250ms");
        assert_eq!(fmt_ms(2_049), "2.0s");
        assert_eq!(fmt_ms(61_400), "1m 1s");
    }

    #[test]
    fn history_summary_filters_and_counts_per_key() {
        let s = |job: &str, repo: Option<&str>, outcome, end| {
            let sample = DurationSample::new(job, 0, "w", outcome, 1000, end);
            match repo {
                Some(repo) => sample.with_repo(repo),
                None => sample,
            }
        };
        let samples = vec![
            s("a", Some("r"), SampleOutcome::Done, 5),
            s("b", Some("r"), SampleOutcome::Failed, 9),
            s("c", None, SampleOutcome::Done, 7),
        ];
        let all = summarize(&samples, None, None);
        assert_eq!(all.keys.len(), 2);
        assert_eq!(all.keys[0].repo, None);
        let only_r = summarize(&samples, Some("r"), Some("w"));
        assert_eq!(only_r.keys.len(), 1);
        let key = &only_r.keys[0];
        assert_eq!((key.done, key.failed, key.cancelled), (1, 1, 0));
        assert_eq!(key.last_finished_unix_ms, 9);
        assert_eq!(key.estimate, Estimate::no_history(1, 3));
        assert!(summarize(&samples, Some("x"), None).keys.is_empty());
    }
}
