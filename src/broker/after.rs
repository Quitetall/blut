// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `--after JOB` (0.4 scheduling track, docs/HOST_SCHEDULING.md, section
//! S3-after): a ticket waits, holding its place, until the jobs it names have
//! finished.
//!
//! Each poll reads every named job's state from the jobs directory:
//! - running, queued or paused: a [`HoldKind::Dependency`] hold with rule
//!   `after:<job>`. An external hold: the ticket keeps its place and reserves
//!   nothing;
//! - done: no hold;
//! - failed or cancelled: the ticket is refused (`dependency <job> failed`)
//!   and an `after_failed` record goes to `events.jsonl`;
//! - no such job: refused, so a typo never waits forever;
//! - a cycle among the live jobs reachable through `--after` (read from each
//!   job's `launch.json`): refused, because none of them could ever start.
//!
//! A live job whose recorded driver is gone (a crash, `kill -9`) counts as
//! failed, as in `blut jobs`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use blut_types::admission::{HoldKind, HoldReason};
use blut_types::sched::{EVENT_AFTER_FAILED, TicketMeta};
use serde::Deserialize;

use crate::jobs::JobState;

/// The rule prefix of a dependency hold: `after:<job>`.
pub(crate) const AFTER_RULE: &str = "after:";

/// How many `launch.json` files the cycle search reads at most; past that it
/// stops and reports no cycle.
const MAX_WALK: usize = 4096;

/// The `Dependency` holds of a ticket carrying `meta` at `now_ms`; `Err`
/// refuses it: a job it waits for failed or was cancelled, does not exist,
/// or the jobs wait for each other in a cycle.
pub(crate) fn holds(meta: &TicketMeta, now_ms: u64) -> Result<Vec<HoldReason>, String> {
    if meta.after.is_empty() {
        return Ok(Vec::new());
    }
    let jobs = crate::paths::jobs_dir().map_err(|e| format!("--after: {e}"))?;
    let me = crate::jobs::current_job_id();
    check(&jobs, me.as_deref(), &meta.after).map_err(|refusal| {
        if let Refusal::Failed { job, state } = &refusal {
            record_failed(me.as_deref(), job, *state, now_ms);
        }
        refusal.to_string()
    })
}

/// Why a ticket with `--after` is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No job of that id exists.
    Unknown(String),
    /// The job finished failed or cancelled.
    Failed { job: String, state: JobState },
    /// The jobs wait for each other: the path from one back to itself.
    Cycle(Vec<String>),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown(job) => write!(f, "--after {job}: no such job"),
            Self::Failed {
                job,
                state: JobState::Failed,
            } => write!(f, "dependency {job} failed"),
            Self::Failed { job, state } => {
                write!(f, "dependency {job} failed ({})", state.as_str())
            }
            Self::Cycle(path) => write!(f, "--after: dependency cycle {}", path.join(" -> ")),
        }
    }
}

/// [`holds`] against the jobs directory `jobs`, for the job `me` (when
/// known) waiting for `after`. Reads files only; writes nothing.
pub(crate) fn check(
    jobs: &Path,
    me: Option<&str>,
    after: &[String],
) -> Result<Vec<HoldReason>, Refusal> {
    let mut live = Vec::new();
    for job in unique(after) {
        let state = state_of(jobs, job).ok_or_else(|| Refusal::Unknown(job.to_string()))?;
        match state {
            JobState::Done => {}
            JobState::Failed | JobState::Cancelled => {
                return Err(Refusal::Failed {
                    job: job.to_string(),
                    state,
                });
            }
            _ => live.push((job, state)),
        }
    }
    if let Some(cycle) = find_cycle(jobs, me, after) {
        return Err(Refusal::Cycle(cycle));
    }
    Ok(live
        .into_iter()
        .map(|(job, state)| {
            HoldReason::new(format!("{AFTER_RULE}{job}"), HoldKind::Dependency)
                .with_resource("job")
                .with_reason(format!("waits for job {job} ({})", state.as_str()))
        })
        .collect())
}

/// `after` without repeats, in order.
fn unique(after: &[String]) -> Vec<&str> {
    let mut seen = BTreeSet::new();
    after
        .iter()
        .map(String::as_str)
        .filter(|job| seen.insert(*job))
        .collect()
}

/// The directory of job `id` under `jobs`, when `id` is a plain name and the
/// directory exists.
fn job_dir(jobs: &Path, id: &str) -> Option<PathBuf> {
    let plain = !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains(['/', '\\'])
        && Path::new(id).file_name().is_some_and(|n| n == id);
    plain.then(|| jobs.join(id)).filter(|dir| dir.is_dir())
}

/// The state of job `id`, `None` when there is no such job. A job without a
/// state file yet is running (its launch is still writing it); a live job
/// whose driver (or, without one, whose trainer pid) is definitely gone is
/// failed.
fn state_of(jobs: &Path, id: &str) -> Option<JobState> {
    let dir = job_dir(jobs, id)?;
    let state = std::fs::read_to_string(dir.join("state"))
        .ok()
        .and_then(|body| JobState::parse_label(&body))
        .unwrap_or(JobState::Running);
    if state.is_live() && gone(&dir) {
        return Some(JobState::Failed);
    }
    Some(state)
}

#[cfg(unix)]
fn gone(dir: &Path) -> bool {
    match crate::jobs::read_driver_info_at(dir) {
        Ok(Some(driver)) => !crate::python_kill::identity_alive(&driver.identity),
        Ok(None) => std::fs::read_to_string(dir.join("pid"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .is_some_and(|pid| {
                matches!(
                    crate::python_kill::pid_alive(pid),
                    crate::python_kill::PidStatus::Gone
                )
            }),
        Err(_) => false,
    }
}

/// Off Unix liveness cannot be probed, so a job is never reported gone.
#[cfg(not(unix))]
fn gone(_dir: &Path) -> bool {
    false
}

/// The `--after` list in job `id`'s `launch.json` (empty without one).
fn after_of(jobs: &Path, id: &str) -> Vec<String> {
    #[derive(Deserialize, Default)]
    struct Launch {
        #[serde(default)]
        ticket: TicketMeta,
    }
    let Some(dir) = job_dir(jobs, id) else {
        return Vec::new();
    };
    std::fs::read(dir.join(crate::cli::launch_options::LAUNCH_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Launch>(&bytes).ok())
        .map(|launch| launch.ticket.after)
        .unwrap_or_default()
}

/// A cycle among the live jobs reachable from `after` through each job's
/// `--after`, as the path from a job back to itself. `me` (the waiting job,
/// when known) waits for `after` whatever its own files say.
fn find_cycle(jobs: &Path, me: Option<&str>, after: &[String]) -> Option<Vec<String>> {
    struct Walk<'a> {
        jobs: &'a Path,
        me: Option<&'a str>,
        after: &'a [String],
        done: BTreeSet<String>,
        stack: Vec<String>,
        read: usize,
    }
    impl Walk<'_> {
        fn edges(&mut self, job: &str) -> Vec<String> {
            if Some(job) == self.me {
                return self.after.to_vec();
            }
            // A finished job waits for nothing: no cycle runs through it.
            if !state_of(self.jobs, job).is_some_and(JobState::is_live) {
                return Vec::new();
            }
            self.read += 1;
            after_of(self.jobs, job)
        }

        fn visit(&mut self, job: &str) -> Option<Vec<String>> {
            if let Some(at) = self.stack.iter().position(|j| j == job) {
                let mut cycle = self.stack[at..].to_vec();
                cycle.push(job.to_string());
                return Some(cycle);
            }
            if self.done.contains(job) || self.read >= MAX_WALK {
                return None;
            }
            self.stack.push(job.to_string());
            for next in self.edges(job) {
                if let Some(cycle) = self.visit(&next) {
                    return Some(cycle);
                }
            }
            self.stack.pop();
            self.done.insert(job.to_string());
            None
        }
    }
    let mut walk = Walk {
        jobs,
        me,
        after,
        done: BTreeSet::new(),
        stack: Vec::new(),
        read: 0,
    };
    match me {
        Some(me) => walk.visit(me),
        None => after.iter().find_map(|job| walk.visit(job)),
    }
}

/// Append an `after_failed` record to `events.jsonl`. The ledger calls
/// [`holds`] under `ledger.lock`, which [`super::ledger::with_ledger_lock`]
/// re-enters. Best effort.
fn record_failed(me: Option<&str>, job: &str, state: JobState, now_ms: u64) {
    let mut event = serde_json::json!({
        "at_ms": now_ms,
        "event": EVENT_AFTER_FAILED,
        "dependency": job,
        "state": state.as_str(),
    });
    // The ledger polls on a blocking thread, outside the job's task scope,
    // so the waiting job's id is known only when `holds` runs inside it.
    if let Some(me) = me {
        event["job_id"] = me.into();
    }
    let written = super::ledger::with_ledger_lock(|dir| {
        super::ledger::append_event(dir, event);
        Ok(())
    });
    if let Err(e) = written {
        tracing::warn!("--after: record {EVENT_AFTER_FAILED}: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Jobs(tempfile::TempDir);

    impl Jobs {
        fn new() -> Self {
            Self(tempfile::tempdir().unwrap())
        }

        /// Job `id` in `state` (`None`: no state file yet), launched
        /// `--after` each of `after`.
        fn job(&self, id: &str, state: Option<&str>, after: &[&str]) -> &Self {
            let dir = self.0.path().join(id);
            std::fs::create_dir_all(&dir).unwrap();
            if let Some(state) = state {
                std::fs::write(dir.join("state"), state).unwrap();
            }
            if !after.is_empty() {
                let launch = serde_json::json!({"ticket": {"after": after}});
                std::fs::write(dir.join("launch.json"), launch.to_string()).unwrap();
            }
            self
        }

        fn check(&self, me: Option<&str>, after: &[&str]) -> Result<Vec<HoldReason>, Refusal> {
            let after: Vec<String> = after.iter().map(|s| s.to_string()).collect();
            check(self.0.path(), me, &after)
        }
    }

    fn rules(holds: &[HoldReason]) -> Vec<&str> {
        holds.iter().map(|h| h.rule.as_str()).collect()
    }

    fn path(jobs: &[&str]) -> Vec<String> {
        jobs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn each_state_maps_to_a_hold_no_hold_or_a_refusal() {
        let jobs = Jobs::new();
        jobs.job("run", Some("running"), &[])
            .job("fresh", None, &[])
            .job("ok", Some("done"), &[])
            .job("bad", Some("failed"), &[])
            .job("stop", Some("cancelled"), &[]);
        let held = jobs.check(None, &["run", "fresh", "ok", "run"]).unwrap();
        assert_eq!(rules(&held), ["after:run", "after:fresh"]);
        assert!(held.iter().all(|h| h.kind == HoldKind::Dependency));
        assert!(jobs.check(None, &["ok"]).unwrap().is_empty());
        assert_eq!(
            jobs.check(None, &["ok", "bad"]).unwrap_err().to_string(),
            "dependency bad failed"
        );
        assert_eq!(
            jobs.check(None, &["stop"]).unwrap_err().to_string(),
            "dependency stop failed (cancelled)"
        );
    }

    #[test]
    fn unknown_and_unsafe_ids_are_refused() {
        let jobs = Jobs::new();
        jobs.job("a", Some("running"), &[]);
        for id in ["nope", "", ".", "..", "../a", "a/b"] {
            assert_eq!(
                jobs.check(None, &[id]),
                Err(Refusal::Unknown(id.to_string())),
                "{id:?}"
            );
        }
    }

    #[test]
    fn cycles_are_refused_and_chains_are_not() {
        let jobs = Jobs::new();
        jobs.job("a", Some("running"), &["b"])
            .job("b", Some("running"), &["a"])
            .job("me", Some("running"), &[]);
        // b's own ticket, with and without knowing its id.
        assert_eq!(
            jobs.check(Some("b"), &["a"]),
            Err(Refusal::Cycle(path(&["b", "a", "b"])))
        );
        assert_eq!(
            jobs.check(None, &["a"]),
            Err(Refusal::Cycle(path(&["a", "b", "a"])))
        );
        assert_eq!(
            jobs.check(Some("me"), &["me"]),
            Err(Refusal::Cycle(path(&["me", "me"])))
        );

        // A chain and a diamond wait without a cycle.
        let jobs = Jobs::new();
        jobs.job("a", Some("running"), &[])
            .job("b", Some("running"), &["a"])
            .job("c", Some("running"), &["a", "b"]);
        let held = jobs.check(Some("d"), &["c", "b"]).unwrap();
        assert_eq!(rules(&held), ["after:c", "after:b"]);

        // A cycle through a finished job is history, not a deadlock.
        let jobs = Jobs::new();
        jobs.job("a", Some("done"), &["b"])
            .job("b", Some("running"), &["a"]);
        assert_eq!(rules(&jobs.check(Some("c"), &["b"]).unwrap()), ["after:b"]);
    }

    #[test]
    fn without_after_nothing_is_read() {
        assert_eq!(holds(&TicketMeta::new(), 0), Ok(Vec::new()));
    }
}
