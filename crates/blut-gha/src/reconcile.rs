// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The pure decision: what GitHub has queued, against the tickets held here.
//!
//! JIT runners are fungible: a runner registered with a repository's labels
//! takes whichever matching job GitHub hands it. So the accounting is by
//! COUNT per (repository, labels), not by job. A ticket carries the id of the
//! job it was filed for only as a name and for the re-ticket rules.
//!
//! Per (repository, labels):
//! - eligible = queued jobs whose labels are a non-empty subset of the runner
//!   labels, minus the jobs whose earlier ticket ended in a way that forbids
//!   another one;
//! - supply = waiting tickets + starting runners (admitted, not yet busy);
//! - wanted waiting = min(eligible - starting, max_waiting);
//! - more wanted than waiting files tickets for the oldest eligible jobs that
//!   no live ticket names; fewer cancels the NEWEST waiting tickets.
//!
//! So a job cancelled or superseded on GitHub, or taken by another runner,
//! simply leaves the eligible count, and the newest waiting ticket goes.
//!
//! Re-ticket rules, from how a job's earlier ticket ended:
//! - a person's cancel (`blut cancel`, a UI) or a supersede: never again, and
//!   with `cancel-run` the GitHub run is cancelled once;
//! - exit 75 (the wait ran out, or no jitconfig came): again, unless the job
//!   has been queued 23 hours or more (GitHub fails it at 24);
//! - a signal, a crash, a reboot (no cancel record): again, and the run is
//!   never cancelled.

use std::collections::{BTreeMap, BTreeSet};

use blut_types::sched::CancelOrigin;
use serde::{Deserialize, Serialize};

use crate::config::OnCancel;

/// A job queued this long is not re-ticketed after exit 75: GitHub fails a
/// job queued 24 hours, and a ticket waits up to 23.
pub const STALE_QUEUE_SECS: u64 = 23 * 3600;

/// A GitHub job's status, as far as tickets care.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    /// Waiting for a runner.
    Queued,
    /// On a runner.
    InProgress,
    /// Waiting for an environment approval or a concurrency group.
    Waiting,
    /// Anything else (`completed`, `requested`, `pending`).
    Other,
}

impl JobStatus {
    /// From the API's `status` string.
    pub fn parse(s: &str) -> Self {
        match s {
            "queued" => JobStatus::Queued,
            "in_progress" => JobStatus::InProgress,
            "waiting" => JobStatus::Waiting,
            _ => JobStatus::Other,
        }
    }
}

/// One GitHub job of an active run.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobObs {
    /// The job id.
    pub id: u64,
    /// Its run.
    pub run_id: u64,
    /// Its status.
    pub status: JobStatus,
    /// Its `runs-on` labels.
    pub labels: Vec<String>,
    /// When it was queued, Unix seconds.
    pub created_at: u64,
    /// The job's name.
    pub name: String,
    /// The workflow's name.
    pub workflow: String,
    /// The run's branch.
    #[serde(default)]
    pub head_branch: Option<String>,
    /// The run's number (per workflow, across branches).
    #[serde(default)]
    pub run_number: u64,
    /// The runner it is on, once in progress.
    #[serde(default)]
    pub runner_name: Option<String>,
}

/// Where a live ticket is.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketState {
    /// In the queue, not admitted.
    Waiting,
    /// Admitted; its runner has not taken a job yet.
    Starting,
    /// Its runner is on a job.
    Busy,
}

/// A live ticket.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TicketObs {
    /// The ticket's id (the blut job id, or `shadow-...`).
    pub id: String,
    /// The job it was filed for.
    pub for_job: u64,
    /// The run of that job.
    pub run_id: u64,
    /// When it was filed, Unix seconds.
    pub filed_at: u64,
    /// Where it is.
    pub state: TicketState,
    /// Its runner's registered name, once admitted.
    #[serde(default)]
    pub runner_name: Option<String>,
}

/// How a ticket ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketEnd {
    /// Exit 75: the wait ran out, or no jitconfig arrived.
    TempFail,
    /// A person cancelled it (`blut cancel`, a UI).
    User,
    /// A later run of the same workflow and ref replaced it.
    Supersede,
    /// No cancel record: a signal, a logout, a reboot, a crash, an OOM.
    Signal,
    /// blut-gha withdrew it (a CancelTicket).
    Withdrawn,
    /// Its runner ran.
    Done,
}

impl TicketEnd {
    /// How a CANCELLED ticket ended, from its job's `cancel_origin.json`.
    /// No record means a signal, never a person. A cascade comes from a
    /// cancelled parent, which a person started, so it counts as theirs.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "live mode (S4-gha-live) reads job dirs; shadow mode has none"
        )
    )]
    pub fn from_cancel_origin(origin: Option<&CancelOrigin>) -> Self {
        match origin {
            None => TicketEnd::Signal,
            Some(CancelOrigin::Supersede { .. }) => TicketEnd::Supersede,
            Some(_) => TicketEnd::User,
        }
    }
}

/// A ticket that ended while its job was still queued or running.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndedTicket {
    /// The ticket's id.
    pub ticket_id: String,
    /// The job it was filed for.
    pub for_job: u64,
    /// That job's run.
    pub run_id: u64,
    /// When it ended, Unix seconds.
    pub ended_at: u64,
    /// How.
    pub end: TicketEnd,
    /// A CancelRun for its run has already been issued.
    #[serde(default)]
    pub run_cancel_requested: bool,
}

/// One registered self-hosted runner. Listing them needs administration
/// access, so a poll-only tick has none.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerObs {
    /// The runner id.
    pub id: u64,
    /// Its registered name.
    pub name: String,
    /// `status == "online"`.
    pub online: bool,
    /// On a job.
    pub busy: bool,
    /// Registered by blut-gha (by its naming).
    pub ours: bool,
}

/// The per-repository rules reconcile applies.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepoPolicy {
    /// The most waiting tickets.
    pub max_waiting: u32,
    /// After a person's cancel.
    pub on_blut_cancel: OnCancel,
    /// After a supersede.
    pub on_supersede: OnCancel,
}

/// What one repository looks like this tick.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RepoObservation {
    /// `owner/repo`.
    pub repo: String,
    /// The runner labels, lowercased and sorted.
    pub labels: Vec<String>,
    /// Its rules.
    pub policy: RepoPolicy,
    /// The jobs of its queued and in-progress runs.
    pub jobs: Vec<JobObs>,
    /// The ids of its queued and in-progress runs.
    pub active_runs: BTreeSet<u64>,
    /// Its live tickets.
    pub tickets: Vec<TicketObs>,
    /// Tickets that ended while their job was still around.
    pub ended: Vec<EndedTicket>,
    /// Its registered runners, when this tick could list them.
    pub runners: Option<Vec<RunnerObs>>,
}

/// Everything reconcile sees.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Unix seconds.
    pub now: u64,
    /// The served repositories this tick could read.
    pub repos: Vec<RepoObservation>,
}

/// One decision.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Action {
    /// Queue a ticket for a runner of `repo` with `labels`.
    FileTicket {
        /// `owner/repo`.
        repo: String,
        /// The runner labels.
        labels: Vec<String>,
        /// The job it is filed for.
        job_id: u64,
        /// That job's run.
        run_id: u64,
        /// The workflow's name.
        workflow: String,
        /// The job's name.
        job_name: String,
        /// The run's branch.
        head_branch: Option<String>,
        /// The run's number.
        run_number: u64,
    },
    /// Cancel a waiting ticket: the newest of its (repo, labels).
    CancelTicket {
        /// `owner/repo`.
        repo: String,
        /// The runner labels.
        labels: Vec<String>,
        /// The ticket.
        ticket_id: String,
    },
    /// Cancel a GitHub workflow run, once.
    CancelRun {
        /// `owner/repo`.
        repo: String,
        /// The run.
        run_id: u64,
        /// Why: the ticket's end.
        because: TicketEnd,
    },
    /// Delete an offline, idle runner registration of ours.
    Reap {
        /// `owner/repo`.
        repo: String,
        /// The runner id.
        runner_id: u64,
        /// Its name.
        runner_name: String,
    },
}

/// Whether a job with `job_labels` can run on a runner with `runner_labels`
/// (lowercased): a non-empty subset, compared without case.
pub fn labels_match(job_labels: &[String], runner_labels: &BTreeSet<String>) -> bool {
    !job_labels.is_empty()
        && job_labels
            .iter()
            .all(|l| runner_labels.contains(&l.to_ascii_lowercase()))
}

/// Whether the earlier end of a ticket for a job queued at `queued_at`
/// forbids another ticket for it.
fn forbids_reticket(end: TicketEnd, queued_at: u64, now: u64) -> bool {
    match end {
        TicketEnd::User | TicketEnd::Supersede => true,
        TicketEnd::TempFail => now.saturating_sub(queued_at) >= STALE_QUEUE_SECS,
        TicketEnd::Signal | TicketEnd::Withdrawn | TicketEnd::Done => false,
    }
}

/// Decide. Pure: the same observation always gives the same actions, in a
/// fixed order (per repository: CancelRun, CancelTicket, FileTicket, Reap).
pub fn reconcile(obs: &Observation) -> Vec<Action> {
    let mut out = Vec::new();
    for repo in &obs.repos {
        reconcile_repo(repo, obs.now, &mut out);
    }
    out
}

fn reconcile_repo(r: &RepoObservation, now: u64, out: &mut Vec<Action>) {
    let runner_labels: BTreeSet<String> = r.labels.iter().map(|l| l.to_ascii_lowercase()).collect();
    let queued_at: BTreeMap<u64, u64> = r.jobs.iter().map(|j| (j.id, j.created_at)).collect();

    // 1. Runs to cancel, once, for tickets a person cancelled or a supersede ended.
    let mut cancelled_runs = BTreeSet::new();
    for e in &r.ended {
        let policy = match e.end {
            TicketEnd::User => r.policy.on_blut_cancel,
            TicketEnd::Supersede => r.policy.on_supersede,
            _ => continue,
        };
        if policy == OnCancel::CancelRun
            && !e.run_cancel_requested
            && r.active_runs.contains(&e.run_id)
            && cancelled_runs.insert(e.run_id)
        {
            out.push(Action::CancelRun {
                repo: r.repo.clone(),
                run_id: e.run_id,
                because: e.end,
            });
        }
    }

    // 2. Count.
    let barred: BTreeSet<u64> = r
        .ended
        .iter()
        .filter(|e| {
            let at = queued_at.get(&e.for_job).copied().unwrap_or(now);
            forbids_reticket(e.end, at, now)
        })
        .map(|e| e.for_job)
        .collect();
    let mut eligible: Vec<&JobObs> = r
        .jobs
        .iter()
        .filter(|j| j.status == JobStatus::Queued)
        .filter(|j| labels_match(&j.labels, &runner_labels))
        .filter(|j| !barred.contains(&j.id))
        .filter(|j| !cancelled_runs.contains(&j.run_id))
        .collect();
    eligible.sort_by_key(|j| (j.created_at, j.id));

    let mut waiting: Vec<&TicketObs> = r
        .tickets
        .iter()
        .filter(|t| t.state == TicketState::Waiting)
        .collect();
    let starting = r
        .tickets
        .iter()
        .filter(|t| t.state == TicketState::Starting)
        .count();
    let wanted = eligible
        .len()
        .saturating_sub(starting)
        .min(r.policy.max_waiting as usize);

    // 3. Too many waiting: cancel the newest.
    if waiting.len() > wanted {
        waiting.sort_by(|a, b| (b.filed_at, &b.id).cmp(&(a.filed_at, &a.id)));
        for t in &waiting[..waiting.len() - wanted] {
            out.push(Action::CancelTicket {
                repo: r.repo.clone(),
                labels: r.labels.clone(),
                ticket_id: t.id.clone(),
            });
        }
    }

    // 4. Too few: file for the oldest eligible jobs no live ticket names.
    if wanted > waiting.len() {
        let named: BTreeSet<u64> = r.tickets.iter().map(|t| t.for_job).collect();
        for j in eligible
            .iter()
            .filter(|j| !named.contains(&j.id))
            .take(wanted - waiting.len())
        {
            out.push(Action::FileTicket {
                repo: r.repo.clone(),
                labels: r.labels.clone(),
                job_id: j.id,
                run_id: j.run_id,
                workflow: j.workflow.clone(),
                job_name: j.name.clone(),
                head_branch: j.head_branch.clone(),
                run_number: j.run_number,
            });
        }
    }

    // 5. Reap offline, idle runners of ours that no live ticket holds.
    if let Some(runners) = &r.runners {
        let held: BTreeSet<&str> = r
            .tickets
            .iter()
            .filter_map(|t| t.runner_name.as_deref())
            .collect();
        for rn in runners {
            if rn.ours && !rn.online && !rn.busy && !held.contains(rn.name.as_str()) {
                out.push(Action::Reap {
                    repo: r.repo.clone(),
                    runner_id: rn.id,
                    runner_name: rn.name.clone(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_800_000_000;
    const REPO: &str = "o/r";

    fn labels() -> Vec<String> {
        vec!["linux".into(), "self-hosted".into()]
    }

    fn job(id: u64, status: JobStatus, labels: &[&str], age: u64) -> JobObs {
        JobObs {
            id,
            run_id: id * 10,
            status,
            labels: labels.iter().map(|s| s.to_string()).collect(),
            created_at: NOW - age,
            name: format!("job{id}"),
            workflow: "ci".into(),
            head_branch: Some("main".into()),
            run_number: id,
            runner_name: None,
        }
    }

    fn queued(id: u64) -> JobObs {
        job(id, JobStatus::Queued, &["self-hosted", "linux"], 60)
    }

    fn ticket(id: &str, for_job: u64, filed_at: u64, state: TicketState) -> TicketObs {
        TicketObs {
            id: id.into(),
            for_job,
            run_id: for_job * 10,
            filed_at,
            state,
            runner_name: None,
        }
    }

    fn ended(for_job: u64, end: TicketEnd) -> EndedTicket {
        EndedTicket {
            ticket_id: format!("t{for_job}"),
            for_job,
            run_id: for_job * 10,
            ended_at: NOW - 1,
            end,
            run_cancel_requested: false,
        }
    }

    fn policy(max_waiting: u32, on_blut_cancel: OnCancel, on_supersede: OnCancel) -> RepoPolicy {
        RepoPolicy {
            max_waiting,
            on_blut_cancel,
            on_supersede,
        }
    }

    fn repo(
        jobs: Vec<JobObs>,
        tickets: Vec<TicketObs>,
        ended: Vec<EndedTicket>,
    ) -> RepoObservation {
        let active_runs = jobs.iter().map(|j| j.run_id).collect();
        RepoObservation {
            repo: REPO.into(),
            labels: labels(),
            policy: policy(4, OnCancel::Leave, OnCancel::CancelRun),
            jobs,
            active_runs,
            tickets,
            ended,
            runners: None,
        }
    }

    fn run(r: RepoObservation) -> Vec<Action> {
        reconcile(&Observation {
            now: NOW,
            repos: vec![r],
        })
    }

    fn filed(actions: &[Action]) -> Vec<u64> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::FileTicket { job_id, .. } => Some(*job_id),
                _ => None,
            })
            .collect()
    }

    fn cancelled(actions: &[Action]) -> Vec<String> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::CancelTicket { ticket_id, .. } => Some(ticket_id.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_new_queued_job_files_a_ticket() {
        let a = run(repo(vec![queued(1)], vec![], vec![]));
        assert_eq!(filed(&a), vec![1]);
        match &a[0] {
            Action::FileTicket {
                repo,
                labels: l,
                run_id,
                ..
            } => {
                assert_eq!((repo.as_str(), *run_id), (REPO, 10));
                assert_eq!(*l, labels());
            }
            other => panic!("{other:?}"),
        }
        // Already ticketed: nothing more.
        let a = run(repo(
            vec![queued(1)],
            vec![ticket("a", 1, NOW - 5, TicketState::Waiting)],
            vec![],
        ));
        assert!(a.is_empty(), "{a:?}");
    }

    #[test]
    fn a_job_cancelled_or_superseded_on_github_cancels_the_newest_waiting_ticket() {
        // Two tickets for two jobs; job 1 leaves the queue (cancelled on
        // GitHub, or its run superseded by GitHub's own concurrency cancel).
        // The NEWEST ticket goes, whichever job it names.
        let tickets = vec![
            ticket("old", 1, NOW - 50, TicketState::Waiting),
            ticket("new", 2, NOW - 10, TicketState::Waiting),
        ];
        let completed = job(1, JobStatus::Other, &["self-hosted", "linux"], 100);
        let a = run(repo(vec![completed, queued(2)], tickets.clone(), vec![]));
        assert_eq!(cancelled(&a), vec!["new"]);
        assert!(filed(&a).is_empty());
        // Gone from the lists entirely (its run completed): the same.
        let a = run(repo(vec![queued(2)], tickets, vec![]));
        assert_eq!(cancelled(&a), vec!["new"]);
    }

    #[test]
    fn a_job_taken_by_another_runner_is_handled_by_counting() {
        // Job 1 went in progress on a persistent runner: one queued job left,
        // two waiting tickets, so one (the newest) goes. No per-job bookkeeping.
        let mut taken = job(1, JobStatus::InProgress, &["self-hosted", "linux"], 100);
        taken.runner_name = Some("hpr-local-1".into());
        let a = run(repo(
            vec![taken, queued(2)],
            vec![
                ticket("t1", 1, NOW - 50, TicketState::Waiting),
                ticket("t2", 2, NOW - 40, TicketState::Waiting),
            ],
            vec![],
        ));
        assert_eq!(cancelled(&a), vec!["t2"]);
        assert!(filed(&a).is_empty());
        // A starting runner counts as supply: two queued, one starting, one
        // waiting is enough.
        let a = run(repo(
            vec![queued(1), queued(2)],
            vec![
                ticket("s", 1, NOW - 50, TicketState::Starting),
                ticket("w", 2, NOW - 40, TicketState::Waiting),
            ],
            vec![],
        ));
        assert!(a.is_empty(), "{a:?}");
        // A busy runner does not: its job is no longer queued anyway.
        let a = run(repo(
            vec![queued(2)],
            vec![ticket("b", 1, NOW - 50, TicketState::Busy)],
            vec![],
        ));
        assert_eq!(filed(&a), vec![2]);
    }

    #[test]
    fn labels_that_are_not_a_subset_are_ignored() {
        let jobs = vec![
            job(1, JobStatus::Queued, &["self-hosted", "linux", "gpu"], 60),
            job(2, JobStatus::Queued, &["ubuntu-latest"], 60),
            job(3, JobStatus::Queued, &[], 60),
            job(4, JobStatus::Queued, &["Self-Hosted", "LINUX"], 60),
            job(5, JobStatus::Queued, &["linux"], 60),
            job(6, JobStatus::Waiting, &["self-hosted"], 60),
        ];
        let a = run(repo(jobs, vec![], vec![]));
        assert_eq!(filed(&a), vec![4, 5]);
    }

    #[test]
    fn a_job_queued_23_hours_is_not_reticketed_after_exit_75() {
        let old = job(1, JobStatus::Queued, &["self-hosted"], STALE_QUEUE_SECS);
        let young = job(2, JobStatus::Queued, &["self-hosted"], STALE_QUEUE_SECS - 1);
        let a = run(repo(
            vec![old.clone(), young.clone()],
            vec![],
            vec![ended(1, TicketEnd::TempFail), ended(2, TicketEnd::TempFail)],
        ));
        assert_eq!(filed(&a), vec![2]);
        // Without an exit 75 the old job is still ticketed: only a re-ticket
        // after one is barred.
        let a = run(repo(vec![old], vec![], vec![]));
        assert_eq!(filed(&a), vec![1]);
        // A signal (no cancel record) re-tickets and never cancels the run.
        let a = run(repo(vec![young], vec![], vec![ended(2, TicketEnd::Signal)]));
        assert_eq!(filed(&a), vec![2]);
        assert!(!a.iter().any(|x| matches!(x, Action::CancelRun { .. })));
    }

    #[test]
    fn a_user_cancelled_ticket_is_not_reticketed_and_cancel_run_cancels_once() {
        // leave: no re-ticket, no CancelRun.
        let a = run(repo(
            vec![queued(1)],
            vec![],
            vec![ended(1, TicketEnd::User)],
        ));
        assert!(a.is_empty(), "{a:?}");
        // cancel-run: CancelRun for the job's run, and still no re-ticket.
        let mut r = repo(vec![queued(1)], vec![], vec![ended(1, TicketEnd::User)]);
        r.policy.on_blut_cancel = OnCancel::CancelRun;
        let a = run(r.clone());
        assert_eq!(
            a,
            vec![Action::CancelRun {
                repo: REPO.into(),
                run_id: 10,
                because: TicketEnd::User
            }]
        );
        // Once: after it is issued, nothing.
        r.ended[0].run_cancel_requested = true;
        assert!(run(r.clone()).is_empty());
        // And not for a run that already finished.
        r.ended[0].run_cancel_requested = false;
        r.active_runs.clear();
        assert!(filed(&run(r)).is_empty());
    }

    #[test]
    fn a_superseded_ticket_follows_on_supersede() {
        let a = run(repo(
            vec![queued(1)],
            vec![],
            vec![ended(1, TicketEnd::Supersede)],
        ));
        assert_eq!(
            a,
            vec![Action::CancelRun {
                repo: REPO.into(),
                run_id: 10,
                because: TicketEnd::Supersede
            }]
        );
        let mut r = repo(
            vec![queued(1)],
            vec![],
            vec![ended(1, TicketEnd::Supersede)],
        );
        r.policy.on_supersede = OnCancel::Leave;
        assert!(run(r).is_empty());
    }

    #[test]
    fn never_more_than_max_waiting_per_repo_and_labels() {
        for max in 1..=4u32 {
            for n_jobs in 0..=7u64 {
                for n_waiting in 0..=6usize {
                    for n_starting in 0..=2usize {
                        let jobs: Vec<JobObs> = (1..=n_jobs).map(queued).collect();
                        let mut tickets: Vec<TicketObs> = (0..n_waiting)
                            .map(|i| {
                                ticket(
                                    &format!("w{i}"),
                                    100 + i as u64,
                                    NOW - 100 + i as u64,
                                    TicketState::Waiting,
                                )
                            })
                            .collect();
                        tickets.extend((0..n_starting).map(|i| {
                            ticket(
                                &format!("s{i}"),
                                200 + i as u64,
                                NOW - 200,
                                TicketState::Starting,
                            )
                        }));
                        let mut r = repo(jobs, tickets, vec![]);
                        r.policy.max_waiting = max;
                        let a = run(r);
                        let after =
                            n_waiting as i64 + filed(&a).len() as i64 - cancelled(&a).len() as i64;
                        assert!(
                            after <= max as i64,
                            "max {max} jobs {n_jobs} waiting {n_waiting} starting {n_starting}: {after} after {a:?}"
                        );
                        let want = (n_jobs as usize)
                            .saturating_sub(n_starting)
                            .min(max as usize);
                        assert_eq!(
                            after as usize, want,
                            "max {max} jobs {n_jobs} waiting {n_waiting} starting {n_starting}"
                        );
                        // Only the newest are cancelled.
                        let c = cancelled(&a);
                        let expect: Vec<String> = (0..n_waiting)
                            .rev()
                            .take(c.len())
                            .map(|i| format!("w{i}"))
                            .collect();
                        assert_eq!(c, expect);
                    }
                }
            }
        }
    }

    #[test]
    fn tickets_file_for_the_oldest_jobs_first() {
        let jobs = vec![
            job(7, JobStatus::Queued, &["self-hosted"], 10),
            job(5, JobStatus::Queued, &["self-hosted"], 300),
            job(6, JobStatus::Queued, &["self-hosted"], 200),
        ];
        let mut r = repo(jobs, vec![], vec![]);
        r.policy.max_waiting = 2;
        assert_eq!(filed(&run(r)), vec![5, 6]);
    }

    #[test]
    fn reap_takes_offline_idle_runners_of_ours_without_a_live_ticket() {
        let runner = |id: u64, name: &str, online: bool, busy: bool, ours: bool| RunnerObs {
            id,
            name: name.into(),
            online,
            busy,
            ours,
        };
        let mut held = ticket("h", 1, NOW - 5, TicketState::Starting);
        held.runner_name = Some("blut-gha-held".into());
        let mut r = repo(vec![queued(1)], vec![held], vec![]);
        r.runners = Some(vec![
            runner(1, "blut-gha-dead", false, false, true),
            runner(2, "blut-gha-live", true, false, true),
            runner(3, "blut-gha-busy", false, true, true),
            runner(4, "someone-else", false, false, false),
            runner(5, "blut-gha-held", false, false, true),
        ]);
        let a = run(r);
        assert_eq!(
            a,
            vec![Action::Reap {
                repo: REPO.into(),
                runner_id: 1,
                runner_name: "blut-gha-dead".into()
            }]
        );
    }

    #[test]
    fn cancel_origin_maps_to_ticket_end() {
        assert_eq!(TicketEnd::from_cancel_origin(None), TicketEnd::Signal);
        assert_eq!(
            TicketEnd::from_cancel_origin(Some(&CancelOrigin::user("me@host"))),
            TicketEnd::User
        );
        assert_eq!(
            TicketEnd::from_cancel_origin(Some(&CancelOrigin::supersede("job-2"))),
            TicketEnd::Supersede
        );
        assert_eq!(
            TicketEnd::from_cancel_origin(Some(&CancelOrigin::cascade("job-0"))),
            TicketEnd::User
        );
    }

    #[test]
    fn actions_serialize_with_a_tag() {
        let a = Action::CancelRun {
            repo: REPO.into(),
            run_id: 3,
            because: TicketEnd::User,
        };
        let v = serde_json::to_value(&a).unwrap();
        assert_eq!(v["action"], "cancel_run");
        assert_eq!(v["because"], "user");
    }
}
