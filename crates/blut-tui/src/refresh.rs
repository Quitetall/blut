// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The periodic refresh, split in two so its reads leave the UI thread.
//!
//! [`gather`] does every blocking read a refresh needs (the jobs store, the
//! selected job's `status.jsonl`, the `nvidia-smi` / `df` probes, the broker
//! snapshot, presence and the node (read-only), the lineage DB behind the active view, the queue and the
//! experiment ledger) from a [`Request`] that owns everything it reads with.
//! [`App::apply_gathered`] then swaps the results in on the UI thread. The run
//! loop starts a gather on a blocking thread every [`super::REFRESH_TICK`] and
//! polls for it between frames, so a slow disk or GPU probe never stalls a
//! frame or a key. `r` and the headless paths run both halves inline.
//!
//! A gather is a snapshot of the moment it started. Whatever the operator
//! changed since (another view, another job, another experiment level) wins:
//! the stale part is dropped and the next tick reads it again.

use super::{App, MAX_LOG_LINES, View, console, exp_view, host_status, queue_view, system, views};
use blut::jobs::{self, JobSummary};

/// What a refresh reads with, captured on the UI thread.
pub(crate) struct Request {
    /// The jobs-list selection (an index; the new list decides its job).
    selected: Option<usize>,
    /// The active view and the job its per-job panel shows.
    view: View,
    job: Option<String>,
    /// The runs marked for Compare.
    marked: Vec<String>,
    /// The Queue view's reader and its `--all`, when the Queue is shown.
    queue: Option<(queue_view::Source, queue_view::OutsideSource, bool)>,
    /// A copy of the Experiments view to refresh, when it is shown.
    exp: Option<exp_view::ExpView>,
    /// The GPU / memory / disk probe.
    probe: fn() -> system::SystemSnapshot,
    /// The presence / node / cluster reader (read-only).
    host: fn() -> host_status::HostStatus,
    /// The metric History and the Leaderboard rank by, and its direction.
    metric: (String, bool),
}

/// One view's data, read off the UI thread.
pub(crate) enum ViewData {
    None,
    Runs(Vec<views::RunRow>),
    Compare(Vec<views::CompareCol>),
    Artifacts(Vec<views::ArtifactRow>),
    Dag(Option<blut::framework::GraphSnapshot>),
    Lineage(views::LineageView),
    Metrics(Vec<(String, f64)>),
    Queue(Result<queue_view::QueueModel, String>),
    Exp(Box<exp_view::ExpView>),
}

/// What a refresh read.
pub(crate) struct Gathered {
    view: View,
    job: Option<String>,
    marked: Vec<String>,
    queue_all: Option<bool>,
    exp_nav: Option<exp_view::Nav>,
    jobs: Result<Vec<JobSummary>, String>,
    console: console::ConsoleModel,
    system: system::SystemSnapshot,
    /// Presence, caps, node and cluster.
    host: host_status::HostStatus,
    /// The selected job's log: its id and lines; `None` with no selection.
    log: Option<(String, Vec<String>)>,
    data: ViewData,
}

/// The jobs store, newest first.
pub(crate) fn read_jobs() -> Result<Vec<JobSummary>, String> {
    let mut js = jobs::list_jobs().map_err(|e| e.to_string())?;
    // jobs::list_jobs already sorts by id desc, but be defensive.
    js.sort_by(|a, b| b.id.cmp(&a.id));
    Ok(js)
}

/// The last [`MAX_LOG_LINES`] lines of `job`'s rendered `status.jsonl`; a
/// failed read is one line saying so.
pub(crate) fn read_log(job: &str) -> Vec<String> {
    match jobs::read_status(job) {
        Ok(updates) => {
            let rendered = jobs::render_log(&updates);
            let mut lines: Vec<String> = rendered
                .lines()
                .rev()
                .take(MAX_LOG_LINES)
                .map(String::from)
                .collect();
            lines.reverse();
            lines
        }
        Err(e) => vec![format!("read_status({job}): {e}")],
    }
}

/// The engine-console model. Starts from the empty idle model, then overlays
/// the newest RUNNING job's real DAG / cache / phase from its `status.jsonl`,
/// the broker's live memory snapshot, and (with `p2p`) the peer registry + ε
/// ledger. A panel with no loader data stays empty rather than showing
/// made-up numbers.
pub(crate) fn console_model(jobs: &[JobSummary]) -> console::ConsoleModel {
    let mut m = console::ConsoleModel::idle();
    let job = jobs
        .iter()
        .find(|j| matches!(j.state, jobs::JobState::Running))
        .or_else(|| jobs.first());
    if let Some(job) = job
        && let Ok(dir) = jobs::job_dir_path(&job.id)
        && m.apply_status_jsonl(&dir.join("status.jsonl"))
    {
        // The whole id: its first 8 characters are the launch date, so the
        // old 8-character cut showed every run of a day as the same id.
        m.run_id = job.id.clone();
        m.plan = job.output_name.clone().unwrap_or_else(|| "-".into());
    }
    m.apply_broker();
    // Overlay the real mesh + ε budgets when the p2p plane is compiled in.
    #[cfg(feature = "p2p")]
    {
        m.apply_mesh();
        m.apply_privacy();
    }
    m
}

/// The data of `view` for `job`, for the views whose data is a plain read.
/// The Queue and the Experiments keep their own state and read themselves.
pub(crate) fn read_view_data(
    view: View,
    job: Option<&str>,
    marked: &[String],
    metric: &(String, bool),
) -> ViewData {
    match view {
        View::History => ViewData::Runs(views::run_history(&metric.0)),
        View::Leaderboard => ViewData::Runs(views::leaderboard(&metric.0, metric.1)),
        View::Compare => ViewData::Compare(views::compare(marked)),
        View::Artifacts => ViewData::Artifacts(job.map(views::artifacts_for).unwrap_or_default()),
        View::Dag => ViewData::Dag(job.and_then(views::dag_for)),
        View::Lineage => ViewData::Lineage(job.map(views::lineage_for).unwrap_or_default()),
        View::Metrics => ViewData::Metrics(job.map(views::metrics_for).unwrap_or_default()),
        _ => ViewData::None,
    }
}

/// Every blocking read of a refresh. Runs on any thread.
pub(crate) fn gather(req: Request) -> Gathered {
    let jobs = read_jobs();
    let listed: &[JobSummary] = jobs.as_deref().unwrap_or(&[]);
    let console = console_model(listed);
    let system = (req.probe)();
    // The selection is an index; on the new list it may name another job,
    // which is what the operator sees highlighted once this lands.
    let log = req
        .selected
        .and_then(|i| listed.get(i.min(listed.len().saturating_sub(1))))
        .map(|j| (j.id.clone(), read_log(&j.id)));
    let queue_all = req.queue.map(|(_, _, all)| all);
    let exp_nav = req.exp.as_ref().map(exp_view::ExpView::nav);
    let data = if let Some((source, outside, all)) = req.queue {
        ViewData::Queue(queue_view::read(source, outside, all))
    } else if let Some(mut exp) = req.exp {
        exp.reload();
        ViewData::Exp(Box::new(exp))
    } else {
        read_view_data(req.view, req.job.as_deref(), &req.marked, &req.metric)
    };
    let host = (req.host)();
    Gathered {
        view: req.view,
        job: req.job,
        marked: req.marked,
        queue_all,
        exp_nav,
        jobs,
        console,
        system,
        host,
        log,
        data,
    }
}

impl App {
    /// What a refresh started now reads with.
    pub(crate) fn refresh_request(&self) -> Request {
        Request {
            selected: self.selected.selected(),
            view: self.view,
            job: self.current_job_id(),
            marked: self.marked.clone(),
            queue: (self.view == View::Queue).then_some((
                self.queue.source,
                self.queue.outside,
                self.queue.all,
            )),
            exp: (self.view == View::Experiments).then(|| self.exp.clone()),
            probe: self.system_probe,
            host: self.host_probe,
            metric: self.rank_metric.clone(),
        }
    }

    /// Start a refresh off the UI thread: on the runtime's blocking pool in
    /// the cockpit, inline without a runtime (the result is then waiting for
    /// the next [`Self::poll_refresh`]). One at a time.
    pub(crate) fn start_refresh(&mut self) {
        if self.refresh_rx.is_some() {
            return;
        }
        let req = self.refresh_request();
        let (tx, rx) = std::sync::mpsc::channel();
        let work = move || {
            // The App may have quit meanwhile; nobody is left to tell.
            let _ = tx.send(gather(req));
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn_blocking(work);
            }
            Err(_) => work(),
        }
        self.refresh_rx = Some(rx);
        self.last_refresh = std::time::Instant::now();
    }

    /// Apply the refresh in flight if it has landed. Never blocks.
    pub(crate) fn poll_refresh(&mut self) {
        let Some(rx) = &self.refresh_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(gathered) => {
                self.refresh_rx = None;
                self.apply_gathered(gathered);
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.refresh_rx = None;
                self.set_status("refresh failed: its reader stopped without an answer");
            }
        }
    }

    /// Swap a finished refresh in. Parts the operator has moved away from
    /// since it started are dropped.
    pub(crate) fn apply_gathered(&mut self, g: Gathered) {
        self.report_outcomes();
        self.apply_jobs(g.jobs);
        self.console = g.console;
        self.system = g.system;
        self.host = g.host;
        let selected_job = self
            .selected
            .selected()
            .and_then(|i| self.jobs.get(i))
            .map(|j| j.id.clone());
        match (g.log, selected_job) {
            (Some((id, lines)), Some(now)) if id == now => {
                self.log_lines = lines;
                self.log_job_id = Some(id);
            }
            (_, None) => {
                self.log_lines.clear();
                self.log_job_id = None;
            }
            // The selection moved on; the next tick reads its log.
            _ => {}
        }
        if self.view != g.view {
            return;
        }
        match g.data {
            ViewData::Queue(read) => {
                if Some(self.queue.all) == g.queue_all {
                    self.queue.apply_read(read);
                }
            }
            ViewData::Exp(exp) => {
                if Some(self.exp.nav()) == g.exp_nav {
                    self.exp = *exp;
                }
            }
            data => {
                let same_job = !matches!(
                    g.view,
                    View::Artifacts | View::Dag | View::Lineage | View::Metrics
                ) || self.current_job_id() == g.job;
                let same_marks = g.view != View::Compare || self.marked == g.marked;
                if same_job && same_marks {
                    self.apply_view_data(data);
                }
            }
        }
        self.clamp_list_cursor();
    }

    /// Store one view's data.
    pub(crate) fn apply_view_data(&mut self, data: ViewData) {
        match data {
            ViewData::None => {}
            ViewData::Runs(runs) => self.runs = runs,
            ViewData::Compare(cols) => self.compare = cols,
            ViewData::Artifacts(rows) => self.artifacts = rows,
            ViewData::Dag(dag) => self.dag = dag,
            ViewData::Lineage(lineage) => self.lineage = lineage,
            ViewData::Metrics(metrics) => self.metrics = metrics,
            ViewData::Queue(read) => self.queue.apply_read(read),
            ViewData::Exp(exp) => self.exp = *exp,
        }
    }
}

#[cfg(test)]
#[path = "refresh_tests.rs"]
mod tests;
