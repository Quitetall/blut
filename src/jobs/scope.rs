// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Which job and plan node the current task works for (`in_job`, `in_node`).

use super::*;

/// What the current task is doing for a job: the job directory, and the plan
/// node when the executor runs one ([`in_node`]).
#[derive(Clone, Debug)]
struct JobScope {
    job_dir: PathBuf,
    node: Option<NodeScope>,
}

/// The plan node a task runs (general runner): its index, queue class, the
/// systemd slice it must run in and its declared host needs. Containment
/// reads it when it places a process (`LocalSystemd::spawn_contained_with`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeScope {
    /// Plan node index (topo position).
    pub node_idx: u32,
    /// Queue class of the launch.
    pub class: blut_types::admission::QueueClass,
    /// The systemd slice the node's processes must run in, when the launch
    /// maps one. A slice-bearing node never runs outside it (fail closed).
    pub slice: Option<String>,
    /// The node's declared host needs.
    pub needs: Option<blut_types::admission::ResourceNeeds>,
    /// What `[queue.class.<class>]` sets for the node's units (0.4).
    pub class_settings: Option<crate::config::broker::classes::ClassSettings>,
    /// What BLUT may commit of the RAM of the host the node runs on (its
    /// probed RAM less its `[queue.admission] reserve`, or its
    /// `[queue.capacity] ram`): the launcher's built-in memory caps are
    /// lowered to it ([`crate::containment::node_caps`]). `None` bounds
    /// nothing.
    pub ram_ceiling: Option<u64>,
}

impl NodeScope {
    /// Node `node_idx` in `class`, with no slice and no needs.
    pub fn new(node_idx: u32, class: blut_types::admission::QueueClass) -> Self {
        Self {
            node_idx,
            class,
            slice: None,
            needs: None,
            class_settings: None,
            ram_ceiling: None,
        }
    }

    /// Set (or clear) the slice.
    pub fn with_slice(mut self, slice: Option<String>) -> Self {
        self.slice = slice;
        self
    }

    /// Set (or clear) the needs.
    pub fn with_needs(mut self, needs: Option<blut_types::admission::ResourceNeeds>) -> Self {
        self.needs = needs;
        self
    }

    /// Set (or clear) the class settings.
    pub fn with_class_settings(
        mut self,
        settings: Option<crate::config::broker::classes::ClassSettings>,
    ) -> Self {
        self.class_settings = settings;
        self
    }

    /// Set (or clear) the host's RAM ceiling (bytes).
    pub fn with_ram_ceiling(mut self, ceiling: Option<u64>) -> Self {
        self.ram_ceiling = ceiling;
        self
    }
}

tokio::task_local! {
    /// The job (and node) of the work running on this task ([`in_job`],
    /// [`in_node`]).
    static JOB_SCOPE: JobScope;
}

/// Run `fut` as work of the job in `job_dir`. While it runs, every process
/// [`LocalSystemd::spawn_contained`](crate::config::launcher::LocalSystemd::spawn_contained)
/// places in a systemd user unit from this task is recorded with the job
/// ([`record_systemd_unit`]) before the process starts, so `blut cancel` and
/// `plan resume` find the unit even after the BLUT process that started it
/// was killed.
///
/// The executor runs every local stage attempt this way. A stage that spawns
/// its process from a task of its own (`tokio::spawn`) wraps that task's
/// future in this too: a task does not inherit it.
pub async fn in_job<F: std::future::Future>(job_dir: PathBuf, fut: F) -> F::Output {
    JOB_SCOPE
        .scope(
            JobScope {
                job_dir,
                node: None,
            },
            fut,
        )
        .await
}

/// [`in_job`] for one plan node: also makes `scope` the
/// [`current_node_scope`] while `fut` runs. The executor runs every local
/// stage attempt this way.
pub async fn in_node<F: std::future::Future>(
    job_dir: PathBuf,
    scope: NodeScope,
    fut: F,
) -> F::Output {
    JOB_SCOPE
        .scope(
            JobScope {
                job_dir,
                node: Some(scope),
            },
            fut,
        )
        .await
}

/// The job directory [`in_job`] set for the current task, if any.
#[cfg(target_os = "linux")]
pub(crate) fn current_job_dir() -> Option<PathBuf> {
    JOB_SCOPE.try_with(|scope| scope.job_dir.clone()).ok()
}

/// The plan node [`in_node`] set for the current task, if any.
pub fn current_node_scope() -> Option<NodeScope> {
    JOB_SCOPE
        .try_with(|scope| scope.node.clone())
        .ok()
        .flatten()
}

/// The id (job directory name) of the job the current task works for, if any.
pub fn current_job_id() -> Option<String> {
    JOB_SCOPE
        .try_with(|scope| {
            scope
                .job_dir
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .ok()
        .flatten()
}
