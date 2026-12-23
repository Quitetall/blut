// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Sinks and the one custody chokepoint, [`deliver`].
//!
//! Every [`Sink`] method takes a [`Cleared`], and only [`deliver`] makes one,
//! after `custody_allows_off_box` passed for an off-box sink. So no request
//! reaches a tracker that did not pass the check, whatever the caller does.
//! A tenant that does not parse, or whose canonical form differs from what
//! was written, is treated as restricted: it may reach a loopback sink, never
//! a remote one.

pub mod bridge;
pub mod mlflow;

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::tenant::Tenant;
use blut_types::trust::{DataClass, custody_allows_off_box};

use crate::config::SinkSpec;

/// The sink `spec` describes. `state_dir` is the sidecar's state directory;
/// a bridge sink keeps its run records and log under `<state_dir>/bridge/<name>`.
pub fn from_spec(spec: &SinkSpec, state_dir: &Path) -> Result<Box<dyn Sink>, String> {
    Ok(match spec {
        SinkSpec::Mlflow {
            name,
            url,
            token,
            experiment,
        } => Box::new(mlflow::MlflowSink::new(
            name.clone(),
            url,
            token.clone(),
            experiment.clone(),
        )?),
        SinkSpec::Wandb { .. } => Box::new(bridge::BridgeSink::new(bridge::BridgeSpec::of(
            spec, state_dir,
        )?)),
        SinkSpec::Trackio { .. } => Box::new(bridge::BridgeSink::new(bridge::BridgeSpec::of(
            spec, state_dir,
        )?)),
    })
}

/// Where a sink's bytes go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// This machine: a loopback address.
    Local,
    /// Anywhere else.
    OffBox,
}

/// Whether `url`'s host is a loopback address (`localhost`, `127.0.0.0/8`,
/// `::1`). Anything else, including a name that may resolve to loopback, is
/// off-box.
pub fn boundary_of(url: &str) -> Boundary {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or("");
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h)
    };
    let local = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if local {
        Boundary::Local
    } else {
        Boundary::OffBox
    }
}

/// The custody of one run: its tenant and what its data is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Custody {
    tenant: Option<Tenant>,
    class: DataClass,
}

impl Custody {
    /// The custody of a run whose tenant was written as `written` (empty is
    /// the `default` tenant). Unparseable, or not in canonical form: restricted.
    pub fn of_tenant(written: &str) -> Self {
        let tenant = Tenant::parse(written)
            .filter(|t| written.trim().is_empty() || t.to_string() == written);
        let class = match &tenant {
            Some(t) if !t.is_restricted() => DataClass::Internal,
            _ => DataClass::Restricted,
        };
        Self { tenant, class }
    }

    /// This custody, made stricter by what the run's job directory
    /// `job_dir` records, read by the one rule every sidecar follows
    /// ([`blut_types::trust::JobCustody::of_markers`]): its custody marker
    /// (what the engine's export boundary judged its launch to read) and its
    /// tenant marker, which must name this run's tenant. A marker that
    /// cannot be read is Restricted, and so is a missing custody marker, or
    /// a missing tenant marker of a job minted from
    /// [`blut_types::trust::MARKER_CUTOVER`] on.
    pub fn with_job_marker(mut self, job_dir: &Path) -> Self {
        use blut_types::trust::{CUSTODY_MARKER, JobCustody, MarkerRead, TENANT_MARKER};
        let job_id = job_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let read = |name: &str| std::fs::read_to_string(job_dir.join(name));
        let (tenant, custody) = (read(TENANT_MARKER), read(CUSTODY_MARKER));
        let job = JobCustody::of_markers(job_id, MarkerRead::of(&tenant), MarkerRead::of(&custody));
        self.class = self.class.stricter(job.class);
        // The job directory's tenant marker and the run's tenant must agree.
        if tenant.is_ok() && job.tenant != self.tenant {
            self.class = DataClass::Restricted;
        }
        self
    }

    /// This custody, Restricted.
    pub fn restricted(mut self) -> Self {
        self.class = DataClass::Restricted;
        self
    }

    /// Whether this run may leave the machine.
    pub fn allows_off_box(&self) -> bool {
        self.tenant
            .as_ref()
            .is_some_and(|t| custody_allows_off_box(t, self.class))
    }
}

/// Proof that [`deliver`] cleared a call. Only this module makes one.
pub struct Cleared {
    _private: (),
}

/// Why a delivery did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliverError {
    /// Custody refused it; the sink saw nothing.
    Refused,
    /// The sink failed. The text never holds run data.
    Sink(String),
}

impl std::fmt::Display for DeliverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused => f.write_str("custody: this run's data stays on this machine"),
            Self::Sink(message) => f.write_str(message),
        }
    }
}

/// Run `call` against `sink` only if `custody` lets the run reach it.
pub fn deliver<T>(
    sink: &mut dyn Sink,
    custody: &Custody,
    call: impl FnOnce(&mut dyn Sink, &Cleared) -> Result<T, String>,
) -> Result<T, DeliverError> {
    if sink.boundary() == Boundary::OffBox && !custody.allows_off_box() {
        return Err(DeliverError::Refused);
    }
    call(sink, &Cleared { _private: () }).map_err(DeliverError::Sink)
}

/// How a tracker run ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// Running.
    Running,
    /// Ended well.
    Finished,
    /// Ended in failure (failed, diverged, out of memory).
    Failed,
    /// Killed.
    Killed,
}

impl RunStatus {
    /// From the run ledger's `outcome`.
    pub fn of_outcome(outcome: &str) -> Self {
        match outcome {
            "completed" => Self::Finished,
            "killed" => Self::Killed,
            _ => Self::Failed,
        }
    }
}

/// What a run is opened with.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenRequest {
    /// The root run uid: the tag a lost link is found by.
    pub root_run_uid: String,
    /// The tracker project or experiment it goes in, when set.
    pub project: Option<String>,
    /// The run's display name.
    pub run_name: String,
    /// The run's tags.
    pub tags: Vec<(String, String)>,
    /// When it started, Unix milliseconds.
    pub start_ms: i64,
    /// The tracker run id a link names, if any.
    pub known_id: Option<String>,
}

/// What the tracker already holds: where to resume.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Floor {
    /// The latest step per metric key.
    pub steps: BTreeMap<String, i64>,
    /// The param keys set.
    pub params: Vec<String>,
    /// The highest `seq` delivered, from the run's `blut.seq` tag.
    pub seq: Option<u64>,
}

/// An opened tracker run.
#[derive(Clone, Debug, PartialEq)]
pub struct Opened {
    /// Its id.
    pub external_id: String,
    /// The experiment or project id.
    pub container_id: String,
    /// Its page.
    pub url: Option<String>,
    /// What it holds.
    pub floor: Floor,
    /// Whether it was created now.
    pub created: bool,
}

/// One metric value.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricOut {
    /// The key.
    pub key: String,
    /// The value, finite.
    pub value: f64,
    /// When, Unix milliseconds.
    pub timestamp_ms: i64,
    /// The step.
    pub step: i64,
    /// The `seq` of the line it came from; `None` for a summary value.
    pub seq: Option<u64>,
    /// The line's epoch, when it has one.
    pub epoch: Option<i64>,
}

/// One request's worth of data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    /// Metric values.
    pub metrics: Vec<MetricOut>,
    /// Params, sent once each.
    pub params: Vec<(String, String)>,
    /// Tags.
    pub tags: Vec<(String, String)>,
}

impl Batch {
    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty() && self.params.is_empty() && self.tags.is_empty()
    }
}

/// The most of each a single [`Sink::send`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Metric values.
    pub metrics: usize,
    /// Params.
    pub params: usize,
    /// Tags.
    pub tags: usize,
    /// All three together.
    pub total: usize,
}

/// A tracker.
pub trait Sink {
    /// The configured name.
    fn name(&self) -> &str;
    /// The kind, as a link records it.
    fn kind(&self) -> &'static str;
    /// Where its bytes go.
    fn boundary(&self) -> Boundary;
    /// The most one [`send`](Self::send) takes.
    fn limits(&self) -> Limits;
    /// Find or create the run, idempotently: the run `known_id` names, else
    /// the run tagged with the root run uid, else a new one.
    fn open(&mut self, cleared: &Cleared, request: &OpenRequest) -> Result<Opened, String>;
    /// What run `external_id` holds now.
    fn floor(&mut self, cleared: &Cleared, external_id: &str) -> Result<Floor, String>;
    /// Send one batch, within [`limits`](Self::limits).
    fn send(&mut self, cleared: &Cleared, external_id: &str, batch: &Batch) -> Result<(), String>;
    /// Set the run's status; `end_ms` for an ended one.
    fn set_status(
        &mut self,
        cleared: &Cleared,
        external_id: &str,
        status: RunStatus,
        end_ms: Option<i64>,
    ) -> Result<(), String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_is_local_and_everything_else_is_not() {
        for url in [
            "http://127.0.0.1:5000",
            "http://localhost:5000/x",
            "https://LOCALHOST",
            "http://[::1]:5000",
            "http://127.9.9.9",
        ] {
            assert_eq!(boundary_of(url), Boundary::Local, "{url}");
        }
        for url in [
            "http://10.0.0.1:5000",
            "https://mlflow.example.com",
            "http://127.0.0.1.example.com",
            "http://[::2]:1",
            "ftp://127.0.0.1",
        ] {
            assert_eq!(boundary_of(url), Boundary::OffBox, "{url}");
        }
    }

    #[test]
    fn custody_fails_closed() {
        assert!(Custody::of_tenant("").allows_off_box());
        assert!(Custody::of_tenant("research/vision").allows_off_box());
        assert!(!Custody::of_tenant("clinical").allows_off_box());
        assert!(!Custody::of_tenant("Restricted/x").allows_off_box());
        assert!(!Custody::of_tenant("a/b/c").allows_off_box());
        assert!(!Custody::of_tenant(" research").allows_off_box());
    }

    #[test]
    fn outcomes_map_to_statuses() {
        assert_eq!(RunStatus::of_outcome("completed"), RunStatus::Finished);
        assert_eq!(RunStatus::of_outcome("killed"), RunStatus::Killed);
        assert_eq!(RunStatus::of_outcome("oom"), RunStatus::Failed);
        assert_eq!(RunStatus::of_outcome("diverged"), RunStatus::Failed);
    }
}
