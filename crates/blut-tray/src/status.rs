// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut host presence show --json` says about the GPU, read as
//! untrusted text.
//!
//! The CLI is BLUT's, but the strings in it are not all BLUT's own: job ids,
//! node names and override reasons come from whoever launched the job or set
//! the override, and the checkpoint status comes from the training command.
//! So every string is cleaned ([`crate::text::clean`]), every number must be
//! a finite non-negative number below [`MAX_NUMBER`], at most [`MAX_JOBS`]
//! jobs are kept, and a field of the wrong type reads as absent. Only the
//! envelope is strict: the text must be one JSON object of a known schema
//! with a boolean `configured`, else the read is an error.

use serde_json::{Map, Value};

use crate::text::{MAX_TEXT, about, clean, clock};

/// The schemas of `presence show --json` this tray reads. The GPU handoff
/// contract adds `gpu_jobs` to v1 or ships it as v2.
pub const SCHEMAS: &[&str] = &[
    "blut.presence-show/v1",
    "blut.presence-show/v2",
    "blut.presence/v1",
    "blut.presence/v2",
];

/// The most GPU jobs kept from one read.
pub const MAX_JOBS: usize = 64;

/// The largest number read. A unix time in milliseconds stays below it for
/// another 30 000 years, and no step count or duration comes near it, so
/// anything larger is junk.
pub const MAX_NUMBER: f64 = 1e15;

/// The presence state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Presence {
    Present,
    Away,
    /// Anything else the CLI said, cleaned.
    Other(String),
}

/// A GPU job's state (contract: `gpu_jobs[].state`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobState {
    Running,
    Draining,
    Stopping,
    WaitingForGpu,
    Resuming,
    /// Anything else the CLI said, cleaned.
    Other(String),
}

impl JobState {
    fn parse(raw: &str) -> Self {
        match raw {
            "running" => JobState::Running,
            "draining" => JobState::Draining,
            "stopping" => JobState::Stopping,
            "waiting_for_gpu" => JobState::WaitingForGpu,
            "resuming" => JobState::Resuming,
            other => JobState::Other(clean(other, 24)),
        }
    }

    /// The word shown for it.
    pub fn word(&self) -> &str {
        match self {
            JobState::Running => "running",
            JobState::Draining => "draining",
            JobState::Stopping => "stopping",
            JobState::WaitingForGpu => "waiting for the GPU",
            JobState::Resuming => "resuming",
            JobState::Other(s) => s,
        }
    }

    /// Whether the job holds the GPU now.
    pub fn holds_gpu(&self) -> bool {
        matches!(
            self,
            JobState::Running | JobState::Draining | JobState::Stopping | JobState::Resuming
        )
    }
}

/// How a job gives the GPU up (contract: release modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// At its next scheduled checkpoint: no work lost.
    NextCheckpoint,
    /// SIGTERM: it checkpoints at the next safe point.
    Graceful,
    /// SIGKILL: everything since the last checkpoint is lost.
    Now,
}

impl Release {
    /// The value of `--release`.
    pub fn arg(self) -> &'static str {
        match self {
            Release::NextCheckpoint => "next-checkpoint",
            Release::Graceful => "graceful",
            Release::Now => "now",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "next-checkpoint" => Some(Release::NextCheckpoint),
            "graceful" => Some(Release::Graceful),
            "now" => Some(Release::Now),
            _ => None,
        }
    }

    /// The words shown for it.
    pub fn words(self) -> &'static str {
        match self {
            Release::NextCheckpoint => "at the next checkpoint",
            Release::Graceful => "graceful stop",
            Release::Now => "now",
        }
    }
}

/// One entry of `gpu_jobs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuJob {
    pub job: String,
    pub node: String,
    /// The GPUs, as shown: `1 GPU` for a count (what `blut` prints),
    /// `GPU 0,1` for a list of indices.
    pub gpus: String,
    pub class: String,
    pub preemptible: bool,
    pub drain: bool,
    pub state: JobState,
    /// The release in progress; `None` when none is, or when the CLI named a
    /// mode this tray does not know.
    pub release: Option<Release>,
    pub release_requested_unix_ms: Option<u64>,
    /// From the checkpoint-status record.
    pub step: Option<u64>,
    pub last_checkpoint_step: Option<u64>,
    pub last_checkpoint_unix_ms: Option<u64>,
    pub lose_if_now_secs: Option<u64>,
    pub next_checkpoint_in_secs: Option<u64>,
}

/// One read of `presence show --json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    /// `false`: no `[presence]` in the broker config.
    pub configured: bool,
    pub presence: Presence,
    /// `live`, `override` or `seam`.
    pub source: String,
    pub profile: String,
    pub why: String,
    /// The trigger that chose the profile, if one did.
    pub trigger: Option<String>,
    /// When the override in force ends.
    pub override_until_unix_ms: Option<u64>,
    /// `None`: this `blut` reports no GPU jobs (it predates the handoff).
    pub gpu_jobs: Option<Vec<GpuJob>>,
    /// Entries of `gpu_jobs` left out: not an object, no job id, or past
    /// [`MAX_JOBS`].
    pub skipped_jobs: usize,
}

/// Who has the GPU, as the icon shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuState {
    /// A GPU job holds it and nothing asked it back.
    Training,
    /// A GPU job is giving it back (draining to its checkpoint, or stopping).
    Draining,
    /// The owner is present and no GPU job holds it.
    Yours,
    /// Nobody is present and no GPU job holds it: it is offered to training.
    Away,
    /// No `[presence]` in the broker config.
    Off,
}

/// What "use the GPU now" would cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// No GPU job would be stopped.
    Nothing,
    /// The most any one job would lose, in seconds.
    About(u64),
    /// A job that would be stopped has no checkpoint time on record.
    Unknown,
}

fn text(obj: &Map<String, Value>, key: &str, max: usize) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(|s| clean(s, max))
}

/// A finite non-negative number below [`MAX_NUMBER`], rounded.
fn number(v: Option<&Value>) -> Option<u64> {
    let f = v?.as_f64()?;
    (f.is_finite() && (0.0..MAX_NUMBER).contains(&f)).then(|| f.round() as u64)
}

fn flag(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// A node or GPU list as shown: a string as it is, a number, or a list of
/// either joined with commas.
fn shown(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => clean(s, 32),
        Some(Value::Array(items)) => {
            let parts: Vec<String> = items
                .iter()
                .take(16)
                .filter_map(|item| match item {
                    Value::String(s) => Some(clean(s, 8)),
                    Value::Number(_) => number(Some(item)).map(|n| n.to_string()),
                    _ => None,
                })
                .collect();
            if parts.is_empty() {
                "-".into()
            } else {
                parts.join(",")
            }
        }
        Some(n @ Value::Number(_)) => number(Some(n)).map_or("-".into(), |n| n.to_string()),
        _ => "-".into(),
    }
}

/// `gpus` as shown: a number is a count (`1 GPU`, `2 GPUs`), a list or a
/// string names the GPUs (`GPU 0,1`).
fn gpus(v: Option<&Value>) -> String {
    match v {
        Some(n @ Value::Number(_)) => match number(Some(n)) {
            Some(1) => "1 GPU".into(),
            Some(count) => format!("{count} GPUs"),
            None => "-".into(),
        },
        other => match shown(other).as_str() {
            "-" => "-".into(),
            named => format!("GPU {named}"),
        },
    }
}

fn job(entry: &Value) -> Option<GpuJob> {
    let obj = entry.as_object()?;
    let job = text(obj, "job", 64).filter(|j| !j.is_empty())?;
    let checkpoint = obj.get("checkpoint").and_then(Value::as_object);
    let from_checkpoint = |key: &str| checkpoint.and_then(|c| number(c.get(key)));
    Some(GpuJob {
        job,
        node: shown(obj.get("node")),
        gpus: gpus(obj.get("gpus")),
        class: text(obj, "class", 24).unwrap_or_else(|| "-".into()),
        preemptible: flag(obj, "preemptible"),
        drain: flag(obj, "drain"),
        state: JobState::parse(obj.get("state").and_then(Value::as_str).unwrap_or("")),
        release: obj
            .get("release")
            .and_then(Value::as_str)
            .and_then(Release::parse),
        release_requested_unix_ms: number(obj.get("release_requested_unix_ms")),
        step: from_checkpoint("step"),
        last_checkpoint_step: from_checkpoint("last_checkpoint_step"),
        last_checkpoint_unix_ms: from_checkpoint("last_checkpoint_unix_ms"),
        lose_if_now_secs: number(obj.get("lose_if_now_secs")),
        next_checkpoint_in_secs: number(obj.get("next_checkpoint_in_secs")),
    })
}

impl Status {
    /// Read `presence show --json` output.
    pub fn parse(text_in: &str) -> Result<Status, String> {
        let value: Value =
            serde_json::from_str(text_in).map_err(|e| format!("the CLI printed no JSON: {e}"))?;
        let obj = value
            .as_object()
            .ok_or("the CLI printed JSON that is not an object")?;
        let schema = obj
            .get("schema")
            .and_then(Value::as_str)
            .ok_or("the CLI's JSON has no schema")?;
        if !SCHEMAS.contains(&schema) {
            return Err(format!(
                "the CLI printed schema {}, not presence show's",
                clean(schema, 48)
            ));
        }
        let configured = obj
            .get("configured")
            .and_then(Value::as_bool)
            .ok_or("the CLI's JSON says nothing of `configured`")?;
        if !configured {
            return Ok(Status::off());
        }
        let presence = match obj.get("state").and_then(Value::as_str) {
            Some("present") => Presence::Present,
            Some("away") => Presence::Away,
            Some(other) => Presence::Other(clean(other, 24)),
            None => Presence::Other("unknown".into()),
        };
        let trigger = obj
            .get("trigger")
            .and_then(Value::as_object)
            .and_then(|t| text(t, "trigger", 32));
        let override_until_unix_ms = number(obj.get("override_until_unix_ms")).or_else(|| {
            obj.get("override")
                .and_then(Value::as_object)
                .and_then(|o| number(o.get("until_unix_ms")))
        });
        let mut skipped_jobs = 0;
        let gpu_jobs = match obj.get("gpu_jobs") {
            None | Some(Value::Null) => None,
            Some(Value::Array(entries)) => {
                let mut jobs = Vec::new();
                for entry in entries {
                    match job(entry) {
                        Some(j) if jobs.len() < MAX_JOBS => jobs.push(j),
                        _ => skipped_jobs += 1,
                    }
                }
                Some(jobs)
            }
            Some(_) => return Err("the CLI's gpu_jobs is not a list".into()),
        };
        Ok(Status {
            configured: true,
            presence,
            source: text(obj, "source", 16).unwrap_or_else(|| "-".into()),
            profile: text(obj, "profile", 32).unwrap_or_else(|| "-".into()),
            why: text(obj, "why", MAX_TEXT).unwrap_or_default(),
            trigger,
            override_until_unix_ms,
            gpu_jobs,
            skipped_jobs,
        })
    }

    /// Presence is off.
    pub fn off() -> Status {
        Status {
            configured: false,
            presence: Presence::Other("off".into()),
            source: "-".into(),
            profile: "-".into(),
            why: String::new(),
            trigger: None,
            override_until_unix_ms: None,
            gpu_jobs: None,
            skipped_jobs: 0,
        }
    }

    fn jobs(&self) -> &[GpuJob] {
        self.gpu_jobs.as_deref().unwrap_or(&[])
    }

    /// Whether an override is in force (so "back to automatic" means something).
    pub fn has_override(&self) -> bool {
        self.source == "override"
    }

    /// Who has the GPU.
    pub fn gpu_state(&self) -> GpuState {
        if !self.configured {
            return GpuState::Off;
        }
        let jobs = self.jobs();
        if jobs
            .iter()
            .any(|j| matches!(j.state, JobState::Draining | JobState::Stopping))
        {
            GpuState::Draining
        } else if jobs
            .iter()
            .any(|j| matches!(j.state, JobState::Running | JobState::Resuming))
        {
            GpuState::Training
        } else if self.presence == Presence::Present {
            GpuState::Yours
        } else {
            GpuState::Away
        }
    }

    /// What "use the GPU now" would lose: the most any one job that holds
    /// the GPU and would be stopped loses. A job that is not preemptible is
    /// never stopped.
    pub fn loss_if_now(&self) -> Loss {
        let mut most = None;
        for j in self
            .jobs()
            .iter()
            .filter(|j| j.state.holds_gpu() && j.preemptible)
        {
            match j.lose_if_now_secs {
                Some(secs) => most = Some(most.unwrap_or(0).max(secs)),
                None => return Loss::Unknown,
            }
        }
        most.map_or(Loss::Nothing, Loss::About)
    }

    /// When the GPU would be free after "use the GPU at the next checkpoint":
    /// the latest next checkpoint of the jobs that drain. `None` when one is
    /// unknown or no job drains.
    pub fn next_checkpoint_secs(&self) -> Option<u64> {
        let draining: Vec<&GpuJob> = self
            .jobs()
            .iter()
            .filter(|j| {
                j.preemptible
                    && j.drain
                    && matches!(
                        j.state,
                        JobState::Running | JobState::Resuming | JobState::Draining
                    )
            })
            .collect();
        if draining.is_empty() {
            return None;
        }
        draining
            .iter()
            .map(|j| j.next_checkpoint_in_secs)
            .collect::<Option<Vec<u64>>>()
            .and_then(|v| v.into_iter().max())
    }

    /// GPU jobs waiting for the GPU.
    pub fn waiting(&self) -> usize {
        self.jobs()
            .iter()
            .filter(|j| j.state == JobState::WaitingForGpu)
            .count()
    }

    /// The one-line summary: `GPU: training (next checkpoint ~6 min)`.
    pub fn summary(&self, tz: &jiff::tz::TimeZone) -> String {
        let until = || self.override_until_unix_ms.and_then(|ms| clock(ms, tz));
        match self.gpu_state() {
            GpuState::Off => "GPU: presence is off".into(),
            GpuState::Training => match self.next_checkpoint_secs() {
                Some(s) => format!("GPU: training (next checkpoint {})", about(s)),
                None => "GPU: training".into(),
            },
            GpuState::Draining => {
                if self.jobs().iter().any(|j| j.state == JobState::Stopping) {
                    "GPU: training is stopping".into()
                } else {
                    match self.next_checkpoint_secs() {
                        Some(s) => format!("GPU: draining (yours at the checkpoint, {})", about(s)),
                        None => "GPU: draining (yours at the next checkpoint)".into(),
                    }
                }
            }
            GpuState::Yours => {
                let mut out = match (self.has_override(), until(), &self.trigger) {
                    (true, Some(t), _) => format!("GPU: yours until {t}"),
                    (_, _, Some(trigger)) => format!("GPU: yours ({trigger})"),
                    _ => "GPU: yours".into(),
                };
                let waiting = self.waiting();
                if waiting > 0 {
                    out.push_str(&format!(
                        ", {waiting} job{} waiting",
                        if waiting == 1 { "" } else { "s" }
                    ));
                }
                out
            }
            GpuState::Away => match (self.has_override(), until()) {
                (true, Some(t)) => format!("GPU: given back to training until {t}"),
                _ if self.waiting() > 0 => "GPU: free, training resumes".into(),
                _ if matches!(self.presence, Presence::Other(_)) => {
                    "GPU: free (presence unknown)".into()
                }
                _ => "GPU: free for training".into(),
            },
        }
    }

    /// The presence line: `presence present (override) · profile present`.
    pub fn presence_line(&self) -> String {
        if !self.configured {
            return "presence is off: no [presence] in the broker config".into();
        }
        let state = match &self.presence {
            Presence::Present => "present",
            Presence::Away => "away",
            Presence::Other(s) => s,
        };
        let mut out = format!(
            "presence {state} ({}) · profile {}",
            self.source, self.profile
        );
        if let Some(t) = &self.trigger {
            out.push_str(&format!(" (trigger {t})"));
        }
        out
    }

    /// One line per GPU job, for the tooltip.
    pub fn job_lines(&self, now_ms: u64) -> Vec<String> {
        let mut out: Vec<String> = self
            .jobs()
            .iter()
            .map(|j| {
                let mut line = format!(
                    "{} node {} on {}: {}",
                    j.job,
                    j.node,
                    j.gpus,
                    j.state.word()
                );
                if let Some(r) = j.release {
                    line.push_str(&format!(" ({})", r.words()));
                }
                if let Some(at) = j.last_checkpoint_unix_ms {
                    line.push_str(&format!(
                        ", checkpoint {} ago",
                        about(now_ms.saturating_sub(at) / 1000)
                    ));
                }
                if !j.preemptible {
                    line.push_str(", not preemptible");
                }
                line
            })
            .collect();
        if self.configured && self.gpu_jobs.is_none() {
            out.push("this blut reports no GPU jobs (it predates the handoff)".into());
        }
        if self.skipped_jobs > 0 {
            out.push(format!(
                "{} unreadable GPU job entries left out",
                self.skipped_jobs
            ));
        }
        out
    }
}
