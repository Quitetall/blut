// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GPU handoff as the CLI reports it, and the command lines that change
//! it.
//!
//! The cockpit reads `blut host presence show --json` (the GPU handoff
//! contract adds `gpu_jobs`: one entry per local GPU lease, with its state,
//! the release in progress, its last checkpoint and what stopping it now
//! would lose) and acts with `blut host presence set|clear`. It calls the
//! CLI, not the engine's functions, so the cockpit, the tray (`blut-tray`)
//! and the GUI read and change the GPU the same way.
//!
//! The strings in that JSON are not all BLUT's: job ids, node names and
//! override reasons come from whoever launched the job or set the override,
//! and the checkpoint status from the training command. So every string is
//! cleaned (control and bidi characters replaced, length capped), every
//! number must be finite, non-negative and below [`MAX_NUMBER`], at most
//! [`MAX_JOBS`] jobs are kept, and a field of the wrong type reads as absent.
//! Only the envelope is strict.
//!
//! `blut-tray` reads the same JSON with its own copy of these rules (it links
//! nothing of BLUT); both are tested against `tests/fixtures/gpu_handoff/`.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

/// The schemas of `presence show --json` read here.
pub(crate) const SCHEMAS: &[&str] = &[
    "blut.presence-show/v1",
    "blut.presence-show/v2",
    "blut.presence/v1",
    "blut.presence/v2",
];

/// The most GPU jobs kept from one read.
pub(crate) const MAX_JOBS: usize = 64;

/// The largest number read; anything larger is junk.
pub(crate) const MAX_NUMBER: f64 = 1e15;

/// The longest free text kept (a reason), in characters.
const MAX_TEXT: usize = 120;

/// The most stdout a CLI command may print.
const MAX_STDOUT: usize = 1 << 20;
/// The most stderr kept for an error message.
const MAX_STDERR: usize = 16 << 10;
/// How long one CLI command may take.
pub(crate) const CLI_TIMEOUT: Duration = Duration::from_secs(20);
/// The longest override the CLI takes, in seconds.
pub(crate) const MAX_FOR_SECS: u64 = 24 * 3600;

// ── text ────────────────────────────────────────────────────────────

/// A CLI string made safe to draw: control and bidi characters become
/// U+FFFD, and it is cut to `max` characters (with `…`).
pub(crate) fn clean(raw: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, c) in raw.chars().enumerate() {
        if i == max {
            out.push('…');
            break;
        }
        let bidi = matches!(
            c,
            '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        );
        out.push(if c.is_control() || bidi {
            '\u{FFFD}'
        } else {
            c
        });
    }
    out
}

/// `<1 min`, `~12 min`, `~2 h 5 min`.
pub(crate) fn about(secs: u64) -> String {
    if secs < 60 {
        return "<1 min".into();
    }
    let mins = secs.saturating_add(30) / 60;
    if mins < 60 {
        return format!("~{mins} min");
    }
    match (mins / 60, mins % 60) {
        (h, 0) => format!("~{h} h"),
        (h, m) => format!("~{h} h {m} min"),
    }
}

/// A unix time in milliseconds as `23:00` in `tz`.
pub(crate) fn clock(unix_ms: u64, tz: &jiff::tz::TimeZone) -> Option<String> {
    let ts = jiff::Timestamp::from_millisecond(i64::try_from(unix_ms).ok()?).ok()?;
    Some(
        ts.to_zoned_datetime(tz.clone())
            .strftime("%H:%M")
            .to_string(),
    )
}

// ── the model ───────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Presence {
    Present,
    Away,
    Other(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum JobState {
    Running,
    Draining,
    Stopping,
    WaitingForGpu,
    Resuming,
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
            other => JobState::Other(clean(other, 16)),
        }
    }

    /// The table's word.
    pub(crate) fn word(&self) -> &str {
        match self {
            JobState::Running => "running",
            JobState::Draining => "draining",
            JobState::Stopping => "stopping",
            JobState::WaitingForGpu => "waiting",
            JobState::Resuming => "resuming",
            JobState::Other(s) => s,
        }
    }

    pub(crate) fn holds_gpu(&self) -> bool {
        matches!(
            self,
            JobState::Running | JobState::Draining | JobState::Stopping | JobState::Resuming
        )
    }
}

/// A release mode (`--release`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release {
    NextCheckpoint,
    Graceful,
    Now,
}

impl Release {
    pub(crate) fn arg(self) -> &'static str {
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

    /// The table's word.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Release::NextCheckpoint => "next ckpt",
            Release::Graceful => "graceful",
            Release::Now => "now",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GpuJob {
    pub job: String,
    pub node: String,
    /// The GPUs, as shown: `1 GPU` for a count (what `blut` prints),
    /// `GPU 0,1` for a list of indices.
    pub gpus: String,
    pub class: String,
    pub preemptible: bool,
    pub drain: bool,
    pub state: JobState,
    pub release: Option<Release>,
    pub last_checkpoint_step: Option<u64>,
    pub last_checkpoint_unix_ms: Option<u64>,
    pub lose_if_now_secs: Option<u64>,
    pub next_checkpoint_in_secs: Option<u64>,
}

/// One read of `presence show --json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GpuStatus {
    pub configured: bool,
    pub presence: Presence,
    pub source: String,
    pub profile: String,
    pub why: String,
    pub trigger: Option<String>,
    pub override_until_unix_ms: Option<u64>,
    /// `None`: this `blut` reports no GPU jobs (it predates the handoff).
    pub gpu_jobs: Option<Vec<GpuJob>>,
    pub skipped_jobs: usize,
}

/// Who has the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuState {
    Training,
    Draining,
    Yours,
    Away,
    Off,
}

/// What "use the GPU now" would lose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loss {
    Nothing,
    About(u64),
    Unknown,
}

fn text(obj: &Map<String, Value>, key: &str, max: usize) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(|s| clean(s, max))
}

fn number(v: Option<&Value>) -> Option<u64> {
    let f = v?.as_f64()?;
    (f.is_finite() && (0.0..MAX_NUMBER).contains(&f)).then(|| f.round() as u64)
}

fn flag(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_bool).unwrap_or(false)
}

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
    let ckpt = obj.get("checkpoint").and_then(Value::as_object);
    let from_ckpt = |key: &str| ckpt.and_then(|c| number(c.get(key)));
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
        last_checkpoint_step: from_ckpt("last_checkpoint_step"),
        last_checkpoint_unix_ms: from_ckpt("last_checkpoint_unix_ms"),
        lose_if_now_secs: number(obj.get("lose_if_now_secs")),
        next_checkpoint_in_secs: number(obj.get("next_checkpoint_in_secs")),
    })
}

impl GpuStatus {
    pub(crate) fn parse(raw: &str) -> Result<GpuStatus, String> {
        let value: Value =
            serde_json::from_str(raw).map_err(|e| format!("the CLI printed no JSON: {e}"))?;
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
            return Ok(GpuStatus::off());
        }
        let presence = match obj.get("state").and_then(Value::as_str) {
            Some("present") => Presence::Present,
            Some("away") => Presence::Away,
            Some(other) => Presence::Other(clean(other, 24)),
            None => Presence::Other("unknown".into()),
        };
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
        Ok(GpuStatus {
            configured: true,
            presence,
            source: text(obj, "source", 16).unwrap_or_else(|| "-".into()),
            profile: text(obj, "profile", 32).unwrap_or_else(|| "-".into()),
            why: text(obj, "why", MAX_TEXT).unwrap_or_default(),
            trigger: obj
                .get("trigger")
                .and_then(Value::as_object)
                .and_then(|t| text(t, "trigger", 32)),
            override_until_unix_ms: number(obj.get("override_until_unix_ms")).or_else(|| {
                obj.get("override")
                    .and_then(Value::as_object)
                    .and_then(|o| number(o.get("until_unix_ms")))
            }),
            gpu_jobs,
            skipped_jobs,
        })
    }

    pub(crate) fn off() -> GpuStatus {
        GpuStatus {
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

    pub(crate) fn jobs(&self) -> &[GpuJob] {
        self.gpu_jobs.as_deref().unwrap_or(&[])
    }

    pub(crate) fn has_override(&self) -> bool {
        self.source == "override"
    }

    pub(crate) fn gpu_state(&self) -> GpuState {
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

    /// The jobs "use the GPU now" stops: preemptible ones holding the GPU.
    pub(crate) fn stopped_now(&self) -> Vec<&GpuJob> {
        self.jobs()
            .iter()
            .filter(|j| j.state.holds_gpu() && j.preemptible)
            .collect()
    }

    pub(crate) fn loss_if_now(&self) -> Loss {
        let mut most = None;
        for j in self.stopped_now() {
            match j.lose_if_now_secs {
                Some(secs) => most = Some(most.unwrap_or(0).max(secs)),
                None => return Loss::Unknown,
            }
        }
        most.map_or(Loss::Nothing, Loss::About)
    }

    /// When the GPU would be free at the next checkpoint: the latest next
    /// checkpoint of the jobs that drain.
    pub(crate) fn next_checkpoint_secs(&self) -> Option<u64> {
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

    pub(crate) fn waiting(&self) -> usize {
        self.jobs()
            .iter()
            .filter(|j| j.state == JobState::WaitingForGpu)
            .count()
    }

    /// `GPU: training (next checkpoint ~6 min)`: the status bar's segment and
    /// the view's heading. Same words as the tray's.
    pub(crate) fn summary(&self, tz: &jiff::tz::TimeZone) -> String {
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

    /// `presence away (live) · profile away (trigger gamemode)`.
    pub(crate) fn presence_line(&self) -> String {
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
}

// ── actions ─────────────────────────────────────────────────────────

/// How long an action lasts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum For {
    Hours(u8),
    /// Until the next 08:00, local time.
    UntilMorning,
}

/// The local time "until morning" ends at.
pub(crate) const MORNING: (i8, i8) = (8, 0);

impl For {
    pub(crate) const CHOICES: [For; 3] = [For::Hours(1), For::Hours(3), For::UntilMorning];

    pub(crate) fn words(self) -> String {
        match self {
            For::Hours(1) => "for 1 hour".into(),
            For::Hours(h) => format!("for {h} hours"),
            For::UntilMorning => format!("until morning ({:02}:{:02})", MORNING.0, MORNING.1),
        }
    }

    /// The next choice, round.
    pub(crate) fn next(self) -> For {
        let at = For::CHOICES.iter().position(|c| *c == self).unwrap_or(0);
        For::CHOICES[(at + 1) % For::CHOICES.len()]
    }

    /// Seconds from `now`, at least 60, at most [`MAX_FOR_SECS`].
    pub(crate) fn secs(self, now: &jiff::ZonedDateTime) -> u64 {
        let secs = match self {
            For::Hours(h) => u64::from(h) * 3600,
            For::UntilMorning => until_morning(now),
        };
        secs.clamp(60, MAX_FOR_SECS)
    }
}

/// Seconds to the next [`MORNING`] strictly after `now`.
fn until_morning(now: &jiff::ZonedDateTime) -> u64 {
    let next = now
        .date()
        .at(MORNING.0, MORNING.1, 0, 0)
        .to_zoned_datetime(now.time_zone().clone())
        .ok()
        .and_then(|today| {
            if today.timestamp() > now.timestamp() {
                Some(today)
            } else {
                today.tomorrow().ok()
            }
        });
    match next {
        Some(next) => {
            u64::try_from(next.timestamp().as_second() - now.timestamp().as_second()).unwrap_or(0)
        }
        None => MAX_FOR_SECS,
    }
}

/// `--for` in whole minutes, rounded up: `9h27m`, `45m`.
pub(crate) fn for_arg(secs: u64) -> String {
    let mins = secs.div_ceil(60).clamp(1, MAX_FOR_SECS / 60);
    match (mins / 60, mins % 60) {
        (0, m) => format!("{m}m"),
        (h, 0) => format!("{h}h"),
        (h, m) => format!("{h}h{m}m"),
    }
}

/// An action on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Take { release: Release, for_: For },
    GiveBack { for_: For },
    Automatic,
}

/// Who the override's reason names.
pub(crate) const FROM: &str = "blut tui";

impl Action {
    pub(crate) fn what(self) -> &'static str {
        match self {
            Action::Take {
                release: Release::NextCheckpoint,
                ..
            } => "use the GPU at the next checkpoint",
            Action::Take {
                release: Release::Graceful,
                ..
            } => "use the GPU (graceful stop)",
            Action::Take {
                release: Release::Now,
                ..
            } => "use the GPU now",
            Action::GiveBack { .. } => "give the GPU back",
            Action::Automatic => "back to automatic",
        }
    }

    /// The command line after the CLI program.
    pub(crate) fn argv(self, now: &jiff::ZonedDateTime) -> Vec<String> {
        let mut argv: Vec<String> = vec!["host".into(), "presence".into()];
        let reason = format!("{FROM}: {}", self.what());
        match self {
            Action::Take { release, for_ } => argv.extend([
                "set".into(),
                "present".into(),
                "--for".into(),
                for_arg(for_.secs(now)),
                "--release".into(),
                release.arg().into(),
                "--reason".into(),
                reason,
            ]),
            Action::GiveBack { for_ } => argv.extend([
                "set".into(),
                "away".into(),
                "--for".into(),
                for_arg(for_.secs(now)),
                "--reason".into(),
                reason,
            ]),
            Action::Automatic => argv.push("clear".into()),
        }
        argv.push("--json".into());
        argv
    }
}

/// `host presence show --json`.
pub(crate) fn show_argv() -> Vec<String> {
    ["host", "presence", "show", "--json"]
        .map(String::from)
        .to_vec()
}

// ── the CLI ─────────────────────────────────────────────────────────

/// The `blut` program the cockpit runs: `$BLUT_CLI`; else this program when
/// it is a cookbook binary (it carries the engine's CLI, same version as this
/// cockpit); else `blut` on PATH (the standalone `blut-tui` has no CLI).
pub(crate) fn cli_program() -> PathBuf {
    if let Some(p) = std::env::var_os("BLUT_CLI").filter(|v| !v.is_empty()) {
        return p.into();
    }
    match std::env::current_exe() {
        Ok(exe) if exe.file_stem().is_some_and(|s| s != "blut-tui") => exe,
        _ => "blut".into(),
    }
}

fn read_capped<R: Read + Send + 'static>(r: R, cap: usize) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = r.take(cap as u64 + 1).read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

/// Run `program ARGS…` with a deadline and capped output; its stdout when it
/// exits 0, else one line saying why not. Blocks.
pub(crate) fn run_bounded(
    program: &std::path::Path,
    args: &[String],
    timeout: Duration,
) -> Result<String, String> {
    let words: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .take_while(|a| !a.starts_with('-'))
        .collect();
    let what = format!(
        "`{}`",
        clean(&format!("{} {}", program.display(), words.join(" ")), 120)
    );
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // ETXTBSY: a program just written (an update in progress) is busy for a
    // moment; try a few times before calling it a failure.
    let mut tries = 0;
    let mut child = loop {
        match cmd.spawn() {
            Ok(child) => break child,
            Err(e) if e.raw_os_error() == Some(26) && tries < 10 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("cannot run {}: {e}", program.display())),
        }
    };
    let out = child.stdout.take().map(|s| read_capped(s, MAX_STDOUT));
    let err = child.stderr.take().map(|s| read_capped(s, MAX_STDERR));
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{what} took longer than {}s and was stopped",
                    timeout.as_secs()
                ));
            }
            Err(e) => return Err(format!("waiting for {what}: {e}")),
        }
    };
    let collect = |rx: Option<mpsc::Receiver<Vec<u8>>>| {
        rx.and_then(|rx| rx.recv_timeout(Duration::from_secs(2)).ok())
    };
    let stdout = collect(out).ok_or_else(|| format!("{what} left its output open"))?;
    let stderr = collect(err).unwrap_or_default();
    if stdout.len() > MAX_STDOUT {
        return Err(format!("{what} printed more than {MAX_STDOUT} bytes"));
    }
    if !status.success() {
        let text = String::from_utf8_lossy(&stderr);
        let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        return Err(format!(
            "{what} failed ({status}): {}",
            clean(first.trim(), 160)
        ));
    }
    String::from_utf8(stdout).map_err(|_| format!("{what} printed text that is not UTF-8"))
}

/// Reads the status: the cockpit's runs `presence show` through the CLI.
pub(crate) type Source = fn() -> Result<GpuStatus, String>;

/// Runs an action's command line; its stdout, or why it failed.
pub(crate) type Runner = fn(&[String]) -> Result<String, String>;

/// [`Source`] of the cockpit.
pub(crate) fn read_cli() -> Result<GpuStatus, String> {
    run_bounded(&cli_program(), &show_argv(), CLI_TIMEOUT).and_then(|out| GpuStatus::parse(&out))
}

/// [`Runner`] of the cockpit.
pub(crate) fn run_cli(args: &[String]) -> Result<String, String> {
    run_bounded(&cli_program(), args, CLI_TIMEOUT)
}

/// [`Runner`] of the tests: never runs a program, so no test can change the
/// host's presence.
pub(crate) fn refuse(_args: &[String]) -> Result<String, String> {
    Err("tests run no CLI".into())
}
