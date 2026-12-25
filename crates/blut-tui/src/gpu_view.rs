// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GPU handoff view (`U`) and the status bar's GPU segment.
//!
//! The view shows who has the GPU, each GPU job with its last checkpoint,
//! when it checkpoints next and what stopping it now would lose, and four
//! actions, each a `blut host presence` command line ([`gpu::Action::argv`]):
//! use the GPU at the next checkpoint (`n`), use it now (`t`, behind a
//! confirm that states the loss), give it back (`g`), back to automatic
//! (`a`); `d` picks how long (an hour, three hours, until morning).
//!
//! The status is read from the CLI off the UI thread, every
//! [`READ_EVERY_HERE`] while the view is open and every [`READ_EVERY`]
//! elsewhere (the status bar shows it on every view). Actions run off the UI
//! thread too and report through a channel, after which the status is read
//! again. Rendering is pure over [`GpuView`], so tests draw fixed reads.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent};
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};

use super::gpu::{self, Action, For, GpuState, GpuStatus, Loss, Release};
use super::keymap::{self, Ctx};
use super::{App, View, theme};

/// How often the status is read while the view is shown.
pub(crate) const READ_EVERY_HERE: Duration = Duration::from_secs(3);
/// How often it is read for the status bar on other views.
pub(crate) const READ_EVERY: Duration = Duration::from_secs(10);

/// The clock: now, in the zone times are shown in.
pub(crate) type Clock = fn() -> jiff::ZonedDateTime;

fn system_now() -> jiff::ZonedDateTime {
    jiff::ZonedDateTime::now()
}

/// The tests' clock: 2026-12-23 21:00 UTC, the fixtures' "now".
pub(crate) fn fixed_now() -> jiff::ZonedDateTime {
    jiff::Timestamp::from_millisecond(1_798_059_600_000)
        .expect("a valid time")
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
}

/// The view's state, held by the App.
pub(crate) struct GpuView {
    /// The last read; `None` until one lands.
    pub(crate) read: Option<Result<GpuStatus, String>>,
    read_at: Option<Instant>,
    reading: Option<mpsc::Receiver<Result<GpuStatus, String>>>,
    /// Read at the next tick, whatever the cadence says.
    pub(crate) force: bool,
    /// How long the next action lasts.
    pub(crate) for_: For,
    /// "Use the GPU now" waiting for its y/N.
    pub(crate) confirm: Option<Action>,
    /// The view Esc and `b` return to.
    pub(crate) back: View,
    /// Actions started and not reported yet.
    pub(crate) in_flight: usize,
    outcome_tx: mpsc::Sender<String>,
    outcome_rx: mpsc::Receiver<String>,
    /// Reads the status; `None` reads nothing (the tests' default).
    pub(crate) source: Option<gpu::Source>,
    pub(crate) runner: gpu::Runner,
    pub(crate) now: Clock,
}

impl GpuView {
    pub(crate) fn new() -> Self {
        let (outcome_tx, outcome_rx) = mpsc::channel();
        Self {
            read: None,
            read_at: None,
            reading: None,
            force: false,
            for_: For::Hours(3),
            confirm: None,
            back: View::Console,
            in_flight: 0,
            outcome_tx,
            outcome_rx,
            source: if cfg!(test) {
                None
            } else {
                Some(gpu::read_cli as gpu::Source)
            },
            runner: if cfg!(test) {
                gpu::refuse
            } else {
                gpu::run_cli
            },
            now: if cfg!(test) { fixed_now } else { system_now },
        }
    }

    /// A read of a training job and an open "use the GPU now" confirm, so
    /// `blut tui --check` draws the table and the modal without the CLI.
    pub(crate) fn sample() -> Self {
        let mut v = Self::new();
        v.source = None;
        v.read = Some(GpuStatus::parse(SAMPLE));
        v.confirm = Some(Action::Take {
            release: Release::Now,
            for_: v.for_,
        });
        v
    }

    fn tz(&self) -> jiff::tz::TimeZone {
        (self.now)().time_zone().clone()
    }

    fn now_ms(&self) -> u64 {
        u64::try_from((self.now)().timestamp().as_millisecond()).unwrap_or(0)
    }

    /// The last read, when it succeeded.
    pub(crate) fn status(&self) -> Option<&GpuStatus> {
        self.read.as_ref().and_then(|r| r.as_ref().ok())
    }

    fn take_read(&mut self) {
        let Some(rx) = &self.reading else {
            return;
        };
        match rx.try_recv() {
            Ok(read) => {
                self.read = Some(read);
                self.read_at = Some(Instant::now());
                self.reading = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.read = Some(Err("the status read stopped without an answer".into()));
                self.read_at = Some(Instant::now());
                self.reading = None;
            }
        }
    }

    /// Take in a finished read, and start one when it is due: off the UI
    /// thread inside the cockpit's runtime, inline without one. `here`: the
    /// view is shown. Never blocks inside the runtime.
    pub(crate) fn tick(&mut self, here: bool) {
        self.take_read();
        let Some(source) = self.source else {
            return;
        };
        if self.reading.is_some() {
            return;
        }
        let every = if here { READ_EVERY_HERE } else { READ_EVERY };
        if !self.force && self.read_at.is_some_and(|at| at.elapsed() < every) {
            return;
        }
        self.force = false;
        let (tx, rx) = mpsc::channel();
        let work = move || {
            let _ = tx.send(source());
        };
        self.reading = Some(rx);
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn_blocking(work);
            }
            Err(_) => work(),
        }
        self.take_read();
    }

    /// Run `action`: off the UI thread in the cockpit, inline without a
    /// runtime. Returns the status line.
    pub(crate) fn start(&mut self, action: Action) -> String {
        let argv = action.argv(&(self.now)());
        let runner = self.runner;
        let tx = self.outcome_tx.clone();
        let tz = self.tz();
        let work = move || {
            let line = match runner(&argv) {
                Ok(out) => done_line(action, &out, &tz),
                Err(e) => e,
            };
            let _ = tx.send(line);
        };
        self.in_flight += 1;
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn_blocking(work);
            }
            Err(_) => work(),
        }
        format!("{}…", action.what())
    }

    /// The outcomes of the actions that finished, oldest first. A finished
    /// action makes the next tick read the status again.
    pub(crate) fn take_outcomes(&mut self) -> Vec<String> {
        let done: Vec<String> = self.outcome_rx.try_iter().collect();
        if !done.is_empty() {
            self.in_flight = self.in_flight.saturating_sub(done.len());
            self.force = true;
        }
        done
    }

    /// The status bar's segment: `GPU: training (next checkpoint ~6 min)`.
    /// `None` before the first read and when presence is off (the presence
    /// part of the bar says so).
    pub(crate) fn segment(&self) -> Option<Span<'static>> {
        match self.read.as_ref()? {
            Ok(s) if !s.configured => None,
            Ok(s) => Some(Span::styled(
                s.summary(&self.tz()),
                state_style(s.gpu_state()),
            )),
            Err(_) => Some(Span::styled(
                format!(
                    "GPU: ? ({} shows why)",
                    keymap::key_of(Ctx::Console, keymap::Action::Gpu).unwrap_or("?")
                ),
                theme::error(),
            )),
        }
    }
}

/// What the status line says when an action succeeded: when its override
/// ends, read from the set result's `until_unix_ms`.
fn done_line(action: Action, stdout: &str, tz: &jiff::tz::TimeZone) -> String {
    let until = serde_json::from_str::<serde_json::Value>(stdout)
        .ok()
        .and_then(|v| v.get("until_unix_ms").and_then(serde_json::Value::as_u64))
        .and_then(|ms| gpu::clock(ms, tz));
    match (action, until) {
        (Action::Automatic, _) => "back to automatic: presence is read live again".into(),
        (_, Some(t)) => format!("asked: {} (until {t})", action.what()),
        (_, None) => format!("asked: {}", action.what()),
    }
}

/// A training job, as `presence show --json` prints it, for the self-check.
const SAMPLE: &str = r#"{"schema":"blut.presence-show/v1","configured":true,
"state":"away","source":"live","profile":"away","why":"a sample, not this host",
"gpu_jobs":[{"job":"20261201-100000-000000001","node":"train","gpus":[0],
"class":"batch","preemptible":true,"drain":true,"state":"running","release":null,
"checkpoint":{"schema":"blut.checkpoint-status/v1","step":4321,
"last_checkpoint_step":4000,"last_checkpoint_unix_ms":null},
"lose_if_now_secs":720,"next_checkpoint_in_secs":360}]}"#;

fn state_style(state: GpuState) -> Style {
    match state {
        GpuState::Training => theme::success(),
        GpuState::Draining => theme::warning(),
        GpuState::Yours => theme::highlight(),
        GpuState::Away | GpuState::Off => theme::dim(),
    }
}

// ── keys ────────────────────────────────────────────────────────────

/// Open the view; Esc and `b` return to where it was opened from.
pub(crate) fn open(app: &mut App) {
    if app.view != View::Gpu {
        app.gpu.back = app.view;
    }
    app.gpu.force = true;
    app.set_view(View::Gpu);
    app.gpu.tick(true);
}

/// Start `action` and say so.
pub(crate) fn act(app: &mut App, action: Action) {
    let started = app.gpu.start(action);
    let done = app.gpu.take_outcomes();
    if done.is_empty() {
        app.set_status(started);
    } else {
        app.gpu.tick(app.view == View::Gpu);
        app.set_status(done.join("; "));
    }
}

/// `t`: ask before taking the GPU now.
pub(crate) fn ask_now(app: &mut App) {
    let action = Action::Take {
        release: Release::Now,
        for_: app.gpu.for_,
    };
    app.gpu.confirm = Some(action);
    app.set_status(format!(
        "use the GPU now, {}? y confirms",
        app.gpu.for_.words()
    ));
}

/// `d`: the next duration.
pub(crate) fn next_for(app: &mut App) {
    app.gpu.for_ = app.gpu.for_.next();
    app.set_status(format!("actions last {}", app.gpu.for_.words()));
}

/// The answer to an open confirm, which takes every key: `y` or `Y` takes
/// the GPU now, any other key leaves it. `false` when none is open.
pub(crate) fn answer_confirm(app: &mut App, k: KeyEvent) -> bool {
    let Some(action) = app.gpu.confirm.take() else {
        return false;
    };
    match k.code {
        KeyCode::Char('y' | 'Y') => act(app, action),
        _ => app.set_status("did not take the GPU; training keeps it"),
    }
    true
}

// ── drawing ─────────────────────────────────────────────────────────

/// What "use the GPU now" does, for the confirm and the action line.
pub(crate) fn now_effect(s: Option<&GpuStatus>) -> String {
    let Some(s) = s else {
        return "The GPU status is not known: every GPU job that can be stopped is \
                killed at once (SIGKILL) and loses its work since its last checkpoint."
            .into();
    };
    let stopped = s.stopped_now();
    match stopped.as_slice() {
        [] => "No GPU job holds the GPU: nothing is lost.".into(),
        [j] => {
            let loss = match (j.lose_if_now_secs, j.last_checkpoint_step) {
                (Some(secs), Some(step)) => format!(
                    "loses {} of work since its checkpoint at step {step}",
                    gpu::about(secs)
                ),
                (Some(secs), None) => {
                    format!("loses {} of work since its checkpoint", gpu::about(secs))
                }
                (None, _) => "it has no checkpoint time on record and may lose all its \
                              work so far"
                    .into(),
            };
            format!(
                "Kills job {} (node {}) at once (SIGKILL): {loss}.",
                j.job, j.node
            )
        }
        many => match s.loss_if_now() {
            Loss::About(secs) => format!(
                "Kills {} GPU jobs at once (SIGKILL): each loses up to {} of work.",
                many.len(),
                gpu::about(secs)
            ),
            _ => format!(
                "Kills {} GPU jobs at once (SIGKILL): one has no checkpoint time on \
                 record and may lose all its work so far.",
                many.len()
            ),
        },
    }
}

/// The key the keymap gives `action` in the view.
fn key(action: keymap::Action) -> &'static str {
    keymap::key_of(Ctx::Gpu, action).unwrap_or("?")
}

fn row(label: &str, value: String, style: Style) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{label:<10}"), theme::label()),
        Span::styled(value, style),
    ])
}

/// The cells of one job row.
fn cells(j: &gpu::GpuJob, now_ms: u64) -> [String; 9] {
    let ckpt = match (j.last_checkpoint_step, j.last_checkpoint_unix_ms) {
        (Some(step), Some(at)) => format!(
            "step {step}, {} ago",
            gpu::about(now_ms.saturating_sub(at) / 1000)
        ),
        (Some(step), None) => format!("step {step}"),
        (None, Some(at)) => format!("{} ago", gpu::about(now_ms.saturating_sub(at) / 1000)),
        (None, None) => "-".into(),
    };
    let lose = if !j.preemptible {
        "-".into()
    } else if j.state.holds_gpu() {
        j.lose_if_now_secs.map_or("unknown".into(), gpu::about)
    } else {
        "-".into()
    };
    let note = if !j.preemptible {
        "not preemptible"
    } else if !j.drain {
        "cannot drain"
    } else {
        ""
    };
    [
        super::render::truncate(&j.job, 28),
        super::render::truncate(&j.node, 14),
        super::render::truncate(&j.gpus, 12),
        j.state.word().to_string(),
        j.release.map_or("-", Release::word).to_string(),
        ckpt,
        j.next_checkpoint_in_secs.map_or("-".into(), gpu::about),
        lose,
        note.to_string(),
    ]
}

const COLUMNS: [&str; 9] = [
    "JOB",
    "NODE",
    "GPU",
    "STATE",
    "RELEASE",
    "LAST CHECKPOINT",
    "NEXT",
    "LOSE NOW",
    "NOTE",
];

fn table(s: &GpuStatus, now_ms: u64, lines: &mut Vec<Line<'static>>) {
    let Some(jobs) = &s.gpu_jobs else {
        lines.push(Line::from(Span::styled(
            "this blut reports no GPU jobs: it predates the GPU handoff (update it)",
            theme::warning(),
        )));
        return;
    };
    if jobs.is_empty() {
        lines.push(Line::from(Span::styled(
            "no GPU job holds or waits for the GPU",
            theme::dim(),
        )));
        return;
    }
    let rows: Vec<[String; 9]> = jobs.iter().map(|j| cells(j, now_ms)).collect();
    let mut widths: Vec<usize> = COLUMNS.iter().map(|h| h.chars().count()).collect();
    for r in &rows {
        for (w, c) in widths.iter_mut().zip(r) {
            *w = (*w).max(c.chars().count());
        }
    }
    let pad = |text: &str, w: usize| {
        format!(
            "{text}{}  ",
            " ".repeat(w.saturating_sub(text.chars().count()))
        )
    };
    let header: String = COLUMNS
        .iter()
        .zip(&widths)
        .map(|(h, w)| pad(h, *w))
        .collect();
    lines.push(Line::from(Span::styled(
        header.trim_end().to_string(),
        theme::highlight(),
    )));
    for (j, r) in jobs.iter().zip(&rows) {
        let spans: Vec<Span<'static>> = r
            .iter()
            .zip(&widths)
            .enumerate()
            .map(|(col, (c, w))| {
                let style = match col {
                    3 => job_style(&j.state).add_modifier(Modifier::BOLD),
                    7 if c != "-" => theme::warning(),
                    _ => theme::normal(),
                };
                Span::styled(pad(c, *w), style)
            })
            .collect();
        lines.push(Line::from(spans));
    }
    if s.skipped_jobs > 0 {
        lines.push(Line::from(Span::styled(
            format!("{} unreadable GPU job entries left out", s.skipped_jobs),
            theme::warning(),
        )));
    }
}

fn job_style(state: &gpu::JobState) -> Style {
    use gpu::JobState as J;
    match state {
        J::Running | J::Resuming => theme::success(),
        J::Draining | J::Stopping => theme::warning(),
        J::WaitingForGpu => theme::highlight(),
        J::Other(_) => theme::normal(),
    }
}

/// The action lines: each key (from the keymap) and what it would do now.
fn actions(v: &GpuView, s: Option<&GpuStatus>, lines: &mut Vec<Line<'static>>) {
    let words = v.for_.words();
    let next = match s {
        Some(s) if s.stopped_now().is_empty() => "nothing holds the GPU".to_string(),
        Some(s) => match s.next_checkpoint_secs() {
            Some(secs) => format!("no work lost, yours in {}", gpu::about(secs)),
            None => "no work lost, yours at the next checkpoint".into(),
        },
        None => "no work lost".into(),
    };
    let now = match s.map(GpuStatus::loss_if_now) {
        Some(Loss::Nothing) => "nothing is lost".to_string(),
        Some(Loss::About(secs)) => format!("loses {} of work", gpu::about(secs)),
        Some(Loss::Unknown) | None => "may lose work since the last checkpoint".into(),
    };
    let override_on = s.is_some_and(GpuStatus::has_override);
    let items = [
        (
            keymap::Action::GpuNext,
            format!("use the GPU at the next checkpoint, {words}: {next}"),
            true,
        ),
        (
            keymap::Action::GpuNow,
            format!("use the GPU now, {words}: {now} (asks first)"),
            true,
        ),
        (
            keymap::Action::GpuGive,
            format!("give the GPU back to training, {words}"),
            true,
        ),
        (
            keymap::Action::GpuAuto,
            if override_on {
                "back to automatic: drop the override, read presence live".to_string()
            } else {
                "back to automatic: no override in force".to_string()
            },
            override_on,
        ),
        (
            keymap::Action::GpuFor,
            format!(
                "how long: {}",
                For::CHOICES
                    .iter()
                    .map(|c| {
                        if *c == v.for_ {
                            format!("[{}]", c.words())
                        } else {
                            c.words()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" · ")
            ),
            true,
        ),
    ];
    for (action, text, live) in items {
        lines.push(Line::from(vec![
            Span::styled(format!("{:<3}", key(action)), theme::key_hint()),
            Span::styled(text, if live { theme::normal() } else { theme::dim() }),
        ]));
    }
}

/// Draw the view into `area`.
pub(crate) fn draw(f: &mut Frame<'_>, area: Rect, app: &App) {
    let v = &app.gpu;
    let tz = v.tz();
    let mut lines: Vec<Line<'static>> = Vec::new();
    match &v.read {
        None => lines.push(Line::from(Span::styled(
            if v.source.is_some() || v.reading.is_some() {
                "reading the GPU status…"
            } else {
                "GPU status not read yet (r reads it)"
            },
            theme::dim(),
        ))),
        Some(Err(e)) => {
            lines.push(Line::from(Span::styled(
                "GPU: cannot read presence",
                theme::error(),
            )));
            lines.push(Line::from(Span::styled(e.clone(), theme::error())));
        }
        Some(Ok(s)) => {
            lines.push(Line::from(Span::styled(
                s.summary(&tz),
                state_style(s.gpu_state()).add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(Span::styled(s.presence_line(), theme::normal())));
            if !s.why.is_empty() {
                lines.push(row("why", s.why.clone(), theme::normal()));
            }
        }
    }
    let status = v.status();
    if status.is_some_and(|s| !s.configured) {
        lines.push(Line::from(Span::styled(
            "Add [presence] to the broker config to hand the GPU over (docs/HOST_SCHEDULING.md).",
            theme::dim(),
        )));
    } else {
        lines.push(Line::from(""));
        if let Some(s) = status {
            table(s, v.now_ms(), &mut lines);
            lines.push(Line::from(""));
        }
        actions(v, status, &mut lines);
    }
    if v.in_flight > 0 {
        lines.push(Line::from(Span::styled(
            format!("{} action(s) running…", v.in_flight),
            theme::warning(),
        )));
    }
    let block = Block::default()
        .title(Span::styled(
            format!(" {} (b back) ", View::Gpu.title()),
            theme::title(),
        ))
        .border_style(theme::dim())
        .borders(Borders::ALL);
    f.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
    if let Some(action) = v.confirm {
        let words = match action {
            Action::Take { for_, .. } | Action::GiveBack { for_ } => for_.words(),
            Action::Automatic => String::new(),
        };
        super::render::draw_confirm_box(
            f,
            area,
            &format!("Use the GPU now, {words}?"),
            &now_effect(status),
        );
    }
}
