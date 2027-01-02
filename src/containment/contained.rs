// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A child process spawned inside its containment and owned together with it.
//!
//! [`Containment`] is construction-only: a caller wraps a command, spawns it,
//! and must then keep the backend and the [`TeardownHandle`] alive for the
//! whole run, call [`Containment::after_spawn`], read the peak after exit, and
//! call [`Containment::cleanup`]. Each step that a caller forgets fails
//! differently per platform; a Windows Job Object, for instance, kills its
//! processes as soon as the last teardown handle drops. [`ContainedChild`]
//! does all of it in one value: it spawns through [`super::spawn_attached`],
//! holds the containment until the child has exited, and exposes the peak and
//! a whole-tree kill.
//!
//! # A contained run does not outlive its `ContainedChild`
//!
//! The direct child is not always the workload. Under the systemd backend it
//! is the `systemd-run` client, and killing that client leaves the transient
//! service running. So the backend's own teardown (`systemctl --user stop`,
//! `cgroup.kill`, `TerminateJobObject`) runs whenever the direct child exits,
//! however it exits, and again, best-effort, when the value is dropped first
//! (a hard stage timeout drops the stage future). For a backend with no
//! teardown of its own (`bare`, `rlimit`) a drop kills the child's process
//! group, which reaches the whole tree when the caller spawned the child as a
//! group leader (`python_kill::pre_exec_setsid`).

use std::process::ExitStatus;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt as _, BufReader};
use tokio_util::sync::CancellationToken;

use super::{Containment, PeakSource, TeardownHandle, WrappedRun, spawn_attached};
use crate::error::{Result, TrainError};

/// How long a backend's out-of-band teardown command (`systemctl --user stop`)
/// may run before the child is killed directly regardless. `systemctl stop`
/// returns once the unit has stopped, which for a process ignoring SIGTERM is
/// the systemd backend's 10 s stop timeout plus the SIGKILL; this leaves room
/// for both.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(15);

/// How long to wait, after the child exits, for its output pumps to drain. A
/// grandchild that keeps a pipe open would otherwise hold the wait forever.
const PUMP_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

/// The longest line handed to a pump's line sink (1 MiB). A longer line
/// still reaches the raw sink whole; the line sink never sees it, so a child
/// that writes without ever ending a line holds at most this much memory.
const MAX_LINE_BYTES: usize = 1 << 20;

/// How many bytes one read of a pumped stream takes at most.
const PUMP_CHUNK_BYTES: usize = 64 * 1024;

/// Cuts a byte stream into the lines [`ContainedChild::pump_stdout`] describes.
#[derive(Debug, Default)]
struct LineSplitter {
    /// The bytes of the line not ended yet.
    line: Vec<u8>,
    /// The last byte was a `\r`: `Some(true)` when it ended a line,
    /// `Some(false)` when nothing came before it. A `\n` right after it
    /// belongs to the same ending.
    after_cr: Option<bool>,
    /// The line not ended yet outgrew [`MAX_LINE_BYTES`]; its bytes are
    /// dropped until it ends.
    overlong: bool,
}

impl LineSplitter {
    /// Take the next bytes of the stream and hand each line they complete to
    /// `emit`.
    fn feed(&mut self, mut bytes: &[u8], emit: &mut dyn FnMut(&str)) {
        while let Some(&first) = bytes.first() {
            if let Some(ended) = self.after_cr.take()
                && first == b'\n'
            {
                // `\r\n` is one ending. After an empty `\r` it ends an empty
                // line, as a lone `\n` would.
                if !ended {
                    emit("");
                }
                bytes = &bytes[1..];
                continue;
            }
            let Some(at) = bytes.iter().position(|&b| b == b'\n' || b == b'\r') else {
                self.push(bytes);
                return;
            };
            self.push(&bytes[..at]);
            let cr = bytes[at] == b'\r';
            if cr && self.line.is_empty() && !self.overlong {
                self.after_cr = Some(false);
            } else {
                if !self.overlong {
                    emit(&String::from_utf8_lossy(&self.line));
                }
                self.line.clear();
                self.overlong = false;
                if cr {
                    self.after_cr = Some(true);
                }
            }
            bytes = &bytes[at + 1..];
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        if self.overlong {
            return;
        }
        if self.line.len() + bytes.len() > MAX_LINE_BYTES {
            self.overlong = true;
            self.line = Vec::new();
            return;
        }
        self.line.extend_from_slice(bytes);
    }
}

/// Read `stream` to its end, handing each chunk to `raw` and each complete
/// line to `on_line`.
async fn pump(
    mut stream: impl AsyncRead + Unpin,
    mut raw: impl FnMut(&[u8]),
    mut on_line: impl FnMut(&str),
) {
    let mut splitter = LineSplitter::default();
    let mut buf = vec![0u8; PUMP_CHUNK_BYTES];
    loop {
        let n = match stream.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        raw(&buf[..n]);
        splitter.feed(&buf[..n], &mut on_line);
    }
}

/// A spawned child plus the containment it runs in. See the module docs for
/// what dropping it does.
pub struct ContainedChild {
    child: tokio::process::Child,
    backend: Arc<dyn Containment>,
    teardown: TeardownHandle,
    unit: String,
    peak_source: PeakSource,
    peak: Option<u64>,
    /// Peak scraped from stderr by [`Self::pump_stderr`], for
    /// [`PeakSource::StderrLine`] backends.
    stderr_peak: Arc<Mutex<Option<u64>>>,
    oom_kills: Option<u64>,
    /// Whether stderr reported an OOM kill, scraped by [`Self::pump_stderr`]
    /// for [`PeakSource::StderrLine`] backends.
    stderr_oom: Arc<Mutex<Option<bool>>>,
    stderr_pump: Option<tokio::task::JoinHandle<()>>,
    stdout_pump: Option<tokio::task::JoinHandle<()>>,
    finished: bool,
    /// The memory cap its containment holds it to, when known.
    mem_max: Option<u64>,
}

impl std::fmt::Debug for ContainedChild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContainedChild")
            .field("unit", &self.unit)
            .field("backend", &self.backend.kind())
            .field("pid", &self.child.id())
            .field("peak_source", &self.peak_source)
            .field("peak", &self.peak)
            .field("finished", &self.finished)
            .finish()
    }
}

/// Sends the contained tree a signal without borrowing its
/// [`ContainedChild`], so a caller can signal it while it waits for the
/// child (PT-REL: SIGTERM for `graceful`, SIGKILL for `now`). Under systemd
/// every process of the unit gets it (`systemctl --user kill`); elsewhere,
/// or when that call fails, the child's process group when the child leads
/// one, else the child. Best-effort. Windows has no signals: there it
/// sends nothing, and its fields go unread.
#[derive(Debug, Clone)]
#[cfg_attr(not(unix), allow(dead_code))]
pub struct Signaller {
    unit: String,
    systemd: bool,
    pid: Option<u32>,
}

impl Signaller {
    /// SIGTERM: stop on your own.
    pub async fn terminate(&self) {
        #[cfg(unix)]
        self.send(nix::sys::signal::Signal::SIGTERM).await;
    }

    /// SIGKILL to every process of the tree at once.
    pub async fn kill(&self) {
        #[cfg(unix)]
        self.send(nix::sys::signal::Signal::SIGKILL).await;
    }

    #[cfg(unix)]
    async fn send(&self, signal: nix::sys::signal::Signal) {
        // The systemd backend exists on Linux only.
        #[cfg(target_os = "linux")]
        if self.systemd {
            let mut kill = tokio::process::Command::from(crate::jobs::systemctl_command());
            kill.args(["--user", "kill"])
                .arg(format!("--signal={}", signal.as_str()))
                .arg(format!("{}.service", self.unit))
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .kill_on_drop(true);
            match tokio::time::timeout(TEARDOWN_TIMEOUT, kill.status()).await {
                Ok(Ok(status)) if status.success() => return,
                Ok(Ok(status)) => tracing::warn!(
                    "containment: {signal} to {} through systemctl: {status}",
                    self.unit
                ),
                Ok(Err(e)) => tracing::warn!("containment: {signal} to {}: {e}", self.unit),
                Err(_) => tracing::warn!(
                    "containment: {signal} to {} did not finish in {TEARDOWN_TIMEOUT:?}",
                    self.unit
                ),
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = self.systemd;
        if let Some(pid) = self.pid {
            use nix::sys::signal::{kill, killpg};
            use nix::unistd::{Pid, getpgid};
            let pid = Pid::from_raw(pid as i32);
            let sent = match getpgid(Some(pid)) {
                Ok(group) if group == pid => killpg(group, signal),
                _ => kill(pid, signal),
            };
            if let Err(e) = sent {
                tracing::debug!("containment: {signal} to {}: {e}", self.unit);
            }
        }
    }
}

impl ContainedChild {
    /// Spawn `run` (from `backend`'s [`Containment::wrap_command`]) and finish
    /// its containment before the child runs.
    ///
    /// `configure` adjusts the command before the spawn: pipes,
    /// `kill_on_drop`, a Unix `pre_exec` hook. It runs before
    /// [`Containment::before_spawn`], so a backend's own spawn flags win. On
    /// any failure the backend's per-run resource is cleaned up and no child
    /// is left running. The error is [`spawn_attached`]'s, unchanged: a
    /// failed `spawn()` stays a [`TrainError::Io`] with its OS error kind.
    pub async fn spawn(
        backend: Box<dyn Containment>,
        run: WrappedRun,
        unit: impl Into<String>,
        configure: impl FnOnce(&mut tokio::process::Command),
    ) -> Result<Self> {
        let backend: Arc<dyn Containment> = Arc::from(backend);
        let WrappedRun {
            mut command,
            peak_source,
            teardown,
        } = run;
        let unit = unit.into();
        configure(&mut command);
        let child = match spawn_attached(backend.as_ref(), &mut command, &teardown).await {
            Ok(child) => child,
            Err(e) => {
                tracing::warn!(
                    "containment: {unit} failed to start under {}: {e}",
                    backend.kind()
                );
                backend.cleanup(&teardown);
                return Err(e);
            }
        };
        tracing::debug!(
            "containment: {unit} attached to {} (pid {})",
            backend.kind(),
            child
                .id()
                .map_or_else(|| "unknown".to_string(), |p| p.to_string()),
        );
        Ok(Self {
            child,
            backend,
            teardown,
            unit,
            peak_source,
            peak: None,
            stderr_peak: Arc::new(Mutex::new(None)),
            oom_kills: None,
            stderr_oom: Arc::new(Mutex::new(None)),
            stderr_pump: None,
            stdout_pump: None,
            finished: false,
            mem_max: None,
        })
    }

    /// The child, to take its pipes or read its pid.
    pub fn child_mut(&mut self) -> &mut tokio::process::Child {
        &mut self.child
    }

    /// The direct child's pid, `None` once it has been reaped. Under the
    /// systemd backend this is the `systemd-run` client, not the workload; a
    /// workload that needs its own pid known (a trainer's checkpoint marker)
    /// reports it itself.
    pub fn id(&self) -> Option<u32> {
        self.child.id()
    }

    /// The containment backend's id (`windows-job-object`, `systemd`, ...).
    pub fn kind(&self) -> &'static str {
        self.backend.kind()
    }

    /// Whether the backend can kill the whole tree by itself (systemd,
    /// cgroup v2, Job Object). `false` for `bare` and `rlimit`, whose callers
    /// reach the tree through its process group.
    pub fn tears_down_tree(&self) -> bool {
        matches!(
            self.backend.kind(),
            "systemd" | "cgroup2" | "windows-job-object"
        )
    }

    /// The unit name the run was wrapped under.
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Where this run's peak comes from.
    pub fn peak_source(&self) -> PeakSource {
        self.peak_source
    }

    /// Parse a peak from one of the child's stderr lines, for
    /// [`PeakSource::StderrLine`] backends.
    pub fn parse_peak(&self, line: &str) -> Option<u64> {
        self.backend.parse_peak(line)
    }

    /// Read the child's piped stderr on a task, handing every line to `sink`
    /// (without its line ending, invalid UTF-8 replaced). For a
    /// [`PeakSource::StderrLine`] backend the line carrying the tree's peak
    /// (systemd's `Memory peak:`) is recorded too, so [`Self::peak_bytes`]
    /// reports it; the line is still passed to `sink`. Returns `false`, doing
    /// nothing, when stderr was not piped or was already taken.
    ///
    /// Lines end at `\n` only, and the partial last line is passed too. For
    /// the stream's bytes as written, use [`Self::pump_stderr_to`].
    pub fn pump_stderr(&mut self, mut sink: impl FnMut(String) + Send + 'static) -> bool {
        let Some(stderr) = self.child.stderr.take() else {
            return false;
        };
        let mut scrape = self.stderr_scrape();
        self.stderr_pump = Some(tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                let line = String::from_utf8_lossy(&buf)
                    .trim_end_matches(['\n', '\r'])
                    .to_string();
                scrape(&line);
                sink(line);
            }
        }));
        true
    }

    /// Read the child's piped stderr on a task, as [`Self::pump_stdout`]
    /// reads stdout. For a [`PeakSource::StderrLine`] backend the peak and OOM
    /// lines are scraped from the complete lines first, as
    /// [`Self::pump_stderr`] does. Returns `false`, doing nothing, when stderr
    /// was not piped or was already taken.
    pub fn pump_stderr_to(
        &mut self,
        raw: impl FnMut(&[u8]) + Send + 'static,
        mut lines: impl FnMut(&str) + Send + 'static,
    ) -> bool {
        let Some(stderr) = self.child.stderr.take() else {
            return false;
        };
        let mut scrape = self.stderr_scrape();
        let on_line = move |line: &str| {
            scrape(line);
            lines(line);
        };
        self.stderr_pump = Some(tokio::spawn(pump(stderr, raw, on_line)));
        true
    }

    /// Read the child's piped stdout on a task. Returns `false`, doing
    /// nothing, when stdout was not piped or was already taken. The pump is
    /// drained once the child has exited, as the stderr pump is.
    ///
    /// - `raw` gets every byte, unchanged and in order, as soon as it is read:
    ///   a log written from it is byte-identical to the stream, its partial
    ///   last line included.
    /// - `lines` gets each complete line once, without its ending and with
    ///   invalid UTF-8 replaced. A line ends at `\n`, `\r\n` or a lone `\r`,
    ///   so a progress bar that redraws itself with `\r` (tqdm) arrives while
    ///   it runs. A lone `\r` with nothing before it ends no line. The partial
    ///   last line, which no ending closed, never arrives, and neither does a
    ///   line longer than 1 MiB.
    ///
    /// Both run on the pump's task.
    pub fn pump_stdout(
        &mut self,
        raw: impl FnMut(&[u8]) + Send + 'static,
        lines: impl FnMut(&str) + Send + 'static,
    ) -> bool {
        let Some(stdout) = self.child.stdout.take() else {
            return false;
        };
        self.stdout_pump = Some(tokio::spawn(pump(stdout, raw, lines)));
        true
    }

    /// What a stderr pump does with each line before its sink: for a
    /// [`PeakSource::StderrLine`] backend, record the peak and OOM lines.
    fn stderr_scrape(&self) -> impl FnMut(&str) + Send + 'static {
        let scrape = self.peak_source == PeakSource::StderrLine;
        let backend = Arc::clone(&self.backend);
        let slot = Arc::clone(&self.stderr_peak);
        let oom_slot = Arc::clone(&self.stderr_oom);
        move |line: &str| {
            if !scrape {
                return;
            }
            if let Some(bytes) = backend.parse_peak(line) {
                *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(bytes);
            }
            if let Some(oom) = backend.parse_oom_kill(line) {
                *oom_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(oom);
            }
        }
    }

    /// The peak memory of the contained tree, in bytes, once the child has
    /// exited. `None` before exit and for backends that measure no peak; for
    /// a [`PeakSource::StderrLine`] backend, also when stderr was not pumped
    /// through [`Self::pump_stderr`] or [`Self::pump_stderr_to`].
    pub fn peak_bytes(&self) -> Option<u64> {
        self.peak
    }

    /// How many OOM kills the kernel reported in the contained tree, once the
    /// child has exited. `Some(0)` means the backend looked and the kernel
    /// reported none, so the exit was not an OOM whatever its status or peak.
    /// `None` before exit and when the backend cannot tell: the rlimit, bare
    /// and Windows backends, and a [`PeakSource::StderrLine`] backend whose
    /// stderr was not pumped through [`Self::pump_stderr`] or
    /// [`Self::pump_stderr_to`], or was cut short.
    ///
    /// The cgroup-v2 backend reports the kernel's `oom_kill` counter. The
    /// systemd backend reports `1` when the unit's result was `oom-kill` and
    /// `0` for any other result; it does not count processes.
    pub fn oom_kills(&self) -> Option<u64> {
        self.oom_kills
    }

    /// The same child, held to `bytes` of memory by its containment (what
    /// its spawner applied; `None`: no cap, or unknown).
    pub fn with_mem_max(mut self, bytes: Option<u64>) -> Self {
        self.mem_max = bytes;
        self
    }

    /// The memory cap its containment holds it to, when its spawner said
    /// ([`Self::with_mem_max`]).
    pub fn mem_max(&self) -> Option<u64> {
        self.mem_max
    }

    /// Wait for the child to exit, then tear down what is left of the tree,
    /// read the peak and release the backend's per-run resource.
    pub async fn wait(&mut self) -> Result<ExitStatus> {
        let status = self.child.wait().await.map_err(|e| {
            TrainError::other(format!("wait for {} under {}: {e}", self.unit, self.kind()))
        })?;
        self.finish().await;
        Ok(status)
    }

    /// Wait for the child to exit, or kill the whole contained tree when
    /// `cancel` fires first. `Ok(None)` means it was cancelled and killed.
    pub async fn wait_or_cancel(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<ExitStatus>> {
        let exited = tokio::select! {
            status = self.child.wait() => Some(status),
            () = cancel.cancelled() => None,
        };
        match exited {
            Some(status) => {
                let status = status.map_err(|e| {
                    TrainError::other(format!("wait for {} under {}: {e}", self.unit, self.kind()))
                })?;
                self.finish().await;
                Ok(Some(status))
            }
            None => {
                tracing::warn!(
                    "containment: {} cancelled; killing its process tree ({})",
                    self.unit,
                    self.kind()
                );
                self.kill_tree().await?;
                Ok(None)
            }
        }
    }

    /// Ask the contained tree to stop on its own: SIGTERM, without the
    /// backend's teardown, so the workload can checkpoint and exit (PT-GPU,
    /// docs/PARTICIPATION.md P7). Under systemd every process of the unit
    /// gets it (`systemctl --user kill --signal=SIGTERM`); elsewhere the
    /// child's process group when the child leads one, else the child.
    /// Best-effort: the caller kills the tree after its grace either way.
    pub async fn terminate(&self) {
        self.signaller().terminate().await;
    }

    /// What sends the contained tree a signal while something else waits on
    /// the child ([`Signaller`]).
    pub fn signaller(&self) -> Signaller {
        Signaller {
            unit: self.unit.clone(),
            systemd: self.backend.kind() == "systemd",
            pid: self.child.id(),
        }
    }

    /// Kill every process in the contained tree, then reap the child.
    ///
    /// Uses the backend's own teardown (`TerminateJobObject`, `cgroup.kill`,
    /// `systemctl --user stop`) and then kills the direct child as well. A
    /// backend with no teardown of its own (`bare`, `rlimit`) reaches only
    /// the direct child here; its caller signals the process group first.
    pub async fn kill_tree(&mut self) -> Result<ExitStatus> {
        self.backend_teardown().await;
        let _ = self.child.start_kill();
        self.wait().await
    }

    /// Run the backend's teardown, bounded by [`TEARDOWN_TIMEOUT`].
    async fn backend_teardown(&self) {
        let Some(mut stop) = self.backend.cancel(&self.unit, &self.teardown) else {
            return;
        };
        stop.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        match stop.spawn() {
            Ok(mut c) => {
                if tokio::time::timeout(TEARDOWN_TIMEOUT, c.wait())
                    .await
                    .is_err()
                {
                    tracing::warn!(
                        "containment: teardown of {} did not finish in {TEARDOWN_TIMEOUT:?}",
                        self.unit
                    );
                    let _ = c.start_kill();
                }
            }
            Err(e) => tracing::warn!("containment: teardown of {}: {e}", self.unit),
        }
    }

    /// After the direct child has exited: tear down anything still running in
    /// the contained tree (the direct child exiting does not mean the
    /// workload did: see the module docs), drain the output pumps, read the
    /// peak, log it, and release the per-run resource. Runs once.
    async fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.backend_teardown().await;
        let pumps: Vec<tokio::task::JoinHandle<()>> =
            [self.stdout_pump.take(), self.stderr_pump.take()]
                .into_iter()
                .flatten()
                .collect();
        if !pumps.is_empty()
            && tokio::time::timeout(PUMP_DRAIN_TIMEOUT, futures::future::join_all(pumps))
                .await
                .is_err()
        {
            tracing::warn!(
                "containment: output of {} still open {PUMP_DRAIN_TIMEOUT:?} after it exited",
                self.unit
            );
        }
        self.peak = match self.peak_source {
            PeakSource::CgroupFile => self.backend.read_peak(&self.teardown),
            PeakSource::StderrLine => *self.stderr_peak.lock().unwrap_or_else(|p| p.into_inner()),
            PeakSource::None => None,
        };
        self.oom_kills = match self.peak_source {
            PeakSource::CgroupFile => self.backend.read_oom_kills(&self.teardown),
            PeakSource::StderrLine => self
                .stderr_oom
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .map(u64::from),
            PeakSource::None => None,
        };
        if let Some(kills @ 1..) = self.oom_kills {
            tracing::warn!(
                "containment: the kernel OOM-killed {} ({kills} reported, {})",
                self.unit,
                self.kind()
            );
        }
        match self.peak {
            Some(peak) => tracing::debug!(
                "containment: {} exited; peak memory {peak} bytes ({})",
                self.unit,
                self.kind()
            ),
            None => tracing::debug!(
                "containment: {} exited; no peak measured ({})",
                self.unit,
                self.kind()
            ),
        }
        self.backend.cleanup(&self.teardown);
    }
}

impl Drop for ContainedChild {
    /// Dropped before [`ContainedChild::wait`] finished: kill the tree,
    /// best-effort and without blocking. The backend's teardown command, if
    /// it has one, is started as a plain process (a drop can happen outside
    /// a runtime) and reaped on a detached thread.
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        if let Some(stop) = self.backend.cancel(&self.unit, &self.teardown) {
            let std_stop = stop.as_std();
            let mut c = std::process::Command::new(std_stop.get_program());
            c.args(std_stop.get_args())
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            match c.spawn() {
                Ok(mut child) => {
                    let _ = std::thread::Builder::new()
                        .name("blut-containment-teardown".into())
                        .spawn(move || {
                            let _ = child.wait();
                        });
                }
                Err(e) => tracing::warn!("containment: teardown of {} on drop: {e}", self.unit),
            }
        }
        #[cfg(unix)]
        if !self.tears_down_tree()
            && let (Ok(None), Some(pid)) = (self.child.try_wait(), self.child.id())
        {
            // Still running and not reaped, so its pid cannot have been reused.
            crate::python_kill::kill_group_now(pid);
        }
        self.backend.cleanup(&self.teardown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines `chunks`, read in that order, complete.
    fn lines_of(chunks: &[&[u8]]) -> Vec<String> {
        let mut splitter = LineSplitter::default();
        let mut lines = Vec::new();
        for chunk in chunks {
            splitter.feed(chunk, &mut |line| lines.push(line.to_string()));
        }
        lines
    }

    #[test]
    fn lines_end_at_lf_crlf_or_a_lone_cr_and_the_partial_last_line_never_arrives() {
        assert_eq!(
            lines_of(&[b"a\nb\r\nc\rd\n\npartial"]),
            ["a", "b", "c", "d", ""]
        );
        // A bar that redraws itself with a leading `\r`: each drawing arrives
        // when the next one starts, and nothing before the first `\r`.
        assert_eq!(
            lines_of(&[b"\r 10%", b"\r 20%", b"\r 30%\n"]),
            [" 10%", " 20%", " 30%"]
        );
        // A blank line ended by `\r\n` is a line; a lone `\r` with nothing
        // before it is not.
        assert_eq!(lines_of(&[b"\r\n\r\rx\n"]), ["", "x"]);
    }

    #[test]
    fn an_ending_split_across_reads_is_one_ending() {
        assert_eq!(lines_of(&[b"a\r", b"\nb\n"]), ["a", "b"]);
        assert_eq!(lines_of(&[b"\r", b"\n"]), [""]);
        assert_eq!(lines_of(&[b"hel", b"lo", b"\n"]), ["hello"]);
        // Byte by byte, the same lines as in one read.
        let text = b"one\r\ntwo\rthree\n\nfour";
        let bytes: Vec<&[u8]> = text.chunks(1).collect();
        assert_eq!(lines_of(&bytes), lines_of(&[text]));
    }

    #[test]
    fn invalid_utf8_is_replaced_and_an_overlong_line_is_skipped() {
        assert_eq!(lines_of(&[b"a\xffb\n"]), ["a\u{fffd}b"]);
        let long = vec![b'x'; MAX_LINE_BYTES + 1];
        assert_eq!(
            lines_of(&[b"before\n", &long, b"\r\nafter\n"]),
            ["before", "after"]
        );
        let exact = vec![b'y'; MAX_LINE_BYTES];
        assert_eq!(lines_of(&[&exact, b"\n"]).len(), 1);
    }

    #[tokio::test]
    async fn the_raw_sink_gets_every_byte_and_the_line_sink_each_complete_line() {
        let raw = Arc::new(Mutex::new(Vec::<u8>::new()));
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let (raw_in, lines_in) = (raw.clone(), lines.clone());
        let input: &[u8] = b"first\r\nsecond\rthird\n\xfe\npartial";
        pump(
            input,
            move |bytes: &[u8]| raw_in.lock().unwrap().extend_from_slice(bytes),
            move |line: &str| lines_in.lock().unwrap().push(line.to_string()),
        )
        .await;
        assert_eq!(raw.lock().unwrap().as_slice(), input);
        assert_eq!(
            *lines.lock().unwrap(),
            ["first", "second", "third", "\u{fffd}"]
        );
    }
}
