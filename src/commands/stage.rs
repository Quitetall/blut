// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The command stages (#137): `command` runs any host command as a plan node,
//! `command_gpu` does the same holding GPU devices.
//!
//! A command node depends on its predecessors without consuming their
//! outputs: its input is [`Upstream`], so it may follow any node. It is
//! nondeterministic with the effect its spec declares (by default
//! `at_least_once`), so the plan optimizer never drops, fuses, speculates or
//! pipelines it.
//!
//! A node that declares outputs is cached (#143, `commands::cache`): its key
//! also covers the digests of its inputs, its `env` and `env_pass` values and
//! its toolchain probes, which reach downstream keys too. Its outputs are
//! captured into the [`CommandOutput`], and a hit writes them back and
//! records `cache_hit.json` in the node's log directory instead of running
//! the command.
//!
//! The process runs under this host's containment backend
//! ([`LocalSystemd::spawn_contained_with`]) with a clean environment: `PATH`,
//! `HOME`, `USER`, `LANG` and `TMPDIR` (plus `SYSTEMROOT`, `COMSPEC` and
//! `PATHEXT` on Windows) from the launching process, then the `env_pass`
//! variables, then the literal `env`, then what the engine sets: the checkpoint
//! directory of a node with `checkpoint`, the variables that identify the
//! run, and [`ENV_MAY_LEAVE_BOX`], whether the job's custody lets bytes leave
//! this machine. `command_gpu` sets `CUDA_VISIBLE_DEVICES` to the devices the
//! node was granted. Under the `systemd` backend, nothing of the user manager's own
//! environment is added ([`EnvMode::Clean`]).
//!
//! Its stdout, stderr and exit code are written under
//! `<job_dir>/logs/<node_idx>-<stage>/attempt-<n>/` (`stdout.log`,
//! `stderr.log`, `exit_code`, `usage.json`, and `outputs.json` when outputs
//! are declared). The executor removes a failed attempt's stage directory, so
//! the logs live outside it.
//!
//! Both output streams are pumped
//! ([`ContainedChild::pump_stdout`](crate::containment::ContainedChild::pump_stdout),
//! [`pump_stderr_to`](crate::containment::ContainedChild::pump_stderr_to)):
//! - each log gets the stream's bytes unchanged, a partial last line
//!   included, up to the spec's `log_max_bytes`; past it the log gets one
//!   `[blut: log truncated at N bytes]` line and stops growing;
//! - each complete line, ended by `\n`, `\r\n` or a lone `\r` (a progress bar
//!   redrawing itself), goes to the stage's
//!   [`MetricSink`](crate::framework::track::MetricSink) once, while the
//!   command runs;
//! - under `blut run --attach` the bytes are copied to this process's own
//!   stdout and stderr too, uncapped.
//!
//! `usage.json` is written once the command has exited, whatever its code:
//! `{peak_ram_bytes, oom_kills, exit_code, wall_ms}`, the first two `null`
//! when the containment backend cannot tell.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut_types::semantics::{Determinism, Partiality, StageSemantics};

use super::cache;
use super::output::{CommandOutput, OutputFile};
use super::spec::CommandSpec;
use crate::config::launcher::{EnvMode, LocalSystemd, SpawnRequest};
use crate::containment::ContainedChild;
use crate::framework::artifact::{Artifact as _, ContentHash};
use crate::framework::error::StageError;
use crate::framework::invocation_identity::NodeCacheExtras;
use crate::framework::resource::Resource;
use crate::framework::stage::{ErasedArtifact, Stage, StageContext, StageExecutionBoundary};
use crate::framework::upstream::Upstream;

/// Variables passed from the launching process to every command (the
/// launch judge reads a command node's text with them, `custody::env`).
#[cfg(not(windows))]
pub(crate) const BASE_ENV: &[&str] = &["PATH", "HOME", "USER", "LANG", "TMPDIR"];
/// Variables passed from the launching process to every command (the
/// launch judge reads a command node's text with them, `custody::env`).
#[cfg(windows)]
pub(crate) const BASE_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TMPDIR",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
];

/// The variables the engine sets on a command (and on a trainer) after its
/// own `env` and `env_pass`, which the launch judge cannot know the value
/// of: the checkpoint slot's, the drain handoff's, the nested-launch
/// lease's and the GPU grant. [`command_env`] sets no other but the run
/// facts, and `custody::env` reads a reference to one of these as
/// unjudgeable (docs/EXPORT_BOUNDARY.md §3.2).
pub(crate) const ENGINE_ENV: &[&str] = &[
    ENV_MAY_LEAVE_BOX,
    crate::framework::stage_checkpoint::ENV_CHECKPOINT_DIR,
    crate::framework::stage_checkpoint::ENV_RESUME,
    crate::framework::stage_checkpoint::ENV_RUN_ID,
    crate::framework::stage_checkpoint::ENV_ATTEMPT_ID,
    crate::framework::stage_checkpoint::ENV_DRAIN_FILE,
    crate::framework::stage_checkpoint::ENV_CHECKPOINT_STATUS,
    crate::broker::nested::PARENT_LEASE_ENV,
    crate::broker::nested::PARENT_JOB_ENV,
    crate::broker::nested::PARENT_NODE_ENV,
    "CUDA_VISIBLE_DEVICES",
];

/// Whether a command may send bytes off this machine: `1` when the job's
/// tenant and effective custody allow it as the command starts
/// ([`StageContext::may_leave_box`], docs/EXPORT_BOUNDARY.md §10), else `0`.
/// The engine sets it on every command and cookbook node after the node's
/// own `env` and `env_pass`, so a node cannot set it for itself. A program
/// BLUT ships that sends a job's data off the box reads it and sends only
/// when it is exactly `1`: `blut-web comfy run`, the `comfy.prompt` node,
/// reaches a ComfyUI server on another machine only then (EMIT-3).
pub const ENV_MAY_LEAVE_BOX: &str = "BLUT_MAY_LEAVE_BOX";

/// A command exited with a code outside its success codes. A process killed
/// by a signal on unix reports `128 + signal`, as a shell does.
///
/// It is the source of the node's `StageError::Backend`, so
/// `err.chain().find_map(|e| e.downcast_ref::<CommandExited>())` finds it in
/// a plan error.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("command exited with {code}")]
pub struct CommandExited {
    /// The exit code.
    pub code: i32,
}

impl CommandExited {
    /// A command that exited with `code`.
    pub fn new(code: i32) -> Self {
        Self { code }
    }
}

/// The exit code of the failed command in `err`'s chain, if a command node
/// failed by exiting.
pub fn command_exit_code(err: &anyhow::Error) -> Option<i32> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<CommandExited>())
        .map(|exited| exited.code)
}

/// Runs a host command (stage `command`).
pub struct CommandStage;

/// Runs a host command holding GPU devices (stage `command_gpu`).
pub struct CommandGpuStage;

fn command_semantics(spec: &CommandSpec) -> StageSemantics {
    StageSemantics::new(
        Determinism::Nondeterministic,
        spec.effect,
        Partiality::Atomic,
    )
}

#[async_trait]
impl Stage for CommandStage {
    const NAME: &'static str = "command";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    const RESOLVES_CACHE_EXTRAS: bool = true;
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::Subprocess;

    type Input = Upstream;
    type Output = CommandOutput;
    type Args = CommandSpec;

    async fn run(
        &self,
        ctx: &StageContext,
        _input: Upstream,
        spec: &CommandSpec,
    ) -> Result<CommandOutput, StageError> {
        run_command(ctx, spec, Self::NAME, false).await
    }

    fn semantics(&self, spec: &CommandSpec) -> StageSemantics {
        command_semantics(spec)
    }

    fn node_label(&self, spec: &CommandSpec) -> Option<String> {
        Some(spec.display_label())
    }

    /// Only a node that asks for one with `checkpoint`.
    fn checkpoint_slot(&self, spec: &CommandSpec) -> bool {
        spec.checkpoint
    }

    /// Only a node that declares `preemptible`.
    fn preemptible(&self, spec: &CommandSpec) -> bool {
        spec.preemptible
    }

    /// Only a node that declares `drain` (CONTRACT.md §13).
    fn drains(&self, spec: &CommandSpec) -> bool {
        spec.drain
    }

    /// Input, environment and toolchain digests (see `commands::cache`).
    fn cache_extras(&self, spec: &CommandSpec) -> NodeCacheExtras {
        cache::cache_extras(spec)
    }

    /// Only a node that declares outputs, whose inputs exist and whose
    /// toolchain probes succeed.
    fn cacheable(&self, spec: &CommandSpec) -> bool {
        cache::cacheable(spec)
    }

    /// Write the cached outputs back and record the hit.
    fn restore_on_hit(
        &self,
        spec: &CommandSpec,
        artifact: &ErasedArtifact,
        stage_dir: &Path,
    ) -> Result<(), StageError> {
        restore_hit(spec, artifact, stage_dir)
    }
}

#[async_trait]
impl Stage for CommandGpuStage {
    const NAME: &'static str = "command_gpu";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu, Resource::Cpu];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    const RESOLVES_CACHE_EXTRAS: bool = true;
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::Subprocess;

    type Input = Upstream;
    type Output = CommandOutput;
    type Args = CommandSpec;

    async fn run(
        &self,
        ctx: &StageContext,
        _input: Upstream,
        spec: &CommandSpec,
    ) -> Result<CommandOutput, StageError> {
        run_command(ctx, spec, Self::NAME, true).await
    }

    fn gpu_request(&self, spec: &CommandSpec) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: spec.gpus.max(1),
            min_vram_mib: spec.gpu_vram_mib,
            exclusive: true,
        }
    }

    fn semantics(&self, spec: &CommandSpec) -> StageSemantics {
        command_semantics(spec)
    }

    fn node_label(&self, spec: &CommandSpec) -> Option<String> {
        Some(spec.display_label())
    }

    /// Only a node that asks for one with `checkpoint`.
    fn checkpoint_slot(&self, spec: &CommandSpec) -> bool {
        spec.checkpoint
    }

    /// Only a node that declares `preemptible`.
    fn preemptible(&self, spec: &CommandSpec) -> bool {
        spec.preemptible
    }

    /// Only a node that declares `drain` (CONTRACT.md §13).
    fn drains(&self, spec: &CommandSpec) -> bool {
        spec.drain
    }

    /// As [`CommandStage`].
    fn cache_extras(&self, spec: &CommandSpec) -> NodeCacheExtras {
        cache::cache_extras(spec)
    }

    /// As [`CommandStage`].
    fn cacheable(&self, spec: &CommandSpec) -> bool {
        cache::cacheable(spec)
    }

    /// As [`CommandStage`].
    fn restore_on_hit(
        &self,
        spec: &CommandSpec,
        artifact: &ErasedArtifact,
        stage_dir: &Path,
    ) -> Result<(), StageError> {
        restore_hit(spec, artifact, stage_dir)
    }
}

/// A cache hit: decode the cached output, write its files back (verified
/// by digest) and record `cache_hit.json`. An error makes the executor run
/// the node instead.
fn restore_hit(
    spec: &CommandSpec,
    artifact: &ErasedArtifact,
    stage_dir: &Path,
) -> Result<(), StageError> {
    let tier = crate::framework::cache::take_hit_tier(stage_dir);
    let cached = CommandOutput::decode_erased(artifact.clone())
        .map_err(|e| StageError::Backend(anyhow::anyhow!("decode the cached output: {e}")))?;
    let restored = cache::restore(spec, &cached).map_err(|e| {
        StageError::Backend(anyhow::anyhow!(
            "restore the outputs of '{}': {e}",
            spec.display_label()
        ))
    })?;
    cache::record_hit(stage_dir, tier.map(|tier| tier.as_str()), restored);
    Ok(())
}

/// Set one of the engine's own variables, which [`ENGINE_ENV`] lists.
fn set_engine_var(env: &mut Vec<(String, String)>, name: &str, value: String) {
    debug_assert!(
        ENGINE_ENV.contains(&name),
        "{name} is set by the engine but not in ENGINE_ENV"
    );
    set_var(env, name, value);
}

fn set_var(env: &mut Vec<(String, String)>, name: &str, value: String) {
    match env.iter_mut().find(|(n, _)| n == name) {
        Some(slot) => slot.1 = value,
        None => env.push((name.to_string(), value)),
    }
}

/// The environment `spec` declares: the base variables from the launching
/// process, then `env_pass`, then `env`. Toolchain probes run with it too.
pub(super) fn spec_env(spec: &CommandSpec) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = Vec::new();
    for name in BASE_ENV {
        if let Ok(value) = std::env::var(name) {
            set_var(&mut env, name, value);
        }
    }
    for name in &spec.env_pass {
        if let Ok(value) = std::env::var(name) {
            set_var(&mut env, name, value);
        }
    }
    for (name, value) in &spec.env {
        set_var(&mut env, name, value.clone());
    }
    env
}

/// The environment a command starts with (see the module docs).
fn command_env(spec: &CommandSpec, ctx: &StageContext, gpu: bool) -> Vec<(String, String)> {
    let mut env = spec_env(spec);
    if let Some(slot) = ctx.checkpoint.as_ref().filter(|_| spec.checkpoint) {
        for (name, value) in slot.env_vars() {
            set_engine_var(&mut env, name, value);
        }
    }
    // A node that drains (CONTRACT.md §13): where BLUT asks it to stop at
    // its next checkpoint, and where it reports its checkpoints.
    if let Some(handoff) = ctx.handoff.as_ref().filter(|_| spec.drain) {
        for (name, value) in handoff.env_vars() {
            set_engine_var(&mut env, name, value);
        }
    }
    // The engine's own variables replace whatever the spec set: a run must not
    // be able to pass for another.
    for (name, value) in ctx.track.run_env() {
        set_var(&mut env, name, value.clone());
    }
    // Nor claim a custody it does not have: set on every command, either way.
    let may_leave = if ctx.may_leave_box() { "1" } else { "0" };
    set_engine_var(&mut env, ENV_MAY_LEAVE_BOX, may_leave.to_string());
    // A launch the command starts finds its parent lease (0.4 scheduling
    // track, nested launches).
    if let (Some(job), Some(scope)) = (
        crate::jobs::current_job_id(),
        crate::jobs::current_node_scope(),
    ) {
        for (name, value) in crate::broker::nested::child_env(&job, scope.node_idx) {
            set_engine_var(&mut env, &name, value);
        }
    }
    if gpu {
        // The granted devices win over anything the spec set: two nodes must
        // never share a device by accident. No grant hides every device.
        let devices: Vec<usize> = if ctx.gpu_devices.is_empty() {
            ctx.device_index.into_iter().collect()
        } else {
            ctx.gpu_devices.clone()
        };
        let list = devices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        set_engine_var(&mut env, "CUDA_VISIBLE_DEVICES", list);
    }
    env
}

/// The exit code of `status`; on unix a signal death is `128 + signal`.
fn exit_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    -1
}

fn io_error(path: &Path, source: std::io::Error) -> StageError {
    StageError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Size and hex SHA-256 of an output file or directory.
pub(super) fn digest_output(path: &Path) -> std::io::Result<(u64, String)> {
    let meta = std::fs::metadata(path)?;
    if meta.is_dir() {
        let hash = ContentHash::hash_dir(path)?;
        Ok((dir_size(path)?, hash.to_hex()))
    } else {
        let hash = ContentHash::hash_file(path)?;
        Ok((meta.len(), hash.to_hex()))
    }
}

fn dir_size(path: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_dir() {
            total = total.saturating_add(dir_size(&entry.path())?);
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

/// Where command output is copied besides its logs ([`attach_output`]):
/// [`ATTACH_OFF`], [`ATTACH_SAME`] or [`ATTACH_TO_STDERR`].
static ATTACH: AtomicU8 = AtomicU8::new(ATTACH_OFF);

/// Command output goes to its logs only.
const ATTACH_OFF: u8 = 0;
/// Each stream is copied to this process's stream of the same name.
const ATTACH_SAME: u8 = 1;
/// Both streams are copied to this process's stderr, so its stdout stays
/// free for a machine-readable result (`blut run --json`).
const ATTACH_TO_STDERR: u8 = 2;

/// Copy the output of every command this process runs to its own stdout and
/// stderr, as well as to the logs, until the guard drops (`blut run` in the
/// foreground). Process-wide: the CLI process that sets it runs one plan. The
/// command's stdin stays closed.
pub(crate) fn attach_output() -> AttachGuard {
    ATTACH.store(ATTACH_SAME, Ordering::SeqCst);
    AttachGuard(())
}

/// [`attach_output`], with both of the command's streams copied to this
/// process's stderr (`blut run --json`, whose stdout carries the result).
pub(crate) fn attach_output_to_stderr() -> AttachGuard {
    ATTACH.store(ATTACH_TO_STDERR, Ordering::SeqCst);
    AttachGuard(())
}

/// Ends [`attach_output`] when dropped.
#[must_use = "output is attached only while the guard lives"]
pub(crate) struct AttachGuard(());

impl Drop for AttachGuard {
    fn drop(&mut self) {
        ATTACH.store(ATTACH_OFF, Ordering::SeqCst);
    }
}

/// One of a command's output streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Stdout,
    Stderr,
}

/// One stream's log: the stream's bytes unchanged, up to `cap` bytes. Past
/// the cap it gets one truncation line, after a newline of its own when the
/// last kept byte ended no line, and stops growing.
struct StreamLog {
    path: PathBuf,
    file: std::fs::File,
    cap: Option<u64>,
    written: u64,
    /// Whether the last byte written was a newline (true before any).
    at_line_start: bool,
    /// Capped, or a write failed: nothing more is written.
    closed: bool,
}

impl StreamLog {
    fn create(path: PathBuf, cap: Option<u64>) -> Result<Self, StageError> {
        let file = std::fs::File::create(&path).map_err(|e| io_error(&path, e))?;
        Ok(Self {
            path,
            file,
            cap,
            written: 0,
            at_line_start: true,
            closed: false,
        })
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.closed || bytes.is_empty() {
            return;
        }
        let room = self
            .cap
            .map_or(u64::MAX, |cap| cap.saturating_sub(self.written));
        let keep = usize::try_from(room).map_or(bytes.len(), |room| room.min(bytes.len()));
        if let Some(last) = bytes[..keep].last() {
            if let Err(e) = self.file.write_all(&bytes[..keep]) {
                self.fail(&e);
                return;
            }
            self.written += keep as u64;
            self.at_line_start = *last == b'\n';
        }
        if keep < bytes.len() {
            // Only the cap keeps back bytes, so `written` is the cap now.
            let newline = if self.at_line_start { "" } else { "\n" };
            let cap = self.written;
            if let Err(e) = writeln!(self.file, "{newline}[blut: log truncated at {cap} bytes]") {
                self.fail(&e);
            }
            self.closed = true;
        }
    }

    fn fail(&mut self, e: &std::io::Error) {
        tracing::warn!(
            "command log {}: {e}; nothing more is logged",
            self.path.display()
        );
        self.closed = true;
    }
}

/// Copy `bytes` to this process's own stream while `copying`: the stream of
/// the same name, or stderr for both when `to_stderr`. A caller that stopped
/// reading ends the copy, not the command.
fn tee(stream: Stream, bytes: &[u8], copying: &mut bool, to_stderr: bool) {
    if !*copying {
        return;
    }
    let written = match stream {
        Stream::Stdout if !to_stderr => {
            let mut out = std::io::stdout().lock();
            out.write_all(bytes).and_then(|()| out.flush())
        }
        Stream::Stdout | Stream::Stderr => {
            let mut err = std::io::stderr().lock();
            err.write_all(bytes).and_then(|()| err.flush())
        }
    };
    *copying = written.is_ok();
}

/// Where the bytes of one of the command's streams go: its log, and this
/// process's own stream when attached.
fn raw_sink(stream: Stream, mut log: StreamLog) -> impl FnMut(&[u8]) + Send + 'static {
    let mode = ATTACH.load(Ordering::SeqCst);
    let mut copying = mode != ATTACH_OFF;
    let to_stderr = mode == ATTACH_TO_STDERR;
    move |bytes| {
        log.write(bytes);
        tee(stream, bytes, &mut copying, to_stderr);
    }
}

/// Where the complete lines of one of the command's streams go: the stage's
/// tracker, each once.
fn line_sink(ctx: &StageContext, stream: Stream) -> impl FnMut(&str) + Send + 'static {
    let track = ctx.track.clone();
    #[cfg(test)]
    let tap = (ctx.job_dir.clone(), stream);
    #[cfg(not(test))]
    let _ = stream;
    move |line| {
        let _ = track.feed_line(line);
        #[cfg(test)]
        tests::tap(&tap, line);
    }
}

/// What one run of a command used, written to `usage.json` beside its logs.
#[derive(serde::Serialize)]
struct Usage {
    /// The contained tree's peak memory; `null` when the backend measures none.
    peak_ram_bytes: Option<u64>,
    /// OOM kills in the contained tree; `null` when the backend cannot tell.
    oom_kills: Option<u64>,
    exit_code: i32,
    /// From the spawn until the command and its containment were done.
    wall_ms: u64,
    /// The memory cap of its containment (`MemoryMax=`); `null` when none
    /// or unknown. Memory admission bills no more than this (P14).
    mem_max_bytes: Option<u64>,
}

/// Write `usage.json`. A failure is logged: the stage's result is the
/// command's, not this file's.
fn write_usage(log_dir: &Path, child: &ContainedChild, exit_code: i32, wall: Duration) {
    let usage = Usage {
        peak_ram_bytes: child.peak_bytes(),
        oom_kills: child.oom_kills(),
        exit_code,
        wall_ms: u64::try_from(wall.as_millis()).unwrap_or(u64::MAX),
        mem_max_bytes: child.mem_max(),
    };
    let path = log_dir.join("usage.json");
    let written = serde_json::to_string(&usage)
        .map_err(std::io::Error::other)
        .and_then(|body| std::fs::write(&path, body + "\n"));
    if let Err(e) = written {
        tracing::warn!("command usage {}: {e}", path.display());
    }
}

/// Run one attempt of a command node. The node stages
/// ([`super::node`]) start their programs with it too, so there is one way to
/// start a process, one environment and one log layout.
pub(super) async fn run_command(
    ctx: &StageContext,
    spec: &CommandSpec,
    stage_name: &str,
    gpu: bool,
) -> Result<CommandOutput, StageError> {
    spec.validate().map_err(StageError::BadInput)?;
    cache::check_patterns(spec).map_err(StageError::BadInput)?;
    let argv = spec.program_argv().map_err(StageError::BadInput)?;
    if !spec.cwd.is_dir() {
        return Err(StageError::BadInput(format!(
            "cwd {} is not a directory",
            spec.cwd.display()
        )));
    }
    // Under Open custody a stage process starts only in one of the record's
    // bases (docs/EXPORT_BOUNDARY.md §3.2): relative text it reads was judged
    // against those, and no other.
    if let Some(run) = ctx.custody.run()
        && !run.allows_cwd(&spec.cwd)
    {
        return Err(StageError::BadInput(format!(
            "cwd {} is none of the folders job {}'s custody was judged in (the launch's \
             working directory, a node's declared cwd, the job's directory); under Open \
             custody a command starts only in one of them",
            spec.cwd.display(),
            run.job_id()
        )));
    }
    for input in &spec.inputs {
        if !spec.resolve(input).exists() {
            return Err(StageError::BadInput(format!(
                "declared input missing: {input}"
            )));
        }
    }

    let log_rel = format!("logs/{}-{stage_name}/attempt-{}", ctx.node_idx, ctx.attempt);
    let log_dir = ctx.job_dir.join(&log_rel);
    std::fs::create_dir_all(&log_dir).map_err(|e| io_error(&log_dir, e))?;
    let stdout_log = StreamLog::create(log_dir.join("stdout.log"), spec.log_max_bytes)?;
    let stderr_log = StreamLog::create(log_dir.join("stderr.log"), spec.log_max_bytes)?;

    let env = command_env(spec, ctx, gpu);
    let unit = format!("blut-cmd-{}", spec.node_id);
    let request = SpawnRequest::new(&unit, &argv, &spec.cwd)
        .with_env(&env)
        .with_env_mode(EnvMode::Clean);
    let started = Instant::now();
    let mut child = LocalSystemd::default()
        .spawn_contained_with(request, move |command| {
            command
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
        })
        .await
        .map_err(|e| {
            StageError::Backend(anyhow::anyhow!(
                "start command '{}': {e}",
                spec.display_label()
            ))
        })?;
    // Pumped rather than redirected: the lines reach the tracker, `--attach`
    // copies the bytes, and a backend that reports through stderr (systemd's
    // peak and OOM lines) still sees it. The logs get the bytes unchanged.
    child.pump_stdout(
        raw_sink(Stream::Stdout, stdout_log),
        line_sink(ctx, Stream::Stdout),
    );
    child.pump_stderr_to(
        raw_sink(Stream::Stderr, stderr_log),
        line_sink(ctx, Stream::Stderr),
    );
    let wait_error = |e: crate::error::TrainError| {
        StageError::Backend(anyhow::anyhow!(
            "wait for command '{}': {e}",
            spec.display_label()
        ))
    };
    // A preemptible node gives the executor what signals it for a GPU
    // release (SIGTERM for `graceful`, SIGKILL for `now`, P12); the executor
    // watches the request and judges the end.
    if spec.preemptible {
        ctx.release.set(child.signaller());
    }
    let waited = child.wait_or_cancel(&ctx.cancel).await;
    ctx.release.clear();
    let Some(status) = waited.map_err(wait_error)? else {
        return Err(StageError::Cancelled);
    };
    let code = exit_code(status);
    write_usage(&log_dir, &child, code, started.elapsed());
    let code_path = log_dir.join("exit_code");
    std::fs::write(&code_path, format!("{code}\n")).map_err(|e| io_error(&code_path, e))?;
    let success = spec.success_codes.contains(&code);
    // 75 from a preemptible node: it stopped at a checkpoint on request
    // (CONTRACT.md §13). The executor takes it as preempted only when a
    // release was asked, and as a failure otherwise.
    if !success && spec.preemptible && code == crate::broker::preempt::CHECKPOINTED_STATUS {
        return Err(StageError::Preempted {
            detail: format!(
                "it stopped at a checkpoint and exited {}",
                crate::broker::preempt::CHECKPOINTED_STATUS
            ),
        });
    }
    if !success {
        return Err(StageError::Backend(anyhow::Error::new(CommandExited {
            code,
        })));
    }

    let mut outputs = Vec::with_capacity(spec.outputs.len());
    for declared in &spec.outputs {
        let path = spec.resolve(declared);
        if !path.exists() {
            return Err(StageError::Backend(anyhow::anyhow!(
                "declared output missing: {declared}"
            )));
        }
        let hashed = path.clone();
        let (size, sha256) = tokio::task::spawn_blocking(move || digest_output(&hashed))
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("hash {declared}: {e}")))?
            .map_err(|e| io_error(&path, e))?;
        outputs.push(OutputFile::new(declared.clone(), size, sha256));
    }
    if !outputs.is_empty() {
        let path: PathBuf = log_dir.join("outputs.json");
        let body = serde_json::to_vec_pretty(&outputs)
            .map_err(|e| StageError::Backend(anyhow::anyhow!("encode outputs.json: {e}")))?;
        std::fs::write(&path, body).map_err(|e| io_error(&path, e))?;
    }
    let output = CommandOutput::new(code, log_rel).with_outputs(outputs);
    if !cache::cacheable(spec) {
        return Ok(output);
    }
    // Capture the outputs for the cache. Over the cap, or with a symlink,
    // the output carries no bytes and a later hit on it runs the node.
    let captured = {
        let spec = spec.clone();
        tokio::task::spawn_blocking(move || cache::capture(&spec, cache::MAX_CAPTURE_BYTES))
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("capture outputs: {e}")))?
    };
    match captured {
        Ok(blobs) => Ok(output.with_blobs(blobs)),
        Err(why) => {
            tracing::info!(
                "command node {}: outputs not captured for the cache: {why}",
                spec.node_id
            );
            Ok(output)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::stage::StageDyn;
    use std::sync::Mutex;

    /// AL-E2: every variable the engine sets on a command after its own
    /// (the checkpoint slot's, the drain handoff's, the nested lease's, the
    /// GPU grant) is in [`ENGINE_ENV`], the list the launch judge leaves
    /// out of a command's environment.
    #[test]
    fn engine_env_lists_every_variable_the_engine_sets() {
        use crate::framework::stage_checkpoint::CheckpointSlot;
        use crate::framework::stage_release::StageHandoff;
        let slot = CheckpointSlot::new("d", false, "r", "a");
        let handoff = StageHandoff::new("d".into(), "s".into());
        let names: Vec<&str> = slot
            .env_vars()
            .into_iter()
            .map(|(name, _)| name)
            .chain(handoff.env_vars().into_iter().map(|(name, _)| name))
            .chain([
                ENV_MAY_LEAVE_BOX,
                crate::broker::nested::PARENT_LEASE_ENV,
                crate::broker::nested::PARENT_JOB_ENV,
                crate::broker::nested::PARENT_NODE_ENV,
                "CUDA_VISIBLE_DEVICES",
            ])
            .collect();
        for name in names {
            assert!(ENGINE_ENV.contains(&name), "{name}");
        }
    }

    /// Every line a command fed its stage's tracker, with the job directory
    /// and the stream, recorded beside `MetricSink::feed_line`.
    static FED: Mutex<Vec<(PathBuf, Stream, String)>> = Mutex::new(Vec::new());

    pub(super) fn tap((job_dir, stream): &(PathBuf, Stream), line: &str) {
        FED.lock().unwrap_or_else(|p| p.into_inner()).push((
            job_dir.clone(),
            *stream,
            line.to_string(),
        ));
    }

    /// The lines the commands of `job_dir` fed the tracker from `stream`.
    #[cfg(unix)]
    fn fed(job_dir: &Path, stream: Stream) -> Vec<String> {
        FED.lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(dir, s, _)| dir == job_dir && *s == stream)
            .map(|(_, _, line)| line.clone())
            .collect()
    }

    /// A job directory and a context for one command run in it, with the
    /// for_test tracker.
    #[cfg(unix)]
    fn job_ctx(td: &tempfile::TempDir) -> (PathBuf, StageContext) {
        let job = td.path().join("job");
        std::fs::create_dir_all(&job).unwrap();
        let ctx = StageContext::for_test(job.clone(), td.path().join("stage"));
        (job, ctx)
    }

    #[cfg(unix)]
    fn usage(job: &Path) -> serde_json::Value {
        let path = job.join("logs/0-command/attempt-1/usage.json");
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
    }

    #[test]
    fn a_capped_log_keeps_the_first_bytes_then_one_truncation_line() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("at-a-line-end.log");
        let mut log = StreamLog::create(path.clone(), Some(10)).unwrap();
        for chunk in [&b"12345"[..], b"6789\nabc", b"more\n"] {
            log.write(chunk);
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "123456789\n[blut: log truncated at 10 bytes]\n"
        );

        let path = td.path().join("mid-line.log");
        let mut log = StreamLog::create(path.clone(), Some(7)).unwrap();
        log.write(b"1234567");
        log.write(b"8");
        log.write(b"9");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "1234567\n[blut: log truncated at 7 bytes]\n"
        );

        // Exactly the cap is no truncation; no cap keeps everything.
        let path = td.path().join("exact.log");
        let mut log = StreamLog::create(path.clone(), Some(4)).unwrap();
        log.write(b"abcd");
        assert_eq!(std::fs::read(&path).unwrap(), b"abcd");
        let path = td.path().join("uncapped.log");
        let mut log = StreamLog::create(path.clone(), None).unwrap();
        log.write(b"a\rb");
        log.write(b"");
        log.write(b"\xffc");
        assert_eq!(std::fs::read(&path).unwrap(), b"a\rb\xffc");
    }

    /// Under Open custody a command's relative paths were judged against
    /// the record's bases (the launch's folder, a node's declared `cwd`,
    /// the job's directory); a process started anywhere else reads bytes
    /// no one judged, so it is refused before it starts. A Restricted job
    /// keeps everything here and is not refused.
    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn a_stage_process_in_an_unlisted_cwd_is_refused_under_open_custody() {
        let _env = NoContain::new();
        let td = tempfile::tempdir().unwrap();
        let (job, mut ctx) = job_ctx(&td);
        let declared = td.path().join("declared");
        let unlisted = td.path().join("unlisted");
        std::fs::create_dir_all(&declared).unwrap();
        std::fs::create_dir_all(&unlisted).unwrap();
        let plan = crate::framework::plan::CompiledPlan::args_only_for_test(
            serde_json::json!({}),
            vec![serde_json::json!({ "cwd": declared })],
            Vec::new(),
        );
        let judged = crate::custody::gate::JudgedLaunch::judge_by(
            crate::custody::gate::testing::RuleJudge::new(),
            "job",
            &job,
            &crate::tenant::Tenant::default(),
            crate::custody::LaunchInputs::of_plan(&plan),
            Some(&plan),
            &[],
        );
        judged
            .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
            .unwrap();
        let run = judged.run_custody();
        ctx.custody = crate::framework::stage::LaunchCustody::recorded(run.clone());
        let ran = |dir: &Path| dir.join("ran");
        let touch = |dir: &Path| CommandSpec::from_shell("touch", "touch ran", dir);
        let err = run_command(&ctx, &touch(&unlisted), "command", false)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("none of the folders job job's custody was judged in"),
            "{err}"
        );
        assert!(!ran(&unlisted).exists(), "the process never started");
        run_command(&ctx, &touch(&declared), "command", false)
            .await
            .expect("a declared cwd runs");
        assert!(ran(&declared).exists());
        run.tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
            .unwrap();
        run_command(&ctx, &touch(&unlisted), "command", false)
            .await
            .expect("a Restricted job is not refused");
        assert!(ran(&unlisted).exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn each_complete_line_reaches_the_tracker_once_and_the_log_keeps_every_byte() {
        let _env = NoContain::new();
        let td = tempfile::tempdir().unwrap();
        let (job, ctx) = job_ctx(&td);
        let script = r"printf 'one\ntwo\r\nthree\rfour\n\n\377partial'";
        let spec = CommandSpec::from_shell("lines", script, td.path());
        run_command(&ctx, &spec, "command", false).await.unwrap();
        let logs = job.join("logs/0-command/attempt-1");
        assert_eq!(
            std::fs::read(logs.join("stdout.log")).unwrap(),
            b"one\ntwo\r\nthree\rfour\n\n\xffpartial"
        );
        assert_eq!(
            fed(&job, Stream::Stdout),
            ["one", "two", "three", "four", ""],
            "each complete line once, never the partial last line"
        );
        assert!(fed(&job, Stream::Stderr).is_empty());
        let usage = usage(&job);
        assert_eq!(usage["exit_code"], 0);
        assert!(usage["wall_ms"].is_u64(), "{usage}");
        // The bare backend measures nothing.
        assert!(usage["peak_ram_bytes"].is_null(), "{usage}");
        assert!(usage["oom_kills"].is_null(), "{usage}");
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn a_bar_redrawn_with_cr_on_stderr_reaches_the_tracker_while_it_runs() {
        let _env = NoContain::new();
        let td = tempfile::tempdir().unwrap();
        let (job, ctx) = job_ctx(&td);
        // Two drawings, then wait for the test to see the first one.
        let script = r#"printf '\r 10%%' >&2; printf '\r 20%%' >&2
i=0; while [ ! -e go ] && [ "$i" -lt 300 ]; do sleep 0.1; i=$((i + 1)); done
[ -e go ] || exit 9
printf '\r 30%%\n' >&2"#;
        let spec = CommandSpec::from_shell("bar", script, td.path());
        let run = tokio::spawn(async move { run_command(&ctx, &spec, "command", false).await });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !fed(&job, Stream::Stderr).iter().any(|line| line == " 10%") {
            assert!(Instant::now() < deadline, "the first drawing never arrived");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        std::fs::write(td.path().join("go"), b"").unwrap();
        run.await.unwrap().expect("the bar arrived while it ran");
        let logs = job.join("logs/0-command/attempt-1");
        assert_eq!(
            std::fs::read(logs.join("stderr.log")).unwrap(),
            b"\r 10%\r 20%\r 30%\n"
        );
        assert_eq!(fed(&job, Stream::Stderr), [" 10%", " 20%", " 30%"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn usage_is_written_when_the_command_fails_and_the_error_is_unchanged() {
        let _env = NoContain::new();
        let td = tempfile::tempdir().unwrap();
        let (job, ctx) = job_ctx(&td);
        let spec = CommandSpec::from_shell("fails", "exit 3", td.path());
        let err = run_command(&ctx, &spec, "command", false)
            .await
            .expect_err("exit 3 fails");
        let StageError::Backend(err) = err else {
            panic!("not a backend error: {err:?}");
        };
        assert_eq!(command_exit_code(&err), Some(3));
        assert_eq!(usage(&job)["exit_code"], 3);
    }

    #[test]
    fn both_stages_are_nondeterministic_and_never_pure() {
        let args = serde_json::to_value(CommandSpec::from_argv(
            "a",
            vec!["true".into()],
            std::env::temp_dir(),
        ))
        .unwrap();
        let stages: [Box<dyn StageDyn>; 2] = [Box::new(CommandStage), Box::new(CommandGpuStage)];
        for stage in stages {
            assert!(!stage.deterministic(), "{}", stage.name());
            let semantics = stage.semantics_erased(&args);
            assert_eq!(
                semantics.determinism,
                Determinism::Nondeterministic,
                "{}",
                stage.name()
            );
            assert!(!semantics.is_pure(), "{}", stage.name());
            assert_eq!(semantics, StageSemantics::COMMAND_DEFAULT);
            assert_eq!(
                stage.input_kind(),
                crate::framework::upstream::ANY_UPSTREAM_KIND
            );
            assert_eq!(
                stage.output_kind(),
                super::super::output::COMMAND_OUTPUT_KIND
            );
            assert_eq!(
                stage.node_label_erased(&args).as_deref(),
                Some("true"),
                "{}",
                stage.name()
            );
        }
        assert!(CommandGpuStage.resources().contains(&Resource::Gpu));
        assert!(!CommandStage.resources().contains(&Resource::Gpu));
    }

    #[test]
    fn the_declared_effect_reaches_the_semantics() {
        let spec = CommandSpec::from_argv("a", vec!["true".into()], std::env::temp_dir())
            .with_effect(blut_types::semantics::Effect::AtMostOnce);
        let semantics = CommandStage.semantics_erased(&serde_json::to_value(&spec).unwrap());
        assert_eq!(semantics.effect, blut_types::semantics::Effect::AtMostOnce);
        assert!(!semantics.may_rerun());
    }

    #[test]
    fn the_environment_is_base_then_passed_then_literal() {
        let ctx = StageContext::for_test(std::env::temp_dir(), std::env::temp_dir());
        let spec = CommandSpec::from_argv("a", vec!["true".into()], std::env::temp_dir())
            .with_env([("PATH".to_string(), "/override".to_string())].into())
            .with_env_pass(vec!["BLUT_P137_SURELY_UNSET_VARIABLE".into()]);
        let env = command_env(&spec, &ctx, false);
        let path: Vec<&(String, String)> = env.iter().filter(|(k, _)| k == "PATH").collect();
        assert_eq!(path.len(), 1, "one PATH: {env:?}");
        assert_eq!(path[0].1, "/override");
        assert!(
            !env.iter()
                .any(|(k, _)| k == "BLUT_P137_SURELY_UNSET_VARIABLE"),
            "an unset passed variable is left unset"
        );
        assert!(!env.iter().any(|(k, _)| k == "CUDA_VISIBLE_DEVICES"));

        let mut gpu_ctx = StageContext::for_test(std::env::temp_dir(), std::env::temp_dir());
        gpu_ctx.gpu_devices = vec![2, 3];
        let env = command_env(&spec, &gpu_ctx, true);
        assert!(env.contains(&("CUDA_VISIBLE_DEVICES".to_string(), "2,3".to_string())));
        let env = command_env(&spec, &ctx, true);
        assert!(
            env.contains(&("CUDA_VISIBLE_DEVICES".to_string(), String::new())),
            "no grant hides every device"
        );
    }

    /// EMIT-3: every command is told whether its job's custody lets bytes
    /// leave this machine, by the engine and after the node's own `env`
    /// and `env_pass`, so a node cannot claim a custody it does not have.
    /// `0` under Restricted custody (a run no launcher recorded one for)
    /// and in a restricted tenant; `1` only where both allow it.
    #[test]
    fn every_command_is_told_whether_it_may_leave_the_box() {
        use crate::framework::stage::LaunchCustody;
        let spec = CommandSpec::from_argv("a", vec!["true".into()], std::env::temp_dir())
            .with_env([(ENV_MAY_LEAVE_BOX.to_string(), "1".to_string())].into())
            .with_env_pass(vec![ENV_MAY_LEAVE_BOX.into()]);
        let value = |ctx: &StageContext| {
            let env = command_env(&spec, ctx, false);
            let set: Vec<&String> = env
                .iter()
                .filter(|(k, _)| k == ENV_MAY_LEAVE_BOX)
                .map(|(_, v)| v)
                .collect();
            assert_eq!(set.len(), 1, "{env:?}");
            set[0].clone()
        };
        let mut ctx = StageContext::for_test(std::env::temp_dir(), std::env::temp_dir());
        assert!(ctx.may_leave_box(), "the control: an open test context");
        assert_eq!(value(&ctx), "1");
        ctx.custody = LaunchCustody::unrecorded();
        assert_eq!(value(&ctx), "0", "no record: Restricted");
        let mut ctx = StageContext::for_test(std::env::temp_dir(), std::env::temp_dir());
        ctx.tenant = crate::tenant::Tenant::parse("clinical/prod").unwrap();
        assert!(!ctx.may_leave_box(), "the control: a restricted tenant");
        assert_eq!(value(&ctx), "0", "a restricted tenant");
    }

    /// Runs a one-node plan whose command exits 3 and returns the error.
    async fn run_exit_3(argv: Vec<String>) -> anyhow::Error {
        use crate::framework::plan::CompiledPlan;
        use crate::framework::stage::StageDyn;
        use std::sync::Arc;

        let td = tempfile::tempdir().unwrap();
        let spec = CommandSpec::from_argv("exit3", argv, td.path());
        let plan = CompiledPlan::from_erased_graph(
            "exit3",
            serde_json::Value::Null,
            vec![(
                Arc::new(CommandStage) as Arc<dyn StageDyn>,
                serde_json::to_value(&spec).unwrap(),
            )],
            vec![],
        )
        .unwrap();
        let job = td.path().join("job");
        std::fs::create_dir_all(&job).unwrap();
        let ctx = crate::framework::ExecCtx::new(job.clone());
        let err = crate::framework::execute_plan(plan, ctx)
            .await
            .expect_err("the command exits 3");
        let code = std::fs::read_to_string(job.join("logs/0-command/attempt-1/exit_code")).unwrap();
        assert_eq!(code.trim(), "3");
        anyhow::Error::from(err)
    }

    /// Hold the crate env lock with containment off for the test's life.
    struct NoContain {
        prior: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl NoContain {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let prior = std::env::var_os("BLUT_NO_CONTAIN");
            // SAFETY: TEST_ENV_LOCK serializes env mutation in this crate.
            unsafe { std::env::set_var("BLUT_NO_CONTAIN", "1") };
            Self { prior, _lock: lock }
        }
    }

    impl Drop for NoContain {
        fn drop(&mut self) {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match self.prior.take() {
                    Some(v) => std::env::set_var("BLUT_NO_CONTAIN", v),
                    None => std::env::remove_var("BLUT_NO_CONTAIN"),
                }
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn an_argv_command_that_exits_3_reports_code_3() {
        let _env = NoContain::new();
        let err = run_exit_3(vec!["sh".into(), "-c".into(), "exit 3".into()]).await;
        assert_eq!(command_exit_code(&err), Some(3), "{err:#}");
    }

    #[cfg(windows)]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn an_argv_command_that_exits_3_reports_code_3() {
        let _env = NoContain::new();
        let err = run_exit_3(vec!["cmd".into(), "/C".into(), "exit 3".into()]).await;
        assert_eq!(command_exit_code(&err), Some(3), "{err:#}");
    }
}
