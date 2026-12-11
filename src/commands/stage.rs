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
//! directory of a node with `checkpoint`, and the variables that identify the
//! run. `command_gpu` sets `CUDA_VISIBLE_DEVICES` to the devices the node was
//! granted.
//!
//! Its stdout, stderr and exit code are written under
//! `<job_dir>/logs/<node_idx>-<stage>/attempt-<n>/` (`stdout.log`,
//! `stderr.log`, `exit_code`, and `outputs.json` when outputs are declared).
//! The executor removes a failed attempt's stage directory, so the logs live
//! outside it.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};

use async_trait::async_trait;
use blut_types::semantics::{Determinism, Partiality, StageSemantics};

use super::cache;
use super::output::{CommandOutput, OutputFile};
use super::spec::CommandSpec;
use crate::config::launcher::{EnvMode, LocalSystemd, SpawnRequest};
use crate::framework::artifact::{Artifact as _, ContentHash};
use crate::framework::error::StageError;
use crate::framework::invocation_identity::NodeCacheExtras;
use crate::framework::resource::Resource;
use crate::framework::stage::{ErasedArtifact, Stage, StageContext, StageExecutionBoundary};
use crate::framework::upstream::Upstream;

/// Variables passed from the launching process to every command.
#[cfg(not(windows))]
const BASE_ENV: &[&str] = &["PATH", "HOME", "USER", "LANG", "TMPDIR"];
/// Variables passed from the launching process to every command.
#[cfg(windows)]
const BASE_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TMPDIR",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
];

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
            set_var(&mut env, name, value);
        }
    }
    // The engine's own variables replace whatever the spec set: a run must not
    // be able to pass for another.
    for (name, value) in ctx.track.run_env() {
        set_var(&mut env, name, value.clone());
    }
    // A launch the command starts finds its parent lease (0.4 scheduling
    // track, nested launches).
    if let (Some(job), Some(scope)) = (
        crate::jobs::current_job_id(),
        crate::jobs::current_node_scope(),
    ) {
        for (name, value) in crate::broker::nested::child_env(&job, scope.node_idx) {
            set_var(&mut env, &name, value);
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
        set_var(&mut env, "CUDA_VISIBLE_DEVICES", list);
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
    let stdout_path = log_dir.join("stdout.log");
    let stdout = std::fs::File::create(&stdout_path).map_err(|e| io_error(&stdout_path, e))?;
    let stderr_path = log_dir.join("stderr.log");
    let mut stderr_log =
        std::fs::File::create(&stderr_path).map_err(|e| io_error(&stderr_path, e))?;

    let env = command_env(spec, ctx, gpu);
    let unit = format!("blut-cmd-{}", spec.node_id);
    let request = SpawnRequest::new(&unit, &argv, &spec.cwd)
        .with_env(&env)
        .with_env_mode(EnvMode::Clean);
    let mut child = LocalSystemd::default()
        .spawn_contained_with(request, move |command| {
            command
                .stdin(Stdio::null())
                .stdout(Stdio::from(stdout))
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
    // Pumped rather than redirected so a backend that reports through stderr
    // (systemd's peak and OOM lines) still sees it; every line lands in the log.
    child.pump_stderr(move |line| {
        let _ = writeln!(stderr_log, "{line}");
    });
    let status = child.wait_or_cancel(&ctx.cancel).await.map_err(|e| {
        StageError::Backend(anyhow::anyhow!(
            "wait for command '{}': {e}",
            spec.display_label()
        ))
    })?;
    let Some(status) = status else {
        return Err(StageError::Cancelled);
    };
    let code = exit_code(status);
    let code_path = log_dir.join("exit_code");
    std::fs::write(&code_path, format!("{code}\n")).map_err(|e| io_error(&code_path, e))?;
    if !spec.success_codes.contains(&code) {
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
