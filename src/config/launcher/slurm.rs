// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Slurm launcher and the Slurm jobs it submits.

use super::*;

/// Run work as a Slurm job via `srun` — synchronous (the orchestrator blocks on
/// the cluster-scheduled allocation, mirroring `LocalSystemd`'s `--pipe --wait`
/// contract), so the executor's per-stage scheduling + the broker admission stay
/// the source of truth and only the *placement* moves to the cluster. The DAG's
/// per-stage resource needs map to `srun` flags.
///
/// SHARED-FILESYSTEM CONTRACT: the content-addressed cache + job dirs must live
/// on a filesystem the compute node can see (NFS/Lustre). Cross-node SYNC of a
/// node-local cache is a separate slice (see the `#3` roadmap); this backend
/// assumes a shared mount, which every real HPC cluster provides.
#[derive(Clone, Debug, Default)]
pub struct SlurmLauncher {
    /// `--partition`.
    pub partition: Option<String>,
    /// `--mem` (e.g. `"44G"`) — the per-job RAM allocation.
    pub mem: Option<String>,
    /// `--cpus-per-task`.
    pub cpus: Option<u32>,
    /// `--gpus` — the job's TOTAL GPU count across all its nodes (Slurm's
    /// semantics for `--gpus`), and this launcher's [`capacity`](Launcher::capacity).
    /// For a per-node count pass `--gpus-per-node=N` in [`extra`](Self::extra).
    /// Slurm accepts both when they agree (this = nodes × N) and refuses the
    /// job at submission when they don't.
    pub gpus: Option<u32>,
    /// `--time` (e.g. `"08:00:00"`).
    pub time: Option<String>,
    /// `--nodes` — number of cluster nodes to allocate.
    pub nodes: Option<u32>,
    /// `--ntasks-per-node` — tasks (ranks) per node.
    pub ntasks_per_node: Option<u32>,
    /// Verbatim passthrough flags appended before the `--` separator.
    pub extra: Vec<String>,
}

/// The variables every Slurm job is handed besides those its caller hands
/// ([`Launcher::wrap_env`]): what a task needs to find its programs and its
/// home. Slurm adds its own `SLURM_*` (`srun --export`).
pub const SLURM_BASE_EXPORT: &[&str] = &["PATH", "HOME"];

/// The name of the variable that holds a stage's BLUT job directory (a
/// run-facts variable): a Slurm job starts there.
const JOB_DIR_VAR: &str = "BLUT_JOB_DIR";

/// Whether `name` is a variable name `srun --export` can carry by name: a
/// letter or `_`, then letters, digits and `_`. Anything else (a `,`, a `=`,
/// a `%`) would be read as another list entry or a literal value.
fn exportable(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl SlurmLauncher {
    /// The names a job handed `env` is exported (`--export=`): the base
    /// ([`SLURM_BASE_EXPORT`]), then each name of `env` once. Slurm passes
    /// these and its own `SLURM_*` variables, and no other variable of the
    /// submitting process (docs/EXPORT_BOUNDARY.md §4.4). `Err` for a name it
    /// cannot carry by name.
    pub(super) fn export_names(env: &[(String, String)]) -> Result<Vec<String>> {
        let mut names: Vec<String> = SLURM_BASE_EXPORT.iter().map(|n| n.to_string()).collect();
        for (name, _) in env {
            if !exportable(name) {
                return Err(TrainError::other(format!(
                    "slurm launcher: cannot hand the job the variable {name:?}: srun --export \
                     carries only names of letters, digits and _"
                )));
            }
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        Ok(names)
    }

    /// The directory a job handed `env` starts in (`--chdir`): the BLUT job's
    /// directory when `env` holds an absolute `BLUT_JOB_DIR`, else the `HOME`
    /// it is handed (`env`'s, else this process's). The submitting process's
    /// own working directory never reaches the cluster: it is no folder the
    /// launch was judged with. `Err` when there is neither.
    pub(super) fn start_dir(env: &[(String, String)]) -> Result<PathBuf> {
        let handed = |name: &str| {
            env.iter()
                .rev()
                .find(|(k, _)| k == name)
                .map(|(_, v)| PathBuf::from(v))
        };
        if let Some(dir) = handed(JOB_DIR_VAR).filter(|d| d.is_absolute()) {
            return Ok(dir);
        }
        handed("HOME")
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .filter(|d| d.is_absolute())
            .ok_or_else(|| {
                TrainError::other(
                    "slurm launcher: no directory to start the job in: hand it BLUT_JOB_DIR \
                     (the stage's job directory) or set HOME",
                )
            })
    }

    /// Refuse an [`extra`](Self::extra) flag that would hand the job more of
    /// the submitting process's environment than [`export_names`] says: an
    /// `--export` of its own.
    pub(super) fn check_extra(&self) -> Result<()> {
        match self.extra.iter().find(|x| x.starts_with("--export")) {
            Some(flag) => Err(TrainError::other(format!(
                "slurm launcher: {flag:?} in extra would hand the job variables BLUT has not \
                 named; hand them to wrap_env instead"
            ))),
            None => Ok(()),
        }
    }

    /// The directory a job handed `env` starts in, as Slurm will resolve it:
    /// a `--chdir` of [`extra`](Self::extra) (against `submit_dir`, as Slurm
    /// resolves a relative one), else [`start_dir`](Self::start_dir).
    fn chdir_for(&self, env: &[(String, String)]) -> Result<(PathBuf, bool)> {
        match extra_value(&self.extra, "--chdir", 'D').map(PathBuf::from) {
            Some(dir) => Ok((dir, true)),
            None => Self::start_dir(env).map(|dir| (dir, false)),
        }
    }
}

/// The value `extra` gives the Slurm option `--LONG` / `-S`, in every
/// spelling Slurm takes (`--LONG=V`, `--LONG V`, `-SV`, `-S V`); the last
/// one when it is given more than once, as Slurm reads it.
fn extra_value(extra: &[String], long: &str, short: char) -> Option<String> {
    let short = format!("-{short}");
    let long_eq = format!("{long}=");
    let mut found = None;
    let mut args = extra.iter();
    while let Some(arg) = args.next() {
        if arg == long || *arg == short {
            found = args.next().cloned();
        } else if let Some(value) = arg.strip_prefix(&long_eq) {
            found = Some(value.to_string());
        } else if let Some(value) = arg.strip_prefix(&short)
            && !arg.starts_with("--")
        {
            found = Some(value.to_string());
        }
    }
    found
}

/// `extra` as `#SBATCH` lines: a value given apart from its option
/// (`-D DIR`) joins the option's line, as `sbatch` reads one option a line.
fn sbatch_extra_lines(extra: &[String]) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for x in extra.iter().filter(|x| *x != "--") {
        match lines.last_mut() {
            Some(last) if !x.starts_with('-') => {
                last.push(' ');
                last.push_str(x);
            }
            _ => lines.push(format!("#SBATCH {x}")),
        }
    }
    lines
}

impl Launcher for SlurmLauncher {
    fn capacity(&self) -> usize {
        // The per-job GPU allocation is this launcher's device parallelism.
        self.gpus.map(|g| g as usize).unwrap_or(1).max(1)
    }

    fn wrap(&self, unit: &str, inner: &[String]) -> Result<WrappedCommand> {
        self.wrap_env(unit, inner, &[])
    }

    fn wrap_env(
        &self,
        unit: &str,
        inner: &[String],
        env: &[(String, String)],
    ) -> Result<WrappedCommand> {
        if inner.is_empty() {
            return Err(TrainError::other("slurm launcher: empty inner command"));
        }
        self.check_extra()?;
        let mut args = vec![format!("--job-name={unit}")];
        // srun forwards the whole submitting environment by default
        // (`--export=ALL`) to the controller, the node daemons and the tasks.
        // Only the base and the names handed go (docs/EXPORT_BOUNDARY.md
        // §4.4). On the command line, an inherited SLURM_EXPORT_ENV cannot
        // override it.
        args.push(format!("--export={}", Self::export_names(env)?.join(",")));
        // srun starts the job in its own working directory by default, which
        // is the caller's, not a folder the launch was judged with.
        let (dir, from_extra) = self.chdir_for(env)?;
        if !from_extra {
            args.push(format!("--chdir={}", dir.display()));
        }
        if let Some(p) = &self.partition {
            args.push(format!("--partition={p}"));
        }
        if let Some(m) = &self.mem {
            args.push(format!("--mem={m}"));
        }
        if let Some(n) = self.cpus {
            args.push(format!("--cpus-per-task={n}"));
        }
        if let Some(g) = self.gpus {
            args.push(format!("--gpus={g}"));
        }
        if let Some(t) = &self.time {
            args.push(format!("--time={t}"));
        }
        if let Some(n) = self.nodes {
            args.push(format!("--nodes={n}"));
            if n > 1 && self.ntasks_per_node.is_none() {
                tracing::warn!(
                    "SlurmLauncher: --nodes={n} without --ntasks-per-node; \
                     Slurm defaults to 1 task/node — set BLUT_SLURM_NTASKS_PER_NODE \
                     if you want N ranks per node (e.g. --ntasks-per-node=gpus)."
                );
            }
        }
        if let Some(n) = self.ntasks_per_node {
            args.push(format!("--ntasks-per-node={n}"));
        }
        // A bare "--" in extra would prematurely close option parsing; the real
        // inner separator is appended below.
        args.extend(self.extra.iter().filter(|x| *x != "--").cloned());
        args.push("--".to_string());
        args.extend(inner.iter().cloned());
        Ok(WrappedCommand {
            program: "srun".to_string(),
            args,
            env: env.to_vec(),
            kind: LauncherKind::Slurm,
        })
    }
}

/// Slurm jobs queued or running under the job name `name`, by id, as
/// `squeue` reports them.
///
/// BLUT names the Slurm job a stage starts after the BLUT job and the stage
/// ([`crate::framework::stage::StageContext::slurm_job_name`]) and records the
/// name with the job, so a step that outlived the BLUT process that started
/// it can be found again ([`crate::jobs::live_slurm_jobs`]).
pub fn slurm_jobs_named(name: &str) -> Result<Vec<String>> {
    let out = Command::new("squeue")
        .args(["--noheader", "--format=%i", &format!("--name={name}")])
        .output()
        .map_err(|e| TrainError::other(format!("squeue invocation failed: {e}")))?;
    if !out.status.success() {
        return Err(TrainError::other(format!(
            "squeue --name={name} failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(parse_squeue_ids(&String::from_utf8_lossy(&out.stdout)))
}

/// `scancel` every Slurm job named `name`. Returns the ids it found first;
/// empty when there was nothing to cancel.
pub fn scancel_named(name: &str) -> Result<Vec<String>> {
    let ids = slurm_jobs_named(name)?;
    if ids.is_empty() {
        return Ok(ids);
    }
    let out = Command::new("scancel")
        .arg(format!("--name={name}"))
        .output()
        .map_err(|e| TrainError::other(format!("scancel invocation failed: {e}")))?;
    if !out.status.success() {
        return Err(TrainError::other(format!(
            "scancel --name={name} failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(ids)
}

/// One job id per non-empty line; a step listing (`123.0`) keeps its job id.
pub(super) fn parse_squeue_ids(stdout: &str) -> Vec<String> {
    let mut ids: Vec<String> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.split('.').next().unwrap_or(l).to_string())
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// A handle to a submitted Slurm job, returned by
/// [`SlurmLauncher::submit_async`]. Supports polling, log streaming, and
/// cancellation via `scontrol` / `sacct` / `scancel`.
///
/// State comes from `scontrol show job`, which needs no accounting database
/// and knows a job from submission until `MinJobAge` after it ends. Only once
/// the controller has purged the record does polling fall back to `sacct`,
/// which needs `slurmdbd`.
pub struct SlurmJob {
    /// Slurm-assigned numeric job ID.
    job_id: String,
    /// Absolute path of the job's output log, or `None` when the `--output`
    /// pattern passed in `extra` cannot be resolved to one file.
    log_path: Option<PathBuf>,
    /// When `sbatch` was invoked. A log last modified before this is a
    /// previous job's (Slurm reuses job ids after its state is reset or the
    /// counter wraps) and must not be streamed as this one's.
    submitted_at: std::time::SystemTime,
}

/// How long [`SlurmJob::stream`] tolerates consecutive failed state queries (a
/// controller restart, a transient RPC error) before giving up on the job.
const SLURM_POLL_ERROR_GRACE: Duration = Duration::from_secs(300);

impl SlurmJob {
    /// Shell-escape a single argument for safe interpolation into a bash script.
    /// Wraps in single quotes and escapes any embedded single quotes.
    fn shell_escape(arg: &str) -> String {
        if arg.is_empty() {
            return "''".to_string();
        }
        // Fast path: safe characters only.
        if arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-+=:@/".contains(&b))
        {
            return arg.to_string();
        }
        // General path: single-quote and escape embedded single quotes.
        format!("'{}'", arg.replace('\'', "'\\''"))
    }

    /// Build an `sbatch` script body from the launcher config + inner command.
    /// The script is submitted via stdin to `sbatch`, so no temp file is
    /// needed. Inner args are shell-escaped to prevent injection. `export`
    /// is what the job is handed ([`SlurmLauncher::export_names`]): a
    /// multi-task job step is handed it again, with its rendezvous
    /// variables.
    pub(super) fn build_sbatch_script(
        unit: &str,
        launcher: &SlurmLauncher,
        inner: &[String],
        export: &[String],
    ) -> String {
        let partition = launcher.partition.as_deref();
        let mem = launcher.mem.as_deref();
        let cpus = launcher.cpus;
        let gpus = launcher.gpus;
        let time = launcher.time.as_deref();
        let extra = &launcher.extra;
        let mut lines: Vec<String> = Vec::new();
        lines.push("#!/bin/bash".to_string());
        lines.push(format!("#SBATCH --job-name={unit}"));
        if let Some(p) = partition {
            lines.push(format!("#SBATCH --partition={p}"));
        }
        if let Some(m) = mem {
            lines.push(format!("#SBATCH --mem={m}"));
        }
        if let Some(n) = cpus {
            lines.push(format!("#SBATCH --cpus-per-task={n}"));
        }
        if let Some(g) = gpus {
            lines.push(format!("#SBATCH --gpus={g}"));
        }
        if let Some(t) = time {
            lines.push(format!("#SBATCH --time={t}"));
        }
        if let Some(n) = launcher.nodes {
            lines.push(format!("#SBATCH --nodes={n}"));
        }
        if let Some(n) = launcher.ntasks_per_node {
            lines.push(format!("#SBATCH --ntasks-per-node={n}"));
        }
        // Only emit default --output if extra doesn't already specify one.
        let has_output = extra_value(extra, "--output", 'o').is_some();
        if !has_output {
            lines.push("#SBATCH --output=slurm-%j.out".to_string());
        }
        // Append extra flags that are not bare "--".
        lines.extend(sbatch_extra_lines(extra));
        lines.push(String::new());
        // The inner command — shell-escape each arg to prevent injection.
        let escaped: Vec<String> = inner.iter().map(|a| Self::shell_escape(a)).collect();
        // A batch script runs once, on the allocation's first node. When the
        // job asks for more than one task, launch the inner command as a job
        // step so it runs once per task on every node; otherwise every node
        // but the first would sit idle.
        let multi_task =
            launcher.nodes.unwrap_or(1) > 1 || launcher.ntasks_per_node.unwrap_or(1) > 1;
        if multi_task {
            // Rendezvous for torchrun's c10d backend: the coordinator is the
            // allocation's first host. NODE_RANK must be read inside each
            // task — in the batch script itself SLURM_NODEID is always 0.
            lines.push(
                "# Multi-task rendezvous: the coordinator is the allocation's first host"
                    .to_string(),
            );
            lines.push(
                "export MASTER_ADDR=${MASTER_ADDR:-$(scontrol show hostnames \"$SLURM_JOB_NODELIST\" | head -n1)}"
                    .to_string(),
            );
            lines.push("export MASTER_PORT=${MASTER_PORT:-29500}".to_string());
            lines.push(String::new());
            // The step is handed what the job was, and the rendezvous: named
            // on its command line, so an inherited SLURM_EXPORT_ENV (sbatch
            // may set it to the job's own list) cannot widen or narrow it.
            let mut step: Vec<String> = export.to_vec();
            for name in ["MASTER_ADDR", "MASTER_PORT"] {
                if !step.iter().any(|n| n == name) {
                    step.push(name.to_string());
                }
            }
            lines.push(format!(
                "srun --kill-on-bad-exit=1 --export={} bash -c 'export NODE_RANK=\"$SLURM_NODEID\"; exec \"$@\"' blut-task {}",
                step.join(","),
                escaped.join(" ")
            ));
        } else {
            lines.push(escaped.join(" "));
        }
        lines.join("\n")
    }

    /// Where `sbatch` will write the job's output, made absolute against the
    /// submit directory (or `--chdir`). `None` when `extra` sets an `--output`
    /// pattern this can't resolve to one file (anything but `%j`, `%x`, `%%`).
    pub(super) fn resolve_log_path(
        launcher: &SlurmLauncher,
        unit: &str,
        job_id: &str,
        submit_dir: &std::path::Path,
    ) -> Option<PathBuf> {
        let base = match extra_value(&launcher.extra, "--chdir", 'D') {
            Some(d) => submit_dir.join(d),
            None => submit_dir.to_path_buf(),
        };
        let pattern =
            extra_value(&launcher.extra, "--output", 'o').unwrap_or_else(|| "slurm-%j.out".into());
        let mut out = String::new();
        let mut chars = pattern.chars();
        while let Some(c) = chars.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('j') => out.push_str(job_id),
                Some('x') => out.push_str(unit),
                Some('%') => out.push('%'),
                // %N, %t, %A, … expand per node/task/array: no single file.
                _ => return None,
            }
        }
        Some(base.join(out))
    }

    /// Map a Slurm job state name (as printed by `scontrol` or `sacct -P`) to a
    /// [`JobState`]. Accepts `sacct`'s decorations: `CANCELLED by 1000`, and
    /// the `+` it appends when a fixed-width column truncates the name.
    pub(super) fn classify_state(raw: &str) -> JobState {
        let name = raw
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('+');
        match name {
            "COMPLETED" => JobState::Succeeded,
            "CANCELLED" => JobState::Cancelled,
            "TIMEOUT" => JobState::Failed("TIMEOUT".to_string()),
            "OUT_OF_MEMORY" => JobState::Failed("OutOfMemory".to_string()),
            "FAILED" | "NODE_FAIL" | "BOOT_FAIL" | "DEADLINE" | "PREEMPTED" | "REVOKED"
            | "SPECIAL_EXIT" => JobState::Failed(raw.trim().to_string()),
            // Queued, starting, running, or between states (requeue, resize,
            // stage-out, epilog): not finished, keep waiting.
            "PENDING" | "CONFIGURING" | "RUNNING" | "COMPLETING" | "SUSPENDED" | "STOPPED"
            | "REQUEUED" | "REQUEUE_HOLD" | "REQUEUE_FED" | "RESIZING" | "SIGNALING"
            | "STAGE_OUT" | "RESV_DEL_HOLD" | "POWER_UP_NODE" | "UPDATE_DB" => JobState::Running,
            _ => JobState::Unknown(raw.trim().to_string()),
        }
    }

    /// Pull `JobState=…` out of one-line `scontrol show job -o` output.
    pub(super) fn parse_scontrol_state(output: &str) -> Option<String> {
        Self::scontrol_field(output, "JobState")
    }

    /// One `Key=value` field of `scontrol show job -o` output. Values with
    /// spaces are not split by Slurm in this format (it uses `_`).
    fn scontrol_field(output: &str, key: &str) -> Option<String> {
        let prefix = format!("{key}=");
        output
            .split_whitespace()
            .find_map(|kv| kv.strip_prefix(prefix.as_str()))
            .map(str::to_string)
    }

    /// The job's raw scheduler state and, when the controller still knows the
    /// job, why it is in it.
    fn raw_state(&self) -> Result<String> {
        self.raw_status().map(|(state, _)| state)
    }

    /// `(state, reason)`. `scontrol` first (works without accounting);
    /// `sacct` only after the controller has purged the record, and it gives
    /// no reason.
    fn raw_status(&self) -> Result<(String, Option<String>)> {
        let ctl = Command::new("scontrol")
            .args(["show", "job", "-o", &self.job_id])
            .output()
            .map_err(|e| TrainError::other(format!("scontrol invocation failed: {e}")))?;
        let ctl_stdout = String::from_utf8_lossy(&ctl.stdout);
        if ctl.status.success()
            && let Some(state) = Self::parse_scontrol_state(&ctl_stdout)
        {
            let reason = Self::scontrol_field(&ctl_stdout, "Reason");
            return Ok((state, reason));
        }
        let ctl_stderr = String::from_utf8_lossy(&ctl.stderr);
        if !ctl_stderr.contains("Invalid job id") {
            return Err(TrainError::other(format!(
                "scontrol show job {} failed (exit {}): {}",
                self.job_id,
                ctl.status.code().map_or("signal".into(), |c| c.to_string()),
                ctl_stderr.trim()
            )));
        }
        // The controller no longer knows the job: ask accounting.
        let acct = Command::new("sacct")
            .args(["-X", "-P", "-n", "-o", "State", "-j", &self.job_id])
            .output()
            .map_err(|e| TrainError::other(format!("sacct invocation failed: {e}")))?;
        let acct_stdout = String::from_utf8_lossy(&acct.stdout);
        match acct_stdout.lines().map(str::trim).find(|l| !l.is_empty()) {
            Some(state) if acct.status.success() => Ok((state.to_string(), None)),
            _ => Err(TrainError::other(format!(
                "slurm job {} is unknown to the controller (purged after MinJobAge, or never \
                 existed) and sacct has no record of it: {}",
                self.job_id,
                String::from_utf8_lossy(&acct.stderr).trim()
            ))),
        }
    }
}

impl SlurmJob {
    /// A line for the log stream when the job's situation changes in a way
    /// its own output can't show: it was requeued, suspended or held, or it
    /// is stuck waiting for a reason other than ordinary queueing. `None`
    /// while it simply waits its turn or runs.
    pub(super) fn status_note(
        now: &(String, Option<String>),
        before: Option<&(String, Option<String>)>,
        has_run: bool,
    ) -> Option<String> {
        if before == Some(now) {
            return None;
        }
        let (state, reason) = now;
        let reason = reason.as_deref().filter(|r| *r != "None");
        let describe = || match reason {
            Some(r) => format!("{state} ({})", r.replace('_', " ")),
            None => state.clone(),
        };
        match state.as_str() {
            "RUNNING" if has_run && before.is_some_and(|(s, _)| s != "RUNNING") => {
                Some("running again".to_string())
            }
            "RUNNING" | "COMPLETING" | "CONFIGURING" => None,
            "PENDING" if has_run => Some(format!("requeued, now {}", describe())),
            // Ordinary queueing: waiting for its turn or for free resources.
            "PENDING" if matches!(reason, None | Some("Priority" | "Resources" | "BeginTime")) => {
                None
            }
            _ if Self::classify_state(state) == JobState::Running => Some(describe()),
            _ => None,
        }
    }

    /// Append whatever is new in the log since `offset` to `sink`. A log that
    /// does not exist yet (job still queued) is not an error.
    fn drain_log(&self, offset: &mut u64, sink: &dyn Fn(&str)) -> Result<()> {
        use std::io::{Seek, SeekFrom};
        let Some(path) = self.log_path.as_ref() else {
            return Ok(());
        };
        let io_err = |source| TrainError::Io {
            path: path.clone(),
            source,
        };
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(io_err(e)),
        };
        let meta = file.metadata().map_err(io_err)?;
        if meta.modified().is_ok_and(|m| m < self.submitted_at) {
            // Still the previous owner's file: this job has not opened it yet.
            return Ok(());
        }
        if meta.len() < *offset {
            // Truncated under us (the job opened a file we had already read
            // from): everything in it now is this job's.
            *offset = 0;
        }
        let mut reader = std::io::BufReader::new(file);
        reader.seek(SeekFrom::Start(*offset)).map_err(io_err)?;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(io_err)?;
            // Stop at EOF, and before a partial last line: it is re-read whole
            // on the next pass instead of being split in two.
            if n == 0 || !line.ends_with('\n') {
                return Ok(());
            }
            *offset += n as u64;
            let trimmed = line.trim_end_matches('\n');
            if !trimmed.is_empty() {
                sink(trimmed);
            }
        }
    }
}

impl RemoteJob for SlurmJob {
    fn id(&self) -> &str {
        &self.job_id
    }

    fn poll(&self) -> Result<JobState> {
        Ok(Self::classify_state(&self.raw_state()?))
    }

    fn stream(&self, sink: &dyn Fn(&str)) -> Result<()> {
        // Tail-follow the log, polling the scheduler every 2s, until the job
        // reaches a terminal state. There is deliberately no silence timeout:
        // a job may queue for hours or train quietly, and giving up here would
        // report a failure while the job kept its allocation. The job's
        // `--time` limit is what bounds it.
        let poll_interval = Duration::from_secs(2);
        let mut offset: u64 = 0;
        let mut failing_since: Option<std::time::Instant> = None;
        if self.log_path.is_none() {
            sink(&format!(
                "[blut] slurm job {}: the --output pattern names more than one file; \
                 log lines will not be streamed",
                self.job_id
            ));
        }
        let mut last_seen: Option<(String, Option<String>)> = None;
        let mut has_run = false;
        loop {
            self.drain_log(&mut offset, sink)?;
            let state = match self.raw_status() {
                Ok(status) => {
                    failing_since = None;
                    if let Some(note) = Self::status_note(&status, last_seen.as_ref(), has_run) {
                        sink(&format!("[blut] slurm job {}: {note}", self.job_id));
                    }
                    has_run |= status.0 == "RUNNING";
                    let state = Self::classify_state(&status.0);
                    last_seen = Some(status);
                    state
                }
                Err(e) => {
                    let since = *failing_since.get_or_insert_with(std::time::Instant::now);
                    if since.elapsed() > SLURM_POLL_ERROR_GRACE {
                        return Err(TrainError::other(format!(
                            "slurm job {}: could not read its state for {}s (it may still be \
                             running; check `squeue -j {0}`): {e}",
                            self.job_id,
                            SLURM_POLL_ERROR_GRACE.as_secs()
                        )));
                    }
                    JobState::Running
                }
            };
            if state == JobState::Running {
                thread::sleep(poll_interval);
                continue;
            }
            // Terminal: pick up lines written between the last read and now.
            self.drain_log(&mut offset, sink)?;
            return match state {
                JobState::Succeeded => Ok(()),
                JobState::Failed(reason) => Err(TrainError::other(format!(
                    "slurm job {} failed: {reason}",
                    self.job_id,
                ))),
                JobState::Cancelled => Err(TrainError::other(format!(
                    "slurm job {} was cancelled",
                    self.job_id,
                ))),
                other => Err(TrainError::other(format!(
                    "slurm job {} ended in a state blut does not recognise: {other:?}",
                    self.job_id,
                ))),
            };
        }
    }

    fn cancel(&self) -> Result<()> {
        let out = Command::new("scancel")
            .arg(&self.job_id)
            .output()
            .map_err(|e| TrainError::other(format!("scancel invocation failed: {e}")))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(TrainError::other(format!(
                "scancel {} failed (exit {}): {}",
                self.job_id,
                out.status.code().unwrap_or(-1),
                stderr.trim()
            )));
        }
        Ok(())
    }
}

impl SlurmLauncher {
    /// Submit a Slurm job asynchronously via `sbatch --parsable`. Returns a
    /// [`SlurmJob`] handle for polling, log streaming, and cancellation. The
    /// same as [`submit_async_env`](Self::submit_async_env) with no variables
    /// handed.
    ///
    /// The sbatch script is generated in-memory and piped to `sbatch` via
    /// stdin, so no temporary file is left on disk.
    pub fn submit_async(&self, unit: &str, inner: &[String]) -> Result<Box<dyn RemoteJob>> {
        self.submit_async_env(unit, inner, &[])
    }

    /// The `sbatch` arguments for a job handed `env`: what it is exported
    /// and the directory it starts in, as [`Launcher::wrap_env`] gives
    /// `srun`, on the command line (an `#SBATCH` line of the script is
    /// overridden by an inherited `SBATCH_EXPORT`, the command line is not).
    /// A `--chdir` of [`extra`](Self::extra) is honoured from the script.
    pub(super) fn sbatch_args(&self, env: &[(String, String)]) -> Result<Vec<String>> {
        self.check_extra()?;
        let mut args = vec![
            "--parsable".to_string(),
            format!("--export={}", Self::export_names(env)?.join(",")),
        ];
        let (dir, from_extra) = self.chdir_for(env)?;
        if !from_extra {
            args.push(format!("--chdir={}", dir.display()));
        }
        Ok(args)
    }

    /// [`submit_async`](Self::submit_async) for a job the caller hands
    /// `env` (set on `sbatch`): the job is handed `PATH`, `HOME` and these,
    /// and starts in the BLUT job's directory (`BLUT_JOB_DIR` among them),
    /// as [`Launcher::wrap_env`] says. Its log (`slurm-<id>.out` unless
    /// [`extra`](Self::extra) names another) is written there.
    pub fn submit_async_env(
        &self,
        unit: &str,
        inner: &[String],
        env: &[(String, String)],
    ) -> Result<Box<dyn RemoteJob>> {
        if inner.is_empty() {
            return Err(TrainError::other("slurm submit_async: empty inner command"));
        }
        let sbatch_args = self.sbatch_args(env)?;
        let export = Self::export_names(env)?;
        let (start_dir, from_extra) = self.chdir_for(env)?;
        let script = SlurmJob::build_sbatch_script(unit, self, inner, &export);
        // Truncate to whole seconds: some filesystems store mtimes that
        // coarsely, and the job's first write must not compare as older.
        let submitted_at = {
            let now = std::time::SystemTime::now();
            let secs = now
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            std::time::UNIX_EPOCH + Duration::from_secs(secs)
        };
        use std::io::Write;
        let mut child = Command::new("sbatch")
            .args(&sbatch_args)
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| TrainError::other(format!("sbatch spawn failed: {e}")))?;
        if let Some(ref mut stdin) = child.stdin {
            stdin
                .write_all(script.as_bytes())
                .map_err(|e| TrainError::other(format!("sbatch stdin write failed: {e}")))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| TrainError::other(format!("sbatch wait failed: {e}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(TrainError::other(format!(
                "sbatch failed (exit {}): {}",
                output.status.code().unwrap_or(-1),
                stderr.trim()
            )));
        }
        // --parsable output is "<job_id>" or "<job_id>;<cluster>".
        let raw = String::from_utf8_lossy(&output.stdout);
        let job_id = raw
            .trim()
            .split(';')
            .next()
            .unwrap_or(raw.trim())
            .to_string();
        if job_id.is_empty() {
            return Err(TrainError::other("sbatch --parsable returned empty job ID"));
        }
        // sbatch resolves a relative --output against the directory the job
        // starts in: the one given on its command line, or a --chdir of extra
        // against the directory sbatch was run from (pinned now, so a later
        // chdir by the caller can't break streaming).
        let submit_dir = if from_extra {
            std::env::current_dir().map_err(|e| TrainError::Io {
                path: PathBuf::from("."),
                source: e,
            })?
        } else {
            start_dir
        };
        let log_path = SlurmJob::resolve_log_path(self, unit, &job_id, &submit_dir);
        Ok(Box::new(SlurmJob {
            job_id,
            log_path,
            submitted_at,
        }))
    }
}
