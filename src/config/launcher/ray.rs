// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Ray launcher and the Ray jobs it submits.

use super::*;

/// Run work as a Ray job via `ray job submit` — the cluster head node places it.
/// `address` targets the head (else `RAY_ADDRESS` from the env). Same
/// shared-filesystem / cache-locality contract as [`SlurmLauncher`].
#[derive(Clone, Debug, Default)]
pub struct RayLauncher {
    /// `--address` of the Ray head (e.g. `"http://127.0.0.1:8265"`).
    pub address: Option<String>,
    /// `--runtime-env-json` (deps / env for the job).
    pub runtime_env: Option<String>,
    /// GPUs the entrypoint reserves — emitted as `--entrypoint-num-gpus` so the
    /// Ray scheduler places the job on a node with that many GPUs (ADR 0087
    /// distributed tail; mirrors [`SlurmLauncher::gpus`]). `None` ⇒ no flag, so
    /// the submitted command is byte-identical to the pre-ADR path.
    pub num_gpus: Option<u32>,
    /// Verbatim passthrough flags appended before the `--` separator.
    pub extra: Vec<String>,
}

/// The runtime-environment fields whose entries name what Ray zips and
/// uploads from the submitting host (a directory, a module, a jar).
const RAY_UPLOAD_FIELDS: &[&str] = &["working_dir", "py_modules", "java_jars"];

/// Check and parse a Ray runtime environment (`BLUT_RAY_RUNTIME_ENV`, given
/// to `ray job submit --runtime-env-json`): a JSON object whose upload
/// fields (`working_dir`, each `py_modules` and `java_jars` entry) are
/// absolute paths or remote URIs (`scheme://…`). Ray resolves a relative
/// one against the working directory of the `ray` process that submits the
/// job, which the stage chose and the launch judge never saw, and uploads
/// what it names to the cluster (docs/EXPORT_BOUNDARY.md §4.4). The parsed
/// object is what the launch judge judges, every leaf of it (`Cluster`):
/// an upload path is a read that must be Open, an `env_vars` value text
/// that must be. `Err` for anything else; nothing is submitted.
pub fn check_ray_runtime_env(text: &str) -> Result<serde_json::Value> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        TrainError::other(format!(
            "BLUT_RAY_RUNTIME_ENV is not JSON ({e}); fix or unset it. Nothing was submitted"
        ))
    })?;
    let Some(object) = value.as_object() else {
        return Err(TrainError::other(
            "BLUT_RAY_RUNTIME_ENV must be a JSON object (Ray's runtime_env). Nothing was \
             submitted",
        ));
    };
    for field in RAY_UPLOAD_FIELDS {
        let entries: Vec<&serde_json::Value> = match object.get(*field) {
            None | Some(serde_json::Value::Null) => continue,
            Some(serde_json::Value::Array(entries)) => entries.iter().collect(),
            Some(entry) => vec![entry],
        };
        for entry in entries {
            let Some(text) = entry.as_str() else {
                return Err(TrainError::other(format!(
                    "BLUT_RAY_RUNTIME_ENV {field}: {entry} is not a path or a URI. Nothing \
                     was submitted"
                )));
            };
            let absolute = std::path::Path::new(text).is_absolute();
            if !absolute && !text.contains("://") {
                return Err(TrainError::other(format!(
                    "BLUT_RAY_RUNTIME_ENV {field} {text:?} is relative: Ray would upload what \
                     it names from whatever folder the stage submits from, which the launch \
                     was not judged with. Give an absolute path or a URI. Nothing was \
                     submitted"
                )));
            }
        }
    }
    Ok(value)
}

impl RayLauncher {
    /// [`check_ray_runtime_env`] of [`runtime_env`](Self::runtime_env), when
    /// one is set.
    pub(super) fn check_runtime_env(&self) -> Result<()> {
        match &self.runtime_env {
            Some(text) => check_ray_runtime_env(text).map(|_| ()),
            None => Ok(()),
        }
    }

    /// `ray job submit` arguments, shared by the blocking [`Launcher::wrap`]
    /// path and [`RayLauncher::submit_async`] so the two cannot drift: the
    /// async path used to omit `--entrypoint-num-gpus`, so a job submitted
    /// through it reserved no GPU and could be placed on a CPU-only node.
    pub(super) fn job_submit_args(
        &self,
        unit: &str,
        inner: &[String],
        no_wait: bool,
    ) -> Vec<String> {
        let mut args = vec!["job".to_string(), "submit".to_string()];
        if no_wait {
            args.push("--no-wait".to_string());
        }
        args.push(format!("--submission-id={unit}"));
        if let Some(a) = &self.address {
            args.push(format!("--address={a}"));
        }
        if let Some(re) = &self.runtime_env {
            args.push("--runtime-env-json".to_string());
            args.push(re.clone());
        }
        // ADR 0087: a GPU-bearing unit reserves `count` GPUs on the placed node.
        if let Some(g) = self.num_gpus {
            args.push(format!("--entrypoint-num-gpus={g}"));
        }
        args.extend(self.extra.iter().filter(|x| *x != "--").cloned());
        args.push("--".to_string());
        args.extend(inner.iter().cloned());
        args
    }
}

impl Launcher for RayLauncher {
    fn wrap(&self, unit: &str, inner: &[String]) -> Result<WrappedCommand> {
        if inner.is_empty() {
            return Err(TrainError::other("ray launcher: empty inner command"));
        }
        self.check_runtime_env()?;
        let args = self.job_submit_args(unit, inner, false);
        Ok(WrappedCommand {
            program: "ray".to_string(),
            args,
            env: Vec::new(),
            kind: LauncherKind::Ray,
        })
    }
}

/// A handle to a submitted Ray job, returned by
/// [`RayLauncher::submit_async`]. Supports polling, log streaming, and
/// cancellation via `ray job status` / `ray job stop` / `ray job logs`.
pub struct RayJob {
    /// Ray submission ID (typically the unit name).
    submission_id: String,
    /// Optional `--address` of the Ray head node.
    address: Option<String>,
}

impl RayJob {
    /// Build the optional `--address` flag slice for Ray CLI commands.
    fn address_args(&self) -> Vec<String> {
        match &self.address {
            Some(a) => vec![format!("--address={a}")],
            None => vec![],
        }
    }

    /// Parse `ray job status <id>` output into a [`JobState`].
    ///
    /// The shapes below were CAPTURED from `ray job status` against a live
    /// two-node cluster (Ray 2.x), not inferred. This previously scanned for a
    /// `Status:` line and a bare `SUCCEEDED` token, which Ray does not emit for
    /// a terminal job -- so every poll of a finished job returned
    /// `Unknown("could not parse ray job status")`, and the launcher could
    /// never observe a job succeed or fail. The four real forms are:
    ///
    /// ```text
    /// SUCC cli.py:64 -- Job 'my-id' succeeded
    /// ERR  cli.py:72 -- Job 'my-id' failed
    /// WARN cli.py:82 -- Job 'my-id' was stopped
    /// INFO cli.py:89 -- Status for job 'my-id': RUNNING
    /// ```
    ///
    /// Scanning stops at the `Status message:` line: for a failure that message
    /// embeds the tail of the job's own logs, which can contain anything at all
    /// -- including the word `succeeded`, or a child job's own
    /// `Status for job '...': SUCCEEDED` line.
    pub(super) fn parse_ray_status(output: &str) -> JobState {
        for line in output.lines() {
            if line.contains("Status message:") {
                break;
            }
            // `Status for job '<id>': <STATE>` — the non-terminal form.
            if let Some((_, rest)) = line.split_once("Status for job ")
                && let Some((_, state)) = rest.rsplit_once(": ")
            {
                return match state.trim() {
                    "SUCCEEDED" => JobState::Succeeded,
                    "FAILED" => JobState::Failed("FAILED".to_string()),
                    "RUNNING" | "PENDING" | "WAITING" | "CONSTRUCTOR" => JobState::Running,
                    "STOPPED" | "CANCELLED" => JobState::Cancelled,
                    other => JobState::Unknown(other.to_string()),
                };
            }
            // Terminal prose.
            if !line.contains("Job '") {
                continue;
            }
            if line.contains("' succeeded") {
                return JobState::Succeeded;
            }
            if line.contains("' failed") {
                return JobState::Failed("FAILED".to_string());
            }
            if line.contains("' was stopped") {
                return JobState::Cancelled;
            }
        }
        JobState::Unknown("could not parse ray job status".to_string())
    }
}

impl RemoteJob for RayJob {
    fn id(&self) -> &str {
        &self.submission_id
    }

    fn poll(&self) -> Result<JobState> {
        let mut cmd = Command::new("ray");
        cmd.args(["job", "status", &self.submission_id]);
        cmd.args(self.address_args());
        let output = cmd
            .output()
            .map_err(|e| TrainError::other(format!("ray job status failed: {e}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(TrainError::other(format!(
                "ray job status {} failed (exit {}): {}",
                self.submission_id,
                output.status.code().unwrap_or(-1),
                stderr.trim()
            )));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(Self::parse_ray_status(&stdout))
    }

    fn stream(&self, sink: &dyn Fn(&str)) -> Result<()> {
        let mut cmd = Command::new("ray");
        cmd.args(["job", "logs", &self.submission_id, "--follow"]);
        cmd.args(self.address_args());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| TrainError::other(format!("ray job logs failed: {e}")))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| TrainError::other("ray job logs: could not capture stdout"))?;
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            let line =
                line.map_err(|e| TrainError::other(format!("ray job logs read error: {e}")))?;
            sink(&line);
        }
        // After the log stream ends, check exit code.
        let status = child
            .wait()
            .map_err(|e| TrainError::other(format!("ray job logs wait failed: {e}")))?;
        if !status.success() {
            let code = match status.code() {
                Some(c) => c.to_string(),
                None => "signal".to_string(),
            };
            return Err(TrainError::other(format!(
                "ray job logs {} exited with {code}",
                self.submission_id,
            )));
        }
        Ok(())
    }

    fn cancel(&self) -> Result<()> {
        let mut cmd = Command::new("ray");
        cmd.args(["job", "stop", &self.submission_id]);
        cmd.args(self.address_args());
        let output = cmd
            .output()
            .map_err(|e| TrainError::other(format!("ray job stop failed: {e}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(TrainError::other(format!(
                "ray job stop {} failed (exit {}): {}",
                self.submission_id,
                output.status.code().unwrap_or(-1),
                stderr.trim()
            )));
        }
        Ok(())
    }
}

impl RayLauncher {
    /// Submit a Ray job asynchronously via `ray job submit --no-wait`. Returns
    /// a [`RayJob`] handle for polling, log streaming, and cancellation.
    pub fn submit_async(&self, unit: &str, inner: &[String]) -> Result<Box<dyn RemoteJob>> {
        if inner.is_empty() {
            return Err(TrainError::other("ray submit_async: empty inner command"));
        }
        self.check_runtime_env()?;
        let args = self.job_submit_args(unit, inner, true);
        let output = Command::new("ray")
            .args(&args)
            .output()
            .map_err(|e| TrainError::other(format!("ray job submit failed: {e}")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(TrainError::other(format!(
                "ray job submit failed (exit {}): {}",
                output.status.code().unwrap_or(-1),
                stderr.trim()
            )));
        }
        Ok(Box::new(RayJob {
            submission_id: unit.to_string(),
            address: self.address.clone(),
        }))
    }
}
