// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running `blut host presence …` for the Computer page: one argv, no
//! shell, stdin empty, within a time and an output limit. A CLI that runs
//! too long or prints too much is killed, and its output is never read past
//! the limit. Its stderr goes to local tracing only, never to a client.

use std::ffi::OsString;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt as _};

/// How long a presence command may take. `show` reads the host's sensors
/// once; `set` and `clear` write one file.
pub const TIMEOUT: Duration = Duration::from_secs(20);

/// The most bytes read from its stdout: far more than a host with
/// [`super::view::MAX_JOBS`] GPU jobs prints.
pub const STDOUT_LIMIT: usize = 1024 * 1024;

/// The most bytes read from its stderr.
pub const STDERR_LIMIT: usize = 1024 * 1024;

/// The most bytes of stderr kept for the local log: its end.
const STDERR_KEPT: usize = 4096;

/// What the CLI did.
#[derive(Debug)]
pub struct Ran {
    /// The exit code; `None` when a signal ended it.
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
}

/// Why the CLI's answer could not be had. The texts are fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failed {
    /// It could not be started.
    Start,
    /// It did not finish in time and was killed.
    Timeout,
    /// It printed more than its limit and was killed.
    TooMuch,
    /// Reading its output failed.
    Io,
}

impl Failed {
    pub fn text(self) -> &'static str {
        self.template().as_str()
    }

    /// The fixed text an answer carries for it.
    pub fn template(self) -> blut_types::cloud::Template {
        match self {
            Failed::Start => blut_types::template!("the CLI could not be started"),
            Failed::Timeout => {
                blut_types::template!("the CLI did not answer in time and was stopped")
            }
            Failed::TooMuch => {
                blut_types::template!("the CLI printed more than blut-web reads and was stopped")
            }
            Failed::Io => blut_types::template!("the CLI's output could not be read"),
        }
    }
}

async fn read_capped(stream: impl AsyncRead + Unpin, limit: usize) -> Result<Vec<u8>, Failed> {
    let mut bytes = Vec::new();
    stream
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| Failed::Io)?;
    if bytes.len() > limit {
        return Err(Failed::TooMuch);
    }
    Ok(bytes)
}

/// Run `cmd` (a program, its directory and environment) with `args`,
/// within `timeout` ([`TIMEOUT`] unless a test shortens it).
pub async fn run(
    cmd: std::process::Command,
    args: &[OsString],
    timeout: Duration,
) -> Result<Ran, Failed> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    let mut cmd = tokio::process::Command::from(cmd);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| {
        tracing::warn!(target: "blut_web::host", "could not start {program}: {e}");
        Failed::Start
    })?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        return Err(Failed::Io);
    };
    let collected = tokio::time::timeout(timeout, async {
        let (stdout, stderr) = tokio::try_join!(
            read_capped(stdout, STDOUT_LIMIT),
            read_capped(stderr, STDERR_LIMIT),
        )?;
        let status = child.wait().await.map_err(|_| Failed::Io)?;
        Ok::<_, Failed>((status, stdout, stderr))
    })
    .await;
    match collected {
        Ok(Ok((status, stdout, stderr))) => {
            if !status.success() {
                let start = stderr.len().saturating_sub(STDERR_KEPT);
                tracing::warn!(
                    target: "blut_web::host",
                    "{program} {:?} exited with {status}: {}",
                    args,
                    String::from_utf8_lossy(&stderr[start..]).trim()
                );
            }
            Ok(Ran {
                code: status.code(),
                stdout,
            })
        }
        Ok(Err(failed)) => {
            let _ = child.kill().await;
            Err(failed)
        }
        Err(_) => {
            let _ = child.kill().await;
            Err(Failed::Timeout)
        }
    }
}
