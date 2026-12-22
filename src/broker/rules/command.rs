// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running a probe or site command with a timeout and reading its output.

use super::{Reading, clip, fmt_duration};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

// ── commands ───────────────────────────────────────────────────────────

/// Run `cmd` with stdin closed and return its stdout. `Err` is the reading
/// to report instead: missing when the program does not exist; an error
/// when it cannot start, exits non-zero, is still running after `timeout`
/// (it is then killed), or its output stays open after it exits.
pub(crate) fn run_for_stdout(
    cmd: &mut Command,
    timeout: Duration,
) -> std::result::Result<String, Reading> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Reading::missing(format!("{program}: not found")));
        }
        Err(e) => return Err(Reading::error(format!("{program}: {e}"))),
    };
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());
    let deadline = Instant::now() + timeout;
    let mut step = Duration::from_millis(2);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reading::error(format!(
                    "{program}: timed out after {}",
                    fmt_duration(timeout)
                )));
            }
            Ok(None) => {
                std::thread::sleep(step.min(deadline.saturating_duration_since(Instant::now())));
                step = (step * 2).min(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reading::error(format!("{program}: {e}")));
            }
        }
    };
    if !status.success() {
        let stderr = stderr
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default();
        let stderr = String::from_utf8_lossy(&stderr);
        let tail = match stderr.lines().map(str::trim).find(|l| !l.is_empty()) {
            Some(line) => format!(": {}", clip(line, 160)),
            None => String::new(),
        };
        return Err(Reading::error(format!("{program}: {status}{tail}")));
    }
    let grace = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(100));
    match stdout.recv_timeout(grace) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(_) => Err(Reading::error(format!(
            "{program}: its output stayed open after it exited"
        ))),
    }
}

/// Read a pipe to its end on a helper thread; the bytes arrive on the
/// channel. A pipe a grandchild keeps open never arrives, and the caller
/// stops waiting at its deadline.
fn drain(pipe: Option<impl std::io::Read + Send + 'static>) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    match pipe {
        Some(mut pipe) => {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                let _ = pipe.read_to_end(&mut bytes);
                let _ = tx.send(bytes);
            });
        }
        None => {
            let _ = tx.send(Vec::new());
        }
    }
    rx
}

/// A `command` metric: the number `argv` prints.
pub(super) fn read_command(argv: &[String], timeout: Duration) -> Reading {
    let Some((program, args)) = argv.split_first() else {
        return Reading::error("command metric has an empty argv");
    };
    let mut cmd = Command::new(program);
    cmd.args(args);
    match run_for_stdout(&mut cmd, timeout) {
        Ok(out) => {
            let out = out.trim();
            match out.parse::<f64>() {
                Ok(v) if v.is_finite() => Reading::Value(v),
                _ => Reading::error(format!(
                    "{program}: printed `{}`, not a number",
                    clip(out, 80)
                )),
            }
        }
        Err(reading) => reading,
    }
}
