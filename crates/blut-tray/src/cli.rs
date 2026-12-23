// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Running the `blut` CLI, bounded in time and in output.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::text::clean;

/// The most stdout a command may print: `presence show --json` prints a few
/// kilobytes.
pub const MAX_STDOUT: usize = 1 << 20;

/// The most stderr kept for the error message.
pub const MAX_STDERR: usize = 16 << 10;

/// Something that runs a `blut` command line and returns its stdout.
pub trait Cli {
    /// Run `blut ARGS…`. `Ok` is its stdout when it exits 0; `Err` says why
    /// not, in one line.
    fn run(&self, args: &[String]) -> Result<String, String>;
}

/// The real CLI: a program run with a deadline, its output capped.
#[derive(Clone, Debug)]
pub struct ProcessCli {
    pub program: PathBuf,
    pub timeout: Duration,
}

impl ProcessCli {
    pub fn new(program: impl Into<PathBuf>, timeout: Duration) -> Self {
        ProcessCli {
            program: program.into(),
            timeout,
        }
    }
}

/// Read at most `cap` bytes of `r` (and one more, to tell a full read from
/// an overflowing one) on a thread, and send what was read.
fn read_capped<R: Read + Send + 'static>(r: R, cap: usize) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = r.take(cap as u64 + 1).read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

impl Cli for ProcessCli {
    fn run(&self, args: &[String]) -> Result<String, String> {
        let name = self.program.display().to_string();
        // `blut host presence set present`: the words before the first flag.
        let words: Vec<&str> = args
            .iter()
            .map(String::as_str)
            .take_while(|a| !a.starts_with('-'))
            .collect();
        let what = format!("`{}`", clean(&format!("{name} {}", words.join(" ")), 120));
        let mut cmd = Command::new(&self.program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // ETXTBSY: a program just written (an update in progress) is busy
        // for a moment; try a few times before calling it a failure.
        let mut tries = 0;
        let mut child = loop {
            match cmd.spawn() {
                Ok(child) => break child,
                Err(e) if e.raw_os_error() == Some(26) && tries < 10 => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => return Err(format!("cannot run {name}: {e}")),
            }
        };
        let out = child.stdout.take().map(|s| read_capped(s, MAX_STDOUT));
        let err = child.stderr.take().map(|s| read_capped(s, MAX_STDERR));
        let deadline = Instant::now() + self.timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{what} took longer than {}s and was stopped",
                        self.timeout.as_secs()
                    ));
                }
                Err(e) => return Err(format!("waiting for {what}: {e}")),
            }
        };
        // The pipes close when the program exits, unless something it started
        // still holds them: then give up on its output rather than wait.
        let collect = |rx: Option<mpsc::Receiver<Vec<u8>>>| {
            rx.and_then(|rx| rx.recv_timeout(Duration::from_secs(2)).ok())
        };
        let stdout = collect(out).ok_or_else(|| format!("{what} left its output open"))?;
        let stderr = collect(err).unwrap_or_default();
        // First: a reader that hit its cap closed the pipe, so the program
        // may have died of it.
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
}
