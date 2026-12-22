// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The editor's out-of-process tools: `<cli> plan check`, `<cli> catalog
//! export` and `blut-dsl` (docs/GUI.md §1, §3).
//!
//! A buffer is handed to a tool as a private scratch file in the state dir,
//! never in the workspace: created new (mode 0600, in a 0700 directory),
//! and removed when its [`Scratch`] is dropped, whatever the tool did. Each
//! argument is one argv element and nothing runs through a shell.
//!
//! A tool runs within [`Limits`]: one that does not finish within its time,
//! or prints more than its limit on stdout or stderr, is killed, and its
//! output is never read past the limit. `blut-dsl`, which evaluates a script
//! from the workspace, also runs with its address space capped
//! (`RLIMIT_AS`, by the engine's rlimit containment rung).

use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::http::StatusCode;
use tokio::io::{AsyncRead, AsyncReadExt as _};

use crate::gui::ApiError;
use crate::gui::types::MAX_FILE_BYTES;

/// What a tool may take.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// How long it may run.
    pub timeout: Duration,
    /// The most bytes read from its stdout.
    pub stdout: usize,
    /// The status of the refusal when it prints more on stdout.
    pub stdout_over: StatusCode,
    /// The most bytes read from its stderr; more is a 502.
    pub stderr: usize,
    /// Its address space (`RLIMIT_AS`), in bytes, on Unix. `None` leaves
    /// what it inherits.
    pub address_space: Option<u64>,
}

/// `<cli> plan check` and `<cli> catalog export`: a verdict, and a catalog
/// of every registered stage. The CLI is configured, not sent; more output
/// than this is a fault (502).
pub const CLI: Limits = Limits {
    timeout: Duration::from_secs(60),
    stdout: 8 * 1024 * 1024,
    stdout_over: StatusCode::BAD_GATEWAY,
    stderr: 1024 * 1024,
    address_space: None,
};

/// `blut-dsl` on a workspace script. It prints the plan as its canonical
/// text, which the editor renders only up to [`MAX_FILE_BYTES`], so a plan
/// printed past that is refused (413). Its Starlark heap is capped at 256
/// MiB by `blut-dsl` itself; the address space cap bounds the rest.
pub const DSL: Limits = Limits {
    timeout: Duration::from_secs(30),
    stdout: MAX_FILE_BYTES,
    stdout_over: StatusCode::PAYLOAD_TOO_LARGE,
    stderr: 1024 * 1024,
    address_space: Some(1024 * 1024 * 1024),
};

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A private file holding bytes for a tool, removed on drop.
#[derive(Debug)]
pub struct Scratch(PathBuf);

impl Scratch {
    /// Write `bytes` to a new file `<state_dir>/scratch/<purpose>-….<ext>`.
    pub fn write(
        state_dir: &Path,
        purpose: &str,
        ext: &str,
        bytes: &[u8],
    ) -> std::io::Result<Self> {
        let dir = state_dir.join("scratch");
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        let mut salt = [0u8; 8];
        getrandom::getrandom(&mut salt).map_err(std::io::Error::other)?;
        let path = dir.join(format!(
            "{purpose}-{}-{}-{}.{ext}",
            std::process::id(),
            SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed),
            faster_hex::hex_string(&salt),
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let scratch = Self(path);
        let mut file = options.open(&scratch.0)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(scratch)
    }

    /// The file.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What a tool did.
#[derive(Debug)]
pub struct Ran {
    /// The exit code; `None` when a signal ended it.
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

impl Ran {
    pub fn success(&self) -> bool {
        self.code == Some(0)
    }
}

/// Why collecting a tool's output stopped.
enum Stop {
    Io(std::io::Error),
    /// It printed more than `limit` bytes on `stream`, which is refused
    /// with `status`.
    Over {
        stream: &'static str,
        limit: usize,
        status: StatusCode,
    },
}

/// All of `stream`, read through a limit: at most `limit + 1` bytes are
/// read, and more than `limit` is [`Stop::Over`] with `status`.
async fn read_capped(
    stream: impl AsyncRead + Unpin,
    limit: usize,
    name: &'static str,
    status: StatusCode,
) -> Result<Vec<u8>, Stop> {
    let mut bytes = Vec::new();
    stream
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(Stop::Io)?;
    if bytes.len() > limit {
        return Err(Stop::Over {
            stream: name,
            limit,
            status,
        });
    }
    Ok(bytes)
}

/// The command for `program`, with `RLIMIT_AS` at `address_space` when one
/// is given (Unix). The cap is set in the child before exec by the engine's
/// rlimit rung, given no arguments, environment or working directory of its
/// own (`.` keeps this process's), so the command is otherwise
/// `Command::new(program)`.
fn command(
    program: &Path,
    address_space: Option<u64>,
) -> Result<tokio::process::Command, ApiError> {
    #[cfg(unix)]
    if let Some(max) = address_space {
        use blut::containment::Containment as _;
        let mut caps = blut::containment::CapSpec::new();
        caps.mem_max = Some(max);
        return blut::containment::rlimit::RlimitAddressSpace
            .wrap_command(program, &[], Path::new("."), &[], "blut-web-tool", &caps)
            .map(|wrapped| wrapped.command)
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("could not cap {}'s memory: {e}", program.display()),
                )
            });
    }
    #[cfg(not(unix))]
    let _ = address_space;
    Ok(tokio::process::Command::new(program))
}

/// Run `program` with `args`, stdin empty, and collect its output within
/// `limits`. A program that cannot be started is a 502. One that overruns
/// its time is killed and is a 504; one that prints more than its limit on
/// stdout or stderr is killed as soon as it does, and is
/// `limits.stdout_over` or 502.
pub async fn run(program: &Path, args: &[OsString], limits: &Limits) -> Result<Ran, ApiError> {
    let mut cmd = command(program, limits.address_space)?;
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("could not start {}: {e}", program.display()),
        )
    })?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        unreachable!("both streams are piped");
    };
    let collected = tokio::time::timeout(limits.timeout, async {
        let (stdout, stderr) = tokio::try_join!(
            read_capped(stdout, limits.stdout, "stdout", limits.stdout_over),
            read_capped(stderr, limits.stderr, "stderr", StatusCode::BAD_GATEWAY),
        )?;
        let status = child.wait().await.map_err(Stop::Io)?;
        Ok::<_, Stop>((status, stdout, stderr))
    })
    .await;
    let stop = match collected {
        Ok(Ok((status, stdout, stderr))) => {
            return Ok(Ran {
                code: status.code(),
                stdout,
                stderr: String::from_utf8_lossy(&stderr).into_owned(),
            });
        }
        Ok(Err(stop)) => Some(stop),
        Err(_) => None,
    };
    // Stop it now, and reap it, rather than leave it to the drop.
    let _ = child.kill().await;
    let program = program.display();
    Err(match stop {
        None => ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            format!(
                "{program} did not finish within {} s and was stopped",
                limits.timeout.as_secs()
            ),
        ),
        Some(Stop::Over {
            stream,
            limit,
            status,
        }) => ApiError::new(
            status,
            format!("{program} printed more than {limit} bytes on {stream} and was stopped"),
        ),
        Some(Stop::Io(e)) => {
            ApiError::new(StatusCode::BAD_GATEWAY, format!("{program} failed: {e}"))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scratch_file_is_private_and_goes_away() {
        let td = tempfile::tempdir().unwrap();
        let path = {
            let s = Scratch::write(td.path(), "check", "json", b"{}").unwrap();
            assert_eq!(std::fs::read(s.path()).unwrap(), b"{}");
            assert!(s.path().starts_with(td.path().join("scratch")));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode(s.path()), 0o600);
                assert_eq!(mode(&td.path().join("scratch")), 0o700);
            }
            let other = Scratch::write(td.path(), "check", "json", b"[]").unwrap();
            assert_ne!(other.path(), s.path(), "two buffers, two files");
            s.path().to_path_buf()
        };
        assert!(!path.exists());
    }

    /// [`CLI`]'s limits with `timeout`.
    fn within(timeout: Duration) -> Limits {
        Limits { timeout, ..CLI }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_tool_is_run_without_a_shell_and_stopped_when_late() {
        let out = run(
            Path::new("/bin/sh"),
            &[
                "-c".into(),
                "printf '%s' \"$0\"; echo oops >&2; exit 3".into(),
                "a b;c".into(),
            ],
            &within(Duration::from_secs(10)),
        )
        .await
        .unwrap();
        assert_eq!(out.code, Some(3));
        assert_eq!(out.stdout, b"a b;c");
        assert_eq!(out.stderr, "oops\n");
        assert!(!out.success());

        let late = run(
            Path::new("/bin/sh"),
            &["-c".into(), "sleep 30".into()],
            &within(Duration::from_millis(200)),
        )
        .await
        .unwrap_err();
        assert_eq!(late.status, StatusCode::GATEWAY_TIMEOUT);

        let missing = run(
            Path::new("/nonexistent/blut"),
            &[],
            &within(Duration::from_secs(1)),
        )
        .await
        .unwrap_err();
        assert_eq!(missing.status, StatusCode::BAD_GATEWAY);
    }

    /// A tool that floods a stream is read only to its limit, refused, and
    /// killed: it ignores SIGPIPE, records its pid, and would sleep for a
    /// minute after the flood if it were left running.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_tool_that_prints_past_its_limit_is_refused_and_killed() {
        let td = tempfile::tempdir().unwrap();
        let limits = Limits {
            stdout: 1000,
            stdout_over: StatusCode::PAYLOAD_TOO_LARGE,
            stderr: 500,
            ..within(Duration::from_secs(20))
        };
        for (stream, redirect, status) in [
            ("stdout", "", StatusCode::PAYLOAD_TOO_LARGE),
            ("stderr", " >&2", StatusCode::BAD_GATEWAY),
        ] {
            let pid_file = td.path().join(stream);
            let script = format!(
                "echo $$ > '{}'; trap '' PIPE; head -c 10000000 /dev/zero{redirect}; exec sleep 60",
                pid_file.display()
            );
            let started = std::time::Instant::now();
            let why = run(Path::new("/bin/sh"), &["-c".into(), script.into()], &limits)
                .await
                .unwrap_err();
            assert_eq!(why.status, status, "{stream}: {}", why.message);
            assert!(why.message.contains(stream), "{}", why.message);
            assert!(started.elapsed() < Duration::from_secs(10), "{stream}");
            let pid = std::fs::read_to_string(&pid_file).unwrap();
            assert!(
                !Path::new("/proc").join(pid.trim()).exists(),
                "{stream}: the tool is still running"
            );
        }

        // Output up to the limit is all there.
        let exact = run(
            Path::new("/bin/sh"),
            &[
                "-c".into(),
                "head -c 1000 /dev/zero; head -c 500 /dev/zero >&2".into(),
            ],
            &limits,
        )
        .await
        .unwrap();
        assert_eq!((exact.stdout.len(), exact.stderr.len()), (1000, 500));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_dsl_runs_with_its_address_space_capped() {
        let ulimit = |limits: Limits| async move {
            let out = run(
                Path::new("/bin/sh"),
                &["-c".into(), "ulimit -v".into()],
                &limits,
            )
            .await
            .unwrap();
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        };
        // `ulimit -v` is in KiB.
        let cap = DSL.address_space.unwrap();
        assert_eq!(ulimit(DSL).await, (cap / 1024).to_string());
        let small = Limits {
            address_space: Some(256 * 1024 * 1024),
            ..DSL
        };
        assert_eq!(ulimit(small).await, "262144");
        assert_eq!(CLI.address_space, None);
    }
}
