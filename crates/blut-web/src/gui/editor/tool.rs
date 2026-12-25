// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The editor's out-of-process tools: `<cli> plan check`, `<cli> catalog
//! export` and `blut-dsl` (docs/GUI.md §1, §3).
//!
//! A buffer is handed to a tool as a private scratch file in the state dir,
//! never in the workspace: created new (mode 0600, in a 0700 directory),
//! and removed when its [`Scratch`] is dropped, whatever the tool did. Each
//! argument is one argv element and nothing runs through a shell. A tool
//! starts through the GUI's [`Launcher`](crate::program::Launcher), as a
//! run does (docs/GUI.md §2 item 8): only the path resolved at start-up, in
//! the launcher's directory (where blut-web was started, unless that is in
//! the workspace) and with its environment; a `blut-dsl` that was not found
//! then is refused, never looked up by name later.
//!
//! A tool runs within [`Limits`]: one that does not finish within its time,
//! or prints more than its limit on stdout or stderr, is killed, and its
//! output is never read past the limit. Of its stderr, which is only ever
//! shown, at most [`STDERR_KEPT`] bytes are kept: its start and its end. Each
//! runs with its address space capped (`RLIMIT_AS`, by the engine's rlimit
//! containment rung), since each parses text the client sent or a script
//! from the workspace. A tool runs only in a [`Slot`] of the editor's
//! `tools` slots, so no more than a few run at once.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::http::StatusCode;
use tokio::io::{AsyncRead, AsyncReadExt as _};

use super::slots::Slot;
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
    /// The most bytes read from its stderr; more is a 502. Only
    /// [`STDERR_KEPT`] bytes of it are kept.
    pub stderr: usize,
    /// Its address space (`RLIMIT_AS`), in bytes, on Unix. `None` leaves
    /// what it inherits.
    pub address_space: Option<u64>,
}

/// The most bytes of a tool's stderr kept, half from its start and half
/// from its end, with a line between saying how much was left out. Stderr is
/// only shown, so a long one is cut, not refused: the real CLI repeats the
/// text it refuses on stderr, escaped as Rust's `Debug` writes it, up to 6
/// times its length (12,582,425 bytes for a buffer of [`MAX_FILE_BYTES`]
/// of U+007F).
pub const STDERR_KEPT: usize = 64 * 1024;

/// The most bytes of stderr read from any tool: enough for the CLI to
/// repeat a buffer of [`MAX_FILE_BYTES`] many times over, and little enough
/// to drain in a moment.
const STDERR_READ: usize = 64 * 1024 * 1024;

/// The address space a tool gets: room for the CLI checking a buffer of
/// [`MAX_FILE_BYTES`] (287 MiB at its peak for one of deeply nested args,
/// with [`CAPPED_ENV`]) and for `blut-dsl`'s 256 MiB Starlark heap.
const ADDRESS_SPACE: u64 = 1024 * 1024 * 1024;

/// The environment a tool with an address space cap gets. `RLIMIT_AS` counts
/// address space reserved and never used: glibc reserves 64 MiB for each
/// malloc arena, up to eight per core, and tokio starts a worker (with its
/// stack) per core. The CLI reserved about 2 GiB on a 32-core machine, 14
/// MiB of it resident, so a cap that fits one machine would refuse it on a
/// bigger one. These keep its reservations small whatever the core count.
const CAPPED_ENV: &[(&str, &str)] = &[("MALLOC_ARENA_MAX", "2"), ("TOKIO_WORKER_THREADS", "2")];

/// How many times its length a buffer can grow when a refusal quotes it.
/// serde quotes a string it did not expect escaped as Rust's `Debug` writes
/// it, and the verdict escapes that again as JSON. The one byte of U+007F,
/// which JSON lets a string hold raw, becomes `\u{7f}` and then `\\u{7f}`:
/// 7 bytes. No byte grows more: every other one-byte character JSON allows
/// raw is printable (a quote or a backslash takes two bytes in the buffer
/// and four in the verdict), a control character takes at least two bytes in
/// the buffer, and a character of two, three or four bytes becomes at most
/// `\u{7ff}`, `\u{ffff}` or `\u{10ffff}`: 8, 9 or 11 bytes with the JSON
/// escape.
pub const QUOTE_GROWTH: usize = 7;

/// `<cli> plan check` and `<cli> catalog export`: a verdict, and a catalog
/// of every registered stage. The CLI is configured, not sent; more output
/// than this is a fault (502). A refusal quotes the buffer back, up to
/// [`QUOTE_GROWTH`] times its length: a buffer of [`MAX_FILE_BYTES`] of
/// U+007F gave a verdict of 14,679,612 bytes, which the limit keeps with 1
/// MiB to spare for the rest of the verdict. `plan check` parses the
/// client's buffer, so its address space is capped too.
pub const CLI: Limits = Limits {
    timeout: Duration::from_secs(60),
    stdout: QUOTE_GROWTH * MAX_FILE_BYTES + 1024 * 1024,
    stdout_over: StatusCode::BAD_GATEWAY,
    stderr: STDERR_READ,
    address_space: Some(ADDRESS_SPACE),
};

/// `blut-dsl` on a workspace script. It prints the plan as its canonical
/// text, which the editor renders only up to [`MAX_FILE_BYTES`], so a plan
/// printed past that is refused (413). Its Starlark heap is capped at 256
/// MiB by `blut-dsl` itself; the address space cap bounds the rest.
pub const DSL: Limits = Limits {
    timeout: Duration::from_secs(30),
    stdout: MAX_FILE_BYTES,
    stdout_over: StatusCode::PAYLOAD_TOO_LARGE,
    stderr: STDERR_READ,
    address_space: Some(ADDRESS_SPACE),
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
    /// Its stderr, cut to [`STDERR_KEPT`] bytes.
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

/// `stream` read to its end through a limit, keeping at most `kept` bytes
/// of it: its first and last `kept / 2`, with a line between saying how many
/// were left out. More than `limit` bytes is [`Stop::Over`] (502).
async fn read_kept(
    mut stream: impl AsyncRead + Unpin,
    limit: usize,
    kept: usize,
    name: &'static str,
) -> Result<String, Stop> {
    let half = kept / 2;
    let mut head = Vec::with_capacity(half.min(8192));
    let mut tail = VecDeque::new();
    let mut total = 0usize;
    let mut chunk = vec![0u8; 16 * 1024];
    loop {
        let n = stream.read(&mut chunk).await.map_err(Stop::Io)?;
        if n == 0 {
            break;
        }
        total += n;
        if total > limit {
            return Err(Stop::Over {
                stream: name,
                limit,
                status: StatusCode::BAD_GATEWAY,
            });
        }
        let read = &chunk[..n];
        let to_head = read.len().min(half - head.len());
        head.extend_from_slice(&read[..to_head]);
        tail.extend(&read[to_head..]);
        let excess = tail.len().saturating_sub(kept - half);
        tail.drain(..excess);
    }
    let left_out = total - head.len() - tail.len();
    let mut text = String::from_utf8_lossy(&head).into_owned();
    if left_out > 0 {
        text.push_str(&format!(
            "\n[... {left_out} bytes of {name} left out ...]\n"
        ));
    }
    text.push_str(&String::from_utf8_lossy(tail.make_contiguous()));
    Ok(text)
}

/// The command for `program` as `launcher` builds it: only an absolute path
/// (one resolved at start-up), anything else refused with 502, in the
/// launcher's directory and with its environment. Then [`capped`].
fn command(
    launcher: &crate::program::Launcher,
    program: &Path,
    address_space: Option<u64>,
) -> Result<tokio::process::Command, ApiError> {
    let base = launcher.command(program).map_err(|e| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("could not start {}: {e}", program.display()),
        )
    })?;
    capped(base, address_space)
}

/// `base` (a program, its working directory and its environment, no
/// arguments), with `RLIMIT_AS` at `address_space` when one is given (Unix),
/// and then [`CAPPED_ENV`] in its environment. The cap is set in the child
/// before exec by the engine's rlimit rung, given no arguments and `base`'s
/// working directory (`.`, this process's, when it has none). The rung
/// builds a new command for `base`'s program, so every variable `base` sets
/// or removes is set or removed on that one too.
fn capped(
    base: std::process::Command,
    address_space: Option<u64>,
) -> Result<tokio::process::Command, ApiError> {
    #[cfg(unix)]
    if let Some(max) = address_space {
        use blut::containment::Containment as _;
        let program = Path::new(base.get_program());
        let dir = base.get_current_dir().unwrap_or(Path::new("."));
        let mut caps = blut::containment::CapSpec::new();
        caps.mem_max = Some(max);
        let env: Vec<(String, String)> = CAPPED_ENV
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let mut cmd = blut::containment::rlimit::RlimitAddressSpace
            .wrap_command(program, &[], dir, &env, "blut-web-tool", &caps)
            .map(|wrapped| wrapped.command)
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("could not cap {}'s memory: {e}", program.display()),
                )
            })?;
        for (var, value) in base.get_envs() {
            match value {
                Some(value) => cmd.env(var, value),
                None => cmd.env_remove(var),
            };
        }
        return Ok(cmd);
    }
    #[cfg(not(unix))]
    let _ = address_space;
    Ok(tokio::process::Command::from(base))
}

/// Run `program` with `args` through `launcher`, stdin empty, and collect
/// its output within `limits`. It takes one of the editor's `tools` slots,
/// held by the caller until this returns. A program that cannot be started,
/// or that is not an absolute path (one that was not found at start-up), is
/// a 502. One that overruns its time is killed and is a 504; one that prints
/// more than its limit on stdout or stderr is killed as soon as it does, and
/// is `limits.stdout_over` or 502.
pub async fn run(
    _slot: &Slot,
    launcher: &crate::program::Launcher,
    program: &Path,
    args: &[OsString],
    limits: &Limits,
) -> Result<Ran, ApiError> {
    let mut cmd = command(launcher, program, limits.address_space)?;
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
            read_kept(stderr, limits.stderr, STDERR_KEPT, "stderr"),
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
                stderr,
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
    use crate::gui::editor::slots::Slots;

    /// `run` in a slot of its own, through a launcher that changes nothing
    /// and runs it in a directory of its own.
    async fn run(program: &Path, args: &[OsString], limits: &Limits) -> Result<Ran, ApiError> {
        let td = tempfile::tempdir().unwrap();
        let launcher =
            crate::program::Launcher::new(&td.path().join("ws"), None, td.path(), [], None)
                .unwrap();
        let slot = Slots::new("tool runs", 1).take().unwrap();
        super::run(&slot, &launcher, program, args, limits).await
    }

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

    /// Every character, quoted by a refusal (Rust's `Debug`, then JSON),
    /// grows at most [`QUOTE_GROWTH`] times the bytes it takes in a JSON
    /// buffer, and U+007F that much. So the CLI's stdout limit holds the
    /// verdict on any buffer the editor sends it; the limit was 4 times the
    /// buffer and 1 MiB, and a buffer of U+007F was refused (502) with its
    /// verdict lost.
    #[test]
    fn the_cli_limit_holds_a_refusal_quoting_any_buffer() {
        let mut worst = (0, 1, '\0');
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            let text = c.to_string();
            // Its bytes in a buffer, the fewest JSON allows.
            let sent = serde_json::to_string(&text).unwrap().len() - 2;
            let debug = format!("{text:?}");
            let quoted = serde_json::to_string(&debug[1..debug.len() - 1])
                .unwrap()
                .len()
                - 2;
            if quoted * worst.1 > worst.0 * sent {
                worst = (quoted, sent, c);
            }
        }
        let (quoted, sent, _) = worst;
        assert_eq!(worst, (7, 1, '\u{7f}'));
        assert_eq!(QUOTE_GROWTH, quoted / sent);
        // The quote, and room for the rest of the verdict.
        assert!(
            CLI.stdout >= quoted * MAX_FILE_BYTES / sent + 64 * 1024,
            "{}",
            CLI.stdout
        );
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

        // A bare name (a `blut-dsl` not found at start-up) is never looked
        // up now, even when `PATH` has it.
        let bare = run(Path::new("sh"), &[], &within(Duration::from_secs(1)))
            .await
            .unwrap_err();
        assert_eq!(bare.status, StatusCode::BAD_GATEWAY);
        assert!(
            bare.message.contains("restart blut-web"),
            "{}",
            bare.message
        );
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

    /// Every tool runs with its address space capped, and with the
    /// environment that keeps its reservations within the cap whatever the
    /// core count.
    #[cfg(unix)]
    #[tokio::test]
    async fn every_tool_runs_with_its_address_space_capped() {
        let probe = |limits: Limits| async move {
            let out = run(
                Path::new("/bin/sh"),
                &[
                    "-c".into(),
                    "echo \"$(ulimit -v) $MALLOC_ARENA_MAX $TOKIO_WORKER_THREADS\"".into(),
                ],
                &limits,
            )
            .await
            .unwrap();
            String::from_utf8(out.stdout).unwrap().trim().to_string()
        };
        // `ulimit -v` is in KiB.
        for limits in [CLI, DSL] {
            let cap = limits.address_space.expect("every tool is capped");
            assert_eq!(probe(limits).await, format!("{} 2 2", cap / 1024));
        }
        let small = Limits {
            address_space: Some(256 * 1024 * 1024),
            ..DSL
        };
        assert_eq!(probe(small).await, "262144 2 2");
    }

    /// A capped tool keeps the environment and the working directory the
    /// [`Launcher`](crate::program::Launcher) gave it: what it sets and what
    /// it removes, and where it runs, as well as the cap.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_capped_tool_keeps_the_search_lists_cut_for_it() {
        let td = tempfile::tempdir().unwrap();
        let dir = td.path().canonicalize().unwrap();
        let mut base = std::process::Command::new("/bin/sh");
        base.env("PATH", "/blut-web-tool-test:/usr/bin:/bin")
            .env_remove("HOME")
            .current_dir(&dir);
        let mut cmd = capped(base, Some(512 * 1024 * 1024)).unwrap();
        let out = cmd
            .args([
                "-c",
                "echo \"$PATH ${HOME-unset} $(ulimit -v) $MALLOC_ARENA_MAX $(pwd -P)\"",
            ])
            .output()
            .await
            .unwrap();
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim(),
            format!(
                "/blut-web-tool-test:/usr/bin:/bin unset 524288 2 {}",
                dir.display()
            )
        );
    }

    /// A long stderr is cut to its start and end, not refused: the verdict
    /// on stdout is what the caller came for.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_long_stderr_is_kept_by_its_start_and_end() {
        let out = run(
            Path::new("/bin/sh"),
            &[
                "-c".into(),
                "printf START >&2; head -c 3000000 /dev/zero | tr '\\000' m >&2; \
                 printf END >&2; printf verdict; exit 1"
                    .into(),
            ],
            &within(Duration::from_secs(20)),
        )
        .await
        .unwrap();
        assert_eq!(
            (out.code, out.stdout.as_slice()),
            (Some(1), &b"verdict"[..])
        );
        assert!(
            out.stderr.len() <= STDERR_KEPT + 100,
            "{}",
            out.stderr.len()
        );
        assert!(out.stderr.starts_with("STARTmmm"), "{}", &out.stderr[..20]);
        assert!(out.stderr.ends_with("mmmEND"));
        let left_out = 3_000_000 + 8 - STDERR_KEPT;
        assert!(
            out.stderr.contains(&format!(
                "\n[... {left_out} bytes of stderr left out ...]\n"
            )),
            "the cut is said"
        );
    }
}
