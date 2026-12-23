// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The editor's out-of-process tools: `<cli> plan check`, `<cli> catalog
//! export` and `blut-dsl` (docs/GUI.md §1, §3).
//!
//! A buffer is handed to a tool as a private scratch file in the state dir,
//! never in the workspace: created new (mode 0600, in a 0700 directory),
//! and removed when its [`Scratch`] is dropped, whatever the tool did. Each
//! argument is one argv element and nothing runs through a shell. A tool
//! that does not finish within its time is killed. A tool starts through
//! the GUI's [`Launcher`](crate::program::Launcher), as a run does
//! (docs/GUI.md §2 item 8): only the path resolved at start-up, in the
//! launcher's directory (where blut-web was started, unless that is in the
//! workspace) and with its environment; a `blut-dsl` that was not found then
//! is refused, never looked up by name later.

use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::http::StatusCode;

use crate::gui::ApiError;

/// How long `plan check` and `catalog export` may take.
pub const CLI_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a `.star` evaluation may take.
pub const DSL_TIMEOUT: Duration = Duration::from_secs(30);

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

/// Run `program` with `args` through `launcher`, stdin empty, and collect
/// its output. A program that cannot be started, or that is not an absolute
/// path (one that was not found at start-up), is a 502; one that overruns
/// `timeout` is killed and is a 504.
pub async fn run(
    launcher: &crate::program::Launcher,
    program: &Path,
    args: &[OsString],
    timeout: Duration,
) -> Result<Ran, ApiError> {
    let not_started = |e: std::io::Error| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("could not start {}: {e}", program.display()),
        )
    };
    let mut cmd = tokio::process::Command::from(launcher.command(program).map_err(not_started)?);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let child = cmd.spawn().map_err(not_started)?;
    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => Ok(Ran {
            code: out.status.code(),
            stdout: out.stdout,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }),
        Ok(Err(e)) => Err(ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("{} failed: {e}", program.display()),
        )),
        // Dropping the future dropped the child, which kills it.
        Err(_) => Err(ApiError::new(
            StatusCode::GATEWAY_TIMEOUT,
            format!(
                "{} did not finish within {} s and was stopped",
                program.display(),
                timeout.as_secs()
            ),
        )),
    }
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

    #[cfg(unix)]
    #[tokio::test]
    async fn a_tool_is_run_without_a_shell_and_stopped_when_late() {
        let td = tempfile::tempdir().unwrap();
        let launcher =
            crate::program::Launcher::new(&td.path().join("ws"), None, td.path(), []).unwrap();
        let out = run(
            &launcher,
            Path::new("/bin/sh"),
            &[
                "-c".into(),
                "printf '%s' \"$0\"; echo oops >&2; exit 3".into(),
                "a b;c".into(),
            ],
            Duration::from_secs(10),
        )
        .await
        .unwrap();
        assert_eq!(out.code, Some(3));
        assert_eq!(out.stdout, b"a b;c");
        assert_eq!(out.stderr, "oops\n");
        assert!(!out.success());

        let late = run(
            &launcher,
            Path::new("/bin/sh"),
            &["-c".into(), "sleep 30".into()],
            Duration::from_millis(200),
        )
        .await
        .unwrap_err();
        assert_eq!(late.status, StatusCode::GATEWAY_TIMEOUT);

        let missing = run(
            &launcher,
            Path::new("/nonexistent/blut"),
            &[],
            Duration::from_secs(1),
        )
        .await
        .unwrap_err();
        assert_eq!(missing.status, StatusCode::BAD_GATEWAY);

        // A bare name (a `blut-dsl` not found at start-up) is never looked
        // up now, even when `PATH` has it.
        let bare = run(&launcher, Path::new("sh"), &[], Duration::from_secs(1))
            .await
            .unwrap_err();
        assert_eq!(bare.status, StatusCode::BAD_GATEWAY);
        assert!(
            bare.message.contains("restart blut-web"),
            "{}",
            bare.message
        );
    }
}
