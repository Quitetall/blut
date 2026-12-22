// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cargo-style external subcommands and sidecars (ADR 0083): `blut <cmd>`
//! execs `blut-<cmd>` from PATH and passes its exit code through.

use super::*;

/// `blut catalog connectors [--check]` (ADR 0112) — enumerate connector stages +
/// their typed I/O kinds; `--check` validates the registry (non-zero on a
/// non-connector kind leaking into an integration graph).
/// Cargo-style external-subcommand dispatch (ADR 0083): `blut <cmd> <args…>`
/// with no built-in match execs `blut-<cmd>` from `PATH`, forwarding the
/// remaining args and propagating its exit status. This is the seam by which
/// the SIDECAR binaries the engine deliberately never links — `blut-web`
/// (Leptos+WASM dashboard), `blut-notify`, and eventually `blut-tui` — are
/// reachable as first-class `blut` subcommands without the engine growing an
/// in-process server or a dylib-plugin loader (ADR 0034 charter).
///
/// As cargo does, a name with no `blut-<name>` on PATH is an unknown command
/// (exit 2) that names the nearest built-in, so a typo is never reported as a
/// missing sidecar.
pub(super) fn run_external(argv: Vec<String>) -> Result<()> {
    run_external_in(argv, std::env::var_os("PATH"))
}

/// [`run_external`] over an explicit `PATH` value, so tests need not touch the
/// process environment.
pub(super) fn run_external_in(argv: Vec<String>, path: Option<std::ffi::OsString>) -> Result<()> {
    let (name, rest) = argv
        .split_first()
        .ok_or_else(|| anyhow!("empty external subcommand"))?;
    // ALLOWLIST the name (cargo's own convention for `cargo-<cmd>`): only
    // `[A-Za-z0-9_-]`. Strictly safer than blocklisting separators — no path
    // component, escape, or platform-specific separator can survive, so the child
    // is always a plain `blut-<name>` resolved on PATH, never a path.
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(CliExit::new(
            exit::EXIT_USAGE,
            format!("unknown subcommand `{name}`"),
        ));
    }
    let bin = format!("blut-{name}");
    let Some(program) = discover::find_on_path(&bin, path) else {
        // A known companion program that is not installed is not a typo.
        let code = if discover::companion_crate(name).is_some() {
            exit::EXIT_NOT_INSTALLED
        } else {
            exit::EXIT_USAGE
        };
        return Err(CliExit::new(code, discover::unknown_command_message(name)));
    };
    run_sidecar(name, &bin, &program, rest)
}

/// `blut tui` without an attached cockpit: run `blut-tui` from PATH, or say
/// which crate installs it.
pub(super) fn run_tui_program(check: bool) -> Result<()> {
    let bin = "blut-tui";
    let Some(program) = discover::find_on_path(bin, std::env::var_os("PATH")) else {
        return Err(CliExit::new(
            exit::EXIT_NOT_INSTALLED,
            format!(
                "`blut tui` opens the cockpit from the `{bin}` program, which is not on \
                 PATH; install it with `cargo install {bin}`, or use a cookbook binary, \
                 which opens it directly"
            ),
        ));
    };
    let args = if check {
        vec!["--check".to_string()]
    } else {
        Vec::new()
    };
    run_sidecar("tui", bin, &program, &args)
}

/// Run the sidecar `program` (found on PATH as `bin`) for `blut <name>`, and
/// exit with its exit code when it fails.
pub(super) fn run_sidecar(
    name: &str,
    bin: &str,
    program: &std::path::Path,
    rest: &[String],
) -> Result<()> {
    // Inherits the parent's stdio (no capture) — a sidecar's own output reaches
    // the terminal directly; diagnostics that must survive a pipe go to stderr.
    let status = std::process::Command::new(program)
        .args(rest)
        .status()
        .map_err(|e| {
            anyhow!(
                "`{bin}` ({}) could not be executed — `blut {name}` runs the `{bin}` \
                 sidecar: {e}",
                program.display()
            )
        })?;
    // Pass the sidecar's own exit code through, as cargo does for
    // `cargo-<cmd>`. It used to be collapsed to 1 behind an extra "exited with
    // status N" line, so a script could not tell a usage error (2) from a
    // failure, and the sidecar's own message was followed by a second one.
    if let Some(code) = external_exit_code(&status) {
        if status.code().is_none() {
            eprintln!("`{bin}` exited with {}", exit_status_reason(&status));
        }
        std::process::exit(code);
    }
    Ok(())
}

/// The exit code `blut <cmd>` should exit with after the sidecar `blut-<cmd>`
/// finished: `None` on success, `Some(code)` for a non-zero exit code, and for
/// a signal death the conventional `128 + signal` (Unix) or 1.
pub(super) fn external_exit_code(status: &std::process::ExitStatus) -> Option<i32> {
    if status.success() {
        return None;
    }
    if let Some(code) = status.code() {
        return Some(code);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return Some(128 + sig);
        }
    }
    Some(1)
}

/// Human-readable failure reason for a child `ExitStatus` — the code when it
/// exited normally, or the terminating signal (Unix) so an OOM-killed sidecar
/// reports e.g. `signal 9` rather than an opaque "signal".
pub(super) fn exit_status_reason(status: &std::process::ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("status {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return format!("signal {sig}");
        }
    }
    "an unknown status".to_string()
}

#[cfg(test)]
mod external_subcommand_tests {
    //! ADR 0083 — the cargo-style external-subcommand seam. `blut <cmd>` with no
    //! built-in match execs `blut-<cmd>` from PATH. These pin the two
    //! fail-closed guards without needing a real sidecar on PATH.
    use super::run_external;

    #[test]
    fn rejects_path_traversal_names() {
        for bad in ["../evil", "a/b", "..", "sub\\dir"] {
            let err = run_external(vec![bad.to_string()])
                .expect_err("a name with a path separator or `..` must be rejected");
            assert!(
                err.to_string().contains("unknown subcommand"),
                "expected traversal rejection for {bad:?}, got: {err}"
            );
        }
    }

    #[test]
    fn empty_argv_is_an_error() {
        let err = run_external(vec![]).expect_err("empty external subcommand must error");
        assert!(err.to_string().contains("empty external subcommand"));
    }

    #[test]
    fn a_name_with_no_program_is_an_unknown_command() {
        // No `blut-<name>` on PATH: an unknown command (POL-discover), never a
        // silent no-op and never a "sidecar could not be executed".
        let err = run_external(vec!["nonexistent-program-xyz".to_string()])
            .expect_err("a missing program must be a hard error, never a silent no-op");
        let msg = err.to_string();
        assert!(
            msg.contains("unknown subcommand `nonexistent-program-xyz`")
                && !msg.contains("could not be executed")
                && !msg.contains("sidecar"),
            "{msg}"
        );
    }
}

#[cfg(all(test, unix))]
mod external_exit_code_tests {
    use super::external_exit_code;
    use std::os::unix::process::ExitStatusExt;

    #[test]
    fn a_sidecar_exit_code_is_passed_through() {
        // E2E regression: a sidecar exiting 3 made `blut <cmd>` exit 1.
        let from_raw = |raw| std::process::ExitStatus::from_raw(raw);
        assert_eq!(external_exit_code(&from_raw(0)), None);
        assert_eq!(external_exit_code(&from_raw(3 << 8)), Some(3));
        assert_eq!(external_exit_code(&from_raw(2 << 8)), Some(2));
        assert_eq!(external_exit_code(&from_raw(9)), Some(128 + 9), "SIGKILL");
    }
}
