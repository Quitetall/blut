// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pausing a node's processes through its systemd unit's cgroup freezer
//! (#142, P142-pause): `systemctl --user freeze` / `thaw`, read back with
//! `systemctl --user show -p FreezerState`. Linux only; on other platforms
//! every call returns [`FreezerError::Unsupported`].
//!
//! Every `systemctl` call goes through `jobs::systemctl_command`, so
//! `$BLUT_SYSTEMCTL` (a test shim) sees it. Before `blut pause` relies on the
//! freezer it runs [`ensure_self_test`]: a throwaway unit in an otherwise idle
//! slice is frozen and thawed, and the outcome is cached per boot and
//! `systemctl` version in `<admission_state_dir>/freezer_selftest.json`.

use std::fmt;
use std::time::Duration;

/// The slice the freezer self-test runs its throwaway unit in when
/// `broker.toml` names none (`[queue] freezer_selftest_slice`).
pub const DEFAULT_SELFTEST_SLICE: &str = "blut-selftest.slice";

/// File under `paths::admission_state_dir()` caching the self-test outcome.
pub const SELFTEST_CACHE_FILE: &str = "freezer_selftest.json";

/// A unit's `FreezerState` as `systemctl show -p FreezerState` reports it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreezerState {
    /// Not frozen.
    Running,
    /// A freeze was requested and is in progress.
    Freezing,
    /// Every process of the unit is frozen.
    Frozen,
    /// A thaw was requested and is in progress.
    Thawing,
    /// Any other value (newer systemd adds states such as
    /// `frozen-by-parent`), kept verbatim.
    Other(String),
}

impl FreezerState {
    /// Parse `systemctl show -p FreezerState` output: a `FreezerState=<v>`
    /// line, or a bare value (`--value`). `None` when there is no value.
    pub fn parse(output: &str) -> Option<Self> {
        let value = output
            .lines()
            .map(str::trim)
            .find_map(|line| match line.split_once('=') {
                Some(("FreezerState", value)) => Some(value.trim()),
                Some(_) => None,
                None if !line.is_empty() => Some(line),
                None => None,
            })?;
        if value.is_empty() {
            return None;
        }
        Some(match value {
            "running" => Self::Running,
            "freezing" => Self::Freezing,
            "frozen" => Self::Frozen,
            "thawing" => Self::Thawing,
            other => Self::Other(other.to_string()),
        })
    }

    /// The systemd spelling.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Running => "running",
            Self::Freezing => "freezing",
            Self::Frozen => "frozen",
            Self::Thawing => "thawing",
            Self::Other(other) => other,
        }
    }
}

impl fmt::Display for FreezerState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a freezer operation failed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreezerError {
    /// This platform has no systemd cgroup freezer.
    Unsupported,
    /// `systemctl` could not be run, or the unit did not reach the state
    /// asked for.
    Systemctl(String),
    /// The freezer self-test failed; pause refuses on this host.
    SelfTest(String),
}

impl fmt::Display for FreezerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str(
                "pausing needs the systemd cgroup freezer, which this platform does not have",
            ),
            Self::Systemctl(detail) => write!(f, "systemctl: {detail}"),
            Self::SelfTest(detail) => write!(f, "the freezer self-test failed: {detail}"),
        }
    }
}

impl std::error::Error for FreezerError {}

/// `unit` with a unit-type suffix: a bare name gets `.service`, the only unit
/// type BLUT places stages in.
fn service_name(unit: &str) -> String {
    if unit.contains('.') {
        unit.to_string()
    } else {
        format!("{unit}.service")
    }
}

/// How long a freeze or thaw may take to show in `FreezerState`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const SETTLE_WAIT: Duration = Duration::from_secs(5);

/// How long one `systemctl` or `systemd-run` call may take.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const CALL_WAIT: Duration = Duration::from_secs(15);

/// Freeze every process of `unit` and wait until its `FreezerState` reads
/// `frozen`.
pub fn freeze(unit: &str) -> Result<(), FreezerError> {
    imp::request_and_settle(&service_name(unit), "freeze", &FreezerState::Frozen)
}

/// Thaw `unit` and wait until its `FreezerState` reads `running`. Thawing a
/// unit that is not frozen succeeds.
pub fn thaw(unit: &str) -> Result<(), FreezerError> {
    imp::request_and_settle(&service_name(unit), "thaw", &FreezerState::Running)
}

/// The `FreezerState` of `unit`.
pub fn state(unit: &str) -> Result<FreezerState, FreezerError> {
    imp::state(&service_name(unit))
}

/// Thaw `units` with one `systemctl --user thaw` and do not wait: the
/// best-effort thaw `blut cancel` runs before it stops them. Errors are
/// logged, never returned.
pub(crate) fn thaw_all(units: &[String]) {
    imp::thaw_all(units);
}

/// Start a throwaway unit (`sleep 30`) in `slice`, freeze it, check that it
/// reads frozen, thaw it, check that it reads running, and stop it. With
/// `$BLUT_SYSTEMCTL` set no unit is started: the shim is asked to freeze and
/// thaw a unit name and answers the states.
pub fn self_test(slice: &str) -> Result<(), FreezerError> {
    imp::self_test(slice)
}

/// The slice [`self_test`] uses: `broker.toml`'s `[queue]
/// freezer_selftest_slice`, else [`DEFAULT_SELFTEST_SLICE`].
pub fn selftest_slice() -> crate::error::Result<String> {
    let cfg = crate::config::broker::load()?;
    Ok(cfg
        .queue
        .0
        .get("freezer_selftest_slice")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|slice| !slice.is_empty())
        .unwrap_or(DEFAULT_SELFTEST_SLICE)
        .to_string())
}

/// Run [`self_test`] once per boot and `systemctl` version: the outcome, pass
/// or fail, is cached in `<admission_state_dir>/freezer_selftest.json` and
/// reused while the boot, the version and the slice match. Without a boot id
/// nothing is cached. Delete the file to test again.
pub fn ensure_self_test() -> Result<(), FreezerError> {
    imp::ensure_self_test()
}

/// The cached outcome of one self-test.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct SelfTestRecord {
    boot_id: String,
    systemctl_version: String,
    slice: String,
    ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    at_unix_ms: u64,
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use std::io::Read;
    use std::process::{Command, Output, Stdio};
    use std::time::Instant;

    fn read_all<R: Read + Send + 'static>(pipe: Option<R>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut bytes);
            }
            bytes
        })
    }

    /// Run `cmd` to completion with no stdin, killing it after `timeout`.
    fn run(mut cmd: Command, timeout: Duration) -> Result<Output, FreezerError> {
        let shown = format!("{cmd:?}");
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| FreezerError::Systemctl(format!("{shown}: {e}")))?;
        let stdout = read_all(child.stdout.take());
        let stderr = read_all(child.stderr.take());
        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(FreezerError::Systemctl(format!(
                        "{shown} did not finish within {timeout:?}"
                    )));
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                Err(e) => return Err(FreezerError::Systemctl(format!("{shown}: {e}"))),
            }
        };
        Ok(Output {
            status,
            stdout: stdout.join().unwrap_or_default(),
            stderr: stderr.join().unwrap_or_default(),
        })
    }

    fn systemctl(args: &[&str]) -> Result<Output, FreezerError> {
        let mut cmd = crate::jobs::systemctl_command();
        cmd.args(args);
        run(cmd, CALL_WAIT)
    }

    fn stderr_of(out: &Output) -> String {
        String::from_utf8_lossy(&out.stderr).trim().to_string()
    }

    pub(super) fn state(unit: &str) -> Result<FreezerState, FreezerError> {
        let out = systemctl(&["--user", "show", "-p", "FreezerState", "--", unit])?;
        if !out.status.success() {
            return Err(FreezerError::Systemctl(format!(
                "show -p FreezerState {unit} failed (exit {}): {}",
                out.status.code().unwrap_or(-1),
                stderr_of(&out)
            )));
        }
        FreezerState::parse(&String::from_utf8_lossy(&out.stdout))
            .ok_or_else(|| FreezerError::Systemctl(format!("{unit} reports no FreezerState")))
    }

    /// Ask for `verb` (`freeze` or `thaw`), then poll until the unit reads
    /// `want`. The exit status alone is not the answer: thawing a unit that
    /// runs, or freezing one already frozen, may report an error and still
    /// leave the unit where it should be.
    pub(super) fn request_and_settle(
        unit: &str,
        verb: &str,
        want: &FreezerState,
    ) -> Result<(), FreezerError> {
        let out = systemctl(&["--user", verb, "--", unit])?;
        let deadline = Instant::now() + SETTLE_WAIT;
        loop {
            let now = state(unit)?;
            if &now == want {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let why = if out.status.success() {
                    String::new()
                } else {
                    format!(" ({verb} failed: {})", stderr_of(&out))
                };
                return Err(FreezerError::Systemctl(format!(
                    "{unit} is {now}, not {want}, {SETTLE_WAIT:?} after \
                     `systemctl --user {verb}`{why}"
                )));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub(super) fn thaw_all(units: &[String]) {
        if units.is_empty() {
            return;
        }
        let mut args = vec!["--user", "thaw", "--"];
        args.extend(units.iter().map(String::as_str));
        match systemctl(&args) {
            Ok(out) if out.status.success() => {}
            Ok(out) => tracing::debug!("systemctl --user thaw {units:?}: {}", stderr_of(&out)),
            Err(e) => tracing::debug!("systemctl --user thaw {units:?}: {e}"),
        }
    }

    pub(super) fn self_test(slice: &str) -> Result<(), FreezerError> {
        let unit = format!(
            "blut-freezer-selftest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default()
        );
        let service = format!("{unit}.service");
        let shimmed = std::env::var_os("BLUT_SYSTEMCTL").is_some_and(|p| !p.is_empty());
        if !shimmed {
            let sleep = which::which("sleep")
                .map_err(|e| FreezerError::SelfTest(format!("no `sleep` on PATH: {e}")))?;
            let mut start = Command::new("systemd-run");
            start
                .args(["--user", "--quiet", "--collect"])
                .arg(format!("--unit={unit}"))
                .arg(format!("--slice={slice}"))
                .arg("--description=blut freezer self-test")
                .arg("--")
                .arg(sleep)
                .arg("30");
            let out = run(start, CALL_WAIT).map_err(|e| FreezerError::SelfTest(e.to_string()))?;
            if !out.status.success() {
                return Err(FreezerError::SelfTest(format!(
                    "systemd-run --user --slice={slice} failed (exit {}): {}",
                    out.status.code().unwrap_or(-1),
                    stderr_of(&out)
                )));
            }
        }
        let outcome = (|| {
            request_and_settle(&service, "freeze", &FreezerState::Frozen)?;
            let frozen = state(&service)?;
            if frozen != FreezerState::Frozen {
                return Err(FreezerError::Systemctl(format!(
                    "{service} reads {frozen} after freezing"
                )));
            }
            request_and_settle(&service, "thaw", &FreezerState::Running)?;
            let running = state(&service)?;
            if running != FreezerState::Running {
                return Err(FreezerError::Systemctl(format!(
                    "{service} reads {running} after thawing"
                )));
            }
            Ok(())
        })();
        if let Err(e) = systemctl(&["--user", "stop", "--", &service]) {
            tracing::warn!("freezer self-test: stop {service}: {e}");
        }
        outcome.map_err(|e| match e {
            FreezerError::SelfTest(detail) | FreezerError::Systemctl(detail) => {
                FreezerError::SelfTest(format!("in slice {slice}: {detail}"))
            }
            other => other,
        })
    }

    fn systemctl_version() -> Result<String, FreezerError> {
        let out = systemctl(&["--version"])?;
        let version = String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_string();
        if !out.status.success() || version.is_empty() {
            return Err(FreezerError::SelfTest(format!(
                "`systemctl --version` failed (exit {}): {}",
                out.status.code().unwrap_or(-1),
                stderr_of(&out)
            )));
        }
        Ok(version)
    }

    fn now_unix_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or_default()
    }

    pub(super) fn ensure_self_test() -> Result<(), FreezerError> {
        let slice = selftest_slice().map_err(|e| FreezerError::SelfTest(e.to_string()))?;
        let version = systemctl_version()?;
        let boot_id = crate::host_identity::boot_id();
        let cache = crate::paths::admission_state_dir()
            .ok()
            .map(|dir| dir.join(SELFTEST_CACHE_FILE));
        let cached = cache
            .as_ref()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice::<SelfTestRecord>(&bytes).ok())
            .filter(|record| {
                Some(&record.boot_id) == boot_id.as_ref()
                    && record.systemctl_version == version
                    && record.slice == slice
            });
        let record = match cached {
            Some(record) => record,
            None => {
                let outcome = self_test(&slice);
                let record = SelfTestRecord {
                    boot_id: boot_id.clone().unwrap_or_default(),
                    systemctl_version: version,
                    slice,
                    ok: outcome.is_ok(),
                    detail: outcome.err().map(|e| match e {
                        FreezerError::SelfTest(detail) | FreezerError::Systemctl(detail) => detail,
                        other => other.to_string(),
                    }),
                    at_unix_ms: now_unix_ms(),
                };
                if let (Some(path), Some(_)) = (cache.as_ref(), boot_id.as_ref()) {
                    write_cache(path, &record);
                }
                record
            }
        };
        if record.ok {
            return Ok(());
        }
        let detail = record.detail.unwrap_or_else(|| "no detail".into());
        Err(FreezerError::SelfTest(match cache {
            Some(path) if path.is_file() => format!(
                "{detail} (cached in {}; delete it to test again)",
                path.display()
            ),
            _ => detail,
        }))
    }

    fn write_cache(path: &std::path::Path, record: &SelfTestRecord) {
        let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
        let written = serde_json::to_vec_pretty(record)
            .map_err(std::io::Error::other)
            .and_then(|bytes| std::fs::write(&tmp, bytes))
            .and_then(|()| std::fs::rename(&tmp, path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            tracing::warn!("cache the freezer self-test in {}: {e}", path.display());
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::*;

    pub(super) fn state(_unit: &str) -> Result<FreezerState, FreezerError> {
        Err(FreezerError::Unsupported)
    }

    pub(super) fn request_and_settle(
        _unit: &str,
        _verb: &str,
        _want: &FreezerState,
    ) -> Result<(), FreezerError> {
        Err(FreezerError::Unsupported)
    }

    pub(super) fn thaw_all(_units: &[String]) {}

    pub(super) fn self_test(_slice: &str) -> Result<(), FreezerError> {
        Err(FreezerError::Unsupported)
    }

    pub(super) fn ensure_self_test() -> Result<(), FreezerError> {
        Err(FreezerError::Unsupported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freezer_state_parses_show_output() {
        assert_eq!(
            FreezerState::parse("FreezerState=frozen\n"),
            Some(FreezerState::Frozen)
        );
        assert_eq!(
            FreezerState::parse("FreezerState=running"),
            Some(FreezerState::Running)
        );
        assert_eq!(
            FreezerState::parse("FreezerState=freezing\n"),
            Some(FreezerState::Freezing)
        );
        assert_eq!(
            FreezerState::parse("FreezerState=thawing\n"),
            Some(FreezerState::Thawing)
        );
        assert_eq!(FreezerState::parse("frozen\n"), Some(FreezerState::Frozen));
        assert_eq!(
            FreezerState::parse("Id=x.service\nFreezerState=frozen-by-parent\n"),
            Some(FreezerState::Other("frozen-by-parent".into()))
        );
        assert_eq!(FreezerState::parse(""), None);
        assert_eq!(FreezerState::parse("FreezerState=\n"), None);
        assert_eq!(FreezerState::parse("Id=x.service\n"), None);
    }

    #[test]
    fn freezer_state_round_trips_its_spelling() {
        for state in [
            FreezerState::Running,
            FreezerState::Freezing,
            FreezerState::Frozen,
            FreezerState::Thawing,
            FreezerState::Other("frozen-by-parent".into()),
        ] {
            assert_eq!(FreezerState::parse(state.as_str()), Some(state.clone()));
            assert_eq!(state.to_string(), state.as_str());
        }
    }

    #[test]
    fn bare_unit_names_get_the_service_suffix() {
        assert_eq!(service_name("blut-x-1-2"), "blut-x-1-2.service");
        assert_eq!(service_name("blut-x-1-2.service"), "blut-x-1-2.service");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn freezing_is_unsupported_off_linux() {
        assert_eq!(freeze("u"), Err(FreezerError::Unsupported));
        assert_eq!(ensure_self_test(), Err(FreezerError::Unsupported));
    }
}
