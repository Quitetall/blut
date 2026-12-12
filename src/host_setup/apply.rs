// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host setup --apply` and `--undo` (docs/HOST_SCHEDULING.md,
//! S1c-host-setup): write or remove the planned user-manager drop-ins,
//! recording each in `<state>/host-setup.json`.
//!
//! - **Consent.** Nothing is written until a [`Consent`] says yes. The one
//!   implementation reachable at runtime is [`TtyConsent`]: it shows the plan
//!   again and needs `yes` typed at a terminal, and off a terminal it refuses.
//!   No flag or environment variable skips it; this file reads no
//!   environment at all (every path and program comes in a [`HostPaths`]).
//! - **Atomic writes.** Each file is written to a temp file in its own
//!   directory, synced, then renamed over the target. A file already there
//!   that blut did not write is kept as `<file>.blut-prev`.
//! - **One reload.** After the files and the manifest, exactly one
//!   `systemctl --user daemon-reload`. If it fails, every file is put back as
//!   it was and the manager is reloaded once more, as `schedule.rs`'s
//!   `write_and_enable` does. With nothing to change it does nothing and does
//!   not reload.
//! - **Undo** removes only files whose sha256 still matches the manifest,
//!   restores their `.blut-prev`, keeps and reports files edited since, then
//!   reloads once.
//!
//! It never writes `/sys/fs/cgroup` or `/etc`, never runs `sudo` and never
//! calls `systemctl revert`.

use std::ffi::OsString;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::plan::{self, Change, Plan, sha256_hex};

/// The manifest's file name under the state directory.
pub(crate) const MANIFEST: &str = "host-setup.json";

/// The manifest's schema tag.
pub(crate) const MANIFEST_SCHEMA: &str = "blut.host-setup/v1";

/// What a file blut replaced is kept as: `<file>.blut-prev`.
pub(crate) const BACKUP_SUFFIX: &str = ".blut-prev";

/// The bound on `systemctl --user daemon-reload`.
const RELOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// Where `--apply` and `--undo` act. The CLI fills it in.
#[derive(Debug, Clone)]
pub(crate) struct HostPaths {
    /// The user unit directory (`~/.config/systemd/user`).
    pub unit_dir: PathBuf,
    /// The blut state directory (`~/.local/state/blut`).
    pub state_dir: PathBuf,
    /// The `systemctl` to run.
    pub systemctl: OsString,
}

impl HostPaths {
    /// `<state>/host-setup.json`.
    pub(crate) fn manifest_path(&self) -> PathBuf {
        self.state_dir.join(MANIFEST)
    }
}

/// `<state>/host-setup.json`: what `--apply` wrote.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Manifest {
    /// [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// The blut that wrote it.
    pub blut_version: String,
    /// The systemd it wrote for; `None` when unknown.
    pub systemd_version: Option<u32>,
    /// When, in Unix milliseconds.
    pub written_unix_ms: u64,
    /// The plan it applied.
    pub plan_sha256: String,
    /// Each file blut wrote.
    pub files: Vec<ManifestFile>,
}

/// One file `--apply` wrote.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ManifestFile {
    /// The slice.
    pub unit: String,
    /// The file.
    pub path: PathBuf,
    /// The sha256 of what blut wrote.
    pub sha256: String,
    /// The sha256 of the file it replaced; `None` when there was none.
    pub previous_sha256: Option<String>,
    /// Where the replaced file is kept.
    pub backup: Option<PathBuf>,
    /// Whether blut created the `<unit>.d` directory.
    pub created_dir: bool,
}

/// Read the manifest at `path`: `None` when there is none.
pub(crate) fn read_manifest(path: &Path) -> anyhow::Result<Option<Manifest>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => anyhow::bail!("read {}: {e}", path.display()),
    };
    let manifest: Manifest = serde_json::from_str(&text)
        .map_err(|e| anyhow::anyhow!("{}: not a host-setup manifest: {e}", path.display()))?;
    if manifest.schema != MANIFEST_SCHEMA {
        anyhow::bail!(
            "{}: schema {}, expected {MANIFEST_SCHEMA}",
            path.display(),
            manifest.schema
        );
    }
    Ok(Some(manifest))
}

// ── Consent ────────────────────────────────────────────────────────────────

/// Whether the owner agrees to what is shown.
pub(crate) trait Consent {
    /// Show `what` and ask. `Ok(false)` is a no; an error is a refusal to ask.
    fn confirm(&mut self, what: &str) -> anyhow::Result<bool>;
}

/// The only consent reachable at runtime: `yes` typed at a terminal.
pub(crate) struct TtyConsent;

/// [`TtyConsent`]'s refusal off a terminal. The CLI exits 2 on it.
#[derive(Debug)]
pub(crate) struct NoTerminal;

impl std::fmt::Display for NoTerminal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "blut host setup: refused: writing needs `yes` typed at a terminal, and stdin or \
             stderr is not one; nothing was written. No flag or variable skips this. Run it in \
             a terminal, or without --apply/--undo to print the plan",
        )
    }
}

impl std::error::Error for NoTerminal {}

impl Consent for TtyConsent {
    fn confirm(&mut self, what: &str) -> anyhow::Result<bool> {
        use std::io::{BufRead as _, IsTerminal as _, Write as _};
        if !std::io::stdin().is_terminal() || !std::io::stderr().is_terminal() {
            return Err(NoTerminal.into());
        }
        let mut err = std::io::stderr().lock();
        write!(err, "{what}\nType yes to go on: ")?;
        err.flush()?;
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        Ok(line.trim() == "yes")
    }
}

// ── Files ──────────────────────────────────────────────────────────────────

/// `<file>.blut-prev`.
pub(crate) fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(BACKUP_SUFFIX);
    path.with_file_name(name)
}

fn read_opt(path: &Path) -> anyhow::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => anyhow::bail!("read {}: {e}", path.display()),
    }
}

/// Write `bytes` to a temp file beside `path`, sync it, and rename it over
/// `path`.
fn atomic_write(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write as _;
    let dir = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("{} has no directory", path.display()))?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = dir.join(format!(".{name}.blut-tmp-{}", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        anyhow::bail!("write {}: {e}", path.display());
    }
    Ok(())
}

/// What a change touched, so it can be put back.
#[derive(Default)]
struct Undo {
    /// Each file as it was before its first change, in order.
    saved: Vec<(PathBuf, Option<Vec<u8>>)>,
    /// Directories created, outermost first.
    dirs: Vec<PathBuf>,
}

impl Undo {
    /// Remember `path` as it is now, once.
    fn save(&mut self, path: &Path) -> anyhow::Result<()> {
        if !self.saved.iter().any(|(p, _)| p == path) {
            self.saved.push((path.to_path_buf(), read_opt(path)?));
        }
        Ok(())
    }

    /// Create `dir` and the parents it lacks; true when `dir` was created.
    fn mkdir(&mut self, dir: &Path) -> anyhow::Result<bool> {
        let mut missing = Vec::new();
        let mut at = Some(dir);
        while let Some(d) = at.filter(|d| !d.is_dir()) {
            missing.push(d.to_path_buf());
            at = d.parent();
        }
        std::fs::create_dir_all(dir)
            .map_err(|e| anyhow::anyhow!("mkdir {}: {e}", dir.display()))?;
        let created = !missing.is_empty();
        missing.reverse();
        self.dirs.extend(missing);
        Ok(created)
    }

    /// Put every file back, remove the directories created, and return what
    /// could not be put back.
    fn rollback(self) -> Vec<String> {
        let mut errors = Vec::new();
        for (path, before) in self.saved.into_iter().rev() {
            let result = match before {
                Some(bytes) => path
                    .parent()
                    .map_or(Ok(()), |d| {
                        std::fs::create_dir_all(d).map_err(anyhow::Error::from)
                    })
                    .and_then(|()| atomic_write(&path, &bytes)),
                None => match std::fs::remove_file(&path) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
                    _ => Ok(()),
                },
            };
            if let Err(e) = result {
                errors.push(format!("{}: {e}", path.display()));
            }
        }
        for dir in self.dirs.into_iter().rev() {
            let _ = std::fs::remove_dir(dir);
        }
        errors
    }
}

/// `systemctl --user daemon-reload`, bounded by [`RELOAD_TIMEOUT`].
fn daemon_reload(systemctl: &OsString) -> anyhow::Result<()> {
    let mut child = std::process::Command::new(systemctl)
        .args(["--user", "daemon-reload"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("systemctl --user daemon-reload: {e}"))?;
    let deadline = Instant::now() + RELOAD_TIMEOUT;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!(
                "systemctl --user daemon-reload: no answer within {}s",
                RELOAD_TIMEOUT.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    if status.success() {
        return Ok(());
    }
    let mut stderr = String::new();
    if let Some(mut pipe) = child.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    anyhow::bail!(
        "systemctl --user daemon-reload: exit {}: {}",
        status.code().unwrap_or(-1),
        stderr.trim()
    )
}

/// Reload; on failure put everything back, reload once more, and fail.
fn reload_or_rollback(host: &HostPaths, undo: Undo) -> anyhow::Result<()> {
    let Err(e) = daemon_reload(&host.systemctl) else {
        return Ok(());
    };
    let errors = undo.rollback();
    let again = daemon_reload(&host.systemctl);
    let mut msg = format!("{e}; every file was put back as it was");
    if !errors.is_empty() {
        msg = format!("{e}; these could not be put back: {}", errors.join("; "));
    }
    if let Err(again) = again {
        msg.push_str(&format!(" (the reload after that failed too: {again})"));
    }
    anyhow::bail!(msg)
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

// ── Apply ──────────────────────────────────────────────────────────────────

/// What `--apply` did.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(crate) enum Applied {
    /// Every file already had its text: nothing written, no reload.
    NothingToDo,
    /// The owner said no: nothing written.
    Declined,
    /// Written and reloaded.
    Written {
        /// The files written.
        files: Vec<PathBuf>,
        /// The files kept as `.blut-prev`.
        backups: Vec<PathBuf>,
        /// The manifest.
        manifest: PathBuf,
    },
}

/// Write `plan`'s drop-ins once `consent` agrees, record them, and reload
/// the user manager once.
pub(crate) fn apply(
    plan: &Plan,
    host: &HostPaths,
    systemd_version: Option<u32>,
    consent: &mut dyn Consent,
) -> anyhow::Result<Applied> {
    let manifest_path = host.manifest_path();
    let old = read_manifest(&manifest_path)?;
    for f in &plan.files {
        if read_opt(&f.path)?.as_deref() != f.current.as_deref().map(str::as_bytes) {
            anyhow::bail!(
                "{} changed since the plan was made; nothing was written, run it again",
                f.path.display()
            );
        }
    }
    if !plan.has_changes() {
        return Ok(Applied::NothingToDo);
    }
    if !consent.confirm(&plan::render(plan))? {
        return Ok(Applied::Declined);
    }

    let mut undo = Undo::default();
    let written = write_files(plan, host, systemd_version, old.as_ref(), &mut undo);
    let (files, backups) = match written {
        Ok(done) => done,
        Err(e) => {
            let errors = undo.rollback();
            if errors.is_empty() {
                return Err(e.context("nothing was left written"));
            }
            anyhow::bail!("{e:#}; these could not be put back: {}", errors.join("; "));
        }
    };
    reload_or_rollback(host, undo)?;
    Ok(Applied::Written {
        files,
        backups,
        manifest: manifest_path,
    })
}

fn write_files(
    plan: &Plan,
    host: &HostPaths,
    systemd_version: Option<u32>,
    old: Option<&Manifest>,
    undo: &mut Undo,
) -> anyhow::Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    let recorded = |path: &Path| old.and_then(|m| m.files.iter().find(|r| r.path == path));
    let mut entries = Vec::new();
    let mut files = Vec::new();
    let mut backups = Vec::new();
    for f in &plan.files {
        let record = recorded(&f.path);
        if f.change == Change::Unchanged {
            // Recorded only if blut wrote it: an identical file of the
            // owner's is not blut's to remove.
            entries.extend(record.cloned());
            continue;
        }
        let ours = record.filter(|r| Some(&r.sha256) == f.current_sha256.as_ref());
        let (previous_sha256, backup, mut created_dir) = match (ours, &f.current) {
            (Some(r), _) => (r.previous_sha256.clone(), r.backup.clone(), r.created_dir),
            (None, Some(current)) => {
                let backup = backup_path(&f.path);
                if backup.exists() {
                    anyhow::bail!(
                        "{} exists already: move it away first, so an earlier backup is not lost",
                        backup.display()
                    );
                }
                undo.save(&backup)?;
                atomic_write(&backup, current.as_bytes())?;
                backups.push(backup.clone());
                (Some(sha256_hex(current.as_bytes())), Some(backup), false)
            }
            (None, None) => (None, None, false),
        };
        let dir = f
            .path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("{} has no directory", f.path.display()))?;
        created_dir |= undo.mkdir(dir)?;
        undo.save(&f.path)?;
        atomic_write(&f.path, f.text.as_bytes())?;
        files.push(f.path.clone());
        entries.push(ManifestFile {
            unit: f.unit.clone(),
            path: f.path.clone(),
            sha256: f.sha256.clone(),
            previous_sha256,
            backup,
            created_dir,
        });
    }
    // Files recorded earlier for slices no longer in [protect] stay
    // recorded, so --undo still removes them.
    if let Some(old) = old {
        for r in &old.files {
            if !plan.files.iter().any(|f| f.path == r.path) {
                entries.push(r.clone());
            }
        }
    }
    let manifest = Manifest {
        schema: MANIFEST_SCHEMA.into(),
        blut_version: env!("CARGO_PKG_VERSION").into(),
        systemd_version,
        written_unix_ms: now_unix_ms(),
        plan_sha256: plan.sha256.clone(),
        files: entries,
    };
    let path = host.manifest_path();
    undo.mkdir(&host.state_dir)?;
    undo.save(&path)?;
    atomic_write(&path, serde_json::to_string_pretty(&manifest)?.as_bytes())?;
    Ok((files, backups))
}

// ── Undo ───────────────────────────────────────────────────────────────────

/// A file `--undo` left in place.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Kept {
    /// The file.
    pub path: PathBuf,
    /// Why.
    pub why: String,
    /// Its `.blut-prev`, left in place too.
    pub backup: Option<PathBuf>,
}

/// What `--undo` did.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub(crate) enum Undone {
    /// No manifest: nothing to undo.
    NothingToUndo,
    /// The owner said no: nothing changed.
    Declined,
    /// Done.
    Done {
        /// Files deleted.
        removed: Vec<PathBuf>,
        /// Files put back from their `.blut-prev`.
        restored: Vec<PathBuf>,
        /// Files edited since blut wrote them, left in place.
        kept: Vec<Kept>,
        /// Whether the user manager was reloaded.
        reloaded: bool,
    },
}

/// Remove what `--apply` wrote, once `consent` agrees.
pub(crate) fn undo(host: &HostPaths, consent: &mut dyn Consent) -> anyhow::Result<Undone> {
    let manifest_path = host.manifest_path();
    let Some(manifest) = read_manifest(&manifest_path)? else {
        return Ok(Undone::NothingToUndo);
    };
    let mut ours = Vec::new();
    let mut kept = Vec::new();
    let mut kept_entries = Vec::new();
    for entry in &manifest.files {
        let found = read_opt(&entry.path)?;
        match found {
            Some(bytes) if sha256_hex(&bytes) != entry.sha256 => {
                kept.push(Kept {
                    path: entry.path.clone(),
                    why: format!(
                        "edited since blut wrote it (sha256 {} recorded, {} found)",
                        entry.sha256,
                        sha256_hex(&bytes)
                    ),
                    backup: entry.backup.clone().filter(|b| b.exists()),
                });
                kept_entries.push(entry.clone());
            }
            _ => ours.push(entry),
        }
    }
    let mut what = String::from("blut host setup --undo\n");
    for e in &ours {
        match e.backup.as_ref().filter(|b| b.exists()) {
            Some(b) => what.push_str(&format!(
                "  restore {} from {}\n",
                e.path.display(),
                b.display()
            )),
            None => what.push_str(&format!("  delete {}\n", e.path.display())),
        }
    }
    for k in &kept {
        what.push_str(&format!("  keep {}: {}\n", k.path.display(), k.why));
    }
    let touches_units = !ours.is_empty();
    if touches_units && !consent.confirm(&what)? {
        return Ok(Undone::Declined);
    }

    let mut undo = Undo::default();
    let mut removed = Vec::new();
    let mut restored = Vec::new();
    let done = (|| -> anyhow::Result<()> {
        for e in &ours {
            undo.save(&e.path)?;
            match e.backup.as_ref().filter(|b| b.exists()) {
                Some(b) => {
                    undo.save(b)?;
                    let bytes = std::fs::read(b)?;
                    atomic_write(&e.path, &bytes)?;
                    std::fs::remove_file(b)?;
                    restored.push(e.path.clone());
                }
                None => {
                    match std::fs::remove_file(&e.path) {
                        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                            anyhow::bail!("remove {}: {err}", e.path.display());
                        }
                        _ => {}
                    }
                    removed.push(e.path.clone());
                    if e.created_dir
                        && let Some(dir) = e.path.parent()
                    {
                        let _ = std::fs::remove_dir(dir);
                    }
                }
            }
        }
        undo.save(&manifest_path)?;
        if kept_entries.is_empty() {
            std::fs::remove_file(&manifest_path)?;
        } else {
            let left = Manifest {
                files: kept_entries.clone(),
                ..manifest.clone()
            };
            atomic_write(
                &manifest_path,
                serde_json::to_string_pretty(&left)?.as_bytes(),
            )?;
        }
        Ok(())
    })();
    if let Err(e) = done {
        let errors = undo.rollback();
        if errors.is_empty() {
            return Err(e.context("every file was put back as it was"));
        }
        anyhow::bail!("{e:#}; these could not be put back: {}", errors.join("; "));
    }
    if touches_units {
        reload_or_rollback(host, undo)?;
    }
    Ok(Undone::Done {
        removed,
        restored,
        kept,
        reloaded: touches_units,
    })
}

// ── Drift ──────────────────────────────────────────────────────────────────

/// How a recorded file compares with what blut wrote.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FileDrift {
    /// The slice.
    pub unit: String,
    /// The file.
    pub path: PathBuf,
    /// The sha256 recorded.
    pub recorded: String,
    /// `match`, `edited`, `missing` or `unreadable`.
    pub state: &'static str,
    /// The sha256 found, or why it could not be read.
    pub found: Option<String>,
}

/// Each file of `manifest` against the disk.
pub(crate) fn drift(manifest: &Manifest) -> Vec<FileDrift> {
    manifest
        .files
        .iter()
        .map(|e| {
            let (state, found) = match read_opt(&e.path) {
                Ok(Some(bytes)) => {
                    let sha = sha256_hex(&bytes);
                    (if sha == e.sha256 { "match" } else { "edited" }, Some(sha))
                }
                Ok(None) => ("missing", None),
                Err(err) => ("unreadable", Some(err.to_string())),
            };
            FileDrift {
                unit: e.unit.clone(),
                path: e.path.clone(),
                recorded: e.sha256.clone(),
                state,
                found,
            }
        })
        .collect()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::host_setup::plan::OnDisk;
    use crate::host_setup::probe::HostProbe;
    use std::os::unix::fs::PermissionsExt as _;

    const BROKER: &str = include_str!("../../tests/fixtures/host_setup/broker.toml");

    /// Logs each call to `$dir/systemctl.log`; fails while
    /// `$dir/reload-fails` exists.
    const SHIM: &str = "#!/bin/sh\n\
        printf '%s\\n' \"$*\" >> '@DIR@/systemctl.log'\n\
        [ -e '@DIR@/reload-fails' ] && { echo 'Failed to reload' >&2; exit 1; }\n\
        exit 0\n";

    /// Says `answer` and keeps what it was shown. Tests only.
    struct FakeConsent {
        answer: bool,
        shown: Vec<String>,
    }

    impl Consent for FakeConsent {
        fn confirm(&mut self, what: &str) -> anyhow::Result<bool> {
            self.shown.push(what.to_string());
            Ok(self.answer)
        }
    }

    fn yes() -> FakeConsent {
        FakeConsent {
            answer: true,
            shown: Vec::new(),
        }
    }

    struct Host {
        dir: tempfile::TempDir,
        paths: HostPaths,
    }

    impl Host {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let shim = dir.path().join("systemctl");
            std::fs::write(
                &shim,
                SHIM.replace("@DIR@", &dir.path().display().to_string()),
            )
            .unwrap();
            std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
            let paths = HostPaths {
                unit_dir: dir.path().join("xdg-config/systemd/user"),
                state_dir: dir.path().join("xdg-state/blut"),
                systemctl: shim.into_os_string(),
            };
            Self { dir, paths }
        }

        fn plan(&self) -> Plan {
            let cfg = toml::from_str::<crate::config::broker::BrokerConfig>(BROKER)
                .unwrap()
                .protect;
            let disk = OnDisk::read(&self.paths.unit_dir, &cfg).unwrap();
            plan::plan(&HostProbe::default(), &cfg, &disk)
        }

        fn calls(&self) -> Vec<String> {
            std::fs::read_to_string(self.dir.path().join("systemctl.log"))
                .unwrap_or_default()
                .lines()
                .map(str::to_string)
                .collect()
        }

        fn drop_in(&self, unit: &str) -> PathBuf {
            plan::drop_in_path(&self.paths.unit_dir, unit)
        }

        fn write(&self, path: &Path, text: &str) {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn read(&self, path: &Path) -> Option<String> {
            std::fs::read_to_string(path).ok()
        }

        fn apply(&self) -> Applied {
            apply(&self.plan(), &self.paths, Some(262), &mut yes()).unwrap()
        }

        /// No temp file is left anywhere under the host.
        fn assert_no_temp_files(&self) {
            fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
                for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        walk(&p, out);
                    } else if p.to_string_lossy().contains(".blut-tmp-") {
                        out.push(p);
                    }
                }
            }
            let mut left = Vec::new();
            walk(self.dir.path(), &mut left);
            assert!(left.is_empty(), "temp files left: {left:?}");
        }
    }

    const OWNER_TEXT: &str = "[Slice]\nIOWeight=7\n";

    #[test]
    fn apply_writes_atomically_records_a_manifest_and_reloads_once() {
        let host = Host::new();
        let app = host.drop_in("app.slice");
        host.write(&app, OWNER_TEXT);
        let plan = host.plan();
        let mut consent = yes();
        let applied = apply(&plan, &host.paths, Some(262), &mut consent).unwrap();

        assert_eq!(consent.shown.len(), 1, "asked once");
        for f in &plan.files {
            assert!(!f.diff.is_empty());
            for line in f.diff.lines() {
                assert!(
                    consent.shown[0].contains(&format!("  {line}\n")),
                    "the diff is shown again: {line}"
                );
            }
        }
        assert!(consent.shown[0].contains(&format!("plan sha256:{}", plan.sha256)));
        let Applied::Written {
            files,
            backups,
            manifest,
        } = applied
        else {
            panic!("{applied:?}");
        };
        assert_eq!(files.len(), 3);
        assert_eq!(backups, [backup_path(&app)]);
        for f in &plan.files {
            assert_eq!(host.read(&f.path).as_deref(), Some(f.text.as_str()));
        }
        assert_eq!(host.read(&backup_path(&app)).as_deref(), Some(OWNER_TEXT));
        assert_eq!(host.calls(), ["--user daemon-reload"], "exactly one reload");
        host.assert_no_temp_files();

        let m = read_manifest(&manifest).unwrap().unwrap();
        assert_eq!(manifest, host.paths.state_dir.join(MANIFEST));
        assert_eq!(m.schema, MANIFEST_SCHEMA);
        assert_eq!(m.blut_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(m.systemd_version, Some(262));
        assert_eq!(m.plan_sha256, plan.sha256);
        assert!(m.written_unix_ms > 0);
        let app_entry = m.files.iter().find(|e| e.path == app).unwrap();
        assert_eq!(
            app_entry.previous_sha256,
            Some(sha256_hex(OWNER_TEXT.as_bytes()))
        );
        assert_eq!(app_entry.backup, Some(backup_path(&app)));
        assert!(!app_entry.created_dir);
        let session = m.files.iter().find(|e| e.unit == "session.slice").unwrap();
        assert_eq!(session.previous_sha256, None);
        assert_eq!(session.backup, None);
        assert!(session.created_dir);
        for e in &m.files {
            assert_eq!(
                Some(e.sha256.clone()),
                std::fs::read(&e.path).ok().map(|b| sha256_hex(&b))
            );
        }
        assert!(drift(&m).iter().all(|d| d.state == "match"));
    }

    #[test]
    fn a_second_apply_has_nothing_to_do_and_does_not_reload() {
        let host = Host::new();
        host.apply();
        let mut consent = yes();
        let again = apply(&host.plan(), &host.paths, Some(262), &mut consent).unwrap();
        assert_eq!(again, Applied::NothingToDo);
        assert!(consent.shown.is_empty(), "nothing to ask");
        assert_eq!(host.calls().len(), 1, "no second reload");
    }

    #[test]
    fn a_refused_reload_rolls_back_every_file() {
        let host = Host::new();
        let app = host.drop_in("app.slice");
        host.write(&app, OWNER_TEXT);
        std::fs::write(host.dir.path().join("reload-fails"), "").unwrap();
        let err = apply(&host.plan(), &host.paths, Some(262), &mut yes()).unwrap_err();
        assert!(err.to_string().contains("put back"), "{err:#}");

        assert_eq!(host.read(&app).as_deref(), Some(OWNER_TEXT));
        assert!(!backup_path(&app).exists(), "the backup is gone again");
        for unit in ["session.slice", "background.slice"] {
            assert!(!host.drop_in(unit).exists(), "{unit}");
            assert!(
                !host.drop_in(unit).parent().unwrap().exists(),
                "{unit}.d removed"
            );
        }
        assert!(!host.paths.manifest_path().exists());
        assert_eq!(
            host.calls(),
            ["--user daemon-reload", "--user daemon-reload"],
            "the reload, then one more after the rollback"
        );
        host.assert_no_temp_files();
    }

    #[test]
    fn a_declined_consent_writes_nothing() {
        let host = Host::new();
        let mut no = FakeConsent {
            answer: false,
            shown: Vec::new(),
        };
        let out = apply(&host.plan(), &host.paths, None, &mut no).unwrap();
        assert_eq!(out, Applied::Declined);
        assert!(!host.paths.unit_dir.exists());
        assert!(!host.paths.manifest_path().exists());
        assert!(host.calls().is_empty());
    }

    #[test]
    fn a_file_changed_after_the_plan_is_refused() {
        let host = Host::new();
        let plan = host.plan();
        host.write(&host.drop_in("app.slice"), OWNER_TEXT);
        let err = apply(&plan, &host.paths, None, &mut yes()).unwrap_err();
        assert!(err.to_string().contains("changed since the plan"), "{err}");
        assert!(host.calls().is_empty());
    }

    #[test]
    fn undo_removes_only_matching_files_keeps_edits_and_restores_backups() {
        let host = Host::new();
        let app = host.drop_in("app.slice");
        host.write(&app, OWNER_TEXT);
        host.apply();
        let session = host.drop_in("session.slice");
        let edited = format!("{}CPUWeight=500\n", host.read(&session).unwrap());
        std::fs::write(&session, &edited).unwrap();

        let m = read_manifest(&host.paths.manifest_path()).unwrap().unwrap();
        let states: Vec<(&str, &str)> = drift(&m)
            .iter()
            .map(|d| {
                (
                    if d.unit == "session.slice" {
                        "session"
                    } else {
                        "other"
                    },
                    d.state,
                )
            })
            .collect();
        assert!(states.contains(&("session", "edited")), "{states:?}");

        let mut consent = yes();
        let out = undo(&host.paths, &mut consent).unwrap();
        let Undone::Done {
            removed,
            restored,
            kept,
            reloaded,
        } = out
        else {
            panic!("{out:?}");
        };
        assert!(reloaded);
        assert_eq!(restored, std::slice::from_ref(&app));
        assert_eq!(removed, [host.drop_in("background.slice")]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].path, session);
        assert!(kept[0].why.contains("edited"));
        assert!(consent.shown[0].contains("keep "));

        assert_eq!(host.read(&app).as_deref(), Some(OWNER_TEXT));
        assert!(!backup_path(&app).exists());
        assert!(!host.drop_in("background.slice").exists());
        assert!(!host.drop_in("background.slice").parent().unwrap().exists());
        assert_eq!(
            host.read(&session).as_deref(),
            Some(edited.as_str()),
            "the edit is kept"
        );
        let left = read_manifest(&host.paths.manifest_path()).unwrap().unwrap();
        assert_eq!(left.files.len(), 1, "the kept file stays recorded");
        assert_eq!(host.calls().len(), 2, "apply's reload and undo's");

        // Nothing of blut's left: a second undo changes no unit and does
        // not reload.
        let again = undo(&host.paths, &mut yes()).unwrap();
        assert!(
            matches!(
                again,
                Undone::Done {
                    reloaded: false,
                    ..
                }
            ),
            "{again:?}"
        );
        assert_eq!(host.calls().len(), 2);
        host.assert_no_temp_files();
    }

    #[test]
    fn undo_without_a_manifest_does_nothing() {
        let host = Host::new();
        assert_eq!(
            undo(&host.paths, &mut yes()).unwrap(),
            Undone::NothingToUndo
        );
        assert!(host.calls().is_empty());
    }

    #[test]
    fn drift_reports_edited_and_missing_files() {
        let host = Host::new();
        host.apply();
        std::fs::write(host.drop_in("app.slice"), "edited\n").unwrap();
        std::fs::remove_file(host.drop_in("background.slice")).unwrap();
        let m = read_manifest(&host.paths.manifest_path()).unwrap().unwrap();
        let mut states: Vec<(String, &str)> =
            drift(&m).into_iter().map(|d| (d.unit, d.state)).collect();
        states.sort();
        assert_eq!(
            states,
            [
                ("app.slice".to_string(), "edited"),
                ("background.slice".to_string(), "missing"),
                ("session.slice".to_string(), "match"),
            ]
        );
    }
}
