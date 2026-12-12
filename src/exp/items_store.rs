// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Keeps per-item score files by their digest, written once.
//! Written by package EX-score.
//!
//! A scorecard names its items file by the SHA-256 of its bytes
//! ([`ItemScoresRef::sha256`](blut_types::experiment::ItemScoresRef)). The
//! file is copied out of the eval job into
//! `<exp state dir>/items/<tenant>/<sha256>.jsonl`, so a verdict can be
//! computed again after the job directory is gone. A file there is never
//! replaced, and every read checks its digest: a file that was changed is an
//! error, never a score.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use sha2::{Digest, Sha256};

use crate::tenant::Tenant;

/// The folder under the experiment state directory that holds the files.
pub const ITEMS_DIR: &str = "items";

/// SHA-256 of `bytes`, as 64 lower-case hex digits.
pub fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

fn is_digest(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Where the items file `sha256` of `tenant` is kept under `state_dir`
/// ([`crate::paths::exp_state_dir`]).
pub fn path(state_dir: &Path, tenant: &str, sha256: &str) -> anyhow::Result<PathBuf> {
    let parsed = Tenant::parse(tenant)
        .filter(|_| !tenant.trim().is_empty())
        .with_context(|| format!("'{tenant}' is not a tenant, so it has no items folder"))?;
    if !is_digest(sha256) {
        bail!("'{sha256}' is not a SHA-256 digest");
    }
    let mut dir = state_dir.join(ITEMS_DIR).join(parsed.project());
    if let Some(domain) = parsed.domain() {
        dir = dir.join(domain);
    }
    Ok(dir.join(format!("{sha256}.jsonl")))
}

/// Keep `bytes`, whose SHA-256 must be `sha256`, as the items file of
/// `tenant`. Returns where it is.
///
/// Writing the same bytes twice keeps the first file; a file already there
/// with other bytes is an error, and is left as it is.
pub fn store(
    state_dir: &Path,
    tenant: &str,
    sha256: &str,
    bytes: &[u8],
) -> anyhow::Result<PathBuf> {
    let actual = sha256_hex(bytes);
    if actual != sha256 {
        bail!("an items file has SHA-256 {actual}, not the {sha256} its report names");
    }
    let target = path(state_dir, tenant, sha256)?;
    if target.exists() {
        read(state_dir, tenant, sha256)?;
        return Ok(target);
    }
    let dir = target.parent().expect("an items path has a folder");
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)
        .with_context(|| format!("create a file in {}", dir.display()))?;
    tmp.write_all(bytes)
        .and_then(|()| tmp.as_file().sync_all())
        .with_context(|| format!("write {}", tmp.path().display()))?;
    // A link never replaces what is there: of two writers, one wins and the
    // other finds the same bytes.
    match std::fs::hard_link(tmp.path(), &target) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            read(state_dir, tenant, sha256)?;
            return Ok(target);
        }
        Err(e) => return Err(e).with_context(|| format!("keep {}", target.display())),
    }
    drop(tmp);
    let mut permissions = std::fs::metadata(&target)
        .with_context(|| format!("read {}", target.display()))?
        .permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&target, permissions)
        .with_context(|| format!("make {} read-only", target.display()))?;
    Ok(target)
}

/// The bytes of the items file `sha256` of `tenant`, checked against the
/// digest. A missing file, or one whose bytes changed, is an error.
pub fn read(state_dir: &Path, tenant: &str, sha256: &str) -> anyhow::Result<Vec<u8>> {
    let file = path(state_dir, tenant, sha256)?;
    let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let actual = sha256_hex(&bytes);
    if actual != sha256 {
        bail!(
            "{} was changed: its SHA-256 is {actual}. A scorecard's items are written once; \
             restore the file or score the checkpoint again",
            file.display()
        );
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: &[u8] = b"{\"id\":\"a\",\"scores\":{\"m\":1.0}}\n";

    #[test]
    fn a_file_is_kept_once_and_checked_on_every_read() {
        let dir = tempfile::tempdir().unwrap();
        let sha = sha256_hex(LINE);
        let kept = store(dir.path(), "default", &sha, LINE).unwrap();
        assert_eq!(
            kept,
            dir.path()
                .join("items")
                .join("default")
                .join(format!("{sha}.jsonl"))
        );
        assert_eq!(store(dir.path(), "default", &sha, LINE).unwrap(), kept);
        assert_eq!(read(dir.path(), "default", &sha).unwrap(), LINE);
        assert!(std::fs::metadata(&kept).unwrap().permissions().readonly());

        let err = store(dir.path(), "default", &sha, b"other\n").unwrap_err();
        assert!(err.to_string().contains("not the"), "{err}");

        let mut permissions = std::fs::metadata(&kept).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        std::fs::set_permissions(&kept, permissions).unwrap();
        std::fs::write(&kept, b"tampered\n").unwrap();
        let err = read(dir.path(), "default", &sha).unwrap_err();
        assert!(err.to_string().contains("was changed"), "{err}");
        assert!(store(dir.path(), "default", &sha, LINE).is_err());
    }

    #[test]
    fn tenants_and_digests_are_checked() {
        let dir = tempfile::tempdir().unwrap();
        let sha = sha256_hex(LINE);
        let nested = path(dir.path(), "clinical/icu", &sha).unwrap();
        assert!(nested.ends_with(format!("items/clinical/icu/{sha}.jsonl")));
        assert!(path(dir.path(), "../up", &sha).is_err());
        assert!(path(dir.path(), "", &sha).is_err());
        assert!(path(dir.path(), "default", "../../etc").is_err());
        assert!(path(dir.path(), "default", &sha.to_uppercase()).is_err());
    }
}
