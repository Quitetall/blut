// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The installed cookbooks. Installing pins a copy of a folder; it runs
//! nothing. Written by package CF-catalog, except for [`read_installed`].

use blut_types::cookbook::{INSTALLED_SCHEMA, InstalledCookbooks};

use crate::error::{Result, TrainError};

/// The installed cookbooks, from [`crate::paths::cookbooks_file`].
///
/// Without the file there are none. A file that cannot be read is an error and
/// not an empty list: `blut cache prune` removes the code of every cookbook
/// that is not on it.
pub fn read_installed() -> anyhow::Result<InstalledCookbooks> {
    Ok(read(&crate::paths::cookbooks_file()?)?)
}

fn read(path: &std::path::Path) -> Result<InstalledCookbooks> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(InstalledCookbooks::new(Vec::new()));
        }
        Err(source) => {
            let path = path.to_path_buf();
            return Err(TrainError::Io { path, source });
        }
    };
    let installed: InstalledCookbooks = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("parse {}: {e}", path.display())))?;
    if installed.schema != INSTALLED_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', not {INSTALLED_SCHEMA}",
            path.display(),
            installed.schema
        )));
    }
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::cookbook::InstalledCookbook;

    #[test]
    fn absent_is_empty_and_corrupt_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cookbooks.json");
        assert!(read(&path).unwrap().entries.is_empty());
        assert!(!path.exists(), "reading creates nothing");

        let one = InstalledCookbook::new("tinyclf", "/src/tinyclf", "sha256:00", "11", 1);
        let installed = InstalledCookbooks::new(vec![one]);
        std::fs::write(&path, serde_json::to_vec(&installed).unwrap()).unwrap();
        assert_eq!(read(&path).unwrap(), installed);

        let other_schema = r#"{"schema":"blut.cookbooks-installed/v9","entries":[]}"#;
        for bad in ["", "{", "[]", r#"{"entries":[]}"#, other_schema] {
            std::fs::write(&path, bad).unwrap();
            assert!(read(&path).is_err(), "{bad:?}");
        }
    }
}
