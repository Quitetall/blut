// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What a node leaves behind: its outputs, and `blut-node.json` beside them.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, bail};
use blut_types::cookbook::{NODE_OUTPUT_FILE, NODE_OUTPUT_SCHEMA, NodeOutputFile};

/// The `blut-node.json` in `location`. `None` when there is none, as in a
/// checkpoint that a recipe wrote; an unreadable one is an error.
pub fn read_output_file(location: &Path) -> anyhow::Result<Option<NodeOutputFile>> {
    let path = location.join(NODE_OUTPUT_FILE);
    let body = match std::fs::read(&path) {
        Ok(body) => body,
        // `location` may be a file, such as a `.gguf`: nothing is beside it.
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let file: NodeOutputFile =
        serde_json::from_slice(&body).with_context(|| format!("parse {}", path.display()))?;
    if file.schema != NODE_OUTPUT_SCHEMA {
        bail!(
            "{} has schema '{}', not {NODE_OUTPUT_SCHEMA}",
            path.display(),
            file.schema
        );
    }
    Ok(Some(file))
}

/// Where the model in `location` is: the path of the node's primary output, or
/// `location` itself when no node wrote it.
pub fn model_path(location: &Path) -> anyhow::Result<PathBuf> {
    let Some(file) = read_output_file(location)? else {
        return Ok(location.to_path_buf());
    };
    let described = || location.join(NODE_OUTPUT_FILE).display().to_string();
    let Some(primary) = &file.primary else {
        bail!(
            "{} says that none of the outputs of {} is the model; name one `model`",
            described(),
            file.node
        );
    };
    let Some(output) = file.outputs.get(primary) else {
        bail!("{} has no output '{primary}'", described());
    };
    let relative = Path::new(&output.path);
    let stays_inside = relative
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if !stays_inside {
        bail!(
            "{} puts output '{primary}' at '{}', outside its directory",
            described(),
            output.path
        );
    }
    // Rebuilt from its parts, so that `.` gives `location` and not `location/.`.
    Ok(relative
        .components()
        .filter(|part| *part != Component::CurDir)
        .fold(location.to_path_buf(), |path, part| path.join(part)))
}
