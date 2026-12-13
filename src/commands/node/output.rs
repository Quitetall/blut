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

/// The artifact kind of a node's output directory.
pub const NODE_OUTPUT_KIND: &str = "node.output";

/// What a node produced: its output directory, the outputs in it, and the
/// digest of the directory.
///
/// It names no job, attempt or log, so equal bytes give an equal artifact
/// content id whichever job or attempt wrote them. A
/// [`CommandOutput`](crate::commands::output::CommandOutput) hashes its
/// attempt's log directory, which is why it cannot be the model artifact.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NodeOutput {
    /// The output directory, `<stage dir>/out`. It also holds
    /// `blut-node.json`.
    pub path: PathBuf,
    /// The outputs, by name: kind, path relative to `path`, loader.
    #[serde(with = "entries")]
    pub outputs: std::collections::BTreeMap<String, blut_types::cookbook::NodeOutputEntry>,
    /// [`ContentHash::hash_dir`](crate::framework::artifact::ContentHash::hash_dir)
    /// of `path`.
    pub content_hash: crate::framework::artifact::ContentHash,
}

impl NodeOutput {
    /// The output directory `path`, holding `outputs`, whose bytes hash to
    /// `content_hash`.
    pub fn new(
        path: impl Into<PathBuf>,
        outputs: std::collections::BTreeMap<String, blut_types::cookbook::NodeOutputEntry>,
        content_hash: crate::framework::artifact::ContentHash,
    ) -> Self {
        Self {
            path: path.into(),
            outputs,
            content_hash,
        }
    }

    /// The name of the primary output: the only one, else the one named
    /// `model` (as [`NodeDecl::model_output`](blut_types::cookbook::NodeDecl::model_output)).
    pub fn primary(&self) -> Option<&str> {
        primary_name(self.outputs.keys().map(String::as_str))
    }

    /// Where output `port` is, `None` naming the primary one.
    pub fn port_path(&self, port: Option<&str>) -> anyhow::Result<(PathBuf, &str)> {
        let name = match port {
            Some(name) => name,
            None => self.primary().with_context(|| {
                format!(
                    "the node output in {} has {} outputs and none is named `model`; name the \
                     port",
                    self.path.display(),
                    self.outputs.len()
                )
            })?,
        };
        let entry = self.outputs.get(name).with_context(|| {
            format!(
                "the node output in {} has no output '{name}' (it has: {})",
                self.path.display(),
                self.outputs.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        })?;
        Ok((join_inside(&self.path, &entry.path)?, entry.kind.as_str()))
    }
}

/// The primary of outputs named `names`: the only one, else `model`.
pub(crate) fn primary_name<'a>(names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let names: Vec<&str> = names.collect();
    match names.as_slice() {
        [only] => Some(only),
        several => several.iter().copied().find(|name| *name == "model"),
    }
}

/// `relative` under `base`, refusing a path that leaves it. `.` is `base`.
pub(crate) fn join_inside(base: &Path, relative: &str) -> anyhow::Result<PathBuf> {
    let rel = Path::new(relative);
    let mut path = base.to_path_buf();
    for part in rel.components() {
        match part {
            Component::CurDir => {}
            Component::Normal(part) => path.push(part),
            _ => bail!("'{relative}' is not a path inside {}", base.display()),
        }
    }
    Ok(path)
}

impl crate::framework::artifact::Artifact for NodeOutput {
    const KIND: &'static str = NODE_OUTPUT_KIND;
    const SCHEMA: u32 = 1;

    fn content_hash(&self) -> crate::framework::artifact::ContentHash {
        self.content_hash
    }

    fn primary_path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::cookbook::NodeOutputEntry;
    use std::collections::BTreeMap;

    fn entries(names: &[(&str, &str)]) -> BTreeMap<String, NodeOutputEntry> {
        names
            .iter()
            .map(|(name, path)| (name.to_string(), NodeOutputEntry::new("k", *path)))
            .collect()
    }

    #[test]
    fn the_primary_is_the_only_output_or_the_model() {
        let hash = crate::framework::artifact::ContentHash([0; 32]);
        let one = NodeOutput::new("/o", entries(&[("weights", ".")]), hash);
        assert_eq!(one.primary(), Some("weights"));
        assert_eq!(one.port_path(None).unwrap().0, PathBuf::from("/o"));
        let two = NodeOutput::new("/o", entries(&[("log", "log.txt"), ("model", "m")]), hash);
        assert_eq!(two.primary(), Some("model"));
        assert_eq!(
            two.port_path(Some("log")).unwrap().0,
            PathBuf::from("/o/log.txt")
        );
        let none = NodeOutput::new("/o", entries(&[("a", "a"), ("b", "b")]), hash);
        assert!(none.port_path(None).is_err());
        assert!(none.port_path(Some("c")).is_err());
        let outside = NodeOutput::new("/o", entries(&[("a", "../a")]), hash);
        assert!(outside.port_path(None).is_err());
    }
}

/// The outputs of a [`NodeOutput`], each written as one JSON text. The
/// handle travels as bincode, which cannot read a field that was skipped
/// (`NodeOutputEntry::loader` is skipped when `None`), and the artifact store
/// reads every string of a handle as a possible path under the stage folder:
/// an output path such as `.` or a kind such as `out` would name a folder
/// there. A JSON text names none.
mod entries {
    use std::collections::BTreeMap;

    use blut_types::cookbook::NodeOutputEntry;
    use serde::de::Error as _;
    use serde::ser::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        map: &BTreeMap<String, NodeOutputEntry>,
        to: S,
    ) -> Result<S::Ok, S::Error> {
        map.iter()
            .map(|(name, entry)| Ok((name.as_str(), serde_json::to_string(entry)?)))
            .collect::<Result<BTreeMap<_, _>, serde_json::Error>>()
            .map_err(S::Error::custom)?
            .serialize(to)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        from: D,
    ) -> Result<BTreeMap<String, NodeOutputEntry>, D::Error> {
        BTreeMap::<String, String>::deserialize(from)?
            .into_iter()
            .map(|(name, text)| Ok((name, serde_json::from_str(&text).map_err(D::Error::custom)?)))
            .collect()
    }
}
