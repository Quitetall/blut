// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cookbooks from a manifest, format v0.1, and the node they lower to
//! (docs/EXPERIMENTS.md, D15 to D20).
//!
//! A cookbook is a folder with a `blut-cookbook.toml` that says how to run its
//! programs. It does not depend on BLUT, and BLUT loads none of its code. A
//! script that an experiment trains uses the same declaration, [`NodeDecl`].
//!
//! - the manifest a person writes: [`CookbookManifest`];
//! - what is pinned: [`CodeSnapshot`], [`EnvSnapshot`], [`DataPin`];
//! - the node a plan stores: [`NodeArgs`], the arguments of the engine's
//!   stages [`NODE_STAGE`] and [`NODE_GPU_STAGE`];
//! - what a node leaves behind: [`NodeOutputFile`].
//!
//! The manifest parser refuses unknown keys through mirrors of these types
//! (package CF-manifest); the types themselves ignore them. The conventions of
//! [`crate::experiment`] apply.
//!
//! wasm32-safe: no filesystem, clocks or threads.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::builder::is_default;
use crate::experiment::is_valid_exp_name;

/// Schema tag of `blut-cookbook.toml`.
pub const COOKBOOK_SCHEMA: &str = "blut.cookbook/v0.1";
/// The manifest's file name.
pub const COOKBOOK_FILE: &str = "blut-cookbook.toml";
/// Schema tag of a [`NodeOutputFile`].
pub const NODE_OUTPUT_SCHEMA: &str = "blut.node-output/v1";
/// The name of the file a node's output directory describes itself with.
pub const NODE_OUTPUT_FILE: &str = "blut-node.json";
/// Schema tag of a [`CodeSnapshot`].
pub const CODE_SNAPSHOT_SCHEMA: &str = "blut.code-snapshot/v1";
/// Schema tag of an [`EnvSnapshot`].
pub const ENV_SNAPSHOT_SCHEMA: &str = "blut.env-snapshot/v1";
/// Schema tag of [`InstalledCookbooks`].
pub const INSTALLED_SCHEMA: &str = "blut.cookbooks-installed/v1";
/// The kind of an output that holds raw per-item scores.
pub const ITEMS_KIND: &str = "blut.items";
/// The engine recipe that runs one node.
pub const NODE_RECIPE: &str = "node";
/// The engine stage that runs a node.
pub const NODE_STAGE: &str = "node";
/// The same, holding GPU devices.
pub const NODE_GPU_STAGE: &str = "node_gpu";
/// The cookbook part of a script's node id: `exp-<experiment>`. No cookbook
/// may start with it.
pub const SCRIPT_COOKBOOK_PREFIX: &str = "exp-";
/// Manifest keys that v0.1 refuses by name, so a later version can use them.
pub const RESERVED_KEYS: &[&str] = &[
    "service", "hosts", "image", "ui", "replaces", "predict", "optional", "many", "stdout",
];
/// No argument may have this name: a PlanSpec puts a node's bindings there.
pub const RESERVED_ARG: &str = "in";
/// Names the directory a program writes its outputs into.
pub const ENV_OUT_DIR: &str = "BLUT_OUT_DIR";
/// Set to `1` during a preflight's smoke run.
pub const ENV_SMOKE: &str = "BLUT_SMOKE";

// ── names ───────────────────────────────────────────────────────────

/// `[a-z0-9][a-z0-9_-]{0,62}`.
fn is_slug(name: &str) -> bool {
    (1..=63).contains(&name.len())
        && !name.starts_with(['-', '_'])
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Whether `name` can name a cookbook: a lower-case letter or digit, then up
/// to 62 of `a-z 0-9 _ -`, not starting with [`SCRIPT_COOKBOOK_PREFIX`].
pub fn is_valid_cookbook_name(name: &str) -> bool {
    is_slug(name) && !name.starts_with(SCRIPT_COOKBOOK_PREFIX)
}

/// Whether `id` can name a node within its cookbook: as a cookbook name, any
/// prefix allowed.
pub fn is_valid_node_id(id: &str) -> bool {
    is_slug(id)
}

/// `<cookbook>.<node>`: how a plan names a node.
pub fn node_ref(cookbook: &str, node: &str) -> String {
    format!("{cookbook}.{node}")
}

/// The cookbook and node of a [`node_ref`], split at the last dot. The
/// cookbook part may also be `exp-<experiment>`, which names a script.
pub fn parse_node_ref(reference: &str) -> Option<(&str, &str)> {
    let (cookbook, node) = reference.rsplit_once('.')?;
    let known = is_valid_cookbook_name(cookbook)
        || cookbook
            .strip_prefix(SCRIPT_COOKBOOK_PREFIX)
            .is_some_and(is_valid_exp_name);
    (known && is_valid_node_id(node)).then_some((cookbook, node))
}

// ── the manifest ────────────────────────────────────────────────────

/// The type of a declared argument.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArgType {
    /// An integer.
    Int,
    /// A number.
    Float,
    /// Text.
    Str,
    /// A flag.
    Bool,
    /// Several values, `--name a b c`.
    List,
    /// Any JSON, passed as one argument.
    Json,
}

/// One declared argument.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArgDecl {
    /// Its type.
    #[serde(rename = "type")]
    pub ty: ArgType,
    /// Its value when none is given. Without one it is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    /// The flag that turns it off, such as `--no-amp` (bool only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off: Option<String>,
    /// The values it may take. Empty allows any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<Value>,
    /// The smallest allowed number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// The largest allowed number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// One line about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
}

impl ArgDecl {
    /// A required argument of type `ty`.
    pub fn new(ty: ArgType) -> Self {
        Self {
            ty,
            default: None,
            off: None,
            choices: Vec::new(),
            min: None,
            max: None,
            about: None,
        }
    }

    /// The shorthand `lr = 0.001`: the value is the default and gives the
    /// type.
    pub fn from_scalar(value: Value) -> Self {
        let ty = match &value {
            Value::Bool(_) => ArgType::Bool,
            Value::Number(n) if n.is_f64() => ArgType::Float,
            Value::Number(_) => ArgType::Int,
            Value::String(_) => ArgType::Str,
            Value::Array(_) => ArgType::List,
            Value::Null | Value::Object(_) => ArgType::Json,
        };
        Self::new(ty).with_default(value)
    }
}

builders!(ArgDecl {
    with_default(default: Option<Value>),
    with_off(off: Option<String>),
    with_choices(choices: Vec<Value>),
    with_min(min: Option<f64>),
    with_max(max: Option<f64>),
    with_about(about: Option<String>),
});

/// One declared input.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InputDecl {
    /// The artifact kind it takes.
    pub kind: String,
    /// A small example in the cookbook, for `blut cookbook check --run`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<String>,
}

impl InputDecl {
    /// An input of kind `kind`.
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            sample: None,
        }
    }
}

builders!(InputDecl {
    with_sample(sample: Option<String>),
});

/// One declared output.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OutputDecl {
    /// The artifact kind it is.
    pub kind: String,
    /// Where it is, relative to the output directory. `None` is the output's
    /// name; `.` is the whole directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// A file or folder the program writes in its own copy of the project. It
    /// is moved to `path` after the program exits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The function that rebuilds the model from it, `file.py:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
}

impl OutputDecl {
    /// An output of kind `kind`.
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            path: None,
            from: None,
            loader: None,
        }
    }
}

builders!(OutputDecl {
    with_path(path: Option<String>),
    with_from(from: Option<String>),
    with_loader(loader: Option<String>),
});

/// The interpreter of a cookbook's nodes.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EnvDecl {
    /// What `python` means in `run`: a path in the folder, or a program on
    /// PATH.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    /// A lock file to record and compare with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock: Option<String>,
    /// Editable packages outside the folder that are accepted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow_editable: Vec<String>,
}

impl EnvDecl {
    /// No interpreter.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(EnvDecl {
    with_python(python: Option<String>),
    with_lock(lock: Option<String>),
    with_allow_editable(allow_editable: Vec<String>),
});

/// How to run one program or function: its arguments, inputs, outputs and
/// needs. Exactly one of `run` and `call` is set.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeDecl {
    /// Its name in the cookbook ([`is_valid_node_id`]).
    pub id: String,
    /// One line about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
    /// The program and its arguments, with placeholders. Never a shell string.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run: Vec<String>,
    /// Or a Python function, `module:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<String>,
    /// Its arguments, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, ArgDecl>,
    /// Its inputs, by name.
    #[serde(default, rename = "in", skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, InputDecl>,
    /// Its outputs, by name.
    #[serde(default, rename = "out", skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, OutputDecl>,
    /// Host needs, such as `gpu=1,vram=8G`. A caller may change them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
    /// Names of environment variables to pass. Values are never stored.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_pass: Vec<String>,
    /// Large files in the project, used in place and pinned by hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<String>,
    /// Arguments that make it finish in seconds.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub smoke: BTreeMap<String, Value>,
}

impl NodeDecl {
    /// Node `id`, started as the program `run`.
    pub fn running(id: impl Into<String>, run: Vec<String>) -> Self {
        Self {
            id: id.into(),
            run,
            ..Self::default()
        }
    }

    /// Node `id`, which calls the Python function `call` (`module:function`).
    pub fn calling(id: impl Into<String>, call: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            call: Some(call.into()),
            ..Self::default()
        }
    }

    /// The output that is the model: the only one, else the one named
    /// `model`.
    pub fn model_output(&self) -> Option<(&str, &OutputDecl)> {
        let found = match self.outputs.len() {
            1 => self.outputs.first_key_value(),
            _ => self.outputs.get_key_value("model"),
        };
        found.map(|(name, output)| (name.as_str(), output))
    }
}

builders!(NodeDecl {
    with_about(about: Option<String>),
    with_args(args: BTreeMap<String, ArgDecl>),
    with_inputs(inputs: BTreeMap<String, InputDecl>),
    with_outputs(outputs: BTreeMap<String, OutputDecl>),
    with_needs(needs: Option<String>),
    with_env_pass(env_pass: Vec<String>),
    with_data(data: Vec<String>),
    with_smoke(smoke: BTreeMap<String, Value>),
});

/// `blut-cookbook.toml`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CookbookManifest {
    /// Always [`COOKBOOK_SCHEMA`].
    pub schema: String,
    /// The cookbook's name ([`is_valid_cookbook_name`]).
    pub name: String,
    /// A label for people. Identity is the code snapshot's id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// One line about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<String>,
    /// Files to copy although git ignores them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include: Vec<String>,
    /// Files to leave out of the copy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
    /// The interpreter of its nodes.
    #[serde(default, skip_serializing_if = "is_default")]
    pub env: EnvDecl,
    /// Its nodes.
    #[serde(default, rename = "node")]
    pub nodes: Vec<NodeDecl>,
}

impl CookbookManifest {
    /// Cookbook `name` with `nodes`.
    pub fn new(name: impl Into<String>, nodes: Vec<NodeDecl>) -> Self {
        Self {
            schema: COOKBOOK_SCHEMA.to_string(),
            name: name.into(),
            version: None,
            about: None,
            include: Vec::new(),
            exclude: Vec::new(),
            env: EnvDecl::default(),
            nodes,
        }
    }
}

builders!(CookbookManifest {
    with_version(version: Option<String>),
    with_about(about: Option<String>),
    with_include(include: Vec<String>),
    with_exclude(exclude: Vec<String>),
    with_env(env: EnvDecl),
});

// ── installed cookbooks ─────────────────────────────────────────────

/// One installed cookbook: a pinned copy of a folder.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InstalledCookbook {
    /// The cookbook's name.
    pub name: String,
    /// The folder it was copied from.
    pub source: String,
    /// The id of its code snapshot.
    pub code: String,
    /// SHA-256 of its manifest.
    pub manifest_sha256: String,
    /// The interpreter its nodes run with, as it was found then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    /// When, in Unix seconds.
    pub installed_at: i64,
}

impl InstalledCookbook {
    /// `name`, copied from `source` as snapshot `code` at `installed_at`.
    pub fn new(
        name: impl Into<String>,
        source: impl Into<String>,
        code: impl Into<String>,
        manifest_sha256: impl Into<String>,
        installed_at: i64,
    ) -> Self {
        Self {
            name: name.into(),
            source: source.into(),
            code: code.into(),
            manifest_sha256: manifest_sha256.into(),
            python: None,
            installed_at,
        }
    }
}

builders!(InstalledCookbook {
    with_python(python: Option<String>),
});

/// `cookbooks.json`: the installed cookbooks.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InstalledCookbooks {
    /// Always [`INSTALLED_SCHEMA`].
    pub schema: String,
    /// One entry per cookbook, sorted by name.
    pub entries: Vec<InstalledCookbook>,
}

impl InstalledCookbooks {
    /// `entries`, sorted by name.
    pub fn new(mut entries: Vec<InstalledCookbook>) -> Self {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Self {
            schema: INSTALLED_SCHEMA.to_string(),
            entries,
        }
    }
}

// ── snapshots ───────────────────────────────────────────────────────

/// `sha256:` and the hex digest of `value` as canonical JSON: no whitespace,
/// object keys in byte order.
fn content_id(value: &Value) -> String {
    let mut text = String::new();
    write_canonical(value, &mut text);
    format!(
        "sha256:{}",
        faster_hex::hex_string(&Sha256::digest(text.as_bytes()))
    )
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(object) => {
            let mut keys: Vec<&String> = object.keys().collect();
            keys.sort_unstable();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::from(key.as_str()).to_string());
                out.push(':');
                write_canonical(&object[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// One file of a code snapshot.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeFile {
    /// Its path in the project, with `/` separators.
    pub path: String,
    /// Its permission bits.
    pub mode: u32,
    /// Its size.
    pub bytes: u64,
    /// SHA-256 of its content.
    pub sha256: String,
    /// Where it points, for a symbolic link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
}

impl CodeFile {
    /// The regular file `path`.
    pub fn new(path: impl Into<String>, mode: u32, bytes: u64, sha256: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            mode,
            bytes,
            sha256: sha256.into(),
            link: None,
        }
    }
}

builders!(CodeFile {
    with_link(link: Option<String>),
});

/// Where a code snapshot was taken. Never part of its id.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeOrigin {
    /// The project folder.
    pub root: String,
    /// The git commit it was at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// The git branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// Whether it differed from that commit.
    #[serde(default, skip_serializing_if = "is_default")]
    pub dirty: bool,
}

impl CodeOrigin {
    /// Taken from the folder `root`.
    pub fn new(root: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            commit: None,
            branch: None,
            dirty: false,
        }
    }
}

builders!(CodeOrigin {
    with_commit(commit: Option<String>),
    with_branch(branch: Option<String>),
    with_dirty(dirty: bool),
});

/// The files of a project, copied and named by their content.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CodeSnapshot {
    /// Always [`CODE_SNAPSHOT_SCHEMA`].
    pub schema: String,
    /// [`CodeSnapshot::content_id`] of `files`.
    pub id: String,
    /// The files, sorted by path.
    pub files: Vec<CodeFile>,
    /// Their total size.
    pub bytes: u64,
    /// Where they came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<CodeOrigin>,
}

impl CodeSnapshot {
    /// The snapshot of `files`, in any order.
    pub fn new(mut files: Vec<CodeFile>) -> Self {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Self {
            schema: CODE_SNAPSHOT_SCHEMA.to_string(),
            id: Self::content_id(&files),
            bytes: files.iter().map(|f| f.bytes).sum(),
            files,
            origin: None,
        }
    }

    /// The id of `files`, which are sorted by path: `sha256:` and the SHA-256
    /// of their canonical JSON. It covers nothing else.
    pub fn content_id(files: &[CodeFile]) -> String {
        content_id(&serde_json::json!(files))
    }
}

builders!(CodeSnapshot {
    with_origin(origin: Option<CodeOrigin>),
});

/// One installed package.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PackageRef {
    /// The package.
    pub name: String,
    /// Its version.
    pub version: String,
    /// A digest of its files, for a package installed from a local path: a
    /// rebuild keeps the version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Where an editable package is imported from, as absolute paths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roots: Vec<String>,
}

impl PackageRef {
    /// `name` at `version`.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            source: None,
            roots: Vec::new(),
        }
    }
}

builders!(PackageRef {
    with_source(source: Option<String>),
    with_roots(roots: Vec<String>),
});

/// What a Python environment held. It is a list to compare with, not a copy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EnvSnapshot {
    /// Always [`ENV_SNAPSHOT_SCHEMA`].
    pub schema: String,
    /// [`EnvSnapshot::content_id`] of the interpreter and the packages.
    pub id: String,
    /// The interpreter's version.
    pub python_version: String,
    /// The platform tag.
    pub platform: String,
    /// The packages, sorted by name.
    pub packages: Vec<PackageRef>,
    /// SHA-256 of the lock file. Information, never part of the id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_sha256: Option<String>,
    /// The interpreter's import path. Never part of the id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub python_paths: Vec<String>,
}

impl EnvSnapshot {
    /// The environment of one interpreter with `packages`, in any order.
    pub fn new(
        python_version: impl Into<String>,
        platform: impl Into<String>,
        mut packages: Vec<PackageRef>,
    ) -> Self {
        packages.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
        let (python_version, platform) = (python_version.into(), platform.into());
        Self {
            schema: ENV_SNAPSHOT_SCHEMA.to_string(),
            id: Self::content_id(&python_version, &platform, &packages),
            python_version,
            platform,
            packages,
            lock_sha256: None,
            python_paths: Vec::new(),
        }
    }

    /// The id: `sha256:` and the SHA-256 of the canonical JSON of the version,
    /// the platform, and each package's name, version and source. `packages`
    /// are sorted by name.
    pub fn content_id(python_version: &str, platform: &str, packages: &[PackageRef]) -> String {
        let packages: Vec<Value> = packages
            .iter()
            .map(|p| serde_json::json!({"name": p.name, "version": p.version, "source": p.source}))
            .collect();
        content_id(&serde_json::json!({
            "python_version": python_version,
            "platform": platform,
            "packages": packages,
        }))
    }
}

builders!(EnvSnapshot {
    with_lock_sha256(lock_sha256: Option<String>),
    with_python_paths(python_paths: Vec<String>),
});

/// A data file, used where it is and named by its content.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DataPin {
    /// Relative to the project, or absolute for data outside it.
    pub path: String,
    /// SHA-256 of its content.
    pub sha256: String,
    /// Its size.
    pub bytes: u64,
}

impl DataPin {
    /// The file or folder `path`.
    pub fn new(path: impl Into<String>, sha256: impl Into<String>, bytes: u64) -> Self {
        Self {
            path: path.into(),
            sha256: sha256.into(),
            bytes,
        }
    }
}

// ── the lowered node ────────────────────────────────────────────────

/// Where a node's input comes from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum NodeInput {
    /// An output of one of the nodes this node runs after.
    Member {
        /// Which of them, in edge order.
        index: u32,
        /// Which of its outputs. `None` is its primary one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        port: Option<String>,
        /// The artifact kind.
        kind: String,
    },
    /// A file or folder.
    Path {
        /// Its absolute path.
        path: String,
        /// SHA-256 of its content.
        sha256: String,
        /// The artifact kind.
        kind: String,
    },
}

/// The code that rebuilds a model that is being scored: the arm's, not the
/// suite's.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelCode {
    /// Its code snapshot.
    pub code: String,
    /// The function that rebuilds it, `file.py:function`.
    pub loader: String,
    /// Import folders of that snapshot, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pythonpath: Vec<String>,
}

impl ModelCode {
    /// `loader` in the snapshot `code`.
    pub fn new(code: impl Into<String>, loader: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            loader: loader.into(),
            pythonpath: Vec::new(),
        }
    }
}

builders!(ModelCode {
    with_pythonpath(pythonpath: Vec<String>),
});

/// The limits of a preflight's smoke run.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SmokeSpec {
    /// Running time, in seconds.
    pub max_secs: u32,
    /// Items to score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_items: Option<u32>,
}

impl SmokeSpec {
    /// At most `max_secs`.
    pub fn new(max_secs: u32) -> Self {
        Self {
            max_secs,
            max_items: None,
        }
    }
}

builders!(SmokeSpec {
    with_max_items(max_items: Option<u32>),
});

/// The version [`NodeArgs::new`] writes.
pub const NODE_ARGS_VERSION: u32 = 1;

/// One node with everything it runs pinned: the arguments of the engine's
/// stages [`NODE_STAGE`] and [`NODE_GPU_STAGE`]. A plan stores it, and the
/// cache key and the config fingerprint cover it.
///
/// So it holds no host needs, no run directory and no launch option, and no
/// absolute path but the one of a [`NodeInput::Path`] and of data outside the
/// project. Version 1 is frozen: a new field is optional and left out when
/// unset, or every key moves.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeArgs {
    /// [`NODE_ARGS_VERSION`].
    pub v: u32,
    /// The node ([`node_ref`]).
    pub id: String,
    /// Its code snapshot.
    pub code: String,
    /// Its environment snapshot. `None` without a Python environment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<String>,
    /// The program and its arguments, with placeholders.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run: Vec<String>,
    /// Or the Python function, `module:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<String>,
    /// Import folders of the copy, relative and in order. Empty when it is not
    /// a Python project.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pythonpath: Vec<String>,
    /// The values of its declared arguments.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub args: Map<String, Value>,
    /// The trial's seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Its inputs, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, NodeInput>,
    /// Its outputs, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outputs: BTreeMap<String, OutputDecl>,
    /// The data files it reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<DataPin>,
    /// Names of environment variables to pass.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_pass: Vec<String>,
    /// GPU devices it holds.
    #[serde(default, skip_serializing_if = "is_default")]
    pub gpus: u32,
    /// SHA-256 of the engine helper script that runs it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helper: Option<String>,
    /// The code that rebuilds the model, when it scores one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelCode>,
    /// Set for a smoke run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoke: Option<SmokeSpec>,
}

impl NodeArgs {
    /// Node `id` from the code snapshot `code`.
    pub fn new(id: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            v: NODE_ARGS_VERSION,
            id: id.into(),
            code: code.into(),
            env: None,
            run: Vec::new(),
            call: None,
            pythonpath: Vec::new(),
            args: Map::new(),
            seed: None,
            inputs: BTreeMap::new(),
            outputs: BTreeMap::new(),
            data: Vec::new(),
            env_pass: Vec::new(),
            gpus: 0,
            helper: None,
            model: None,
            smoke: None,
        }
    }
}

builders!(NodeArgs {
    with_env(env: Option<String>),
    with_run(run: Vec<String>),
    with_call(call: Option<String>),
    with_pythonpath(pythonpath: Vec<String>),
    with_args(args: Map<String, Value>),
    with_seed(seed: Option<u64>),
    with_inputs(inputs: BTreeMap<String, NodeInput>),
    with_outputs(outputs: BTreeMap<String, OutputDecl>),
    with_data(data: Vec<DataPin>),
    with_env_pass(env_pass: Vec<String>),
    with_gpus(gpus: u32),
    with_helper(helper: Option<String>),
    with_model(model: Option<ModelCode>),
    with_smoke(smoke: Option<SmokeSpec>),
});

/// One output in a [`NodeOutputFile`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NodeOutputEntry {
    /// The artifact kind.
    pub kind: String,
    /// Where it is, relative to the directory of the file.
    pub path: String,
    /// The function that rebuilds the model from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
}

impl NodeOutputEntry {
    /// An output of kind `kind` at `path`.
    pub fn new(kind: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            path: path.into(),
            loader: None,
        }
    }
}

builders!(NodeOutputEntry {
    with_loader(loader: Option<String>),
});

/// `blut-node.json`, beside a node's outputs: what made them and what is
/// needed to use them elsewhere.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NodeOutputFile {
    /// Always [`NODE_OUTPUT_SCHEMA`].
    pub schema: String,
    /// The node ([`node_ref`]).
    pub node: String,
    /// Its code snapshot.
    pub code: String,
    /// Its environment snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<String>,
    /// Import folders of the code snapshot, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pythonpath: Vec<String>,
    /// The output that is the model ([`NodeDecl::model_output`]). `None` when
    /// a node has several and none is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary: Option<String>,
    /// The outputs, by name.
    pub outputs: BTreeMap<String, NodeOutputEntry>,
}

impl NodeOutputFile {
    /// What `node`, from the code snapshot `code`, wrote.
    pub fn new(
        node: impl Into<String>,
        code: impl Into<String>,
        outputs: BTreeMap<String, NodeOutputEntry>,
    ) -> Self {
        Self {
            schema: NODE_OUTPUT_SCHEMA.to_string(),
            node: node.into(),
            code: code.into(),
            env: None,
            pythonpath: Vec::new(),
            primary: None,
            outputs,
        }
    }
}

builders!(NodeOutputFile {
    with_env(env: Option<String>),
    with_pythonpath(pythonpath: Vec<String>),
    with_primary(primary: Option<String>),
});

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cookbook_and_node_names() {
        for ok in ["tinyclf", "a_b-1", "0"] {
            assert!(is_valid_cookbook_name(ok) && is_valid_node_id(ok), "{ok}");
        }
        for bad in ["", "a.b", "Tiny", "-a", "_a", "a b", &"x".repeat(64)] {
            assert!(
                !is_valid_cookbook_name(bad) && !is_valid_node_id(bad),
                "{bad}"
            );
        }
        assert!(!is_valid_cookbook_name("exp-x"));
        assert!(is_valid_node_id("exp-x"));
    }

    #[test]
    fn node_refs_split_at_the_last_dot() {
        assert_eq!(node_ref("tinyclf", "train"), "tinyclf.train");
        assert_eq!(parse_node_ref("tinyclf.train"), Some(("tinyclf", "train")));
        assert_eq!(
            parse_node_ref("exp-digits.train"),
            Some(("exp-digits", "train"))
        );
        assert_eq!(
            parse_node_ref("exp-Codec_E1.score"),
            Some(("exp-Codec_E1", "score"))
        );
        for bad in [
            "train",
            "a.b.c",
            "Tiny.train",
            "exp-.train",
            "tinyclf.",
            ".train",
        ] {
            assert_eq!(parse_node_ref(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_bare_value_gives_the_type() {
        for (value, ty) in [
            (json!(3000), ArgType::Int),
            (json!(0.001), ArgType::Float),
            (json!("adamw"), ArgType::Str),
            (json!(true), ArgType::Bool),
            (json!([1, 2]), ArgType::List),
            (json!({"a": 1}), ArgType::Json),
        ] {
            let decl = ArgDecl::from_scalar(value.clone());
            assert_eq!((decl.ty, decl.default), (ty, Some(value)));
        }
    }

    #[test]
    fn the_model_output_is_the_only_one_or_the_named_one() {
        let with = |names: &[&str]| {
            NodeDecl::calling("n", "m:f").with_outputs(
                names
                    .iter()
                    .map(|n| (n.to_string(), OutputDecl::new("k")))
                    .collect::<BTreeMap<_, _>>(),
            )
        };
        let name = |decl: &NodeDecl| decl.model_output().map(|(name, _)| name.to_string());
        assert_eq!(name(&with(&["weights"])).as_deref(), Some("weights"));
        assert_eq!(name(&with(&["log", "model"])).as_deref(), Some("model"));
        assert_eq!(name(&with(&["a", "b"])), None);
        assert_eq!(name(&with(&[])), None);
    }

    #[test]
    fn the_manifest_uses_the_format_s_key_names() {
        let manifest: CookbookManifest = serde_json::from_value(json!({
            "schema": "blut.cookbook/v0.1", "name": "tinyclf",
            "node": [{
                "id": "train", "call": "tinyclf:train",
                "args": {"shrink": {"type": "float", "default": 0.0, "min": 0.0}},
                "in": {"data": {"kind": "tinyclf.table", "sample": "samples/train.csv"}},
                "out": {"model": {"kind": "tinyclf.model"}},
            }],
        }))
        .unwrap();
        let node = &manifest.nodes[0];
        assert_eq!(node.args["shrink"].ty, ArgType::Float);
        assert_eq!(node.inputs["data"].kind, "tinyclf.table");
        assert_eq!(node.model_output().unwrap().1.kind, "tinyclf.model");
        let back = serde_json::to_value(&manifest).unwrap();
        assert!(back.get("env").is_none(), "{back}");
        assert_eq!(
            serde_json::from_value::<CookbookManifest>(back).unwrap(),
            manifest
        );
    }

    #[test]
    fn canonical_json_sorts_keys_at_every_depth() {
        let mut text = String::new();
        write_canonical(
            &json!({"b": [1, {"d": null, "c": "\"x\n"}], "a": 1.5}),
            &mut text,
        );
        assert_eq!(text, r#"{"a":1.5,"b":[1,{"c":"\"x\n","d":null}]}"#);
    }

    #[test]
    fn a_code_snapshot_is_named_by_its_files_alone() {
        let files = || {
            vec![
                CodeFile::new("train.py", 0o644, 10, "aa"),
                CodeFile::new("lib/a.py", 0o644, 5, "bb"),
            ]
        };
        let snapshot = CodeSnapshot::new(files());
        assert_eq!(snapshot.files[0].path, "lib/a.py");
        assert_eq!(snapshot.bytes, 15);
        assert!(snapshot.id.starts_with("sha256:") && snapshot.id.len() == 71);

        let mut reversed = files();
        reversed.reverse();
        let origin = CodeOrigin::new("/home/me/digits").with_dirty(true);
        let same = CodeSnapshot::new(reversed).with_origin(origin);
        assert_eq!(same.id, snapshot.id);

        for (i, change) in [
            CodeFile::new("lib/b.py", 0o644, 5, "bb"),
            CodeFile::new("lib/a.py", 0o755, 5, "bb"),
            CodeFile::new("lib/a.py", 0o644, 5, "cc"),
            CodeFile::new("lib/a.py", 0o644, 5, "bb").with_link("b.py".to_string()),
        ]
        .into_iter()
        .enumerate()
        {
            let mut changed = files();
            changed[1] = change;
            assert_ne!(CodeSnapshot::new(changed).id, snapshot.id, "change {i}");
        }
    }

    #[test]
    fn an_environment_is_named_by_its_interpreter_and_packages() {
        let env = |torch: PackageRef| {
            EnvSnapshot::new(
                "3.12.8",
                "linux-x86_64",
                vec![torch, PackageRef::new("numpy", "2.4")],
            )
        };
        let base = env(PackageRef::new("torch", "2.9.0"));
        assert_eq!(base.packages[0].name, "numpy");

        let same = env(PackageRef::new("torch", "2.9.0").with_roots(vec!["/src/torch".into()]))
            .with_lock_sha256("ff".to_string())
            .with_python_paths(vec!["/venv/lib".into()]);
        assert_eq!(same.id, base.id);

        assert_ne!(env(PackageRef::new("torch", "2.10.0")).id, base.id);
        assert_ne!(
            env(PackageRef::new("torch", "2.9.0").with_source("sha256:01".to_string())).id,
            base.id
        );
        let other = EnvSnapshot::new("3.13.0", "linux-x86_64", base.packages.clone());
        assert_ne!(other.id, base.id);
    }

    #[test]
    fn node_inputs_are_tagged_by_where_they_come_from() {
        let member = NodeInput::Member {
            index: 0,
            port: None,
            kind: "tinyclf.model".into(),
        };
        assert_eq!(
            serde_json::to_string(&member).unwrap(),
            r#"{"from":"member","index":0,"kind":"tinyclf.model"}"#
        );
        let path: NodeInput = serde_json::from_value(
            json!({"from": "path", "path": "/d/x.csv", "sha256": "aa", "kind": "k"}),
        )
        .unwrap();
        assert!(matches!(path, NodeInput::Path { .. }));
    }

    #[test]
    fn unset_node_args_are_left_out() {
        assert_eq!(
            serde_json::to_string(&NodeArgs::new("a.b", "sha256:00")).unwrap(),
            r#"{"v":1,"id":"a.b","code":"sha256:00"}"#
        );
    }
}
