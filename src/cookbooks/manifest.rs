// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads and checks `blut-cookbook.toml`, and the same declarations in an
//! experiment or arm file, so a script and a cookbook node obey the same rules.
//! It is the only place that checks a node's declaration.
//!
//! Nothing a manifest names is run: [`load`] reads one file and never starts
//! git, an interpreter or anything from the folder.
//!
//! Every problem is collected before anything is reported, each with its line.
//! An unknown key gets the closest known one; a key in
//! [`RESERVED_KEYS`] is refused by name, so a later version can give it a
//! meaning. The rules are docs/COOKBOOK_FORMAT.md's.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use blut_types::admission::ResourceNeeds;
use blut_types::cookbook::{
    ArgDecl, ArgType, COOKBOOK_FILE, COOKBOOK_SCHEMA, CookbookManifest, EnvDecl, InputDecl,
    NodeDecl, OutputDecl, RESERVED_ARG, RESERVED_KEYS, SCRIPT_COOKBOOK_PREFIX,
    is_valid_cookbook_name, is_valid_node_id,
};
use blut_types::experiment::{Finding, FindingLevel};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use super::argv::{self, Piece, Placeholder};
use crate::recipes::recipe::closest_name;
use crate::secret_names::is_secret_env_name;

/// The manifest schemas this binary reads. A version never changes meaning;
/// an addition makes a new one.
pub const READS: &[&str] = &[COOKBOOK_SCHEMA];

const TOP_KEYS: &[&str] = &[
    "schema", "name", "version", "about", "include", "exclude", "env", "node",
];
const ENV_KEYS: &[&str] = &["python", "lock", "allow_editable"];
const NODE_KEYS: &[&str] = &[
    "id", "about", "run", "call", "args", "in", "out", "needs", "data", "env_pass", "smoke",
];
const ARG_KEYS: &[&str] = &["type", "default", "choices", "min", "max", "off", "about"];
const IN_KEYS: &[&str] = &["kind", "sample"];
const OUT_KEYS: &[&str] = &["kind", "path", "from", "loader"];
const TYPES: &[&str] = &["int", "float", "str", "bool", "list", "json"];

// ── what load gives ─────────────────────────────────────────────────

/// Everything wrong with a manifest, each with its line.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestErrors {
    /// The file; empty when the text came from elsewhere.
    pub file: PathBuf,
    /// One line each.
    pub errors: Vec<String>,
}

impl ManifestErrors {
    /// `errors` in `file`.
    pub fn new(file: impl Into<PathBuf>, errors: Vec<String>) -> Self {
        Self {
            file: file.into(),
            errors,
        }
    }
}

impl fmt::Display for ManifestErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.errors.len();
        let what = if n == 1 { "problem" } else { "problems" };
        if self.file.as_os_str().is_empty() {
            write!(f, "{n} {what}:")?;
        } else {
            write!(f, "{}: {n} {what}:", self.file.display())?;
        }
        for error in &self.errors {
            write!(f, "\n  - {error}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ManifestErrors {}

/// A manifest that is valid, and what a person should still know about it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    /// The manifest.
    pub manifest: CookbookManifest,
    /// Warnings, each with its line.
    pub warnings: Vec<String>,
}

/// Read the manifest of the cookbook at `dir`.
pub fn load(dir: &Path) -> anyhow::Result<CookbookManifest> {
    Ok(load_checked(dir)?.manifest)
}

/// Read the manifest of the cookbook at `dir`, with its warnings. Reads one
/// file and runs nothing.
pub fn load_checked(dir: &Path) -> Result<Loaded, ManifestErrors> {
    let file = dir.join(COOKBOOK_FILE);
    let text = std::fs::read_to_string(&file).map_err(|error| {
        ManifestErrors::new(
            &file,
            vec![format!(
                "cannot read it ({error}); a cookbook is a folder with a {COOKBOOK_FILE}"
            )],
        )
    })?;
    parse(&text).map_err(|mut errors| {
        errors.file = file;
        errors
    })
}

/// Read a manifest from its text.
pub fn parse(text: &str) -> Result<Loaded, ManifestErrors> {
    let mut reader = Reader {
        text,
        errors: Vec::new(),
        warnings: Vec::new(),
    };
    let manifest = reader.manifest();
    if reader.errors.is_empty()
        && let Some(manifest) = manifest
    {
        Ok(Loaded {
            manifest,
            warnings: reader.warnings,
        })
    } else {
        Err(ManifestErrors::new(PathBuf::new(), reader.errors))
    }
}

// ── a TOML tree that keeps its lines ────────────────────────────────

type S<T> = toml::Spanned<T>;

/// A TOML value whose keys and values keep where they were written.
#[derive(Debug, Clone)]
enum Tree {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<S<Tree>>),
    Table(Vec<(S<String>, S<Tree>)>),
}

impl<'de> Deserialize<'de> for Tree {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(TreeVisitor)
    }
}

struct TreeVisitor;

impl<'de> Visitor<'de> for TreeVisitor {
    type Value = Tree;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a TOML value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Tree, E> {
        Ok(Tree::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Tree, E> {
        Ok(Tree::Int(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Tree, E> {
        i64::try_from(v)
            .map(Tree::Int)
            .map_err(|_| E::custom("integer out of range"))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Tree, E> {
        Ok(Tree::Float(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Tree, E> {
        Ok(Tree::Str(v.to_string()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Tree, E> {
        Ok(Tree::Str(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Tree, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<S<Tree>>()? {
            items.push(item);
        }
        Ok(Tree::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Tree, A::Error> {
        let mut entries = Vec::new();
        while let Some(key) = map.next_key::<S<String>>()? {
            let value = map.next_value::<S<Tree>>()?;
            entries.push((key, value));
        }
        Ok(Tree::Table(entries))
    }
}

impl Tree {
    fn type_name(&self) -> &'static str {
        match self {
            Tree::Str(_) => "a string",
            Tree::Int(_) => "an integer",
            Tree::Float(_) => "a number",
            Tree::Bool(_) => "true or false",
            Tree::Array(_) => "a list",
            Tree::Table(_) => "a table",
        }
    }

    /// As a plain TOML value, without its lines.
    fn to_toml(&self) -> toml::Value {
        match self {
            Tree::Str(s) => toml::Value::String(s.clone()),
            Tree::Int(n) => toml::Value::Integer(*n),
            Tree::Float(x) => toml::Value::Float(*x),
            Tree::Bool(b) => toml::Value::Boolean(*b),
            Tree::Array(items) => {
                toml::Value::Array(items.iter().map(|item| item.get_ref().to_toml()).collect())
            }
            Tree::Table(entries) => toml::Value::Table(
                entries
                    .iter()
                    .map(|(k, v)| (k.get_ref().clone(), v.get_ref().to_toml()))
                    .collect(),
            ),
        }
    }
}

/// The 1-based line of byte `offset` in `text`.
fn line_of(text: &str, offset: usize) -> usize {
    text.get(..offset.min(text.len()))
        .map_or(1, |head| head.bytes().filter(|b| *b == b'\n').count() + 1)
}

/// `value` as JSON. Dates and non-finite numbers have no JSON form.
fn json_of(value: &toml::Value) -> Result<Value, String> {
    Ok(match value {
        toml::Value::String(text) => Value::String(text.clone()),
        toml::Value::Integer(n) => Value::from(*n),
        toml::Value::Float(x) => serde_json::Number::from_f64(*x)
            .map(Value::Number)
            .ok_or_else(|| format!("{x} is not a finite number"))?,
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(d) => return Err(format!("{d}: dates are not values here")),
        toml::Value::Array(items) => {
            Value::Array(items.iter().map(json_of).collect::<Result<_, _>>()?)
        }
        toml::Value::Table(table) => Value::Object(
            table
                .iter()
                .map(|(k, v)| Ok((k.clone(), json_of(v)?)))
                .collect::<Result<_, String>>()?,
        ),
    })
}

/// The problem with `key`, if it is unknown or reserved.
fn key_problem(key: &str, known: &[&str]) -> Option<String> {
    if known.contains(&key) {
        return None;
    }
    if RESERVED_KEYS.contains(&key) {
        return Some(format!("'{key}' is reserved and not supported in v0.1"));
    }
    let hint = closest_name(key, known.iter().copied())
        .map(|close| format!("; did you mean `{close}`?"))
        .unwrap_or_default();
    Some(format!("unknown key `{key}`{hint}"))
}

// ── reading the file ────────────────────────────────────────────────

/// Where each part of a node was written.
#[derive(Default)]
struct NodeLines {
    node: usize,
    keys: BTreeMap<String, usize>,
    args: BTreeMap<String, usize>,
    inputs: BTreeMap<String, usize>,
    outputs: BTreeMap<String, usize>,
    smoke: BTreeMap<String, usize>,
    /// `run` was given but refused while reading.
    run_refused: bool,
}

impl NodeLines {
    fn line(&self, loc: &Loc) -> usize {
        let key = |k: &str| self.keys.get(k).copied().unwrap_or(self.node);
        match loc {
            Loc::Node => self.node,
            Loc::Key(k) => key(k),
            Loc::Arg(name) => self.args.get(name).copied().unwrap_or_else(|| key("args")),
            Loc::In(name) => self.inputs.get(name).copied().unwrap_or_else(|| key("in")),
            Loc::Out(name) => self
                .outputs
                .get(name)
                .copied()
                .unwrap_or_else(|| key("out")),
            Loc::Smoke(name) => self
                .smoke
                .get(name)
                .copied()
                .unwrap_or_else(|| key("smoke")),
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    errors: Vec<String>,
    warnings: Vec<String>,
}

impl Reader<'_> {
    fn line<T>(&self, spanned: &S<T>) -> usize {
        line_of(self.text, spanned.span().start)
    }

    fn error_at(&mut self, line: usize, message: impl fmt::Display) {
        self.errors.push(format!("line {line}: {message}"));
    }

    /// The entries of `table`, after refusing its unknown and reserved keys.
    fn entries<'t>(
        &mut self,
        table: &'t [(S<String>, S<Tree>)],
        known: &[&str],
        context: &str,
    ) -> Vec<(&'t str, &'t S<Tree>, usize)> {
        let mut out = Vec::new();
        for (key, value) in table {
            let line = self.line(key);
            match key_problem(key.get_ref(), known) {
                Some(problem) => self.error_at(line, format!("{context}{problem}")),
                None => out.push((key.get_ref().as_str(), value, line)),
            }
        }
        out
    }

    fn string(&mut self, what: &str, value: &S<Tree>) -> Option<String> {
        match value.get_ref() {
            Tree::Str(s) => Some(s.clone()),
            other => {
                let line = self.line(value);
                self.error_at(
                    line,
                    format!("{what} must be a string, not {}", other.type_name()),
                );
                None
            }
        }
    }

    fn strings(&mut self, what: &str, value: &S<Tree>) -> Option<Vec<String>> {
        let Tree::Array(items) = value.get_ref() else {
            let line = self.line(value);
            let found = value.get_ref().type_name();
            self.error_at(
                line,
                format!("{what} must be a list of strings, not {found}"),
            );
            return None;
        };
        let mut out = Vec::new();
        let mut ok = true;
        for item in items {
            match self.string(&format!("each item of {what}"), item) {
                Some(s) => out.push(s),
                None => ok = false,
            }
        }
        ok.then_some(out)
    }

    fn table<'t>(&mut self, what: &str, value: &'t S<Tree>) -> Option<&'t [(S<String>, S<Tree>)]> {
        match value.get_ref() {
            Tree::Table(entries) => Some(entries),
            other => {
                let line = self.line(value);
                self.error_at(
                    line,
                    format!("{what} must be a table, not {}", other.type_name()),
                );
                None
            }
        }
    }

    /// The table `[node.<what>]`, each entry read by `parse`, with its line
    /// kept in `lines`. An entry that cannot be read is an error, and a
    /// `stand_in` takes its place so that `run` naming it is not a second
    /// error; the file is refused anyway.
    fn declared<T>(
        &mut self,
        ctx: &str,
        what: &str,
        value: &S<Tree>,
        lines: &mut BTreeMap<String, usize>,
        parse: fn(&str, &toml::Value) -> Result<T, Vec<String>>,
        stand_in: impl Fn() -> T,
    ) -> BTreeMap<String, T> {
        let mut out = BTreeMap::new();
        let Some(table) = self.table(&format!("{ctx}: [node.{what}]"), value) else {
            return out;
        };
        for (name, decl) in table {
            let line = self.line(name);
            let name = name.get_ref();
            lines.insert(name.clone(), line);
            let decl = parse(name, &decl.get_ref().to_toml()).unwrap_or_else(|errors| {
                for error in errors {
                    self.error_at(line, format!("{ctx}: {error}"));
                }
                stand_in()
            });
            out.insert(name.clone(), decl);
        }
        out
    }

    fn path_inside(&mut self, what: &str, path: &str, line: usize) {
        if let Err(why) = check_inside(path) {
            self.error_at(line, format!("{what} `{path}`: {why}"));
        }
    }

    fn manifest(&mut self) -> Option<CookbookManifest> {
        let root = match toml::from_str::<Tree>(self.text) {
            Ok(Tree::Table(entries)) => entries,
            Ok(_) => {
                self.errors.push("the file is not a TOML table".to_string());
                return None;
            }
            Err(error) => {
                let message = error.message().trim().to_string();
                self.errors.push(match error.span() {
                    Some(span) => format!("line {}: {message}", line_of(self.text, span.start)),
                    None => message,
                });
                return None;
            }
        };

        let mut schema = None;
        let mut name = None;
        let mut version = None;
        let mut about = None;
        let mut include = Vec::new();
        let mut exclude = Vec::new();
        let mut env = EnvDecl::new();
        let mut nodes: Vec<(NodeDecl, NodeLines)> = Vec::new();
        let mut saw_node = false;
        for (key, value, line) in self.entries(&root, TOP_KEYS, "") {
            match key {
                "schema" => schema = self.string("`schema`", value).map(|s| (s, line)),
                "name" => name = self.string("`name`", value).map(|s| (s, line)),
                "version" => version = self.string("`version`", value),
                "about" => about = self.string("`about`", value),
                "include" | "exclude" => {
                    let paths = self.strings(&format!("`{key}`"), value).unwrap_or_default();
                    for path in &paths {
                        self.path_inside(&format!("`{key}`"), path, line);
                    }
                    if key == "include" {
                        include = paths;
                    } else {
                        exclude = paths;
                    }
                }
                "env" => env = self.env(value),
                "node" => {
                    saw_node = true;
                    match value.get_ref() {
                        Tree::Array(items) => {
                            for item in items {
                                if let Some(node) = self.node(item, line) {
                                    nodes.push(node);
                                }
                            }
                        }
                        _ => self.error_at(
                            line,
                            "`node` must be a list of tables: write each node as [[node]]",
                        ),
                    }
                }
                _ => unreachable!("every known key is read"),
            }
        }

        match &schema {
            None => self.errors.push(format!(
                "line 1: `schema` is missing; write schema = \"{COOKBOOK_SCHEMA}\" at the top"
            )),
            Some((schema, line)) if !READS.contains(&schema.as_str()) => {
                let reads: Vec<String> = READS.iter().map(|r| format!("\"{r}\"")).collect();
                self.error_at(
                    *line,
                    format!(
                        "schema = \"{schema}\" is not a version this binary reads; it reads {}",
                        reads.join(", ")
                    ),
                );
            }
            Some(_) => {}
        }
        match &name {
            None => self
                .errors
                .push("line 1: `name` is missing; it is the first half of every node's id".into()),
            Some((name, line)) => {
                if let Err(why) = check_cookbook_name(name) {
                    self.error_at(*line, why);
                }
            }
        }
        if !saw_node {
            self.errors.push(
                "the cookbook declares no node; add at least one [[node]] with an `id`".into(),
            );
        }

        let mut first_line: BTreeMap<String, usize> = BTreeMap::new();
        for (node, lines) in &nodes {
            if node.id.is_empty() {
                continue;
            }
            if let Some(first) = first_line.get(&node.id) {
                let first = *first;
                self.error_at(
                    lines.line(&Loc::Key("id")),
                    format!(
                        "duplicate node id '{}' (first at line {first}); each id is used once",
                        node.id
                    ),
                );
            } else {
                first_line.insert(node.id.clone(), lines.line(&Loc::Key("id")));
            }
        }
        for (node, lines) in &nodes {
            for (loc, finding) in check_node(node, DeclSite::Cookbook, lines.run_refused) {
                let mut text = format!("node '{}': {}", node.id, finding.title);
                if let Some(fix) = &finding.fix {
                    text.push_str(&format!("; {fix}"));
                }
                let text = format!("line {}: {text}", lines.line(&loc));
                match finding.level {
                    FindingLevel::Error => self.errors.push(text),
                    _ => self.warnings.push(text),
                }
            }
        }

        // A schema other than the one read was refused above.
        let (Some(_), Some((name, _))) = (schema, name) else {
            return None;
        };
        Some(
            CookbookManifest::new(name, nodes.into_iter().map(|(node, _)| node).collect())
                .with_version(version)
                .with_about(about)
                .with_include(include)
                .with_exclude(exclude)
                .with_env(env),
        )
    }

    fn env(&mut self, value: &S<Tree>) -> EnvDecl {
        let mut env = EnvDecl::new();
        let Some(table) = self.table("[env]", value) else {
            return env;
        };
        for (key, value, line) in self.entries(table, ENV_KEYS, "[env]: ") {
            match key {
                "python" => {
                    if let Some(python) = self.string("[env] python", value) {
                        if python.contains('/') || python.contains('\\') {
                            self.path_inside("[env] python", &python, line);
                        } else if python.is_empty() {
                            self.error_at(line, "[env] python is empty");
                        }
                        env.python = Some(python);
                    }
                }
                "lock" => {
                    if let Some(lock) = self.string("[env] lock", value) {
                        self.path_inside("[env] lock", &lock, line);
                        env.lock = Some(lock);
                    }
                }
                "allow_editable" => {
                    env.allow_editable = self
                        .strings("[env] allow_editable", value)
                        .unwrap_or_default();
                }
                _ => unreachable!("every known key is read"),
            }
        }
        env
    }

    fn node(&mut self, value: &S<Tree>, header: usize) -> Option<(NodeDecl, NodeLines)> {
        let table = self.table("each [[node]]", value)?;
        let mut lines = NodeLines {
            node: header,
            ..NodeLines::default()
        };
        // A node's line is its `id`, else the first key it has.
        if let Some((key, _)) = table.first() {
            lines.node = self.line(key);
        }
        let mut node = NodeDecl::default();
        let mut had_run = false;
        let entries = self.entries(table, NODE_KEYS, "[[node]]: ");
        for (key, _, line) in &entries {
            lines.keys.insert((*key).to_string(), *line);
        }
        if let Some(line) = lines.keys.get("id") {
            lines.node = *line;
        }
        let context = |node: &NodeDecl| {
            if node.id.is_empty() {
                "[[node]]".to_string()
            } else {
                format!("node '{}'", node.id)
            }
        };
        // Read `id` first so the other messages can name it.
        for (key, value, _) in &entries {
            if *key == "id" {
                node.id = self.string("`id`", value).unwrap_or_default();
            }
        }
        if !lines.keys.contains_key("id") {
            self.error_at(
                lines.node,
                "[[node]] has no `id`; give it one, such as id = \"train\"",
            );
        }
        for (key, value, line) in entries {
            let ctx = context(&node);
            match key {
                "id" => {}
                "about" => node.about = self.string("`about`", value),
                "run" => {
                    had_run = true;
                    match value.get_ref() {
                        Tree::Str(s) => self.error_at(
                            line,
                            format!(
                                "{ctx}: `run` is a string, and nothing passes through a shell; \
                                 write it as a list of words, such as run = {}",
                                as_list_hint(s)
                            ),
                        ),
                        _ => {
                            if let Some(run) = self.strings(&format!("{ctx}: `run`"), value) {
                                if run.is_empty() {
                                    self.error_at(
                                        line,
                                        format!("{ctx}: `run` is empty; name the program first"),
                                    );
                                }
                                node.run = run;
                            }
                        }
                    }
                }
                "call" => node.call = self.string(&format!("{ctx}: `call`"), value),
                "needs" => node.needs = self.string(&format!("{ctx}: `needs`"), value),
                "data" => {
                    node.data = self
                        .strings(&format!("{ctx}: `data`"), value)
                        .unwrap_or_default();
                }
                "env_pass" => {
                    node.env_pass = self
                        .strings(&format!("{ctx}: `env_pass`"), value)
                        .unwrap_or_default();
                }
                "args" => {
                    node.args =
                        self.declared(&ctx, "args", value, &mut lines.args, parse_arg, || {
                            ArgDecl::new(ArgType::Json)
                        });
                }
                "in" => {
                    node.inputs =
                        self.declared(&ctx, "in", value, &mut lines.inputs, parse_input, || {
                            InputDecl::new("invalid")
                        });
                }
                "out" => {
                    node.outputs =
                        self.declared(&ctx, "out", value, &mut lines.outputs, parse_output, || {
                            OutputDecl::new("invalid")
                        });
                }
                "smoke" => {
                    let Some(table) = self.table(&format!("{ctx}: [node.smoke]"), value) else {
                        continue;
                    };
                    for (name, v) in table {
                        let line = self.line(name);
                        let name = name.get_ref();
                        lines.smoke.insert(name.clone(), line);
                        match json_of(&v.get_ref().to_toml()) {
                            Ok(v) => {
                                node.smoke.insert(name.clone(), v);
                            }
                            Err(why) => {
                                self.error_at(line, format!("{ctx}: smoke '{name}': {why}"))
                            }
                        }
                    }
                }
                _ => unreachable!("every known key is read"),
            }
        }
        // A `run` refused above is not also called missing.
        lines.run_refused = had_run && node.run.is_empty();
        Some((node, lines))
    }
}

/// `text`, a shell string, as the list a manifest wants: a hint only.
fn as_list_hint(text: &str) -> String {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| format!("\"{}\"", w.replace('"', "\\\"")))
        .collect();
    format!("[{}]", words.join(", "))
}

/// Why `name` cannot name a cookbook.
fn check_cookbook_name(name: &str) -> Result<(), String> {
    if name.contains('.') {
        return Err(format!(
            "name = \"{name}\" has a dot; the dot separates a cookbook from its node in an id \
             such as {}.train, so write it without one",
            name.replace('.', "-")
        ));
    }
    if name.starts_with(SCRIPT_COOKBOOK_PREFIX) {
        return Err(format!(
            "name = \"{name}\" starts with `{SCRIPT_COOKBOOK_PREFIX}`, which names an \
             experiment's scripts; choose another name"
        ));
    }
    if !is_valid_cookbook_name(name) {
        return Err(format!(
            "name = \"{name}\" is not a cookbook name: use lower-case letters, digits, `-` and \
             `_`, starting with a letter or digit, at most 63 characters"
        ));
    }
    Ok(())
}

/// Whether `path` is absolute on any system: `/x`, `\\x` or `C:...`. The
/// same file reads the same on every host.
fn is_absolute_text(path: &str) -> bool {
    let drive =
        path.len() >= 2 && path.as_bytes()[1] == b':' && path.as_bytes()[0].is_ascii_alphabetic();
    path.starts_with('/') || path.starts_with('\\') || drive
}

/// Why `path` is not a relative path that stays inside its folder.
fn check_inside(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("the path is empty".to_string());
    }
    if path.starts_with('~') {
        return Err("a path here is relative to the folder; `~` is not expanded".to_string());
    }
    if is_absolute_text(path) {
        return Err("must be relative to the folder, not absolute".to_string());
    }
    if path.split(['/', '\\']).any(|part| part == "..") {
        return Err("must stay inside the folder; `..` is not allowed".to_string());
    }
    Ok(())
}

/// The key problems of one entry's table, prefixed with `what`.
fn table_keys(
    table: &toml::map::Map<String, toml::Value>,
    known: &[&str],
    what: &str,
) -> Vec<String> {
    table
        .keys()
        .filter_map(|key| key_problem(key, known).map(|p| format!("{what}: {p}")))
        .collect()
}

fn opt_string(
    table: &toml::map::Map<String, toml::Value>,
    key: &str,
    what: &str,
    errors: &mut Vec<String>,
) -> Option<String> {
    match table.get(key)? {
        toml::Value::String(s) => Some(s.clone()),
        other => {
            errors.push(format!(
                "{what}: `{key}` must be a string, not {}",
                other.type_str()
            ));
            None
        }
    }
}

/// One declared argument: `name = { type, default, ... }`, or just its
/// default.
fn parse_arg(name: &str, value: &toml::Value) -> Result<ArgDecl, Vec<String>> {
    let what = format!("argument '{name}'");
    let toml::Value::Table(table) = value else {
        return match json_of(value) {
            Ok(default) => Ok(ArgDecl::from_scalar(default)),
            Err(why) => Err(vec![format!("{what}: {why}")]),
        };
    };
    let mut errors = table_keys(table, ARG_KEYS, &what);
    let default = match table.get("default").map(json_of).transpose() {
        Ok(default) => default,
        Err(why) => {
            errors.push(format!("{what}: default {why}"));
            None
        }
    };
    let ty = match table.get("type") {
        Some(toml::Value::String(ty)) => match ty.as_str() {
            "int" => Some(ArgType::Int),
            "float" => Some(ArgType::Float),
            "str" => Some(ArgType::Str),
            "bool" => Some(ArgType::Bool),
            "list" => Some(ArgType::List),
            "json" => Some(ArgType::Json),
            other => {
                let hint = closest_name(other, TYPES.iter().copied())
                    .map(|close| format!("; did you mean `{close}`?"))
                    .unwrap_or_default();
                errors.push(format!(
                    "{what}: unknown type `{other}`; the types are {}{hint}",
                    TYPES.join(", ")
                ));
                None
            }
        },
        Some(other) => {
            errors.push(format!(
                "{what}: `type` must be a string, not {}",
                other.type_str()
            ));
            None
        }
        None => match &default {
            Some(default) if !default.is_null() => Some(ArgDecl::from_scalar(default.clone()).ty),
            _ => {
                errors.push(format!(
                    "{what} has no `type` and no default to take it from; add type = \"str\" \
                     (or int, float, bool, list, json)"
                ));
                None
            }
        },
    };
    let number = |key: &str, errors: &mut Vec<String>| match table.get(key) {
        None => None,
        Some(toml::Value::Integer(n)) => Some(*n as f64),
        Some(toml::Value::Float(x)) => Some(*x),
        Some(other) => {
            errors.push(format!(
                "{what}: `{key}` must be a number, not {}",
                other.type_str()
            ));
            None
        }
    };
    let min = number("min", &mut errors);
    let max = number("max", &mut errors);
    let choices = match table.get("choices") {
        None => Vec::new(),
        Some(toml::Value::Array(items)) => match items.iter().map(json_of).collect() {
            Ok(choices) => choices,
            Err(why) => {
                errors.push(format!("{what}: choices: {why}"));
                Vec::new()
            }
        },
        Some(other) => {
            errors.push(format!(
                "{what}: `choices` must be a list, not {}",
                other.type_str()
            ));
            Vec::new()
        }
    };
    let off = opt_string(table, "off", &what, &mut errors);
    let about = opt_string(table, "about", &what, &mut errors);
    match ty {
        Some(ty) if errors.is_empty() => Ok(ArgDecl::new(ty)
            .with_default(default)
            .with_choices(choices)
            .with_min(min)
            .with_max(max)
            .with_off(off)
            .with_about(about)),
        _ => Err(errors),
    }
}

/// One declared input: `name = { kind, sample }`, or just its kind.
fn parse_input(name: &str, value: &toml::Value) -> Result<InputDecl, Vec<String>> {
    let what = format!("input '{name}'");
    match value {
        toml::Value::String(kind) => Ok(InputDecl::new(kind.clone())),
        toml::Value::Table(table) => {
            let mut errors = table_keys(table, IN_KEYS, &what);
            let kind = opt_string(table, "kind", &what, &mut errors);
            let sample = opt_string(table, "sample", &what, &mut errors);
            if kind.is_none() && !table.contains_key("kind") {
                errors.push(format!("{what} has no `kind`"));
            }
            match kind {
                Some(kind) if errors.is_empty() => Ok(InputDecl::new(kind).with_sample(sample)),
                _ => Err(errors),
            }
        }
        other => Err(vec![format!(
            "{what} must be a kind or a table, not {}",
            other.type_str()
        )]),
    }
}

/// One declared output: `name = { kind, path, from, loader }`, or just its
/// kind.
fn parse_output(name: &str, value: &toml::Value) -> Result<OutputDecl, Vec<String>> {
    let what = format!("output '{name}'");
    match value {
        toml::Value::String(kind) => Ok(OutputDecl::new(kind.clone())),
        toml::Value::Table(table) => {
            let mut errors = table_keys(table, OUT_KEYS, &what);
            let kind = opt_string(table, "kind", &what, &mut errors);
            let path = opt_string(table, "path", &what, &mut errors);
            let from = opt_string(table, "from", &what, &mut errors);
            let loader = opt_string(table, "loader", &what, &mut errors);
            if kind.is_none() && !table.contains_key("kind") {
                errors.push(format!("{what} has no `kind`"));
            }
            match kind {
                Some(kind) if errors.is_empty() => Ok(OutputDecl::new(kind)
                    .with_path(path)
                    .with_from(from)
                    .with_loader(loader)),
                _ => Err(errors),
            }
        }
        other => Err(vec![format!(
            "{what} must be a kind or a table, not {}",
            other.type_str()
        )]),
    }
}

/// Read an `args` table: a full declaration per name, or just its default. The
/// error lists everything that is wrong.
pub fn parse_args_table(table: &toml::Value) -> Result<BTreeMap<String, ArgDecl>, Vec<String>> {
    let toml::Value::Table(table) = table else {
        return Err(vec![format!(
            "args must be a table, not {}",
            table.type_str()
        )]);
    };
    let mut out = BTreeMap::new();
    let mut errors = Vec::new();
    for (name, value) in table {
        match parse_arg(name, value) {
            Ok(decl) => {
                out.insert(name.clone(), decl);
            }
            Err(more) => errors.extend(more),
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors)
    }
}

// ── checking a node ─────────────────────────────────────────────────

/// Where a node is declared.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclSite {
    /// In a cookbook, whose paths all stay inside its folder.
    Cookbook,
    /// In an experiment or arm file, which may name data anywhere.
    Experiment,
}

/// Which part of a node a finding is about.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Loc {
    Node,
    Key(&'static str),
    Arg(String),
    In(String),
    Out(String),
    Smoke(String),
}

/// Everything that is wrong with `node`. Empty means it is valid.
pub fn validate_node(node: &NodeDecl, site: DeclSite) -> Vec<Finding> {
    check_node(node, site, false)
        .into_iter()
        .map(|(_, finding)| finding)
        .collect()
}

/// A word: ASCII letters, digits, `_` and `-`, not empty.
fn is_word(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// A kind: `<word>(.<word>)*`.
fn is_kind(kind: &str) -> bool {
    kind.split('.').all(is_word)
}

/// A name for an argument, input or output: it becomes `--NAME`.
fn is_name(name: &str) -> bool {
    is_word(name) && !name.starts_with('-')
}

/// A Python identifier in ASCII.
fn is_identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// An environment variable's name.
fn is_env_name(name: &str) -> bool {
    is_identifier(name)
}

struct Check {
    out: Vec<(Loc, Finding)>,
}

impl Check {
    fn error(&mut self, loc: Loc, code: &str, title: impl Into<String>) -> &mut Finding {
        self.push(loc, code, FindingLevel::Error, title)
    }

    fn warn(&mut self, loc: Loc, code: &str, title: impl Into<String>) -> &mut Finding {
        self.push(loc, code, FindingLevel::Warn, title)
    }

    fn push(
        &mut self,
        loc: Loc,
        code: &str,
        level: FindingLevel,
        title: impl Into<String>,
    ) -> &mut Finding {
        self.out.push((loc, Finding::new(code, level, title)));
        &mut self.out.last_mut().expect("just pushed").1
    }
}

trait Fix {
    fn fix(&mut self, fix: impl Into<String>);
}

impl Fix for Finding {
    fn fix(&mut self, fix: impl Into<String>) {
        self.fix = Some(fix.into());
    }
}

/// The findings of `node`, each with the part it is about. `run_refused`
/// says that `run` was given but could not be read, so it is not also called
/// missing.
fn check_node(node: &NodeDecl, site: DeclSite, run_refused: bool) -> Vec<(Loc, Finding)> {
    let mut c = Check { out: Vec::new() };
    if !node.id.is_empty() && !is_valid_node_id(&node.id) {
        c.error(
            Loc::Key("id"),
            "cookbook.id",
            format!(
                "id '{}' is not a node id: use lower-case letters, digits, `-` and `_`",
                node.id
            ),
        );
    }
    let call = node.call.as_deref();
    match (node.run.is_empty(), call) {
        (false, Some(_)) => {
            c.error(
                Loc::Key("call"),
                "cookbook.run_call",
                "has both `run` and `call`",
            )
            .fix("keep one: `run` starts a program, `call` a Python function");
        }
        (true, None) if !run_refused => {
            c.error(
                Loc::Node,
                "cookbook.run_call",
                "has neither `run` nor `call`",
            )
            .fix("add run = [\"program\", \"{args}\"] or call = \"module:function\"");
        }
        _ => {}
    }

    // Names.
    for name in node.args.keys() {
        if name == RESERVED_ARG {
            c.error(
                Loc::Arg(name.clone()),
                "cookbook.arg_in",
                format!(
                    "no argument may be called `{RESERVED_ARG}`: a plan puts a node's inputs there"
                ),
            )
            .fix("rename it");
        } else if !is_name(name) {
            c.error(
                Loc::Arg(name.clone()),
                "cookbook.name",
                format!("argument '{name}' is not a name: use letters, digits, `_` and `-`"),
            );
        }
    }
    for (kind_of, names, loc) in [
        (
            "input",
            node.inputs.keys().collect::<Vec<_>>(),
            Loc::In as fn(String) -> Loc,
        ),
        ("output", node.outputs.keys().collect(), Loc::Out),
    ] {
        for name in names {
            if !is_name(name) {
                c.error(
                    loc(name.clone()),
                    "cookbook.name",
                    format!("{kind_of} '{name}' is not a name: use letters, digits, `_` and `-`"),
                );
            }
        }
    }

    // Arguments.
    for (name, decl) in &node.args {
        check_arg(&mut c, name, decl, !node.run.is_empty());
    }
    for (name, value) in &node.smoke {
        match node.args.get(name) {
            None => {
                let hint = closest_name(name, node.args.keys().map(String::as_str))
                    .map(|close| format!("; did you mean `{close}`?"))
                    .unwrap_or_default();
                c.error(
                    Loc::Smoke(name.clone()),
                    "cookbook.smoke",
                    format!("smoke names '{name}', which is not a declared argument{hint}"),
                );
            }
            Some(decl) => {
                if let Err(why) = argv::check_value(decl, value) {
                    c.error(
                        Loc::Smoke(name.clone()),
                        "cookbook.smoke",
                        format!("smoke value of '{name}': {why}"),
                    );
                }
            }
        }
    }

    // The command line.
    if !node.run.is_empty() {
        check_run(&mut c, node);
    }
    if let Some(call) = call {
        check_call(&mut c, node, call);
    }

    // Kinds, needs, variables, paths.
    for (name, input) in &node.inputs {
        if !is_kind(&input.kind) {
            c.error(
                Loc::In(name.clone()),
                "cookbook.kind",
                format!(
                    "input '{name}': kind '{}' is not words joined by dots",
                    input.kind
                ),
            );
        }
        if let Some(sample) = &input.sample
            && let Err(why) = check_inside(sample)
        {
            c.error(
                Loc::In(name.clone()),
                "cookbook.path",
                format!("input '{name}': sample `{sample}`: {why}"),
            );
        }
    }
    for (name, output) in &node.outputs {
        if !is_kind(&output.kind) {
            c.error(
                Loc::Out(name.clone()),
                "cookbook.kind",
                format!(
                    "output '{name}': kind '{}' is not words joined by dots",
                    output.kind
                ),
            );
        }
        for (key, path) in [("path", &output.path), ("from", &output.from)] {
            if let Some(path) = path
                && path != "."
                && let Err(why) = check_inside(path)
            {
                c.error(
                    Loc::Out(name.clone()),
                    "cookbook.path",
                    format!("output '{name}': {key} `{path}`: {why}"),
                );
            }
        }
        if let Some(loader) = &output.loader {
            match loader.rsplit_once(':') {
                Some((file, function)) if is_identifier(function) => {
                    if let Err(why) = check_inside(file) {
                        c.error(
                            Loc::Out(name.clone()),
                            "cookbook.path",
                            format!("output '{name}': loader `{loader}`: {why}"),
                        );
                    }
                }
                _ => {
                    c.error(
                        Loc::Out(name.clone()),
                        "cookbook.loader",
                        format!("output '{name}': loader `{loader}` is not `file.py:function`"),
                    );
                }
            }
        }
    }
    if let Some(needs) = &node.needs
        && let Err(error) = needs.parse::<ResourceNeeds>()
    {
        c.error(
            Loc::Key("needs"),
            "cookbook.needs",
            format!("needs '{needs}': {error}"),
        )
        .fix("write it as cpu=1,ram=4G,gpu=1,vram=8G");
    }
    for name in &node.env_pass {
        if is_secret_env_name(name) {
            c.error(
                Loc::Key("env_pass"),
                "cookbook.env_pass",
                format!("env_pass names {name}, which holds a credential or is BLUT's own; it is never passed"),
            )
            .fix("remove it; a program that needs a credential reads it from its own config");
        } else if !is_env_name(name) {
            c.error(
                Loc::Key("env_pass"),
                "cookbook.env_pass",
                format!("env_pass names '{name}', which is not a variable name"),
            );
        }
    }
    for path in &node.data {
        let anywhere =
            site == DeclSite::Experiment && (is_absolute_text(path) || path.starts_with("~/"));
        if !anywhere && let Err(why) = check_inside(path) {
            let fix = match site {
                DeclSite::Cookbook => "a cookbook's data is a file in its folder",
                _ => {
                    "a relative path is inside the project; give an absolute path for data elsewhere"
                }
            };
            c.error(
                Loc::Key("data"),
                "cookbook.path",
                format!("data `{path}`: {why}"),
            )
            .fix(fix);
        }
    }
    c.out
}

fn check_arg(c: &mut Check, name: &str, decl: &ArgDecl, has_run: bool) {
    let loc = || Loc::Arg(name.to_string());
    let number = matches!(decl.ty, ArgType::Int | ArgType::Float);
    if decl.ty == ArgType::Bool {
        match &decl.default {
            None | Some(Value::Null) => {
                c.error(
                    loc(),
                    "cookbook.bool_default",
                    format!("argument '{name}' is a bool without a default"),
                )
                .fix("give it default = false (or true, with an `off` flag)");
            }
            Some(Value::Bool(true)) if has_run && decl.off.is_none() => {
                c.warn(
                    loc(),
                    "cookbook.bool_off",
                    format!(
                        "argument '{name}' defaults to true and has no `off` flag, so setting it \
                         to false will be refused"
                    ),
                )
                .fix(format!(
                    "add off = \"--no-{name}\" (or the program's own flag)"
                ));
            }
            _ => {}
        }
    } else if decl.off.is_some() {
        c.error(
            loc(),
            "cookbook.arg_decl",
            format!("argument '{name}': only a bool has an `off` flag"),
        );
    }
    if let Some(off) = &decl.off
        && off.trim().is_empty()
    {
        c.error(
            loc(),
            "cookbook.arg_decl",
            format!("argument '{name}': `off` is empty"),
        );
    }
    if !number && (decl.min.is_some() || decl.max.is_some()) {
        c.error(
            loc(),
            "cookbook.arg_decl",
            format!("argument '{name}': only an int or a float has `min` and `max`"),
        );
    }
    if let (Some(min), Some(max)) = (decl.min, decl.max)
        && min > max
    {
        c.error(
            loc(),
            "cookbook.arg_decl",
            format!("argument '{name}': min {min} is above max {max}"),
        );
    }
    for choice in &decl.choices {
        if choice.is_null() || !argv::fits_type(decl.ty, choice) {
            c.error(
                loc(),
                "cookbook.arg_decl",
                format!(
                    "argument '{name}': choice {} is not a {}",
                    argv::compact(choice),
                    argv::type_name(decl.ty)
                ),
            );
        }
    }
    if let Some(default) = &decl.default
        && let Err(why) = argv::check_value(decl, default)
    {
        c.error(
            loc(),
            "cookbook.default",
            format!("argument '{name}': the default {why}"),
        );
    }
}

fn check_run(c: &mut Check, node: &NodeDecl) {
    let mut whole_args = false;
    let mut out_dir = false;
    let mut used_args: BTreeSet<String> = BTreeSet::new();
    let mut used_in: BTreeSet<String> = BTreeSet::new();
    let mut used_out: BTreeSet<String> = BTreeSet::new();
    let mut seed = false;
    for (i, element) in node.run.iter().enumerate() {
        let pieces = match argv::pieces(element) {
            Ok(pieces) => pieces,
            Err(why) => {
                c.error(Loc::Key("run"), "cookbook.placeholder", why);
                continue;
            }
        };
        let alone = pieces.len() == 1;
        for piece in &pieces {
            let Piece::Hole(hole) = piece else { continue };
            match hole {
                Placeholder::Args if !alone => {
                    c.error(
                        Loc::Key("run"),
                        "cookbook.args_whole",
                        format!("`{element}`: {{args}} must be an element of its own"),
                    )
                    .fix("write \"{args}\" as its own word, or use {args.NAME} for one value");
                }
                Placeholder::Args if i == 0 => {
                    c.error(
                        Loc::Key("run"),
                        "cookbook.args_whole",
                        "{args} cannot be the program",
                    );
                }
                Placeholder::Args => whole_args = true,
                Placeholder::Arg(name) => {
                    used_args.insert(name.clone());
                    if !node.args.contains_key(name) {
                        c.error(
                            Loc::Key("run"),
                            "cookbook.placeholder",
                            format!("`{element}`: {{args.{name}}} names no declared argument"),
                        );
                    }
                }
                Placeholder::In(name) => {
                    used_in.insert(name.clone());
                    if !node.inputs.contains_key(name) {
                        c.error(
                            Loc::Key("run"),
                            "cookbook.placeholder",
                            format!("`{element}`: {{in.{name}}} names no declared input"),
                        );
                    }
                }
                Placeholder::Out(name) => {
                    used_out.insert(name.clone());
                    if !node.outputs.contains_key(name) {
                        c.error(
                            Loc::Key("run"),
                            "cookbook.placeholder",
                            format!("`{element}`: {{out.{name}}} names no declared output"),
                        );
                    }
                }
                Placeholder::OutDir => out_dir = true,
                Placeholder::Seed => seed = true,
                Placeholder::Engine(name) => {
                    c.error(
                        Loc::Key("run"),
                        "cookbook.placeholder",
                        format!(
                            "`{element}`: {{{name}}} is bound by the engine only; a declaration \
                             may not use it"
                        ),
                    );
                }
            }
        }
    }
    for name in node.inputs.keys() {
        if !used_in.contains(name) {
            c.error(
                Loc::In(name.clone()),
                "cookbook.input_unused",
                format!("input '{name}' does not appear in `run`, so the program never gets it"),
            )
            .fix(format!("add \"{{in.{name}}}\" where the program takes it"));
        }
    }
    for (name, output) in &node.outputs {
        if !used_out.contains(name) && !out_dir && output.from.is_none() {
            c.warn(
                Loc::Out(name.clone()),
                "cookbook.output_unreachable",
                format!(
                    "output '{name}' is not in `run` ({{out.{name}}} or {{out}}) and has no \
                     `from`; the program must find the directory in $BLUT_OUT_DIR"
                ),
            );
        }
    }
    if !whole_args {
        for name in node.args.keys() {
            let by_seed = name == "seed" && seed;
            if !used_args.contains(name) && !by_seed {
                c.error(
                    Loc::Arg(name.clone()),
                    "cookbook.arg_unused",
                    format!(
                        "argument '{name}' never reaches the program: `run` has no {{args}} and \
                         no {{args.{name}}}"
                    ),
                )
                .fix("add \"{args}\" to `run`");
            }
        }
    }
}

fn check_call(c: &mut Check, node: &NodeDecl, call: &str) {
    let valid = call.split_once(':').is_some_and(|(module, function)| {
        module.split('.').all(is_identifier) && is_identifier(function)
    });
    if !valid {
        c.error(
            Loc::Key("call"),
            "cookbook.call",
            format!("call = \"{call}\" is not `module:function`"),
        )
        .fix("name an importable module and a function in it, such as \"tinyclf:train\"");
    }
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let all = node
        .args
        .keys()
        .map(|n| (n, "argument", Loc::Arg(n.clone())))
        .chain(node.inputs.keys().map(|n| (n, "input", Loc::In(n.clone()))))
        .chain(
            node.outputs
                .keys()
                .map(|n| (n, "output", Loc::Out(n.clone()))),
        );
    for (name, kind_of, loc) in all {
        if let Some(first) = seen.get(name.as_str()).copied() {
            c.error(
                loc,
                "cookbook.call_names",
                format!(
                    "{kind_of} '{name}' has the name of an {first}; with `call` every argument, \
                     input and output is a keyword argument, so each name must be different"
                ),
            );
            continue;
        }
        seen.insert(name.as_str(), kind_of);
        if !is_identifier(name) && name != RESERVED_ARG {
            c.error(
                loc,
                "cookbook.name",
                format!(
                    "{kind_of} '{name}' is not a Python name, and with `call` it is a keyword \
                     argument"
                ),
            )
            .fix("use letters, digits and `_`");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_keeps_the_line_of_nested_keys() {
        let text = "a = 1\n[[node]]\nid = \"x\"\n[node.args]\nlr = 0.1\n";
        let Tree::Table(root) = toml::from_str::<Tree>(text).unwrap() else {
            panic!()
        };
        let (_, node) = root.iter().find(|(k, _)| k.get_ref() == "node").unwrap();
        let Tree::Array(nodes) = node.get_ref() else {
            panic!()
        };
        let Tree::Table(entries) = nodes[0].get_ref() else {
            panic!()
        };
        let (key, args) = entries.iter().find(|(k, _)| k.get_ref() == "args").unwrap();
        assert_eq!(line_of(text, key.span().start), 4);
        let Tree::Table(args) = args.get_ref() else {
            panic!()
        };
        assert_eq!(line_of(text, args[0].0.span().start), 5);
    }

    #[test]
    fn paths_stay_inside() {
        assert!(check_inside("a/b.csv").is_ok());
        assert!(check_inside("./a").is_ok());
        assert!(check_inside("../a").is_err());
        assert!(check_inside("a/../../b").is_err());
        assert!(check_inside("/etc/passwd").is_err());
        assert!(check_inside("~/x").is_err());
        assert!(check_inside("C:\\x").is_err());
    }

    #[test]
    fn kinds_are_dotted_words() {
        assert!(is_kind("blut.items"));
        assert!(is_kind("exp-digits.model"));
        assert!(!is_kind("a..b"));
        assert!(!is_kind(".a"));
        assert!(!is_kind("a b"));
    }
}
