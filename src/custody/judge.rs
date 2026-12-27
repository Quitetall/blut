// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge (docs/EXPORT_BOUNDARY.md §3): [`judge_launch`] resolves
//! every leaf of a launch's full argument set against the filesystem and,
//! through [`Authorities`], the registries, and gives the launch its
//! verdict, its reads and grants, and each leaf's class.
//!
//! For each origin's value:
//!
//! 1. a restriction marker anywhere in it ([`super::markers::marked`]) makes
//!    the launch Restricted;
//! 2. every string value and object key is a leaf, read in every form
//!    (`super::forms`);
//! 3. in each form the span finders find what it names: filesystem walks
//!    from every `/`, from `~` and relative to every base (`super::walk`),
//!    `file:` URLs, handles, remote URLs, job ids, hashes and hash
//!    prefixes (`super::spans`), and registry names;
//! 4. every read is judged (`super::resolve`), every `/` and `\` must lie in
//!    an open span, and every word must be a token, a flag, a flag with a
//!    value, a list or call of words, or (in a command's `shell` or `argv`)
//!    a shell operator (`super::spans::grammar_holds`); a shell script, in
//!    each form and an `argv` that runs a shell as a whole, must parse into
//!    the narrow script grammar (`super::shell::script`), and each variable
//!    it reads must be one the stage environment holds that the shell does
//!    not set and that no leaf of the launch spells but as a reference;
//! 5. a config file a read names is parsed and judged as its own origin
//!    (`super::config_files`).
//!
//! Relative text resolves against the launch's working directory, the job's
//! directory, the GUI workspace, each node's working directory, each leaf of
//! any origin, a config's included, that is an existing directory (a `root`
//! in the environment beside a `sub` in the args), and, for a config's
//! leaves, the config's folder (§3.2). When a config names a directory no
//! base was, the judge starts over with it as a base.
//!
//! The judge reads nothing but the filesystem and the stores, writes
//! nothing, and keeps to [`Bounds`]: past any bound, or when a store cannot
//! be read, the launch is Restricted.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::config_files::{self, Config, Format};
use super::engine_fields;
use super::env::{StageEnv, is_argv, is_command};
use super::forms::{self, Expansion, Field, Form, FormError};
use super::resolve::{Judged, Resolver};
use super::spans::{self, Finding, FindingKind};
use super::walk::{self, At, Budget, Exceeded, Fs, Hit, HitKind, Start};
use super::{
    Authorities, Grant, JobScope, Judgement, LaunchBase, LaunchInputs, LeafClass, NameMatch,
    Origin, Read, Reason, ReasonCode, Verdict, markers, shell,
};
use crate::tenant::Tenant;

/// The judge's bounds (§3.6). Past any of them the launch is Restricted
/// (`bound`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// Bytes of string leaves, keys included, over every origin.
    pub string_bytes: usize,
    /// Leaves, over every origin.
    pub leaves: usize,
    /// Candidate spans the finders may produce.
    pub candidates: usize,
    /// Nesting depth of a value.
    pub depth: usize,
    /// Forms of one leaf.
    pub forms: usize,
    /// How long the judge may take.
    pub deadline: Duration,
}

impl Bounds {
    /// The bounds of §3.6: 16 MiB of strings, 65,536 leaves and candidate
    /// spans, depth 256, 16 forms per leaf, 30 s.
    pub const DEFAULT: Self = Self {
        string_bytes: 16 * 1024 * 1024,
        leaves: 65_536,
        candidates: 65_536,
        depth: 256,
        forms: 16,
        deadline: Duration::from_secs(30),
    };
}

impl Default for Bounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What a launch is judged in (§3.2).
#[derive(Clone, Copy, Debug)]
pub struct JudgeBase<'a> {
    /// The bases recorded in `custody.json`: the working directory, home,
    /// GUI workspace and node working directories.
    pub launch: &'a LaunchBase,
    /// The stage environment, for `$NAME`: the launch environment plus the
    /// run-facts variables; a command node's leaves read its own
    /// ([`StageEnv::command`]). Never recorded.
    pub env: &'a StageEnv,
    /// The job judged; its own directory is a base and is open to it.
    pub scope: &'a JobScope,
    pub bounds: Bounds,
}

/// The JSON pointer an object key's leaf is recorded at: its member's
/// pointer followed by `~key`. No member pointer ends that way, because a
/// `~` in a pointer is always escaped as `~0` or `~1`.
pub fn key_pointer(member: &str) -> String {
    format!("{member}~key")
}

/// Judge one launch: its verdict, its grants and reads, and the class of
/// each leaf of `inputs`, keyed by `/<input index><JSON pointer>` (§3.3,
/// §5.2). `tenant` is the launch tenant; `stores` answers for the
/// registries, the lineage index and the jobs.
pub fn judge_launch(
    base: &JudgeBase<'_>,
    inputs: &LaunchInputs,
    tenant: &Tenant,
    stores: &dyn Authorities,
) -> Judgement {
    let mut judge = Judge::new(base, tenant, stores);
    let halted = judge.run(inputs).is_err();
    judge.finish(halted)
}

/// How many times the judge may start over because a config named a
/// directory no base was (§3.2): it reads the launch at most this many
/// times more, and a config that names another such directory in the last
/// reading makes the launch Restricted (`bound`).
const MAX_RESTARTS: usize = 3;

/// A bound was passed: the judge stops.
#[derive(Debug)]
struct Halt;

impl From<Exceeded> for Halt {
    fn from(_: Exceeded) -> Self {
        Self
    }
}

/// One leaf of a value.
#[derive(Debug)]
struct Leaf<'v> {
    pointer: String,
    text: &'v str,
    /// What reads it: a shell script, an `argv` element, or anything else.
    field: Field,
    /// The environment its reader starts with: [`STAGE_ENV`], or a
    /// command node's ([`Judge::envs`]).
    env: usize,
    /// An engine-owned field's (`super::engine_fields`): no command reads
    /// it, so it is classed by its text and names nothing.
    engine: bool,
}

/// The configs the engine writes directly in a job's own directory: its
/// launch, plan, HPO results, provenance, custody record and inputs, trial
/// and Kubernetes plan markers.
const ENGINE_RECORDS: [&str; 8] = [
    crate::cli::launch_options::LAUNCH_FILE,
    "plan.json",
    "hpo.json",
    "provenance.json",
    blut_types::trust::CUSTODY_RECORD,
    blut_types::trust::CUSTODY_INPUTS,
    crate::exp::marker::TRIAL_MARKER_FILE,
    "k8s-plan.json",
];

/// The id of the stage environment in [`Judge::envs`]: what a leaf outside
/// a command node expands from.
const STAGE_ENV: usize = 0;

/// What judging one form found.
#[derive(Clone, Debug, Default)]
struct FormVerdict {
    reads: Vec<Read>,
    grants: Vec<Grant>,
    codes: Vec<ReasonCode>,
    /// Open existing paths it reads that are named as configs, each with
    /// the format its name says.
    files: Vec<(PathBuf, Format)>,
}

/// A config file waiting to be judged.
#[derive(Debug)]
struct PendingConfig {
    path: PathBuf,
    format: Format,
    level: u32,
    origin: Origin,
    pointer: String,
    /// The environment of the leaf that named it: what its reader has.
    env: usize,
    /// Whether the engine reads it as a DAG file: it is the launch's own
    /// (the PlanSpec's name reads it) or a `blut run` operand. Only then
    /// are its engine-owned fields dropped (`config_files::dag_view`).
    engine_reads: bool,
}

struct Judge<'a> {
    launch: &'a LaunchBase,
    stage: &'a StageEnv,
    /// Every environment a leaf's reader starts with: the stage
    /// environment ([`STAGE_ENV`]), then each command node's (§3.2).
    envs: Vec<BTreeMap<String, String>>,
    bounds: Bounds,
    tenant: &'a Tenant,
    resolver: Resolver<'a>,
    fs: Fs,
    budget: Budget,
    bases: Vec<At>,
    reasons: Vec<Reason>,
    reads: Vec<Read>,
    grants: Vec<Grant>,
    leaves: BTreeMap<String, LeafClass>,
    string_bytes: usize,
    leaf_count: usize,
    forms: HashMap<(String, Field, usize), Result<Vec<Form>, FormError>>,
    base_free: HashMap<String, Vec<Hit>>,
    relative: HashMap<(String, At), Vec<Hit>>,
    names: HashMap<String, Option<Vec<NameMatch>>>,
    base_sets: Vec<Vec<At>>,
    verdicts: HashMap<(String, usize, Field, bool), FormVerdict>,
    configs: VecDeque<PendingConfig>,
    configs_seen: HashSet<(PathBuf, Format, usize, bool)>,
    /// The pointers of the current origin's leaves whose config the engine
    /// reads itself ([`engine_fields::engine_reads`]).
    engine_reads: BTreeSet<String>,
    /// Directories the leaves of configs name that no base was.
    config_dirs: Vec<At>,
    /// Every name the inputs' leaves spell outside a `$NAME` reference.
    input_names: HashSet<String>,
    /// The names of this round: the inputs', and the configs' judged.
    spelled: HashSet<String>,
    /// Each variable a script, or any leaf of a command node, reads, with
    /// where it reads it.
    script_reads: Vec<(String, Origin, String)>,
    /// What each script text reads and binds; `None` outside the grammar.
    scripts: HashMap<String, Option<shell::Script>>,
}

impl<'a> Judge<'a> {
    fn new(base: &JudgeBase<'a>, tenant: &'a Tenant, stores: &'a dyn Authorities) -> Self {
        Self {
            launch: base.launch,
            stage: base.env,
            envs: vec![base.env.vars().clone()],
            bounds: base.bounds,
            tenant,
            resolver: Resolver::new(stores, base.scope, tenant),
            fs: Fs::default(),
            budget: Budget {
                deadline: Instant::now() + base.bounds.deadline,
                candidates: base.bounds.candidates,
            },
            bases: Vec::new(),
            reasons: Vec::new(),
            reads: Vec::new(),
            grants: Vec::new(),
            leaves: BTreeMap::new(),
            string_bytes: 0,
            leaf_count: 0,
            forms: HashMap::new(),
            base_free: HashMap::new(),
            relative: HashMap::new(),
            names: HashMap::new(),
            base_sets: Vec::new(),
            verdicts: HashMap::new(),
            configs: VecDeque::new(),
            configs_seen: HashSet::new(),
            engine_reads: BTreeSet::new(),
            config_dirs: Vec::new(),
            input_names: HashSet::new(),
            spelled: HashSet::new(),
            script_reads: Vec::new(),
            scripts: HashMap::new(),
        }
    }

    fn reason(&mut self, code: ReasonCode, origin: Option<&Origin>, pointer: &str) {
        let reason = Reason {
            code,
            origin: origin.cloned(),
            pointer: pointer.to_string(),
        };
        if !self.reasons.contains(&reason) {
            self.reasons.push(reason);
        }
    }

    /// Judge `inputs`: every existing directory a leaf of any origin names
    /// is a base for every leaf. When the configs name a directory no base
    /// was, the judge starts over with it as a base, at most
    /// [`MAX_RESTARTS`] times; its caches carry over.
    fn run(&mut self, inputs: &LaunchInputs) -> Result<(), Halt> {
        let mut origins = Vec::with_capacity(inputs.values.len());
        for (index, (origin, value)) in inputs.values.iter().enumerate() {
            let engine = engine_fields::pointers(origin, value, inputs.stage(index));
            let leaves = self.collect(value, STAGE_ENV, &engine)?;
            let names = self.spelled_names(&leaves);
            self.input_names.extend(names);
            origins.push((index, origin, value, leaves));
        }
        let counted = (self.leaf_count, self.string_bytes);
        let mut named: Vec<At> = Vec::new();
        for _ in 0..=MAX_RESTARTS {
            self.start_round(counted);
            if self.tenant.is_restricted() {
                self.reason(ReasonCode::Tenant, None, "");
            }
            self.locate_bases();
            let mut bases = std::mem::take(&mut self.bases);
            for at in &named {
                if !bases.contains(at) {
                    bases.push(at.clone());
                }
            }
            let leaves: Vec<&Leaf<'_>> = origins
                .iter()
                .flat_map(|(_, _, _, leaves)| leaves)
                .collect();
            self.grow(&mut bases, &leaves)?;
            self.bases = bases;
            for (index, origin, value, leaves) in &origins {
                self.judge_origin(
                    Some(*index),
                    origin,
                    value,
                    leaves,
                    STAGE_ENV,
                    Vec::new(),
                    0,
                )?;
            }
            self.judge_configs()?;
            self.judge_script_reads();
            if self.config_dirs.is_empty() {
                return Ok(());
            }
            named.append(&mut self.config_dirs);
        }
        Err(Halt)
    }

    /// Clear what a round found, keeping the caches; the inputs' leaves
    /// and bytes stay counted (`counted`).
    fn start_round(&mut self, counted: (usize, usize)) {
        (self.leaf_count, self.string_bytes) = counted;
        self.bases.clear();
        self.reasons.clear();
        self.reads.clear();
        self.grants.clear();
        self.leaves.clear();
        self.configs.clear();
        self.configs_seen.clear();
        self.config_dirs.clear();
        self.spelled = self.input_names.clone();
        self.script_reads.clear();
    }

    fn finish(mut self, halted: bool) -> Judgement {
        if halted {
            self.reason(ReasonCode::Bound, None, "");
        }
        let verdict = if self.reasons.is_empty() {
            Verdict::Open
        } else {
            Verdict::Restricted(self.reasons)
        };
        Judgement {
            verdict,
            grants: self.grants,
            reads: self.reads,
            leaves: self.leaves,
        }
    }

    /// Whether the config `path` (canonical) found by the leaf text
    /// `spelled` is a record the engine keeps directly in the job's own
    /// directory ([`ENGINE_RECORDS`]), found by a guess at its name, not
    /// named as a config: a token such as a plan's `launch` key reads
    /// `launch.json` there by its prefix once the job has started, and its
    /// binary path and code hash are not open. Such a record holds what the
    /// launch already says, so it is not parsed (§3.3 item 7). Every other
    /// config in the job's directory, a node's output a later node reads
    /// among them, is.
    fn engine_record(&self, spelled: &str, path: &Path) -> bool {
        if config_files::names_a_config(spelled)
            || !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| ENGINE_RECORDS.contains(&name))
        {
            return false;
        }
        match (
            path.parent().map(std::fs::canonicalize),
            std::fs::canonicalize(&self.resolver.scope().job_dir),
        ) {
            (Some(Ok(parent)), Ok(job_dir)) => parent == job_dir,
            _ => false,
        }
    }

    /// The launch's bases: its working directory, the job's directory (it
    /// may not exist yet), the GUI workspace and each node's working
    /// directory. One that cannot be resolved is a reason.
    fn locate_bases(&mut self) {
        let mut paths = vec![
            self.launch.cwd.clone(),
            self.resolver.scope().job_dir.clone(),
        ];
        paths.extend(self.launch.workspace.clone());
        paths.extend(self.launch.node_cwds.iter().cloned());
        for path in paths {
            if !path.is_absolute() {
                self.reason(ReasonCode::Unresolvable, None, "");
                continue;
            }
            match At::locate(&path) {
                Some(at) if !self.bases.contains(&at) => self.bases.push(at),
                Some(_) => {}
                None => self.reason(ReasonCode::Unresolvable, None, ""),
            }
        }
    }

    /// Every leaf of `value`, within the string, leaf and depth bounds,
    /// read in the environment `env`; every leaf of a command node in the
    /// command's own ([`StageEnv::command`]). Each leaf at or under a
    /// pointer of `engine` is an engine-owned field's.
    fn collect<'v>(
        &mut self,
        value: &'v Value,
        env: usize,
        engine: &BTreeSet<String>,
    ) -> Result<Vec<Leaf<'v>>, Halt> {
        let mut leaves = Vec::new();
        let mut pending = vec![(value, String::new(), 0usize, Field::Plain, env, false)];
        while let Some((value, pointer, depth, field, env, owned)) = pending.pop() {
            if depth > self.bounds.depth {
                return Err(Halt);
            }
            match value {
                Value::String(text) => {
                    self.count(text)?;
                    let field = if field == Field::Argv && shell::holds_commands(text) {
                        Field::Script
                    } else {
                        field
                    };
                    leaves.push(Leaf {
                        pointer,
                        text,
                        field,
                        env,
                        engine: owned,
                    });
                }
                Value::Object(object) => {
                    let env = self.env_of(object, env);
                    for (key, member) in object {
                        let member_pointer = format!("{pointer}/{}", escape(key));
                        self.count(key)?;
                        leaves.push(Leaf {
                            pointer: key_pointer(&member_pointer),
                            text: key,
                            field: Field::Plain,
                            env,
                            engine: owned,
                        });
                        let member_owned = owned || engine.contains(&member_pointer);
                        // A command's `shell` is a script; its `argv` (a node
                        // stage's `run`, AL-E1) is exec'd, or read as a script
                        // when it runs a shell.
                        let field = if key == "shell"
                            || (is_argv(object, key) && argv_runs_shell(member))
                        {
                            Field::Script
                        } else if is_argv(object, key) {
                            Field::Argv
                        } else {
                            Field::Plain
                        };
                        pending.push((member, member_pointer, depth + 1, field, env, member_owned));
                    }
                }
                Value::Array(values) => {
                    // A shell script's or an argv's entries are read as it is.
                    for (i, member) in values.iter().enumerate() {
                        let at = format!("{pointer}/{i}");
                        pending.push((member, at, depth + 1, field, env, owned));
                    }
                }
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }
        leaves.sort_by(|a, b| a.pointer.cmp(&b.pointer));
        Ok(leaves)
    }

    /// Every `argv` of `value` (and node stage's `run`) that runs a shell,
    /// `value` read in the environment `env`: its pointer, its string
    /// entries and the environment its command node starts with
    /// ([`Self::env_of`]), as [`Self::collect`] reads its leaves.
    fn shell_argvs<'v>(
        &mut self,
        value: &'v Value,
        env: usize,
    ) -> Vec<(String, Vec<&'v str>, usize)> {
        let mut found = Vec::new();
        let mut pending = vec![(value, String::new(), env)];
        while let Some((value, pointer, env)) = pending.pop() {
            match value {
                Value::Object(object) => {
                    let env = self.env_of(object, env);
                    for (key, member) in object {
                        let member_pointer = format!("{pointer}/{}", escape(key));
                        if is_argv(object, key)
                            && argv_runs_shell(member)
                            && let Value::Array(entries) = member
                        {
                            found.push((
                                member_pointer.clone(),
                                entries.iter().filter_map(Value::as_str).collect(),
                                env,
                            ));
                        }
                        pending.push((member, member_pointer, env));
                    }
                }
                Value::Array(values) => {
                    for (i, member) in values.iter().enumerate() {
                        pending.push((member, format!("{pointer}/{i}"), env));
                    }
                }
                Value::String(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }
        found
    }

    /// The environment the leaves of `object` are read in: a command
    /// node's own when it is one, else `outer`'s. A command node the stage environment's reader names starts with
    /// what the stage gives it ([`StageEnv::command`]); one a command node
    /// names (a DAG file it hands to `blut run`) with what that node's
    /// environment gives it ([`StageEnv::nested`]).
    fn env_of(&mut self, object: &serde_json::Map<String, Value>, outer: usize) -> usize {
        if !is_command(object) {
            return outer;
        }
        let env = if outer == STAGE_ENV {
            self.stage.command(object)
        } else {
            self.stage.nested(&self.envs[outer], object)
        };
        // A command node is one whatever its environment holds: one handed
        // every variable of the launch still reads only those (§3.3), and
        // a DAG file it runs is read with its environment, not the stage's
        // (D2). So its id is never the stage environment's.
        let known = self
            .envs
            .iter()
            .enumerate()
            .find_map(|(id, known)| (id != STAGE_ENV && *known == env).then_some(id));
        match known {
            Some(id) => id,
            None => {
                self.envs.push(env);
                self.envs.len() - 1
            }
        }
    }

    fn count(&mut self, text: &str) -> Result<(), Halt> {
        self.leaf_count += 1;
        self.string_bytes += text.len();
        if self.leaf_count > self.bounds.leaves || self.string_bytes > self.bounds.string_bytes {
            return Err(Halt);
        }
        Ok(())
    }

    /// Judge one origin's value, whose leaves are `leaves`, read in the
    /// environment `env` (the stage's, or that of the leaf that named a
    /// config); `extra` are bases only it has (a config's folder). Records
    /// each leaf's class when the value is an input (`index`).
    #[allow(clippy::too_many_arguments)]
    fn judge_origin(
        &mut self,
        index: Option<usize>,
        origin: &Origin,
        value: &Value,
        leaves: &[Leaf<'_>],
        env: usize,
        extra: Vec<At>,
        level: u32,
    ) -> Result<(), Halt> {
        if markers::marked(value) {
            self.reason(ReasonCode::Marker, Some(origin), "");
        }
        let mut bases = self.bases.clone();
        for at in &extra {
            if !bases.contains(at) {
                bases.push(at.clone());
            }
        }
        // The launch's bases already hold every directory its inputs name;
        // a config's leaves may name more, which are bases for every leaf.
        let refs: Vec<&Leaf<'_>> = leaves.iter().collect();
        self.grow(&mut bases, &refs)?;
        for at in &bases {
            if !self.bases.contains(at) && !extra.contains(at) && !self.config_dirs.contains(at) {
                self.config_dirs.push(at.clone());
            }
        }
        let set = self.base_set(bases);
        // An argv that runs a shell is read whole too, so a name bound in
        // one entry and read in another is seen (`env D=… sh -c '…$D'`).
        for (pointer, entries, env) in self.shell_argvs(value, env) {
            let text = shell::argv_script(entries);
            let judged = self.script(&text, env, origin, &pointer);
            if !judged {
                self.reason(ReasonCode::Unjudgeable, Some(origin), &pointer);
            }
        }
        // A command that runs a script may not set a variable the shell
        // reads itself (`IFS`, `BASH_ENV`, ...) through its `env` or
        // `env_pass`.
        for pointer in shell_env(value) {
            self.reason(ReasonCode::Unjudgeable, Some(origin), &pointer);
        }
        self.engine_reads = engine_fields::engine_reads(origin, value);
        for leaf in leaves {
            let class = self.judge_leaf(origin, leaf, set, level)?;
            if let Some(index) = index {
                self.leaves
                    .insert(format!("/{index}{}", leaf.pointer), class);
            }
        }
        Ok(())
    }

    /// Add to `bases` every existing directory a form of `leaves` names
    /// against them, until none adds one.
    fn grow(&mut self, bases: &mut Vec<At>, leaves: &[&Leaf<'_>]) -> Result<(), Halt> {
        loop {
            let mut added = false;
            // An engine-owned field names no directory a stage reads from.
            for leaf in leaves.iter().filter(|leaf| !leaf.engine) {
                for form in self.forms_of(leaf) {
                    for hit in self.hits(&form.text, bases)? {
                        if let HitKind::Existing {
                            path, dir: true, ..
                        } = hit.kind
                            && let Some(at) = At::locate(&path)
                            && !bases.contains(&at)
                        {
                            bases.push(at);
                            added = true;
                        }
                    }
                }
            }
            if !added {
                return Ok(());
            }
        }
    }

    /// The id of the base set `bases`.
    fn base_set(&mut self, bases: Vec<At>) -> usize {
        if let Some(id) = self.base_sets.iter().position(|set| *set == bases) {
            return id;
        }
        self.base_sets.push(bases);
        self.base_sets.len() - 1
    }

    /// The forms of `leaf`, the leaf alone when it has no complete set (the
    /// leaf is then unjudgeable or past the bound, which
    /// [`Self::judge_leaf`] records).
    fn forms_of(&mut self, leaf: &Leaf<'_>) -> Vec<Form> {
        match self.forms_result(leaf) {
            Ok(forms) => forms,
            Err(_) => vec![Form {
                text: leaf.text.to_string(),
                from_env: false,
            }],
        }
    }

    fn forms_result(&mut self, leaf: &Leaf<'_>) -> Result<Vec<Form>, FormError> {
        let key = (leaf.text.to_string(), leaf.field, leaf.env);
        if let Some(forms) = self.forms.get(&key) {
            return forms.clone();
        }
        let forms = forms::forms(
            leaf.text,
            leaf.field,
            Expansion {
                env: &self.envs[leaf.env],
                unknown: self.stage.unknown(),
                home: self.launch.home.as_deref(),
            },
            self.bounds.forms,
        );
        self.forms.insert(key, forms.clone());
        forms
    }

    /// Judge one leaf: every form, its reasons recorded against `origin`
    /// and the leaf's pointer. Returns its class.
    fn judge_leaf(
        &mut self,
        origin: &Origin,
        leaf: &Leaf<'_>,
        set: usize,
        level: u32,
    ) -> Result<LeafClass, Halt> {
        self.budget.check()?;
        // An engine-owned field is read by the engine alone, never handed
        // to a command: what it names restricts nothing, but it is still
        // looked at, so its text leaves only when it names nothing (§3.3,
        // "Engine-owned fields").
        if leaf.engine {
            return self.engine_class(leaf, set);
        }
        let mut codes = Vec::new();
        if holds_control(leaf.text) {
            codes.push(ReasonCode::Unjudgeable);
        }
        // An `env_pass` entry naming a variable whose value is not UTF-8
        // hands a stage bytes no form spells (§3.2).
        if passes_env(&leaf.pointer) && self.stage.not_utf8().contains(leaf.text) {
            codes.push(ReasonCode::Unjudgeable);
        }
        match self.forms_result(leaf) {
            Ok(_) => {}
            Err(FormError::Unjudgeable) => codes.push(ReasonCode::Unjudgeable),
            Err(FormError::Bound) => codes.push(ReasonCode::Bound),
        }
        let forms = self.forms_of(leaf);
        // A script must parse into the script grammar in every reading a
        // shell may give it (`c'd'`, `$D` filled in), and read only
        // variables the stage environment gives it.
        if leaf.field == Field::Script {
            for form in &forms {
                if !self.script(&form.text, leaf.env, origin, &leaf.pointer) {
                    codes.push(ReasonCode::Unjudgeable);
                }
            }
            // A shell runs code or takes options from its environment
            // before the script (`BASH_ENV`, `BASH_FUNC_name%%`,
            // `SHELLOPTS`, zsh's `$HOME/.zshenv`): a script whose command
            // starts with such a variable the launch set, at any depth (a
            // `HOME` the outer node sets for a DAG file it runs), is not
            // read as its shell reads it.
            if self.stage.sets_shell_reads(&self.envs[leaf.env]) {
                codes.push(ReasonCode::Unjudgeable);
            }
            // A reading the environment filled may run a runner that
            // replaces the environment where the leaf names none (`$RUN
            // 'cat $X'`, `RUN` being `sudo sh -c`): the `$` the leaf holds
            // is not read with the environment the judge knows.
            if leaf.text.contains('$')
                && forms.iter().any(|form| {
                    matches!(self.scripts.get(&form.text), Some(Some(script)) if script.replaces)
                })
            {
                codes.push(ReasonCode::Unjudgeable);
            }
        } else if leaf.env != STAGE_ENV {
            // Any other leaf of a command node is handed to a program that
            // may expand a `$NAME` itself (`env -S`, `os.path.expandvars`):
            // the variable must be one the node is handed, and one the
            // launch binds nowhere (§3.3).
            for form in &forms {
                if !self.references(&form.text, leaf.env, origin, &leaf.pointer) {
                    codes.push(ReasonCode::Unjudgeable);
                }
            }
        }
        let mut reads: Vec<Read> = Vec::new();
        for form in &forms {
            let verdict = self.judge_form(form, set, leaf.field)?;
            for read in verdict.reads {
                if !reads.contains(&read) {
                    reads.push(read);
                }
            }
            codes.extend(verdict.codes);
            for grant in verdict.grants {
                if !self.grants.contains(&grant) {
                    self.grants.push(grant);
                }
            }
            let engine_reads = self.engine_reads.contains(&leaf.pointer);
            for (path, format) in verdict.files {
                if !self
                    .configs_seen
                    .contains(&(path.clone(), format, leaf.env, engine_reads))
                {
                    self.configs.push_back(PendingConfig {
                        path,
                        format,
                        level: level + 1,
                        origin: origin.clone(),
                        pointer: leaf.pointer.clone(),
                        env: leaf.env,
                        engine_reads,
                    });
                }
            }
        }
        for code in codes {
            self.reason(code, Some(origin), &leaf.pointer);
        }
        for read in &reads {
            if !self.reads.contains(read) {
                self.reads.push(read.clone());
            }
        }
        Ok(if reads.is_empty() {
            class_of_text(leaf.text)
        } else {
            LeafClass::Reads { reads }
        })
    }

    /// The class of the engine-owned `leaf`: each of its forms is judged as
    /// any leaf's is, against the base set `set`, but nothing found is a
    /// reason, a read or a grant of the launch, and no config it names is
    /// parsed. A leaf whose every form names nothing and finds no reason is
    /// a token or text; any other (one that names a path, a run, a hash, a
    /// record, or what cannot be judged) is [`LeafClass::Engine`], which no
    /// export shows.
    fn engine_class(&mut self, leaf: &Leaf<'_>, set: usize) -> Result<LeafClass, Halt> {
        if holds_control(leaf.text) || self.forms_result(leaf).is_err() {
            return Ok(LeafClass::Engine);
        }
        for form in self.forms_of(leaf) {
            let verdict = self.judge_form(&form, set, leaf.field)?;
            if !verdict.reads.is_empty() || !verdict.codes.is_empty() || !verdict.files.is_empty() {
                return Ok(LeafClass::Engine);
            }
        }
        Ok(class_of_text(leaf.text))
    }

    /// Judge the configs the reads named, level by level.
    fn judge_configs(&mut self) -> Result<(), Halt> {
        while let Some(pending) = self.configs.pop_front() {
            if !self.configs_seen.insert((
                pending.path.clone(),
                pending.format,
                pending.env,
                pending.engine_reads,
            )) {
                continue;
            }
            match config_files::read(&pending.path, pending.format, pending.engine_reads) {
                Config::Directory => {}
                Config::Unjudgeable => {
                    self.reason(
                        ReasonCode::Unjudgeable,
                        Some(&pending.origin),
                        &pending.pointer,
                    );
                }
                Config::TooLarge => {
                    self.reason(ReasonCode::Bound, Some(&pending.origin), &pending.pointer);
                }
                Config::Parsed(_) if pending.level > config_files::MAX_CONFIG_DEPTH => {
                    self.reason(ReasonCode::Bound, Some(&pending.origin), &pending.pointer);
                }
                Config::Parsed(value) => {
                    let origin = Origin::Config {
                        path: pending.path.display().to_string(),
                    };
                    let leaves = self.collect(&value, pending.env, &BTreeSet::new())?;
                    let names = self.spelled_names(&leaves);
                    self.spelled.extend(names);
                    let folder = pending.path.parent().and_then(At::locate);
                    self.judge_origin(
                        None,
                        &origin,
                        &value,
                        &leaves,
                        pending.env,
                        folder.into_iter().collect(),
                        pending.level,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Whether the script `text` (a form of a leaf at `pointer`, or an argv
    /// read whole) parses into the script grammar and reads only variables
    /// the environment `env` of its reader holds that the shell does not
    /// set itself. Each variable it reads is kept, to be judged against
    /// what the launch spells once every leaf is known
    /// ([`Self::judge_script_reads`]).
    fn script(&mut self, text: &str, env: usize, origin: &Origin, pointer: &str) -> bool {
        let script = self
            .scripts
            .entry(text.to_string())
            .or_insert_with(|| shell::script(text))
            .clone();
        let Some(script) = script else {
            return false;
        };
        // A name the script binds is spelled by the launch (AL-R10).
        self.spelled.extend(script.binds);
        let mut judged = true;
        for name in script.reads {
            if !self.envs[env].contains_key(&name) || shell::sets_itself(&name) {
                judged = false;
            } else {
                self.script_reads
                    .push((name, origin.clone(), pointer.to_string()));
            }
        }
        judged
    }

    /// Whether every `$NAME` and `${NAME}` the form `text` of a command
    /// node's leaf at `pointer` holds is one the node's environment `env`
    /// holds. Each is kept, as a script's are, to be judged against what
    /// the launch spells ([`Self::judge_script_reads`]).
    fn references(&mut self, text: &str, env: usize, origin: &Origin, pointer: &str) -> bool {
        let Ok(names) = forms::references(text) else {
            return false;
        };
        let mut judged = true;
        for name in names {
            if self.envs[env].contains_key(name) {
                self.script_reads
                    .push((name.to_string(), origin.clone(), pointer.to_string()));
            } else {
                judged = false;
            }
        }
        judged
    }

    /// Every name `leaves` spell outside a `$NAME` reference, in every form
    /// a shell or a stage may read them in but one the environment filled
    /// (`export D'X'=…` binds `DX`, AL-R10), but for the entries of an
    /// `env_pass` list: an `env_pass` entry passes the stage environment's
    /// value, which is the one the judge reads (§3.3).
    fn spelled_names(&mut self, leaves: &[Leaf<'_>]) -> HashSet<String> {
        let mut names = HashSet::new();
        for leaf in leaves
            .iter()
            .filter(|leaf| !leaf.engine && !passes_env(&leaf.pointer))
        {
            names.extend(
                shell::names_outside_references(leaf.text)
                    .into_iter()
                    .map(str::to_string),
            );
            for form in self.forms_of(leaf) {
                if !form.from_env {
                    names.extend(
                        shell::names_outside_references(&form.text)
                            .into_iter()
                            .map(str::to_string),
                    );
                }
            }
        }
        names
    }

    /// A variable a script, or any leaf of a command node, reads that the
    /// launch spells anywhere but as a reference may be bound there, so the
    /// value it is read with is not the environment's: an assignment
    /// (`D=…`), a binder's word (`for D in`, `env D=…`), a key of a node's
    /// `env` (§3.3). Only an `env_pass` entry may name it
    /// ([`spelled_names`]).
    fn judge_script_reads(&mut self) {
        let unjudgeable: Vec<(Origin, String)> = self
            .script_reads
            .iter()
            .filter(|(name, _, _)| self.spelled.contains(name))
            .map(|(_, origin, pointer)| (origin.clone(), pointer.clone()))
            .collect();
        for (origin, pointer) in unjudgeable {
            self.reason(ReasonCode::Unjudgeable, Some(&origin), &pointer);
        }
    }

    /// Every walk hit of `form`: from each `/`, each `file:` URL and each
    /// `~`, and relative to each of `bases`.
    fn hits(&mut self, form: &str, bases: &[At]) -> Result<Vec<Hit>, Halt> {
        let mut hits = self.base_free_hits(form)?;
        for base in bases {
            hits.extend(self.relative_hits(form, base)?);
        }
        Ok(hits)
    }

    fn base_free_hits(&mut self, form: &str) -> Result<Vec<Hit>, Halt> {
        if let Some(hits) = self.base_free.get(form) {
            return Ok(hits.clone());
        }
        let bytes = form.as_bytes();
        let mut hits = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            if b != b'/' || (i > 0 && bytes[i - 1] == b'/') {
                continue;
            }
            // A `/` inside a name is a guess; one that begins a glued short
            // flag's value (`-d/data`) is not inside a name.
            let inside_name = form[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
                && !spans::after_short_flags(form, i);
            let start = if inside_name {
                Start::Interior
            } else {
                Start::Absolute
            };
            hits.extend(
                self.fs
                    .walk(form, At::root(), i, i, start, &mut self.budget)?,
            );
        }
        for path in spans::file_urls(form).0 {
            hits.extend(self.fs.walk(
                form,
                At::root(),
                path.slash,
                path.cover,
                Start::Absolute,
                &mut self.budget,
            )?);
        }
        for (i, _) in form.match_indices('~') {
            let word_start = form[..i]
                .chars()
                .next_back()
                .is_none_or(|c| c.is_whitespace() || "=:([{\"',".contains(c))
                || spans::after_short_flags(form, i);
            if !word_start {
                continue;
            }
            let user_len = form[i + 1..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')))
                .unwrap_or(form.len() - i - 1);
            let after = i + 1 + user_len;
            let ends = form[after..]
                .chars()
                .next()
                .is_none_or(|c| c == '/' || c.is_whitespace() || walk::TRAILING.contains(&c));
            if !ends {
                continue;
            }
            let user = &form[i + 1..after];
            let located =
                forms::tilde_home(user, self.launch.home.as_deref()).map(|home| At::locate(&home));
            match located {
                Some(Some(at)) => {
                    hits.extend(
                        self.fs
                            .walk(form, at, after, i, Start::Home, &mut self.budget)?,
                    )
                }
                // A `~user` no one is, before no `/`, is literal text.
                None if !user.is_empty() && !form[after..].starts_with('/') => {}
                Some(None) | None => hits.push(Hit {
                    span: i..after,
                    kind: HitKind::Unresolvable,
                }),
            }
        }
        self.base_free.insert(form.to_string(), hits.clone());
        Ok(hits)
    }

    /// The hits of `form` relative to `base`: a walk from the start of the
    /// leaf, after every character that is not a letter or a digit (so from
    /// every word), and after a glued short flag (`-i`).
    fn relative_hits(&mut self, form: &str, base: &At) -> Result<Vec<Hit>, Halt> {
        let key = (form.to_string(), base.clone());
        if let Some(hits) = self.relative.get(&key) {
            return Ok(hits.clone());
        }
        let mut hits = Vec::new();
        for p in relative_starts(form) {
            hits.extend(self.fs.walk(
                form,
                base.clone(),
                p,
                p,
                Start::Relative,
                &mut self.budget,
            )?);
        }
        self.relative.insert(key, hits.clone());
        Ok(hits)
    }

    /// Registry names in `form`, memoized; `None` when the store failed.
    fn names_in(&mut self, form: &str) -> Option<Vec<NameMatch>> {
        if let Some(found) = self.names.get(form) {
            return found.clone();
        }
        let found = match self.resolver.stores().names_in(form) {
            Ok(found) => Some(found),
            Err(error) => {
                tracing::debug!(%error, "custody: the name index could not be read");
                None
            }
        };
        self.names.insert(form.to_string(), found.clone());
        found
    }

    /// Judge one form of a leaf `field` reads against base set `set`.
    fn judge_form(&mut self, form: &Form, set: usize, field: Field) -> Result<FormVerdict, Halt> {
        let key = (form.text.clone(), set, field, form.from_env);
        if let Some(verdict) = self.verdicts.get(&key) {
            return Ok(verdict.clone());
        }
        let from_env = form.from_env;
        let form = form.text.as_str();
        let bases = self.base_sets[set].clone();
        let mut verdict = FormVerdict::default();
        let mut findings: Vec<Finding> = self
            .hits(form, &bases)?
            .into_iter()
            .map(|hit| Finding {
                span: hit.span,
                kind: match hit.kind {
                    HitKind::Existing { path, stat, .. } => FindingKind::Reads {
                        reads: vec![Read::Path {
                            value: path,
                            stat: Some(stat),
                        }],
                        covers: true,
                    },
                    HitKind::Absent { ancestor, rest } => FindingKind::Absent { ancestor, rest },
                    HitKind::Token { ancestor, rest } => FindingKind::Token { ancestor, rest },
                    HitKind::Unresolvable => FindingKind::Unresolved(ReasonCode::Unresolvable),
                },
            })
            .collect();
        findings.extend(spans::file_urls(form).1);
        match spans::handles(form, self.tenant, self.resolver.stores()) {
            Ok(found) => findings.extend(found),
            Err(error) => {
                tracing::debug!(%error, "custody: a handle could not be resolved");
                verdict.codes.push(ReasonCode::Store);
            }
        }
        findings.extend(spans::urls(form, field));
        let resolver = &mut self.resolver;
        match spans::job_ids(form, |prefix| resolver.known_jobs(prefix)) {
            Ok(found) => findings.extend(found),
            Err(_) => verdict.codes.push(ReasonCode::Store),
        }
        let resolver = &mut self.resolver;
        match spans::hashes(form, |prefix| resolver.known_hashes(prefix)) {
            Ok(found) => findings.extend(found),
            Err(_) => verdict.codes.push(ReasonCode::Store),
        }
        // Names from the start of the form, and from the value of each glued
        // short flag (`-iWard 7 ICU`), which no word boundary precedes.
        let mut starts = vec![0];
        starts.extend(spans::glued_values(form));
        for start in starts {
            match self.names_in(&form[start..]) {
                Some(found) => findings.extend(found.into_iter().map(|name| Finding {
                    span: start + name.start..start + name.end,
                    kind: FindingKind::Reads {
                        reads: vec![Read::Record {
                            value: name.record_id,
                        }],
                        covers: false,
                    },
                })),
                None => verdict.codes.push(ReasonCode::Store),
            }
        }
        for _ in &findings {
            self.budget.spend()?;
        }
        let mut cover = spans::Cover::new(form.len());
        for finding in findings {
            self.evaluate(form, from_env, finding, &mut verdict, &mut cover)?;
        }
        // Each link inside a directory read is a read of its own, with its
        // own reason.
        for read in self.resolver.take_linked() {
            if let Judged::Withheld(code) =
                self.resolver.judge(&mut self.fs, &read, &self.budget)?
            {
                verdict.codes.push(code);
            }
            if !verdict.reads.contains(&read) {
                verdict.reads.push(read);
            }
        }
        verdict.codes.extend(cover.uncovered(form));
        if !spans::grammar_holds(form, &cover, field) {
            verdict.codes.push(ReasonCode::Unjudgeable);
        }
        verdict.codes.sort();
        verdict.codes.dedup();
        self.verdicts.insert(key, verdict.clone());
        Ok(verdict)
    }

    /// Judge one finding of `form` into `verdict`, and what it covers. A
    /// URL of a form the environment filled is kept as `sha256:<hex>` of its
    /// text, so no environment value reaches the record (§3.2, §5.2).
    fn evaluate(
        &mut self,
        form: &str,
        from_env: bool,
        finding: Finding,
        verdict: &mut FormVerdict,
        cover: &mut spans::Cover,
    ) -> Result<(), Halt> {
        let record = |verdict: &mut FormVerdict, read: Read| {
            if !verdict.reads.contains(&read) {
                verdict.reads.push(read);
            }
        };
        match finding.kind {
            FindingKind::Reads { reads, covers } => {
                let mut withheld = None;
                for read in reads {
                    match self.resolver.judge(&mut self.fs, &read, &self.budget)? {
                        Judged::Open(grants) => {
                            verdict.grants.extend(grants);
                            // A config by the name the leaf spells it with,
                            // or by its target's, but for an engine record a
                            // guess at its name found.
                            let spelled = &form[finding.span.clone()];
                            if let Read::Path { value, .. } = &read
                                && let Some(format) = config_files::config_format(spelled, value)
                                && !self.engine_record(spelled, value)
                            {
                                verdict.files.push((value.clone(), format));
                            }
                        }
                        Judged::Withheld(code) | Judged::Unknown(code) => {
                            verdict.codes.push(code);
                            withheld.get_or_insert(code);
                        }
                    }
                    record(verdict, kept(read, from_env));
                }
                cover.claim(finding.span.clone());
                if covers {
                    match withheld {
                        None => cover.open(finding.span),
                        Some(code) => cover.blocked(finding.span, code),
                    }
                }
            }
            FindingKind::Absent { ancestor, rest } => {
                let read = Read::Write {
                    value: ancestor,
                    rest,
                };
                match self.resolver.judge(&mut self.fs, &read, &self.budget)? {
                    Judged::Open(grants) => {
                        verdict.grants.extend(grants);
                        record(verdict, read);
                        cover.claim(finding.span.clone());
                        cover.open(finding.span);
                    }
                    Judged::Withheld(code) => {
                        verdict.codes.push(code);
                        record(verdict, read);
                        cover.claim(finding.span.clone());
                        cover.blocked(finding.span, code);
                    }
                    Judged::Unknown(code) => cover.blocked(finding.span, code),
                }
            }
            // A token names nothing here; it is a read only when the stores
            // hold restricted data at, inside or around the path it would
            // name (a record registered there, a job directory), as a write
            // target there would be. Not open names nothing more (§3.3 item
            // 6).
            FindingKind::Token { ancestor, rest } => {
                let read = Read::Write {
                    value: ancestor,
                    rest,
                };
                if let Judged::Withheld(code) =
                    self.resolver.judge(&mut self.fs, &read, &self.budget)?
                {
                    verdict.codes.push(code);
                    record(verdict, read);
                }
            }
            FindingKind::Unresolved(code) => {
                verdict.codes.push(code);
                cover.claim(finding.span.clone());
                cover.blocked(finding.span, code);
            }
        }
        Ok(())
    }
}

/// What the record keeps of `read`: a URL of a form the environment filled
/// as `sha256:<hex>` of its text, anything else as it is.
fn kept(read: Read, from_env: bool) -> Read {
    match read {
        Read::Url { value } if from_env => Read::Url {
            value: format!("sha256:{}", sha256_hex(value.as_bytes())),
        },
        other => other,
    }
}

/// The class of a leaf that names nothing: a token when it is one word,
/// else text.
fn class_of_text(text: &str) -> LeafClass {
    if text.split_whitespace().nth(1).is_none() {
        LeafClass::Token
    } else {
        LeafClass::Text
    }
}

/// Whether `text` holds a control character but a tab or a line break (a
/// line feed, or a carriage return right before one), which separate words
/// as a space does (§3.3). A carriage return anywhere else is one: a shell
/// keeps it in its word, and a terminal hides the text before it (D4).
fn holds_control(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let line_break = c == '\n' || (c == '\r' && chars.peek() == Some(&'\n'));
        if c.is_control() && c != '\t' && !line_break {
            return true;
        }
    }
    false
}

/// Whether `pointer` is an entry of an `env_pass` list.
fn passes_env(pointer: &str) -> bool {
    let mut tokens = pointer.rsplit('/');
    let entry = tokens.next().unwrap_or_default();
    !entry.is_empty()
        && entry.bytes().all(|b| b.is_ascii_digit())
        && tokens.next() == Some("env_pass")
}

/// The pointer of each `env` key and `env_pass` entry of `value` that
/// names a variable the shell reads itself ([`shell::assignable`]), in an
/// object that runs a script (a `shell`, or an `argv` that runs a shell or
/// holds a command list).
fn shell_env(value: &Value) -> Vec<String> {
    let mut found = Vec::new();
    let mut pending = vec![(value, String::new())];
    while let Some((value, pointer)) = pending.pop() {
        match value {
            Value::Object(object) => {
                let scripted = object.contains_key("shell")
                    || object.iter().any(|(key, argv)| {
                        is_argv(object, key)
                            && (argv_runs_shell(argv)
                                || argv.as_array().is_some_and(|entries| {
                                    entries
                                        .iter()
                                        .filter_map(Value::as_str)
                                        .any(shell::holds_commands)
                                }))
                    });
                if scripted {
                    if let Some(Value::Object(env)) = object.get("env") {
                        for name in env.keys().filter(|name| !shell::assignable(name)) {
                            found.push(format!("{pointer}/env/{}", escape(name)));
                        }
                    }
                    if let Some(Value::Array(passed)) = object.get("env_pass") {
                        for (i, name) in passed.iter().enumerate() {
                            if name.as_str().is_some_and(|name| !shell::assignable(name)) {
                                found.push(format!("{pointer}/env_pass/{i}"));
                            }
                        }
                    }
                }
                for (key, member) in object {
                    pending.push((member, format!("{pointer}/{}", escape(key))));
                }
            }
            Value::Array(values) => {
                for (i, member) in values.iter().enumerate() {
                    pending.push((member, format!("{pointer}/{i}")));
                }
            }
            Value::String(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
    found
}

/// Whether a command's `argv` (`member`) runs a shell, so its entries are
/// shell scripts (§3.3).
fn argv_runs_shell(member: &Value) -> bool {
    match member {
        Value::Array(entries) => shell::runs_shell(entries.iter().filter_map(Value::as_str)),
        Value::String(text) => shell::runs_shell([text.as_str()]),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => false,
    }
}

/// Where relative walks begin in `form` (§3.3 item 4): the start of the
/// leaf, after every character that is not a letter, a digit or `.` (no
/// path begins inside a name at a dot), and after a glued short flag
/// (`-i`). Never at white space or `/`.
fn relative_starts(form: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut previous: Option<char> = None;
    for (i, c) in form.char_indices() {
        let after_separator = previous.is_none_or(|p| !p.is_alphanumeric() && p != '.');
        if after_separator && !c.is_whitespace() && c != '/' {
            starts.push(i);
        }
        previous = Some(c);
    }
    for value in spans::glued_values(form) {
        if !starts.contains(&value) && form.as_bytes()[value] != b'/' {
            starts.push(value);
        }
    }
    starts
}

/// The SHA-256 of `bytes`, as lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `key` escaped as one JSON pointer token (RFC 6901).
pub(super) fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

#[cfg(test)]
#[path = "tests/mod.rs"]
mod tests;
