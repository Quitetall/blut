// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The args of a command node (#137): what to run, where, with which
//! environment, and which files it reads and writes.
//!
//! A [`CommandSpec`] is the `args` of a `command` or `command_gpu` plan node.
//! It is persisted with the plan (`plan.json`, `planspec.json`) and is part of
//! the node's cache key, so it holds literal values only: an environment
//! value that must stay secret is passed by name through
//! [`env_pass`](CommandSpec::env_pass), never through [`env`](CommandSpec::env).
//!
//! Deserializing validates ([`CommandSpec::validate`]), so a malformed spec is
//! refused when the plan is compiled, before anything runs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blut_types::semantics::Effect;
use serde::{Deserialize, Serialize};

/// How many characters of a command a node label keeps.
const LABEL_MAX_CHARS: usize = 80;

fn default_success_codes() -> Vec<i32> {
    vec![0]
}

fn is_default_success_codes(codes: &[i32]) -> bool {
    codes == [0]
}

fn default_effect() -> Effect {
    Effect::AtLeastOnce
}

fn is_default_effect(effect: &Effect) -> bool {
    *effect == Effect::AtLeastOnce
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// One command node: a program and its arguments (`argv`) or a POSIX shell
/// script (`shell`), the directory it runs in and what it declares.
///
/// Paths in `inputs` and `outputs` are relative to `cwd` unless absolute.
/// `toolchain` lists probe commands (such as `rustc -Vv`) that identify the
/// tools the command uses; it is recorded here and read by the command cache
/// (#143).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandSpec {
    /// The node's id in its DAG file. Two nodes never share a cache key.
    pub node_id: String,
    /// The program, then its arguments. Exactly one of `argv` and `shell`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub argv: Option<Vec<String>>,
    /// A script for `/bin/sh -c` (unix only). Exactly one of `argv` and
    /// `shell`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<String>,
    /// The absolute directory the command runs in.
    pub cwd: PathBuf,
    /// Literal environment variables. Their values are persisted with the
    /// plan; pass secrets with `env_pass`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Names of variables passed from the launching environment. Only the
    /// names are persisted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_pass: Vec<String>,
    /// Files or directories the command reads. Each must exist when the node
    /// starts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    /// Files or directories the command writes. Each must exist when it
    /// exits; their sizes and SHA-256 digests are the node's output.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// Probe commands that identify the toolchain (read by #143).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub toolchain: Vec<String>,
    /// A short human label for graphs and queue views. Defaults to the
    /// command itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Exit codes that count as success. Default `[0]`.
    #[serde(
        default = "default_success_codes",
        skip_serializing_if = "is_default_success_codes"
    )]
    pub success_codes: Vec<i32>,
    /// What running the command does to the world: `idempotent`,
    /// `at_least_once` (the default) or `at_most_once`. Never `pure`.
    #[serde(default = "default_effect", skip_serializing_if = "is_default_effect")]
    #[schemars(with = "String")]
    pub effect: Effect,
    /// GPU devices the node holds (`command_gpu` only; `0` means one).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub gpus: u32,
    /// Minimum VRAM per device in MiB (`command_gpu` only).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub gpu_vram_mib: u64,
    /// Give the command a checkpoint directory that a retry and a `plan resume`
    /// find again: `BLUT_CHECKPOINT_DIR` and `BLUT_RESUME` (CONTRACT.md §8).
    /// Left out of the JSON when false, so it moves no other node's cache key.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub checkpoint: bool,
    /// The node may give its GPU back when a participation profile takes it:
    /// BLUT sends SIGTERM, the command checkpoints (CONTRACT.md §5, §8) and
    /// exits within `[presence] preempt_grace_secs`, and the node is requeued
    /// and resumes from its checkpoint when the GPU is offered again. Needs
    /// `checkpoint`. Left out of the JSON when false, so it moves no other
    /// node's cache key.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preemptible: bool,
    /// The command can also stop at its next checkpoint when asked
    /// (CONTRACT.md §13): it watches `BLUT_DRAIN_FILE`, reports its
    /// checkpoints in `BLUT_CHECKPOINT_STATUS`, and exits 75 once it saved
    /// one after the drain file appeared. A presence profile that asks for
    /// `next-checkpoint` gets that from this node; a node without it gets
    /// SIGTERM (`graceful`). Needs `preemptible`. Left out of the JSON when
    /// false, so it moves no other node's cache key.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drain: bool,
    /// The most bytes each of `stdout.log` and `stderr.log` keeps. Past it a
    /// log gets one `[blut: log truncated at N bytes]` line and stops growing;
    /// the command runs on, and `blut run --attach` still copies all of its
    /// output. No cap when absent; never 0. Left out of the JSON when absent,
    /// so it moves no other node's cache key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_max_bytes: Option<u64>,
    /// What a host the node is placed on over SSH gets of `cwd` first
    /// (#144): `git` sends the committed tree of the git checkout that holds
    /// `cwd` to the same path there. Nothing is sent when absent, or when
    /// the node runs on this host. Left out of the JSON when absent, so it
    /// moves no other node's cache key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<TreeSync>,
}

/// What [`CommandSpec::sync`] sends.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TreeSync {
    /// The commit the git checkout holding `cwd` is at (`git archive HEAD`),
    /// once its tracked files hold no uncommitted change. Untracked and
    /// ignored files are not sent, nor is `.git`.
    Git,
}

impl TreeSync {
    /// Its word in a DAG file (`sync = "git"`).
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "git" => Some(Self::Git),
            _ => None,
        }
    }
}

/// The wire form of [`CommandSpec`], deserialized before validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCommandSpec {
    node_id: String,
    #[serde(default)]
    argv: Option<Vec<String>>,
    #[serde(default)]
    shell: Option<String>,
    cwd: PathBuf,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    env_pass: Vec<String>,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    outputs: Vec<String>,
    #[serde(default)]
    toolchain: Vec<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default = "default_success_codes")]
    success_codes: Vec<i32>,
    #[serde(default = "default_effect")]
    effect: Effect,
    #[serde(default)]
    gpus: u32,
    #[serde(default)]
    gpu_vram_mib: u64,
    #[serde(default)]
    checkpoint: bool,
    #[serde(default)]
    preemptible: bool,
    #[serde(default)]
    drain: bool,
    #[serde(default)]
    log_max_bytes: Option<u64>,
    #[serde(default)]
    sync: Option<TreeSync>,
}

impl<'de> Deserialize<'de> for CommandSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawCommandSpec::deserialize(deserializer)?;
        let spec = CommandSpec {
            node_id: raw.node_id,
            argv: raw.argv,
            shell: raw.shell,
            cwd: raw.cwd,
            env: raw.env,
            env_pass: raw.env_pass,
            inputs: raw.inputs,
            outputs: raw.outputs,
            toolchain: raw.toolchain,
            label: raw.label,
            success_codes: raw.success_codes,
            effect: raw.effect,
            gpus: raw.gpus,
            gpu_vram_mib: raw.gpu_vram_mib,
            checkpoint: raw.checkpoint,
            preemptible: raw.preemptible,
            drain: raw.drain,
            log_max_bytes: raw.log_max_bytes,
            sync: raw.sync,
        };
        spec.validate().map_err(serde::de::Error::custom)?;
        Ok(spec)
    }
}

impl CommandSpec {
    fn with_command(
        node_id: impl Into<String>,
        argv: Option<Vec<String>>,
        shell: Option<String>,
        cwd: impl Into<PathBuf>,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            argv,
            shell,
            cwd: cwd.into(),
            env: BTreeMap::new(),
            env_pass: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            toolchain: Vec::new(),
            label: None,
            success_codes: default_success_codes(),
            effect: default_effect(),
            gpus: 0,
            gpu_vram_mib: 0,
            checkpoint: false,
            preemptible: false,
            drain: false,
            log_max_bytes: None,
            sync: None,
        }
    }

    /// Node `node_id` running `argv` (program, then arguments) in `cwd`.
    pub fn from_argv(
        node_id: impl Into<String>,
        argv: Vec<String>,
        cwd: impl Into<PathBuf>,
    ) -> Self {
        Self::with_command(node_id, Some(argv), None, cwd)
    }

    /// Node `node_id` running `script` with `/bin/sh -c` in `cwd`.
    pub fn from_shell(
        node_id: impl Into<String>,
        script: impl Into<String>,
        cwd: impl Into<PathBuf>,
    ) -> Self {
        Self::with_command(node_id, None, Some(script.into()), cwd)
    }

    /// Set the literal environment.
    pub fn with_env(mut self, env: BTreeMap<String, String>) -> Self {
        self.env = env;
        self
    }

    /// Set the names passed from the launching environment.
    pub fn with_env_pass(mut self, names: Vec<String>) -> Self {
        self.env_pass = names;
        self
    }

    /// Set the declared inputs.
    pub fn with_inputs(mut self, inputs: Vec<String>) -> Self {
        self.inputs = inputs;
        self
    }

    /// Set the declared outputs.
    pub fn with_outputs(mut self, outputs: Vec<String>) -> Self {
        self.outputs = outputs;
        self
    }

    /// Set the toolchain probe commands.
    pub fn with_toolchain(mut self, toolchain: Vec<String>) -> Self {
        self.toolchain = toolchain;
        self
    }

    /// Set the label.
    pub fn with_label(mut self, label: Option<String>) -> Self {
        self.label = label;
        self
    }

    /// Set the exit codes that count as success.
    pub fn with_success_codes(mut self, codes: Vec<i32>) -> Self {
        self.success_codes = codes;
        self
    }

    /// Set the effect.
    pub fn with_effect(mut self, effect: Effect) -> Self {
        self.effect = effect;
        self
    }

    /// Hold `count` GPU devices with at least `min_vram_mib` MiB each
    /// (`command_gpu`).
    pub fn with_gpus(mut self, count: u32, min_vram_mib: u64) -> Self {
        self.gpus = count;
        self.gpu_vram_mib = min_vram_mib;
        self
    }

    /// Set whether the command gets a checkpoint directory.
    pub fn with_checkpoint(mut self, checkpoint: bool) -> Self {
        self.checkpoint = checkpoint;
        self
    }

    /// Set whether the node may give its GPU back by checkpointing and
    /// exiting (needs [`checkpoint`](Self::checkpoint)).
    pub fn with_preemptible(mut self, preemptible: bool) -> Self {
        self.preemptible = preemptible;
        self
    }

    /// Set whether the node can stop at its next checkpoint when asked
    /// (needs [`preemptible`](Self::preemptible); CONTRACT.md §13).
    pub fn with_drain(mut self, drain: bool) -> Self {
        self.drain = drain;
        self
    }

    /// Cap each of the command's logs at `bytes` (see
    /// [`log_max_bytes`](Self::log_max_bytes)).
    pub fn with_log_max_bytes(mut self, bytes: Option<u64>) -> Self {
        self.log_max_bytes = bytes;
        self
    }

    /// Send `sync` of `cwd` to a host the node is placed on over SSH.
    pub fn with_sync(mut self, sync: Option<TreeSync>) -> Self {
        self.sync = sync;
        self
    }

    /// Check the spec. The error names what is wrong:
    /// - exactly one of `argv` and `shell`, neither empty;
    /// - an absolute `cwd`;
    /// - no output declared twice;
    /// - at least one success code;
    /// - an effect other than `pure`: a command writes files, and the plan
    ///   optimizer may drop a pure node nothing consumes;
    /// - environment names that are non-empty and hold no `=`;
    /// - a `log_max_bytes` other than 0.
    pub fn validate(&self) -> Result<(), String> {
        if self.node_id.trim().is_empty() {
            return Err("node_id is empty".into());
        }
        match (&self.argv, &self.shell) {
            (Some(_), Some(_)) => {
                return Err("argv and shell are mutually exclusive; give one".into());
            }
            (None, None) => return Err("give a command: argv or shell".into()),
            (Some(argv), None) => {
                if argv.first().is_none_or(|program| program.is_empty()) {
                    return Err("argv is empty: name a program to run".into());
                }
            }
            (None, Some(script)) => {
                if script.trim().is_empty() {
                    return Err("shell script is empty".into());
                }
                if cfg!(windows) {
                    return Err("shell commands need a POSIX shell; use run = [argv]".into());
                }
            }
        }
        if !self.cwd.is_absolute() {
            return Err(format!(
                "cwd must be an absolute path, got {}",
                self.cwd.display()
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for output in &self.outputs {
            if output.is_empty() {
                return Err("an output path is empty".into());
            }
            if !seen.insert(output.as_str()) {
                return Err(format!("output '{output}' is declared twice"));
            }
        }
        if self.inputs.iter().any(String::is_empty) {
            return Err("an input path is empty".into());
        }
        if self.success_codes.is_empty() {
            return Err("success_codes is empty: no exit code would count as success".into());
        }
        if self.effect == Effect::Pure {
            return Err(
                "effect 'pure' is not allowed for a command: a command writes files, and a \
                 pure node that nothing consumes may be dropped from the plan; use \
                 idempotent, at_least_once or at_most_once"
                    .into(),
            );
        }
        for name in self.env.keys().chain(self.env_pass.iter()) {
            if name.is_empty() || name.contains('=') || name.contains('\0') {
                return Err(format!("invalid environment variable name '{name}'"));
            }
        }
        if self.log_max_bytes == Some(0) {
            return Err(
                "log_max_bytes is 0: give the most bytes a log keeps, or leave it out".into(),
            );
        }
        if self.preemptible && !self.checkpoint {
            return Err(
                "preemptible needs checkpoint = true: a preempted node resumes from its \
                 checkpoint directory"
                    .into(),
            );
        }
        if self.drain && !self.preemptible {
            return Err(
                "drain needs preemptible = true: only a node that gives its GPU back can be \
                 asked to stop at its next checkpoint"
                    .into(),
            );
        }
        Ok(())
    }

    /// What to execute: `argv`, or `/bin/sh -c <script>` for a shell
    /// command.
    pub fn program_argv(&self) -> Result<Vec<String>, String> {
        match (&self.argv, &self.shell) {
            (Some(argv), None) => Ok(argv.clone()),
            (None, Some(script)) => {
                if cfg!(unix) {
                    Ok(vec!["/bin/sh".into(), "-c".into(), script.clone()])
                } else {
                    Err("shell commands need a POSIX shell; use run = [argv]".into())
                }
            }
            _ => Err("give a command: argv or shell".into()),
        }
    }

    /// The node's display label: [`label`](Self::label), else the command
    /// (argv joined by spaces, or the script's first line), cut to 80
    /// characters.
    pub fn display_label(&self) -> String {
        let text = match (&self.label, &self.argv, &self.shell) {
            (Some(label), _, _) => label.clone(),
            (None, Some(argv), _) => argv.join(" "),
            (None, None, Some(script)) => script
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("")
                .to_string(),
            (None, None, None) => self.node_id.clone(),
        };
        if text.chars().count() <= LABEL_MAX_CHARS {
            text
        } else {
            let mut cut: String = text.chars().take(LABEL_MAX_CHARS - 1).collect();
            cut.push('…');
            cut
        }
    }

    /// `path` (an input or output) resolved against [`cwd`](Self::cwd).
    pub fn resolve(&self, path: &str) -> PathBuf {
        let p = Path::new(path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        std::env::temp_dir()
    }

    #[test]
    fn validate_refuses_each_malformed_spec() {
        let ok = CommandSpec::from_argv("a", vec!["true".into()], root());
        assert_eq!(ok.validate(), Ok(()));

        let mut both = ok.clone();
        both.shell = Some("true".into());
        assert!(both.validate().unwrap_err().contains("mutually exclusive"));

        let mut neither = ok.clone();
        neither.argv = None;
        assert!(neither.validate().unwrap_err().contains("give a command"));

        let empty = CommandSpec::from_argv("a", vec![], root());
        assert!(empty.validate().unwrap_err().contains("argv is empty"));

        let relative = CommandSpec::from_argv("a", vec!["true".into()], "sub/dir");
        assert!(relative.validate().unwrap_err().contains("absolute"));

        let twice = ok
            .clone()
            .with_outputs(vec!["out.txt".into(), "out.txt".into()]);
        assert!(twice.validate().unwrap_err().contains("declared twice"));

        let pure = ok.clone().with_effect(Effect::Pure);
        assert!(pure.validate().unwrap_err().contains("'pure'"));

        let no_codes = ok.clone().with_success_codes(vec![]);
        assert!(no_codes.validate().unwrap_err().contains("success_codes"));

        let no_log = ok.clone().with_log_max_bytes(Some(0));
        assert!(no_log.validate().unwrap_err().contains("log_max_bytes"));

        let bad_env = ok.with_env_pass(vec!["A=B".into()]);
        assert!(bad_env.validate().unwrap_err().contains("A=B"));
    }

    #[test]
    fn a_log_cap_round_trips_and_is_left_out_when_absent() {
        let spec = CommandSpec::from_argv("a", vec!["true".into()], root());
        assert!(
            serde_json::to_value(&spec)
                .unwrap()
                .get("log_max_bytes")
                .is_none()
        );
        let capped = spec.with_log_max_bytes(Some(16 << 20));
        let value = serde_json::to_value(&capped).unwrap();
        assert_eq!(value["log_max_bytes"], 16 << 20);
        let back: CommandSpec = serde_json::from_value(value).unwrap();
        assert_eq!(back.log_max_bytes, Some(16 << 20));
        let zero = serde_json::json!({"node_id": "a", "argv": ["true"], "cwd": root(), "log_max_bytes": 0});
        let err = serde_json::from_value::<CommandSpec>(zero).unwrap_err();
        assert!(err.to_string().contains("log_max_bytes"), "{err}");
    }

    #[test]
    fn deserializing_validates_and_refuses_unknown_keys() {
        let cwd = root();
        let good = serde_json::json!({"node_id": "a", "argv": ["true"], "cwd": cwd});
        let spec: CommandSpec = serde_json::from_value(good).unwrap();
        assert_eq!(spec.success_codes, vec![0]);
        assert_eq!(spec.effect, Effect::AtLeastOnce);

        let pure =
            serde_json::json!({"node_id": "a", "argv": ["true"], "cwd": cwd, "effect": "pure"});
        let err = serde_json::from_value::<CommandSpec>(pure).unwrap_err();
        assert!(err.to_string().contains("'pure'"), "{err}");

        let unknown = serde_json::json!({"node_id": "a", "argv": ["true"], "cwd": cwd, "argz": 1});
        let err = serde_json::from_value::<CommandSpec>(unknown).unwrap_err();
        assert!(err.to_string().contains("argz"), "{err}");
    }

    #[test]
    fn defaults_are_not_serialized() {
        let spec = CommandSpec::from_argv("a", vec!["true".into()], root());
        let value = serde_json::to_value(&spec).unwrap();
        let keys: Vec<&String> = value.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["argv", "cwd", "node_id"]);
        let back: CommandSpec = serde_json::from_value(value).unwrap();
        assert_eq!(back, spec);
    }

    #[test]
    fn the_label_is_the_command_cut_to_80_characters() {
        let spec = CommandSpec::from_argv("a", vec!["echo".into(), "hi".into()], root());
        assert_eq!(spec.display_label(), "echo hi");
        let script = CommandSpec::from_shell("a", "\n  make all\nmake test", root());
        assert_eq!(script.display_label(), "make all");
        let long = CommandSpec::from_argv("a", vec!["x".repeat(200)], root());
        assert_eq!(long.display_label().chars().count(), 80);
        let labelled = long.with_label(Some("build".into()));
        assert_eq!(labelled.display_label(), "build");
    }
}
