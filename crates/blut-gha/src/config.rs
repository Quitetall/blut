// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `~/.config/blut/gha.toml`: which repositories blut-gha serves, and how.
//!
//! ```toml
//! [app]
//! installation_id = 12345          # optional; discovered per repo without it
//!
//! [budget]
//! reserve = 1000                   # optional; requests kept for mints and deletes
//!
//! [[repo]]
//! name = "Quitetall/LamQuant"
//! labels = ["self-hosted", "linux", "x64"]
//! needs = { ram = "16G" }
//! pool = "gha-lamquant"            # default gha-<repo, lowercased>
//! slots = 1
//! max_waiting = 1                  # default = slots
//! on_blut_cancel = "leave"         # or "cancel-run"
//! on_supersede = "cancel-run"      # or "leave"
//! mode = "shadow"                  # or "live"
//! # live mode only:
//! work_root = "/home/me/.local/share/lamquant-ci-work"  # slot N is <work_root>/N
//! runner_prefix = "lamquant-local" # runners are <prefix>-<slot>
//! jitconfig_via = "env"            # or "arg" (run.sh --jitconfig)
//! max_job_secs = 3600              # a runner's longest life
//! env = { CARGO_TERM_COLOR = "always" }
//! ```
//!
//! Unknown keys are refused, so a typo never silently means "the default".

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The label every served job and every runner must carry.
pub const SELF_HOSTED: &str = "self-hosted";

/// Requests kept back from polling for jitconfig mints and runner deletes.
pub const DEFAULT_RESERVE: u64 = 1000;

/// The whole file.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GhaConfig {
    /// `[app]`.
    #[serde(default)]
    pub app: AppSection,
    /// `[budget]`.
    #[serde(default)]
    pub budget: BudgetSection,
    /// `[[repo]]`, in file order.
    #[serde(default, rename = "repo")]
    pub repos: Vec<RepoConfig>,
}

/// `[app]`: the GitHub App installation. The App ID and key come from the
/// environment (`secrets run`), never from this file.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppSection {
    /// Without it, every served repository is asked for its installation, and
    /// all of them must name the same one.
    #[serde(default)]
    pub installation_id: Option<u64>,
}

/// `[budget]`: the installation's request budget.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetSection {
    /// Below this many remaining requests, polling stops until the limit resets.
    #[serde(default = "default_reserve")]
    pub reserve: u64,
}

impl Default for BudgetSection {
    fn default() -> Self {
        Self {
            reserve: DEFAULT_RESERVE,
        }
    }
}

fn default_reserve() -> u64 {
    DEFAULT_RESERVE
}

/// One `[[repo]]`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoConfig {
    /// `owner/repo`.
    pub name: String,
    /// The runner's labels. A queued job is served only when its labels are a
    /// subset of these. Must include `self-hosted`.
    pub labels: Vec<String>,
    /// What a ticket's node needs (`ram = "16G"`, ...), passed to the ticket.
    #[serde(default)]
    pub needs: toml::Table,
    /// The blut pool the ticket takes a slot from. Default `gha-<repo>`.
    #[serde(default)]
    pub pool: Option<String>,
    /// How many runners of this repository may run at once.
    #[serde(default = "one")]
    pub slots: u32,
    /// Environment for the runner node. Never credentials.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Where the runner's work folders live.
    #[serde(default)]
    pub work_root: Option<PathBuf>,
    /// How the runner is started.
    #[serde(default)]
    pub launcher: Launcher,
    /// What a person's `blut cancel` of a ticket does to the GitHub run.
    #[serde(default = "leave")]
    pub on_blut_cancel: OnCancel,
    /// What a superseded ticket does to the older GitHub run.
    #[serde(default = "cancel_run")]
    pub on_supersede: OnCancel,
    /// The most tickets waiting at once for this repository. Default `slots`.
    #[serde(default)]
    pub max_waiting: Option<u32>,
    /// `shadow` records decisions only; `live` acts on them.
    #[serde(default)]
    pub mode: Mode,
    /// Live mode: registered runners are `<runner_prefix>-<slot>`. Default
    /// `<repo>-local`, lowercased.
    #[serde(default)]
    pub runner_prefix: Option<String>,
    /// Live mode: how the runner hands its JIT config to `run.sh`.
    #[serde(default)]
    pub jitconfig_via: JitconfigVia,
    /// Live mode: the longest a runner may live, in seconds.
    #[serde(default = "default_max_job_secs")]
    pub max_job_secs: u64,
}

/// The default [`RepoConfig::max_job_secs`]: one hour.
pub const DEFAULT_MAX_JOB_SECS: u64 = 3600;

fn default_max_job_secs() -> u64 {
    DEFAULT_MAX_JOB_SECS
}

/// How `blut-gha runner` hands the JIT config to `run.sh`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum JitconfigVia {
    /// `ACTIONS_RUNNER_INPUT_JITCONFIG` in run.sh's environment.
    #[default]
    Env,
    /// `run.sh --jitconfig <config>`.
    Arg,
}

impl JitconfigVia {
    /// The `--jitconfig-via` word.
    pub fn as_str(self) -> &'static str {
        match self {
            JitconfigVia::Env => "env",
            JitconfigVia::Arg => "arg",
        }
    }
}

fn one() -> u32 {
    1
}

fn leave() -> OnCancel {
    OnCancel::Leave
}

fn cancel_run() -> OnCancel {
    OnCancel::CancelRun
}

/// How a runner is started. Only the host launcher exists.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Launcher {
    /// As the owner's user, on this host.
    #[default]
    Host,
}

/// What happens to the GitHub run when its ticket is cancelled here.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OnCancel {
    /// Cancel the GitHub run, once.
    CancelRun,
    /// Leave it queued on GitHub, which fails it after 24 hours.
    Leave,
}

/// Whether blut-gha acts on its decisions for a repository.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Record the decisions in the snapshot; start nothing.
    #[default]
    Shadow,
    /// Act on them.
    Live,
}

/// A config that cannot be used. The message names the file and the key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl RepoConfig {
    /// The owner half of `owner/repo`.
    pub fn owner(&self) -> &str {
        self.name.split_once('/').map_or("", |(o, _)| o)
    }

    /// The repo half of `owner/repo`, as GitHub's `repositories` field wants it.
    pub fn short_name(&self) -> &str {
        self.name.split_once('/').map_or("", |(_, r)| r)
    }

    /// The blut pool its tickets use.
    pub fn pool_name(&self) -> String {
        match &self.pool {
            Some(p) => p.clone(),
            None => format!("gha-{}", self.short_name().to_ascii_lowercase()),
        }
    }

    /// Registered runners are `<this>-<slot>`.
    pub fn runner_prefix(&self) -> String {
        match &self.runner_prefix {
            Some(p) => p.clone(),
            None => format!("{}-local", self.short_name().to_ascii_lowercase()),
        }
    }

    /// The slot directories' parent: `work_root`, else
    /// `<data_home>/blut-gha/<owner>-<repo>`, lowercased.
    pub fn work_root_or(&self, data_home: &Path) -> PathBuf {
        match &self.work_root {
            Some(w) => w.clone(),
            None => data_home.join("blut-gha").join(format!(
                "{}-{}",
                self.owner().to_ascii_lowercase(),
                self.short_name().to_ascii_lowercase()
            )),
        }
    }

    /// The most waiting tickets: `max_waiting`, or `slots`.
    pub fn max_waiting(&self) -> u32 {
        self.max_waiting.unwrap_or(self.slots)
    }

    /// The runner labels, lowercased (GitHub matches labels without case).
    pub fn label_set(&self) -> BTreeSet<String> {
        self.labels.iter().map(|l| l.to_ascii_lowercase()).collect()
    }

    /// The runner labels, lowercased and sorted: the ticket key's labels.
    pub fn label_key(&self) -> Vec<String> {
        self.label_set().into_iter().collect()
    }

    /// `github.com/owner/repo`, the project name blut uses for it.
    pub fn project(&self) -> String {
        blut_types::sched::normalize_project(&format!("https://github.com/{}", self.name))
    }
}

impl GhaConfig {
    /// Parse and check `text`, read from `origin` (named in errors).
    pub fn parse(text: &str, origin: &Path) -> Result<Self, ConfigError> {
        let cfg: GhaConfig = toml::from_str(text)
            .map_err(|e| ConfigError(format!("{}: {}", origin.display(), e.message())))?;
        cfg.check()
            .map_err(|e| ConfigError(format!("{}: {e}", origin.display())))?;
        Ok(cfg)
    }

    /// Read and check the file at `path`.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ConfigError(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&text, path)
    }

    /// The `owner/repo` names, in file order.
    pub fn repo_names(&self) -> Vec<String> {
        self.repos.iter().map(|r| r.name.clone()).collect()
    }

    /// The repository names (without the owner), as the token request wants them.
    pub fn short_names(&self) -> Vec<String> {
        self.repos
            .iter()
            .map(|r| r.short_name().to_string())
            .collect()
    }

    /// Whether any repository is in live mode.
    pub fn any_live(&self) -> bool {
        self.repos.iter().any(|r| r.mode == Mode::Live)
    }

    fn check(&self) -> Result<(), String> {
        if self.repos.is_empty() {
            return Err("no [[repo]]: blut-gha has nothing to serve".into());
        }
        if self.app.installation_id == Some(0) {
            return Err("[app] installation_id must be a positive number".into());
        }
        let mut seen = BTreeSet::new();
        let owner = self.repos[0].owner().to_ascii_lowercase();
        for r in &self.repos {
            let at = format!("[[repo]] {:?}", r.name);
            if !valid_repo_name(&r.name) {
                return Err(format!("{at}: name must be owner/repo"));
            }
            if !seen.insert(r.name.to_ascii_lowercase()) {
                return Err(format!("{at}: listed twice"));
            }
            if r.owner().to_ascii_lowercase() != owner {
                return Err(format!(
                    "{at}: every repository must belong to one owner (one App installation), \
                     and the first one belongs to {owner:?}"
                ));
            }
            check_labels(&r.labels).map_err(|e| format!("{at}: labels {e}"))?;
            if r.slots == 0 {
                return Err(format!("{at}: slots must be at least 1"));
            }
            if r.max_waiting == Some(0) {
                return Err(format!(
                    "{at}: max_waiting = 0 would never file a ticket; remove the repo instead"
                ));
            }
            if r.slots > MAX_SLOTS {
                return Err(format!("{at}: slots must be at most {MAX_SLOTS}"));
            }
            if let Some(p) = &r.runner_prefix
                && !valid_runner_prefix(p)
            {
                return Err(format!(
                    "{at}: runner_prefix {p:?} must be 1-40 of a-z, 0-9 and '-'"
                ));
            }
            if r.mode == Mode::Live && !valid_runner_prefix(&r.runner_prefix()) {
                return Err(format!(
                    "{at}: the default runner name prefix {:?} is not 1-40 of a-z, 0-9 and '-'; \
                     set runner_prefix",
                    r.runner_prefix()
                ));
            }
            if let Some(w) = &r.work_root
                && !w.is_absolute()
            {
                return Err(format!("{at}: work_root must be an absolute path"));
            }
            if !(60..=MAX_JOB_SECS_LIMIT).contains(&r.max_job_secs) {
                return Err(format!(
                    "{at}: max_job_secs must be 60..={MAX_JOB_SECS_LIMIT}"
                ));
            }
            if let Some(p) = &r.pool
                && !valid_token(p)
            {
                return Err(format!(
                    "{at}: pool {p:?} must be letters, digits, '-', '_' or '.'"
                ));
            }
            for key in r.env.keys() {
                if !valid_env_name(key) {
                    return Err(format!("{at}: env key {key:?} is not a variable name"));
                }
                if key.starts_with("BLUT_GHA_") || key == "GITHUB_TOKEN" || key == "GH_TOKEN" {
                    return Err(format!(
                        "{at}: env key {key:?} would hand a credential to a job; \
                         runner env never carries one"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn check_labels(labels: &[String]) -> Result<(), String> {
    if labels.is_empty() {
        return Err("must not be empty".into());
    }
    let mut seen = BTreeSet::new();
    for l in labels {
        if l.trim().is_empty() || l.trim() != l {
            return Err(format!("{l:?} is empty or padded"));
        }
        if !seen.insert(l.to_ascii_lowercase()) {
            return Err(format!("{l:?} is listed twice"));
        }
    }
    if !seen.contains(SELF_HOSTED) {
        return Err(format!("must include {SELF_HOSTED:?}"));
    }
    Ok(())
}

/// The most slots a repository may have.
pub const MAX_SLOTS: u32 = 64;
/// The longest `max_job_secs`: GitHub's own job limit on self-hosted runners
/// is 5 days, but a ticket waits 23 h at most and a runner past a day is stuck.
pub const MAX_JOB_SECS_LIMIT: u64 = 86_400;

fn valid_runner_prefix(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 40
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn valid_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 100
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn valid_repo_name(s: &str) -> bool {
    match s.split_once('/') {
        Some((o, r)) => valid_token(o) && valid_token(r) && r != "." && r != "..",
        None => false,
    }
}

fn valid_env_name(s: &str) -> bool {
    let mut bytes = s.bytes();
    matches!(bytes.next(), Some(b) if b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Where the config lives: `$BLUT_GHA_CONFIG`, else
/// `$XDG_CONFIG_HOME/blut/gha.toml`, else `~/.config/blut/gha.toml`.
pub fn default_path(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, ConfigError> {
    if let Some(p) = env("BLUT_GHA_CONFIG").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    if let Some(x) = env("XDG_CONFIG_HOME").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(x).join("blut").join("gha.toml"));
    }
    match env("HOME").filter(|p| !p.is_empty()) {
        Some(h) => Ok(PathBuf::from(h)
            .join(".config")
            .join("blut")
            .join("gha.toml")),
        None => Err(ConfigError(
            "neither XDG_CONFIG_HOME nor HOME is set; pass --config".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<GhaConfig, ConfigError> {
        GhaConfig::parse(text, Path::new("gha.toml"))
    }

    const MINIMAL: &str = r#"
[[repo]]
name = "Quitetall/LamQuant"
labels = ["self-hosted", "linux"]
"#;

    #[test]
    fn minimal_repo_gets_the_documented_defaults() {
        let cfg = parse(MINIMAL).unwrap();
        let r = &cfg.repos[0];
        assert_eq!(cfg.app.installation_id, None);
        assert_eq!(cfg.budget.reserve, 1000);
        assert_eq!(r.slots, 1);
        assert_eq!(r.max_waiting(), 1);
        assert_eq!(r.pool_name(), "gha-lamquant");
        assert_eq!(r.mode, Mode::Shadow);
        assert_eq!(r.launcher, Launcher::Host);
        assert_eq!(r.on_blut_cancel, OnCancel::Leave);
        assert_eq!(r.on_supersede, OnCancel::CancelRun);
        assert_eq!(r.project(), "github.com/Quitetall/LamQuant");
        assert_eq!(r.short_name(), "LamQuant");
        assert!(!cfg.any_live());
    }

    #[test]
    fn full_repo_parses_every_key() {
        let cfg = parse(
            r#"
[app]
installation_id = 42
[budget]
reserve = 500
[[repo]]
name = "Quitetall/HeterogeneousPhysicsRuntime"
labels = ["self-hosted", "Linux", "hpr"]
needs = { ram = "16G", cpu = 4 }
pool = "gha-hpr"
slots = 2
env = { CARGO_TERM_COLOR = "never" }
work_root = "/home/u/.local/share/hpr-ci-work"
launcher = "host"
on_blut_cancel = "cancel-run"
on_supersede = "leave"
max_waiting = 3
mode = "live"
"#,
        )
        .unwrap();
        let r = &cfg.repos[0];
        assert_eq!(cfg.app.installation_id, Some(42));
        assert_eq!(cfg.budget.reserve, 500);
        assert_eq!(r.pool_name(), "gha-hpr");
        assert_eq!(r.max_waiting(), 3);
        assert_eq!(r.on_blut_cancel, OnCancel::CancelRun);
        assert_eq!(r.on_supersede, OnCancel::Leave);
        assert_eq!(r.mode, Mode::Live);
        assert_eq!(r.needs.get("cpu").and_then(|v| v.as_integer()), Some(4));
        assert_eq!(r.label_key(), vec!["hpr", "linux", "self-hosted"]);
        assert!(cfg.any_live());
    }

    #[test]
    fn refusals_name_the_problem() {
        let cases: &[(&str, &str)] = &[
            ("", "no [[repo]]"),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"linux\"]\n",
                "must include",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = []\n",
                "must not be empty",
            ),
            (
                "[[repo]]\nname = \"ab\"\nlabels = [\"self-hosted\"]\n",
                "owner/repo",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\ntypo = 1\n",
                "unknown field",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\nmode = \"loud\"\n",
                "unknown variant",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\nslots = 0\n",
                "slots",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\nmax_waiting = 0\n",
                "max_waiting",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\n[[repo]]\nname = \"A/B\"\nlabels = [\"self-hosted\"]\n",
                "listed twice",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\n[[repo]]\nname = \"c/d\"\nlabels = [\"self-hosted\"]\n",
                "one owner",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\nenv = { BLUT_GHA_APP_KEY_B64 = \"x\" }\n",
                "credential",
            ),
            (
                "[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\", \"Self-Hosted\"]\n",
                "listed twice",
            ),
            (
                "[app]\ninstallation_id = 0\n[[repo]]\nname = \"a/b\"\nlabels = [\"self-hosted\"]\n",
                "positive",
            ),
        ];
        for (text, want) in cases {
            let err = parse(text).unwrap_err().0;
            assert!(err.contains(want), "{text:?}: {err:?} lacks {want:?}");
            assert!(
                err.starts_with("gha.toml: "),
                "{err:?} does not name the file"
            );
        }
    }

    #[test]
    fn default_path_follows_xdg_then_home() {
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                vars.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| OsString::from(v))
            }
        };
        let p = default_path(&env(&[("HOME", "/h")])).unwrap();
        assert_eq!(p, PathBuf::from("/h/.config/blut/gha.toml"));
        let p = default_path(&env(&[("HOME", "/h"), ("XDG_CONFIG_HOME", "/x")])).unwrap();
        assert_eq!(p, PathBuf::from("/x/blut/gha.toml"));
        let p = default_path(&env(&[("HOME", "/h"), ("BLUT_GHA_CONFIG", "/c.toml")])).unwrap();
        assert_eq!(p, PathBuf::from("/c.toml"));
        assert!(default_path(&env(&[])).is_err());
    }
}
