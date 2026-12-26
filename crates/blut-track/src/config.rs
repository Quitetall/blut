// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `track.toml`: the sinks and the routes that pick them.
//!
//! Found at `--config`, else `$BLUT_TRACK_CONFIG`, else
//! `$XDG_CONFIG_HOME/blut/track.toml` (`~/.config/blut/track.toml`). Never in
//! `broker.toml`. Every table refuses unknown keys, so a misspelt key is an
//! error rather than a silent default.
//!
//! ```toml
//! [track]
//! poll_secs = 10
//!
//! [[track.sink]]
//! name = "lab"
//! kind = "mlflow"
//! url = "http://127.0.0.1:5000"
//! token = { name = "MLFLOW_TRACKING_TOKEN" }   # optional, resolved at send time
//!
//! [[track.sink]]
//! name = "wb"
//! kind = "wandb"             # or "trackio": through the Python bridge
//! python = "/opt/venv/bin/python"
//!
//! [[track.route]]
//! name = "research"
//! sinks = ["lab"]
//! tenant = "research"        # optional: a tenant, or its project
//! ```

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use blut_types::secrets::SecretRef;
use serde::Deserialize;

/// The environment variable that names the config file.
pub const CONFIG_ENV: &str = "BLUT_TRACK_CONFIG";
/// The config file's name under `$XDG_CONFIG_HOME/blut`.
pub const CONFIG_FILE: &str = "track.toml";

/// The whole file.
#[non_exhaustive]
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackConfig {
    /// The `[track]` table.
    #[serde(default)]
    pub track: TrackTable,
}

/// The `[track]` table.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackTable {
    /// Seconds between polls of `run`. At least 1.
    #[serde(default = "default_poll_secs")]
    pub poll_secs: u64,
    /// The `blut` program run for `exp link`, `export sweep --quick` and
    /// `export names` (which judges each name before it leaves the machine).
    #[serde(default = "default_blut")]
    pub blut: String,
    /// The most metric lines read from one run in one poll.
    #[serde(default = "default_max_lines")]
    pub max_lines_per_poll: usize,
    /// The configured sinks.
    #[serde(default)]
    pub sink: Vec<SinkSpec>,
    /// The routes, in order.
    #[serde(default)]
    pub route: Vec<Route>,
}

impl Default for TrackTable {
    fn default() -> Self {
        Self {
            poll_secs: default_poll_secs(),
            blut: default_blut(),
            max_lines_per_poll: default_max_lines(),
            sink: Vec::new(),
            route: Vec::new(),
        }
    }
}

fn default_poll_secs() -> u64 {
    10
}

fn default_blut() -> String {
    "blut".into()
}

fn default_max_lines() -> usize {
    20_000
}

/// One configured tracker.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum SinkSpec {
    /// An MLflow tracking server, over its REST API.
    Mlflow {
        /// The sink's name: what routes, `[track] mirror` and links use.
        name: String,
        /// The tracking server, e.g. `http://127.0.0.1:5000`.
        url: String,
        /// A bearer token, by reference; resolved at each send.
        #[serde(default)]
        token: Option<SecretRef>,
        /// The MLflow experiment of a run whose `[track] project` is unset.
        #[serde(default = "default_experiment")]
        experiment: String,
    },
    /// Weights & Biases, offline, through the Python bridge.
    Wandb {
        /// The sink's name.
        name: String,
        /// The interpreter that has `wandb`.
        #[serde(default = "default_python")]
        python: String,
        /// The W&B project of a run whose `[track] project` is unset.
        #[serde(default = "default_experiment")]
        project: String,
        /// The W&B entity (team or user), when set.
        #[serde(default)]
        entity: Option<String>,
        /// Where the offline runs are written. Default: the sink's folder
        /// under the state directory.
        #[serde(default)]
        dir: Option<PathBuf>,
        /// Whether a finished run is uploaded. `on-finish` is off-box.
        #[serde(default)]
        sync: WandbSync,
        /// The API key, by reference; given to the bridge as `WANDB_API_KEY`.
        #[serde(default)]
        api_key: Option<SecretRef>,
        /// The longest one bridge request may take, in seconds.
        #[serde(default = "default_timeout_secs")]
        timeout_secs: u64,
    },
    /// Trackio, through the Python bridge.
    Trackio {
        /// The sink's name.
        name: String,
        /// The interpreter that has `trackio`.
        #[serde(default = "default_python")]
        python: String,
        /// The Trackio project of a run whose `[track] project` is unset.
        #[serde(default = "default_experiment")]
        project: String,
        /// `TRACKIO_DIR`, when set; else Trackio's default.
        #[serde(default)]
        dir: Option<PathBuf>,
        /// A Trackio server. Off-box.
        #[serde(default)]
        server_url: Option<String>,
        /// A Hugging Face Space (`user/space`). Off-box.
        #[serde(default)]
        space_id: Option<String>,
        /// A Hugging Face token, by reference; given as `HF_TOKEN`.
        #[serde(default)]
        token: Option<SecretRef>,
        /// The server's write token, by reference; the bridge adds it to
        /// `server_url` itself, so it is never written in the config.
        #[serde(default)]
        write_token: Option<SecretRef>,
        /// The longest one bridge request may take, in seconds.
        #[serde(default = "default_timeout_secs")]
        timeout_secs: u64,
    },
}

/// Whether a W&B sink uploads its offline runs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WandbSync {
    /// Never: the runs stay on this machine.
    #[default]
    Never,
    /// `wandb sync` each run when it is closed: off-box.
    OnFinish,
}

fn default_python() -> String {
    "python3".into()
}

fn default_timeout_secs() -> u64 {
    120
}

fn default_experiment() -> String {
    "blut".into()
}

impl SinkSpec {
    /// Its name.
    pub fn name(&self) -> &str {
        match self {
            Self::Mlflow { name, .. } | Self::Wandb { name, .. } | Self::Trackio { name, .. } => {
                name
            }
        }
    }

    /// Its kind, as a link records it.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Mlflow { .. } => "mlflow",
            Self::Wandb { .. } => "wandb",
            Self::Trackio { .. } => "trackio",
        }
    }
}

/// A route: which runs go to which sinks. Every matcher that is set must
/// match; a route with none matches every run.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    /// The route's name.
    pub name: String,
    /// The sinks a matching run goes to.
    pub sinks: Vec<String>,
    /// A tenant (`project/domain`), or a project, which matches its domains.
    #[serde(default)]
    pub tenant: Option<String>,
    /// The experiment.
    #[serde(default)]
    pub experiment: Option<String>,
    /// The recipe.
    #[serde(default)]
    pub recipe: Option<String>,
}

impl Route {
    /// Whether a run of `tenant`, `experiment` and `recipe` matches.
    pub fn matches(&self, tenant: &str, experiment: Option<&str>, recipe: &str) -> bool {
        let tenant_ok = self.tenant.as_deref().is_none_or(|want| {
            let have = if tenant.is_empty() { "default" } else { tenant };
            have == want || (!want.contains('/') && have.split('/').next() == Some(want))
        });
        let exp_ok = self
            .experiment
            .as_deref()
            .is_none_or(|want| experiment == Some(want));
        let recipe_ok = self.recipe.as_deref().is_none_or(|want| recipe == want);
        tenant_ok && exp_ok && recipe_ok
    }
}

/// A sink, route or run name: letters, digits, `-`, `_` and `.`.
pub fn safe_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl TrackConfig {
    /// Parse and check `text`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Self = toml::from_str(text).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    /// Read and check the file at `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The sink named `name`.
    pub fn sink(&self, name: &str) -> Option<&SinkSpec> {
        self.track.sink.iter().find(|s| s.name() == name)
    }

    fn validate(&self) -> Result<(), String> {
        let t = &self.track;
        if t.poll_secs == 0 {
            return Err("[track] poll_secs must be at least 1".into());
        }
        if t.max_lines_per_poll == 0 {
            return Err("[track] max_lines_per_poll must be at least 1".into());
        }
        if t.blut.trim().is_empty() {
            return Err("[track] blut must name a program".into());
        }
        let mut names = std::collections::HashSet::new();
        for sink in &t.sink {
            let name = sink.name();
            if !safe_name(name) {
                return Err(format!("invalid sink name {name:?}"));
            }
            if !names.insert(name.to_string()) {
                return Err(format!("duplicate sink name {name:?}"));
            }
            match sink {
                SinkSpec::Mlflow {
                    url,
                    token,
                    experiment,
                    ..
                } => {
                    check_url(name, url)?;
                    if let Some(token) = token {
                        check_secret(name, token)?;
                    }
                    if experiment.trim().is_empty() || experiment.chars().any(char::is_control) {
                        return Err(format!(
                            "sink {name:?}: experiment must be one line of text"
                        ));
                    }
                }
                SinkSpec::Wandb {
                    python,
                    project,
                    entity,
                    api_key,
                    timeout_secs,
                    ..
                } => {
                    check_bridge(name, python, project, *timeout_secs)?;
                    if let Some(entity) = entity
                        && !safe_name(entity)
                    {
                        return Err(format!("sink {name:?}: invalid entity {entity:?}"));
                    }
                    if let Some(key) = api_key {
                        check_secret(name, key)?;
                    }
                }
                SinkSpec::Trackio {
                    python,
                    project,
                    server_url,
                    space_id,
                    token,
                    write_token,
                    timeout_secs,
                    ..
                } => {
                    check_bridge(name, python, project, *timeout_secs)?;
                    if let Some(url) = server_url {
                        check_url(name, url)?;
                        if url.contains(['?', '#']) {
                            return Err(format!(
                                "sink {name:?}: server_url takes no query; put the write token in write_token"
                            ));
                        }
                    }
                    if let Some(space) = space_id
                        && !space
                            .split_once('/')
                            .is_some_and(|(user, repo)| safe_name(user) && safe_name(repo))
                    {
                        return Err(format!(
                            "sink {name:?}: space_id must be user/space, got {space:?}"
                        ));
                    }
                    for secret in [token, write_token].into_iter().flatten() {
                        check_secret(name, secret)?;
                    }
                    if write_token.is_some() && server_url.is_none() {
                        return Err(format!("sink {name:?}: write_token needs server_url"));
                    }
                }
            }
        }
        let mut routes = std::collections::HashSet::new();
        for route in &t.route {
            if !safe_name(&route.name) {
                return Err(format!("invalid route name {:?}", route.name));
            }
            if !routes.insert(route.name.clone()) {
                return Err(format!("duplicate route name {:?}", route.name));
            }
            if route.sinks.is_empty() {
                return Err(format!("route {:?} has no sinks", route.name));
            }
            for sink in &route.sinks {
                if !names.contains(sink) {
                    return Err(format!(
                        "route {:?} names unknown sink {sink:?}",
                        route.name
                    ));
                }
            }
            if let Some(tenant) = &route.tenant
                && blut_types::tenant::Tenant::parse(tenant)
                    .is_none_or(|parsed| parsed.to_string() != *tenant)
            {
                return Err(format!(
                    "route {:?}: {tenant:?} is not a tenant",
                    route.name
                ));
            }
        }
        Ok(())
    }
}

fn check_url(sink: &str, url: &str) -> Result<(), String> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| format!("sink {sink:?}: url must start with http:// or https://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() || host.contains('@') || url.chars().any(|c| c.is_whitespace()) {
        return Err(format!(
            "sink {sink:?}: url needs a host and no credentials or spaces"
        ));
    }
    Ok(())
}

fn check_bridge(sink: &str, python: &str, project: &str, timeout_secs: u64) -> Result<(), String> {
    if python.trim().is_empty() || python.chars().any(char::is_control) {
        return Err(format!("sink {sink:?}: python must name an interpreter"));
    }
    if project.trim().is_empty() || project.chars().any(char::is_control) {
        return Err(format!("sink {sink:?}: project must be one line of text"));
    }
    if timeout_secs == 0 {
        return Err(format!("sink {sink:?}: timeout_secs must be at least 1"));
    }
    Ok(())
}

fn check_secret(sink: &str, secret: &SecretRef) -> Result<(), String> {
    secret
        .validate()
        .map_err(|e| format!("sink {sink:?}: bad token reference: {e}"))?;
    if secret.restricted {
        return Err(format!(
            "sink {sink:?}: token {:?} is restricted and never resolves in a sidecar",
            secret.name
        ));
    }
    Ok(())
}

/// The config path: `explicit`, else `$BLUT_TRACK_CONFIG`, else
/// `$XDG_CONFIG_HOME/blut/track.toml`, else `$HOME/.config/blut/track.toml`.
pub fn config_path(
    explicit: Option<&Path>,
    env: &dyn Fn(&str) -> Option<OsString>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = env(CONFIG_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    if let Some(xdg) = env("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(xdg).join("blut").join(CONFIG_FILE));
    }
    match env("HOME").filter(|v| !v.is_empty()) {
        Some(home) => Ok(PathBuf::from(home)
            .join(".config")
            .join("blut")
            .join(CONFIG_FILE)),
        None => Err("no track.toml: set --config, $BLUT_TRACK_CONFIG or $HOME".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_match_tenant_projects_experiments_and_recipes() {
        let route = Route {
            name: "r".into(),
            sinks: vec!["s".into()],
            tenant: Some("research".into()),
            experiment: None,
            recipe: None,
        };
        assert!(route.matches("research", None, "x"));
        assert!(route.matches("research/vision", None, "x"));
        assert!(!route.matches("researchers", None, "x"));
        assert!(!route.matches("", None, "x"));
        let any = Route {
            tenant: None,
            experiment: Some("lr".into()),
            ..route.clone()
        };
        assert!(any.matches("", Some("lr"), "x"));
        assert!(!any.matches("", None, "x"));
        let default = Route {
            tenant: Some("default".into()),
            ..route
        };
        assert!(default.matches("", None, "x"));
    }

    #[test]
    fn config_path_prefers_flag_then_env_then_xdg() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == k)
                    .map(|(_, v)| OsString::from(*v))
            }
        };
        let e = env(&[
            ("BLUT_TRACK_CONFIG", "/env/t.toml"),
            ("XDG_CONFIG_HOME", "/xdg"),
            ("HOME", "/home/u"),
        ]);
        assert_eq!(
            config_path(Some(Path::new("/flag.toml")), &e).unwrap(),
            PathBuf::from("/flag.toml")
        );
        assert_eq!(config_path(None, &e).unwrap(), PathBuf::from("/env/t.toml"));
        let e = env(&[("XDG_CONFIG_HOME", "/xdg"), ("HOME", "/home/u")]);
        assert_eq!(
            config_path(None, &e).unwrap(),
            PathBuf::from("/xdg/blut/track.toml")
        );
        let e = env(&[("HOME", "/home/u")]);
        assert_eq!(
            config_path(None, &e).unwrap(),
            PathBuf::from("/home/u/.config/blut/track.toml")
        );
    }
}
