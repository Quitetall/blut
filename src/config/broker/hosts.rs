// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[hosts.<name>]` of `broker.toml` (#144): the SSH hosts a plan node may be
//! placed on, by name, with `launch = "ssh:<name>,..."` or `launch = "auto"`.
//! See docs/GENERAL_RUNNER.md, "Placement".
//!
//! ```toml
//! [hosts.gpu-box]
//! ssh = "me@gpu-box.lan"                # [user@]host; default: the table's name
//! port = 2222                           # default: ssh's own configuration
//! identity = "~/.ssh/id_ed25519"        # passed with -i; default: ssh's own
//! blut_bin = "/home/me/.cargo/bin/blut" # default: blut on the remote PATH
//! ```
//!
//! `address` is read as another name for `ssh`. A name is ASCII letters,
//! digits, `.`, `_` and `-`, so a host list `ssh:a,b` always splits cleanly.
//! The remote host runs the same build (its code identity must match) and
//! admits each node through its own `broker.toml`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::ssh::transport::SshTarget;

/// `[hosts.<name>]`: one table per host, by name.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HostsConfig(pub(crate) BTreeMap<String, HostConfig>);

impl HostsConfig {
    /// No hosts.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add (or replace) host `name`.
    pub fn with_host(mut self, name: impl Into<String>, host: HostConfig) -> Self {
        self.0.insert(name.into(), host);
        self
    }

    /// Host `name`, when configured.
    pub fn get(&self, name: &str) -> Option<&HostConfig> {
        self.0.get(name)
    }

    /// Every host, by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &HostConfig)> {
        self.0.iter().map(|(name, host)| (name.as_str(), host))
    }

    /// Whether no host is configured.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Every host as an SSH target, by name, in name order. Fails naming the
    /// first host whose name or settings ssh could not use.
    pub(crate) fn targets(&self) -> Result<Vec<(String, SshTarget)>> {
        self.iter()
            .map(|(name, host)| Ok((name.to_string(), host.target(name)?)))
            .collect()
    }
}

/// One SSH host.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HostConfig {
    /// `[user@]host` to connect to; the table's name when unset.
    #[serde(alias = "address", skip_serializing_if = "Option::is_none")]
    pub ssh: Option<String>,
    /// The port; ssh's own configuration when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// The private key file passed with `-i`; a leading `~/` is the home
    /// directory. ssh's own configuration when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity: Option<PathBuf>,
    /// The blut program on the remote host; `blut` (on the remote `PATH`)
    /// when unset. A non-interactive ssh session often lacks `~/.cargo/bin`
    /// on `PATH`, so an absolute path is safest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blut_bin: Option<String>,
}

impl HostConfig {
    /// A host reached at its table's name with ssh's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Connect to `destination` (`[user@]host`).
    pub fn with_ssh(mut self, destination: impl Into<String>) -> Self {
        self.ssh = Some(destination.into());
        self
    }

    /// Connect to `port`.
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = Some(port);
        self
    }

    /// Authenticate with the key in `identity`.
    pub fn with_identity(mut self, identity: impl Into<PathBuf>) -> Self {
        self.identity = Some(identity.into());
        self
    }

    /// Run `blut_bin` on the remote host.
    pub fn with_blut_bin(mut self, blut_bin: impl Into<String>) -> Self {
        self.blut_bin = Some(blut_bin.into());
        self
    }

    /// The SSH target of this host, configured as `name`. Fails naming the
    /// host when the name is not a plain word, or the destination is one ssh
    /// could read as an option.
    pub(crate) fn target(&self, name: &str) -> Result<SshTarget> {
        check_name(name)?;
        let destination = self.ssh.as_deref().unwrap_or(name);
        let (user, host) = match destination.rsplit_once('@') {
            Some((user, host)) => (Some(user), host),
            None => (None, destination),
        };
        let mut target = SshTarget::new(host);
        if let Some(user) = user {
            target = target.with_user(user);
        }
        if let Some(port) = self.port {
            if port == 0 {
                bail!("[hosts.{name}]: port 0 is not a port");
            }
            target = target.with_port(port);
        }
        if let Some(identity) = &self.identity {
            target = target.with_identity(expand_home(identity));
        }
        if let Some(blut_bin) = &self.blut_bin {
            if blut_bin.trim().is_empty() {
                bail!("[hosts.{name}]: blut_bin is empty");
            }
            target = target.with_blut_bin(blut_bin.clone());
        }
        target
            .destination()
            .map_err(|e| anyhow!("[hosts.{name}]: {e}"))?;
        Ok(target)
    }
}

/// A host name: ASCII letters, digits, `.`, `_` and `-`, not starting with
/// `-`, at most 64 bytes.
fn check_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('-')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if ok {
        Ok(())
    } else {
        bail!(
            "[hosts.{}]: a host name is ASCII letters, digits, '.', '_' and '-'",
            name.escape_debug()
        )
    }
}

/// `path` with a leading `~/` replaced by the home directory.
fn expand_home(path: &std::path::Path) -> PathBuf {
    match (path.strip_prefix("~"), dirs::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> std::result::Result<HostsConfig, toml::de::Error> {
        #[derive(Deserialize)]
        struct File {
            #[serde(default)]
            hosts: HostsConfig,
        }
        toml::from_str::<File>(text).map(|file| file.hosts)
    }

    #[test]
    fn hosts_parse_into_targets() {
        let hosts = parse(
            r#"
[hosts.gpu-box]
ssh = "me@gpu-box.lan"
port = 2222
identity = "/keys/id_ed25519"
blut_bin = "/opt/blut/bin/blut"

[hosts.peer]
address = "peer.example"

[hosts.lab]
"#,
        )
        .unwrap();
        let targets = hosts.targets().unwrap();
        let names: Vec<&str> = targets.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["gpu-box", "lab", "peer"], "name order");
        assert_eq!(
            targets[0].1,
            SshTarget::new("gpu-box.lan")
                .with_user("me")
                .with_port(2222)
                .with_identity("/keys/id_ed25519")
                .with_blut_bin("/opt/blut/bin/blut")
        );
        assert_eq!(targets[1].1, SshTarget::new("lab"), "the name is the host");
        assert_eq!(
            targets[2].1,
            SshTarget::new("peer.example"),
            "address = ssh"
        );
        assert_eq!(
            hosts.get("gpu-box").and_then(|h| h.port),
            Some(2222),
            "the typed settings stay readable"
        );
    }

    #[test]
    fn unknown_keys_and_wrong_types_fail_to_load() {
        assert!(parse("[hosts.a]\nhostname = \"x\"\n").is_err());
        assert!(parse("[hosts.a]\nport = \"22\"\n").is_err());
        assert!(parse("[hosts.a]\nport = 70000\n").is_err());
    }

    #[test]
    fn names_and_destinations_ssh_would_misread_are_refused() {
        for (name, host) in [
            ("a,b", HostConfig::new()),
            ("-oProxyCommand=x", HostConfig::new()),
            ("ok", HostConfig::new().with_ssh("-oProxyCommand=x")),
            ("ok", HostConfig::new().with_ssh("me@-host")),
            ("ok", HostConfig::new().with_ssh("two words")),
            ("ok", HostConfig::new().with_port(0)),
            ("ok", HostConfig::new().with_blut_bin(" ")),
        ] {
            let err = HostsConfig::new()
                .with_host(name, host)
                .targets()
                .expect_err(name);
            assert!(err.to_string().contains("[hosts."), "{err}");
        }
    }

    #[test]
    fn a_leading_tilde_is_the_home_directory() {
        let Some(home) = dirs::home_dir() else {
            return;
        };
        let target = HostConfig::new()
            .with_identity("~/.ssh/id_ed25519")
            .target("h")
            .unwrap();
        assert_eq!(target.identity, Some(home.join(".ssh/id_ed25519")));
    }
}
