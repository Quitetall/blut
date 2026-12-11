// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `AWS_*` environment a tier is configured from, and the redaction of
//! its credential values from every message the tier returns.

use anyhow::bail;

/// The `AWS_*` variables, read once when a tier is opened. `Debug` shows the
/// names only.
#[derive(Clone, Default)]
pub(crate) struct AwsEnv {
    vars: Vec<(String, String)>,
}

impl std::fmt::Debug for AwsEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.vars.iter().map(|(name, _)| name))
            .finish()
    }
}

impl AwsEnv {
    /// Every `AWS_*` variable of this process whose name and value are UTF-8.
    pub(crate) fn from_process() -> Self {
        Self::from_pairs(std::env::vars_os().filter_map(|(name, value)| {
            Some((name.into_string().ok()?, value.into_string().ok()?))
        }))
    }

    /// The `AWS_*` pairs among `pairs`; other names are dropped.
    pub(crate) fn from_pairs<N: Into<String>, V: Into<String>>(
        pairs: impl IntoIterator<Item = (N, V)>,
    ) -> Self {
        let vars = pairs
            .into_iter()
            .map(|(name, value)| (name.into(), value.into()))
            .filter(|(name, _)| name.starts_with("AWS_"))
            .collect();
        Self { vars }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.iter()
            .filter(|(candidate, _)| *candidate == name)
            .map(|(_, value)| value)
            .last()
    }

    /// The redactor for this environment's credential values.
    pub(crate) fn redactor(&self) -> Redactor {
        let mut secrets: Vec<String> = self
            .iter()
            .filter(|(name, value)| is_credential_name(name) && !value.trim().is_empty())
            .map(|(_, value)| value.to_string())
            .collect();
        // Longest first, so a value that contains another is replaced whole.
        secrets.sort_by_key(|value| std::cmp::Reverse(value.len()));
        secrets.dedup();
        Redactor { secrets }
    }

    /// Refuse a plain-HTTP endpoint up front unless `AWS_ALLOW_HTTP` is
    /// true. The client refuses one too, but only at the first request and as
    /// a generic URL error that does not say what to set. Only the
    /// endpoint's scheme, host and port are echoed.
    pub(crate) fn check_plain_http_endpoint(&self) -> anyhow::Result<()> {
        let allowed = self
            .get("AWS_ALLOW_HTTP")
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("true"));
        if allowed {
            return Ok(());
        }
        for name in ["AWS_ENDPOINT", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"] {
            let Some(endpoint) = self.get(name).map(str::trim) else {
                continue;
            };
            if !endpoint.to_ascii_lowercase().starts_with("http://") {
                continue;
            }
            let host = url::Url::parse(endpoint)
                .ok()
                .and_then(|url| {
                    url.host_str().map(|host| {
                        url.port()
                            .map_or(host.to_string(), |port| format!("{host}:{port}"))
                    })
                })
                .unwrap_or_else(|| "<unparsed>".to_string());
            bail!(
                "{name} is the plain-HTTP endpoint http://{host}, which is refused unless \
                 AWS_ALLOW_HTTP=true is set (credentials and data then travel unencrypted; \
                 use an https:// endpoint where you can)"
            );
        }
        Ok(())
    }
}

/// Whether an `AWS_*` variable may hold a credential, so its value is
/// redacted wherever the tier reports an error.
fn is_credential_name(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    ["KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL"]
        .iter()
        .any(|part| name.contains(part))
}

/// Replaces credential values in text with `<redacted>`. `Debug` shows how
/// many values it hides, never the values.
#[derive(Clone, Default)]
pub(crate) struct Redactor {
    secrets: Vec<String>,
}

impl std::fmt::Debug for Redactor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Redactor({} values)", self.secrets.len())
    }
}

impl Redactor {
    pub(crate) fn redact(&self, text: &str) -> String {
        let mut text = text.to_string();
        for secret in &self.secrets {
            if text.contains(secret.as_str()) {
                text = text.replace(secret.as_str(), "<redacted>");
            }
        }
        text
    }
}
