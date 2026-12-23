// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Declarative notification rules and sink configuration (ADR 0094).

use blut_types::secrets::SecretRef;
use serde::Deserialize;

use crate::SinkBoundary;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotifyConfig {
    #[serde(default)]
    pub sink: Vec<SinkSpec>,
    #[serde(default)]
    pub rule: Vec<NotifyRule>,
}

impl NotifyConfig {
    pub fn parse(text: &str) -> Result<Self, String> {
        let config: Self = toml::from_str(text).map_err(|error| error.to_string())?;
        config.validate()?;
        Ok(config)
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::parse(&text).map_err(|error| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("parse {}: {error}", path.display()),
            )
        })
    }

    fn validate(&self) -> Result<(), String> {
        let mut names = std::collections::HashSet::new();
        for sink in &self.sink {
            if !safe_name(sink.name()) {
                return Err(format!("invalid sink name {:?}", sink.name()));
            }
            if !names.insert(sink.name().to_string()) {
                return Err(format!("duplicate sink name {:?}", sink.name()));
            }
            match sink {
                SinkSpec::Slack { webhook, .. } | SinkSpec::Discord { webhook, .. } => {
                    validate_secret(sink.name(), webhook)?;
                }
                SinkSpec::Ntfy { token, .. } => {
                    if let Some(token) = token {
                        validate_secret(sink.name(), token)?;
                    }
                }
                SinkSpec::Smtp {
                    username, password, ..
                } => {
                    if let Some(username) = username {
                        validate_secret(sink.name(), username)?;
                    }
                    if let Some(password) = password {
                        validate_secret(sink.name(), password)?;
                    }
                }
                SinkSpec::Exec { .. } => {}
            }
        }
        let mut rules = std::collections::HashSet::new();
        for rule in &self.rule {
            if !safe_name(&rule.name) || !rules.insert(rule.name.clone()) {
                return Err(format!("invalid or duplicate rule name {:?}", rule.name));
            }
            if rule.sinks.is_empty() {
                return Err(format!("rule {:?} has no sinks", rule.name));
            }
            for sink in &rule.sinks {
                if !names.contains(sink) {
                    return Err(format!(
                        "rule {:?} references unknown sink {:?}",
                        rule.name, sink
                    ));
                }
            }
            if rule.field.trim().is_empty() || rule.equals.trim().is_empty() {
                return Err(format!("rule {:?} needs non-empty field/equals", rule.name));
            }
            for condition in &rule.also {
                if condition.field.trim().is_empty() || condition.equals.trim().is_empty() {
                    return Err(format!(
                        "rule {:?} has an `also` entry without a field or value",
                        rule.name
                    ));
                }
            }
        }
        Ok(())
    }
}

fn validate_secret(sink: &str, secret: &SecretRef) -> Result<(), String> {
    secret
        .validate()
        .map_err(|error| format!("invalid credential for sink {sink:?}: {error}"))
}

fn safe_name(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum SinkSpec {
    Slack {
        name: String,
        webhook: SecretRef,
    },
    Discord {
        name: String,
        webhook: SecretRef,
    },
    Ntfy {
        name: String,
        server: String,
        topic: String,
        #[serde(default)]
        token: Option<SecretRef>,
    },
    Smtp {
        name: String,
        server: String,
        #[serde(default)]
        port: Option<u16>,
        from: String,
        to: Vec<String>,
        #[serde(default)]
        username: Option<SecretRef>,
        #[serde(default)]
        password: Option<SecretRef>,
    },
    Exec {
        name: String,
        program: String,
        #[serde(default)]
        args: Vec<String>,
        /// Where the program's output goes. It may post anywhere, so it is
        /// off-box unless the config says `local`.
        #[serde(default = "off_box_boundary")]
        boundary: SinkBoundary,
    },
}

impl SinkSpec {
    pub fn name(&self) -> &str {
        match self {
            Self::Slack { name, .. }
            | Self::Discord { name, .. }
            | Self::Ntfy { name, .. }
            | Self::Smtp { name, .. }
            | Self::Exec { name, .. } => name,
        }
    }
}

const fn off_box_boundary() -> SinkBoundary {
    SinkBoundary::OffBox
}

/// Which stream a rule reads. More sources may follow, so a `match` on it
/// needs a wildcard arm.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotifySource {
    /// Every job's `status.jsonl` (and its rotated `.1`).
    #[default]
    Status,
    /// `sla.jsonl`.
    Sla,
    /// The experiment ledger, `exp-ledger.jsonl`: verdicts, champion moves
    /// and the rest of the experiment lifecycle.
    Ledger,
}

/// One more condition of a rule: the value at the dotted path `field` equals
/// `equals`, compared as [`NotifyRule::equals`] is.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldMatch {
    /// Dotted JSON field path, e.g. `verdict.decision`.
    pub field: String,
    /// String/number/bool wire representation to match exactly.
    pub equals: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotifyRule {
    pub name: String,
    #[serde(default)]
    pub source: NotifySource,
    /// Dotted JSON field path, e.g. `kind`, `state`, or `event.kind`.
    pub field: String,
    /// String/number/bool wire representation to match exactly.
    pub equals: String,
    pub sinks: Vec<String>,
    /// Further conditions, every one of which must hold as well. Absent means
    /// none; a written `also = []` is refused as a likely mistake.
    #[serde(default, deserialize_with = "non_empty_conditions")]
    pub also: Vec<FieldMatch>,
}

fn non_empty_conditions<'de, D>(deserializer: D) -> Result<Vec<FieldMatch>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let conditions = Vec::<FieldMatch>::deserialize(deserializer)?;
    if conditions.is_empty() {
        return Err(serde::de::Error::custom(
            "`also` is empty; leave it out for a rule with one condition",
        ));
    }
    Ok(conditions)
}

impl NotifyRule {
    pub fn matches(&self, source: NotifySource, value: &serde_json::Value) -> bool {
        self.source == source
            && field_equals(value, &self.field, &self.equals)
            && self
                .also
                .iter()
                .all(|condition| field_equals(value, &condition.field, &condition.equals))
    }
}

/// Whether the scalar at the dotted path `field` of `value` is `equals` on
/// the wire. A missing field, an object, an array or null never matches.
fn field_equals(value: &serde_json::Value, field: &str, equals: &str) -> bool {
    let mut current = value;
    for component in field.split('.') {
        let Some(next) = current.get(component) else {
            return false;
        };
        current = next;
    }
    match current {
        serde_json::Value::String(value) => value == equals,
        serde_json::Value::Number(value) => value.to_string() == equals,
        serde_json::Value::Bool(value) => value.to_string() == equals,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_sink_kinds_and_rejects_dangling_rule() {
        let config = NotifyConfig::parse(
            r#"
[[sink]]
name = "slack"
kind = "slack"
webhook = { name = "SLACK_URL" }

[[sink]]
name = "discord"
kind = "discord"
webhook = { name = "DISCORD_URL" }

[[sink]]
name = "phone"
kind = "ntfy"
server = "https://ntfy.sh"
topic = "ops"
token = { name = "NTFY_TOKEN" }

[[sink]]
name = "mail"
kind = "smtp"
server = "smtp.example.test"
from = "blut@example.test"
to = ["ops@example.test"]
username = { name = "SMTP_USER" }
password = { name = "SMTP_PASSWORD" }

[[sink]]
name = "local"
kind = "exec"
program = "/usr/bin/logger"
boundary = "local"

[[rule]]
name = "failed"
field = "kind"
equals = "failed"
sinks = ["slack", "discord", "phone", "mail", "local"]
"#,
        )
        .unwrap();
        assert_eq!(config.sink.len(), 5);
        assert_eq!(config.rule.len(), 1);

        let dangling = r#"
[[rule]]
name = "bad"
field = "kind"
equals = "failed"
sinks = ["missing"]
"#;
        assert!(NotifyConfig::parse(dangling).is_err());
    }

    #[test]
    fn dotted_match_is_typed_and_source_scoped() {
        let rule = NotifyRule {
            name: "done".into(),
            source: NotifySource::Status,
            field: "event.state".into(),
            equals: "done".into(),
            sinks: vec!["local".into()],
            also: Vec::new(),
        };
        let value = serde_json::json!({"event": {"state": "done"}});
        assert!(rule.matches(NotifySource::Status, &value));
        assert!(!rule.matches(NotifySource::Sla, &value));
    }

    const LOCAL_SINK: &str = r#"
[[sink]]
name = "local"
kind = "exec"
program = "/usr/bin/logger"
boundary = "local"
"#;

    #[test]
    fn ledger_source_and_also_parse() {
        let config = NotifyConfig::parse(&format!(
            r#"{LOCAL_SINK}
[[rule]]
name = "awaiting-approval"
source = "ledger"
field = "kind"
equals = "verdict_recorded"
also = [
  {{ field = "verdict.decision", equals = "promote" }},
  {{ field = "action", equals = "awaiting_approval" }},
]
sinks = ["local"]
"#
        ))
        .unwrap();
        let rule = &config.rule[0];
        assert_eq!(rule.source, NotifySource::Ledger);
        assert_eq!(
            rule.also,
            vec![
                FieldMatch {
                    field: "verdict.decision".into(),
                    equals: "promote".into()
                },
                FieldMatch {
                    field: "action".into(),
                    equals: "awaiting_approval".into()
                },
            ]
        );
    }

    #[test]
    fn empty_also_is_refused() {
        for also in [
            "also = []",
            r#"also = [{ field = "", equals = "promote" }]"#,
            r#"also = [{ field = "action", equals = " " }]"#,
            r#"also = [{ field = "action" }]"#,
            r#"also = [{ field = "action", equals = "auto", extra = "x" }]"#,
        ] {
            let text = format!(
                "{LOCAL_SINK}\n[[rule]]\nname = \"r\"\nsource = \"ledger\"\n\
                 field = \"kind\"\nequals = \"verdict_recorded\"\n{also}\nsinks = [\"local\"]\n"
            );
            assert!(
                NotifyConfig::parse(&text).is_err(),
                "{also} must be refused"
            );
        }
    }

    #[test]
    fn a_config_without_also_or_ledger_still_parses() {
        let config = NotifyConfig::parse(&format!(
            "{LOCAL_SINK}\n[[rule]]\nname = \"r\"\nfield = \"kind\"\n\
             equals = \"stage_failed\"\nsinks = [\"local\"]\n"
        ))
        .unwrap();
        assert_eq!(config.rule[0].source, NotifySource::Status);
        assert!(config.rule[0].also.is_empty());
    }

    #[test]
    fn every_also_entry_must_hold() {
        let rule = NotifyRule {
            name: "awaiting".into(),
            source: NotifySource::Ledger,
            field: "kind".into(),
            equals: "verdict_recorded".into(),
            sinks: vec!["local".into()],
            also: vec![
                FieldMatch {
                    field: "verdict.decision".into(),
                    equals: "promote".into(),
                },
                FieldMatch {
                    field: "action".into(),
                    equals: "awaiting_approval".into(),
                },
            ],
        };
        let full = serde_json::json!({
            "kind": "verdict_recorded",
            "verdict": {"decision": "promote"},
            "action": "awaiting_approval",
        });
        assert!(rule.matches(NotifySource::Ledger, &full));
        assert!(!rule.matches(NotifySource::Status, &full));
        let auto = serde_json::json!({
            "kind": "verdict_recorded",
            "verdict": {"decision": "promote"},
            "action": "auto",
        });
        assert!(!rule.matches(NotifySource::Ledger, &auto));
        let reject = serde_json::json!({
            "kind": "verdict_recorded",
            "verdict": {"decision": {"reject": {"reasons": []}}},
            "action": "awaiting_approval",
        });
        assert!(!rule.matches(NotifySource::Ledger, &reject));
    }
}
