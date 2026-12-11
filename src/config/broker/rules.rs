// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[[rules]]` of `broker.toml` (#139): ambient admission rules, one table
//! per rule (docs/GENERAL_RUNNER.md, Rules).
//!
//! ```toml
//! [[rules]]
//! name = "gpu_busy"
//! metric = "gpu_largest_proc_mib"
//! cmp = "<="
//! limit = 4096
//! reason = "a training process holds the GPU"
//! on_missing = "admit"
//! ```
//!
//! `classes`, `needs = "gpu" | "cpu-only"` and `pools = [..]` choose the
//! nodes a rule applies to; each left out applies to every node.
//!
//! Loading rejects, naming the rule, an unknown key, an unknown metric, a
//! value of the wrong type, a duplicate name, an empty command, a zero
//! command timeout, a `psi` cgroup that is absolute or climbs with `..`, a
//! pool name that is not one, and an incomplete rule (one without `metric`,
//! `cmp` or `limit`; the message names each missing key).

use std::collections::BTreeSet;

use blut_types::admission::QueueClass;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};

use crate::broker::rules::{Cmp, Credit, Limit, Metric, OnUnreadable, Rule, RuleNeeds};

/// `[[rules]]`: the parsed rules, in file order.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct RulesConfig {
    rules: Vec<Rule>,
}

impl RulesConfig {
    /// A configuration of these rules.
    pub fn new(rules: Vec<Rule>) -> Self {
        Self { rules }
    }

    /// The complete rules, in file order.
    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// Whether `[[rules]]` declares nothing at all.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The rules. Loading rejects an incomplete rule, so this is always `Ok`.
    pub fn checked(&self) -> Result<&[Rule], String> {
        Ok(&self.rules)
    }
}

/// One `[[rules]]` table before the completeness check.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleDraft {
    name: String,
    metric: Option<Metric>,
    cmp: Option<Cmp>,
    limit: Option<Limit>,
    #[serde(default)]
    credits: Vec<Credit>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    classes: Vec<QueueClass>,
    #[serde(default)]
    on_missing: OnUnreadable,
    #[serde(default)]
    on_error: OnUnreadable,
    #[serde(default)]
    needs: Option<RuleNeeds>,
    #[serde(default)]
    pools: Vec<String>,
}

impl<'de> Deserialize<'de> for RulesConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let tables = Vec::<toml::Value>::deserialize(d)?;
        let mut config = RulesConfig::default();
        let mut names = BTreeSet::new();
        for (index, table) in tables.into_iter().enumerate() {
            let label = match table.get("name").and_then(toml::Value::as_str) {
                Some(name) => format!("rule `{name}`"),
                None => format!("rule {}", index + 1),
            };
            let draft = RuleDraft::deserialize(table)
                .map_err(|e| D::Error::custom(format!("[[rules]] {label}: {}", e.message())))?;
            let name = draft.name.trim().to_string();
            if name.is_empty() {
                return Err(D::Error::custom(format!(
                    "[[rules]] {label}: the name is empty"
                )));
            }
            if !names.insert(name.clone()) {
                return Err(D::Error::custom(format!(
                    "[[rules]] {label}: another rule has this name"
                )));
            }
            let missing: Vec<&str> = [
                ("`metric`", draft.metric.is_none()),
                ("`cmp`", draft.cmp.is_none()),
                ("`limit`", draft.limit.is_none()),
            ]
            .into_iter()
            .filter_map(|(key, absent)| absent.then_some(key))
            .collect();
            let (Some(metric), Some(cmp), Some(limit)) = (draft.metric, draft.cmp, draft.limit)
            else {
                return Err(D::Error::custom(format!(
                    "[[rules]] {label} is incomplete: missing {}",
                    missing.join(", ")
                )));
            };
            let mut rule = Rule::new(name, metric, cmp, limit)
                .with_classes(draft.classes)
                .with_on_missing(draft.on_missing)
                .with_on_error(draft.on_error)
                .with_needs(draft.needs)
                .with_pools(draft.pools);
            rule.credits = draft.credits;
            rule.reason = draft.reason;
            rule.validate()
                .map_err(|e| D::Error::custom(format!("[[rules]] {label}: {e}")))?;
            config.rules.push(rule);
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::rules::OnUnknown;

    #[derive(Deserialize)]
    struct Doc {
        #[serde(default)]
        rules: RulesConfig,
    }

    fn parse(text: &str) -> Result<RulesConfig, String> {
        toml::from_str::<Doc>(text)
            .map(|doc| doc.rules)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn every_field_parses() {
        let cfg = parse(
            r#"
[[rules]]
name = "free_ram"
metric = "ram_available_gib"
cmp = ">="
limit = 12

[[rules]]
name = "load"
metric = "load1"
cmp = "<="
limit = { per_core = 3.0 }
credits = [{ metric = { command = { argv = ["sh", "-c", "echo 2"], timeout_secs = 5 } }, scale = 6, on_unknown = "zero" }]
reason = "the host is overloaded"
classes = ["ci", "batch"]
on_missing = "admit"
on_error = "admit"

[[rules]]
name = "disk"
metric = { disk_free_gib = { path = "/srv" } }
cmp = ">"
limit = 30.5
"#,
        )
        .unwrap();
        let rules = cfg.checked().unwrap();
        assert_eq!(rules.len(), 3);
        assert_eq!(
            rules[0],
            Rule::new(
                "free_ram",
                Metric::RamAvailableGib,
                Cmp::Ge,
                Limit::Value(12.0)
            )
        );
        let load = &rules[1];
        assert_eq!(load.limit, Limit::PerCore(3.0));
        assert_eq!(
            load.credits,
            vec![
                Credit::new(
                    Metric::command(vec!["sh".into(), "-c".into(), "echo 2".into()], 5),
                    6.0
                )
                .with_on_unknown(OnUnknown::Zero)
            ]
        );
        assert_eq!(load.classes, vec![QueueClass::Ci, QueueClass::Batch]);
        assert_eq!(load.on_missing, OnUnreadable::Admit);
        assert_eq!(load.on_error, OnUnreadable::Admit);
        assert_eq!(load.reason.as_deref(), Some("the host is overloaded"));
        assert_eq!(rules[2].metric, Metric::disk_free_gib("/srv"));
        assert_eq!(rules[2].cmp, Cmp::Gt);
    }

    #[test]
    fn defaults_hold_on_unreadable_and_apply_to_every_class() {
        let cfg = parse(
            "[[rules]]\nname = \"g\"\nmetric = \"gpu_used_mib\"\ncmp = \"<\"\nlimit = 1\n\
             credits = [{ metric = \"load1\" }]\n",
        )
        .unwrap();
        let rule = &cfg.rules()[0];
        assert_eq!(rule.on_missing, OnUnreadable::Hold);
        assert_eq!(rule.on_error, OnUnreadable::Hold);
        assert!(rule.classes.is_empty());
        assert_eq!(rule.credits[0].scale, 1.0);
        assert_eq!(rule.credits[0].on_unknown, OnUnknown::Hold);
    }

    #[test]
    fn an_unknown_metric_is_rejected_naming_the_rule() {
        let err = parse(
            "[[rules]]\nname = \"temp\"\nmetric = \"cpu_temperature\"\ncmp = \"<\"\nlimit = 80\n",
        )
        .unwrap_err();
        assert!(err.contains("rule `temp`"), "{err}");
        assert!(err.contains("cpu_temperature"), "{err}");
    }

    #[test]
    fn unknown_keys_bad_limits_and_bad_cmps_are_rejected() {
        let unknown = parse(
            "[[rules]]\nname = \"x\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\nthreshold = 2\n",
        )
        .unwrap_err();
        assert!(
            unknown.contains("rule `x`") && unknown.contains("threshold"),
            "{unknown}"
        );
        let limit = parse(
            "[[rules]]\nname = \"x\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = { per_cpu = 2 }\n",
        )
        .unwrap_err();
        assert!(limit.contains("per_cpu"), "{limit}");
        let cmp = parse("[[rules]]\nname = \"x\"\nmetric = \"load1\"\ncmp = \"=<\"\nlimit = 1\n")
            .unwrap_err();
        assert!(cmp.contains("rule `x`"), "{cmp}");
        let timeout = parse(
            "[[rules]]\nname = \"x\"\nmetric = { command = { argv = [\"true\"], timeout_secs = 0 } }\n\
             cmp = \"<\"\nlimit = 1\n",
        )
        .unwrap_err();
        assert!(timeout.contains("timeout_secs"), "{timeout}");
    }

    #[test]
    fn duplicate_and_empty_names_are_rejected() {
        let rule = "[[rules]]\nname = \"x\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\n";
        let err = parse(&format!("{rule}{rule}")).unwrap_err();
        assert!(err.contains("another rule"), "{err}");
        let err = parse("[[rules]]\nname = \" \"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\n")
            .unwrap_err();
        assert!(err.contains("empty"), "{err}");
    }

    #[test]
    fn an_incomplete_rule_is_rejected_naming_the_missing_keys() {
        let err = parse("[[rules]]\nname = \"load\"\n").unwrap_err();
        assert!(
            err.contains("rule `load` is incomplete: missing `metric`, `cmp`, `limit`"),
            "{err}"
        );
        let err =
            parse("[[rules]]\nname = \"load\"\nmetric = \"load1\"\ncmp = \"<\"\n").unwrap_err();
        assert!(
            err.contains("rule `load` is incomplete: missing `limit`"),
            "{err}"
        );
    }

    #[test]
    fn needs_and_the_scheduling_metrics_parse() {
        use crate::broker::rules::{PsiKind, PsiResource, PsiWindow};
        let cfg = parse(
            r#"
[[rules]]
name = "idle"
metric = "session_idle_secs"
cmp = ">="
limit = 300
needs = "cpu-only"

[[rules]]
name = "pressure"
metric = { psi = { resource = "cpu", kind = "full", window = "avg60" } }
cmp = "<"
limit = 20
needs = "gpu"

[[rules]]
name = "remote"
metric = "remote_sessions"
cmp = "<="
limit = 0

[[rules]]
name = "locked"
metric = "session_locked_secs"
cmp = ">"
limit = 0
"#,
        )
        .unwrap();
        let rules = cfg.rules();
        assert_eq!(rules[0].metric, Metric::SessionIdleSecs);
        assert_eq!(rules[0].needs, Some(RuleNeeds::CpuOnly));
        assert_eq!(
            rules[1].metric,
            Metric::psi("/", PsiResource::Cpu, PsiKind::Full, PsiWindow::Avg60)
        );
        assert_eq!(rules[1].needs, Some(RuleNeeds::Gpu));
        assert_eq!(rules[2].metric, Metric::RemoteSessions);
        assert_eq!(rules[2].needs, None);
        assert_eq!(rules[3].metric, Metric::SessionLockedSecs);

        let err = parse(
            "[[rules]]\nname = \"g\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\nneeds = \"tpu\"\n",
        )
        .unwrap_err();
        assert!(err.contains("rule `g`") && err.contains("tpu"), "{err}");
        let err = parse(
            "[[rules]]\nname = \"p\"\nmetric = { psi = { resource = \"disk\" } }\ncmp = \"<\"\nlimit = 1\n",
        )
        .unwrap_err();
        assert!(err.contains("rule `p`"), "{err}");
    }

    #[test]
    fn pools_parse_and_bad_ones_are_rejected() {
        let cfg = parse(
            "[[rules]]\nname = \"ci\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 8\n\
             pools = [\"gha-lamquant\", \"4tb\"]\n",
        )
        .unwrap();
        assert_eq!(cfg.rules()[0].pools, ["gha-lamquant", "4tb"]);
        let err = parse(
            "[[rules]]\nname = \"p\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\npools = [\"a b\"]\n",
        )
        .unwrap_err();
        assert!(err.contains("rule `p`") && err.contains("a b"), "{err}");
        let err = parse(
            "[[rules]]\nname = \"p\"\nmetric = \"load1\"\ncmp = \"<\"\nlimit = 1\npools = \"x\"\n",
        )
        .unwrap_err();
        assert!(err.contains("rule `p`"), "{err}");
    }

    #[test]
    fn psi_cgroups_must_be_relative_without_parent_steps() {
        for cgroup in ["/user.slice", "app.slice/../..", ""] {
            let err = parse(&format!(
                "[[rules]]\nname = \"p\"\nmetric = {{ psi = {{ cgroup = \"{cgroup}\", resource = \"cpu\" }} }}\n\
                 cmp = \"<\"\nlimit = 1\n"
            ))
            .unwrap_err();
            assert!(
                err.contains("rule `p`") && err.contains("cgroup"),
                "{cgroup}: {err}"
            );
        }
        let cfg = parse(
            "[[rules]]\nname = \"p\"\nmetric = { psi = { cgroup = \"app.slice/*.scope\", resource = \"irq\", kind = \"full\" } }\n\
             cmp = \"<\"\nlimit = 1\n",
        )
        .unwrap();
        assert_eq!(
            cfg.rules()[0].metric.key(),
            "psi:app.slice/*.scope:irq:full:avg10"
        );
    }

    #[test]
    fn no_rules_is_empty() {
        let cfg = parse("").unwrap();
        assert!(cfg.is_empty());
        assert!(cfg.checked().unwrap().is_empty());
    }
}
