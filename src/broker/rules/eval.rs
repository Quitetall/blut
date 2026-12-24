// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Checking rules against readings, the report, and the `rules`
//! host-admission layer.

use super::readings::{FixedReadings, LiveReadings, Readings, Recorder, Unreadable};
use super::{
    Cmp, Limit, OnUnknown, OnUnreadable, READINGS_ENV, Reading, Rule, RuleTarget, fmt_num,
    poll_interval,
};
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::config::broker::BrokerConfig;
use blut_types::admission::{HoldKind, HoldNumbers, HoldReason, QueueClass};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

// ── evaluation ─────────────────────────────────────────────────────────

/// What one rule concluded.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleVerdict {
    /// The rule admits.
    Admit,
    /// The rule holds the node.
    Hold,
    /// The rule does not apply to the class asked about.
    NotForClass,
    /// The rule does not apply to the node by what it needs: its `needs`
    /// or `pools` filter.
    NotForNode,
}

impl RuleVerdict {
    fn as_str(self) -> &'static str {
        match self {
            RuleVerdict::Admit => "admit",
            RuleVerdict::Hold => "HOLD",
            RuleVerdict::NotForClass | RuleVerdict::NotForNode => "n/a",
        }
    }
}

/// One rule's reading, effective limit and verdict.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RuleCheck {
    /// The rule's name.
    pub rule: String,
    /// The reading key ([`Metric::key`](super::Metric::key)).
    pub metric: String,
    /// The metric's table label ([`Metric::label`](super::Metric::label)).
    pub label: String,
    /// The reading.
    pub reading: Reading,
    /// The comparison that admits.
    pub cmp: Cmp,
    /// The effective limit (base plus credits), when it could be computed.
    pub limit: Option<f64>,
    /// The unit of the reading and the limit.
    pub unit: String,
    /// The verdict.
    pub verdict: RuleVerdict,
    /// How the limit was computed, why a reading was unreadable, and which
    /// policy decided.
    pub note: Option<String>,
    /// The hold, when the verdict is [`RuleVerdict::Hold`].
    pub hold: Option<HoldReason>,
}

/// Every rule's check for one node, and the readings they used.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// The class checked.
    pub class: QueueClass,
    /// What the node checked needs, as the `needs` and `pools` filters see
    /// it (`a GPU`, `pool NAME`); `None` when it needs neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_needs: Option<String>,
    /// One check per rule, in configuration order.
    pub checks: Vec<RuleCheck>,
    /// Every reading taken, by key, in the readings-file form: save this
    /// object as a file and `--readings` replays it.
    pub readings: BTreeMap<String, Reading>,
}

impl Report {
    /// The holds of the rules that apply to the class.
    pub fn holds(&self) -> Vec<HoldReason> {
        self.checks
            .iter()
            .filter_map(|check| check.hold.clone())
            .collect()
    }

    /// Whether no applicable rule holds.
    pub fn admitted(&self) -> bool {
        self.checks.iter().all(|check| check.hold.is_none())
    }

    /// The `blut queue rules --explain` text: one row per rule (only the
    /// rules for the class unless `all`), then the verdict and each hold.
    pub fn render(&self, all: bool) -> String {
        let mut rows: Vec<[String; 6]> =
            vec![["RULE", "METRIC", "READING", "LIMIT", "VERDICT", "NOTE"].map(String::from)];
        for check in &self.checks {
            if !all
                && matches!(
                    check.verdict,
                    RuleVerdict::NotForClass | RuleVerdict::NotForNode
                )
            {
                continue;
            }
            let reading = match &check.reading {
                Reading::Value(v) => format!("{}{}", fmt_num(*v), check.unit),
                Reading::Missing(_) => "missing".into(),
                Reading::Error(_) => "error".into(),
            };
            let limit = match check.limit {
                Some(limit) => format!("{} {}{}", check.cmp, fmt_num(limit), check.unit),
                None => format!("{} ?", check.cmp),
            };
            rows.push([
                check.rule.clone(),
                check.label.clone(),
                reading,
                limit,
                check.verdict.as_str().into(),
                check.note.clone().unwrap_or_default(),
            ]);
        }
        let target = match &self.node_needs {
            Some(needs) => format!("class {}, needs {needs}", self.class),
            None => format!("class {}", self.class),
        };
        let mut out = String::new();
        if rows.len() == 1 {
            out.push_str(&format!("no rules for {target}\n"));
        } else {
            let mut widths = [0usize; 5];
            for row in &rows {
                for (width, cell) in widths.iter_mut().zip(row) {
                    *width = (*width).max(cell.chars().count());
                }
            }
            for row in &rows {
                let mut line = String::new();
                for (cell, width) in row.iter().zip(widths) {
                    line.push_str(&format!("{cell:<width$}  "));
                }
                line.push_str(&row[5]);
                out.push_str(line.trim_end());
                out.push('\n');
            }
        }
        let holds = self.holds();
        if holds.is_empty() {
            out.push_str(&format!("verdict: admitted ({target})\n"));
        } else {
            out.push_str(&format!("verdict: held ({target})\n"));
            for hold in holds {
                out.push_str(&format!("  {hold}\n"));
            }
        }
        out
    }
}

/// Why an effective limit could not be computed, and which policy applies.
struct LimitProblem {
    why: String,
    policy: OnUnreadable,
}

/// The base limit plus every credit, and a note saying how it was computed
/// when that is more than a plain number.
fn effective_limit(
    rule: &Rule,
    readings: &dyn Readings,
) -> std::result::Result<(f64, Option<String>), LimitProblem> {
    let mut terms: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut value = match rule.limit {
        Limit::Value(v) => {
            terms.push(fmt_num(v));
            v
        }
        Limit::PerCore(factor) => match readings.cpu_count().finite() {
            Reading::Value(cpus) => {
                terms.push(format!("{} cpus x {}", fmt_num(cpus), fmt_num(factor)));
                cpus * factor
            }
            Reading::Missing(why) => {
                return Err(LimitProblem {
                    why: format!("cpu count missing: {why}"),
                    policy: rule.on_missing,
                });
            }
            Reading::Error(why) => {
                return Err(LimitProblem {
                    why: format!("cpu count unreadable: {why}"),
                    policy: rule.on_error,
                });
            }
        },
    };
    for credit in &rule.credits {
        let label = credit.metric.label();
        match readings.read(&credit.metric).finite() {
            Reading::Value(v) => {
                terms.push(format!(
                    "{} x {} ({label})",
                    fmt_num(v),
                    fmt_num(credit.scale)
                ));
                value += v * credit.scale;
            }
            Reading::Missing(why) | Reading::Error(why) => match credit.on_unknown {
                OnUnknown::Zero => {
                    terms.push(format!("0 x {} ({label})", fmt_num(credit.scale)));
                    notes.push(format!("credit {label} unreadable, counted as 0: {why}"));
                }
                OnUnknown::Hold => {
                    return Err(LimitProblem {
                        why: format!("credit {label} unreadable: {why}"),
                        policy: OnUnreadable::Hold,
                    });
                }
            },
        }
    }
    if terms.len() > 1 || matches!(rule.limit, Limit::PerCore(_)) {
        notes.insert(
            0,
            format!("limit {} = {}", fmt_num(value), terms.join(" + ")),
        );
    }
    Ok((value, join_notes(notes.into_iter().map(Some))))
}

fn join_notes(parts: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
}

/// Check one rule for the node.
fn check(rule: &Rule, readings: &dyn Readings, target: &RuleTarget) -> RuleCheck {
    let reading = readings.read(&rule.metric).finite();
    let unit = rule.metric.unit();
    let limit = effective_limit(rule, readings);
    let (limit_value, limit_note) = match &limit {
        Ok((value, note)) => (Some(*value), note.clone()),
        Err(_) => (None, None),
    };
    let mut out = RuleCheck {
        rule: rule.name.clone(),
        metric: rule.metric.key(),
        label: rule.metric.label(),
        reading: reading.clone(),
        cmp: rule.cmp,
        limit: limit_value,
        unit: unit.to_string(),
        verdict: RuleVerdict::Admit,
        note: limit_note.clone(),
        hold: None,
    };
    if !rule.applies_to(target.class) {
        let classes: Vec<&str> = rule.classes.iter().map(|c| c.as_str()).collect();
        out.verdict = RuleVerdict::NotForClass;
        out.note = join_notes([Some(format!("only for {}", classes.join(", "))), limit_note]);
        return out;
    }
    if let Some(miss) = rule.node_filter_miss(target) {
        out.verdict = RuleVerdict::NotForNode;
        out.note = join_notes([Some(miss), limit_note]);
        return out;
    }
    // The numbers are the host's own only when the reading and every
    // credit in the limit probe the whole host (AL-W1).
    let numbers =
        if rule.metric.is_host_sensor() && rule.credits.iter().all(|c| c.metric.is_host_sensor()) {
            HoldNumbers::Sensor
        } else {
            HoldNumbers::Unstated
        };
    let hold = |current: Option<f64>, why: Option<String>| {
        let mut hold = HoldReason::new(rule.name.clone(), HoldKind::Ambient)
            .with_resource(rule.metric.key())
            .with_unit(unit)
            .with_numbers(numbers);
        hold.cmp = rule.cmp.as_str().to_string();
        hold.current = current;
        hold.limit = limit_value;
        hold.reason = join_notes([why, rule.reason.clone()]);
        hold
    };
    let unreadable = |kind: &str, why: &str, policy: OnUnreadable, field: &str| {
        let note = join_notes([
            Some(format!("{kind}: {why}; {field} = {}", policy.as_str())),
            limit_note.clone(),
        ]);
        match policy {
            OnUnreadable::Admit => (RuleVerdict::Admit, note, None),
            OnUnreadable::Hold => (RuleVerdict::Hold, note, Some(hold(None, Some(why.into())))),
        }
    };
    let (verdict, note, held) = match (&reading, &limit) {
        (Reading::Missing(why), _) => unreadable("missing", why, rule.on_missing, "on_missing"),
        (Reading::Error(why), _) => unreadable("unreadable", why, rule.on_error, "on_error"),
        (Reading::Value(v), Err(problem)) => {
            let note = Some(format!("{}; {}", problem.why, problem.policy.as_str()));
            match problem.policy {
                OnUnreadable::Admit => (RuleVerdict::Admit, note, None),
                OnUnreadable::Hold => (
                    RuleVerdict::Hold,
                    note,
                    Some(hold(Some(*v), Some(problem.why.clone()))),
                ),
            }
        }
        (Reading::Value(v), Ok((limit, _))) => {
            if rule.cmp.admits(*v, *limit) {
                (RuleVerdict::Admit, limit_note.clone(), None)
            } else {
                (
                    RuleVerdict::Hold,
                    limit_note.clone(),
                    Some(hold(Some(*v), None)),
                )
            }
        }
    };
    out.verdict = verdict;
    out.note = note;
    out.hold = held;
    out
}

/// Check every rule against `readings` for a node of `class` that needs
/// nothing ([`explain_for`]).
pub fn explain(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Report {
    explain_for(rules, readings, &RuleTarget::new(class))
}

/// Check every rule against `readings` for the node. Rules for other classes
/// or other needs are read too, and reported as [`RuleVerdict::NotForClass`]
/// or [`RuleVerdict::NotForNode`].
pub fn explain_for(rules: &[Rule], readings: &dyn Readings, target: &RuleTarget) -> Report {
    let recorder = Recorder {
        inner: readings,
        seen: Mutex::new(BTreeMap::new()),
    };
    let checks = rules
        .iter()
        .map(|rule| check(rule, &recorder, target))
        .collect();
    Report {
        class: target.class,
        node_needs: target.describe_needs(),
        checks,
        readings: recorder
            .seen
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner),
    }
}

/// The holds the rules give a node of `class` that needs nothing
/// ([`evaluate_for`]).
pub fn evaluate(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Vec<HoldReason> {
    evaluate_for(rules, readings, &RuleTarget::new(class))
}

/// The holds the rules that apply to the node give; empty means admit. A
/// rule that does not apply (by class, `needs` or `pools`) is filtered out
/// before its metric is read, so a CPU-only node never runs nvidia-smi for a
/// GPU rule.
pub fn evaluate_for(
    rules: &[Rule],
    readings: &dyn Readings,
    target: &RuleTarget,
) -> Vec<HoldReason> {
    rules
        .iter()
        .filter(|rule| rule.applies_to_node(target))
        .filter_map(|rule| check(rule, readings, target).hold)
        .collect()
}

// ── the admission layer ────────────────────────────────────────────────

/// Where the layer's readings come from.
#[derive(Debug)]
enum Source {
    Live(Box<LiveReadings>),
    /// A readings file, read again on every poll.
    File(PathBuf),
}

/// The `rules` host-admission layer: admits while no rule for the node's
/// class holds. It files nothing; a ledger layer after it sees its holds as
/// prior holds.
#[derive(Debug)]
struct RulesLayer {
    /// The rules, or why the configuration cannot be used.
    rules: std::result::Result<Vec<Rule>, String>,
    source: Source,
}

impl HostAdmission for RulesLayer {
    fn name(&self) -> &str {
        "rules"
    }

    fn try_admit(&self, q: &AdmissionQuery, _prior_holds: &[HoldReason]) -> HostVerdict {
        let rules = match &self.rules {
            Ok(rules) => rules,
            Err(message) => return HostVerdict::Refuse(message.clone()),
        };
        let target = RuleTarget::of_query(q);
        let holds = match &self.source {
            Source::Live(live) => evaluate_for(rules, live.as_ref(), &target),
            Source::File(path) => match FixedReadings::from_file(path) {
                Ok(fixed) => evaluate_for(rules, &fixed, &target),
                Err(e) => evaluate_for(rules, &Unreadable(e.to_string()), &target),
            },
        };
        if holds.is_empty() {
            return HostVerdict::Admit(HostLease::new("rules"));
        }
        let now = unix_ms();
        HostVerdict::Hold(
            holds
                .into_iter()
                .map(|hold| match now {
                    Some(ms) => hold.with_observed_unix_ms(ms),
                    None => hold,
                })
                .collect(),
        )
    }

    fn poll_interval(&self) -> Duration {
        poll_interval()
    }
}

pub(super) fn unix_ms() -> Option<u64> {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    u64::try_from(since.as_millis()).ok()
}

/// The rules layer for this host, when `broker.toml` declares rules. It reads
/// the file `$BLUT_ADMISSION_READINGS` names when that is set, else the host
/// through the shared readings cache ([`LiveReadings::shared`]).
pub fn admission(cfg: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    if cfg.rules.is_empty() {
        return None;
    }
    let rules = cfg.rules.checked().map(<[Rule]>::to_vec);
    let source = match std::env::var_os(READINGS_ENV) {
        Some(path) if !path.is_empty() => Source::File(PathBuf::from(path)),
        _ => Source::Live(Box::new(LiveReadings::shared())),
    };
    Some(Arc::new(RulesLayer { rules, source }))
}
