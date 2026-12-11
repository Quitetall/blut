// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The sentence that states a verdict.
//!
//! The CLI, the TUI, the web pages and the SDK all print what [`headline`]
//! returns, so they say the same thing. It adds no statistics, and it never
//! prints a number the verdict does not hold.
//!
//! A config-level verdict, over several seeds a side, is about the arm: `WIN`.
//! A checkpoint-level one is about two checkpoints and says so: `WIN, 1 seed`
//! (docs/EXPERIMENTS.md, D21).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::score::{
    Decision, ExpVerdict, Method, MetricOutcome, MetricVerdict, Mismatch, Needs, RejectReason,
};
use super::spec::{Direction, MetricRole, StatsLevel};

/// The conclusion in one word, for a column.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HeadlineWord {
    /// The arm is better.
    Win,
    /// The arm is worse, or a seed of it did not finish for a reason that
    /// counts against it.
    Loss,
    /// The arm is as good and not better by enough to matter.
    NoGain,
    /// The data cannot tell.
    CantTell,
    /// The two sides were not measured the same way.
    CantCompare,
    /// A control arm.
    Reported,
}

impl HeadlineWord {
    /// As it is printed.
    pub fn as_str(self) -> &'static str {
        match self {
            HeadlineWord::Win => "WIN",
            HeadlineWord::Loss => "LOSS",
            HeadlineWord::NoGain => "NO GAIN",
            HeadlineWord::CantTell => "CAN'T TELL YET",
            HeadlineWord::CantCompare => "CAN'T COMPARE",
            HeadlineWord::Reported => "REPORTED",
        }
    }
}

/// A verdict in words.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Headline {
    /// The conclusion.
    pub word: HeadlineWord,
    /// The sentence, and below it, each on a line of its own, what belongs to
    /// it: what would settle it, what else changed, what to be careful about.
    pub line: String,
    /// The commands to run next.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub next: Vec<String>,
}

/// From this many configs on, the sentence says how many there were: a lucky
/// win gets likelier with each.
const MANY_ARMS: u32 = 6;

/// The sentence for `v`.
pub fn headline(v: &ExpVerdict) -> Headline {
    let about = About::of(v);
    let mut notes = Vec::new();
    let mut next = Vec::new();
    let (word, mut first) = match &v.decision {
        Decision::Promote => {
            let claim = about.verb("beats the champion", "beats the champion's");
            (HeadlineWord::Win, about.with_lead(claim))
        }
        Decision::Reject { reasons } => {
            let mut reasons = reasons.iter();
            let (word, first) = match reasons.next() {
                Some(reason) => rejected(&about, reason),
                None => (
                    HeadlineWord::Loss,
                    about.with_lead(about.verb("is rejected", "is rejected")),
                ),
            };
            notes.extend(reasons.map(|reason| format!("also: {}", rejected(&about, reason).1)));
            (word, first)
        }
        Decision::Indeterminate { needs } => {
            notes.extend(unsettled(v, &about, needs));
            (HeadlineWord::CantTell, about.with_lead(about.against()))
        }
        Decision::NotComparable { reasons } => {
            let mut reasons = reasons.iter().map(|reason| differs(&v.arm, reason));
            let first = reasons
                .next()
                .unwrap_or_else(|| "they were not measured the same way".to_string());
            notes.extend(reasons.map(|reason| format!("also: {reason}")));
            let claim = format!("{} against the champion", v.arm);
            (HeadlineWord::CantCompare, format!("{claim}: {first}"))
        }
        Decision::Reported => {
            let claim = format!("{} is a control arm", v.arm);
            (HeadlineWord::Reported, about.with_lead(claim))
        }
    };
    if v.arms_tried >= MANY_ARMS {
        first.push_str(&format!(" (arm {} against this champion)", v.arms_tried));
    }

    let concluded = matches!(
        word,
        HeadlineWord::Win | HeadlineWord::Loss | HeadlineWord::NoGain
    ) && !is_same_model(v);
    if concluded && !about.config_level {
        notes.insert(0, "One seed does not settle the idea.".to_string());
    }
    if let Some(seeds) = v
        .settle_seeds
        .filter(|_| concluded || word == HeadlineWord::CantTell)
    {
        next.push(format!(
            "blut exp submit {} {} --seeds {seeds}",
            v.experiment, v.arm
        ));
    } else if word == HeadlineWord::Win {
        next.push(format!(
            "blut exp promote {} {} --reason \"...\"",
            v.experiment, v.arm
        ));
    }
    if !v.changed.is_empty() {
        notes.push(format!(
            "also changed: {}. The difference may come from that.",
            v.changed.join(", ")
        ));
    }
    notes.extend(
        v.cautions
            .iter()
            .map(|caution| format!("careful: {caution}")),
    );

    let label = match word {
        // With no planned test left, "yet" would promise one.
        HeadlineWord::CantTell if v.looks_left == 0 => "CAN'T TELL",
        _ => word.as_str(),
    };
    let one_seed = !about.config_level
        && !is_same_model(v)
        && matches!(
            word,
            HeadlineWord::Win | HeadlineWord::Loss | HeadlineWord::NoGain | HeadlineWord::CantTell
        );
    let seeds = if one_seed { ", 1 seed" } else { "" };
    let mut line = format!("{label}{seeds}  {first}");
    for note in notes {
        line.push('\n');
        line.push_str(&note);
    }
    Headline { word, line, next }
}

/// What the sentence is about: the arm or one checkpoint of it, and the metric
/// that decided.
struct About<'a> {
    arm: &'a str,
    config_level: bool,
    lead: Option<&'a MetricVerdict>,
    metrics: &'a [MetricVerdict],
}

impl<'a> About<'a> {
    fn of(v: &'a ExpVerdict) -> Self {
        let wanted: &[MetricOutcome] = match v.decision {
            Decision::Promote => &[MetricOutcome::Win],
            Decision::Indeterminate { .. } => &[MetricOutcome::Indeterminate],
            _ => &[],
        };
        // The metric that decided, else the first target, else the first one.
        let lead = v
            .metrics
            .iter()
            .find(|m| wanted.contains(&m.outcome))
            .or_else(|| v.metrics.iter().find(|m| m.role == MetricRole::Target))
            .or_else(|| v.metrics.first());
        Self {
            arm: &v.arm,
            config_level: v.level == StatsLevel::Config,
            lead,
            metrics: &v.metrics,
        }
    }

    /// The claim with its verb: about the arm, or about one checkpoint.
    fn verb(&self, arm: &str, checkpoint: &str) -> String {
        if self.config_level {
            format!("{} {arm}", self.arm)
        } else {
            format!("this {} checkpoint {checkpoint}", self.arm)
        }
    }

    fn against(&self) -> String {
        self.verb("against the champion", "against the champion's")
    }

    fn with_lead(&self, claim: String) -> String {
        self.with_numbers(claim, self.lead, None)
    }

    /// `claim: metric a against b, difference (interval), seeds, items`, with
    /// `aside` after the difference. What is not known is left out.
    fn with_numbers(
        &self,
        claim: String,
        metric: Option<&MetricVerdict>,
        aside: Option<String>,
    ) -> String {
        let Some(m) = metric else {
            return claim;
        };
        let (Some(challenger), Some(champion)) = (m.challenger, m.champion) else {
            return format!("{claim}: {} has no value on both sides", m.metric);
        };
        let scale = Scale::of(m, champion, challenger);
        let mut text = format!(
            "{claim}: {} {} against {}, {}",
            m.metric,
            scale.value(challenger),
            scale.value(champion),
            scale.difference(challenger - champion),
        );
        if let Some(ci) = &m.ci {
            // The interval is of the improvement; the sentence shows the
            // difference.
            let (lo, hi) = match m.direction {
                Direction::Maximize => (ci.lo, ci.hi),
                Direction::Minimize => (-ci.hi, -ci.lo),
            };
            text.push_str(&format!(
                " ({}% interval {} to {})",
                trim_zeros(format!("{:.1}", ci.level * 100.0)),
                scale.signed(lo),
                scale.signed(hi),
            ));
        }
        let mut counts: Vec<String> = Vec::new();
        if let Method::SeedPermutation {
            n_champion,
            n_challenger,
            ..
        } = m.method
        {
            counts.push(if n_champion == n_challenger {
                format!("{n_champion} seeds each")
            } else {
                format!("{n_challenger} seeds against the champion's {n_champion}")
            });
        }
        if let Some(n) = m.n_units {
            counts.push(match m.method {
                Method::PairedSignFlip {
                    clustered: true,
                    units,
                    ..
                } => format!("{n} items in {units} clusters"),
                _ => format!("{n} items"),
            });
        }
        let separator = if let Some(aside) = aside {
            text.push_str(&format!("; {aside}"));
            "; "
        } else {
            ", "
        };
        for count in counts {
            text.push_str(separator);
            text.push_str(&count);
        }
        text
    }

    fn metric(&self, name: &str) -> Option<&'a MetricVerdict> {
        self.metrics.iter().find(|m| m.metric == name)
    }
}

/// One reason an arm was rejected, as a sentence.
fn rejected(about: &About<'_>, reason: &RejectReason) -> (HeadlineWord, String) {
    match reason {
        RejectReason::TargetLoss { metric } => {
            let claim = about.verb("is worse than the champion", "is worse than the champion's");
            (
                HeadlineWord::Loss,
                about.with_numbers(claim, about.metric(metric).or(about.lead), None),
            )
        }
        RejectReason::GuardrailFail { metric } => {
            let claim = about.verb("breaks a guardrail", "breaks a guardrail");
            let sentence = match about.metric(metric) {
                Some(m) => about.with_numbers(claim, Some(m), None),
                None => format!("{claim}: {metric}"),
            };
            (HeadlineWord::Loss, sentence)
        }
        RejectReason::NoMeaningfulImprovement => {
            let claim = about.verb(
                "is as good as the champion and not better",
                "is as good as the champion's and not better",
            );
            let ruled_out = about.lead.and_then(|m| {
                let effect = min_effect(m)?;
                Some(format!("a gain of {effect} is ruled out"))
            });
            (
                HeadlineWord::NoGain,
                about.with_numbers(claim, about.lead, ruled_out),
            )
        }
        RejectReason::IdenticalToChampion => (
            HeadlineWord::NoGain,
            format!("{} against the champion: this is the same model", about.arm),
        ),
        RejectReason::EarlyStopped { seed } => (
            HeadlineWord::Loss,
            format!(
                "{} was stopped early at seed {seed}: it was behind the champion's curve",
                about.arm
            ),
        ),
        RejectReason::Diverged { seed } => (
            HeadlineWord::Loss,
            format!(
                "{} diverged at seed {seed}: its loss stopped being a number",
                about.arm
            ),
        ),
    }
}

fn is_same_model(v: &ExpVerdict) -> bool {
    matches!(&v.decision, Decision::Reject { reasons }
        if reasons.contains(&RejectReason::IdenticalToChampion))
}

/// What would settle an indeterminate verdict, one line each.
fn unsettled(v: &ExpVerdict, about: &About<'_>, needs: &Needs) -> Vec<String> {
    let mut lines = Vec::new();
    if v.looks_left == 0 {
        // Every planned test is used, so this look number is how many there
        // were. When it used none, the number is not known here.
        let planned = if v.consumes_look {
            format!(" ([stats] max_looks = {})", v.look)
        } else {
            String::new()
        };
        lines.push(format!(
            "no test is left for this config against this champion{planned}"
        ));
        return lines;
    }
    let one_number = about.lead.is_some_and(|m| {
        matches!(m.method, Method::NotTested { .. })
            && m.n_units.is_none()
            && m.champion.is_some()
            && m.challenger.is_some()
    });
    if one_number && !about.config_level {
        lines.push("score() must give one result per test item, or use several seeds".to_string());
    }
    let what = match about.lead.and_then(difference_to_settle) {
        Some(effect) => format!("to settle a {effect} difference"),
        None => "to settle it".to_string(),
    };
    if let Some(seeds) = v.settle_seeds {
        lines.push(format!("{what}: {seeds} seeds a side"));
    } else if let Some(items) = needs.items {
        lines.push(format!("{what}: {items} test items"));
    }
    lines.extend(needs.note.clone());
    lines
}

/// What differs between the two sides, with both values.
fn differs(arm: &str, m: &Mismatch) -> String {
    match (&m.champion, &m.challenger) {
        (Some(champion), Some(challenger)) => format!(
            "{} is {} for {arm} and {} for the champion",
            m.key,
            shorten(challenger),
            shorten(champion)
        ),
        (Some(champion), None) => format!(
            "{} is {} for the champion and not known for {arm}",
            m.key,
            shorten(champion)
        ),
        (None, Some(challenger)) => format!(
            "{} is {} for {arm} and not known for the champion",
            m.key,
            shorten(challenger)
        ),
        (None, None) => m.key.clone(),
    }
}

/// A digest cut to 12 digits; anything else as it is.
fn shorten(value: &str) -> &str {
    let hex = value.strip_prefix("sha256:").unwrap_or(value);
    if hex.len() >= 32 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        &hex[..12]
    } else {
        value
    }
}

/// How a metric's numbers are written.
struct Scale<'a> {
    /// The values lie in 0 to 1 and have no unit: differences are in points,
    /// hundredths of the whole.
    points: bool,
    decimals: usize,
    unit: &'a str,
}

impl<'a> Scale<'a> {
    fn of(m: &'a MetricVerdict, champion: f64, challenger: f64) -> Self {
        let unit = m.unit.as_deref().unwrap_or("");
        let in_unit_range = |x: f64| (0.0..=1.0).contains(&x);
        if unit.is_empty() && in_unit_range(champion) && in_unit_range(challenger) {
            return Self {
                points: true,
                decimals: 4,
                unit,
            };
        }
        // Two digits of the difference; without one, four of the value.
        let difference = (challenger - champion).abs();
        let decimals = if difference > 0.0 {
            decimals_for(difference, 2)
        } else {
            decimals_for(champion.abs(), 4)
        };
        Self {
            points: false,
            decimals,
            unit,
        }
    }

    fn with_unit(&self, number: String) -> String {
        match self.unit {
            "" => number,
            "%" => format!("{number}%"),
            unit => format!("{number} {unit}"),
        }
    }

    fn value(&self, x: f64) -> String {
        self.with_unit(format!("{x:.*}", self.decimals))
    }

    /// `x` as a signed difference, without its unit.
    fn signed(&self, x: f64) -> String {
        let text = if self.points {
            format!("{:+.2}", x * 100.0)
        } else {
            format!("{x:+.*}", self.decimals)
        };
        // A difference that rounds to zero has no direction to show.
        if text.bytes().any(|b| (b'1'..=b'9').contains(&b)) {
            text
        } else {
            text.replace('-', "+")
        }
    }

    fn difference(&self, x: f64) -> String {
        if self.points {
            format!("{} points", self.signed(x))
        } else {
            self.with_unit(self.signed(x))
        }
    }
}

/// Decimal places that show `digits` significant digits of `x` (> 0).
fn decimals_for(x: f64, digits: usize) -> usize {
    const MOST: usize = 8;
    let mut decimals = digits.saturating_sub(1);
    if !x.is_finite() || x <= 0.0 {
        return digits;
    }
    let (mut above, mut below) = (x, x);
    while above >= 10.0 && decimals > 0 {
        above /= 10.0;
        decimals -= 1;
    }
    while below < 1.0 && decimals < MOST {
        below *= 10.0;
        decimals += 1;
    }
    decimals
}

fn trim_zeros(number: String) -> String {
    match number.strip_suffix(".0") {
        Some(whole) => whole.to_string(),
        None => number,
    }
}

/// The policy's `min_effect` as an amount: `0.20 points`, `0.5 ms`.
fn min_effect(m: &MetricVerdict) -> Option<String> {
    let effect = m.min_effect.filter(|effect| *effect > 0.0)?;
    let scale = Scale::of(m, m.champion?, m.challenger?);
    Some(if scale.points {
        format!("{:.2} points", effect * 100.0)
    } else {
        scale.with_unit(format!("{effect}"))
    })
}

/// The same as an adjective: `0.20-point`, `0.5 ms`.
fn difference_to_settle(m: &MetricVerdict) -> Option<String> {
    let amount = min_effect(m)?;
    Some(match amount.strip_suffix(" points") {
        Some(number) => format!("{number}-point"),
        None => amount,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metric(unit: &str, champion: f64, challenger: f64) -> MetricVerdict {
        let m = MetricVerdict::new(
            "m",
            MetricRole::Target,
            Direction::Maximize,
            Method::NotTested { reason: "x".into() },
            MetricOutcome::Indeterminate,
        )
        .with_values(champion, challenger);
        if unit.is_empty() {
            m
        } else {
            m.with_unit(unit.to_string())
        }
    }

    fn numbers(unit: &str, champion: f64, challenger: f64) -> (String, String, String) {
        let m = metric(unit, champion, challenger);
        let scale = Scale::of(&m, champion, challenger);
        (
            scale.value(challenger),
            scale.value(champion),
            scale.difference(challenger - champion),
        )
    }

    fn strings(a: &str, b: &str, c: &str) -> (String, String, String) {
        (a.into(), b.into(), c.into())
    }

    #[test]
    fn numbers_show_the_difference() {
        assert_eq!(
            numbers("", 0.9788, 0.9868),
            strings("0.9868", "0.9788", "+0.80 points")
        );
        assert_eq!(
            numbers("ms", 10.0, 12.5),
            strings("12.5 ms", "10.0 ms", "+2.5 ms")
        );
        assert_eq!(
            numbers("%", 81.0, 80.25),
            strings("80.25%", "81.00%", "-0.75%")
        );
        assert_eq!(numbers("", 1234.0, 1250.0), strings("1250", "1234", "+16"));
        assert_eq!(numbers("", 12.0, 12.0), strings("12.00", "12.00", "+0.00"));
    }

    #[test]
    fn a_difference_that_rounds_to_zero_has_no_direction() {
        assert_eq!(numbers("", 0.5, 0.499_999).2, "+0.00 points");
        assert_eq!(numbers("", 0.5, 0.5).2, "+0.00 points");
    }

    #[test]
    fn decimals_follow_the_magnitude() {
        for (x, digits, expected) in [
            (0.046, 2, 3),
            (2.5, 2, 1),
            (16.0, 2, 0),
            (1600.0, 2, 0),
            (1e-30, 2, 8),
            (f64::INFINITY, 2, 2),
        ] {
            assert_eq!(decimals_for(x, digits), expected, "{x}");
        }
    }

    #[test]
    fn only_digests_are_cut() {
        assert_eq!(shorten(&"ab".repeat(32)), "abababababab");
        assert_eq!(
            shorten(&format!("sha256:{}", "cd".repeat(32))),
            "cdcdcdcdcdcd"
        );
        assert_eq!(shorten("0.4.9"), "0.4.9");
        assert_eq!(shorten("deadbeef"), "deadbeef");
    }
}
