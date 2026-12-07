// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cron expressions, in UTC.
//!
//! The grammar is that of the `cron` crate 0.15, which this replaces because it
//! depends on `chrono` (unmaintained, RUSTSEC-2026-0543): six or seven fields,
//! `sec min hour day-of-month month day-of-week [year]`, or `@hourly`,
//! `@daily`, `@weekly`, `@monthly` or `@yearly`. Days of the week run from
//! 1 (Sunday) to 7 (Saturday), and an instant must match both day fields.

use std::collections::BTreeSet;

use jiff::Timestamp;
use jiff::tz::TimeZone;

struct Field {
    name: &'static str,
    min: u32,
    max: u32,
    /// Accepted names, each with the value it stands for.
    names: &'static [(&'static str, u32)],
    /// `?` means the same as `*` in the two day fields.
    question_mark: bool,
}

const MONTHS: &[(&str, u32)] = &[
    ("jan", 1),
    ("january", 1),
    ("feb", 2),
    ("february", 2),
    ("mar", 3),
    ("march", 3),
    ("apr", 4),
    ("april", 4),
    ("may", 5),
    ("jun", 6),
    ("june", 6),
    ("jul", 7),
    ("july", 7),
    ("aug", 8),
    ("august", 8),
    ("sep", 9),
    ("september", 9),
    ("oct", 10),
    ("october", 10),
    ("nov", 11),
    ("november", 11),
    ("dec", 12),
    ("december", 12),
];
const WEEKDAYS: &[(&str, u32)] = &[
    ("sun", 1),
    ("sunday", 1),
    ("mon", 2),
    ("monday", 2),
    ("tue", 3),
    ("tues", 3),
    ("tuesday", 3),
    ("wed", 4),
    ("wednesday", 4),
    ("thu", 5),
    ("thurs", 5),
    ("thursday", 5),
    ("fri", 6),
    ("friday", 6),
    ("sat", 7),
    ("saturday", 7),
];

const fn field(name: &'static str, min: u32, max: u32) -> Field {
    Field {
        name,
        min,
        max,
        names: &[],
        question_mark: false,
    }
}

const FIELDS: [Field; 7] = [
    field("seconds", 0, 59),
    field("minutes", 0, 59),
    field("hours", 0, 23),
    Field {
        question_mark: true,
        ..field("day of month", 1, 31)
    },
    Field {
        names: MONTHS,
        ..field("month", 1, 12)
    },
    Field {
        names: WEEKDAYS,
        question_mark: true,
        ..field("day of week", 1, 7)
    },
    field("year", 1970, 2100),
];

impl Field {
    fn parse(&self, text: &str) -> Result<BTreeSet<u32>, String> {
        let mut values = BTreeSet::new();
        for part in text.split(',') {
            let (range, step) = match part.split_once('/') {
                Some((range, step)) => (range, Some(self.step(step)?)),
                None => (part, None),
            };
            let (first, last) = self.range(range, step.is_some())?;
            values.extend((first..=last).step_by(step.unwrap_or(1)));
        }
        Ok(values)
    }

    fn step(&self, text: &str) -> Result<usize, String> {
        match text.parse::<u32>() {
            Ok(step) if (1..=self.max).contains(&step) => Ok(step as usize),
            _ => Err(format!(
                "{} step {text:?} is not in 1-{}",
                self.name, self.max
            )),
        }
    }

    /// The inclusive range `text` names. A single value with a step runs to the
    /// end of the field: `5/15` in minutes is 5, 20, 35, 50.
    fn range(&self, text: &str, stepped: bool) -> Result<(u32, u32), String> {
        if text == "*" || (text == "?" && self.question_mark) {
            return Ok((self.min, self.max));
        }
        match text.split_once('-') {
            Some((first, last)) => {
                let (first, last) = (self.value(first)?, self.value(last)?);
                if first > last {
                    return Err(format!("{} range {text:?} runs backwards", self.name));
                }
                Ok((first, last))
            }
            None => {
                let first = self.value(text)?;
                Ok((first, if stepped { self.max } else { first }))
            }
        }
    }

    fn value(&self, text: &str) -> Result<u32, String> {
        let lower = text.to_ascii_lowercase();
        if let Some((_, value)) = self.names.iter().find(|(name, _)| *name == lower) {
            return Ok(*value);
        }
        match text.parse::<u32>() {
            Ok(value) if (self.min..=self.max).contains(&value) => Ok(value),
            _ => Err(format!(
                "{} {text:?} is not in {}-{}",
                self.name, self.min, self.max
            )),
        }
    }
}

/// A parsed cron expression.
pub(crate) struct CronSchedule {
    /// The allowed values of each field, in `FIELDS` order.
    allowed: [BTreeSet<u32>; 7],
}

impl CronSchedule {
    pub(crate) fn parse(expression: &str) -> Result<Self, String> {
        let expanded = match expression.trim() {
            "@yearly" => "0 0 0 1 1 * *",
            "@monthly" => "0 0 0 1 * * *",
            "@weekly" => "0 0 0 * * 1 *",
            "@daily" => "0 0 0 * * * *",
            "@hourly" => "0 0 * * * * *",
            other => other,
        };
        let mut texts: Vec<&str> = expanded.split_whitespace().collect();
        if texts.len() == 6 {
            texts.push("*");
        }
        if texts.len() != 7 {
            return Err(format!(
                "cron expression {expression:?} needs 6 or 7 fields (sec min hour day month weekday [year])"
            ));
        }
        let mut allowed: [BTreeSet<u32>; 7] = Default::default();
        for ((slot, field), text) in allowed.iter_mut().zip(&FIELDS).zip(texts) {
            *slot = field
                .parse(text)
                .map_err(|error| format!("cron expression {expression:?}: {error}"))?;
        }
        Ok(Self { allowed })
    }

    fn matches(&self, unix: i64) -> bool {
        let Ok(instant) = Timestamp::from_second(unix) else {
            return false;
        };
        let at = instant.to_zoned_datetime(TimeZone::UTC);
        [
            i32::from(at.second()),
            i32::from(at.minute()),
            i32::from(at.hour()),
            i32::from(at.day()),
            i32::from(at.month()),
            i32::from(at.weekday().to_sunday_one_offset()),
            i32::from(at.year()),
        ]
        .iter()
        .zip(&self.allowed)
        .all(|(value, allowed)| u32::try_from(*value).is_ok_and(|v| allowed.contains(&v)))
    }

    /// The latest scheduled Unix second in `[first, last]`. Scans second by
    /// second, so the caller keeps the window short (a trigger's grace is at
    /// most an hour).
    pub(crate) fn latest_between(&self, first: i64, last: i64) -> Option<i64> {
        (first..=last).rev().find(|unix| self.matches(*unix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unix(text: &str) -> i64 {
        text.parse::<Timestamp>().unwrap().as_second()
    }

    fn fires(expression: &str, at: &str) -> bool {
        CronSchedule::parse(expression).unwrap().matches(unix(at))
    }

    #[test]
    fn fields_steps_lists_ranges_and_names() {
        assert!(fires("0 0 2 * * * *", "2026-12-07T02:00:00Z"));
        assert!(!fires("0 0 2 * * * *", "2026-12-07T02:00:01Z"));
        assert!(fires("0 5/15 * * * *", "2026-12-07T02:50:00Z"));
        assert!(!fires("0 5/15 * * * *", "2026-12-07T02:00:00Z"));
        assert!(fires("0 0 9-17/4,22 * * *", "2026-12-07T13:00:00Z"));
        assert!(fires("0 0 9-17/4,22 * * *", "2026-12-07T22:00:00Z"));
        assert!(fires("0 0 0 ? Dec Mon-Fri", "2026-12-07T00:00:00Z"));
        assert!(!fires("0 0 0 ? Dec Mon-Fri", "2026-12-06T00:00:00Z"));
        assert!(fires("@weekly", "2026-12-06T00:00:00Z"));
        assert!(!fires("0 0 0 * * * 2027", "2026-12-06T00:00:00Z"));
    }

    /// 1 is Sunday, unlike crontab(5), and both day fields must match, also
    /// unlike crontab(5). Existing schedules depend on both.
    #[test]
    fn weekdays_start_at_sunday_one_and_both_day_fields_must_match() {
        assert!(fires("0 0 0 * * 1", "2026-12-06T00:00:00Z"));
        assert!(fires("0 0 0 * * 7", "2026-12-05T00:00:00Z"));
        assert!(fires("0 0 0 6 * Sun", "2026-12-06T00:00:00Z"));
        assert!(!fires("0 0 0 7 * Sun", "2026-12-06T00:00:00Z"));
        assert!(!fires("0 0 0 7 * Sun", "2026-12-07T00:00:00Z"));
    }

    #[test]
    fn the_window_is_inclusive_at_both_ends() {
        let schedule = CronSchedule::parse("0 * * * * *").unwrap();
        let minute = unix("2026-07-20T12:34:00Z");
        assert_eq!(schedule.latest_between(minute, minute), Some(minute));
        assert_eq!(schedule.latest_between(minute + 1, minute + 59), None);
        assert_eq!(
            schedule.latest_between(minute - 3_600, minute + 59),
            Some(minute)
        );
    }

    #[test]
    fn refuses_bad_expressions() {
        for expression in [
            "",
            "* * * * *",
            "* * * * * * * *",
            "60 * * * * *",
            "* * 24 * * *",
            "* * * 0 * *",
            "* * * * 13 *",
            "* * * * * 0",
            "* * * * * 8",
            "* * * * * * 1969",
            "5-1 * * * * *",
            "*/0 * * * * *",
            "*/60 * * * * *",
            "? * * * * *",
            "1,,2 * * * * *",
            "* * * * Foo *",
            "@never",
        ] {
            assert!(CronSchedule::parse(expression).is_err(), "{expression:?}");
        }
    }
}
