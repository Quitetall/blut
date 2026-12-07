// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Durations as people type them (`10s`, `1h 30m`, `7d`).
//!
//! The accepted units and their lengths are those of the `humantime` crate
//! (unmaintained, RUSTSEC-2026-0542), so flags and policy files that parsed
//! before still mean the same thing: a month is 30.44 days, a year 365.25.

use std::time::Duration;

const NANOS: u128 = 1_000_000_000;
const DAY: u64 = 86_400;
const MONTH: u64 = 2_630_016;
const YEAR: u64 = 31_557_600;

fn unit_nanos(unit: &str) -> Option<u128> {
    let secs = match unit {
        "nanos" | "nsec" | "ns" => return Some(1),
        "usec" | "us" | "µs" => return Some(1_000),
        "millis" | "msec" | "ms" => return Some(1_000_000),
        "seconds" | "second" | "secs" | "sec" | "s" => 1,
        "minutes" | "minute" | "min" | "mins" | "m" => 60,
        "hours" | "hour" | "hr" | "hrs" | "h" => 3_600,
        "days" | "day" | "d" => DAY,
        "weeks" | "week" | "wk" | "wks" | "w" => 7 * DAY,
        "months" | "month" | "M" => MONTH,
        "years" | "year" | "yr" | "yrs" | "y" => YEAR,
        _ => return None,
    };
    Some(u128::from(secs) * NANOS)
}

/// Parse one or more `<number><unit>` terms, with or without spaces.
pub(crate) fn parse(text: &str) -> Result<Duration, String> {
    const TOO_LARGE: &str = "duration is too large";
    let mut rest = text.trim();
    if rest.is_empty() {
        return Err("duration is empty".into());
    }
    let mut total: u128 = 0;
    while !rest.is_empty() {
        let number_len = rest
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(rest.len());
        let (number, tail) = rest.split_at(number_len);
        let (whole, fraction) = match number.split_once('.') {
            Some((whole, fraction)) => (whole, Some(fraction)),
            None => (number, None),
        };
        if whole.is_empty() || fraction.is_some_and(|f| f.is_empty() || f.contains('.')) {
            return Err(format!("expected a number at {rest:?}"));
        }
        let tail = tail.trim_start();
        let unit_len = tail
            .find(|c: char| !c.is_alphabetic() && c != 'µ')
            .unwrap_or(tail.len());
        let (unit, tail) = tail.split_at(unit_len);
        let scale = unit_nanos(unit).ok_or_else(|| {
            if unit.is_empty() {
                format!("{number:?} needs a unit, for example {number}s or {number}h")
            } else {
                format!("unknown unit {unit:?}; use ns, us, ms, s, m, h, d, w, M (months) or y")
            }
        })?;
        let whole: u64 = whole.parse().map_err(|_| TOO_LARGE.to_string())?;
        let mut term = u128::from(whole) * scale;
        if let Some(fraction) = fraction {
            let too_fine = || format!("{number}{unit} is finer than a nanosecond");
            let digits: u64 = fraction.parse().map_err(|_| too_fine())?;
            let places = u32::try_from(fraction.len()).map_err(|_| too_fine())?;
            let divisor = 10u128.checked_pow(places).ok_or_else(too_fine)?;
            let scaled = u128::from(digits)
                .checked_mul(scale)
                .ok_or_else(|| TOO_LARGE.to_string())?;
            if scaled % divisor != 0 {
                return Err(too_fine());
            }
            term += scaled / divisor;
        }
        total = total
            .checked_add(term)
            .ok_or_else(|| TOO_LARGE.to_string())?;
        rest = tail.trim_start();
    }
    let secs = u64::try_from(total / NANOS).map_err(|_| TOO_LARGE.to_string())?;
    Ok(Duration::new(secs, (total % NANOS) as u32))
}

/// `secs` in years, months, days, hours, minutes and seconds: `1day 2h 3m 4s`.
pub(crate) fn format_secs(secs: u64) -> String {
    if secs == 0 {
        return "0s".into();
    }
    let (years, rest) = (secs / YEAR, secs % YEAR);
    let (months, rest) = (rest / MONTH, rest % MONTH);
    let (days, rest) = (rest / DAY, rest % DAY);
    let mut parts = Vec::new();
    for (n, name) in [(years, "year"), (months, "month"), (days, "day")] {
        if n > 0 {
            parts.push(format!("{n}{name}{}", if n == 1 { "" } else { "s" }));
        }
    }
    for (n, name) in [
        (rest / 3_600, "h"),
        (rest % 3_600 / 60, "m"),
        (rest % 60, "s"),
    ] {
        if n > 0 {
            parts.push(format!("{n}{name}"));
        }
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_what_flags_and_policies_use() {
        for (text, secs) in [
            ("0s", 0),
            ("10s", 10),
            ("5m", 300),
            ("1h30m", 5_400),
            (" 1h 30 min ", 5_400),
            ("7d", 7 * DAY),
            ("2weeks", 14 * DAY),
            ("1M", MONTH),
            ("1y", YEAR),
            ("1.5h", 5_400),
        ] {
            assert_eq!(parse(text), Ok(Duration::from_secs(secs)), "{text}");
        }
        assert_eq!(parse("250ms"), Ok(Duration::from_millis(250)));
        assert_eq!(parse("1s500ms"), Ok(Duration::from_millis(1_500)));
    }

    #[test]
    fn refuses_what_is_not_a_duration() {
        for text in [
            "",
            "  ",
            "5",
            "h",
            "5 parsecs",
            "-5m",
            "1.h",
            "1..5h",
            ".5h",
            "5m,",
            "0.5ns",
            "99999999999999999999s",
            "18446744073709551615y",
        ] {
            assert!(parse(text).is_err(), "{text:?} parsed");
        }
    }

    #[test]
    fn formats_every_unit() {
        assert_eq!(format_secs(0), "0s");
        assert_eq!(format_secs(59), "59s");
        assert_eq!(format_secs(3_661), "1h 1m 1s");
        assert_eq!(format_secs(2 * DAY + 60), "2days 1m");
        assert_eq!(format_secs(YEAR + MONTH + DAY), "1year 1month 1day");
    }
}
