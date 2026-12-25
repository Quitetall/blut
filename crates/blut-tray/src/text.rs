// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Text the tray shows: CLI strings made safe, durations and clock times.

/// The longest CLI string the tray shows, in characters.
pub const MAX_TEXT: usize = 120;

/// A string from the CLI, made safe to show: a control character (an escape
/// sequence, a newline, a tab) or a bidirectional override becomes U+FFFD,
/// and the text is cut to `max` characters, ending in `…` when cut.
pub fn clean(raw: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, c) in raw.chars().enumerate() {
        if i == max {
            out.push('…');
            break;
        }
        out.push(if c.is_control() || is_bidi_control(c) {
            '\u{FFFD}'
        } else {
            c
        });
    }
    out
}

/// The Unicode characters that reorder the text around them.
fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// A span of time as people read it: `<1 min`, `~12 min`, `~2 h 5 min`.
/// Rounded to the nearest minute.
pub fn about(secs: u64) -> String {
    if secs < 60 {
        return "<1 min".into();
    }
    let mins = secs.saturating_add(30) / 60;
    if mins < 60 {
        return format!("~{mins} min");
    }
    match (mins / 60, mins % 60) {
        (h, 0) => format!("~{h} h"),
        (h, m) => format!("~{h} h {m} min"),
    }
}

/// A unix time in milliseconds as a clock time in `tz`: `23:00`. `None` for
/// a time jiff cannot place.
pub fn clock(unix_ms: u64, tz: &jiff::tz::TimeZone) -> Option<String> {
    let ms = i64::try_from(unix_ms).ok()?;
    let ts = jiff::Timestamp::from_millisecond(ms).ok()?;
    Some(
        ts.to_zoned_datetime(tz.clone())
            .strftime("%H:%M")
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_replaces_controls_and_bidi_and_cuts() {
        assert_eq!(clean("a\u{1b}[2Jb\nc", 50), "a\u{FFFD}[2Jb\u{FFFD}c");
        assert_eq!(clean("x\u{202e}y", 50), "x\u{FFFD}y");
        assert_eq!(clean("abcdef", 3), "abc…");
        assert_eq!(clean("abc", 3), "abc");
    }

    #[test]
    fn about_rounds_to_minutes() {
        assert_eq!(about(0), "<1 min");
        assert_eq!(about(59), "<1 min");
        assert_eq!(about(60), "~1 min");
        assert_eq!(about(720), "~12 min");
        assert_eq!(about(3600), "~1 h");
        assert_eq!(about(7500), "~2 h 5 min");
        // No overflow at the top of the range.
        assert_eq!(about(u64::MAX), "~5124095576030431 h");
    }

    #[test]
    fn clock_in_utc() {
        let utc = jiff::tz::TimeZone::UTC;
        assert_eq!(clock(1_798_066_800_000, &utc).as_deref(), Some("23:00"));
        assert_eq!(clock(u64::MAX, &utc), None);
    }
}
