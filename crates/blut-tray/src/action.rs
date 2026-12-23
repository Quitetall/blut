// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the tray asks the CLI to do, as command lines.
//!
//! Every action is one `blut host presence set|clear` command line:
//!
//! | Action | Command line (after the CLI program) |
//! |---|---|
//! | use the GPU at the next checkpoint | `host presence set present --for D --release next-checkpoint --reason R --json` |
//! | use the GPU now | `host presence set present --for D --release now --reason R --json` |
//! | give the GPU back | `host presence set away --for D --reason R --json` |
//! | back to automatic | `host presence clear --json` |
//!
//! `--for` is required by the CLI and at most 24 h, so every override ends.
//! Giving the GPU back is an `away` override, not `clear`: while the owner is
//! still at the desk, live presence says `present`, and clearing would hand
//! the GPU straight back to them.

use crate::status::Release;

/// The longest override the CLI takes, in seconds.
pub const MAX_FOR_SECS: u64 = 24 * 3600;

/// How long an action lasts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// This many hours (1 to 24).
    Hours(u8),
    /// Until the next morning time (`--morning`, 08:00 by default).
    UntilMorning,
}

impl For {
    /// The choices the tray and the TUI offer.
    pub const CHOICES: [For; 3] = [For::Hours(1), For::Hours(3), For::UntilMorning];

    /// The menu words: `for 1 hour`, `until morning (08:00)`.
    pub fn words(self, morning: Morning) -> String {
        match self {
            For::Hours(1) => "for 1 hour".into(),
            For::Hours(h) => format!("for {h} hours"),
            For::UntilMorning => format!("until morning ({morning})"),
        }
    }

    /// How long it lasts from `now`, in seconds: at least 60, at most
    /// [`MAX_FOR_SECS`].
    pub fn secs(self, now: &jiff::ZonedDateTime, morning: Morning) -> u64 {
        let secs = match self {
            For::Hours(h) => u64::from(h) * 3600,
            For::UntilMorning => morning.secs_until(now),
        };
        secs.clamp(60, MAX_FOR_SECS)
    }
}

/// The local time "until morning" ends at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Morning {
    pub hour: i8,
    pub minute: i8,
}

impl Default for Morning {
    fn default() -> Self {
        Morning { hour: 8, minute: 0 }
    }
}

impl std::fmt::Display for Morning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:02}:{:02}", self.hour, self.minute)
    }
}

impl std::str::FromStr for Morning {
    type Err = String;

    /// `HH:MM`, 00:00 to 23:59.
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("{s:?} is not a time of day (HH:MM, 00:00 to 23:59)");
        let (h, m) = s.split_once(':').ok_or_else(bad)?;
        if h.len() != 2 || m.len() != 2 {
            return Err(bad());
        }
        let hour: i8 = h.parse().map_err(|_| bad())?;
        let minute: i8 = m.parse().map_err(|_| bad())?;
        if !(0..24).contains(&hour) || !(0..60).contains(&minute) {
            return Err(bad());
        }
        Ok(Morning { hour, minute })
    }
}

impl Morning {
    /// Seconds from `now` to the next time the local clock shows this time,
    /// strictly after `now` (so at 08:00 sharp it is a day away).
    pub fn secs_until(self, now: &jiff::ZonedDateTime) -> u64 {
        let next = now
            .date()
            .at(self.hour, self.minute, 0, 0)
            .to_zoned_datetime(now.time_zone().clone())
            .ok()
            .and_then(|today| {
                if today.timestamp() > now.timestamp() {
                    Some(today)
                } else {
                    today.tomorrow().ok()
                }
            });
        match next {
            Some(next) => {
                let secs = next.timestamp().as_second() - now.timestamp().as_second();
                u64::try_from(secs).unwrap_or(0)
            }
            None => MAX_FOR_SECS,
        }
    }
}

/// An action on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Take the GPU for the owner.
    Take { release: Release, for_: For },
    /// Give it back to training.
    GiveBack { for_: For },
    /// Drop the override: presence is read live again.
    Automatic,
}

/// `--for` as the CLI reads it: whole minutes, rounded up, `9h27m` or `45m`.
pub fn for_arg(secs: u64) -> String {
    let mins = secs.div_ceil(60).clamp(1, MAX_FOR_SECS / 60);
    match (mins / 60, mins % 60) {
        (0, m) => format!("{m}m"),
        (h, 0) => format!("{h}h"),
        (h, m) => format!("{h}h{m}m"),
    }
}

impl Action {
    /// The reason recorded with the override, e.g. `blut tray: use the GPU
    /// at the next checkpoint`.
    pub fn reason(self, from: &str) -> String {
        let what = match self {
            Action::Take {
                release: Release::NextCheckpoint,
                ..
            } => "use the GPU at the next checkpoint",
            Action::Take {
                release: Release::Graceful,
                ..
            } => "use the GPU (graceful stop)",
            Action::Take {
                release: Release::Now,
                ..
            } => "use the GPU now",
            Action::GiveBack { .. } => "give the GPU back",
            Action::Automatic => "back to automatic",
        };
        format!("{from}: {what}")
    }

    /// The command line after the CLI program. `from` names the asker in the
    /// reason (`blut tray`, `blut tui`).
    pub fn argv(self, now: &jiff::ZonedDateTime, morning: Morning, from: &str) -> Vec<String> {
        let mut argv: Vec<String> = ["host", "presence"].map(String::from).to_vec();
        match self {
            Action::Take { release, for_ } => {
                argv.extend(
                    [
                        "set",
                        "present",
                        "--for",
                        &for_arg(for_.secs(now, morning)),
                        "--release",
                        release.arg(),
                        "--reason",
                        &self.reason(from),
                    ]
                    .map(String::from),
                );
            }
            Action::GiveBack { for_ } => {
                argv.extend(
                    [
                        "set",
                        "away",
                        "--for",
                        &for_arg(for_.secs(now, morning)),
                        "--reason",
                        &self.reason(from),
                    ]
                    .map(String::from),
                );
            }
            Action::Automatic => argv.push("clear".into()),
        }
        argv.push("--json".into());
        argv
    }
}

/// The command line of a read: `host presence show --json`.
pub fn show_argv() -> Vec<String> {
    ["host", "presence", "show", "--json"]
        .map(String::from)
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(hms: &str) -> jiff::ZonedDateTime {
        format!("2026-12-23T{hms}[UTC]").parse().unwrap()
    }

    #[test]
    fn for_arg_rounds_up_to_minutes_and_caps_at_a_day() {
        assert_eq!(for_arg(0), "1m");
        assert_eq!(for_arg(60), "1m");
        assert_eq!(for_arg(61), "2m");
        assert_eq!(for_arg(3600), "1h");
        assert_eq!(for_arg(34_020), "9h27m");
        assert_eq!(for_arg(10 * MAX_FOR_SECS), "24h");
    }

    #[test]
    fn until_morning_is_the_next_morning() {
        let m = Morning::default();
        assert_eq!(m.secs_until(&at("21:00:00")), 11 * 3600);
        assert_eq!(m.secs_until(&at("07:59:30")), 30);
        assert_eq!(m.secs_until(&at("08:00:00")), 24 * 3600);
        assert_eq!(
            For::UntilMorning.secs(&at("07:59:30"), m),
            60,
            "at least a minute"
        );
    }

    #[test]
    fn morning_parses_hh_mm_only() {
        assert_eq!(
            "07:30".parse::<Morning>(),
            Ok(Morning {
                hour: 7,
                minute: 30
            })
        );
        for bad in ["7:30", "24:00", "12:60", "noon", "-1:00", "12:5", ""] {
            assert!(bad.parse::<Morning>().is_err(), "{bad}");
        }
    }
}
