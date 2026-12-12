// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The installation's request budget and the poll cadence.
//!
//! A GitHub App installation has its own primary limit (5,000 requests an
//! hour), separate from the owner's user limit, so polling cannot starve the
//! owner's `gh`. The reserve keeps polling from starving this App's own
//! jitconfig mints and runner deletes: below it, polling stops until the limit
//! resets, while those still go through.
//!
//! Every response is read for `X-RateLimit-Remaining`/`-Reset`. A secondary
//! limit (403 or 429) backs off for `Retry-After`, or for a doubling minute
//! without one.
//!
//! The timer fires every 30 s; [`Budget::gate`] widens that to 120 s while
//! nothing is queued or running and the last tick saw nothing change (a 304,
//! or a body with the same hash as before: every oneshot mints a new token,
//! and whether ETags still match across tokens is unverified).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::auth::Purpose;

/// Seconds between ticks while any served repository has queued or running work.
pub const ACTIVE_INTERVAL_SECS: u64 = 30;
/// Seconds between ticks while nothing is queued or running and nothing changed.
pub const IDLE_INTERVAL_SECS: u64 = 120;
/// A timer firing this early still counts as on time.
pub const INTERVAL_SLACK_SECS: u64 = 5;
/// The first back-off for a secondary limit without `Retry-After`.
pub const SECONDARY_BACKOFF_SECS: u64 = 60;
/// The longest back-off.
pub const MAX_BACKOFF_SECS: u64 = 3600;

/// What the last responses said about the budget, and the cadence.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// `X-RateLimit-Limit` of the installation.
    #[serde(default)]
    pub limit: Option<u64>,
    /// `X-RateLimit-Remaining` of the installation.
    #[serde(default)]
    pub remaining: Option<u64>,
    /// `X-RateLimit-Used` of the installation.
    #[serde(default)]
    pub used: Option<u64>,
    /// `X-RateLimit-Reset`, Unix seconds.
    #[serde(default)]
    pub reset_at: Option<u64>,
    /// No request before this (Unix seconds): a secondary limit or `Retry-After`.
    #[serde(default)]
    pub backoff_until: Option<u64>,
    /// Secondary-limit answers in a row; the back-off doubles with each.
    #[serde(default)]
    pub backoff_strikes: u32,
    /// The current interval between ticks.
    #[serde(default = "active")]
    pub interval_secs: u64,
    /// When the last tick that made requests started.
    #[serde(default)]
    pub last_tick_at: Option<u64>,
}

fn active() -> u64 {
    ACTIVE_INTERVAL_SECS
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            limit: None,
            remaining: None,
            used: None,
            reset_at: None,
            backoff_until: None,
            backoff_strikes: 0,
            interval_secs: ACTIVE_INTERVAL_SECS,
            last_tick_at: None,
        }
    }
}

/// Whether a tick may make requests now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// Yes.
    Go,
    /// Not before `until`.
    Wait {
        /// Unix seconds.
        until: u64,
        /// Why.
        why: WaitReason,
    },
}

/// Why a tick waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitReason {
    /// A secondary limit or `Retry-After`.
    Backoff,
    /// Remaining requests are below the reserve until the limit resets.
    Reserve,
    /// The adaptive interval has not passed.
    Interval,
}

impl WaitReason {
    /// For logs.
    pub fn as_str(self) -> &'static str {
        match self {
            WaitReason::Backoff => "backoff",
            WaitReason::Reserve => "reserve",
            WaitReason::Interval => "interval",
        }
    }
}

/// The rate-limit headers of one response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RateHeaders {
    /// `x-ratelimit-limit`.
    pub limit: Option<u64>,
    /// `x-ratelimit-remaining`.
    pub remaining: Option<u64>,
    /// `x-ratelimit-used`.
    pub used: Option<u64>,
    /// `x-ratelimit-reset`.
    pub reset: Option<u64>,
    /// `retry-after`, in seconds.
    pub retry_after: Option<u64>,
}

impl RateHeaders {
    /// Read them from lowercased header names.
    pub fn from_headers(h: &BTreeMap<String, String>) -> Self {
        let num = |k: &str| h.get(k).and_then(|v| v.trim().parse::<u64>().ok());
        Self {
            limit: num("x-ratelimit-limit"),
            remaining: num("x-ratelimit-remaining"),
            used: num("x-ratelimit-used"),
            reset: num("x-ratelimit-reset"),
            // An HTTP-date Retry-After does not parse; the doubling minute applies.
            retry_after: num("retry-after"),
        }
    }
}

impl Budget {
    /// Whether a tick may start at `now`.
    pub fn gate(&self, now: u64, reserve: u64) -> Gate {
        if let Some(until) = self.backoff_until
            && now < until
        {
            return Gate::Wait {
                until,
                why: WaitReason::Backoff,
            };
        }
        if let (Some(remaining), Some(reset)) = (self.remaining, self.reset_at)
            && remaining < reserve
            && now < reset
        {
            return Gate::Wait {
                until: reset,
                why: WaitReason::Reserve,
            };
        }
        if let Some(last) = self.last_tick_at {
            let due = last + self.interval_secs;
            if now + INTERVAL_SLACK_SECS < due {
                return Gate::Wait {
                    until: due,
                    why: WaitReason::Interval,
                };
            }
        }
        Gate::Go
    }

    /// Whether one more request for `purpose` may go out at `now`. Polling
    /// stops at the reserve; mints and deletes may use it, down to zero.
    pub fn allows(&self, purpose: Purpose, now: u64, reserve: u64) -> bool {
        if self.backoff_until.is_some_and(|until| now < until) {
            return false;
        }
        match (purpose, self.remaining) {
            (_, None) => true,
            // The window has reset since the count was read.
            _ if self.reset_at.is_some_and(|reset| now >= reset) => true,
            (Purpose::Poll, Some(r)) => r >= reserve,
            (_, Some(r)) => r > 0,
        }
    }

    /// Account for one response. `installation` is false for App-JWT requests,
    /// whose headers describe the App's own limit, not the installation's.
    pub fn observe(
        &mut self,
        rate: &RateHeaders,
        status: u16,
        body: &[u8],
        installation: bool,
        now: u64,
    ) {
        if installation {
            if rate.remaining.is_some() {
                self.remaining = rate.remaining;
                self.limit = rate.limit.or(self.limit);
                self.used = rate.used;
            }
            if rate.reset.is_some() {
                self.reset_at = rate.reset;
            }
        }
        if status == 403 || status == 429 {
            if let Some(secs) = rate.retry_after {
                self.back_off(now, secs.min(MAX_BACKOFF_SECS));
            } else if rate.remaining == Some(0) {
                // The primary limit: the reserve gate holds until the reset.
                if installation {
                    self.remaining = Some(0);
                } else if let Some(reset) = rate.reset {
                    self.backoff_until = Some(reset.max(now));
                }
            } else if status == 429 || mentions_secondary_limit(body) {
                let secs = SECONDARY_BACKOFF_SECS
                    .saturating_mul(1u64 << self.backoff_strikes.min(6))
                    .min(MAX_BACKOFF_SECS);
                self.back_off(now, secs);
            }
        } else if (200..400).contains(&status) {
            self.backoff_strikes = 0;
        }
    }

    fn back_off(&mut self, now: u64, secs: u64) {
        let until = now + secs.max(1);
        self.backoff_until = Some(self.backoff_until.map_or(until, |u| u.max(until)));
        self.backoff_strikes = self.backoff_strikes.saturating_add(1);
    }

    /// Record a finished tick that started at `now`. `active`: some served
    /// repository has queued or running work. `changed`: some list differed
    /// from the last tick (not a 304, not the same hash).
    pub fn finish_tick(&mut self, now: u64, active: bool, changed: bool) {
        self.last_tick_at = Some(now);
        self.interval_secs = if active || changed {
            ACTIVE_INTERVAL_SECS
        } else {
            IDLE_INTERVAL_SECS
        };
    }
}

fn mentions_secondary_limit(body: &[u8]) -> bool {
    let text = String::from_utf8_lossy(body).to_ascii_lowercase();
    text.contains("secondary rate limit") || text.contains("abuse")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> RateHeaders {
        RateHeaders::from_headers(
            &pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        )
    }

    const NOW: u64 = 1_800_000_000;

    #[test]
    fn below_the_reserve_holds_until_the_reset_then_resumes() {
        let mut b = Budget::default();
        b.observe(
            &headers(&[
                ("x-ratelimit-remaining", "900"),
                ("x-ratelimit-reset", "1800000600"),
            ]),
            200,
            b"",
            true,
            NOW,
        );
        assert_eq!(b.remaining, Some(900));
        assert_eq!(
            b.gate(NOW + 10, 1000),
            Gate::Wait {
                until: NOW + 600,
                why: WaitReason::Reserve
            }
        );
        assert!(!b.allows(Purpose::Poll, NOW + 10, 1000));
        // Mints and deletes still go through below the reserve.
        assert!(b.allows(Purpose::Admin, NOW + 10, 1000));
        assert!(b.allows(Purpose::CancelRun, NOW + 10, 1000));
        assert_eq!(b.gate(NOW + 600, 1000), Gate::Go);
        assert!(b.allows(Purpose::Poll, NOW + 600, 1000));
        // At or above the reserve nothing holds.
        assert_eq!(b.gate(NOW + 10, 900), Gate::Go);
    }

    #[test]
    fn admin_stops_only_at_zero() {
        let mut b = Budget::default();
        b.observe(
            &headers(&[
                ("x-ratelimit-remaining", "0"),
                ("x-ratelimit-reset", "1800000600"),
            ]),
            200,
            b"",
            true,
            NOW,
        );
        assert!(!b.allows(Purpose::Admin, NOW + 1, 1000));
        assert!(b.allows(Purpose::Admin, NOW + 600, 1000));
    }

    #[test]
    fn app_jwt_headers_do_not_touch_the_installation_budget() {
        let mut b = Budget::default();
        b.observe(
            &headers(&[("x-ratelimit-remaining", "3")]),
            200,
            b"",
            false,
            NOW,
        );
        assert_eq!(b.remaining, None);
    }

    #[test]
    fn retry_after_backs_off_for_that_long() {
        let mut b = Budget::default();
        b.observe(&headers(&[("retry-after", "120")]), 403, b"{}", true, NOW);
        assert_eq!(
            b.gate(NOW + 60, 1000),
            Gate::Wait {
                until: NOW + 120,
                why: WaitReason::Backoff
            }
        );
        assert!(!b.allows(Purpose::Admin, NOW + 60, 1000));
        assert_eq!(b.gate(NOW + 120, 1000), Gate::Go);
    }

    #[test]
    fn secondary_limit_without_retry_after_doubles() {
        let mut b = Budget::default();
        let body = br#"{"message":"You have exceeded a secondary rate limit"}"#;
        b.observe(&RateHeaders::default(), 403, body, true, NOW);
        assert_eq!(b.backoff_until, Some(NOW + 60));
        b.observe(&RateHeaders::default(), 403, body, true, NOW + 60);
        assert_eq!(b.backoff_until, Some(NOW + 60 + 120));
        b.observe(&RateHeaders::default(), 200, b"", true, NOW + 200);
        assert_eq!(b.backoff_strikes, 0);
        // A plain 403 (no permission) is not a rate limit.
        let mut c = Budget::default();
        c.observe(
            &RateHeaders::default(),
            403,
            br#"{"message":"Resource not accessible"}"#,
            true,
            NOW,
        );
        assert_eq!(c.backoff_until, None);
    }

    #[test]
    fn exhausted_primary_limit_holds_until_reset() {
        let mut b = Budget::default();
        b.observe(
            &headers(&[
                ("x-ratelimit-remaining", "0"),
                ("x-ratelimit-reset", "1800000900"),
            ]),
            403,
            b"{}",
            true,
            NOW,
        );
        assert!(matches!(
            b.gate(NOW + 1, 1000),
            Gate::Wait {
                why: WaitReason::Reserve,
                ..
            }
        ));
        assert_eq!(b.gate(NOW + 900, 1000), Gate::Go);
    }

    #[test]
    fn interval_widens_only_when_quiet_and_unchanged() {
        let mut b = Budget::default();
        b.finish_tick(NOW, false, false);
        assert_eq!(b.interval_secs, IDLE_INTERVAL_SECS);
        assert!(matches!(
            b.gate(NOW + 30, 1000),
            Gate::Wait {
                why: WaitReason::Interval,
                ..
            }
        ));
        assert_eq!(b.gate(NOW + 120, 1000), Gate::Go);
        // The timer firing a little early still counts.
        assert_eq!(b.gate(NOW + 116, 1000), Gate::Go);
        b.finish_tick(NOW, true, false);
        assert_eq!(b.interval_secs, ACTIVE_INTERVAL_SECS);
        b.finish_tick(NOW, false, true);
        assert_eq!(b.interval_secs, ACTIVE_INTERVAL_SECS);
        assert_eq!(b.gate(NOW + 30, 1000), Gate::Go);
    }
}
