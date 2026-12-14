// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[protect]` of `broker.toml`: the user-manager slices `blut host setup`
//! protects, and with what (docs/HOST_SCHEDULING.md, S1c-host-setup).
//!
//! ```toml
//! [protect."session.slice"]
//! MemoryLow = "8G"
//! IOWeight = 200
//! ```
//!
//! Each table names one slice of the user manager and sets properties from
//! [`PROPERTIES`] only. A unit that is not a user-manager `*.slice`, a
//! property outside the allowlist, and a malformed value are refused when the
//! file is parsed, so the plan never renders what systemd would reject or
//! what README-ci.md forbids: no `CPUQuota` and no `AllowedCPUs` reservation
//! (README-ci.md:25; CPU policy is `CPUWeight`). Absent or empty means
//! disabled.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};

/// The properties a `[protect."<unit>.slice"]` table may set, in the order
/// they are rendered.
pub const PROPERTIES: [&str; 9] = [
    "MemoryLow",
    "MemoryMin",
    "MemoryHigh",
    "MemorySwapMax",
    "CPUWeight",
    "IOWeight",
    "IODeviceLatencyTargetSec",
    "ManagedOOMPreference",
    "ManagedOOMMemoryPressureLimit",
];

/// Properties README-ci.md:25 forbids, refused by name.
const FORBIDDEN: [&str; 4] = [
    "CPUQuota",
    "AllowedCPUs",
    "StartupAllowedCPUs",
    "CPUQuotaPeriodSec",
];

/// Slices of the system manager: the plan prints their root layer and never
/// writes them.
const SYSTEM_SLICES: [&str; 4] = ["-.slice", "user.slice", "system.slice", "machine.slice"];

/// Where every refusal points.
const SEE: &str = "docs/HOST_SCHEDULING.md, S1c-host-setup";

/// One protected slice's properties, as `(property, value)` pairs in
/// [`PROPERTIES`] order.
pub type SliceProperties = Vec<(&'static str, String)>;

/// `[protect]`: slice → its properties.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProtectConfig {
    slices: BTreeMap<String, SliceProperties>,
}

impl ProtectConfig {
    /// Whether any slice is protected.
    pub fn is_enabled(&self) -> bool {
        !self.slices.is_empty()
    }

    /// Each protected slice with its properties; slices sorted by name.
    pub fn slices(&self) -> impl Iterator<Item = (&str, &[(&'static str, String)])> {
        self.slices.iter().map(|(u, p)| (u.as_str(), p.as_slice()))
    }

    /// The sum of every slice's `MemoryLow`, in bytes; `None` when no slice
    /// sets it.
    pub fn memory_low_sum(&self) -> Option<u64> {
        let mut sum = None::<u64>;
        for (_, props) in self.slices() {
            for (key, value) in props {
                if *key == "MemoryLow" {
                    let bytes = exact_size(value).unwrap_or(0);
                    sum = Some(sum.unwrap_or(0).saturating_add(bytes));
                }
            }
        }
        sum
    }
}

/// Parse `[protect]`. Every error names the slice and the property.
fn parse(table: &toml::Table) -> Result<ProtectConfig, String> {
    let mut slices = BTreeMap::new();
    for (unit, body) in table {
        check_unit(unit)?;
        let toml::Value::Table(body) = body else {
            return Err(format!(
                "[protect] {unit}: expected a table [protect.\"{unit}\"] ({SEE})"
            ));
        };
        if body.is_empty() {
            return Err(format!(
                "[protect.\"{unit}\"] sets nothing: give it a property from {} ({SEE})",
                PROPERTIES.join(", ")
            ));
        }
        for key in body.keys() {
            if FORBIDDEN.contains(&key.as_str()) {
                return Err(format!(
                    "[protect.\"{unit}\"] {key} is refused: README-ci.md:25 allows no CPUQuota \
                     and no AllowedCPUs reservation; CPU policy is CPUWeight ({SEE})"
                ));
            }
            if !PROPERTIES.contains(&key.as_str()) {
                return Err(format!(
                    "[protect.\"{unit}\"] {key} is not a protect property; allowed: {} ({SEE})",
                    PROPERTIES.join(", ")
                ));
            }
        }
        let mut props = Vec::new();
        for key in PROPERTIES {
            let Some(raw) = body.get(key) else { continue };
            let value = match raw {
                toml::Value::String(s) => s.clone(),
                toml::Value::Integer(i) if *i >= 0 => i.to_string(),
                other => {
                    return Err(format!(
                        "[protect.\"{unit}\"] {key} = {other}: expected a string or a \
                         non-negative integer ({SEE})"
                    ));
                }
            };
            check_value(key, &value)
                .map_err(|why| format!("[protect.\"{unit}\"] {key} = {value:?}: {why} ({SEE})"))?;
            props.push((key, value));
        }
        slices.insert(unit.clone(), props);
    }
    Ok(ProtectConfig { slices })
}

/// Only a user-manager `*.slice` with a plain name.
fn check_unit(unit: &str) -> Result<(), String> {
    let Some(stem) = unit.strip_suffix(".slice") else {
        return Err(format!(
            "[protect] {unit}: only user-manager *.slice units can be protected ({SEE})"
        ));
    };
    let plain = !stem.is_empty()
        && !stem.starts_with('-')
        && stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'));
    if !plain && unit != "-.slice" {
        return Err(format!(
            "[protect] {unit}: not a plain slice name (letters, digits, '-', '_', '.', ':') ({SEE})"
        ));
    }
    let user_n = stem
        .strip_prefix("user-")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    if SYSTEM_SLICES.contains(&unit) || user_n {
        return Err(format!(
            "[protect] {unit} is a slice of the system manager: `blut host setup` prints its \
             root layer and never writes it ({SEE})"
        ));
    }
    Ok(())
}

/// A size systemd takes exactly: bytes, or an integer with `K`, `M`, `G` or
/// `T` (base 1024).
pub(crate) fn exact_size(value: &str) -> Option<u64> {
    let (digits, mult) = match value.as_bytes().last()? {
        b'K' => (&value[..value.len() - 1], 1u64 << 10),
        b'M' => (&value[..value.len() - 1], 1 << 20),
        b'G' => (&value[..value.len() - 1], 1 << 30),
        b'T' => (&value[..value.len() - 1], 1 << 40),
        _ => (value, 1),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()?.checked_mul(mult)
}

/// `N%` or `N.N%`, at most 100.
fn percent(value: &str) -> bool {
    let Some(num) = value.strip_suffix('%') else {
        return false;
    };
    let (int, frac) = num.split_once('.').unwrap_or((num, "0"));
    !int.is_empty()
        && !frac.is_empty()
        && int.bytes().all(|b| b.is_ascii_digit())
        && frac.bytes().all(|b| b.is_ascii_digit())
        && num.parse::<f64>().is_ok_and(|p| p <= 100.0)
}

/// A weight, 1..=10000.
fn weight(value: &str) -> bool {
    value.bytes().all(|b| b.is_ascii_digit())
        && value
            .parse::<u32>()
            .is_ok_and(|w| (1..=10_000).contains(&w))
}

/// A time span such as `25ms`: digits and one unit.
fn timespan(value: &str) -> bool {
    let unit_at = value
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(value.len());
    let (digits, unit) = value.split_at(unit_at);
    !digits.is_empty() && matches!(unit, "us" | "ms" | "s" | "min")
}

fn check_value(key: &str, value: &str) -> Result<(), &'static str> {
    let ok = match key {
        // MemoryLow is summed into the root layer, so it must be exact.
        "MemoryLow" | "MemoryMin" => exact_size(value).is_some(),
        "MemoryHigh" | "MemorySwapMax" => {
            value == "infinity" || exact_size(value).is_some() || percent(value)
        }
        "CPUWeight" => value == "idle" || weight(value),
        "IOWeight" => weight(value),
        "IODeviceLatencyTargetSec" => value.split_once(' ').is_some_and(|(dev, time)| {
            dev.len() > "/dev/".len()
                && dev.starts_with("/dev/")
                && dev
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '-' | '_' | ':'))
                && !dev.contains("//")
                && timespan(time)
        }),
        "ManagedOOMPreference" => matches!(value, "none" | "avoid" | "omit"),
        "ManagedOOMMemoryPressureLimit" => percent(value),
        _ => false,
    };
    if ok {
        return Ok(());
    }
    Err(match key {
        "MemoryLow" | "MemoryMin" => "expected bytes or an integer with K, M, G or T",
        "MemoryHigh" | "MemorySwapMax" => {
            "expected infinity, a percentage, bytes or an integer with K, M, G or T"
        }
        "CPUWeight" => "expected idle or 1..=10000",
        "IOWeight" => "expected 1..=10000",
        "IODeviceLatencyTargetSec" => {
            "expected \"/dev/<device> <time>\", such as \"/dev/nvme0n1 25ms\""
        }
        "ManagedOOMPreference" => "expected none, avoid or omit",
        "ManagedOOMMemoryPressureLimit" => "expected a percentage, such as 50%",
        _ => "not a protect property",
    })
}

impl<'de> Deserialize<'de> for ProtectConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let table = toml::Table::deserialize(d)?;
        parse(&table).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct Doc {
        #[serde(default)]
        protect: ProtectConfig,
    }

    fn refused(text: &str) -> String {
        toml::from_str::<Doc>(text).expect_err(text).to_string()
    }

    #[test]
    fn absent_or_empty_is_disabled() {
        let absent: Doc = toml::from_str("").unwrap();
        assert!(!absent.protect.is_enabled());
        let empty: Doc = toml::from_str("[protect]\n").unwrap();
        assert!(!empty.protect.is_enabled());
        assert_eq!(empty.protect.memory_low_sum(), None);
    }

    #[test]
    fn slices_parse_in_allowlist_order_and_sum_memory_low() {
        let doc: Doc = toml::from_str(
            "[protect.\"session.slice\"]\nIOWeight = 200\nMemoryLow = \"8G\"\n\
             CPUWeight = \"idle\"\nManagedOOMMemoryPressureLimit = \"50%\"\n\
             [protect.\"app.slice\"]\nMemoryLow = 1073741824\nMemoryHigh = \"infinity\"\n\
             IODeviceLatencyTargetSec = \"/dev/nvme0n1 25ms\"\nManagedOOMPreference = \"avoid\"\n",
        )
        .unwrap();
        assert!(doc.protect.is_enabled());
        let slices: Vec<_> = doc.protect.slices().collect();
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].0, "app.slice");
        assert_eq!(
            slices[1].1,
            &[
                ("MemoryLow", "8G".to_string()),
                ("CPUWeight", "idle".to_string()),
                ("IOWeight", "200".to_string()),
                ("ManagedOOMMemoryPressureLimit", "50%".to_string()),
            ]
        );
        assert_eq!(doc.protect.memory_low_sum(), Some(9 << 30));
    }

    #[test]
    fn cpu_caps_and_non_slices_are_refused_at_parse() {
        for key in ["CPUQuota = \"50%\"", "AllowedCPUs = \"0-3\""] {
            let err = refused(&format!("[protect.\"ci.slice\"]\n{key}\n"));
            assert!(err.contains("README-ci.md:25"), "{err}");
        }
        for unit in [
            "ci.service",
            "x.scope",
            "user.slice",
            "user-1000.slice",
            "-.slice",
            "../x.slice",
        ] {
            let err = refused(&format!("[protect.\"{unit}\"]\nIOWeight = 10\n"));
            assert!(err.contains(unit) && err.contains("S1c"), "{err}");
        }
        // The frozen broker.rs test asks this refusal to name S1c.
        let err = refused("[protect]\nunits = []\n");
        assert!(err.contains("S1c"), "{err}");
        let err = refused("[protect.\"a.slice\"]\nNice = 5\n");
        assert!(err.contains("allowed: MemoryLow"), "{err}");
        let err = refused("[protect.\"a.slice\"]\n");
        assert!(err.contains("sets nothing"), "{err}");
    }

    #[test]
    fn malformed_values_are_refused() {
        for (key, value) in [
            ("MemoryLow", "\"50%\""),
            ("MemoryLow", "\"1.5G\""),
            ("MemoryHigh", "\"lots\""),
            ("CPUWeight", "0"),
            ("CPUWeight", "10001"),
            ("IOWeight", "\"idle\""),
            ("IODeviceLatencyTargetSec", "\"nvme0n1 25ms\""),
            ("IODeviceLatencyTargetSec", "\"/dev/nvme0n1 soon\""),
            ("IODeviceLatencyTargetSec", "\"/dev/../x 25ms\""),
            ("ManagedOOMPreference", "\"kill\""),
            ("ManagedOOMMemoryPressureLimit", "\"150%\""),
            ("MemoryLow", "\"8G\\nCPUQuota=10%\""),
            ("MemoryLow", "-1"),
            ("IOWeight", "true"),
        ] {
            let err = refused(&format!("[protect.\"a.slice\"]\n{key} = {value}\n"));
            assert!(err.contains(key), "{key} = {value}: {err}");
        }
    }
}
