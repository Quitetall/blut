// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The node calibration run (P8, docs/PARTICIPATION.md): a short, fixed,
//! CPU-only workload whose time gives this node a relative speed, used to
//! scale other nodes' run history when this node has none of its own
//! (`broker::history::estimate_detail`).
//!
//! The workload is deterministic: [`DEFAULT_ROUNDS`] rounds, each filling
//! [`ROUND_WORDS`] 64-bit words from a xorshift generator seeded by the
//! round, sorting them and hashing them with BLAKE3. Its checksum is the
//! same on every machine, so a run that computed something else is
//! refused. It runs on one thread, [`DEFAULT_RUNS`] times; the fastest run
//! counts, since interference only ever slows a run down. The speed is
//! [`REFERENCE_MS`] over that run's milliseconds.

use std::time::Instant;

use blut_types::history::NodeSpeed;

use crate::error::{Result, TrainError};

/// Version of the workload. Speeds of different versions are not
/// comparable; bump it whenever the workload changes.
pub const CALIBRATION_VERSION: u32 = 1;
/// Rounds of the default workload.
pub const DEFAULT_ROUNDS: u32 = 64;
/// Runs of the default calibration.
pub const DEFAULT_RUNS: u32 = 5;
/// 64-bit words each round sorts and hashes (1 MiB).
pub const ROUND_WORDS: usize = 128 * 1024;
/// The time of one run of the default workload on the reference machine
/// (ms): a node that takes this long has speed 1.0.
pub const REFERENCE_MS: f64 = 1000.0;
/// BLAKE3 (first 16 hex) of the default workload's output.
pub const DEFAULT_CHECKSUM: &str = "4fb50d60866bf4bd";

/// One round's words, sorted, hashed into `hasher` (through `bytes`).
fn round(seed: u64, words: &mut [u64], bytes: &mut Vec<u8>, hasher: &mut blake3::Hasher) {
    // xorshift64*: a zero seed would stay zero, so it is offset.
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for word in words.iter_mut() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *word = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    }
    words.sort_unstable();
    bytes.clear();
    for word in words.iter() {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    hasher.update(bytes);
}

/// Run the workload of `rounds` rounds once: its checksum (first 16 hex of
/// the BLAKE3 of every round's sorted words).
pub fn workload(rounds: u32) -> String {
    let mut words = vec![0u64; ROUND_WORDS];
    let mut bytes = Vec::with_capacity(ROUND_WORDS * 8);
    let mut hasher = blake3::Hasher::new();
    for r in 0..rounds {
        round(u64::from(r), &mut words, &mut bytes, &mut hasher);
    }
    hasher.finalize().to_hex()[..16].to_string()
}

/// A calibration of `node`: `runs` runs of `rounds` rounds, the fastest
/// counted. `expected` is the workload's checksum; a run that computes
/// anything else is an error. `reference_ms` is the reference machine's
/// time for this workload.
pub fn calibrate(
    node: &str,
    rounds: u32,
    runs: u32,
    expected: &str,
    reference_ms: f64,
) -> Result<NodeSpeed> {
    let runs = runs.max(1);
    let mut best = u128::MAX;
    for _ in 0..runs {
        let start = Instant::now();
        let sum = workload(rounds);
        let took = start.elapsed().as_micros();
        if sum != expected {
            return Err(TrainError::other(format!(
                "calibration workload computed {sum}, expected {expected}"
            )));
        }
        best = best.min(took);
    }
    let speed = speed_of(reference_ms, best);
    let best_ms = u64::try_from(best.div_ceil(1000)).unwrap_or(u64::MAX);
    Ok(NodeSpeed::new(
        node,
        speed,
        best_ms,
        runs,
        CALIBRATION_VERSION,
        now_unix_ms(),
    ))
}

/// The relative speed of a best run of `best_us` µs against a reference
/// time of `reference_ms`. At least 1 µs counts, so it stays finite.
fn speed_of(reference_ms: f64, best_us: u128) -> f64 {
    reference_ms * 1000.0 / best_us.max(1) as f64
}

/// The default workload, run `runs` times, for `node`.
pub fn calibrate_default(node: &str, runs: u32) -> Result<NodeSpeed> {
    calibrate(node, DEFAULT_ROUNDS, runs, DEFAULT_CHECKSUM, REFERENCE_MS)
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workload_is_deterministic() {
        assert_eq!(workload(2), workload(2));
        assert_ne!(workload(2), workload(3));
        assert_eq!(workload(2), TWO_ROUNDS);
    }

    /// The checksum of two rounds, pinned so a change to the workload is
    /// seen (and [`CALIBRATION_VERSION`] bumped).
    const TWO_ROUNDS: &str = "8925f18b655153b8";

    #[test]
    fn calibration_measures_and_checks_its_work() {
        let speed = calibrate("n", 2, 2, TWO_ROUNDS, 1000.0).unwrap();
        assert_eq!(speed.node, "n");
        assert_eq!((speed.runs, speed.version), (2, CALIBRATION_VERSION));
        assert!(speed.speed.is_finite() && speed.speed > 0.0, "{speed:?}");
        assert!(speed.best_ms >= 1, "{speed:?}");

        let wrong = calibrate("n", 2, 1, "ffffffffffffffff", 1000.0).unwrap_err();
        assert!(
            wrong.to_string().contains("expected ffffffffffffffff"),
            "{wrong}"
        );
    }

    #[test]
    fn speed_is_the_reference_over_the_best_run() {
        assert_eq!(speed_of(1000.0, 500_000), 2.0);
        assert_eq!(speed_of(1000.0, 2_000_000), 0.5);
        assert_eq!(speed_of(2000.0, 500_000), 4.0);
        assert!(speed_of(1000.0, 0).is_finite());
    }

    #[test]
    fn the_default_checksum_is_pinned() {
        assert_eq!(workload(DEFAULT_ROUNDS), DEFAULT_CHECKSUM);
    }
}
