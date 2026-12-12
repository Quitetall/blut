// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Fuzz target: `blut_types::track::classify_line` and the record it makes
//! (CONTRACT.md §9 to §11).
//!
//! Every line a trainer prints crosses this boundary, so it must never panic
//! on any bytes: a crashed or hostile trainer can print anything. The
//! proptests in tests/contract_golden.rs run the same check on every
//! `cargo test`; this target explores further on demand.
#![no_main]

use blut_types::track::{TrackStamp, classify_line};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Decoded as a line pump decodes a process's output.
    let line = String::from_utf8_lossy(data);
    let classified = classify_line(&line);
    let _ = classified.measurement();
    let mut seq = u64::MAX - 1;
    if let Some(record) = classified.to_track(&TrackStamp::new(0, "fuzz"), u64::MAX, &mut seq) {
        let _ = serde_json::to_string(&record);
    }
});
