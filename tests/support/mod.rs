// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Helpers shared by integration tests: `mod support;` in a test file.

// Each test binary uses only part of the helpers.
#![allow(dead_code)]

pub mod custody;
pub mod trace_synth;

/// Point this test process's stores (`$BLUT_TRAIN_DATA_DIR`) at a directory
/// that does not exist, once, before the test reads any: a host judge
/// (`custody::gate::launch_judge`) then reads no store of the machine the
/// tests run on, whose own may be any age (one an older binary wrote has no
/// restriction epoch, and judges nothing Open). Every test of a binary that
/// uses it calls it first, so no thread reads the environment while it is
/// set.
pub fn no_host_stores() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let missing =
            std::env::temp_dir().join(format!("blut-it-no-stores-{}", std::process::id()));
        // SAFETY: called first by every test of the binary, under the Once:
        // no other thread reads the environment until it returns.
        unsafe { std::env::set_var("BLUT_TRAIN_DATA_DIR", missing) };
    });
}
