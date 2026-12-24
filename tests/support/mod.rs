// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Helpers shared by integration tests: `mod support;` in a test file.

// Each test binary uses only part of the helpers.
#![allow(dead_code)]

pub mod custody;
pub mod trace_synth;
