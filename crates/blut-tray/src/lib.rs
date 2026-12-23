// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-tray`: the GPU handoff in the desktop's tray.
//!
//! The icon says who has the GPU: training has it, training is giving it back
//! (draining), it is yours, or nobody is present and it is offered to
//! training (away). Its menu takes the GPU at the next checkpoint (no work
//! lost) or now (the menu says how much work that loses), for an hour, three
//! hours or until morning; gives it back; drops the override ("back to
//! automatic"); and opens BLUT (`blut-web open`, else `blut tui` in a
//! terminal).
//!
//! The tray links nothing of BLUT. It reads `blut host presence show --json`
//! every few seconds ([`status`]) and acts with `blut host presence set|clear`
//! ([`action`]), through a CLI runner bounded in time and output ([`cli`]).
//! The loop ([`controller`]) draws a plain-data view ([`view`]) on a
//! [`controller::Surface`]: the D-Bus StatusNotifierItem ([`sni`]) in the
//! binary, a recorder in the tests.

pub mod action;
pub mod cli;
pub mod controller;
pub mod launch;
pub mod sni;
pub mod status;
pub mod text;
pub mod view;
