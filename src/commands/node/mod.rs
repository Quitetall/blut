// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The node of a cookbook or a script as a plan node (docs/EXPERIMENTS.md, D16).
//!
//! Its arguments are [`NodeArgs`](blut_types::cookbook::NodeArgs), with every
//! input pinned. The stages `node` and `node_gpu` run it in a copy of its
//! project, through the same function as a `command` node, and leave a
//! directory that describes itself (`blut-node.json`).
//!
//! [`output`] works; the stages are written by package SA-node and are not
//! registered before that.

pub mod adapters;
pub mod output;
pub mod recipe;
pub mod stage;
