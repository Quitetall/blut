// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Job directory retention (0.4 scheduling track, docs/HOST_SCHEDULING.md):
//! a job launched with `--retain DUR` may have its directory pruned that
//! long after it finished (`blut queue prune-jobs`). Without `--retain`
//! nothing is pruned. Written by package S5-retention; nothing here yet.
