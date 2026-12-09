// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SSH transport for remote node execution (#144, P144-ssh): one `ssh`
//! process per call with `ControlPersist=no` (no resident master), the
//! program overridable by `BLUT_SSH_PROGRAM`.
