// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pausing a node's processes through its systemd unit's cgroup freezer
//! (#142, P142-pause): `systemctl --user freeze` / `thaw`. Linux only; other
//! platforms report pause as unsupported.
