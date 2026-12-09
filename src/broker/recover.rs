// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recovery after a reboot (#142, P142-durable): a user systemd oneshot that
//! clears stale leases and resumes queued and paused jobs. The engine never
//! enables lingering.
