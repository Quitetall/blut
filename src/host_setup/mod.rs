// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Host setup (0.4 scheduling track, docs/HOST_SCHEDULING.md): what `blut
//! host show` reads about this machine and what `blut host setup` would
//! change in the user's systemd manager (slices, drop-ins) so the queue
//! classes take effect. It prints the root layer and never runs sudo.
//! Package S1b-host-show writes [`probe`]; S1c-host-setup writes [`plan`]
//! and [`apply`].

pub(crate) mod apply;
pub(crate) mod plan;
pub(crate) mod probe;
