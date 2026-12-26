// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Computer page's answers on a server no client on another machine can
//! reach: a loopback bind without `--allow-remote-gui` (owner decision O18,
//! docs/EXPORT_BOUNDARY.md §11). There the page is a local view for the box
//! owner, as `blut host presence show` in a terminal is, so it shows
//! everything the CLI said, read into the typed, bounded
//! [`view`](super::view) as on any server: every GPU job, the boundary
//! asked about none, and the free text (why the machine counts as present
//! or away, a trigger's why, who set the override and why, each profile's
//! summary, a job's release fallback as the engine words it).
//!
//! Each answer takes the server's [`ThisMachineOnly`], which a server that
//! clients on other machines may reach (any other bind, `--allow-remote-gui`,
//! a TLS proxy) does not have; there every answer is the typed one of
//! [`cloud`](super::cloud). Each carries `"local": true`, which the page
//! reads to say that it shows everything.

use axum::response::Response;
use serde::Serialize;

use super::view::{Changed, PresenceView};
use crate::gui::ThisMachineOnly;
use crate::stamp::LocalResponse;

/// A local answer: `value`, marked local.
#[derive(Serialize)]
struct Local<T> {
    local: bool,
    #[serde(flatten)]
    value: T,
}

/// `GET /api/host/presence` on a server only this machine reaches: `view`,
/// read at `now_unix_ms`, whole.
#[allow(clippy::disallowed_methods)] // a server only this machine reaches (O18)
pub(crate) fn presence(
    this_machine: ThisMachineOnly,
    mut view: PresenceView,
    now_unix_ms: u64,
) -> Response {
    view.now_unix_ms = Some(now_unix_ms);
    LocalResponse::json(
        this_machine,
        &Local {
            local: true,
            value: view,
        },
    )
}

/// `POST /api/host/presence` on a server only this machine reaches: the
/// change's answer, whole.
#[allow(clippy::disallowed_methods)] // a server only this machine reaches (O18)
pub(crate) fn changed(this_machine: ThisMachineOnly, changed: Changed) -> Response {
    LocalResponse::json(
        this_machine,
        &Local {
            local: true,
            value: changed,
        },
    )
}
