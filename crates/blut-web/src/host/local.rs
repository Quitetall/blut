// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The Computer page's answers to the box owner (its launch token) on a
//! server no client on another machine can reach: a loopback bind without
//! `--allow-remote-gui` (owner decision O18, docs/EXPORT_BOUNDARY.md §11).
//! There the page is a local view for the owner, as `blut host presence show` in a terminal is, so it shows
//! everything the CLI said, read into the typed, bounded
//! [`view`](super::view) as on any server: every GPU job, the boundary
//! asked about none, and the free text (why the machine counts as present
//! or away, a trigger's why, who set the override and why, each profile's
//! summary, a job's release fallback as the engine words it).
//!
//! Each answer takes an [`Owner`]: the server's [`ThisMachineOnly`], which
//! a server that clients on other machines may reach (any other bind,
//! `--allow-remote-gui`, a TLS proxy) does not have, and the
//! [`ByLaunchToken`] of a request the launch token admitted, which a store
//! token never gives, on a request that names no proxy
//! ([`PROXY_HEADERS`]). Without one every answer is the typed one of
//! [`cloud`](super::cloud): to a store token (a principal the owner handed
//! out), to a request a proxy forwarded, and on any server another machine
//! may reach. Each local answer carries `"local": true`, which the page
//! reads to say that it shows everything.

use axum::http::HeaderMap;
use axum::response::Response;
use serde::Serialize;

use super::view::{Changed, PresenceView};
use crate::gui::ThisMachineOnly;
use crate::gui::security::ByLaunchToken;
use crate::stamp::LocalResponse;

/// The headers a proxy adds to say whom, or what, it forwards for
/// (RFC 7239's `Forwarded`, its `X-Forwarded-*` forerunners, nginx's
/// `X-Real-IP`, and `Via`). A request with any of them came through a
/// proxy, which may hand the server a client on another machine, so it
/// gets the typed view whatever else it carries. They only take the local
/// view away: a request without them gets no more than its server and its
/// token allow.
pub const PROXY_HEADERS: [&str; 6] = [
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "via",
];

/// Who gets the local view: a request the launch token admitted, on a
/// server only this machine reaches, naming no proxy.
#[derive(Clone, Copy)]
pub struct Owner {
    this_machine: ThisMachineOnly,
    launch: ByLaunchToken,
}

impl Owner {
    /// The owner, for a request to a server holding `this_machine`, that
    /// the guard marked `launch`, with `headers`; `None` (the typed view)
    /// when any is missing or a header names a proxy.
    pub(crate) fn of(
        this_machine: Option<ThisMachineOnly>,
        launch: Option<ByLaunchToken>,
        headers: &HeaderMap,
    ) -> Option<Self> {
        let (this_machine, launch) = (this_machine?, launch?);
        if PROXY_HEADERS.iter().any(|name| headers.contains_key(*name)) {
            return None;
        }
        Some(Self {
            this_machine,
            launch,
        })
    }
}

/// A local answer: `value`, marked local.
#[derive(Serialize)]
struct Local<T> {
    local: bool,
    #[serde(flatten)]
    value: T,
}

/// `GET /api/host/presence` for the [`Owner`]: `view`, read at
/// `now_unix_ms`, whole.
#[allow(clippy::disallowed_methods)] // the owner, on a server only this machine reaches (O18)
pub(crate) fn presence(owner: Owner, mut view: PresenceView, now_unix_ms: u64) -> Response {
    view.now_unix_ms = Some(now_unix_ms);
    LocalResponse::json(
        owner.this_machine,
        owner.launch,
        &Local {
            local: true,
            value: view,
        },
    )
}

/// `POST /api/host/presence` for the [`Owner`]: the change's answer,
/// whole.
#[allow(clippy::disallowed_methods)] // the owner, on a server only this machine reaches (O18)
pub(crate) fn changed(owner: Owner, changed: Changed) -> Response {
    LocalResponse::json(
        owner.this_machine,
        owner.launch,
        &Local {
            local: true,
            value: changed,
        },
    )
}

/// `GET /api/host/outside` for the [`Owner`]: the slot wrappers' outside
/// jobs (`blut::queue::outside::list`), whole, marked local. Their command
/// lines and folders are this machine's; only this answer serves them. A
/// failed read is the fixed refusal; why stays in the local log.
#[allow(clippy::disallowed_methods)] // the owner, on a server only this machine reaches (O18)
pub(crate) fn outside(owner: Owner) -> Response {
    match blut::queue::outside::list() {
        Ok(list) => LocalResponse::json(
            owner.this_machine,
            owner.launch,
            &Local {
                local: true,
                value: list,
            },
        ),
        Err(e) => {
            tracing::warn!("outside jobs unreadable: {e}");
            crate::CloudResponse::refused()
        }
    }
}
