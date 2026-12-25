// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How much of the editor's work runs at once (docs/GUI.md §3, Limits).
//!
//! Each request is bounded on its own: its body, the plan it renders, the
//! edits it carries, and a tool's output, time and address space. [`Slots`]
//! bound how many such requests run together, so those bounds are not
//! multiplied by however many requests a client sends at once. A request
//! reads its body as bytes in an `intake` slot, within [`BODY_TIMEOUT`],
//! before it takes any other: a client that sends slowly holds one intake
//! slot for that long at most, and a flood holds at most
//! [`CONCURRENT_INTAKE`] bodies being read. It parses the body only once it
//! holds its slot: parsing can cost many times the body. A request that
//! finds every slot of its kind taken is refused (503) at once, not queued.
//!
//! The editor's kinds ([`Capacity`]): `intake`, for request bodies being
//! read; `tools`, for the tools it runs (`plan check`, `catalog export`,
//! `blut-dsl`); and `work`, for the plans it parses, checks, edits and
//! renders in process, a run's plan judged on the export boundary and a
//! ComfyUI import or export included. The ComfyUI routes read their bodies
//! in the intake slots too. That work runs on the blocking pool, off the server's async
//! workers, and keeps its slot until it is done, even when the client has
//! gone.

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::gui::ApiError;

/// Tools the editor runs at once.
pub const CONCURRENT_TOOLS: usize = 4;

/// Plans the editor works on in process at once.
pub const CONCURRENT_WORK: usize = 4;

/// Request bodies the editor reads at once: one for each tool and work slot
/// a request could go on to take. Each holds at most the body limit (4 MiB),
/// perhaps twice while it is gathered into one buffer.
pub const CONCURRENT_INTAKE: usize = CONCURRENT_TOOLS + CONCURRENT_WORK;

/// How long a request's body has to arrive once its headers have: the
/// largest body (4 MiB) at about 1.2 Mbit/s. A body still arriving then is
/// refused (408), and its intake slot freed.
pub const BODY_TIMEOUT: Duration = Duration::from_secs(30);

/// At most `n` of one kind of work at once.
#[derive(Debug, Clone)]
pub struct Slots {
    /// What the work is, as the refusal names it ("tool runs").
    what: &'static str,
    n: usize,
    semaphore: Arc<Semaphore>,
}

/// A slot taken; dropping it frees it.
#[derive(Debug)]
pub struct Slot {
    _permit: OwnedSemaphorePermit,
}

impl Slots {
    /// `n` slots for work called `what`.
    pub fn new(what: &'static str, n: usize) -> Self {
        Self {
            what,
            n,
            semaphore: Arc::new(Semaphore::new(n)),
        }
    }

    /// A free slot, or a refusal (503) when every one is taken.
    pub fn take(&self) -> Result<Slot, ApiError> {
        self.semaphore
            .clone()
            .try_acquire_owned()
            .map(|permit| Slot { _permit: permit })
            .map_err(|_| {
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!(
                        "the editor is busy with {} {} already; try again in a moment",
                        self.n, self.what
                    ),
                )
            })
    }

    /// A slot, once one is free: for work that must be done once begun,
    /// such as answering for a run that already ran. Waiting holds nothing.
    pub async fn wait(&self) -> Slot {
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("a slot's semaphore is never closed");
        Slot { _permit: permit }
    }

    /// How many slots are free.
    pub fn free(&self) -> usize {
        self.semaphore.available_permits()
    }
}

impl Slot {
    /// Run `work` on the blocking pool, holding this slot until it returns,
    /// even if the request that started it is dropped first.
    pub async fn run_blocking<T: Send + 'static>(
        self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ApiError> {
        tokio::task::spawn_blocking(move || {
            let _slot = self;
            work()
        })
        .await
        .map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("the editor's work stopped: {e}"),
            )
        })
    }
}

/// The editor's slots: one set per server.
#[derive(Debug, Clone)]
pub struct Capacity {
    /// For `plan check`, `catalog export` and `blut-dsl`.
    pub tools: Slots,
    /// For parsing, checking, editing and rendering plans in process, for
    /// judging a run's plan (gui-run), and for a ComfyUI import or export
    /// (gui-comfy).
    pub work: Slots,
    /// For reading a request's body: the editor's and the ComfyUI routes'.
    pub intake: Slots,
    /// How long a request's body has to arrive ([`BODY_TIMEOUT`]).
    pub body_timeout: Duration,
}

impl Default for Capacity {
    fn default() -> Self {
        Self {
            tools: Slots::new("tool runs", CONCURRENT_TOOLS),
            work: Slots::new("plans", CONCURRENT_WORK),
            intake: Slots::new("request bodies", CONCURRENT_INTAKE),
            body_timeout: BODY_TIMEOUT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_refused_when_all_are_taken_and_freed_when_dropped() {
        let slots = Slots::new("things", 2);
        let a = slots.take().unwrap();
        let _b = slots.take().unwrap();
        let why = slots.take().unwrap_err();
        assert_eq!(why.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            why.message.contains("busy with 2 things"),
            "{}",
            why.message
        );
        drop(a);
        assert_eq!(slots.free(), 1);
        slots.take().unwrap();
    }

    /// Work keeps its slot until it returns, even when the request that
    /// started it is dropped: a client that goes away frees nothing early.
    #[tokio::test]
    async fn work_keeps_its_slot_until_it_is_done() {
        let slots = Slots::new("things", 1);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (done, finished) = tokio::sync::oneshot::channel();
        let request = slots.take().unwrap().run_blocking(move || {
            wait.recv().unwrap();
            done.send(()).unwrap();
        });
        // Start it, then drop the request as a gone client does.
        let started = tokio::time::timeout(std::time::Duration::from_millis(50), request).await;
        assert!(started.is_err(), "the work waits for `go`");
        assert_eq!(slots.free(), 0, "the work still holds its slot");
        assert!(slots.take().is_err());
        go.send(()).unwrap();
        finished.await.unwrap();
        // The slot is freed as the work returns.
        for _ in 0..100 {
            if slots.free() == 1 {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("the slot was not freed");
    }
}
