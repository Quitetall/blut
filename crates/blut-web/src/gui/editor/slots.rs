// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How much of the editor's work runs at once (docs/GUI.md §3, Limits).
//!
//! Each request is bounded on its own: its body, the plan it renders, the
//! edits it carries, and a tool's output, time and address space. [`Slots`]
//! bound how many such requests run together, so those bounds are not
//! multiplied by however many requests a client sends at once. A request
//! reads its body as bytes in an `intake` slot, within [`BODY_TIMEOUT`] and
//! at no less than [`BODY_RATE`] after [`BODY_GRACE`], before it takes any
//! other: a client that sends slowly holds one intake slot for that long at
//! most, and a flood holds at most [`CONCURRENT_INTAKE`] bodies being read,
//! [`INTAKE_PER_PRINCIPAL`] of them one principal's, so one client's open
//! bodies cannot keep every other from the editor. It parses the body only once it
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

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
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

/// The intake slots one principal (a token, or the page's launch token)
/// holds at once: half of them, so no one client keeps every other from
/// the editor by holding its bodies open.
pub const INTAKE_PER_PRINCIPAL: usize = CONCURRENT_INTAKE / 2;

/// How long a body may take before it must keep up [`BODY_RATE`]: by
/// `BODY_GRACE` plus one second for each `BODY_RATE` bytes received, more
/// must have come, or it is refused (408).
pub const BODY_GRACE: Duration = Duration::from_secs(5);

/// The slowest a body may arrive after [`BODY_GRACE`], in bytes a second:
/// holding an intake slot for the whole [`BODY_TIMEOUT`] costs a client
/// about 1.6 MiB sent, not a byte now and then.
pub const BODY_RATE: usize = 64 * 1024;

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
    /// A route takes one with [`Capacity::take_intake`].
    pub intake: Slots,
    /// How many intake slots one principal holds at once
    /// ([`INTAKE_PER_PRINCIPAL`]).
    pub intake_per_principal: usize,
    /// How long a request's body has to arrive ([`BODY_TIMEOUT`]).
    pub body_timeout: Duration,
    /// How long a body may take before it must keep up `body_rate`
    /// ([`BODY_GRACE`]).
    pub body_grace: Duration,
    /// The slowest a body may arrive after `body_grace`, in bytes a second
    /// ([`BODY_RATE`]).
    pub body_rate: usize,
    /// The intake slots each principal holds now, by token id.
    held: Arc<Mutex<HashMap<String, usize>>>,
}

impl Default for Capacity {
    fn default() -> Self {
        Self {
            tools: Slots::new("tool runs", CONCURRENT_TOOLS),
            work: Slots::new("plans", CONCURRENT_WORK),
            intake: Slots::new("request bodies", CONCURRENT_INTAKE),
            intake_per_principal: INTAKE_PER_PRINCIPAL,
            body_timeout: BODY_TIMEOUT,
            body_grace: BODY_GRACE,
            body_rate: BODY_RATE,
            held: Arc::default(),
        }
    }
}

/// An intake slot taken for one principal; dropping it frees the slot and
/// the principal's share.
#[derive(Debug)]
pub struct Intake {
    _slot: Slot,
    _share: Option<Share>,
}

/// One of a principal's [`Capacity::intake_per_principal`] intake slots,
/// counted while it is held.
#[derive(Debug)]
struct Share {
    held: Arc<Mutex<HashMap<String, usize>>>,
    principal: String,
}

impl Drop for Share {
    fn drop(&mut self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = held.get_mut(&self.principal) {
            *n -= 1;
            if *n == 0 {
                held.remove(&self.principal);
            }
        }
    }
}

impl Capacity {
    /// An intake slot for a request of `principal` (the id of the token it
    /// was admitted with; `None` for a route no token guards), or a
    /// refusal (503) when that principal holds
    /// [`Capacity::intake_per_principal`] already or every slot is taken.
    pub fn take_intake(&self, principal: Option<&str>) -> Result<Intake, ApiError> {
        let share = match principal {
            Some(principal) => {
                let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
                let n = held.entry(principal.to_string()).or_default();
                if *n >= self.intake_per_principal {
                    return Err(ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        format!(
                            "this token is sending {n} request bodies at once already, \
                             as many as one token may of the editor's {}; try again in a moment",
                            self.intake.n
                        ),
                    ));
                }
                *n += 1;
                Some(Share {
                    held: self.held.clone(),
                    principal: principal.to_string(),
                })
            }
            None => None,
        };
        Ok(Intake {
            _slot: self.intake.take()?,
            _share: share,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A principal holds at most its share of the intake slots; another
    /// still gets one, and a share is freed with its slot, or when the
    /// slot could not be taken.
    #[test]
    fn a_principal_holds_at_most_its_share_of_the_intake_slots() {
        let capacity = Capacity::default();
        let mine: Vec<_> = (0..INTAKE_PER_PRINCIPAL)
            .map(|_| capacity.take_intake(Some("a")).unwrap())
            .collect();
        let why = capacity.take_intake(Some("a")).unwrap_err();
        assert_eq!(why.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(why.message.contains("at once already"), "{}", why.message);
        let theirs: Vec<_> = (0..CONCURRENT_INTAKE - INTAKE_PER_PRINCIPAL)
            .map(|_| capacity.take_intake(Some("b")).unwrap())
            .collect();
        assert_eq!(capacity.intake.free(), 0);
        // Every slot taken: refused, and the share is not kept.
        drop(mine);
        let all: Vec<_> = (0..INTAKE_PER_PRINCIPAL)
            .map(|_| capacity.intake.take().unwrap())
            .collect();
        assert!(capacity.take_intake(Some("a")).is_err());
        drop(all);
        let again: Vec<_> = (0..INTAKE_PER_PRINCIPAL)
            .map(|_| capacity.take_intake(Some("a")).unwrap())
            .collect();
        drop((again, theirs));
        assert_eq!(capacity.intake.free(), CONCURRENT_INTAKE);
        assert!(capacity.held.lock().unwrap().is_empty());
    }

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
