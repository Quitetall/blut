// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What a preemptible stage gives the engine so it can take the GPU back
//! (docs/PARTICIPATION.md P7, P12; CONTRACT.md §13).
//!
//! A stage that declares [`Stage::preemptible`](crate::framework::Stage::preemptible)
//! is asked to give its GPU back when a presence profile takes it. The
//! executor watches the node's release request while the stage runs and
//! acts on its mode:
//!
//! - `next-checkpoint`, for a stage that also declares
//!   [`Stage::drains`](crate::framework::Stage::drains): it creates the
//!   drain file named in [`StageContext::handoff`](crate::framework::StageContext::handoff),
//!   which the stage passes to its trainer ([`StageHandoff::apply_to`]). The
//!   trainer stops at its next scheduled checkpoint and exits 75.
//! - `graceful`: [`StageRelease::terminate`] on the handle the stage put in
//!   [`StageContext::release`](crate::framework::StageContext::release)
//!   (SIGTERM: checkpoint now and exit), then [`StageRelease::kill`] after
//!   the grace.
//! - `now`: [`StageRelease::kill`] at once (SIGKILL).
//!
//! A stage that puts no handle there is stopped through its cancel token
//! instead, as a cancel would stop it.
//!
//! The stage reports a stop at a checkpoint on request with
//! [`StageError::Preempted`](crate::framework::StageError::Preempted). The
//! attempt then counts as preempted: the node waits for the GPU and resumes
//! from its checkpoint slot, and no retry is spent. So does any error after
//! the engine signalled the stage. A `Preempted` that nothing asked for is a
//! failure, so a stage cannot requeue itself forever.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::framework::stage_checkpoint::{ENV_CHECKPOINT_STATUS, ENV_DRAIN_FILE};

/// The two files of CONTRACT.md §13 for one attempt of a stage that
/// declares [`Stage::drains`](crate::framework::Stage::drains): where the
/// engine asks it to stop at its next checkpoint, and where it reports its
/// checkpoints. Their directory exists when the stage runs; the drain file
/// does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageHandoff {
    drain_file: PathBuf,
    status_file: PathBuf,
}

impl StageHandoff {
    pub(crate) fn new(drain_file: PathBuf, status_file: PathBuf) -> Self {
        Self {
            drain_file,
            status_file,
        }
    }

    /// `BLUT_DRAIN_FILE`: when it exists, stop at the next scheduled
    /// checkpoint and exit 75.
    pub fn drain_file(&self) -> &Path {
        &self.drain_file
    }

    /// `BLUT_CHECKPOINT_STATUS`: where the trainer writes its
    /// `blut.checkpoint-status/v1` record.
    pub fn status_file(&self) -> &Path {
        &self.status_file
    }

    /// The variables to give the trainer: `BLUT_DRAIN_FILE` and
    /// `BLUT_CHECKPOINT_STATUS`, as absolute paths.
    pub fn env_vars(&self) -> [(&'static str, String); 2] {
        [
            (
                ENV_DRAIN_FILE,
                self.drain_file.to_string_lossy().into_owned(),
            ),
            (
                ENV_CHECKPOINT_STATUS,
                self.status_file.to_string_lossy().into_owned(),
            ),
        ]
    }

    /// Set [`Self::env_vars`] on `command`.
    pub fn apply_to(&self, command: &mut std::process::Command) {
        for (name, value) in self.env_vars() {
            command.env(name, value);
        }
    }
}

/// Signals a running stage's work for a GPU release, without borrowing the
/// stage. A stage that runs a trainer process implements it over that
/// process (or its systemd unit, or its process group), and puts it in
/// [`StageContext::release`](crate::framework::StageContext::release) once
/// the process is started, or before: a handle with nothing to signal yet
/// returns `false`.
#[async_trait::async_trait]
pub trait StageRelease: Send + Sync {
    /// `graceful`: SIGTERM. The trainer checkpoints at the next safe point
    /// and exits 75. Returns whether a signal was sent.
    async fn terminate(&self) -> bool;

    /// `now`: SIGKILL to every process of the trainer at once. Returns
    /// whether a signal was sent.
    async fn kill(&self) -> bool;
}

/// Where a running stage puts its [`StageRelease`] handle for the engine.
/// Cloning shares the slot.
#[derive(Clone, Default)]
pub struct ReleaseSlot(Arc<Mutex<Option<Arc<dyn StageRelease>>>>);

impl std::fmt::Debug for ReleaseSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ReleaseSlot")
            .field(&self.get().map(|_| "handle"))
            .finish()
    }
}

impl ReleaseSlot {
    /// Put `handle` in the slot, in place of any earlier one.
    pub fn set(&self, handle: impl StageRelease + 'static) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(handle));
    }

    /// Empty the slot: there is nothing to signal any more.
    pub fn clear(&self) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// The handle in the slot, if any.
    pub fn get(&self) -> Option<Arc<dyn StageRelease>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

#[async_trait::async_trait]
impl StageRelease for crate::containment::Signaller {
    async fn terminate(&self) -> bool {
        crate::containment::Signaller::terminate(self).await;
        true
    }

    async fn kill(&self) -> bool {
        crate::containment::Signaller::kill(self).await;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_handoff_names_both_files_for_the_trainer() {
        let h = StageHandoff::new("/j/gpu-handoff/0/drain.json".into(), "/j/s.json".into());
        assert_eq!(
            h.env_vars(),
            [
                ("BLUT_DRAIN_FILE", "/j/gpu-handoff/0/drain.json".to_string()),
                ("BLUT_CHECKPOINT_STATUS", "/j/s.json".to_string()),
            ]
        );
        let mut cmd = std::process::Command::new("true");
        h.apply_to(&mut cmd);
        let envs: Vec<_> = cmd.get_envs().collect();
        assert_eq!(envs.len(), 2);
    }

    struct Nothing;
    #[async_trait::async_trait]
    impl StageRelease for Nothing {
        async fn terminate(&self) -> bool {
            false
        }
        async fn kill(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_slot_holds_the_last_handle_until_cleared() {
        let slot = ReleaseSlot::default();
        assert!(slot.get().is_none());
        let shared = slot.clone();
        shared.set(Nothing);
        assert!(slot.get().is_some(), "a clone shares the slot");
        slot.clear();
        assert!(shared.get().is_none());
    }
}
