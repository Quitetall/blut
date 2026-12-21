// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recipe-level dispatch over the `p2p node` mesh: the execution adapter that
//! `recipe run --launcher p2p` installs, and the worker that runs what it sends.
//!
//! **Which stages leave.** The executor asks
//! [`DispatchPolicy::remote_class`],
//! whose default is the stage's own declaration
//! ([`Stage::placement`](crate::framework::Stage::placement)). A stage that
//! does not declare it may leave runs on the submitting machine as part of the
//! same plan, contained like any local stage; each such decision is logged.
//!
//! **Where they go.** [`MeshExecutionAdapter`] picks, for each eligible stage,
//! a connected peer that (a) answers on the stage plane, (b) runs the same
//! [code identity](crate::framework::code_identity) as the submitter, (c)
//! accepts work from it, (d) holds the trust the stage's data class needs
//! ([`DispatchMatrix`]), and (e) has the
//! declared cores and memory, and (f) whose participation profile in force,
//! from its advert, does not cap BLUT below what the stage needs
//! (PARTICIPATION.md P4). Among those it picks the one with the earliest
//! estimated finish (`broker::cluster_place`, PT-PLACE): the stage's duration
//! on that node from the run history by node (when the adapter has an
//! estimator), else the node's calibrated speed, stretched by its profile
//! headroom and load, plus moving the input there unless it already holds
//! it. Peers within the tie tolerance go to the one holding the input, then
//! the one with the fewest of this submitter's stages in flight, then the one
//! it has used least, then the best local reputation, so a plan's stages
//! spread over the mesh. Each choice is logged with its reason. A peer that
//! sends no advert (an older node) is placed by its hello alone.
//!
//! **No peer is a failure.** When no such peer appears within the configured
//! wait ([`MeshExecutionAdapter::with_peer_wait`]) the attempt fails with
//! [`ExecutionFailureKind::Unavailable`], naming every peer it saw and why each
//! was passed over. Under `--launcher p2p` the executor fails the stage on it;
//! it never runs the stage here instead. Peers that are capable but busy are
//! waited for up to the stage's own deadline.
//!
//! **Data.** The input moves by the mesh's pull-based object plane
//! ([`MeshObjects`]): the submitter publishes it into its store and grants it
//! to the chosen worker, which fetches it by content id over the connection
//! the stage arrived on, verifying every chunk and the whole artifact. The
//! output comes back the same way, granted to the submitter, and the executor
//! restores and re-verifies it before anything downstream sees it.
//!
//! **Worker.** [`MeshStageWorker`] serves the stage plane on a `p2p node`. It
//! refuses a stage from a submitter it was not told to accept, a stage whose
//! submitter runs different code (the code identity digest must be equal: the
//! same engine build and the same cookbook builds, or the worker would compute
//! something else), an unknown stage, a stage its own build declares
//! local-only, and work beyond its slots or memory admission. It runs the stage
//! with a [`StageContext`] placed `Local`, so a stage that starts processes
//! starts them contained exactly as on the submitting machine.
//!
//! **The worker host's admission (#144).** Before it runs an accepted stage,
//! the worker asks its own host's admission ([`HostAdmission`]; unless
//! [`MeshStageWorker::with_host_admission`] names one, the layers the host's
//! `broker.toml` configures, read at the first stage) whether the stage may
//! start now. It asks with the needs a local run of the stage would ask for,
//! raised to what the dispatch requests, and the submitter's queue class,
//! which travels signed in the manifest (PARTICIPATION.md P9), capped at the
//! worker's own class ([`MeshStageWorker::with_queue_class`], default
//! `batch`) and never `interactive` (P4: a cluster cannot raise a node's
//! participation); a submitter that predates the field gets the worker's
//! class. A hold goes back
//! as a typed refusal carrying the hold reasons, each naming the host, and
//! nothing stays filed or starts: the submitter offers the stage to its other
//! peers and asks this one again after the worker's poll interval, until its
//! peer wait runs out; then the attempt fails naming the holds. An admitted
//! stage keeps its lease, and runs on the GPU devices the lease granted, until
//! it ends.
//!
//! **Cancel and loss.** The submitter keeps the stage's stream open while the
//! stage runs. Cancelling (`blut cancel <job>`, Ctrl-C) writes a cancel
//! message; a submitter that exits closes its connection; one that dies without
//! a word is detected by the QUIC idle timeout. Each ends the worker's watch on
//! the stream, which cancels the stage.
//!
//! **Wire.** One stage (or one hello) per QUIC bi-stream, opened by the
//! submitter: `[STAGE_STREAM_TAG][STAGE_PLANE_VERSION]`, then length-prefixed
//! JSON messages in both directions (`[len:u32-le][json]`). The tag byte
//! cannot collide with a mesh frame (which starts with its protocol version)
//! or the object plane ([`OBJECT_STREAM_TAG`](crate::p2p::objects::OBJECT_STREAM_TAG)).
//!
//! [`DispatchPolicy::remote_class`]: crate::p2p::dispatch::DispatchPolicy::remote_class
//! [`DispatchMatrix`]: crate::p2p::trust::DispatchMatrix
//! [`ExecutionFailureKind::Unavailable`]: crate::framework::execution::ExecutionFailureKind::Unavailable
//! [`MeshObjects`]: crate::p2p::objects::MeshObjects
//! [`StageContext`]: crate::framework::stage::StageContext
//! [`HostAdmission`]: crate::broker::host_admission::HostAdmission

use std::time::Duration;

mod adapter;
mod admission;
mod placement;
mod run;
mod wire;
mod worker;

pub use adapter::MeshExecutionAdapter;
pub(crate) use admission::{WorkerAdmission, WorkerVerdict, granted_gpu_devices, place_context};
pub(crate) use placement::HistoryNodeBook;
pub(crate) use wire::hold_list;
pub use worker::MeshStageWorker;

/// First byte of a stage-plane stream.
pub const STAGE_STREAM_TAG: u8 = 0xB8;

/// Version of the stage-plane message layout.
pub const STAGE_PLANE_VERSION: u8 = 1;

/// Default time an eligible stage waits for a capable peer before the attempt
/// fails as unavailable.
pub const DEFAULT_PEER_WAIT: Duration = Duration::from_secs(60);

/// Largest message on the stage plane (manifests and identities are small;
/// stage data moves on the object plane).
const MAX_STAGE_MESSAGE: usize = 8 * 1024 * 1024;

/// Bound on a hello exchange, and on any single control read.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);

/// How long a peer's hello is trusted before it is asked again.
const HELLO_TTL: Duration = Duration::from_secs(30);

/// How long a peer's advert (profile, caps, speed, load) is trusted before
/// it is asked again (PT-PLACE).
const ADVERT_TTL: Duration = Duration::from_secs(5);

/// The most content ids the adapter remembers a peer holding (locality).
const HOLDS_CAP: usize = 4096;

/// How long a peer that answered "busy" is left alone.
const BUSY_BACKOFF: Duration = Duration::from_secs(1);

/// How long a peer whose host held the stage is left alone when it does not
/// say (#144), and the bounds on what it may ask for.
const HELD_BACKOFF: Duration = Duration::from_secs(1);
const HELD_BACKOFF_MIN: Duration = Duration::from_millis(100);
const HELD_BACKOFF_MAX: Duration = Duration::from_secs(10);

/// How often a waiting stage looks at the mesh again.
const WAIT_POLL: Duration = Duration::from_millis(250);

/// How long a cancelled stage waits for the worker's acknowledgement.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// How long a cancelled stage on a worker gets to stop on its own before it
/// is dropped.
const STAGE_STOP_GRACE: Duration = Duration::from_secs(10);

/// Domain tag of the dispatch signature.
const DISPATCH_DOMAIN: &[u8] = b"blut.mesh.stage-dispatch.v1";

#[cfg(test)]
mod tests;
