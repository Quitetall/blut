// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Speculative and pipeline-prepared state: spill files, scratch dirs,
//! publish guards, and draining/publishing speculative results.

use super::*;

pub(super) static SPECULATION_NONCE: AtomicU64 = AtomicU64::new(0);

/// A private speculative result. Until this value is consumed by
/// `publish_speculative`, every byte and status event remains under the scratch
/// root and is invisible to the canonical job/cache/lineage surfaces.
pub(super) struct SpeculativePrepared {
    pub(super) _scratch: SpeculationScratch,
    pub(super) scratch_stage_dir: PathBuf,
    pub(super) node_id: NodeId,
    pub(super) node_idx: u32,
    pub(super) stage: Arc<dyn StageDyn>,
    pub(super) stage_name: String,
    pub(super) input_hash: ContentHash,
    pub(super) input_content_ids: Vec<ArtifactContentId>,
    pub(super) canon_args: Vec<u8>,
    pub(super) key: InvocationKey,
    pub(super) output: ErasedArtifact,
    pub(super) elapsed: std::time::Duration,
    pub(super) training_io_profile: Option<crate::framework::async_io::TrainingIoProfile>,
    pub(super) buffered_steps: Vec<StageEvent>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct PipelinePreparedPayload {
    pub(super) output: ErasedArtifact,
    pub(super) buffered_steps: Vec<StageEvent>,
}

pub(super) struct BoundedPipelineSpillWriter<W> {
    pub(super) inner: W,
    pub(super) remaining: u64,
}

impl<W: std::io::Write> std::io::Write for BoundedPipelineSpillWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let byte_count = u64::try_from(bytes.len()).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pipeline spill write length cannot be represented",
            )
        })?;
        if byte_count > self.remaining {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pipeline spill exceeds the admitted item bound",
            ));
        }
        let written = self.inner.write(bytes)?;
        self.remaining = self
            .remaining
            .checked_sub(written as u64)
            .expect("writer cannot report more bytes than it received");
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

pub(super) fn write_pipeline_spill<T: serde::Serialize>(
    path: &std::path::Path,
    value: &T,
    max_bytes: u64,
) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut writer = BoundedPipelineSpillWriter {
        inner: std::io::BufWriter::new(file),
        remaining: max_bytes,
    };
    bincode::serialize_into(&mut writer, value).map_err(std::io::Error::other)?;
    std::io::Write::flush(&mut writer)
}

pub(super) fn read_pipeline_spill<T: serde::de::DeserializeOwned>(
    path: &std::path::Path,
    max_bytes: u64,
) -> std::io::Result<T> {
    let file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pipeline spill is {file_len} bytes, above its {max_bytes}-byte admitted bound"
            ),
        ));
    }
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .with_limit(max_bytes)
        .deserialize_from(std::io::BufReader::new(file))
        .map_err(std::io::Error::other)
}

/// Disk-backed private child result. A producer may emit thousands of map
/// items before it returns its authoritative `ListOf`; retaining every child
/// output/status buffer in RAM until that validation point would make the
/// pipeline queue bounded in name only. Each completed child is therefore
/// spilled under its already-private scratch root before the lane slot is
/// returned to the producer.
pub(super) struct SpilledPipelinePrepared {
    pub(super) _scratch: SpeculationScratch,
    pub(super) scratch_stage_dir: PathBuf,
    pub(super) input_path: PathBuf,
    pub(super) payload_path: PathBuf,
    pub(super) node_id: NodeId,
    pub(super) node_idx: u32,
    pub(super) stage: Arc<dyn StageDyn>,
    pub(super) stage_name: String,
    pub(super) input_hash: ContentHash,
    pub(super) input_content_ids: Vec<ArtifactContentId>,
    pub(super) canon_args: Vec<u8>,
    pub(super) key: InvocationKey,
    pub(super) elapsed: std::time::Duration,
    pub(super) training_io_profile: Option<crate::framework::async_io::TrainingIoProfile>,
    pub(super) max_spill_bytes: u64,
}

impl SpilledPipelinePrepared {
    pub(super) fn spill(
        prepared: SpeculativePrepared,
        input: &ErasedArtifact,
        max_spill_bytes: u64,
    ) -> Result<Self, NodeFailure> {
        let SpeculativePrepared {
            _scratch,
            scratch_stage_dir,
            node_id,
            node_idx,
            stage,
            stage_name,
            input_hash,
            input_content_ids,
            canon_args,
            key,
            output,
            elapsed,
            training_io_profile,
            buffered_steps,
        } = prepared;
        let input_path = _scratch.0.join("pipeline-input.bin");
        let payload_path = _scratch.0.join("pipeline-prepared.bin");
        let write = || -> std::io::Result<()> {
            write_pipeline_spill(&input_path, input, max_spill_bytes)?;
            write_pipeline_spill(
                &payload_path,
                &PipelinePreparedPayload {
                    output,
                    buffered_steps,
                },
                max_spill_bytes,
            )
        };
        if let Err(source) = write() {
            let path = _scratch.0.clone();
            if let Err(cleanup_source) = _scratch.cleanup() {
                return Err(NodeFailure::SpeculationCleanup {
                    path,
                    source: cleanup_source,
                });
            }
            return Err(NodeFailure::Other(format!(
                "pipeline private-result spill at {} failed: {source}",
                path.display()
            )));
        }
        Ok(Self {
            _scratch,
            scratch_stage_dir,
            input_path,
            payload_path,
            node_id,
            node_idx,
            stage,
            stage_name,
            input_hash,
            input_content_ids,
            canon_args,
            key,
            elapsed,
            training_io_profile,
            max_spill_bytes,
        })
    }

    pub(super) fn input_matches(
        &self,
        expected: &ErasedArtifact,
        producer: &dyn StageDyn,
        producer_tmp_stage_dir: &std::path::Path,
        producer_final_stage_dir: &std::path::Path,
    ) -> Result<bool, NodeFailure> {
        let actual: ErasedArtifact = read_pipeline_spill(&self.input_path, self.max_spill_bytes)
            .map_err(|source| {
                NodeFailure::Other(format!(
                    "pipeline input spill {} could not be decoded: {source}",
                    self.input_path.display()
                ))
            })?;
        let actual =
            producer.rebase_output_paths(actual, producer_tmp_stage_dir, producer_final_stage_dir);
        Ok(actual.kind == expected.kind
            && actual.schema == expected.schema
            && actual.payload == expected.payload)
    }

    pub(super) fn validate_payload(&self) -> Result<(), NodeFailure> {
        read_pipeline_spill::<PipelinePreparedPayload>(&self.payload_path, self.max_spill_bytes)
            .map(|_| ())
            .map_err(|source| {
                NodeFailure::Other(format!(
                    "pipeline private-result spill {} could not be decoded: {source}",
                    self.payload_path.display()
                ))
            })
    }

    pub(super) fn into_resident(self) -> Result<SpeculativePrepared, NodeFailure> {
        let payload: PipelinePreparedPayload =
            match read_pipeline_spill(&self.payload_path, self.max_spill_bytes) {
                Ok(payload) => payload,
                Err(source) => return self.load_failure(source),
            };
        Ok(SpeculativePrepared {
            _scratch: self._scratch,
            scratch_stage_dir: self.scratch_stage_dir,
            node_id: self.node_id,
            node_idx: self.node_idx,
            stage: self.stage,
            stage_name: self.stage_name,
            input_hash: self.input_hash,
            input_content_ids: self.input_content_ids,
            canon_args: self.canon_args,
            key: self.key,
            output: payload.output,
            elapsed: self.elapsed,
            training_io_profile: self.training_io_profile,
            buffered_steps: payload.buffered_steps,
        })
    }

    pub(super) fn load_failure(
        self,
        source: std::io::Error,
    ) -> Result<SpeculativePrepared, NodeFailure> {
        let path = self._scratch.0.clone();
        let detail = format!(
            "pipeline private-result spill {} could not be loaded: {source}",
            self.payload_path.display()
        );
        if let Err(cleanup_source) = self._scratch.cleanup() {
            return Err(NodeFailure::SpeculationCleanup {
                path,
                source: cleanup_source,
            });
        }
        Err(NodeFailure::Other(detail))
    }

    pub(super) fn discard(self) -> Result<(), NodeFailure> {
        let path = self._scratch.0.clone();
        self._scratch
            .cleanup()
            .map_err(|source| NodeFailure::SpeculationCleanup { path, source })
    }
}

impl SpeculativePrepared {
    pub(super) fn discard(self) -> Result<(), NodeFailure> {
        let path = self._scratch.0.clone();
        self._scratch
            .cleanup()
            .map_err(|source| NodeFailure::SpeculationCleanup { path, source })
    }
}

/// Removes all private work on rejection, failure, cancellation, or plan exit.
pub(super) struct SpeculationScratch(pub(super) PathBuf);

impl SpeculationScratch {
    pub(super) fn reset(&self) -> std::io::Result<()> {
        match std::fs::remove_dir_all(&self.0) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        std::fs::create_dir_all(&self.0)
    }

    pub(super) fn cleanup(&self) -> std::io::Result<()> {
        Self::cleanup_path(&self.0)
    }

    pub(super) fn cleanup_path(path: &std::path::Path) -> std::io::Result<()> {
        #[cfg(test)]
        if path
            .file_name()
            .is_some_and(|name| name == std::ffi::OsStr::new(".blut-test-pipeline-cleanup-failure"))
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "injected pipeline cleanup failure",
            ));
        }
        match std::fs::remove_dir_all(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        if let Some(parent) = path.parent() {
            match std::fs::remove_dir(parent) {
                Ok(()) => {}
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::DirectoryNotEmpty
                    ) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

impl Drop for SpeculationScratch {
    fn drop(&mut self) {
        if let Err(error) = self.cleanup() {
            tracing::error!(
                "executor: failed to remove private speculation scratch {}: {error}",
                self.0.display()
            );
        }
    }
}

/// Removes a renamed stage directory if selected publication unwinds before
/// its canonical cache/status commit is complete.
pub(super) struct SpeculativePublishGuard {
    pub(super) final_stage_dir: PathBuf,
    pub(super) committed: bool,
    pub(super) rollback_failure: Arc<std::sync::Mutex<Option<std::io::Error>>>,
}

/// Removes a pipeline-selected cache entry when cancellation, deadline, panic,
/// or another publication failure wins before the lifecycle commit. Pipeline
/// launch is disabled for force-recompute and shared cache tiers, and its exact
/// key was probed cold, so this guard never removes a pre-existing entry.
pub(super) struct PipelineCachePublishGuard {
    pub(super) cache: Arc<CacheHandle>,
    pub(super) key: InvocationKey,
    pub(super) committed: bool,
    pub(super) rollback_failure: Arc<std::sync::Mutex<Option<std::io::Error>>>,
}

impl PipelineCachePublishGuard {
    pub(super) fn new(
        cache: Arc<CacheHandle>,
        key: InvocationKey,
        rollback_failure: Arc<std::sync::Mutex<Option<std::io::Error>>>,
    ) -> Self {
        Self {
            cache,
            key,
            committed: false,
            rollback_failure,
        }
    }

    pub(super) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for PipelineCachePublishGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let removal = self.cache.remove_invocation(self.key).map(|_| ());
        if let Err(error) = removal {
            *self
                .rollback_failure
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
        }
    }
}

impl SpeculativePublishGuard {
    pub(super) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for SpeculativePublishGuard {
    fn drop(&mut self) {
        if !self.committed
            && let Err(error) = std::fs::remove_dir_all(&self.final_stage_dir)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::error!(
                "executor: failed to roll back speculative publication {}: {error}",
                self.final_stage_dir.display()
            );
            let mut failure = self
                .rollback_failure
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if failure.is_none() {
                *failure = Some(error);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpeculationDisposition {
    Pending,
    Selected,
    Rejected,
    Superseded,
}

pub(super) enum SpeculationState {
    Eligible,
    Running {
        cancel: CancellationToken,
        disposition: SpeculationDisposition,
    },
    Prepared(Box<SpeculativePrepared>),
    Declined,
    Rejected,
}

pub(super) enum SchedulerTaskResult {
    Ordinary(Result<Vec<NodeOutcome>, NodeFailure>),
    Pipeline(Result<PipelineRunResult, NodeFailure>),
    Speculative {
        target: NodeId,
        key: InvocationKey,
        result: Result<Box<SpeculativePrepared>, NodeFailure>,
    },
}

/// Pipeline work occupies two scheduler slots (producer + one private
/// consumer) even though it returns through one `JoinSet` task. The extra
/// weighted slot is released on success, error, panic, cancellation, or task
/// abort, preventing the coordinator from oversubscribing `max_in_flight`.
pub(super) struct PipelineInFlightExtra(pub(super) Arc<std::sync::atomic::AtomicUsize>);

impl PipelineInFlightExtra {
    pub(super) fn reserve(counter: Arc<std::sync::atomic::AtomicUsize>) -> Self {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for PipelineInFlightExtra {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(super) struct PipelineChildSpec {
    pub(super) node: crate::framework::plan::PlanNode,
    pub(super) node_idx: u32,
    pub(super) input_logical: ContentHash,
    pub(super) key: InvocationKey,
}

pub(super) struct PipelineRunResult {
    /// Keep the exact combined parent-plus-child envelope held through spill
    /// validation and selected publication, not only while stage futures run.
    pub(super) _admission: Arc<AdmissionLease>,
    pub(super) parent: NodeOutcome,
    pub(super) elements: Vec<ErasedArtifact>,
    pub(super) children: Vec<PipelineChildSpec>,
    pub(super) profiles: Vec<(NodeId, ResolvedTrainingIoNode)>,
    pub(super) prepared: Option<Vec<SpilledPipelinePrepared>>,
    pub(super) spawn_capacity: usize,
}

pub(super) struct PipelineLaunch {
    pub(super) receiver:
        tokio::sync::mpsc::UnboundedReceiver<crate::framework::stage::PipelineEmission>,
    pub(super) admission: Arc<AdmissionLease>,
    pub(super) manifest: crate::framework::stage::PipelineManifest,
    pub(super) predicted_parent_logical: ContentHash,
    pub(super) children: Vec<PipelineChildSpec>,
    pub(super) profiles: Vec<(NodeId, ResolvedTrainingIoNode)>,
    pub(super) producer_stage: Arc<dyn StageDyn>,
    pub(super) producer_tmp_stage_dir: PathBuf,
    pub(super) producer_final_stage_dir: PathBuf,
    pub(super) spawn_capacity: usize,
    pub(super) max_item_bytes: u64,
}

/// Drain the private lossy status stream without turning a lag notification
/// into silent truncation. The replay reserves canonical broadcast slots for
/// Begin, one exact Gap marker, and End so this synchronous burst cannot itself
/// overwrite retained steps before the status writer gets polled.
pub(super) fn drain_speculative_steps(
    rx: &mut broadcast::Receiver<StageEvent>,
    pre_step_lifecycle_count: usize,
) -> Vec<StageEvent> {
    let mut steps = VecDeque::new();
    let mut dropped_steps = 0u64;
    let mut remaining_pre_step_lifecycle = pre_step_lifecycle_count as u64;
    loop {
        match rx.try_recv() {
            Ok(event @ StageEvent::StageStep { .. }) => steps.push_back(event),
            Ok(_) => {
                remaining_pre_step_lifecycle = remaining_pre_step_lifecycle.saturating_sub(1);
            }
            Err(broadcast::error::TryRecvError::Lagged(dropped)) => {
                let lifecycle = dropped.min(remaining_pre_step_lifecycle);
                remaining_pre_step_lifecycle -= lifecycle;
                dropped_steps = dropped_steps.saturating_add(dropped - lifecycle);
            }
            Err(broadcast::error::TryRecvError::Empty | broadcast::error::TryRecvError::Closed) => {
                break;
            }
        }
    }

    // Canonical replay emits every pre-step lifecycle record plus StageEnd.
    let lifecycle_replay_count = pre_step_lifecycle_count.saturating_add(1);
    let max_without_gap = DEFAULT_BROADCAST_CAPACITY.saturating_sub(lifecycle_replay_count);
    let needs_gap = dropped_steps > 0 || steps.len() > max_without_gap;
    let max_steps = if needs_gap {
        DEFAULT_BROADCAST_CAPACITY.saturating_sub(lifecycle_replay_count.saturating_add(1))
    } else {
        max_without_gap
    };
    while steps.len() > max_steps {
        steps.pop_front();
        dropped_steps = dropped_steps.saturating_add(1);
    }

    let mut buffered = Vec::with_capacity(steps.len() + usize::from(dropped_steps > 0));
    if dropped_steps > 0 {
        buffered.push(StageEvent::StepGap {
            dropped: dropped_steps,
        });
    }
    buffered.extend(steps);
    buffered
}

pub(super) fn discard_speculation_result(
    result: Result<Box<SpeculativePrepared>, NodeFailure>,
) -> Result<(), NodeFailure> {
    match result {
        Ok(prepared) => prepared.discard(),
        Err(failure @ NodeFailure::SpeculationCleanup { .. }) => Err(failure),
        Err(_) => Ok(()),
    }
}

/// Explicitly close every retained private result before any terminal return.
/// Drop remains a last-resort diagnostic guard, but a plan outcome may not hide
/// undeletable speculative residue behind best-effort destruction.
pub(super) fn discard_retained_speculation(
    speculation: &mut HashMap<NodeId, SpeculationState>,
    speculative_keys: &mut HashMap<InvocationKey, NodeId>,
) -> Result<(), NodeFailure> {
    let mut first_failure = None;
    for (_, state) in std::mem::take(speculation) {
        match state {
            SpeculationState::Prepared(prepared) => {
                if let Err(failure) = prepared.discard()
                    && first_failure.is_none()
                {
                    first_failure = Some(failure);
                }
            }
            SpeculationState::Running { cancel, .. } => cancel.cancel(),
            SpeculationState::Eligible
            | SpeculationState::Declined
            | SpeculationState::Rejected => {}
        }
    }
    speculative_keys.clear();
    first_failure.map_or(Ok(()), Err)
}

/// Commit a selected private result through the same canonical FW-2 ordering as
/// an ordinary miss: begin, same-filesystem rename, path rebase, sidecar, cache
/// proof, buffered steps, end, then scheduler visibility.
pub(super) fn publish_speculative(
    prepared: SpeculativePrepared,
    env: &NodeEnv,
    deadline: Option<Instant>,
    plan_started: Instant,
    rollback_cache_on_stop: bool,
) -> Result<NodeOutcome, NodeFailure> {
    if let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel) {
        return Err(NodeFailure::Plan(error));
    }
    let idx = prepared.node_idx;
    let stage_name = prepared.stage_name.clone();
    let final_stage_dir = env
        .job_dir
        .join("stages")
        .join(format!("{idx}-{stage_name}"));
    let rollback_failure = Arc::new(std::sync::Mutex::new(None));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        publish_speculative_inner(
            prepared,
            env,
            deadline,
            plan_started,
            rollback_cache_on_stop,
            rollback_failure.clone(),
        )
    }));
    let rollback_failure = rollback_failure
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(source) = rollback_failure {
        let cause = match &caught {
            Err(_) => format!("speculative publication panicked for node {idx} ({stage_name})"),
            Ok(Err(_)) => {
                format!("speculative publication failed for node {idx} ({stage_name})")
            }
            Ok(Ok(_)) => {
                format!("speculative publication rollback fired for node {idx} ({stage_name})")
            }
        };
        return Err(NodeFailure::SpeculationRollback {
            path: final_stage_dir,
            source,
            cause,
        });
    }
    match caught {
        Ok(result) => result,
        Err(_) => Err(NodeFailure::Other(format!(
            "speculative publication panicked for node {idx} ({stage_name})"
        ))),
    }
}

pub(super) fn publish_speculative_inner(
    prepared: SpeculativePrepared,
    env: &NodeEnv,
    deadline: Option<Instant>,
    plan_started: Instant,
    rollback_cache_on_stop: bool,
    rollback_failure: Arc<std::sync::Mutex<Option<std::io::Error>>>,
) -> Result<NodeOutcome, NodeFailure> {
    let idx = prepared.node_idx;
    let stage_name = prepared.stage_name.clone();
    let stages_root = env.job_dir.join("stages");
    let final_stage_dir = stages_root.join(format!("{idx}-{stage_name}"));
    if let Err(source) = std::fs::create_dir_all(&stages_root) {
        return Err(NodeFailure::Stage {
            idx,
            stage: stage_name,
            source: StageError::Io {
                path: stages_root,
                source,
            },
        });
    }
    let _ = std::fs::remove_dir_all(&final_stage_dir);
    if let Err(source) = std::fs::rename(&prepared.scratch_stage_dir, &final_stage_dir) {
        return Err(NodeFailure::Stage {
            idx,
            stage: stage_name,
            source: StageError::Io {
                path: final_stage_dir,
                source,
            },
        });
    }
    let publish_guard = SpeculativePublishGuard {
        final_stage_dir: final_stage_dir.clone(),
        committed: false,
        rollback_failure: rollback_failure.clone(),
    };
    // The private run wrote a proof for its disposable scratch cache. Never let
    // that path survive selection if the canonical insert below degrades.
    let _ = std::fs::remove_file(final_stage_dir.join("cache-proof.json"));

    let output = prepared.stage.rebase_output_paths(
        prepared.output.clone(),
        &prepared.scratch_stage_dir,
        &final_stage_dir,
    );
    let output_hash = prepared
        .stage
        .output_content_hash(&output)
        .unwrap_or_else(|| content_hash_from_erased(&output));
    // Speculation and the pipeline lane take deterministic stages only
    // (`dag_opt`), whose logical hash is their output's content address, so
    // no seed enters it.
    let logical = compute_logical_output_hash(
        prepared.stage.as_ref(),
        &output,
        prepared.stage.deterministic(),
        &prepared.stage_name,
        prepared.stage.schema(),
        prepared.input_hash,
        &prepared.canon_args,
        None,
    );
    let (content_id, stored) = match capture(
        prepared.stage.as_ref(),
        output.clone(),
        &final_stage_dir,
        ArtifactRole::Output,
        None,
    ) {
        Ok(stored) => (stored.manifest.content_id, Some(stored)),
        // Declared by the artifact type (`ALLOW_EXTERNAL_PATHS`): debug, as above.
        Err(error @ ArtifactStoreError::NonPortable(_)) => {
            tracing::debug!(
                "executor: speculative output for stage '{stage_name}' is not portable and will not be cached: {error}"
            );
            (
                unpersisted_content_id(
                    prepared.stage.as_ref(),
                    &output,
                    ArtifactRole::Output,
                    output_hash,
                ),
                None,
            )
        }
        Err(error) => {
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name.clone(),
                source: StageError::Io {
                    path: final_stage_dir.clone(),
                    source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
                },
            });
        }
    };
    if let Some(stored) = &stored {
        debug_assert_eq!(stored.manifest.logical_hash, output_hash);
    }
    if let Err(source) = prepared._scratch.cleanup() {
        return Err(NodeFailure::SpeculationCleanup {
            path: prepared._scratch.0.clone(),
            source,
        });
    }
    // Path rebasing and content hashing are cookbook/plugin code and can be
    // arbitrarily expensive. If a deadline or external cancellation arrived
    // while they ran, the still-armed publication guard removes the renamed
    // directory before any cache entry or lifecycle event becomes visible.
    if let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel) {
        return Err(NodeFailure::Plan(error));
    }
    let persisted = stored.is_some();
    let mut metadata = ArtifactMetadata::new(output.kind.clone(), output.schema, content_id)
        .with_logical_hash(output_hash)
        .with_extra("persisted", serde_json::Value::Bool(persisted))
        .with_stage(prepared.stage_name.clone());
    if let Some(stored) = &stored {
        metadata = metadata.with_files(super::run_node::file_digests(&stored.manifest));
    }
    if let Err(error) = metadata.write_to(&final_stage_dir.join("output.metadata.json")) {
        tracing::warn!(
            "executor: speculative sidecar write for stage '{}' failed: {error}",
            prepared.stage_name
        );
    }
    // Metadata remains inside the guarded stage directory. Recheck immediately
    // before the first separately-visible cache write, then keep a second guard
    // for the pipeline lane until lifecycle publication commits.
    if let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel) {
        return Err(NodeFailure::Plan(error));
    }
    let mut pipeline_cache_guard = None;
    let mut optional_cache_body = None;
    if let Some(stored) = stored {
        match env.cache.insert_optional_local(prepared.key, stored) {
            Ok(body) => {
                optional_cache_body = Some(body);
                if rollback_cache_on_stop {
                    pipeline_cache_guard = Some(PipelineCachePublishGuard::new(
                        env.cache.clone(),
                        prepared.key,
                        rollback_failure,
                    ));
                }
                if rollback_cache_on_stop
                    && let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel)
                {
                    return Err(NodeFailure::Plan(error));
                }
                let proof = crate::framework::cache::CacheProof {
                    key: prepared.key,
                    entry_path: env.cache.entry_path_for_write(prepared.key),
                };
                if let Err(error) = proof.write_to(&final_stage_dir.join("cache-proof.json")) {
                    tracing::warn!(
                        "executor: speculative cache proof for stage '{}' failed: {error}",
                        prepared.stage_name
                    );
                }
            }
            Err(error) => tracing::warn!(
                "executor: speculative cache insert for stage '{}' failed: {error}; continuing",
                prepared.stage_name
            ),
        }
    }
    // Pipeline keys are cold, private reservations, so their cache write stays
    // rollback-capable until lifecycle publication. Ordinary speculation can
    // race another process or shared writer for the same cache path; once its
    // local insert succeeds, that insert is its publication linearization point
    // and cancellation loses rather than leaving a cache entry whose guarded
    // stage directory is removed. If the insert failed, no separate cache state
    // exists and the ordinary lane may still stop safely here.
    if (rollback_cache_on_stop || optional_cache_body.is_none())
        && let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel)
    {
        return Err(NodeFailure::Plan(error));
    }
    // Publish lifecycle only after every stage/plugin hook and canonical
    // filesystem/cache operation that can unwind has completed. The rollback
    // guard removes the renamed directory on any earlier panic/error, so a
    // failed publication cannot strand an orphan StageBegin.
    if let Some(profile) = prepared.training_io_profile.clone() {
        env.status.emit(StageEvent::StageIoConfigured {
            node_idx: idx,
            stage_name: stage_name.clone(),
            profile,
        });
    }
    env.status.emit(StageEvent::StageBegin {
        node_idx: idx,
        stage_name: stage_name.clone(),
        input_hash: prepared.input_hash,
        input_content_ids: prepared.input_content_ids.clone(),
    });
    for event in prepared.buffered_steps.iter().cloned() {
        env.status.emit(event);
    }
    env.status.emit(StageEvent::StageEnd {
        node_idx: idx,
        stage_name: prepared.stage_name.clone(),
        content_id: Some(content_id),
        legacy_output_hash: None,
        elapsed: prepared.elapsed,
    });
    if let Some(cache_guard) = pipeline_cache_guard {
        cache_guard.commit();
    }
    publish_guard.commit();
    // Remote object-store replication is optional acceleration, not part of
    // the local canonical commit. Run it only after the stage directory, cache
    // entry, and lifecycle batch are committed; plugin panics stay contained.
    if let Some(write) = optional_cache_body {
        env.cache.replicate_optional(&write);
    }
    Ok(NodeOutcome {
        node_id: prepared.node_id,
        output,
        in_process_output: None,
        content_id,
        logical,
        cache_hit: false,
        key: prepared.key,
    })
}
