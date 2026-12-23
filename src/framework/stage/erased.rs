// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Type-erased stages: `StageDyn`, the blanket `impl<S: Stage> StageDyn`
//! and the typed helpers it dispatches through.

use super::*;

/// A backend-agnostic constructor for a type-erased stage (Phase G /
/// C3). A cookbook exposes a static `&[(name, ErasedStageCtor)]` via
/// [`Cookbook::stages_erased`](crate::framework::cookbook::Cookbook::stages_erased);
/// a declarative `.toml` recipe resolves a stage NAME to one of these and
/// builds an erased plan ([`CompiledPlan::from_erased_chain`](crate::framework::plan::CompiledPlan::from_erased_chain)),
/// RUNTIME-kind-checking the chain. The cookbook that owns the ctor also
/// owns the stage type + its `Compatible<Backend>` witness, so the
/// erasure is sound even though the fn pointer carries no backend.
///
/// CONTRACT: a ctor MUST be safe to call concurrently and MUST return an
/// INDEPENDENT instance each call (no captured/shared mutable state) — BLUT
/// stages are zero-sized markers (`Arc::new(MyStage)`), which trivially
/// satisfies this; a stage that ever needs shared state should carry it via
/// `StageContext`, not the constructor.
pub type ErasedStageCtor = fn() -> std::sync::Arc<dyn StageDyn>;

/// Object-safe shadow. Implemented automatically for every
/// `Stage` via the blanket impl below. Users never write this.
#[async_trait]
pub trait StageDyn: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn schema(&self) -> u32;
    fn deterministic(&self) -> bool;
    /// Erased mirror of [`Stage::EXECUTION_BOUNDARY`]. Manual `StageDyn`
    /// implementations remain opaque unless they explicitly classify it.
    fn execution_boundary(&self) -> StageExecutionBoundary {
        StageExecutionBoundary::Opaque
    }
    /// Erased mirror of [`Stage::SPECULATION_SAFE`]. Manual `StageDyn`
    /// implementations remain ineligible unless they explicitly opt in.
    fn speculation_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::PIPELINE_OUTPUT_SAFE`]. Manual `StageDyn`
    /// implementations remain ineligible unless they explicitly opt in.
    fn pipeline_output_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::PIPELINE_INPUT_SAFE`].
    fn pipeline_input_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::pipeline_manifest`]. The blanket
    /// implementation decodes both typed inputs before asking the producer;
    /// manual implementations conservatively decline by default.
    fn pipeline_manifest_erased(
        &self,
        _input: &ErasedArtifact,
        _args: &serde_json::Value,
    ) -> Result<Option<PipelineManifest>, StageError> {
        Ok(None)
    }
    fn resources(&self) -> &'static [Resource];
    fn memory_gib(&self) -> u32;
    /// Args-aware RAM reservation. Defaults to the const `memory_gib()`; a
    /// DDP stage overrides it to scale ×nproc (each rank is a full process).
    /// The executor reserves THIS against the box-fit budget.
    fn memory_gib_for(&self, _args: &serde_json::Value) -> u32 {
        self.memory_gib()
    }
    /// Erased mirror of [`Stage::training_io_sync_base_bytes`]. Manual
    /// implementations retain the historical whole-GiB base by default.
    fn training_io_sync_base_bytes(
        &self,
        args: &serde_json::Value,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> u64 {
        u64::from(self.memory_gib_for(args)) * crate::broker::footprint::GIB
    }
    /// Erased mirror of [`Stage::training_io_candidates`]. Manual `StageDyn`
    /// implementations remain legacy/no-profile by default.
    fn training_io_candidates(
        &self,
        _args: &serde_json::Value,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        Vec::new()
    }
    /// CPU cores held while running (`Stage::CPU_CORES`). Defaulted 1 so
    /// manual `StageDyn` impls keep the old semantics; the blanket impl
    /// forwards the const.
    fn cpu_cores(&self) -> u32 {
        1
    }
    /// Whether this stage is advisory (ADR 0156 · `Stage::ADVISORY`). Defaulted
    /// `false` so manual `StageDyn` impls keep the fatal semantics; the blanket
    /// impl below forwards `S::ADVISORY`.
    fn is_advisory(&self) -> bool {
        false
    }
    /// How many `Resource::Gpu` permits this stage holds while running. Default
    /// 1 (a single-GPU stage). A DDP stage returns `nproc_per_node` so it holds
    /// every GPU it uses — the executor's GPU pool is sized to the device count,
    /// so a DDP job blocks any single-GPU cell from co-scheduling onto a device
    /// it owns. Args-aware (nproc comes from the recipe args).
    fn gpu_permits(&self, _args: &serde_json::Value) -> u32 {
        1
    }
    /// Erased mirror of [`Stage::gpu_request`] (ADR 0087). Default derives a
    /// whole-device exclusive ask from [`gpu_permits`](Self::gpu_permits).
    fn gpu_request(&self, args: &serde_json::Value) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: self.gpu_permits(args),
            min_vram_mib: 0,
            exclusive: true,
        }
    }
    /// Erased mirror of [`Stage::resource_envelope`] (ADR 0133). Default
    /// composes from the erased legacy declarations.
    fn resource_envelope(
        &self,
        args: &serde_json::Value,
    ) -> blut_types::envelope::ResourceEnvelope {
        blut_types::envelope::ResourceEnvelope::from_parts(
            self.memory_gib_for(args),
            self.gpu_request(args),
        )
    }
    fn input_kind(&self) -> &'static str;
    fn output_kind(&self) -> &'static str;
    /// Schema of the typed input artifact. Kept separate from the stage schema:
    /// artifact persistence validates the handle contract, not the stage code
    /// version used by invocation caching.
    fn input_schema(&self) -> u32 {
        self.schema()
    }
    /// Schema of the typed output artifact. See [`StageDyn::input_schema`].
    fn output_schema(&self) -> u32 {
        self.schema()
    }
    /// If this stage's output is a `list` (`ListOf<E>`), the element `KIND`;
    /// `None` otherwise. Used by a typed runtime `map_output` fan-out to
    /// kind-check the template's root against the element type (ADR 0078).
    /// Defaulted `None` so manual `StageDyn` impls need not opt in.
    fn output_element_kind(&self) -> Option<&'static str> {
        None
    }
    /// Whether the selected input/output type is fully carried in its erased
    /// payload rather than producer-owned files.
    fn input_inline(&self) -> bool {
        false
    }
    fn output_inline(&self) -> bool {
        false
    }
    /// Whether the selected input/output artifact type explicitly permits
    /// externally owned absolute locators.
    fn input_allows_external_paths(&self) -> bool {
        false
    }
    fn output_allows_external_paths(&self) -> bool {
        false
    }
    /// Whether the artifact's logical hash is portable and can be independently
    /// re-derived from restored bytes. `false` preserves large-artifact stat
    /// fingerprints while the store validates those bytes through `ArtifactContentId`.
    fn input_hashes_contents(&self) -> bool {
        true
    }
    fn output_hashes_contents(&self) -> bool {
        true
    }
    /// Canonical typed payload used only when an artifact has no persisted
    /// backing files. Absolute path hints are normalized so in-memory identity
    /// is host-independent.
    fn input_portable_identity(&self, _art: &ErasedArtifact) -> Option<Vec<u8>> {
        None
    }
    fn output_portable_identity(&self, _art: &ErasedArtifact) -> Option<Vec<u8>> {
        None
    }
    fn args_schema(&self) -> serde_json::Value;
    /// Validate `args` when a plan is BUILT from erased stages (a `.toml`,
    /// `.json` or `.star` recipe, `plan check`), so a bad argument to the
    /// fifth stage is reported before the first four run rather than after.
    /// Applies the recipe-args preflight (unknown keys, missing required
    /// fields, scalar types) and the exact decode the executor performs.
    fn check_args(&self, _args: &serde_json::Value) -> Result<(), StageError> {
        Ok(())
    }
    fn retry(&self) -> crate::framework::retry::RetryPolicy;
    fn timeout(&self) -> crate::framework::retry::StageTimeout;

    /// Stable content address of an erased output produced by THIS
    /// stage. Deserializes the erased payload back to the typed
    /// `Output` and calls the artifact's designed `content_hash()`
    /// (FW-1). That hash addresses the on-disk *content* — never the
    /// machine-specific absolute `path` / metadata embedded in the
    /// bincode handle — so byte-identical content at two different
    /// job dirs or machines yields the same downstream cache key
    /// (`--shared-cache` hits across relocation / machines).
    ///
    /// Returns `None` only if the erased payload doesn't decode as
    /// this stage's `Output` (a contract violation the executor
    /// falls back from gracefully, see executor seam).
    fn output_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash>;

    /// Stable content address recorded by this stage's typed input artifact.
    /// The artifact store uses this value as the manifest identity, then
    /// independently recomputes it from consumer-local bytes during restore.
    fn input_content_hash(&self, _art: &ErasedArtifact) -> Option<ContentHash> {
        None
    }

    /// Re-root any absolute paths the typed `Output` embedded under
    /// `from` so they instead live under `to`, returning the rebased
    /// erased artifact (FW-2). Used by the executor after it
    /// atomically promotes a stage's `.tmp-<key>` working directory
    /// to the final `stage_dir`: the stage baked tmp-rooted paths
    /// into its handle, and this re-points them at the final
    /// location so downstream stages read the promoted files.
    ///
    /// Generic + central: works for every artifact without
    /// per-artifact code by rebasing path-shaped strings on the
    /// JSON projection of the typed output. On any decode/encode
    /// failure it returns the input unchanged (the promote still
    /// happened; only the embedded path hint would be stale).
    fn rebase_output_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> ErasedArtifact;

    async fn run_erased(
        &self,
        ctx: &StageContext,
        input: ErasedArtifact,
        args: serde_json::Value,
    ) -> Result<ErasedArtifact, StageError>;

    /// Whether this stage can consume/produce the executor's direct typed
    /// handoff. Default false preserves hand-written `StageDyn` implementors;
    /// the blanket `impl<S: Stage>` enables it for every normal cookbook stage.
    #[doc(hidden)]
    fn supports_in_process_handoff(&self) -> bool {
        false
    }

    /// Fused-stage counterpart to [`StageDyn::run_erased`]. `erased_input`
    /// remains available for retry/fallback; `in_process_input` avoids decoding
    /// the preceding stage's bincode envelope on the successful fast path.
    #[doc(hidden)]
    async fn run_in_process(
        &self,
        _ctx: &StageContext,
        _erased_input: ErasedArtifact,
        _in_process_input: Option<InProcessArtifact>,
        _args: serde_json::Value,
    ) -> Result<(ErasedArtifact, InProcessArtifact), StageError> {
        Err(StageError::BadInput(format!(
            "stage '{}' does not support in-process fusion",
            self.name()
        )))
    }

    /// Finish FW-2 promotion without decoding the just-produced bincode
    /// envelope. Returns the rebased erased handle, the typed value for the
    /// next fused stage, and its content hash. `None` falls back safely to the
    /// established erased promotion path.
    #[doc(hidden)]
    fn promote_in_process_output(
        &self,
        _in_process: InProcessArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<(ErasedArtifact, InProcessArtifact, ContentHash)> {
        None
    }

    /// Erased [`Stage::preflight`]: deserialize `args` → typed, run the stage's
    /// submit-time validation. An args-deserialize failure IS a preflight
    /// failure (the recipe handed the stage args it can't parse).
    async fn preflight_erased(&self, args: &serde_json::Value) -> Result<(), StageError>;

    /// Erased [`Stage::resume_handle`]. A bad-args deserialize ⇒ `None` (can't
    /// determine a resume point) — never blocks; the run starts fresh.
    fn resume_handle_erased(
        &self,
        ctx: &StageContext,
        args: &serde_json::Value,
    ) -> Option<crate::framework::resume::ResumeToken>;

    /// Erased [`Stage::checkpoint_slot`]. A bad-args deserialize is `false`.
    /// Defaults to `false` so hand-written `StageDyn` implementors keep
    /// compiling and get no slot.
    fn checkpoint_slot_erased(&self, _args: &serde_json::Value) -> bool {
        false
    }

    /// Erased [`Stage::preemptible`]. A bad-args deserialize is `false`.
    /// Defaults to `false` so hand-written `StageDyn` implementors keep
    /// compiling and are never preempted.
    fn preemptible_erased(&self, _args: &serde_json::Value) -> bool {
        false
    }

    /// Erased [`Stage::drains`]. A bad-args deserialize is `false`.
    fn drains_erased(&self, _args: &serde_json::Value) -> bool {
        false
    }

    /// Erased [`Stage::semantics`]. Undecodable args give the legacy
    /// semantics of [`deterministic`](Self::deterministic).
    fn semantics_erased(&self, _args: &serde_json::Value) -> blut_types::semantics::StageSemantics {
        blut_types::semantics::StageSemantics::legacy(self.deterministic())
    }

    /// Erased [`Stage::node_label`]. Undecodable args give `None`.
    fn node_label_erased(&self, _args: &serde_json::Value) -> Option<String> {
        None
    }

    /// Erased [`Stage::RESOLVES_CACHE_EXTRAS`].
    fn resolves_cache_extras(&self) -> bool {
        false
    }

    /// Erased [`Stage::cache_extras`]. Undecodable args give no extras.
    fn cache_extras_erased(
        &self,
        _args: &serde_json::Value,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        crate::framework::invocation_identity::NodeCacheExtras::default()
    }

    /// Erased [`Stage::cacheable`]. Undecodable args give `true`.
    fn cacheable_erased(&self, _args: &serde_json::Value) -> bool {
        true
    }

    /// Erased [`Stage::restore_on_hit`]. Undecodable args give `Ok(())`.
    fn restore_on_hit_erased(
        &self,
        _args: &serde_json::Value,
        _artifact: &ErasedArtifact,
        _stage_dir: &std::path::Path,
    ) -> Result<(), StageError> {
        Ok(())
    }

    /// Erased [`Stage::placement`]. Args that do not deserialize are
    /// [`StagePlacement::LocalOnly`]. Defaults to `LocalOnly` so hand-written
    /// `StageDyn` implementors keep compiling and never leave the machine.
    fn placement_erased(&self, _args: &serde_json::Value) -> StagePlacement {
        StagePlacement::LocalOnly
    }

    /// Erased [`Stage::divergence_check`] (the step payload is already erased).
    fn divergence_check(&self, step: &serde_json::Value) -> bool;

    /// Erased [`Stage::code_fingerprint`] — the script/code hash folded into the
    /// cache key (S4).
    fn code_fingerprint(&self) -> Option<Vec<u8>>;

    // ── P2P data-plane (artifact bundle transfer) ─────────────────────────
    // These mirror `output_content_hash` / `rebase_output_paths` but for the
    // INPUT side, so a peer can ship/rebase/verify the artifact it was handed.
    // Keyed on `S::Input`/`S::Output` via monomorphization — the dispatched
    // stage (resolved by name through the Catalog) fixes the concrete type on
    // both ends, so no per-artifact KIND registry is needed.

    /// Absolute paths embedded in this stage's INPUT artifact that are `root`
    /// or a descendant of it (decode `S::Input` → JSON → collect path-shaped
    /// strings that exist on disk under `root`). `None` = the erased artifact
    /// didn't decode as `S::Input`. Used by `bundle()` to find the backing
    /// files to ship. The producer writes only under its own stage_dir, so
    /// `root` = the producing stage_dir bounds the shipped subtree.
    ///
    /// Defaults to `None` so the trait stays extensible; the blanket
    /// `impl<S: Stage>` supplies the real type-aware logic for every in-tree
    /// stage. (These P2P methods are intentionally defaulted — unlike the
    /// older required methods — so the trait surface can grow without
    /// touching hypothetical hand-written implementors.)
    fn input_backing_under(
        &self,
        _art: &ErasedArtifact,
        _root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// As `input_backing_under` but for the stage's OUTPUT artifact (the peer
    /// ships its result back the same way).
    fn output_backing_under(
        &self,
        _art: &ErasedArtifact,
        _root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// Whether the typed input handle still contains any absolute path strings.
    /// The artifact store uses this to distinguish genuinely inline values from
    /// path-bearing artifacts whose backing bytes escaped the declared root.
    fn input_contains_absolute_paths(&self, _art: &ErasedArtifact) -> Option<bool> {
        None
    }

    /// Output-role counterpart of [`StageDyn::input_contains_absolute_paths`].
    fn output_contains_absolute_paths(&self, _art: &ErasedArtifact) -> Option<bool> {
        None
    }

    /// Primary locator declared by the typed input artifact. Artifact storage
    /// uses this only to distinguish pathless inline-style sentinels from an
    /// unresolved relative backing.
    fn input_primary_path(&self, _art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        None
    }

    /// Output-role counterpart of [`StageDyn::input_primary_path`].
    fn output_primary_path(&self, _art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        None
    }

    /// Mirror of `rebase_output_paths` but decodes as `S::Input`, and returns
    /// `None` on ANY decode/encode failure. The P2P import path treats a
    /// failed rebase as a HARD error (never run a stage whose input paths
    /// weren't provably re-pointed at peer-local files) — unlike the
    /// local-promote `rebase_output_paths`, which swallows failure because the
    /// promote already happened.
    fn rebase_input_paths(
        &self,
        _art: ErasedArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        None
    }

    /// Hard-error counterpart of [`StageDyn::rebase_output_paths`] for artifact
    /// restore. Local promotion keeps the historical tolerant method; importing
    /// untrusted or cached bytes must prove every output path was rewritten.
    fn rebase_output_paths_checked(
        &self,
        _art: ErasedArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        None
    }

    /// Re-walk the on-disk bytes of this stage's INPUT artifact and return its
    /// content address (`Artifact::recompute_content_hash`), NOT the cached
    /// field. `None` = didn't decode as `S::Input`. The P2P import path asserts
    /// this equals the coordinator-signed `input_hash` after transfer.
    fn recompute_input_hash(&self, _art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        None
    }

    /// As `recompute_input_hash` but for the OUTPUT artifact (coordinator-side
    /// verification of a peer's returned result against `expected_output_hash`).
    fn recompute_output_hash(&self, _art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        None
    }
}

pub(super) fn decode_stage_input<S: Stage>(input: ErasedArtifact) -> Result<S::Input, StageError> {
    input.into_typed::<S::Input>().map_err(|error| match error {
        ErasedDecodeError::Kind { expected, got } => StageError::KindMismatch {
            stage: S::NAME,
            expected,
            got,
        },
        ErasedDecodeError::Schema { expected, got } => StageError::BadInput(format!(
            "input schema for stage '{}' expected v{expected}, got v{got}",
            S::NAME
        )),
        ErasedDecodeError::Arity { expected, got } => StageError::BadInput(format!(
            "merge input for stage '{}' expected {expected} tuple children, got {got}",
            S::NAME
        )),
        ErasedDecodeError::Deserialize(source) => StageError::InputDeserialize {
            stage: S::NAME,
            source,
        },
    })
}

pub(super) fn decode_stage_args<S: Stage>(args: serde_json::Value) -> Result<S::Args, StageError> {
    // An erased node with no `args` carries JSON `null`, which an all-defaults
    // struct does not accept (it wants `{}`), while a unit `Args` wants `null`
    // and not `{}`. Try the other empty form before failing, as recipe args
    // already do, so omitting `args` works for either kind of stage.
    let alternate = match &args {
        serde_json::Value::Null => Some(serde_json::json!({})),
        serde_json::Value::Object(map) if map.is_empty() => Some(serde_json::Value::Null),
        _ => None,
    };
    serde_json::from_value(args)
        .or_else(|error| match alternate {
            Some(other) => serde_json::from_value(other).map_err(|_| error),
            None => Err(error),
        })
        .map_err(|source| StageError::ArgsDeserialize {
            stage: S::NAME,
            source,
        })
}

pub(super) fn encode_stage_output<S: Stage>(
    output: &S::Output,
) -> Result<ErasedArtifact, StageError> {
    ErasedArtifact::from_typed(output).map_err(|error| match error {
        ErasedEncodeError::Serialize(source) => StageError::OutputSerialize {
            stage: S::NAME,
            source,
        },
    })
}

#[async_trait]
impl<S: Stage> StageDyn for S {
    fn name(&self) -> &'static str {
        S::NAME
    }
    fn schema(&self) -> u32 {
        S::SCHEMA
    }
    fn deterministic(&self) -> bool {
        S::DETERMINISTIC
    }
    fn execution_boundary(&self) -> StageExecutionBoundary {
        S::EXECUTION_BOUNDARY
    }
    fn speculation_safe(&self) -> bool {
        S::SPECULATION_SAFE
    }
    fn pipeline_output_safe(&self) -> bool {
        S::PIPELINE_OUTPUT_SAFE
    }
    fn pipeline_input_safe(&self) -> bool {
        S::PIPELINE_INPUT_SAFE
    }
    fn pipeline_manifest_erased(
        &self,
        input: &ErasedArtifact,
        args: &serde_json::Value,
    ) -> Result<Option<PipelineManifest>, StageError> {
        let typed_input = decode_stage_input::<S>(input.clone())?;
        let typed_args = decode_stage_args::<S>(args.clone())?;
        Ok(Stage::pipeline_manifest(self, &typed_input, &typed_args))
    }
    fn is_advisory(&self) -> bool {
        S::ADVISORY
    }
    fn resources(&self) -> &'static [Resource] {
        S::RESOURCES
    }
    fn memory_gib(&self) -> u32 {
        S::MEMORY_GIB
    }
    fn cpu_cores(&self) -> u32 {
        S::CPU_CORES
    }
    fn memory_gib_for(&self, args: &serde_json::Value) -> u32 {
        // Deserialize to typed Args and delegate; a bad-args value (shouldn't
        // happen post-preflight) falls back to the const reservation.
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::memory_gib_for(self, &typed),
            Err(_) => S::MEMORY_GIB,
        }
    }
    fn training_io_sync_base_bytes(
        &self,
        args: &serde_json::Value,
        hints: crate::framework::async_io::TrainingIoHints,
    ) -> u64 {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::training_io_sync_base_bytes(self, &typed, hints),
            Err(error) => {
                tracing::warn!(
                    "training_io_sync_base_bytes: args for stage '{}' did not deserialize ({error}); \
                     retaining the historical whole-GiB base",
                    S::NAME
                );
                u64::from(S::MEMORY_GIB) * crate::broker::footprint::GIB
            }
        }
    }
    fn training_io_candidates(
        &self,
        args: &serde_json::Value,
        hints: crate::framework::async_io::TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::training_io_candidates(self, &typed, hints),
            Err(error) => {
                tracing::warn!(
                    "training_io_candidates: args for stage '{}' did not deserialize ({error}); \
                     retaining legacy inline behavior",
                    S::NAME
                );
                Vec::new()
            }
        }
    }
    fn gpu_permits(&self, args: &serde_json::Value) -> u32 {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::gpu_permits(self, &typed),
            Err(e) => {
                // Shouldn't happen post-preflight; if it does, fall back to a
                // single GPU (safe — never over-allocates) but WARN so a DDP
                // stage that silently degraded to 1 GPU is visible.
                tracing::warn!(
                    "gpu_permits: args for stage '{}' didn't deserialize ({e}); \
                     defaulting to 1 GPU (DDP would be silently degraded)",
                    S::NAME
                );
                1
            }
        }
    }
    fn gpu_request(&self, args: &serde_json::Value) -> crate::broker::gpu::GpuRequest {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::gpu_request(self, &typed),
            Err(_) => crate::broker::gpu::GpuRequest::default(),
        }
    }
    fn resource_envelope(
        &self,
        args: &serde_json::Value,
    ) -> blut_types::envelope::ResourceEnvelope {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::resource_envelope(self, &typed),
            // Mirror the components' own parse-error fallbacks (1 GiB + default
            // whole-device ask) — conservative-small, and the typed path is the
            // one the executor actually reaches for well-formed nodes.
            Err(_) => blut_types::envelope::ResourceEnvelope::from_parts(
                1,
                crate::broker::gpu::GpuRequest::default(),
            ),
        }
    }
    fn retry(&self) -> crate::framework::retry::RetryPolicy {
        S::RETRY
    }
    fn timeout(&self) -> crate::framework::retry::StageTimeout {
        S::TIMEOUT
    }
    fn input_kind(&self) -> &'static str {
        <S::Input as Artifact>::KIND
    }
    fn output_kind(&self) -> &'static str {
        <S::Output as Artifact>::KIND
    }
    fn input_schema(&self) -> u32 {
        <S::Input as Artifact>::SCHEMA
    }
    fn output_schema(&self) -> u32 {
        <S::Output as Artifact>::SCHEMA
    }
    fn output_element_kind(&self) -> Option<&'static str> {
        <S::Output as Artifact>::ELEMENT_KIND
    }
    fn input_inline(&self) -> bool {
        <S::Input as Artifact>::INLINE
    }
    fn output_inline(&self) -> bool {
        <S::Output as Artifact>::INLINE
    }
    fn input_allows_external_paths(&self) -> bool {
        <S::Input as Artifact>::ALLOW_EXTERNAL_PATHS
    }
    fn output_allows_external_paths(&self) -> bool {
        <S::Output as Artifact>::ALLOW_EXTERNAL_PATHS
    }
    fn input_hashes_contents(&self) -> bool {
        <S::Input as Artifact>::HASH_CONTENTS
    }
    fn output_hashes_contents(&self) -> bool {
        <S::Output as Artifact>::HASH_CONTENTS
    }
    fn input_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        portable_identity_typed::<S::Input>(art)
    }
    fn output_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        portable_identity_typed::<S::Output>(art)
    }
    fn check_args(&self, args: &serde_json::Value) -> Result<(), StageError> {
        crate::recipes::recipe::validate_args_against_schema(S::NAME, &self.args_schema(), args)
            .map_err(|error| {
                let message = match error {
                    crate::framework::RecipeError::InvalidArgs { message, .. } => message,
                    other => other.to_string(),
                };
                StageError::ArgsDeserialize {
                    stage: S::NAME,
                    source: <serde_json::Error as serde::de::Error>::custom(message),
                }
            })?;
        decode_stage_args::<S>(args.clone()).map(|_| ())
    }
    fn args_schema(&self) -> serde_json::Value {
        // schemars 0.8: schema_for! is a proc macro requiring a
        // type literal, so we go through `gen.subschema_for`
        // instead.
        let mut schema_gen = schemars::r#gen::SchemaGenerator::default();
        let schema = schema_gen.subschema_for::<S::Args>();
        let mut value =
            serde_json::to_value(schema).expect("schemars-derived JsonSchema must serialize");
        // `subschema_for` returns `{"$ref": "#/definitions/Args"}` and parks
        // the actual definition INSIDE the generator. Dropping the generator
        // here — as this did — shipped a reference to a definitions map that
        // was never emitted, so every consumer resolved it to nothing and saw
        // a stage with no arguments. Carry the definitions across with it.
        let definitions = schema_gen.take_definitions();
        if !definitions.is_empty()
            && let Some(object) = value.as_object_mut()
        {
            object.insert(
                "definitions".to_string(),
                serde_json::to_value(definitions).expect("schemars definitions must serialize"),
            );
        }
        value
    }

    fn output_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        // Decode the erased payload back to the concrete output type
        // and ask IT for its content address. This is the FW-1 fix:
        // `Artifact::content_hash()` hashes the on-disk content (file
        // bytes / merkle of a dir), NOT the bincode handle that
        // carries an absolute `path` + machine-specific metadata.
        //
        // `into_typed` enforces kind + schema match; a tuple/merge
        // artifact (kind `"tuple<N>"`) deliberately won't match a
        // single-output stage's `Output::KIND` and yields `None` —
        // the executor synthesizes the tuple hash itself.
        art.clone()
            .into_typed::<S::Output>()
            .ok()
            .map(|typed| typed.content_hash())
    }

    fn input_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        art.clone()
            .into_typed::<S::Input>()
            .ok()
            .map(|typed| typed.content_hash())
    }

    fn rebase_output_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> ErasedArtifact {
        // Decode to the typed output, project to JSON, rewrite any
        // string whose value begins with the `from` directory prefix
        // so it instead lives under `to`, then re-encode. Generic:
        // works for `path`, `train_path`, `eval_path`, … without any
        // per-artifact code. On any failure we return the artifact
        // unchanged — the directory promote already happened; only
        // the embedded path hint would point at the (now-renamed)
        // tmp dir, which is a soft degradation, never data loss.
        let typed: S::Output = match art.clone().into_typed::<S::Output>() {
            Ok(t) => t,
            Err(_) => return art,
        };
        let mut value = match serde_json::to_value(&typed) {
            Ok(v) => v,
            Err(_) => return art,
        };
        let from_str = from.to_string_lossy();
        let to_str = to.to_string_lossy();
        rebase_path_strings(&mut value, from_str.as_ref(), to_str.as_ref());
        let rebased: S::Output = match serde_json::from_value(value) {
            Ok(t) => t,
            Err(_) => return art,
        };
        ErasedArtifact::from_typed(&rebased).unwrap_or(art)
    }

    async fn run_erased(
        &self,
        ctx: &StageContext,
        input: ErasedArtifact,
        args: serde_json::Value,
    ) -> Result<ErasedArtifact, StageError> {
        // 1. Decode input → typed S::Input. KindMismatch /
        //    InputDeserialize translate the ErasedDecodeError
        //    into the StageError variants the executor expects.
        let typed_input = decode_stage_input::<S>(input)?;

        // 2. Decode args. Args validation is the stage's own
        //    concern beyond serde — we just deserialize. Distinct
        //    error variant from input deserialization so log
        //    readers can disambiguate "bad recipe args" from "bad
        //    upstream artifact".
        let typed_args = decode_stage_args::<S>(args)?;

        // 3. Call the typed run. This is where the stage actually
        //    does work.
        let output: S::Output = self.run(ctx, typed_input, &typed_args).await?;

        // 4. Re-encode output for the next erased edge.
        encode_stage_output::<S>(&output)
    }

    fn supports_in_process_handoff(&self) -> bool {
        true
    }

    async fn run_in_process(
        &self,
        ctx: &StageContext,
        erased_input: ErasedArtifact,
        in_process_input: Option<InProcessArtifact>,
        args: serde_json::Value,
    ) -> Result<(ErasedArtifact, InProcessArtifact), StageError> {
        let typed_input = match in_process_input {
            Some(value) => match value.into_typed::<S::Input>() {
                Ok(typed) => typed,
                // A mismatched box is an executor-internal fast-path miss, not
                // a user-visible semantic change. Decode the canonical erased
                // input and let its established typed error win if malformed.
                Err(_) => decode_stage_input::<S>(erased_input)?,
            },
            None => decode_stage_input::<S>(erased_input)?,
        };
        let typed_args = decode_stage_args::<S>(args)?;
        let output: S::Output = self.run(ctx, typed_input, &typed_args).await?;
        let erased = encode_stage_output::<S>(&output)?;
        Ok((erased, InProcessArtifact::new(output)))
    }

    fn promote_in_process_output(
        &self,
        in_process: InProcessArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<(ErasedArtifact, InProcessArtifact, ContentHash)> {
        let typed: S::Output = in_process.into_typed().ok()?;
        let mut value = serde_json::to_value(&typed).ok()?;
        rebase_path_strings(
            &mut value,
            from.to_string_lossy().as_ref(),
            to.to_string_lossy().as_ref(),
        );
        // Match the established erased FW-2 path exactly: every output takes
        // the same JSON projection/reconstruction even when no path changes.
        // The fused win is specifically that the NEXT stage consumes this
        // typed value directly instead of bincode-decoding the envelope.
        let typed = serde_json::from_value::<S::Output>(value).ok()?;
        let content_hash = typed.content_hash();
        let erased = ErasedArtifact::from_typed(&typed).ok()?;
        Some((erased, InProcessArtifact::new(typed), content_hash))
    }

    async fn preflight_erased(&self, args: &serde_json::Value) -> Result<(), StageError> {
        let typed: S::Args = decode_stage_args::<S>(args.clone())?;
        self.preflight(&typed).await
    }

    fn resume_handle_erased(
        &self,
        ctx: &StageContext,
        args: &serde_json::Value,
    ) -> Option<crate::framework::resume::ResumeToken> {
        let typed: S::Args = serde_json::from_value(args.clone()).ok()?;
        self.resume_handle(ctx, &typed)
    }

    fn checkpoint_slot_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| self.checkpoint_slot(&typed))
            .unwrap_or(false)
    }

    fn preemptible_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| self.preemptible(&typed))
            .unwrap_or(false)
    }

    fn drains_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| self.drains(&typed))
            .unwrap_or(false)
    }

    fn semantics_erased(&self, args: &serde_json::Value) -> blut_types::semantics::StageSemantics {
        let s = serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::semantics(self, &typed))
            .unwrap_or_else(|_| blut_types::semantics::StageSemantics::legacy(S::DETERMINISTIC));
        debug_assert_eq!(
            s.determinism.is_reproducible(),
            S::DETERMINISTIC,
            "stage {}: SEMANTICS.determinism disagrees with DETERMINISTIC",
            S::NAME
        );
        s
    }

    fn node_label_erased(&self, args: &serde_json::Value) -> Option<String> {
        let typed = serde_json::from_value::<S::Args>(args.clone()).ok()?;
        Stage::node_label(self, &typed)
    }

    fn resolves_cache_extras(&self) -> bool {
        S::RESOLVES_CACHE_EXTRAS
    }

    fn cache_extras_erased(
        &self,
        args: &serde_json::Value,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::cache_extras(self, &typed))
            .unwrap_or_default()
    }

    fn cacheable_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::cacheable(self, &typed))
            .unwrap_or(true)
    }

    fn restore_on_hit_erased(
        &self,
        args: &serde_json::Value,
        artifact: &ErasedArtifact,
        stage_dir: &std::path::Path,
    ) -> Result<(), StageError> {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::restore_on_hit(self, &typed, artifact, stage_dir),
            Err(_) => Ok(()),
        }
    }

    fn placement_erased(&self, args: &serde_json::Value) -> StagePlacement {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::placement(self, &typed))
            .unwrap_or(StagePlacement::LocalOnly)
    }

    fn divergence_check(&self, step: &serde_json::Value) -> bool {
        <S as Stage>::divergence_check(self, step)
    }

    fn code_fingerprint(&self) -> Option<Vec<u8>> {
        <S as Stage>::code_fingerprint(self)
    }

    fn input_backing_under(
        &self,
        art: &ErasedArtifact,
        root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        backing_under_typed::<S::Input>(art, root)
    }

    fn output_backing_under(
        &self,
        art: &ErasedArtifact,
        root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        backing_under_typed::<S::Output>(art, root)
    }

    fn input_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        contains_absolute_paths_typed::<S::Input>(art)
    }

    fn output_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        contains_absolute_paths_typed::<S::Output>(art)
    }

    fn input_primary_path(&self, art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        primary_path_typed::<S::Input>(art)
    }

    fn output_primary_path(&self, art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        primary_path_typed::<S::Output>(art)
    }

    fn rebase_input_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        rebase_typed::<S::Input>(art, from, to)
    }

    fn rebase_output_paths_checked(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        rebase_typed::<S::Output>(art, from, to)
    }

    fn recompute_input_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        recompute_typed::<S::Input>(art)
    }

    fn recompute_output_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        recompute_typed::<S::Output>(art)
    }
}

/// Collect every absolute path-shaped string in `art` (decoded as `A`) that is
/// `root` or a descendant of it AND exists on disk. The producer writes only
/// under its own stage_dir, so `root` bounds the shippable subtree; paths
/// outside it (shared corpora on `/mnt/...`) are left for the peer to resolve.
/// `None` ⇒ the erased payload didn't decode as `A`.
pub(super) fn backing_under_typed<A: Artifact>(
    art: &ErasedArtifact,
    root: &std::path::Path,
) -> Option<Vec<std::path::PathBuf>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let v = serde_json::to_value(&typed).ok()?;
    let mut out = Vec::new();
    collect_paths_under(&v, root, &mut out);
    Some(out)
}

pub(super) fn contains_absolute_paths_typed<A: Artifact>(art: &ErasedArtifact) -> Option<bool> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let value = serde_json::to_value(&typed).ok()?;
    Some(contains_absolute_path_strings(&value))
}

pub(super) fn primary_path_typed<A: Artifact>(art: &ErasedArtifact) -> Option<std::path::PathBuf> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    Some(typed.primary_path().to_path_buf())
}

pub(super) fn contains_absolute_path_strings(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(value) => crate::framework::artifact::looks_absolute_path(value),
        serde_json::Value::Array(values) => values.iter().any(contains_absolute_path_strings),
        serde_json::Value::Object(values) => values.values().any(contains_absolute_path_strings),
        _ => false,
    }
}

pub(super) fn portable_identity_typed<A: Artifact>(art: &ErasedArtifact) -> Option<Vec<u8>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let value = typed.portable_identity().ok()?;
    serde_json::to_vec(&value).ok()
}

/// Decode `art` as `A`, re-walk its on-disk bytes, return the content address.
pub(super) fn recompute_typed<A: Artifact>(
    art: &ErasedArtifact,
) -> Option<std::io::Result<ContentHash>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    Some(typed.recompute_content_hash())
}

/// Decode `art` as `A`, JSON-project, rebase every path-shaped string under
/// `from` to live under `to`, re-encode. `None` on any decode/encode failure —
/// the caller (P2P import) treats that as a hard error.
pub(super) fn rebase_typed<A: Artifact>(
    art: ErasedArtifact,
    from: &std::path::Path,
    to: &std::path::Path,
) -> Option<ErasedArtifact> {
    let typed: A = art.into_typed::<A>().ok()?;
    let mut v = serde_json::to_value(&typed).ok()?;
    rebase_path_strings(&mut v, &from.to_string_lossy(), &to.to_string_lossy());
    let rebased: A = serde_json::from_value(v).ok()?;
    ErasedArtifact::from_typed(&rebased).ok()
}

/// Recurse a JSON value collecting every existing path under `root`. Relative
/// paths resolve against `root`; absolute paths must already be descendants.
pub(super) fn collect_paths_under(
    value: &serde_json::Value,
    root: &std::path::Path,
    out: &mut Vec<std::path::PathBuf>,
) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            // `starts_with` is component-wise and already true when `p == root`
            // (and, unlike a raw string prefix, won't match `/a/bc` against
            // `/a/b`). NOTE (TOCTOU): `exists()` here is advisory — the bundle
            // layer (C1b) re-hashes every file at ship time, so a file that
            // vanishes between discovery and packing fails there, not silently.
            let declared = std::path::Path::new(s);
            let candidate = if declared.is_absolute() {
                declared.to_path_buf()
            } else {
                root.join(declared)
            };
            if candidate.starts_with(root) && candidate.exists() {
                out.push(candidate);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_paths_under(item, root, out);
            }
        }
        Value::Object(map) => {
            for (_k, v) in map.iter() {
                collect_paths_under(v, root, out);
            }
        }
        _ => {}
    }
}

/// Recursively rewrite any JSON string that begins with the `from`
/// directory prefix so it instead begins with `to`. Matches either
/// the exact prefix (the dir itself) or `from` followed by the
/// platform path separator (a child path) — so `/a/b` does NOT
/// accidentally rewrite `/a/bc`. Used by `rebase_output_paths` to
/// re-point an artifact's embedded absolute paths after the executor
/// promotes the stage's tmp working dir to its final `stage_dir`.
pub(super) fn rebase_path_strings(value: &mut serde_json::Value, from: &str, to: &str) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            if s == from {
                *s = to.to_string();
            } else {
                let sep = std::path::MAIN_SEPARATOR;
                let with_sep = format!("{from}{sep}");
                if let Some(rest) = s.strip_prefix(&with_sep) {
                    *s = format!("{to}{sep}{rest}");
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                rebase_path_strings(item, from, to);
            }
        }
        Value::Object(map) => {
            for value in map.values_mut() {
                rebase_path_strings(value, from, to);
            }
        }
        _ => {}
    }
}
