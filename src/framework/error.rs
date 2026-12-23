// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stage / Plan / Recipe error types.
//!
//! `StageError` is what a stage's `run` returns. `PlanError` is
//! what the executor returns to the caller. `RecipeError` is what
//! `Recipe::compile` returns. Each carries enough context that a
//! reader of `status.jsonl` can tell *what* failed and *where*
//! without the trace.

use std::path::PathBuf;

use crate::framework::resource::Resource;

#[derive(Debug, thiserror::Error)]
pub enum StageError {
    /// Input artifact didn't satisfy the stage's preconditions
    /// (e.g. a JSONL file with zero examples).
    #[error("input did not satisfy precondition: {0}")]
    BadInput(String),

    /// Backend-specific failure (Python subprocess crash, network
    /// timeout, OOM). Wraps `anyhow::Error` so backends can attach
    /// rich chained-source context without specializing the
    /// signature for every backend.
    #[error("backend: {0}")]
    Backend(#[source] anyhow::Error),

    /// Failure returned by a local/P2P/cloud execution adapter. Unlike the
    /// generic backend variant, this preserves the adapter's typed retryability
    /// and any serialized cookbook [`StageFailure`] identity.
    ///
    /// [`StageFailure`]: crate::framework::error_domain::StageFailure
    #[error("execution: {0}")]
    Execution(#[source] Box<crate::framework::execution::ExecutionFailure>),

    /// I/O failure with the offending path. Stage callers usually
    /// have the path already; carrying it in the error type spares
    /// log readers from grepping for it.
    #[error("io at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Stage was cancelled mid-run. Distinct variant so the
    /// executor can decide not to mark a cancelled plan as failed
    /// (the caller asked for it).
    #[error("cancelled")]
    Cancelled,

    /// Resource semaphore acquisition timed out. Indicates upstream
    /// overcommit (rare); separate variant for triage.
    #[error("resource '{0}' acquisition timed out")]
    ResourceTimeout(Resource),

    /// A per-stage soft/hard timeout (D2) fired. `limit` is the bound
    /// that was exceeded; `elapsed` is how long the attempt actually
    /// ran. Transient — composes with retry (per attempt).
    #[error("stage timed out after {elapsed:?} (limit {limit:?})")]
    Timeout {
        limit: std::time::Duration,
        elapsed: std::time::Duration,
    },

    /// Out-of-memory: a CUDA OOM surfaced by the trainer, or a cgroup
    /// kill. A transient class the broker can escalate (raise the next
    /// memory cap) before a retry. `detail` is the diagnostic line.
    #[error("out of memory: {detail}")]
    OutOfMemory { detail: String },

    /// Training diverged: the per-step sentinel fired (loss NaN/Inf, grad-norm
    /// spike, loss > k·EMA) — either the built-in non-finite scan or a stage's
    /// [`crate::framework::stage::Stage::divergence_check`] override. A TRANSIENT
    /// class: the next attempt resumes from the last good checkpoint (S3
    /// auto-resume) and may recover with a fresh RNG / lower effective LR. The
    /// sentinel stops a doomed run EARLY so it doesn't burn the whole GPU budget
    /// (the acceptance/eval gate only fires post-run). ADR 0044 P7.
    #[error("training diverged: {detail}")]
    Diverged { detail: String },

    /// A DIFFERENT live run currently owns this stage's resume checkpoint dir
    /// (the crash-gated [`crate::framework::resume::decide_resume`] returned
    /// `RefuseConcurrent`). TRANSIENT: never resume CONCURRENTLY, but the blocker
    /// will finish — back off and retry (each attempt re-checks the marker, so
    /// the next try `Resume`s once the dir is free, or fails after `max_attempts`
    /// if it stays busy). ADR 0044 P7.
    #[error("resume checkpoint busy: {detail}")]
    CheckpointBusy { detail: String },

    /// The stage gave its GPU back when a presence profile took it
    /// (docs/PARTICIPATION.md P7, P12; CONTRACT.md §13): its trainer stopped
    /// at a checkpoint on request and exited 75. Not done, not failed and not
    /// cancelled: the executor requeues the node without spending a retry,
    /// and it resumes from its checkpoint slot when the GPU is offered again.
    /// Only a request makes it so. A `Preempted` that nothing asked for is
    /// taken as a failure, so a stage cannot requeue itself forever.
    #[error("preempted: {detail}")]
    Preempted { detail: String },

    /// Erased dispatch: input artifact arrived with the wrong
    /// `KIND` tag for what this stage expects. Should be unreachable
    /// when stages are wired through the typed `Plan` builder; can
    /// fire if a recipe constructs the plan dynamically and gets
    /// the kinds wrong, or if a Unix-style `lamu-train stage <x>`
    /// is fed an artifact of the wrong kind on stdin.
    #[error("input kind mismatch: stage '{stage}' expected '{expected}', got '{got}'")]
    KindMismatch {
        stage: &'static str,
        expected: &'static str,
        got: String,
    },

    /// Erased dispatch: input payload did not deserialize into the
    /// stage's expected `Input` type even though the kind tag
    /// matched. Schema drift; bump `Artifact::SCHEMA` and the cache
    /// will invalidate downstream. Payload format is bincode at the
    /// typed boundary (opt-4); the boxed `ErrorKind` is what bincode
    /// 1.x returns from `deserialize`.
    #[error("input deserialize failed for stage '{stage}': {source}")]
    InputDeserialize {
        stage: &'static str,
        #[source]
        source: Box<bincode::ErrorKind>,
    },

    /// Erased dispatch: args JSON did not deserialize into the
    /// stage's expected `Args` type. Distinct from `InputDeserialize`
    /// so log readers + the CLI can tell "bad artifact" from "bad
    /// recipe args". The latter is usually a recipe bug; the former
    /// is usually a schema mismatch between producer + consumer.
    /// Args remain JSON (they come from CLI/recipes), so the source
    /// is still a typed `serde_json::Error`.
    #[error("args deserialize failed for stage '{stage}': {source}")]
    ArgsDeserialize {
        stage: &'static str,
        #[source]
        source: serde_json::Error,
    },

    /// Erased dispatch: stage produced an output that didn't
    /// serialize. Should be impossible if the output type derives
    /// `Serialize` correctly; here for completeness.
    #[error("output serialize failed for stage '{stage}': {source}")]
    OutputSerialize {
        stage: &'static str,
        #[source]
        source: Box<bincode::ErrorKind>,
    },
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    #[error("plan has no nodes")]
    Empty,
    #[error("plan has a cycle (node {0:?})")]
    Cycle(u32),
    #[error("plan stage '{stage}' (idx {idx}) failed: {source}")]
    StageFailed {
        idx: u32,
        stage: String,
        #[source]
        source: StageError,
    },
    #[error("plan cancelled")]
    Cancelled,
    /// The plan-level deadline (`ExecCtx.deadline`) elapsed before the
    /// plan finished. In-flight stages are cancelled.
    #[error("plan deadline exceeded after {elapsed:?}")]
    DeadlineExceeded { elapsed: std::time::Duration },
    #[error("plan io: {0}")]
    Io(#[from] std::io::Error),
    /// A root node (no predecessors) does not take the unit graph input.
    /// Every source of a graph must be a graph-input stage
    /// (`input_kind() == "()"`), exactly as the first stage of a linear
    /// chain must be. (`from_erased_graph`, ADR 0078.)
    #[error(
        "plan root stage '{stage}' must be graph-input (input_kind \"()\"), but it expects '{got}'"
    )]
    RootNotGraphInput { stage: String, got: String },
    /// A DAG edge's producer output kind does not match the consumer's
    /// input kind (the 1-predecessor case). Names both stages and both
    /// kinds so a script/JSON author sees exactly where the wiring breaks.
    /// (`from_erased_graph`, ADR 0078.)
    #[error(
        "kind break — stage '{from_stage}' outputs '{out_kind}' but stage '{to_stage}' expects '{in_kind}'"
    )]
    KindBreak {
        from_stage: String,
        out_kind: String,
        to_stage: String,
        in_kind: String,
    },
    /// A [`PlanError::KindBreak`] whose expected kind no registered stage
    /// produces, with the registered kind closest to it (a likely
    /// misspelling). The graph compilers never return it; a caller with the
    /// registry wraps the break
    /// ([`crate::framework::cookbook::Catalog::suggest_for_kind_break`]).
    #[error("{kind_break}; did you mean '{suggestion}'?")]
    KindBreakSuggestion {
        kind_break: Box<PlanError>,
        suggestion: String,
    },
    /// A merge node has N predecessors but its stage's input kind is not
    /// `tuple<N>` (element kinds are re-verified at decode time, exactly as
    /// the typed `merge` path relies on — this checks arity only).
    /// `expected_kind` is the stage's actual input kind so the author sees
    /// precisely what it wants. (`from_erased_graph`, ADR 0078.)
    #[error(
        "merge arity mismatch — stage '{stage}' expects input '{expected_kind}' but has {got} predecessors"
    )]
    BadMergeArity {
        stage: String,
        expected_kind: String,
        got: usize,
    },
    /// A `PlanSpec` edge references a node index outside `0..n_nodes`.
    /// (`from_erased_graph`, ADR 0078.)
    #[error("plan edge ({from}, {to}) references a node out of range (plan has {n_nodes} nodes)")]
    EdgeOutOfRange { from: u32, to: u32, n_nodes: usize },
    /// The same edge `(from, to)` appears more than once. A duplicate
    /// producer→consumer edge is meaningless in a DAG and would corrupt a
    /// merge node's tuple (two copies of one producer's output instead of
    /// distinct inputs), so it is rejected up front rather than failing
    /// confusingly at decode time. (`from_erased_graph`, ADR 0078.)
    #[error("plan has a duplicate edge ({from}, {to})")]
    DuplicateEdge { from: u32, to: u32 },
    #[error("plan: {0}")]
    Other(String),
    /// A node was held by host admission longer than the launch's `--wait`
    /// (general runner, #138). `blut plan run` and `blut run` exit 75 on it.
    #[error(
        "node {node_idx} ({stage}) not admitted within {}: {}",
        fmt_waited(waited),
        join_holds(holds)
    )]
    NotAdmitted {
        node_idx: usize,
        stage: String,
        waited: std::time::Duration,
        holds: Vec<blut_types::admission::HoldReason>,
    },
    /// Under `--keep-going`, one or more nodes failed and the independent
    /// branches ran to completion (general runner, #137). Each failure's text
    /// is in its `StageFailed` event.
    #[error("{} node(s) failed: {}; {not_run} not run", failed.len(), join_failed(failed))]
    NodesFailed {
        failed: Vec<(usize, String)>,
        not_run: usize,
    },
}

fn fmt_waited(waited: &std::time::Duration) -> String {
    let ms = waited.as_millis();
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms.is_multiple_of(1000) {
        format!("{}s", ms / 1000)
    } else {
        format!("{:.1}s", waited.as_secs_f64())
    }
}

fn join_holds(holds: &[blut_types::admission::HoldReason]) -> String {
    if holds.is_empty() {
        return "no hold reason recorded".to_string();
    }
    holds
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn join_failed(failed: &[(usize, String)]) -> String {
    failed
        .iter()
        .map(|(idx, stage)| format!("{idx} {stage}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Debug, thiserror::Error)]
pub enum RecipeError {
    /// Recipe args failed compile-time validation (schema preflight or
    /// serde deserialize). `field` names the offending arg when the
    /// caller can identify it statically; `None` when the message
    /// already covers the failure precisely enough (e.g. a whole-args
    /// shape error) or the field name is only known at runtime (not
    /// `'static`, so it can't live in this variant — it stays folded
    /// into `message` instead).
    #[error("{}", invalid_args_display(*field, message))]
    InvalidArgs {
        field: Option<&'static str>,
        message: String,
    },
    #[error("recipe compile failed: {0}")]
    CompileFailed(String),
    #[error("recipe '{name}' not found in catalog")]
    NotFound { name: String },
}

/// `Display` helper for `RecipeError::InvalidArgs` — thiserror's `#[error]`
/// can reference struct fields directly, but formatting the field name
/// only when present needs a branch, so it's factored out here rather
/// than duplicated across a manual `impl Display`.
fn invalid_args_display(field: Option<&'static str>, message: &str) -> String {
    match field {
        Some(field) => format!("recipe args invalid ({field}): {message}"),
        None => format!("recipe args invalid: {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_error_kind_mismatch_renders_clearly() {
        let e = StageError::KindMismatch {
            stage: "convert_gguf",
            expected: "checkpoint.hf",
            got: "dataset.jsonl".into(),
        };
        let msg = format!("{e}");
        assert!(msg.contains("convert_gguf"));
        assert!(msg.contains("checkpoint.hf"));
        assert!(msg.contains("dataset.jsonl"));
    }

    #[test]
    fn stage_error_io_carries_path() {
        let e = StageError::Io {
            path: PathBuf::from("/tmp/x"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        };
        let msg = format!("{e}");
        assert!(msg.contains("/tmp/x"));
        assert!(msg.contains("missing"));
    }

    #[test]
    fn plan_error_stage_failed_chains_source() {
        let inner = StageError::Cancelled;
        let outer = PlanError::StageFailed {
            idx: 3,
            stage: "sft_train".into(),
            source: inner,
        };
        // The Display chain shows the wrapper without the inner
        // (thiserror renders `#[source]` on demand, not in
        // `Display`). Assert the wrapper is informative.
        let msg = format!("{outer}");
        assert!(msg.contains("3"));
        assert!(msg.contains("sft_train"));
        assert!(msg.contains("cancelled"));
    }

    #[test]
    fn recipe_error_not_found_names_recipe() {
        let e = RecipeError::NotFound {
            name: "frobulate".into(),
        };
        assert!(format!("{e}").contains("frobulate"));
    }

    #[test]
    fn recipe_error_invalid_args_shows_field_when_some() {
        let e = RecipeError::InvalidArgs {
            field: Some("learning_rate"),
            message: "expected number, got string".into(),
        };
        let msg = format!("{e}");
        assert!(msg.contains("learning_rate"));
        assert!(msg.contains("expected number, got string"));
    }

    #[test]
    fn recipe_error_invalid_args_message_only_when_none() {
        let e = RecipeError::InvalidArgs {
            field: None,
            message: "sft_train: args must be a JSON object".into(),
        };
        let msg = format!("{e}");
        assert!(msg.contains("sft_train: args must be a JSON object"));
        // No stray field-name parenthetical when `field` is absent.
        assert!(!msg.contains("("));
    }
}
