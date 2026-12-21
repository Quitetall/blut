// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The stage-plane wire: request, reply and refusal messages and their framing.

use std::time::Duration;

use blut_types::admission::HoldReason;
use ed25519_dalek::Signature;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::error::TrainError;
use crate::framework::code_identity::CodeIdentity;
use crate::framework::execution::ExecutionFailure;
use crate::p2p::task::{TaskManifest, TaskResult};

use super::{DISPATCH_DOMAIN, MAX_STAGE_MESSAGE, STAGE_PLANE_VERSION, STAGE_STREAM_TAG};

// ── wire ──────────────────────────────────────────────────────────────────

/// Submitter → worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum StageRequest {
    /// Who are you, and will you run my stages?
    Hello,
    /// Run this stage.
    Run(Box<StageDispatch>),
    /// Stop the stage this stream carries.
    Cancel { reason: String },
}

/// A signed stage dispatch: the task manifest plus the submitter's code
/// identity, both covered by one signature from the submitter's key.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct StageDispatch {
    pub(super) manifest: TaskManifest,
    pub(super) code_identity: CodeIdentity,
    /// Hex Ed25519 signature over [`dispatch_payload`].
    pub(super) signature: String,
}

pub(super) fn dispatch_payload(manifest: &TaskManifest, identity_digest: &[u8; 32]) -> Vec<u8> {
    let mut payload = DISPATCH_DOMAIN.to_vec();
    payload.extend_from_slice(identity_digest);
    payload.extend_from_slice(&manifest.sign_payload());
    payload
}

pub(super) fn signature_hex(signature: &Signature) -> String {
    faster_hex::hex_string(&signature.to_bytes())
}

pub(super) fn signature_from_hex(hex: &str) -> Option<Signature> {
    let mut bytes = [0u8; 64];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).ok()?;
    Some(Signature::from_bytes(&bytes))
}

/// Worker → submitter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum StageReply {
    Hello(WorkerHello),
    /// Every check passed; the worker owns the stage now.
    Accepted,
    /// The input is in place and the stage is running.
    Running,
    /// The stage finished; its output is granted to the submitter.
    Done(Box<TaskResult>),
    /// The worker will not run it (nothing was started).
    Refused(StageRefusal),
    /// The stage ran and failed.
    Failed(ExecutionFailure),
    /// The stage was stopped.
    Cancelled {
        reason: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct WorkerHello {
    pub(super) code_identity: CodeIdentity,
    pub(super) x25519_pub: [u8; 32],
    /// Whether this worker runs stages for the peer that asked.
    pub(super) accepts_from_you: bool,
    pub(super) cpu_cores: u32,
    pub(super) memory_gib: u32,
    pub(super) max_tasks: u32,
    pub(super) running: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RefusalCode {
    CodeIdentityMismatch,
    UnknownStage,
    StaysLocal,
    NotAccepted,
    /// All slots in use: the stage waits for the worker.
    Busy,
    /// Memory admission refused it: not waited for past the peer wait, since
    /// a worker too small for the stage would otherwise hold it forever.
    NoMemory,
    BadRequest,
    /// The worker host's admission holds it (#144): its rules or ledger say
    /// not now. The refusal carries the reasons; ask again later, or place
    /// the stage elsewhere.
    Held,
    /// The worker host's admission refuses it outright (#144): a need its
    /// host can never meet, or an admission configuration it cannot use.
    NotAdmitted,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct StageRefusal {
    pub(super) code: RefusalCode,
    pub(super) message: String,
    /// With [`RefusalCode::Held`]: why, each reason naming the worker's host.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) holds: Vec<HoldReason>,
    /// With [`RefusalCode::Held`]: when to ask again (the worker's admission
    /// poll interval), in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) retry_after_ms: Option<u64>,
}

impl StageRefusal {
    pub(super) fn new(code: RefusalCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            holds: Vec::new(),
            retry_after_ms: None,
        }
    }

    /// The worker host's admission holds the stage for `holds`.
    pub(super) fn held(holds: Vec<HoldReason>, retry_after: Duration) -> Self {
        Self {
            code: RefusalCode::Held,
            message: format!(
                "this worker's host admission holds it: {}",
                hold_list(&holds)
            ),
            holds,
            retry_after_ms: Some(u64::try_from(retry_after.as_millis()).unwrap_or(u64::MAX)),
        }
    }
}

/// Hold reasons as one line.
pub(crate) fn hold_list(holds: &[HoldReason]) -> String {
    if holds.is_empty() {
        return "held (no reason given)".to_string();
    }
    holds
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

pub(super) async fn write_msg<T: Serialize>(
    send: &mut quinn::SendStream,
    message: &T,
) -> Result<(), TrainError> {
    let json = serde_json::to_vec(message)
        .map_err(|e| TrainError::other(format!("encode stage message: {e}")))?;
    if json.len() > MAX_STAGE_MESSAGE {
        return Err(TrainError::other(format!(
            "stage message too large: {} bytes",
            json.len()
        )));
    }
    let mut out = Vec::with_capacity(4 + json.len());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    send.write_all(&out)
        .await
        .map_err(|e| TrainError::other(format!("write stage message: {e}")))
}

/// Read one message; `Ok(None)` when the other side finished its half cleanly.
pub(super) async fn read_msg<T: DeserializeOwned>(
    recv: &mut quinn::RecvStream,
) -> Result<Option<T>, TrainError> {
    let mut len = [0u8; 4];
    match recv.read_exact(&mut len).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(e) => return Err(TrainError::other(format!("read stage message: {e}"))),
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_STAGE_MESSAGE {
        return Err(TrainError::other(format!(
            "stage message too large: {len} bytes"
        )));
    }
    let mut body = vec![0u8; len];
    recv.read_exact(&mut body)
        .await
        .map_err(|e| TrainError::other(format!("read stage message body: {e}")))?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|e| TrainError::other(format!("decode stage message: {e}")))
}

pub(super) async fn open_stage_stream(
    conn: &quinn::Connection,
) -> Result<(quinn::SendStream, quinn::RecvStream), TrainError> {
    let (mut send, recv) = conn
        .open_bi()
        .await
        .map_err(|e| TrainError::other(format!("open stage stream: {e}")))?;
    send.write_all(&[STAGE_STREAM_TAG, STAGE_PLANE_VERSION])
        .await
        .map_err(|e| TrainError::other(format!("write stage stream header: {e}")))?;
    Ok((send, recv))
}
