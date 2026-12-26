// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! One dispatch: offer the stage to a peer, then follow it to its result.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use blut_types::admission::QueueClass;
use ed25519_dalek::Signature;
use tokio_util::sync::CancellationToken;

use crate::broker::cluster_place::{PlaceNeeds, Work};
use crate::error::TrainError;
use crate::framework::artifact::ContentHash;
use crate::framework::code_identity::CodeIdentity;
use crate::framework::execution::{
    Assignment, ExecutionArtifact, ExecutionFailure, ExecutionFailureKind, ExecutionLifecycle,
    ExecutionPhase, ExecutionPlacement, ExecutionRequest, ExecutionTerminal,
};
use crate::framework::object_store::ObjectKey;
use crate::p2p::crypto::{KeyPair, verify};
use crate::p2p::peer::PeerId;
use crate::p2p::task::{ResourceRequest, TASK_PROTOCOL_VERSION, TaskManifest};

use super::adapter::{AdapterInner, Candidate, InFlight};
use super::placement::{bound, unavailable};
use super::wire::{
    RefusalCode, StageDispatch, StageRefusal, StageReply, StageRequest, dispatch_payload,
    hold_list, open_stage_stream, read_msg, signature_hex, write_msg,
};
use super::worker::read_stored;
use super::{
    BUSY_BACKOFF, CANCEL_GRACE, CONTROL_TIMEOUT, HELD_BACKOFF, HELD_BACKOFF_MAX, HELD_BACKOFF_MIN,
    WAIT_POLL,
};

/// Sign `manifest`, and the dispatch of it under `identity`, with `keypair`.
pub(super) fn sign_dispatch(
    keypair: &KeyPair,
    identity: &CodeIdentity,
    mut manifest: TaskManifest,
) -> StageDispatch {
    manifest.signature = keypair.sign(&manifest.sign_payload());
    let signature = keypair.sign(&dispatch_payload(&manifest, &identity.digest()));
    StageDispatch {
        manifest,
        code_identity: identity.clone(),
        signature: signature_hex(&signature),
    }
}

/// What came of offering the stage to one peer.
enum Offer {
    Accepted(quinn::SendStream, quinn::RecvStream),
    Refused(StageRefusal),
    Lost(String),
}

async fn offer(
    candidate: &Candidate,
    dispatch: &StageDispatch,
    cancel: &CancellationToken,
) -> Offer {
    let attempt = async {
        let (mut send, mut recv) = open_stage_stream(&candidate.conn).await?;
        write_msg(&mut send, &StageRequest::Run(Box::new(dispatch.clone()))).await?;
        match read_msg::<StageReply>(&mut recv).await? {
            Some(StageReply::Accepted) => Ok::<_, TrainError>(Offer::Accepted(send, recv)),
            Some(StageReply::Refused(refusal)) => Ok(Offer::Refused(refusal)),
            Some(_) => Ok(Offer::Lost("unexpected reply to a dispatch".into())),
            None => Ok(Offer::Lost("the worker closed the stream".into())),
        }
    };
    tokio::select! {
        result = tokio::time::timeout(CONTROL_TIMEOUT * 2, attempt) => match result {
            Ok(Ok(offer)) => offer,
            Ok(Err(e)) => Offer::Lost(e.to_string()),
            Err(_) => Offer::Lost("no answer to the dispatch".into()),
        },
        _ = cancel.cancelled() => Offer::Lost("cancelled".into()),
    }
}

pub(super) async fn run_dispatch(
    inner: Arc<AdapterInner>,
    mut request: ExecutionRequest,
    lifecycle: ExecutionLifecycle,
    cancel: CancellationToken,
    placed: Arc<parking_lot::Mutex<Option<ExecutionPlacement>>>,
) {
    let finish_failed = |failure: ExecutionFailure| {
        let _ = lifecycle.finish(None, ExecutionTerminal::Failed { failure });
    };
    let stage_name = request.stage_name.clone();
    let input = request.input.take().expect("checked in submit");
    let input_id = input.manifest.content_id;
    // Every send below asks the job's custody again right before it goes
    // (docs/EXPORT_BOUNDARY.md §4.2): the wait for a peer can last as long
    // as the stage's deadline, and a restriction that commits meanwhile
    // keeps the stage here.
    let refused_for_custody = |when: &str| {
        ExecutionFailure::custody(format!(
            "stage '{stage_name}' was not sent {when}: its job's custody no longer lets it \
             leave this machine"
        ))
    };

    // Publish the input where the chosen worker can pull it (a shared store
    // may be off this machine).
    if !request.may_leave_now() {
        return finish_failed(refused_for_custody("before its input was published"));
    }
    let _ = lifecycle.transition(ExecutionPhase::UploadingInput, None);
    let bytes = match bincode::serialize(&input) {
        Ok(bytes) => bytes,
        Err(e) => return finish_failed(ExecutionFailure::artifact(format!("encode input: {e}"))),
    };
    drop(input);
    let work = Work {
        workload: stage_name.clone(),
        class: request.queue_class.unwrap_or(QueueClass::Batch),
        needs: PlaceNeeds {
            cpu_cores: f64::from(request.resources.cpu_cores),
            ram_bytes: u64::from(request.resources.memory_gib) << 30,
            gpus: u32::from(request.resources.gpu),
        },
        input_bytes: bytes.len() as u64,
    };
    if let Err(e) = inner
        .objects
        .store()
        .put(ObjectKey::Artifact(input_id), bytes)
        .await
    {
        return finish_failed(ExecutionFailure::new(
            ExecutionFailureKind::Storage,
            "EXECUTION_STORAGE",
            format!("publish input of '{stage_name}': {e}"),
        ));
    }
    let _ = lifecycle.transition(ExecutionPhase::Queued, None);

    let args_bytes = serde_json::to_vec(&request.args).unwrap_or_default();
    let manifest = TaskManifest {
        protocol_version: TASK_PROTOCOL_VERSION,
        task_id: request.execution_id.clone(),
        coordinator_id: PeerId::from_pubkey(&inner.keypair.verifying),
        stage_name: stage_name.clone(),
        stage_schema: request.stage_schema,
        input_content_id: input_id,
        invocation_key: request.invocation_key,
        args_hash: ContentHash::of_bytes(&args_bytes),
        expected_content_id: request.expected_content_id,
        args: request.args.clone(),
        resources: ResourceRequest {
            cpu_cores: request.resources.cpu_cores,
            memory_gib: request.resources.memory_gib,
            gpu: request.resources.gpu,
            gpu_vram_gib: request.resources.gpu_vram_gib,
        },
        data_class: request.data_class.into(),
        timeout_secs: request.deadline.hard_remaining().as_secs().max(1),
        deadline: request.deadline,
        encrypted_input: None,
        signature: Signature::from_bytes(&[0u8; 64]),
        queue_class: request.queue_class,
    };
    let dispatch = inner.sign(manifest);

    // Find a peer that takes it.
    let waited = Instant::now();
    let mut excluded: HashMap<PeerId, String> = HashMap::new();
    let mut announced = false;
    // The input is granted to the peer it is offered to, served only while
    // the job's custody lets it leave, and revoked when that peer refuses
    // it or the dispatch ends (LAUNCH-5).
    let mut _held_input = None;
    let (chosen, mut send, mut recv) = loop {
        if cancel.is_cancelled() {
            let _ = lifecycle.finish(
                None,
                ExecutionTerminal::Cancelled {
                    reason: "cancelled before a peer took it".into(),
                },
            );
            return;
        }
        if !request.may_leave_now() {
            return finish_failed(refused_for_custody("while it waited for a peer"));
        }
        let (mut candidates, mut passed_over, busy) =
            inner.candidates(&request, &excluded, &work).await;
        let mut accepted = None;
        // Choose and reserve under one lock, from the counts as they are now:
        // stages placed concurrently each see the others' reservations, so
        // they spread instead of all picking the peer that looked idlest.
        while let Some((candidate, why)) = inner.reserve_best(&mut candidates, &work, input_id) {
            // Right before the offer: the peer's hello and advert, asked
            // just now, can take a while.
            if !request.may_leave_now() {
                inner.release(&candidate.id, true);
                return finish_failed(refused_for_custody("to a peer"));
            }
            let grant =
                inner
                    .objects
                    .grant_while(&candidate.id, input_id, request.leave_check.clone());
            match offer(&candidate, &dispatch, &cancel).await {
                Offer::Accepted(send, recv) => {
                    _held_input = Some(grant);
                    tracing::info!(
                        "stage {stage_name}: placed on {} ({}): {why}",
                        candidate.id.short(),
                        candidate.view.label
                    );
                    inner.note_holds(&candidate.id, input_id);
                    let (placement, peer, trusted) = (
                        candidate.placement.clone(),
                        candidate.id.clone(),
                        candidate.trusted,
                    );
                    let book = inner.node_book.clone();
                    let placement = tokio::task::spawn_blocking(move || {
                        bound(placement, &peer, |node, peer| {
                            book.is_some_and(|book| book.bind(node, peer, trusted))
                        })
                    })
                    .await
                    .unwrap_or_else(|_| ExecutionPlacement::new("p2p"));
                    *placed.lock() = Some(placement);
                    accepted = Some((candidate, send, recv));
                    break;
                }
                Offer::Refused(refusal) if refusal.code == RefusalCode::Busy => {
                    inner.release(&candidate.id, true);
                    inner
                        .peers
                        .lock()
                        .entry(candidate.id.clone())
                        .or_default()
                        .busy_until = Some(Instant::now() + BUSY_BACKOFF);
                }
                // The peer's host holds it (#144): try the other peers now,
                // and this one again once its admission polls again.
                Offer::Refused(refusal) if refusal.code == RefusalCode::Held => {
                    inner.release(&candidate.id, true);
                    let holds = hold_list(&refusal.holds);
                    let backoff = refusal
                        .retry_after_ms
                        .map_or(HELD_BACKOFF, Duration::from_millis)
                        .clamp(HELD_BACKOFF_MIN, HELD_BACKOFF_MAX);
                    let changed = {
                        let mut peers = inner.peers.lock();
                        let state = peers.entry(candidate.id.clone()).or_default();
                        let changed = state.held.as_ref().is_none_or(|(_, last)| *last != holds);
                        state.held = Some((Instant::now() + backoff, holds.clone()));
                        changed
                    };
                    if changed {
                        tracing::info!(
                            "stage {stage_name}: the host of {} holds it: {holds}",
                            candidate.id.short()
                        );
                    }
                    passed_over.push(format!(
                        "{}: its host holds the stage ({holds})",
                        candidate.id.short()
                    ));
                }
                Offer::Refused(refusal) => {
                    inner.release(&candidate.id, true);
                    tracing::info!(
                        "stage {stage_name}: {} refused it: {}",
                        candidate.id.short(),
                        refusal.message
                    );
                    excluded.insert(candidate.id.clone(), refusal.message);
                }
                Offer::Lost(reason) => {
                    inner.release(&candidate.id, true);
                    excluded.insert(candidate.id.clone(), reason);
                }
            }
        }
        if let Some(found) = accepted {
            break found;
        }
        // Candidates `reserve_best` left behind were full when it looked.
        let busy = busy + candidates.len();
        let waiting_for_busy = busy > 0 && !request.deadline.hard_remaining().is_zero();
        if !waiting_for_busy && waited.elapsed() >= inner.peer_wait {
            let seen = if passed_over.is_empty() {
                "no peer is connected".to_string()
            } else {
                passed_over.join("; ")
            };
            return finish_failed(unavailable(format!(
                "no mesh peer could take stage '{stage_name}' within {}s, so it did not \
                 run (--launcher p2p never runs an eligible stage on the submitting \
                 machine instead): {seen}",
                inner.peer_wait.as_secs()
            )));
        }
        if !announced {
            tracing::info!("stage {stage_name}: waiting for a mesh peer that can take it");
            announced = true;
        }
        tokio::select! {
            _ = tokio::time::sleep(WAIT_POLL) => {}
            _ = cancel.cancelled() => {}
        }
    };

    let generation = inner.generation.fetch_add(1, Ordering::Relaxed) + 1;
    let assignment = Assignment::new(chosen.id.short(), generation);
    // `reserve_best` counted it; the guard gives the slot back when the
    // stage ends, however it ends.
    let _guard = InFlight {
        inner: inner.clone(),
        id: chosen.id.clone(),
    };
    let _ = lifecycle.transition(ExecutionPhase::Assigned, Some(assignment.clone()));
    tracing::info!(
        "stage {stage_name} → peer {} at {} (same code identity)",
        chosen.id.short(),
        chosen.conn.remote_address()
    );
    let started = Instant::now();

    // Follow the stage on the worker.
    let terminal = loop {
        tokio::select! {
            reply = read_msg::<StageReply>(&mut recv) => match reply {
                Ok(Some(StageReply::Running)) => {
                    let _ = lifecycle.transition(ExecutionPhase::Running, None);
                }
                Ok(Some(StageReply::Done(result))) => break Ok(*result),
                Ok(Some(StageReply::Failed(failure))) => break Err(Some(failure)),
                Ok(Some(StageReply::Cancelled { reason })) => {
                    break Err(Some(ExecutionFailure::disconnected(format!(
                        "peer {} stopped stage '{stage_name}': {reason}",
                        chosen.id.short()
                    ))));
                }
                Ok(Some(_)) => continue,
                Ok(None) | Err(_) => {
                    let why = match reply {
                        Err(e) => e.to_string(),
                        _ => "it closed the stream".into(),
                    };
                    break Err(Some(ExecutionFailure::disconnected(format!(
                        "lost peer {} while it ran stage '{stage_name}': {why}",
                        chosen.id.short()
                    ))));
                }
            },
            _ = cancel.cancelled() => {
                let _ = write_msg(&mut send, &StageRequest::Cancel {
                    reason: "the run was cancelled".into(),
                }).await;
                let _ = send.finish();
                // Wait briefly for the worker to confirm.
                let _ = tokio::time::timeout(CANCEL_GRACE, async {
                    while let Ok(Some(reply)) = read_msg::<StageReply>(&mut recv).await {
                        if matches!(reply, StageReply::Cancelled { .. } | StageReply::Done(_) | StageReply::Failed(_)) {
                            break;
                        }
                    }
                }).await;
                break Err(None);
            }
        }
    };
    let result = match terminal {
        Ok(result) => result,
        Err(None) => {
            let _ = lifecycle.finish(
                None,
                ExecutionTerminal::Cancelled {
                    reason: "cancelled".into(),
                },
            );
            return;
        }
        Err(Some(failure)) => {
            tracing::warn!(
                "stage {stage_name} failed on peer {}: {failure}",
                chosen.id.short()
            );
            inner.record(&chosen, false).await;
            let _ = lifecycle.finish(Some(&assignment), ExecutionTerminal::Failed { failure });
            return;
        }
    };
    // The result must come from the worker it was sent to, for this task.
    let worker_id = PeerId::from_pubkey(&chosen.key);
    let bad_result = if result.peer_id != worker_id {
        Some(format!(
            "the result names peer {}, not {}",
            result.peer_id.short(),
            worker_id.short()
        ))
    } else if result.task_id != dispatch.manifest.task_id {
        Some("the result is for a different task".to_string())
    } else if !verify(&chosen.key, &result.sign_payload(), &result.signature) {
        Some("the result signature does not verify against the worker's key".to_string())
    } else {
        None
    };
    if let Some(why) = bad_result {
        inner.record(&chosen, false).await;
        let _ = lifecycle.finish(
            Some(&assignment),
            ExecutionTerminal::Failed {
                failure: ExecutionFailure::artifact(format!(
                    "stage '{stage_name}' on peer {}: {why}",
                    chosen.id.short()
                )),
            },
        );
        return;
    }
    let _ = lifecycle.transition(ExecutionPhase::Running, None);
    let _ = lifecycle.transition(ExecutionPhase::DownloadingOutput, None);
    let fetch_started = Instant::now();
    let fetched = match read_stored(&inner.objects, result.content_id).await {
        Some(stored) => Ok(stored),
        None => {
            inner
                .objects
                .fetch_artifact(
                    &chosen.conn,
                    result.content_id,
                    request.deadline.hard_remaining(),
                )
                .await
        }
    };
    let stored = match fetched {
        Ok(stored) => stored,
        Err(e) => {
            inner.record(&chosen, false).await;
            let _ = lifecycle.finish(
                Some(&assignment),
                ExecutionTerminal::Failed {
                    failure: ExecutionFailure::transport(format!(
                        "fetch the output of '{stage_name}' from peer {}: {e}",
                        chosen.id.short()
                    )),
                },
            );
            return;
        }
    };
    tracing::info!(
        "stage {stage_name} ran on peer {} in {} ms ({} ms there); output {} bytes back in {} ms",
        chosen.id.short(),
        started.elapsed().as_millis(),
        result.wall_time_ms,
        stored.pack.len(),
        fetch_started.elapsed().as_millis()
    );
    inner.record(&chosen, true).await;
    inner.note_holds(&chosen.id, result.content_id);
    let _ = lifecycle.finish(
        Some(&assignment),
        ExecutionTerminal::Succeeded {
            artifact: ExecutionArtifact {
                content_id: result.content_id,
                stored: Some(stored),
            },
            wall_time_ms: result.wall_time_ms,
        },
    );
    let _ = send.finish();
}
