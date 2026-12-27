// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Client side of remote node execution over SSH (#144, P144-ssh).
//!
//! [`RemoteExecutor::run`] runs one plan node on an [`SshTarget`] through
//! `blut node-exec` there (protocol: [`crate::ssh::protocol`]):
//!
//! 1. spawn `<blut_bin> node-exec` over the [`Transport`] (one `ssh` process,
//!    no resident master);
//! 2. send `hello` with this binary's code identity, then the request;
//! 3. read the replies, skipping lines that are not protocol messages: a
//!    `hello_ack` with another code identity refuses the node, naming both
//!    digests; each `event` is re-emitted on the submitter's status hub (see
//!    below); `result` or `error` ends the node;
//! 4. close the remote's input (its end tells `node-exec` the client is done)
//!    and wait for the process.
//!
//! Cancelling the token ends the conversation the same way: the remote's
//! input closes, so `node-exec` cancels the node, stops its unit and exits.
//! Only a remote that has not exited [`STOP_GRACE`] later is killed (the
//! local `ssh` process dies and sshd closes the remote command's input).
//!
//! Forwarded events carry the submitter's node index. The remote's own
//! `stage_begin`, `stage_end`, `stage_failed`, `stage_skipped`,
//! `stage_pruned`, `stage_upstream_failed` and `stage_placed` are not
//! forwarded: the submitter's executor reports the node's begin, placement
//! and outcome itself. Each `stage_held` reason without a host gets the
//! target's host, so a remote hold reads `held by <rule>: ... on <host>`.
//!
//! [`RemoteExecutor::probe`] asks `node-exec --probe` what the target's host
//! admission says now about some needs, without taking a lease.
//!
//! An executor built with [`RemoteExecutor::named`] (from `[hosts.<name>]`,
//! P144-route) reports each target by its configured name, in events, holds
//! and errors alike, instead of by its ssh host.

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufRead, BufReader};
use tokio_util::sync::CancellationToken;

use crate::framework::artifact::ArtifactContentId;
use crate::framework::artifact_store::StoredArtifact;
use crate::framework::execution::{ExecutionFailure, ExecutionFailureKind};
use crate::framework::status::{StageEvent, StatusHub};
use crate::ssh::protocol::{
    self, ClientMsg, NodeExecRequest, ProbeReply, ProbeRequest, ProbeVerdict, RequestLine,
    ServerMsg,
};
use crate::ssh::transport::{self, ChildStdin, RemoteChild, SshTarget, Transport};

/// How long a probe may take, connection included, by default.
const DEFAULT_PROBE_TIMEOUT: Duration = Duration::from_secs(60);
/// How long a finished or killed child may take to exit before it is killed
/// (again) and abandoned.
const EXIT_GRACE: Duration = Duration::from_secs(10);
/// How long a node's remote gets, once its input is closed before the
/// result (a cancel or a failed conversation), to stop the node on its own
/// before it is killed: `node-exec` cancels the node and stops its unit,
/// whose own stop timeout is 10 s, then exits.
const STOP_GRACE: Duration = Duration::from_secs(10);
/// How much of the remote's standard error an error message keeps.
const STDERR_TAIL: usize = 2048;

/// Runs plan nodes on remote hosts over SSH.
pub(crate) struct RemoteExecutor {
    transport: Arc<dyn Transport>,
    targets: Vec<SshTarget>,
    /// The `[hosts.<name>]` each target was configured as, by position in
    /// `targets` (#144, P144-route); empty when the targets are unnamed.
    names: Vec<String>,
    code_identity: String,
    probe_timeout: Duration,
    stop_grace: Duration,
}

impl std::fmt::Debug for RemoteExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteExecutor")
            .field("transport", &self.transport)
            .field("targets", &self.targets)
            .field("names", &self.names)
            .field("code_identity", &self.code_identity)
            .finish_non_exhaustive()
    }
}

/// A node that ran remotely: its output and where it ran.
#[derive(Debug, Clone)]
pub(crate) struct NodeExecResult {
    /// The node's output, with every backing byte.
    pub output: StoredArtifact,
    /// The output's content id.
    pub content_id: ArtifactContentId,
    /// The target's host.
    #[cfg_attr(not(test), allow(dead_code))]
    pub host: String,
}

/// Why a remote node or probe did not succeed.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RemoteExecError {
    /// The process could not be started or talked to, or it ended without
    /// an answer (ssh could not connect, `blut` is missing there, ...).
    #[error("ssh host {host}: {message}")]
    Transport {
        /// The target's host.
        host: String,
        /// What happened, with the end of the remote's standard error.
        message: String,
    },
    /// The remote answered something that is not the protocol.
    #[error("ssh host {host}: node-exec protocol error: {message}")]
    Protocol {
        /// The target's host.
        host: String,
        /// What was wrong.
        message: String,
    },
    /// The remote runs a different build.
    #[error(
        "ssh host {host} runs other code: code identity {remote} there, {local} here; \
         run the same build on both"
    )]
    IdentityMismatch {
        /// The target's host.
        host: String,
        /// This binary's code identity digest.
        local: String,
        /// The remote binary's code identity digest.
        remote: String,
    },
    /// `node-exec` answered with an error: the node was refused, failed or
    /// could not be set up there.
    #[error("ssh host {host}: {message}")]
    Remote {
        /// The target's host.
        host: String,
        /// The remote's message.
        message: String,
    },
    /// The node was cancelled here.
    #[error("ssh host {host}: cancelled")]
    Cancelled {
        /// The target's host.
        host: String,
    },
}

impl RemoteExecError {
    /// The failure the executor's retry and error paths understand. Only a
    /// transport failure is retryable: another build or a refusal there
    /// stays the same on the next attempt.
    pub(crate) fn into_execution_failure(self) -> ExecutionFailure {
        let message = self.to_string();
        match self {
            Self::Transport { .. } => ExecutionFailure::transport(message),
            Self::Protocol { .. } => ExecutionFailure::protocol(message),
            Self::IdentityMismatch { .. } => ExecutionFailure::new(
                ExecutionFailureKind::Protocol,
                "EXECUTION_IDENTITY_MISMATCH",
                message,
            ),
            Self::Remote { .. } => {
                ExecutionFailure::new(ExecutionFailureKind::Stage, "EXECUTION_REMOTE", message)
            }
            Self::Cancelled { .. } => {
                ExecutionFailure::new(ExecutionFailureKind::Stage, "EXECUTION_CANCELLED", message)
            }
        }
    }
}

impl RemoteExecutor {
    /// Run nodes on `targets` through `transport`, as this binary's installed
    /// code identity.
    pub(crate) fn new(transport: Arc<dyn Transport>, targets: Vec<SshTarget>) -> Self {
        Self {
            transport,
            targets,
            names: Vec::new(),
            code_identity: protocol::identity_hex(crate::framework::code_identity::current_digest()),
            probe_timeout: DEFAULT_PROBE_TIMEOUT,
            stop_grace: STOP_GRACE,
        }
    }

    /// Run nodes on `named` targets (`[hosts.<name>]`, #144 P144-route)
    /// through `transport`. Events, holds and errors then name a target by
    /// its configured name, the name a node's `launch = "ssh:<name>"` uses.
    pub(crate) fn named(transport: Arc<dyn Transport>, named: Vec<(String, SshTarget)>) -> Self {
        let (names, targets) = named.into_iter().unzip();
        Self {
            names,
            ..Self::new(transport, targets)
        }
    }

    /// The target configured as `name`; for unnamed targets, the one whose
    /// host is `name`.
    #[cfg(test)]
    pub(crate) fn by_name(&self, name: &str) -> Option<&SshTarget> {
        if self.names.is_empty() {
            return self.target(name);
        }
        self.names
            .iter()
            .position(|candidate| candidate == name)
            .map(|at| &self.targets[at])
    }

    /// The name `target` was configured as, else its host.
    pub(crate) fn name_of<'a>(&'a self, target: &'a SshTarget) -> &'a str {
        self.targets
            .iter()
            .position(|candidate| candidate == target)
            .and_then(|at| self.names.get(at))
            .map_or(target.host.as_str(), String::as_str)
    }

    /// Every target with the name it reports under, in configured order.
    pub(crate) fn named_targets(&self) -> Vec<(String, SshTarget)> {
        self.targets
            .iter()
            .map(|target| (self.name_of(target).to_string(), target.clone()))
            .collect()
    }

    /// Present `code_identity` (a hex digest) instead of the installed one.
    #[cfg(test)]
    pub(crate) fn with_code_identity(mut self, code_identity: impl Into<String>) -> Self {
        self.code_identity = code_identity.into();
        self
    }

    /// Give a cancelled node's remote `grace` to stop on its own before it
    /// is killed ([`STOP_GRACE`] by default).
    #[cfg(test)]
    pub(crate) fn with_stop_grace(mut self, grace: Duration) -> Self {
        self.stop_grace = grace;
        self
    }

    /// The configured targets.
    #[cfg(test)]
    pub(crate) fn targets(&self) -> &[SshTarget] {
        &self.targets
    }

    /// The configured target for `host`.
    #[cfg(test)]
    pub(crate) fn target(&self, host: &str) -> Option<&SshTarget> {
        self.targets.iter().find(|target| target.host == host)
    }

    /// Run `request` on `target`, re-emitting its events on `status`. A
    /// cancelled `cancel` kills the remote process and returns
    /// [`RemoteExecError::Cancelled`].
    pub(crate) async fn run(
        &self,
        target: &SshTarget,
        request: &NodeExecRequest,
        status: &StatusHub,
        cancel: &CancellationToken,
    ) -> Result<NodeExecResult, RemoteExecError> {
        let host = self.name_of(target).to_string();
        let argv = vec![target.blut_bin.clone(), "node-exec".to_string()];
        let mut session = Session::start(self.transport.as_ref(), target, &host, &argv)?;
        let outcome = self
            .converse(target, request, status, cancel, &mut session)
            .await;
        let finished_ok = outcome.is_ok();
        let (code, stderr) = session.finish(finished_ok, self.stop_grace).await;
        outcome
            .map_err(|err| match err {
                RemoteExecError::Transport { host, message } => RemoteExecError::Transport {
                    host,
                    message: with_exit(message, code, &stderr),
                },
                other => other,
            })
            .map(|(output, content_id)| NodeExecResult {
                output,
                content_id,
                host,
            })
    }

    async fn converse(
        &self,
        target: &SshTarget,
        request: &NodeExecRequest,
        status: &StatusHub,
        cancel: &CancellationToken,
        session: &mut Session,
    ) -> Result<(StoredArtifact, ArtifactContentId), RemoteExecError> {
        let host = &self.name_of(target).to_string();
        // A write that fails (the remote already gave up) is not the error to
        // report: the remote's answer or its standard error says why.
        if let Some(stdin) = session.stdin.as_mut() {
            let hello = ClientMsg::Hello {
                code_identity: self.code_identity.clone(),
                protocol: protocol::PROTOCOL_VERSION,
            };
            if protocol::write_line(stdin, &hello).await.is_ok() {
                let _ = protocol::write_line(stdin, &RequestLine::new(request)).await;
            }
        }
        let mut buf = Vec::new();
        loop {
            let read = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Err(RemoteExecError::Cancelled { host: host.clone() });
                }
                read = protocol::read_line(&mut session.stdout, &mut buf) => read,
            };
            match read {
                Ok(true) => {}
                Ok(false) => {
                    return Err(RemoteExecError::Transport {
                        host: host.clone(),
                        message: "node-exec ended before the node's result".to_string(),
                    });
                }
                Err(e) => {
                    return Err(RemoteExecError::Protocol {
                        host: host.clone(),
                        message: e.to_string(),
                    });
                }
            }
            let Some(msg) = protocol::parse::<ServerMsg>(&buf) else {
                tracing::debug!(host = %host, line = %String::from_utf8_lossy(&buf), "node-exec: skipping a non-protocol line");
                continue;
            };
            match msg {
                ServerMsg::HelloAck { code_identity } => {
                    if code_identity != self.code_identity {
                        return Err(RemoteExecError::IdentityMismatch {
                            host: host.clone(),
                            local: self.code_identity.clone(),
                            remote: code_identity,
                        });
                    }
                }
                ServerMsg::Event { event } => {
                    if let Some(event) = localize(event, request.node_idx, host) {
                        status.emit(event);
                    }
                }
                ServerMsg::Result { output, content_id } => {
                    if output.manifest.content_id != content_id {
                        return Err(RemoteExecError::Protocol {
                            host: host.clone(),
                            message: format!(
                                "result content id {content_id} does not match its output's {}",
                                output.manifest.content_id
                            ),
                        });
                    }
                    return Ok((output, content_id));
                }
                ServerMsg::Error { message } => {
                    return Err(RemoteExecError::Remote {
                        host: host.clone(),
                        message,
                    });
                }
            }
        }
    }

    /// Ask `target`'s host admission about `request` now. Holds without a
    /// host get the target's host.
    pub(crate) async fn probe(
        &self,
        target: &SshTarget,
        request: &ProbeRequest,
    ) -> Result<ProbeVerdict, RemoteExecError> {
        let host = self.name_of(target).to_string();
        let argv = vec![
            target.blut_bin.clone(),
            "node-exec".to_string(),
            "--probe".to_string(),
        ];
        let mut session = Session::start(self.transport.as_ref(), target, &host, &argv)?;
        let asked = async {
            if let Some(mut stdin) = session.stdin.take() {
                let _ = protocol::write_line(&mut stdin, request).await;
            }
            let mut buf = Vec::new();
            loop {
                match protocol::read_line(&mut session.stdout, &mut buf).await {
                    Ok(true) => {
                        if let Some(reply) = protocol::parse::<ProbeReply>(&buf) {
                            return Ok(reply);
                        }
                    }
                    Ok(false) => {
                        return Err(RemoteExecError::Transport {
                            host: host.clone(),
                            message: "node-exec --probe ended without a reply".to_string(),
                        });
                    }
                    Err(e) => {
                        return Err(RemoteExecError::Protocol {
                            host: host.clone(),
                            message: e.to_string(),
                        });
                    }
                }
            }
        };
        let reply = match tokio::time::timeout(self.probe_timeout, asked).await {
            Ok(reply) => reply,
            Err(_) => Err(RemoteExecError::Transport {
                host: host.clone(),
                message: format!(
                    "node-exec --probe gave no reply within {:?}",
                    self.probe_timeout
                ),
            }),
        };
        // A probe takes no lease and starts nothing there: nothing to stop.
        let (code, stderr) = session.finish(reply.is_ok(), Duration::ZERO).await;
        let reply = reply.map_err(|err| match err {
            RemoteExecError::Transport { host, message } => RemoteExecError::Transport {
                host,
                message: with_exit(message, code, &stderr),
            },
            other => other,
        })?;
        if reply.code_identity != self.code_identity {
            return Err(RemoteExecError::IdentityMismatch {
                host,
                local: self.code_identity.clone(),
                remote: reply.code_identity,
            });
        }
        Ok(match reply.verdict {
            ProbeVerdict::Hold { hold } => ProbeVerdict::Hold {
                hold: hold
                    .into_iter()
                    .map(|reason| stamp_host(reason, &host))
                    .collect(),
            },
            other => other,
        })
    }
}

impl RemoteExecutor {
    /// Send `tree` (a node's checkout, `sync = "git"`) to `target`, which
    /// unpacks it at the same path unless it holds that commit there
    /// already (`node-exec --receive-tree`, [`crate::ssh::tree`]). The tree's
    /// judgement is asked again first: one no longer Open here (or never
    /// judged) is not sent. A refusal, here or there, is a
    /// [`RemoteExecError::Remote`]; a host that keeps another commit there
    /// for a node answers [`TreeResult::Busy`](crate::ssh::tree::TreeResult::Busy).
    /// With the result comes the pin the node names when it starts.
    pub(crate) async fn ship_tree(
        &self,
        target: &SshTarget,
        tree: &crate::ssh::tree::TreeShip,
    ) -> Result<(crate::ssh::tree::TreeResult, Option<String>), RemoteExecError> {
        use crate::ssh::tree::{TreeReply, TreeResult};
        use tokio::io::AsyncWriteExt;
        let host = self.name_of(target).to_string();
        // What leaves is judged again now: the registry may have moved since
        // the tree was judged. A tree never judged never leaves.
        let leaves = match &tree.judged {
            Some(judged) => crate::custody::gate::may_leave_off_thread(judged.clone()).await,
            None => false,
        };
        if !leaves {
            return Err(RemoteExecError::Remote {
                host,
                message: format!(
                    "the checkout {} is no longer Open by this host's stores, and only Open \
                     data leaves it; nothing was sent",
                    tree.path.display()
                ),
            });
        }
        let path = tree.path.to_str().ok_or_else(|| RemoteExecError::Remote {
            host: host.clone(),
            message: format!("{} is not UTF-8", tree.path.display()),
        })?;
        let argv = vec![
            target.blut_bin.clone(),
            "node-exec".to_string(),
            "--receive-tree".to_string(),
            path.to_string(),
            "--commit".to_string(),
            tree.commit.clone(),
        ];
        let mut session = Session::start(self.transport.as_ref(), target, &host, &argv)?;
        let stdin = session.stdin.take();
        // The archive goes while the reply is read: a host that refuses
        // answers without reading it.
        let send = async move {
            if let Some(mut stdin) = stdin {
                let _ = stdin.write_all(&tree.archive).await;
                let _ = stdin.shutdown().await;
            }
        };
        let stdout = &mut session.stdout;
        let read = async {
            let mut buf = Vec::new();
            loop {
                match protocol::read_line(stdout, &mut buf).await {
                    Ok(true) => {
                        if let Some(reply) = protocol::parse::<TreeReply>(&buf) {
                            return Ok(reply);
                        }
                    }
                    Ok(false) => {
                        return Err(RemoteExecError::Transport {
                            host: host.clone(),
                            message: "node-exec --receive-tree ended without a reply".into(),
                        });
                    }
                    Err(e) => {
                        return Err(RemoteExecError::Protocol {
                            host: host.clone(),
                            message: e.to_string(),
                        });
                    }
                }
            }
        };
        let replied = tokio::time::timeout(TREE_TIMEOUT, async {
            let ((), reply) = tokio::join!(send, read);
            reply
        })
        .await
        .unwrap_or_else(|_| {
            Err(RemoteExecError::Transport {
                host: host.clone(),
                message: format!("node-exec --receive-tree gave no reply within {TREE_TIMEOUT:?}"),
            })
        });
        let (code, stderr) = session.finish(replied.is_ok(), Duration::ZERO).await;
        let reply = replied.map_err(|err| match err {
            RemoteExecError::Transport { host, message } => RemoteExecError::Transport {
                host,
                message: with_exit(message, code, &stderr),
            },
            other => other,
        })?;
        if reply.code_identity != self.code_identity {
            return Err(RemoteExecError::IdentityMismatch {
                host,
                local: self.code_identity.clone(),
                remote: reply.code_identity,
            });
        }
        match reply.result {
            TreeResult::Refused { message } => Err(RemoteExecError::Remote {
                host,
                message: format!("the checkout {path} was not received: {message}"),
            }),
            other => Ok((other, reply.pin)),
        }
    }
}

/// How long sending a checkout may take, connection included.
const TREE_TIMEOUT: Duration = Duration::from_secs(600);

/// One remote process and its streams.
struct Session {
    child: Box<dyn RemoteChild>,
    stdin: Option<ChildStdin>,
    stdout: BufReader<transport::ChildOutput>,
    stderr: Option<tokio::task::JoinHandle<String>>,
}

impl Session {
    fn start(
        transport: &dyn Transport,
        target: &SshTarget,
        host: &str,
        argv: &[String],
    ) -> Result<Self, RemoteExecError> {
        let failed = |message: String| RemoteExecError::Transport {
            host: host.to_string(),
            message,
        };
        let mut child = transport
            .spawn(target, argv)
            .map_err(|e| failed(format!("{e:#}")))?;
        let stdin = child.stdin();
        let stdout = child
            .stdout()
            .ok_or_else(|| failed("the remote process has no standard output".into()))?;
        let stderr = child
            .stderr()
            .map(|stderr| tokio::spawn(transport::read_tail(stderr, STDERR_TAIL)));
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr,
        })
    }

    /// Close the remote's input and wait for it to exit, reading and
    /// dropping what it still writes. A finished conversation gives it
    /// [`EXIT_GRACE`]; an unfinished one gives it `stop_grace` to act on the
    /// end of its input (`node-exec` cancels the node and stops its unit).
    /// Then it is killed, and abandoned if it still has not exited
    /// [`EXIT_GRACE`] later. The exit code (if any) and the end of its
    /// standard error.
    async fn finish(mut self, finished: bool, stop_grace: Duration) -> (Option<i32>, String) {
        drop(self.stdin.take());
        let grace = if finished { EXIT_GRACE } else { stop_grace };
        let exited =
            tokio::time::timeout(grace, wait_draining(self.child.as_mut(), &mut self.stdout)).await;
        let code = match exited {
            Ok(Ok(code)) => code,
            Ok(Err(e)) => {
                tracing::debug!("node-exec: wait: {e}");
                let _ = self.child.kill();
                None
            }
            Err(_) => {
                if let Err(e) = self.child.kill() {
                    tracing::debug!("node-exec: kill: {e}");
                }
                tokio::time::timeout(EXIT_GRACE, self.child.wait())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten()
            }
        };
        drain(&mut self.stdout).await;
        let stderr = match self.stderr.take() {
            Some(task) => tokio::time::timeout(EXIT_GRACE, task)
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default(),
            None => String::new(),
        };
        (code, stderr)
    }
}

/// Wait for `child` to exit while reading and dropping its output, so a
/// remote that reports on its way out never blocks on a full pipe.
async fn wait_draining<R: AsyncBufRead + Unpin>(
    child: &mut dyn RemoteChild,
    stdout: &mut R,
) -> std::io::Result<Option<i32>> {
    let mut buf = Vec::new();
    let mut open = true;
    let wait = child.wait();
    tokio::pin!(wait);
    loop {
        tokio::select! {
            code = &mut wait => return code,
            read = protocol::read_line(stdout, &mut buf), if open => {
                open = matches!(read, Ok(true));
            }
        }
    }
}

/// Read what is left of `stdout` (bounded), so the writer never blocks on a
/// full pipe while it exits.
async fn drain<R: AsyncBufRead + Unpin>(stdout: &mut R) {
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(1), async {
        while matches!(protocol::read_line(stdout, &mut buf).await, Ok(true)) {}
    })
    .await;
}

fn with_exit(message: String, code: Option<i32>, stderr: &str) -> String {
    let mut out = message;
    match code {
        Some(code) => out.push_str(&format!(" (exit {code})")),
        None => out.push_str(" (no exit code)"),
    }
    if !stderr.is_empty() {
        out.push_str(": ");
        out.push_str(stderr);
    }
    out
}

fn stamp_host(
    reason: blut_types::admission::HoldReason,
    host: &str,
) -> blut_types::admission::HoldReason {
    if reason.host.is_some() {
        reason
    } else {
        reason.with_host(host)
    }
}

/// `event` as the submitter reports it for node `node_idx` placed on `host`,
/// or `None` when the submitter's executor reports it itself.
fn localize(event: StageEvent, node_idx: u32, host: &str) -> Option<StageEvent> {
    use StageEvent::*;
    Some(match event {
        StageBegin { .. }
        | StageEnd { .. }
        | StageSkipped { .. }
        | StageFailed { .. }
        | StagePruned { .. }
        | StageUpstreamFailed { .. }
        | StagePlaced { .. } => return None,
        StageIoConfigured {
            stage_name,
            profile,
            ..
        } => StageIoConfigured {
            node_idx,
            stage_name,
            profile,
        },
        StageBlocked {
            stage_name,
            resource,
            ..
        } => StageBlocked {
            node_idx,
            stage_name,
            resource,
        },
        StageStep {
            stage_name, update, ..
        } => StageStep {
            node_idx,
            stage_name,
            update,
        },
        StepGap { dropped } => StepGap { dropped },
        Telemetry { record } => Telemetry { record },
        StageRetrying {
            stage_name,
            attempt,
            max_attempts,
            error,
            backoff_ms,
            ..
        } => StageRetrying {
            node_idx,
            stage_name,
            attempt,
            max_attempts,
            error,
            backoff_ms,
        },
        StageCheckpoint {
            stage_name,
            attempt,
            action,
            step,
            detail,
            ..
        } => StageCheckpoint {
            node_idx,
            stage_name,
            attempt,
            action,
            step,
            detail,
        },
        StageHeld {
            stage_name, hold, ..
        } => StageHeld {
            node_idx,
            stage_name,
            hold: hold
                .into_iter()
                .map(|reason| stamp_host(reason, host))
                .collect(),
        },
        StageAdmitted {
            stage_name,
            waited_ms,
            grant,
            profile,
            ..
        } => StageAdmitted {
            node_idx,
            stage_name,
            waited_ms,
            grant,
            // The host's own text: kept only when it is a profile name the
            // run history may file the run under (PT-EST).
            profile: profile.filter(|p| crate::broker::history::accepted_profile(p).is_some()),
        },
        StagePaused {
            stage_name, reason, ..
        } => StagePaused {
            node_idx,
            stage_name,
            reason,
        },
        StageResumed {
            stage_name,
            paused_ms,
            ..
        } => StageResumed {
            node_idx,
            stage_name,
            paused_ms,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::{HoldKind, HoldReason};

    #[test]
    fn events_take_the_submitters_node_index_and_holds_the_host() {
        let held = localize(
            StageEvent::StageHeld {
                node_idx: 0,
                stage_name: "s".into(),
                hold: vec![
                    HoldReason::new("a", HoldKind::Ambient),
                    HoldReason::new("b", HoldKind::Ambient).with_host("elsewhere"),
                ],
            },
            9,
            "gpu-box",
        );
        match held {
            Some(StageEvent::StageHeld { node_idx, hold, .. }) => {
                assert_eq!(node_idx, 9);
                assert_eq!(hold[0].host.as_deref(), Some("gpu-box"));
                assert_eq!(hold[1].host.as_deref(), Some("elsewhere"));
            }
            other => panic!("{other:?}"),
        }
        assert!(
            localize(
                StageEvent::StageFailed {
                    node_idx: 0,
                    stage_name: "s".into(),
                    error: "e".into(),
                    failure: None,
                },
                9,
                "h"
            )
            .is_none()
        );
        assert!(matches!(
            localize(
                StageEvent::StageStep {
                    node_idx: 0,
                    stage_name: "s".into(),
                    update: serde_json::json!({"loss": 1}),
                },
                4,
                "h"
            ),
            Some(StageEvent::StageStep { node_idx: 4, .. })
        ));
    }

    /// PT-EST: an SSH host's `stage_admitted` names the profile it admitted
    /// the node under, and the run history files the run under it. The text
    /// is the host's, so only a profile name passes.
    #[test]
    fn a_forwarded_admission_keeps_only_a_profile_name() {
        let admitted = |profile: &str| match localize(
            StageEvent::StageAdmitted {
                node_idx: 0,
                stage_name: "s".into(),
                waited_ms: 3,
                grant: None,
                profile: Some(profile.to_string()),
            },
            5,
            "h",
        ) {
            Some(StageEvent::StageAdmitted {
                node_idx: 5,
                waited_ms: 3,
                profile,
                ..
            }) => profile,
            other => panic!("{other:?}"),
        };
        assert_eq!(admitted("away").as_deref(), Some("away"));
        assert_eq!(admitted("game_2").as_deref(), Some("game_2"));
        for bad in ["", "Away", "\u{1b}[2Jaway", "a\nb", &"x".repeat(65)] {
            assert_eq!(admitted(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn errors_map_to_execution_failures() {
        let host = || "h".to_string();
        let transport = RemoteExecError::Transport {
            host: host(),
            message: "m".into(),
        }
        .into_execution_failure();
        assert!(transport.retryable);
        let mismatch = RemoteExecError::IdentityMismatch {
            host: host(),
            local: "a".into(),
            remote: "b".into(),
        }
        .into_execution_failure();
        assert!(mismatch.message.contains('a') && mismatch.message.contains('b'));
        assert!(!mismatch.retryable);
        assert_eq!(mismatch.code, "EXECUTION_IDENTITY_MISMATCH");
        let remote = RemoteExecError::Remote {
            host: host(),
            message: "stage failed".into(),
        }
        .into_execution_failure();
        assert!(!remote.retryable);
        assert_eq!(remote.code, "EXECUTION_REMOTE");
    }

    #[test]
    fn transport_errors_carry_the_exit_and_stderr() {
        assert_eq!(
            with_exit("ended".into(), Some(255), "Permission denied (publickey)."),
            "ended (exit 255): Permission denied (publickey)."
        );
        assert_eq!(with_exit("ended".into(), None, ""), "ended (no exit code)");
    }
}
