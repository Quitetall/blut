// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SSH transport for remote node execution (#144, P144-ssh): one `ssh`
//! process per call with `ControlPersist=no` (no resident master), the
//! program overridable by `BLUT_SSH_PROGRAM`.
//!
//! - [`transport`]: [`SshTarget`](transport::SshTarget), the
//!   [`Transport`](transport::Transport) seam, the real
//!   [`ProcessTransport`](transport::ProcessTransport) and POSIX quoting.
//! - [`protocol`]: the newline-delimited JSON `blut node-exec` speaks.
//! - This module: the server side of `blut node-exec` ([`run_node_exec`]),
//!   which the hidden CLI command runs on the remote host. It lives here, not
//!   in `cli::node_exec`, so the in-crate loopback transport can run it.
//! - [`crate::framework::remote_exec`]: the client side.
//!
//! A remote node is admitted by the remote host itself: `node-exec` builds its
//! admission from that host's `broker.toml`
//! ([`broker::host_admission::configured`](crate::broker::host_admission::configured)),
//! so the node waits in that host's queue under that host's rules and ledger,
//! and runs in that host's slice for its class. It runs as a one-node plan in
//! a job directory of its own under that host's jobs directory, named
//! `<job_id>.n<node_idx>` (`.1`, `.2`, ... when that exists already).

pub(crate) mod protocol;
pub(crate) mod refusal;
pub(crate) mod transport;
pub(crate) mod tree;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use tokio::io::{AsyncBufRead, AsyncWrite, AsyncWriteExt};

use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostVerdict};
use crate::framework::artifact::ArtifactContentId;
use crate::framework::artifact_store::{ArtifactRole, StoredArtifact};
use crate::framework::cookbook::Catalog;
use crate::framework::execution::DataClassification;
use crate::framework::stage::{ErasedArtifact, StagePlacement};
use crate::framework::status::StageEvent;

pub(crate) use protocol::{NodeExecRequest, ProbeRequest, ProbeVerdict};

use protocol::{ClientMsg, ProbeReply, ServerMsg, read_line, write_line};

/// The job id a probe's admission query carries.
const PROBE_JOB_ID: &str = "node-exec-probe";

/// What `blut node-exec` serves with: the host's admission, its broker config
/// (for the class's slice), where job directories go, the host's name, its
/// code identity and the judge of its own stores.
#[derive(Clone)]
pub(crate) struct ServeConfig {
    /// The host's composed admission layers; `None` admits every node.
    pub admission: Option<Arc<dyn HostAdmission>>,
    /// The host's `broker.toml`, for the slice of each class.
    pub broker: Option<crate::config::broker::BrokerConfig>,
    /// Where each node's job directory is created.
    pub jobs_root: PathBuf,
    /// This host's name, for messages and probe replies.
    pub host: String,
    /// Hex digest of this binary's code identity.
    pub code_identity: String,
    /// The judge of this host's own stores and filesystem: what a node names
    /// here is judged here (docs/EXPORT_BOUNDARY.md §4.3).
    pub judge: Arc<dyn crate::custody::gate::LaunchJudge>,
    /// The index of the trees this host received ([`tree`]), which each
    /// receive prunes by `[trees]`.
    pub tree_index: PathBuf,
}

impl std::fmt::Debug for ServeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServeConfig")
            .field("admission", &self.admission.as_ref().map(|a| a.name()))
            .field("jobs_root", &self.jobs_root)
            .field("host", &self.host)
            .field("code_identity", &self.code_identity)
            .finish_non_exhaustive()
    }
}

impl ServeConfig {
    /// This host's configuration: admission from `broker.toml`, the jobs
    /// directory, the host name, the installed code identity and the judge
    /// of this host's stores.
    pub(crate) fn from_host() -> Result<Self> {
        let configured = crate::broker::host_admission::configured()
            .map_err(|e| anyhow!("host admission: {e}"))?;
        let broker = crate::config::broker::load().map_err(|e| anyhow!("{e}"))?;
        let jobs_root = crate::paths::jobs_dir().map_err(|e| anyhow!("{e}"))?;
        let tree_index = crate::paths::locate_admission_state_dir()
            .map_err(|e| anyhow!("{e}"))?
            .join("received-trees");
        Ok(Self {
            admission: configured.admission,
            broker: Some(broker),
            jobs_root,
            host: crate::host_identity::hostname(),
            code_identity: protocol::identity_hex(crate::framework::code_identity::current_digest()),
            judge: crate::custody::gate::launch_judge(),
            tree_index,
        })
    }
}

/// Serve one `blut node-exec` call: a probe when `probe`, else one node.
/// `reader` is the caller's input and `writer` the protocol output, which
/// starts with an empty line.
pub(crate) async fn run_node_exec<R, W>(
    probe: bool,
    reader: R,
    writer: W,
    reg: &Catalog,
    cfg: &ServeConfig,
) -> Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    let mut writer = writer;
    // Output starts on a line of its own, so whatever the remote login
    // printed without a final newline (a banner, a test harness's `test
    // name ... `) never runs into the first message.
    writer.write_all(b"\n").await?;
    if probe {
        serve_probe(reader, writer, cfg).await
    } else {
        serve(reader, writer, reg, cfg).await
    }
}

/// Answer one probe: read a [`ProbeRequest`] line, ask the host admission once
/// (taking no lease and filing nothing), write a [`ProbeReply`] line.
pub(crate) async fn serve_probe<R, W>(mut reader: R, mut writer: W, cfg: &ServeConfig) -> Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    let mut buf = Vec::new();
    let request: ProbeRequest = loop {
        if !read_line(&mut reader, &mut buf).await? {
            bail!("node-exec --probe: no request on stdin");
        }
        if buf.trim_ascii().is_empty() {
            continue;
        }
        break serde_json::from_slice(&buf)
            .map_err(|e| anyhow!("node-exec --probe: not a probe request: {e}"))?;
    };
    let reply = ProbeReply {
        code_identity: cfg.code_identity.clone(),
        host: cfg.host.clone(),
        verdict: probe_verdict(cfg.admission.as_deref(), &request),
    };
    write_line(&mut writer, &reply).await?;
    Ok(())
}

/// What `admission` says about `request` now. The lease of an admit is
/// dropped at once.
fn probe_verdict(admission: Option<&dyn HostAdmission>, request: &ProbeRequest) -> ProbeVerdict {
    let Some(admission) = admission else {
        return ProbeVerdict::Admit {
            grant: None,
            running: None,
        };
    };
    // Counted before the probe's own lease exists.
    let running = crate::broker::placement::leases_here();
    let query = AdmissionQuery::new(PROBE_JOB_ID, 0, "probe")
        .with_needs(request.needs.clone())
        .with_class(request.class);
    let verdict = match admission.try_admit(&query, &[]) {
        HostVerdict::Admit(lease) => ProbeVerdict::Admit {
            grant: lease.grant.clone(),
            running,
        },
        HostVerdict::Hold(hold) => ProbeVerdict::Hold { hold },
        HostVerdict::Refuse(message) | HostVerdict::Cancel(message) => {
            ProbeVerdict::Refuse { message }
        }
    };
    admission.withdraw(&query);
    verdict
}

/// Serve one node (see [`protocol`]): check the client's code identity, run
/// the request as a one-node plan under the host's admission while streaming
/// its events, and answer with the output or an error. End of input before
/// the result cancels the node. Returns an error whenever it answered with
/// one.
pub(crate) async fn serve<R, W>(
    mut reader: R,
    mut writer: W,
    reg: &Catalog,
    cfg: &ServeConfig,
) -> Result<()>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    let mut buf = Vec::new();
    let (client_identity, client_protocol) = match next_client_msg(&mut reader, &mut buf).await? {
        Some(ClientMsg::Hello {
            code_identity,
            protocol,
        }) => (code_identity, protocol),
        other => {
            return refuse(
                &mut writer,
                format!("node-exec: expected hello first, got {}", describe(&other)),
            )
            .await;
        }
    };
    write_line(
        &mut writer,
        &ServerMsg::HelloAck {
            code_identity: cfg.code_identity.clone(),
        },
    )
    .await?;
    if client_protocol != protocol::PROTOCOL_VERSION {
        return refuse(
            &mut writer,
            format!(
                "node-exec protocol {client_protocol} is not supported on {} (it speaks {})",
                cfg.host,
                protocol::PROTOCOL_VERSION
            ),
        )
        .await;
    }
    if client_identity != cfg.code_identity {
        return refuse(
            &mut writer,
            format!(
                "code identity mismatch: the submitter runs {client_identity}, {} runs {}; \
                 run the same build on both",
                cfg.host, cfg.code_identity
            ),
        )
        .await;
    }
    let request = match next_client_msg(&mut reader, &mut buf).await? {
        Some(ClientMsg::NodeExecRequest(request)) => *request,
        other => {
            return refuse(
                &mut writer,
                format!(
                    "node-exec: expected node_exec_request, got {}",
                    describe(&other)
                ),
            )
            .await;
        }
    };
    tracing::info!(
        job = %request.job_id,
        node = request.node_idx,
        stage = %request.stage,
        "node-exec: running a remote node"
    );
    match run_request(&mut reader, &mut writer, reg, cfg, request).await {
        Ok((output, content_id)) => {
            write_line(&mut writer, &ServerMsg::Result { output, content_id }).await?;
            Ok(())
        }
        Err(message) => refuse(&mut writer, message).await,
    }
}

/// Answer `message` as an [`ServerMsg::Error`] and return it as the error.
async fn refuse<W: AsyncWrite + Unpin + Send>(writer: &mut W, message: String) -> Result<()> {
    // The client may be gone; the message is still returned.
    let _ = write_line(
        writer,
        &ServerMsg::Error {
            message: message.clone(),
        },
    )
    .await;
    Err(anyhow!(message))
}

fn describe(msg: &Option<ClientMsg>) -> &'static str {
    match msg {
        None => "end of input",
        Some(ClientMsg::Hello { .. }) => "hello",
        Some(ClientMsg::NodeExecRequest(_)) => "node_exec_request",
    }
}

/// The next client message, skipping blank lines; `None` at end of input.
async fn next_client_msg<R: AsyncBufRead + Unpin + Send>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<Option<ClientMsg>> {
    loop {
        if !read_line(reader, buf).await? {
            return Ok(None);
        }
        if buf.trim_ascii().is_empty() {
            continue;
        }
        return serde_json::from_slice(buf)
            .map(Some)
            .map_err(|e| anyhow!("node-exec: not a protocol message: {e}"));
    }
}

/// A job id is used as a directory name: ASCII letters, digits, `.`, `_`
/// and `-`, not starting with `.` or `-`, at most 128 bytes.
fn check_job_id(job_id: &str) -> Result<(), String> {
    let ok = !job_id.is_empty()
        && job_id.len() <= 128
        && !job_id.starts_with(['.', '-'])
        && job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "job id '{}' is not a plain name (letters, digits, '.', '_', '-')",
            job_id.escape_debug()
        ))
    }
}

/// Create `<root>/<job_id>.n<node_idx>`, or the first free `.1`, `.2`, ...
/// suffix of it.
/// Keep why this host refused `request` (`refused`, for `verdict`) on this
/// host: in the node's job directory `dir`, or one made for it. The
/// submitter is told only the verdict line, whose reason codes say what
/// kind of reasons they are and which names that directory for
/// `blut export why` here; the reasons themselves, with the leaves they are
/// about, never leave this host.
fn record_refusal(
    cfg: &ServeConfig,
    request: &NodeExecRequest,
    refused: refusal::Refused,
    verdict: &crate::custody::Verdict,
    dir: Option<&Path>,
) -> String {
    let record = refusal::Refusal::new(
        &request.job_id,
        request.node_idx,
        &request.stage,
        refused,
        verdict,
        &request.args,
    );
    let written = match dir {
        Some(dir) => Ok(dir.to_path_buf()),
        None => create_job_dir(&cfg.jobs_root, &request.job_id, request.node_idx),
    }
    .and_then(|dir| {
        record
            .write_in(&dir)
            .map(|()| dir)
            .map_err(|e| e.to_string())
    });
    match written {
        Ok(dir) => {
            let name = dir
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            verdict.stderr_line(&name)
        }
        Err(error) => {
            tracing::warn!(
                "node-exec: why node {} of job {} was refused could not be kept: {error}",
                request.node_idx,
                request.job_id
            );
            verdict
                .stderr_line(&request.job_id)
                .replace("; blut export why", "; not recorded here; blut export why")
        }
    }
}

fn create_job_dir(root: &Path, job_id: &str, node_idx: u32) -> Result<PathBuf, String> {
    std::fs::create_dir_all(root).map_err(|e| format!("create {}: {e}", root.display()))?;
    let base = format!("{job_id}.n{node_idx}");
    for attempt in 0..1000u32 {
        let name = if attempt == 0 {
            base.clone()
        } else {
            format!("{base}.{attempt}")
        };
        let dir = root.join(name);
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create {}: {e}", dir.display())),
        }
    }
    Err(format!(
        "no free job directory for {base} under {}",
        root.display()
    ))
}

/// Run `request` as a one-node plan; the output and its content id, or the
/// message to answer with.
async fn run_request<R, W>(
    reader: &mut R,
    writer: &mut W,
    reg: &Catalog,
    cfg: &ServeConfig,
    request: NodeExecRequest,
) -> Result<(StoredArtifact, ArtifactContentId), String>
where
    R: AsyncBufRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    use crate::framework::plan::CompiledPlan;
    use crate::framework::resource::Resource;

    check_job_id(&request.job_id)?;
    let stage = reg.instantiate_stage(&request.stage).map_err(|e| {
        e.describe("stage", || {
            format!(
                "no stage named '{}' is registered on {}",
                request.stage, cfg.host
            )
        })
    })?;
    stage
        .check_args(&request.args)
        .map_err(|e| format!("stage '{}': {e}", request.stage))?;
    // Restricted data never leaves the host that holds it, whatever the
    // submitter decided; this is the second, independent check.
    if matches!(
        stage.placement_erased(&request.args),
        StagePlacement::Remote {
            data_class: DataClassification::Restricted
        }
    ) {
        return Err(format!(
            "stage '{}' handles restricted data, which never runs on another host",
            request.stage
        ));
    }
    // Nor does a node of a job whose tenant or effective custody is not
    // Open, or that names no custody record, whatever the submitter decided:
    // the same second check (docs/EXPORT_BOUNDARY.md §4.3).
    if !blut_types::trust::custody_allows_off_box(&request.tenant, request.custody) {
        return Err(format!(
            "job {}'s tenant or custody is restricted, and restricted data never runs on \
             another host",
            request.job_id
        ));
    }
    let Some(origin_record) = request.origin_record.as_deref() else {
        return Err(format!(
            "job {} names no custody record, and only an Open job's node runs on another host",
            request.job_id
        ));
    };
    // The origin judged the node by its own stores. What it names, and the
    // environment values its stage is handed here, are judged by this
    // host's: a path or a variable that is open there may name what is
    // restricted here, and restricted data never leaves the host that
    // holds it. The judgement is asked again while the node's events go
    // back and right before its output does.
    let judged = {
        let judge = cfg.judge.clone();
        let stage_name = request.stage.clone();
        let args = request.args.clone();
        let tenant = request.tenant.clone();
        // The node's job here is its own directory, `<job_id>.n<node_idx>`:
        // judged under the origin's id, that directory (a base) was the
        // directory of another job, which no store here holds Open.
        let node_job = format!("{}.n{}", request.job_id, request.node_idx);
        let scope = crate::custody::JobScope {
            job_dir: cfg.jobs_root.join(&node_job),
            job_id: node_job,
        };
        tokio::task::spawn_blocking(move || {
            Arc::new(crate::custody::gate::HostJudged::remote_node(
                judge,
                &stage_name,
                &args,
                &tenant,
                &scope,
            ))
        })
        .await
        .map_err(|e| format!("judge the node on {}: {e}", cfg.host))?
    };
    let verdict = judged.verdict();
    if verdict != crate::custody::Verdict::Open {
        let line = record_refusal(cfg, &request, refusal::Refused::Node, &verdict, None);
        return Err(format!(
            "stage '{}' of job {} is not Open by {}'s own stores ({line}), and restricted \
             data never leaves the host that holds it",
            request.stage, request.job_id, cfg.host,
        ));
    }
    let input = match &request.input {
        Some(_) => None,
        None => {
            let kind = stage.input_kind();
            if kind != "()" && kind != crate::framework::upstream::ANY_UPSTREAM_KIND {
                return Err(format!(
                    "stage '{}' takes '{kind}', but the request carries no input",
                    request.stage
                ));
            }
            Some(ErasedArtifact::from_typed(&()).map_err(|e| format!("graph input: {e}"))?)
        }
    };
    // The checkout the node was sent with stays at its commit while the
    // node runs; a node whose tree was replaced since is not run.
    let _tree_hold = match request.tree.clone() {
        Some(tree) => {
            let host = cfg.host.clone();
            Some(
                tokio::task::spawn_blocking(move || tree::hold_for_node(&tree, &host))
                    .await
                    .map_err(|e| format!("hold the checkout: {e}"))??,
            )
        }
        None => None,
    };
    let job_dir = create_job_dir(&cfg.jobs_root, &request.job_id, request.node_idx)?;
    // The node's directory points at the origin's custody record
    // (`custody.remote.json`). It has no record of its own, so this host's
    // exports and sidecars withhold it: this host cannot judge the origin's
    // registry.
    crate::custody::gate::RemoteCustody::new(&request.job_id, origin_record, &request.tenant)
        .write_in(&job_dir)
        .map_err(|e| format!("record the custody of {}: {e}", job_dir.display()))?;
    let input = match (input, &request.input) {
        (Some(unit), _) => unit,
        (None, Some(stored)) => crate::framework::artifact_store::restore(
            &*stage,
            stored,
            &job_dir.join("_input"),
            ArtifactRole::Input,
            stored.manifest.semantic_content_id(),
        )
        .map_err(|e| format!("input of stage '{}': {e}", request.stage))?,
        (None, None) => unreachable!("a request without input took the unit graph input"),
    };
    let mut plan = CompiledPlan::from_erased_template(
        &input.kind,
        vec![(stage.clone(), request.args.clone())],
        Vec::new(),
    )
    .map_err(|e| format!("stage '{}': {e}", request.stage))?
    .instantiate(format!("node-exec:{}", request.stage));
    plan.initial.insert(0, input);
    if let Some(needs) = &request.needs {
        plan.apply_default_needs(needs);
    }
    if let Some(timeout) = request.timeout {
        plan.nodes[0].timeout = Some(timeout);
    }

    let mut ctx = crate::framework::ExecCtx::new(job_dir.clone())
        .with_tenant(request.tenant.clone())
        .with_class(request.class)
        .with_host_admission(cfg.admission.clone());
    if let Some(broker) = &cfg.broker {
        ctx.node_slice = crate::config::broker::pools::slice_for(broker, request.class);
        ctx.node_class_settings =
            crate::config::broker::classes::class_settings_for(broker, request.class);
        // This host's RAM, not the submitter's or a built-in figure, bounds
        // the node's units.
        ctx.node_ram_ceiling = crate::broker::mem_admit::host_ram_ceiling(broker);
        ctx.node_cpu_admission = broker.queue.admission_for(request.class).cpu;
    }
    if stage.resources().contains(&Resource::Gpu) {
        let inventory = crate::broker::gpu::GpuInventory::probe();
        let inventory = if inventory.is_empty() {
            crate::broker::gpu::GpuInventory::homogeneous(1, 0)
        } else {
            inventory
        };
        ctx = ctx.with_gpu_scheduler(crate::broker::gpu::GpuScheduler::new(inventory));
    }
    let cancel = ctx.cancel.clone();
    let mut events = ctx.status.subscribe();
    let exec = crate::framework::SequentialExecutor::execute(plan, ctx);
    tokio::pin!(exec);

    let mut stdin_open = true;
    let mut events_open = true;
    let mut writer_ok = true;
    let mut line = Vec::new();
    // The node's events go back only while it is still Open by this host's
    // stores, asked again at most every [`EVENT_RECHECK`]: one that is no
    // longer Open is stopped, and nothing more of it goes back.
    let mut still = Still::new(judged.clone());
    let result = loop {
        tokio::select! {
            result = &mut exec => break result,
            event = events.recv(), if events_open => {
                use tokio::sync::broadcast::error::RecvError;
                let event = match event {
                    Ok(event) => event,
                    Err(RecvError::Lagged(dropped)) => StageEvent::StepGap { dropped },
                    Err(RecvError::Closed) => {
                        events_open = false;
                        continue;
                    }
                };
                if !still.open_for(&event).await {
                    if !cancel.is_cancelled() {
                        tracing::info!("node-exec: the node is no longer Open here; cancelling it");
                        cancel.cancel();
                    }
                    continue;
                }
                if writer_ok && write_line(writer, &ServerMsg::Event { event }).await.is_err() {
                    // The client is gone: nobody wants the result.
                    writer_ok = false;
                    cancel.cancel();
                }
            }
            read = read_line(reader, &mut line), if stdin_open => {
                // Anything after the request is ignored; its end cancels.
                if !matches!(read, Ok(true)) {
                    stdin_open = false;
                    if !cancel.is_cancelled() {
                        tracing::info!("node-exec: input closed before the result; cancelling the node");
                        cancel.cancel();
                    }
                }
            }
        }
    };
    // Every event the node emitted is buffered by now.
    loop {
        use tokio::sync::broadcast::error::TryRecvError;
        let event = match events.try_recv() {
            Ok(event) => event,
            Err(TryRecvError::Lagged(dropped)) => StageEvent::StepGap { dropped },
            Err(_) => break,
        };
        if !still.open_for(&event).await {
            break;
        }
        if writer_ok
            && write_line(writer, &ServerMsg::Event { event })
                .await
                .is_err()
        {
            writer_ok = false;
        }
    }
    let withheld = || {
        let line = record_refusal(
            cfg,
            &request,
            refusal::Refused::Output,
            &judged.verdict(),
            Some(&job_dir),
        );
        format!(
            "the output of stage '{}' of job {} is not Open by {}'s own stores ({line}), and \
             restricted data never leaves the host that holds it",
            request.stage, request.job_id, cfg.host,
        )
    };
    if still.withheld {
        return Err(withheld());
    }
    let captured = (|| {
        let result = match result {
            Ok(result) => result,
            Err(_) if !stdin_open || !writer_ok => {
                return Err(format!(
                    "node {} of job {} cancelled: the submitter closed the connection",
                    request.node_idx, request.job_id
                ));
            }
            Err(e) => return Err(format!("stage '{}' on {}: {e}", request.stage, cfg.host)),
        };
        let output = result
            .final_output
            .ok_or_else(|| format!("stage '{}' produced no output", request.stage))?;
        // Captured from the node's promoted stage directory, the root the
        // submitter's executor captures the restored output from, so both
        // reach the same content id. A job-relative path in the output (a
        // command's `log_dir`) is not a backing there, and the logs stay on
        // this host.
        let stage_root = job_dir.join("stages").join(format!("0-{}", stage.name()));
        crate::framework::artifact_store::capture(
            &*stage,
            output,
            &stage_root,
            ArtifactRole::Output,
            None,
        )
        .map_err(|e| format!("output of stage '{}': {e}", request.stage))
    })();
    // Right before the output, or the stage's failure, goes back (§4.3): an
    // error's text can quote what the stage read, so it is held to the same
    // judgement, and one no longer Open goes back as the refusal alone.
    if !crate::custody::gate::may_leave_off_thread(judged.clone()).await {
        return Err(withheld());
    }
    let stored = captured?;
    let content_id = stored.manifest.content_id;
    Ok((stored, content_id))
}

/// The longest a node's events go back on a judgement before it is asked
/// again (§4.3): an event is sent only after a check this recent.
const EVENT_RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether a remote node's events may still go back: its judgement by this
/// host's stores, asked again at most every [`EVENT_RECHECK`]. Once not
/// Open it stays withheld.
struct Still {
    judged: Arc<crate::custody::gate::HostJudged>,
    checked: Option<std::time::Instant>,
    withheld: bool,
}

impl Still {
    fn new(judged: Arc<crate::custody::gate::HostJudged>) -> Self {
        Self {
            judged,
            checked: None,
            withheld: false,
        }
    }

    /// Whether `event` may go back now. An event that carries the stage's
    /// own text (an error, a reason, a detail: [`carries_stage_text`]) is
    /// asked about right before it goes, never on a cached answer: its text
    /// can quote what the stage read, as a failure's does.
    async fn open_for(&mut self, event: &StageEvent) -> bool {
        if self.withheld {
            return false;
        }
        if !carries_stage_text(event)
            && self
                .checked
                .is_some_and(|checked| checked.elapsed() < EVENT_RECHECK)
        {
            return true;
        }
        let open = crate::custody::gate::may_leave_off_thread(self.judged.clone()).await;
        self.checked = Some(std::time::Instant::now());
        self.withheld = !open;
        open
    }
}

/// Whether `event` carries text the stage wrote (an error, a reason, a
/// checkpoint's detail, a step's `update`, which is whatever JSON the stage
/// reports), not only names, numbers and states (§4.3).
fn carries_stage_text(event: &StageEvent) -> bool {
    match event {
        StageEvent::StageFailed { .. }
        | StageEvent::StageRetrying { .. }
        | StageEvent::StagePruned { .. }
        | StageEvent::StageStep { .. } => true,
        StageEvent::StageCheckpoint { detail, .. } => detail.is_some(),
        StageEvent::StagePaused { reason, .. } => reason.is_some(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    // The tests serialize on TEST_ENV_LOCK, held across `.await` while the
    // environment points at their sandbox; it is never contended by real
    // async work.
    #![allow(clippy::await_holding_lock)]

    use super::transport::loopback::LoopbackTransport;
    use super::transport::{SshTarget, Transport};
    use super::*;
    use crate::framework::artifact::{Artifact, ContentHash};
    use crate::framework::cookbook::Cookbook;
    use crate::framework::error::StageError;
    use crate::framework::remote_exec::{RemoteExecError, RemoteExecutor};
    use crate::framework::resource::Resource;
    use crate::framework::stage::{ErasedStageCtor, Stage, StageContext};
    use crate::framework::status::StatusHub;
    use crate::recipes::recipe::RecipeDef;
    use async_trait::async_trait;
    use blut_types::admission::{HoldKind, HoldReason, QueueClass, ResourceNeeds};
    use serde::{Deserialize, Serialize};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;
    use tokio_util::sync::CancellationToken;

    const IDENTITY: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const BOUND: Duration = Duration::from_secs(30);

    // ── the stages the loopback host runs ───────────────────────────────

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Note(String);

    impl Artifact for Note {
        const KIND: &'static str = "ssh-test.note";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(self.0.as_bytes())
        }
        fn primary_path(&self) -> &Path {
            Path::new("")
        }
        fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
            Ok(self.content_hash())
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    struct TextArgs {
        #[serde(default)]
        text: String,
    }

    /// `()` → the text it is given.
    struct Say;
    #[async_trait]
    impl Stage for Say {
        const NAME: &'static str = "ssh-test.say";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const DETERMINISTIC: bool = false;
        type Input = ();
        type Output = Note;
        type Args = TextArgs;
        async fn run(&self, _: &StageContext, _: (), args: &TextArgs) -> Result<Note, StageError> {
            Ok(Note(args.text.clone()))
        }
    }

    /// Its input, upper-cased.
    struct Upper;
    #[async_trait]
    impl Stage for Upper {
        const NAME: &'static str = "ssh-test.upper";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const DETERMINISTIC: bool = false;
        type Input = Note;
        type Output = Note;
        type Args = TextArgs;
        async fn run(
            &self,
            _: &StageContext,
            input: Note,
            _: &TextArgs,
        ) -> Result<Note, StageError> {
            Ok(Note(input.0.to_uppercase()))
        }
    }

    static WAIT_STARTED: AtomicBool = AtomicBool::new(false);
    static WAIT_STOPPED: AtomicBool = AtomicBool::new(false);

    struct StopFlag;
    impl Drop for StopFlag {
        fn drop(&mut self) {
            WAIT_STOPPED.store(true, Ordering::SeqCst);
        }
    }

    /// Waits until cancelled (or dropped).
    struct Wait;
    #[async_trait]
    impl Stage for Wait {
        const NAME: &'static str = "ssh-test.wait";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const DETERMINISTIC: bool = false;
        type Input = ();
        type Output = Note;
        type Args = TextArgs;
        async fn run(&self, ctx: &StageContext, _: (), _: &TextArgs) -> Result<Note, StageError> {
            let _flag = StopFlag;
            WAIT_STARTED.store(true, Ordering::SeqCst);
            ctx.cancel.cancelled().await;
            Err(StageError::Cancelled)
        }
    }

    /// The judge [`FailsNaming`] restricts its path in as it runs.
    static FAILS_JUDGE: std::sync::Mutex<Option<Arc<crate::custody::gate::testing::RuleJudge>>> =
        std::sync::Mutex::new(None);

    /// Restricts the path it is given in [`FAILS_JUDGE`] while it runs (a
    /// registry write on this host), then fails with an error that quotes
    /// it.
    struct FailsNaming;
    #[async_trait]
    impl Stage for FailsNaming {
        const NAME: &'static str = "ssh-test.fails";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const DETERMINISTIC: bool = false;
        type Input = ();
        type Output = Note;
        type Args = TextArgs;
        async fn run(&self, _: &StageContext, _: (), args: &TextArgs) -> Result<Note, StageError> {
            // Its start event goes back first, checked Open; the failure
            // follows within the second that check holds.
            tokio::time::sleep(Duration::from_millis(300)).await;
            if let Some(judge) = FAILS_JUDGE.lock().unwrap().clone() {
                judge.restrict(args.text.clone());
                judge.bump_epoch();
            }
            Err(StageError::BadInput(format!("bad row in '{}'", args.text)))
        }
    }

    /// Declares restricted data.
    struct Secret;
    #[async_trait]
    impl Stage for Secret {
        const NAME: &'static str = "ssh-test.secret";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        const DETERMINISTIC: bool = false;
        type Input = ();
        type Output = Note;
        type Args = TextArgs;
        fn placement(&self, _: &TextArgs) -> StagePlacement {
            StagePlacement::remote(DataClassification::Restricted)
        }
        async fn run(&self, _: &StageContext, _: (), _: &TextArgs) -> Result<Note, StageError> {
            Ok(Note("secret".into()))
        }
    }

    struct TestCookbook;
    impl Cookbook for TestCookbook {
        fn name(&self) -> &'static str {
            "ssh-test"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            &[]
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            static S: &[(&str, ErasedStageCtor)] = &[
                ("ssh-test.say", || Arc::new(Say)),
                ("ssh-test.upper", || Arc::new(Upper)),
                ("ssh-test.wait", || Arc::new(Wait)),
                ("ssh-test.secret", || Arc::new(Secret)),
                ("ssh-test.fails", || Arc::new(FailsNaming)),
            ];
            S
        }
    }

    fn registry() -> Catalog {
        let mut reg = Catalog::new();
        reg.register(Box::new(TestCookbook));
        reg
    }

    // ── host admission the loopback host answers with ───────────────────

    /// Holds the first `holds` asks, then admits; or always refuses.
    #[derive(Debug)]
    struct Scripted {
        holds: usize,
        refuse: bool,
        asked: AtomicUsize,
    }

    impl Scripted {
        fn holding(holds: usize) -> Arc<Self> {
            Arc::new(Self {
                holds,
                refuse: false,
                asked: AtomicUsize::new(0),
            })
        }
        fn refusing() -> Arc<Self> {
            Arc::new(Self {
                holds: 0,
                refuse: true,
                asked: AtomicUsize::new(0),
            })
        }
    }

    impl HostAdmission for Scripted {
        fn name(&self) -> &str {
            "scripted"
        }
        fn try_admit(&self, _: &AdmissionQuery, _: &[HoldReason]) -> HostVerdict {
            if self.refuse {
                return HostVerdict::Refuse("this host never runs it".into());
            }
            if self.asked.fetch_add(1, Ordering::SeqCst) < self.holds {
                HostVerdict::Hold(vec![
                    HoldReason::new("free_ram", HoldKind::Ambient)
                        .with_resource("ram")
                        .with_current(4.0)
                        .with_limit(">=", 12.0)
                        .with_unit("G"),
                ])
            } else {
                HostVerdict::Admit(crate::broker::host_admission::HostLease::new("scripted"))
            }
        }
        fn poll_interval(&self) -> Duration {
            Duration::from_millis(10)
        }
    }

    // ── sandbox ─────────────────────────────────────────────────────────

    const ENV: [&str; 10] = [
        "BLUT_ADMISSION_DIR",
        "BLUT_BROKER_CONFIG",
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "LAMU_TRAIN_JOBS_DIR",
        "LAMU_TRAIN_DATA_DIR",
    ];

    /// Holds TEST_ENV_LOCK and points every state directory at a temp dir.
    struct Sandbox {
        dir: tempfile::TempDir,
        prev: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let prev = ENV
                .iter()
                .map(|name| (*name, std::env::var_os(name)))
                .collect();
            for name in ENV {
                let value = match name {
                    "BLUT_BROKER_CONFIG" => dir.path().join("absent-broker.toml"),
                    other => dir.path().join(other.to_ascii_lowercase()),
                };
                // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
                unsafe { std::env::set_var(name, value) };
            }
            WAIT_STARTED.store(false, Ordering::SeqCst);
            WAIT_STOPPED.store(false, Ordering::SeqCst);
            Self {
                dir,
                prev,
                _lock: lock,
            }
        }

        fn cfg(&self, admission: Option<Arc<dyn HostAdmission>>) -> ServeConfig {
            ServeConfig {
                admission,
                broker: None,
                jobs_root: self.dir.path().join("remote-jobs"),
                host: "loopback-host".into(),
                code_identity: IDENTITY.into(),
                judge: crate::custody::gate::testing::RuleJudge::new(),
                tree_index: self.dir.path().join("received-trees"),
            }
        }
    }

    /// The custody record digest the open requests point at.
    static ORIGIN_RECORD: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| "5e".repeat(32));

    /// [`NodeExecRequest::new`] of a job in the default tenant whose
    /// custody is Open, pointing at its record, as the executor sends only
    /// such a node.
    fn open_request(
        job_id: &str,
        node_idx: u32,
        stage: &str,
        args: serde_json::Value,
    ) -> NodeExecRequest {
        NodeExecRequest::new(job_id, node_idx, stage, args)
            .with_custody(
                crate::tenant::Tenant::default(),
                blut_types::trust::DataClass::Internal,
            )
            .with_origin_record(Some(ORIGIN_RECORD.clone()))
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (name, value) in self.prev.drain(..) {
                // SAFETY: TEST_ENV_LOCK is still held.
                unsafe {
                    match value {
                        Some(v) => std::env::set_var(name, v),
                        None => std::env::remove_var(name),
                    }
                }
            }
        }
    }

    fn target() -> SshTarget {
        SshTarget::new("gpu-box").with_blut_bin("/opt/blut")
    }

    fn executor(transport: &LoopbackTransport, identity: &str) -> RemoteExecutor {
        RemoteExecutor::new(Arc::new(transport.clone()), vec![target()])
            .with_code_identity(identity)
    }

    fn note(stored: &StoredArtifact) -> String {
        stored
            .manifest
            .erased
            .clone()
            .into_typed::<Note>()
            .unwrap()
            .0
    }

    fn drain(rx: &mut tokio::sync::broadcast::Receiver<StageEvent>) -> Vec<StageEvent> {
        let mut out = Vec::new();
        while let Ok(event) = rx.try_recv() {
            out.push(event);
        }
        out
    }

    fn node_exec_argv() -> Vec<String> {
        vec!["blut".to_string(), "node-exec".to_string()]
    }

    /// Everything the loopback server writes, read to its end; the last line
    /// parsed as a server message.
    async fn last_reply(stdout: transport::ChildOutput) -> ServerMsg {
        let out = tokio::time::timeout(BOUND, transport::read_tail(stdout, 1 << 16))
            .await
            .expect("the server ends");
        protocol::parse(out.lines().last().expect("a reply").as_bytes()).expect("a server message")
    }

    // ── tests ───────────────────────────────────────────────────────────

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn exec_round_trips_output_and_input() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let remote = executor(&transport, IDENTITY);
        assert_eq!(remote.target("gpu-box"), Some(&target()));
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();

        let said = tokio::time::timeout(
            BOUND,
            remote.run(
                &target(),
                &open_request(
                    "job-1",
                    2,
                    "ssh-test.say",
                    serde_json::json!({"text": "it's remote"}),
                ),
                &status,
                &cancel,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(said.host, "gpu-box");
        assert_eq!(said.content_id, said.output.manifest.content_id);
        assert_eq!(note(&said.output), "it's remote");

        // The output goes back as the next node's input.
        let upper = tokio::time::timeout(
            BOUND,
            remote.run(
                &target(),
                &open_request("job-1", 3, "ssh-test.upper", serde_json::json!({}))
                    .with_input(said.output.clone()),
                &status,
                &cancel,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(note(&upper.output), "IT'S REMOTE");

        let spawned = transport.spawned();
        assert_eq!(spawned.len(), 2);
        assert_eq!(
            spawned[0],
            (
                "gpu-box".to_string(),
                vec!["/opt/blut".to_string(), "node-exec".to_string()]
            )
        );
        // Each node ran in a job directory of its own on the remote host.
        let jobs = sandbox.dir.path().join("remote-jobs");
        assert!(jobs.join("job-1.n2").join("status.jsonl").is_file());
        assert!(jobs.join("job-1.n3").is_dir());
        // Each points at the origin's custody record (custody.remote.json)
        // and has no record of its own, so this host's exports and sidecars
        // withhold it (docs/EXPORT_BOUNDARY.md §4.3).
        for node in ["job-1.n2", "job-1.n3"] {
            let dir = jobs.join(node);
            let remote = crate::custody::gate::RemoteCustody::read_in(&dir)
                .unwrap()
                .unwrap();
            assert_eq!(
                remote,
                crate::custody::gate::RemoteCustody::new(
                    "job-1",
                    &ORIGIN_RECORD,
                    &crate::tenant::Tenant::default()
                ),
                "{node}"
            );
            assert!(
                !dir.join(blut_types::trust::CUSTODY_RECORD).exists(),
                "{node}"
            );
            assert!(
                !dir.join(blut_types::trust::TENANT_MARKER).exists(),
                "{node}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn identity_mismatch_is_refused_naming_both_digests() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let other = "2".repeat(64);
        let (status, _lifecycle) = StatusHub::new();
        let err = tokio::time::timeout(
            BOUND,
            executor(&transport, &other).run(
                &target(),
                &open_request("job-2", 0, "ssh-test.say", serde_json::json!({})),
                &status,
                &CancellationToken::new(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(&err, RemoteExecError::IdentityMismatch { local, remote, .. }
                if *local == other && remote == IDENTITY),
            "{err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains(&other) && message.contains(IDENTITY),
            "{message}"
        );
        assert!(
            !sandbox
                .dir
                .path()
                .join("remote-jobs")
                .join("job-2.n0")
                .exists(),
            "nothing ran there"
        );

        // The server refuses on its own too, naming both, when a client
        // skips its check.
        let mut child = transport.spawn(&target(), &node_exec_argv()).unwrap();
        let mut stdin = child.stdin().unwrap();
        let stdout = child.stdout().unwrap();
        protocol::write_line(
            &mut stdin,
            &ClientMsg::Hello {
                code_identity: other.clone(),
                protocol: protocol::PROTOCOL_VERSION,
            },
        )
        .await
        .unwrap();
        match last_reply(stdout).await {
            ServerMsg::Error { message } => assert!(
                message.contains(&other) && message.contains(IDENTITY),
                "{message}"
            ),
            reply => panic!("{reply:?}"),
        }
        drop(stdin);
        assert_eq!(child.wait().await.unwrap(), Some(1));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn end_of_input_before_the_result_cancels_the_node() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let mut child = transport.spawn(&target(), &node_exec_argv()).unwrap();
        let mut stdin = child.stdin().unwrap();
        let stdout = child.stdout().unwrap();
        protocol::write_line(
            &mut stdin,
            &ClientMsg::Hello {
                code_identity: IDENTITY.into(),
                protocol: protocol::PROTOCOL_VERSION,
            },
        )
        .await
        .unwrap();
        protocol::write_line(
            &mut stdin,
            &ClientMsg::NodeExecRequest(Box::new(open_request(
                "job-3",
                0,
                "ssh-test.wait",
                serde_json::json!({}),
            ))),
        )
        .await
        .unwrap();
        let started = tokio::time::timeout(BOUND, async {
            while !WAIT_STARTED.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(started.is_ok(), "the stage started");
        stdin.shutdown().await.unwrap();
        drop(stdin);
        let reply = last_reply(stdout).await;
        assert!(
            matches!(&reply, ServerMsg::Error { message } if message.contains("cancelled")),
            "{reply:?}"
        );
        assert_eq!(child.wait().await.unwrap(), Some(1));
        assert!(WAIT_STOPPED.load(Ordering::SeqCst), "the stage stopped");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_kills_the_remote_child() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        let trip = cancel.clone();
        tokio::spawn(async move {
            while !WAIT_STARTED.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            trip.cancel();
        });
        let err = tokio::time::timeout(
            BOUND,
            executor(&transport, IDENTITY).run(
                &target(),
                &open_request("job-4", 0, "ssh-test.wait", serde_json::json!({})),
                &status,
                &cancel,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(matches!(err, RemoteExecError::Cancelled { .. }), "{err:?}");
        // run() returns once the child has exited.
        assert!(
            WAIT_STOPPED.load(Ordering::SeqCst),
            "the remote stage stopped"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_remote_hold_surfaces_as_stage_held_with_the_host() {
        let sandbox = Sandbox::new();
        let layer = Scripted::holding(1);
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(Some(layer.clone())));
        let (status, _lifecycle) = StatusHub::new();
        let mut rx = status.subscribe();
        let done = tokio::time::timeout(
            BOUND,
            executor(&transport, IDENTITY).run(
                &target(),
                &open_request(
                    "job-5",
                    7,
                    "ssh-test.say",
                    serde_json::json!({"text": "held"}),
                )
                .with_needs(ResourceNeeds::new().with_cpu_millis(1000))
                .with_class(QueueClass::Batch),
                &status,
                &CancellationToken::new(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(note(&done.output), "held");
        assert!(layer.asked.load(Ordering::SeqCst) >= 2);
        let events = drain(&mut rx);
        let held: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StageEvent::StageHeld {
                    node_idx,
                    stage_name,
                    hold,
                } => Some((*node_idx, stage_name.clone(), hold.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(held.len(), 1, "{events:?}");
        let (node_idx, stage_name, hold) = &held[0];
        assert_eq!(*node_idx, 7, "the submitter's node index");
        assert_eq!(stage_name, "ssh-test.say");
        assert_eq!(hold[0].rule, "free_ram");
        assert_eq!(hold[0].host.as_deref(), Some("gpu-box"));
        assert_eq!(
            hold[0].to_string(),
            "held by free_ram: 4G (limit >= 12G) on gpu-box"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StageEvent::StageAdmitted { node_idx: 7, .. })),
            "{events:?}"
        );
        // The submitter's own executor reports begin and end.
        assert!(
            !events.iter().any(|e| matches!(
                e,
                StageEvent::StageBegin { .. } | StageEvent::StageEnd { .. }
            )),
            "{events:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn probe_answers_the_host_verdict() {
        let sandbox = Sandbox::new();
        let request = ProbeRequest {
            needs: ResourceNeeds::new().with_cpu_millis(500),
            class: QueueClass::Ci,
        };

        let open = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let verdict = executor(&open, IDENTITY)
            .probe(&target(), &request)
            .await
            .unwrap();
        assert_eq!(
            verdict,
            ProbeVerdict::Admit {
                grant: None,
                running: None
            }
        );

        let layer = Scripted::holding(usize::MAX);
        let held = LoopbackTransport::new(registry(), sandbox.cfg(Some(layer.clone())));
        match executor(&held, IDENTITY)
            .probe(&target(), &request)
            .await
            .unwrap()
        {
            ProbeVerdict::Hold { hold } => {
                assert_eq!(hold[0].rule, "free_ram");
                assert_eq!(hold[0].host.as_deref(), Some("gpu-box"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(layer.asked.load(Ordering::SeqCst), 1, "one ask per probe");
        assert_eq!(
            held.spawned()[0].1,
            ["/opt/blut", "node-exec", "--probe"].map(String::from)
        );

        let refusing = LoopbackTransport::new(registry(), sandbox.cfg(Some(Scripted::refusing())));
        assert_eq!(
            executor(&refusing, IDENTITY)
                .probe(&target(), &request)
                .await
                .unwrap(),
            ProbeVerdict::Refuse {
                message: "this host never runs it".into()
            }
        );

        let err = executor(&refusing, &"3".repeat(64))
            .probe(&target(), &request)
            .await
            .unwrap_err();
        assert!(
            matches!(err, RemoteExecError::IdentityMismatch { .. }),
            "{err:?}"
        );
    }

    /// X41, §4.3: a remote host runs a node only for an origin whose
    /// custody is Open and that names its record. Any other is refused
    /// before anything is written; one it runs gets the origin it ran for
    /// in `custody.remote.json`, never a custody record of its own, so this
    /// host's exports withhold it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn remote_node_refuses_a_not_open_origin_and_records_custody_remote_json() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let remote = executor(&transport, IDENTITY);
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        let dir = sandbox.dir.path().join("remote-jobs").join("job-r.n0");
        let say = || {
            open_request(
                "job-r",
                0,
                "ssh-test.say",
                serde_json::json!({"text": "hi"}),
            )
        };
        for request in [
            say().with_custody(
                crate::tenant::Tenant::default(),
                blut_types::trust::DataClass::Restricted,
            ),
            say().with_origin_record(None),
        ] {
            let err =
                tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
                    .await
                    .unwrap()
                    .unwrap_err();
            assert!(matches!(err, RemoteExecError::Remote { .. }), "{err:?}");
            assert!(!dir.exists(), "a refused node leaves nothing");
        }
        tokio::time::timeout(BOUND, remote.run(&target(), &say(), &status, &cancel))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            crate::custody::gate::RemoteCustody::read_in(&dir)
                .unwrap()
                .unwrap(),
            crate::custody::gate::RemoteCustody::new(
                "job-r",
                &ORIGIN_RECORD,
                &crate::tenant::Tenant::default()
            )
        );
        assert!(!dir.join(blut_types::trust::CUSTODY_RECORD).exists());
    }

    /// A node this host refused for its own stores ran nothing here: its
    /// job directory holds only why, for `blut export why <dir>` here. The
    /// submitter is told the reason codes and that directory, never what
    /// the reasons are about (`withheld`, a path restricted here).
    fn refused_here(dir: &Path, err: &RemoteExecError, withheld: &Path) {
        let names: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, [refusal::REFUSAL_RECORD], "nothing ran");
        let record = refusal::Refusal::read_in(dir).unwrap().unwrap();
        assert_eq!(record.refused, refusal::Refused::Node);
        assert!(
            record
                .reasons
                .iter()
                .any(|reason| reason.code == crate::custody::ReasonCode::RestrictedRecord),
            "{record:?}"
        );
        let message = err.to_string();
        let name = dir.file_name().unwrap().to_string_lossy();
        assert!(
            message.contains(&format!("restricted-record; blut export why {name})")),
            "{message}"
        );
        assert!(!message.contains(&*withheld.to_string_lossy()), "{message}");
    }

    /// `sync = "git"`: the submitter sends a node's checkout over the same
    /// transport (`node-exec --receive-tree`); the host's answer comes back
    /// as received, present, or a refusal that names the host, and a host
    /// running other code is refused naming both digests.
    // Unix-only: a tree is received only at a plain `/` path.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_checkout_is_sent_over_the_transport() {
        let sandbox = Sandbox::new();
        let src = sandbox.dir.path().join("src-repo");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("a.txt"), "a\n").unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&src)
                .args([
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@example.org",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_WORK_TREE")
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
        };
        git(&["init", "-q"]);
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "one"]);
        let mut tree = tree::prepare(&src).unwrap();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let scope = crate::custody::JobScope {
            job_id: "job-t".into(),
            job_dir: sandbox.dir.path().join("jobs/job-t"),
        };
        let tenant = crate::tenant::Tenant::default();
        // Never judged: never sent.
        let unjudged = tree.clone();
        assert_eq!(
            tree::judge(&mut tree, judge.clone(), &tenant, &scope),
            crate::custody::Verdict::Open
        );
        // Here and there share one filesystem: send it elsewhere.
        tree.path = sandbox.dir.path().join("there/src-repo");

        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let remote = executor(&transport, IDENTITY);
        let err = remote.ship_tree(&target(), &unjudged).await.unwrap_err();
        assert!(err.to_string().contains("nothing was sent"), "{err}");
        assert!(transport.spawned().is_empty(), "nothing was spawned");
        let sent = tokio::time::timeout(BOUND, remote.ship_tree(&target(), &tree))
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(sent, (tree::TreeResult::Received { .. }, Some(_))),
            "{sent:?}"
        );
        assert_eq!(
            std::fs::read_to_string(tree.path.join("a.txt")).unwrap(),
            "a\n"
        );
        let again = tokio::time::timeout(BOUND, remote.ship_tree(&target(), &tree))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(again.0, tree::TreeResult::Present);
        assert!(again.1.is_some(), "a pin for the node");
        assert!(transport.spawned().iter().any(|(_, argv)| argv[1..]
            == [
                "node-exec",
                "--receive-tree",
                tree.path.to_str().unwrap(),
                "--commit",
                tree.commit.as_str()
            ]));

        let mine = sandbox.dir.path().join("there/mine");
        std::fs::create_dir_all(&mine).unwrap();
        let refused = tree::TreeShip {
            path: mine,
            ..tree.clone()
        };
        let err = tokio::time::timeout(BOUND, remote.ship_tree(&target(), &refused))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(&err, RemoteExecError::Remote { host, message }
                if host == "gpu-box" && message.contains("was not received")),
            "{err:?}"
        );

        let other = executor(&transport, "another-build");
        let err = tokio::time::timeout(BOUND, other.ship_tree(&target(), &tree))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(err, RemoteExecError::IdentityMismatch { .. }),
            "{err:?}"
        );

        // Restricted here after it was judged: asked again right before the
        // send, it does not leave, and nothing is spawned for it.
        let spawned = transport.spawned().len();
        judge.restrict(src.display().to_string());
        judge.bump_epoch();
        let err = tokio::time::timeout(BOUND, remote.ship_tree(&target(), &tree))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(&err, RemoteExecError::Remote { message, .. }
                if message.contains("no longer Open")),
            "{err:?}"
        );
        assert_eq!(transport.spawned().len(), spawned, "nothing was sent");
    }

    /// Item 2 (2026-12-27), the submitter's side: a host that keeps
    /// another commit at the path for a node running there answers Busy;
    /// the node is held (`stage_held`, host hold `tree_in_use`), the
    /// checkout is sent again until it goes in, and the node then runs in
    /// it under its pin (`stage_admitted`).
    // Unix-only: a tree is received only at a plain `/` path.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_node_whose_tree_is_in_use_there_is_held_then_runs() {
        let sandbox = Sandbox::new();
        let src = sandbox.dir.path().join("src-repo");
        std::fs::create_dir_all(&src).unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&src)
                .args([
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@example.org",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_WORK_TREE")
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
        };
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let scope = crate::custody::JobScope {
            job_id: "job-t".into(),
            job_dir: sandbox.dir.path().join("jobs/job-t"),
        };
        let there = sandbox.dir.path().join("there/src-repo");
        let pack = |text: &str| {
            std::fs::write(src.join("a.txt"), text).unwrap();
            git(&["init", "-q"]);
            git(&["add", "-A"]);
            git(&["commit", "-q", "-m", text]);
            let mut tree = tree::prepare(&src).unwrap();
            tree::judge(&mut tree, judge.clone(), &Default::default(), &scope);
            tree.path = there.clone();
            tree
        };
        let one = pack("one\n");
        let two = pack("two\n");

        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let remote = executor(&transport, IDENTITY);
        let (result, pin) = remote.ship_tree(&target(), &one).await.unwrap();
        assert!(matches!(result, tree::TreeResult::Received { .. }));
        // A node of commit one runs there.
        let hold = tree::hold_for_node(
            &tree::TreeUse {
                path: there.display().to_string(),
                commit: one.commit.clone(),
                pin,
            },
            "loopback-host",
        )
        .unwrap();

        let run = crate::broker::placement::SshRun {
            target: target(),
            name: "gpu-box".into(),
            request: open_request(
                "job-9",
                2,
                "ssh-test.say",
                serde_json::json!({"text": "ran"}),
            ),
            tree: Some(two.clone()),
        };
        let (status, _lifecycle) = StatusHub::new();
        let mut rx = status.subscribe();
        let stage_dir = sandbox.dir.path().join("stage");
        let cancel = CancellationToken::new();
        let attempt = crate::broker::placement::RemoteRun {
            remote: &remote,
            run: &run,
            stage: registry().instantiate_stage("ssh-test.say").unwrap(),
            stage_dir: &stage_dir,
            status: &status,
            cancel: &cancel,
            deadline: None,
            tree_poll: std::time::Duration::from_millis(50),
        };
        let release = async {
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            assert_eq!(
                std::fs::read_to_string(there.join("a.txt")).unwrap(),
                "one\n",
                "kept under the running node"
            );
            drop(hold);
        };
        let (ran, ()) = tokio::time::timeout(BOUND, async {
            tokio::join!(crate::broker::placement::run_on_host(attempt), release)
        })
        .await
        .unwrap();
        assert!(ran.is_ok(), "the node ran");
        assert_eq!(
            std::fs::read_to_string(there.join("a.txt")).unwrap(),
            "two\n"
        );
        let events = drain(&mut rx);
        let held: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StageEvent::StageHeld {
                    node_idx: 2, hold, ..
                } => Some(hold.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(held.len(), 1, "held once: {events:?}");
        assert_eq!(held[0][0].rule, "tree_in_use");
        assert_eq!(held[0][0].host.as_deref(), Some("gpu-box"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StageEvent::StageAdmitted { node_idx: 2, .. })),
            "{events:?}"
        );
        // The node named its pin, which it took up: none is left.
        let pins = sandbox.dir.path().join("there/.src-repo.blut-tree.pins");
        assert_eq!(std::fs::read_dir(&pins).unwrap().count(), 0);
    }

    /// R1.2: the host asked to run a node judged nothing of it by its own
    /// stores: an arg that names what it holds restricted, or a variable of
    /// its own environment its stage is handed (`judged_env`, `env_pass`)
    /// that does, ran, and its outputs went back to the origin's Open job.
    /// The node is judged here, before its directory exists.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_remote_node_is_judged_against_this_hosts_stores() {
        const VAR: &str = "BLUT_R12_EEG_DATA";
        let sandbox = Sandbox::new();
        let ward = sandbox.dir.path().join("ward7");
        std::fs::create_dir_all(&ward).unwrap();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        judge.restrict(ward.display().to_string());
        judge.judge_env(VAR);
        let mut cfg = sandbox.cfg(None);
        cfg.judge = judge.clone();
        let transport = LoopbackTransport::new(registry(), cfg);
        let remote = executor(&transport, IDENTITY);
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        let say = |job: &str, text: String| {
            open_request(job, 0, "ssh-test.say", serde_json::json!({ "text": text }))
        };
        let dir = |job: &str| {
            sandbox
                .dir
                .path()
                .join("remote-jobs")
                .join(format!("{job}.n0"))
        };

        // An arg naming this host's restricted folder.
        let request = say("job-arg", ward.join("rec.edf").display().to_string());
        let err = tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, RemoteExecError::Remote { .. }), "{err:?}");
        refused_here(&dir("job-arg"), &err, &ward);

        // This host's environment names it, by a variable its stages are
        // handed.
        // SAFETY: TEST_ENV_LOCK is held by the sandbox.
        unsafe { std::env::set_var(VAR, &ward) };
        let request = say("job-env", "hi".into());
        let err = tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .unwrap()
            .unwrap_err();
        // SAFETY: as above.
        unsafe { std::env::remove_var(VAR) };
        assert!(matches!(err, RemoteExecError::Remote { .. }), "{err:?}");
        refused_here(&dir("job-env"), &err, &ward);

        // A node naming nothing restricted here runs.
        let request = say("job-ok", "hi".into());
        tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .unwrap()
            .unwrap();
        assert!(dir("job-ok").exists());
        assert!(
            judge.judged().iter().any(|(origin, value)| *origin
                == crate::custody::Origin::Node {
                    id: "ssh-test.say".into()
                }
                && value["text"] == "hi"),
            "the node's args were judged here"
        );
    }

    /// LAUNCH-2: the host judged the node by its own stores once, before
    /// it ran, then streamed its events and returned its output with no
    /// judgement again: a restriction that committed while it ran sent its
    /// output all the same. The node is judged again as its events go back
    /// and right before its output does; one no longer Open is stopped and
    /// its output stays here.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_remote_node_restricted_while_it_runs_keeps_its_output_here() {
        let sandbox = Sandbox::new();
        let late = sandbox.dir.path().join("late");
        std::fs::create_dir_all(&late).unwrap();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let mut cfg = sandbox.cfg(None);
        cfg.judge = judge.clone();
        let transport = LoopbackTransport::new(registry(), cfg);
        let remote = executor(&transport, IDENTITY);
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        let named = |job: &str, stage: &str, under: &Path| {
            open_request(
                job,
                0,
                stage,
                serde_json::json!({ "text": under.join("rec.edf").display().to_string() }),
            )
        };

        // Restricted as the host's judgement of it ends: it ran, and its
        // output did not go back.
        judge.restrict_while_judging(late.display().to_string());
        let request = named("job-late", "ssh-test.say", &late);
        let err = tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(&err, RemoteExecError::Remote { message, .. }
                if message.contains("is not Open by loopback-host's own stores")),
            "{err:?}"
        );

        // A node that would run on is stopped once it is no longer Open.
        let later = sandbox.dir.path().join("later");
        std::fs::create_dir_all(&later).unwrap();
        judge.restrict_while_judging(later.display().to_string());
        let request = named("job-later", "ssh-test.wait", &later);
        let err = tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .expect("the node is stopped, not left to run")
            .unwrap_err();
        assert!(
            matches!(&err, RemoteExecError::Remote { message, .. }
                if message.contains("is not Open by loopback-host's own stores")),
            "{err:?}"
        );
        // Stopped as its first event went back: before the stage started,
        // or as it waited.
        assert!(
            !WAIT_STARTED.load(Ordering::SeqCst) || WAIT_STOPPED.load(Ordering::SeqCst),
            "the remote stage is not left running"
        );
    }

    /// L2: the host re-checked a node's events and its output, but a
    /// stage's error went back with no check: its text (here the row it
    /// read) reached the submitter after this host's registry restricted
    /// what the node names, between two event checks. A failure is asked
    /// about too, and one no longer Open goes back as the withheld refusal.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_remote_nodes_failure_text_stays_here_once_restricted() {
        let sandbox = Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        *FAILS_JUDGE.lock().unwrap() = Some(judge.clone());
        let mut cfg = sandbox.cfg(None);
        cfg.judge = judge.clone();
        let transport = LoopbackTransport::new(registry(), cfg);
        let remote = executor(&transport, IDENTITY);
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        let named = sandbox.dir.path().join("fails").join("rec.edf");
        let request = open_request(
            "job-fails",
            0,
            "ssh-test.fails",
            serde_json::json!({ "text": named.display().to_string() }),
        );
        let err = tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
            .await
            .unwrap()
            .unwrap_err();
        *FAILS_JUDGE.lock().unwrap() = None;
        let RemoteExecError::Remote { message, .. } = &err else {
            panic!("{err:?}");
        };
        assert!(!message.contains("bad row"), "{message}");
        assert!(
            message.contains("is not Open by loopback-host's own stores"),
            "{message}"
        );
        // Nor did an event carry it off the host (the node's `StageFailed`,
        // sent on the event check of the second before), whatever the
        // client keeps of the events it reads.
        let wire = transport.wire();
        assert!(
            wire.contains("\"event\""),
            "the node's events went back: {wire}"
        );
        assert!(!wire.contains("bad row"), "{wire}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bad_requests_are_answered_with_errors() {
        let sandbox = Sandbox::new();
        let transport = LoopbackTransport::new(registry(), sandbox.cfg(None));
        let remote = executor(&transport, IDENTITY);
        let (status, _lifecycle) = StatusHub::new();
        let cancel = CancellationToken::new();
        for (request, expect) in [
            (
                open_request("job-6", 0, "ssh-test.nope", serde_json::json!({})),
                "no stage named 'ssh-test.nope' is registered on loopback-host",
            ),
            (
                open_request("../escape", 0, "ssh-test.say", serde_json::json!({})),
                "is not a plain name",
            ),
            (
                open_request("job-6", 0, "ssh-test.upper", serde_json::json!({})),
                "takes 'ssh-test.note', but the request carries no input",
            ),
            (
                open_request("job-6", 0, "ssh-test.secret", serde_json::json!({})),
                "restricted data",
            ),
            // A node of a job whose custody is not Open, that names none,
            // or that names no custody record, is refused here too, whatever
            // the submitter decided.
            (
                open_request("job-6", 0, "ssh-test.say", serde_json::json!({})).with_custody(
                    crate::tenant::Tenant::default(),
                    blut_types::trust::DataClass::Restricted,
                ),
                "custody is restricted",
            ),
            (
                NodeExecRequest::new("job-6", 0, "ssh-test.say", serde_json::json!({})),
                "custody is restricted",
            ),
            (
                open_request("job-6", 0, "ssh-test.say", serde_json::json!({})).with_custody(
                    crate::tenant::Tenant::parse("clinical/prod").unwrap(),
                    blut_types::trust::DataClass::Internal,
                ),
                "custody is restricted",
            ),
            (
                open_request("job-6", 0, "ssh-test.say", serde_json::json!({}))
                    .with_origin_record(None),
                "names no custody record",
            ),
        ] {
            let err =
                tokio::time::timeout(BOUND, remote.run(&target(), &request, &status, &cancel))
                    .await
                    .unwrap()
                    .unwrap_err();
            assert!(
                matches!(&err, RemoteExecError::Remote { message, .. } if message.contains(expect)),
                "{expect}: {err:?}"
            );
        }
        assert!(
            !sandbox.dir.path().join("escape.n0").exists()
                && !sandbox
                    .dir
                    .path()
                    .join("remote-jobs")
                    .join("job-6.n0")
                    .exists(),
            "a refused request creates no job directory"
        );
        // A refusing host fails the node with its message.
        let refusing = LoopbackTransport::new(registry(), sandbox.cfg(Some(Scripted::refusing())));
        let err = tokio::time::timeout(
            BOUND,
            executor(&refusing, IDENTITY).run(
                &target(),
                &open_request("job-7", 0, "ssh-test.say", serde_json::json!({})),
                &status,
                &cancel,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("this host never runs it"), "{err}");
    }

    #[test]
    fn job_dirs_never_collide_and_ids_are_plain() {
        let dir = tempfile::tempdir().unwrap();
        let a = create_job_dir(dir.path(), "j", 1).unwrap();
        let b = create_job_dir(dir.path(), "j", 1).unwrap();
        assert_eq!(a.file_name().unwrap(), "j.n1");
        assert_eq!(b.file_name().unwrap(), "j.n1.1");
        let long = "x".repeat(129);
        for bad in ["", ".hidden", "-x", "a/b", "a b", "..", long.as_str()] {
            assert!(check_job_id(bad).is_err(), "{bad:?}");
        }
        assert!(check_job_id("plan-20261209.ab_C").is_ok());
    }
}
