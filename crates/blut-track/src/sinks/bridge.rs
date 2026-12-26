// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The W&B and Trackio sinks, through a Python bridge (EX-sinks-py).
//!
//! Both trackers are Python libraries, so each such sink runs one child
//! process: the interpreter the sink names, running the bridge script this
//! binary embeds ([`BRIDGE_PY`]) as `python -u -c`. They speak JSON lines over
//! the child's stdin and stdout; the child's stderr, where the libraries
//! print, goes to `<state>/bridge/<sink>/bridge.log`.
//!
//! - **Restart**: a child that exits, breaks the pipe or does not answer in
//!   `timeout_secs` is killed and started again, and the request is tried once
//!   more. The bridge keeps a record per run under the same folder (how it was
//!   opened, the last whole `seq` logged, the latest step per key, the param
//!   keys), written before each reply, so a new child, or a new sidecar,
//!   resumes from where the last one stopped.
//! - **Credentials** go to the child only in its environment (`WANDB_API_KEY`,
//!   `HF_TOKEN`, `BLUT_TRACKIO_WRITE_TOKEN`), resolved from the sink's
//!   `SecretRef`s when it starts; never in its arguments, the protocol, the
//!   state or a log line.
//! - **Errors** the bridge answers name the operation and an exception's
//!   class, never a value it was sent.
//! - **Custody**: a W&B sink is local unless `sync = "on-finish"`; a Trackio
//!   sink is local unless it has a `server_url` or a `space_id`. The child's
//!   environment never carries `TRACKIO_SPACE_ID` or `TRACKIO_SERVER_URL`
//!   from the sidecar's, and `WANDB_MODE` is always `offline`, so a local sink
//!   cannot be sent off-box by the environment. An off-box sink keeps its
//!   records (and W&B's offline folders, unless `dir` names another place)
//!   under `<state>/bridge/<sink>/off-box`, apart from what the same sink
//!   held while it was local, which had no off-box filter: a sink moved off
//!   the box mirrors each run afresh, and `wandb sync` uploads only the
//!   folders the off-box bridge wrote (R1.5).
//!
//! W&B: the run id is `blut-<root run uid>` (the job id), so a resumed attempt
//! continues the same run; `wandb.init(project, entity, id, name, group =
//! experiment, job_type = arm, tags, config, mode = "offline", dir, resume =
//! "allow")`; each metric line is one `log(values + {blut/step, blut/epoch},
//! step = seq)`; summary values go to `run.summary`; closing sets
//! `blut/outcome` and calls `finish`, then `wandb sync` with `on-finish`.
//!
//! Trackio: `trackio.init(project, name = root run uid, group, config, resume
//! = "allow")` at the first data, `log(values, step = seq)` when the installed
//! Trackio takes `step`, then `finish`.

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use blut_types::secrets::SecretRef;
use serde_json::{Value, json};

use super::{Batch, Boundary, Cleared, Floor, Limits, OpenRequest, Opened, RunStatus, Sink};
use crate::config::{SinkSpec, WandbSync};

/// The bridge script, embedded.
pub const BRIDGE_PY: &str = include_str!("../bridge/blut_track_bridge.py");

/// The most one bridge `send` takes. The libraries have no such limit; this
/// keeps one protocol line small.
pub const LIMITS: Limits = Limits {
    metrics: 1000,
    params: 100,
    tags: 100,
    total: 1000,
};

/// The bridge log is cut when it is larger than this at a child's start.
const LOG_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// The longest an error text from the bridge is kept, in characters.
const ERROR_MAX: usize = 300;

/// The variables a child takes from the sidecar's environment (EMIT-S4):
/// where the system, the user and the libraries keep things. Every other
/// variable is left behind, so none the sink's config does not set can say
/// where a library sends data (`TRACKIO_SERVER_URL`, `TRACKIO_SPACE_ID`,
/// `TRACKIO_BUCKET_ID`, `WANDB_MODE`), with what credential
/// (`TRACKIO_WRITE_TOKEN`, `WANDB_API_KEY`, `HF_TOKEN`), or what it gathers
/// and shows (`GRADIO_SHARE`, `GRADIO_SERVER_NAME`, `WANDB_DISABLE_GIT`,
/// `TRACKIO_WEBHOOK_URL`). A credential comes only from the sink's config.
const INHERITED_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "SYSTEMROOT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    // Where the libraries keep their local files.
    "HF_HOME",
    "TRACKIO_DIR",
    "WANDB_CONFIG_DIR",
    "WANDB_CACHE_DIR",
    "WANDB_DATA_DIR",
];

/// Prefixes of further variables a child takes: the locale.
const INHERITED_PREFIXES: &[&str] = &["LC_"];

/// What only an off-box child takes as well: how this machine reaches the
/// network.
const OFF_BOX_ENV: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
];

/// What only a W&B child takes as well: the W&B server it syncs to, which
/// the sink's config does not name. Without it wandb reads its settings
/// file, and a self-hosted server's runs must not go to the public one.
const WANDB_ENV: &[&str] = &["WANDB_BASE_URL"];

/// Which library a bridge drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeKind {
    /// Weights & Biases (`wandb`).
    Wandb,
    /// Trackio (`trackio`).
    Trackio,
}

impl BridgeKind {
    /// The sink kind and the Python module.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wandb => "wandb",
            Self::Trackio => "trackio",
        }
    }
}

/// How one bridge sink runs its child.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct BridgeSpec {
    /// The library.
    pub kind: BridgeKind,
    /// The sink's name.
    pub name: String,
    /// The interpreter.
    pub python: String,
    /// What `hello` passes: project, entity, dir, sync, server, space.
    pub settings: Value,
    /// Plain environment for the child.
    pub env: Vec<(String, String)>,
    /// Credentials: the child's variable and the reference that fills it.
    pub secrets: Vec<(String, SecretRef)>,
    /// The run records and the log.
    pub floor_dir: PathBuf,
    /// Where the data goes.
    pub boundary: Boundary,
    /// The longest one request may take.
    pub timeout: Duration,
}

impl BridgeSpec {
    /// The bridge spec of a `wandb` or `trackio` sink.
    pub fn of(spec: &SinkSpec, state_dir: &Path) -> Result<Self, String> {
        // What a sink held while local never meets what it sends off-box.
        let floor_dir = |name: &str, boundary: Boundary| {
            let dir = state_dir.join("bridge").join(name);
            match boundary {
                Boundary::Local => dir,
                Boundary::OffBox => dir.join("off-box"),
            }
        };
        match spec {
            SinkSpec::Wandb {
                name,
                python,
                project,
                entity,
                dir,
                sync,
                api_key,
                timeout_secs,
            } => {
                let boundary = if *sync == WandbSync::OnFinish {
                    Boundary::OffBox
                } else {
                    Boundary::Local
                };
                let floor_dir = floor_dir(name, boundary);
                let dir = dir.clone().unwrap_or_else(|| floor_dir.clone());
                let dir_text = dir.to_string_lossy().into_owned();
                Ok(Self {
                    kind: BridgeKind::Wandb,
                    name: name.clone(),
                    python: python.clone(),
                    settings: json!({
                        "project": project,
                        "entity": entity,
                        "dir": dir_text,
                        "sync": match sync {
                            WandbSync::OnFinish => "on-finish",
                            _ => "never",
                        },
                        "off_box": boundary == Boundary::OffBox,
                    }),
                    env: vec![
                        ("WANDB_MODE".into(), "offline".into()),
                        ("WANDB_SILENT".into(), "true".into()),
                        ("WANDB_DIR".into(), dir_text),
                        // wandb reads these after `init`'s settings (EMIT-S3).
                        ("WANDB_DISABLE_GIT".into(), "true".into()),
                        ("WANDB_DISABLE_CODE".into(), "true".into()),
                    ],
                    secrets: api_key
                        .iter()
                        .map(|k| ("WANDB_API_KEY".to_string(), k.clone()))
                        .collect(),
                    floor_dir,
                    boundary,
                    timeout: Duration::from_secs(*timeout_secs),
                })
            }
            SinkSpec::Trackio {
                name,
                python,
                project,
                dir,
                server_url,
                space_id,
                token,
                write_token,
                timeout_secs,
            } => {
                // Gradio serves no dashboard to the network (EMIT-S4).
                let mut env = vec![
                    ("GRADIO_SHARE".into(), "False".into()),
                    ("GRADIO_SERVER_NAME".into(), "127.0.0.1".into()),
                ];
                if let Some(dir) = dir {
                    env.push(("TRACKIO_DIR".into(), dir.to_string_lossy().into_owned()));
                }
                let mut secrets = Vec::new();
                if let Some(t) = token {
                    secrets.push(("HF_TOKEN".to_string(), t.clone()));
                }
                let boundary = if server_url.is_some() || space_id.is_some() {
                    Boundary::OffBox
                } else {
                    Boundary::Local
                };
                if let Some(t) = write_token {
                    secrets.push(("BLUT_TRACKIO_WRITE_TOKEN".to_string(), t.clone()));
                }
                Ok(Self {
                    kind: BridgeKind::Trackio,
                    name: name.clone(),
                    python: python.clone(),
                    settings: json!({
                        "project": project,
                        "server_url": server_url,
                        "space_id": space_id,
                        "off_box": boundary == Boundary::OffBox,
                    }),
                    env,
                    secrets,
                    floor_dir: floor_dir(name, boundary),
                    boundary,
                    timeout: Duration::from_secs(*timeout_secs),
                })
            }
            other => Err(format!(
                "sink {:?}: a {} sink has no bridge",
                other.name(),
                other.kind()
            )),
        }
    }

    /// The child's stderr.
    pub fn log_path(&self) -> PathBuf {
        self.floor_dir.join("bridge.log")
    }

    /// What the child takes of `parent`, the sidecar's environment
    /// ([`INHERITED_ENV`]); the child's own settings and credentials are
    /// added to it.
    pub fn inherited_env(
        &self,
        parent: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
    ) -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
        parent
            .into_iter()
            .filter(|(name, _)| {
                let Some(name) = name.to_str() else {
                    return false;
                };
                INHERITED_ENV.contains(&name)
                    || INHERITED_PREFIXES.iter().any(|p| name.starts_with(p))
                    || (self.boundary == Boundary::OffBox && OFF_BOX_ENV.contains(&name))
                    || (self.kind == BridgeKind::Wandb && WANDB_ENV.contains(&name))
            })
            .collect()
    }
}

/// A running child.
struct Running {
    process: Child,
    stdin: ChildStdin,
    lines: Receiver<std::io::Result<String>>,
}

/// Why a request did not get an answer.
enum Failure {
    /// The bridge answered with an error, or the child cannot start: no
    /// restart helps.
    Fatal(String),
    /// The child died, broke the pipe or did not answer.
    Broken(String),
}

/// A W&B or Trackio sink.
pub struct BridgeSink {
    spec: BridgeSpec,
    child: Option<Running>,
    next_id: u64,
    restarts: u64,
}

impl BridgeSink {
    /// A sink; its child starts at the first request.
    pub fn new(spec: BridgeSpec) -> Self {
        Self {
            spec,
            child: None,
            next_id: 0,
            restarts: 0,
        }
    }

    /// How many times a child was started again after it broke.
    pub fn restarts(&self) -> u64 {
        self.restarts
    }

    /// The running child's process id.
    pub fn child_pid(&self) -> Option<u32> {
        self.child.as_ref().map(|c| c.process.id())
    }

    /// Start the child with no credentials and ask what it has: the Python and
    /// library versions. Imports the library; no network.
    pub fn probe(spec: &BridgeSpec) -> Result<String, String> {
        let mut spec = spec.clone();
        spec.secrets.clear();
        let mut sink = Self::new(spec);
        let mut running = sink.spawn().map_err(|f| match f {
            Failure::Fatal(e) | Failure::Broken(e) => e,
        })?;
        let hello = sink.hello(&mut running);
        stop(running, Duration::from_secs(5));
        let reply = hello.map_err(|f| match f {
            Failure::Fatal(e) | Failure::Broken(e) => e,
        })?;
        Ok(format!(
            "python {}, {} {}",
            reply.get("python").and_then(Value::as_str).unwrap_or("?"),
            sink.spec.kind.as_str(),
            reply.get("library").and_then(Value::as_str).unwrap_or("?"),
        ))
    }

    fn prefix(&self) -> String {
        format!("{} bridge {:?}", self.spec.kind.as_str(), self.spec.name)
    }

    fn spawn(&mut self) -> Result<Running, Failure> {
        let fatal = |e: String| Failure::Fatal(e);
        create_private_dir(&self.spec.floor_dir)
            .map_err(|e| fatal(format!("{}: {e}", self.prefix())))?;
        let log = open_log(&self.spec.log_path())
            .map_err(|e| fatal(format!("{}: open its log: {e}", self.prefix())))?;
        let mut cmd = Command::new(&self.spec.python);
        cmd.arg("-u")
            .arg("-c")
            .arg(BRIDGE_PY)
            .current_dir(&self.spec.floor_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log));
        cmd.env_clear()
            .envs(self.spec.inherited_env(std::env::vars_os()));
        cmd.env("PYTHONUNBUFFERED", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1");
        for (k, v) in &self.spec.env {
            cmd.env(k, v);
        }
        for (var, secret) in &self.spec.secrets {
            if secret.restricted {
                return Err(fatal(format!(
                    "{}: credential {:?} is restricted",
                    self.prefix(),
                    secret.name
                )));
            }
            let value = std::env::var_os(&secret.name).ok_or_else(|| {
                fatal(format!(
                    "{}: credential {:?} is not set",
                    self.prefix(),
                    secret.name
                ))
            })?;
            cmd.env(var, value);
        }
        let mut process = cmd.spawn().map_err(|e| {
            fatal(format!(
                "{}: start {}: {e}",
                self.prefix(),
                self.spec.python
            ))
        })?;
        let stdin = process.stdin.take().expect("piped");
        let stdout = process.stdout.take().expect("piped");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let end = line.is_err();
                if tx.send(line).is_err() || end {
                    break;
                }
            }
        });
        Ok(Running {
            process,
            stdin,
            lines: rx,
        })
    }

    fn hello(&mut self, running: &mut Running) -> Result<Value, Failure> {
        let body = json!({
            "kind": self.spec.kind.as_str(),
            "settings": self.spec.settings,
            "floor_dir": self.spec.floor_dir.to_string_lossy(),
        });
        let id = self.take_id();
        match exchange(running, id, "hello", body, self.spec.timeout) {
            Err(ExchangeError::Reply(e)) => Err(Failure::Fatal(format!("{}: {e}", self.prefix()))),
            Err(ExchangeError::Io(e)) => Err(Failure::Broken(format!("{}: {e}", self.prefix()))),
            Ok(v) => Ok(v),
        }
    }

    fn take_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// The running child, started (and greeted) if there is none.
    fn running(&mut self) -> Result<Running, Failure> {
        if let Some(running) = self.child.take() {
            return Ok(running);
        }
        let mut running = self.spawn()?;
        match self.hello(&mut running) {
            Ok(_) => Ok(running),
            Err(f) => {
                stop(running, Duration::from_secs(5));
                Err(f)
            }
        }
    }

    /// One request, with one restart if the child broke.
    fn call(&mut self, op: &str, body: Value) -> Result<Value, String> {
        let mut last = String::new();
        for attempt in 0..2 {
            if attempt == 1 {
                self.restarts += 1;
            }
            let mut running = match self.running() {
                Ok(r) => r,
                Err(Failure::Fatal(e)) => return Err(e),
                Err(Failure::Broken(e)) => {
                    last = e;
                    continue;
                }
            };
            let id = self.take_id();
            match exchange(&mut running, id, op, body.clone(), self.spec.timeout) {
                Ok(v) => {
                    self.child = Some(running);
                    return Ok(v);
                }
                Err(ExchangeError::Reply(e)) => {
                    self.child = Some(running);
                    return Err(format!("{}: {e}", self.prefix()));
                }
                Err(ExchangeError::Io(e)) => {
                    kill(running);
                    last = format!("{}: {op}: {e}", self.prefix());
                }
            }
        }
        Err(last)
    }
}

impl Drop for BridgeSink {
    fn drop(&mut self) {
        if let Some(running) = self.child.take() {
            // End of input: the bridge flushes its open runs and exits.
            stop(running, self.spec.timeout);
        }
    }
}

/// How one exchange failed.
enum ExchangeError {
    /// The bridge answered `ok: false`.
    Reply(String),
    /// No answer.
    Io(String),
}

/// Send one request and read its reply.
fn exchange(
    running: &mut Running,
    id: u64,
    op: &str,
    mut body: Value,
    timeout: Duration,
) -> Result<Value, ExchangeError> {
    if let Value::Object(map) = &mut body {
        map.insert("id".into(), json!(id));
        map.insert("op".into(), json!(op));
    }
    let mut line = serde_json::to_string(&body).map_err(|e| ExchangeError::Io(e.to_string()))?;
    line.push('\n');
    running
        .stdin
        .write_all(line.as_bytes())
        .and_then(|()| running.stdin.flush())
        .map_err(|e| ExchangeError::Io(format!("write: {e}")))?;
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let text = match running.lines.recv_timeout(left) {
            Ok(Ok(text)) => text,
            Ok(Err(e)) => return Err(ExchangeError::Io(format!("read: {e}"))),
            Err(RecvTimeoutError::Timeout) => {
                return Err(ExchangeError::Io(format!(
                    "no answer in {}s",
                    timeout.as_secs()
                )));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(ExchangeError::Io("the bridge exited".into()));
            }
        };
        let Ok(reply) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if reply.get("id").and_then(Value::as_u64) != Some(id) {
            continue;
        }
        if reply.get("ok").and_then(Value::as_bool) == Some(true) {
            return Ok(reply);
        }
        let error = reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("failed");
        return Err(ExchangeError::Reply(clean(error)));
    }
}

/// An error text kept short and on one line.
fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(ERROR_MAX)
        .collect()
}

/// Close the child's input and wait up to `grace` for it to exit; then kill it.
fn stop(running: Running, grace: Duration) {
    let Running {
        mut process, stdin, ..
    } = running;
    drop(stdin);
    let deadline = Instant::now() + grace;
    loop {
        match process.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            _ => break,
        }
    }
    let _ = process.kill();
    let _ = process.wait();
}

fn kill(running: Running) {
    let Running { mut process, .. } = running;
    let _ = process.kill();
    let _ = process.wait();
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn open_log(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    if std::fs::metadata(path).is_ok_and(|m| m.len() > LOG_MAX_BYTES) {
        std::fs::remove_file(path)?;
    }
    options.open(path)
}

fn parse_floor(value: Option<&Value>) -> Floor {
    let Some(value) = value else {
        return Floor::default();
    };
    Floor {
        steps: value
            .get("steps")
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| v.as_i64().map(|s| (k.clone(), s)))
                    .collect()
            })
            .unwrap_or_default(),
        params: value
            .get("params")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|p| p.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default(),
        seq: value.get("seq").and_then(Value::as_u64),
    }
}

fn status_text(status: RunStatus) -> &'static str {
    match status {
        RunStatus::Running => "running",
        RunStatus::Finished => "finished",
        RunStatus::Failed => "failed",
        RunStatus::Killed => "killed",
    }
}

impl Sink for BridgeSink {
    fn name(&self) -> &str {
        &self.spec.name
    }

    fn kind(&self) -> &'static str {
        self.spec.kind.as_str()
    }

    fn boundary(&self) -> Boundary {
        self.spec.boundary
    }

    fn limits(&self) -> Limits {
        LIMITS
    }

    fn open(&mut self, _cleared: &Cleared, request: &OpenRequest) -> Result<Opened, String> {
        let reply = self.call(
            "open",
            json!({"request": {
                "root_run_uid": request.root_run_uid,
                "project": request.project,
                "run_name": request.run_name,
                "tags": request.tags,
                "start_ms": request.start_ms,
                "known_id": request.known_id,
            }}),
        )?;
        let text = |k: &str| reply.get(k).and_then(Value::as_str).map(str::to_string);
        Ok(Opened {
            external_id: text("external_id")
                .ok_or_else(|| format!("{}: open answered no id", self.prefix()))?,
            container_id: text("container_id").unwrap_or_default(),
            url: text("url"),
            floor: parse_floor(reply.get("floor")),
            created: reply.get("created").and_then(Value::as_bool) == Some(true),
        })
    }

    fn floor(&mut self, _cleared: &Cleared, external_id: &str) -> Result<Floor, String> {
        let reply = self.call("floor", json!({"external_id": external_id}))?;
        Ok(parse_floor(reply.get("floor")))
    }

    fn send(&mut self, _cleared: &Cleared, external_id: &str, batch: &Batch) -> Result<(), String> {
        let metrics: Vec<Value> = batch
            .metrics
            .iter()
            .map(|m| {
                json!({
                    "key": m.key, "value": m.value, "timestamp_ms": m.timestamp_ms,
                    "step": m.step, "seq": m.seq, "epoch": m.epoch,
                })
            })
            .collect();
        self.call(
            "send",
            json!({
                "external_id": external_id,
                "metrics": metrics,
                "params": batch.params,
                "tags": batch.tags,
            }),
        )
        .map(|_| ())
    }

    fn set_status(
        &mut self,
        _cleared: &Cleared,
        external_id: &str,
        status: RunStatus,
        end_ms: Option<i64>,
    ) -> Result<(), String> {
        self.call(
            "status",
            json!({
                "external_id": external_id,
                "status": status_text(status),
                "end_ms": end_ms,
            }),
        )
        .map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn spec(toml: &str) -> BridgeSpec {
        let config = crate::config::TrackConfig::parse(toml).unwrap();
        BridgeSpec::of(&config.track.sink[0], Path::new("/state")).unwrap()
    }

    /// EMIT-S4: a child takes only the variables the allowlist names; a
    /// variable that would steer a library (a destination, a credential, a
    /// dashboard, what it gathers) stays behind, and the network's proxies
    /// reach only an off-box child.
    #[test]
    fn a_child_inherits_only_the_allowlist() {
        let parent = || {
            [
                ("PATH", "/usr/bin"),
                ("HOME", "/home/u"),
                ("LC_ALL", "C.UTF-8"),
                ("HF_HOME", "/home/u/.hf"),
                ("HTTPS_PROXY", "http://proxy:3128"),
                ("WANDB_BASE_URL", "https://wandb.example"),
                ("GRADIO_SHARE", "True"),
                ("GRADIO_SERVER_NAME", "0.0.0.0"),
                ("TRACKIO_WRITE_TOKEN", "t"),
                ("TRACKIO_SERVER_URL", "http://198.51.100.1"),
                ("TRACKIO_SPACE_ID", "leak/space"),
                ("TRACKIO_BUCKET_ID", "b"),
                ("TRACKIO_WEBHOOK_URL", "https://hook.example"),
                ("SYSTEM", "spaces"),
                ("WANDB_API_KEY", "k"),
                ("WANDB_MODE", "online"),
                ("WANDB_DISABLE_GIT", "false"),
                ("WANDB__DISABLE_STATS", "false"),
                ("HF_TOKEN", "h"),
                ("PYTHONPATH", "/evil"),
                ("BLUT_TEST_WANDB_KEY", "k"),
            ]
            .map(|(k, v)| (OsString::from(k), OsString::from(v)))
        };
        let names = |spec: &BridgeSpec| {
            let mut names: Vec<String> = spec
                .inherited_env(parent())
                .into_iter()
                .map(|(k, _)| k.into_string().unwrap())
                .collect();
            names.sort();
            names
        };
        let local_trackio =
            spec("[[track.sink]]\nname = \"t\"\nkind = \"trackio\"\npython = \"python3\"\n");
        assert_eq!(names(&local_trackio), ["HF_HOME", "HOME", "LC_ALL", "PATH"]);
        let off_box_trackio = spec(
            "[[track.sink]]\nname = \"t\"\nkind = \"trackio\"\npython = \"python3\"\n\
             server_url = \"https://trackio.example\"\n",
        );
        assert_eq!(
            names(&off_box_trackio),
            ["HF_HOME", "HOME", "HTTPS_PROXY", "LC_ALL", "PATH"]
        );
        let off_box_wandb = spec(
            "[[track.sink]]\nname = \"w\"\nkind = \"wandb\"\npython = \"python3\"\n\
             sync = \"on-finish\"\n",
        );
        assert_eq!(
            names(&off_box_wandb),
            [
                "HF_HOME",
                "HOME",
                "HTTPS_PROXY",
                "LC_ALL",
                "PATH",
                "WANDB_BASE_URL"
            ]
        );
        // What the sink sets itself: a dashboard on loopback, never shared.
        assert!(
            local_trackio
                .env
                .contains(&("GRADIO_SHARE".into(), "False".into()))
        );
        assert!(
            local_trackio
                .env
                .contains(&("GRADIO_SERVER_NAME".into(), "127.0.0.1".into()))
        );
        assert_eq!(off_box_wandb.settings["off_box"], true);
        assert_eq!(local_trackio.settings["off_box"], false);
    }
}
