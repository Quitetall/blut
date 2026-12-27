// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Test support: an in-test MLflow stub on a loopback `TcpListener`, a stub
//! `blut` that records `exp link` calls, and engine-file fixtures.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blut_track::config::TrackConfig;
use blut_track::source::Paths;
use blut_track::{PollOptions, PollReport, Poller};
use serde_json::{Value, json};

// ── the MLflow stub ─────────────────────────────────────────────────

/// One request the stub saw.
#[derive(Clone, Debug)]
pub struct Seen {
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub body: Value,
    pub authorization: Option<String>,
}

/// One logged metric value.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub key: String,
    pub value: f64,
    pub step: i64,
    pub timestamp: i64,
}

/// A run the stub holds.
#[derive(Clone, Debug, Default)]
pub struct StubRun {
    pub id: String,
    pub experiment_id: String,
    pub name: String,
    pub tags: BTreeMap<String, String>,
    pub params: BTreeMap<String, String>,
    pub metrics: Vec<Point>,
    pub status: String,
    pub statuses: Vec<String>,
    pub end_time: Option<i64>,
}

/// What the stub holds.
#[derive(Debug, Default)]
pub struct StubState {
    pub experiments: Vec<(String, String)>,
    pub runs: Vec<StubRun>,
    pub requests: Vec<Seen>,
}

impl StubState {
    pub fn run(&self, id: &str) -> &StubRun {
        self.runs.iter().find(|r| r.id == id).expect("run exists")
    }

    pub fn count(&self, path_end: &str) -> usize {
        self.requests
            .iter()
            .filter(|r| r.path.ends_with(path_end))
            .count()
    }

    /// Insert a run of experiment `name`, tagged with `blut.run_uid`.
    pub fn seed_run(&mut self, experiment: &str, root: &str, points: &[(&str, i64)]) -> String {
        let eid = self.experiment_id(experiment);
        let id = format!("run{}", self.runs.len() + 1);
        let mut run = StubRun {
            id: id.clone(),
            experiment_id: eid,
            name: root.into(),
            status: "RUNNING".into(),
            ..StubRun::default()
        };
        run.tags.insert("blut.run_uid".into(), root.into());
        for (key, step) in points {
            run.metrics.push(Point {
                key: (*key).into(),
                value: 1.0,
                step: *step,
                timestamp: 0,
            });
        }
        self.runs.push(run);
        id
    }

    fn experiment_id(&mut self, name: &str) -> String {
        if let Some((id, _)) = self.experiments.iter().find(|(_, n)| n == name) {
            return id.clone();
        }
        let id = (self.experiments.len() + 1).to_string();
        self.experiments.push((id.clone(), name.into()));
        id
    }
}

/// The stub server.
pub struct Stub {
    pub url: String,
    pub state: Arc<Mutex<StubState>>,
}

impl Stub {
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let url = format!("http://{}", listener.local_addr().unwrap());
        let state = Arc::new(Mutex::new(StubState::default()));
        let shared = Arc::clone(&state);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let _ = serve(stream, &shared);
                });
            }
        });
        Self { url, state }
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, StubState> {
        self.state.lock().unwrap()
    }
}

fn decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("00");
                out.push(u8::from_str_radix(hex, 16).unwrap_or(b'?'));
                i += 2;
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn serve(stream: TcpStream, shared: &Mutex<StubState>) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();
    let mut length = 0usize;
    let mut authorization = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
            if name.eq_ignore_ascii_case("authorization") {
                authorization = Some(value.trim().to_string());
            }
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (
            p.to_string(),
            q.split('&')
                .filter_map(|kv| kv.split_once('='))
                .map(|(k, v)| (decode(k), decode(v)))
                .collect(),
        ),
        None => (target.clone(), BTreeMap::new()),
    };
    let seen = Seen {
        method,
        path: path.clone(),
        query: query.clone(),
        body: body.clone(),
        authorization,
    };
    let (status, reply) = {
        let mut state = shared.lock().unwrap();
        state.requests.push(seen);
        route(&mut state, &path, &query, &body)
    };
    let text = reply.to_string();
    let mut stream = stream;
    write!(
        stream,
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )?;
    stream.flush()
}

fn missing() -> (u16, Value) {
    (
        404,
        json!({"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no"}),
    )
}

fn invalid(message: &str) -> (u16, Value) {
    (
        400,
        json!({"error_code": "INVALID_PARAMETER_VALUE", "message": message}),
    )
}

fn run_json(run: &StubRun) -> Value {
    // Like MLflow: the latest value per key (max step, then latest time).
    let mut latest: BTreeMap<&str, &Point> = BTreeMap::new();
    for p in &run.metrics {
        let slot = latest.entry(&p.key).or_insert(p);
        if (p.step, p.timestamp) >= (slot.step, slot.timestamp) {
            *slot = p;
        }
    }
    json!({
        "info": {
            "run_id": run.id,
            "experiment_id": run.experiment_id,
            "run_name": run.name,
            "status": run.status,
        },
        "data": {
            "metrics": latest.values().map(|p| json!({
                "key": p.key, "value": p.value, "step": p.step.to_string(), "timestamp": p.timestamp,
            })).collect::<Vec<_>>(),
            "params": run.params.iter().map(|(k, v)| json!({"key": k, "value": v})).collect::<Vec<_>>(),
            "tags": run.tags.iter().map(|(k, v)| json!({"key": k, "value": v})).collect::<Vec<_>>(),
        }
    })
}

fn pairs(v: &Value) -> Vec<(String, String)> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|p| {
            (
                p["key"].as_str().unwrap_or("").to_string(),
                p["value"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect()
}

fn route(
    state: &mut StubState,
    path: &str,
    query: &BTreeMap<String, String>,
    body: &Value,
) -> (u16, Value) {
    let Some(endpoint) = path.strip_prefix("/api/2.0/mlflow/") else {
        return missing();
    };
    match endpoint {
        "experiments/get-by-name" => {
            let name = query.get("experiment_name").cloned().unwrap_or_default();
            match state.experiments.iter().find(|(_, n)| *n == name) {
                Some((id, n)) => (200, json!({"experiment": {"experiment_id": id, "name": n}})),
                None => missing(),
            }
        }
        "experiments/create" => {
            let name = body["name"].as_str().unwrap_or("").to_string();
            if state.experiments.iter().any(|(_, n)| *n == name) {
                return (400, json!({"error_code": "RESOURCE_ALREADY_EXISTS"}));
            }
            let id = state.experiment_id(&name);
            (200, json!({"experiment_id": id}))
        }
        "runs/get" => {
            let id = query.get("run_id").cloned().unwrap_or_default();
            match state.runs.iter().find(|r| r.id == id) {
                Some(run) => (200, json!({"run": run_json(run)})),
                None => missing(),
            }
        }
        "runs/search" => {
            let filter = body["filter"].as_str().unwrap_or("");
            let want = filter.split('\'').nth(1).unwrap_or("");
            let ids: Vec<String> = body["experiment_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let runs: Vec<Value> = state
                .runs
                .iter()
                .filter(|r| ids.contains(&r.experiment_id))
                .filter(|r| r.tags.get("blut.run_uid").map(String::as_str) == Some(want))
                .take(1)
                .map(run_json)
                .collect();
            (200, json!({"runs": runs}))
        }
        "runs/create" => {
            let id = format!("run{}", state.runs.len() + 1);
            let mut run = StubRun {
                id: id.clone(),
                experiment_id: body["experiment_id"].as_str().unwrap_or("").into(),
                name: body["run_name"].as_str().unwrap_or("").into(),
                status: "RUNNING".into(),
                ..StubRun::default()
            };
            for (k, v) in pairs(&body["tags"]) {
                run.tags.insert(k, v);
            }
            let reply = json!({"run": run_json(&run)});
            state.runs.push(run);
            (200, reply)
        }
        "runs/log-batch" => {
            let id = body["run_id"].as_str().unwrap_or("").to_string();
            let metrics = body["metrics"].as_array().cloned().unwrap_or_default();
            let params = pairs(&body["params"]);
            let tags = pairs(&body["tags"]);
            if metrics.len() > 1000
                || params.len() > 100
                || tags.len() > 100
                || metrics.len() + params.len() + tags.len() > 1000
            {
                return invalid("too many entities");
            }
            let Some(run) = state.runs.iter_mut().find(|r| r.id == id) else {
                return missing();
            };
            for (k, v) in &params {
                if run.params.get(k).is_some_and(|old| old != v) {
                    return invalid("changing param values is not allowed");
                }
            }
            for (k, v) in params {
                run.params.insert(k, v);
            }
            for (k, v) in tags {
                run.tags.insert(k, v);
            }
            for m in metrics {
                run.metrics.push(Point {
                    key: m["key"].as_str().unwrap_or("").into(),
                    value: m["value"].as_f64().unwrap_or(f64::NAN),
                    step: m["step"].as_i64().unwrap_or(0),
                    timestamp: m["timestamp"].as_i64().unwrap_or(0),
                });
            }
            (200, json!({}))
        }
        "runs/update" => {
            let id = body["run_id"].as_str().unwrap_or("").to_string();
            let Some(run) = state.runs.iter_mut().find(|r| r.id == id) else {
                return missing();
            };
            run.status = body["status"].as_str().unwrap_or("").into();
            run.statuses.push(run.status.clone());
            run.end_time = body["end_time"].as_i64();
            (
                200,
                json!({"run_info": {"run_id": id, "status": run.status}}),
            )
        }
        _ => missing(),
    }
}

// ── engine files ────────────────────────────────────────────────────

/// A sandbox: a data dir, a jobs dir, a state dir, a stub `blut`.
pub struct Fixture {
    pub dir: tempfile::TempDir,
    pub data: PathBuf,
    pub jobs: PathBuf,
    pub state: PathBuf,
    pub blut: PathBuf,
    pub link_log: PathBuf,
    pub started: i64,
}

/// Write the sweep's validation of `<data>/datasets.db` as it is now,
/// covering the jobs the last one covered.
pub fn validate(data: &Path) {
    use blut_track::sinks::custody::stat;
    use blut_types::trust::{
        CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA, CustodyValidated, FileFingerprint, StatRead,
        StoreEpoch,
    };
    let registry = data.join("datasets.db");
    let StatRead::Found(identity) = stat(&registry) else {
        panic!("the registry stats");
    };
    let jobs = std::fs::read_to_string(data.join(CUSTODY_VALIDATED))
        .ok()
        .and_then(|text| serde_json::from_str::<CustodyValidated>(&text).ok())
        .map(|validated| validated.jobs)
        .unwrap_or_default();
    let validated = CustodyValidated {
        schema: CUSTODY_VALIDATED_SCHEMA.into(),
        epochs: vec![StoreEpoch {
            path: registry.clone(),
            epoch: 1,
            generation: None,
            history: None,
        }],
        files: vec![FileFingerprint {
            path: registry,
            stat: Some(identity),
        }],
        jobs,
        validated_unix: 1,
    };
    std::fs::write(
        data.join(CUSTODY_VALIDATED),
        serde_json::to_vec(&validated).unwrap(),
    )
    .unwrap();
}

/// Cover `job` in `<data>`'s validation, as a sweep that judged it would.
pub fn cover(data: &Path, job: &str) {
    use blut_types::trust::{CUSTODY_VALIDATED, CustodyValidated};
    let path = data.join(CUSTODY_VALIDATED);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut validated: CustodyValidated = serde_json::from_str(&text).unwrap();
    validated.jobs.push(job.to_string());
    validated.jobs.sort();
    validated.jobs.dedup();
    std::fs::write(&path, serde_json::to_vec(&validated).unwrap()).unwrap();
}

pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

impl Fixture {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let jobs = dir.path().join("jobs");
        let state = dir.path().join("state");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(&jobs).unwrap();
        // A store the sweep validated, so a held run does not run the sweep.
        std::fs::write(data.join("datasets.db"), b"registry").unwrap();
        validate(&data);
        let link_log = dir.path().join("links.log");
        let blut = dir.path().join("blut");
        // A stub `blut`: `export names` answers every name open, as the
        // engine does for a name that spells nothing withheld; anything
        // else records its arguments, and is refused when `refuse` exists.
        let script = format!(
            "#!/bin/sh\n\
             if [ \"$1\" = export ] && [ \"$2\" = names ]; then\n\
             printf '{{\"schema\":\"blut.export-names/v1\",\"open\":['\n\
             sep=''\n\
             while IFS= read -r name; do printf '%s\"%s\"' \"$sep\" \"$name\"; sep=','; done\n\
             printf ']}}\\n'\n\
             exit 0\n\
             fi\n\
             if [ -e '{refuse}' ]; then echo 'refused' >&2; exit 1; fi\n\
             printf '%s\\n' \"$*\" >> '{log}'\n\
             echo '{{\"appended\":true}}'\n",
            refuse = dir.path().join("refuse").display(),
            log = link_log.display(),
        );
        std::fs::write(&blut, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&blut, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        Self {
            dir,
            data,
            jobs,
            state,
            blut,
            link_log,
            // In the future, so a fresh state's `since` never hides them.
            started: now_unix() + 3600,
        }
    }

    pub fn env(&self) -> impl Fn(&str) -> Option<OsString> + '_ {
        move |name| match name {
            "LAMU_TRAIN_DATA_DIR" => Some(self.data.clone().into_os_string()),
            "LAMU_TRAIN_JOBS_DIR" => Some(self.jobs.clone().into_os_string()),
            _ => None,
        }
    }

    pub fn paths(&self) -> Paths {
        Paths::from_env(&self.env(), None).unwrap()
    }

    /// A config with `sinks` (`name = url`) and `routes` as TOML text.
    pub fn config(&self, sinks: &[(&str, &str)], routes: &str) -> TrackConfig {
        let mut text = format!("[track]\nblut = {:?}\n", self.blut.display().to_string());
        for (name, url) in sinks {
            text.push_str(&format!(
                "\n[[track.sink]]\nname = {name:?}\nkind = \"mlflow\"\nurl = {url:?}\n"
            ));
        }
        text.push_str(routes);
        TrackConfig::parse(&text).unwrap()
    }

    pub fn poller(&self, config: TrackConfig) -> Poller {
        Poller::new(config, self.paths(), self.state.clone()).unwrap()
    }

    pub fn append(&self, path: &Path, line: &Value) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(f, "{line}").unwrap();
    }

    pub fn ledger(&self, line: &Value) {
        self.append(&self.data.join("run-ledger.jsonl"), line);
    }

    pub fn exp_ledger(&self, line: &Value) {
        self.append(&self.data.join("exp-ledger.jsonl"), line);
    }

    /// A `RunStarted` line of `run_uid` in `tenant`. Its job directory gets
    /// what every engine launch writes before its run starts: the tenant
    /// marker and an Open v2 custody record.
    pub fn started(&self, run_uid: &str, tenant: &str, track: Value) -> Value {
        self.custody(run_uid, tenant, blut_types::trust::VerdictWord::Open);
        json!({
            "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": run_uid,
            "recipe": "train", "intent": "probe", "started_unix": self.started,
            "tenant": tenant, "experiment": "lr", "arm": "warmup", "seed": 3,
            "identity": {"blut_job_id": run_uid}, "track": track,
            "some_future_field": {"x": 1},
        })
    }

    /// Write `job`'s tenant marker and a v2 custody record of `verdict`,
    /// over recipe args whose `optimizer` is a recorded token.
    pub fn custody(&self, job: &str, tenant: &str, verdict: blut_types::trust::VerdictWord) {
        use blut_types::trust::{
            CUSTODY_INPUTS, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_MARKER, CUSTODY_RECORD,
            CUSTODY_SCHEMA_V2, CUSTODY_WORD_V2, CustodyRecordV2, Grant, LaunchBase, Reason,
            ReasonCode, TENANT_MARKER, VerdictWord,
        };
        use sha2::Digest as _;
        let dir = self.jobs.join(job);
        std::fs::create_dir_all(&dir).unwrap();
        let inputs = serde_json::to_vec(&json!({
            "schema": CUSTODY_INPUTS_SCHEMA_V2, "job_id": job,
            "inputs": [{"origin": {"source": "recipe-args"}, "value": {"optimizer": "adamw"}}],
            "leaves": {"/0/optimizer": {"class": "token"}},
        }))
        .unwrap();
        std::fs::write(dir.join(CUSTODY_INPUTS), &inputs).unwrap();
        let reasons = match verdict {
            VerdictWord::Open => vec![],
            VerdictWord::Restricted => vec![Reason {
                code: ReasonCode::UnknownPath,
                origin: None,
                pointer: String::new(),
            }],
        };
        let record = CustodyRecordV2 {
            schema: CUSTODY_SCHEMA_V2.into(),
            judge: 1,
            resolver: 1,
            job_id: job.into(),
            tenant: tenant.into(),
            minted_unix: 0,
            verdict,
            reasons,
            base: LaunchBase::default(),
            inputs_digest: faster_hex::hex_string(&sha2::Sha256::digest(&inputs)),
            grants: vec![Grant::OwnJob],
            reads: vec![],
            restriction_epoch: 1,
        };
        std::fs::write(
            dir.join(CUSTODY_RECORD),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join(TENANT_MARKER), tenant).unwrap();
        std::fs::write(dir.join(CUSTODY_MARKER), CUSTODY_WORD_V2).unwrap();
        cover(&self.data, job);
    }

    pub fn resumed(&self, job: &str, attempt: u32) -> Value {
        json!({
            "kind": "run_started", "schema": "blut.run-ledger/v1",
            "run_uid": format!("{job}~a{attempt}"), "recipe": "train", "intent": "probe",
            "started_unix": self.started + 100, "tenant": "research",
            "identity": {"blut_job_id": job}, "parent_run_uid": job, "attempt": attempt,
        })
    }

    pub fn ended(&self, run_uid: &str, outcome: &str) -> Value {
        json!({
            "kind": "run_ended", "schema": "blut.run-ledger/v1", "run_uid": run_uid,
            "ended_unix": self.started + 50, "duration_secs": 50, "outcome": outcome,
            "tier": "draft", "identity": {"blut_job_id": run_uid},
        })
    }

    pub fn metrics_path(&self, job: &str) -> PathBuf {
        self.jobs.join(job).join("track").join("metrics.jsonl")
    }

    pub fn params_path(&self, job: &str) -> PathBuf {
        self.jobs.join(job).join("track").join("params.jsonl")
    }

    /// Point `seq` at `step` with `values`, from a line with no mark.
    pub fn point(&self, job: &str, seq: u64, step: i64, values: Value) {
        self.append(
            &self.metrics_path(job),
            &json!({
                "kind": "metric", "v": 1, "seq": seq, "at_ms": 1_000 + seq, "node_idx": 0,
                "stage": "train", "step": step, "source": "metric", "values": values,
                "restricted": false,
            }),
        );
    }

    /// `params`, from a line with no mark.
    pub fn params(&self, job: &str, params: Value) {
        self.append(
            &self.params_path(job),
            &json!({"kind": "params", "at_ms": 1, "origin": "trainer", "params": params,
                    "restricted": false}),
        );
    }

    pub fn links(&self) -> Vec<String> {
        std::fs::read_to_string(&self.link_log)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    pub fn poll(&self, poller: &mut Poller) -> PollReport {
        poller.poll_once(&PollOptions::new()).unwrap()
    }
}
