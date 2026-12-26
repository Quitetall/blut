// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The MLflow sink, over the tracking server's REST API (`/api/2.0/mlflow`).
//!
//! - The experiment is got by name, else created (a race that loses to
//!   another creator gets it again).
//! - A run is found by its id when a link names one, else by
//!   `runs/search` on the tag `blut.run_uid` = the root run uid, else made by
//!   `runs/create` with its tags.
//! - `runs/log-batch` takes at most 1000 metrics, 100 params and 100 tags,
//!   1000 in all, per request.
//! - `runs/get` gives the floor: the latest step per key, the params set and
//!   the `blut.seq` tag.
//! - `runs/update` sets the status.
//!
//! The token is a `SecretRef`, resolved from the environment at each request
//! and never kept. Error texts carry the endpoint, the HTTP status and
//! MLflow's `error_code`, never a response body: a body may echo run data.

use std::time::Duration;

use blut_types::secrets::SecretRef;
use reqwest::blocking::{Client, RequestBuilder};
use serde_json::{Value, json};

use super::{
    Batch, Boundary, Cleared, Floor, Limits, OpenRequest, Opened, RunStatus, Sink, boundary_of,
};

/// The tag a run is found by.
pub const RUN_UID_TAG: &str = "blut.run_uid";
/// The tag that holds the highest `seq` delivered.
pub const SEQ_TAG: &str = "blut.seq";

/// MLflow's limits on one `runs/log-batch`.
pub const LIMITS: Limits = Limits {
    metrics: 1000,
    params: 100,
    tags: 100,
    total: 1000,
};

/// An MLflow tracking server.
pub struct MlflowSink {
    name: String,
    base: String,
    token: Option<SecretRef>,
    default_experiment: String,
    boundary: Boundary,
    client: Client,
}

impl MlflowSink {
    /// A sink `name` at `url`.
    pub fn new(
        name: impl Into<String>,
        url: &str,
        token: Option<SecretRef>,
        default_experiment: impl Into<String>,
    ) -> Result<Self, String> {
        let boundary = boundary_of(url);
        #[expect(
            clippy::disallowed_methods,
            reason = "the MLflow REST client, an EGRESS entry (blut::export::surfaces)"
        )]
        // No redirect is followed (EMIT-S2): a 307 or 308 would resend the
        // batch, bearer token included, to wherever the server named, which no
        // custody judged. A redirect is an error.
        let mut builder = Client::builder()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("blut-track/", env!("CARGO_PKG_VERSION")));
        if boundary == Boundary::Local {
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|e| format!("http client: {e}"))?;
        Ok(Self {
            name: name.into(),
            base: url.trim_end_matches('/').to_string(),
            token,
            default_experiment: default_experiment.into(),
            boundary,
            client,
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}/api/2.0/mlflow/{path}", self.base)
    }

    fn authorize(&self, request: RequestBuilder) -> Result<RequestBuilder, String> {
        let Some(token) = &self.token else {
            return Ok(request);
        };
        if token.restricted {
            return Err(format!(
                "sink {:?}: token {:?} is restricted",
                self.name, token.name
            ));
        }
        let value = std::env::var(&token.name)
            .map_err(|_| format!("sink {:?}: token {:?} is not set", self.name, token.name))?;
        Ok(request.bearer_auth(value))
    }

    /// Send `request` for `what`; `Ok(None)` for a 404 whose `error_code`
    /// is `RESOURCE_DOES_NOT_EXIST`.
    fn call(&self, what: &str, request: RequestBuilder) -> Result<Option<Value>, String> {
        let response = self
            .authorize(request)?
            .send()
            .map_err(|e| format!("mlflow {what}: {}", without_url(&e)))?;
        let status = response.status();
        let body: Value = response.json().unwrap_or(Value::Null);
        if status.is_success() {
            return Ok(Some(body));
        }
        let code = body
            .get("error_code")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if status.as_u16() == 404 && code == "RESOURCE_DOES_NOT_EXIST" {
            return Ok(None);
        }
        Err(format!("mlflow {what}: HTTP {} {code}", status.as_u16()))
    }

    fn get(&self, path: &str, query: &[(&str, &str)]) -> Result<Option<Value>, String> {
        self.call(path, self.client.get(self.endpoint(path)).query(query))
    }

    fn post(&self, path: &str, body: &Value) -> Result<Option<Value>, String> {
        self.call(path, self.client.post(self.endpoint(path)).json(body))
    }

    fn experiment_id(&self, name: &str) -> Result<String, String> {
        let by_name = |sink: &Self| {
            sink.get("experiments/get-by-name", &[("experiment_name", name)])
                .map(|found| {
                    found.and_then(|v| {
                        v.pointer("/experiment/experiment_id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
                })
        };
        if let Some(id) = by_name(self)? {
            return Ok(id);
        }
        match self.post("experiments/create", &json!({ "name": name })) {
            Ok(Some(created)) => created
                .get("experiment_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| "mlflow experiments/create: no experiment_id".to_string()),
            // Another creator won the race: it exists now.
            Ok(None) | Err(_) => by_name(self)?
                .ok_or_else(|| format!("mlflow: could not get or create experiment {name:?}")),
        }
    }

    fn url_of(&self, experiment_id: &str, run_id: &str) -> String {
        format!("{}/#/experiments/{experiment_id}/runs/{run_id}", self.base)
    }
}

/// A reqwest error without its URL (which is the configured server's, but a
/// query string may carry an experiment name).
fn without_url(e: &reqwest::Error) -> String {
    let kind = if e.is_timeout() {
        "timed out"
    } else if e.is_connect() {
        "could not connect"
    } else {
        "request failed"
    };
    kind.to_string()
}

/// A key MLflow accepts: letters, digits, `_ - . /` and space; 250 at most.
pub fn sanitize_key(key: &str) -> String {
    let mut out: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push('_');
    }
    out.truncate(250);
    out
}

/// What a `runs/get` or `runs/search` run holds.
fn floor_of(run: &Value) -> Floor {
    let mut floor = Floor::default();
    let data = run.get("data");
    for m in data
        .and_then(|d| d.get("metrics"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let (Some(key), Some(step)) = (
            m.get("key").and_then(Value::as_str),
            m.get("step").and_then(as_i64),
        ) {
            let slot = floor.steps.entry(key.to_string()).or_insert(step);
            *slot = (*slot).max(step);
        }
    }
    for p in data
        .and_then(|d| d.get("params"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(key) = p.get("key").and_then(Value::as_str) {
            floor.params.push(key.to_string());
        }
    }
    for t in data
        .and_then(|d| d.get("tags"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if t.get("key").and_then(Value::as_str) == Some(SEQ_TAG) {
            floor.seq = t
                .get("value")
                .and_then(Value::as_str)
                .and_then(|v| v.parse().ok());
        }
    }
    floor
}

/// MLflow writes int64 fields as JSON strings in some versions.
fn as_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
}

fn pairs(items: &[(String, String)]) -> Vec<Value> {
    items
        .iter()
        .map(|(k, v)| json!({ "key": k, "value": v }))
        .collect()
}

impl Sink for MlflowSink {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> &'static str {
        "mlflow"
    }

    fn boundary(&self) -> Boundary {
        self.boundary
    }

    fn limits(&self) -> Limits {
        LIMITS
    }

    fn open(&mut self, _cleared: &Cleared, request: &OpenRequest) -> Result<Opened, String> {
        if let Some(id) = &request.known_id {
            let run = self
                .get("runs/get", &[("run_id", id)])?
                .ok_or_else(|| format!("mlflow: the linked run {id} is gone"))?;
            let run = run.get("run").cloned().unwrap_or(Value::Null);
            let experiment_id = run
                .pointer("/info/experiment_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            return Ok(Opened {
                url: Some(self.url_of(&experiment_id, id)),
                external_id: id.clone(),
                container_id: experiment_id,
                floor: floor_of(&run),
                created: false,
            });
        }
        let name = request
            .project
            .clone()
            .unwrap_or_else(|| self.default_experiment.clone());
        let experiment_id = self.experiment_id(&name)?;
        if request.root_run_uid.contains(['\'', '\\', '`']) {
            return Err("mlflow: the run uid cannot be searched for".into());
        }
        let filter = format!("tags.`{RUN_UID_TAG}` = '{}'", request.root_run_uid);
        let found = self
            .post(
                "runs/search",
                &json!({
                    "experiment_ids": [experiment_id],
                    "filter": filter,
                    "max_results": 1,
                }),
            )?
            .unwrap_or(Value::Null);
        if let Some(run) = found
            .get("runs")
            .and_then(Value::as_array)
            .and_then(|r| r.first())
            && let Some(id) = run.pointer("/info/run_id").and_then(Value::as_str)
        {
            // The search result's data may be partial; read the run itself.
            let full = self
                .get("runs/get", &[("run_id", id)])?
                .and_then(|v| v.get("run").cloned())
                .unwrap_or_else(|| run.clone());
            return Ok(Opened {
                url: Some(self.url_of(&experiment_id, id)),
                external_id: id.to_string(),
                container_id: experiment_id,
                floor: floor_of(&full),
                created: false,
            });
        }
        let created = self
            .post(
                "runs/create",
                &json!({
                    "experiment_id": experiment_id,
                    "start_time": request.start_ms,
                    "run_name": request.run_name,
                    "tags": pairs(&request.tags),
                }),
            )?
            .unwrap_or(Value::Null);
        let id = created
            .pointer("/run/info/run_id")
            .and_then(Value::as_str)
            .ok_or("mlflow runs/create: no run_id")?
            .to_string();
        Ok(Opened {
            url: Some(self.url_of(&experiment_id, &id)),
            external_id: id,
            container_id: experiment_id,
            floor: Floor::default(),
            created: true,
        })
    }

    fn floor(&mut self, _cleared: &Cleared, external_id: &str) -> Result<Floor, String> {
        let run = self
            .get("runs/get", &[("run_id", external_id)])?
            .ok_or_else(|| format!("mlflow: the linked run {external_id} is gone"))?;
        Ok(floor_of(run.get("run").unwrap_or(&Value::Null)))
    }

    fn send(&mut self, _cleared: &Cleared, external_id: &str, batch: &Batch) -> Result<(), String> {
        let l = LIMITS;
        if batch.metrics.len() > l.metrics
            || batch.params.len() > l.params
            || batch.tags.len() > l.tags
            || batch.metrics.len() + batch.params.len() + batch.tags.len() > l.total
        {
            return Err("mlflow runs/log-batch: batch over the limits".into());
        }
        let metrics: Vec<Value> = batch
            .metrics
            .iter()
            .map(|m| {
                json!({
                    "key": m.key,
                    "value": m.value,
                    "timestamp": m.timestamp_ms,
                    "step": m.step,
                })
            })
            .collect();
        self.post(
            "runs/log-batch",
            &json!({
                "run_id": external_id,
                "metrics": metrics,
                "params": pairs(&batch.params),
                "tags": pairs(&batch.tags),
            }),
        )?
        .ok_or_else(|| format!("mlflow: run {external_id} is gone"))?;
        Ok(())
    }

    fn set_status(
        &mut self,
        _cleared: &Cleared,
        external_id: &str,
        status: RunStatus,
        end_ms: Option<i64>,
    ) -> Result<(), String> {
        let status = match status {
            RunStatus::Running => "RUNNING",
            RunStatus::Finished => "FINISHED",
            RunStatus::Failed => "FAILED",
            RunStatus::Killed => "KILLED",
        };
        let mut body = json!({ "run_id": external_id, "status": status });
        if let Some(end) = end_ms {
            body["end_time"] = json!(end);
        }
        self.post("runs/update", &body)?
            .ok_or_else(|| format!("mlflow: run {external_id} is gone"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loopback server that answers every request with `status` and
    /// `Location: location`, and how many requests it has read.
    fn answering(
        status: &'static str,
        location: String,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = hits.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
                }
                let text = String::from_utf8_lossy(&head).to_ascii_lowercase();
                let length = text
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|n| n.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut body = vec![0u8; length];
                let _ = stream.read_exact(&mut body);
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nLocation: {location}\r\nContent-Length: 2\r\n\
                     Content-Type: application/json\r\nConnection: close\r\n\r\n{{}}"
                );
            }
        });
        (url, hits)
    }

    /// EMIT-S2: a tracker that answers with a redirect is not followed.
    /// The batch and the token would go, unjudged, to the host it names; the
    /// send fails instead, and that host never hears from the sink.
    #[test]
    fn a_redirect_is_not_followed() {
        for status in [
            "307 Temporary Redirect",
            "308 Permanent Redirect",
            "302 Found",
        ] {
            let (elsewhere, hits) = answering("200 OK", String::new());
            let (url, _) = answering(status, format!("{elsewhere}/api/2.0/mlflow/runs/log-batch"));
            let mut sink = MlflowSink::new("t", &url, None, "Default").unwrap();
            let batch = Batch {
                metrics: vec![super::super::MetricOut {
                    key: "train/loss".into(),
                    value: 0.5,
                    timestamp_ms: 0,
                    step: 1,
                    seq: Some(1),
                    epoch: None,
                    restricted: false,
                }],
                ..Batch::default()
            };
            let sent = sink.send(&super::super::CLEARED, "run1", &batch);
            assert!(sent.is_err(), "{status}: {sent:?}");
            assert_eq!(
                hits.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "{status}"
            );
        }
    }

    #[test]
    fn keys_are_made_acceptable() {
        assert_eq!(sanitize_key("train/loss"), "train/loss");
        assert_eq!(sanitize_key("acc@1"), "acc_1");
        assert_eq!(sanitize_key(""), "_");
        assert_eq!(sanitize_key(&"k".repeat(300)).len(), 250);
    }

    #[test]
    fn the_floor_reads_steps_params_and_seq() {
        let run = json!({
            "data": {
                "metrics": [
                    {"key": "loss", "value": 1.0, "step": "7", "timestamp": 1},
                    {"key": "acc", "value": 1.0, "step": 3, "timestamp": 1},
                ],
                "params": [{"key": "lr", "value": "0.1"}],
                "tags": [{"key": "blut.seq", "value": "41"}, {"key": "x", "value": "y"}],
            }
        });
        let floor = floor_of(&run);
        assert_eq!(floor.steps["loss"], 7);
        assert_eq!(floor.steps["acc"], 3);
        assert_eq!(floor.params, vec!["lr".to_string()]);
        assert_eq!(floor.seq, Some(41));
    }
}
