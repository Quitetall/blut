// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! GitHub access, behind the [`Forge`] trait: [`ReqwestForge`] talks to the
//! API; tests use `FixtureForge`, which answers from a table and records
//! every request. [`GitHub`] is the typed client over either: it checks the
//! budget before each request and reads the rate-limit headers of each
//! answer.
//!
//! Redirects are not followed, so a credential never travels to a second
//! host. A moved repository reads as unreadable and is skipped.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::Read as _;

use serde::{Deserialize, Serialize};

use crate::auth::{self, Purpose, Secret};
use crate::budget::{Budget, RateHeaders};
use crate::reconcile::{JobObs, JobStatus};
use crate::visibility::{self, Visibility};

/// The public API.
pub const DEFAULT_API_URL: &str = "https://api.github.com";
/// Overrides the API root: GitHub Enterprise Server (`https://...`), or a
/// loopback fixture in tests. Plain `http` is accepted for loopback only.
pub const ENV_API_URL: &str = "BLUT_GHA_API_URL";
/// The REST API version asked for.
pub const API_VERSION: &str = "2022-11-28";
/// The largest response body read.
const MAX_BODY: u64 = 16 << 20;
/// Items per page.
pub const PER_PAGE: u32 = 100;
/// Pages read from `/installation/repositories` at most.
const MAX_PAGES: u32 = 10;

/// An HTTP method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Method {
    /// GET.
    Get,
    /// POST.
    Post,
    /// DELETE.
    Delete,
}

/// Which credential a request carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthKind {
    /// The App JWT (App endpoints).
    Jwt,
    /// An installation token.
    Token,
}

/// One request.
#[derive(Debug)]
pub struct Request<'a> {
    /// The method.
    pub method: Method,
    /// The path and query, from the API root (`/repos/o/r`).
    pub path: String,
    /// The credential kind.
    pub kind: AuthKind,
    /// The credential.
    pub bearer: &'a Secret,
    /// `If-None-Match`.
    pub if_none_match: Option<String>,
    /// A JSON body.
    pub body: Option<Vec<u8>>,
}

/// One answer.
#[derive(Debug, Clone, Default)]
pub struct Response {
    /// The status code.
    pub status: u16,
    /// Headers, with lowercased names.
    pub headers: BTreeMap<String, String>,
    /// The body.
    pub body: Vec<u8>,
}

/// The request did not get an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportError(pub String);

/// Something that answers GitHub API requests.
pub trait Forge {
    /// Send one request.
    fn send(&mut self, req: &Request<'_>) -> Result<Response, TransportError>;
}

/// The API root from the environment.
pub fn api_base(env: &dyn Fn(&str) -> Option<OsString>) -> Result<String, String> {
    let Some(raw) = env(ENV_API_URL) else {
        return Ok(DEFAULT_API_URL.to_string());
    };
    let raw = raw
        .into_string()
        .map_err(|_| format!("{ENV_API_URL} is not UTF-8"))?;
    let base = raw.trim().trim_end_matches('/').to_string();
    if base.starts_with("https://") && base.len() > "https://".len() {
        return Ok(base);
    }
    if let Some(rest) = base.strip_prefix("http://") {
        let authority = rest.split('/').next().unwrap_or("");
        let host = if authority.starts_with('[') {
            authority.split(']').next().map(|h| format!("{h}]"))
        } else {
            authority.split(':').next().map(str::to_string)
        };
        if matches!(host.as_deref(), Some("127.0.0.1" | "localhost" | "[::1]")) {
            return Ok(base);
        }
    }
    Err(format!(
        "{ENV_API_URL} must be an https:// URL (plain http only on loopback)"
    ))
}

/// The real API, through reqwest (blocking, rustls).
pub struct ReqwestForge {
    client: reqwest::blocking::Client,
    base: String,
}

impl ReqwestForge {
    /// A client for the API at `base`.
    pub fn new(base: &str) -> Result<Self, String> {
        #[expect(
            clippy::disallowed_methods,
            reason = "the GitHub API client, an EGRESS entry (blut::export::surfaces)"
        )]
        let client = reqwest::blocking::Client::builder()
            .user_agent(concat!("blut-gha/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .https_only(base.starts_with("https://"))
            .build()
            .map_err(|e| format!("cannot build the HTTP client: {e}"))?;
        Ok(Self {
            client,
            base: base.to_string(),
        })
    }
}

impl Forge for ReqwestForge {
    fn send(&mut self, req: &Request<'_>) -> Result<Response, TransportError> {
        let url = format!("{}{}", self.base, req.path);
        let mut rb = match req.method {
            Method::Get => self.client.get(&url),
            Method::Post => self.client.post(&url),
            Method::Delete => self.client.delete(&url),
        }
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", API_VERSION)
        .bearer_auth(req.bearer.expose());
        if let Some(tag) = &req.if_none_match {
            rb = rb.header("If-None-Match", tag);
        }
        if let Some(body) = &req.body {
            rb = rb
                .header("Content-Type", "application/json")
                .body(body.clone());
        }
        let resp = rb
            .send()
            .map_err(|e| TransportError(format!("{} {}: {e}", method_str(req.method), req.path)))?;
        let status = resp.status().as_u16();
        let headers = resp
            .headers()
            .iter()
            .filter_map(|(k, v)| {
                Some((
                    k.as_str().to_ascii_lowercase(),
                    v.to_str().ok()?.to_string(),
                ))
            })
            .collect();
        let mut body = Vec::new();
        resp.take(MAX_BODY).read_to_end(&mut body).map_err(|e| {
            TransportError(format!(
                "{} {}: reading the body: {e}",
                method_str(req.method),
                req.path
            ))
        })?;
        Ok(Response {
            status,
            headers,
            body,
        })
    }
}

fn method_str(m: Method) -> &'static str {
    match m {
        Method::Get => "GET",
        Method::Post => "POST",
        Method::Delete => "DELETE",
    }
}

/// How a typed call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Retry next tick: a network error, a 5xx, an odd answer.
    Transient,
    /// A configuration or permission problem that will not clear by itself.
    Refused,
    /// The budget said no, or a rate limit answered.
    Budget,
}

/// A typed call's failure. The message never holds a credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// What kind.
    pub kind: ErrorKind,
    /// What happened.
    pub msg: String,
}

impl ApiError {
    fn new(kind: ErrorKind, msg: impl Into<String>) -> Self {
        Self {
            kind,
            msg: msg.into(),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

/// GitHub's `message` field of an error body, cleaned and cut short.
fn error_message(body: &[u8]) -> String {
    let msg = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v.get("message")
                .and_then(|m| m.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default();
    msg.chars().filter(|c| !c.is_control()).take(200).collect()
}

/// An App installation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Installation {
    /// Its id.
    pub id: u64,
    /// `all` or `selected`.
    #[serde(default)]
    pub repository_selection: String,
}

/// An installation token and what it was granted.
#[derive(Debug)]
pub struct InstallationToken {
    /// The token.
    pub token: Secret,
    /// When it expires.
    pub expires_at: String,
    /// The permissions GitHub granted.
    pub permissions: BTreeMap<String, String>,
    /// The repositories it covers (`owner/repo`), when GitHub listed them.
    pub repositories: Vec<String>,
}

/// A workflow run in the queued or in-progress list.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunObs {
    /// The run id.
    pub id: u64,
    /// `queued`, `in_progress`, ...
    pub status: String,
    /// Its `updated_at`.
    pub updated_at: String,
    /// The workflow's name.
    pub workflow: String,
    /// The workflow file (`.github/workflows/ci.yml`).
    #[serde(default)]
    pub path: String,
    /// The branch.
    #[serde(default)]
    pub head_branch: Option<String>,
    /// The run number.
    pub run_number: u64,
    /// The triggering event.
    #[serde(default)]
    pub event: String,
}

/// A conditional list answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Listing<T> {
    /// 304: the same as the ETag's answer.
    NotModified,
    /// 200.
    Fresh {
        /// The new ETag.
        etag: Option<String>,
        /// SHA-256 of the body, hex.
        hash: String,
        /// The items.
        items: Vec<T>,
        /// `total_count`: more than `items` when the list was cut at one page.
        total: u64,
    },
}

/// SHA-256 of `bytes`, as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = ring::digest::digest(&ring::digest::SHA256, bytes);
    d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// Unix seconds of an RFC 3339 UTC time (`2026-12-10T12:34:56Z`).
pub fn parse_time(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let num = |from: usize, to: usize| s.get(from..to)?.parse::<u64>().ok();
    let (y, mo, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    let (h, mi, se) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    let rest = s.get(19..)?;
    let rest = match rest.strip_prefix('.') {
        Some(frac) => frac.trim_start_matches(|c: char| c.is_ascii_digit()),
        None => rest,
    };
    if rest != "Z" && rest != "+00:00" {
        return None;
    }
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 || y < 1970
    {
        return None;
    }
    let days = days_from_civil(y as i64, mo as i64, d as i64);
    u64::try_from(days)
        .ok()
        .map(|days| days * 86_400 + h * 3600 + mi * 60 + se)
}

/// Days since 1970-01-01 of a proleptic Gregorian date.
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[derive(Deserialize)]
struct RawToken {
    token: String,
    #[serde(default)]
    expires_at: String,
    #[serde(default)]
    permissions: BTreeMap<String, String>,
    #[serde(default)]
    repositories: Vec<RawRepo>,
}

#[derive(Deserialize)]
struct RawRepo {
    full_name: String,
}

#[derive(Deserialize)]
struct RawRepoPage {
    #[serde(default)]
    total_count: u64,
    #[serde(default)]
    repositories: Vec<RawRepo>,
}

#[derive(Deserialize)]
struct RawRunPage {
    #[serde(default)]
    total_count: u64,
    #[serde(default)]
    workflow_runs: Vec<RawRun>,
}

#[derive(Deserialize)]
struct RawRun {
    id: u64,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    head_branch: Option<String>,
    #[serde(default)]
    run_number: u64,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    updated_at: Option<String>,
    #[serde(default)]
    event: Option<String>,
}

#[derive(Deserialize)]
struct RawJobPage {
    #[serde(default)]
    total_count: u64,
    #[serde(default)]
    jobs: Vec<RawJob>,
}

#[derive(Deserialize)]
struct RawJob {
    id: u64,
    run_id: u64,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    labels: Vec<String>,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    workflow_name: Option<String>,
    #[serde(default)]
    head_branch: Option<String>,
    #[serde(default)]
    runner_name: Option<String>,
}

/// Which run list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunList {
    /// `?status=queued`.
    Queued,
    /// `?status=in_progress`.
    InProgress,
}

impl RunList {
    /// Both, in polling order.
    pub const ALL: [RunList; 2] = [RunList::Queued, RunList::InProgress];

    /// The query value and cache key.
    pub fn as_str(self) -> &'static str {
        match self {
            RunList::Queued => "queued",
            RunList::InProgress => "in_progress",
        }
    }
}

/// The typed client: budget-checked, rate-limit-aware calls.
pub struct GitHub<'a, F: Forge + ?Sized> {
    forge: &'a mut F,
    /// The budget, updated from every answer.
    pub budget: &'a mut Budget,
    reserve: u64,
    now: u64,
    /// Requests sent this tick.
    pub requests: u32,
    /// Of those, answered 304.
    pub not_modified: u32,
}

impl<'a, F: Forge + ?Sized> GitHub<'a, F> {
    /// A client for one tick at `now`.
    pub fn new(forge: &'a mut F, budget: &'a mut Budget, reserve: u64, now: u64) -> Self {
        Self {
            forge,
            budget,
            reserve,
            now,
            requests: 0,
            not_modified: 0,
        }
    }

    fn send(&mut self, req: Request<'_>, purpose: Purpose) -> Result<Response, ApiError> {
        let installation = req.kind == AuthKind::Token;
        let allowed = if installation {
            self.budget.allows(purpose, self.now, self.reserve)
        } else {
            self.budget.backoff_until.is_none_or(|u| self.now >= u)
        };
        if !allowed {
            return Err(ApiError::new(
                ErrorKind::Budget,
                format!(
                    "budget: not sending {} {}",
                    method_str(req.method),
                    req.path
                ),
            ));
        }
        self.requests += 1;
        let resp = self
            .forge
            .send(&req)
            .map_err(|e| ApiError::new(ErrorKind::Transient, e.0))?;
        let rate = RateHeaders::from_headers(&resp.headers);
        self.budget
            .observe(&rate, resp.status, &resp.body, installation, self.now);
        if resp.status == 304 {
            self.not_modified += 1;
        }
        if (resp.status == 403 || resp.status == 429)
            && (rate.retry_after.is_some()
                || rate.remaining == Some(0)
                || self.budget.backoff_until.is_some_and(|u| self.now < u))
        {
            return Err(ApiError::new(
                ErrorKind::Budget,
                format!(
                    "rate limited on {} {} ({}): {}",
                    method_str(req.method),
                    req.path,
                    resp.status,
                    error_message(&resp.body)
                ),
            ));
        }
        Ok(resp)
    }

    fn get(
        &mut self,
        path: String,
        kind: AuthKind,
        bearer: &Secret,
        etag: Option<&str>,
    ) -> Result<Response, ApiError> {
        self.send(
            Request {
                method: Method::Get,
                path,
                kind,
                bearer,
                if_none_match: etag.map(str::to_string),
                body: None,
            },
            Purpose::Poll,
        )
    }

    fn unexpected(&self, what: &str, resp: &Response) -> ApiError {
        let kind = if resp.status >= 500 || resp.status == 0 {
            ErrorKind::Transient
        } else {
            ErrorKind::Refused
        };
        ApiError::new(
            kind,
            format!(
                "{what}: HTTP {}: {}",
                resp.status,
                error_message(&resp.body)
            ),
        )
    }

    /// `GET /app/installations/{id}` with the App JWT.
    pub fn installation(&mut self, jwt: &Secret, id: u64) -> Result<Installation, ApiError> {
        let resp = self.get(format!("/app/installations/{id}"), AuthKind::Jwt, jwt, None)?;
        self.parse_installation(&format!("installation {id}"), &resp)
    }

    /// `GET /repos/{owner}/{repo}/installation` with the App JWT.
    pub fn installation_for_repo(
        &mut self,
        jwt: &Secret,
        repo: &str,
    ) -> Result<Installation, ApiError> {
        let resp = self.get(
            format!("/repos/{repo}/installation"),
            AuthKind::Jwt,
            jwt,
            None,
        )?;
        self.parse_installation(&format!("the App's installation on {repo}"), &resp)
    }

    fn parse_installation(&self, what: &str, resp: &Response) -> Result<Installation, ApiError> {
        if resp.status != 200 {
            return Err(self.unexpected(what, resp));
        }
        serde_json::from_slice(&resp.body).map_err(|e| {
            ApiError::new(
                ErrorKind::Transient,
                format!("{what}: unreadable answer: {e}"),
            )
        })
    }

    /// `POST /app/installations/{id}/access_tokens`, narrowed to
    /// `repositories` (names without the owner) and to `purpose`.
    pub fn mint(
        &mut self,
        jwt: &Secret,
        id: u64,
        repositories: &[String],
        purpose: Purpose,
    ) -> Result<InstallationToken, ApiError> {
        let body = auth::token_request_body(repositories, purpose)
            .to_string()
            .into_bytes();
        let mut resp = self.send(
            Request {
                method: Method::Post,
                path: format!("/app/installations/{id}/access_tokens"),
                kind: AuthKind::Jwt,
                bearer: jwt,
                if_none_match: None,
                body: Some(body),
            },
            purpose,
        )?;
        if resp.status != 201 {
            return Err(self.unexpected(&format!("minting a {} token", purpose.describe()), &resp));
        }
        let parsed = serde_json::from_slice::<RawToken>(&resp.body);
        auth::wipe(&mut resp.body);
        let raw = parsed.map_err(|_| {
            ApiError::new(
                ErrorKind::Transient,
                "the token answer is not the expected JSON",
            )
        })?;
        Ok(InstallationToken {
            token: Secret::new(raw.token),
            expires_at: raw.expires_at,
            permissions: raw.permissions,
            repositories: raw.repositories.into_iter().map(|r| r.full_name).collect(),
        })
    }

    /// `GET /installation/repositories`, every page: `owner/repo` names.
    pub fn installation_repositories(&mut self, token: &Secret) -> Result<Vec<String>, ApiError> {
        let mut names = Vec::new();
        for page in 1..=MAX_PAGES {
            let resp = self.get(
                format!("/installation/repositories?per_page={PER_PAGE}&page={page}"),
                AuthKind::Token,
                token,
                None,
            )?;
            if resp.status != 200 {
                return Err(self.unexpected("listing the installation's repositories", &resp));
            }
            let p: RawRepoPage = serde_json::from_slice(&resp.body).map_err(|e| {
                ApiError::new(
                    ErrorKind::Transient,
                    format!("installation repositories: unreadable answer: {e}"),
                )
            })?;
            let got = p.repositories.len();
            names.extend(p.repositories.into_iter().map(|r| r.full_name));
            if got == 0 || names.len() as u64 >= p.total_count {
                return Ok(names);
            }
        }
        Err(ApiError::new(
            ErrorKind::Refused,
            format!(
                "the installation lists more than {} repositories",
                MAX_PAGES * PER_PAGE
            ),
        ))
    }

    /// `GET /repos/{owner}/{repo}` classified by the allow-list. A transport
    /// error is unreadable; only the budget is an error.
    pub fn visibility(&mut self, token: &Secret, repo: &str) -> Result<Visibility, ApiError> {
        match self.get(format!("/repos/{repo}"), AuthKind::Token, token, None) {
            Ok(resp) => Ok(visibility::classify(resp.status, &resp.body)),
            Err(e) if e.kind == ErrorKind::Budget => Err(e),
            Err(_) => Ok(Visibility::Unreadable),
        }
    }

    /// One page of `GET /repos/{owner}/{repo}/actions/runs?status=...`.
    pub fn runs(
        &mut self,
        token: &Secret,
        repo: &str,
        list: RunList,
        etag: Option<&str>,
    ) -> Result<Listing<RunObs>, ApiError> {
        let path = format!(
            "/repos/{repo}/actions/runs?status={}&per_page={PER_PAGE}",
            list.as_str()
        );
        let resp = self.get(path, AuthKind::Token, token, etag)?;
        match resp.status {
            304 => Ok(Listing::NotModified),
            200 => {
                let page: RawRunPage = serde_json::from_slice(&resp.body).map_err(|e| {
                    ApiError::new(
                        ErrorKind::Transient,
                        format!("{repo} {} runs: unreadable answer: {e}", list.as_str()),
                    )
                })?;
                let items = page
                    .workflow_runs
                    .into_iter()
                    .map(|r| RunObs {
                        id: r.id,
                        status: r.status.unwrap_or_default(),
                        updated_at: r.updated_at.unwrap_or_default(),
                        workflow: r.name.unwrap_or_default(),
                        path: r.path.unwrap_or_default(),
                        head_branch: r.head_branch,
                        run_number: r.run_number,
                        event: r.event.unwrap_or_default(),
                    })
                    .collect();
                Ok(Listing::Fresh {
                    etag: resp.headers.get("etag").cloned(),
                    hash: sha256_hex(&resp.body),
                    items,
                    total: page.total_count,
                })
            }
            _ => Err(self.unexpected(&format!("{repo} {} runs", list.as_str()), &resp)),
        }
    }

    /// `GET /repos/{owner}/{repo}/actions/runs/{run}/jobs?filter=latest`.
    pub fn jobs(
        &mut self,
        token: &Secret,
        repo: &str,
        run: &RunObs,
        etag: Option<&str>,
    ) -> Result<Listing<JobObs>, ApiError> {
        let path = format!(
            "/repos/{repo}/actions/runs/{}/jobs?filter=latest&per_page={PER_PAGE}",
            run.id
        );
        let resp = self.get(path, AuthKind::Token, token, etag)?;
        match resp.status {
            304 => Ok(Listing::NotModified),
            200 => {
                let page: RawJobPage = serde_json::from_slice(&resp.body).map_err(|e| {
                    ApiError::new(
                        ErrorKind::Transient,
                        format!("{repo} run {} jobs: unreadable answer: {e}", run.id),
                    )
                })?;
                let now = self.now;
                let items = page
                    .jobs
                    .into_iter()
                    .map(|j| JobObs {
                        id: j.id,
                        run_id: j.run_id,
                        status: JobStatus::parse(j.status.as_deref().unwrap_or("")),
                        labels: j.labels,
                        created_at: j.created_at.as_deref().and_then(parse_time).unwrap_or(now),
                        name: j.name.unwrap_or_default(),
                        workflow: j.workflow_name.unwrap_or_else(|| run.workflow.clone()),
                        head_branch: j.head_branch.or_else(|| run.head_branch.clone()),
                        run_number: run.run_number,
                        runner_name: j.runner_name.filter(|n| !n.is_empty()),
                    })
                    .collect();
                Ok(Listing::Fresh {
                    etag: resp.headers.get("etag").cloned(),
                    hash: sha256_hex(&resp.body),
                    items,
                    total: page.total_count,
                })
            }
            _ => Err(self.unexpected(&format!("{repo} run {} jobs", run.id), &resp)),
        }
    }

    // ── live mode (S4-gha-live) ─────────────────────────────────────────

    fn send_token(
        &mut self,
        method: Method,
        path: String,
        token: &Secret,
        body: Option<serde_json::Value>,
        purpose: Purpose,
    ) -> Result<Response, ApiError> {
        self.send(
            Request {
                method,
                path,
                kind: AuthKind::Token,
                bearer: token,
                if_none_match: None,
                body: body.map(|b| b.to_string().into_bytes()),
            },
            purpose,
        )
    }

    /// `GET /repos/{owner}/{repo}/actions/runners` (one page of 100), or only
    /// the runners named `name`. Needs an administration token.
    pub fn runners(
        &mut self,
        token: &Secret,
        repo: &str,
        name: Option<&str>,
    ) -> Result<Vec<Runner>, ApiError> {
        let mut path = format!("/repos/{repo}/actions/runners?per_page={PER_PAGE}");
        if let Some(n) = name {
            path.push_str(&format!("&name={n}"));
        }
        let resp = self.send_token(Method::Get, path, token, None, Purpose::Admin)?;
        if resp.status != 200 {
            return Err(self.unexpected(&format!("{repo} runners"), &resp));
        }
        let page: RawRunnerPage = serde_json::from_slice(&resp.body).map_err(|e| {
            ApiError::new(
                ErrorKind::Transient,
                format!("{repo} runners: unreadable answer: {e}"),
            )
        })?;
        Ok(page
            .runners
            .into_iter()
            .filter(|r| name.is_none_or(|n| r.name == n))
            .map(|r| Runner {
                id: r.id,
                online: r.status.as_deref() == Some("online"),
                busy: r.busy,
                name: r.name,
            })
            .collect())
    }

    /// `DELETE /repos/{owner}/{repo}/actions/runners/{id}`. A runner that is
    /// gone already (404) counts as deleted.
    pub fn delete_runner(&mut self, token: &Secret, repo: &str, id: u64) -> Result<(), ApiError> {
        let resp = self.send_token(
            Method::Delete,
            format!("/repos/{repo}/actions/runners/{id}"),
            token,
            None,
            Purpose::Admin,
        )?;
        match resp.status {
            204 | 404 => Ok(()),
            _ => Err(self.unexpected(&format!("deleting {repo} runner {id}"), &resp)),
        }
    }

    /// `POST /repos/{owner}/{repo}/actions/runners/generate-jitconfig`. A
    /// registration of the same name answers 409: [`Jit::Conflict`].
    pub fn generate_jitconfig(
        &mut self,
        token: &Secret,
        repo: &str,
        req: &JitRequest<'_>,
    ) -> Result<Jit, ApiError> {
        let body = serde_json::json!({
            "name": req.name,
            "runner_group_id": req.runner_group_id,
            "labels": req.labels,
            "work_folder": req.work_folder,
        });
        let mut resp = self.send_token(
            Method::Post,
            format!("/repos/{repo}/actions/runners/generate-jitconfig"),
            token,
            Some(body),
            Purpose::Admin,
        )?;
        match resp.status {
            201 => {}
            409 => return Ok(Jit::Conflict),
            _ => {
                let e = self.unexpected(&format!("{repo} generate-jitconfig"), &resp);
                auth::wipe(&mut resp.body);
                return Err(e);
            }
        }
        let parsed = serde_json::from_slice::<RawJit>(&resp.body);
        auth::wipe(&mut resp.body);
        let raw = parsed.map_err(|_| {
            ApiError::new(
                ErrorKind::Transient,
                format!("{repo} generate-jitconfig: the answer is not the expected JSON"),
            )
        })?;
        Ok(Jit::Config {
            runner_id: raw.runner.id,
            config: Secret::new(raw.encoded_jit_config),
        })
    }

    /// `POST /repos/{owner}/{repo}/actions/runs/{id}/cancel`. A run that can
    /// no longer be cancelled (409: it finished) counts as done.
    pub fn cancel_run(&mut self, token: &Secret, repo: &str, run_id: u64) -> Result<(), ApiError> {
        let resp = self.send_token(
            Method::Post,
            format!("/repos/{repo}/actions/runs/{run_id}/cancel"),
            token,
            None,
            Purpose::CancelRun,
        )?;
        match resp.status {
            202 | 409 => Ok(()),
            _ => Err(self.unexpected(&format!("cancelling {repo} run {run_id}"), &resp)),
        }
    }
}

/// A registered self-hosted runner.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runner {
    /// Its id.
    pub id: u64,
    /// Its name.
    pub name: String,
    /// `status == "online"`.
    pub online: bool,
    /// On a job.
    pub busy: bool,
}

/// What a just-in-time runner is registered as.
#[derive(Debug)]
pub struct JitRequest<'a> {
    /// The runner's name.
    pub name: &'a str,
    /// The runner group (1 is the default group).
    pub runner_group_id: u64,
    /// Its labels.
    pub labels: &'a [String],
    /// Its work folder, relative to the agent.
    pub work_folder: &'a str,
}

/// A generate-jitconfig answer.
#[derive(Debug)]
pub enum Jit {
    /// The runner is registered; `config` is its encoded JIT config.
    Config {
        /// The registration's id.
        runner_id: u64,
        /// `encoded_jit_config`: a credential.
        config: Secret,
    },
    /// 409: a runner of that name is registered already.
    Conflict,
}

#[derive(Deserialize)]
struct RawRunnerPage {
    #[serde(default)]
    runners: Vec<RawRunner>,
}

#[derive(Deserialize)]
struct RawRunner {
    id: u64,
    #[serde(default)]
    name: String,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    busy: bool,
}

#[derive(Deserialize)]
struct RawJit {
    runner: RawJitRunner,
    encoded_jit_config: String,
}

#[derive(Deserialize)]
struct RawJitRunner {
    id: u64,
}

/// A Forge that answers from a table and records every request.
#[cfg(test)]
pub mod fixture {
    use super::*;
    use std::collections::VecDeque;

    /// One recorded request. `bearer` holds the credential so hygiene tests
    /// can look for it everywhere else.
    #[derive(Debug, Clone)]
    pub struct Call {
        pub method: Method,
        pub path: String,
        pub kind: AuthKind,
        pub bearer: String,
        pub if_none_match: Option<String>,
        pub body: Option<serde_json::Value>,
    }

    /// Answers by (method, path). Queued answers are used once each, in order;
    /// the last one repeats.
    #[derive(Default)]
    pub struct FixtureForge {
        routes: BTreeMap<(Method, String), VecDeque<Response>>,
        pub calls: Vec<Call>,
    }

    impl FixtureForge {
        pub fn new() -> Self {
            Self::default()
        }

        /// Add an answer for `method path`.
        pub fn on(&mut self, method: Method, path: &str, resp: Response) -> &mut Self {
            self.routes
                .entry((method, path.to_string()))
                .or_default()
                .push_back(resp);
            self
        }

        /// Replace every answer for `method path`.
        pub fn set(&mut self, method: Method, path: &str, resp: Response) -> &mut Self {
            self.routes
                .insert((method, path.to_string()), VecDeque::from([resp]));
            self
        }

        pub fn paths(&self) -> Vec<String> {
            self.calls.iter().map(|c| c.path.clone()).collect()
        }
    }

    impl Forge for FixtureForge {
        fn send(&mut self, req: &Request<'_>) -> Result<Response, TransportError> {
            self.calls.push(Call {
                method: req.method,
                path: req.path.clone(),
                kind: req.kind,
                bearer: req.bearer.expose().to_string(),
                if_none_match: req.if_none_match.clone(),
                body: req
                    .body
                    .as_ref()
                    .and_then(|b| serde_json::from_slice(b).ok()),
            });
            let q = self
                .routes
                .get_mut(&(req.method, req.path.clone()))
                .ok_or_else(|| {
                    TransportError(format!(
                        "fixture: no route for {:?} {}",
                        req.method, req.path
                    ))
                })?;
            if q.len() > 1 {
                Ok(q.pop_front().unwrap_or_default())
            } else {
                Ok(q.front().cloned().unwrap_or_default())
            }
        }
    }

    /// A JSON answer.
    pub fn json(status: u16, body: serde_json::Value) -> Response {
        Response {
            status,
            headers: BTreeMap::new(),
            body: body.to_string().into_bytes(),
        }
    }

    /// Add a header.
    pub fn with(mut r: Response, k: &str, v: &str) -> Response {
        r.headers.insert(k.to_ascii_lowercase(), v.to_string());
        r
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;

    #[test]
    fn times_parse_as_utc() {
        assert_eq!(parse_time("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_time("2026-12-10T12:34:56Z"), Some(1_796_906_096));
        assert_eq!(parse_time("2000-02-29T00:00:00Z"), Some(951_782_400));
        assert_eq!(parse_time("2026-12-10T12:34:56.123Z"), Some(1_796_906_096));
        assert_eq!(parse_time("2026-12-10T12:34:56+00:00"), Some(1_796_906_096));
        assert_eq!(parse_time("2026-12-10T12:34:56+01:00"), None);
        assert_eq!(parse_time("2026-13-10T12:34:56Z"), None);
        assert_eq!(parse_time("yesterday"), None);
    }

    #[test]
    fn api_base_accepts_https_and_loopback_http_only() {
        let env = |v: &'static str| move |k: &str| (k == ENV_API_URL).then(|| OsString::from(v));
        assert_eq!(api_base(&|_| None).unwrap(), DEFAULT_API_URL);
        assert_eq!(
            api_base(&env("https://ghe.example/api/v3/")).unwrap(),
            "https://ghe.example/api/v3"
        );
        assert_eq!(
            api_base(&env("http://127.0.0.1:8080")).unwrap(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(api_base(&env("http://[::1]:9")).unwrap(), "http://[::1]:9");
        assert!(api_base(&env("http://api.github.com")).is_err());
        assert!(api_base(&env("http://127.0.0.1.evil.example")).is_err());
        assert!(api_base(&env("ftp://x")).is_err());
    }

    #[test]
    fn rate_limited_answers_become_budget_errors() {
        let mut forge = FixtureForge::new();
        forge.on(
            Method::Get,
            "/repos/o/r",
            with(
                json(403, serde_json::json!({"message": "slow down"})),
                "retry-after",
                "30",
            ),
        );
        let mut budget = Budget::default();
        let token = Secret::new("t".into());
        let mut gh = GitHub::new(&mut forge, &mut budget, 1000, 100);
        let e = gh.visibility(&token, "o/r").unwrap_err();
        assert_eq!(e.kind, ErrorKind::Budget);
        // The back-off now stops the next request before it is sent.
        let e = gh.visibility(&token, "o/r").unwrap_err();
        assert_eq!(e.kind, ErrorKind::Budget);
        assert_eq!(gh.requests, 1);
        assert_eq!(budget.backoff_until, Some(130));
    }

    #[test]
    fn jobs_carry_their_run_fields() {
        let mut forge = FixtureForge::new();
        forge.on(
            Method::Get,
            "/repos/o/r/actions/runs/5/jobs?filter=latest&per_page=100",
            with(
                json(
                    200,
                    serde_json::json!({"total_count": 1, "jobs": [{
                        "id": 9, "run_id": 5, "status": "queued", "labels": ["self-hosted"],
                        "created_at": "2026-12-10T12:34:56Z", "name": "build", "runner_name": ""
                    }]}),
                ),
                "ETag",
                "W/\"j1\"",
            ),
        );
        let mut budget = Budget::default();
        let token = Secret::new("t".into());
        let mut gh = GitHub::new(&mut forge, &mut budget, 1000, 100);
        let run = RunObs {
            id: 5,
            status: "queued".into(),
            updated_at: String::new(),
            workflow: "CI".into(),
            path: ".github/workflows/ci.yml".into(),
            head_branch: Some("main".into()),
            run_number: 77,
            event: "push".into(),
        };
        let Listing::Fresh { etag, items, .. } = gh.jobs(&token, "o/r", &run, None).unwrap() else {
            panic!("expected a fresh listing");
        };
        assert_eq!(etag.as_deref(), Some("W/\"j1\""));
        let j = &items[0];
        assert_eq!((j.id, j.status, j.run_number), (9, JobStatus::Queued, 77));
        assert_eq!(j.workflow, "CI");
        assert_eq!(j.head_branch.as_deref(), Some("main"));
        assert_eq!(j.created_at, 1_796_906_096);
        assert_eq!(j.runner_name, None);
    }
}
