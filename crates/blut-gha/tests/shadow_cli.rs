// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The built `blut-gha` binary, end to end and offline: a loopback fixture
//! GitHub (`BLUT_GHA_API_URL`), a throwaway App key made by openssl at test
//! time, every XDG directory in a temp dir, and recording shims for
//! systemd-run, systemctl and blut first on PATH.
//!
//! - Shadow mode makes zero calls to systemd-run, systemctl or blut.
//! - The key (base64 and PEM body), the JWT, the installation token and a
//!   jitconfig appear in no file under the temp dirs, no log line, the
//!   snapshot, `status` output, or a child's environment or argv.
//! - A scope mismatch exits 78 and makes no further calls.
#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use base64::Engine as _;

/// One canned answer.
#[derive(Clone)]
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

fn answer(status: u16, body: serde_json::Value) -> Answer {
    Answer {
        status,
        headers: vec![
            ("x-ratelimit-remaining".into(), "4900".into()),
            ("x-ratelimit-limit".into(), "5000".into()),
            ("etag".into(), format!("\"{}\"", body.to_string().len())),
        ],
        body: body.to_string(),
    }
}

/// One request the fixture saw.
#[derive(Clone, Debug)]
struct Seen {
    method: String,
    path: String,
    authorization: String,
}

/// A loopback HTTP/1.1 server answering from a route table.
struct Fixture {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Fixture {
    fn start(routes: BTreeMap<(String, String), Answer>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (seen2, stop2) = (seen.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(s) = stream {
                    serve(s, &routes, &seen2);
                }
            }
        });
        Self {
            port,
            seen,
            stop,
            thread: Some(thread),
        }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn serve(stream: TcpStream, routes: &BTreeMap<(String, String), Answer>, seen: &Mutex<Vec<Seen>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut headers = BTreeMap::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0; len];
    let _ = reader.read_exact(&mut body);
    seen.lock().unwrap().push(Seen {
        method: method.clone(),
        path: path.clone(),
        authorization: headers.get("authorization").cloned().unwrap_or_default(),
    });
    let a = routes.get(&(method, path)).cloned().unwrap_or(Answer {
        status: 599,
        headers: vec![],
        body: "{\"message\":\"fixture: no route\"}".into(),
    });
    let mut out = format!(
        "HTTP/1.1 {} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n",
        a.status,
        a.body.len()
    );
    for (k, v) in &a.headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str("\r\n");
    out.push_str(&a.body);
    let mut s = stream;
    let _ = s.write_all(out.as_bytes());
    let _ = s.flush();
}

/// A random lowercase hex string, from the kernel.
fn random_hex(n: usize) -> String {
    let mut buf = vec![0u8; n / 2];
    std::fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut buf)
        .unwrap();
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// The test's world: temp dirs, shims, a key.
struct World {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    shim_log: PathBuf,
    key_pem: String,
    key_b64: String,
}

impl World {
    fn new(gha_toml: &str) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        for d in [
            "home",
            "config/blut",
            "state",
            "data",
            "cache",
            "runtime",
            "shims",
            "keys",
        ] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(root.join("config/blut/gha.toml"), gha_toml).unwrap();
        // Recording shims: any call appends its argv and environment.
        let shim_log = root.join("shim-calls.log");
        for name in ["systemd-run", "systemctl", "blut"] {
            let path = root.join("shims").join(name);
            std::fs::write(
                &path,
                format!(
                    "#!/bin/sh\n{{ echo \"argv: $0 $*\"; env; echo; }} >> '{}'\nexit 0\n",
                    shim_log.display()
                ),
            )
            .unwrap();
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        // A throwaway App key, made here; never in the tree. It lives
        // outside the scanned dirs so only leaks are found.
        let key_tmp = tempfile::tempdir().unwrap();
        let key_path = key_tmp.path().join("app.pem");
        let st = Command::new("openssl")
            .args(["genrsa", "-traditional", "-out"])
            .arg(&key_path)
            .arg("2048")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("these tests need the openssl CLI");
        assert!(st.success());
        let key_pem = std::fs::read_to_string(&key_path).unwrap();
        let key_b64 = base64::engine::general_purpose::STANDARD.encode(key_pem.as_bytes());
        Self {
            _tmp: tmp,
            root,
            shim_log,
            key_pem,
            key_b64,
        }
    }

    fn run(&self, args: &[&str], api: &str, with_creds: bool) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_blut-gha"));
        cmd.args(args)
            .env_clear()
            .env("HOME", self.root.join("home"))
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("XDG_CACHE_HOME", self.root.join("cache"))
            .env("XDG_RUNTIME_DIR", self.root.join("runtime"))
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.root.join("shims").display()),
            )
            .env("BLUT_GHA_API_URL", api);
        if with_creds {
            cmd.env("BLUT_GHA_APP_ID", "4242")
                .env("BLUT_GHA_APP_KEY_B64", &self.key_b64);
        }
        cmd.output().unwrap()
    }

    fn state(&self) -> PathBuf {
        self.root.join("state/blut-gha")
    }

    /// Every file under the temp root, with its bytes.
    fn files(&self) -> Vec<(PathBuf, Vec<u8>)> {
        fn walk(dir: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if let Ok(b) = std::fs::read(&p) {
                    out.push((p, b));
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
}

const GHA_TOML: &str = r#"
[app]
installation_id = 77

[[repo]]
name = "o/alpha"
labels = ["self-hosted", "linux"]
slots = 2

[[repo]]
name = "o/beta"
labels = ["self-hosted"]
"#;

fn routes(token: &str, jitconfig: &str, listed: &[&str]) -> BTreeMap<(String, String), Answer> {
    let mut r = BTreeMap::new();
    let mut add = |m: &str, p: &str, a: Answer| {
        r.insert((m.to_string(), p.to_string()), a);
    };
    add(
        "GET",
        "/app/installations/77",
        answer(
            200,
            serde_json::json!({"id": 77, "repository_selection": "selected"}),
        ),
    );
    add(
        "POST",
        "/app/installations/77/access_tokens",
        answer(
            201,
            serde_json::json!({"token": token, "expires_at": "2030-01-01T00:00:00Z",
                "permissions": {"actions": "read", "metadata": "read"}}),
        ),
    );
    let repos: Vec<_> = listed
        .iter()
        .map(|n| serde_json::json!({"full_name": n}))
        .collect();
    add(
        "GET",
        "/installation/repositories?per_page=100&page=1",
        answer(
            200,
            serde_json::json!({"total_count": repos.len(), "repositories": repos}),
        ),
    );
    let empty = serde_json::json!({"total_count": 0, "workflow_runs": []});
    for repo in ["o/alpha", "o/beta"] {
        add(
            "GET",
            &format!("/repos/{repo}"),
            answer(200, serde_json::json!({"private": true})),
        );
        add(
            "GET",
            &format!("/repos/{repo}/actions/runs?status=in_progress&per_page=100"),
            answer(200, empty.clone()),
        );
    }
    add(
        "GET",
        "/repos/o/beta/actions/runs?status=queued&per_page=100",
        answer(200, empty),
    );
    add(
        "GET",
        "/repos/o/alpha/actions/runs?status=queued&per_page=100",
        answer(
            200,
            serde_json::json!({"total_count": 1, "workflow_runs": [{
                "id": 500, "name": "CI", "path": ".github/workflows/ci.yml", "head_branch": "main",
                "run_number": 12, "status": "queued", "updated_at": "2030-01-01T00:00:00Z"}]}),
        ),
    );
    // A planted jitconfig in a field blut-gha does not read: raw answers
    // must never be persisted or logged.
    add(
        "GET",
        "/repos/o/alpha/actions/runs/500/jobs?filter=latest&per_page=100",
        answer(
            200,
            serde_json::json!({"total_count": 1, "jobs": [{
                "id": 9001, "run_id": 500, "status": "queued", "labels": ["self-hosted", "linux"],
                "created_at": "2030-01-01T00:00:00Z", "name": "build",
                "encoded_jit_config": jitconfig}]}),
        ),
    );
    r
}

#[test]
fn shadow_poll_starts_nothing_and_leaks_no_credential() {
    let w = World::new(GHA_TOML);
    let token = format!("ghs_{}", random_hex(36));
    let jitconfig = random_hex(64);
    let fx = Fixture::start(routes(&token, &jitconfig, &["o/alpha", "o/beta"]));
    let out = w.run(&["poll", "--once"], &fx.url(), true);
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(
        stderr.contains("shadow FileTicket o/alpha job 9001"),
        "{stderr}"
    );

    // Shadow mode: zero calls to systemd-run, systemctl or blut.
    assert!(
        !w.shim_log.exists(),
        "a shim was called: {:?}",
        std::fs::read_to_string(&w.shim_log)
    );

    // The JWT went to App endpoints, the token to the rest.
    let seen = fx.seen();
    let bearer = |s: &Seen| {
        s.authorization
            .strip_prefix("Bearer ")
            .unwrap_or("")
            .to_string()
    };
    let jwts: Vec<String> = seen
        .iter()
        .filter(|s| s.path.starts_with("/app/"))
        .map(bearer)
        .collect();
    assert!(!jwts.is_empty() && jwts.iter().all(|j| j.split('.').count() == 3));
    assert!(
        seen.iter()
            .filter(|s| !s.path.starts_with("/app/"))
            .all(|s| bearer(s) == token)
    );
    assert!(seen.iter().any(|s| s.method == "POST"));

    // The snapshot exists, is private, and holds the decision.
    let snap_path = w.state().join("snapshot.json");
    use std::os::unix::fs::PermissionsExt as _;
    assert_eq!(
        std::fs::metadata(&snap_path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let snap: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&snap_path).unwrap()).unwrap();
    assert_eq!(snap["repos"]["o/alpha"]["tickets"][0]["for_job"], 9001);
    assert_eq!(snap["installation"]["poll_permissions"]["actions"], "read");

    // status makes no API call.
    let before = fx.seen().len();
    let status = w.run(&["status"], &fx.url(), false);
    assert_eq!(status.status.code(), Some(0));
    assert_eq!(fx.seen().len(), before, "status called the API");
    let status_text = String::from_utf8_lossy(&status.stdout).to_string();
    assert!(status_text.contains("o/alpha"), "{status_text}");
    let status_json = w.run(&["status", "--json"], &fx.url(), false);
    let status_json = String::from_utf8_lossy(&status_json.stdout).to_string();

    // No credential anywhere.
    let mut secrets: Vec<(String, String)> = vec![
        ("the key (base64)".into(), w.key_b64.clone()),
        ("the installation token".into(), token.clone()),
        ("a jitconfig".into(), jitconfig.clone()),
    ];
    for j in &jwts {
        secrets.push(("the JWT".into(), j.clone()));
        // Its signature alone, too.
        secrets.push((
            "the JWT signature".into(),
            j.rsplit('.').next().unwrap().to_string(),
        ));
    }
    for l in w.key_pem.lines().filter(|l| !l.starts_with("-----")) {
        secrets.push(("a PEM body line".into(), l.to_string()));
    }
    let files = w.files();
    assert!(files.iter().any(|(p, _)| p == &snap_path));
    for (what, s) in &secrets {
        for (path, bytes) in &files {
            assert!(
                !String::from_utf8_lossy(bytes).contains(s.as_str()),
                "{what} is in {}",
                path.display()
            );
        }
        for (name, text) in [
            ("stderr", &stderr),
            ("stdout", &stdout),
            ("status", &status_text),
            ("status --json", &status_json),
        ] {
            assert!(!text.contains(s.as_str()), "{what} is in {name}");
        }
    }
}

#[test]
fn a_scope_mismatch_exits_78_and_stops() {
    let w = World::new(GHA_TOML);
    let token = format!("ghs_{}", random_hex(36));
    let fx = Fixture::start(routes(&token, "x", &["o/alpha", "o/beta", "o/extra"]));
    let out = w.run(&["poll", "--once"], &fx.url(), true);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(78), "{stderr}");
    assert!(
        stderr.contains("o/extra") && stderr.contains("Acting on nothing"),
        "{stderr}"
    );
    let seen = fx.seen();
    assert_eq!(
        seen.last().unwrap().path,
        "/installation/repositories?per_page=100&page=1"
    );
    assert!(!seen.iter().any(|s| s.path.starts_with("/repos/")));
    assert!(!w.shim_log.exists());
}

#[test]
fn missing_credentials_exit_78_without_a_request_or_a_value() {
    let w = World::new(GHA_TOML);
    let fx = Fixture::start(BTreeMap::new());
    let out = w.run(&["poll", "--once"], &fx.url(), false);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(78), "{stderr}");
    assert!(
        stderr.contains("BLUT_GHA_APP_ID") && stderr.contains("secrets run"),
        "{stderr}"
    );
    assert!(fx.seen().is_empty());
    // A key stored as raw PEM (not base64) is refused without echoing it.
    let cmd_out = {
        let mut c = Command::new(env!("CARGO_BIN_EXE_blut-gha"));
        c.args(["poll", "--once"])
            .env_clear()
            .env("HOME", w.root.join("home"))
            .env("XDG_CONFIG_HOME", w.root.join("config"))
            .env("XDG_STATE_HOME", w.root.join("state"))
            .env("BLUT_GHA_API_URL", fx.url())
            .env("BLUT_GHA_APP_ID", "4242")
            .env("BLUT_GHA_APP_KEY_B64", &w.key_pem);
        c.output().unwrap()
    };
    let err = String::from_utf8_lossy(&cmd_out.stderr).to_string();
    assert_eq!(cmd_out.status.code(), Some(78), "{err}");
    assert!(err.contains("not base64"), "{err}");
    for l in w.key_pem.lines().filter(|l| !l.starts_with("-----")) {
        assert!(!err.contains(l), "the key is in stderr");
    }
    assert!(fx.seen().is_empty());
}

#[test]
fn plain_http_is_refused_off_loopback() {
    let w = World::new(GHA_TOML);
    let out = w.run(&["poll", "--once"], "http://api.github.com", true);
    assert_eq!(out.status.code(), Some(78));
    assert!(String::from_utf8_lossy(&out.stderr).contains("BLUT_GHA_API_URL"));
}
