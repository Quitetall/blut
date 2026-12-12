// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Live mode end to end and offline (S4-gha-live): the built `blut-gha`
//! against a loopback fixture GitHub (`BLUT_GHA_API_URL`), a throwaway App key
//! made by openssl at test time, every XDG directory and blut's jobs directory
//! in a temp dir, and recording shims for systemd-run, systemctl and blut
//! first on PATH. Nothing here starts a unit, a runner or a real `blut`.
//!
//! - `poll --once` files the ticket as a ci.slice driver whose environment
//!   holds no BLUT_GHA_* variable;
//! - `blut-gha runner`, once its blut job is running, writes its marker and
//!   starts the poll unit; the next poll mints the jitconfig with an
//!   `administration:write` token; the runner deletes the file before run.sh;
//! - a driver ended by SIGTERM is re-ticketed by a restarted poller, and no
//!   run is cancelled;
//! - the key, the JWT, every token and the jitconfig appear in no file, log,
//!   argv or child environment.
#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use base64::Engine as _;

#[derive(Clone)]
struct Answer {
    status: u16,
    body: String,
}

fn answer(status: u16, body: serde_json::Value) -> Answer {
    Answer {
        status,
        body: body.to_string(),
    }
}

#[derive(Clone, Debug)]
struct Seen {
    method: String,
    path: String,
    authorization: String,
    body: String,
}

/// Token answers echo the requested permissions, with one token per purpose.
struct Tokens {
    poll: String,
    admin: String,
    cancel: String,
}

/// A loopback HTTP/1.1 fixture GitHub.
struct Fixture {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Fixture {
    fn start(routes: BTreeMap<(String, String), Answer>, tokens: Tokens) -> Self {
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
                    serve(s, &routes, &tokens, &seen2);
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

fn serve(
    stream: TcpStream,
    routes: &BTreeMap<(String, String), Answer>,
    tokens: &Tokens,
    seen: &Mutex<Vec<Seen>>,
) {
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
    let body = String::from_utf8_lossy(&body).to_string();
    seen.lock().unwrap().push(Seen {
        method: method.clone(),
        path: path.clone(),
        authorization: headers.get("authorization").cloned().unwrap_or_default(),
        body: body.clone(),
    });
    let a = if method == "POST" && path.ends_with("/access_tokens") {
        let req: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let perms = req["permissions"].clone();
        let token = if perms.get("administration").is_some() {
            &tokens.admin
        } else if perms["actions"] == "write" {
            &tokens.cancel
        } else {
            &tokens.poll
        };
        answer(
            201,
            serde_json::json!({"token": token, "expires_at": "2030-01-01T00:00:00Z",
                "permissions": perms}),
        )
    } else {
        routes.get(&(method, path)).cloned().unwrap_or(Answer {
            status: 599,
            body: "{\"message\":\"fixture: no route\"}".into(),
        })
    };
    let out = format!(
        "HTTP/1.1 {} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         x-ratelimit-remaining: 4900\r\nx-ratelimit-limit: 5000\r\nconnection: close\r\n\r\n{}",
        a.status,
        a.body.len(),
        a.body
    );
    let mut s = stream;
    let _ = s.write_all(out.as_bytes());
    let _ = s.flush();
}

fn random_hex(n: usize) -> String {
    let mut buf = vec![0u8; n / 2];
    std::fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut buf)
        .unwrap();
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

struct World {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    shim_log: PathBuf,
    key_pem: String,
    key_b64: String,
}

impl World {
    fn new() -> Self {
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
            "jobs",
            "work/1",
            "work/2",
        ] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(
            root.join("config/blut/gha.toml"),
            format!(
                "[app]\ninstallation_id = 77\n\
                 [[repo]]\nname = \"o/alpha\"\nlabels = [\"self-hosted\", \"linux\"]\nslots = 2\n\
                 mode = \"live\"\non_blut_cancel = \"cancel-run\"\non_supersede = \"cancel-run\"\n\
                 work_root = \"{}\"\nneeds = {{ ram = \"16G\" }}\n",
                root.join("work").display()
            ),
        )
        .unwrap();
        let shim_log = root.join("shim-calls.log");
        for name in ["systemd-run", "systemctl", "blut"] {
            let path = root.join("shims").join(name);
            std::fs::write(
                &path,
                format!(
                    "#!/bin/sh\n{{ echo \"argv: {name} $*\"; env | sed 's/^/env: /'; }} >> '{}'\nexit 0\n",
                    shim_log.display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        // The agents: run.sh records that it ran, whether the config file
        // was still there, and nothing of its environment.
        for n in 1..=2 {
            let run = root.join(format!("work/{n}/run.sh"));
            std::fs::write(
                &run,
                format!(
                    "#!/bin/sh\n{{ echo ran; [ -n \"$ACTIONS_RUNNER_INPUT_JITCONFIG\" ] && echo got-config; \
                     ls '{}'/*/ ; }} > '{}' 2>&1\nexit 0\n",
                    root.join("runtime/blut-gha").display(),
                    root.join(format!("run-{n}.log")).display()
                ),
            )
            .unwrap();
            std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let key_tmp = tempfile::tempdir().unwrap();
        let key_path = key_tmp.path().join("app.pem");
        let st = Command::new("openssl")
            .args(["genrsa", "-traditional", "-out"])
            .arg(&key_path)
            .arg("2048")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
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

    fn command(&self, args: &[&str], api: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_blut-gha"));
        cmd.args(args)
            .env_clear()
            .env("HOME", self.root.join("home"))
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("XDG_CACHE_HOME", self.root.join("cache"))
            .env("XDG_RUNTIME_DIR", self.root.join("runtime"))
            .env("LAMU_TRAIN_JOBS_DIR", self.root.join("jobs"))
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.root.join("shims").display()),
            )
            .env("BLUT_GHA_API_URL", api);
        cmd
    }

    fn poll(&self, api: &str) -> Output {
        self.command(&["poll", "--once"], api)
            .env("BLUT_GHA_APP_ID", "4242")
            .env("BLUT_GHA_APP_KEY_B64", &self.key_b64)
            .output()
            .unwrap()
    }

    fn shim_calls(&self) -> String {
        std::fs::read_to_string(&self.shim_log).unwrap_or_default()
    }

    fn snapshot(&self) -> serde_json::Value {
        serde_json::from_slice(
            &std::fs::read(self.root.join("state/blut-gha/snapshot.json")).unwrap(),
        )
        .unwrap()
    }

    fn ticket_ids(&self) -> Vec<String> {
        self.snapshot()["repos"]["o/alpha"]["tickets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["id"].as_str().unwrap().to_string())
            .collect()
    }

    /// The blut job of ticket `id`, as the engine records it.
    fn job(&self, id: &str, job: &str, state: &str, origin: Option<&str>) {
        let dir = self.root.join("jobs").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("planspec.json"),
            serde_json::json!({"name": id, "nodes": []}).to_string(),
        )
        .unwrap();
        std::fs::write(dir.join("launch.json"), "{}").unwrap();
        std::fs::write(dir.join("state"), state).unwrap();
        if let Some(o) = origin {
            std::fs::write(dir.join("cancel_origin.json"), o).unwrap();
        }
    }

    /// Let the next poll run in full, as the interval would after 30 s.
    fn skip_interval(&self) {
        let path = self.root.join("state/blut-gha/snapshot.json");
        let mut s = self.snapshot();
        s["budget"]["last_tick_at"] = serde_json::Value::Null;
        std::fs::write(&path, serde_json::to_vec(&s).unwrap()).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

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

fn routes(jitconfig: &str) -> BTreeMap<(String, String), Answer> {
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
        "GET",
        "/installation/repositories?per_page=100&page=1",
        answer(
            200,
            serde_json::json!({"total_count": 1, "repositories": [{"full_name": "o/alpha"}]}),
        ),
    );
    add(
        "GET",
        "/repos/o/alpha",
        answer(200, serde_json::json!({"private": true})),
    );
    add(
        "GET",
        "/repos/o/alpha/actions/runs?status=in_progress&per_page=100",
        answer(
            200,
            serde_json::json!({"total_count": 0, "workflow_runs": []}),
        ),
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
    add(
        "GET",
        "/repos/o/alpha/actions/runs/500/jobs?filter=latest&per_page=100",
        answer(
            200,
            serde_json::json!({"total_count": 1, "jobs": [{
                "id": 9001, "run_id": 500, "status": "queued", "labels": ["self-hosted", "linux"],
                "created_at": "2030-01-01T00:00:00Z", "name": "build"}]}),
        ),
    );
    add(
        "GET",
        "/repos/o/alpha/actions/runners?per_page=100",
        answer(200, serde_json::json!({"total_count": 0, "runners": []})),
    );
    add(
        "POST",
        "/repos/o/alpha/actions/runners/generate-jitconfig",
        answer(
            201,
            serde_json::json!({"runner": {"id": 31, "name": "alpha-local-1"},
                "encoded_jit_config": jitconfig}),
        ),
    );
    add(
        "POST",
        "/repos/o/alpha/actions/runs/500/cancel",
        answer(202, serde_json::json!({})),
    );
    r
}

fn tokens() -> Tokens {
    Tokens {
        poll: format!("ghs_{}", random_hex(36)),
        admin: format!("ghs_{}", random_hex(36)),
        cancel: format!("ghs_{}", random_hex(36)),
    }
}

#[test]
fn a_ticket_becomes_a_ci_slice_driver_and_its_runner_gets_a_config_from_the_next_poll() {
    let w = World::new();
    let jitconfig = random_hex(64);
    let t = tokens();
    let (poll_token, admin_token, cancel_token) =
        (t.poll.clone(), t.admin.clone(), t.cancel.clone());
    let fx = Fixture::start(routes(&jitconfig), t);

    // 1. The poll files the ticket.
    let out = w.poll(&fx.url());
    let mut logs = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.code(), Some(0), "{logs}");
    let ids = w.ticket_ids();
    assert_eq!(ids.len(), 1);
    let id = ids[0].clone();
    let calls = w.shim_calls();
    let argv = calls
        .lines()
        .find(|l| l.starts_with("argv: systemd-run"))
        .unwrap_or_else(|| panic!("no driver: {calls}"))
        .to_string();
    for want in [
        "--user --collect --slice=ci.slice".to_string(),
        format!("--unit={id}"),
        "-- blut run --class ci --pool gha-alpha --wait 23h".into(),
        "--project github.com/o/alpha".into(),
        "--supersede github.com/o/alpha:CI@refs/heads/main --supersede-ref refs/heads/main --generation 12"
            .into(),
    ] {
        assert!(argv.contains(&want), "{want} not in {argv}");
    }
    assert!(
        !calls.contains("BLUT_GHA_"),
        "a child saw a BLUT_GHA_ variable: {calls}"
    );
    let ticket_file = w.root.join(format!("state/blut-gha/tickets/{id}.toml"));
    assert_eq!(
        std::fs::metadata(&ticket_file)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert!(argv.ends_with(ticket_file.to_str().unwrap()), "{argv}");
    assert!(
        !fx.seen()
            .iter()
            .any(|s| s.path.ends_with("/generate-jitconfig")),
        "a jitconfig before admission"
    );

    // 2. The ledger admits it: blut runs the ticket's node.
    w.job(&id, "job-1", "running", None);
    let mut runner = w
        .command(
            &[
                "runner",
                "--repo",
                "o/alpha",
                "--ticket",
                &id,
                "--work-root",
                w.root.join("work").to_str().unwrap(),
                "--slots",
                "2",
                "--runner-prefix",
                "alpha-local",
            ],
            &fx.url(),
        )
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let marker = w
        .root
        .join("runtime/blut-gha")
        .join(&id)
        .join("admitted.json");
    let start = Instant::now();
    while !marker.exists() {
        assert!(start.elapsed() < Duration::from_secs(20), "no marker");
        std::thread::sleep(Duration::from_millis(50));
    }
    // The marker started the poll oneshot.
    let start = Instant::now();
    while !w
        .shim_calls()
        .contains("argv: systemctl --user start --no-block blut-gha-poll.service")
    {
        assert!(start.elapsed() < Duration::from_secs(20), "no poll trigger");
        std::thread::sleep(Duration::from_millis(50));
    }

    // 3. That poll mints the jitconfig with an administration:write token.
    let before = fx.seen().len();
    let out = w.poll(&fx.url());
    logs.push_str(&String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{logs}");
    let seen = fx.seen()[before..].to_vec();
    let mint = seen
        .iter()
        .position(|s| s.path.ends_with("/access_tokens") && s.body.contains("administration"))
        .unwrap_or_else(|| panic!("no admin token: {seen:?}"));
    let jit = seen
        .iter()
        .position(|s| s.path.ends_with("/generate-jitconfig"))
        .expect("no generate-jitconfig");
    assert!(mint < jit);
    assert_eq!(seen[jit].authorization, format!("Bearer {admin_token}"));
    assert!(
        seen[mint].body.contains("\"administration\":\"write\""),
        "{}",
        seen[mint].body
    );

    // 4. The runner takes the config, deletes it, then runs the agent.
    let ro = runner.wait_with_output_bounded(Duration::from_secs(30));
    logs.push_str(&ro.1);
    assert_eq!(ro.0, Some(0), "{logs}");
    let run_log = std::fs::read_to_string(w.root.join("run-1.log")).unwrap();
    assert!(
        run_log.contains("ran") && run_log.contains("got-config"),
        "{run_log}"
    );
    assert!(
        !run_log.contains("jitconfig"),
        "the config file outlived run.sh's start: {run_log}"
    );

    // 5. No credential anywhere.
    let mut secrets: Vec<(&str, String)> = vec![
        ("the key (base64)", w.key_b64.clone()),
        ("the poll token", poll_token),
        ("the admin token", admin_token),
        ("the cancel token", cancel_token),
        ("the jitconfig", jitconfig),
    ];
    for s in fx.seen() {
        if let Some(b) = s.authorization.strip_prefix("Bearer ")
            && b.split('.').count() == 3
        {
            secrets.push(("a JWT", b.to_string()));
        }
    }
    for l in w.key_pem.lines().filter(|l| !l.starts_with("-----")) {
        secrets.push(("a PEM body line", l.to_string()));
    }
    let files = w.files();
    assert!(files.iter().any(|(p, _)| p.ends_with("live.json")));
    for (what, s) in &secrets {
        for (path, bytes) in &files {
            assert!(
                !String::from_utf8_lossy(bytes).contains(s.as_str()),
                "{what} is in {}",
                path.display()
            );
        }
        assert!(!logs.contains(s.as_str()), "{what} is in a log");
    }
}

trait BoundedWait {
    fn wait_with_output_bounded(&mut self, limit: Duration) -> (Option<i32>, String);
}

impl BoundedWait for std::process::Child {
    fn wait_with_output_bounded(&mut self, limit: Duration) -> (Option<i32>, String) {
        let start = Instant::now();
        loop {
            if let Some(st) = self.try_wait().unwrap() {
                let mut err = String::new();
                if let Some(mut e) = self.stderr.take() {
                    let _ = e.read_to_string(&mut err);
                }
                return (st.code(), err);
            }
            if start.elapsed() > limit {
                let _ = self.kill();
                let _ = self.wait();
                return (None, "runner timed out".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[test]
fn a_driver_ended_by_sigterm_is_reticketed_after_a_restart_and_cancels_nothing() {
    let w = World::new();
    let fx = Fixture::start(routes("x"), tokens());
    let out = w.poll(&fx.url());
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let first = w.ticket_ids()[0].clone();
    // SIGTERM (logout, shutdown): cancelled, and no cancel_origin.json.
    w.job(&first, "job-1", "cancelled", None);
    w.skip_interval();
    let out = w.poll(&fx.url());
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("ended: Signal"), "{err}");
    let ids = w.ticket_ids();
    assert_eq!(ids.len(), 1);
    assert_ne!(ids[0], first, "not re-ticketed");
    assert_eq!(
        w.shim_calls()
            .lines()
            .filter(|l| l.starts_with("argv: systemd-run"))
            .count(),
        2
    );
    assert!(
        !fx.seen().iter().any(|s| s.path.ends_with("/cancel")),
        "a run was cancelled"
    );
    assert!(
        !w.root
            .join(format!("state/blut-gha/tickets/{first}.toml"))
            .exists()
    );

    // A person's cancel of the new ticket: never re-ticketed, the run cancelled once.
    w.job(
        &ids[0],
        "job-2",
        "cancelled",
        Some(r#"{"origin":"user","by":"me@host"}"#),
    );
    for _ in 0..2 {
        w.skip_interval();
        let out = w.poll(&fx.url());
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let cancels: Vec<Seen> = fx
        .seen()
        .into_iter()
        .filter(|s| s.method == "POST" && s.path == "/repos/o/alpha/actions/runs/500/cancel")
        .collect();
    assert_eq!(cancels.len(), 1, "{cancels:?}");
    assert!(w.ticket_ids().is_empty());
    assert_eq!(
        w.shim_calls()
            .lines()
            .filter(|l| l.starts_with("argv: systemd-run"))
            .count(),
        2
    );
}
