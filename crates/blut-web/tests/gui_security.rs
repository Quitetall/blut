// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GUI's security model (docs/GUI.md §2, package gui-run), attacked:
//!
//! - on every GUI route: a DNS-rebinding `Host`, a foreign `Origin`,
//!   cross-site fetch metadata, a missing or wrong token, a token offered
//!   anywhere but the bearer header, and doubled or contradicting headers;
//! - the launch token never appears in an answer or in `audit.jsonl`;
//! - a run cannot name a file outside the workspace, and a launch id cannot
//!   name a file outside the runs dir;
//! - the real binary refuses an unsafe start before it binds anything, and
//!   writes the launch token only to its private file.
//!
//! Every refusal is checked against a positive control that the same
//! request, made properly, is let through: a refusal that would come for
//! another reason proves nothing.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode, header};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::workspace::sha256_hex;
use blut_web::gui::{GuiConfig, GuiState};
use serde_json::{Value, json};
use tower::util::ServiceExt;

const HEX: &str = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";
const HOST: &str = "127.0.0.1:7838";
const ORIGIN: &str = "http://127.0.0.1:7838";
const PLAN: &str = "{\"name\":\"p\",\"nodes\":[],\"edges\":[],\"version\":1}\n";

/// Every GUI route: method, a concrete URI, a JSON body when it takes one.
/// The same table as tests/gui_seams.rs: a route added there is attacked
/// here too.
const ROUTES: &[(&str, &str, Option<&str>)] = &[
    ("GET", "/api/gui/session", None),
    ("GET", "/api/plan/files", None),
    ("GET", "/api/plan/file?path=plan.json", None),
    (
        "PUT",
        "/api/plan/file",
        Some(r#"{"path":"plan.json","text":"{}"}"#),
    ),
    ("POST", "/api/plan/apply", Some("{}")),
    ("POST", "/api/plan/check", Some("{}")),
    ("GET", "/api/plan/catalog", None),
    ("POST", "/api/plan/star", Some("{}")),
    (
        "POST",
        "/api/plan/run",
        Some(r#"{"path":"plan.json","sha256":"00"}"#),
    ),
    ("GET", "/api/plan/runs/1766400000-0123456789abcdef", None),
    // An existing file, as in tests/gui_seams.rs: a missing one answers 404
    // from the route, which the control cannot tell from an unrouted path.
    // (A plan is refused as a workflow, with 422.)
    ("POST", "/api/comfy/import", Some(r#"{"path":"plan.json"}"#)),
    ("POST", "/api/comfy/export", Some("{}")),
];

struct Fixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    workspace: PathBuf,
    audit: PathBuf,
    app: axum::Router,
}

impl Fixture {
    fn state_dir(&self) -> PathBuf {
        self.audit.parent().unwrap().join("web-gui")
    }

    /// Whether the CLI was asked to run a plan. Other routes may call the
    /// CLI for other things (the editor's catalog), so the probe is the
    /// argv the CLI records, not that it started.
    fn ran_a_plan(&self) -> bool {
        std::fs::read_to_string(self.root.join("invocations"))
            .unwrap_or_default()
            .lines()
            .any(|argv| argv.starts_with("plan run "))
    }
}

/// A CLI that records each `plan run` it is asked for, one argv per line,
/// in `invocations` beside the state dir its snapshot is in
/// (`<fixture>/state/web-gui/runs/<launch>.planspec.json`). Anything else
/// it is asked does nothing.
///
/// It is written once per test binary, before any test starts a process,
/// and renamed into place: an executable written while another thread forks
/// can fail to start (ETXTBSY).
fn marker_cli() -> &'static Path {
    static CLI: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    CLI.get_or_init(|| {
        // The stores the export boundary reads (a run's launch and status
        // are judged on it): this binary's own, set before any test builds
        // a GUI.
        clinical_stores();
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gui-security-marker-cli.sh");
        let tmp = dir.join(format!(
            "gui-security-marker-cli.{}.tmp",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            "#!/bin/sh\n\
             [ \"$1 $2\" = \"plan run\" ] || exit 0\n\
             fx=$(cd \"$(dirname \"$3\")/../../..\" && pwd) || exit 9\n\
             printf '%s ' \"$@\" >> \"$fx/invocations\"\n\
             echo >> \"$fx/invocations\"\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        std::fs::rename(&tmp, &path).unwrap();
        path
    })
}

fn fixture() -> Fixture {
    // Every store this binary's routes judge against is a fixture's, never
    // this host's.
    clinical_stores();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let workspace = root.join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join("plan.json"), PLAN).unwrap();
    let audit = root.join("state").join("audit.jsonl");
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: marker_cli().to_path_buf(),
        audit_path: audit.clone(),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace: workspace.clone(),
            bind: HOST.parse().unwrap(),
            allow_remote: false,
            public_origin: None,
            dsl: PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    let app = blut_web::build_app(state, Some(gui));
    Fixture {
        _dir: dir,
        root,
        workspace,
        audit,
        app,
    }
}

/// Request headers, as `(name, value)` pairs.
type Headers<'a> = Vec<(&'a str, &'a str)>;

struct Answer {
    status: StatusCode,
    headers: HeaderMap,
    text: String,
}

async fn send(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> Answer {
    let mut req = Request::builder()
        .method(Method::from_bytes(method.as_bytes()).unwrap())
        .uri(uri);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let req = match body {
        Some(b) => req
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(b.to_string())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let headers = res.headers().clone();
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .unwrap();
    Answer {
        status,
        headers,
        text: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

/// What every GUI answer carries, and what none ever does.
fn assert_hygiene(answer: &Answer, what: &str) {
    assert_eq!(
        answer.headers.get(header::CACHE_CONTROL).unwrap(),
        "no-store",
        "{what}"
    );
    assert_eq!(
        answer.headers.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff",
        "{what}"
    );
    for (name, value) in &answer.headers {
        assert!(
            !name.as_str().starts_with("access-control-"),
            "{what}: a CORS header {name}"
        );
        assert!(
            !value.to_str().unwrap_or("").contains(HEX),
            "{what}: the token in header {name}"
        );
    }
    assert!(!answer.text.contains(HEX), "{what}: the token in the body");
}

#[tokio::test]
async fn the_attack_matrix_holds_on_every_route() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    let wrong = format!("Bearer {}", "0".repeat(64));
    let query = |uri: &str| {
        let sep = if uri.contains('?') { '&' } else { '?' };
        format!("{uri}{sep}token={HEX}&access_token={HEX}")
    };
    for (method, uri, body) in ROUTES {
        // The positive control: made properly, the request reaches its
        // route. Every refusal below is the guard's.
        let ok = send(
            &fx.app,
            method,
            uri,
            *body,
            &[
                ("host", HOST),
                ("origin", ORIGIN),
                ("sec-fetch-site", "same-origin"),
                ("authorization", &bearer),
            ],
        )
        .await;
        assert!(
            !matches!(
                ok.status,
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::METHOD_NOT_ALLOWED
            ),
            "{method} {uri}: the control is refused: {} {}",
            ok.status,
            ok.text
        );
        assert_hygiene(&ok, &format!("{method} {uri} (control)"));

        let forbidden: Vec<(&str, Headers)> = vec![
            (
                "a DNS-rebinding Host",
                vec![
                    ("host", "attacker.example:7838"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "a rebinding Host with this server's port and a trailing dot",
                vec![
                    ("host", "localhost.:7838"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "a foreign Origin",
                vec![
                    ("host", HOST),
                    ("origin", "https://attacker.example"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "another port on localhost as Origin",
                vec![
                    ("host", HOST),
                    ("origin", "http://localhost:3000"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "an opaque Origin",
                vec![
                    ("host", HOST),
                    ("origin", "null"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "same-site fetch metadata",
                vec![
                    ("host", HOST),
                    ("sec-fetch-site", "same-site"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "cross-site fetch metadata",
                vec![
                    ("host", HOST),
                    ("sec-fetch-site", "cross-site"),
                    ("authorization", bearer.as_str()),
                ],
            ),
            (
                "a second Host header",
                vec![
                    ("host", HOST),
                    ("host", "attacker.example:7838"),
                    ("authorization", bearer.as_str()),
                ],
            ),
        ];
        for (attack, headers) in forbidden {
            let answer = send(&fx.app, method, uri, *body, &headers).await;
            assert_eq!(
                answer.status,
                StatusCode::FORBIDDEN,
                "{method} {uri}, {attack}: {}",
                answer.text
            );
            assert_hygiene(&answer, &format!("{method} {uri}, {attack}"));
        }

        // A request that names its host twice must name one host: an
        // absolute-form request line and a Host header that disagree, either
        // way round, are refused.
        for (target, host) in [
            (format!("http://{HOST}{uri}"), "attacker.example:7838"),
            (format!("http://attacker.example:7838{uri}"), HOST),
        ] {
            let answer = send(
                &fx.app,
                method,
                &target,
                *body,
                &[("host", host), ("authorization", bearer.as_str())],
            )
            .await;
            assert_eq!(
                answer.status,
                StatusCode::FORBIDDEN,
                "{method} {target} with Host {host}: {}",
                answer.text
            );
            assert_hygiene(&answer, &format!("{method} {target}"));
        }

        let cookie = format!("token={HEX}; blut_token={HEX}");
        let basic = format!("Basic {HEX}");
        let made_up = format!("Token {HEX}");
        let query_uri = query(uri);
        let unauthorized: Vec<(&str, String, Headers)> = vec![
            ("no token", uri.to_string(), vec![("host", HOST)]),
            (
                "a wrong token",
                uri.to_string(),
                vec![("host", HOST), ("authorization", wrong.as_str())],
            ),
            (
                "the token in the query string only",
                query_uri.clone(),
                vec![("host", HOST)],
            ),
            (
                "the token in a cookie only",
                uri.to_string(),
                vec![("host", HOST), ("cookie", cookie.as_str())],
            ),
            (
                "the token under another scheme",
                uri.to_string(),
                vec![("host", HOST), ("authorization", basic.as_str())],
            ),
            (
                "the token with no scheme",
                uri.to_string(),
                vec![("host", HOST), ("authorization", HEX)],
            ),
            (
                "the token under a made-up scheme",
                uri.to_string(),
                vec![("host", HOST), ("authorization", made_up.as_str())],
            ),
            (
                "a wrong token beside the right one",
                uri.to_string(),
                vec![
                    ("host", HOST),
                    ("authorization", wrong.as_str()),
                    ("authorization", bearer.as_str()),
                ],
            ),
        ];
        for (attack, target, headers) in unauthorized {
            let answer = send(&fx.app, method, &target, *body, &headers).await;
            assert_eq!(
                answer.status,
                StatusCode::UNAUTHORIZED,
                "{method} {target}, {attack}: {}",
                answer.text
            );
            assert_hygiene(&answer, &format!("{method} {uri}, {attack}"));
        }

        // A CORS preflight learns nothing and is allowed nothing.
        let preflight = send(
            &fx.app,
            "OPTIONS",
            uri,
            None,
            &[
                ("host", HOST),
                ("origin", "https://attacker.example"),
                ("access-control-request-method", method),
                ("access-control-request-headers", "authorization"),
            ],
        )
        .await;
        assert!(
            !preflight.status.is_success(),
            "{method} {uri}: preflight {}",
            preflight.status
        );
        assert!(
            preflight
                .headers
                .keys()
                .all(|k| !k.as_str().starts_with("access-control-")),
            "{method} {uri}: preflight answered with CORS headers"
        );
    }

    // None of it wrote to the workspace or started anything, and the audit
    // log holds no token.
    let mut names: Vec<_> = std::fs::read_dir(&fx.workspace)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["plan.json"]);
    assert_eq!(
        std::fs::read_to_string(fx.workspace.join("plan.json")).unwrap(),
        PLAN
    );
    assert!(!fx.ran_a_plan());
    let audit = std::fs::read_to_string(&fx.audit).unwrap_or_default();
    assert!(!audit.contains(HEX), "the token is in audit.jsonl");
}

#[tokio::test]
async fn the_launch_token_is_in_no_answer_and_no_audit_row() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    // A real run and a dry run, besides every route, so the audit log has
    // allow rows and the runs dir has a log.
    let sha = sha256_hex(PLAN.as_bytes());
    let mut requests: Vec<(String, String, Option<String>)> = ROUTES
        .iter()
        .map(|(m, u, b)| (m.to_string(), u.to_string(), b.map(String::from)))
        .collect();
    for dry in [false, true] {
        requests.push((
            "POST".into(),
            "/api/plan/run".into(),
            Some(json!({"path": "plan.json", "sha256": sha, "dry_run": dry}).to_string()),
        ));
    }
    let mut launches = Vec::new();
    for (method, uri, body) in &requests {
        let answer = send(
            &fx.app,
            method,
            uri,
            body.as_deref(),
            &[("host", HOST), ("authorization", &bearer)],
        )
        .await;
        assert_hygiene(&answer, &format!("{method} {uri}"));
        if let Ok(v) = serde_json::from_str::<Value>(&answer.text)
            && let Some(id) = v["launch"].as_str()
        {
            launches.push(id.to_string());
        }
    }
    assert_eq!(launches.len(), 2, "both runs started");
    for launch in &launches {
        let answer = send(
            &fx.app,
            "GET",
            &format!("/api/plan/runs/{launch}"),
            None,
            &[("host", HOST), ("authorization", &bearer)],
        )
        .await;
        assert_eq!(answer.status, StatusCode::OK);
        assert_hygiene(&answer, launch);
    }
    let audit = std::fs::read_to_string(&fx.audit).unwrap();
    assert!(audit.contains("\"gui-launch\""), "{audit}");
    assert!(!audit.contains(HEX), "the token is in audit.jsonl");
    // Nor in any file the GUI keeps.
    for entry in walk(&fx.state_dir()) {
        if entry.extension().is_some_and(|e| e == "url") {
            continue; // the launch URL file is the token's one home
        }
        let bytes = std::fs::read(&entry).unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains(HEX),
            "the token is in {}",
            entry.display()
        );
    }
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[tokio::test]
async fn a_run_cannot_name_a_file_outside_the_workspace() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    // A runnable plan outside the workspace, and ways to name it from
    // inside. Its own sha is sent, so only confinement can refuse it.
    let outside = fx.root.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.json"), PLAN).unwrap();
    std::fs::write(fx.root.join("top.json"), PLAN).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.join("secret.json"), fx.workspace.join("link.json"))
            .unwrap();
        std::os::unix::fs::symlink(&outside, fx.workspace.join("linkdir")).unwrap();
    }
    let sha = sha256_hex(PLAN.as_bytes());
    let absolute = fx.root.join("top.json").display().to_string();
    let attempts = [
        "../top.json",
        "../outside/secret.json",
        "a/../../top.json",
        "./../top.json",
        "/etc/blut.json",
        absolute.as_str(),
        "..\\top.json",
        "link.json",
        "linkdir/secret.json",
        "plan.json\0",
        ".hidden.json",
        "plan.json/",
        "",
    ];
    for path in attempts {
        let answer = send(
            &fx.app,
            "POST",
            "/api/plan/run",
            Some(&json!({"path": path, "sha256": sha}).to_string()),
            &[("host", HOST), ("authorization", &bearer)],
        )
        .await;
        assert!(
            matches!(
                answer.status,
                StatusCode::BAD_REQUEST | StatusCode::FORBIDDEN | StatusCode::NOT_FOUND
            ),
            "{path:?}: {} {}",
            answer.status,
            answer.text
        );
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!fx.ran_a_plan(), "a path outside the workspace was run");
    assert!(
        walk(&fx.state_dir().join("runs")).is_empty(),
        "a refused run left a snapshot"
    );

    // The control: the same request for the workspace's own file runs.
    let answer = send(
        &fx.app,
        "POST",
        "/api/plan/run",
        Some(&json!({"path": "plan.json", "sha256": sha, "dry_run": true}).to_string()),
        &[("host", HOST), ("authorization", &bearer)],
    )
    .await;
    assert_eq!(answer.status, StatusCode::OK, "{}", answer.text);
    assert!(fx.ran_a_plan(), "the control ran");
}

#[tokio::test]
async fn a_launch_id_cannot_name_a_file_outside_the_runs_dir() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    // Files a traversing launch id would reach.
    let state = fx.state_dir();
    std::fs::create_dir_all(state.join("runs")).unwrap();
    std::fs::write(state.join("secret.log"), "job    stolen\n").unwrap();
    std::fs::write(fx.root.join("secret.log"), "job    stolen\n").unwrap();
    for uri in [
        "/api/plan/runs/..%2Fsecret",
        "/api/plan/runs/..%2F..%2F..%2Fsecret",
        "/api/plan/runs/%2e%2e%2fsecret",
        "/api/plan/runs/secret",
        "/api/plan/runs/..",
        "/api/plan/runs/1766400000-0123456789abcdef%2F..%2F..%2Fsecret",
    ] {
        let answer = send(
            &fx.app,
            "GET",
            uri,
            None,
            &[("host", HOST), ("authorization", &bearer)],
        )
        .await;
        assert!(
            matches!(
                answer.status,
                StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND
            ),
            "{uri}: {} {}",
            answer.status,
            answer.text
        );
        assert!(!answer.text.contains("stolen"), "{uri}: {}", answer.text);
    }
    // A symlink planted at a launch's log is not followed.
    #[cfg(unix)]
    {
        let launch = "1766400000-0123456789abcdef";
        std::os::unix::fs::symlink(
            fx.root.join("secret.log"),
            state.join("runs").join(format!("{launch}.log")),
        )
        .unwrap();
        let answer = send(
            &fx.app,
            "GET",
            &format!("/api/plan/runs/{launch}"),
            None,
            &[("host", HOST), ("authorization", &bearer)],
        )
        .await;
        assert_eq!(answer.status, StatusCode::NOT_FOUND, "{}", answer.text);
        assert!(!answer.text.contains("stolen"));
    }
}

// ── the real binary ─────────────────────────────────────────────────

/// A home for one start of the binary: its own config, state and data
/// dirs, so nothing of the user's is read or written.
struct Home {
    _dir: tempfile::TempDir,
    root: PathBuf,
}

impl Home {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("ws")).unwrap();
        std::fs::write(root.join("ws/plan.json"), PLAN).unwrap();
        std::fs::write(
            root.join("tokens.toml"),
            format!(
                "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
                blut::rbac::hash_token("store-secret")
            ),
        )
        .unwrap();
        Self { _dir: dir, root }
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_blut-web"));
        cmd.args(args)
            .arg("--workspace")
            .arg(self.root.join("ws"))
            .arg("--audit")
            .arg(self.root.join("state/audit.jsonl"))
            .arg("--cli")
            .arg("/bin/false")
            .env("HOME", &self.root)
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_STATE_HOME", self.root.join("xdg-state"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("LAMU_TRAIN_DATA_DIR", self.root.join("data"))
            .env("BLUT_REGISTRY_DB", self.root.join("registry.db"))
            // The test binary's own stores are not the server's.
            .env_remove("BLUT_TRAIN_DATA_DIR")
            .env_remove("BLUT_TRAIN_JOBS_DIR")
            .env_remove("BLUT_MEMORY_DB")
            .env_remove("BLUT_TRIGGERS")
            .env("RUST_LOG", "info")
            .stdin(Stdio::null());
        cmd
    }

    fn tokens(&self) -> String {
        self.root.join("tokens.toml").display().to_string()
    }

    /// Start with `args` and expect a refusal: the exit status is a failure
    /// and the output says why. Returns stderr.
    fn refused(&self, args: &[&str]) -> String {
        let out = self
            .command(args)
            .output()
            .expect("run the blut-web binary");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{args:?} started: {stderr}");
        assert!(
            !self
                .root
                .join("state/web-gui")
                .read_dir()
                .is_ok_and(|mut d| d.any(|e| e
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".url"))),
            "{args:?} wrote a launch URL"
        );
        stderr
    }
}

/// A port held by this test on `ip` for as long as the listener lives. A
/// start that binds before it refuses fails with "address in use" instead
/// of its refusal.
fn held_port(ip: &str) -> (std::net::TcpListener, u16) {
    let listener = std::net::TcpListener::bind((ip, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    (listener, port)
}

#[test]
fn unsafe_starts_are_refused_before_anything_is_bound() {
    let home = Home::new();
    let tokens = home.tokens();

    // Not loopback, without --allow-remote-gui (a token store is given, so
    // it is the editor's rule that refuses, not the 0.4 one).
    let (_held, port) = held_port("0.0.0.0");
    let bind = format!("0.0.0.0:{port}");
    let why = home.refused(&["--bind", &bind, "--tokens", &tokens]);
    assert!(why.contains("--allow-remote-gui"), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");

    let (_held, port) = held_port("127.0.0.1");
    let bind = format!("127.0.0.1:{port}");
    // The opt-in without a token store.
    let why = home.refused(&[
        "--bind",
        &bind,
        "--allow-remote-gui",
        "--public-origin",
        "https://blut.lab",
    ]);
    assert!(why.contains("token store"), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
    // An http public origin.
    let why = home.refused(&[
        "--bind",
        &bind,
        "--tokens",
        &tokens,
        "--allow-remote-gui",
        "--public-origin",
        "http://blut.lab",
    ]);
    assert!(why.contains("https"), "{why}");
    assert!(!why.contains("in use"), "it bound first: {why}");
    // The opt-in without a public origin.
    let why = home.refused(&["--bind", &bind, "--tokens", &tokens, "--allow-remote-gui"]);
    assert!(why.contains("--public-origin"), "{why}");
    // A public origin without the opt-in.
    let why = home.refused(&[
        "--bind",
        &bind,
        "--tokens",
        &tokens,
        "--public-origin",
        "https://blut.lab",
    ]);
    assert!(why.contains("--allow-remote-gui"), "{why}");

    // The control: the same held port, started safely, gets as far as the
    // bind, so the refusals above came before it.
    let why = home.refused(&["--bind", &bind]);
    assert!(why.contains("bind"), "{why}");
}

/// One HTTP/1.1 exchange over a real socket.
fn http(port: u16, request: &str) -> String {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    answer
}

/// Kills the server when the test ends, pass or fail.
struct Server(std::process::Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn the_binary_hands_its_token_out_only_through_its_private_file() {
    let home = Home::new();
    let out = std::fs::File::create(home.root.join("stdout")).unwrap();
    let err = std::fs::File::create(home.root.join("stderr")).unwrap();
    let server = Server(
        home.command(&["--bind", "127.0.0.1:0"])
            .stdout(out)
            .stderr(err)
            .spawn()
            .unwrap(),
    );

    // stderr is a file, not a terminal: the URL goes only to its 0600 file.
    let gui_dir = home.root.join("state/web-gui");
    let deadline = Instant::now() + Duration::from_secs(60);
    let url_file = loop {
        let found = gui_dir.read_dir().ok().and_then(|d| {
            d.map(|e| e.unwrap().path())
                .find(|p| p.extension().is_some_and(|e| e == "url"))
        });
        if let Some(path) = found
            && std::fs::read_to_string(&path).is_ok_and(|t| t.ends_with('\n'))
        {
            break path;
        }
        assert!(
            Instant::now() < deadline,
            "no launch URL: {}",
            std::fs::read_to_string(home.root.join("stderr")).unwrap_or_default()
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let url = std::fs::read_to_string(&url_file).unwrap();
    let rest = url
        .trim()
        .strip_prefix("http://127.0.0.1:")
        .unwrap_or_else(|| panic!("{url}"));
    let (port, token) = rest.split_once("/plan#token=").unwrap();
    let port: u16 = port.parse().unwrap();
    assert_eq!(token.len(), 64);
    assert_eq!(
        url_file.file_name().unwrap(),
        format!("gui-{port}.url").as_str()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&url_file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    let get = |host: &str, auth: &str| {
        http(
            port,
            &format!(
                "GET /api/gui/session HTTP/1.1\r\nHost: {host}\r\n{auth}Connection: close\r\n\r\n"
            ),
        )
    };
    let me = format!("127.0.0.1:{port}");
    let bearer = format!("Authorization: Bearer {token}\r\n");
    let ok = get(&me, &bearer);
    assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");
    assert!(ok.contains("\"gui-launch\""), "{ok}");
    assert!(!ok.contains(token), "the session echoes the token");
    let rebound = get(&format!("attacker.example:{port}"), &bearer);
    assert!(rebound.starts_with("HTTP/1.1 403"), "{rebound}");
    let anonymous = get(&me, "");
    assert!(anonymous.starts_with("HTTP/1.1 401"), "{anonymous}");
    let other = get(
        &me,
        &format!("Authorization: Bearer {}\r\n", "0".repeat(64)),
    );
    assert!(other.starts_with("HTTP/1.1 401"), "{other}");

    drop(server);
    // Nothing the server printed holds the token: not stdout, not stderr
    // (a service's journal), and the audit log holds no token either.
    let stderr = std::fs::read_to_string(home.root.join("stderr")).unwrap();
    let stdout = std::fs::read_to_string(home.root.join("stdout")).unwrap();
    assert!(
        stderr.contains(&url_file.display().to_string()),
        "stderr names the URL file: {stderr}"
    );
    assert!(!stderr.contains(token), "the token is on stderr");
    assert!(!stdout.contains(token), "the token is on stdout");
}

/// This binary's stores: a registry with one clinical record, and every
/// store the export boundary reads pointed at them (a run's launch and
/// status, and a remote GUI's workspace answers, are judged on them). Set
/// once, from the first fixture, before any test builds a GUI.
fn clinical_stores() -> &'static Path {
    static STORES: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    STORES.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gui-security-stores-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sources")).unwrap();
        std::fs::create_dir_all(dir.join("train-jobs")).unwrap();
        let ward = dir.join("sources").join("ward.edf");
        std::fs::write(&ward, "0").unwrap();
        let registry = blut::datasets_db::open_at(&dir.join("conversations.db")).unwrap();
        blut::datasets_db::add(
            &registry,
            &blut::datasets_db::DatasetRecord {
                id: "id-ward".into(),
                name: "ward".into(),
                kind: "edf".into(),
                source_path: ward,
                sha256: "f".repeat(64),
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(r#"{"clinical":true}"#.into()),
            },
        )
        .unwrap();
        // AL-W4: a withheld job's artifact (no custody record), one of
        // whose files a workspace later holds a copy of: the index knows
        // the file's digest.
        let index = blut::lineage_db::LineageDb::open_at(dir.join("lineage.db")).unwrap();
        index
            .record_run(&blut::lineage_db::RunRow {
                job_id: WITHHELD_JOB.into(),
                recipe: "r".into(),
                tenant: "research/dev".into(),
                ..Default::default()
            })
            .unwrap();
        let content = "e".repeat(64);
        index
            .record_artifact(&blut::lineage_db::ArtifactRow {
                job_id: WITHHELD_JOB.into(),
                stage_idx: 0,
                stage_name: "train".into(),
                content_hash: content.clone(),
                kind: "plan".into(),
                schema_ver: 1,
                sidecar_path: None,
                produced_unix: Some(1),
            })
            .unwrap();
        index
            .record_artifact_digests(
                &content,
                &[blut::lineage_db::FileDigestRow::new(
                    "plan.json",
                    sha256_hex(COPIED.as_bytes()),
                )],
            )
            .unwrap();
        drop(index);
        for (key, value) in [
            ("BLUT_TRAIN_DATA_DIR", dir.clone()),
            ("BLUT_TRAIN_JOBS_DIR", dir.join("train-jobs")),
            ("BLUT_REGISTRY_DB", dir.join("registry.db")),
            ("BLUT_MEMORY_DB", dir.join("conversations.db")),
        ] {
            // SAFETY: set once, from the first fixture, before any test of
            // this binary builds a GUI or reads these.
            unsafe { std::env::set_var(key, value) };
        }
        dir
    })
}

/// How a GUI of the workspace tests is deployed.
#[derive(Clone, Copy, Debug)]
enum Deploy {
    /// A loopback bind without `--allow-remote-gui`: every client is on
    /// this machine.
    Local,
    /// `--allow-remote-gui` on a wildcard bind: a client on another machine
    /// connects from its own address.
    Exposed,
    /// `--allow-remote-gui` on a loopback bind behind a TLS proxy on this
    /// machine (docs/GUI.md §2, item 7): a client on another machine
    /// reaches the server as the proxy, a loopback peer (EMIT-1).
    Proxied,
}

/// The workspace routes (class `Workspace`, O9) of a GUI deployed as
/// `deploy`, with a token store whose `store-secret` acts as an operator.
fn workspace_app(workspace: &Path, audit: &Path, deploy: Deploy) -> axum::Router {
    let store = blut::rbac::TokenStore::parse(&format!(
        "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"default\"\n",
        blut::rbac::hash_token("store-secret")
    ))
    .unwrap();
    let (bind, remote, peer) = match deploy {
        Deploy::Local => (HOST, false, [127, 0, 0, 1]),
        Deploy::Exposed => ("0.0.0.0:7838", true, [192, 168, 1, 9]),
        Deploy::Proxied => (HOST, true, [127, 0, 0, 1]),
    };
    let state = blut_web::AppState {
        tokens: Some(std::sync::Arc::new(store)),
        lineage_path: None,
        cli: marker_cli().to_path_buf(),
        audit_path: audit.to_path_buf(),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace: workspace.to_path_buf(),
            bind: bind.parse().unwrap(),
            allow_remote: remote,
            public_origin: remote.then(|| "https://gui.example".to_string()),
            dsl: PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    blut_web::build_app(state, Some(gui)).layer(axum::extract::connect_info::MockConnectInfo(
        std::net::SocketAddr::from((peer, 50000)),
    ))
}

/// G3: with `--allow-remote-gui`, every answer of a workspace route is
/// judged by the launch judge (its request and its content, the workspace
/// as base) and refused unless Open; on a loopback bind the same answer is
/// local and served.
#[tokio::test]
async fn remote_gui_workspace_answers_are_judged() {
    let stores = clinical_stores();
    let ward = stores.join("sources").join("ward.edf");
    let fx = fixture();
    // An answer names the workspace's files, which are reads; the owner
    // declared this workspace an open root, so only what a file names
    // decides (docs/EXPORT_BOUNDARY.md §5.3, O9).
    let registry = blut::datasets_db::open_at(&stores.join("conversations.db")).unwrap();
    blut::custody::roots::add(
        &registry,
        blut::custody::roots::RootKind::Path,
        fx.workspace.to_str().unwrap(),
        Some("the GUI workspace"),
    )
    .unwrap();
    let remote = workspace_app(&fx.workspace, &fx.audit, Deploy::Exposed);
    let headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("authorization", "Bearer store-secret"),
    ];
    let open = send(
        &remote,
        "GET",
        "/api/plan/file?path=plan.json",
        None,
        headers,
    )
    .await;
    assert_eq!(open.status, StatusCode::OK, "{}", open.text);
    let listed = send(&remote, "GET", "/api/plan/files", None, headers).await;
    assert_eq!(listed.status, StatusCode::OK, "{}", listed.text);
    std::fs::write(
        fx.workspace.join("ward.json"),
        format!(
            "{{\"name\":\"p\",\"nodes\":[{{\"stage\":\"s\",\"args\":{{\"data\":\"{}\"}}}}]}}\n",
            ward.display()
        ),
    )
    .unwrap();
    // A listing names each file, and a named `.json` file is a config the
    // judge reads (docs/EXPORT_BOUNDARY.md §3.3 item 7): once the workspace
    // holds one that reads a clinical record, the listing is not Open.
    let listed = send(&remote, "GET", "/api/plan/files", None, headers).await;
    assert_eq!(listed.status, StatusCode::FORBIDDEN, "{}", listed.text);
    assert!(!listed.text.contains("ward"), "{}", listed.text);
    let clinical = send(
        &remote,
        "GET",
        "/api/plan/file?path=ward.json",
        None,
        headers,
    )
    .await;
    assert_eq!(clinical.status, StatusCode::FORBIDDEN, "{}", clinical.text);
    assert_eq!(
        clinical.text,
        r#"{"error":"this launch reads restricted data; run it on this host's CLI"}"#
    );
    assert!(!clinical.text.contains("ward.edf"), "{}", clinical.text);

    // On a loopback bind the same answer is local: served.
    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let served = send(&local, "GET", "/api/plan/file?path=ward.json", None, here).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.text);
    assert!(served.text.contains("ward.edf"), "{}", served.text);
}

/// The job whose artifact's file a workspace holds a copy of (AL-W4).
const WITHHELD_JOB: &str = "20261224-000000-000000901";

/// The bytes of that file: a plan that names nothing.
const COPIED: &str = "{\"name\":\"copied\",\"nodes\":[],\"edges\":[],\"version\":1}\n";

/// AL-W4: with `--allow-remote-gui`, a workspace file whose bytes are a
/// file of a withheld job's artifact is refused. Its digest was asked of
/// the stores as a hash, and the judge's "no authority knows it" (the
/// index knows it only as an artifact's file) served it. A file digest any
/// store knows is served only when the boundary allows it. On a loopback
/// bind the same answer is local and served.
#[tokio::test]
async fn remote_gui_workspace_answers_of_a_withheld_artifacts_file_are_refused() {
    let stores = clinical_stores();
    let fx = fixture();
    let registry = blut::datasets_db::open_at(&stores.join("conversations.db")).unwrap();
    blut::custody::roots::add(
        &registry,
        blut::custody::roots::RootKind::Path,
        fx.workspace.to_str().unwrap(),
        Some("the GUI workspace"),
    )
    .unwrap();
    std::fs::write(fx.workspace.join("copied.json"), COPIED).unwrap();
    let remote = workspace_app(&fx.workspace, &fx.audit, Deploy::Exposed);
    let headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("authorization", "Bearer store-secret"),
    ];
    // The control: a file no store knows is served.
    let open = send(
        &remote,
        "GET",
        "/api/plan/file?path=plan.json",
        None,
        headers,
    )
    .await;
    assert_eq!(open.status, StatusCode::OK, "{}", open.text);
    let copied = send(
        &remote,
        "GET",
        "/api/plan/file?path=copied.json",
        None,
        headers,
    )
    .await;
    assert_eq!(copied.status, StatusCode::FORBIDDEN, "{}", copied.text);
    assert!(!copied.text.contains("copied"), "{}", copied.text);

    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let served = send(&local, "GET", "/api/plan/file?path=copied.json", None, here).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.text);
    let answer: Value = serde_json::from_str(&served.text).unwrap();
    assert_eq!(
        answer["version"]["sha256"],
        sha256_hex(COPIED.as_bytes()),
        "the digest the index knows"
    );
}

/// AL-W3: with `--allow-remote-gui`, a workspace file whose JSON holds a
/// key twice in one object is refused. The judge's parser keeps the last
/// value (here a number), but the answer sends the file's bytes, the first
/// value (a clinical record's path) with them. On a loopback bind the
/// same answer is local and served.
#[tokio::test]
async fn remote_gui_workspace_answers_with_a_key_twice_are_refused() {
    let stores = clinical_stores();
    let ward = stores.join("sources").join("ward.edf");
    let fx = fixture();
    let registry = blut::datasets_db::open_at(&stores.join("conversations.db")).unwrap();
    blut::custody::roots::add(
        &registry,
        blut::custody::roots::RootKind::Path,
        fx.workspace.to_str().unwrap(),
        Some("the GUI workspace"),
    )
    .unwrap();
    std::fs::write(
        fx.workspace.join("twice.json"),
        format!(
            "{{\"name\":\"p\",\"nodes\":[{{\"stage\":\"s\",\"args\":{{\"data\":\"{}\",\"data\":1}}}}]}}\n",
            ward.display()
        ),
    )
    .unwrap();
    let remote = workspace_app(&fx.workspace, &fx.audit, Deploy::Exposed);
    let headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("authorization", "Bearer store-secret"),
    ];
    // The control: a file without the duplicate is served.
    let open = send(
        &remote,
        "GET",
        "/api/plan/file?path=plan.json",
        None,
        headers,
    )
    .await;
    assert_eq!(open.status, StatusCode::OK, "{}", open.text);
    let twice = send(
        &remote,
        "GET",
        "/api/plan/file?path=twice.json",
        None,
        headers,
    )
    .await;
    assert_eq!(twice.status, StatusCode::FORBIDDEN, "{}", twice.text);
    assert_eq!(
        twice.text,
        r#"{"error":"this launch reads restricted data; run it on this host's CLI"}"#
    );
    assert!(!twice.text.contains("ward.edf"), "{}", twice.text);

    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let served = send(&local, "GET", "/api/plan/file?path=twice.json", None, here).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.text);
    assert!(served.text.contains("ward.edf"), "{}", served.text);
}

/// G3: `POST /api/comfy/import` reads the workspace file it is named and
/// answers it converted (an API-format prompt is taken as it is), so it is
/// a workspace route: with `--allow-remote-gui` an import of a workflow
/// that names a clinical record is refused, as `GET /api/plan/file` of it
/// is (and so is any 422 of it, whose diagnostics quote the file: every
/// answer of the route is judged). On a loopback bind the same import is
/// local and served.
#[tokio::test]
async fn remote_gui_comfy_import_is_judged() {
    let stores = clinical_stores();
    let ward = stores.join("sources").join("ward.edf");
    let fx = fixture();
    std::fs::write(
        fx.workspace.join("wf.json"),
        format!(
            "{{\"1\":{{\"class_type\":\"LoadEEG\",\"inputs\":{{\"file\":\"{}\"}}}}}}\n",
            ward.display()
        ),
    )
    .unwrap();
    let remote = workspace_app(&fx.workspace, &fx.audit, Deploy::Exposed);
    let headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("authorization", "Bearer store-secret"),
    ];
    let body = json!({ "path": "wf.json" }).to_string();
    let refused = send(&remote, "POST", "/api/comfy/import", Some(&body), headers).await;
    assert_eq!(refused.status, StatusCode::FORBIDDEN, "{}", refused.text);
    assert_eq!(
        refused.text,
        r#"{"error":"this launch reads restricted data; run it on this host's CLI"}"#
    );
    // The control: the judged file route refuses the same file.
    let file = send(&remote, "GET", "/api/plan/file?path=wf.json", None, headers).await;
    assert_eq!(file.status, StatusCode::FORBIDDEN, "{}", file.text);

    // On a loopback bind the same import is local: served.
    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let body = json!({ "path": "wf.json" }).to_string();
    let served = send(&local, "POST", "/api/comfy/import", Some(&body), here).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.text);
    assert!(served.text.contains("ward.edf"), "{}", served.text);
}

/// EMIT-1: `--allow-remote-gui` on a loopback bind is the deployment
/// docs/GUI.md §2 (item 7) recommends: a TLS proxy on this machine, whose
/// clients on other machines reach the server as a loopback peer. Their
/// workspace answers are judged as on a bind other machines reach, so a
/// file that reads a clinical record is refused, and a listing that names
/// one too. The bind decided before: it was loopback, so every answer was
/// served unjudged. Without the flag the same bind is local and serves it.
#[tokio::test]
async fn a_remote_gui_behind_a_proxy_on_this_machine_judges_workspace_answers() {
    let stores = clinical_stores();
    let ward = stores.join("sources").join("ward.edf");
    let fx = fixture();
    let registry = blut::datasets_db::open_at(&stores.join("conversations.db")).unwrap();
    blut::custody::roots::add(
        &registry,
        blut::custody::roots::RootKind::Path,
        fx.workspace.to_str().unwrap(),
        Some("the GUI workspace"),
    )
    .unwrap();
    std::fs::write(
        fx.workspace.join("ward.json"),
        format!(
            "{{\"name\":\"p\",\"nodes\":[{{\"stage\":\"s\",\"args\":{{\"data\":\"{}\"}}}}]}}\n",
            ward.display()
        ),
    )
    .unwrap();
    let proxied = workspace_app(&fx.workspace, &fx.audit, Deploy::Proxied);
    let headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("origin", "https://gui.example"),
        ("sec-fetch-site", "same-origin"),
        ("authorization", "Bearer store-secret"),
    ];
    // The control: a file that names nothing is served.
    let open = send(
        &proxied,
        "GET",
        "/api/plan/file?path=plan.json",
        None,
        headers,
    )
    .await;
    assert_eq!(open.status, StatusCode::OK, "{}", open.text);
    let clinical = send(
        &proxied,
        "GET",
        "/api/plan/file?path=ward.json",
        None,
        headers,
    )
    .await;
    assert_eq!(clinical.status, StatusCode::FORBIDDEN, "{}", clinical.text);
    assert_eq!(
        clinical.text,
        r#"{"error":"this launch reads restricted data; run it on this host's CLI"}"#
    );
    assert!(!clinical.text.contains("ward.edf"), "{}", clinical.text);
    let listed = send(&proxied, "GET", "/api/plan/files", None, headers).await;
    assert_eq!(listed.status, StatusCode::FORBIDDEN, "{}", listed.text);
    assert!(!listed.text.contains("ward"), "{}", listed.text);

    // The same bind without the flag: every client is on this machine.
    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let served = send(&local, "GET", "/api/plan/file?path=ward.json", None, here).await;
    assert_eq!(served.status, StatusCode::OK, "{}", served.text);
    assert!(served.text.contains("ward.edf"), "{}", served.text);
}

/// EMIT-4: the session of a GUI that clients on other machines may use
/// (`NoTenantData`, reading no store) names the principal and its role
/// only: not the workspace's absolute path, nor the principal's tenant,
/// which this route cannot ask the boundary about. Behind a proxy on this
/// machine as on a bind other machines reach. A local GUI's session names
/// both, for the operator at this machine.
#[tokio::test]
async fn a_remote_gui_session_names_no_workspace_and_no_tenant() {
    let fx = fixture();
    let remote_headers: &[(&str, &str)] = &[
        ("host", "gui.example"),
        ("authorization", "Bearer store-secret"),
    ];
    for deploy in [Deploy::Exposed, Deploy::Proxied] {
        let app = workspace_app(&fx.workspace, &fx.audit, deploy);
        let answer = send(&app, "GET", "/api/gui/session", None, remote_headers).await;
        assert_eq!(answer.status, StatusCode::OK, "{deploy:?}: {}", answer.text);
        let json: Value = serde_json::from_str(&answer.text).unwrap();
        assert_eq!(
            json,
            json!({"principal": "op", "role": "operator"}),
            "{deploy:?}: {}",
            answer.text
        );
        let path = fx.workspace.display().to_string();
        assert!(!answer.text.contains(&path), "{deploy:?}: {}", answer.text);
    }
    let local = workspace_app(&fx.workspace, &fx.audit, Deploy::Local);
    let here: &[(&str, &str)] = &[("host", HOST), ("authorization", "Bearer store-secret")];
    let answer = send(&local, "GET", "/api/gui/session", None, here).await;
    assert_eq!(answer.status, StatusCode::OK, "{}", answer.text);
    let json: Value = serde_json::from_str(&answer.text).unwrap();
    assert_eq!(json["tenant"], "default", "{}", answer.text);
    assert_eq!(
        json["workspace"],
        fx.workspace.display().to_string(),
        "{}",
        answer.text
    );
}
