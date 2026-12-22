// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GUI seams (docs/GUI.md §6): every route of the three packages is
//! registered behind the one guard, the guard refuses a rebinding host, a
//! foreign origin and a missing token on every route, and the GUI is off
//! without `--workspace`.
//!
//! The route table below is the contract the packages fill in. A route that
//! a package has not landed answers 501; once it lands, its own tests take
//! over and this file keeps checking that nothing reaches it unguarded.

use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::{GuiConfig, GuiState, OFF};
use tower::util::ServiceExt;

const HEX: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
const HOST: &str = "127.0.0.1:7838";

/// Every GUI route: method, a concrete URI, a JSON body when it takes one.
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
    ("GET", "/api/plan/runs/launch-1", None),
    // An existing file: a missing one answers 404, which reads here as an
    // unrouted path. (A plan is refused as a workflow, with 422.)
    ("POST", "/api/comfy/import", Some(r#"{"path":"plan.json"}"#)),
    ("POST", "/api/comfy/export", Some("{}")),
];

struct Fixture {
    _dir: tempfile::TempDir,
    workspace: PathBuf,
    audit: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(
        workspace.join("plan.json"),
        "{\"name\":\"p\",\"nodes\":[],\"edges\":[],\"version\":1}\n",
    )
    .unwrap();
    let audit = dir.path().join("state").join("audit.jsonl");
    Fixture {
        _dir: dir,
        workspace,
        audit,
    }
}

fn app_state(audit: &Path) -> blut_web::AppState {
    blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: PathBuf::from("/bin/false"),
        audit_path: audit.to_path_buf(),
        triggers: Default::default(),
    }
}

fn config(workspace: &Path) -> GuiConfig {
    GuiConfig {
        workspace: workspace.to_path_buf(),
        bind: HOST.parse().unwrap(),
        allow_remote: false,
        public_origin: None,
        dsl: PathBuf::from("blut-dsl"),
    }
}

fn app(fx: &Fixture) -> axum::Router {
    let state = app_state(&fx.audit);
    let gui = GuiState::new(
        &state,
        config(&fx.workspace),
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .expect("a loopback GUI starts");
    blut_web::build_app(state, Some(gui))
}

async fn send(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> (StatusCode, Option<String>, serde_json::Value) {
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
    let res = app.oneshot(req).await.unwrap();
    let status = res.status();
    let cache = res
        .headers()
        .get(header::CACHE_CONTROL)
        .map(|v| v.to_str().unwrap().to_string());
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .unwrap();
    (
        status,
        cache,
        serde_json::from_slice(&bytes).unwrap_or_default(),
    )
}

#[tokio::test]
async fn every_gui_route_is_registered_behind_the_guard() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    for (method, uri, body) in ROUTES {
        // No token: the guard answers, not a 404 or 405 from the router.
        let (status, cache, json) = send(app(&fx), method, uri, *body, &[("host", HOST)]).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}: {json}");
        assert_eq!(cache.as_deref(), Some("no-store"), "{method} {uri}");

        // The launch token, from this server's own origin: the route itself
        // answers (501 until its package lands).
        let (status, cache, json) = send(
            app(&fx),
            method,
            uri,
            *body,
            &[
                ("host", HOST),
                ("origin", "http://127.0.0.1:7838"),
                ("sec-fetch-site", "same-origin"),
                ("authorization", &bearer),
            ],
        )
        .await;
        if *uri == "/api/gui/session" {
            assert_eq!(status, StatusCode::OK, "{json}");
        } else {
            assert!(
                status != StatusCode::NOT_FOUND
                    && status != StatusCode::METHOD_NOT_ALLOWED
                    && status != StatusCode::UNAUTHORIZED
                    && status != StatusCode::FORBIDDEN,
                "{method} {uri} is not reached: {status} {json}"
            );
            if status == StatusCode::NOT_IMPLEMENTED {
                let msg = json["error"].as_str().unwrap();
                assert!(msg.contains("docs/GUI.md"), "{msg}");
            }
        }
        assert_eq!(cache.as_deref(), Some("no-store"), "{method} {uri}");
    }
}

#[tokio::test]
async fn a_rebinding_host_a_foreign_origin_or_a_cross_site_fetch_is_refused_everywhere() {
    let fx = fixture();
    let bearer = format!("Bearer {HEX}");
    for (method, uri, body) in ROUTES {
        for headers in [
            // DNS rebinding: the page's own name, pointed at 127.0.0.1.
            vec![
                ("host", "attacker.example:7838"),
                ("authorization", bearer.as_str()),
            ],
            // CSRF from another site, or another port on this host.
            vec![
                ("host", HOST),
                ("origin", "https://attacker.example"),
                ("authorization", bearer.as_str()),
            ],
            vec![
                ("host", HOST),
                ("origin", "http://localhost:3000"),
                ("authorization", bearer.as_str()),
            ],
            vec![
                ("host", HOST),
                ("sec-fetch-site", "cross-site"),
                ("authorization", bearer.as_str()),
            ],
        ] {
            let (status, _, json) = send(app(&fx), method, uri, *body, &headers).await;
            assert_eq!(
                status,
                StatusCode::FORBIDDEN,
                "{method} {uri} {headers:?}: {json}"
            );
        }
    }
    // Nothing was written by any of it.
    let names: Vec<_> = std::fs::read_dir(&fx.workspace)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, ["plan.json"]);
}

#[tokio::test]
async fn the_session_names_the_principal_and_the_workspace_but_never_the_token() {
    let fx = fixture();
    let (status, _, json) = send(
        app(&fx),
        "GET",
        "/api/gui/session",
        None,
        &[
            ("host", "localhost:7838"),
            ("authorization", &format!("Bearer {HEX}")),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["principal"], "gui-launch");
    assert_eq!(json["role"], "operator");
    assert_eq!(json["tenant"], "default");
    assert_eq!(
        json["workspace"],
        fx.workspace.canonicalize().unwrap().display().to_string()
    );
    assert!(!json.to_string().contains(HEX));
}

#[tokio::test]
async fn the_launch_token_opens_the_gui_routes_only() {
    // The 0.4 exec bridge keeps its own rule: without a token store every
    // mutation is anonymous and denied, whatever bearer is sent.
    let fx = fixture();
    let (status, _, _) = send(
        app(&fx),
        "POST",
        "/api/jobs",
        Some(r#"{"recipe":"anything"}"#),
        &[("host", HOST), ("authorization", &format!("Bearer {HEX}"))],
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn without_a_workspace_the_gui_is_off_and_says_how_to_turn_it_on() {
    let fx = fixture();
    let app = blut_web::build_app(app_state(&fx.audit), None);
    for (method, uri, body) in ROUTES {
        let (status, _, json) = send(app.clone(), method, uri, *body, &[("host", HOST)]).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method} {uri}");
        assert_eq!(json["error"], OFF, "{method} {uri}");
    }
    // The page is still served, and says it.
    let res = app
        .oneshot(Request::get("/plan").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[test]
fn unsafe_starts_are_refused() {
    let fx = fixture();
    let state = app_state(&fx.audit);
    let token = || LaunchToken::from_hex(HEX).unwrap();

    // Not loopback, no opt-in.
    let mut cfg = config(&fx.workspace);
    cfg.bind = "0.0.0.0:7838".parse().unwrap();
    let why = GuiState::new(&state, cfg, token()).unwrap_err();
    assert!(why.contains("--allow-remote-gui"), "{why}");

    // The state dir (launch URL, run snapshots) inside the workspace.
    let inside = app_state(&fx.workspace.join("audit.jsonl"));
    let why = GuiState::new(&inside, config(&fx.workspace), token()).unwrap_err();
    assert!(why.contains("inside the workspace"), "{why}");

    // A workspace that is not a directory.
    let why = GuiState::new(&state, config(&fx.workspace.join("plan.json")), token()).unwrap_err();
    assert!(why.contains("not a directory"), "{why}");
}

#[cfg(unix)]
#[test]
fn the_launch_url_file_is_private() {
    use std::os::unix::fs::PermissionsExt as _;
    let fx = fixture();
    let state = app_state(&fx.audit);
    let gui = GuiState::new(
        &state,
        config(&fx.workspace),
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .unwrap();
    let path = blut_web::gui::security::announce(&gui, 7838).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!("http://127.0.0.1:7838/plan#token={HEX}\n")
    );
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        std::fs::metadata(&gui.state_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    assert!(!path.starts_with(&fx.workspace));
}
