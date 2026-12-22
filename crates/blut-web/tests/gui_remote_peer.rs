// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The GUI guard on a wildcard bind (docs/GUI.md §2, item 7): the loopback
//! host names are accepted only from a loopback peer, so a client on another
//! machine cannot reach the editor over plain HTTP by sending
//! `Host: localhost:PORT`. The guard reads the peer from the connection,
//! which `blut_web::serve` records.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::connect_info::MockConnectInfo;
use axum::http::{Request, StatusCode};
use blut_web::gui::security::LaunchToken;
use blut_web::gui::{GuiConfig, GuiState};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tower::util::ServiceExt;

const HEX: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
const BEARER: &str = "Bearer store-secret";

struct Fixture {
    _dir: tempfile::TempDir,
    workspace: PathBuf,
    audit: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let audit = dir.path().join("state").join("audit.jsonl");
    Fixture {
        _dir: dir,
        workspace,
        audit,
    }
}

/// The server `blut-web --bind 0.0.0.0:PORT --allow-remote-gui --tokens …
/// --public-origin https://gui.example --workspace …` builds.
fn wildcard_app(fx: &Fixture, port: u16) -> axum::Router {
    let store = blut::rbac::TokenStore::parse(&format!(
        "[[token]]\nid=\"op\"\nhash=\"{}\"\nrole=\"operator\"\ntenant=\"shared\"\n",
        blut::rbac::hash_token("store-secret")
    ))
    .unwrap();
    let state = blut_web::AppState {
        tokens: Some(Arc::new(store)),
        lineage_path: None,
        cli: PathBuf::from("/bin/false"),
        audit_path: fx.audit.clone(),
        triggers: Default::default(),
    };
    let gui = GuiState::new(
        &state,
        GuiConfig {
            workspace: fx.workspace.clone(),
            bind: SocketAddr::from(([0, 0, 0, 0], port)),
            allow_remote: true,
            public_origin: Some("https://gui.example".into()),
            dsl: PathBuf::from("blut-dsl"),
        },
        LaunchToken::from_hex(HEX).unwrap(),
    )
    .expect("a remote GUI with every opt-in starts");
    blut_web::build_app(state, Some(gui))
}

async fn session(app: axum::Router, host: &str) -> StatusCode {
    let req = Request::builder()
        .uri("/api/gui/session")
        .header("host", host)
        .header("authorization", BEARER)
        .body(Body::empty())
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

#[tokio::test]
async fn a_peer_on_another_machine_cannot_use_the_loopback_names() {
    let fx = fixture();
    let lan = SocketAddr::from(([192, 168, 1, 9], 50000));
    let here = SocketAddr::from(([127, 0, 0, 1], 50000));
    let from = |peer| wildcard_app(&fx, 7838).layer(MockConnectInfo(peer));
    for host in ["localhost:7838", "127.0.0.1:7838"] {
        assert_eq!(
            session(from(lan), host).await,
            StatusCode::FORBIDDEN,
            "{host}"
        );
        assert_eq!(session(from(here), host).await, StatusCode::OK, "{host}");
        // No recorded peer on a wildcard bind: refused, not taken for local.
        assert_eq!(
            session(wildcard_app(&fx, 7838), host).await,
            StatusCode::FORBIDDEN,
            "{host}"
        );
    }
    // The public name is the TLS proxy's, wherever the proxy runs.
    assert_eq!(session(from(lan), "gui.example").await, StatusCode::OK);
}

/// `blut_web::serve`, what `main` runs, records the peer: a loopback client
/// of a wildcard-bound server is let in by its loopback name. Without the
/// peer the guard refuses it, as the test above shows.
#[tokio::test]
async fn serve_records_the_peer_the_guard_reads() {
    let fx = fixture();
    // The listener is loopback, so the test opens nothing to the network; the
    // GUI is configured as if bound to 0.0.0.0 on the same port.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(blut_web::serve(listener, wildcard_app(&fx, port)));

    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let request = format!(
        "GET /api/gui/session HTTP/1.1\r\nHost: localhost:{port}\r\n\
         Authorization: {BEARER}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        stream.read_to_string(&mut response),
    )
    .await
    .expect("the server answers")
    .unwrap();
    server.abort();
    let status = response.lines().next().unwrap_or_default();
    assert!(status.starts_with("HTTP/1.1 200"), "{response}");
}
