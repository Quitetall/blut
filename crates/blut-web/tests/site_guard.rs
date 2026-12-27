// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The site check on a loopback bind (docs/GUI.md §2, item 9), on the server
//! the shipped unit starts (`contrib/systemd/blut-web.service`:
//! `--computer --bind 127.0.0.1:7838 --cli blut`, no token store), served by
//! `blut_web::serve` on a real loopback listener as `main` serves it.
//!
//! - A page that rebinds its own name to 127.0.0.1 sends its own `Host`, and
//!   every route but the webhook refuses it.
//! - A page on another site that makes the browser post (`mode: "no-cors"`,
//!   no preflight) sends `Sec-Fetch-Site: cross-site` and its `Origin`, and
//!   is refused before an audit row is written.
//! - The owner's browser on this machine still gets the pages, the read API
//!   and the Computer page; a real webhook sender is still heard.

use std::path::{Path, PathBuf};

use blut_web::gui::security::LaunchToken;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const HEX: &str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";

struct Server {
    port: u16,
    audit: PathBuf,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
    _dir: tempfile::TempDir,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// `blut-web --computer --bind 127.0.0.1:0 --cli /bin/false`, no token store.
async fn shipped_unit() -> Server {
    let dir = tempfile::tempdir().unwrap();
    let audit = dir.path().join("state").join("audit.jsonl");
    let state = blut_web::AppState {
        tokens: None,
        lineage_path: Some(dir.path().join("lineage.db")),
        cli: PathBuf::from("/bin/false"),
        audit_path: audit.clone(),
        triggers: Default::default(),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let local = listener.local_addr().unwrap();
    let computer =
        blut_web::host::Computer::standalone(&state, local, LaunchToken::from_hex(HEX).unwrap())
            .unwrap();
    let app = blut_web::build_app_with(state, None, Some(computer));
    let task = tokio::spawn(blut_web::serve(listener, app));
    Server {
        port: local.port(),
        audit,
        task,
        _dir: dir,
    }
}

/// The status line and body of `method path` with `headers` (each
/// `Name: value`), over a fresh connection.
async fn send(port: u16, method: &str, path: &str, headers: &[String]) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let mut request = format!("{method} {path} HTTP/1.1\r\n");
    for header in headers {
        request.push_str(header);
        request.push_str("\r\n");
    }
    request.push_str("Content-Length: 0\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(30),
        stream.read_to_string(&mut response),
    )
    .await
    .expect("the server answers")
    .unwrap();
    let status = response
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, response)
}

fn host(port: u16) -> String {
    format!("Host: 127.0.0.1:{port}")
}

fn audited(audit: &Path) -> usize {
    std::fs::read_to_string(audit).map_or(0, |log| log.lines().count())
}

#[tokio::test]
async fn a_rebound_host_name_is_refused_on_every_route_but_the_webhook() {
    let server = shipped_unit().await;
    let port = server.port;
    let evil = format!("Host: evil.example:{port}");
    for (method, path) in [
        ("GET", "/api/jobs"),
        ("GET", "/api/cost"),
        ("GET", "/api/queue"),
        ("GET", "/api/exp"),
        ("POST", "/api/jobs/j1/cancel"),
        ("POST", "/api/jobs"),
        ("GET", "/"),
        ("GET", "/queue"),
        ("GET", "/healthz"),
    ] {
        let (status, response) = send(port, method, path, std::slice::from_ref(&evil)).await;
        assert_eq!(status, 403, "{method} {path}: {response}");
        assert!(
            response.contains("does not answer to that host name"),
            "{method} {path}: {response}"
        );
    }
    // The webhook is authenticated by its HMAC, not by where it comes from:
    // an unsigned request gets the webhook's own refusal.
    let (status, response) = send(port, "POST", "/events/deploy", &[evil]).await;
    assert_eq!(status, 401, "{response}");
    assert_eq!(audited(&server.audit), 0);
}

#[tokio::test]
async fn a_cross_site_post_is_refused_before_anything_is_audited() {
    let server = shipped_unit().await;
    let port = server.port;
    for path in ["/api/jobs/j1/cancel", "/api/jobs"] {
        for extra in [
            "Sec-Fetch-Site: cross-site".to_string(),
            "Origin: https://evil.example".to_string(),
            "Sec-Fetch-Site: same-site".to_string(),
        ] {
            let (status, response) = send(port, "POST", path, &[host(port), extra.clone()]).await;
            assert_eq!(status, 403, "{path} {extra}: {response}");
            assert!(
                response.contains("refused"),
                "the guard's own refusal: {response}"
            );
        }
    }
    // A cross-site page load in the background (a fetch, an image) is
    // refused too; only a navigation may come from a link elsewhere.
    let (status, _) = send(
        port,
        "GET",
        "/api/jobs",
        &[host(port), "Sec-Fetch-Site: cross-site".into()],
    )
    .await;
    assert_eq!(status, 403);
    let (status, _) = send(
        port,
        "GET",
        "/",
        &[
            host(port),
            "Sec-Fetch-Site: cross-site".into(),
            "Sec-Fetch-Mode: no-cors".into(),
        ],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(audited(&server.audit), 0, "nothing reached the audit log");
}

#[tokio::test]
async fn the_owners_browser_on_this_machine_still_works() {
    let server = shipped_unit().await;
    let port = server.port;
    let same_origin = "Sec-Fetch-Site: same-origin".to_string();
    // The pages, typed or opened by `blut-web open` (`none`), by
    // `localhost` too, or reached by a link on another site (a navigation).
    for headers in [
        vec![host(port), "Sec-Fetch-Site: none".into()],
        vec![format!("Host: localhost:{port}")],
        vec![
            host(port),
            "Sec-Fetch-Site: cross-site".into(),
            "Sec-Fetch-Mode: navigate".into(),
        ],
    ] {
        for path in ["/", "/host", "/queue"] {
            let (status, response) = send(port, "GET", path, &headers).await;
            assert_eq!(status, 200, "{path} {headers:?}: {response}");
        }
    }
    let (status, _) = send(port, "GET", "/healthz", &[host(port)]).await;
    assert_eq!(status, 200);
    // The read API from the page itself: past the site check (what the
    // handler answers is its own business).
    let (status, response) =
        send(port, "GET", "/api/jobs", &[host(port), same_origin.clone()]).await;
    assert_ne!(status, 403, "{response}");
    // The Computer page's controls, with the launch token.
    let (status, response) = send(
        port,
        "GET",
        "/api/host/session",
        &[
            host(port),
            same_origin,
            format!("Origin: http://127.0.0.1:{port}"),
            format!("Authorization: Bearer {HEX}"),
        ],
    )
    .await;
    assert_eq!(status, 200, "{response}");
}
