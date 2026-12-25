// SPDX-License-Identifier: AGPL-3.0-or-later
// Every HTML page (`/`, `/queue`, `/exp`, `/plan`, `/host`) is served with the same kind of
// content security policy, built the same way: each inline script and style
// sheet by its SHA-256 and nothing else inline. Each page carries the shared
// nav (links to every page) and exactly one token box.
//
// Regression: `/queue` was served with no policy at all while `/exp` had one,
// and each page drew its own token box (the dashboard's re-read the jobs on
// every keystroke).

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use sha2::{Digest as _, Sha256};
use tower::util::ServiceExt;

fn app() -> axum::Router {
    blut_web::build_router(blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: std::path::PathBuf::from("/bin/false"),
        audit_path: std::env::temp_dir().join("blut-web-pages-csp-audit.jsonl"),
        triggers: Default::default(),
    })
}

/// Standard base64 with padding, as a CSP hash source wants it.
fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= c.len() {
                char::from(A[((n >> (18 - 6 * i)) & 63) as usize])
            } else {
                '='
            });
        }
    }
    out
}

/// The inline bodies of every `<tag>` / `<tag attrs>` element without `src=`.
fn inline(html: &str, tag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut rest = html;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        if !after.starts_with(['>', ' ']) {
            rest = after;
            continue;
        }
        let gt = after.find('>').unwrap();
        let end = after[gt + 1..].find(&close).unwrap();
        if !after[..gt].contains("src=") {
            out.push(after[gt + 1..gt + 1 + end].to_string());
        }
        rest = &after[gt + 1 + end..];
    }
    out
}

async fn page(uri: &str) -> (String, String) {
    let res = app()
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK, "{uri}");
    let h = res.headers();
    assert_eq!(h[header::CONTENT_TYPE], "text/html; charset=utf-8", "{uri}");
    assert_eq!(h[header::X_CONTENT_TYPE_OPTIONS], "nosniff", "{uri}");
    assert_eq!(h[header::REFERRER_POLICY], "no-referrer", "{uri}");
    let csp = h
        .get(header::CONTENT_SECURITY_POLICY)
        .unwrap_or_else(|| panic!("{uri} has no content security policy"))
        .to_str()
        .unwrap()
        .to_string();
    let body = axum::body::to_bytes(res.into_body(), 4 << 20)
        .await
        .unwrap();
    (String::from_utf8(body.to_vec()).unwrap(), csp)
}

/// The sources one directive of `csp` allows.
fn directive<'a>(csp: &'a str, name: &str) -> Vec<&'a str> {
    csp.split(';')
        .map(str::trim)
        .find_map(|d| d.strip_prefix(name).filter(|r| r.starts_with(' ')))
        .unwrap_or_else(|| panic!("no {name} in {csp}"))
        .split_whitespace()
        .collect()
}

#[tokio::test]
async fn every_page_shares_the_hashed_policy_the_nav_and_one_token_box() {
    for uri in [
        "/",
        "/index.html",
        "/queue",
        "/exp",
        "/exp?e=demo&arm=a",
        "/plan",
        "/host",
    ] {
        let (html, csp) = page(uri).await;

        // The same policy shape on every page.
        assert!(
            csp.starts_with("default-src 'none'; script-src"),
            "{uri}: {csp}"
        );
        for fixed in [
            "connect-src 'self'",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
        ] {
            assert!(csp.contains(fixed), "{uri}: {fixed} missing from {csp}");
        }
        assert!(!csp.contains("unsafe-inline"), "{uri}: {csp}");

        // Every inline script and style is allowed by its hash, and the
        // policy allows no inline hash the page does not carry.
        for (tag, name) in [("script", "script-src"), ("style", "style-src")] {
            let bodies = inline(&html, tag);
            // The API-only stub (a build without the bundle) has no script.
            let stub = html.contains("API-only build") && tag == "script";
            assert!(stub || !bodies.is_empty(), "{uri}: no inline {tag}");
            let want: Vec<String> = bodies
                .iter()
                .map(|b| format!("'sha256-{}'", base64(&Sha256::digest(b.as_bytes()))))
                .collect();
            let got: Vec<&str> = directive(&csp, name)
                .into_iter()
                .filter(|s| s.starts_with("'sha256-"))
                .collect();
            assert_eq!(got, want, "{uri}: {name}");
        }
        // An inline attribute would be blocked: none may exist.
        for attr in [
            " style=",
            " onclick=",
            " onload=",
            " onchange=",
            " oninput=",
        ] {
            assert!(!html.contains(attr), "{uri}: inline {attr}");
        }

        // The shared nav, with one token box.
        assert!(html.contains(r#"<nav class="blut-nav">"#), "{uri}");
        for link in [
            r#"href="/""#,
            r#"href="/queue""#,
            r#"href="/exp""#,
            r#"href="/plan""#,
            r#"href="/host""#,
        ] {
            assert!(html.contains(link), "{uri}: nav link {link}");
        }
        assert_eq!(
            html.matches(r#"id="token""#).count(),
            1,
            "{uri}: one token box"
        );
        assert!(
            !html.contains("sessionStorage") && !html.contains("localStorage"),
            "{uri}: the token stays in memory"
        );
        // No placeholder left unfilled.
        assert!(!html.contains("blut:nav"), "{uri}");
        assert!(!html.contains("blut:token-js"), "{uri}");
    }
}

#[tokio::test]
async fn only_the_dashboard_may_load_its_own_module_and_wasm() {
    let (_, dashboard) = page("/").await;
    let scripts = directive(&dashboard, "script-src");
    assert!(scripts.contains(&"'self'") && scripts.contains(&"'wasm-unsafe-eval'"));
    for uri in ["/queue", "/exp", "/plan", "/host"] {
        let (_, csp) = page(uri).await;
        let scripts = directive(&csp, "script-src");
        assert!(
            scripts.iter().all(|s| s.starts_with("'sha256-")),
            "{uri}: only hashed inline scripts: {csp}"
        );
    }
}
