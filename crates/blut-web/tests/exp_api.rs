// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `/api/exp` routes (EX-web) on the allowlist boundary
//! (docs/EXPORT_BOUNDARY.md §7.4): each serves an experiment view's typed
//! cloud form, or nothing. The typed forms are the views' builders
//! (`crates/blut-types/src/cloud/experiment.rs`); until they are here every
//! route refuses with the one fixed text, and no hand-made redaction of the
//! local views (`Exported`, `redact_typed`, `export_rendered`) stands in.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::util::ServiceExt;

const ROUTES: &[&str] = &[
    "/api/exp",
    "/api/exp/sweep",
    "/api/exp/sweep/runs",
    "/api/exp/sweep/arms/a/curves",
    "/api/exp/sweep/arms/a/scorecard",
    "/api/exp/sweep/verdicts",
    "/api/exp?format=html",
    "/api/exp/sweep?tenant=clinical/icu",
];

fn app() -> axum::Router {
    blut_web::build_router(blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: std::path::PathBuf::from("/bin/false"),
        audit_path: std::env::temp_dir().join("blut-web-exp-api-audit.jsonl"),
        triggers: Default::default(),
    })
}

/// E4: no experiment view leaves but as a cloud type; none is here yet, so
/// each route refuses, with one fixed text whatever it was asked.
#[tokio::test]
async fn exp_routes_serve_only_typed_forms() {
    for uri in ROUTES {
        let res = app()
            .oneshot(Request::get(*uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        let body = axum::body::to_bytes(res.into_body(), 1 << 16)
            .await
            .unwrap();
        assert_eq!(&body[..], br#"{"error":"export refused"}"#, "{uri}");
    }
}

/// E4: the hand-made export of the local views is gone: no `Exported` trait
/// or impl, no typed redaction, no rendering through a scrub.
#[test]
fn no_exported_impl_is_left() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut pending = vec![src];
    let mut found = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            for needle in [
                "trait Exported",
                "impl Exported",
                "redact_typed",
                "export_rendered",
                "export_json",
                "redact_json_text",
                ".scrub(",
                "visible_ranks",
                "exp_render",
            ] {
                if text.contains(needle) {
                    found.push(format!("{}: {needle}", path.display()));
                }
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}
