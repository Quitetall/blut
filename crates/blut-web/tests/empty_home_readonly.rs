// SPDX-License-Identifier: AGPL-3.0-or-later
// A GET never creates a database. Against an empty home, every read route
// answers with an empty result or a 404, and afterwards the home still holds
// no `registry.db` or `lineage.db` (nor their -wal/-shm files).
//
// Regression: the lineage and model-pointer routes opened their stores with
// the create-and-migrate openers, so the first page view in a fresh home
// created `lineage.db` and `registry.db`, and an older binary sharing the
// file found tables it never made.
//
// One test function: it sets process-global environment variables.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::util::ServiceExt;

fn databases(dir: &std::path::Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            databases(&path, found);
        } else {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains(".db") || name.ends_with(".sqlite") {
                found.push(path.display().to_string());
            }
        }
    }
}

#[tokio::test]
async fn get_routes_create_no_database_in_an_empty_home() {
    let td = tempfile::tempdir().unwrap();
    let home = td.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    // Every store this binary could reach points under the empty home, and
    // none of these paths exists.
    let vars = [
        ("HOME", home.clone()),
        ("XDG_DATA_HOME", home.join(".local/share")),
        ("XDG_STATE_HOME", home.join(".local/state")),
        ("XDG_CONFIG_HOME", home.join(".config")),
        ("XDG_CACHE_HOME", home.join(".cache")),
        ("LAMU_TRAIN_DATA_DIR", home.join("data")),
        ("LAMU_TRAIN_JOBS_DIR", home.join("data/train-jobs")),
        ("BLUT_REGISTRY_DB", home.join(".blut/registry.db")),
        ("BLUT_EXP_STATE_DIR", home.join("exp-state")),
        ("BLUT_ADMISSION_DIR", home.join("admission")),
        ("BLUT_BROKER_CONFIG", home.join("broker.toml")),
        ("BLUT_COST_LEDGER", home.join(".blut/cost.jsonl")),
    ];
    for (k, v) in &vars {
        unsafe { std::env::set_var(k, v) };
    }

    let app = blut_web::build_router(blut_web::AppState {
        tokens: None,
        lineage_path: None, // the default path, under LAMU_TRAIN_DATA_DIR
        cli: std::path::PathBuf::from("/bin/false"),
        audit_path: td.path().join("audit.jsonl"),
        triggers: Default::default(),
    });

    let hash = "a".repeat(64);
    let routes: Vec<(String, StatusCode)> = vec![
        ("/api/jobs".into(), StatusCode::OK),
        // The lineage and experiment views refuse until their typed forms
        // land (docs/EXPORT_BOUNDARY.md §7.4); they read nothing.
        (
            format!("/api/lineage/graph/{hash}"),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            format!("/api/lineage/card/{hash}"),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "/api/lineage/diff/job-a/job-b".into(),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        ("/api/models/demo/prod".into(), StatusCode::NOT_FOUND),
        (
            "/api/models/demo/prod?tenant=shared".into(),
            StatusCode::NOT_FOUND,
        ),
        ("/api/exp".into(), StatusCode::SERVICE_UNAVAILABLE),
        (
            "/api/exp?format=html".into(),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        ("/api/exp/demo".into(), StatusCode::SERVICE_UNAVAILABLE),
        (
            "/api/exp/demo/verdicts".into(),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "/api/exp/demo/arms/a/curves".into(),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            "/api/exp/demo/arms/a/scorecard".into(),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        ("/api/cost".into(), StatusCode::OK),
    ];
    for (uri, want) in &routes {
        let res = app
            .clone()
            .oneshot(Request::get(uri.as_str()).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = res.status();
        let body = axum::body::to_bytes(res.into_body(), 1 << 20)
            .await
            .unwrap();
        let body = String::from_utf8_lossy(&body);
        assert_eq!(status, *want, "{uri}: {body}");
        if uri == "/api/jobs" {
            assert_eq!(body, r#"{"jobs":[]}"#, "no jobs in an empty home");
        }
    }

    let mut found = Vec::new();
    databases(td.path(), &mut found);
    assert!(found.is_empty(), "a GET created databases: {found:?}");

    for (k, _) in &vars {
        unsafe { std::env::remove_var(k) };
    }
}
