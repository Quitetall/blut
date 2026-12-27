// SPDX-License-Identifier: AGPL-3.0-or-later
// The ADR 0098 acceptance gate (dashboard half): per-run / per-tenant /
// per-provider sums and the burn forecast must match a fixture ledger TO THE
// CENT, over the rows the export boundary admits (G10): a restricted
// tenant's spend, a withheld job's row in an open tenant and a row whose run
// id is not a job's never appear on this export surface, and nothing counts
// them (ADR 0061/0096, docs/EXPORT_BOUNDARY.md §8).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use blut_types::cost::{CostRow, Micros};
use tower::util::ServiceExt;

fn row(run: &str, tenant: &str, provider: &str, cents: i64) -> CostRow {
    CostRow {
        run_id: run.into(),
        tenant: tenant.into(),
        provider: provider.into(),
        micros: Micros::from_cents(cents),
        unix: 1_700_000_000,
    }
}

fn state() -> blut_web::AppState {
    blut_web::AppState {
        tokens: None,
        lineage_path: None,
        cli: std::path::PathBuf::from("/bin/false"),
        audit_path: std::env::temp_dir().join("cost-rollup-audit.jsonl"),
        triggers: Default::default(),
    }
}

async fn get_json(app: axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
    let res = app
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

/// Open jobs and a withheld one, by their tenant markers, and every store
/// pointed at a temp dir.
const R1: &str = "20261222-000000-000000001";
const R2: &str = "20261222-000000-000000002";
const R3: &str = "20261222-000000-000000003";
/// A job whose tenant is restricted, whose ledger row names an open tenant.
const WITHHELD: &str = "20261222-000000-000000004";

fn stores(root: &std::path::Path) {
    for (job, tenant) in [
        (R1, "default"),
        (R2, "research/dev"),
        (R3, "clinical/prod"),
        (WITHHELD, "clinical/icu"),
    ] {
        let dir = root.join("train-jobs").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tenant"), tenant).unwrap();
    }
    // The open jobs' launches wrote their v2 custody records, in the tenant
    // their run rows name (docs/EXPORT_BOUNDARY.md §6.2); the others are
    // withheld by their tenants.
    let lineage = blut::lineage_db::LineageDb::open_at(root.join("lineage.db")).unwrap();
    for (job, tenant) in [(R1, "default"), (R2, "research/dev")] {
        lineage
            .record_run(&blut::lineage_db::RunRow {
                job_id: job.into(),
                tenant: tenant.into(),
                ..Default::default()
            })
            .unwrap();
        lineage
            .record_open_custody(&root.join("train-jobs").join(job))
            .unwrap();
    }
    for (key, value) in [
        ("BLUT_TRAIN_DATA_DIR", root.to_path_buf()),
        ("BLUT_TRAIN_JOBS_DIR", root.join("train-jobs")),
        ("BLUT_REGISTRY_DB", root.join("registry.db")),
        ("BLUT_MEMORY_DB", root.join("conversations.db")),
        ("BLUT_COST_LEDGER", root.join("cost.jsonl")),
    ] {
        // SAFETY: the one test of this binary sets these before it reads.
        unsafe { std::env::set_var(key, value) };
    }
}

#[tokio::test]
async fn cost_sums_admitted_rows_only() {
    let td = tempfile::tempdir().unwrap();
    stores(td.path());
    let fixture = [
        row(R1, "shared", "local", 125),        // $1.25
        row(R1, "shared", "aws", 375),          // $3.75
        row(R2, "research/dev", "aws", 1_000),  // $10.00
        row(R3, "clinical/prod", "local", 500), // a restricted tenant
        row(WITHHELD, "shared", "aws", 700),    // a withheld job, open tenant
        row("r9", "shared", "local", 900),      // names no job: dropped
    ];
    let body: String = fixture.iter().map(|r| r.to_line() + "\n").collect();
    std::fs::write(td.path().join("cost.jsonl"), body).unwrap();

    let app = blut_web::build_router(state());
    let (status, v) = get_json(app.clone(), "/api/cost").await;
    assert_eq!(status, StatusCode::OK, "{v}");

    // ── sums exact to the cent, on every dimension ─────────────────────
    let rollup = &v["rollup"];
    assert_eq!(rollup["total"], Micros::from_cents(1500).0, "$15.00");
    assert_eq!(rollup["by_run"][R1], Micros::from_cents(500).0, "$5.00");
    assert_eq!(rollup["by_run"][R2], Micros::from_cents(1000).0, "$10.00");
    assert_eq!(rollup["by_tenant"]["shared"], Micros::from_cents(500).0);
    assert_eq!(
        rollup["by_tenant"]["research/dev"],
        Micros::from_cents(1000).0
    );
    assert_eq!(
        rollup["by_provider"]["aws"],
        Micros::from_cents(1375).0,
        "$13.75"
    );
    assert_eq!(
        rollup["by_provider"]["local"],
        Micros::from_cents(125).0,
        "$1.25"
    );
    assert_eq!(rollup["rows"], 3, "only the admitted rows are summed");

    // ── what was left out is nowhere, and nothing counts it (D7) ───────
    let text = v.to_string();
    for absent in [R3, WITHHELD, "r9", "clinical", "withheld", "partial"] {
        assert!(!text.contains(absent), "`{absent}` in {text}");
    }
    assert_eq!(
        v.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["forecast", "rollup"]
    );

    // ── burn forecast: $15.00 at 25% projects $60.00, over a $20 cap ───
    let (_, f) = get_json(app.clone(), "/api/cost?progress=0.25&cap_cents=2000").await;
    let forecast = &f["forecast"];
    assert_eq!(forecast["spent"], Micros::from_cents(1500).0);
    assert_eq!(
        forecast["projected_total"],
        Micros::from_cents(6000).0,
        "$60.00"
    );
    assert_eq!(forecast["projected_over_cap"], true);

    // Under a generous cap the same projection is not flagged.
    let (_, ok) = get_json(app.clone(), "/api/cost?progress=0.25&cap_cents=10000").await;
    assert_eq!(ok["forecast"]["projected_over_cap"], false);

    // Zero progress must not fabricate a projection (which would read "free").
    let (_, zero) = get_json(app.clone(), "/api/cost?progress=0").await;
    assert!(zero["forecast"]["projected_total"].is_null());

    // A query that does not parse is a 400, with fixed text.
    let (status, bad) = get_json(app, "/api/cost?progress=lots").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(bad, serde_json::json!({"error": "invalid query"}));
}
