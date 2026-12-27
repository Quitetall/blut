// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! ADR 0099 gate (all three read-side capabilities), against a fixture lineage
//! db: (1) `graph_upstream` returns the full transitive producer set of a leaf
//! with no missing/extra edges + a deterministic DOT export; (2) `model_card` is
//! byte-identical across rebuilds (content-addressed) and carries the
//! data/args/metrics/gate-outcome sections; (3) `run_diff` reports exactly the
//! seeded recipe/config/gate/metric deltas and nothing else. Clinical/
//! `restricted`-tenant rows are fail-closed excluded from every export
//! (ADR 0061), with every run that read them (docs/EXPORT_BOUNDARY.md, D1),
//! and a set tenant is never downgraded on re-ingest.
//!
//! The last section runs the commands themselves (`blut lineage trace|graph|
//! card <prefix>` and `blut dataset catalog search --cloud`) against a
//! sandboxed index that holds restricted artifacts, so what is tested is the
//! view each command chooses, not one a test builds.

use blut::export::{ExportBoundary, Found, Stores};
use blut::lineage_db::{ArtifactRow, EdgeRow, LineageDb, MetricRow, RunRow};
use blut::lineage_report::LicensedModelCard;

/// A 64-hex content hash built by repeating `c`.
fn h(c: char) -> String {
    c.to_string().repeat(64)
}

/// The export boundary over `db`, in the data directory `td` (no registry).
fn boundary<'a>(db: &'a LineageDb, td: &tempfile::TempDir) -> ExportBoundary<'a> {
    ExportBoundary::open(db, &Stores::under(td.path())).unwrap()
}

fn run(job: &str, tenant: &str) -> RunRow {
    RunRow {
        job_id: job.to_string(),
        recipe: "demo".into(),
        tenant: tenant.to_string(),
        ..Default::default()
    }
}

fn artifact(job: &str, idx: i64, stage: &str, hash: &str) -> ArtifactRow {
    ArtifactRow {
        job_id: job.to_string(),
        stage_idx: idx,
        stage_name: stage.to_string(),
        content_hash: hash.to_string(),
        kind: "eeg".into(),
        schema_ver: 1,
        sidecar_path: None,
        produced_unix: Some(1000 + idx),
    }
}

fn edge(job: &str, to_idx: i64, input: &str, output: &str) -> EdgeRow {
    EdgeRow {
        job_id: job.to_string(),
        to_idx,
        input_hash: input.to_string(),
        output_hash: output.to_string(),
    }
}

/// Fixture:  src ─► mid ─► leaf  (research tenant)
///                    clin ─────►┘  (a clinical run's artifact, an input of
///                                   the research run's leaf stage, when
///                                   `clinical_input`)
fn fixture_with(clinical_input: bool) -> (LineageDb, tempfile::TempDir, String) {
    let td = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(td.path().join("lineage.db")).unwrap();

    let (src, mid, leaf, clin) = (h('a'), h('b'), h('c'), h('d'));

    let mut research_run = run("job_r", "research/dev");
    research_run.recipe = "train_joint".into();
    db.record_run(&research_run).unwrap();
    db.record_run(&run("job_c", "clinical/prod")).unwrap();
    // Both carry an Open v2 custody record that read nothing else.
    for job in ["job_r", "job_c"] {
        db.mirror_open_custody(job).unwrap();
    }

    db.record_artifact(&artifact("job_r", 0, "gen", &src))
        .unwrap();
    db.record_artifact(&artifact("job_r", 1, "encode", &mid))
        .unwrap();
    db.record_artifact(&artifact("job_r", 2, "train", &leaf))
        .unwrap();
    db.record_artifact(&artifact("job_c", 0, "phi_source", &clin))
        .unwrap();
    // Each stage's file list is known (D2).
    for hash in [&src, &mid, &leaf, &clin] {
        db.record_artifact_digests(hash, &[]).unwrap();
    }

    db.record_edge(&edge("job_r", 1, &src, &mid)).unwrap();
    db.record_edge(&edge("job_r", 2, &mid, &leaf)).unwrap();
    if clinical_input {
        // Clinical input! The research run recorded the edge, so it read
        // clinical-only bytes: the export withholds the run (D1).
        db.record_edge(&edge("job_r", 2, &clin, &leaf)).unwrap();
    }

    (db, td, leaf)
}

fn fixture() -> (LineageDb, tempfile::TempDir, String) {
    fixture_with(true)
}

#[test]
fn graph_returns_full_transitive_producer_set() {
    let (db, _td, leaf) = fixture();
    // WITHOUT the export boundary: the whole ancestry, clinical node included.
    let g = db
        .graph_upstream(blut::lineage_db::LocalOnly::box_owner(), &leaf)
        .unwrap();
    let mut hashes: Vec<&str> = g.nodes.iter().map(|n| n.content_hash.as_str()).collect();
    hashes.sort_unstable();
    assert_eq!(hashes, vec![h('a'), h('b'), h('c'), h('d')]);
    // Every edge present, none extra.
    let mut edges = g.edges.clone();
    edges.sort();
    let mut want = vec![(h('a'), h('b')), (h('b'), h('c')), (h('d'), h('c'))];
    want.sort();
    assert_eq!(edges, want);
    // The leaf's transitive sources are the two inputless roots (src + clin).
    let mut sources = g.sources();
    sources.sort_unstable();
    assert_eq!(sources, vec![h('a').as_str(), h('d').as_str()]);
}

fn final_metric(job: &str, name: &str, value: f64) -> MetricRow {
    MetricRow {
        job_id: job.to_string(),
        node_idx: 0,
        step: -1, // the per-(job,node) FINAL marker `final_metrics` reads
        metric: name.to_string(),
        value,
        wall_unix: None,
        restricted: false,
    }
}

/// The exported card of `leaf`, read back as the local type.
fn exported_card(db: &LineageDb, td: &tempfile::TempDir, leaf: &str) -> Option<LicensedModelCard> {
    match boundary(db, td).card(leaf).unwrap() {
        Found::Shown(card) => {
            let json = blut_types::cloud::gatekeeper::to_value(&card).unwrap();
            Some(serde_json::from_value(json).unwrap())
        }
        Found::NotFound => None,
        Found::Ambiguous(list) => panic!("{list:?}"),
    }
}

#[test]
fn card_is_deterministic_and_a_clinical_input_withholds_it() {
    let (db, td, leaf) = fixture_with(false);
    // Enrich the research run with args + gate outcome + a headline metric.
    let mut r = run("job_r", "research/dev");
    r.recipe = "train_joint".into();
    r.outcome = Some("PASS".into());
    r.config_fingerprint = Some(h('f'));
    db.record_run(&r).unwrap();
    db.record_metrics(&[final_metric("job_r", "val_r", 0.87)])
        .unwrap();

    let card = exported_card(&db, &td, &leaf).unwrap();
    // All four sections populate: data + args + metrics + gate outcome.
    let content = &card.card.content;
    assert_eq!(content.recipe.as_deref(), Some("train_joint"));
    assert_eq!(content.config_fingerprint, Some(h('f')));
    assert_eq!(content.gate_outcome.as_deref(), Some("PASS"));
    assert_eq!(content.metrics, vec![("val_r".to_string(), 0.87)]);
    assert_eq!(content.data_sources, [h('a')]);
    // Content-addressed determinism: a rebuild on the same rows is byte-identical.
    let again = exported_card(&db, &td, &leaf).unwrap();
    assert_eq!(card.card.card_hash, again.card.card_hash);
    assert!(card.verify(), "card_hash must verify against its content");
    // Nothing is left out: the local card's hash.
    assert_eq!(
        card.card.card_hash,
        db.model_card(blut::lineage_db::LocalOnly::box_owner(), &leaf)
            .unwrap()
            .unwrap()
            .card_hash
    );

    // The run read clinical-only bytes: its model has no exported card.
    db.record_edge(&edge("job_r", 2, &h('d'), &leaf)).unwrap();
    assert!(exported_card(&db, &td, &leaf).is_none());
}

/// Two open research runs whose final metrics hold, besides `val_r`, one
/// drawn from a line marked restricted (`marked`) and one an older binary
/// wrote, naming no `restricted` column (`older`), which reads as
/// restricted.
fn marked_metrics_fixture() -> (LineageDb, tempfile::TempDir, String) {
    let (db, td, leaf) = fixture_with(false);
    db.record_run(&run("job_s", "research/dev")).unwrap();
    db.mirror_open_custody("job_s").unwrap();
    let marked = |job: &str, name: &str, value: f64| MetricRow {
        restricted: true,
        ..final_metric(job, name, value)
    };
    db.record_metrics(&[
        final_metric("job_r", "val_r", 0.87),
        marked("job_r", "marked", 0.5),
        final_metric("job_s", "val_r", 0.9),
        marked("job_s", "marked", 0.75),
    ])
    .unwrap();
    let raw = rusqlite::Connection::open(td.path().join("lineage.db")).unwrap();
    for (job, value) in [("job_r", 0.25), ("job_s", 0.125)] {
        raw.execute(
            "INSERT INTO metrics (job_id, node_idx, step, metric, value, wall_unix)
             VALUES (?1, 0, -1, 'older', ?2, NULL)",
            rusqlite::params![job, value],
        )
        .unwrap();
    }
    (db, td, leaf)
}

/// EMIT-S1: a final metric drawn from a line marked restricted, or one
/// without the mark, is on no exported card. The local card still shows
/// both.
#[test]
fn a_metric_from_a_marked_line_is_on_no_exported_card() {
    let (db, td, leaf) = marked_metrics_fixture();
    let card = exported_card(&db, &td, &leaf).unwrap();
    assert_eq!(card.card.content.metrics, vec![("val_r".to_string(), 0.87)]);
    let local = db
        .model_card(blut::lineage_db::LocalOnly::box_owner(), &leaf)
        .unwrap()
        .unwrap();
    let mut names: Vec<&str> = local
        .content
        .metrics
        .iter()
        .map(|(n, _)| n.as_str())
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["marked", "older", "val_r"]);
}

/// EMIT-S1: nor is it in an exported run diff.
#[test]
fn a_metric_from_a_marked_line_is_in_no_exported_diff() {
    let (db, td, _) = marked_metrics_fixture();
    let Found::Shown(diff) = boundary(&db, &td).diff("job_r", "job_s").unwrap() else {
        panic!("both runs are shown");
    };
    let text = blut_types::cloud::gatekeeper::to_value(&diff)
        .unwrap()
        .to_string();
    assert!(text.contains("val_r"), "{text}");
    for hidden in ["marked", "older"] {
        assert!(!text.contains(hidden), "{hidden} in {text}");
    }
}

#[test]
fn diff_reports_exactly_the_seeded_deltas() {
    let td = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(td.path().join("lineage.db")).unwrap();

    let mut a = run("run_a", "research/dev");
    a.recipe = "train".into();
    a.outcome = Some("PASS".into());
    a.config_fingerprint = Some("cfgA".into());
    let mut b = run("run_b", "research/dev");
    b.recipe = "train".into(); // SAME recipe → no recipe delta
    b.outcome = Some("FAIL".into());
    b.config_fingerprint = Some("cfgB".into());
    db.record_run(&a).unwrap();
    db.record_run(&b).unwrap();
    db.record_metrics(&[
        final_metric("run_a", "val_r", 0.8),
        final_metric("run_a", "loss", 0.1),
    ])
    .unwrap();
    db.record_metrics(&[
        final_metric("run_b", "val_r", 0.9),
        final_metric("run_b", "loss", 0.1),
    ])
    .unwrap();

    let d = db
        .run_diff(blut::lineage_db::LocalOnly::box_owner(), "run_a", "run_b")
        .unwrap();
    assert!(d.recipe.is_none(), "identical recipe ⇒ no recipe delta");
    assert_eq!(
        d.config_fingerprint,
        Some((Some("cfgA".into()), Some("cfgB".into())))
    );
    assert_eq!(
        d.gate_outcome,
        Some((Some("PASS".into()), Some("FAIL".into())))
    );
    // Only val_r differs (0.8 vs 0.9); loss is identical (0.1) so it is EXCLUDED.
    assert_eq!(
        d.metric_deltas,
        vec![("val_r".to_string(), Some(0.8), Some(0.9))]
    );
    assert!(!d.is_empty());
}

#[test]
fn tenant_is_never_downgraded_on_reingest() {
    let td = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(td.path().join("lineage.db")).unwrap();
    // Record a clinical run, then attempt to re-ingest it with NO tenant
    // (coerced to `default`) — the ADR-0061 boundary must fail closed.
    db.record_run(&run("job_c", "clinical/prod")).unwrap();
    assert!(
        db.record_run(&run("job_c", "")).is_err(),
        "a re-ingest may not relabel a run into the default tenant"
    );
    assert_eq!(
        db.get_run("job_c").unwrap().unwrap().tenant,
        "clinical/prod",
        "a re-ingest must not downgrade a set tenant to default"
    );
}

#[test]
fn generic_run_diff_refuses_cross_tenant_and_restricted_exports() {
    let td = tempfile::tempdir().unwrap();
    let db = LineageDb::open_at(td.path().join("lineage.db")).unwrap();
    db.record_run(&run("research_a", "research/dev")).unwrap();
    db.record_run(&run("research_b", "research/dev")).unwrap();
    db.record_run(&run("clinical_a", "clinical/prod")).unwrap();
    db.record_run(&run("clinical_b", "clinical/prod")).unwrap();

    assert!(
        db.run_diff(
            blut::lineage_db::LocalOnly::box_owner(),
            "research_a",
            "clinical_a"
        )
        .is_err(),
        "generic diffs may not cross tenant boundaries"
    );
    assert!(
        db.run_diff(
            blut::lineage_db::LocalOnly::box_owner(),
            "clinical_a",
            "clinical_b"
        )
        .is_err(),
        "generic diffs may not export Restricted args or input hashes"
    );
    assert!(
        db.run_diff(
            blut::lineage_db::LocalOnly::box_owner(),
            "research_a",
            "research_b"
        )
        .is_ok()
    );
}

#[test]
fn clinical_node_never_in_exported_graph() {
    let (db, td, leaf) = fixture();
    // WITH the export boundary (ADR 0061): the research run read the
    // clinical node, so its leaf is not exported at all.
    assert_eq!(boundary(&db, &td).graph(&leaf).unwrap(), Found::NotFound);
    // Without the clinical input the research chain is exported whole, and
    // its DOT is deterministic.
    let (db, td, leaf) = fixture_with(false);
    let Found::Shown(g) = boundary(&db, &td).graph(&leaf).unwrap() else {
        panic!("the research chain is exported");
    };
    assert_eq!(g.nodes.len(), 3, "the research chain src→mid→leaf");
    let Found::Shown(again) = boundary(&db, &td).graph(&leaf).unwrap() else {
        panic!("the research chain is exported");
    };
    assert_eq!(g.to_dot().unwrap(), again.to_dot().unwrap());
}

// ── The commands at the export boundary ─────────────────────────────

const CHILD_ARGS_ENV: &str = "BLUT_LINEAGE_EXPORT_TEST_CLI_ARGS";
const BEGIN: &str = "LINEAGE-EXPORT-CLI-BEGIN";
const END: &str = "LINEAGE-EXPORT-CLI-END";

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(blut::framework::Catalog::new(), args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `args` in a child process whose every store is under `root`, with
/// nothing of this process's environment but `PATH`: its exit code, what it
/// printed between the markers, and its stderr.
fn cli(root: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env_clear()
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .env("BLUT_TRAIN_DATA_DIR", root.join("data"))
        .env("BLUT_BROKER_CONFIG", root.join("absent-broker.toml"))
        .env("BLUT_SYSTEMCTL", root.join("no-systemctl"))
        .env("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"))
        .env("BLUT_NO_CONTAIN", "1")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("NO_COLOR", "1")
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("XDG_DATA_HOME", root.join("xdg-data"))
        .env("XDG_CACHE_HOME", root.join("xdg-cache"))
        .env("XDG_CONFIG_HOME", root.join("xdg-config"))
        .env("XDG_STATE_HOME", root.join("xdg-state"))
        .env("XDG_RUNTIME_DIR", root.join("xdg-runtime"))
        .current_dir(root)
        .stdin(std::process::Stdio::null());
    for inherited in ["PATH", "LLVM_PROFILE_FILE"] {
        if let Some(value) = std::env::var_os(inherited) {
            cmd.env(inherited, value);
        }
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_else(|| format!("(no markers)\n{stdout}"));
    let stderr = String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n");
    (out.status.code().unwrap_or(-1), body, stderr)
}

/// A 64-hex content hash: `prefix`, then `fill` repeated.
fn hx(prefix: &str, fill: char) -> String {
    let mut hash = prefix.to_string();
    while hash.len() < 64 {
        hash.push(fill);
    }
    hash
}

/// The artifacts of the restricted run, each sharing a prefix with an
/// exportable one: `abd` has one exportable match, `abe` two.
fn restricted_hashes() -> [String; 3] {
    [hx("abd", '1'), hx("abd", '2'), hx("abe", '2')]
}

/// A sandbox whose lineage index holds artifacts of two research runs and of
/// a clinical one, the clinical ones newest, under the prefixes `abd` and
/// `abe`.
fn sandbox() -> tempfile::TempDir {
    let sb = tempfile::tempdir().unwrap();
    for sub in ["data", "home", "tmp"] {
        std::fs::create_dir_all(sb.path().join(sub)).unwrap();
    }
    let db = LineageDb::open_at(sb.path().join("data").join("lineage.db")).unwrap();
    for (job, tenant) in [
        ("job-open", "research/dev"),
        ("job-open2", "research/dev"),
        ("job-clin", "clinical/prod"),
    ] {
        db.record_run(&run(job, tenant)).unwrap();
        db.mirror_open_custody(job).unwrap();
    }
    for (job, stage, hash, at) in [
        ("job-open", "train", hx("abd", '0'), 10),
        ("job-clin", "phi-stage", hx("abd", '1'), 20),
        ("job-clin", "phi-stage", hx("abd", '2'), 30),
        ("job-open", "train", hx("abe", '0'), 11),
        ("job-open2", "train", hx("abe", '1'), 12),
        ("job-clin", "phi-stage", hx("abe", '2'), 40),
    ] {
        // A job holds one artifact per stage: `at` is the stage's index too.
        let mut row = artifact(job, at, stage, &hash);
        row.produced_unix = Some(at);
        db.record_artifact(&row).unwrap();
        db.record_artifact_digests(&hash, &[]).unwrap();
    }
    sb
}

/// Nothing a command printed names a restricted artifact, its stage or its
/// run.
fn names_nothing_restricted(out: &str, err: &str) {
    for text in [out, err] {
        for hash in restricted_hashes() {
            assert!(!text.contains(&hash[..16]), "{hash} named:\n{text}");
        }
        for name in ["phi-stage", "job-clin"] {
            assert!(!text.contains(name), "{name} named:\n{text}");
        }
    }
}

fn json(out: &str) -> serde_json::Value {
    serde_json::from_str(out.trim()).unwrap_or_else(|e| panic!("{e}: {out}"))
}

/// `lineage trace <prefix>` counted every match in "N artifacts match" and
/// traced the newest, restricted or not. It counts and picks among the
/// exportable matches, and a prefix only restricted artifacts match reads as
/// unknown.
#[test]
fn lineage_trace_counts_and_picks_only_exportable_artifacts() {
    let sb = sandbox();
    let root = sb.path();

    let (code, out, err) = cli(root, &["blut", "lineage", "trace", "abd", "--json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert_eq!(
        json(&out)["steps"][0]["artifact"]["content_hash"],
        hx("abd", '0')
    );
    assert!(!err.contains("artifacts match"), "{err}");
    names_nothing_restricted(&out, &err);

    let (code, out, err) = cli(root, &["blut", "lineage", "trace", "abe", "--json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(err.contains("note: 2 exportable artifacts match"), "{err}");
    assert_eq!(
        json(&out)["steps"][0]["artifact"]["content_hash"],
        hx("abe", '1')
    );
    names_nothing_restricted(&out, &err);

    let (code, out, err) = cli(root, &["blut", "lineage", "trace", "abd1", "--json"]);
    assert_ne!(code, 0, "{out}\n{err}");
    assert!(err.contains("no exportable artifact matches"), "{err}");
    names_nothing_restricted(&out, &err);
}

/// `lineage graph <prefix>` resolves among exportable artifacts only: one
/// exportable match is the graph's root, and an ambiguous prefix lists only
/// exportable matches.
#[test]
fn lineage_graph_resolves_a_prefix_among_exportable_artifacts() {
    let sb = sandbox();
    let root = sb.path();

    let (code, out, err) = cli(root, &["blut", "lineage", "graph", "abd", "--json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    let graph = json(&out);
    assert_eq!(graph["root"], hx("abd", '0'));
    assert_eq!(graph["nodes"].as_array().map(Vec::len), Some(1), "{graph}");
    names_nothing_restricted(&out, &err);

    let (code, out, err) = cli(root, &["blut", "lineage", "graph", "abe", "--json"]);
    assert_ne!(code, 0, "{out}\n{err}");
    assert!(err.contains("2 exportable artifacts match"), "{err}");
    names_nothing_restricted(&out, &err);
}

/// `lineage card <prefix>` resolves as `graph` does.
#[test]
fn lineage_card_resolves_a_prefix_among_exportable_artifacts() {
    let sb = sandbox();
    let root = sb.path();

    let (code, out, err) = cli(root, &["blut", "lineage", "card", "abd", "--json"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert_eq!(json(&out)["model_hash"], hx("abd", '0'), "{out}");
    names_nothing_restricted(&out, &err);

    let (code, out, err) = cli(root, &["blut", "lineage", "card", "abe", "--json"]);
    assert_ne!(code, 0, "{out}\n{err}");
    assert!(err.contains("2 exportable artifacts match"), "{err}");
    names_nothing_restricted(&out, &err);
}

/// `dataset catalog search --cloud` leaves out every entry whose bytes the
/// export withholds (pinned into a clinical tenant, or produced by a
/// clinical run) and, of the entries it lists, every consumer the export
/// withholds. The local view lists all of them, so the seeds are real.
#[test]
fn catalog_search_cloud_lists_only_what_an_export_shows() {
    let sb = sandbox();
    let root = sb.path();
    let data = root.join("data");
    // Content ids, and the SHA-256 of each one's file (the hash bridge): the
    // registry names the files, lineage the content ids.
    let (tuh_cid, mixed_cid) = (hx("ca", '0'), hx("cb", '0'));
    let (tuh, mixed) = (hx("fa", '0'), hx("fb", '0'));
    let (open_out, clin_out) = (hx("0be", '0'), hx("c11", '0'));
    {
        let db = LineageDb::open_at(data.join("lineage.db")).unwrap();
        db.record_artifact(&artifact("job-open", 50, "ingest", &tuh_cid))
            .unwrap();
        db.record_edge(&edge("job-open", 1, &tuh_cid, &open_out))
            .unwrap();
        db.record_edge(&edge("job-clin", 1, &tuh_cid, &clin_out))
            .unwrap();
        db.record_artifact(&artifact("job-open", 51, "ingest", &mixed_cid))
            .unwrap();
        db.record_artifact(&artifact("job-clin", 52, "phi-stage", &mixed_cid))
            .unwrap();
        for (cid, file) in [(&tuh_cid, &tuh), (&mixed_cid, &mixed)] {
            db.record_artifact_digests(cid, &[blut::lineage_db::FileDigestRow::new("f", file)])
                .unwrap();
        }
        for out in [&open_out, &clin_out] {
            db.record_artifact_digests(out, &[]).unwrap();
        }
    }
    let registry = blut::datasets_db::open_at(&data.join("conversations.db")).unwrap();
    let eeg = serde_json::json!({ "modality": "eeg", "fs": 256 }).to_string();
    let record =
        |name: &str, sha256: &str, source: std::path::PathBuf| blut::datasets_db::DatasetRecord {
            id: name.to_string(),
            name: name.to_string(),
            kind: "jsonl".into(),
            source_path: source,
            sha256: sha256.to_string(),
            n_examples: 1,
            n_tokens: None,
            // Registered after the runs produced its bytes: a clinical run's
            // artifact holding them withholds it (docs/EXPORT_BOUNDARY.md
            // §6.4; one produced later only copied them).
            created_at: 2_000,
            metadata: Some(eeg.clone()),
        };
    let file = root.join("pinned.jsonl");
    std::fs::write(&file, "{\"x\":1}\n").unwrap();
    let pinned = blut::datasets_db::compute_file_sha256(&file).unwrap();
    for rec in [
        record("tuh@v3", &tuh, root.join("x")),
        record("mixed@v1", &mixed, root.join("x")),
        record("pinned", &pinned, file),
    ] {
        blut::datasets_db::add(&registry, &rec).unwrap();
    }
    let clinical = blut::tenant::Tenant::parse("clinical/prod").unwrap();
    blut::dataset_registry::pin(&registry, "pinned", "dataset://pinned@v1", &clinical, 1).unwrap();
    drop(registry);
    let names = |hits: &serde_json::Value| -> Vec<String> {
        let mut names: Vec<String> = hits["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|hit| hit["name"].as_str().unwrap().to_string())
            .collect();
        names.sort();
        names
    };

    let search = [
        "blut",
        "dataset",
        "catalog",
        "search",
        "modality:eeg",
        "--json",
    ];
    let (code, out, err) = cli(root, &search);
    assert_eq!(code, 0, "{out}\n{err}");
    let local = json(&out);
    assert_eq!(names(&local), ["mixed", "pinned", "tuh"], "{local}");
    assert!(out.contains(&clin_out), "{local}");

    let (code, out, err) = cli(root, &[&search[..], &["--cloud"][..]].concat());
    assert_eq!(code, 0, "{out}\n{err}");
    let cloud = json(&out);
    assert_eq!(names(&cloud), ["tuh"], "{cloud}");
    let hit = &cloud["hits"][0];
    assert_eq!(hit["consumers"], serde_json::json!([open_out]), "{cloud}");
    assert_eq!(hit["produced_by"], "ingest", "{cloud}");
    // Every field of the entry leaves, `clinical: false` included (G16): it
    // reads back as the local type.
    assert_eq!(hit["clinical"], false, "{cloud}");
    let entry: blut::catalog::CatalogEntry = serde_json::from_value(hit.clone()).unwrap();
    assert_eq!(entry.name, "tuh");
    for hidden in [
        clin_out.as_str(),
        pinned.as_str(),
        mixed.as_str(),
        mixed_cid.as_str(),
        "phi-stage",
    ] {
        assert!(!out.contains(hidden), "{hidden} in a cloud view: {out}");
        assert!(!err.contains(hidden), "{hidden} in a cloud view: {err}");
    }
}
