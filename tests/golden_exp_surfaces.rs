// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package GOLD (BLUT 0.4): goldens for the surfaces 0.4 promises to leave
//! unchanged, recorded from the 0.3 tree, so every later claim of "unchanged"
//! is checked in CI.
//!
//! * the run-ledger wire (`serialize(deserialize(line))` over every record kind),
//! * `blut exp ledger compare --json`,
//! * the model card (`CardContent` bytes and `content_hash()`),
//! * `blut model resolve` / `history` text,
//! * the on-disk registry and lineage stores, as INPUT fixtures that the
//!   current code must open, read back and only ever extend.
//!
//! The CLI is driven through `blut::cli::run_from` in a CHILD process (this
//! test binary re-executed on the ignored `cli_child` test) because the
//! commands print with `println!`, which an in-process test cannot capture.
//! The child's environment is built from scratch: HOME, XDG_*,
//! LAMU_TRAIN_DATA_DIR, LAMU_TRAIN_JOBS_DIR and BLUT_REGISTRY_DB all point
//! into a temp dir, so nothing of the host is read or written.
//!
//! The store fixtures are never regenerated and compared: both stores migrate
//! on every open, so any additive change would fail such a test. See
//! `tests/fixtures/stores/README.md`.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use blut::framework::cookbook::Catalog;
use blut::lineage_db::{ArtifactRow, EdgeRow, LineageDb, MetricRow, RunRow};
use blut::lineage_report::CardContent;
use blut::run_ledger::Record;
use rusqlite::Connection;

const ARGS_ENV: &str = "BLUT_GOLD_ARGS";
const BEGIN: &str = "<<<BLUT-GOLD-BEGIN>>>";
const END: &str = "<<<BLUT-GOLD-END>>>";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel))
        .unwrap_or_else(|e| panic!("read {rel}: {e}"))
        .replace("\r\n", "\n")
}

/// The CLI child: runs `blut <args>` and prints its stdout between sentinels.
#[test]
#[ignore = "child-process entry for the golden_exp_surfaces tests"]
fn cli_child() {
    let Ok(args) = std::env::var(ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).expect("args json");
    let argv: Vec<String> = std::iter::once("blut".to_string()).chain(args).collect();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(Catalog::new(), argv));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// A hermetic state root: every directory the CLI could touch is inside it.
struct Sandbox {
    dir: tempfile::TempDir,
}

impl Sandbox {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().expect("tempdir"),
        }
    }
    fn path(&self) -> &Path {
        self.dir.path()
    }
    fn data_dir(&self) -> PathBuf {
        self.path().join("data")
    }
    fn registry_db(&self) -> PathBuf {
        self.path().join("registry.db")
    }
    fn ledger_path(&self) -> PathBuf {
        self.data_dir().join("run-ledger.jsonl")
    }

    /// `blut <args>`; returns its stdout. Panics on a non-zero exit.
    fn blut(&self, args: &[&str]) -> String {
        let p = self.path();
        for d in [
            "home",
            "data",
            "jobs",
            "xdg-data",
            "xdg-config",
            "xdg-cache",
            "xdg-state",
        ] {
            std::fs::create_dir_all(p.join(d)).unwrap();
        }
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "cli_child",
                "--ignored",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", p.join("home"))
            .env("XDG_DATA_HOME", p.join("xdg-data"))
            .env("XDG_CONFIG_HOME", p.join("xdg-config"))
            .env("XDG_CACHE_HOME", p.join("xdg-cache"))
            .env("XDG_STATE_HOME", p.join("xdg-state"))
            .env("LAMU_TRAIN_DATA_DIR", p.join("data"))
            .env("LAMU_TRAIN_JOBS_DIR", p.join("jobs"))
            .env("BLUT_REGISTRY_DB", self.registry_db())
            .env(ARGS_ENV, serde_json::to_string(args).unwrap())
            .output()
            .expect("spawn child");
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        assert!(
            out.status.success(),
            "blut {args:?} failed: {}\nstdout:\n{stdout}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (_, rest) = stdout
            .split_once(&format!("{BEGIN}\n"))
            .expect("begin sentinel");
        let (body, _) = rest.split_once(&format!("{END}\n")).expect("end sentinel");
        body.to_string()
    }
}

/// `actual` equals `golden` (the comparator the positive tests and the
/// negative tests share).
fn text_matches(golden: &str, actual: &str) -> bool {
    golden.replace("\r\n", "\n") == actual
}

fn assert_golden(name: &str, actual: &str) {
    let golden = read(&format!("tests/goldens/{name}"));
    assert!(
        text_matches(&golden, actual),
        "golden {name} differs; fix the change, or update tests/goldens/{name} only if the \
         change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

// ── 2. run-ledger wire ──────────────────────────────────────────────

/// Re-serialized lines of `fixture`, each through `Record`.
fn roundtrip_lines(fixture: &str) -> Vec<String> {
    fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let record: Record =
                serde_json::from_str(line).unwrap_or_else(|e| panic!("parse {line}: {e}"));
            serde_json::to_string(&record).unwrap()
        })
        .collect()
}

/// Line numbers (1-based) where `actual` and `golden` differ; a length
/// difference counts as a mismatch at the first missing line.
fn ledger_mismatches(actual: &[String], golden: &str) -> Vec<usize> {
    let golden: Vec<&str> = golden.lines().collect();
    let n = actual.len().max(golden.len());
    (0..n)
        .filter(|&i| actual.get(i).map(String::as_str) != golden.get(i).copied())
        .map(|i| i + 1)
        .collect()
}

#[test]
fn run_ledger_wire_is_unchanged() {
    let fixture = read("tests/fixtures/run-ledger-v03-all-kinds.jsonl");
    let trainer = read("tests/fixtures/trainer-run-ledger.jsonl");
    assert!(
        fixture.ends_with(&trainer),
        "the fixture must end with every line of trainer-run-ledger.jsonl"
    );
    let lines = roundtrip_lines(&fixture);
    let kinds: Vec<&str> = ["run_started", "run_ended", "promoted", "cleared"].into();
    for (i, kind) in kinds.iter().enumerate() {
        assert!(
            fixture
                .lines()
                .nth(i)
                .unwrap()
                .contains(&format!("\"kind\":\"{kind}\""))
        );
    }
    assert_eq!(lines.len(), 4 + trainer.lines().count());
    let golden = read("tests/goldens/run_ledger_v1.jsonl");
    let bad = ledger_mismatches(&lines, &golden);
    assert!(
        bad.is_empty(),
        "run-ledger lines differ from the golden: {bad:?}"
    );
}

#[test]
fn run_ledger_comparator_rejects_a_field_serialized_without_skip() {
    let fixture = read("tests/fixtures/run-ledger-v03-all-kinds.jsonl");
    let golden = read("tests/goldens/run_ledger_v1.jsonl");
    let mut lines = roundtrip_lines(&fixture);
    // The drift: an Option field that lost its `skip_serializing_if`.
    let first = lines[0].replacen(
        "\"identity\":{",
        "\"identity\":{\"attestation_ref\":null,",
        1,
    );
    assert_ne!(first, lines[0]);
    lines[0] = first;
    assert_eq!(ledger_mismatches(&lines, &golden), vec![1]);
}

// ── 3. `ledger compare --json` ──────────────────────────────────────

fn compare_ledger() -> String {
    let mut out = String::new();
    // Two arms, three finite seeds each. Values are exact binary fractions so
    // the arithmetic is stable across platforms.
    let arms = [
        ("cfg-base", [0.5, 0.625, 0.75]),
        ("cfg-cand", [0.875, 1.0, 1.125]),
    ];
    for (arm, values) in arms {
        for (seed, value) in values.iter().enumerate() {
            let uid = format!("{arm}-s{seed}");
            let started = serde_json::json!({
                "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": uid,
                "recipe": "toy", "intent": "campaign", "started_unix": 1_700_000_000 + seed,
                "tenant": "toy", "experiment": "E-GOLD", "seed": seed,
                "identity": {"blut_job_id": uid, "config_fingerprint": arm},
            });
            let ended = serde_json::json!({
                "kind": "run_ended", "schema": "blut.run-ledger/v1", "run_uid": uid,
                "ended_unix": 1_700_000_100 + seed, "duration_secs": 100, "outcome": "completed",
                "tier": "recorded", "identity": {"blut_job_id": uid},
                "metrics": {"best_val_r": value},
            });
            out.push_str(&format!("{started}\n{ended}\n"));
        }
    }
    out
}

#[test]
fn ledger_compare_json_is_unchanged() {
    let sb = Sandbox::new();
    std::fs::create_dir_all(sb.data_dir()).unwrap();
    std::fs::write(sb.ledger_path(), compare_ledger()).unwrap();
    let out = sb.blut(&[
        "exp",
        "ledger",
        "compare",
        "E-GOLD",
        "cfg-base",
        "cfg-cand",
        "--metric",
        "best_val_r",
        "--json",
    ]);
    assert_golden("ledger_compare_v1.json", &out);
}

#[test]
fn compare_comparator_rejects_a_changed_value() {
    let golden = read("tests/goldens/ledger_compare_v1.json");
    let drifted = golden.replacen("\"baseline_n\": 3", "\"baseline_n\": 4", 1);
    assert_ne!(drifted, golden);
    assert!(!text_matches(&golden, &drifted));
}

// ── 4. model card ───────────────────────────────────────────────────

fn card_all_set() -> CardContent {
    serde_json::from_value(serde_json::json!({
        "model_hash": "a".repeat(64),
        "job_id": "job-1",
        "recipe": "toy_recipe",
        "config_fingerprint": "cfg-aaaa",
        "gate_outcome": "pass",
        "data_sources": ["b".repeat(64), "c".repeat(64)],
        "metrics": [["best_val_r", 0.5], ["loss", 1.25]],
    }))
    .expect("card, all fields set")
}

fn card_all_none() -> CardContent {
    serde_json::from_value(serde_json::json!({
        "model_hash": "d".repeat(64),
        "job_id": null, "recipe": null, "config_fingerprint": null, "gate_outcome": null,
        "data_sources": [], "metrics": [],
    }))
    .expect("card, all optional fields None")
}

/// The golden's text for the two cards: bytes and hash of each.
fn card_report(set: &CardContent, none: &CardContent) -> String {
    let mut out = String::new();
    for (name, card) in [("all_set", set), ("all_none", none)] {
        out.push_str(&format!(
            "{name}\n{}\n{}\n",
            String::from_utf8(serde_json::to_vec(card).unwrap()).unwrap(),
            card.content_hash()
        ));
    }
    out
}

#[test]
fn model_card_bytes_and_hash_are_unchanged() {
    assert_golden(
        "model_card_v1.json",
        &card_report(&card_all_set(), &card_all_none()),
    );
}

#[test]
fn card_comparator_rejects_a_field_added_without_skip() {
    let golden = read("tests/goldens/model_card_v1.json");
    // The drift: a new `Option` field serialized as null in every card.
    let mut set = serde_json::to_value(card_all_set()).unwrap();
    set["new_field"] = serde_json::Value::Null;
    let mut none = serde_json::to_value(card_all_none()).unwrap();
    none["new_field"] = serde_json::Value::Null;
    let drifted = format!(
        "all_set\n{}\n{}\nall_none\n{}\n{}\n",
        set,
        card_all_set().content_hash(),
        none,
        card_all_none().content_hash()
    );
    assert!(!text_matches(&golden, &drifted));
}

// ── 5. model registry text ──────────────────────────────────────────

const H1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const H2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

/// Register 2 hashes, promote @candidate twice, roll back once. Returns the
/// `resolve` and `history` output with the history timestamps masked.
fn model_flow(sb: &Sandbox) -> String {
    sb.blut(&[
        "model",
        "register",
        H1,
        "gold-model",
        "--source",
        "gold one",
    ]);
    sb.blut(&[
        "model",
        "register",
        H2,
        "gold-model",
        "--source",
        "gold two",
    ]);
    let ptr = "model://gold-model@candidate";
    sb.blut(&["model", "promote", H1, ptr]);
    sb.blut(&["model", "promote", H2, ptr]);
    sb.blut(&["model", "rollback", ptr]);
    let resolve = sb.blut(&["model", "resolve", ptr]);
    let history = sb.blut(&["model", "history", ptr]);
    format!(
        "$ model resolve\n{resolve}$ model history\n{}",
        mask_history_times(&history)
    )
}

/// `<time>  <hash>  <kind>` -> `<TIME>  <hash>  <kind>`: the only clock reading.
fn mask_history_times(history: &str) -> String {
    history
        .lines()
        .map(|l| match l.split_once("  ") {
            Some((_, rest)) => format!("<TIME>  {rest}\n"),
            None => format!("{l}\n"),
        })
        .collect()
}

#[test]
fn model_resolve_and_history_text_is_unchanged() {
    let sb = Sandbox::new();
    assert_golden("model_resolve_history_v1.txt", &model_flow(&sb));
}

// ── 6. store fixtures ───────────────────────────────────────────────

/// A deterministic SQL dump: `PRAGMA user_version`, every table's CREATE, then
/// the remaining schema objects (indexes, views, triggers) in name order, then
/// each table's rows as INSERTs by rowid.
fn dump(conn: &Connection) -> String {
    let user_version: i64 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    let mut out = format!("PRAGMA user_version={user_version};\n");
    let mut stmt = conn
        .prepare(
            "SELECT type, name, sql FROM sqlite_master \
             WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' \
             ORDER BY (type != 'table'), name",
        )
        .unwrap();
    let objects: Vec<(String, String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    for (_, _, sql) in &objects {
        out.push_str(sql);
        out.push_str(";\n");
    }
    for (kind, table, _) in &objects {
        if kind != "table" {
            continue;
        }
        let cols = columns(conn, table);
        let quoted = cols
            .iter()
            .map(|c| format!("quote(\"{}\")", c.name))
            .collect::<Vec<_>>()
            .join("||','||");
        let sql = format!("SELECT {quoted} FROM \"{table}\" ORDER BY rowid");
        let mut q = conn.prepare(&sql).unwrap();
        let rows: Vec<String> = q
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        for values in rows {
            out.push_str(&format!("INSERT INTO \"{table}\" VALUES({values});\n"));
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Column {
    name: String,
    decl_type: String,
    notnull: bool,
}

fn columns(conn: &Connection, table: &str) -> Vec<Column> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info(\"{table}\")"))
        .unwrap();
    stmt.query_map([], |r| {
        Ok(Column {
            name: r.get(1)?,
            decl_type: r.get(2)?,
            notnull: r.get::<_, i64>(3)? != 0,
        })
    })
    .unwrap()
    .map(Result::unwrap)
    .collect()
}

/// table -> columns, for every user table.
fn schema(conn: &Connection) -> BTreeMap<String, Vec<Column>> {
    let mut stmt = conn
        .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        .unwrap();
    let names: Vec<String> = stmt
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    names
        .into_iter()
        .map(|n| (columns(conn, &n), n))
        .map(|(c, n)| (n, c))
        .collect()
}

/// Every row of `table`, restricted to `cols`, as quoted-literal text, by rowid.
fn rows_on(conn: &Connection, table: &str, cols: &[Column]) -> Vec<String> {
    let quoted = cols
        .iter()
        .map(|c| format!("quote(\"{}\")", c.name))
        .collect::<Vec<_>>()
        .join("||','||");
    let mut q = conn
        .prepare(&format!("SELECT {quoted} FROM \"{table}\" ORDER BY rowid"))
        .unwrap();
    q.query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// What `after` lost relative to `before`: a table, a column, or a column's
/// declared type or nullability. New tables and new columns are fine.
fn additive_violations(
    before: &BTreeMap<String, Vec<Column>>,
    after: &BTreeMap<String, Vec<Column>>,
) -> Vec<String> {
    let mut bad = Vec::new();
    for (table, cols) in before {
        let Some(now) = after.get(table) else {
            bad.push(format!("table {table} is gone"));
            continue;
        };
        for col in cols {
            match now.iter().find(|c| c.name == col.name) {
                None => bad.push(format!("{table}.{} is gone", col.name)),
                Some(c) if c.decl_type != col.decl_type => bad.push(format!(
                    "{table}.{} type {} -> {}",
                    col.name, col.decl_type, c.decl_type
                )),
                Some(c) if c.notnull != col.notnull => {
                    bad.push(format!("{table}.{} nullability changed", col.name))
                }
                Some(_) => {}
            }
        }
    }
    bad
}

fn load_dump(dir: &Path, sql: &str) -> PathBuf {
    let path = dir.join("store.db");
    let conn = Connection::open(&path).unwrap();
    conn.execute_batch(sql)
        .expect("the dump loads into a fresh file");
    path
}

fn user_version(conn: &Connection) -> i64 {
    conn.query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap()
}

/// The three guarantees for one store: open succeeds with the same
/// user_version, every original row reads back, and the schema only grew.
fn check_store_fixture(rel: &str, open: impl FnOnce(&Path)) {
    let sql = read(rel);
    let td = tempfile::tempdir().unwrap();
    let path = load_dump(td.path(), &sql);

    let conn = Connection::open(&path).unwrap();
    let before = schema(&conn);
    assert!(!before.is_empty(), "{rel}: the dump holds no tables");
    let version_before = user_version(&conn);
    let rows_before: BTreeMap<String, Vec<String>> = before
        .iter()
        .map(|(t, cols)| (t.clone(), rows_on(&conn, t, cols)))
        .collect();
    assert!(
        rows_before.values().any(|r| !r.is_empty()),
        "{rel}: the dump holds no rows"
    );
    drop(conn);

    open(&path); // (a) the current code opens it (and migrates it)

    let conn = Connection::open(&path).unwrap();
    assert_eq!(
        user_version(&conn),
        version_before,
        "{rel}: user_version changed"
    ); // (a)
    for (table, cols) in &before {
        assert_eq!(
            &rows_on(&conn, table, cols),
            &rows_before[table],
            "{rel}: rows of {table} changed on the original columns"
        ); // (b)
    }
    let bad = additive_violations(&before, &schema(&conn));
    assert!(bad.is_empty(), "{rel}: the schema is not additive: {bad:?}"); // (c)
}

#[test]
fn registry_v03_fixture_opens_and_reads_back() {
    check_store_fixture("tests/fixtures/stores/registry_v03.sql", |p| {
        blut::model_registry::open_at(p).expect("model_registry::open_at");
    });
}

#[test]
fn lineage_v5_fixture_opens_and_reads_back() {
    check_store_fixture("tests/fixtures/stores/lineage_v5.sql", |p| {
        LineageDb::open_at(p).expect("LineageDb::open_at");
    });
}

#[test]
fn additive_check_accepts_a_new_table_and_a_new_nullable_column() {
    let sql = read("tests/fixtures/stores/registry_v03.sql");
    let td = tempfile::tempdir().unwrap();
    let path = load_dump(td.path(), &sql);
    let conn = Connection::open(&path).unwrap();
    let before = schema(&conn);
    let table = before.keys().next().unwrap().clone();
    conn.execute_batch(&format!(
        "ALTER TABLE \"{table}\" ADD COLUMN gold_extra TEXT; \
         CREATE TABLE gold_new_table (id INTEGER PRIMARY KEY, note TEXT);"
    ))
    .unwrap();
    let after = schema(&conn);
    assert!(after.contains_key("gold_new_table"));
    assert!(after[&table].iter().any(|c| c.name == "gold_extra"));
    assert_eq!(additive_violations(&before, &after), Vec::<String>::new());
}

#[test]
fn additive_check_rejects_a_dropped_column() {
    let sql = read("tests/fixtures/stores/registry_v03.sql");
    let td = tempfile::tempdir().unwrap();
    let path = load_dump(td.path(), &sql);
    let conn = Connection::open(&path).unwrap();
    let before = schema(&conn);
    // A plain column: not a key, not indexed, so DROP COLUMN is allowed.
    conn.execute_batch("ALTER TABLE model_pointer_history DROP COLUMN kind;")
        .expect("drop a column in the scratch copy");
    let bad = additive_violations(&before, &schema(&conn));
    assert!(
        bad.iter()
            .any(|b| b.contains("model_pointer_history.kind is gone")),
        "{bad:?}"
    );
}

#[test]
fn additive_check_rejects_a_changed_type_and_a_dropped_table() {
    let a = Column {
        name: "x".into(),
        decl_type: "TEXT".into(),
        notnull: false,
    };
    let before = BTreeMap::from([
        ("t".to_string(), vec![a.clone()]),
        ("u".to_string(), vec![a.clone()]),
    ]);
    let after = BTreeMap::from([(
        "t".to_string(),
        vec![Column {
            decl_type: "INTEGER".into(),
            ..a
        }],
    )]);
    let bad = additive_violations(&before, &after);
    assert_eq!(bad.len(), 2, "{bad:?}");
}

// ── generators (run by hand, never in CI) ───────────────────────────

/// Writes `registry_v03.sql` and `lineage_v5.sql` into `$BLUT_GOLD_OUT`.
/// Command and commit: `tests/fixtures/stores/README.md`.
#[test]
#[ignore = "fixture generator; see tests/fixtures/stores/README.md"]
fn generate_store_fixtures() {
    let out = PathBuf::from(std::env::var("BLUT_GOLD_OUT").expect("BLUT_GOLD_OUT"));
    let sb = Sandbox::new();
    model_flow(&sb);
    let conn = Connection::open(sb.registry_db()).unwrap();
    std::fs::write(out.join("registry_v03.sql"), dump(&conn)).unwrap();

    let td = tempfile::tempdir().unwrap();
    let path = td.path().join("lineage.db");
    let db = LineageDb::open_at(&path).unwrap();
    let (src, leaf) = ("a".repeat(64), "b".repeat(64));
    db.record_run(&RunRow {
        job_id: "gold-job".into(),
        recipe: "toy_recipe".into(),
        config_fingerprint: Some("cfg-aaaa".into()),
        git_sha: Some("abc1234".into()),
        started_unix: Some(1_700_000_000),
        ended_unix: Some(1_700_000_100),
        outcome: Some("completed".into()),
        host: Some("gold-host".into()),
        tenant: "toy".into(),
        experiment: Some("E-GOLD".into()),
        args_json: Some("{\"epochs\":1}".into()),
        ..Default::default()
    })
    .unwrap();
    for (idx, stage, hash) in [(0, "gen", &src), (1, "train", &leaf)] {
        db.record_artifact(&ArtifactRow {
            job_id: "gold-job".into(),
            stage_idx: idx,
            stage_name: stage.into(),
            content_hash: hash.clone(),
            kind: "eeg".into(),
            schema_ver: 1,
            sidecar_path: None,
            produced_unix: Some(1_700_000_000 + idx),
        })
        .unwrap();
    }
    db.record_edge(&EdgeRow {
        job_id: "gold-job".into(),
        to_idx: 1,
        input_hash: src,
        output_hash: leaf,
    })
    .unwrap();
    db.record_metrics(&[MetricRow {
        job_id: "gold-job".into(),
        node_idx: 1,
        step: 1,
        metric: "loss".into(),
        value: 1.25,
        wall_unix: Some(1_700_000_050),
        restricted: false,
    }])
    .unwrap();
    drop(db);
    let conn = Connection::open(&path).unwrap();
    std::fs::write(out.join("lineage_v5.sql"), dump(&conn)).unwrap();
}

/// Writes the three computed goldens into `$BLUT_GOLD_OUT` (hand-run).
#[test]
#[ignore = "golden generator; see tests/fixtures/stores/README.md"]
fn generate_goldens() {
    let out = PathBuf::from(std::env::var("BLUT_GOLD_OUT").expect("BLUT_GOLD_OUT"));
    let fixture = read("tests/fixtures/run-ledger-v03-all-kinds.jsonl");
    let lines: String = roundtrip_lines(&fixture)
        .iter()
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(out.join("run_ledger_v1.jsonl"), lines).unwrap();
    std::fs::write(
        out.join("model_card_v1.json"),
        card_report(&card_all_set(), &card_all_none()),
    )
    .unwrap();
    let sb = Sandbox::new();
    std::fs::create_dir_all(sb.data_dir()).unwrap();
    std::fs::write(sb.ledger_path(), compare_ledger()).unwrap();
    std::fs::write(
        out.join("ledger_compare_v1.json"),
        sb.blut(&[
            "exp",
            "ledger",
            "compare",
            "E-GOLD",
            "cfg-base",
            "cfg-cand",
            "--metric",
            "best_val_r",
            "--json",
        ]),
    )
    .unwrap();
    let sb = Sandbox::new();
    std::fs::write(out.join("model_resolve_history_v1.txt"), model_flow(&sb)).unwrap();
}
