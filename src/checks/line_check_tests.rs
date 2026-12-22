// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

//! `check_jsonl`'s line checks (`schema`, `required_fields`,
//! `max_reported`), one test per breach kind, plus the guarantees the
//! row-count-only stage already gave: pass-through byte identity, warn,
//! and unchanged behaviour when no line check is asked for.
use super::*;
use crate::framework::stage::StageDyn;
use std::sync::Arc;

fn write(dir: &Path, body: &[u8]) -> JsonlArtifact {
    let path = dir.join("rows.jsonl");
    std::fs::write(&path, body).unwrap();
    JsonlArtifact::from_file(&path).unwrap()
}

fn args(v: serde_json::Value) -> CheckJsonlLinesArgs {
    serde_json::from_value(v).expect("test args decode")
}

/// Run `check_jsonl` over `body` and return the block failure it raised.
async fn block_failure(body: &[u8], a: serde_json::Value) -> StageFailure {
    let tmp = tempfile::tempdir().unwrap();
    let art = write(tmp.path(), body);
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let err = CheckJsonlLines.run(&ctx, art, &args(a)).await.unwrap_err();
    let StageError::Backend(e) = &err else {
        panic!("expected a Backend failure, got {err:?}");
    };
    StageFailure::try_extract(e)
        .unwrap_or_else(|| panic!("expected a checks StageFailure, got {e:#}"))
        .clone()
}

/// Run `check_jsonl` over `body`, which must pass; return the input
/// handle, the output handle and the breach events emitted.
async fn passes(
    body: &[u8],
    a: serde_json::Value,
) -> (JsonlArtifact, JsonlArtifact, Vec<StageEvent>) {
    let tmp = tempfile::tempdir().unwrap();
    let art = write(tmp.path(), body);
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let mut rx = ctx.status_tx.subscribe();
    let out = CheckJsonlLines
        .run(&ctx, art.clone(), &args(a))
        .await
        .expect("check passes");
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    (art, out, events)
}

fn ctx_value<'a>(f: &'a StageFailure, key: &str) -> Option<&'a str> {
    f.context
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

#[tokio::test]
async fn missing_required_field_blocks_naming_line_and_field() {
    let body = b"{\"id\":1,\"text\":\"a\"}\n{\"id\":2}\n{\"id\":3,\"text\":\"c\"}\n";
    let f = block_failure(
        body,
        serde_json::json!({ "required_fields": ["id", "text"] }),
    )
    .await;
    assert_eq!(f.domain, "checks");
    assert_eq!(f.code, "DATA_QUALITY_MISSING_FIELD");
    assert_eq!(f.severity, Severity::Major);
    assert_eq!(ctx_value(&f, "line"), Some("2"));
    assert_eq!(ctx_value(&f, "field"), Some("text"));
    assert_eq!(ctx_value(&f, "rows"), Some("3"));
    assert_eq!(ctx_value(&f, "breached_rows"), Some("1"));
    assert_eq!(f.message, "1 of 3 rows: line 2 field \"text\": missing");
}

#[tokio::test]
async fn null_required_field_is_missing_unless_the_schema_allows_null() {
    let body = b"{\"id\":1,\"label\":null}\n";
    let f = block_failure(body, serde_json::json!({ "required_fields": ["label"] })).await;
    assert_eq!(f.code, "DATA_QUALITY_MISSING_FIELD");
    assert_eq!(f.message, "1 of 1 rows: line 1 field \"label\": null");

    // The schema says null is fine for `label`: present-but-null passes.
    let nullable = serde_json::json!({
        "required_fields": ["label"],
        "schema": { "label": { "type": "string", "nullable": true } },
    });
    passes(body, nullable).await;
    // So does a field whose type is `null`.
    passes(
        body,
        serde_json::json!({ "required_fields": ["label"], "schema": { "label": "null" } }),
    )
    .await;
}

#[tokio::test]
async fn wrong_type_is_a_schema_breach_naming_line_field_and_types() {
    let body = b"{\"id\":1,\"score\":0.5}\n{\"id\":\"2\",\"score\":0.25}\n";
    let schema = serde_json::json!({ "schema": { "id": "integer", "score": "number" } });
    let f = block_failure(body, schema).await;
    assert_eq!(f.code, "DATA_QUALITY_SCHEMA");
    assert_eq!(ctx_value(&f, "line"), Some("2"));
    assert_eq!(ctx_value(&f, "field"), Some("id"));
    assert_eq!(
        f.message,
        "1 of 2 rows: line 2 field \"id\": expected integer, got string"
    );
}

#[tokio::test]
async fn a_null_schema_field_is_a_type_breach_unless_nullable() {
    let body = b"{\"id\":null}\n";
    let f = block_failure(body, serde_json::json!({ "schema": { "id": "integer" } })).await;
    assert_eq!(f.code, "DATA_QUALITY_SCHEMA");
    assert_eq!(
        f.message,
        "1 of 1 rows: line 1 field \"id\": expected integer, got null"
    );
    passes(
        body,
        serde_json::json!({ "schema": { "id": { "type": "integer", "nullable": true } } }),
    )
    .await;
}

#[tokio::test]
async fn an_absent_schema_field_is_missing_unless_optional() {
    let body = b"{\"id\":1}\n";
    let f = block_failure(body, serde_json::json!({ "schema": { "tag": "string" } })).await;
    assert_eq!(f.code, "DATA_QUALITY_MISSING_FIELD");
    assert_eq!(f.message, "1 of 1 rows: line 1 field \"tag\": missing");
    passes(
        body,
        serde_json::json!({ "schema": { "tag": { "type": "string", "optional": true } } }),
    )
    .await;
    // `required_fields` still requires a field the schema calls optional.
    let both = serde_json::json!({
        "required_fields": ["tag"],
        "schema": { "tag": { "type": "string", "optional": true } },
    });
    assert_eq!(
        block_failure(body, both).await.code,
        "DATA_QUALITY_MISSING_FIELD"
    );
}

#[tokio::test]
async fn invalid_json_line_blocks_naming_the_line() {
    let body = b"{\"id\":1}\n{\"id\":2,\n{\"id\":3}\n";
    let f = block_failure(body, serde_json::json!({ "schema": {} })).await;
    assert_eq!(f.code, "DATA_QUALITY_INVALID_JSON");
    assert_eq!(ctx_value(&f, "line"), Some("2"));
    assert_eq!(
        ctx_value(&f, "field"),
        None,
        "a parse failure names no field"
    );
    assert!(
        f.message
            .starts_with("1 of 3 rows: line 2: not valid JSON: "),
        "{}",
        f.message
    );
    // `required_fields` alone also parses every row.
    let f = block_failure(body, serde_json::json!({ "required_fields": ["id"] })).await;
    assert_eq!(f.code, "DATA_QUALITY_INVALID_JSON");
}

#[tokio::test]
async fn a_line_that_is_not_utf8_is_invalid_json_under_line_checks() {
    let body = b"{\"id\":1}\n{\"id\":\"\xff\"}\n";
    let f = block_failure(body, serde_json::json!({ "required_fields": ["id"] })).await;
    assert_eq!(f.code, "DATA_QUALITY_INVALID_JSON");
    assert_eq!(f.message, "1 of 2 rows: line 2: not valid UTF-8");
}

#[tokio::test]
async fn trailing_content_after_a_row_is_invalid_json() {
    let f = block_failure(
        b"{\"id\":1} {\"id\":2}\n",
        serde_json::json!({ "schema": {} }),
    )
    .await;
    assert_eq!(f.code, "DATA_QUALITY_INVALID_JSON");
}

#[tokio::test]
async fn a_row_that_is_not_an_object_is_a_schema_breach() {
    let body = b"{\"id\":1}\n[1,2]\n";
    let f = block_failure(body, serde_json::json!({ "schema": {} })).await;
    assert_eq!(f.code, "DATA_QUALITY_SCHEMA");
    assert_eq!(
        f.message,
        "1 of 2 rows: line 2: row is a JSON array, not an object"
    );
    let f = block_failure(b"42\n", serde_json::json!({ "required_fields": ["id"] })).await;
    assert_eq!(
        f.message,
        "1 of 1 rows: line 1: row is a JSON integer, not an object"
    );
}

/// Blank lines are skipped by the row count and the line checks alike,
/// and line numbers stay physical (blank lines counted), CRLF included.
#[tokio::test]
async fn blank_lines_are_not_rows_and_line_numbers_stay_physical() {
    let body = b"{\"id\":1}\r\n\n   \t\n{\"id\":2}\r\n\n";
    let clean = serde_json::json!({
        "min_rows": 2, "max_rows": 2, "required_fields": ["id"], "schema": { "id": "integer" },
    });
    passes(body, clean).await;

    let body = b"{\"id\":1}\n\n\n{\"id\":true}\n";
    let f = block_failure(body, serde_json::json!({ "schema": { "id": "integer" } })).await;
    assert_eq!(ctx_value(&f, "line"), Some("4"), "line 4, not row 2");
    assert_eq!(ctx_value(&f, "rows"), Some("2"));

    // A file with no trailing newline still checks its last row.
    let f = block_failure(
        b"{\"id\":1}\n{}",
        serde_json::json!({ "required_fields": ["id"] }),
    )
    .await;
    assert_eq!(ctx_value(&f, "line"), Some("2"));
}

#[test]
fn integer_and_number_follow_json_schema() {
    let t = |ty: FieldType, v: serde_json::Value| ty.matches(&v);
    assert!(t(FieldType::Integer, serde_json::json!(3)));
    assert!(t(FieldType::Integer, serde_json::json!(-3)));
    assert!(t(FieldType::Integer, serde_json::json!(u64::MAX)));
    assert!(t(FieldType::Integer, serde_json::json!(3.0)));
    assert!(!t(FieldType::Integer, serde_json::json!(3.5)));
    assert!(!t(FieldType::Integer, serde_json::json!("3")));
    assert!(t(FieldType::Number, serde_json::json!(3)));
    assert!(t(FieldType::Number, serde_json::json!(3.5)));
    assert!(!t(FieldType::Number, serde_json::json!(null)));
    assert!(t(FieldType::Object, serde_json::json!({})));
    assert!(t(FieldType::Array, serde_json::json!([])));
    assert!(t(FieldType::Boolean, serde_json::json!(false)));
    assert!(t(FieldType::Null, serde_json::json!(null)));
    assert!(!t(FieldType::String, serde_json::json!(null)));
}

/// A passing line check returns the input BYTE-IDENTICAL: same path and
/// content hash, so the downstream cache key is unchanged.
#[tokio::test]
async fn a_passing_schema_check_passes_through_byte_identical() {
    let body = b"{\"id\":1,\"text\":\"a\",\"meta\":{},\"tags\":[]}\n";
    let a = serde_json::json!({
        "min_rows": 1,
        "required_fields": ["id", "text"],
        "schema": { "id": "integer", "text": "string", "meta": "object", "tags": "array" },
    });
    let tmp = tempfile::tempdir().unwrap();
    let input = write(tmp.path(), body);
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let mut rx = ctx.status_tx.subscribe();
    let out = CheckJsonlLines
        .run(&ctx, input.clone(), &args(a))
        .await
        .unwrap();
    assert_eq!(out.path, input.path, "passthrough keeps the path");
    assert_eq!(out.content_hash, input.content_hash, "and the content hash");
    assert_eq!(
        std::fs::read(&out.path).unwrap(),
        body,
        "and the bytes on disk"
    );
    assert!(rx.try_recv().is_err(), "a pass records no breach");
}

/// Under `warn` each line-breach code is its own breach event, and the
/// input passes through unchanged.
#[tokio::test]
async fn warn_records_one_event_per_code_and_passes_through() {
    let body = b"not json\n{\"id\":\"x\"}\n{}\n{\"id\":1}\n";
    let a = serde_json::json!({ "schema": { "id": "integer" }, "on_breach": "warn" });
    let (input, out, events) = passes(body, a).await;
    assert_eq!(
        out.content_hash, input.content_hash,
        "warn still passes through"
    );
    let breaches = scan_breaches(events);
    let codes: Vec<&str> = breaches.iter().map(|b| b.code.as_str()).collect();
    assert_eq!(
        codes,
        [
            "DATA_QUALITY_INVALID_JSON",
            "DATA_QUALITY_MISSING_FIELD",
            "DATA_QUALITY_SCHEMA"
        ]
    );
    assert!(breaches.iter().all(|b| b.disposition == "warn"));
    assert!(breaches[1].detail.contains("line 3 field \"id\": missing"));
    assert!(
        breaches[2]
            .detail
            .contains("line 2 field \"id\": expected integer")
    );
}

/// Under `block` the failure carries the earliest line's code and a
/// message covering every code found.
#[tokio::test]
async fn block_reports_the_earliest_line_and_summarizes_every_code() {
    let body = b"{\"id\":1}\n{}\n{\"id\":\"x\"}\nnot json\n";
    let f = block_failure(body, serde_json::json!({ "schema": { "id": "integer" } })).await;
    assert_eq!(
        f.code, "DATA_QUALITY_MISSING_FIELD",
        "line 2 is the first breach"
    );
    assert_eq!(ctx_value(&f, "breached_rows"), Some("3"));
    assert!(
        f.message
            .starts_with("1 of 4 rows: line 2 field \"id\": missing")
    );
    assert!(
        f.message
            .contains(" | also DATA_QUALITY_INVALID_JSON: 1 of 4 rows: line 4: ")
    );
    assert!(
        f.message
            .contains(" | also DATA_QUALITY_SCHEMA: 1 of 4 rows: line 3 field")
    );
}

/// `max_reported` caps how many rows each code names; every breaching
/// row is still counted, and the first is always named.
#[tokio::test]
async fn max_reported_caps_the_listing_not_the_count() {
    let mut body = String::new();
    for i in 1..=25 {
        body.push_str(&format!("{{\"n\":{i}}}\n"));
    }
    let f = block_failure(
        body.as_bytes(),
        serde_json::json!({ "required_fields": ["id"] }),
    )
    .await;
    assert_eq!(ctx_value(&f, "breached_rows"), Some("25"));
    assert_eq!(
        f.message.matches("field \"id\": missing").count(),
        10,
        "default 10"
    );
    assert!(f.message.ends_with("; 15 more not listed"), "{}", f.message);

    let a = serde_json::json!({ "required_fields": ["id"], "max_reported": 3 });
    let f = block_failure(body.as_bytes(), a).await;
    assert_eq!(f.message.matches("missing").count(), 3);
    assert!(f.message.ends_with("; 22 more not listed"));

    let a = serde_json::json!({ "required_fields": ["id"], "max_reported": 1 });
    assert_eq!(
        block_failure(body.as_bytes(), a).await.message,
        "25 of 25 rows: line 1 field \"id\": missing; 24 more not listed"
    );

    let a = serde_json::json!({ "required_fields": ["id"], "max_reported": 0 });
    let f = block_failure(body.as_bytes(), a).await;
    assert!(
        f.message
            .starts_with("25 of 25 rows: line 1 field \"id\": missing; 24 more")
    );
}

/// However large `max_reported` is, what a scan holds stays bounded, and
/// the count still covers every row.
#[tokio::test]
async fn max_reported_has_a_ceiling() {
    let body = "{}\n".repeat(MAX_REPORTED_CEILING as usize + 5);
    let a = serde_json::json!({ "required_fields": ["id"], "max_reported": u32::MAX });
    let f = block_failure(body.as_bytes(), a).await;
    assert_eq!(
        f.message.matches("missing").count(),
        MAX_REPORTED_CEILING as usize
    );
    assert!(f.message.ends_with("; 5 more not listed"), "{}", f.message);
    assert_eq!(ctx_value(&f, "breached_rows"), Some("1005"));
}

/// An empty file has no rows to break a rule: the line checks pass it and
/// only `min_rows` can refuse it.
#[tokio::test]
async fn an_empty_file_is_refused_only_by_min_rows() {
    let rules = serde_json::json!({ "required_fields": ["id"], "schema": { "id": "integer" } });
    let (_, _, events) = passes(b"", rules.clone()).await;
    assert!(events.is_empty());
    passes(b"\n  \n", rules).await;
    let a = serde_json::json!({ "min_rows": 1, "required_fields": ["id"] });
    assert_eq!(block_failure(b"", a).await.code, "DATA_QUALITY_MIN_ROWS");
}

/// The report shows the new codes as DataQuality breaches with their line.
#[tokio::test]
async fn report_renders_line_breaches() {
    let body = b"{}\n";
    let (_, _, events) = passes(
        body,
        serde_json::json!({ "required_fields": ["id"], "on_breach": "warn" }),
    )
    .await;
    let breaches = scan_breaches(events);
    assert_eq!(breaches.len(), 1);
    assert_eq!(breaches[0].category(), "DataQuality");
    let report = render_report(&breaches);
    assert_eq!(
        report,
        "[DataQuality] WARN @check_jsonl (node 0) DATA_QUALITY_MISSING_FIELD — \
             1 of 1 rows: line 1 field \"id\": missing\n"
    );
}

/// A breach message names line numbers, arg field names and JSON type
/// names only: never a row's contents.
#[tokio::test]
async fn breach_messages_carry_no_row_content() {
    let body = b"{\"id\":\"SECRET-PATIENT-NAME\",\"note\":\"SECRET\"}\n{\"SECRET\n";
    let f = block_failure(body, serde_json::json!({ "schema": { "id": "integer" } })).await;
    assert!(!f.message.contains("SECRET"), "{}", f.message);
    assert!(f.context.iter().all(|(_, v)| !v.contains("SECRET")));
}

// ── row-count-only args behave exactly as before ────────────────

/// Without `schema`/`required_fields` no row is parsed: rows that are
/// not JSON still count, and the bounds decide alone.
#[tokio::test]
async fn row_count_only_args_do_not_parse_rows() {
    let body = b"not json\n[1]\n{\"a\":\n\n";
    let (_, _, events) = passes(body, serde_json::json!({ "min_rows": 3, "max_rows": 3 })).await;
    assert!(events.is_empty());
    let f = block_failure(body, serde_json::json!({ "min_rows": 4 })).await;
    assert_eq!(f.code, "DATA_QUALITY_MIN_ROWS");
    assert_eq!(f.message, "row count 3 below min_rows 4");
}

/// Row-count-only args over a file that is not UTF-8 fail as a read error,
/// outside the checks domain, as `BufRead::lines` made them fail before.
#[tokio::test]
async fn row_count_only_args_still_refuse_non_utf8_as_a_read_error() {
    let tmp = tempfile::tempdir().unwrap();
    let art = write(tmp.path(), b"{}\n\xff\n");
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let err = CheckJsonlLines
        .run(&ctx, art, &args(serde_json::json!({ "min_rows": 1 })))
        .await
        .unwrap_err();
    let StageError::Backend(e) = &err else {
        panic!("expected a Backend read error, got {err:?}");
    };
    assert!(
        StageFailure::try_extract(e).is_none(),
        "not a checks breach"
    );
    assert!(
        e.to_string()
            .ends_with("stream did not contain valid UTF-8"),
        "{e}"
    );
}

/// The published stage: an exhaustive `CheckJsonlArgs` literal (which is
/// why that struct cannot grow) still compiles, and it counts rows and
/// nothing else, under the same identity as the registered stage.
#[tokio::test]
async fn the_published_row_count_stage_is_unchanged() {
    assert_eq!(
        <CheckJsonl as Stage>::NAME,
        <CheckJsonlLines as Stage>::NAME
    );
    assert_eq!(
        <CheckJsonl as Stage>::SCHEMA,
        <CheckJsonlLines as Stage>::SCHEMA
    );
    let tmp = tempfile::tempdir().unwrap();
    let art = write(tmp.path(), b"not json\n[1]\n");
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let bounds = |min_rows| CheckJsonlArgs {
        min_rows: Some(min_rows),
        max_rows: None,
        on_breach: OnBreach::Block,
    };
    let out = CheckJsonl.run(&ctx, art.clone(), &bounds(2)).await.unwrap();
    assert_eq!(out.content_hash, art.content_hash);
    let err = CheckJsonl.run(&ctx, art, &bounds(3)).await.unwrap_err();
    let StageError::Backend(e) = &err else {
        panic!("expected a Backend failure, got {err:?}");
    };
    let f = StageFailure::try_extract(e).expect("a checks failure");
    assert_eq!(f.code, "DATA_QUALITY_MIN_ROWS");
    assert_eq!(f.message, "row count 2 below min_rows 3");
    assert_eq!(
        serde_json::to_value(bounds(2)).unwrap(),
        serde_json::json!({ "min_rows": 2, "max_rows": null, "on_breach": "block" })
    );
    let lines = CheckJsonlLinesArgs::from(bounds(2));
    assert_eq!(lines.min_rows, Some(2));
    assert!(
        LineRules::from_args(&lines).is_none(),
        "no line check is armed"
    );
}

/// Row-count-only args decode with every line check off, and serialize
/// to exactly the three keys they always had.
#[test]
fn row_count_only_args_keep_their_shape() {
    let a = args(serde_json::json!({ "min_rows": 5, "max_rows": 9, "on_breach": "warn" }));
    assert!(a.schema.is_none() && a.required_fields.is_empty() && a.max_reported.is_none());
    assert!(LineRules::from_args(&a).is_none(), "no line check is armed");
    assert_eq!(
        serde_json::to_value(&a).unwrap(),
        serde_json::json!({ "min_rows": 5, "max_rows": 9, "on_breach": "warn" })
    );
    assert_eq!(
        serde_json::to_value(CheckJsonlLinesArgs::default()).unwrap(),
        serde_json::json!({ "min_rows": null, "max_rows": null, "on_breach": "block" })
    );
}

/// `FieldSpec`'s own `Deserialize` takes both forms and refuses as the
/// args decode does.
#[test]
fn field_spec_decodes_both_forms() {
    let spec = |v| serde_json::from_value::<FieldSpec>(v);
    assert_eq!(
        spec(serde_json::json!("boolean")).unwrap(),
        FieldSpec::new(FieldType::Boolean)
    );
    assert_eq!(
        spec(serde_json::json!({ "type": "array", "optional": true })).unwrap(),
        FieldSpec::new(FieldType::Array).allow_missing()
    );
    let e = spec(serde_json::json!("bool")).unwrap_err().to_string();
    assert!(e.contains("unknown type \"bool\""), "{e}");
}

#[test]
fn line_args_round_trip_in_their_long_form() {
    let a = args(serde_json::json!({
        "required_fields": ["id"],
        "schema": { "id": "integer", "label": { "type": "string", "nullable": true } },
        "max_reported": 4,
    }));
    let mut want = BTreeMap::new();
    want.insert("id".to_string(), FieldSpec::new(FieldType::Integer));
    want.insert(
        "label".to_string(),
        FieldSpec::new(FieldType::String).allow_null(),
    );
    assert_eq!(a.schema.as_ref(), Some(&want));
    let back = args(serde_json::to_value(&a).unwrap());
    assert_eq!(back.schema, a.schema);
    assert_eq!(back.required_fields, a.required_fields);
    assert_eq!(back.max_reported, Some(4));
    assert_eq!(
        serde_json::to_value(&a).unwrap()["schema"]["label"],
        serde_json::json!({ "type": "string", "nullable": true })
    );
}

// ── args are refused when the plan is built ─────────────────────

/// The plan-build check (`StageDyn::check_args`, which `plan check` and
/// every `.toml`/`.json`/`.star` compile run) refuses bad line-check args
/// with a message naming the problem.
#[test]
fn bad_line_args_are_refused_at_plan_build() {
    let stage: Arc<dyn StageDyn> = Arc::new(CheckJsonlLines);
    let refused = |a: serde_json::Value| -> String {
        match stage.check_args(&a) {
            Ok(()) => panic!("args {a} were accepted"),
            Err(e) => e.to_string(),
        }
    };
    let e = refused(serde_json::json!({ "schema": { "id": "strng" } }));
    assert!(
            e.contains("schema field \"id\": unknown type \"strng\"; expected one of string, number, integer, boolean, object, array, null"),
            "{e}"
        );
    let e = refused(serde_json::json!({ "schema": { "": "string" } }));
    assert!(e.contains("schema: a field name is empty"), "{e}");
    let e = refused(serde_json::json!({ "required_fields": ["id", ""] }));
    assert!(e.contains("required_fields: a field name is empty"), "{e}");
    let e = refused(serde_json::json!({ "required_fields": ["id", "id"] }));
    assert!(e.contains("required_fields: \"id\" is listed twice"), "{e}");
    let e =
        refused(serde_json::json!({ "schema": { "id": { "type": "integer", "nulable": true } } }));
    assert!(e.contains("unknown key \"nulable\""), "{e}");
    let e = refused(serde_json::json!({ "schema": { "id": { "nullable": true } } }));
    assert!(
        e.contains("schema field \"id\": a rule object needs a \"type\""),
        "{e}"
    );
    let e = refused(
        serde_json::json!({ "schema": { "id": { "type": "integer", "optional": "yes" } } }),
    );
    assert!(e.contains("\"optional\" must be true or false"), "{e}");
    let e = refused(serde_json::json!({ "schema": { "id": 3 } }));
    assert!(e.contains("not integer"), "{e}");
    let e = refused(serde_json::json!({ "schema": ["id"] }));
    assert!(e.contains("check_jsonl"), "{e}");
    let e = refused(serde_json::json!({ "required_fields": "id" }));
    assert!(e.contains("required_fields"), "{e}");
    let e = refused(serde_json::json!({ "max_reported": -1 }));
    assert!(e.contains("check_jsonl"), "{e}");
    let e = refused(serde_json::json!({ "requird_fields": ["id"] }));
    assert!(
        e.contains("requird_fields"),
        "an unknown arg is still refused: {e}"
    );

    // And good args pass the same check, as do row-count-only ones.
    for ok in [
        serde_json::json!({ "min_rows": 1000 }),
        serde_json::json!({}),
        serde_json::Value::Null,
        serde_json::json!({ "required_fields": null, "schema": null, "max_reported": null }),
        serde_json::json!({
            "min_rows": 1, "max_rows": 10, "on_breach": "warn", "max_reported": 0,
            "required_fields": ["id"],
            "schema": { "id": "integer", "x": { "type": "null" },
                        "y": { "type": "array", "optional": true, "nullable": false } },
        }),
    ] {
        stage
            .check_args(&ok)
            .unwrap_or_else(|e| panic!("{ok} refused: {e}"));
    }
}

/// The same refusal reaches a PlanSpec compile before any node runs.
#[test]
fn a_plan_spec_with_a_bad_schema_does_not_compile() {
    use crate::framework::plan_spec::{PlanSpec, SpecNode};
    let mut reg = Catalog::new();
    register(&mut reg);
    let node = |args: serde_json::Value| SpecNode {
        stage: CHECK_JSONL.into(),
        args,
        retry: None,
        timeout: None,
        priority: None,
        pure: false,
        ..Default::default()
    };
    let spec = |args| PlanSpec {
        name: "bad-schema".into(),
        nodes: vec![node(args)],
        edges: Vec::new(),
        condition_gates: Vec::new(),
        expansions: Vec::new(),
        version: 1,
    };
    let err = spec(serde_json::json!({ "schema": { "id": "int" } }))
        .compile(&reg)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(err.contains("node 0 stage 'check_jsonl'"), "{err}");
    assert!(
        err.contains("schema field \"id\": unknown type \"int\""),
        "{err}"
    );
}

/// The args JSON schema advertises the new arguments, so console and
/// SDK tooling see them, and a rule may be a name or an object.
#[test]
fn args_schema_lists_the_line_arguments() {
    let (_, ctor) = ChecksCookbook
        .stages_erased()
        .iter()
        .find(|(name, _)| *name == CHECK_JSONL)
        .expect("the checks cookbook registers check_jsonl");
    let schema = ctor().args_schema();
    let defs = &schema["definitions"];
    let props = &defs["CheckJsonlLinesArgs"]["properties"];
    for key in [
        "min_rows",
        "max_rows",
        "on_breach",
        "schema",
        "required_fields",
        "max_reported",
    ] {
        assert!(props.get(key).is_some(), "args schema lacks {key}: {props}");
    }
    assert!(
        defs["CheckJsonlLinesArgs"].get("required").is_none(),
        "every argument stays optional"
    );
    let rule = defs["FieldSpec"].to_string();
    assert!(
        rule.contains("anyOf"),
        "a rule is a name or an object: {rule}"
    );
}

#[test]
fn the_domain_lists_the_line_codes() {
    let mut reg = Catalog::new();
    register(&mut reg);
    let codes: Vec<&str> = reg
        .all_error_domains()
        .filter(|d| d.name == "checks")
        .flat_map(|d| d.codes.iter().map(|(c, _)| *c))
        .collect();
    for code in [
        "DATA_QUALITY_MIN_ROWS",
        "DATA_QUALITY_MAX_ROWS",
        "DATA_QUALITY_INVALID_JSON",
        "DATA_QUALITY_MISSING_FIELD",
        "DATA_QUALITY_SCHEMA",
        "ASSERT_FAILED",
    ] {
        assert!(codes.contains(&code), "{code} not in {codes:?}");
    }
}

/// Peak memory stays flat as the file grows: the scan holds one line at a
/// time. Run it explicitly (it writes about 140 MB to the temp dir, and
/// removes it):
/// `cargo test --lib checks::line_check_tests::large_file_memory_stays_flat
/// -- --ignored --exact --nocapture`. `BLUT_CHECKS_BIG_LINES` overrides the
/// line count (default 2,000,000).
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "writes ~140 MB of JSONL to the temp dir; run explicitly"]
async fn large_file_memory_stays_flat() {
    use std::io::Write as _;
    fn status_kib(key: &str) -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find(|l| l.starts_with(key)).unwrap();
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    }
    let lines: u64 = std::env::var("BLUT_CHECKS_BIG_LINES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2_000_000);
    let tmp = tempfile::tempdir().unwrap();
    let ctx = StageContext::for_test(tmp.path().to_path_buf(), tmp.path().to_path_buf());
    let mut peaks = Vec::new();
    for n in [lines / 100, lines] {
        let path = tmp.path().join(format!("big-{n}.jsonl"));
        let mut w = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for i in 0..n {
            writeln!(
                w,
                "{{\"id\":{i},\"text\":\"row {i} of the generated file\",\"score\":0.5}}"
            )
            .unwrap();
        }
        w.flush().unwrap();
        drop(w);
        let bytes = std::fs::metadata(&path).unwrap().len();
        let art = JsonlArtifact::from_file(&path).unwrap();
        let a = args(serde_json::json!({
            "min_rows": n,
            "max_rows": n,
            "required_fields": ["id", "text"],
            "schema": { "id": "integer", "text": "string", "score": "number" },
        }));
        // Reset the peak (VmHWM) so it measures this check alone.
        std::fs::write("/proc/self/clear_refs", "5").unwrap();
        let before = status_kib("VmRSS:");
        let started = std::time::Instant::now();
        CheckJsonlLines
            .run(&ctx, art, &a)
            .await
            .expect("clean rows pass");
        let peak = status_kib("VmHWM:");
        println!(
            "check_jsonl lines={n} bytes={bytes} rss_before={before} KiB peak={peak} KiB \
                 elapsed={:.2?}",
            started.elapsed()
        );
        peaks.push(peak);
        std::fs::remove_file(&path).unwrap();
    }
    let growth = peaks[1].saturating_sub(peaks[0]);
    assert!(
        growth < 16 * 1024,
        "peak RSS grew {growth} KiB from {} to {lines} lines",
        lines / 100
    );
}
