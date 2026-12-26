//! Trainer-contract v1 golden test (CONTRACT.md §7): the engine's own
//! `StatusUpdate` parser must accept every control line in the frozen golden
//! stream, and the non-JSON channel lines (`BLUT_CONTRACT` / `BLUT_METRIC`)
//! must be recognizable by prefix so contract-aware readers can route them.
//!
//! This is the cross-language fixture both repos' CIs validate against — the
//! Python reference implementation (`tritium.torch.contract`) emits it, this
//! parser consumes it. If this test breaks, one side drifted.
//!
//! Revision 1.2 (CONTRACT.md §9 to §12): `blut_types::track::classify_line`
//! reads both golden streams into exactly the expected track records, repairs
//! bare non-finite tokens, never takes a `BLUT_ERROR` line for progress, and
//! never panics; `scripts/contract_lint.py` accepts every 1.2 prefix and
//! rejects an invented one.

use std::collections::BTreeMap;

use blut::protocol::StatusUpdate;
use blut_types::track::{
    MetricValue, NonFinite, PREFIXES, TrackIdentity, TrackLine, TrackStamp, TrainerLine,
    classify_line,
};
use serde_json::{Value, json};
// `prop_map` in the strategies below.
use proptest::strategy::Strategy as _;

const GOLDEN: &str = include_str!("contract/status_stream_v1.golden.jsonl");
const TRACK_GOLDEN: &str = include_str!("contract/track_stream_v1.golden.jsonl");
const TRACK_EXPECTED: &str = include_str!("contract/track_stream_v1.expected.jsonl");

/// Line n of a stream, counted from 1, is read at `BASE_MS + 1000·n`
/// (CONTRACT.md §12).
const BASE_MS: u64 = 1_765_400_000_000;

#[test]
fn golden_stream_parses_end_to_end() {
    let mut control = Vec::new();
    let mut metric_lines = 0usize;
    let mut announce_lines = 0usize;

    for line in GOLDEN.lines().filter(|l| !l.trim().is_empty()) {
        if let Some(version) = line.strip_prefix("BLUT_CONTRACT ") {
            assert_eq!(version.trim(), "1", "golden stream announces contract v1");
            announce_lines += 1;
            continue;
        }
        if let Some(payload) = line.strip_prefix("BLUT_METRIC ") {
            let v: serde_json::Value =
                serde_json::from_str(payload).expect("BLUT_METRIC payload is JSON");
            assert!(v.get("kind").is_some(), "metric payload carries kind");
            metric_lines += 1;
            continue;
        }
        let update: StatusUpdate = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("control line failed to parse: {line} ({e})"));
        control.push(update);
    }

    assert_eq!(announce_lines, 1, "exactly one announcement line");
    assert!(
        metric_lines >= 1,
        "the golden stream exercises the metric channel"
    );

    // Exactly one terminal event, and it is the last control line.
    let terminal_positions: Vec<usize> = control
        .iter()
        .enumerate()
        .filter(|(_, u)| u.is_terminal())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(terminal_positions, vec![control.len() - 1]);

    // Every kind in the contract's table appears at least once (failed is
    // exercised by the negative fixture semantics in the Python lint, not the
    // happy-path stream).
    let mut saw = [false; 5]; // step, eval, saved, done, heartbeat
    for u in &control {
        match u {
            StatusUpdate::Step { step, total, .. } => {
                assert!(
                    *step >= 1 && *step <= *total,
                    "step is 1-indexed and bounded"
                );
                saw[0] = true;
            }
            StatusUpdate::Eval { .. } => saw[1] = true,
            StatusUpdate::Saved { .. } => saw[2] = true,
            StatusUpdate::Done { .. } => saw[3] = true,
            StatusUpdate::Heartbeat { .. } => saw[4] = true,
            StatusUpdate::Failed { .. } => {}
        }
    }
    assert!(
        saw.iter().all(|s| *s),
        "golden stream covers step/eval/saved/done/heartbeat"
    );
}

#[test]
fn unknown_kind_is_rejected() {
    let err = serde_json::from_str::<StatusUpdate>("{\"kind\":\"telemetry\",\"x\":1}");
    assert!(
        err.is_err(),
        "unknown kinds must be protocol errors (CONTRACT.md §1)"
    );
}

// ── revision 1.2: classify_line (CONTRACT.md §9 to §12) ─────────────────

/// A short name for what a line was classified as.
fn label(line: &TrainerLine) -> String {
    match line {
        TrainerLine::Contract(version) => format!("contract {version}"),
        TrainerLine::Status(obj) => format!("status {}", obj["kind"].as_str().unwrap_or("?")),
        TrainerLine::Metric(_) => "metric".to_owned(),
        TrainerLine::Params { .. } => "params".to_owned(),
        TrainerLine::Summary { .. } => "summary".to_owned(),
        TrainerLine::Identity { .. } => "identity".to_owned(),
        TrainerLine::Error(_) => "error".to_owned(),
        TrainerLine::Tqdm { current, total } => format!("tqdm {current}/{total}"),
        TrainerLine::Malformed { prefix, .. } => format!("malformed {prefix}"),
        TrainerLine::Plain => "plain".to_owned(),
        _ => "unknown".to_owned(),
    }
}

fn labels(stream: &str) -> Vec<String> {
    stream
        .lines()
        .map(|line| label(&classify_line(line)))
        .collect()
}

/// The records the engine keeps of `stream`, read from the node `stamp` names,
/// as CONTRACT.md §12 says: line n at `BASE_MS + 1000·n`, points from seq 0.
fn records(stream: &str, stamp: &TrackStamp) -> Vec<String> {
    let mut seq = 0;
    stream
        .lines()
        .zip(1u64..)
        .filter_map(|(line, n)| classify_line(line).to_track(stamp, BASE_MS + 1000 * n, &mut seq))
        .map(|record| serde_json::to_string(&record).expect("a record serializes"))
        .collect()
}

/// `actual` is `expected`, line by line and byte for byte, and every expected
/// line reads back into the same record.
fn assert_records(actual: &[String], expected: &str) {
    let expected: Vec<&str> = expected.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        actual.len(),
        expected.len(),
        "record count differs; the records made:\n{}",
        actual.join("\n")
    );
    for (n, (made, want)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(made, want, "record {n}");
        let read: TrackLine = serde_json::from_str(want).expect("an expected record parses");
        assert_eq!(
            &serde_json::to_string(&read).expect("serializes"),
            want,
            "record {n} round-trips"
        );
    }
}

#[test]
fn status_stream_classifies_line_by_line() {
    assert_eq!(
        labels(GOLDEN),
        [
            "contract 1",
            "status heartbeat",
            "metric",
            "status step",
            "status step",
            "status heartbeat",
            "status saved",
            "status eval",
            "metric",
            "status step",
            "status saved",
            "status done",
        ]
    );
    // What the classifier hands on as a control line is what the engine's
    // own reader takes.
    for line in GOLDEN.lines() {
        if let TrainerLine::Status(obj) = classify_line(line) {
            serde_json::from_value::<StatusUpdate>(Value::Object(obj))
                .unwrap_or_else(|e| panic!("{line}: {e}"));
        }
    }
}

/// The records the engine keeps of `status_stream_v1.golden.jsonl`, read from
/// node 0, stage `train`, in the first attempt.
const STATUS_EXPECTED: &str = r#"
{"kind":"metric","v":1,"seq":0,"at_ms":1765400003000,"node_idx":0,"stage":"train","event":"epoch","phase":"warmup","source":"metric","values":{"prd":6.02,"val_r":0.8412},"restricted":false}
{"kind":"metric","v":1,"seq":1,"at_ms":1765400004000,"node_idx":0,"stage":"train","step":1,"total":100,"event":"step","source":"status","values":{"loss":2.3401,"lr":0.0002,"vram_mb":8123.0},"restricted":false}
{"kind":"metric","v":1,"seq":2,"at_ms":1765400005000,"node_idx":0,"stage":"train","step":2,"total":100,"event":"step","source":"status","values":{"loss":2.2917,"lr":0.0002,"vram_mb":8123.0},"restricted":false}
{"kind":"metric","v":1,"seq":3,"at_ms":1765400006000,"node_idx":0,"stage":"train","event":"heartbeat","phase":"checkpoint-save","source":"status","values":{"vram_mb":8123.0},"restricted":false}
{"kind":"metric","v":1,"seq":4,"at_ms":1765400008000,"node_idx":0,"stage":"train","step":2,"event":"eval","source":"status","values":{"eval_loss":2.3105},"restricted":false}
{"kind":"metric","v":1,"seq":5,"at_ms":1765400009000,"node_idx":0,"stage":"train","event":"epoch","phase":"quant","source":"metric","values":{"prd":4.31,"val_r":0.912},"restricted":false}
{"kind":"metric","v":1,"seq":6,"at_ms":1765400010000,"node_idx":0,"stage":"train","step":3,"total":100,"event":"step","source":"status","values":{"loss":2.2409,"lr":0.00019,"vram_mb":8125.0},"restricted":false}
{"kind":"metric","v":1,"seq":7,"at_ms":1765400012000,"node_idx":0,"stage":"train","event":"done","source":"status","values":{"final_loss":2.2409},"restricted":false}
"#;

#[test]
fn status_stream_gives_the_expected_records() {
    assert_records(
        &records(GOLDEN, &TrackStamp::new(0, "train")),
        STATUS_EXPECTED,
    );
}

#[test]
fn track_stream_classifies_line_by_line() {
    assert_eq!(
        labels(TRACK_GOLDEN),
        [
            "contract 1",
            "params",
            "metric",
            "metric",
            "metric",
            "metric",
            "metric",
            "params",
            "identity",
            "summary",
        ]
    );
}

#[test]
fn track_stream_gives_the_expected_records() {
    assert_records(
        &records(TRACK_GOLDEN, &TrackStamp::new(0, "train").with_attempt(2)),
        TRACK_EXPECTED,
    );
}

#[test]
fn bare_non_finite_tokens_become_strings() {
    let stamp = TrackStamp::new(0, "train");
    let line = classify_line(
        r#"BLUT_METRIC {"step":3,"loss":NaN,"gn":Infinity,"lo":-Infinity,"msg":"NaN stays"}"#,
    );
    let TrainerLine::Metric(obj) = &line else {
        panic!("a metric line with bare tokens is repaired, not dropped: {line:?}");
    };
    assert_eq!(
        Value::Object(obj.clone()),
        json!({"step":3,"loss":"nan","gn":"inf","lo":"-inf","msg":"NaN stays"})
    );
    let Some(TrackLine::Metric(point)) = line.to_track(&stamp, 1, &mut 0) else {
        panic!("a point");
    };
    assert_eq!(point.step, Some(3));
    assert_eq!(
        point.values,
        BTreeMap::from([
            ("gn".to_owned(), MetricValue::NonFinite(NonFinite::Inf)),
            ("lo".to_owned(), MetricValue::NonFinite(NonFinite::NegInf)),
            ("loss".to_owned(), MetricValue::NonFinite(NonFinite::Nan)),
        ])
    );

    // The same repair on a control line, with or without its prefix, on a
    // summary and on an error report.
    for text in [
        r#"{"kind":"heartbeat","phase":"x","loss":NaN}"#,
        r#"BLUT_STATUS {"kind":"heartbeat","phase":"x","loss":NaN}"#,
    ] {
        let TrainerLine::Status(obj) = classify_line(text) else {
            panic!("{text} is a control line");
        };
        assert_eq!(obj["loss"], json!("nan"), "{text}");
    }
    assert_eq!(
        classify_line(r#"BLUT_SUMMARY {"best":Infinity,"ok":1,"note":"x","flag":true}"#),
        TrainerLine::Summary {
            values: BTreeMap::from([
                ("best".to_owned(), MetricValue::NonFinite(NonFinite::Inf)),
                ("ok".to_owned(), MetricValue::Number(1.0)),
            ]),
            restricted: false,
        }
    );
    let TrainerLine::Error(obj) =
        classify_line(r#"BLUT_ERROR {"exception_type":"RuntimeError","last_loss":NaN}"#)
    else {
        panic!("an error report with a bare token is repaired");
    };
    assert_eq!(obj["last_loss"], json!("nan"));

    // Python's string spellings read as the same values.
    let line = classify_line(r#"BLUT_METRIC {"a":"NaN","b":"Infinity","c":"-Infinity"}"#);
    let Some((_, m)) = line.measurement() else {
        panic!("a metric line");
    };
    assert_eq!(
        m.values.values().copied().collect::<Vec<_>>(),
        [
            MetricValue::NonFinite(NonFinite::Nan),
            MetricValue::NonFinite(NonFinite::Inf),
            MetricValue::NonFinite(NonFinite::NegInf),
        ]
    );
}

#[test]
fn blut_error_is_never_progress() {
    let stamp = TrackStamp::new(0, "train");
    for (text, want) in [
        (
            r#"BLUT_ERROR {"exception_type":"IndexError","exception_message":"list index 7/9 [oob]","traceback":"x"}"#,
            "error",
        ),
        (
            "BLUT_ERROR epoch 7/9 [00:01<00:00, 1.5it/s]",
            "malformed BLUT_ERROR",
        ),
    ] {
        let line = classify_line(text);
        assert_eq!(label(&line), want, "{text}");
        assert_eq!(line.measurement(), None, "{text}");
        assert_eq!(line.to_track(&stamp, 1, &mut 0), None, "{text}");
    }
}

#[test]
fn tqdm_lines_parse() {
    for (text, want) in [
        (
            "42%|████      | 42/100 [00:05<00:07,  8.40it/s]",
            "tqdm 42/100",
        ),
        ("epoch 3/10 [00:01<00:00, 1.5it/s]\r", "tqdm 3/10"),
        (
            "Epoch 1:  50%|█████     | 50/100 [00:01<00:01, 50.00it/s, loss=0.3]",
            "tqdm 50/100",
        ),
        (
            "[ 2026-05-11 ] training 7/9 [steps 70/100, loss=0.42]",
            "tqdm 7/9",
        ),
        ("loaded 100 examples", "plain"),
        ("42/100 done", "plain"),
        // JSON is never read as a bar, whatever its text holds.
        (r#"{"msg":"epoch 7/9 [x]"}"#, "plain"),
    ] {
        assert_eq!(label(&classify_line(text)), want, "{text}");
    }
    // A bar is progress, never a metric.
    let bar = classify_line("42%|████ | 42/100 [00:05<00:07, 8.40it/s]");
    assert_eq!(bar.to_track(&TrackStamp::new(0, "train"), 1, &mut 0), None);
}

#[test]
fn every_prefix_is_read_and_an_invented_one_is_plain() {
    let cases = [
        ("BLUT_CONTRACT 1", "contract 1"),
        ("BLUT_CONTRACT two", "malformed BLUT_CONTRACT"),
        (r#"BLUT_STATUS {"kind":"step","step":1}"#, "status step"),
        // Behind the prefix an unknown kind is still a control line, for the
        // reader to reject as §1 says; without it, it is plain output.
        (r#"BLUT_STATUS {"kind":"telemetry"}"#, "status telemetry"),
        (r#"{"kind":"telemetry","x":1}"#, "plain"),
        (r#"BLUT_STATUS {"step":1}"#, "malformed BLUT_STATUS"),
        (r#"BLUT_METRIC {"loss":1}"#, "metric"),
        ("BLUT_METRIC [1,2,3]", "malformed BLUT_METRIC"),
        ("BLUT_METRIC not-json-at-all{{{", "malformed BLUT_METRIC"),
        (r#"BLUT_PARAMS {"lr":0.1}"#, "params"),
        (r#"BLUT_SUMMARY {"best":0.9}"#, "summary"),
        (r#"BLUT_IDENTITY {"git_sha":"abc"}"#, "identity"),
        (r#"BLUT_IDENTITY {"git_sha":3}"#, "malformed BLUT_IDENTITY"),
        (r#"BLUT_ERROR {"exception_type":"E"}"#, "error"),
        (r#"BLUT_FOO {"loss":1}"#, "plain"),
        (r#"BLUT_METRIC{"loss":1}"#, "plain"),
        ("plain log line", "plain"),
        ("", "plain"),
    ];
    for (text, want) in cases {
        assert_eq!(label(&classify_line(text)), want, "{text}");
    }
    // Every prefix the contract lists is among the cases above.
    for prefix in PREFIXES {
        assert!(
            cases
                .iter()
                .any(|(text, want)| text.starts_with(prefix) && !want.starts_with("malformed")),
            "{prefix:?} has a case"
        );
    }
}

#[test]
fn params_flatten_and_identity_keeps_its_keys() {
    assert_eq!(
        classify_line(
            r#"BLUT_PARAMS {"model":{"depth":2,"act":{"name":"gelu"}},"lr":0.1,"tags":["a"]}"#
        ),
        TrainerLine::Params {
            params: BTreeMap::from([
                ("lr".to_owned(), json!(0.1)),
                ("model.act.name".to_owned(), json!("gelu")),
                ("model.depth".to_owned(), json!(2)),
                ("tags".to_owned(), json!(["a"])),
            ]),
            restricted: false,
        }
    );
    assert_eq!(
        classify_line(
            r#"BLUT_IDENTITY {"blut_job_id":"j","git_sha":"abc","checkpoint_sha256":["s1"]}"#
        ),
        TrainerLine::Identity {
            identity: TrackIdentity::new()
                .with_git_sha("abc".to_owned())
                .with_checkpoint_sha256(vec!["s1".to_owned()]),
            restricted: false,
        }
    );
    // Only the job id: nothing to keep.
    let only_job = classify_line(r#"BLUT_IDENTITY {"blut_job_id":"j"}"#);
    assert_eq!(
        only_job.to_track(&TrackStamp::new(0, "train"), 1, &mut 0),
        None
    );
}

/// Classify `line` and make its record, the way the engine will.
fn exercise(line: &str) {
    let classified = classify_line(line);
    let _ = classified.measurement();
    let mut seq = u64::MAX - 1;
    if let Some(record) = classified.to_track(&TrackStamp::new(0, "fuzz"), u64::MAX, &mut seq) {
        serde_json::to_string(&record).expect("a record serializes");
    }
}

/// How Python's `json.dumps` writes `x`.
fn python_float(x: f64) -> String {
    if x.is_nan() {
        "NaN".to_owned()
    } else if x == f64::INFINITY {
        "Infinity".to_owned()
    } else if x == f64::NEG_INFINITY {
        "-Infinity".to_owned()
    } else {
        format!("{x:?}")
    }
}

// Ported from the LamQuant cookbook's runner tests (ADR 0072 B7): the fuzz
// target fuzz/fuzz_targets/fuzz_classify_line.rs explores further on demand;
// these run on every `cargo test`.
proptest::proptest! {
    /// Arbitrary raw bytes, decoded as a line pump decodes them.
    #[test]
    fn classify_line_never_panics_on_arbitrary_bytes(
        bytes in proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..256)
    ) {
        exercise(&String::from_utf8_lossy(&bytes));
    }

    /// Arbitrary well-formed strings.
    #[test]
    fn classify_line_never_panics_on_arbitrary_strings(s in ".*") {
        exercise(&s);
    }

    /// Every prefix with an arbitrary tail, the shape most likely to reach the
    /// JSON repair.
    #[test]
    fn classify_line_never_panics_after_any_prefix(
        prefix in proptest::sample::select(PREFIXES),
        tail in ".*",
    ) {
        exercise(&format!("{prefix}{tail}"));
    }

    /// Every prefix with a tail that is nearly JSON, bare tokens included.
    #[test]
    fn classify_line_never_panics_on_json_like_tails(
        prefix in proptest::sample::select(PREFIXES),
        tail in r#"\{("[a-zN]{0,4}":(NaN|-?Infinity|-?[0-9]{1,4}(\.[0-9]{1,3})?|"[a-zN /\[\]0-9\\]{0,6}"|\{\}|true|null|\[\]),?){0,5}\}?"#,
    ) {
        exercise(&format!("{prefix}{tail}"));
    }

    /// A payload Python wrote with bare tokens reads back as the values it was
    /// written from.
    #[test]
    fn bare_tokens_read_back_as_written(
        values in proptest::collection::btree_map(
            "m_[a-z]{1,5}",
            proptest::prop_oneof![
                (-100_000i32..100_000).prop_map(|n| f64::from(n) / 100.0),
                proptest::strategy::Just(f64::NAN),
                proptest::strategy::Just(f64::INFINITY),
                proptest::strategy::Just(f64::NEG_INFINITY),
            ],
            0..6,
        ),
        step in 0i64..1_000_000,
    ) {
        let body: Vec<String> = values
            .iter()
            .map(|(k, x)| format!("\"{k}\": {}", python_float(*x)))
            .collect();
        let line = format!("BLUT_METRIC {{\"step\": {step}, {}}}", body.join(", "));
        let line = line.replace(", }", "}");
        let Some((_, m)) = classify_line(&line).measurement() else {
            panic!("{line} is a metric line");
        };
        proptest::prop_assert_eq!(m.step, Some(step));
        let want: BTreeMap<String, MetricValue> =
            values.iter().map(|(k, x)| (k.clone(), MetricValue::new(*x))).collect();
        proptest::prop_assert_eq!(m.values, want);
    }
}

// ── revision 1.2: scripts/contract_lint.py ──────────────────────────────

#[cfg(unix)]
mod lint {
    use std::process::Command;

    /// Run the stream lint on `stream`: whether it passed, and what it said.
    fn lint(stream: &str) -> (bool, String) {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("stream.jsonl");
        std::fs::write(&path, stream).expect("the stream is written");
        let out = Command::new("python3")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/scripts/contract_lint.py"
            ))
            .arg("--stream")
            .arg(&path)
            .output()
            .expect("python3 runs scripts/contract_lint.py");
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            matches!(out.status.code(), Some(0 | 1)),
            "the lint ran: {said}"
        );
        (out.status.success(), said)
    }

    #[test]
    fn lint_passes_both_golden_streams() {
        for stream in [super::GOLDEN, super::TRACK_GOLDEN] {
            let (passed, said) = lint(stream);
            assert!(passed, "{said}");
        }
    }

    #[test]
    fn lint_accepts_every_new_prefix() {
        let stream = [
            "BLUT_CONTRACT 1",
            r#"BLUT_STATUS {"kind":"heartbeat","phase":"load"}"#,
            r#"BLUT_METRIC {"step":1,"epoch":0,"total":10,"loss":0.5,"gn":"inf"}"#,
            r#"BLUT_PARAMS {"lr":0.001,"model":{"depth":2}}"#,
            r#"BLUT_SUMMARY {"best":0.5,"last":"nan"}"#,
            r#"BLUT_IDENTITY {"blut_job_id":"j","git_sha":"abc","checkpoint_sha256":["00"]}"#,
            r#"BLUT_ERROR {"exception_type":"RuntimeError","exception_message":"x","traceback":"y"}"#,
            r#"BLUT_STATUS {"kind":"done","final_loss":0.5,"checkpoint_dir":"ckpt"}"#,
        ]
        .join("\n");
        let (passed, said) = lint(&stream);
        assert!(passed, "{said}");
        assert!(!said.contains("REQUIRED-FAIL"), "{said}");
    }

    #[test]
    fn lint_rejects_an_invented_prefix() {
        let (passed, said) = lint("BLUT_CONTRACT 1\nBLUT_FOO {\"loss\":1}\n");
        assert!(!passed, "{said}");
        assert!(said.contains("unknown prefix 'BLUT_FOO'"), "{said}");
    }

    #[test]
    fn lint_rejects_what_an_emitter_must_not_write() {
        for line in [
            r#"BLUT_METRIC {"loss":NaN}"#,
            r#"BLUT_METRIC {"loss":true}"#,
            r#"BLUT_METRIC {"loss":"NaN"}"#,
            r#"BLUT_METRIC {"step":1.5,"loss":1}"#,
            r#"BLUT_SUMMARY {"note":"ok"}"#,
            r#"BLUT_IDENTITY {"git_sha":3}"#,
            r#"BLUT_IDENTITY {"ledger_rows":"2.6"}"#,
            "BLUT_PARAMS [1]",
            "BLUT_ERROR not json",
            r#"BLUT_STATUS {"kind":"telemetry"}"#,
        ] {
            let (passed, said) = lint(&format!("BLUT_CONTRACT 1\n{line}\n"));
            assert!(!passed, "{line}: {said}");
        }
    }
}
