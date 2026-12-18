// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EX-sdk-exp: the wire of `blut exp submit --json`, pinned as a golden.
//!
//! `blut_sdk.Experiment` reads this JSON, and its fake `blut`
//! (`sdk/tests/fixtures/fake_blut/submit_report.json`) is a verbatim copy of
//! `tests/goldens/exp_submit_report_v1.json`; the sdk-parity job fails when
//! the two differ. The report holds every list and the refusal shapes the SDK
//! tells apart. Regenerate with
//! `cargo test --test exp_sdk_goldens -- --ignored regenerate`, only for an
//! intended change, and copy the file to the SDK fixture.

use std::path::PathBuf;

use blut_types::experiment::{SubmitReport, TrialRefusal};

const GOLDEN: &str = "tests/goldens/exp_submit_report_v1.json";

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(GOLDEN)
}

fn report() -> SubmitReport {
    SubmitReport::new()
        .with_queued(vec!["digits.wide.s0".into(), "digits.wide.s1".into()])
        .with_refused(vec![
            (
                "digits.deep.s0".into(),
                TrialRefusal::Budget {
                    projected_gpu_ms: 7_200_000,
                    remaining_gpu_ms: 3_600_000,
                },
            ),
            ("digits.deep.s1".into(), TrialRefusal::NotComparable),
            (
                "digits.slow.s0".into(),
                TrialRefusal::Preflight {
                    codes: vec!["import_error".into()],
                },
            ),
        ])
        .with_awaiting_approval(vec!["digits.wide.s2".into()])
        .with_skipped_done(vec!["digits.conv.s0".into()])
        .with_skipped_live(vec!["digits.conv.s1".into()])
}

/// What `exp submit --json` prints: pretty JSON and a newline.
fn pretty(report: &SubmitReport) -> String {
    format!("{}\n", serde_json::to_string_pretty(report).unwrap())
}

#[test]
fn submit_report_json_is_the_golden() {
    let golden = std::fs::read_to_string(golden_path())
        .unwrap_or_else(|e| panic!("{GOLDEN}: {e}"))
        .replace("\r\n", "\n");
    let actual = pretty(&report());
    assert!(
        golden == actual,
        "{GOLDEN} differs; regenerate it only for an intended change and copy it to \
         sdk/tests/fixtures/fake_blut/submit_report.json.\n--- golden ---\n{golden}\
         --- actual ---\n{actual}--- end ---"
    );
}

#[test]
fn the_golden_reads_back_as_the_report() {
    let text = std::fs::read_to_string(golden_path()).unwrap();
    let back: SubmitReport = serde_json::from_str(&text).unwrap();
    assert_eq!(back, report());
}

#[test]
#[ignore = "writes tests/goldens/exp_submit_report_v1.json"]
fn regenerate_golden() {
    std::fs::write(golden_path(), pretty(&report())).unwrap();
}
