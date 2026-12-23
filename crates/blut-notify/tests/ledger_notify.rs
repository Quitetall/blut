// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Experiment-ledger notifications end to end: the `blut-notify` binary tails
//! `exp-ledger.jsonl` and routes verdicts and champion moves to exec sinks,
//! one declared local and one declared off-box, through the custody
//! chokepoint. The local sink gets each summary; the off-box one gets typed
//! notices only, and none of a verdict or champion move with no admitted
//! scorecard behind it, which every line here is (a backed one:
//! `tailer::tests::a_verdict_leaves_only_with_its_backing_in_the_ledger`).
//! The sinks are `sh` appending stdin to a file, so this is Unix only.
#![cfg(unix)]

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use blut_types::experiment::{
    ChampionChanged, ChampionRef, ChangeCause, Decision, ExpRecord, ExpVerdict, RejectReason,
    StatsLevel, VerdictAction, VerdictRecorded,
};

struct Bench {
    dir: tempfile::TempDir,
}

impl Bench {
    /// Sinks `local` and `remote` (off-box) append each envelope to
    /// `local.out` and `remote.out`. `rules` is appended to the config.
    fn new(rules: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let sink = |name: &str, boundary: &str| {
            let out = dir.path().join(format!("{name}.out"));
            format!(
                "[[sink]]\nname = \"{name}\"\nkind = \"exec\"\nprogram = \"sh\"\n\
                 args = [\"-c\", \"cat >> '{}'; echo >> '{}'\"]\nboundary = \"{boundary}\"\n\n",
                out.display(),
                out.display()
            )
        };
        let config = format!(
            "{}{}{rules}",
            sink("local", "local"),
            sink("remote", "off_box")
        );
        std::fs::write(dir.path().join("notify.toml"), config).unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn ledger(&self) -> PathBuf {
        self.path("exp-ledger.jsonl")
    }

    fn append(&self, text: &str) {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.ledger())
            .unwrap();
        file.write_all(text.as_bytes()).unwrap();
    }

    fn append_record(&self, record: impl Into<ExpRecord>) {
        self.append(&format!(
            "{}\n",
            serde_json::to_string(&record.into()).unwrap()
        ));
    }

    /// `blut-notify --once` with every path in the bench. `ledger` is passed
    /// as `--ledger` when given; `env` is the whole environment besides PATH.
    fn run(&self, ledger: Option<&Path>, env: &[(&str, &Path)], extra: &[&str]) -> Report {
        let mut command = Command::new(env!("CARGO_BIN_EXE_blut-notify"));
        command
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", self.path("home"))
            .arg("--config")
            .arg(self.path("notify.toml"))
            .arg("--once")
            .arg("--jobs-dir")
            .arg(self.path("jobs"))
            .arg("--sla")
            .arg(self.path("sla.jsonl"))
            .arg("--cursor")
            .arg(self.path("state/cursors.json"))
            // A held job's sweep must not run a real `blut`.
            .arg("--cli")
            .arg(self.path("no-blut"))
            .args(extra);
        if let Some(ledger) = ledger {
            command.arg("--ledger").arg(ledger);
        }
        for (name, value) in env {
            command.env(name, value);
        }
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "blut-notify failed: {stderr}");
        Report::parse(&stderr)
    }

    fn run_default(&self) -> Report {
        self.run(Some(&self.ledger()), &[], &[])
    }

    /// The envelopes a sink received, in order.
    fn received(&self, sink: &str) -> Vec<serde_json::Value> {
        match std::fs::read_to_string(self.path(&format!("{sink}.out"))) {
            Ok(text) => text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str(line).unwrap())
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    fn summaries(&self, sink: &str) -> Vec<String> {
        self.received(sink)
            .iter()
            .map(|envelope| envelope["summary"].as_str().unwrap().to_string())
            .collect()
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Report {
    lines: usize,
    matched: usize,
    delivered: usize,
    custody_refused: usize,
    malformed: usize,
}

impl Report {
    fn parse(stderr: &str) -> Self {
        let line = stderr
            .lines()
            .find(|line| line.starts_with("blut-notify: lines="))
            .unwrap_or_else(|| panic!("no report in {stderr:?}"));
        let mut report = Self::default();
        for field in line.trim_start_matches("blut-notify: ").split(' ') {
            let (key, value) = field.split_once('=').unwrap();
            let value: usize = value.parse().unwrap();
            match key {
                "lines" => report.lines = value,
                "matched" => report.matched = value,
                "delivered" => report.delivered = value,
                "custody_refused" => report.custody_refused = value,
                "malformed" => report.malformed = value,
                other => panic!("unknown report field {other}"),
            }
        }
        report
    }
}

const VERDICT_RULE: &str = r#"
[[rule]]
name = "exp-verdict"
source = "ledger"
field = "kind"
equals = "verdict_recorded"
sinks = ["local", "remote"]
"#;

const CHAMPION_RULE: &str = r#"
[[rule]]
name = "champion-moved"
source = "ledger"
field = "kind"
equals = "champion_changed"
sinks = ["local", "remote"]
"#;

const AWAITING_RULE: &str = r#"
[[rule]]
name = "awaiting-approval"
source = "ledger"
field = "kind"
equals = "verdict_recorded"
also = [
  { field = "verdict.decision", equals = "promote" },
  { field = "action", equals = "awaiting_approval" },
]
sinks = ["local"]
"#;

fn verdict(tenant: &str, arm: &str, decision: Decision, action: VerdictAction) -> VerdictRecorded {
    let verdict = ExpVerdict::new(
        "lr-sweep",
        tenant,
        arm,
        format!("fp-{arm}"),
        StatsLevel::Checkpoint,
        "model-0",
        decision,
    );
    VerdictRecorded::new(1_765_000_000, format!("v-{arm}"), verdict, action, "auto")
}

fn champion(tenant: &str) -> ChampionChanged {
    ChampionChanged::new(
        tenant,
        "lr-sweep",
        1_765_000_100,
        "eeg-net",
        ChangeCause::Promote,
        ChampionRef::new("model-9").with_arm(Some("warmup".into())),
        7,
    )
    .with_from(Some(ChampionRef::new("model-0")))
    .with_verdict_id(Some("v-warmup".into()))
}

#[test]
fn verdicts_and_champion_moves_reach_sinks_under_custody() {
    let bench = Bench::new(&format!("{VERDICT_RULE}{CHAMPION_RULE}"));
    bench.append_record(verdict(
        "default",
        "warmup",
        Decision::Promote,
        VerdictAction::Auto,
    ));
    bench.append_record(champion("default"));
    bench.append_record(verdict(
        "clinical/prod",
        "clinic-arm",
        Decision::Promote,
        VerdictAction::Auto,
    ));
    // The tenant is missing: it fails closed to restricted.
    let mut orphan = serde_json::to_value(ExpRecord::from(verdict(
        "default",
        "orphan",
        Decision::Promote,
        VerdictAction::Auto,
    )))
    .unwrap();
    orphan.as_object_mut().unwrap().remove("tenant");
    bench.append(&format!("{orphan}\n"));

    let report = bench.run_default();
    assert_eq!(
        report,
        Report {
            lines: 4,
            matched: 4,
            delivered: 4,
            custody_refused: 4,
            malformed: 0,
        }
    );
    // No scorecard in this ledger backs the verdict, and so the move it
    // names: both are held from the off-box sink.
    let remote = bench.received("remote");
    assert!(remote.is_empty(), "{remote:?}");
    let local = bench.received("local");
    assert_eq!(local.len(), 4, "{local:?}");
    assert_eq!(local[0]["data_class"], "Restricted");
    assert_eq!(local[2]["tenant"], "clinical/prod");
    assert_eq!(local[2]["data_class"], "Restricted");
    assert!(
        local[2]["summary"]
            .as_str()
            .unwrap()
            .contains("arm 'clinic-arm'")
    );
    // Without its tenant the line is no ExpRecord, so it routes on its raw
    // fields with a summary of only its kind and experiment.
    assert_eq!(local[3]["data_class"], "Restricted");
    assert_eq!(local[3]["tenant"], "default");
    assert_eq!(
        local[3]["summary"],
        "rule 'exp-verdict': ledger event verdict_recorded for experiment 'lr-sweep'"
    );
    let remote = serde_json::to_string(&remote).unwrap();
    for text in [
        "clinic-arm",
        "model-9",
        "model-0",
        "v-warmup",
        "eeg-net",
        "promote",
    ] {
        assert!(!remote.contains(text), "{text} in {remote}");
    }
}

#[test]
fn awaiting_approval_fires_only_on_a_full_match() {
    let bench = Bench::new(AWAITING_RULE);
    for (arm, decision, action) in [
        ("auto", Decision::Promote, VerdictAction::Auto),
        (
            "rejected",
            Decision::Reject {
                reasons: vec![RejectReason::NoMeaningfulImprovement],
            },
            VerdictAction::AwaitingApproval,
        ),
        (
            "reported",
            Decision::Reported,
            VerdictAction::AwaitingApproval,
        ),
        (
            "waiting",
            Decision::Promote,
            VerdictAction::AwaitingApproval,
        ),
    ] {
        bench.append_record(verdict("default", arm, decision, action));
    }
    bench.append_record(champion("default"));
    let report = bench.run_default();
    assert_eq!((report.lines, report.matched, report.delivered), (5, 1, 1));
    assert_eq!(
        bench.summaries("local"),
        vec![
            "rule 'awaiting-approval': verdict on experiment 'lr-sweep' arm 'waiting': promote, \
             awaiting approval"
                .to_string()
        ]
    );
}

#[test]
fn reason_text_is_withheld_unless_asked_for() {
    let bench = Bench::new(VERDICT_RULE);
    let reject = || Decision::Reject {
        reasons: vec![RejectReason::GuardrailFail {
            metric: "subject-17 latency".into(),
        }],
    };
    bench.append_record(verdict("default", "a", reject(), VerdictAction::None));
    bench.run_default();
    let summaries = bench.summaries("local");
    assert_eq!(
        summaries,
        vec![
            "rule 'exp-verdict': verdict on experiment 'lr-sweep' arm 'a': reject \
             (reasons withheld: --include-error-text is off)"
                .to_string()
        ]
    );

    bench.append_record(verdict("default", "b", reject(), VerdictAction::None));
    bench.append_record(verdict("clinical/prod", "c", reject(), VerdictAction::None));
    bench.run(Some(&bench.ledger()), &[], &["--include-error-text"]);
    let local = bench.summaries("local");
    assert_eq!(
        local[1],
        "rule 'exp-verdict': verdict on experiment 'lr-sweep' arm 'b': reject \
         — guardrail_fail(metric=subject-17 latency)"
    );
    // The reason text reaches local sinks only; these verdicts have no
    // scorecard behind them, so no notice of them leaves either.
    let remote = bench.received("remote");
    assert!(remote.is_empty(), "{remote:?}");
    assert!(
        !serde_json::to_string(&remote)
            .unwrap()
            .contains("subject-17")
    );
    assert!(
        local[2].ends_with("(reasons withheld: restricted data)"),
        "{}",
        local[2]
    );
    assert!(!local[2].contains("subject-17"));
}

#[test]
fn the_cursor_resumes_and_a_partial_last_line_waits() {
    let bench = Bench::new(VERDICT_RULE);
    bench.append_record(verdict(
        "default",
        "first",
        Decision::Promote,
        VerdictAction::None,
    ));
    let line = serde_json::to_string(&ExpRecord::from(verdict(
        "default",
        "second",
        Decision::Promote,
        VerdictAction::None,
    )))
    .unwrap();
    let (head, tail) = line.split_at(line.len() / 2);
    bench.append(head);
    let first = bench.run_default();
    assert_eq!((first.lines, first.delivered), (1, 1));

    // A new process resumes from the durable cursor: nothing is replayed, and
    // the half-written line still waits.
    let again = bench.run_default();
    assert_eq!((again.lines, again.delivered), (0, 0));

    bench.append(&format!("{tail}\n"));
    let finished = bench.run_default();
    assert_eq!((finished.lines, finished.delivered), (1, 1));
    let local = bench.summaries("local");
    assert_eq!(local.len(), 2);
    assert!(local[1].contains("arm 'second'"), "{}", local[1]);

    // Malformed lines are counted and skipped, never fatal.
    bench.append("not json\n[1,2]\n");
    let malformed = bench.run_default();
    assert_eq!((malformed.malformed, malformed.delivered), (2, 0));
}

#[test]
fn the_default_ledger_is_where_the_engine_writes_it() {
    let bench = Bench::new(VERDICT_RULE);
    let data_dir = bench.path("train-data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let ledger = data_dir.join("exp-ledger.jsonl");
    let line = serde_json::to_string(&ExpRecord::from(verdict(
        "default",
        "env",
        Decision::Promote,
        VerdictAction::None,
    )))
    .unwrap();
    std::fs::write(&ledger, format!("{line}\n")).unwrap();
    let report = bench.run(None, &[("LAMU_TRAIN_DATA_DIR", &data_dir)], &[]);
    assert_eq!((report.lines, report.delivered), (1, 1));

    // Without $LAMU_TRAIN_DATA_DIR: <data_local_dir>/lamu/train-data, which is
    // $XDG_DATA_HOME on Linux.
    if cfg!(target_os = "linux") {
        let xdg = bench.path("xdg");
        let engine_dir = xdg.join("lamu/train-data");
        std::fs::create_dir_all(&engine_dir).unwrap();
        let line = line.replace("'env'", "'xdg'").replace("\"env\"", "\"xdg\"");
        std::fs::write(engine_dir.join("exp-ledger.jsonl"), format!("{line}\n")).unwrap();
        let report = bench.run(None, &[("XDG_DATA_HOME", &xdg)], &[]);
        assert_eq!((report.lines, report.delivered), (1, 1));
        assert!(bench.summaries("local")[1].contains("arm 'xdg'"));
    }
}
