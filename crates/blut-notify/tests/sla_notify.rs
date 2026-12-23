// SPDX-License-Identifier: AGPL-3.0-or-later
// The ADR 0094 acceptance gate (SLA/notify half): a forced max_runtime breach
// for a RESTRICTED run produces an sla.jsonl row and EXACTLY ONE redacted
// (PHI-free) notification through a local sink — and that same restricted
// breach is REFUSED at an off-box sink (clinical content never leaves the box).

use blut_notify::custody::Custodian;
use blut_notify::{
    NotificationEnvelope, NotifySink, Payload, SinkBoundary, notify_breaches, read_breaches,
};
use blut_types::sla::{SlaBreach, SlaKind};
use blut_types::trust::DataClass;

/// Captures every envelope it is handed so the test can inspect the payload.
struct CapturingSink {
    boundary: SinkBoundary,
    seen: Vec<NotificationEnvelope>,
}

impl NotifySink for CapturingSink {
    fn boundary(&self) -> SinkBoundary {
        self.boundary
    }
    fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
        match payload {
            Payload::Local(envelope) => self.seen.push(envelope.clone()),
            Payload::OffBox(_) => panic!("a restricted breach reached an off-box sink"),
        }
        Ok(())
    }
}

#[test]
fn sla_breach_writes_a_row_and_notifies_once_redacted() {
    let td = tempfile::tempdir().unwrap();
    let sla_path = td.path().join("sla.jsonl");

    // A forced max_runtime breach on a RESTRICTED (clinical) run. The producer
    // (`blut schedule sla check`) writes a PHI-FREE summary — job id + seconds only.
    let breach = SlaBreach {
        rule: "clinical-cap-1h".into(),
        kind: SlaKind::MaxRuntime,
        job_id: "job-eeg-77".into(),
        tenant: "clinical/prod".into(),
        data_class: DataClass::Restricted,
        observed_secs: 4200,
        limit_secs: 3600,
        summary: "max_runtime breach on job job-eeg-77: 4200s vs limit 3600s".into(),
        detected_unix: 1_700_000_000,
        admitted: false,
    };
    // Write the sla.jsonl row (proving the shared keystone format round-trips
    // from producer to consumer).
    {
        use std::io::Write as _;
        let mut f = std::fs::File::create(&sla_path).unwrap();
        writeln!(f, "{}", breach.to_line()).unwrap();
    }

    // The row exists and parses back.
    let breaches = read_breaches(&sla_path).unwrap();
    assert_eq!(breaches.len(), 1, "one sla.jsonl row");
    assert_eq!(breaches[0], breach);

    // LOCAL sink: exactly one notification, and its payload is PHI-free.
    let mut local = CapturingSink {
        boundary: SinkBoundary::Local,
        seen: Vec::new(),
    };
    let jobs = td.path().join("jobs");
    let mut custodian = Custodian::new(Some(td.path().to_path_buf()));
    let delivered = notify_breaches(&mut local, &breaches, &jobs, &mut custodian).unwrap();
    assert_eq!(
        delivered, 1,
        "exactly one redacted notification for the breach"
    );
    assert_eq!(local.seen.len(), 1);
    let payload = &local.seen[0];
    assert!(payload.tenant.is_restricted());
    assert_eq!(payload.summary, breach.summary);
    assert!(
        !payload.summary.contains("patient") && !payload.summary.contains("name"),
        "the notification must be PHI-free"
    );

    // OFF-BOX sink: the SAME restricted breach is refused — 0 delivered, and the
    // sink is never even handed the payload (custody chokepoint, fail-closed).
    let mut offbox = CapturingSink {
        boundary: SinkBoundary::OffBox,
        seen: Vec::new(),
    };
    let delivered_off = notify_breaches(&mut offbox, &breaches, &jobs, &mut custodian).unwrap();
    assert_eq!(delivered_off, 0, "a restricted breach never leaves the box");
    assert!(offbox.seen.is_empty(), "off-box sink saw no payload");
}

#[test]
fn notifier_daemon_tails_sla_rule_once_into_exec_sink() {
    let td = tempfile::tempdir().unwrap();
    let sla_path = td.path().join("sla.jsonl");
    let output = td.path().join("delivered.jsonl");
    let breach = SlaBreach {
        rule: "cap".into(),
        kind: SlaKind::MaxRuntime,
        job_id: "job-1".into(),
        tenant: "shared".into(),
        data_class: DataClass::Internal,
        observed_secs: 20,
        limit_secs: 10,
        summary: "max_runtime breach on job job-1: 20s vs limit 10s".into(),
        detected_unix: 100,
        admitted: false,
    };
    std::fs::write(&sla_path, format!("{}\n", breach.to_line())).unwrap();
    // The sink appends its stdin to `output`. The path is its own argument in
    // a TOML literal string, so a Windows path's backslashes stay literal.
    #[cfg(unix)]
    let (program, script) = ("/bin/sh", r#"cat >> "$0""#);
    #[cfg(windows)]
    let (program, script) = (
        "python",
        "import sys; open(sys.argv[1], 'a').write(sys.stdin.read())",
    );
    #[cfg(unix)]
    let program_args = format!("'-c', '{script}'");
    #[cfg(windows)]
    let program_args = format!("'-c', \"{script}\"");
    let config = blut_notify::config::NotifyConfig::parse(&format!(
        r#"
[[sink]]
name = "local"
kind = "exec"
program = "{program}"
args = [{program_args}, '{}']
boundary = "local"

[[rule]]
name = "sla-cap"
source = "sla"
field = "rule"
equals = "cap"
sinks = ["local"]
"#,
        output.display()
    ))
    .unwrap();
    let mut notifier =
        blut_notify::tailer::Notifier::open(config, td.path().join("cursor.json")).unwrap();
    let first = notifier
        .run_once(&td.path().join("jobs"), &sla_path)
        .unwrap();
    assert_eq!(first.delivered, 1);
    let delivered = std::fs::read_to_string(&output).unwrap();
    assert_eq!(delivered.lines().count(), 1);
    assert!(delivered.contains("sla-cap"));

    let second = notifier
        .run_once(&td.path().join("jobs"), &sla_path)
        .unwrap();
    assert_eq!(second.delivered, 0, "durable cursor prevents a duplicate");
    assert_eq!(std::fs::read_to_string(output).unwrap().lines().count(), 1);
}
