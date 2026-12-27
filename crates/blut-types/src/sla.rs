// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SLA breach wire type (ADR 0094) — the record the engine's `blut schedule sla check`
//! writes to `sla.jsonl` and the `blut-notify` sidecar reads to route alerts.
//! Lives in the keystone so producer (engine, lineage-DB reader) and consumer
//! (notify sidecar) share ONE definition; a schema change breaks both compiles.
//!
//! Custody: `summary` is the ONLY human-facing text and MUST be PHI-free — the
//! producer writes a redacted one-liner (e.g. "run late by 42s"), never patient
//! content, because a `restricted` breach can still notify a LOCAL sink (ADR
//! 0061/0096). Whether a breach may leave the box is `admitted`, the
//! producer's export-boundary judgement of its job; `data_class` is
//! Restricted on every breach the producer judged, so a reader from before
//! `admitted` keeps the breach on the box (docs/EXPORT_BOUNDARY.md §5.4).

use serde::{Deserialize, Serialize};

use crate::trust::DataClass;

/// Which SLA the run violated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlaKind {
    /// Ran longer than `max_runtime` allowed.
    MaxRuntime,
    /// Missed a wall-clock `deadline`.
    Deadline,
    /// Consumed/produced data older than the `freshness` window.
    Freshness,
}

impl SlaKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SlaKind::MaxRuntime => "max_runtime",
            SlaKind::Deadline => "deadline",
            SlaKind::Freshness => "freshness",
        }
    }
}

/// One SLA violation — a line of `sla.jsonl`. A breach is itself an event that
/// may notify or re-trigger; `summary` is redacted at the producer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlaBreach {
    /// The rule name that fired (from the SLA rule file).
    pub rule: String,
    pub kind: SlaKind,
    pub job_id: String,
    /// Owning tenant (`project[/domain]`); drives the off-box custody rule.
    pub tenant: String,
    /// Data classification of the breached run. The producer writes
    /// Restricted on every breach it judges, admitted or not: an older
    /// notifier acts on this field alone, and sends a non-Restricted
    /// breach's summary off the box.
    pub data_class: DataClass,
    /// Observed value (seconds for runtime/deadline/freshness).
    pub observed_secs: i64,
    /// The limit that was exceeded (seconds).
    pub limit_secs: i64,
    /// PHI-FREE one-liner (redacted at the producer — never patient content).
    pub summary: String,
    /// Unix seconds the breach was detected.
    pub detected_unix: i64,
    /// The producer's export boundary admitted the breach's job
    /// (`ExportBoundary::admit_job`). Written only when true: a reader from
    /// before this field refuses such a line (`deny_unknown_fields`), so it
    /// never sends the breach off the box. A breach without it stays on the
    /// box.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub admitted: bool,
}

impl SlaBreach {
    /// Serialize to one `sla.jsonl` line (no trailing newline).
    pub fn to_line(&self) -> String {
        // Infallible: every field is a plain serde scalar/enum.
        serde_json::to_string(self).expect("SlaBreach serializes")
    }

    /// Parse one `sla.jsonl` line.
    pub fn from_line(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line)
    }
}

/// What leaves the box for an SLA breach (docs/EXPORT_BOUNDARY.md §8): its
/// rule, kind, job and the two numbers, typed. The breach's summary stays
/// on the box (G2). Only [`SlaNotice::of`] makes one, for a job a sidecar's
/// `JobCustody::of_record` admitted.
#[derive(Debug, Serialize, crate::cloud::Classified)]
pub struct SlaNotice {
    /// The rule that fired, when its name is a `Name`.
    rule: crate::cloud::Name<crate::cloud::Ident>,
    /// The kind of SLA.
    kind: crate::cloud::Word,
    /// The job in breach.
    job: crate::trust::SidecarJob,
    /// What was observed, in seconds.
    observed: crate::cloud::Measure<i64>,
    /// The limit, in seconds.
    limit: crate::cloud::Measure<i64>,
}

impl SlaNotice {
    /// The notice of `breach` for `job`: `None` unless `job` is the
    /// breach's job, the breach's tenant (canonical) is the job's, the
    /// producer admitted the breach's job, and its rule's name is a `Name`
    /// (O10).
    pub fn of(job: crate::trust::SidecarJob, breach: &SlaBreach) -> Option<Self> {
        if job.id() != breach.job_id
            || !breach.admitted
            || breach.tenant != job.tenant().to_string()
        {
            return None;
        }
        let kind = match breach.kind {
            SlaKind::MaxRuntime => crate::word!("max_runtime"),
            SlaKind::Deadline => crate::word!("deadline"),
            SlaKind::Freshness => crate::word!("freshness"),
        };
        Some(Self {
            rule: crate::cloud::Name::parse(&breach.rule)?,
            kind,
            job,
            observed: crate::cloud::Measure::of_line(breach.observed_secs),
            limit: crate::cloud::Measure::of_line(breach.limit_secs),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::SidecarJob;

    fn breach(job: &str, tenant: &str, rule: &str, admitted: bool) -> SlaBreach {
        SlaBreach {
            rule: rule.into(),
            kind: SlaKind::Deadline,
            job_id: job.into(),
            tenant: tenant.into(),
            data_class: DataClass::Restricted,
            observed_secs: 90,
            limit_secs: 60,
            summary: "deadline breach on job j (patient Alice, /srv/clinical)".into(),
            detected_unix: 7,
            admitted,
        }
    }

    /// G2: what leaves the box for a breach is its rule, kind, job and two
    /// numbers, typed. The summary stays on the box, and a notice is made
    /// only for the breach's own job, in its own tenant, that the producer
    /// admitted.
    #[test]
    fn an_sla_notice_is_typed_and_carries_no_summary() {
        let job = || SidecarJob::for_tests("20270101-000000-000000001");
        let open = breach("20270101-000000-000000001", "default", "nightly", true);
        let notice = SlaNotice::of(job(), &open).unwrap();
        let json = crate::cloud::gatekeeper::to_string(&notice).unwrap();
        assert_eq!(
            json,
            r#"{"rule":"nightly","kind":"deadline","job":"20270101-000000-000000001","observed":90,"limit":60}"#
        );
        for held in [
            breach("20270101-000000-000000002", "default", "nightly", true),
            breach("20270101-000000-000000001", "research/dev", "nightly", true),
            breach("20270101-000000-000000001", "default", "nightly", false),
            breach("20270101-000000-000000001", "default", "Ward 7 ICU", true),
            breach("20270101-000000-000000001", " default", "nightly", true),
        ] {
            assert!(SlaNotice::of(job(), &held).is_none(), "{held:?}");
        }
    }

    #[test]
    fn breach_line_roundtrips() {
        let b = SlaBreach {
            rule: "nightly-deadline".into(),
            kind: SlaKind::MaxRuntime,
            job_id: "job-123".into(),
            tenant: "clinical/prod".into(),
            data_class: DataClass::Restricted,
            observed_secs: 4200,
            limit_secs: 3600,
            summary: "run late by 600s".into(),
            detected_unix: 1_700_000_000,
            admitted: false,
        };
        let line = b.to_line();
        assert_eq!(SlaBreach::from_line(&line).unwrap(), b);
        // The redacted summary carries no patient content by construction.
        assert!(!line.contains("patient"));
        // `admitted` is written only when true; a reader from before it
        // (`deny_unknown_fields`) refuses an admitted breach whole.
        assert!(!line.contains("admitted"));
        let admitted = SlaBreach {
            admitted: true,
            ..b
        }
        .to_line();
        assert!(admitted.contains(r#""admitted":true"#));
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct Before {
            rule: String,
            kind: SlaKind,
            job_id: String,
            tenant: String,
            data_class: DataClass,
            observed_secs: i64,
            limit_secs: i64,
            summary: String,
            detected_unix: i64,
        }
        assert!(serde_json::from_str::<Before>(&line).is_ok());
        assert!(serde_json::from_str::<Before>(&admitted).is_err());
    }
}
