// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! WASM-safe custody and peer-trust policy (ADRs 0061 and 0096).

use serde::{Deserialize, Serialize};

use crate::tenant::Tenant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataClass {
    Public,
    Internal,
    Restricted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrustLevel {
    Anonymous,
    Registered,
    Trusted,
}

/// The file a job directory records its custody in, beside its `tenant`
/// marker: the class the engine's export boundary judged the launch's
/// reads to be (docs/EXPORT_BOUNDARY.md §2.8). A sidecar that relays a job
/// off the box obeys it as well as the tenant.
pub const CUSTODY_MARKER: &str = "custody";

impl DataClass {
    /// The word a custody marker holds.
    pub fn marker(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Internal => "internal",
            Self::Restricted => "restricted",
        }
    }

    /// The class a custody marker's text names, any case, surrounding white
    /// space ignored. Anything else is Restricted (fail closed).
    pub fn from_marker(text: &str) -> Self {
        match text.trim().to_ascii_lowercase().as_str() {
            "public" => Self::Public,
            "internal" => Self::Internal,
            _ => Self::Restricted,
        }
    }

    /// The stricter of `self` and `other`.
    pub fn stricter(self, other: Self) -> Self {
        if class_index(other) > class_index(self) {
            other
        } else {
            self
        }
    }
}

/// The shared custody rule for every transport and sidecar boundary.
pub fn custody_allows_off_box(tenant: &Tenant, data: DataClass) -> bool {
    !tenant.is_restricted() && data != DataClass::Restricted
}

/// The file a job directory records its owning tenant in (ADR 0096).
pub const TENANT_MARKER: &str = "tenant";

/// Job ids minted from this time on (UTC, `YYYYMMDD-HHMMSS`) carry both job
/// markers, [`TENANT_MARKER`] and [`CUSTODY_MARKER`], written by every launch
/// before its run starts. A job without its tenant marker is Restricted to
/// every sidecar ([`JobCustody::of_markers`]), and the engine's export
/// boundary withholds it (D5, docs/EXPORT_BOUNDARY.md). A job without its
/// custody marker is Restricted whenever it was minted: an older one until
/// the engine judges it and writes the marker (`blut lineage reindex`).
pub const MARKER_CUTOVER: &str = "20261223-000000";

/// Whether `job_id` is a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`) minted before
/// [`MARKER_CUTOVER`]: a legacy job, which may lack its markers. Any other
/// name is not.
pub fn minted_before_marker_cutover(job_id: &str) -> bool {
    let bytes = job_id.as_bytes();
    let shaped = bytes.len() == 25
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 15 => *b == b'-',
            _ => b.is_ascii_digit(),
        });
    shaped && job_id[..15] < *MARKER_CUTOVER
}

/// What reading one marker file of a job directory found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerRead<'a> {
    /// There is no such file.
    Missing,
    /// It exists and could not be read.
    Unreadable,
    /// Its text.
    Text(&'a str),
}

impl<'a> MarkerRead<'a> {
    /// What a read of the marker returned (`std::fs::read_to_string`): its
    /// text, `Missing` for `NotFound`, `Unreadable` for any other error. The
    /// caller reads; this crate touches no file.
    pub fn of(read: &'a std::io::Result<String>) -> Self {
        match read {
            Ok(text) => Self::Text(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::Missing,
            Err(_) => Self::Unreadable,
        }
    }
}

/// The custody of one job, as its directory's markers record it: the one
/// rule every sidecar that relays a job off the box (notify, track,
/// metrics) and every engine path that reads a job's recorded custody
/// follows. Sidecars link no engine code, so the markers are the verdict of
/// the engine's export boundary they can read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobCustody {
    /// The job's tenant. `None` when its marker cannot be read, is not a
    /// canonical tenant, or is missing from a job minted from
    /// [`MARKER_CUTOVER`] on.
    pub tenant: Option<Tenant>,
    /// Its data class: what its custody marker records, Restricted when the
    /// tenant is restricted or unknown.
    pub class: DataClass,
}

impl JobCustody {
    /// The custody of `job_id` (its directory's name) from what reading its
    /// tenant and custody markers found.
    ///
    /// - The tenant marker must parse and be canonical
    ///   (`Tenant::parse(t).to_string() == t`, a trailing line break
    ///   allowed); an empty one is not, as the engine refuses it. Missing
    ///   reads as `default` (ADR 0096) only for a job minted before
    ///   [`MARKER_CUTOVER`].
    /// - The custody marker: [`DataClass::from_marker`]. Missing is
    ///   Restricted for every job: one minted before [`MARKER_CUTOVER`]
    ///   stays on the box until the engine's export boundary judges it and
    ///   writes its marker (`blut lineage reindex`).
    ///
    /// Anything else, an unreadable marker included, is Restricted.
    pub fn of_markers(job_id: &str, tenant: MarkerRead<'_>, custody: MarkerRead<'_>) -> Self {
        let legacy = minted_before_marker_cutover(job_id);
        let tenant = match tenant {
            MarkerRead::Text(text) => {
                let label = text.trim_end_matches(['\n', '\r']);
                Tenant::parse(label).filter(|t| !label.is_empty() && t.to_string() == label)
            }
            MarkerRead::Missing if legacy => Some(Tenant::default()),
            MarkerRead::Missing | MarkerRead::Unreadable => None,
        };
        let class = match custody {
            MarkerRead::Text(text) => DataClass::from_marker(text),
            MarkerRead::Missing | MarkerRead::Unreadable => DataClass::Restricted,
        };
        let class = match &tenant {
            Some(t) if !t.is_restricted() => class.stricter(DataClass::Internal),
            _ => DataClass::Restricted,
        };
        Self { tenant, class }
    }

    /// Whether the job may leave the machine: a tenant is known and
    /// [`custody_allows_off_box`] allows it.
    pub fn allows_off_box(&self) -> bool {
        self.tenant
            .as_ref()
            .is_some_and(|tenant| custody_allows_off_box(tenant, self.class))
    }
}

impl TrustLevel {
    pub fn level(self) -> u8 {
        match self {
            Self::Anonymous => 0,
            Self::Registered => 1,
            Self::Trusted => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Anonymous => "anonymous",
            Self::Registered => "registered",
            Self::Trusted => "trusted",
        }
    }
}

/// Transport-independent dispatch policy. Restricted always returns false,
/// even if a deserialized/custom matrix attempts to enable it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DispatchMatrix {
    allowed: [[bool; 3]; 3],
}

impl DispatchMatrix {
    pub fn can_dispatch(&self, data: DataClass, trust: TrustLevel) -> bool {
        if data == DataClass::Restricted {
            return false;
        }
        self.allowed[class_index(data)][trust.level() as usize]
    }

    /// Update the serialized policy cell. Restricted-row values are retained
    /// for wire compatibility, but can never override [`Self::can_dispatch`]'s
    /// fail-closed custody rule.
    pub fn set(&mut self, data: DataClass, trust: TrustLevel, allowed: bool) {
        self.allowed[class_index(data)][trust.level() as usize] = allowed;
    }
}

fn class_index(data: DataClass) -> usize {
    match data {
        DataClass::Public => 0,
        DataClass::Internal => 1,
        DataClass::Restricted => 2,
    }
}

impl Default for DispatchMatrix {
    fn default() -> Self {
        Self {
            allowed: [
                [true, true, true],
                [false, true, true],
                [false, false, false],
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matrix_and_custom_restricted_override() {
        let mut matrix = DispatchMatrix::default();
        assert!(matrix.can_dispatch(DataClass::Public, TrustLevel::Anonymous));
        assert!(!matrix.can_dispatch(DataClass::Internal, TrustLevel::Anonymous));
        assert!(matrix.can_dispatch(DataClass::Internal, TrustLevel::Registered));
        matrix.set(DataClass::Restricted, TrustLevel::Trusted, true);
        assert!(!matrix.can_dispatch(DataClass::Restricted, TrustLevel::Trusted));
    }

    #[test]
    fn trust_order_and_labels_are_stable() {
        assert!(TrustLevel::Anonymous.level() < TrustLevel::Registered.level());
        assert!(TrustLevel::Registered.level() < TrustLevel::Trusted.level());
        assert_eq!(TrustLevel::Anonymous.label(), "anonymous");
        assert_eq!(TrustLevel::Registered.label(), "registered");
        assert_eq!(TrustLevel::Trusted.label(), "trusted");
    }

    #[test]
    fn legacy_serde_variant_spelling_is_unchanged() {
        assert_eq!(
            serde_json::to_string(&DataClass::Restricted).unwrap(),
            r#""Restricted""#
        );
        assert_eq!(
            serde_json::to_string(&TrustLevel::Registered).unwrap(),
            r#""Registered""#
        );
        let mut matrix = DispatchMatrix::default();
        matrix.set(DataClass::Internal, TrustLevel::Anonymous, true);
        let wire = serde_json::to_string(&matrix).unwrap();
        let decoded: DispatchMatrix = serde_json::from_str(&wire).unwrap();
        assert!(decoded.can_dispatch(DataClass::Internal, TrustLevel::Anonymous));
    }

    /// A job minted from the cutover on carries both markers; one without
    /// is Restricted. Every launch path used to write the tenant marker only,
    /// or nothing, and the sidecars read a missing custody marker as
    /// Internal, so such a job's lines left the box whatever it read. A job
    /// minted before the cutover was Internal without one too, whatever it
    /// read, and nothing judged it: it now stays on the box until the engine
    /// writes its marker.
    #[test]
    fn a_job_missing_a_marker_is_restricted() {
        use MarkerRead::{Missing, Text, Unreadable};
        let new = "20261223-000001-000000001";
        let old = "20261222-235959-999999999";
        let open = |job: &str, tenant, custody| {
            JobCustody::of_markers(job, tenant, custody).allows_off_box()
        };
        // Both markers, open: the job may leave, before and after.
        assert!(open(new, Text("research/dev"), Text("internal")));
        assert!(open(old, Text("research/dev"), Text("internal\n")));
        assert!(open(new, Text("default"), Text("public")));
        // A missing custody marker: Restricted, a legacy job's too.
        assert!(!open(new, Text("research/dev"), Missing));
        assert!(!open(old, Text("research/dev"), Missing));
        assert!(!open(old, Missing, Missing));
        // A missing tenant marker: `default` for a legacy job only.
        assert!(!open(new, Missing, Text("internal")));
        assert!(open(old, Missing, Text("internal")));
        assert_eq!(
            JobCustody::of_markers(old, Missing, Missing).tenant,
            Some(Tenant::default())
        );
        // A name that is not a job id is never legacy.
        assert!(!open("j1", Text("research/dev"), Missing));
        assert!(!open("j1", Missing, Text("internal")));
        assert!(open("j1", Text("research/dev"), Text("internal")));
        // An empty tenant marker is refused, as the engine refuses it.
        assert_eq!(
            JobCustody::of_markers(old, Text(""), Text("internal")).tenant,
            None
        );
        // Unreadable, restricted, unparseable or non-canonical: Restricted.
        for (tenant, custody) in [
            (Unreadable, Text("internal")),
            (Text("research/dev"), Unreadable),
            (Text("clinical/prod"), Text("internal")),
            (Text("research/dev"), Text("restricted")),
            (Text("research/dev"), Text("bogus")),
            (Text("a/b/c"), Text("internal")),
            (Text(" research"), Text("internal")),
            (Text(""), Text("internal")),
            (Text("\n"), Text("public")),
        ] {
            assert!(!open(new, tenant, custody), "{tenant:?} {custody:?}");
            assert!(!open(old, tenant, custody), "{tenant:?} {custody:?}");
            assert_eq!(
                JobCustody::of_markers(old, tenant, custody).class,
                DataClass::Restricted
            );
        }
        // The cutover's own second is not legacy.
        assert!(!minted_before_marker_cutover("20261223-000000-000000000"));
        assert!(minted_before_marker_cutover(old));
        assert!(!minted_before_marker_cutover("20261222-23595-9999999999"));
    }

    #[test]
    fn custody_combines_tenant_and_payload_classification() {
        assert!(!custody_allows_off_box(
            &Tenant::parse("clinical/prod").unwrap(),
            DataClass::Public
        ));
        assert!(!custody_allows_off_box(
            &Tenant::parse("research/dev").unwrap(),
            DataClass::Restricted
        ));
        assert!(custody_allows_off_box(
            &Tenant::parse("research/dev").unwrap(),
            DataClass::Internal
        ));
    }
}
