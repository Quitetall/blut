// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The sources a registered dataset was built from, each with its licence.
//!
//! A dataset record declares its sources in its `metadata` object under
//! `"sources"`, beside the `clinical` and `tenant` keys `dataset_registry`
//! already reads:
//!
//! ```json
//! {"sources": [
//!   {"id": "lichess-2026-09", "licence": "CC0-1.0", "sha256": "1de8…", "rows": 120000},
//!   {"id": "gutenberg-33870", "licence": "LicenseRef-public-domain-us"}
//! ]}
//! ```
//!
//! `id` and `licence` are required; `sha256` (of the source's own bytes) and
//! `rows` (how many of the dataset's examples came from it) are optional. Use
//! an SPDX identifier for the licence where one exists: [`check`] compares
//! licences as exact strings. `license` is accepted as a spelling of `licence`.
//!
//! The declaration is checked when the record is written
//! ([`crate::datasets_db::record_from_file`]), so a malformed one is refused by
//! the command that wrote it. A record without the key has **undeclared**
//! sources: its licence is unknown, and [`check`] refuses it whatever licences
//! are allowed.
//!
//! Anything derived from registered datasets inherits their declarations
//! through lineage: [`upstream_licences`] walks an artifact's provenance graph
//! and collects every declaration it passes, and names each upstream input no
//! declaration covers. The model card reports both ([`model_card_with_licences`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};
use crate::lineage_db::{LineageDb, Visibility};
use crate::lineage_report::{CardLicence, CardLicences, LicensedModelCard};

/// The metadata key holding a dataset's declared sources.
pub const SOURCES_KEY: &str = "sources";

/// Longest accepted source id or licence, in bytes.
const MAX_FIELD_LEN: usize = 128;

/// One source of a dataset and the licence its bytes are under.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceLicence {
    /// The source's name, unique within the dataset.
    pub id: String,
    /// The licence, as an SPDX identifier where one exists.
    #[serde(alias = "license")]
    pub licence: String,
    /// SHA-256 of the source's own bytes (lowercase hex), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// How many of the dataset's examples came from this source, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<i64>,
}

/// The sources a record's `metadata` declares: `None` when it declares none
/// (no metadata, or no `sources` key), an error when the declaration is
/// malformed.
pub fn from_metadata(metadata: Option<&str>) -> Result<Option<Vec<SourceLicence>>> {
    let Some(raw) = metadata else {
        return Ok(None);
    };
    let value: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| TrainError::other(format!("dataset metadata is not valid JSON: {e}")))?;
    let Some(declared) = value.get(SOURCES_KEY) else {
        return Ok(None);
    };
    let sources: Vec<SourceLicence> = serde_json::from_value(declared.clone()).map_err(|e| {
        TrainError::other(format!(
            "dataset metadata `{SOURCES_KEY}` must be a list of \
             {{\"id\", \"licence\", \"sha256\"?, \"rows\"?}} objects: {e}"
        ))
    })?;
    validate(&sources)?;
    Ok(Some(sources))
}

/// Refuse a declaration that is empty, repeats an id, or holds a field that
/// cannot be compared or displayed safely.
pub fn validate(sources: &[SourceLicence]) -> Result<()> {
    if sources.is_empty() {
        return Err(TrainError::other(format!(
            "dataset metadata `{SOURCES_KEY}` is empty: declare at least one source, \
             or leave the key out if the sources are unknown"
        )));
    }
    let mut ids = HashSet::new();
    for s in sources {
        if !safe_source_id(&s.id) {
            return Err(TrainError::other(format!(
                "source id {:?} must be 1-{MAX_FIELD_LEN} characters of \
                 [A-Za-z0-9_.:/@+-]",
                s.id
            )));
        }
        if !ids.insert(s.id.as_str()) {
            return Err(TrainError::other(format!(
                "source id '{}' is declared twice",
                s.id
            )));
        }
        if s.licence.is_empty()
            || s.licence.len() > MAX_FIELD_LEN
            || s.licence.trim() != s.licence
            || s.licence.chars().any(char::is_control)
        {
            return Err(TrainError::other(format!(
                "source '{}' licence {:?} must be 1-{MAX_FIELD_LEN} printable characters \
                 with no surrounding whitespace",
                s.id, s.licence
            )));
        }
        if let Some(h) = &s.sha256
            && !(h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        {
            return Err(TrainError::other(format!(
                "source '{}' sha256 must be 64 lowercase hex characters",
                s.id
            )));
        }
        if let Some(rows) = s.rows
            && rows < 0
        {
            return Err(TrainError::other(format!(
                "source '{}' cannot have {rows} rows",
                s.id
            )));
        }
    }
    Ok(())
}

fn safe_source_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_FIELD_LEN
        && id.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '/' | '@' | '+' | '-')
        })
}

/// Fold `--source ID=LICENCE` flags into a record's `metadata` object.
///
/// Returns `metadata` unchanged when there are no flags. Refuses flags beside a
/// `metadata` that already declares sources: one declaration, one place.
pub fn with_cli_sources(metadata: Option<String>, flags: &[String]) -> Result<Option<String>> {
    if flags.is_empty() {
        return Ok(metadata);
    }
    let mut object = match metadata.as_deref() {
        None => serde_json::Map::new(),
        Some(raw) => match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(serde_json::Value::Object(map)) => map,
            Ok(other) => {
                return Err(TrainError::other(format!(
                    "dataset metadata must be a JSON object, got {other}"
                )));
            }
            Err(e) => {
                return Err(TrainError::other(format!(
                    "dataset metadata is not valid JSON: {e}"
                )));
            }
        },
    };
    if object.contains_key(SOURCES_KEY) {
        return Err(TrainError::other(format!(
            "--source given beside a --metadata that already declares `{SOURCES_KEY}`; \
             declare the sources in one place"
        )));
    }
    let mut sources = Vec::with_capacity(flags.len());
    for flag in flags {
        let (id, licence) = flag
            .split_once('=')
            .ok_or_else(|| TrainError::other(format!("--source {flag:?} must be ID=LICENCE")))?;
        sources.push(SourceLicence {
            id: id.to_string(),
            licence: licence.to_string(),
            sha256: None,
            rows: None,
        });
    }
    validate(&sources)?;
    object.insert(
        SOURCES_KEY.into(),
        serde_json::to_value(&sources).expect("source licences serialize"),
    );
    Ok(Some(serde_json::Value::Object(object).to_string()))
}

/// The distinct licences of a declaration, sorted.
pub fn licences_of(sources: &[SourceLicence]) -> Vec<String> {
    sources
        .iter()
        .map(|s| s.licence.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Refuse a dataset whose sources are undeclared or include a licence outside
/// `allowed`. The error names every refused source and its licence.
pub fn check(dataset: &str, sources: Option<&[SourceLicence]>, allowed: &[String]) -> Result<()> {
    let Some(sources) = sources else {
        return Err(TrainError::other(format!(
            "dataset '{dataset}' declares no sources, so its licence is unknown; \
             register it with --source ID=LICENCE or a `{SOURCES_KEY}` metadata list"
        )));
    };
    let refused: Vec<String> = sources
        .iter()
        .filter(|s| !allowed.contains(&s.licence))
        .map(|s| format!("{} ({})", s.id, s.licence))
        .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(TrainError::other(format!(
        "dataset '{dataset}' has sources under licences not allowed: {}; allowed: {}",
        refused.join(", "),
        if allowed.is_empty() {
            "none".to_string()
        } else {
            allowed.join(", ")
        }
    )))
}

/// The licences of everything upstream of the artifact `hash`.
///
/// Walks the provenance graph. Every node whose bytes are a registered
/// dataset with declared sources contributes its sources (as
/// `<dataset>/<source id>`) under their licences, so the result is the union of
/// every declaration upstream. A node's bytes are the registry's when a record
/// holds the content id itself or one of the node's files (the hash bridge,
/// docs/EXPORT_BOUNDARY.md). An input with no recorded inputs of its own that
/// is reached without passing a declaration is listed in `undeclared`: nothing
/// says what licence it is under (the artifact itself, when it has no recorded
/// inputs and no declaration). A declaration covers what lies upstream of it, since
/// whoever registered the derived dataset declared its sources.
///
/// Under [`Visibility::Export`] the graph is the export's, and a record's
/// declaration counts only when the boundary allows the record; the
/// boundary's registry snapshot is read, not `datasets`.
pub fn upstream_licences(
    lineage: &LineageDb,
    datasets: &Connection,
    hash: &str,
    visibility: Visibility<'_>,
) -> Result<CardLicences> {
    let graph = lineage.graph_upstream(hash, visibility)?;
    licences_over(&graph, &|node: &str| {
        records_of(lineage, datasets, node, visibility)
    })
}

/// The records whose declarations count for the node `node`.
fn records_of(
    lineage: &LineageDb,
    datasets: &Connection,
    node: &str,
    visibility: Visibility<'_>,
) -> Result<Vec<crate::datasets_db::DatasetRecord>> {
    match visibility {
        Visibility::All => {
            // Every file any scan recorded is a file of the node, its list
            // complete or not (an older scan's list is not trusted as
            // complete): a declaration reached through one counts, as the
            // boundary's `records_of_content` counts it.
            let mut shas = vec![node.to_string()];
            if lineage.bridge_present()? {
                shas.extend(lineage.recorded_file_digests(node)?);
            }
            let mut out: Vec<crate::datasets_db::DatasetRecord> = Vec::new();
            for sha in shas {
                for record in crate::datasets_db::list_by_sha256(datasets, &sha)? {
                    if !out.iter().any(|r| r.id == record.id) {
                        out.push(record);
                    }
                }
            }
            Ok(out)
        }
        Visibility::Export(boundary) => {
            let mut out = Vec::new();
            for record in boundary.records_of_content(node)? {
                if boundary.allows(crate::export::Subject::Dataset(&record))? {
                    out.push(record);
                }
            }
            Ok(out)
        }
    }
}

/// The licences declared over `graph`, each node's records from `records_of`.
fn licences_over(
    graph: &crate::lineage_report::ProvenanceGraph,
    records_of: &dyn Fn(&str) -> Result<Vec<crate::datasets_db::DatasetRecord>>,
) -> Result<CardLicences> {
    let mut inputs: HashMap<&str, Vec<&str>> = HashMap::new();
    for (from, to) in &graph.edges {
        inputs.entry(to.as_str()).or_default().push(from.as_str());
    }

    // Declarations, keyed by content hash. Several records may hold the same
    // bytes under different names; each one's declaration counts.
    let mut declared: HashMap<&str, Vec<(String, SourceLicence)>> = HashMap::new();
    for node in &graph.nodes {
        for record in records_of(&node.content_hash)? {
            if let Some(sources) = from_metadata(record.metadata.as_deref())? {
                declared
                    .entry(node.content_hash.as_str())
                    .or_default()
                    .extend(sources.into_iter().map(|s| (record.name.clone(), s)));
            }
        }
    }

    let mut by_licence: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for entries in declared.values() {
        for (dataset, source) in entries {
            by_licence
                .entry(source.licence.clone())
                .or_default()
                .insert(format!("{dataset}/{}", source.id));
        }
    }

    // Upstream from the artifact, stopping at declarations: an input reached
    // this way reaches the artifact by a path no declaration covers.
    let root = graph.root.to_lowercase();
    let mut undeclared = BTreeSet::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut stack: Vec<&str> = vec![root.as_str()];
    while let Some(node) = stack.pop() {
        if !seen.insert(node) || declared.contains_key(node) {
            continue;
        }
        match inputs.get(node) {
            Some(parents) => stack.extend(parents.iter().copied()),
            None => {
                undeclared.insert(node.to_string());
            }
        }
    }

    Ok(CardLicences::new(
        by_licence
            .into_iter()
            .map(|(licence, sources)| CardLicence::new(licence, sources.into_iter().collect()))
            .collect(),
        undeclared.into_iter().collect(),
    ))
}

/// The model card of `hash` ([`LineageDb::model_card`]) with the licences
/// declared upstream of it ([`upstream_licences`]), through `visibility`.
/// The one builder of a licensed card: `blut lineage card` and the web card
/// both use it (through [`crate::export::ExportBoundary::card`]).
pub fn model_card_with_licences(
    lineage: &LineageDb,
    datasets: &Connection,
    hash: &str,
    visibility: Visibility<'_>,
) -> Result<Option<LicensedModelCard>> {
    let Some(card) = lineage.model_card(hash, visibility)? else {
        return Ok(None);
    };
    let licences = upstream_licences(lineage, datasets, &card.content.model_hash, visibility)?;
    Ok(Some(LicensedModelCard::new(card, licences)))
}

/// The licensed card of `hash` under an export, whose boundary holds the
/// registry it reads.
pub(crate) fn licensed_card(
    lineage: &LineageDb,
    hash: &str,
    visibility: Visibility<'_>,
) -> Result<Option<LicensedModelCard>> {
    let Some(card) = lineage.model_card(hash, visibility)? else {
        return Ok(None);
    };
    let graph = lineage.graph_upstream(&card.content.model_hash, visibility)?;
    let Visibility::Export(boundary) = visibility else {
        return Err(TrainError::other(
            "a licensed card without an export boundary needs the dataset registry",
        ));
    };
    let licences = licences_over(&graph, &|node: &str| {
        let mut out = Vec::new();
        for record in boundary.records_of_content(node)? {
            if boundary.allows(crate::export::Subject::Dataset(&record))? {
                out.push(record);
            }
        }
        Ok(out)
    })?;
    // Its hashes are taken over what the export shows: redacted after
    // hashing, a card would not verify, and its hash would depend on what
    // the export withholds.
    let card = boundary.card_as_shown(&LicensedModelCard::new(card, licences))?;
    Ok(Some(card))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(id: &str, licence: &str) -> SourceLicence {
        SourceLicence {
            id: id.into(),
            licence: licence.into(),
            sha256: None,
            rows: None,
        }
    }

    /// A file list an older scan recorded (`scanner` 1: every list after
    /// the migration until `blut lineage reindex`, and for good when the
    /// job directory is gone) is not trusted as complete, but each file on
    /// it is the artifact's: the declaration of a record of one of them
    /// counts. Read only from the trusted list, a restrictive licence was
    /// dropped from the card.
    #[test]
    fn a_declaration_reached_through_an_older_scans_file_counts() {
        use crate::lineage_db::{ArtifactRow, EdgeRow, FileDigestRow, LineageDb, RunRow};
        let h = |c: char| c.to_string().repeat(64);
        let file = |c: char| format!("f{}", c.to_string().repeat(63));
        let td = tempfile::tempdir().unwrap();
        let lineage = LineageDb::open_at(td.path().join("lineage.db")).unwrap();
        lineage
            .record_run(&RunRow {
                job_id: "job".into(),
                recipe: "train".into(),
                tenant: "research/dev".into(),
                ..Default::default()
            })
            .unwrap();
        lineage.record_run_scan("job", true, &[]).unwrap();
        for (idx, stage, c) in [(0, "load", 'a'), (1, "mix", 'm')] {
            lineage
                .record_artifact(&ArtifactRow {
                    job_id: "job".into(),
                    stage_idx: idx,
                    stage_name: stage.into(),
                    content_hash: h(c),
                    kind: "dataset.jsonl".into(),
                    schema_ver: 1,
                    sidecar_path: None,
                    produced_unix: Some(1000 + idx),
                })
                .unwrap();
        }
        lineage
            .record_artifact_digests(&h('a'), &[FileDigestRow::new("data.jsonl", file('a'))])
            .unwrap();
        lineage
            .record_edge(&EdgeRow {
                job_id: "job".into(),
                to_idx: 1,
                input_hash: h('a'),
                output_hash: h('m'),
            })
            .unwrap();
        let datasets = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        for (name, sha, licence) in [
            ("corpus", file('a'), "CC0-1.0"),
            ("ward", file('m'), "CC-BY-NC-4.0"),
        ] {
            let path = td.path().join(format!("{name}.jsonl"));
            std::fs::write(&path, "{\"text\":\"x\"}\n").unwrap();
            let metadata =
                format!(r#"{{"sources":[{{"id":"{name}-src","licence":"{licence}"}}]}}"#);
            let mut record =
                crate::datasets_db::record_from_jsonl(name, &path, "jsonl", Some(metadata))
                    .unwrap();
            record.sha256 = sha;
            crate::datasets_db::add(&datasets, &record).unwrap();
        }
        let licences = |lineage: &LineageDb| {
            upstream_licences(lineage, &datasets, &h('m'), Visibility::All)
                .unwrap()
                .licences
                .into_iter()
                .map(|l| l.licence)
                .collect::<Vec<_>>()
        };
        lineage
            .record_artifact_digests_as(&h('m'), &[FileDigestRow::new("data.jsonl", file('m'))], 1)
            .unwrap();
        assert_eq!(lineage.file_digests(&h('m')).unwrap(), None);
        assert_eq!(licences(&lineage), ["CC-BY-NC-4.0", "CC0-1.0"]);
        lineage
            .record_artifact_digests(&h('m'), &[FileDigestRow::new("data.jsonl", file('m'))])
            .unwrap();
        assert_eq!(licences(&lineage), ["CC-BY-NC-4.0", "CC0-1.0"]);
    }

    #[test]
    fn metadata_without_sources_is_undeclared() {
        assert_eq!(from_metadata(None).unwrap(), None);
        assert_eq!(from_metadata(Some(r#"{"clinical":false}"#)).unwrap(), None);
    }

    #[test]
    fn a_declaration_parses_with_either_spelling() {
        let got = from_metadata(Some(
            r#"{"sources":[{"id":"a","licence":"CC0-1.0","rows":3},
                           {"id":"b","license":"MIT"}]}"#,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(got[0].licence, "CC0-1.0");
        assert_eq!(got[0].rows, Some(3));
        assert_eq!(got[1].licence, "MIT");
    }

    #[test]
    fn malformed_declarations_are_refused() {
        for (bad, why) in [
            (r#"{"sources":[]}"#, "empty"),
            (r#"{"sources":{"id":"a"}}"#, "must be a list"),
            (r#"{"sources":[{"id":"a"}]}"#, "must be a list"),
            (
                r#"{"sources":[{"id":"a","licence":"MIT","url":"x"}]}"#,
                "must be a list",
            ),
            (r#"{"sources":[{"id":"a","licence":""}]}"#, "printable"),
            (r#"{"sources":[{"id":"a","licence":" MIT"}]}"#, "printable"),
            (r#"{"sources":[{"id":"a b","licence":"MIT"}]}"#, "source id"),
            (
                r#"{"sources":[{"id":"a","licence":"MIT"},{"id":"a","licence":"MIT"}]}"#,
                "twice",
            ),
            (
                r#"{"sources":[{"id":"a","licence":"MIT","sha256":"ABC"}]}"#,
                "sha256",
            ),
            (
                r#"{"sources":[{"id":"a","licence":"MIT","rows":-1}]}"#,
                "rows",
            ),
        ] {
            let err = from_metadata(Some(bad)).unwrap_err().to_string();
            assert!(err.contains(why), "{bad}: {err}");
        }
    }

    #[test]
    fn cli_flags_fold_into_metadata() {
        let meta = with_cli_sources(
            Some(r#"{"clinical":false}"#.into()),
            &["lichess=CC0-1.0".into(), "book=LicenseRef-pd".into()],
        )
        .unwrap();
        let sources = from_metadata(meta.as_deref()).unwrap().unwrap();
        assert_eq!(
            sources,
            vec![
                source("lichess", "CC0-1.0"),
                source("book", "LicenseRef-pd")
            ]
        );
        assert!(meta.unwrap().contains(r#""clinical":false"#));
        assert_eq!(with_cli_sources(None, &[]).unwrap(), None);
    }

    #[test]
    fn cli_flags_refuse_a_second_declaration_and_bad_syntax() {
        let err = with_cli_sources(
            Some(r#"{"sources":[{"id":"a","licence":"MIT"}]}"#.into()),
            &["b=MIT".into()],
        )
        .unwrap_err();
        assert!(err.to_string().contains("one place"), "{err}");
        let err = with_cli_sources(None, &["no-equals".into()]).unwrap_err();
        assert!(err.to_string().contains("ID=LICENCE"), "{err}");
    }

    #[test]
    fn check_passes_allowed_and_refuses_the_rest() {
        let sources = [source("a", "CC0-1.0"), source("b", "CC-BY-SA-4.0")];
        check("d", Some(&sources[..1]), &["CC0-1.0".into()]).unwrap();
        let err = check("d", Some(&sources), &["CC0-1.0".into()])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("b (CC-BY-SA-4.0)") && !err.contains("a (CC0"),
            "{err}"
        );
        let err = check("d", Some(&sources[..1]), &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("allowed: none"), "{err}");
    }

    #[test]
    fn check_refuses_undeclared_sources_whatever_is_allowed() {
        let err = check("d", None, &["CC0-1.0".into()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("licence is unknown"), "{err}");
    }

    #[test]
    fn licences_are_distinct_and_sorted() {
        let sources = [
            source("a", "MIT"),
            source("b", "CC0-1.0"),
            source("c", "MIT"),
        ];
        assert_eq!(licences_of(&sources), vec!["CC0-1.0", "MIT"]);
    }
}
