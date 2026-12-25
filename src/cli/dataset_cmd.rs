// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut dataset`: ingest, licences and the catalog projection.

use super::*;

/// The hits of `dataset catalog search --cloud --json`.
#[derive(serde::Serialize, blut_types::cloud::Classified)]
struct CloudHits {
    hits: Vec<crate::export::cloud::CatalogEntry>,
}

/// `blut dataset catalog search --cloud`: an export. Every store is read
/// read-only (an export changes nothing; a missing registry or index stays
/// missing), the boundary decides which entries exist at all and which
/// producer and consumers each shows ([`crate::export::cloud::catalog`]),
/// and a query matches what an entry shows and the tags of its record.
fn run_catalog_search_cloud(query: &str, json: bool) -> Result<()> {
    use crate::catalog;
    let refused = || anyhow!("{}", crate::export::EXPORT_REFUSED);
    let q = catalog::CatalogQuery::parse(query).map_err(|e| anyhow!("{e}"))?;
    let (lineage, stores) = super::lineage::export_stores()?;
    let boundary = crate::export::ExportBoundary::open(&lineage, &stores).map_err(|_| refused())?;
    let tags = catalog::open_tags_read_only(&catalog::catalog_db_path().map_err(|_| refused())?)
        .map_err(|_| refused())?;
    let mut hits = Vec::new();
    for projected in boundary.catalog().map_err(|_| refused())? {
        // Each entry matches with its own record's tags: they are stored
        // under the full record name (`name@version`).
        let entry_tags = match &tags {
            Some(tags) => catalog::tags_for(tags, &projected.record.name).map_err(|_| refused())?,
            None => Vec::new(),
        };
        if projected.matches(&q, &entry_tags) {
            hits.push(projected.entry);
        }
    }
    let hits = CloudHits { hits };
    if json {
        json_out::emit_export(blut_types::word!("blut.catalog-search/v1"), &hits)?;
    } else {
        // The query is not echoed: it is the reader's text, not the export's.
        json_out::print_cloud(crate::export::cloud::Rendered::of(&hits, render_cloud_hits))?;
    }
    Ok(())
}

/// The text of the cloud catalog's hits.
fn render_cloud_hits(hits: &CloudHits) -> String {
    use std::fmt::Write as _;
    if hits.hits.is_empty() {
        return "no catalog entries match that query\n".to_string();
    }
    let mut out = String::new();
    for e in &hits.hits {
        let name = match &e.version {
            Some(v) => format!("{}@{}", e.name.as_str(), v.as_str()),
            None => e.name.as_str().to_string(),
        };
        let hash = e.hash.as_str();
        writeln!(
            out,
            "{name:<24} {:<8} modality={} fs={} kind={}",
            hash.get(..8).unwrap_or(hash),
            e.schema.modality.as_ref().map_or("-", |m| m.as_str()),
            e.schema
                .fs
                .map_or_else(|| "-".to_string(), |f| f.get().to_string()),
            e.kind.as_str(),
        )
        .expect("write to String");
    }
    out
}

/// `blut dataset catalog {rebuild,search,show,tag}` (ADRs 0100 and 0170) — a
/// read-only projection over the datasets registry + lineage, with persisted
/// tags.
pub(super) fn run_catalog_cmd(cmd: CatalogCommand) -> Result<()> {
    use crate::catalog;
    // The export reads every store read-only, before anything below opens
    // (and creates) them for writing.
    if let CatalogCommand::Search {
        query,
        cloud: true,
        json,
    } = &cmd
    {
        return run_catalog_search_cloud(query, *json);
    }
    let datasets = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
    let lineage = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let tags = catalog::open_tags(&catalog::catalog_db_path().map_err(|e| anyhow!("{e}"))?)
        .map_err(|e| anyhow!("{e}"))?;

    match cmd {
        CatalogCommand::Rebuild { json } => {
            // Re-project + verify each entry against its source manifest.
            let records = crate::datasets_db::list(&datasets).map_err(|e| anyhow!("{e}"))?;
            let mut n = 0usize;
            for r in &records {
                let entry = catalog::project(r, &lineage).map_err(|e| anyhow!("{e}"))?;
                catalog::verify_consistency(&entry, r).map_err(|e| anyhow!("{e}"))?;
                n += 1;
            }
            if json {
                return json_out::emit(
                    "blut.catalog-rebuild-result/v1",
                    serde_json::json!({ "entries": n }),
                );
            }
            println!(
                "catalog: {n} entr{} projected + verified",
                if n == 1 { "y" } else { "ies" }
            );
            Ok(())
        }
        CatalogCommand::Search { query, json, .. } => {
            let q = catalog::CatalogQuery::parse(&query).map_err(|e| anyhow!("{e}"))?;
            // Each entry matches with its own record's tags: they are stored
            // under the full record name (`name@version`), which the entry
            // splits, so a lookup by the entry's name found another record's.
            let tags_of =
                |record: &crate::datasets_db::DatasetRecord| catalog::tags_for(&tags, &record.name);
            let mut hits = Vec::new();
            for record in crate::datasets_db::list(&datasets).map_err(|e| anyhow!("{e}"))? {
                let entry = catalog::project(&record, &lineage).map_err(|e| anyhow!("{e}"))?;
                let entry_tags = tags_of(&record).map_err(|e| anyhow!("{e}"))?;
                if q.matches(&entry, &entry_tags) {
                    hits.push(entry);
                }
            }
            if json {
                json_out::emit_list("blut.catalog-search/v1", "hits", &hits)?;
            } else {
                print!(
                    "{}",
                    render_catalog_hits(&query, &hits.iter().collect::<Vec<_>>())
                );
            }
            Ok(())
        }
        CatalogCommand::Show { name, json } => {
            let record = resolve_catalog_record(&datasets, &name)?;
            // A local view: `show` names restricted entries too.
            let entry = catalog::project(&record, &lineage).map_err(|e| anyhow!("{e}"))?;
            // Fail-closed consistency: a drifted schema is an error, not a serve.
            catalog::verify_consistency(&entry, &record).map_err(|e| anyhow!("{e}"))?;
            let entry_tags = catalog::tags_for(&tags, &entry.name).map_err(|e| anyhow!("{e}"))?;
            let licences = crate::dataset_sources::from_metadata(record.metadata.as_deref())
                .map_err(|e| anyhow!("{e}"))?
                .map(|s| crate::dataset_sources::licences_of(&s));
            if json {
                json_out::emit(
                    "blut.catalog-entry/v1",
                    serde_json::json!({
                        "entry": entry,
                        "tags": entry_tags,
                        "licences": licences,
                    }),
                )?;
            } else {
                println!(
                    "name       : {}{}",
                    entry.name,
                    entry
                        .version
                        .as_ref()
                        .map(|v| format!("@{v}"))
                        .unwrap_or_default()
                );
                println!("kind       : {}", entry.kind);
                println!("hash       : {}", entry.hash);
                println!(
                    "modality   : {}",
                    entry.schema.modality.as_deref().unwrap_or("-")
                );
                println!(
                    "fs         : {}",
                    entry
                        .schema
                        .fs
                        .map(|f| f.to_string())
                        .unwrap_or_else(|| "-".into())
                );
                println!(
                    "channels   : {}",
                    entry
                        .schema
                        .channels
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "-".into())
                );
                println!("clinical   : {}", entry.clinical);
                println!(
                    "licences   : {}",
                    licences
                        .as_ref()
                        .map(|l| l.join(", "))
                        .unwrap_or_else(|| "undeclared".into())
                );
                println!(
                    "produced_by: {}",
                    entry.produced_by.as_deref().unwrap_or("-")
                );
                println!("consumers  : {}", entry.consumers.len());
                println!("tags       : {}", entry_tags.join(", "));
            }
            Ok(())
        }
        CatalogCommand::Tag { name, tag, json } => {
            // Tag a dataset that exists: a typo used to create a tag on a name
            // nothing would ever match, and print success.
            let record = resolve_catalog_record(&datasets, &name)?;
            catalog::add_tag(&tags, &record.name, &tag).map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.catalog-tag-result/v1",
                    serde_json::json!({ "name": record.name, "tag": tag }),
                );
            }
            println!("tagged {} += {tag}", record.name);
            Ok(())
        }
    }
}

/// The text `dataset catalog search` prints for `hits`.
fn render_catalog_hits(query: &str, hits: &[&crate::catalog::CatalogEntry]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if hits.is_empty() {
        writeln!(out, "no catalog entries match {query:?}").expect("write to String");
        return out;
    }
    for e in hits {
        let fs = e
            .schema
            .fs
            .map(|f| f.to_string())
            .unwrap_or_else(|| "-".into());
        writeln!(
            out,
            "{:<24} {:<8} modality={} fs={} kind={}",
            e.version
                .as_ref()
                .map(|v| format!("{}@{v}", e.name))
                .unwrap_or_else(|| e.name.clone()),
            e.hash.get(..8).unwrap_or(&e.hash),
            e.schema.modality.as_deref().unwrap_or("-"),
            fs,
            e.kind,
        )
        .expect("write to String");
    }
    out
}

pub(super) fn run_dataset_cmd(cmd: DatasetCommand) -> Result<()> {
    match cmd {
        DatasetCommand::Ingest { cmd } => run_dataset_ingest(cmd),
        DatasetCommand::Pin {
            source,
            uri,
            tenant,
            json,
        } => {
            let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            let binding = crate::dataset_registry::pin(&conn, &source, &uri, &tenant, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit("blut.dataset-pin-result/v1", &binding);
            }
            println!(
                "pinned dataset://{}@{} -> {} ({})",
                binding.name,
                binding.version,
                binding.manifest_sha256,
                binding.source_path.display()
            );
            Ok(())
        }
        DatasetCommand::Resolve {
            uri,
            tenant,
            launcher,
            json,
        } => {
            let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            let target: crate::config::launcher::LaunchTarget = launcher
                .parse()
                .map_err(|e| anyhow!("invalid --launcher {launcher:?}: {e}"))?;
            let binding = crate::dataset_registry::resolve_uri(&conn, &uri, &tenant, target)
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit("blut.dataset-binding/v1", &binding)?;
            } else {
                println!("{}", binding.source_path.display());
            }
            Ok(())
        }
        DatasetCommand::Catalog { cmd } => run_catalog_cmd(cmd),
        DatasetCommand::Licences {
            dataset,
            allow,
            tenant,
            json,
        } => run_dataset_licences(&dataset, &allow, &tenant, json),
    }
}

/// `blut dataset licences`: print the declaration, then apply `--allow`.
pub(super) fn run_dataset_licences(
    dataset: &str,
    allow: &[String],
    tenant: &str,
    json: bool,
) -> Result<()> {
    let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
    dataset_licences(&conn, dataset, allow, tenant, json)
}

pub(super) fn dataset_licences(
    conn: &rusqlite::Connection,
    dataset: &str,
    allow: &[String],
    tenant: &str,
    json: bool,
) -> Result<()> {
    use crate::dataset_sources;
    let record = if dataset.starts_with("dataset://") {
        let tenant = crate::tenant::Tenant::parse(tenant)
            .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
        let binding = crate::dataset_registry::resolve_uri(
            conn,
            dataset,
            &tenant,
            crate::config::launcher::LaunchTarget::Local,
        )
        .map_err(|e| anyhow!("{e}"))?;
        crate::datasets_db::get_by_name(conn, &binding.source_name)?.ok_or_else(|| {
            anyhow!(
                "{dataset} resolves to '{}', which is not registered",
                binding.source_name
            )
        })?
    } else {
        crate::datasets_db::get_by_name(conn, dataset)?
            .ok_or_else(|| anyhow!("no dataset named '{dataset}'"))?
    };
    let sources =
        dataset_sources::from_metadata(record.metadata.as_deref()).map_err(|e| anyhow!("{e}"))?;
    let verdict = if allow.is_empty() {
        None
    } else {
        Some(dataset_sources::check(dataset, sources.as_deref(), allow))
    };
    if json {
        json_out::emit(
            "blut.dataset-licences/v1",
            serde_json::json!({
                "dataset": dataset,
                "name": record.name,
                "sha256": record.sha256,
                "sources": sources,
                "licences": sources.as_deref().map(dataset_sources::licences_of),
                "allowed": verdict.as_ref().map(|v| v.is_ok()),
            }),
        )?;
    } else {
        match &sources {
            None => println!("{}: no sources declared (licence unknown)", record.name),
            Some(list) => {
                println!("{:<32} {:<24} {:>10}", "source", "licence", "rows");
                for s in list {
                    println!(
                        "{:<32} {:<24} {:>10}",
                        truncate_for_col(&s.id, 32),
                        truncate_for_col(&s.licence, 24),
                        s.rows.map(|r| r.to_string()).unwrap_or_else(|| "-".into())
                    );
                }
            }
        }
    }
    match verdict {
        Some(Err(e)) => Err(anyhow!("{e}")),
        Some(Ok(())) => {
            if !json {
                println!("allowed: every source is under {}", allow.join(", "));
            }
            Ok(())
        }
        None => Ok(()),
    }
}

pub(super) fn run_dataset_ingest(cmd: DatasetIngestCommand) -> Result<()> {
    use crate::datasets_db;
    let conn = datasets_db::open()?;
    match cmd {
        DatasetIngestCommand::List { json } => {
            let rows = datasets_db::list(&conn)?;
            if json {
                return json_out::emit("blut.datasets/v1", serde_json::json!({ "datasets": rows }));
            }
            if rows.is_empty() {
                println!("no datasets registered.");
                return Ok(());
            }
            println!(
                "{:<24} {:<12} {:>10} {:<16} path",
                "name", "kind", "examples", "sha256[:8]"
            );
            for r in rows {
                println!(
                    "{:<24} {:<12} {:>10} {:<16} {}",
                    truncate_for_col(&r.name, 24),
                    truncate_for_col(&r.kind, 12),
                    r.n_examples,
                    truncate_for_col(&r.sha256, 16),
                    r.source_path.display()
                );
            }
        }
        DatasetIngestCommand::Add {
            name,
            path,
            kind,
            n_examples,
            metadata,
            sources,
            json,
        } => {
            let path = absolute_source_path(&path)?;
            let metadata = crate::dataset_sources::with_cli_sources(metadata, &sources)?;
            let rec = match n_examples {
                Some(count) => datasets_db::record_from_file(&name, &path, &kind, count, metadata)?,
                None => datasets_db::record_from_jsonl(&name, &path, &kind, metadata)?,
            };
            datasets_db::add(&conn, &rec)?;
            if json {
                return json_out::emit(
                    "blut.dataset-add-result/v1",
                    serde_json::json!({
                        "name": name,
                        "n_examples": rec.n_examples,
                        "sha256": rec.sha256,
                    }),
                );
            }
            println!(
                "registered '{name}' ({} examples, sha256={})",
                rec.n_examples, rec.sha256
            );
        }
        DatasetIngestCommand::Rm { name, json } => {
            refuse_if_pinned(&conn, &name)?;
            let removed = datasets_db::remove(&conn, &name)?;
            if !removed {
                return Err(anyhow!("no dataset named '{name}'"));
            }
            if json {
                return json_out::emit(
                    "blut.dataset-rm-result/v1",
                    serde_json::json!({ "name": name, "removed": true }),
                );
            }
            println!("removed '{name}'");
        }
        DatasetIngestCommand::Show { name, json } => {
            match datasets_db::get_by_name(&conn, &name)? {
                Some(rec) if json => return json_out::emit("blut.dataset/v1", &rec),
                Some(rec) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rec)
                            .unwrap_or_else(|e| format!("serialize error: {e}"))
                    );
                }
                None => return Err(anyhow!("no dataset named '{name}'")),
            }
        }
    }
    Ok(())
}

/// `blut dataset ingest rm` must not delete a source record that an immutable
/// `dataset://` version points at: the version would stop resolving and could
/// never be pinned again (its manifest stays claimed by the dead binding).
pub(super) fn refuse_if_pinned(conn: &rusqlite::Connection, name: &str) -> Result<()> {
    let Some(rec) = crate::datasets_db::get_by_name(conn, name)? else {
        return Ok(());
    };
    let pins = crate::dataset_registry::pins_of_source(conn, &rec.id)?;
    if pins.is_empty() {
        return Ok(());
    }
    Err(anyhow!(
        "refusing to remove '{name}': it backs the immutable version(s) {}. \
         Removing the source record would leave them unresolvable and impossible \
         to pin again.",
        pins.join(", ")
    ))
}

/// The source path a dataset record stores. A relative path was stored as
/// typed, so the record (and every version pinned from it) silently depended
/// on the directory the command happened to run in.
pub(super) fn absolute_source_path(path: &std::path::Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| format!("resolve dataset path {}", path.display()))
}

/// Resolve a `dataset catalog show|tag` argument to its raw source record:
/// `name` is a source name; `name@version` must be a pinned
/// `dataset://name@version` and resolves to the source behind it. The version
/// used to be cut off and ignored, so `show ds@v99` printed `ds` as if v99
/// existed.
pub(super) fn resolve_catalog_record(
    datasets: &rusqlite::Connection,
    name: &str,
) -> Result<crate::datasets_db::DatasetRecord> {
    let source_name = match name.split_once('@') {
        None => name.to_string(),
        Some((bare, version)) => {
            crate::dataset_registry::source_name_for_version(datasets, bare, version)
                .map_err(|e| anyhow!("{e}"))?
                .ok_or_else(|| {
                    anyhow!("no pinned version dataset://{bare}@{version} (see `blut dataset pin`)")
                })?
        }
    };
    crate::datasets_db::get_by_name(datasets, &source_name)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("no dataset '{name}' in the registry"))
}

#[cfg(test)]
mod dataset_cli_tests {
    use super::{absolute_source_path, dataset_licences, refuse_if_pinned, resolve_catalog_record};

    #[test]
    fn the_licence_gate_passes_allowed_sources_and_refuses_the_rest() {
        let td = tempfile::tempdir().unwrap();
        let conn = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let path = td.path().join("corpus.jsonl");
        std::fs::write(&path, "{\"x\":1}\n").unwrap();
        let metadata =
            crate::dataset_sources::with_cli_sources(None, &["lichess=CC0-1.0".into()]).unwrap();
        let rec =
            crate::datasets_db::record_from_jsonl("corpus", &path, "jsonl", metadata).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        let plain = td.path().join("plain.jsonl");
        std::fs::write(&plain, "{\"y\":1}\n").unwrap();
        let rec = crate::datasets_db::record_from_jsonl("plain", &plain, "jsonl", None).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        crate::dataset_registry::pin(
            &conn,
            "corpus",
            "dataset://corpus@v1",
            &crate::tenant::Tenant::default(),
            1,
        )
        .unwrap();

        let cc0 = ["CC0-1.0".to_string()];
        dataset_licences(&conn, "corpus", &[], "default", false).unwrap();
        dataset_licences(&conn, "corpus", &cc0, "default", true).unwrap();
        dataset_licences(&conn, "dataset://corpus@v1", &cc0, "default", false).unwrap();
        let err = dataset_licences(&conn, "corpus", &["MIT".into()], "default", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lichess (CC0-1.0)"), "{err}");
        let err = dataset_licences(&conn, "plain", &cc0, "default", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("licence is unknown"), "{err}");
        assert!(dataset_licences(&conn, "nope", &[], "default", false).is_err());
    }

    #[test]
    fn a_relative_source_path_is_stored_absolute() {
        // E2E regression: `blut dataset ingest add ds src/a.jsonl` stored
        // `src/a.jsonl`, so the record broke from any other directory.
        let abs = absolute_source_path(std::path::Path::new("src/a.jsonl")).unwrap();
        assert!(abs.is_absolute(), "{}", abs.display());
        assert!(abs.ends_with("src/a.jsonl"));
    }

    #[test]
    fn catalog_names_resolve_through_pins_and_unknown_versions_are_refused() {
        // E2E regression: `catalog show ds@v99` printed `ds`, and `catalog tag
        // nope x` tagged a dataset that does not exist.
        let td = tempfile::tempdir().unwrap();
        let conn = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let path = td.path().join("raw.jsonl");
        std::fs::write(&path, "{\"x\":1}\n").unwrap();
        let rec = crate::datasets_db::record_from_jsonl("raw", &path, "jsonl", None).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        crate::dataset_registry::pin(
            &conn,
            "raw",
            "dataset://corpus@v1",
            &crate::tenant::Tenant::default(),
            1,
        )
        .unwrap();

        assert_eq!(resolve_catalog_record(&conn, "raw").unwrap().name, "raw");
        assert_eq!(
            resolve_catalog_record(&conn, "corpus@v1").unwrap().name,
            "raw"
        );
        assert!(
            resolve_catalog_record(&conn, "corpus@v99")
                .unwrap_err()
                .to_string()
                .contains("no pinned version dataset://corpus@v99")
        );
        assert!(resolve_catalog_record(&conn, "nope").is_err());

        // ...and the pinned source cannot be removed out from under v1.
        let err = refuse_if_pinned(&conn, "raw").unwrap_err().to_string();
        assert!(err.contains("dataset://corpus@v1"), "{err}");
        refuse_if_pinned(&conn, "unpinned-or-absent").expect("nothing to protect");
    }
}
