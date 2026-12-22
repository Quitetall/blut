// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut lineage` — provenance show/freshness/trace/reindex/resolve.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

#[derive(Subcommand, Debug)]
pub(super) enum LineageCommand {
    /// Show a job's inputs and outputs, stage by stage, with cache hits.
    Show {
        /// Job id (or unique prefix).
        id: String,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Trace what produced an output: commit, hardware and input hashes.
    Trace {
        /// Output content-hash prefix (6 or more hex characters is safest).
        hash: String,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Draw every input that led to an artifact, as a Graphviz graph.
    ///
    /// Prints DOT by default; `--json` prints typed rows. Nodes of
    /// restricted tenants are always left out.
    Graph {
        /// Content hash of the artifact (or a unique prefix).
        hash: String,
        /// Print typed JSON rows instead of DOT.
        #[arg(long)]
        json: bool,
    },
    /// Build a model card: data sources, recipe, config, metrics and gates.
    ///
    /// The card is content-addressed: the same lineage gives a
    /// byte-identical `card_hash`. Data of restricted tenants is left out.
    Card {
        /// The model artifact's content hash (or a unique prefix).
        hash: String,
        /// Print the card as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Resolve a `run://RECIPE/RUN` handle to its job id.
    Resolve {
        /// The handle, e.g. `run://train/3`.
        uri: String,
        /// The run's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the lineage row as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Rebuild the lineage index from the job directories.
    ///
    /// The index is derived, so deleting it and rebuilding is safe.
    Reindex {
        /// Print the counts as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Check whether a job's output is stale: built by other code or data.
    ///
    /// Compares the commit that ran the job with this binary's; a stale
    /// result would run again, since every cache key includes it. With
    /// `--data-version`, also flags artifacts recorded with another
    /// `data_version`.
    Freshness {
        /// Job id (or unique prefix).
        id: String,
        /// The current data version to check artifacts against.
        #[arg(long)]
        data_version: Option<String>,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
}

pub(super) fn run_lineage(id_query: &str, json: bool) -> Result<()> {
    let nodes = crate::framework::lineage::job_lineage(id_query).map_err(|e| anyhow!("{e}"))?;
    if json {
        json_out::emit_list("blut.lineage/v1", "nodes", &nodes)?;
        return Ok(());
    }
    if nodes.is_empty() {
        println!("no ingredient lineage (job has no framework status events).");
        return Ok(());
    }
    for n in &nodes {
        let short = |h: &str| h.chars().take(12).collect::<String>();
        let input = n.input_hash.map(|hash| hash.to_hex());
        let inp = input.as_deref().unwrap_or("-");
        let out = n
            .output_content_id
            .map(|id| short(&id.to_hex()))
            .or_else(|| {
                n.legacy_output_hash
                    .map(|hash| format!("legacy:{}", short(&hash.to_hex())))
            })
            .unwrap_or_else(|| "-".into());
        if n.cached {
            println!("  {:>2} {:<28} [CACHE HIT {}]", n.node_idx, n.stage, out);
        } else {
            let took = n
                .elapsed
                .map(|e| format!("{e:?}"))
                .unwrap_or_else(|| "-".into());
            println!(
                "  {:>2} {:<28} in={} → out={}  {}",
                n.node_idx,
                n.stage,
                short(inp),
                out,
                took
            );
        }
    }
    Ok(())
}

/// The distinct indexed hashes with `prefix` that `visibility` shows, newest
/// first (the order of `find_artifacts`).
fn exportable_matches(
    db: &crate::lineage_db::LineageDb,
    prefix: &str,
    visibility: crate::lineage_db::Visibility<'_>,
) -> Result<Vec<String>> {
    let mut seen = std::collections::HashSet::new();
    let mut hashes = Vec::new();
    for row in db.find_artifacts(prefix).map_err(|e| anyhow!("{e}"))? {
        let hash = row.content_hash;
        if seen.insert(hash.clone()) && db.shows(&hash, visibility).map_err(|e| anyhow!("{e}"))? {
            hashes.push(hash);
        }
    }
    Ok(hashes)
}

/// ADR 0099: emit an artifact's transitive UPSTREAM provenance graph — DOT by
/// default (pipe to `dot -Tsvg` or a sidecar), typed JSON with `--json`. This is
/// an EXPORT, so clinical/`restricted`-tenant nodes are fail-closed excluded
/// (ADR 0061) — a graph that is entirely restricted comes back empty.
/// Resolve a content-hash prefix to the one indexed hash it names. `graph`
/// and `card` took only the full hash and reported a prefix (which `trace`
/// accepts) as an unknown artifact.
///
/// Only the artifacts `visibility` shows are candidates. Under
/// [`Visibility::Export`](crate::lineage_db::Visibility::Export) an artifact
/// the export boundary withholds is neither listed, counted nor resolved
/// to: an ambiguous prefix names only exportable matches, and a prefix that
/// matches only withheld artifacts reads as unknown, so no error names a
/// restricted hash. The error listed up to three matches, restricted ones
/// included, and a prefix with one restricted match resolved to its full
/// hash, which the caller's "no exportable lineage" error then printed.
/// Listing the exportable matches keeps the error useful (the hashes to pick
/// from), where a bare count of every match would still tell an export
/// reader that restricted artifacts with that prefix exist.
fn resolve_indexed_hash(
    db: &crate::lineage_db::LineageDb,
    prefix: &str,
    visibility: crate::lineage_db::Visibility<'_>,
) -> Result<String> {
    let mut hashes = exportable_matches(db, prefix, visibility)?;
    hashes.sort_unstable();
    match hashes.as_slice() {
        [one] => Ok(one.clone()),
        // Unknown: keep the input so the caller's "unknown artifact" error
        // (and a restricted-only lookup) behaves as before.
        [] => Ok(prefix.to_lowercase()),
        many => Err(anyhow!(
            "hash prefix '{prefix}' is ambiguous: {} indexed artifacts match ({}…); give more \
             characters",
            many.len(),
            many.iter()
                .take(3)
                .map(|h| h.get(..16).unwrap_or(h))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

pub(super) fn run_lineage_graph(hash: &str, json: bool) -> Result<()> {
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    // An export: the dataset registry judges the raw data sources.
    let datasets = crate::datasets_db::open_read_only().map_err(|e| anyhow!("{e}"))?;
    let withholds =
        |sha256: &str| crate::dataset_registry::export_withholds(datasets.as_ref(), sha256);
    let export = crate::lineage_db::Visibility::Export(&withholds);
    let hash = &resolve_indexed_hash(&db, hash, export)?;
    let graph = db
        .graph_upstream(hash, export)
        .map_err(|e| anyhow!("{e}"))?;
    if graph.nodes.is_empty() {
        return Err(anyhow!(
            "no exportable lineage for artifact {hash} (all-restricted graph, or unknown hash)"
        ));
    }
    // An unknown hash yields a single node with no indexed artifact metadata and
    // no edges — surface that as a clear error, not a degenerate one-node graph.
    if graph.nodes.len() == 1 && graph.edges.is_empty() && graph.nodes[0].stage_name.is_none() {
        return Err(anyhow!(
            "unknown artifact {hash} — not in the lineage index (typo, or run `blut lineage reindex`)"
        ));
    }
    if json {
        json_out::emit("blut.lineage-graph/v1", &graph)?;
    } else {
        print!("{}", graph.to_dot());
    }
    Ok(())
}

/// ADR 0099: emit a model artifact's deterministic content-addressed card.
/// An EXPORT — clinical/`restricted` data is fail-closed excluded.
pub(super) fn run_lineage_card(hash: &str, json: bool) -> Result<()> {
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let datasets = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
    let withholds =
        |sha256: &str| crate::dataset_registry::export_withholds(Some(&datasets), sha256);
    let hash = &resolve_indexed_hash(&db, hash, crate::lineage_db::Visibility::Export(&withholds))?;
    let card = crate::dataset_sources::model_card_with_licences(&db, &datasets, hash, true)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| {
            anyhow!("no exportable card for {hash} (unknown hash, or a restricted model)")
        })?;
    if json {
        json_out::emit("blut.model-card/v1", &card)?;
    } else {
        print!("{}", card.render());
    }
    Ok(())
}

/// ADR 0099: report the symmetric difference of two runs.
pub(super) fn run_lineage_diff(a_query: &str, b_query: &str, json: bool) -> Result<()> {
    let a = crate::jobs::resolve_job_id(a_query).map_err(|e| anyhow!("{e}"))?;
    let b = crate::jobs::resolve_job_id(b_query).map_err(|e| anyhow!("{e}"))?;
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let diff = db.run_diff(&a, &b).map_err(|e| anyhow!("{e}"))?;
    if json {
        json_out::emit("blut.lineage-diff/v1", &diff)?;
        return Ok(());
    }
    print!("{}", render_lineage_diff(&a, &b, &diff));
    Ok(())
}

fn render_lineage_diff(a: &str, b: &str, diff: &crate::lineage_report::RunDiff) -> String {
    use std::fmt::Write;

    if diff.is_empty() {
        return format!(
            "runs {a} and {b} are identical across recipe/config/inputs/args/gate/metrics.\n"
        );
    }
    let opt = |o: &Option<String>| o.as_deref().unwrap_or("—").to_string();
    let optf = |o: &Option<f64>| o.map(|v| v.to_string()).unwrap_or_else(|| "—".into());
    let opt_json = |o: &Option<serde_json::Value>| {
        o.as_ref()
            .map(|value| serde_json::to_string(value).expect("JSON Value always serializes"))
            .unwrap_or_else(|| "—".into())
    };
    let mut out = String::new();
    writeln!(&mut out, "diff {a} ↔ {b}:").expect("write to String");
    if let Some((x, y)) = &diff.recipe {
        writeln!(&mut out, "  recipe    : {} → {}", opt(x), opt(y)).expect("write to String");
    }
    if let Some((x, y)) = &diff.config_fingerprint {
        writeln!(&mut out, "  config_fp : {} → {}", opt(x), opt(y)).expect("write to String");
    }
    if let Some((x, y)) = &diff.input_hashes {
        writeln!(&mut out, "  inputs    : {} → {}", x.join(","), y.join(","))
            .expect("write to String");
    }
    for delta in &diff.arg_deltas {
        writeln!(
            &mut out,
            "  arg {:<11}: {} → {}",
            delta.path,
            opt_json(&delta.a),
            opt_json(&delta.b)
        )
        .expect("write to String");
    }
    if let Some((x, y)) = &diff.gate_outcome {
        writeln!(&mut out, "  gate      : {} → {}", opt(x), opt(y)).expect("write to String");
    }
    for (m, x, y) in &diff.metric_deltas {
        writeln!(&mut out, "  {m:<16}: {} → {}", optf(x), optf(y)).expect("write to String");
    }
    out
}

pub(super) fn run_lineage_cmd(cmd: LineageCommand) -> Result<()> {
    match cmd {
        LineageCommand::Show { id, json } => run_lineage(&id, json),
        LineageCommand::Trace { hash, json } => run_lineage_trace(&hash, json),
        LineageCommand::Graph { hash, json } => run_lineage_graph(&hash, json),
        LineageCommand::Card { hash, json } => run_lineage_card(&hash, json),
        LineageCommand::Resolve { uri, tenant, json } => resolve_run_uri(&uri, &tenant, json),
        LineageCommand::Reindex { json } => {
            let (indexed, skipped) = run_lineage_reindex()?;
            if json {
                json_out::emit(
                    "blut.lineage-reindex-result/v1",
                    serde_json::json!({ "indexed": indexed, "skipped": skipped }),
                )?;
            }
            Ok(())
        }
        LineageCommand::Freshness {
            id,
            data_version,
            json,
        } => run_lineage_freshness(&id, data_version, json),
    }
}

/// FRESHNESS (G): report whether a job's output is stale. Code-drift is
/// always reported (the engine build commit recorded at launch vs this
/// binary's — STALE ⇒ a re-run re-executes because the cache key includes it).
/// With
/// `--data-version`, also flag artifacts whose recorded `extra.data_version`
/// differs from the supplied current value.
pub(super) fn run_lineage_freshness(
    id_query: &str,
    data_version: Option<String>,
    json: bool,
) -> Result<()> {
    let job_id = crate::jobs::resolve_job_id(id_query).map_err(|e| anyhow!("{e}"))?;
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let code = db.code_freshness(&job_id).map_err(|e| anyhow!("{e}"))?;
    let short = |h: &str| h.get(..12).unwrap_or(h).to_string();

    // Optional data-version freshness: compare each produced artifact's
    // recorded `extra.data_version` against the supplied current value.
    let mut data_stale: Vec<(String, String)> = Vec::new(); // (stage, recorded)
    let mut data_checked = 0usize;
    if let Some(current) = data_version.as_deref() {
        for rec in crate::framework::lineage::scan_artifacts(&job_id).map_err(|e| anyhow!("{e}"))? {
            if let Some(v) = rec.meta.extra.get("data_version").and_then(|v| v.as_str()) {
                data_checked += 1;
                if v != current {
                    data_stale.push((
                        rec.meta.produced_by_stage.clone().unwrap_or_default(),
                        v.to_string(),
                    ));
                }
            }
        }
    }

    if json {
        let v = serde_json::json!({
            "job_id": job_id,
            "code": code,
            "data_version_current": data_version,
            "data_artifacts_checked": data_checked,
            "data_stale": data_stale.iter()
                .map(|(s, r)| serde_json::json!({ "stage": s, "recorded": r }))
                .collect::<Vec<_>>(),
        });
        json_out::emit("blut.lineage-freshness/v1", &v)?;
        return Ok(());
    }

    match &code {
        crate::lineage_db::CodeFreshness::Fresh { git_sha } => println!(
            "job {job_id}: code FRESH (built by engine commit {}, the same as this binary)",
            short(git_sha)
        ),
        crate::lineage_db::CodeFreshness::Stale { built_sha, head } => println!(
            "job {job_id}: code STALE (built by engine commit {}, this binary is {} — a \
             re-run re-executes)",
            short(built_sha),
            short(head)
        ),
        crate::lineage_db::CodeFreshness::Unknown => println!(
            "job {job_id}: code UNKNOWN (the run records no engine build commit, or a \
             binary was built without git)"
        ),
    }
    if let Some(current) = &data_version {
        if data_checked == 0 {
            // Nothing to compare is not the same as nothing stale.
            println!(
                "data: UNKNOWN (no produced artifact records a data_version to compare \
                 with {current})"
            );
        } else if data_stale.is_empty() {
            println!("data: FRESH ({data_checked} artifact(s) at data_version {current})");
        } else {
            for (stage, recorded) in &data_stale {
                println!(
                    "data: STALE — {stage} built from data_version {recorded}, current is {current}"
                );
            }
        }
    }
    Ok(())
}

/// The hash `lineage trace <prefix>` follows, and how many exportable
/// artifacts matched. Restricted artifacts are neither counted nor chosen,
/// and the refusal echoes the prefix as typed. A restricted artifact given
/// in full is passed on, so `trace` refuses it as it always did.
fn trace_target(
    db: &crate::lineage_db::LineageDb,
    prefix: &str,
    visibility: crate::lineage_db::Visibility<'_>,
) -> Result<(String, usize)> {
    let matches = exportable_matches(db, prefix, visibility)?;
    if let Some(first) = matches.first() {
        return Ok((first.clone(), matches.len()));
    }
    let in_full = db
        .find_artifacts(prefix)
        .map_err(|e| anyhow!("{e}"))?
        .iter()
        .any(|a| a.content_hash.eq_ignore_ascii_case(prefix));
    if in_full {
        return Ok((prefix.to_lowercase(), 1));
    }
    Err(anyhow!(
        "no indexed artifact with content-hash prefix '{prefix}' \
         (older runs predate the index — `blut lineage reindex`)"
    ))
}

/// Reproducibility query: the full upstream provenance chain that produced a
/// checkpoint, by content-hash prefix, from the LineageDB.
pub(super) fn run_lineage_trace(hash: &str, json: bool) -> Result<()> {
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    // Resolve as an export would: only artifacts the export boundary shows
    // are counted or chosen, so neither the count, the choice nor a refusal
    // tells a reader that a restricted artifact has this prefix.
    let datasets = crate::datasets_db::open_read_only().map_err(|e| anyhow!("{e}"))?;
    let withholds =
        |sha256: &str| crate::dataset_registry::export_withholds(datasets.as_ref(), sha256);
    let export = crate::lineage_db::Visibility::Export(&withholds);
    let (target, matched) = trace_target(&db, hash, export)?;
    if matched > 1 {
        eprintln!("note: {matched} artifacts match '{hash}'; tracing the most recent");
    }
    let chain = db.trace(&target).map_err(|e| anyhow!("{e}"))?;
    if json {
        json_out::emit_list("blut.lineage-trace/v1", "steps", &chain)?;
        return Ok(());
    }
    let short = |h: &str| h.get(..16).unwrap_or(h).to_string();
    println!(
        "provenance trace for {} — {} hop(s), upstream:",
        short(&target),
        chain.len()
    );
    for (i, step) in chain.iter().enumerate() {
        let a = &step.artifact;
        println!(
            "  [{i}] {} :: {} = {}",
            a.stage_name,
            a.kind,
            short(&a.content_hash)
        );
        if let Some(run) = &step.run {
            // `?` for unrecorded hardware — NOT `0` (which reads as "zero RAM").
            let ram = run
                .ram_gib
                .map(|g| format!("{g}G"))
                .unwrap_or_else(|| "?".into());
            let vram = run
                .vram_mib
                .map(|m| format!("{m}M"))
                .unwrap_or_else(|| "?".into());
            println!(
                "      job={} recipe={} git={} ram={ram} vram={vram} outcome={}",
                run.job_id,
                run.recipe,
                run.git_sha.as_deref().unwrap_or("?"),
                run.outcome.as_deref().unwrap_or("?"),
            );
        }
    }
    Ok(())
}

/// Rebuild the lineage index from the job dirs. The DB is a DERIVED index, so
/// this is always safe (idempotent ingest); use it after deleting `lineage.db`
/// or to backfill runs that predate the index.
/// Rebuild the lineage index from the job directories: how many runs were
/// indexed and how many skipped.
pub(super) fn run_lineage_reindex() -> Result<(u32, u32)> {
    let jobs_root = crate::paths::jobs_dir()?;
    let (mut indexed, mut skipped) = (0u32, 0u32);
    let rd = match std::fs::read_dir(&jobs_root) {
        Ok(rd) => rd,
        // No job has ever run: there is nothing to index, which is not an error.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "reindexed 0 run(s), skipped 0 (no jobs under {})",
                jobs_root.display()
            );
            return Ok((0, 0));
        }
        Err(e) => {
            return Err(anyhow::Error::from(e))
                .with_context(|| format!("read jobs dir {}", jobs_root.display()));
        }
    };
    {
        for e in rd.flatten() {
            let Some(job_id) = e.file_name().to_str().map(String::from) else {
                continue;
            };
            // Recipe identity comes from the run marker. A job launched from a
            // plan file (`plan run`, `recipe declare --run`) has no marker but
            // persisted its plan graph, whose name is what the live ingest
            // recorded; it used to be skipped, so a deleted index could not
            // be rebuilt for those runs. Legacy/bare-spawn jobs have neither.
            let name = match RecipeMarker::read_from(&e.path()) {
                Ok(marker) => marker.name,
                Err(_) => match crate::framework::PlanGraph::read_from(&e.path()) {
                    Some(graph) => graph.name,
                    None => {
                        skipped += 1;
                        continue;
                    }
                },
            };
            let outcome = crate::jobs::read_state(&job_id)
                .map(|s| format!("{s:?}").to_lowercase())
                .unwrap_or_else(|_| "unknown".into());
            match crate::lineage_db::ingest_job(&job_id, &name, &outcome) {
                Ok(()) => indexed += 1,
                Err(err) => {
                    tracing::warn!("reindex {job_id}: {err}");
                    skipped += 1;
                }
            }
        }
    }
    eprintln!("reindexed {indexed} run(s), skipped {skipped}");
    Ok((indexed, skipped))
}

#[cfg(test)]
mod reindex_tests {
    use super::run_lineage_reindex;

    /// `lineage reindex` failed on a fresh install ("No such file or
    /// directory"), and skipped every job launched from a plan file, so a
    /// deleted index could not be rebuilt for them.
    #[test]
    fn reindex_handles_no_jobs_and_plan_file_jobs() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev: Vec<_> = ["LAMU_TRAIN_JOBS_DIR", "LAMU_TRAIN_DATA_DIR"]
            .into_iter()
            .map(|k| (k, std::env::var_os(k)))
            .collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs"));
            std::env::set_var("LAMU_TRAIN_DATA_DIR", td.path().join("data"));
        }
        let fresh = run_lineage_reindex();
        let job = "20261023-000000-000000009";
        let dir = crate::paths::job_dir(job).unwrap();
        crate::framework::PlanGraph {
            name: "spec_from_file".into(),
            nodes: vec![],
            edges: vec![],
            condition_gates: vec![],
        }
        .write_to(&dir)
        .unwrap();
        crate::jobs::write_state(job, crate::jobs::JobState::Done).unwrap();
        let indexed = run_lineage_reindex();
        let row = crate::lineage_db::LineageDb::open()
            .unwrap()
            .get_run(job)
            .unwrap();
        unsafe {
            for (k, v) in prev {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        assert!(fresh.is_ok(), "{fresh:?}");
        assert!(indexed.is_ok(), "{indexed:?}");
        let row = row.expect("a plan-file job is indexed");
        assert_eq!(row.recipe, "spec_from_file");
        assert_eq!(row.outcome.as_deref(), Some("done"));
    }
}

#[cfg(test)]
mod lineage_diff_render_tests {
    use super::render_lineage_diff;

    #[test]
    fn human_diff_renders_input_and_argument_deltas() {
        let diff = crate::lineage_report::RunDiff {
            run_a: "a".into(),
            run_b: "b".into(),
            recipe: None,
            config_fingerprint: None,
            input_hashes: Some((vec!["input-a".into()], vec!["input-b".into()])),
            arg_deltas: vec![crate::lineage_report::ArgDelta {
                path: "$/lr".into(),
                a: Some(serde_json::json!(0.01)),
                b: Some(serde_json::json!(0.02)),
            }],
            gate_outcome: None,
            metric_deltas: Vec::new(),
        };
        let rendered = render_lineage_diff("a", "b", &diff);
        assert!(rendered.contains("input-a → input-b"));
        assert!(rendered.contains("$/lr"));
        assert!(rendered.contains("0.01 → 0.02"));
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::{exportable_matches, resolve_indexed_hash, trace_target};
    use crate::lineage_db::{ArtifactRow, LineageDb, RunRow, Visibility};

    /// A 64-hex hash: `prefix`, then `fill` repeated.
    fn hash(prefix: &str, fill: char) -> String {
        format!("{prefix}{}", fill.to_string().repeat(64 - prefix.len()))
    }

    /// An ambiguous prefix listed up to three matching hashes, restricted
    /// artifacts included, on `lineage graph` and `lineage card`, which are
    /// exports; one restricted match resolved to its full hash, which the
    /// "no exportable lineage" error then printed.
    #[test]
    fn an_export_prefix_never_names_a_withheld_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
        for (job, tenant) in [
            ("job-open", "research/dev"),
            ("job-clinical", "clinical/prod"),
        ] {
            db.record_run(&RunRow {
                job_id: job.into(),
                recipe: "r".into(),
                tenant: tenant.into(),
                ..Default::default()
            })
            .unwrap();
        }
        let restricted = [hash("abc", '0'), hash("abc", '1'), hash("abd", '0')];
        let open = [hash("abc", '2'), hash("abc", '3'), hash("abd", '1')];
        for (job, hashes) in [("job-clinical", &restricted), ("job-open", &open)] {
            for (idx, content_hash) in hashes.iter().enumerate() {
                db.record_artifact(&ArtifactRow {
                    job_id: job.into(),
                    stage_idx: idx as i64,
                    stage_name: "s".into(),
                    content_hash: content_hash.clone(),
                    kind: "ckpt".into(),
                    schema_ver: 1,
                    sidecar_path: None,
                    produced_unix: Some(1),
                })
                .unwrap();
            }
        }
        let nothing_registered = |_: &str| Ok(false);
        let export = Visibility::Export(&nothing_registered);
        let short = |h: &String| h[..16].to_string();

        let error = resolve_indexed_hash(&db, "abc", export)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 indexed artifacts match"), "{error}");
        for shown in &open[..2] {
            assert!(error.contains(&short(shown)), "{error}");
        }
        for hidden in &restricted {
            assert!(!error.contains(&short(hidden)), "{error}");
        }
        // One exportable match among restricted ones is the one.
        assert_eq!(resolve_indexed_hash(&db, "abd", export).unwrap(), open[2]);
        // Only restricted matches: unknown, the prefix as typed.
        assert_eq!(resolve_indexed_hash(&db, "abc0", export).unwrap(), "abc0");
        assert_eq!(
            resolve_indexed_hash(&db, &restricted[0], export).unwrap(),
            restricted[0],
            "the full hash the caller typed is no news to them"
        );
        // A local view still sees every match.
        let error = resolve_indexed_hash(&db, "abc", Visibility::All)
            .unwrap_err()
            .to_string();
        assert!(error.contains("4 indexed artifacts match"), "{error}");
    }

    /// `lineage trace` is an export too: its count, its choice of "the most
    /// recent" match and its refusals covered restricted artifacts, so a
    /// prefix told a reader a restricted artifact existed, and one restricted
    /// match resolved to its full hash.
    #[test]
    fn a_trace_prefix_counts_and_picks_only_exportable_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
        for (job, tenant) in [
            ("job-open", "research/dev"),
            ("job-clinical", "clinical/prod"),
        ] {
            db.record_run(&RunRow {
                job_id: job.into(),
                recipe: "r".into(),
                tenant: tenant.into(),
                ..Default::default()
            })
            .unwrap();
        }
        // The restricted artifacts are the newest, so the old "first match"
        // chose one of them.
        let restricted = [hash("abc", '0'), hash("abd", '0')];
        let open = [hash("abc", '2'), hash("abc", '3')];
        for (job, hashes, produced) in [
            ("job-clinical", &restricted[..], 200),
            ("job-open", &open[..], 100),
        ] {
            for (idx, content_hash) in hashes.iter().enumerate() {
                db.record_artifact(&ArtifactRow {
                    job_id: job.into(),
                    stage_idx: idx as i64,
                    stage_name: "s".into(),
                    content_hash: content_hash.clone(),
                    kind: "ckpt".into(),
                    schema_ver: 1,
                    sidecar_path: None,
                    produced_unix: Some(produced),
                })
                .unwrap();
            }
        }
        let nothing_registered = |_: &str| Ok(false);
        let export = Visibility::Export(&nothing_registered);

        let shown = exportable_matches(&db, "abc", export).unwrap();
        assert_eq!(shown.len(), 2, "{shown:?}");
        assert!(shown.iter().all(|h| open.contains(h)), "{shown:?}");
        // Only a restricted artifact has this prefix: nothing to choose.
        assert!(exportable_matches(&db, "abd", export).unwrap().is_empty());
        let (target, matched) = trace_target(&db, "abc", export).unwrap();
        assert_eq!((matched, open.contains(&target)), (2, true));
        // Only restricted matches: refused as unknown, echoing the prefix.
        for typed in ["abd", "abd0", "ABD"] {
            let error = trace_target(&db, typed, export).unwrap_err().to_string();
            assert!(error.contains(&format!("prefix '{typed}'")), "{error}");
            for hidden in &restricted {
                assert!(!error.contains(hidden.as_str()), "{error}");
            }
        }
        // A restricted hash given in full goes on to `trace`'s own refusal.
        assert_eq!(
            trace_target(&db, &restricted[1], export).unwrap(),
            (restricted[1].clone(), 1)
        );
        // A local view still counts all three.
        assert_eq!(
            exportable_matches(&db, "abc", Visibility::All)
                .unwrap()
                .len(),
            3
        );
    }
}
