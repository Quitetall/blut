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
    /// The index is derived, so deleting it and rebuilding is safe. It then
    /// judges the custody of every job launched before 2026-12-23 that
    /// records none: notify, track and metrics keep such a job on this
    /// machine until then.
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

/// The one text every export command shows for a hash it does not show:
/// unknown and withheld read alike, and the hash typed is not echoed.
pub(super) const NO_EXPORTABLE_ARTIFACT: &str = "no exportable artifact matches that hash \
     (an unknown hash, or one the export withholds; a job directory never indexed is \
     indexed by `blut lineage reindex`)";

/// The lineage index and this host's stores, for an export command, opened
/// read-only like every store an export reads: an export changes nothing.
/// No index is an empty one. An index a binary from before ingest
/// lowercased hashes wrote is refused until `blut lineage reindex`
/// migrates it.
pub(super) fn export_stores() -> Result<(crate::lineage_db::LineageDb, crate::export::Stores)> {
    let refused = || anyhow!("{}", crate::export::EXPORT_REFUSED);
    let stores = crate::export::Stores::from_env().map_err(|_| refused())?;
    let db = match stores.open_lineage().map_err(|_| refused())? {
        Some(db) => db,
        None => crate::lineage_db::LineageDb::empty().map_err(|_| refused())?,
    };
    Ok((db, stores))
}

/// The error of a view that found nothing it may show.
fn not_shown<T>(found: crate::export::Found<T>) -> Result<T> {
    match found {
        crate::export::Found::Shown(value) => Ok(value),
        crate::export::Found::NotFound => Err(anyhow!("{NO_EXPORTABLE_ARTIFACT}")),
        crate::export::Found::Ambiguous(list) => Err(anyhow!(
            "hash prefix is ambiguous: {} exportable artifacts match ({}…); give more characters",
            list.len(),
            list.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
        )),
    }
}

/// ADR 0099: emit an artifact's transitive UPSTREAM provenance graph — DOT by
/// default (pipe to `dot -Tsvg` or a sidecar), typed JSON with `--json`. An
/// EXPORT: what the export boundary withholds is left out, and a hash it
/// withholds reads as unknown ([`crate::export::ExportBoundary::graph`]).
pub(super) fn run_lineage_graph(hash: &str, json: bool) -> Result<()> {
    let (db, stores) = export_stores()?;
    let boundary = crate::export::ExportBoundary::open(&db, &stores).map_err(|e| anyhow!("{e}"))?;
    let graph = not_shown(boundary.graph(hash).map_err(|e| anyhow!("{e}"))?)?;
    if json {
        json_out::emit_export(&boundary, "blut.lineage-graph/v1", &graph)?;
    } else {
        let dot = boundary
            .scrub(&graph.to_dot())
            .map_err(|e| anyhow!("{e}"))?;
        print!("{dot}");
    }
    Ok(())
}

/// ADR 0099: emit a model artifact's deterministic content-addressed card,
/// with the licences declared upstream. An EXPORT
/// ([`crate::export::ExportBoundary::card`]).
pub(super) fn run_lineage_card(hash: &str, json: bool) -> Result<()> {
    let (db, stores) = export_stores()?;
    let boundary = crate::export::ExportBoundary::open(&db, &stores).map_err(|e| anyhow!("{e}"))?;
    let card = not_shown(boundary.card(hash).map_err(|e| anyhow!("{e}"))?)?;
    if json {
        json_out::emit_export(&boundary, "blut.model-card/v1", &card)?;
    } else {
        let text = boundary
            .export_rendered(&card, |card| card.render())
            .map_err(|e| anyhow!("{e}"))?;
        print!("{text}");
    }
    Ok(())
}

/// ADR 0099: report the symmetric difference of two runs.
pub(super) fn run_lineage_diff(a_query: &str, b_query: &str, json: bool) -> Result<()> {
    let a = crate::jobs::resolve_job_id(a_query).map_err(|e| anyhow!("{e}"))?;
    let b = crate::jobs::resolve_job_id(b_query).map_err(|e| anyhow!("{e}"))?;
    let db = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    // A local view: the generic refusals of `run_diff` apply.
    let diff = db
        .run_diff(&a, &b, crate::lineage_db::Visibility::All)
        .map_err(|e| anyhow!("{e}"))?;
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

/// Reproducibility query: the full upstream provenance chain that produced a
/// checkpoint, by content-hash prefix, from the LineageDB. An EXPORT
/// ([`crate::export::ExportBoundary::trace`]): only exportable artifacts are
/// counted or chosen, and the chain ends at the first one the boundary
/// withholds.
pub(super) fn run_lineage_trace(hash: &str, json: bool) -> Result<()> {
    let (db, stores) = export_stores()?;
    let boundary = crate::export::ExportBoundary::open(&db, &stores).map_err(|e| anyhow!("{e}"))?;
    let view = not_shown(boundary.trace(hash).map_err(|e| anyhow!("{e}"))?)?;
    if view.matched > 1 {
        eprintln!(
            "note: {} exportable artifacts match that prefix; tracing the most recent",
            view.matched
        );
    }
    let chain = view.chain;
    if json {
        json_out::emit_list_export(&boundary, "blut.lineage-trace/v1", "steps", &chain)?;
        return Ok(());
    }
    let short = |h: &str| h.get(..16).unwrap_or(h).to_string();
    let mut text = format!(
        "provenance trace for {} — {} hop(s), upstream:\n",
        short(&chain[0].artifact.content_hash),
        chain.len()
    );
    for (i, step) in chain.iter().enumerate() {
        let a = &step.artifact;
        text.push_str(&format!(
            "  [{i}] {} :: {} = {}\n",
            a.stage_name,
            a.kind,
            short(&a.content_hash)
        ));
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
            text.push_str(&format!(
                "      job={} recipe={} git={} ram={ram} vram={vram} outcome={}\n",
                run.job_id,
                run.recipe,
                run.git_sha.as_deref().unwrap_or("?"),
                run.outcome.as_deref().unwrap_or("?"),
            ));
        }
    }
    print!("{}", boundary.scrub(&text).map_err(|e| anyhow!("{e}"))?);
    Ok(())
}

/// Rebuild the lineage index from the job dirs. The DB is a DERIVED index, so
/// this is always safe (idempotent ingest); use it after deleting `lineage.db`
/// or to backfill runs that predate the index. Ingest mirrors each job's v2
/// custody record; it never judges one: a job whose launch wrote none stays
/// withheld until `blut export attest` opens it (docs/EXPORT_BOUNDARY.md
/// §12). Then the stores are migrated the first time and swept every time
/// ([`crate::custody::sweep::after_reindex`]). How many runs were indexed
/// and how many skipped.
pub(super) fn run_lineage_reindex() -> Result<(u32, u32)> {
    // Opening the index for writing migrates one a binary from before ingest
    // lowercased hashes wrote, and adds the export boundary's tables: the
    // read-only opens of the export views refuse it until then.
    crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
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
    // The first reindex migrates the stores; every one sweeps them.
    match crate::export::Stores::from_env()
        .and_then(|stores| crate::custody::sweep::after_reindex(&stores))
    {
        Ok(swept) if swept.validated => {
            for job in &swept.revoked {
                eprintln!("revoked {job}: it no longer passes the export boundary");
            }
        }
        Ok(_) => eprintln!(
            "warning: the custody stores were not validated; the sidecars hold every job \
             until `blut export sweep` validates them"
        ),
        Err(error) => eprintln!(
            "warning: the custody sweep failed ({error}); the sidecars hold every job until \
             `blut export sweep` validates the stores"
        ),
    }
    Ok((indexed, skipped))
}

#[cfg(test)]
mod reindex_tests {
    use super::run_lineage_reindex;

    /// `lineage reindex` failed on a fresh install ("No such file or
    /// directory"), and skipped every job launched from a plan file, so a
    /// deleted index could not be rebuilt for them. It used to judge a job
    /// launched before the marker cutover by its arguments and write it a
    /// custody word, which opened it (X23); it now judges nothing, and the
    /// export boundary withholds both until the owner attests one.
    #[test]
    fn reindex_handles_no_jobs_and_plan_file_jobs() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        // Every store in the temp dir: reindex migrates the registries.
        let prev: Vec<_> = [
            "LAMU_TRAIN_JOBS_DIR",
            "LAMU_TRAIN_DATA_DIR",
            "BLUT_TRAIN_DATA_DIR",
            "BLUT_MEMORY_DB",
            "BLUT_REGISTRY_DB",
        ]
        .into_iter()
        .map(|k| (k, std::env::var_os(k)))
        .collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs"));
            std::env::set_var("LAMU_TRAIN_DATA_DIR", td.path().join("data"));
            std::env::set_var("BLUT_TRAIN_DATA_DIR", td.path().join("data"));
            std::env::set_var("BLUT_MEMORY_DB", td.path().join("data/conversations.db"));
            std::env::set_var("BLUT_REGISTRY_DB", td.path().join("data/registry.db"));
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
        // A job launched before the marker cutover with no custody marker,
        // whose arguments carry a restriction marker.
        let marked = "20261023-000000-000000010";
        let marked_dir = crate::paths::job_dir(marked).unwrap();
        std::fs::write(
            marked_dir.join("args.json"),
            r#"{"data":{"data_class":"clinical"}}"#,
        )
        .unwrap();
        let indexed = run_lineage_reindex();
        let row = crate::lineage_db::LineageDb::open()
            .unwrap()
            .get_run(job)
            .unwrap();
        let custody = |dir: &std::path::Path| dir.join(blut_types::trust::CUSTODY_MARKER).exists();
        let (open_custody, marked_custody) = (custody(&dir), custody(&marked_dir));
        let validated = crate::export::Stores::from_env()
            .map(|stores| stores.data.join(crate::custody::CUSTODY_VALIDATED).exists());
        let withheld = crate::export::Stores::from_env().and_then(|stores| {
            let db = crate::lineage_db::LineageDb::open()?;
            let boundary = crate::export::ExportBoundary::open(&db, &stores)?;
            Ok([
                boundary.allows(crate::export::Subject::Job(job))?,
                boundary.allows(crate::export::Subject::Job(marked))?,
            ])
        });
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
        // Reindex wrote neither legacy job a custody word, and the boundary
        // withholds both.
        assert!(!open_custody && !marked_custody);
        assert!(
            validated.unwrap(),
            "reindex migrated and validated the stores"
        );
        assert_eq!(withheld.unwrap(), [false, false]);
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
