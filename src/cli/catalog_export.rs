// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut catalog export` — the read-only catalog manifest ADR 0111's Python
//! SDK validates against — and `blut catalog check`, the kind and naming
//! check a cookbook's CI runs (#175).
//!
//! The command was `blut registry` until 0.4. That name stays as a hidden
//! alias that prints one deprecation line on stderr, removed in 0.5; the SDK
//! still calls `blut registry export` and reads only stdout. The model
//! registry (`blut model`) keeps its name.
//!
//! This is the ONLY engine surface that ADR exposes for the SDK, and it is
//! deliberately read-only: the SDK is a client of the CLI, like a `kubectl`
//! adapter. It opens no socket, embeds no runtime, and this command mutates
//! nothing.
//!
//! **Why the SDK needs a manifest at all.** Without one, a typo in a stage name
//! or an arg is only caught after the plan is submitted — a round trip through
//! job creation to learn that `lamquant_joint_codc` does not exist. The
//! manifest lets the client refuse before submission. The engine still
//! re-validates authoritatively on `recipe declare`; this is an early "no", not
//! a substitute for the real check, and a client that skipped it would be
//! caught anyway.
//!
//! **Two namespaces, both exported, not interchangeable.** A `PlanSpec` node
//! names a STAGE (resolved via `resolve_stage` over `stages_erased`); a
//! recipe is a named pre-composed chain (resolved via `find` over `recipes`).
//! They are separate registries with barely-overlapping contents, so a client
//! handed only one of them would either reject every valid plan or fail to
//! catch any typo. `stages` also carries each stage's input/output kinds — the
//! information that decides which stages may legally be wired together, and
//! the only part of the kind-check a client can approximate before submitting.
//!
//! The args schema is the recipe's OWN `args_schema_fn`, not a re-description
//! of it. A second hand-written description of the same arguments is exactly
//! the drift the module-ownership rule forbids — one canonical owner per contract.

use anyhow::Result;
use clap::Subcommand;
use serde::Serialize;

#[derive(Subcommand, Debug)]
pub(super) enum CatalogExportCommand {
    /// Print the live recipe catalog as JSON: every registered recipe with its
    /// args schema and artifact kinds. Consumed by `blut-sdk`.
    // ADR 0111.
    Export {
        /// Pretty-print instead of one dense line.
        #[arg(long, default_value_t = false)]
        pretty: bool,
        /// Accepted for consistency with the other `--json` commands. The
        /// output is always JSON.
        // ADR 0111 documents `blut registry export --json`.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Check the registered cookbooks for kind and naming problems: two
    /// cookbooks of one name or one artifact kind, and a stage that consumes
    /// a kind no registered stage produces and no cookbook lists in
    /// graph_inputs(). Exits 1 on any finding; notes do not fail. For a
    /// cookbook's own CI; a normal run does not fail on these.
    Check {
        /// Print the result as JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    // Removed by ADR 0170.
    /// Removed in 0.4: use `blut dataset catalog rebuild`.
    #[command(hide = true)]
    Rebuild {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    // Removed by ADR 0170.
    /// Removed in 0.4: use `blut dataset catalog search`.
    #[command(hide = true)]
    Search {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    // Removed by ADR 0170.
    /// Removed in 0.4: use `blut dataset catalog show`.
    #[command(hide = true)]
    Show {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    // Removed by ADR 0170.
    /// Removed in 0.4: use `blut dataset catalog tag`.
    #[command(hide = true)]
    Tag {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
}

impl CatalogExportCommand {
    fn verb(&self) -> &'static str {
        match self {
            Self::Export { .. } => "export",
            Self::Check { .. } => "check",
            Self::Rebuild { .. } => "rebuild",
            Self::Search { .. } => "search",
            Self::Show { .. } => "show",
            Self::Tag { .. } => "tag",
        }
    }
}

/// `blut catalog <verb>` for a verb of the dataset catalog, which ADR 0170 moved
/// to `blut dataset catalog`. Before 0.4 `blut catalog` was not a command and
/// these were refused the same way; the cookbook catalog keeps that route.
fn moved_to_dataset_catalog(verb: &str, rest: &[String]) -> anyhow::Error {
    let suffix = if rest.is_empty() {
        String::new()
    } else {
        format!(" {}", rest.join(" "))
    };
    anyhow::anyhow!(
        "`blut catalog {verb}` was removed by ADR 0170; use `blut dataset catalog {verb}{suffix}` \
         (`blut catalog` is the cookbook catalog: export, check)"
    )
}

/// The `catalog check` result.
#[derive(Debug, Serialize)]
pub struct CheckReport {
    /// `Catalog::validate`'s refusal, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub registry_error: Option<String>,
    pub findings: Vec<CheckLine>,
}

/// One finding of `catalog check`, as JSON.
#[derive(Debug, Serialize)]
pub struct CheckLine {
    /// `error` or `note`.
    pub level: &'static str,
    pub message: String,
    #[serde(flatten)]
    pub finding: crate::framework::cookbook::KindFinding,
}

impl CheckReport {
    /// Whether `catalog check` fails: a validation error or any finding that
    /// is not a note.
    pub fn failed(&self) -> bool {
        self.registry_error.is_some() || self.findings.iter().any(|f| f.level == "error")
    }
}

/// Run [`Catalog::validate`] and [`Catalog::check_kinds`].
///
/// [`Catalog::validate`]: crate::framework::Catalog::validate
/// [`Catalog::check_kinds`]: crate::framework::Catalog::check_kinds
pub fn check_catalog(reg: &crate::framework::Catalog) -> CheckReport {
    CheckReport {
        registry_error: reg.validate().err().map(|e| e.to_string()),
        findings: reg
            .check_kinds()
            .into_iter()
            .map(|finding| CheckLine {
                level: if finding.is_note() { "note" } else { "error" },
                message: finding.to_string(),
                finding,
            })
            .collect(),
    }
}

/// One recipe, as the SDK sees it.
#[derive(Debug, Serialize)]
pub struct RecipeManifest {
    pub name: String,
    pub description: String,
    pub backend_id: String,
    pub category: crate::recipes::recipe::Course,
    /// Artifact kind IDs consumed. Empty when the recipe's first stage takes
    /// the unit graph-input.
    pub input_kinds: Vec<String>,
    pub output_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// The recipe's own args JSON schema, verbatim.
    pub args_schema: serde_json::Value,
}

/// One STAGE, as the SDK sees it — the vocabulary a `PlanSpec` node names.
///
/// Distinct from a recipe and not interchangeable with one: `SpecNode::stage`
/// resolves through [`Catalog::resolve_stage`], which reads
/// `Cookbook::stages_erased`, while a recipe is a named, pre-composed chain
/// resolved through `Catalog::find`. A client that validated plan nodes
/// against the recipe list would reject every legitimate plan, because the two
/// namespaces barely overlap.
#[derive(Debug, Serialize)]
pub struct StageManifest {
    pub name: String,
    /// Artifact kind consumed. The unit kind for a graph source.
    pub input_kind: String,
    pub output_kind: String,
    /// Element kind when `output_kind` is a list — the kind a `map_output`
    /// template's root receives. Absent for a non-list output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub element_kind: Option<String>,
    /// The stage's own args JSON schema (`StageDyn::args_schema`), verbatim.
    ///
    /// Without this a client can only catch a misspelled STAGE, while the
    /// mistake people actually make is a misspelled ARG — the stage resolves,
    /// the plan submits, and the run fails later against a schema the client
    /// could have checked up front.
    pub args_schema: serde_json::Value,
    /// For a node of an installed cookbook only: the folder it was added from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// For a node of an installed cookbook only: its inputs, by name, with
    /// their kinds. A plan binds them in the node's `args.in`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inputs: Option<std::collections::BTreeMap<String, String>>,
    /// For a node of an installed cookbook only: its outputs and their kinds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outputs: Option<std::collections::BTreeMap<String, String>>,
}

/// The exported catalog.
#[derive(Debug, Serialize)]
pub struct CatalogManifest {
    /// Manifest format version. Bumped when the SHAPE changes, so an SDK
    /// pinned to an older engine can refuse loudly instead of mis-reading a
    /// field that moved. Additive fields do NOT bump it — same rule as
    /// `PLAN_SPEC_VERSION`.
    pub manifest_version: u32,
    /// Engine version that produced it, for the same reason.
    pub engine_version: String,
    /// The IR version this engine compiles (`PLAN_SPEC_VERSION`).
    ///
    /// ADR 0111's Validation section names version skew as the way this
    /// decision rots: an SDK mirroring PlanSpec v1 against an engine that
    /// moved to v2 would emit plans that parse and mean something subtly
    /// different. Publishing the number here is what lets a client detect that
    /// itself, instead of the skew being found in the field.
    pub plan_spec_version: u32,
    /// The stage palette: what a `PlanSpec` node may name, with the kinds that
    /// decide which stages may be wired together.
    pub stages: Vec<StageManifest>,
    pub recipes: Vec<RecipeManifest>,
}

pub const MANIFEST_VERSION: u32 = 1;

/// Build the manifest from the live registry.
pub fn build_manifest(reg: &crate::framework::Catalog) -> CatalogManifest {
    // `name` is the short name, or `<cookbook>.<recipe>` where two cookbooks
    // register the same name (#174).
    let mut recipes: Vec<RecipeManifest> = reg
        .recipes_by_cookbook()
        .map(|(cookbook, d)| RecipeManifest {
            name: reg.recipe_id(cookbook, d.name),
            description: d.description.to_string(),
            backend_id: d.backend_id.to_string(),
            category: d.category,
            input_kinds: d.input_kinds.iter().map(|k| k.to_string()).collect(),
            output_kind: d.output_kind.to_string(),
            schedule: d.schedule.map(|s| s.to_string()),
            args_schema: (d.args_schema_fn)(),
        })
        .collect();
    // Sorted by name so the export is byte-stable across runs: a manifest that
    // reordered itself would show a spurious diff every time it was regenerated,
    // and any consumer checksumming it would thrash.
    recipes.sort_by(|a, b| a.name.cmp(&b.name));
    // `ingredient_palette` already sorts by name (then cookbook), which is the
    // ordering guarantee this export needs. It lists every stage; `name` is the
    // short name, or `<cookbook>.<stage>` where two cookbooks register the same
    // name (#174), so an export with no shared name is unchanged. The palette
    // does not carry the args schema, so the stage is re-resolved to read it
    // rather than widening `Ingredient` — that struct is the console DAG
    // builder's contract, and a field only this command wants does not belong
    // in it. Constructing a stage is a trivial `Arc::new` and nothing runs,
    // which is the same assumption the palette itself makes.
    let stages = reg
        .ingredient_palette()
        .into_iter()
        .map(|i| {
            let name = reg.stage_id(&i.cookbook, &i.stage);
            if let Some(node) = reg
                .manifest(&i.cookbook)
                .and_then(|m| m.node(&i.stage).map(|node| (m.entry.source.clone(), node)))
            {
                let (source, node) = node;
                return StageManifest {
                    args_schema: crate::cookbooks::schema::args_schema(&node.args),
                    name,
                    input_kind: i.input_kind,
                    output_kind: i.output_kind,
                    element_kind: i.element_kind,
                    source: Some(source),
                    inputs: Some(
                        node.inputs
                            .iter()
                            .map(|(port, d)| (port.clone(), d.kind.clone()))
                            .collect(),
                    ),
                    outputs: Some(
                        node.outputs
                            .iter()
                            .map(|(port, d)| (port.clone(), d.kind.clone()))
                            .collect(),
                    ),
                };
            }
            StageManifest {
                source: None,
                inputs: None,
                outputs: None,
                args_schema: reg
                    .instantiate_stage(&name)
                    .map(|stage| stage.args_schema())
                    // Unreachable: the name came from the palette, which is
                    // built from the same `stages_erased` list this resolves
                    // against. Emitting an empty schema rather than panicking
                    // keeps a corrupt registry from taking down a read-only
                    // command.
                    .unwrap_or(serde_json::Value::Null),
                name,
                input_kind: i.input_kind,
                output_kind: i.output_kind,
                element_kind: i.element_kind,
            }
        })
        .collect();
    CatalogManifest {
        manifest_version: MANIFEST_VERSION,
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        plan_spec_version: crate::framework::plan_spec::PLAN_SPEC_VERSION,
        stages,
        recipes,
    }
}

/// Deprecated name of [`check_catalog`], removed in 0.5.
#[deprecated(
    since = "0.4.0-alpha.1",
    note = "renamed to `check_catalog`; `check_registry` is removed in 0.5"
)]
pub fn check_registry(reg: &crate::framework::Catalog) -> CheckReport {
    check_catalog(reg)
}

/// The one stderr line `blut registry …` prints before it runs.
pub(crate) fn deprecation_line(verb: &str) -> String {
    format!(
        "warning: `blut registry {verb}` is deprecated and will be removed in 0.5; \
         use `blut catalog {verb}`"
    )
}

/// `blut registry …`, the 0.3 spelling: warn once, then run as `blut catalog`.
pub(super) fn run_deprecated_registry(
    reg: &crate::framework::Catalog,
    cmd: CatalogExportCommand,
) -> Result<()> {
    eprintln!("{}", deprecation_line(cmd.verb()));
    run_catalog(reg, cmd)
}

pub(super) fn run_catalog(
    reg: &crate::framework::Catalog,
    cmd: CatalogExportCommand,
) -> Result<()> {
    let cmd_verb = cmd.verb();
    match cmd {
        CatalogExportCommand::Export { pretty, json: _ } => {
            let manifest = build_manifest(reg);
            let body = if pretty {
                serde_json::to_string_pretty(&manifest)?
            } else {
                serde_json::to_string(&manifest)?
            };
            println!("{body}");
            Ok(())
        }
        CatalogExportCommand::Check { json } => {
            let report = check_catalog(reg);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                if let Some(error) = &report.registry_error {
                    println!("error: {error}");
                }
                for line in &report.findings {
                    match line.level {
                        "note" => println!("{}", line.message),
                        _ => println!("error: {}", line.message),
                    }
                }
                if !report.failed() {
                    println!("catalog check: no findings");
                }
            }
            if report.failed() {
                let errors = report
                    .findings
                    .iter()
                    .filter(|f| f.level == "error")
                    .count()
                    + usize::from(report.registry_error.is_some());
                return Err(super::exit::CliExit::new(
                    1,
                    format!("catalog check: {errors} finding(s)"),
                ));
            }
            Ok(())
        }
        CatalogExportCommand::Rebuild { rest }
        | CatalogExportCommand::Search { rest }
        | CatalogExportCommand::Show { rest }
        | CatalogExportCommand::Tag { rest } => Err(moved_to_dataset_catalog(cmd_verb, &rest)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    #[test]
    fn catalog_export_parses() {
        let cli = Cli::try_parse_from(["blut", "catalog", "export"]).expect("parse");
        match cli.command {
            Some(Command::Catalog {
                cmd: CatalogExportCommand::Export { pretty, .. },
            }) => assert!(!pretty, "dense by default — it is machine input"),
            other => panic!("expected catalog export, got {other:?}"),
        }
        let cli = Cli::try_parse_from(["blut", "catalog", "export", "--pretty"]).expect("parse");
        assert!(matches!(
            cli.command,
            Some(Command::Catalog {
                cmd: CatalogExportCommand::Export { pretty: true, .. }
            })
        ));
    }

    #[test]
    fn the_0_3_registry_spelling_still_parses() {
        // blut-sdk (frozen, ADR 0111) shells `blut registry export`; the hidden
        // alias keeps that working until 0.5.
        let cli = Cli::try_parse_from(["blut", "registry", "export", "--json"]).expect("parse");
        assert!(matches!(
            cli.command,
            Some(Command::Registry {
                cmd: CatalogExportCommand::Export { json: true, .. }
            })
        ));
        let cli = Cli::try_parse_from(["blut", "registry", "check"]).expect("parse");
        assert!(matches!(
            cli.command,
            Some(Command::Registry {
                cmd: CatalogExportCommand::Check { json: false }
            })
        ));
        assert_eq!(
            deprecation_line("export"),
            "warning: `blut registry export` is deprecated and will be removed in 0.5; \
             use `blut catalog export`"
        );
    }

    #[test]
    fn the_dataset_verbs_still_point_at_the_dataset_catalog() {
        // Before 0.4 `blut catalog …` was refused with a route to `blut dataset
        // catalog` (ADR 0170). The cookbook catalog took the name; the old
        // dataset verbs must keep that route, not fail as unknown subcommands.
        let reg = crate::framework::Catalog::new();
        for (argv, expected) in [
            (
                vec!["catalog", "search", "modality:eeg"],
                "blut dataset catalog search modality:eeg",
            ),
            (vec!["catalog", "rebuild"], "blut dataset catalog rebuild"),
            (
                vec!["catalog", "show", "tuh@v3", "--json"],
                "blut dataset catalog show tuh@v3 --json",
            ),
            (
                vec!["catalog", "tag", "tuh@v3", "verified"],
                "blut dataset catalog tag tuh@v3 verified",
            ),
        ] {
            let cli = Cli::try_parse_from(std::iter::once("blut").chain(argv.iter().copied()))
                .expect("a dataset verb under `catalog` must parse");
            let Some(Command::Catalog { cmd }) = cli.command else {
                panic!("expected the catalog command for {argv:?}");
            };
            let message = run_catalog(&reg, cmd)
                .expect_err("a dataset verb must be refused")
                .to_string();
            assert!(message.contains("removed by ADR 0170"), "{message}");
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn an_empty_registry_exports_a_valid_empty_manifest() {
        // blut-core ships no recipes of its own; the catalog is whatever
        // cookbooks register. An engine with none must still emit a manifest an
        // SDK can parse, not an error or a bare `[]` with no version.
        let reg = crate::framework::Catalog::new();
        let m = build_manifest(&reg);
        assert_eq!(m.manifest_version, MANIFEST_VERSION);
        assert!(m.recipes.is_empty());
        let v: serde_json::Value = serde_json::to_value(&m).unwrap();
        assert!(v.get("manifest_version").is_some());
        assert!(v.get("engine_version").is_some());
        assert!(v["recipes"].is_array());
        assert!(v["stages"].is_array());
        assert_eq!(
            v["plan_spec_version"],
            crate::framework::plan_spec::PLAN_SPEC_VERSION,
            "the manifest must publish the IR version a client is expected to mirror"
        );
    }

    #[test]
    fn stages_are_exported_separately_from_recipes() {
        // A `PlanSpec` node names a STAGE, never a recipe. Exporting only the
        // recipe list would give a client a catalog that rejects every valid
        // plan while looking like it validated one, so the two namespaces must
        // both be present and must not be conflated.
        let reg = crate::framework::Catalog::new();
        let m = build_manifest(&reg);
        let v = serde_json::to_value(&m).unwrap();
        assert!(
            v.as_object().unwrap().contains_key("stages"),
            "the stage palette is the plan vocabulary and must always be present"
        );
        // Bare blut-core registers neither, but the KEYS must exist regardless
        // so a client can tell "no stages" from "no such field".
        assert!(v["stages"].as_array().unwrap().is_empty());
    }

    #[test]
    fn stage_entries_expose_the_kinds_that_decide_wiring() {
        // Kinds are what `from_erased_graph` checks. Without them the manifest
        // could only catch name typos, not a producer wired into a consumer
        // that cannot accept its output.
        let s = StageManifest {
            name: "x".into(),
            input_kind: "unit".into(),
            output_kind: "list<thing>".into(),
            element_kind: Some("thing".into()),
            args_schema: serde_json::json!({}),
            source: None,
            inputs: None,
            outputs: None,
        };
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["input_kind"], "unit");
        assert_eq!(v["output_kind"], "list<thing>");
        assert_eq!(v["element_kind"], "thing");
        // A non-list stage omits `element_kind` rather than emitting null, so
        // "absent" reads the same as the Rust `Option::None` it came from.
        let plain = StageManifest {
            name: "y".into(),
            input_kind: "a".into(),
            output_kind: "b".into(),
            element_kind: None,
            args_schema: serde_json::json!({}),
            source: None,
            inputs: None,
            outputs: None,
        };
        let v = serde_json::to_value(&plain).unwrap();
        assert!(v.as_object().unwrap().get("element_kind").is_none());
    }

    /// The 0.3 export: stages sorted and de-duplicated by name, each named by
    /// its short name, recipes by theirs. Kept here to prove the engine's own
    /// cookbooks export the same bytes now that the palette lists every entry
    /// and a shared name is qualified (#174).
    fn manifest_as_in_0_3(reg: &crate::framework::Catalog) -> CatalogManifest {
        let mut stages: Vec<(&str, crate::framework::stage::ErasedStageCtor)> = Vec::new();
        for cookbook in [
            &crate::checks::ChecksCookbook as &dyn crate::framework::Cookbook,
            &crate::connectors::ConnectorsCookbook,
            &crate::commands::CommandsCookbook,
        ] {
            stages.extend(cookbook.stages_erased().iter().copied());
        }
        stages.sort_by(|a, b| a.0.cmp(b.0));
        stages.dedup_by(|a, b| a.0 == b.0);
        let stages: Vec<StageManifest> = stages
            .into_iter()
            .map(|(name, ctor)| {
                let s = ctor();
                StageManifest {
                    name: name.to_string(),
                    input_kind: s.input_kind().to_string(),
                    output_kind: s.output_kind().to_string(),
                    element_kind: s.output_element_kind().map(str::to_string),
                    args_schema: s.args_schema(),
                    source: None,
                    inputs: None,
                    outputs: None,
                }
            })
            .collect();
        let mut recipes: Vec<RecipeManifest> = reg
            .all()
            .map(|d| RecipeManifest {
                name: d.name.to_string(),
                description: d.description.to_string(),
                backend_id: d.backend_id.to_string(),
                category: d.category,
                input_kinds: d.input_kinds.iter().map(|k| k.to_string()).collect(),
                output_kind: d.output_kind.to_string(),
                schedule: d.schedule.map(|s| s.to_string()),
                args_schema: (d.args_schema_fn)(),
            })
            .collect();
        recipes.sort_by(|a, b| a.name.cmp(&b.name));
        CatalogManifest {
            manifest_version: MANIFEST_VERSION,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            plan_spec_version: crate::framework::plan_spec::PLAN_SPEC_VERSION,
            stages,
            recipes,
        }
    }

    #[test]
    fn the_engine_cookbooks_export_the_same_bytes_as_before() {
        let mut reg = crate::framework::Catalog::new();
        crate::checks::register(&mut reg);
        crate::connectors::register(&mut reg);
        crate::commands::register(&mut reg);
        let now = serde_json::to_string(&build_manifest(&reg)).unwrap();
        let before = serde_json::to_string(&manifest_as_in_0_3(&reg)).unwrap();
        assert!(!build_manifest(&reg).stages.is_empty());
        assert_eq!(now, before);
    }

    #[test]
    fn the_manifest_is_byte_stable_across_builds() {
        // A consumer may checksum this. Two builds of the same registry must
        // produce identical bytes, which is why recipes are sorted by name.
        let reg = crate::framework::Catalog::new();
        let a = serde_json::to_string(&build_manifest(&reg)).unwrap();
        let b = serde_json::to_string(&build_manifest(&reg)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn recipes_are_sorted_by_name_not_registration_order() {
        // Registration order is whatever the cookbook slice happens to be, and
        // it changes when someone reorders a list for unrelated reasons.
        let reg = crate::framework::Catalog::new();
        let m = build_manifest(&reg);
        let names: Vec<&str> = m.recipes.iter().map(|r| r.name.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted);
    }

    #[test]
    fn catalog_export_accepts_json() {
        // E2E regression: `blut registry export --json` (the spelling ADR 0111
        // documents) was rejected as an unexpected argument.
        assert!(Cli::try_parse_from(["blut", "catalog", "export", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["blut", "registry", "export", "--json"]).is_ok());
    }
}
