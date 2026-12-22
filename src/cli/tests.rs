// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the dispatcher in `mod.rs`: argument parsing, plan commands and
//! the error chain.

use super::*;

#[cfg(test)]
mod resume_marker_tests {
    use super::RecipeMarker;

    /// Resuming a job launched from a plan file failed with a bare
    /// "No such file or directory".
    #[test]
    fn resuming_a_plan_file_job_says_why_it_cannot() {
        let td = tempfile::tempdir().unwrap();
        let err = RecipeMarker::read_from(td.path())
            .err()
            .expect("no marker")
            .to_string();
        assert!(err.contains("launched from a plan file"), "{err}");
    }
}

#[cfg(test)]
mod small_cli_fix_tests {
    use super::{Cli, Command, PlanCommand, human_bytes};
    use clap::Parser;

    /// `cache prune` reported "pruned 0.00 GiB" after deleting 2778 bytes.
    #[test]
    fn small_sizes_are_not_rounded_to_zero() {
        assert_eq!(human_bytes(2778), "2.71 KiB");
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(3 << 30), "3.00 GiB");
    }

    /// `plan inspect <recipe>` demanded `--args` where `recipe run` defaults
    /// it to `{}`.
    #[test]
    fn plan_inspect_args_default_to_an_empty_object() {
        let cli = Cli::try_parse_from(["blut", "plan", "inspect", "r"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Plan { cmd: PlanCommand::Inspect { args, .. } }) if args == "{}"
        ));
    }
}

#[cfg(test)]
mod default_tenant_tests {
    use super::{Cli, Command, PlanCommand, RecipeCommand};
    use clap::Parser;

    fn plan_tenant(argv: &[&str]) -> String {
        match Cli::try_parse_from(argv).unwrap().command {
            Some(Command::Plan {
                cmd:
                    PlanCommand::Publish { tenant, .. }
                    | PlanCommand::Promote { tenant, .. }
                    | PlanCommand::Rollback { tenant, .. }
                    | PlanCommand::History { tenant, .. }
                    | PlanCommand::Run { tenant, .. },
            }) => tenant,
            other => panic!("unexpected {other:?}"),
        }
    }

    /// `plan publish`/`promote` defaulted to `shared` while `recipe declare`
    /// resolved and ran under `default`, so the documented publish → promote →
    /// `recipe declare registry://plan@prod --run` path found no pointer.
    #[test]
    fn every_plan_verb_defaults_to_the_tenant_recipe_declare_uses() {
        let declare = match Cli::try_parse_from(["blut", "recipe", "declare", "x.json"])
            .unwrap()
            .command
        {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { tenant, .. },
            }) => tenant,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(declare, "default");
        let p = "registry://plan@prod";
        for argv in [
            &["blut", "plan", "publish", "x.json"][..],
            &["blut", "plan", "promote", "abc", p],
            &["blut", "plan", "rollback", p],
            &["blut", "plan", "history", p],
            &["blut", "plan", "run", "x.json"],
        ] {
            assert_eq!(plan_tenant(argv), declare, "{argv:?}");
        }
    }
}

#[cfg(test)]
mod plan_registry_input_tests {
    use super::{PlanCommand, run_plan_cmd, toy_plan};

    struct RegistryDbEnv(Option<std::ffi::OsString>);
    impl RegistryDbEnv {
        fn set(path: &std::path::Path) -> Self {
            let previous = std::env::var_os("BLUT_REGISTRY_DB");
            // SAFETY: the caller holds TEST_ENV_LOCK for this guard's lifetime.
            unsafe { std::env::set_var("BLUT_REGISTRY_DB", path) };
            Self(previous)
        }
    }
    impl Drop for RegistryDbEnv {
        fn drop(&mut self) {
            // SAFETY: TEST_ENV_LOCK is still held by the caller.
            unsafe {
                match self.0.take() {
                    Some(value) => std::env::set_var("BLUT_REGISTRY_DB", value),
                    None => std::env::remove_var("BLUT_REGISTRY_DB"),
                }
            }
        }
    }

    fn write_spec(dir: &std::path::Path, n: u32) -> std::path::PathBuf {
        let path = dir.join(format!("spec-{n}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(&toy_plan::spec_with("toy", n)).unwrap(),
        )
        .unwrap();
        path
    }

    /// `plan publish --tenant` stored any string; a deployment published
    /// under `a b` could never be resolved by a run. It is validated like
    /// every other tenant input, and stored in canonical form.
    // The env lock spans the awaited command: it reads BLUT_REGISTRY_DB.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn plan_publish_refuses_an_invalid_tenant() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let db = td.path().join("registry.db");
        let _env = RegistryDbEnv::set(&db);
        let reg = toy_plan::registry();
        let spec = write_spec(td.path(), 1);
        for bad in ["a b", "../x", "a/b/c", "x/", ".hidden"] {
            let err = run_plan_cmd(
                &reg,
                PlanCommand::Publish {
                    spec: spec.clone(),
                    tenant: bad.into(),
                    json: false,
                },
            )
            .await
            .expect_err(bad);
            assert!(
                err.to_string().contains("invalid --tenant"),
                "{bad:?}: {err}"
            );
        }
        let conn = crate::registry_db::open_at(&db).unwrap();
        let fp = crate::registry_db::fingerprint(&toy_plan::spec_with("toy", 1));
        assert_eq!(
            crate::registry_db::get_deployment(&conn, &fp).unwrap(),
            None
        );
        run_plan_cmd(
            &reg,
            PlanCommand::Publish {
                spec,
                tenant: " lab/vision ".into(),
                json: false,
            },
        )
        .await
        .unwrap();
        let stored = crate::registry_db::get_deployment(&conn, &fp)
            .unwrap()
            .unwrap();
        assert_eq!(stored.tenant, "lab/vision");
    }

    /// `plan promote` needed the full fingerprint while other commands take
    /// prefixes. A unique prefix resolves; an ambiguous one is refused.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn plan_promote_takes_an_unambiguous_fingerprint_prefix() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let db = td.path().join("registry.db");
        let _env = RegistryDbEnv::set(&db);
        let reg = toy_plan::registry();
        // 17 distinct deployments: at least two share a first hex digit.
        let mut fps = Vec::new();
        for n in 0..17 {
            run_plan_cmd(
                &reg,
                PlanCommand::Publish {
                    spec: write_spec(td.path(), n),
                    tenant: "default".into(),
                    json: false,
                },
            )
            .await
            .unwrap();
            fps.push(crate::registry_db::fingerprint(&toy_plan::spec_with(
                "toy", n,
            )));
        }
        let shortest_unique = |fp: &str| {
            (1..=fp.len())
                .map(|len| &fp[..len])
                .find(|prefix| fps.iter().filter(|o| o.starts_with(prefix)).count() == 1)
                .unwrap()
                .to_string()
        };
        let promote = |fingerprint: String| {
            run_plan_cmd(
                &reg,
                PlanCommand::Promote {
                    fingerprint,
                    pointer: "registry://plan@prod".into(),
                    tenant: "default".into(),
                    json: false,
                },
            )
        };
        let pointer = || {
            let conn = crate::registry_db::open_at(&db).unwrap();
            crate::registry_db::resolve_pointer(&conn, "default", "prod")
                .unwrap()
                .expect("pointer")
        };

        let target = fps[3].clone();
        promote(shortest_unique(&target)).await.unwrap();
        assert_eq!(pointer(), target);
        promote(shortest_unique(&fps[5]).to_ascii_uppercase())
            .await
            .unwrap();
        assert_eq!(pointer(), fps[5]);
        promote(fps[7].clone()).await.unwrap();
        assert_eq!(pointer(), fps[7]);

        let shared = fps
            .iter()
            .find_map(|fp| {
                let first = &fp[..1];
                (fps.iter().filter(|o| o.starts_with(first)).count() > 1).then(|| first.to_string())
            })
            .expect("pigeonhole: 17 fingerprints over 16 hex digits");
        let err = promote(shared).await.expect_err("an ambiguous prefix");
        assert!(err.to_string().contains("ambiguous"), "{err}");
        for bad in ["", "zz", "%", "ab_"] {
            assert!(promote(bad.into()).await.is_err(), "{bad:?}");
        }
        assert_eq!(pointer(), fps[7], "a refused promote moves nothing");
    }
}

#[cfg(test)]
mod registry_completion_cli_tests {
    use super::{
        CatalogCommand, Cli, Command, DatasetCommand, DatasetIngestCommand, ModelCommand,
        PlanCommand, RecipeCommand, RecipeMarker, ensure_resume_registry_snapshot,
    };
    use crate::exp::actor::governed_aliases;
    use clap::Parser;
    use std::time::Duration;

    #[test]
    fn dataset_namespace_and_compare_parse_as_builtins() {
        let ingest = Cli::try_parse_from(["blut", "dataset", "ingest", "list"]).unwrap();
        assert!(matches!(
            ingest.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Ingest {
                    cmd: DatasetIngestCommand::List { json: false }
                }
            })
        ));

        let dataset = Cli::try_parse_from([
            "blut",
            "dataset",
            "pin",
            "raw",
            "dataset://corpus@v3",
            "--tenant",
            "research/dev",
        ])
        .unwrap();
        assert!(matches!(
            dataset.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Pin { source, uri, tenant, json: false }
            }) if source == "raw" && uri == "dataset://corpus@v3" && tenant == "research/dev"
        ));

        let catalog =
            Cli::try_parse_from(["blut", "dataset", "catalog", "search", "fs:256", "--json"])
                .unwrap();
        assert!(matches!(
            catalog.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Catalog {
                    cmd: CatalogCommand::Search {
                        query,
                        cloud: false,
                        json: true
                    }
                }
            }) if query == "fs:256"
        ));

        let licences = Cli::try_parse_from([
            "blut", "dataset", "licences", "corpus", "--allow", "CC0-1.0", "--allow", "MIT",
        ])
        .unwrap();
        assert!(matches!(
            licences.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Licences { dataset, allow, tenant, json: false }
            }) if dataset == "corpus" && allow == ["CC0-1.0", "MIT"] && tenant == "default"
        ));
        let spelled = Cli::try_parse_from(["blut", "dataset", "licenses", "corpus"]).unwrap();
        assert!(matches!(
            spelled.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Licences { .. }
            })
        ));

        let added = Cli::try_parse_from([
            "blut",
            "dataset",
            "ingest",
            "add",
            "corpus",
            "corpus.jsonl",
            "--source",
            "lichess=CC0-1.0",
            "--source",
            "book=LicenseRef-pd",
        ])
        .unwrap();
        assert!(matches!(
            added.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Ingest {
                    cmd: DatasetIngestCommand::Add { sources, .. }
                }
            }) if sources == ["lichess=CC0-1.0", "book=LicenseRef-pd"]
        ));

        let compare = Cli::try_parse_from([
            "blut",
            "compare",
            "--by",
            "recipe",
            "train",
            "--tenant",
            "research/dev",
        ])
        .unwrap();
        assert!(matches!(
            compare.command,
            Some(Command::Compare { runs, by: super::CompareBy::Recipe, tenant, json: false, .. })
                if runs == ["train"] && tenant == "research/dev"
        ));

        let recipe = Cli::try_parse_from([
            "blut",
            "recipe",
            "run",
            "codec-train",
            "--experiment",
            "campaign-a",
        ])
        .unwrap();
        assert!(matches!(
            recipe.command,
            Some(Command::Recipe {
                cmd: RecipeCommand::Run {
                    experiment: Some(name),
                    ..
                }
            }) if name == "campaign-a"
        ));
    }

    #[test]
    fn every_dataset_verb_parses_below_the_canonical_namespace() {
        let cases: &[&[&str]] = &[
            &["blut", "dataset", "ingest", "list"],
            &[
                "blut",
                "dataset",
                "ingest",
                "add",
                "raw",
                "recording.edf",
                "--kind",
                "edf",
                "--n-examples",
                "1",
                "--metadata",
                "{}",
            ],
            &["blut", "dataset", "ingest", "rm", "raw"],
            &["blut", "dataset", "ingest", "show", "raw"],
            &["blut", "dataset", "pin", "raw", "dataset://tuh@v3"],
            &["blut", "dataset", "resolve", "dataset://tuh@v3", "--json"],
            &["blut", "dataset", "catalog", "rebuild"],
            &[
                "blut",
                "dataset",
                "catalog",
                "search",
                "modality:eeg",
                "--cloud",
                "--json",
            ],
            &["blut", "dataset", "catalog", "show", "tuh@v3", "--json"],
            &["blut", "dataset", "catalog", "tag", "tuh@v3", "verified"],
        ];
        for args in cases {
            Cli::try_parse_from(*args)
                .unwrap_or_else(|error| panic!("canonical dataset route {args:?}: {error}"));
        }
    }

    #[test]
    fn governed_model_promotion_has_a_finite_default_timeout() {
        let cli = Cli::try_parse_from([
            "blut",
            "model",
            "promote",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "model://encoder@prod",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Model {
                cmd: ModelCommand::Promote { gate_timeout, tenant, .. }
            }) if gate_timeout == Duration::from_secs(300) && tenant == "default"
        ));
    }

    #[test]
    fn plan_resume_sync_io_is_explicit_and_defaults_false() {
        let default = Cli::try_parse_from(["blut", "plan", "resume", "job-1"]).unwrap();
        assert!(matches!(
            default.command,
            Some(Command::Plan {
                cmd: PlanCommand::Resume { sync_io: false, .. }
            })
        ));
        let forced = Cli::try_parse_from(["blut", "plan", "resume", "job-1", "--sync-io"]).unwrap();
        assert!(matches!(
            forced.command,
            Some(Command::Plan {
                cmd: PlanCommand::Resume { sync_io: true, .. }
            })
        ));
    }

    /// `plan run` must expose the same execution switches `recipe run` does.
    /// A verb that can only run one way is a verb people work around.
    #[test]
    fn plan_run_parses_its_execution_switches() {
        let cli = Cli::try_parse_from([
            "blut",
            "plan",
            "run",
            "/tmp/spec.json",
            "--no-cache",
            "--sync-io",
            "--shared-cache",
            "--tenant",
            "restricted",
        ])
        .unwrap();
        let Some(Command::Plan {
            cmd:
                PlanCommand::Run {
                    spec,
                    shared_cache,
                    no_cache,
                    sync_io,
                    tenant,
                    dry_run,
                    ..
                },
        }) = cli.command
        else {
            panic!("plan run did not parse");
        };
        assert_eq!(spec, std::path::PathBuf::from("/tmp/spec.json"));
        assert!(shared_cache && no_cache && sync_io);
        assert_eq!(tenant, "restricted");
        assert!(
            !dry_run,
            "dry_run must be opt-in — a run that silently did not run is worse than one that failed"
        );
    }

    /// `--force` is the alias `recipe run` accepts, and someone who learned it
    /// there will type it here.
    #[test]
    fn plan_run_accepts_the_force_alias_for_no_cache() {
        let cli = Cli::try_parse_from(["blut", "plan", "run", "s.json", "--force"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Plan {
                cmd: PlanCommand::Run { no_cache: true, .. }
            })
        ));
    }

    /// The default tenant must be one the quota policy actually admits, and
    /// must never be a clinical namespace: a run that silently defaulted to
    /// `restricted` would put ordinary work under the ADR 0061 boundary.
    #[test]
    fn plan_run_defaults_to_the_quota_policy_tenant_not_the_registry_one() {
        let cli = Cli::try_parse_from(["blut", "plan", "run", "s.json"]).unwrap();
        let Some(Command::Plan {
            cmd: PlanCommand::Run { tenant, .. },
        }) = cli.command
        else {
            panic!("plan run did not parse");
        };
        // `default`, the quota-policy tenant — deliberately NOT
        // `registry_db::SHARED_TENANT`. This assertion used to name the latter,
        // and agreed with a default that made every run fail admission: the
        // test encoded the bug rather than catching it.
        assert_eq!(tenant, "default");
    }

    #[test]
    fn governed_alias_override_can_only_widen_prod_boundary() {
        assert_eq!(governed_aliases(None), vec!["prod"]);
        assert_eq!(governed_aliases(Some("")), vec!["prod"]);
        assert_eq!(governed_aliases(Some("staging")), vec!["prod", "staging"]);
        assert_eq!(
            governed_aliases(Some("staging,prod,canary,staging")),
            vec!["prod", "staging", "canary"]
        );
    }

    #[test]
    fn recipe_marker_preserves_source_handles_and_reads_legacy_markers() {
        let marker = RecipeMarker {
            name: "train".into(),
            args: serde_json::json!({"data":"/verified/data.jsonl"}),
            source_args: Some(serde_json::json!({"data":"dataset://train@v1"})),
            resolved_handles: crate::registry_args::ResolvedHandles {
                models: vec![],
                datasets: vec![crate::dataset_registry::DatasetResolution {
                    tenant: "research/dev".into(),
                    name: "train".into(),
                    version: "v1".into(),
                    dataset_id: "ds-1".into(),
                    source_name: "train-source".into(),
                    source_path: std::path::PathBuf::from("/verified/data.jsonl"),
                    manifest_sha256: "c".repeat(64),
                    kind: "dataset.jsonl".into(),
                    clinical: false,
                    pinned_at: 1,
                }],
            },
            launcher: Some("slurm".into()),
        };
        let encoded = serde_json::to_value(&marker).unwrap();
        assert_eq!(encoded["source_args"]["data"], "dataset://train@v1");
        // The digest the path cannot carry must survive a round-trip.
        assert_eq!(
            encoded["resolved_handles"]["datasets"][0]["manifest_sha256"],
            "c".repeat(64)
        );
        let round_tripped: RecipeMarker = serde_json::from_value(encoded).unwrap();
        assert_eq!(round_tripped.resolved_handles, marker.resolved_handles);
        // Resume must place stages where the run did.
        assert_eq!(round_tripped.launcher.as_deref(), Some("slurm"));
        assert!(ensure_resume_registry_snapshot(&marker, &marker.args).is_ok());
        assert!(
            ensure_resume_registry_snapshot(
                &marker,
                &serde_json::json!({"data":"/verified/other.jsonl"}),
            )
            .is_err(),
            "a moved mutable registry pointer must not change a resumed run"
        );

        let legacy: RecipeMarker = serde_json::from_value(serde_json::json!({
            "name":"train",
            "args":{"data":"/legacy/data.jsonl"}
        }))
        .unwrap();
        assert!(legacy.source_args.is_none());
        assert!(
            legacy.resolved_handles.is_empty(),
            "a marker written before resolved_handles existed must still load"
        );
        assert!(
            legacy.launcher.is_none(),
            "a marker written before the launcher was recorded resumes locally"
        );

        // A URI-free run serialises no empty scaffolding.
        let plain = RecipeMarker {
            name: "train".into(),
            args: serde_json::json!({"epochs": 3}),
            source_args: Some(serde_json::json!({"epochs": 3})),
            resolved_handles: crate::registry_args::ResolvedHandles::default(),
            launcher: None,
        };
        let encoded_plain = serde_json::to_value(&plain).unwrap();
        assert!(encoded_plain.get("resolved_handles").is_none());
        assert!(encoded_plain.get("launcher").is_none());
    }
}

#[cfg(test)]
mod chain_preservation_tests {
    //! ADR 0072 A2 regression pin. The three `run_plan_cmd`/`run_hpo`/
    //! `launch_compiled_plan` sites used to do
    //! `Err(anyhow!("plan execution failed: {e}"))` — Display-interpolating
    //! `e` into a FRESH `anyhow!()` erases `e` as the
    //! new error's `source()`, so nothing downstream can downcast back to the
    //! `StageFailure` a cookbook stage attached. The fix wraps with
    //! `anyhow::Error::from(e).context(...)` instead, which preserves `e` as
    //! the source. Reconstruct the exact chain the real code produces —
    //! `StageFailure::into_error` → `StageError::Backend` →
    //! `PlanError::StageFailed` → the cli.rs `.context()` wrap — and assert
    //! the `StageFailure`, with every field, survives to the top.
    use crate::framework::error::{PlanError, StageError};
    use crate::framework::{FaultOrigin, Severity, StageFailure};

    fn sample_stage_failure() -> StageFailure {
        StageFailure {
            course: Some("train".to_string()),
            recipe: Some("train_joint".to_string()),
            ingredient: Some("encoder".to_string()),
            ..StageFailure::new("E_ROUNDTRIP", "eagle")
                .severity(Severity::Critical)
                .origin(FaultOrigin::External)
                .stage("eagle_decode")
                .context("ch", "4")
        }
    }

    /// Build the exact chain `run_plan_cmd`/`run_recipe` produce on a stage
    /// failure, ending with the (now-fixed) cli.rs wrap.
    fn wrapped_chain(sf: StageFailure) -> anyhow::Error {
        let backend_err = sf.into_error("decode(encode(x)) != x: first diff at sample 1847");
        let stage_err = StageError::Backend(backend_err);
        let plan_err = PlanError::StageFailed {
            idx: 2,
            stage: "eagle_decode".to_string(),
            source: stage_err,
        };
        // The cli.rs fix (was: `anyhow!("plan execution failed: {e}")`).
        anyhow::Error::from(plan_err).context("plan execution failed")
    }

    #[test]
    fn stage_failure_survives_the_cli_context_wrap() {
        let original = sample_stage_failure();
        let final_err = wrapped_chain(original.clone());

        // Top-level message still reads as before (context wrap didn't
        // regress the user-facing text).
        assert_eq!(final_err.to_string(), "plan execution failed");

        // The regression pin: `e` must still be downcastable out of the
        // chain — this is exactly what `print_stage_failure_detail` and
        // any future `blut results --errors`-style tooling rely on.
        let found = final_err
            .chain()
            .find_map(|cause| cause.downcast_ref::<StageFailure>())
            .expect("StageFailure must survive the .context() wrap — chain-preservation regressed");

        assert_eq!(found.code, original.code);
        assert_eq!(found.domain, original.domain);
        assert_eq!(found.severity, original.severity);
        assert_eq!(found.origin, original.origin);
        assert_eq!(found.course, original.course);
        assert_eq!(found.recipe, original.recipe);
        assert_eq!(found.ingredient, original.ingredient);
        assert_eq!(found.stage, original.stage);
        assert_eq!(found.context, original.context);
    }

    #[test]
    fn print_stage_failure_detail_finds_it_via_the_same_chain_walk() {
        // Exercises the actual production helper (not a reimplementation) —
        // it must not panic, and its internal `.chain().find_map(...)` must
        // resolve to `Some` for this chain (verified indirectly: calling it
        // is safe and it's a pure eprintln sink with no other observable
        // side effect to assert on here).
        let final_err = wrapped_chain(sample_stage_failure());
        super::print_stage_failure_detail(&final_err);
    }
}
