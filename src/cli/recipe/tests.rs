// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of `blut recipe`: flags, declare dispatch, launch refusals, sweeps
//! and the trial and remote-cache seams.

use super::*;

#[cfg(test)]
mod experiment_label_tests {
    use super::experiment_label;

    /// `recipe declare registry://plan@prod --run` defaulted the experiment to
    /// the URI and failed with "invalid experiment name" after creating the job.
    #[test]
    fn a_launch_name_always_yields_a_valid_experiment_label() {
        assert_eq!(experiment_label("e2e_train"), "e2e_train");
        assert_eq!(
            experiment_label("registry://plan@prod"),
            "registry___plan_prod"
        );
        assert_eq!(experiment_label("../x"), "_x");
        assert_eq!(experiment_label(""), "plan");
        for name in ["registry://plan@prod", "a b", "-x", ".hidden", "é"] {
            assert!(
                crate::experiment_registry::is_safe_experiment_name(&experiment_label(name)),
                "{name:?}"
            );
        }
    }
}

#[cfg(test)]
mod launch_refusal_tests {
    use super::{JobState, terminal_for_error};
    use crate::framework::{PlanError, StageError};

    #[test]
    fn a_cancelled_plan_is_recorded_as_cancelled() {
        assert_eq!(terminal_for_error(&PlanError::Cancelled).1, "cancelled");
        let stage = PlanError::StageFailed {
            idx: 1,
            stage: "s".into(),
            source: StageError::Cancelled,
        };
        assert_eq!(terminal_for_error(&stage).0, JobState::Cancelled);
        let failed = PlanError::StageFailed {
            idx: 1,
            stage: "s".into(),
            source: StageError::BadInput("x".into()),
        };
        assert_eq!(terminal_for_error(&failed), (JobState::Failed, "failed"));
    }

    /// A launch refused by the scheduler lock used to leave a `failed` job
    /// directory behind in `blut jobs`.
    // The env lock must span the awaited launch: the launch reads these vars.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_launch_refused_by_the_scheduler_lock_leaves_no_job() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let keys = [
            "LAMU_TRAIN_JOBS_DIR",
            "LAMU_TRAIN_DATA_DIR",
            "XDG_DATA_HOME",
            "BLUT_BROKER_CONFIG",
            "BLUT_ADMISSION_DIR",
        ];
        let prev: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs"));
            std::env::set_var("LAMU_TRAIN_DATA_DIR", td.path().join("data"));
            std::env::set_var("XDG_DATA_HOME", td.path().join("xdg"));
            std::env::set_var("BLUT_BROKER_CONFIG", td.path().join("absent-broker.toml"));
            std::env::set_var("BLUT_ADMISSION_DIR", td.path().join("admission"));
        }
        let held = crate::scheduler_lock::acquire_exclusive(
            "test-holder",
            crate::scheduler_lock::LockKind::Training,
        );
        let plan = crate::framework::plan::CompiledPlan::from_components(
            "refused".into(),
            serde_json::json!({}),
            vec![],
        )
        .0;
        let result = super::launch_compiled_plan(
            &crate::framework::Catalog::new(),
            "refused",
            plan,
            None,
            None,
            false,
            crate::config::launcher::LaunchTarget::Local,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            None,
            crate::cli::launch_options::LaunchOptions::default(),
        )
        .await;
        let jobs = crate::jobs::list_jobs();
        drop(held);
        unsafe {
            for (k, v) in prev {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        let err = result
            .expect_err("the held lock must refuse the launch")
            .to_string();
        assert!(err.contains("acquire_exclusive"), "{err}");
        assert!(
            jobs.unwrap().is_empty(),
            "a refused launch must not create a job"
        );
    }
}

#[cfg(test)]
mod pointer_launch_identity_tests {
    struct EnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (key, value) in self.0.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is held for this guard's whole life.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    /// A pointer launch (`recipe declare registry://plan@prod --run`) runs
    /// under the recipe `registry://plan@prod`. An SLA rule could not name
    /// that recipe (its URI failed rule validation), and `lineage reindex`
    /// rebuilt the run under the published spec's name, so a rule scoped to
    /// the pointer could never select the run, before or after a reindex.
    // The env lock must span the awaited launch: the launch reads these vars.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn an_sla_rule_selects_a_pointer_launch_before_and_after_reindex() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let vars: [(&'static str, std::path::PathBuf); 8] = [
            ("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs")),
            ("LAMU_TRAIN_DATA_DIR", td.path().join("data")),
            ("XDG_DATA_HOME", td.path().join("xdg-data")),
            ("XDG_CACHE_HOME", td.path().join("xdg-cache")),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", std::path::PathBuf::new()),
            ("BLUT_BROKER_CONFIG", td.path().join("absent-broker.toml")),
            ("BLUT_ADMISSION_DIR", td.path().join("admission")),
        ];
        let _env = EnvRestore(
            vars.iter()
                .map(|(key, value)| {
                    let previous = std::env::var_os(key);
                    // SAFETY: TEST_ENV_LOCK serializes env mutation.
                    unsafe { std::env::set_var(key, value) };
                    (*key, previous)
                })
                .collect(),
        );

        let reg = super::super::toy_plan::registry();
        let spec = super::super::toy_plan::spec("nightly-spec");
        let plan = spec.compile(&reg).unwrap();
        let uri = "registry://plan@prod";
        let job_id = super::launch_compiled_plan(
            &reg,
            uri,
            plan,
            None,
            None,
            false,
            crate::config::launcher::LaunchTarget::Local,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            Some("plan.prod".into()),
            crate::cli::launch_options::LaunchOptions::default(),
        )
        .await
        .expect("the pointer launch runs");

        let recorded = || {
            crate::lineage_db::LineageDb::open()
                .unwrap()
                .all_runs()
                .unwrap()
                .into_iter()
                .find(|run| run.job_id == job_id)
                .expect("the run is indexed")
        };
        let rules_path = td.path().join("sla.toml");
        std::fs::write(
            &rules_path,
            "[[rule]]\nname = \"prod-runtime\"\nrecipe = \"registry://plan@prod\"\n\
             max_runtime_secs = 60\n\n\
             [[rule]]\nname = \"spec-runtime\"\nrecipe = \"nightly-spec\"\n\
             max_runtime_secs = 60\n",
        )
        .unwrap();
        let rules = crate::sla::load_rules(&rules_path).expect("a pointer URI is a valid scope");
        // Judge the run as if it were still running long past the cap, so the
        // only question is whether a rule selects it.
        let breaches_for = |run: &crate::lineage_db::RunRow| {
            let mut observation = crate::sla::observation_from_run(run).unwrap();
            observation.ended_unix = None;
            let now = observation.started_unix + 3_600;
            crate::sla::evaluate(&rules, &[observation], now)
                .into_iter()
                .map(|breach| breach.rule)
                .collect::<Vec<_>>()
        };

        let live = recorded();
        assert_eq!(live.recipe, uri);
        assert_eq!(breaches_for(&live), vec!["prod-runtime".to_string()]);
        let job_dir = crate::paths::job_dir(&job_id).unwrap();
        assert_eq!(
            crate::framework::PlanGraph::read_from(&job_dir)
                .expect("plan.json")
                .name,
            uri,
            "the graph a reindex reads must name what the run is recorded under"
        );

        // A deleted index is rebuilt from the job dirs: the run keeps its
        // recipe, so the rule still selects it.
        std::fs::remove_file(td.path().join("data").join("lineage.db")).unwrap();
        super::super::lineage::run_lineage_reindex().unwrap();
        let rebuilt = recorded();
        assert_eq!(rebuilt.recipe, uri);
        assert_eq!(breaches_for(&rebuilt), vec!["prod-runtime".to_string()]);
    }
}

#[cfg(test)]
mod sweep_projection_tests {
    use super::project_args;
    use serde_json::json;

    #[test]
    fn projects_named_subtree() {
        // Args nested under the recipe name → that subtree is the Args.
        let cfg = json!({"lamquant_snn": {"epochs": 2, "preset": "fast"}, "other": 9});
        let args = project_args(cfg, "lamquant_snn");
        assert_eq!(args, json!({"epochs": 2, "preset": "fast"}));
    }

    #[test]
    fn flat_config_passes_through() {
        // No subtree under the key → whole config feeds Args verbatim.
        let cfg = json!({"epochs": 1, "labels_dir": "/x"});
        let args = project_args(cfg.clone(), "lamquant_snn");
        assert_eq!(args, cfg);
    }

    #[test]
    fn non_object_subtree_is_not_projected() {
        // A scalar under the key is not a subtree → fall back to whole config.
        let cfg = json!({"lamquant_snn": 5, "epochs": 1});
        let args = project_args(cfg.clone(), "lamquant_snn");
        assert_eq!(args, cfg);
    }
}

#[cfg(test)]
mod recipe_run_flag_tests {
    //! INC D (S4): the `--no-cache` / `--force` flag on `recipe run` parses,
    //! defaults to false (so the no-flag path is byte-identical to before), and
    //! `--force` is an accepted alias.
    use super::{Cli, Command, RecipeCommand};
    use clap::Parser;

    fn no_cache_of(argv: &[&str]) -> bool {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Run { no_cache, .. },
            }) => no_cache,
            other => panic!("expected recipe run, got {other:?}"),
        }
    }

    fn sync_io_of(argv: &[&str]) -> bool {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Run { sync_io, .. },
            }) => sync_io,
            other => panic!("expected recipe run, got {other:?}"),
        }
    }

    #[test]
    fn no_cache_defaults_false() {
        assert!(!no_cache_of(&["blut", "recipe", "run", "demo"]));
    }

    #[test]
    fn no_cache_flag_sets_true() {
        assert!(no_cache_of(&[
            "blut",
            "recipe",
            "run",
            "demo",
            "--no-cache"
        ]));
    }

    #[test]
    fn force_alias_sets_true() {
        assert!(no_cache_of(&["blut", "recipe", "run", "demo", "--force"]));
    }

    #[test]
    fn sync_io_is_explicit_and_defaults_false() {
        assert!(!sync_io_of(&["blut", "recipe", "run", "demo"]));
        assert!(sync_io_of(&["blut", "recipe", "run", "demo", "--sync-io"]));
    }
}

#[cfg(test)]
mod recipe_declare_flag_tests {
    //! INC G (C3): `recipe declare --run` parses (the launch flag), defaults to
    //! render-only (`run=false`), and carries `--shared-cache` / `--no-cache`.
    use super::{Cli, Command, RecipeCommand};
    use clap::Parser;

    fn declare_of(argv: &[&str]) -> (Option<std::path::PathBuf>, bool, bool, bool, bool) {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd:
                    RecipeCommand::Declare {
                        file,
                        args: _,
                        run,
                        shared_cache,
                        no_cache,
                        sync_io,
                        tenant: _,
                        experiment: _,
                        launcher: _,
                        mesh: _,
                        json: _,
                    },
            }) => (file, run, shared_cache, no_cache, sync_io),
            other => panic!("expected recipe declare, got {other:?}"),
        }
    }

    #[test]
    fn declare_defaults_to_render_only() {
        let (file, run, sc, nc, sync_io) = declare_of(&["blut", "recipe", "declare", "r.toml"]);
        assert!(file.is_some());
        assert!(!run, "no --run ⇒ render only (no execution)");
        assert!(!sc);
        assert!(!nc);
        assert!(!sync_io);
    }

    #[test]
    fn declare_run_flag_launches() {
        let (_f, run, _sc, _nc, _sync_io) =
            declare_of(&["blut", "recipe", "declare", "r.toml", "--run"]);
        assert!(run);
    }

    #[test]
    fn declare_run_carries_cache_flags() {
        let (_f, run, sc, nc, sync_io) = declare_of(&[
            "blut",
            "recipe",
            "declare",
            "r.toml",
            "--run",
            "--shared-cache",
            "--force",
            "--sync-io",
        ]);
        assert!(run && sc && nc, "--force aliases --no-cache");
        assert!(sync_io);
    }

    #[test]
    fn declare_args_flag_parses() {
        match Cli::try_parse_from([
            "blut",
            "recipe",
            "declare",
            "r.star",
            "--args",
            r#"{"n":1}"#,
        ])
        .expect("parse")
        .command
        {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { args, .. },
            }) => assert_eq!(args, r#"{"n":1}"#),
            other => panic!("expected declare, got {other:?}"),
        }
    }

    #[test]
    fn declare_launcher_defaults_to_local_and_takes_k8s() {
        let launcher_of = |argv: &[&str]| match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { launcher, .. },
            }) => launcher,
            other => panic!("expected declare, got {other:?}"),
        };
        assert_eq!(
            launcher_of(&["blut", "recipe", "declare", "r.toml", "--run"]),
            "local"
        );
        assert_eq!(
            launcher_of(&[
                "blut",
                "recipe",
                "declare",
                "r.toml",
                "--run",
                "--launcher",
                "k8s"
            ]),
            "k8s"
        );
    }
}

#[cfg(test)]
mod k8s_refusal_tests {
    //! `--launcher k8s` must never fall back to running here. Every surface
    //! that cannot submit to a cluster refuses, naming the operator route.
    use super::*;

    #[test]
    fn the_local_launch_path_refuses_a_k8s_placement() {
        use crate::config::launcher::LaunchTarget;
        refuse_unplaced_local_launch("demo", LaunchTarget::Local).unwrap();
        let msg = refuse_unplaced_local_launch("demo", LaunchTarget::K8s)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("`recipe run`"), "{msg}");
        assert!(msg.contains("kubectl apply"), "{msg}");
        assert!(msg.contains("Nothing ran locally"), "{msg}");
    }

    /// `--launcher p2p` and `cloud` fell through to the local launcher the
    /// same way. The backstop refuses p2p whatever path reached it, and cloud
    /// unless the build has the feature and a queue is configured.
    #[test]
    fn the_local_launch_path_refuses_p2p_and_cloud_placements() {
        use crate::config::launcher::LaunchTarget;
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // SAFETY: serialized by TEST_ENV_LOCK.
        unsafe { std::env::remove_var(crate::config::launcher::CLOUD_QUEUE_ENV) };
        let cloud = if cfg!(feature = "cloud") {
            "BLUT_CLOUD_QUEUE"
        } else {
            "`cloud` feature"
        };
        for (target, names) in [
            (LaunchTarget::P2P, "--launcher p2p --p2p-seed"),
            (LaunchTarget::Cloud, cloud),
        ] {
            let msg = refuse_unplaced_local_launch("demo", target)
                .unwrap_err()
                .to_string();
            assert!(
                msg.contains(&format!(
                    "--launcher {} cannot place 'demo' on this path",
                    target.as_str()
                )),
                "{msg}"
            );
            assert!(msg.contains(names), "{msg}");
        }
    }
}

#[cfg(test)]
mod declare_dispatch_tests {
    //! `compile_declared_recipe` routes by extension and validates inputs
    //! (ADR 0078). These need no real stages — they exercise routing + the
    //! `--args` guards against an EMPTY registry (so a resolvable graph fails
    //! at stage lookup, which is the expected error).
    use super::{
        compile_declared_recipe, resolve_declarative_args_with, resolve_plan_spec_args_with,
    };
    use crate::framework::Catalog;

    fn compile(
        reg: &Catalog,
        path: &std::path::Path,
        args: &str,
    ) -> super::Result<(String, crate::framework::plan::CompiledPlan, usize)> {
        compile_declared_recipe(
            reg,
            path,
            args,
            &crate::tenant::Tenant::default(),
            crate::config::launcher::LaunchTarget::Local,
        )
    }

    fn write(dir: &std::path::Path, name: &str, body: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    // The Ok type holds a CompiledPlan (no Debug), so `unwrap_err` can't be
    // used — pull the error out by hand.
    fn expect_err(
        r: super::Result<(String, crate::framework::plan::CompiledPlan, usize)>,
    ) -> anyhow::Error {
        match r {
            Ok(_) => panic!("expected an Err, got Ok"),
            Err(e) => e,
        }
    }

    #[test]
    fn json_planspec_routes_and_resolves_against_registry() {
        let td = tempfile::tempdir().unwrap();
        let p = write(
            td.path(),
            "s.json",
            r#"{"name":"js","nodes":[{"stage":"nope"}],"edges":[]}"#,
        );
        // Routes to the .json arm, parses, then fails at unknown stage.
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        assert!(
            err.to_string().contains("nope"),
            "names the unknown stage: {err}"
        );
    }

    #[test]
    fn args_rejected_for_toml_and_json() {
        let td = tempfile::tempdir().unwrap();
        let toml = write(td.path(), "r.toml", "name=\"x\"\n[[stages]]\nstage=\"a\"\n");
        let json = write(td.path(), "r.json", r#"{"name":"x","nodes":[],"edges":[]}"#);
        for p in [toml, json] {
            let err = expect_err(compile(&Catalog::new(), &p, r#"{"n":1}"#));
            assert!(
                err.to_string().contains("--args is only for .star"),
                "{err}"
            );
        }
    }

    #[test]
    fn unsupported_extension_is_rejected() {
        let td = tempfile::tempdir().unwrap();
        let p = write(td.path(), "r.yaml", "nope");
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        assert!(
            err.to_string().contains("unsupported recipe extension"),
            "{err}"
        );
    }

    #[test]
    fn declarative_and_nested_planspec_args_are_resolved_before_compile() {
        let mut recipe = crate::recipes::declarative::DeclarativeRecipe::parse(
            "name='x'\n[[stages]]\nstage='a'\nargs={data='dataset://train@v1'}\n",
            "x.toml",
        )
        .unwrap();
        let mut resolve = |value: serde_json::Value| {
            Ok(replace_test_handle(
                value,
                "dataset://train@v1",
                "/verified/train.jsonl",
            ))
        };
        resolve_declarative_args_with(&mut recipe, &mut resolve).unwrap();
        assert_eq!(recipe.stages[0].args["data"], "/verified/train.jsonl");

        let mut spec: crate::framework::plan_spec::PlanSpec =
            serde_json::from_value(serde_json::json!({
                "name": "root",
                "nodes": [{"stage":"a", "args":{"model":"model://enc@staging"}}],
                "edges": [],
                "expansions": [{
                    "parent": 0,
                    "template": {
                        "name":"nested",
                        "nodes":[{"stage":"b", "args":{"data":"dataset://train@v1"}}],
                        "edges": []
                    }
                }]
            }))
            .unwrap();
        let mut resolve = |value: serde_json::Value| {
            let value = replace_test_handle(value, "model://enc@staging", "model-hash");
            Ok(replace_test_handle(
                value,
                "dataset://train@v1",
                "/verified/train.jsonl",
            ))
        };
        resolve_plan_spec_args_with(&mut spec, &mut resolve).unwrap();
        assert_eq!(spec.nodes[0].args["model"], "model-hash");
        assert_eq!(
            spec.expansions[0].template.nodes[0].args["data"],
            "/verified/train.jsonl"
        );
    }

    fn replace_test_handle(value: serde_json::Value, from: &str, to: &str) -> serde_json::Value {
        match value {
            serde_json::Value::String(value) if value == from => to.into(),
            serde_json::Value::Array(values) => values
                .into_iter()
                .map(|value| replace_test_handle(value, from, to))
                .collect::<Vec<_>>()
                .into(),
            serde_json::Value::Object(values) => values
                .into_iter()
                .map(|(key, value)| (key, replace_test_handle(value, from, to)))
                .collect::<serde_json::Map<_, _>>()
                .into(),
            value => value,
        }
    }

    #[test]
    fn empty_args_variants_do_not_trip_the_toml_guard() {
        // `{ }`, `{}\n`, and `null` are all "no args" — they must NOT be
        // mistaken for real args on a .toml recipe (semantic, not string, cmp).
        let td = tempfile::tempdir().unwrap();
        let toml = write(td.path(), "r.toml", "name=\"x\"\n[[stages]]\nstage=\"a\"\n");
        for a in ["{ }", "{}\n", "null"] {
            let err = expect_err(compile(&Catalog::new(), &toml, a));
            // Reaches stage resolution (unknown stage 'a'), NOT the --args guard.
            assert!(
                !err.to_string().contains("--args is only for"),
                "empty args `{a}` wrongly tripped the guard: {err}"
            );
        }
    }

    #[test]
    fn star_route_reports_missing_evaluator_clearly() {
        // `.star` is evaluated OUT OF PROCESS by `blut-dsl` (ADR 0078). When
        // that binary can't be found, the error must be actionable (name the
        // binary + the .json escape hatch), not a raw ENOENT. Point
        // BLUT_DSL_BIN at a path that certainly doesn't exist. (This engine
        // test binary no longer links starlark, so there is no pre-main thread
        // and this scoped env set is sound; TEST_ENV_LOCK serializes it.)
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let p = write(td.path(), "r.star", "def build(args):\n    add(\"x\")\n");
        let prev = std::env::var("BLUT_DSL_BIN").ok();
        unsafe {
            std::env::set_var("BLUT_DSL_BIN", td.path().join("no-such-blut-dsl"));
        }
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BLUT_DSL_BIN", v),
                None => std::env::remove_var("BLUT_DSL_BIN"),
            }
        }
        let msg = err.to_string();
        assert!(
            msg.contains("blut-dsl") && msg.contains(".json"),
            "actionable evaluator-missing error: {msg}"
        );
    }
}

#[cfg(test)]
mod dry_run_footprint_tests {
    use crate::framework::plan::CompiledPlan;
    use crate::framework::{Resource, Stage, StageContext, StageDyn, StageError};
    use std::sync::Arc;

    const MIB: u64 = 1024 * 1024;

    struct Declares256Mib;

    #[async_trait::async_trait]
    impl Stage for Declares256Mib {
        const NAME: &'static str = "declares_256_mib";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = ();
        type Args = serde_json::Value;

        fn resource_envelope(
            &self,
            _args: &serde_json::Value,
        ) -> blut_types::envelope::ResourceEnvelope {
            blut_types::envelope::ResourceEnvelope {
                ram_bytes: 256 * MIB,
                ..Default::default()
            }
        }

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &serde_json::Value,
        ) -> Result<(), StageError> {
            Ok(())
        }
    }

    /// E2E follow-up: the dry run showed "≈ 2.0G" for a stage declaring a
    /// 256 MiB envelope; the launch bills 256 MiB.
    #[test]
    fn a_dry_run_reports_the_declared_envelope_not_the_floor() {
        let stage: Arc<dyn StageDyn> = Arc::new(Declares256Mib);
        let plan = CompiledPlan::from_erased_chain(
            "small",
            serde_json::json!({}),
            vec![(stage, serde_json::json!({}))],
        )
        .unwrap();
        let (footprint, line) = super::dry_run_footprint("small", &plan).unwrap();
        assert_eq!(footprint.ram_bytes, 256 * MIB);
        assert!(line.contains("≈ 256.00 MiB"), "{line}");
        assert!(line.contains("stage 'declares_256_mib'"), "{line}");

        // An undeclared plan is billed the floor, and the line says so.
        let empty = CompiledPlan::from_components("empty".into(), serde_json::json!({}), vec![]).0;
        let (footprint, line) = super::dry_run_footprint("empty", &empty).unwrap();
        assert_eq!(footprint.ram_bytes, 2 * 1024 * MIB);
        assert!(
            line.contains("≈ 2.00 GiB (the compatibility floor"),
            "{line}"
        );
    }
}

#[cfg(test)]
mod sweep_dry_run_tests {
    use super::check_sweep_combo;
    use crate::recipes::recipe::{RecipeCategory, RecipeDef};

    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct SweepArgs {
        #[serde(default)]
        steps: u32,
    }

    static DEF: RecipeDef = RecipeDef {
        name: "sweep_dry",
        description: "d",
        backend_id: "b",
        category: RecipeCategory::User,
        input_kinds: &[],
        output_kind: "k",
        schedule: None,
        args_schema_fn: crate::recipes::recipe::schema_of::<SweepArgs>,
        compile_fn: |raw| {
            crate::recipes::recipe::validate_args_against_schema(
                "sweep_dry",
                &crate::recipes::recipe::schema_of::<SweepArgs>(),
                &raw,
            )?;
            Ok(crate::framework::plan::CompiledPlan::from_components(
                "sweep_dry".into(),
                raw,
                vec![],
            )
            .0)
        },
    };

    /// `--sweep seed=1,2` over a flat config ran two identical combos (the
    /// dot-less key never reached a value), and over a nested config it still
    /// sets a key the recipe never reads. The first now varies the args; the
    /// second is caught before anything runs.
    #[test]
    fn a_sweep_axis_must_reach_the_recipe_args() {
        let flat = tempfile::tempdir().unwrap();
        std::fs::write(flat.path().join("config.yaml"), "steps: 0\n").unwrap();
        let sweep = ["steps=1,2".to_string()];
        let entries = crate::config::expand_and_fingerprint(
            flat.path().to_str().unwrap(),
            "config",
            &[],
            &sweep,
        )
        .unwrap();
        let args: Vec<_> = entries
            .iter()
            .map(|e| super::project_args(e.config.json.clone(), "sweep_dry"))
            .collect();
        assert_eq!(args[0]["steps"], 1);
        assert_eq!(args[1]["steps"], 2);
        assert_eq!(super::first_duplicate(&args), None);

        let nested = tempfile::tempdir().unwrap();
        std::fs::write(
            nested.path().join("config.yaml"),
            "steps: 0\nsweep_dry:\n  steps: 0\n",
        )
        .unwrap();
        let entries = crate::config::expand_and_fingerprint(
            nested.path().to_str().unwrap(),
            "config",
            &[],
            &sweep,
        )
        .unwrap();
        let args: Vec<_> = entries
            .iter()
            .map(|e| super::project_args(e.config.json.clone(), "sweep_dry"))
            .collect();
        assert_eq!(super::first_duplicate(&args), Some((0, 1)));
    }

    /// `--sweep count.stpes=1,2 --dry-run` listed both combos as fine; the
    /// real run then failed every one.
    #[test]
    fn a_dry_run_combo_is_compiled_not_just_listed() {
        let tenant = crate::tenant::Tenant::default();
        let local = crate::config::launcher::LaunchTarget::Local;
        assert!(check_sweep_combo(&DEF, serde_json::json!({"steps": 2}), &tenant, local).is_ok());
        let err = check_sweep_combo(&DEF, serde_json::json!({"stpes": 2}), &tenant, local)
            .expect_err("a misspelled key must fail the dry run");
        assert!(err.to_string().contains("stpes"), "{err}");
    }
}

#[cfg(test)]
mod remote_cache_tests {
    use super::{open_remote_cache, redact_store_location};
    use crate::framework::ContentHash;
    use crate::framework::object_store::ObjectKey;

    #[test]
    fn a_directory_opens_a_filesystem_tier_under_the_prefix() {
        let td = tempfile::tempdir().unwrap();
        let store = open_remote_cache(td.path().to_str().unwrap(), "cache").unwrap();
        let key = ObjectKey::Chunk(ContentHash::of_bytes(b"remote tier"));
        store.put(key, b"remote tier").unwrap();
        assert!(store.contains(key).unwrap());
        assert!(
            td.path().join("cache").is_dir(),
            "objects live under the prefix, not the root"
        );
    }

    #[cfg(not(feature = "s3"))]
    #[test]
    fn a_url_without_the_s3_feature_is_refused_by_name() {
        let err =
            open_remote_cache("s3://bucket/runs", "cache").expect_err("a URL needs the s3 feature");
        assert!(err.to_string().contains("s3"), "{err}");
    }

    #[cfg(feature = "s3")]
    #[test]
    fn an_s3_url_with_credentials_in_it_is_refused() {
        let err = open_remote_cache("s3://key:secret@bucket/runs", "cache")
            .expect_err("credentials in the URL must be refused");
        assert!(!err.to_string().contains("secret"), "{err}");
    }

    #[test]
    fn the_logged_location_keeps_only_scheme_and_bucket() {
        assert_eq!(redact_store_location("s3://bucket/runs/a"), "s3://bucket/…");
        assert_eq!(
            redact_store_location("s3://user:pw@bucket/x"),
            "s3://bucket/…"
        );
        assert_eq!(redact_store_location("/var/cache"), "/var/cache");
    }
}

#[cfg(test)]
mod trial_launch_tests {
    use super::super::launch_options::LaunchOptions;
    use super::with_trial_class;
    use blut_types::admission::QueueClass;

    /// The class of a trial never comes from the terminal it was started on.
    #[test]
    fn a_trial_without_a_class_is_batch() {
        let class = |launch| with_trial_class(launch).class();
        assert_eq!(class(LaunchOptions::default()), Some(QueueClass::Batch));
        let asked = LaunchOptions::default().with_class(QueueClass::Ci);
        assert_eq!(class(asked), Some(QueueClass::Ci));
    }
}

#[cfg(test)]
mod launch_custody_input_tests {
    use super::*;
    use crate::custody::gate::{JudgedLaunch, testing::RuleJudge};
    use crate::custody::{Origin, Verdict};

    /// The origins of the reasons `plan` (with `marker`) is Restricted by,
    /// judged by a rule that holds `ward` Restricted; empty when Open.
    fn restricted_by(
        ward: &std::path::Path,
        plan: &crate::framework::plan::CompiledPlan,
        marker: Option<&RecipeMarker>,
    ) -> Vec<Origin> {
        let judge = RuleJudge::new();
        judge.restrict(ward.display().to_string());
        let inputs = plan_launch_inputs(
            plan,
            marker,
            &crate::cli::launch_options::LaunchOptions::default(),
            None,
        )
        .unwrap();
        let td = tempfile::tempdir().unwrap();
        let judged = JudgedLaunch::judge_by(
            judge,
            "job",
            &td.path().join("job"),
            &crate::tenant::Tenant::default(),
            inputs,
            Some(plan),
            &[],
        );
        match judged.verdict() {
            Verdict::Open => Vec::new(),
            Verdict::Restricted(reasons) => {
                reasons.iter().filter_map(|r| r.origin.clone()).collect()
            }
        }
    }

    fn plan(
        nodes: Vec<serde_json::Value>,
        template: Vec<serde_json::Value>,
    ) -> crate::framework::plan::CompiledPlan {
        crate::framework::plan::CompiledPlan::args_only_for_test(
            serde_json::json!({ "lr": 1 }),
            nodes,
            template,
        )
    }

    /// R1.4: the `--experiment` label a launch names, and the experiment of
    /// its run facts, were never judged, so a label spelling a restricted
    /// record or a withheld job left with the run's experiment. Both are
    /// launch options a stage and the ledgers are handed, judged with them.
    #[test]
    fn the_experiment_label_is_judged_with_the_launch_options() {
        let ward = "/srv/ward7-experiment";
        let open = plan(vec![serde_json::json!({ "lr": 1 })], Vec::new());
        let judged = |launch: &crate::cli::launch_options::LaunchOptions,
                      experiment: Option<&str>| {
            let judge = RuleJudge::new();
            judge.restrict(ward);
            let inputs = plan_launch_inputs(&open, None, launch, experiment).unwrap();
            let td = tempfile::tempdir().unwrap();
            let judged = JudgedLaunch::judge_by(
                judge,
                "job",
                &td.path().join("job"),
                &crate::tenant::Tenant::default(),
                inputs,
                Some(&open),
                &[],
            );
            match judged.verdict() {
                Verdict::Open => Vec::new(),
                Verdict::Restricted(reasons) => reasons
                    .iter()
                    .filter_map(|r| r.origin.clone())
                    .collect::<Vec<_>>(),
            }
        };
        let plain = crate::cli::launch_options::LaunchOptions::default();
        assert_eq!(judged(&plain, Some(ward)), vec![Origin::LaunchOptions]);
        let facts = crate::run_facts::RunFacts {
            experiment: Some(ward.into()),
            ..Default::default()
        };
        let with_facts = crate::cli::launch_options::LaunchOptions::default().with_run_facts(facts);
        assert_eq!(judged(&with_facts, None), vec![Origin::LaunchOptions]);
        assert!(judged(&plain, Some("lr-sweep")).is_empty());
    }

    /// G11: every job of a trial is handed one scratch directory
    /// (`BLUT_TRIAL_DIR`) that no argument names, so the judge never saw
    /// it: a Restricted train job's features left there were read by the
    /// trial's Open champion-eval job. A trial job's launch options name
    /// the trial's earlier jobs, each judged as a job: one not Open makes
    /// the launch Restricted, and an Open one is a grant, through which a
    /// later revocation reaches it.
    #[test]
    fn a_trial_job_is_judged_with_the_jobs_its_scratch_was_handed_to() {
        const EARLIER: &str = "20270101-000000-000000001";
        let open = plan(vec![serde_json::json!({ "lr": 1 })], Vec::new());
        let judged = |trial_jobs: Vec<String>| {
            let judge = RuleJudge::new();
            judge.restrict(EARLIER);
            let launch = crate::cli::launch_options::LaunchOptions::default().with_run_facts(
                crate::run_facts::RunFacts {
                    experiment: Some("digits".into()),
                    trial_id: Some("digits.conv.s3".into()),
                    trial_jobs,
                    ..Default::default()
                },
            );
            let inputs = plan_launch_inputs(&open, None, &launch, None).unwrap();
            let td = tempfile::tempdir().unwrap();
            let judged = JudgedLaunch::judge_by(
                judge,
                "job",
                &td.path().join("job"),
                &crate::tenant::Tenant::default(),
                inputs,
                Some(&open),
                &[],
            );
            match judged.verdict() {
                Verdict::Open => Vec::new(),
                Verdict::Restricted(reasons) => reasons
                    .iter()
                    .filter_map(|r| r.origin.clone())
                    .collect::<Vec<_>>(),
            }
        };
        assert_eq!(
            judged(vec![EARLIER.to_string()]),
            vec![Origin::LaunchOptions]
        );
        assert!(judged(Vec::new()).is_empty());
    }

    /// E10, X22: a `.star` recipe's args may be `{}` while the nodes its
    /// code builds read a clinical path; the launch judged the recipe args
    /// only. Every argument a stage is given is judged, each node's with
    /// its own origin, so such a launch is Restricted by its node.
    #[test]
    fn a_star_recipe_whose_node_args_name_a_clinical_path_is_restricted() {
        let ward = std::path::Path::new("/srv/ward/rec.edf");
        let open = serde_json::json!({ "lr": 1 });
        let star = crate::framework::plan::CompiledPlan::args_only_for_test(
            serde_json::json!({}),
            vec![open.clone(), serde_json::json!({ "data": ward })],
            Vec::new(),
        );
        assert_eq!(
            restricted_by(ward, &star, None),
            vec![Origin::Node { id: "1".into() }]
        );
        assert!(restricted_by(ward, &plan(vec![open], Vec::new()), None).is_empty());
    }

    /// E14, X24: a restriction marker that only a map template carries (no
    /// node has expanded it at launch) made nothing Restricted. Each
    /// template node is judged with its own origin.
    #[test]
    fn a_marker_only_in_a_map_template_is_restricted() {
        let ward = std::path::Path::new("/srv/ward");
        let open = serde_json::json!({ "lr": 1 });
        let marked = serde_json::json!({ "cfg": { "data_class": "clinical" } });
        assert_eq!(
            restricted_by(ward, &plan(vec![open.clone()], vec![marked]), None),
            vec![Origin::Template {
                expansion: "0".into(),
                node: "0".into(),
            }]
        );
        assert!(restricted_by(ward, &plan(vec![open.clone()], vec![open]), None).is_empty());
    }

    /// E10: what the marker records is judged too: a clinical path that only
    /// a resolved handle or the marker's resolved args name makes the launch
    /// Restricted.
    #[test]
    fn the_marker_args_and_resolved_handles_are_judged() {
        let ward = std::path::Path::new("/srv/ward/copy.jsonl");
        let open = || serde_json::json!({ "lr": 1 });
        let mut handles = crate::registry_args::ResolvedHandles::default();
        let resolved: crate::dataset_registry::DatasetResolution =
            serde_json::from_value(serde_json::json!({
                "tenant": "research/dev",
                "name": "ward",
                "version": "v1",
                "dataset_id": "id-ward",
                "source_name": "ward",
                "manifest_sha256": "5".repeat(64),
                "source_path": ward,
                "kind": "jsonl",
                "clinical": false,
                "pinned_at": 1,
            }))
            .unwrap();
        handles.datasets.push(resolved);
        let marker = RecipeMarker {
            name: "r".into(),
            args: open(),
            source_args: Some(open()),
            resolved_handles: handles,
            launcher: None,
        };
        let only_nodes = plan(vec![open()], Vec::new());
        let by = restricted_by(ward, &only_nodes, Some(&marker));
        assert!(
            by.iter().all(|o| matches!(o, Origin::Marker { .. })) && !by.is_empty(),
            "only a resolved handle names its bytes: {by:?}"
        );
        let marker = RecipeMarker {
            args: serde_json::json!({ "data": ward }),
            resolved_handles: Default::default(),
            ..marker
        };
        let by = restricted_by(ward, &only_nodes, Some(&marker));
        assert!(
            by.iter().all(|o| matches!(o, Origin::Marker { .. })) && !by.is_empty(),
            "only the marker's resolved args read it: {by:?}"
        );
    }
}

/// The launch-wide RAM admission on the host queue (the trace13 bakeoff of
/// 2026-12-20, jobs p11 to p13): a class that does not gate `ram` is not held
/// or refused for the box's free RAM; one that does is held within `--wait`,
/// and is then admitted against the reading that ended the hold.
#[cfg(test)]
mod launch_ram_tests {
    use crate::broker::ResourceSnapshot;
    use crate::broker::tenant_quota::queue_launch_snapshots_for_test;
    use crate::cli::launch_options::{LaunchFlags, LaunchOptions};

    struct EnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (key, value) in self.0.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is held for this guard's whole life.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    /// Scratch state with `broker` as broker.toml, so the host queue is on.
    fn scratch(td: &std::path::Path, broker: &str) -> EnvRestore {
        std::fs::write(td.join("broker.toml"), broker).unwrap();
        let vars: [(&'static str, std::path::PathBuf); 11] = [
            ("LAMU_TRAIN_JOBS_DIR", td.join("jobs")),
            ("LAMU_TRAIN_DATA_DIR", td.join("data")),
            ("XDG_DATA_HOME", td.join("xdg-data")),
            ("XDG_CACHE_HOME", td.join("xdg-cache")),
            ("XDG_CONFIG_HOME", td.join("xdg-config")),
            ("XDG_STATE_HOME", td.join("xdg-state")),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", std::path::PathBuf::new()),
            ("BLUT_BROKER_CONFIG", td.join("broker.toml")),
            ("BLUT_ADMISSION_DIR", td.join("admission")),
            ("BLUT_EXP_STATE_DIR", td.join("exp")),
        ];
        EnvRestore(
            vars.iter()
                .map(|(key, value)| {
                    let previous = std::env::var_os(key);
                    // SAFETY: TEST_ENV_LOCK serializes env mutation.
                    unsafe { std::env::set_var(key, value) };
                    (*key, previous)
                })
                .collect(),
        )
    }

    /// The box as p11 found it: 62.5G, 1.5G free (below the 6G floor).
    fn busy() -> ResourceSnapshot {
        ResourceSnapshot {
            mem_total_gb: 62.5,
            mem_avail_gb: 1.5,
            ..Default::default()
        }
    }

    fn free() -> ResourceSnapshot {
        ResourceSnapshot {
            mem_total_gb: 62.5,
            mem_avail_gb: 20.0,
            ..Default::default()
        }
    }

    fn ci_launch(wait: &str) -> LaunchOptions {
        LaunchOptions::from_flags(&LaunchFlags {
            class: Some("ci".into()),
            wait: Some(wait.into()),
            ..LaunchFlags::default()
        })
        .unwrap()
        .resolve()
        .unwrap()
    }

    async fn launch(options: LaunchOptions) -> anyhow::Result<String> {
        let reg = super::super::toy_plan::registry();
        let plan = super::super::toy_plan::spec("ram-hold")
            .compile(&reg)
            .unwrap();
        super::launch_compiled_plan(
            &reg,
            "ram-hold",
            plan,
            None,
            None,
            false,
            crate::config::launcher::LaunchTarget::Local,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            None,
            options,
        )
        .await
    }

    /// No `[queue.admission]`: ram is not gated (the owner's default of
    /// 2026-12-19), so a launch arriving while other jobs hold the box runs.
    /// It used to exit 1 ("effective RAM ceiling 0.000 GiB ... live 0.000
    /// GiB"), and after #309 waited for free RAM it was never told to wait for.
    // The env lock must span the awaited launch: the launch reads these vars.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn an_ungated_class_runs_while_the_box_is_short_of_free_ram() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let _env = scratch(td.path(), "[queue.class.ci]\ncpu_weight = 20\n");
        let options = ci_launch("0");
        assert_eq!(
            options.live_ram(),
            crate::broker::tenant_quota::LiveRam::Shared
        );
        let readings = queue_launch_snapshots_for_test([busy()]);
        let job_id = launch(options).await.expect("not refused or held for RAM");
        assert_eq!(readings.left(), 0, "the launch read the short box");
        assert!(crate::paths::job_dir(&job_id).unwrap().is_dir());
    }

    /// `[queue.admission] ram = true`: the launch is held on `free_ram`; with
    /// `--wait 0` it is not admitted (exit 75), never failed (exit 1).
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_ram_gated_class_is_held_not_failed() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let _env = scratch(td.path(), "[queue.admission]\nram = true\n");
        let options = ci_launch("0");
        assert_eq!(
            options.live_ram(),
            crate::broker::tenant_quota::LiveRam::Gate
        );
        let _readings = queue_launch_snapshots_for_test([busy()]);
        let err = launch(options).await.expect_err("held, then not admitted");
        let holds = err
            .chain()
            .find_map(
                |cause| match cause.downcast_ref::<crate::framework::PlanError>() {
                    Some(crate::framework::PlanError::NotAdmitted { holds, .. }) => {
                        Some(holds.clone())
                    }
                    _ => None,
                },
            )
            .unwrap_or_else(|| panic!("NotAdmitted, not {err:#}"));
        let err = crate::cli::exit::plan_exit(err);
        assert_eq!(crate::cli::exit_code_of(&err), 75, "{err:#}");
        assert_eq!(holds[0].rule, "free_ram");
        assert!(
            crate::jobs::list_jobs().unwrap().is_empty(),
            "no job was made"
        );
    }

    /// The hold ends on a free reading and the gates admit against that same
    /// reading. They used to probe again, so a box that was short again a
    /// moment later refused, with exit 1, what the hold had just let through.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_ram_gated_launch_is_admitted_on_the_reading_that_ended_its_hold() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let _env = scratch(td.path(), "[queue.admission]\nram = true\n");
        let readings = queue_launch_snapshots_for_test([free(), busy()]);
        let job_id = launch(ci_launch("1m"))
            .await
            .expect("admitted on the free reading");
        assert_eq!(readings.left(), 1, "one reading, not a second probe");
        assert!(crate::paths::job_dir(&job_id).unwrap().is_dir());
    }

    /// Without broker.toml there is no queue: the slice-1 refusal stands.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn without_the_host_queue_free_ram_still_gates() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let _env = scratch(td.path(), "");
        std::fs::remove_file(td.path().join("broker.toml")).unwrap();
        let options = ci_launch("0");
        assert_eq!(
            options.live_ram(),
            crate::broker::tenant_quota::LiveRam::Gate
        );
        let _readings = queue_launch_snapshots_for_test([busy()]);
        let err = launch(options).await.expect_err("refused at once");
        assert!(
            format!("{err:#}").contains("effective RAM ceiling"),
            "{err:#}"
        );
    }
}

#[cfg(test)]
mod cluster_settings_tests {
    use crate::config::launcher::LaunchTarget;

    /// SLURM-2: `--launcher ray` handed `BLUT_RAY_RUNTIME_ENV` to `ray job
    /// submit --runtime-env-json` unjudged: Ray uploads the folders its
    /// `working_dir` and `py_modules` name, and sets its `env_vars` in the
    /// job. Slurm's partition, memory and time strings went to the
    /// controller the same way. Each launch to them judges these with it
    /// (origin `Cluster`, docs/EXPORT_BOUNDARY.md §4.4): one whose settings
    /// name what is not Open is Restricted, so refused before any job
    /// exists, as any off-box launch that is not Open is. One that cannot be
    /// judged (a relative upload) is refused outright.
    #[test]
    fn a_cluster_launchers_settings_are_judged_with_the_launch() {
        let sandbox = crate::run_record::test_support::Sandbox::new();
        let judge = crate::custody::gate::testing::RuleJudge::new();
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let ward = sandbox.root().join("ward");
        judge.restrict(ward.display().to_string());
        let tenant = crate::tenant::Tenant::default();
        let launch = |job: &str, target: LaunchTarget| {
            super::judge_launch(
                job,
                &tenant,
                crate::custody::LaunchInputs::default(),
                None,
                &[],
                false,
                target,
                "'toy'",
            )
        };
        let set = |name: &str, value: Option<String>| {
            // SAFETY: the sandbox holds TEST_ENV_LOCK for the whole test.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(name, v),
                    None => std::env::remove_var(name),
                }
            }
        };
        let saved: Vec<_> = ["BLUT_RAY_RUNTIME_ENV", "BLUT_SLURM_PARTITION"]
            .iter()
            .map(|n| (*n, std::env::var(n).ok()))
            .collect();
        let jobs = crate::paths::jobs_dir().unwrap();

        let ray_env = |data: &std::path::Path| {
            serde_json::json!({ "working_dir": "/srv/code", "env_vars": { "DATA": data } })
                .to_string()
        };
        set("BLUT_RAY_RUNTIME_ENV", Some(ray_env(&ward.join("rec.edf"))));
        let refused = launch("r-ward", LaunchTarget::Ray).map(|_| ());
        set(
            "BLUT_RAY_RUNTIME_ENV",
            Some(ray_env(&sandbox.root().join("open"))),
        );
        let open = launch("r-open", LaunchTarget::Ray);
        set(
            "BLUT_RAY_RUNTIME_ENV",
            Some(r#"{"working_dir": "."}"#.into()),
        );
        let relative = launch("r-rel", LaunchTarget::Ray).map(|_| ());
        set("BLUT_RAY_RUNTIME_ENV", None);
        set("BLUT_SLURM_PARTITION", Some(ward.display().to_string()));
        let slurm = launch("s-ward", LaunchTarget::Slurm).map(|_| ());
        let local = launch("l-ward", LaunchTarget::Local);
        for (name, value) in saved {
            set(name, value);
        }

        let refused = refused.expect_err("a restricted runtime env is refused");
        assert!(refused.to_string().contains("cannot place"), "{refused}");
        assert!(
            !jobs.join("r-ward").exists(),
            "refused before any job exists"
        );
        let open = open.expect("an Open runtime env is placed");
        assert_eq!(open.verdict(), &crate::custody::Verdict::Open);
        assert!(
            open.inputs().values.iter().any(|(origin, value)| {
                *origin == crate::custody::Origin::Cluster && value["env_vars"]["DATA"].is_string()
            }),
            "the runtime env is judged as Cluster: {:?}",
            open.inputs().values
        );
        let relative = relative.expect_err("a relative upload is refused");
        assert!(relative.to_string().contains("relative"), "{relative}");
        let slurm = slurm.expect_err("a restricted partition string is refused");
        assert!(slurm.to_string().contains("cannot place"), "{slurm}");
        // A local launch hands the cluster nothing: its verdict ignores them.
        assert_eq!(
            local.expect("local").verdict(),
            &crate::custody::Verdict::Open
        );
    }
}
