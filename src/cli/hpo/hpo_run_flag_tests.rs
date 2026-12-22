// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use clap::Parser;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{
    Cli, Command, HpoCommand, HpoTrialAdmission, constrain_dynamic_hpo_admission,
    hpo_node_admission_resolver, hpo_selected_footprint, hpo_trial_of_topo, hpo_trial_recipe_args,
};
use crate::broker::Footprint;
use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::async_io::{
    IoMode, TrainingIoCandidate, TrainingIoDowngradeReason, TrainingIoHints,
};
use crate::framework::error::StageError;
use crate::framework::executor::{
    ExecCtx, TrainingIoNodeAdmission, prepare_plan_for_parallel_execution,
};
use crate::framework::plan::CompiledPlan;
use crate::framework::resource::Resource;
use crate::framework::stage::{Stage, StageContext, StageDyn};
use crate::hpo::TrialPlan;

const GIB: u64 = crate::broker::footprint::GIB;
const MIB: u64 = 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
struct AdmissionArgs {}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AdmissionValue;

impl Artifact for AdmissionValue {
    const KIND: &'static str = "hpo-admission-value";
    const SCHEMA: u32 = 1;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(Self::KIND.as_bytes())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }
}

struct AdmissionStage;

#[async_trait]
impl Stage for AdmissionStage {
    const NAME: &'static str = "hpo_admission_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = AdmissionValue;
    type Args = AdmissionArgs;

    fn training_io_sync_base_bytes(&self, _args: &Self::Args, hints: TrainingIoHints) -> u64 {
        u64::from(hints.admitted_batch_size.unwrap_or(1)) * GIB
    }

    fn training_io_candidates(
        &self,
        _args: &Self::Args,
        hints: TrainingIoHints,
    ) -> Vec<TrainingIoCandidate> {
        let batch_bytes = match hints.admitted_batch_size {
            Some(2) => 512 * MIB,
            _ => 256 * MIB,
        };
        vec![
            TrainingIoCandidate {
                data_replicas: 1,
                decode_workers: 1,
                prefetch_per_worker: 1,
                cuda_staging_slots: 0,
                pipeline: IoMode::Inline,
                metrics: IoMode::Inline,
                checkpoints: IoMode::Inline,
                batch_bytes: Some(batch_bytes),
                checkpoint_snapshot_bytes: Some(0),
                fixed_overhead_bytes: Some(0),
            },
            TrainingIoCandidate {
                data_replicas: 1,
                decode_workers: 0,
                prefetch_per_worker: 0,
                cuda_staging_slots: 0,
                pipeline: IoMode::Inline,
                metrics: IoMode::Inline,
                checkpoints: IoMode::Inline,
                batch_bytes: Some(0),
                checkpoint_snapshot_bytes: Some(0),
                fixed_overhead_bytes: Some(0),
            },
        ]
    }

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &AdmissionArgs,
    ) -> Result<AdmissionValue, StageError> {
        Ok(AdmissionValue)
    }
}

fn component(recipe_args: serde_json::Value) -> CompiledPlan {
    let stage: Arc<dyn StageDyn> = Arc::new(AdmissionStage);
    CompiledPlan::from_erased_chain(
        "hpo-admission-component",
        recipe_args,
        vec![(stage, serde_json::json!({}))],
    )
    .expect("compile HPO admission component")
}

fn merged_plan(recipe_args: [serde_json::Value; 2]) -> (CompiledPlan, Vec<TrialPlan>) {
    let components = recipe_args.into_iter().map(component).collect();
    let (plan, offsets) =
        CompiledPlan::from_components("hpo-admission".into(), serde_json::json!({}), components);
    let trials = offsets
        .into_iter()
        .enumerate()
        .map(|(trial, node_offset)| TrialPlan {
            trial_id: trial as u32,
            overlay: Vec::new(),
            node_offset,
        })
        .collect();
    (plan, trials)
}

fn nested_component(recipe_args: serde_json::Value, leaf: u32) -> CompiledPlan {
    CompiledPlan::from_components(
        "nested-hpo-component".into(),
        recipe_args,
        vec![
            component(serde_json::json!({"leaf": leaf * 10})),
            component(serde_json::json!({"leaf": leaf * 10 + 1})),
        ],
    )
    .0
}

fn admission(batch: u32, vram_mib: u64) -> HpoTrialAdmission {
    let sync_ram = u64::from(batch) * GIB;
    HpoTrialAdmission {
        resolved_footprint: Footprint {
            ram_bytes: sync_ram,
            vram_mib,
        },
        sync_footprint: Footprint {
            ram_bytes: sync_ram,
            vram_mib,
        },
        node: TrainingIoNodeAdmission {
            admitted_decode_workers: Some(1),
            admitted_batch_size: Some(batch),
            cache_warm: false,
            calibrated_base_floor_bytes: Some(sync_ram),
            selection_budget_bytes: None,
        },
    }
}

fn sync_io_of(argv: &[&str]) -> bool {
    match Cli::try_parse_from(argv).expect("parse").command {
        Some(Command::Hpo {
            cmd: HpoCommand::Run { sync_io, .. },
        }) => sync_io,
        other => panic!("expected hpo run, got {other:?}"),
    }
}

#[test]
fn sync_io_is_explicit_and_defaults_false() {
    assert!(!sync_io_of(&[
        "blut",
        "hpo",
        "run",
        "demo",
        "--param",
        "lr=choice(0.1,0.2)",
    ]));
    assert!(sync_io_of(&[
        "blut",
        "hpo",
        "run",
        "demo",
        "--param",
        "lr=choice(0.1,0.2)",
        "--sync-io",
    ]));
}

#[test]
fn repeated_trial_args_keep_distinct_admission_provenance() {
    let repeated = serde_json::json!({"batch": 1});
    let (plan, trials) = merged_plan([repeated.clone(), repeated]);
    let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");

    assert_eq!(trial_args[0].as_ref(), trial_args[1].as_ref());
    assert!(
        !Arc::ptr_eq(&trial_args[0], &trial_args[1]),
        "identical sampled overlays still identify distinct trials"
    );
    assert_eq!(
        hpo_trial_of_topo(&plan, &trial_args).expect("trial topo"),
        vec![Some(0), Some(1)]
    );
}

#[test]
fn nested_trial_components_keep_the_outer_hpo_attribution() {
    let outer_args = [
        serde_json::json!({"trial": 1}),
        serde_json::json!({"trial": 2}),
    ];
    let (plan, offsets) = CompiledPlan::from_components(
        "nested-hpo".into(),
        serde_json::json!({}),
        vec![
            nested_component(outer_args[0].clone(), 1),
            nested_component(outer_args[1].clone(), 2),
        ],
    );
    let trials: Vec<_> = offsets
        .into_iter()
        .enumerate()
        .map(|(trial, node_offset)| TrialPlan {
            trial_id: trial as u32,
            overlay: Vec::new(),
            node_offset,
        })
        .collect();
    let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("outer trial provenance");

    assert_eq!(trial_args[0].as_ref(), &outer_args[0]);
    assert_eq!(trial_args[1].as_ref(), &outer_args[1]);
    assert_eq!(
        hpo_trial_of_topo(&plan, &trial_args).expect("nested trial topo"),
        vec![Some(0), Some(0), Some(1), Some(1)]
    );
    assert_eq!(
        plan.exec_view().nodes[1]
            .admission_recipe_args
            .as_deref()
            .expect("specific leaf provenance remains available"),
        &serde_json::json!({"leaf": 11})
    );
}

#[test]
fn hpo_profiles_bill_the_worst_exact_selected_trial() {
    let (plan, trials) = merged_plan([
        serde_json::json!({"batch": 1}),
        serde_json::json!({"batch": 2}),
    ]);
    let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");
    let admissions = [admission(1, 1024), admission(2, 2048)];
    let resolver = hpo_node_admission_resolver(
        "hpo-admission".into(),
        crate::broker::ResourceSnapshot::default(),
        trial_args.iter().cloned().zip(admissions),
        Arc::new(std::sync::OnceLock::new()),
        None,
    )
    .expect("node resolver");
    let temp = tempfile::tempdir().expect("tempdir");
    let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
        .with_memory_budget(4)
        .with_training_io_selection_budget_bytes(4 * GIB)
        .with_training_io_node_admission_resolver(resolver);

    let plan = prepare_plan_for_parallel_execution(plan, &mut ctx).expect("prepare HPO plan");
    assert_eq!(ctx.training_io_profiles.len(), 2);
    assert_eq!(
        hpo_trial_of_topo(&plan, &trial_args).expect("optimized trial topo"),
        vec![Some(0), Some(1)]
    );
    let footprint =
        hpo_selected_footprint(&plan, &trial_args, &admissions, &ctx.training_io_profiles)
            .expect("exact selected footprint");
    assert_eq!(footprint.ram_bytes, 2 * GIB + 512 * MIB);
    assert_eq!(footprint.vram_mib, 2048);
}

#[test]
fn hpo_sync_io_selects_inline_and_bills_only_the_exact_base() {
    let (plan, trials) = merged_plan([
        serde_json::json!({"batch": 1}),
        serde_json::json!({"batch": 2}),
    ]);
    let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");
    let admissions = [admission(1, 1024), admission(2, 2048)];
    let resolver = hpo_node_admission_resolver(
        "hpo-admission".into(),
        crate::broker::ResourceSnapshot::default(),
        trial_args.iter().cloned().zip(admissions),
        Arc::new(std::sync::OnceLock::new()),
        None,
    )
    .expect("node resolver");
    let temp = tempfile::tempdir().expect("tempdir");
    let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
        .with_memory_budget(4)
        .with_training_io_selection_budget_bytes(4 * GIB)
        .with_sync_io(true)
        .with_training_io_node_admission_resolver(resolver);

    let plan = prepare_plan_for_parallel_execution(plan, &mut ctx).expect("prepare HPO plan");
    assert_eq!(ctx.training_io_profiles.len(), 2);
    assert!(ctx.training_io_profiles.values().all(|profile| {
        profile.is_inline()
            && profile.downgrade_reason == Some(TrainingIoDowngradeReason::UserForced)
    }));
    let footprint =
        hpo_selected_footprint(&plan, &trial_args, &admissions, &ctx.training_io_profiles)
            .expect("inline selected footprint");
    assert_eq!(footprint.ram_bytes, 2 * GIB);
    assert_eq!(footprint.vram_mib, 2048);
}

#[test]
fn dynamic_hpo_child_cannot_outgrow_the_held_reservation() {
    let limit = Footprint {
        ram_bytes: GIB + 128 * MIB,
        vram_mib: 2048,
    };
    let constrained = constrain_dynamic_hpo_admission(admission(1, 1024), Some(&limit))
        .expect("base fits held reservation");
    assert_eq!(constrained.selection_budget_bytes, Some(limit.ram_bytes));
    assert!(
        constrain_dynamic_hpo_admission(admission(2, 1024), Some(&limit))
            .expect_err("larger RAM child must fail closed")
            .contains("above the held")
    );
    assert!(
        constrain_dynamic_hpo_admission(admission(1, 4096), Some(&limit))
            .expect_err("larger VRAM child must fail closed")
            .contains("VRAM")
    );

    let resolver: crate::framework::executor::TrainingIoNodeAdmissionResolver =
        Arc::new(move |_stage, _node_args, _recipe_args| {
            constrain_dynamic_hpo_admission(admission(1, 1024), Some(&limit)).map(Some)
        });
    let temp = tempfile::tempdir().expect("tempdir");
    let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
        .with_memory_budget(4)
        .with_training_io_selection_budget_bytes(4 * GIB)
        .with_training_io_node_admission_resolver(resolver);
    let _plan =
        prepare_plan_for_parallel_execution(component(serde_json::json!({"batch": 1})), &mut ctx)
            .expect("bounded child downgrades inside held reservation");
    let profile = ctx
        .training_io_profiles
        .values()
        .next()
        .expect("declaring child profile");
    assert!(profile.is_inline());
    assert_eq!(profile.sync_base_bytes, GIB);
    assert_eq!(
        profile.downgrade_reason,
        Some(TrainingIoDowngradeReason::BudgetPressure)
    );
}

/// A stage declaring a small envelope, standing in for a runtime TPE /
/// surrogate / PBT child.
struct SmallEnvelopeStage;

#[async_trait]
impl Stage for SmallEnvelopeStage {
    const NAME: &'static str = "hpo_small_envelope_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = AdmissionValue;
    type Args = AdmissionArgs;

    fn resource_envelope(&self, _args: &AdmissionArgs) -> blut_types::envelope::ResourceEnvelope {
        blut_types::envelope::ResourceEnvelope {
            ram_bytes: 64 * MIB,
            ..Default::default()
        }
    }

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &AdmissionArgs,
    ) -> Result<AdmissionValue, StageError> {
        Ok(AdmissionValue)
    }
}

fn small_child_compile(
    recipe_args: serde_json::Value,
) -> Result<CompiledPlan, crate::framework::error::RecipeError> {
    let stage: Arc<dyn StageDyn> = Arc::new(SmallEnvelopeStage);
    Ok(CompiledPlan::from_erased_chain(
        "hpo-small-child",
        recipe_args,
        vec![(stage, serde_json::json!({}))],
    )
    .expect("compile small child"))
}

#[test]
fn runtime_child_is_billed_its_own_declared_envelope() {
    // E2E regression: `blut hpo run --algo tpe` on a recipe declaring
    // 64 MiB failed on its first suggestion — the child was billed the
    // 2 GiB compatibility floor and refused against the 64 MiB held
    // reservation. With the recipe's compile fn the child is billed what
    // it declares and fits.
    let limit = Footprint {
        ram_bytes: 64 * MIB,
        vram_mib: 0,
    };
    let child_args = serde_json::json!({"suggested": 1});
    let with_envelope = hpo_node_admission_resolver(
        "hpo-small-child".into(),
        crate::broker::ResourceSnapshot::default(),
        std::iter::empty(),
        Arc::new(std::sync::OnceLock::from(limit)),
        Some(small_child_compile),
    )
    .expect("node resolver");
    assert!(
        with_envelope(
            SmallEnvelopeStage::NAME,
            &serde_json::json!({}),
            &child_args
        )
        .is_ok(),
        "a child that declares 64 MiB fits a 64 MiB reservation"
    );

    let without = hpo_node_admission_resolver(
        "hpo-small-child".into(),
        crate::broker::ResourceSnapshot::default(),
        std::iter::empty(),
        Arc::new(std::sync::OnceLock::from(limit)),
        None,
    )
    .expect("node resolver");
    assert!(
        without(
            SmallEnvelopeStage::NAME,
            &serde_json::json!({}),
            &child_args
        )
        .is_err(),
        "with no envelope the child bills the 2 GiB floor and is refused"
    );
}

#[test]
fn follow_up_sampler_does_not_replay_the_initial_population() {
    // E2E regression: `blut hpo run --algo tpe --seed 5` re-ran four of its
    // six initial trials verbatim, because the TPE cold-start draws used
    // the same seeded RNG stream as the random initial population.
    use crate::hpo::{RandomSampler, Sampler, SearchSpace};
    let space =
        SearchSpace::from_yaml("dims:\n  lr: { dist: log_uniform, low: 1.0e-5, high: 1.0e-1 }\n")
            .expect("space");
    let seed = 5;
    let mut initial = RandomSampler::new(seed);
    let population: Vec<_> = (0..4).map(|_| initial.ask(&space, &[])).collect();
    let mut follow_up = crate::hpo::TpeSampler::new(
        crate::hpo::TpeConfig::default(),
        super::follow_up_seed(seed),
    );
    for _ in 0..4 {
        let proposed = follow_up.ask(&space, &[]);
        assert!(
            !population.contains(&proposed),
            "a cold-start suggestion replayed an initial trial: {proposed:?}"
        );
    }
}

#[test]
fn reproduce_args_keep_the_base_args_and_nest_dotted_dims() {
    // E2E regression: `blut hpo best` printed only the overlay, dropping
    // the job's `--args '{"epochs":1}'`, so the "reproduce" command ran a
    // different configuration than the winning trial.
    let base = serde_json::json!({"epochs": 1, "optimizer": {"name": "adamw"}});
    let overlay = vec![
        ("lr".to_string(), serde_json::json!(0.001)),
        ("optimizer.wd".to_string(), serde_json::json!(0.5)),
    ];
    assert_eq!(
        super::reproduce_args(Some(base), &overlay),
        serde_json::json!({
            "epochs": 1,
            "lr": 0.001,
            "optimizer": {"name": "adamw", "wd": 0.5}
        })
    );
    assert_eq!(
        super::reproduce_args(None, &overlay[..1]),
        serde_json::json!({"lr": 0.001})
    );
}

#[test]
fn a_metric_no_trial_reported_is_an_error_naming_the_keys_seen() {
    // E2E regression: `blut hpo run --metric nosuch` ran every trial,
    // ranked nothing, and exited 0.
    let step = |update: serde_json::Value| {
        serde_json::to_string(&crate::framework::status::StageEvent::StageStep {
            node_idx: 0,
            stage_name: "toy".into(),
            update,
        })
        .expect("serialize step")
    };
    let lines = vec![step(
        serde_json::json!({"epoch": 1, "val_r": 0.5, "eval": {"prd": 3.0}}),
    )];
    let err = super::unreported_metric_error("nosuch", &lines, "job-1")
        .expect("an unreported metric is an error");
    let text = err.to_string();
    assert!(
        text.contains("'nosuch'") && text.contains("epoch, eval, val_r"),
        "{text}"
    );
    assert!(super::unreported_metric_error("val_r", &lines, "job-1").is_none());
    assert!(super::unreported_metric_error("eval.prd", &lines, "job-1").is_none());
    assert!(
        super::unreported_metric_error("val_r", &[], "job-1")
            .expect("no steps at all")
            .to_string()
            .contains("no trial emitted a step")
    );
}

fn strict_compile(
    recipe_args: serde_json::Value,
) -> Result<CompiledPlan, crate::framework::error::RecipeError> {
    if recipe_args.get("resume_from").is_some() {
        return Err(crate::framework::error::RecipeError::InvalidArgs {
            field: Some("resume_from"),
            message: "unknown arg(s) 'resume_from'".into(),
        });
    }
    small_child_compile(recipe_args)
}

#[test]
fn pbt_refuses_a_recipe_that_cannot_take_resume_from() {
    // E2E regression: `blut hpo run --algo pbt` on such a recipe exited 0
    // after logging "pbt clone factory failed" for every clone.
    let base = serde_json::json!({});
    let err = super::pbt_preflight("strict", strict_compile, &base, None)
        .expect_err("a recipe rejecting resume_from is refused for pbt");
    assert!(err.to_string().contains("resume_from"), "{err}");
    super::pbt_preflight("small", small_child_compile, &base, None)
        .expect("a recipe that accepts resume_from passes");
}
