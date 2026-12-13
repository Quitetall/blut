// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-trial (BLUT 0.4): the train and eval plans of a trial
//! (docs/EXPERIMENTS.md §9 "EX-trial"). Only the public API and `run_from`
//! are used.
//!
//! The plans of a toy cookbook are goldens in tests/goldens/exp; there is no
//! bless switch, and a mismatch prints the actual text. The plan of a `score`
//! suite is tested by SA-preflight.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use blut::exp::ledger::ExpLedger;
use blut::exp::trial::{
    self, TrainInputs, build_eval_plan, build_train_plan, build_train_plan_with, invocation_keys,
    plan_view, run_name, trial_spec,
};
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext, StageDyn};
use blut::framework::{CompiledPlan, RecipeError};
use blut::recipes::recipe::{Course, RecipeDef, schema_of};
use blut_types::admission::ResourceNeeds;
use blut_types::experiment::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const TRAIN_GOLDEN: &str = include_str!("goldens/exp/trial_train_plan.json");
const EVAL_GOLDEN: &str = include_str!("goldens/exp/trial_eval_plan.json");

// ── a toy cookbook ──────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Word(String);

impl Artifact for Word {
    const KIND: &'static str = "exp-trial-test.word";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.0.as_bytes())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }
}

/// Arguments every toy stage takes whole.
type Loose = Value;

macro_rules! toy_stage {
    ($ty:ident, $name:literal, $res:expr, $input:ty, label: $label:expr) => {
        struct $ty;

        #[async_trait]
        impl Stage for $ty {
            const NAME: &'static str = $name;
            const SCHEMA: u32 = 1;
            const RESOURCES: &'static [Resource] = $res;
            type Input = $input;
            type Output = Word;
            type Args = Loose;

            async fn run(
                &self,
                _ctx: &StageContext,
                _input: $input,
                _args: &Loose,
            ) -> Result<Word, StageError> {
                Ok(Word($name.into()))
            }

            fn node_label(&self, args: &Loose) -> Option<String> {
                let label: fn(&Loose) -> Option<String> = $label;
                label(args)
            }
        }
    };
}

fn no_label(_: &Loose) -> Option<String> {
    None
}

fn id_label(args: &Loose) -> Option<String> {
    args.get("id").and_then(Value::as_str).map(str::to_string)
}

toy_stage!(Prep, "toy_prep", &[Resource::Cpu], (), label: no_label);
toy_stage!(Train, "toy_fit", &[Resource::Gpu], Word, label: no_label);
toy_stage!(Score, "toy_score", &[Resource::Cpu], (), label: no_label);
toy_stage!(NodeCpu, "node", &[Resource::Cpu], (), label: id_label);
toy_stage!(NodeGpu, "node_gpu", &[Resource::Gpu], Word, label: id_label);

fn stage<S: Stage + 'static>(s: S) -> Arc<dyn StageDyn> {
    Arc::new(s)
}

fn graph(
    name: &str,
    args: Value,
    nodes: Vec<(Arc<dyn StageDyn>, Value)>,
    edges: Vec<(u32, u32)>,
) -> Result<CompiledPlan, RecipeError> {
    CompiledPlan::from_erased_graph(name, args, nodes, edges)
        .map_err(|e| RecipeError::CompileFailed(e.to_string()))
}

/// Prepares the data on a CPU, then trains on a GPU with every argument.
fn compile_train(args: Value) -> Result<CompiledPlan, RecipeError> {
    let prep = json!({"data": args.get("data").cloned().unwrap_or(Value::Null)});
    graph(
        "toy_train",
        args.clone(),
        vec![(stage(Prep), prep), (stage(Train), args)],
        vec![(0, 1)],
    )
}

/// Two training stages: no `model_stage` names one of them alone.
fn compile_twice(args: Value) -> Result<CompiledPlan, RecipeError> {
    graph(
        "toy_twice",
        args.clone(),
        vec![
            (stage(Prep), json!({})),
            (stage(Train), args.clone()),
            (stage(Train), args),
        ],
        vec![(0, 1), (0, 2)],
    )
}

/// Two cookbook nodes, told apart by their ids.
fn compile_nodes(args: Value) -> Result<CompiledPlan, RecipeError> {
    let mut train = args.clone();
    train["id"] = json!("train");
    graph(
        "toy_nodes",
        args,
        vec![
            (stage(NodeCpu), json!({"id": "prep"})),
            (stage(NodeGpu), train),
        ],
        vec![(0, 1)],
    )
}

fn compile_eval(args: Value) -> Result<CompiledPlan, RecipeError> {
    graph("toy_eval", args.clone(), vec![(stage(Score), args)], vec![])
}

fn open_schema() -> Value {
    schema_of::<Value>()
}

const fn def(
    name: &'static str,
    category: Course,
    compile_fn: fn(Value) -> Result<CompiledPlan, RecipeError>,
) -> RecipeDef {
    RecipeDef {
        name,
        description: "a toy recipe of tests/exp_trial_plan.rs",
        backend_id: "toy",
        category,
        input_kinds: &[],
        output_kind: "toy",
        schedule: None,
        args_schema_fn: open_schema,
        compile_fn,
    }
}

static TOY_TRAIN: RecipeDef = def("toy_train", Course::Train, compile_train);
static TOY_TWICE: RecipeDef = def("toy_twice", Course::Train, compile_twice);
static TOY_NODES: RecipeDef = def("toy_nodes", Course::Train, compile_nodes);
static TOY_EVAL: RecipeDef = def("toy_eval", Course::Eval, compile_eval);

struct Toy;

impl Cookbook for Toy {
    fn name(&self) -> &'static str {
        "exp-trial-toy"
    }
    fn identity(&self) -> Option<blut::framework::code_identity::BuildIdentity> {
        Some(blut::framework::code_identity::BuildIdentity::new(
            "exp-trial-toy",
            "1",
        ))
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static RECIPES: &[&RecipeDef] = &[&TOY_TRAIN, &TOY_TWICE, &TOY_NODES, &TOY_EVAL];
        RECIPES
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[("toy_score", || Arc::new(Score))];
        STAGES
    }
    fn eval_suites(&self) -> Vec<SuiteDef> {
        let suite = SuiteSpec::from_recipe("toy_eval", "model").with_args(json!({"split": "test"}));
        vec![SuiteDef::new("quick", suite)]
    }
}

fn registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(Toy));
    reg
}

// ── an experiment and its trials ────────────────────────────────────

const FINGERPRINT: &str = "sha256:0123456789abcdef";

fn keys() -> TrialKeys {
    TrialKeys::new("seed")
        .with_run_arg(Some("run".to_string()))
        .with_fixed(std::collections::BTreeMap::from([(
            "opt.lr".to_string(),
            json!(0.001),
        )]))
}

fn experiment(recipe: &str, model_stage: &str) -> ExperimentSpec {
    ExperimentSpec::new(
        "digits",
        recipe,
        "digits",
        model_stage,
        keys(),
        SuiteSpec::named("quick"),
        MetricSet::new(vec![MetricPolicy::new(
            "accuracy",
            Direction::Maximize,
            MetricRole::Target,
        )]),
    )
    .with_tenant("lab".to_string())
}

fn arm(args: Value) -> ResolvedArm {
    ResolvedArm::new(
        "digits",
        "conv",
        "toy_train",
        args,
        FINGERPRINT,
        ParentRef::new("@champion"),
    )
}

fn marker(seed: u64, index: u32) -> TrialMarker {
    TrialMarker::new(
        "digits",
        "lab",
        "conv",
        seed,
        index,
        TrialRole::Train,
        TrialPurpose::Challenger,
    )
}

/// Seed `seed` of arm `conv` of a `toy_train` experiment.
fn trial(seed: u64) -> TrialSpec {
    let spec = experiment("toy_train", "toy_fit").with_timeout_secs(Some(7200));
    trial_spec(
        &spec,
        &arm(json!({"data": "digits", "width": 32})),
        &marker(seed, 0),
        None,
    )
}

fn train_view(built: &trial::TrainPlan) -> Value {
    json!({
        "model_node": built.model_node,
        "workloads": built.workloads,
        "plan": plan_view(&built.plan).unwrap(),
    })
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap() + "\n"
}

fn assert_golden(actual: &str, golden: &str, file: &str) {
    assert_eq!(
        actual.replace("\r\n", "\n"),
        golden.replace("\r\n", "\n"),
        "tests/goldens/exp/{file} differs; the actual text is:\n{actual}"
    );
}

fn node_args(view: &Value, idx: usize) -> &Value {
    &view["plan"]["nodes"][idx]["args"]
}

// ── the train plan ──────────────────────────────────────────────────

#[test]
fn train_plan_matches_golden() {
    let t = trial(3).with_needs(Some("gpu=1".parse().unwrap()));
    let built = build_train_plan_with(&registry(), &t, &TrainInputs::new()).unwrap();
    assert_golden(
        &pretty(&train_view(&built)),
        TRAIN_GOLDEN,
        "trial_train_plan.json",
    );
}

#[test]
fn a_second_build_gives_byte_identical_args_and_keys() {
    let reg = registry();
    let t = trial(3);
    let first = build_train_plan_with(&reg, &t, &TrainInputs::new()).unwrap();
    let second = build_train_plan_with(&reg, &t, &TrainInputs::new()).unwrap();
    assert_eq!(
        serde_json::to_vec(&train_view(&first)).unwrap(),
        serde_json::to_vec(&train_view(&second)).unwrap()
    );
    assert_eq!(
        invocation_keys(&first.plan).unwrap(),
        invocation_keys(&second.plan).unwrap()
    );
    // The same spec read back from its JSON gives the same plan too.
    let again: TrialSpec = serde_json::from_value(serde_json::to_value(&t).unwrap()).unwrap();
    let third = build_train_plan_with(&reg, &again, &TrainInputs::new()).unwrap();
    assert_eq!(
        invocation_keys(&first.plan).unwrap(),
        invocation_keys(&third.plan).unwrap()
    );
}

#[test]
fn the_seed_and_run_name_are_injected_and_an_arm_cannot_set_the_seed() {
    let reg = registry();
    let spec = experiment("toy_train", "toy_fit");
    // The arm tries to choose its own seed, run name and fixed value.
    let sneaky = arm(json!({"data": "digits", "seed": 999, "run": "mine", "opt": {"lr": 1.0}}));
    let t = trial_spec(&spec, &sneaky, &marker(7, 1), None);
    let view = train_view(&build_train_plan_with(&reg, &t, &TrainInputs::new()).unwrap());
    let args = node_args(&view, 1);
    assert_eq!(args["seed"], json!(7));
    assert_eq!(args["opt"]["lr"], json!(0.001));
    let run = args["run"].as_str().unwrap();
    assert_eq!(run, run_name(&t));
    let uid = run.strip_prefix("conv-s7-").expect("<arm>-s<seed>-<uid8>");
    assert!(
        uid.len() == 8 && uid.chars().all(|c| c.is_ascii_hexdigit()),
        "{run}"
    );
    // Stable across a retry, fresh for another seed and another config.
    assert_eq!(
        run_name(&trial_spec(&spec, &sneaky, &marker(7, 1), None)),
        run
    );
    assert_ne!(
        run_name(&trial_spec(&spec, &sneaky, &marker(8, 1), None)),
        run
    );
    let revised = marker(7, 1).with_config_fingerprint("sha256:feed".to_string());
    assert_ne!(run_name(&trial_spec(&spec, &sneaky, &revised, None)), run);
    // A seed the run ledger cannot hold is refused.
    let huge = trial_spec(&spec, &sneaky, &marker(u64::MAX, 1), None);
    let err = build_train_plan_with(&reg, &huge, &TrainInputs::new())
        .err()
        .expect("a seed above i64::MAX is refused");
    assert!(format!("{err:#}").contains("above"), "{err:#}");
}

#[test]
fn a_node_target_has_no_run_name_so_equal_trials_share_keys() {
    let reg = registry();
    let spec = experiment("toy_train", "toy_fit");
    let target = ResolvedTarget::new("toy_nodes", "train", TrialKeys::new("seed"));
    let script = arm(json!({"data": "digits"})).with_target(Some(target));
    let t = trial_spec(&spec, &script, &marker(5, 0), None);
    assert_eq!(t.recipe, "toy_nodes");
    assert_eq!(t.model_stage, "train");
    let first = build_train_plan_with(&reg, &t, &TrainInputs::new()).unwrap();
    let view = train_view(&first);
    assert!(node_args(&view, 1).get("run").is_none(), "{view}");
    assert_eq!(node_args(&view, 1)["seed"], json!(5));
    // The same config in another arm, or a retry: the same keys.
    let other = trial_spec(&spec, &script, &marker(5, 0), None);
    let second = build_train_plan_with(&reg, &other, &TrainInputs::new()).unwrap();
    assert_eq!(
        invocation_keys(&first.plan).unwrap(),
        invocation_keys(&second.plan).unwrap()
    );
}

#[test]
fn model_stage_must_match_exactly_one_node() {
    let reg = registry();
    let none = trial_spec(
        &experiment("toy_train", "toy_missing"),
        &arm(json!({})),
        &marker(0, 0),
        None,
    );
    let err = build_train_plan_with(&reg, &none, &TrainInputs::new())
        .err()
        .expect("no match is refused");
    let text = format!("{err:#}");
    assert!(
        text.contains("no node") && text.contains("toy_prep, toy_fit"),
        "{text}"
    );

    let twice = trial_spec(
        &experiment("toy_twice", "toy_fit"),
        &arm(json!({})),
        &marker(0, 0),
        None,
    );
    let err = build_train_plan_with(&reg, &twice, &TrainInputs::new())
        .err()
        .expect("two matches are refused");
    let text = format!("{err:#}");
    assert!(
        text.contains("2 nodes") && text.contains("toy_prep, toy_fit, toy_fit"),
        "{text}"
    );

    let built = build_train_plan_with(&reg, &trial(0), &TrainInputs::new()).unwrap();
    assert_eq!(built.model_node, 1);
    assert_eq!(built.workloads[1].workload, "toy_fit");
}

#[test]
fn gpu_count_follows_queue_default_needs_when_no_needs_are_declared() {
    let reg = registry();
    let t = trial(0);
    let gpus = |inputs: TrainInputs, t: &TrialSpec| -> Vec<u32> {
        build_train_plan_with(&reg, t, &inputs)
            .unwrap()
            .workloads
            .iter()
            .map(|w| w.gpu_count)
            .collect()
    };
    // Nothing declared: what the stages declare.
    assert_eq!(gpus(TrainInputs::new(), &t), [0, 1]);
    // [queue.default_needs].batch, which never holds a GPU, applies to both.
    let batch: ResourceNeeds = "cpu=2".parse().unwrap();
    assert_eq!(
        gpus(
            TrainInputs::new().with_default_needs(Some(batch.clone())),
            &t
        ),
        [0, 0]
    );
    // The trial's own needs win on the model node, and only there.
    let two = t.clone().with_needs(Some("gpu=2".parse().unwrap()));
    assert_eq!(
        gpus(TrainInputs::new().with_default_needs(Some(batch)), &two),
        [0, 2]
    );
}

#[test]
fn two_node_stages_needs_land_on_the_model_node_alone() {
    let reg = registry();
    let spec = experiment("toy_train", "toy_fit");
    let target = ResolvedTarget::new("toy_nodes", "train", TrialKeys::new("seed"));
    let script = arm(json!({"data": "digits"})).with_target(Some(target));
    let t = trial_spec(&spec, &script, &marker(1, 0), None);
    let filled = TrainInputs::new().with_vram_mib_filled(Some(6144));

    let built = build_train_plan_with(&reg, &t, &filled).unwrap();
    assert_eq!(built.model_node, 1);
    let view = train_view(&built);
    let nodes = &view["plan"]["nodes"];
    assert_eq!(nodes[1]["label"], json!("train"));
    assert!(nodes[0].get("needs").is_none(), "{view}");
    let needs: ResourceNeeds = nodes[1]["needs"].as_str().unwrap().parse().unwrap();
    assert_eq!(needs.gpu.count, 1);
    assert_eq!(needs.gpu.min_vram_mib, 6144);
    assert_eq!(needs.ram_bytes, 0, "RAM is never added");
    let args = node_args(&view, 1).to_string();
    assert!(!args.contains("6144") && !args.contains("vram"), "{args}");

    // A declared GPU without memory gets the measured memory; declared memory
    // is never changed.
    let bare = t.clone().with_needs(Some("gpu=1".parse().unwrap()));
    let view = train_view(&build_train_plan_with(&reg, &bare, &filled).unwrap());
    let needs: ResourceNeeds = view["plan"]["nodes"][1]["needs"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(needs.gpu.min_vram_mib, 6144);
    let declared = t.clone().with_needs(Some("gpu=1,vram=4G".parse().unwrap()));
    let view = train_view(&build_train_plan_with(&reg, &declared, &filled).unwrap());
    let needs: ResourceNeeds = view["plan"]["nodes"][1]["needs"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(needs.gpu.min_vram_mib, 4096);

    // model_stage picks the other node by its id.
    let prep = ResolvedTarget::new("toy_nodes", "prep", TrialKeys::new("seed"));
    let t = trial_spec(
        &spec,
        &arm(json!({})).with_target(Some(prep)),
        &marker(1, 0),
        None,
    );
    assert_eq!(
        build_train_plan_with(&reg, &t, &TrainInputs::new())
            .unwrap()
            .model_node,
        0
    );
}

#[test]
fn the_timeout_is_the_trials_else_the_default() {
    let reg = registry();
    let timeouts = |t: &TrialSpec, inputs: TrainInputs| -> Vec<Option<u64>> {
        build_train_plan_with(&reg, t, &inputs)
            .unwrap()
            .workloads
            .iter()
            .map(|w| w.timeout.map(|d| d.as_secs()))
            .collect()
    };
    let t = trial(0);
    let default = TrainInputs::new().with_default_timeout_secs(Some(60));
    assert_eq!(timeouts(&t, default.clone()), [None, Some(7200)]);
    let unset = t.clone().with_timeout_secs(None);
    assert_eq!(timeouts(&unset, default), [None, Some(60)]);
    assert_eq!(timeouts(&unset, TrainInputs::new()), [None, None]);
}

// ── the eval plan ───────────────────────────────────────────────────

fn subject(label: &str, location: &str) -> EvalSubject {
    EvalSubject::new(label, "sha256:ab", location)
}

const CHAMPION_AT: &str = "/nowhere/jobs/job-1/stages/1-toy_fit";
const SEED_AT: &str = "/nowhere/jobs/job-2/stages/1-toy_fit";

#[test]
fn eval_plan_matches_golden() {
    let spec = experiment("toy_train", "toy_fit");
    let plan =
        build_eval_plan(&registry(), &spec, None, &subject("conv.s0", SEED_AT), None).unwrap();
    let view = json!({
        "plan": plan_view(&plan).unwrap(),
    });
    assert_golden(&pretty(&view), EVAL_GOLDEN, "trial_eval_plan.json");
}

#[test]
fn eval_cache_keys_are_the_same_for_the_same_subject() {
    let reg = registry();
    let spec = experiment("toy_train", "toy_fit");
    let keys = |s: &EvalSubject| {
        invocation_keys(&build_eval_plan(&reg, &spec, None, s, None).unwrap()).unwrap()
    };
    // The champion scored beside two trials.
    let champion = keys(&subject("champion", CHAMPION_AT));
    assert_eq!(champion, keys(&subject("champion", CHAMPION_AT)));
    // A ConfigRescore of seed 0 scores the location its origin records, as
    // its original eval did.
    let original = keys(&subject("conv.s0", SEED_AT));
    assert_eq!(original, keys(&subject("conv.s0 (rescore)", SEED_AT)));
    // Another checkpoint is another key.
    assert_ne!(champion, original);
    // An inline suite of the same recipe and args is the same plan.
    let inline = spec.clone().with_suite_inline();
    assert_eq!(
        invocation_keys(
            &build_eval_plan(&reg, &inline, None, &subject("conv.s0", SEED_AT), None).unwrap()
        )
        .unwrap(),
        original
    );
}

/// The same suite written inline.
trait InlineSuite {
    fn with_suite_inline(self) -> Self;
}

impl InlineSuite for ExperimentSpec {
    fn with_suite_inline(self) -> Self {
        let suite = SuiteSpec::from_recipe("toy_eval", "model").with_args(json!({"split": "test"}));
        let mut json = serde_json::to_value(&self).unwrap();
        json["suite"] = serde_json::to_value(suite).unwrap();
        serde_json::from_value(json).unwrap()
    }
}

#[test]
fn a_score_suite_needs_its_pins_and_an_unknown_suite_is_refused() {
    let reg = registry();
    let mut json = serde_json::to_value(experiment("toy_train", "toy_fit")).unwrap();
    json["suite"] = serde_json::to_value(SuiteSpec::from_score("score.py:score")).unwrap();
    let scored: ExperimentSpec = serde_json::from_value(json.clone()).unwrap();
    let err = build_eval_plan(&reg, &scored, None, &subject("conv.s0", SEED_AT), None)
        .err()
        .expect("no pins");
    assert!(format!("{err:#}").contains("frozen pins"), "{err:#}");

    json["suite"] = serde_json::to_value(SuiteSpec::named("nope")).unwrap();
    let unknown: ExperimentSpec = serde_json::from_value(json).unwrap();
    let err = build_eval_plan(&reg, &unknown, None, &subject("conv.s0", SEED_AT), None)
        .err()
        .expect("unknown suite");
    assert!(format!("{err:#}").contains("suite `nope`"), "{err:#}");
}

// ── the host's inputs and the CLI ───────────────────────────────────

/// The process environment, changed by one test at a time.
static ENV: Mutex<()> = Mutex::new(());

struct Env {
    saved: Vec<(&'static str, Option<OsString>)>,
    _dir: tempfile::TempDir,
    root: PathBuf,
}

impl Env {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let vars: [(&str, PathBuf); 8] = [
            ("HOME", root.join("home")),
            ("XDG_CONFIG_HOME", root.join("config")),
            ("XDG_STATE_HOME", root.join("state")),
            ("LAMU_TRAIN_DATA_DIR", root.join("data")),
            ("BLUT_REGISTRY_DB", root.join("registry.db")),
            ("BLUT_EXP_STATE_DIR", root.join("exp")),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml")),
            ("BLUT_EXP_DIR", root.join("experiments")),
        ];
        let mut saved = Vec::new();
        for (key, value) in vars {
            saved.push((key, std::env::var_os(key)));
            std::fs::create_dir_all(value.parent().unwrap()).unwrap();
            // SAFETY: every test that reads or changes the environment holds ENV.
            unsafe { std::env::set_var(key, value) };
        }
        std::fs::create_dir_all(root.join("data")).unwrap();
        Self {
            saved,
            _dir: dir,
            root,
        }
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: as in `Env::new`.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn preflight(fingerprint: &str, outcome: PreflightOutcome, vram: Option<u64>) -> ExpRecord {
    let record = PreflightRecord::new("conv", fingerprint, "sha256:suite", "host", outcome)
        .with_vram_mib_filled(vram);
    PreflightRecorded::new("lab", "digits", 1, "test", record).into()
}

#[test]
fn from_host_reads_default_needs_and_the_newest_good_preflight() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let env = Env::new();
    std::fs::write(
        env.root.join("broker.toml"),
        "[queue.default_needs]\nbatch = \"cpu=2\"\n",
    )
    .unwrap();
    let ledger = ExpLedger::at(ExpLedger::default_path().unwrap());
    for record in [
        preflight(FINGERPRINT, PreflightOutcome::Passed, Some(4096)),
        preflight(
            FINGERPRINT,
            PreflightOutcome::Partial {
                unchecked: vec!["load".into()],
            },
            Some(6144),
        ),
        preflight(FINGERPRINT, PreflightOutcome::Failed, Some(9999)),
        preflight("sha256:other", PreflightOutcome::Passed, Some(1)),
    ] {
        ledger.append(&record).unwrap();
    }
    let t = trial(0);
    let inputs = TrainInputs::from_host(&t).unwrap();
    assert_eq!(inputs.vram_mib_filled, Some(6144));
    assert_eq!(inputs.default_needs, Some("cpu=2".parse().unwrap()));
    let built = build_train_plan(&registry(), &t).unwrap();
    assert_eq!(
        built
            .workloads
            .iter()
            .map(|w| w.gpu_count)
            .collect::<Vec<_>>(),
        [0, 0]
    );
}

/// `blut <argv>` in this process, with the toy cookbook.
fn blut_cli<const N: usize>(argv: [&str; N]) -> anyhow::Result<()> {
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(blut::cli::run_from(registry(), argv))
}

#[test]
fn the_cli_refuses_a_trial_that_was_never_queued() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let _env = Env::new();
    let err = blut_cli([
        "blut",
        "exp",
        "trial",
        "plan",
        "digits",
        "digits.conv.s0",
        "--json",
    ])
    .expect_err("no such trial");
    assert_eq!(blut::cli::exit_code_of(&err), 2, "{err:#}");
    assert!(format!("{err:#}").contains("digits.conv.s0"), "{err:#}");
}

const EXPERIMENT_TOML: &str = r#"
schema = "blut.experiment/v1"
name = "digits"
tenant = "lab"

[target]
kind = "recipe"
recipe = "toy_train"
model_stage = "toy_fit"

[trial]
seed_arg = "seed"
run_arg = "run"
timeout = "2h"

[trial.fixed]
"opt.lr" = 0.001

[suite]
name = "quick"

[[metric]]
metric = "accuracy"
direction = "max"
role = "target"
min_effect = 0
"#;

#[test]
fn the_cli_prints_the_train_plan_of_a_queued_trial() {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let env = Env::new();
    let dir = env.root.join("experiments").join("digits");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("experiment.toml"), EXPERIMENT_TOML).unwrap();
    let ledger = ExpLedger::at(ExpLedger::default_path().unwrap());
    let created = ArmCreated::new(
        "lab",
        1,
        "wider",
        Author::new(AuthorKind::User, "ana"),
        arm(json!({"data": "digits", "width": 32})),
    );
    let queued = TrialQueued::new("lab", "digits", 2, "conv", 3, 0, TrialPurpose::Challenger)
        .with_config_fingerprint(FINGERPRINT.to_string());
    ledger.append(&created.into()).unwrap();
    ledger.append(&queued.into()).unwrap();
    blut_cli([
        "blut",
        "exp",
        "trial",
        "plan",
        "digits",
        "digits.conv.s3",
        "--role",
        "train",
        "--json",
    ])
    .unwrap();
    // The library gives the plan the command prints.
    let spec = blut::exp::spec::load_experiment(&dir).unwrap();
    let t = trial_spec(
        &spec,
        &arm(json!({"data": "digits", "width": 32})),
        &marker(3, 0),
        None,
    );
    let built = build_train_plan(&registry(), &t).unwrap();
    assert_eq!(built.model_node, 1);
    let view = train_view(&built);
    assert_eq!(node_args(&view, 1)["run"], json!(run_name(&t)));
    assert_eq!(node_args(&view, 1)["opt"]["lr"], json!(0.001));
    assert_eq!(view["plan"]["nodes"][1]["timeout_secs"], json!(7200));
}
