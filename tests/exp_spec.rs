// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-spec (BLUT 0.4): `experiment.toml`, the arm files, where a spec
//! directory is found, the suite and policy hashes, and `blut exp init`
//! (docs/EXPERIMENTS.md §9 "EX-spec"). Only the public API and `run_from` are
//! used.
//!
//! The fixtures are in tests/fixtures/experiments: `valid/` sets every table,
//! and `design/` holds the files of the script-arm design, copied verbatim.
//! The hashes are goldens in tests/fixtures/experiments/hashes_v1.txt; there is
//! no bless switch, and a mismatch prints the actual text.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blut::commands::spec::CommandSpec;
use blut::commands::stage::{CommandGpuStage, CommandStage};
use blut::exp::ledger::ExpLedger;
use blut::exp::spec::{self, SpecSearch, SpecSource};
use blut::framework::stage::StageDyn;
use blut::framework::{CompiledPlan, Cookbook, RecipeError, Registry};
use blut::recipes::recipe::{Course, RecipeDef, schema_of};
use blut_types::admission::QueueClass;
use blut_types::cookbook::{ArgDecl, ArgType};
use blut_types::experiment::*;
use serde::Deserialize;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixtures() -> PathBuf {
    root().join("tests/fixtures/experiments")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .replace("\r\n", "\n")
}

fn valid_text() -> String {
    read(&fixtures().join("valid/experiment.toml"))
}

/// `text` with `from` replaced by `to`, which must occur exactly once.
fn edit(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "`{from}` occurs once");
    text.replacen(from, to, 1)
}

// ── a toy cookbook ──────────────────────────────────────────────────

#[derive(Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct TrainArgs {
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    run: Option<String>,
    #[serde(default = "default_lr")]
    lr: f64,
    #[serde(default)]
    data: String,
}

fn default_lr() -> f64 {
    0.001
}

#[derive(Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct EvalArgs {
    model: String,
    #[serde(default)]
    split: String,
    #[serde(default)]
    data: Option<String>,
}

fn command(id: &str) -> Value {
    serde_json::to_value(CommandSpec::from_shell(id, "true", "/w")).unwrap()
}

/// A plan of `stages`, one node each, after checking `args` as `A`.
fn plan<A: serde::de::DeserializeOwned>(
    name: &str,
    args: Value,
    stages: Vec<Arc<dyn StageDyn>>,
) -> Result<CompiledPlan, RecipeError> {
    serde_json::from_value::<A>(args.clone()).map_err(|e| RecipeError::InvalidArgs {
        field: None,
        message: format!("{name}: {e}"),
    })?;
    let nodes = stages
        .into_iter()
        .enumerate()
        .map(|(i, stage)| (stage, command(&format!("n{i}"))))
        .collect();
    CompiledPlan::from_erased_graph(name, args, nodes, Vec::new())
        .map_err(|e| RecipeError::CompileFailed(e.to_string()))
}

fn train_schema() -> Value {
    schema_of::<TrainArgs>()
}

fn eval_schema() -> Value {
    schema_of::<EvalArgs>()
}

/// Prepares with a CPU command, then trains with a GPU one.
fn compile_train(args: Value) -> Result<CompiledPlan, RecipeError> {
    plan::<TrainArgs>(
        "toy_train",
        args,
        vec![Arc::new(CommandStage), Arc::new(CommandGpuStage)],
    )
}

/// The same plan, from a cookbook that gives no hints.
fn compile_bare(args: Value) -> Result<CompiledPlan, RecipeError> {
    plan::<TrainArgs>(
        "toy_bare",
        args,
        vec![Arc::new(CommandStage), Arc::new(CommandGpuStage)],
    )
}

fn compile_eval(args: Value) -> Result<CompiledPlan, RecipeError> {
    plan::<EvalArgs>("toy_eval", args, vec![Arc::new(CommandStage)])
}

const fn def(
    name: &'static str,
    category: Course,
    args_schema_fn: fn() -> Value,
    compile_fn: fn(Value) -> Result<CompiledPlan, RecipeError>,
) -> RecipeDef {
    RecipeDef {
        name,
        description: "a toy recipe of tests/exp_spec.rs",
        backend_id: "toy",
        category,
        input_kinds: &[],
        output_kind: "toy",
        schedule: None,
        args_schema_fn,
        compile_fn,
    }
}

static TOY_TRAIN: RecipeDef = def("toy_train", Course::Train, train_schema, compile_train);
static TOY_BARE: RecipeDef = def("toy_bare", Course::Train, train_schema, compile_bare);
static TOY_EVAL: RecipeDef = def("toy_eval", Course::Eval, eval_schema, compile_eval);

struct Toy;

impl Cookbook for Toy {
    fn name(&self) -> &'static str {
        "toy"
    }
    fn identity(&self) -> Option<blut::framework::code_identity::BuildIdentity> {
        Some(blut::framework::code_identity::BuildIdentity::new(
            "toy", "1",
        ))
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static RECIPES: &[&RecipeDef] = &[&TOY_TRAIN, &TOY_BARE, &TOY_EVAL];
        RECIPES
    }
    fn eval_suites(&self) -> Vec<SuiteDef> {
        let suite = SuiteSpec::from_recipe("toy_eval", "model").with_args(json!({"split": "test"}));
        vec![SuiteDef::new("quick", suite)]
    }
    fn experiment_hints(&self, recipe: &str) -> Option<ExperimentHints> {
        (recipe == "toy_train").then(|| {
            ExperimentHints::new()
                .with_model_stage("command_gpu".to_string())
                .with_seed_arg("seed".to_string())
                .with_run_arg("run".to_string())
                .with_locked(vec!["data".to_string()])
        })
    }
}

fn registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(Toy));
    reg
}

/// A recipe target's spec directory: checks do not read it.
fn some_dir() -> PathBuf {
    PathBuf::from("/nowhere/experiments/digits")
}

/// Every error of `text`: those of reading it, else those of checking it.
fn errors_of(text: &str) -> Vec<String> {
    match spec::parse_experiment(text) {
        Err(errors) => errors.errors,
        Ok(parsed) => spec::validate(&parsed, &some_dir(), &registry()).errors,
    }
}

fn assert_has(errors: &[String], needle: &str) {
    assert!(
        errors.iter().any(|error| error.contains(needle)),
        "no error says `{needle}`; errors: {errors:#?}"
    );
}

// ── experiment.toml ─────────────────────────────────────────────────

#[test]
fn the_valid_fixture_reads_every_table() {
    let parsed = spec::parse_experiment(&valid_text()).unwrap();
    let checked = spec::validate(&parsed, &some_dir(), &registry());
    assert!(checked.is_ok(), "{:#?}", checked.errors);
    assert!(checked.warnings.is_empty(), "{:#?}", checked.warnings);

    assert_eq!(parsed.schema, EXPERIMENT_SCHEMA);
    assert_eq!(
        (parsed.name.as_str(), parsed.tenant.as_str()),
        ("digits", "lab")
    );
    assert_eq!(
        parsed.description.as_deref(),
        Some("A toy experiment that sets every table.")
    );
    assert_eq!(
        (
            parsed.recipe.as_str(),
            parsed.model.as_str(),
            parsed.model_stage.as_str()
        ),
        ("toy_train", "digits", "command_gpu")
    );
    assert!(parsed.target.is_none(), "a recipe target");
    assert_eq!(parsed.class, Some(QueueClass::Batch));
    assert_eq!(parsed.project.as_deref(), Some("digits"));
    assert_eq!(parsed.priority, Some(-2));
    assert_eq!(parsed.comparability, ["blut.eval_code", "device"]);
    assert_eq!(parsed.max_parallel, Some(2));

    let trial = &parsed.trial;
    assert_eq!(trial.seed_arg, "seed");
    assert_eq!(trial.run_arg.as_deref(), Some("run"));
    assert_eq!(trial.locked, ["data"]);
    assert_eq!(
        trial.fixed,
        BTreeMap::from([("lr".to_string(), json!(0.001))])
    );
    assert_eq!(parsed.needs.as_ref().map(|needs| needs.gpu.count), Some(1));
    assert_eq!(parsed.timeout_secs, Some(7200));
    assert_eq!(
        (
            parsed.preflight.enabled,
            parsed.preflight.run_secs,
            parsed.preflight.smoke_steps
        ),
        (true, 60, 20)
    );
    assert_eq!(parsed.seeds.list, [0, 1, 2, 3, 4]);
    assert_eq!(parsed.seeds.per_arm, Some(3));

    let suite = &parsed.suite;
    assert_eq!(suite.recipe.as_deref(), Some("toy_eval"));
    assert_eq!(suite.model_arg, "model");
    assert_eq!(suite.datasets, ["dataset://digits-test@v1"]);
    assert_eq!(suite.rescore_champion, RescoreChampion::Pinned);
    assert_eq!(
        suite.args,
        json!({"split": "test", "data": "dataset://digits-test@v1"})
    );

    let metrics = &parsed.metrics.metrics;
    assert_eq!(metrics.len(), 3);
    assert_eq!(
        metrics[0],
        MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
            .with_min_effect(0.002)
            .with_unit("fraction".to_string())
    );
    assert_eq!(
        metrics[1],
        MetricPolicy::new("latency_ms", Direction::Minimize, MetricRole::Guardrail)
            .with_source("eval.latency_ms".to_string())
            .with_margin(5.0)
            .with_requires(vec!["device".to_string()])
    );
    assert_eq!(metrics[2].role, MetricRole::Cost);
    let stats = &parsed.metrics.stats;
    assert_eq!(
        (stats.alpha, stats.guardrail_alpha, stats.power),
        (0.05, 0.1, 0.8)
    );
    assert_eq!(
        (stats.resamples, stats.max_looks, stats.min_units_shifted),
        (999, 2, 20)
    );
    assert_eq!(stats.target_rule, TargetRule::All);
    assert_eq!(stats.level, StatsLevel::Auto);
    assert_eq!(stats.replication, Replication::EachSeed);
    assert_eq!(stats.generated_family, ArmFamily::PerArm);
    assert_eq!(stats.rng_seed, StatsPolicy::default().rng_seed, "not set");

    assert_eq!(parsed.promotion, PromotionPolicy::Approve);
    assert_eq!(parsed.approval, ApprovalRule::EachLaunch);
    let budget = &parsed.budget;
    assert_eq!(budget.gpu_hours, Some(12.5));
    assert_eq!(budget.wall_secs, Some(2 * 86_400));
    assert_eq!(budget.usd_micros, Some(40_000_000));
    assert_eq!(budget.timeout_factor, 2.0);
    assert_eq!(
        (parsed.arms.max_generated, parsed.arms.allow_open_paths),
        (8, false)
    );
    assert!(!parsed.use_policy.allow_unverified);
    assert_eq!(parsed.retry.attempts, 2);
    assert_eq!(parsed.retry.on, [RetryCause::Oom, RetryCause::DriverLost]);
    assert_eq!(parsed.retry.exit_codes, [75]);
    assert_eq!(parsed.retry.backoff_secs, 60);
    let stop = parsed.early_stop.as_ref().unwrap();
    assert_eq!(
        (stop.metric.as_str(), stop.budget_key.as_str(), stop.grace),
        ("loss", "epoch", 2)
    );
    assert_eq!(
        stop.rule,
        StopRule::Margin {
            margin: 0.1,
            patience: 3
        }
    );
    assert_eq!(stop.invariant_keys, ["lr"]);
    assert_eq!(parsed.track.group.as_deref(), Some("toy"));
    assert_eq!(parsed.track.mirror, ["wandb"]);
}

/// The least a recipe experiment needs reads back as the constructor's
/// defaults.
#[test]
fn a_minimal_file_takes_the_defaults() {
    let text = r#"
schema = "blut.experiment/v1"
name = "digits"

[target]
kind = "recipe"
recipe = "toy_train"
model_stage = "command_gpu"

[trial]
seed_arg = "seed"

[suite]
name = "quick"

[[metric]]
metric = "accuracy"
direction = "max"
role = "target"
min_effect = 0
"#;
    let parsed = spec::parse_experiment(text).unwrap();
    let expected = ExperimentSpec::new(
        "digits",
        "toy_train",
        "digits",
        "command_gpu",
        TrialKeys::new("seed"),
        SuiteSpec::named("quick"),
        MetricSet::new(vec![
            MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
                .with_min_effect(0.0),
        ]),
    );
    assert_eq!(
        parsed, expected,
        "`model` defaults to the experiment's name"
    );
    let checked = spec::validate(&parsed, &some_dir(), &registry());
    assert!(checked.is_ok(), "{:#?}", checked.errors);
}

/// Each defect, alone, and the error that names it.
#[test]
fn every_invalid_variant_names_its_error() {
    let valid = valid_text();
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "unknown key",
            edit(
                &valid,
                "name = \"digits\"\n",
                "name = \"digits\"\ncolour = \"blue\"\n",
            ),
            "unknown key `colour`",
        ),
        (
            "unknown key in a table",
            edit(&valid, "usd = 40.0\n", "usd = 40.0\ngpus = 2\n"),
            "unknown field `gpus`",
        ),
        (
            "target without min_effect",
            edit(&valid, "min_effect = 0.002\n", ""),
            "`accuracy` is a target without min_effect",
        ),
        (
            "guardrail margin 0",
            edit(&valid, "margin = 5.0", "margin = 0.0"),
            "`latency_ms`: a guardrail's margin is above 0",
        ),
        (
            "guardrail margin below 0",
            edit(&valid, "margin = 5.0", "margin = -1.0"),
            "`latency_ms`: a guardrail's margin is above 0",
        ),
        (
            "duplicate seed",
            edit(&valid, "list = [0, 1, 2, 3, 4]", "list = [0, 1, 1, 3, 4]"),
            "seed 1 is listed twice",
        ),
        (
            "negative seed",
            edit(&valid, "list = [0, 1, 2, 3, 4]", "list = [0, -1]"),
            "seed -1 is negative",
        ),
        (
            "unknown suite",
            edit(
                &valid,
                "recipe = \"toy_eval\"\nmodel_arg = \"model\"\ndatasets = \
                 [\"dataset://digits-test@v1\"]\nrescore_champion = \"pinned\"\n\n[suite.args]\n\
                 split = \"test\"\ndata = \"dataset://digits-test@v1\"\n",
                "name = \"nope\"\n",
            ),
            "name = \"nope\" is not a suite of this binary's cookbooks; they offer: quick",
        ),
        (
            "missing model_stage",
            edit(&valid, "model_stage = \"command_gpu\"\n", ""),
            "kind = \"recipe\" needs `model_stage`",
        ),
        (
            "model_stage not in the plan",
            edit(
                &valid,
                "model_stage = \"command_gpu\"",
                "model_stage = \"export\"",
            ),
            "model_stage = \"export\" is not a stage of recipe `toy_train`; its stages are \
             command, command_gpu",
        ),
        (
            "class interactive",
            edit(&valid, "class = \"batch\"", "class = \"interactive\""),
            "class = \"interactive\" is refused",
        ),
        (
            "class ci",
            edit(&valid, "class = \"batch\"", "class = \"ci\""),
            "class = \"ci\" is refused",
        ),
        (
            "priority 9",
            edit(&valid, "priority = -2", "priority = 9"),
            "priority = 9 is outside -8..=8",
        ),
        (
            "max_generated 0",
            edit(&valid, "max_generated = 8", "max_generated = 0"),
            "[arms] max_generated is 0",
        ),
        (
            "timeout_factor below 1.5",
            edit(&valid, "timeout_factor = 2.0", "timeout_factor = 1.2"),
            "timeout_factor = 1.2 is below 1.5",
        ),
        (
            "per_arm above the list",
            edit(&valid, "per_arm = 3", "per_arm = 6"),
            "per_arm = 6 is more than the 5 listed seeds",
        ),
        (
            "alpha outside (0,1)",
            edit(&valid, "alpha = 0.05", "alpha = 1.0"),
            "[stats] alpha = 1 is not between 0 and 1",
        ),
        (
            "too few resamples",
            edit(&valid, "resamples = 999", "resamples = 98"),
            "resamples = 98 is below 99",
        ),
        (
            "an empty project",
            edit(
                &valid,
                "project = \"digits\"\npriority",
                "project = \" \"\npriority",
            ),
            "project is empty",
        ),
        (
            "a seed_arg the recipe lacks",
            edit(&valid, "seed_arg = \"seed\"", "seed_arg = \"sed\""),
            "`sed` is not an argument of recipe `toy_train`; did you mean `seed`?",
        ),
        (
            "a schema this binary does not read",
            edit(&valid, "blut.experiment/v1", "blut.experiment/v2"),
            "schema = \"blut.experiment/v2\" is not a version this binary reads",
        ),
    ];
    for (what, text, expected) in cases {
        let errors = errors_of(&text);
        assert!(!errors.is_empty(), "{what}: no error");
        assert_has(&errors, expected);
        assert_eq!(
            errors.len(),
            1,
            "{what}: one defect, one error: {errors:#?}"
        );
    }
}

/// A seed above `i64::MAX` cannot be a TOML integer, so TOML refuses the file,
/// naming the line. A spec built some other way is refused by the check.
#[test]
fn a_seed_above_i64_max_is_refused() {
    let text = edit(
        &valid_text(),
        "list = [0, 1, 2, 3, 4]",
        "list = [0, 9223372036854775808]",
    );
    let line = text
        .lines()
        .position(|line| line.starts_with("list = [0, 9223"))
        .unwrap()
        + 1;
    let errors = errors_of(&text);
    assert_eq!(errors.len(), 1, "{errors:#?}");
    assert_has(&errors, &format!("line {line}"));

    let parsed = spec::parse_experiment(&valid_text()).unwrap();
    let too_big = parsed.with_seeds(SeedPolicy::new(vec![0, i64::MAX as u64 + 1]));
    let checked = spec::validate(&too_big, &some_dir(), &registry());
    assert_eq!(
        checked.errors,
        [format!(
            "[seeds] list: seed {} is above {}",
            i64::MAX as u64 + 1,
            i64::MAX
        )]
    );
}

/// Several defects in one file: all of them are listed, not only the first.
#[test]
fn every_error_is_listed_at_once() {
    let valid = valid_text();
    let unread = [
        (
            "name = \"digits\"\n",
            "name = \"digits\"\ncolour = \"blue\"\n",
        ),
        ("usd = 40.0\n", "usd = 40.0\ngpus = 2\n"),
        ("model_stage = \"command_gpu\"\n", ""),
        ("direction = \"maximize\"", "direction = \"upward\""),
        ("rule = \"margin\"", "rule = \"never\""),
    ];
    let text = unread
        .iter()
        .fold(valid.clone(), |text, (from, to)| edit(&text, from, to));
    let errors = errors_of(&text);
    for needle in [
        "unknown key `colour`",
        "unknown field `gpus`",
        "needs `model_stage`",
        "direction = \"upward\" is not a direction",
        "rule = \"never\" is not a rule",
    ] {
        assert_has(&errors, needle);
    }
    assert_eq!(errors.len(), 5, "{errors:#?}");

    let unchecked = [
        ("min_effect = 0.002\n", ""),
        ("margin = 5.0", "margin = 0.0"),
        ("list = [0, 1, 2, 3, 4]", "list = [0, 1, 1, 3, 4]"),
        ("model_stage = \"command_gpu\"", "model_stage = \"export\""),
        ("class = \"batch\"", "class = \"ci\""),
        ("priority = -2", "priority = 9"),
        ("max_generated = 8", "max_generated = 0"),
    ];
    let text = unchecked
        .iter()
        .fold(valid, |text, (from, to)| edit(&text, from, to));
    let errors = errors_of(&text);
    for needle in [
        "target without min_effect",
        "a guardrail's margin is above 0",
        "seed 1 is listed twice",
        "is not a stage of recipe",
        "class = \"ci\" is refused",
        "priority = 9 is outside",
        "max_generated is 0",
    ] {
        assert_has(&errors, needle);
    }
    assert_eq!(errors.len(), 7, "{errors:#?}");
}

/// A suite is exactly one of name, recipe and score, and takes only its own
/// keys.
#[test]
fn a_suite_is_one_thing() {
    let with_suite = |suite: &str| {
        format!(
            "schema = \"blut.experiment/v1\"\nname = \"d\"\n[target]\nkind = \"recipe\"\nrecipe \
             = \"toy_train\"\nmodel_stage = \"command_gpu\"\n[trial]\nseed_arg = \"seed\"\n\
             [suite]\n{suite}\n[[metric]]\nmetric = \"a\"\ndirection = \"max\"\nrole = \
             \"target\"\nmin_effect = 0\n"
        )
    };
    let cases = [
        (
            "score = \"score.py:score\"\nrecipe = \"toy_eval\"\nmodel_arg = \"model\"",
            "sets recipe and score: a suite is exactly one of name, recipe or score",
        ),
        ("", "names no suite"),
        (
            "name = \"quick\"\nmodel_arg = \"m\"",
            "`model_arg` does not apply to a suite by name",
        ),
        (
            "recipe = \"toy_eval\"\nmodel_arg = \"model\"\nloader = \"a.py:f\"",
            "`loader` does not apply to a suite by recipe",
        ),
        (
            "score = \"score.py:score\"\ndatasets = [\"dataset://x@1\"]",
            "`datasets` does not apply to a suite by score",
        ),
        (
            "score = \"score.py\"",
            "score = \"score.py\" is not `file.py:function`",
        ),
        ("recipe = \"toy_eval\"", "model_arg is missing"),
        (
            "recipe = \"toy_eval\"\nmodel_arg = \"modle\"",
            "`modle` is not an argument of recipe `toy_eval`; did you mean `model`?",
        ),
        (
            "recipe = \"toy_eval\"\nmodel_arg = \"model\"\nargs = { model = \"x\" }",
            "args sets `model`, which each trial fills",
        ),
    ];
    for (suite, expected) in cases {
        assert_has(&errors_of(&with_suite(suite)), expected);
    }
    let named = spec::parse_experiment(&with_suite("name = \"quick\"")).unwrap();
    assert!(spec::validate(&named, &some_dir(), &registry()).is_ok());
}

// ── the design's files ──────────────────────────────────────────────

fn design_dir() -> PathBuf {
    fixtures().join("design/digits")
}

/// The design's experiment.toml without `[target.args]`, the one table whose
/// reading is CF-manifest's `parse_args_table`.
fn design_without_args() -> String {
    edit(
        &read(&design_dir().join("experiment.toml")),
        "\n[target.args]\nlr = 0.001\nsteps = 3000\nwidth = 128\n",
        "",
    )
}

/// What the design's experiment.toml says, apart from `[target.args]`.
fn assert_design_experiment(parsed: &ExperimentSpec) {
    assert_eq!(parsed.name, "digits");
    assert_eq!(parsed.recipe, "node");
    assert_eq!(parsed.model, "digits");
    assert_eq!(parsed.model_stage, "exp-digits.train");
    assert_eq!(parsed.trial, TrialKeys::new("seed"), "a node takes `seed`");
    assert_eq!(parsed.needs.as_ref().map(|needs| needs.gpu.count), Some(1));
    assert_eq!(parsed.seeds, SeedPolicy::new(vec![0, 1, 2, 3, 4]));
    assert_eq!(
        parsed.suite,
        SuiteSpec::from_score("score.py:score").with_data(vec!["data/test.npz".to_string()])
    );
    assert_eq!(
        parsed.metrics.metrics,
        [
            MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
                .with_min_effect(0.002)
        ]
    );
    assert_eq!(parsed.metrics.stats.level, StatsLevel::Auto);
    assert_eq!(parsed.metrics.stats.max_looks, 2);
    assert_eq!(parsed.budget.gpu_hours, None, "unlimited");
    assert_eq!(parsed.promotion, PromotionPolicy::Approve);

    let target = parsed.target.as_ref().expect("a script target");
    assert_eq!(target.python.as_deref(), Some(".venv/bin/python"));
    assert_eq!(target.lock.as_deref(), Some("uv.lock"));
    assert_eq!(target.root, None, "the folder that holds experiments/");
    assert_eq!(target.exclude, ["out"]);
    let decl = &target.decl;
    assert_eq!(decl.id, "train");
    assert_eq!(
        decl.run,
        [
            "python", "train.py", "{args}", "--seed", "{seed}", "--out", "{out}"
        ]
    );
    assert_eq!(decl.call, None);
    assert_eq!(decl.data, ["data/train.npz"]);
    assert_eq!(
        decl.smoke,
        BTreeMap::from([("steps".to_string(), json!(50))])
    );
    let (name, model) = decl.model_output().unwrap();
    assert_eq!(name, "model");
    assert_eq!(model.kind, "exp-digits.model");
    assert_eq!(model.path.as_deref(), Some("."));
    assert_eq!(model.from, None);
    assert_eq!(model.loader.as_deref(), Some("train.py:load_model"));
}

/// Section 1.2's experiment.toml reads as a script experiment. Its
/// `[target.args]` goes through CF-manifest's `parse_args_table`; until that
/// package lands, every error of the whole file must come from that table and
/// the rest is checked without it.
#[test]
fn the_design_experiment_parses() {
    let without_args = spec::parse_experiment(&design_without_args()).unwrap();
    assert_design_experiment(&without_args);
    assert!(without_args.target.as_ref().unwrap().decl.args.is_empty());

    match spec::load_experiment(&design_dir()) {
        Ok(parsed) => {
            assert_design_experiment(&parsed);
            let args = &parsed.target.as_ref().unwrap().decl.args;
            assert_eq!(
                args,
                &BTreeMap::from([
                    ("lr".to_string(), ArgDecl::from_scalar(json!(0.001))),
                    ("steps".to_string(), ArgDecl::from_scalar(json!(3000))),
                    ("width".to_string(), ArgDecl::from_scalar(json!(128))),
                ])
            );
            assert_eq!(args["steps"].ty, ArgType::Int);
        }
        Err(errors) => {
            assert!(
                errors
                    .errors
                    .iter()
                    .all(|error| error.starts_with("[target.args]")),
                "only [target.args] may fail before CF-manifest: {errors}"
            );
            eprintln!("[target.args] waits for CF-manifest's parse_args_table: {errors}");
        }
    }
}

/// Section 1.3's arm reads, and is an arm of section 1.2's experiment.
#[test]
fn the_design_arm_parses() {
    let text = read(&design_dir().join("arms/conv.toml"));
    let arm = spec::parse_arm(&text, "conv").unwrap();
    let script = ArmScript::new()
        .with_run(
            [
                "python",
                "train_v2.py",
                "{args}",
                "--seed",
                "{seed}",
                "--out",
                "{out}",
            ]
            .map(String::from)
            .to_vec(),
        )
        .with_loader("train_v2.py:load_model".to_string());
    let expected = ArmSpec::new(
        "conv",
        "two conv layers beat one hidden layer",
        Author::new(AuthorKind::User, "you"),
        ParentRef::new("@champion"),
    )
    .with_created("2026-12-10T20:31:07Z".to_string())
    .with_script(script);
    assert_eq!(arm, expected);
    let experiment = spec::parse_experiment(&design_without_args()).unwrap();
    assert!(spec::check_arm(&arm, &experiment).is_empty());
}

/// What the design's files may not say.
#[test]
fn script_targets_refuse_what_does_not_apply() {
    let design = design_without_args();
    let cases = [
        (
            edit(&design, "kind = \"script\"", "kind = \"notebook\""),
            "kind = \"notebook\" is not a target kind; write \"recipe\" or \"script\"",
        ),
        (
            edit(
                &design,
                "kind = \"script\"\n",
                "kind = \"script\"\nrecipe = \"toy_train\"\n",
            ),
            "kind = \"script\" takes no `recipe`",
        ),
        (
            edit(
                &design,
                "kind = \"script\"\n",
                "kind = \"script\"\nmodel_stage = \"train\"\n",
            ),
            "kind = \"script\" takes no `model_stage`: the model is the output of \
             `exp-digits.train`",
        ),
        (
            edit(
                &design,
                "needs = \"gpu=1\"",
                "needs = \"gpu=1\"\nseed_arg = \"seed\"",
            ),
            "[trial] `seed_arg` is for a recipe",
        ),
        (
            edit(
                &design,
                "data = [\"data/test.npz\"]",
                "data = [\"data/test.npz\"]\nrecipe = \
                 \"toy_eval\"",
            ),
            "sets recipe and score",
        ),
        (
            edit(&design, "kind = \"script\"", "kind = \"recipe\""),
            "`run` belongs to kind = \"script\", not \"recipe\"",
        ),
        (
            edit(
                &design,
                "run = [\"python\", \"train.py\", \"{args}\", \"--seed\", \"{seed}\", \
                 \"--out\", \"{out}\"]",
                "run = \"python train.py\"",
            ),
            "`run` is a list, never a shell string: write run = [\"python\", \"train.py\"]",
        ),
        (
            edit(&design, "needs = \"gpu=1\"", "needs = \"gpu=lots\""),
            "[trial] needs = \"gpu=lots\"",
        ),
    ];
    for (text, expected) in cases {
        assert_has(&errors_of(&text), expected);
    }
    let saves = spec::parse_experiment(&edit(
        &design,
        "loader = \"train.py:load_model\"",
        "loader = \"train.py:load_model\"\nsaves = \"runs/last.pt\"",
    ))
    .unwrap();
    let (_, model) = saves.target.as_ref().unwrap().decl.model_output().unwrap();
    assert_eq!(
        model.from.as_deref(),
        Some("runs/last.pt"),
        "saves is `from`"
    );
    assert_eq!(model.path, None);
}

/// A script's project folder is the one that holds `experiments/`; anywhere
/// else it must be written.
#[test]
fn a_script_target_needs_a_project_folder() {
    let parsed = spec::parse_experiment(&design_without_args()).unwrap();
    let absolute = |path: &str| std::path::absolute(path).unwrap();
    assert_eq!(
        spec::project_root(&parsed, Path::new("/p/experiments/digits")),
        Ok(absolute("/p"))
    );
    let error = spec::project_root(&parsed, Path::new("/p/specs/digits")).unwrap_err();
    assert!(error.contains("[target] root is missing"), "{error}");
    let rooted = spec::parse_experiment(&edit(
        &design_without_args(),
        "kind = \"script\"\n",
        "kind = \"script\"\nroot = \"../project\"\n",
    ))
    .unwrap();
    assert_eq!(
        spec::project_root(&rooted, Path::new("/p/specs/digits")),
        Ok(absolute("/p/specs/digits").join("../project"))
    );
}

// ── arm files ───────────────────────────────────────────────────────

fn arm_text(name: &str) -> String {
    format!(
        "schema = \"blut.arm/v1\"\nname = \"{name}\"\nhypothesis = \"wider is better\"\n\
         author = {{ kind = \"user\", id = \"me\" }}\n"
    )
}

#[test]
fn both_arm_layouts_parse() {
    let dir = fixtures().join("valid");
    let arms = spec::arm_paths(&dir).unwrap();
    assert_eq!(arms.keys().collect::<Vec<_>>(), ["deep", "wide"]);
    let experiment = spec::load_experiment(&dir).unwrap();

    let wide = spec::load_arm(&dir, "wide", &experiment).unwrap();
    assert_eq!(
        spec::arm_path(&dir, "wide").unwrap(),
        dir.join("arms/wide.toml")
    );
    assert_eq!(
        wide.author,
        Author::new(AuthorKind::Agent, "claude").with_on_behalf_of("me".to_string())
    );
    assert_eq!(wide.tags, ["width"]);
    assert_eq!(wide.created, "2026-12-11T09:00:00Z");
    assert_eq!(wide.overrides, ["+warmup=100"]);
    assert_eq!(wide.set, json!({"lr": 0.0005}));
    assert_eq!(wide.seeds, Some(SeedSpec::List(vec![0, 1])));
    assert_eq!(wide.parent, ParentRef::new("@champion"));

    let deep = spec::load_arm(&dir, "deep", &experiment).unwrap();
    assert_eq!(
        spec::arm_path(&dir, "deep").unwrap(),
        dir.join("arms/deep/arm.toml")
    );
    assert!(deep.control);
    assert_eq!(deep.parent, ParentRef::new("arm:wide"));
    assert_eq!(deep.seeds, Some(SeedSpec::Count(2)));
    assert_eq!(
        deep.generator,
        Some(GeneratorRecord::new("grid", "space-1", 7, "b1", 0, 4))
    );

    assert_eq!(
        spec::space_paths(&dir).unwrap(),
        [dir.join("spaces/lr.yaml")]
    );
    let missing = spec::arm_path(&dir, "narrow").unwrap_err().to_string();
    assert!(missing.contains("arm `narrow` has no file"), "{missing}");
}

#[test]
fn an_arm_with_both_files_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("arms/wide")).unwrap();
    std::fs::write(dir.path().join("arms/wide.toml"), arm_text("wide")).unwrap();
    std::fs::write(dir.path().join("arms/wide/arm.toml"), arm_text("wide")).unwrap();
    std::fs::write(dir.path().join("arms/deep.toml"), arm_text("deep")).unwrap();
    let error = spec::arm_path(dir.path(), "wide").unwrap_err().to_string();
    assert!(error.contains("arm `wide` has two files"), "{error}");
    let error = spec::arm_paths(dir.path()).unwrap_err().to_string();
    assert!(error.contains("arm `wide` has two files"), "{error}");
    assert!(spec::arm_path(dir.path(), "deep").is_ok());
}

#[test]
fn arm_files_are_strict() {
    let base = arm_text("wide");
    assert!(spec::parse_arm(&base, "wide").is_ok());
    let cases = [
        (
            base.clone(),
            "narrow",
            "differs from its file, which names the arm `narrow`",
        ),
        (
            arm_text("champion"),
            "champion",
            "arm name `champion` is reserved",
        ),
        (
            arm_text("champion-r-x"),
            "champion-r-x",
            "arm name `champion-r-x` is reserved",
        ),
        (arm_text("Wide"), "Wide", "arm name `Wide` is not valid"),
        (
            edit(&base, "hypothesis = \"wider is better\"\n", ""),
            "wide",
            "`hypothesis` is missing",
        ),
        (
            edit(&base, "wider is better", "TODO"),
            "wide",
            "hypothesis = \"TODO\" says nothing yet",
        ),
        (
            edit(&base, "wider is better", " "),
            "wide",
            "says nothing yet",
        ),
        (
            format!("{base}[script]\nrunn = [\"python\", \"train.py\"]\n"),
            "wide",
            "unknown field `runn`",
        ),
        (
            format!("{base}colour = \"blue\"\n"),
            "wide",
            "unknown key `colour`",
        ),
        (
            format!("{base}[seeds]\ncount = 2\nlist = [0]\n"),
            "wide",
            "holds exactly one of count and list",
        ),
        (
            format!("{base}[seeds]\nlist = [0, 0]\n"),
            "wide",
            "seed 0 is listed twice",
        ),
        (
            format!("{base}[script]\nneeds = \"gpu=lots\"\n"),
            "wide",
            "[script] needs = \"gpu=lots\"",
        ),
        (
            edit(&base, "author = { kind = \"user\", id = \"me\" }\n", ""),
            "wide",
            "`author` is missing",
        ),
        (
            edit(&base, "blut.arm/v1", "blut.arm/v0"),
            "wide",
            "schema = \"blut.arm/v0\" is not a version this binary reads",
        ),
    ];
    for (text, name, expected) in cases {
        let errors = spec::parse_arm(&text, name).unwrap_err().errors;
        assert_has(&errors, expected);
    }
}

/// An arm's `[script]` changes a script: its own, or the experiment's.
#[test]
fn a_script_change_needs_a_script() {
    let recipe = spec::parse_experiment(&valid_text()).unwrap();
    let script = spec::parse_experiment(&design_without_args()).unwrap();
    let loader_only = spec::parse_arm(
        &format!("{}[script]\nloader = \"a.py:load\"\n", arm_text("wide")),
        "wide",
    )
    .unwrap();
    let errors = spec::check_arm(&loader_only, &recipe);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].contains("[script] changes a script"),
        "{errors:?}"
    );
    assert!(spec::check_arm(&loader_only, &script).is_empty());
    let own = spec::parse_arm(
        &format!(
            "{}[script]\nrun = [\"python\", \"a.py\"]\n",
            arm_text("wide")
        ),
        "wide",
    )
    .unwrap();
    assert!(
        spec::check_arm(&own, &recipe).is_empty(),
        "a script arm of a recipe"
    );
}

// ── finding a spec directory ────────────────────────────────────────

fn plant(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("experiment.toml"), "").unwrap();
    dir.to_path_buf()
}

fn declare_at(ledger: &Path, tenant: &str, spec_dir: &Path) {
    let record = ExperimentDeclared::new(
        tenant,
        "digits",
        1,
        "toy_train",
        "digits",
        "command_gpu",
        MetricSet::new(Vec::new()),
    )
    .with_spec_dir(spec_dir.display().to_string());
    ExpLedger::at(ledger).append(&record.into()).unwrap();
}

#[test]
fn spec_directories_are_found_in_order() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let repo = t.join("repo");
    std::fs::create_dir_all(repo.join(".git")).unwrap();
    std::fs::create_dir_all(repo.join("src/deep")).unwrap();
    let walked = plant(&repo.join("experiments/digits"));
    let env = plant(&t.join("env/digits"));
    let configured = plant(&t.join("config/blut/experiments/digits"));
    let declared = plant(&t.join("declared/digits"));
    let ledger = t.join("exp-ledger.jsonl");
    declare_at(&ledger, "default", &declared);

    let search = SpecSearch::new(repo.join("src/deep"))
        .with_exp_dir(Some(t.join("env")))
        .with_ledger(Some(ledger.clone()))
        .with_config_dir(Some(t.join("config")));
    let find = |search: &SpecSearch| spec::find_spec_dir("digits", "", search).unwrap();

    let flag = search.clone().with_dir(Some(t.join("anywhere")));
    let found = find(&flag);
    assert_eq!(
        (found.dir, found.source),
        (t.join("anywhere"), SpecSource::Flag)
    );

    let found = find(&search);
    assert_eq!((found.dir, found.source), (env, SpecSource::ExpDirEnv));

    let no_env = search.clone().with_exp_dir(Some(t.join("empty")));
    let found = find(&no_env);
    assert_eq!(
        (found.dir, found.source),
        (walked.clone(), SpecSource::WalkUp)
    );

    // `.git` ends the walk: experiments/ above the repository is not seen.
    let other = t.join("other");
    std::fs::create_dir_all(other.join(".git")).unwrap();
    std::fs::create_dir_all(other.join("src")).unwrap();
    plant(&t.join("experiments/digits"));
    let outside = SpecSearch::new(other.join("src"))
        .with_exp_dir(Some(t.join("empty")))
        .with_ledger(Some(ledger.clone()))
        .with_config_dir(Some(t.join("config")));
    let found = find(&outside);
    assert_eq!(
        (found.dir, found.source),
        (declared.clone(), SpecSource::Ledger)
    );

    // Without the stop the walk would have found t/experiments/digits.
    std::fs::remove_dir(other.join(".git")).unwrap();
    let found = find(&outside);
    assert_eq!(
        (found.dir, found.source),
        (t.join("experiments/digits"), SpecSource::WalkUp)
    );
    std::fs::create_dir_all(other.join(".git")).unwrap();

    // A declaration in another tenant, or one whose folder is gone, does not
    // count; the configuration folder comes last.
    let lab = outside
        .clone()
        .with_ledger(Some(t.join("lab-ledger.jsonl")));
    declare_at(&t.join("lab-ledger.jsonl"), "lab", &declared);
    let found = find(&lab);
    assert_eq!(
        (found.dir, found.source),
        (configured.clone(), SpecSource::UserConfig)
    );
    let found = spec::find_spec_dir("digits", "lab", &lab).unwrap();
    assert_eq!(found.source, SpecSource::Ledger);
    std::fs::remove_file(declared.join("experiment.toml")).unwrap();
    let found = find(&outside);
    assert_eq!(
        (found.dir, found.source),
        (configured, SpecSource::UserConfig)
    );

    let nowhere = SpecSearch::new(other.join("src"));
    let error = spec::find_spec_dir("digits", "", &nowhere)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("experiment `digits` has no experiment.toml"),
        "{error}"
    );
    assert!(error.contains("blut exp init digits"), "{error}");
}

// ── hashes ──────────────────────────────────────────────────────────

const MANIFEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn canonical(spec: &ExperimentSpec, offline: bool, manifest: &str) -> Value {
    spec::suite_canonical_with(spec, &some_dir(), &registry(), offline, &mut |uri: &str| {
        assert_eq!(uri, "dataset://digits-test@v1");
        Ok(manifest.to_string())
    })
    .unwrap()
}

/// The goldens: each line is `<name> <value>`.
fn hash_goldens() -> BTreeMap<String, String> {
    read(&fixtures().join("hashes_v1.txt"))
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let (name, value) = line.split_once(' ').unwrap();
            (name.to_string(), value.to_string())
        })
        .collect()
}

#[test]
fn policy_and_suite_hashes_are_stable() {
    let parsed = spec::parse_experiment(&valid_text()).unwrap();
    let online = canonical(&parsed, false, MANIFEST);
    let offline = canonical(&parsed, true, MANIFEST);
    let actual = format!(
        "policy_hash {}\nsuite_hash {}\nsuite_hash_offline {}\nsuite_canonical {}\n\
         suite_canonical_offline {}\n",
        spec::policy_hash(&parsed),
        blut::exp::ids::suite_hash(&online),
        blut::exp::ids::suite_hash(&offline),
        online,
        offline
    );
    let golden: String = hash_goldens()
        .iter()
        .map(|(name, value)| format!("{name} {value}\n"))
        .collect();
    let mut sorted: Vec<&str> = actual.lines().collect();
    sorted.sort_unstable();
    let actual = sorted
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>();
    assert!(
        golden == actual,
        "hashes_v1.txt differs; fix the change, or update the golden only if the change is \
         intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
    assert_eq!(
        spec::policy_hash(&parsed),
        blut::exp::ids::policy_hash(&parsed.metrics)
    );
}

#[test]
fn the_suite_hash_follows_what_is_scored() {
    let parsed = spec::parse_experiment(&valid_text()).unwrap();
    let hash = |value: &Value| blut::exp::ids::suite_hash(value);
    let online = canonical(&parsed, false, MANIFEST);
    assert_eq!(online["datasets"], json!([MANIFEST]));
    assert_eq!(online["args"]["data"], json!(MANIFEST));
    assert_eq!(online["stages"], json!({"command": 1}));
    assert!(online.get("offline").is_none());

    let moved = canonical(&parsed, false, &"b".repeat(64));
    assert_ne!(hash(&moved), hash(&online), "a new manifest is a new suite");

    let offline = canonical(&parsed, true, MANIFEST);
    assert_eq!(offline["offline"], json!(true));
    assert_ne!(offline["datasets"], json!([MANIFEST]), "the name is hashed");
    assert_ne!(hash(&offline), hash(&online));
    let unresolved =
        spec::suite_canonical_with(&parsed, &some_dir(), &registry(), true, &mut |uri: &str| {
            panic!("offline resolves nothing, not {uri}")
        })
        .unwrap();
    assert_eq!(unresolved, offline);

    // A suite without handles does not depend on --offline. The cookbook's
    // suite by name is its recipe suite, under any name.
    let mut named = parsed.clone();
    named.suite = SuiteSpec::named("quick");
    let by_name = canonical(&named, false, MANIFEST);
    assert_eq!(by_name, canonical(&named, true, MANIFEST));
    assert_eq!(by_name["args"], json!({"split": "test"}));
    let mut written = parsed;
    written.suite = SuiteSpec::from_recipe("toy_eval", "model").with_args(json!({"split": "test"}));
    assert_eq!(canonical(&written, false, MANIFEST), by_name);
    let policy_changed = {
        let mut other = named.clone();
        other.metrics.stats.alpha = 0.01;
        other
    };
    assert_eq!(
        canonical(&policy_changed, false, MANIFEST),
        by_name,
        "the policy is not the suite"
    );
    assert_ne!(
        spec::policy_hash(&policy_changed),
        spec::policy_hash(&named)
    );
}

// ── a hermetic environment ──────────────────────────────────────────

/// One test that reads or changes the process environment at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock and points every BLUT state directory into a temp dir for the
/// test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut sandbox = Self {
            dir: tempfile::tempdir().unwrap(),
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for name in ["home", "jobs", "data"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("LAMU_MEMORY_DB", "data/datasets.db"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("BLUT_ACTOR", Some(OsStr::new("tester")));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &'static str, value: Option<&OsStr>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn ledger(&self) -> ExpLedger {
        ExpLedger::at(self.path().join("data/exp-ledger.jsonl"))
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// `blut <args>` in this process, with the toy cookbook; the exit code.
async fn blut(args: &[&str]) -> (i32, String) {
    let argv: Vec<OsString> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(OsString::from)
        .collect();
    match blut::cli::run_from(registry(), argv).await {
        Ok(()) => (0, String::new()),
        Err(error) => (blut::cli::exit_code_of(&error), format!("{error:#}")),
    }
}

/// A `dataset://` handle that no registry knows is an error that names
/// `--offline`, and `--offline` hashes it.
#[test]
fn an_unresolvable_dataset_needs_offline() {
    let _sandbox = Sandbox::new();
    let parsed = spec::parse_experiment(&valid_text()).unwrap();
    let error = spec::suite_hash(&parsed, &some_dir(), &registry(), false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("dataset://digits-test@v1"), "{error}");
    assert!(error.contains("--offline"), "{error}");
    let offline = spec::suite_hash(&parsed, &some_dir(), &registry(), true).unwrap();
    assert_eq!(
        offline,
        blut::exp::ids::suite_hash(&canonical(&parsed, true, MANIFEST))
    );
}

// ── exp init ────────────────────────────────────────────────────────

fn kinds(ledger: &ExpLedger) -> Vec<&'static str> {
    ledger
        .read()
        .unwrap()
        .records
        .iter()
        .map(ExpRecord::kind_name)
        .collect()
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn init_declares_a_recipe_experiment_once() {
    let sandbox = Sandbox::new();
    let ledger = sandbox.ledger();
    let init = [
        "exp",
        "init",
        "digits",
        "--recipe",
        "toy_train",
        "--model",
        "digit-net",
        "--suite",
        "quick",
        "--metric",
        "accuracy:higher:0.002",
    ];
    let (code, error) = blut(&init).await;
    assert_eq!(code, 0, "{error}");

    let dir = sandbox.path().join("experiments/digits");
    let file = dir.join("experiment.toml");
    let written = spec::load_experiment(&dir).unwrap();
    assert_eq!(written.model, "digit-net");
    assert_eq!(
        written.model_stage, "command_gpu",
        "from the cookbook's hints"
    );
    assert_eq!(
        written.trial,
        TrialKeys::new("seed")
            .with_run_arg("run".to_string())
            .with_locked(vec!["data".to_string()])
    );
    assert_eq!(written.suite, SuiteSpec::named("quick"));
    assert_eq!(written.seeds.list, [0, 1, 2, 3, 4]);
    assert_eq!(written.promotion, PromotionPolicy::Approve);
    assert!(spec::validate(&written, &dir, &registry()).is_ok());

    assert_eq!(
        kinds(&ledger),
        ["experiment_declared"],
        "and no model_claimed"
    );
    let declared = spec::latest_declared(&ledger, "default", "digits")
        .unwrap()
        .unwrap();
    assert_eq!(declared.recipe, "toy_train");
    assert_eq!(declared.model, "digit-net");
    assert_eq!(declared.model_stage, "command_gpu");
    assert_eq!(declared.by, "tester");
    assert_eq!(
        declared.spec_dir,
        std::path::absolute(&dir).unwrap().display().to_string()
    );
    let bytes = std::fs::read(&file).unwrap();
    let sha: String = <sha2::Sha256 as sha2::Digest>::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(declared.spec_sha256, sha);
    assert_eq!(
        declared.suite_hash,
        spec::suite_hash(&written, &dir, &registry(), false).unwrap()
    );
    assert_eq!(declared.policy_hash, spec::policy_hash(&written));
    assert_eq!(declared.metrics, written.metrics);
    let mut again = spec::declared(&written, &dir, &registry(), false).unwrap();
    again.at_unix = declared.at_unix;
    assert_eq!(again, declared, "declared() builds the same record");

    // A second run is refused and changes nothing.
    let (code, error) = blut(&init).await;
    assert_ne!(code, 0);
    assert!(error.contains("exists already"), "{error}");
    let other_dir = sandbox
        .path()
        .join("elsewhere/digits")
        .display()
        .to_string();
    let elsewhere = [&init[..], &["--dir", other_dir.as_str()]].concat();
    let (code, error) = blut(&elsewhere).await;
    assert_ne!(code, 0);
    assert!(error.contains("declared already"), "{error}");
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    assert_eq!(kinds(&ledger), ["experiment_declared"]);
    assert!(!sandbox.path().join("elsewhere").exists());
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn init_without_a_hint_names_the_stages() {
    let sandbox = Sandbox::new();
    let ledger = sandbox.ledger();
    let bare = [
        "exp",
        "init",
        "bare",
        "--recipe",
        "toy_bare",
        "--model",
        "bare",
        "--suite-recipe",
        "toy_eval",
        "--model-arg",
        "model",
        "--metric",
        "loss:lower:0",
    ];
    let (code, error) = blut(&bare).await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("pass --model-stage, one of: command, command_gpu"),
        "{error}"
    );
    assert!(!sandbox.path().join("experiments/bare").exists());
    assert!(kinds(&ledger).is_empty());

    let staged = [&bare[..], &["--model-stage", "command"]].concat();
    let (code, error) = blut(&staged).await;
    assert_eq!(code, 0, "{error}");
    let written = spec::load_experiment(&sandbox.path().join("experiments/bare")).unwrap();
    assert_eq!(written.model_stage, "command");
    assert_eq!(written.trial, TrialKeys::new("seed"), "no hint: `seed`");
    assert_eq!(written.suite, SuiteSpec::from_recipe("toy_eval", "model"));
    assert_eq!(
        written.metrics.metrics,
        [MetricPolicy::new("loss", Direction::Minimize, MetricRole::Target).with_min_effect(0.0)]
    );
    assert_eq!(kinds(&ledger), ["experiment_declared"]);
}

/// A scaffold that would not pass its own check writes nothing.
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn init_writes_nothing_that_fails_its_check() {
    let sandbox = Sandbox::new();
    let cases: [&[&str]; 5] = [
        &[
            "exp",
            "init",
            "d",
            "--recipe",
            "toy_train",
            "--model",
            "d",
            "--suite",
            "nope",
            "--metric",
            "a:higher:0",
        ],
        &[
            "exp",
            "init",
            "d",
            "--recipe",
            "toy_train",
            "--model",
            "d",
            "--suite",
            "quick",
        ],
        &[
            "exp",
            "init",
            "d",
            "--recipe",
            "toy_train",
            "--model",
            "d",
            "--suite",
            "quick",
            "--metric",
            "a:sideways:0",
        ],
        &[
            "exp",
            "init",
            "d.e",
            "--recipe",
            "toy_train",
            "--model",
            "d",
            "--suite",
            "quick",
            "--metric",
            "a:higher:0",
        ],
        &[
            "exp",
            "init",
            "d",
            "--recipe",
            "toy_train",
            "--suite",
            "quick",
            "--metric",
            "a:higher:0",
        ],
    ];
    for args in cases {
        let (code, error) = blut(args).await;
        assert_eq!(code, 2, "{args:?}: {error}");
    }
    let (_, error) = blut(cases[0]).await;
    assert!(
        error.contains("is not a suite of this binary's cookbooks"),
        "{error}"
    );
    assert!(error.contains("nothing was written"), "{error}");
    assert!(!sandbox.path().join("experiments").exists());
    assert!(kinds(&sandbox.ledger()).is_empty());
}

/// A script is read from the project folder, and one outside it is refused
/// before anything is read.
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn init_refuses_a_script_outside_the_project() {
    let sandbox = Sandbox::new();
    let dir = sandbox.path().join("project/experiments/digits");
    let dir_text = dir.display().to_string();
    let args = [
        "exp",
        "init",
        "digits",
        "--dir",
        dir_text.as_str(),
        "--script",
        "train.py",
        "--score",
        "score.py:score",
        "--metric",
        "accuracy:higher:0.002",
    ];
    let (code, error) = blut(&args).await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("train.py is outside the project folder"),
        "{error}"
    );
    assert!(!dir.exists());
    assert!(kinds(&sandbox.ledger()).is_empty());
}
