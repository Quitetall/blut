// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-sweep (BLUT 0.4): `blut exp arm sweep`, arms made by the HPO
//! samplers (docs/EXPERIMENTS.md §9 "EX-sweep"). Only the public API and
//! `run_from` are used.
//!
//! The experiment `digits` trains a toy recipe whose arguments are `lr`,
//! `width`, `seed`, `run` and `data`; every sweep starts from `defaults`, so
//! no champion is needed except where a verdict is computed.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blut::commands::spec::CommandSpec;
use blut::commands::stage::{CommandGpuStage, CommandStage};
use blut::exp::arms::{self, ArmContext, ResolveOptions};
use blut::exp::champion::Sources;
use blut::exp::generate::{self, Algo, SweepRequest, SweepSource};
use blut::exp::items_store;
use blut::exp::ledger::ExpLedger;
use blut::exp::scorecard;
use blut::exp::spec::{self, SpecSearch};
use blut::exp::verdict::{self, VerdictRecord};
use blut::framework::stage::StageDyn;
use blut::framework::{CompiledPlan, Cookbook, RecipeError, Registry};
use blut::hpo::space::SearchSpace;
use blut::recipes::recipe::{Course, RecipeDef, schema_of};
use blut_types::experiment::*;
use serde::Deserialize;
use serde_json::{Value, json};

const EXP: &str = "digits";
const MODEL: &str = "digits";
/// 2026-12-01T10:00:00Z.
const T: i64 = 1_796_119_200;
const ITEMS: usize = 40;
const CHILD_ARGS_ENV: &str = "BLUT_EXP_SWEEP_TEST_CLI_ARGS";
const BEGIN: &str = "EXP-SWEEP-CLI-BEGIN";
const END: &str = "EXP-SWEEP-CLI-END";

fn tenant() -> String {
    spec::tenant_key("default")
}

fn sha(text: &str) -> String {
    items_store::sha256_hex(text.as_bytes())
}

fn suite() -> String {
    format!("sha256:{}", sha("suite quick"))
}

/// The experiment, with `max_generated` generated arms at most.
fn spec_text(max_generated: u32) -> String {
    format!(
        r#"schema = "blut.experiment/v1"
name = "digits"

[target]
kind = "recipe"
recipe = "toy_train"
model = "digits"
model_stage = "command_gpu"

[trial]
seed_arg = "seed"
run_arg = "run"
locked = ["data"]

[seeds]
list = [0, 1, 2]

[suite]
name = "quick"

[[metric]]
metric = "accuracy"
direction = "maximize"
role = "target"
min_effect = 0.01

[arms]
max_generated = {max_generated}
"#
    )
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
    #[serde(default = "default_width")]
    width: u32,
    #[serde(default)]
    data: String,
}

fn default_lr() -> f64 {
    0.001
}

fn default_width() -> u32 {
    4
}

/// Prepares, then trains. A width above 100 does not compile.
fn compile_train(args: Value) -> Result<CompiledPlan, RecipeError> {
    let parsed: TrainArgs =
        serde_json::from_value(args.clone()).map_err(|e| RecipeError::InvalidArgs {
            field: None,
            message: format!("toy_train: {e}"),
        })?;
    if parsed.width > 100 {
        return Err(RecipeError::CompileFailed(format!(
            "width {} does not fit the toy GPU",
            parsed.width
        )));
    }
    let stages: Vec<Arc<dyn StageDyn>> = vec![Arc::new(CommandStage), Arc::new(CommandGpuStage)];
    let nodes = stages
        .into_iter()
        .enumerate()
        .map(|(i, stage)| {
            let spec = CommandSpec::from_shell(format!("n{i}"), "true", "/w");
            (stage, serde_json::to_value(spec).unwrap())
        })
        .collect();
    CompiledPlan::from_erased_graph("toy_train", args, nodes, Vec::new())
        .map_err(|e| RecipeError::CompileFailed(e.to_string()))
}

fn train_schema() -> Value {
    schema_of::<TrainArgs>()
}

static TOY_TRAIN: RecipeDef = RecipeDef {
    name: "toy_train",
    description: "a toy recipe of tests/exp_sweep.rs",
    backend_id: "toy",
    category: Course::Train,
    input_kinds: &[],
    output_kind: "toy",
    schedule: None,
    args_schema_fn: train_schema,
    compile_fn: compile_train,
};

struct Toy;

impl Cookbook for Toy {
    fn name(&self) -> &'static str {
        "toy"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static RECIPES: &[&RecipeDef] = &[&TOY_TRAIN];
        RECIPES
    }
}

fn registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(Toy));
    reg
}

// ── a hermetic environment ──────────────────────────────────────────

/// One test that reads or changes the process environment at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock and points every BLUT state directory into a temp dir for
/// the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    at: i64,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new(max_generated: u32) -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut sandbox = Self {
            dir: tempfile::tempdir().unwrap(),
            saved: Vec::new(),
            at: T,
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for name in ["home", "jobs", "data", "exp", "experiments/digits"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        std::fs::write(sandbox.spec_file(), spec_text(max_generated)).unwrap();
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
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
        sandbox.set("BLUT_AGENT_ID", None);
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

    fn spec_dir(&self) -> PathBuf {
        self.path().join("experiments/digits")
    }

    fn spec_file(&self) -> PathBuf {
        self.spec_dir().join("experiment.toml")
    }

    fn ledger(&self) -> ExpLedger {
        ExpLedger::at(self.path().join("data/exp-ledger.jsonl"))
    }

    fn ctx(&self) -> ArmContext {
        let search = SpecSearch::from_env(None).unwrap();
        ArmContext::load(Sources::from_env().unwrap(), EXP, "default", &search).unwrap()
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        self.ledger().append(&record.into()).unwrap();
    }

    fn tick(&mut self) -> i64 {
        self.at += 1;
        self.at
    }

    /// The arm files, by name.
    fn arm_files(&self) -> Vec<String> {
        spec::arm_paths(&self.spec_dir())
            .unwrap()
            .into_keys()
            .collect()
    }

    fn load_arm(&self, name: &str) -> ArmSpec {
        let ctx = self.ctx();
        spec::load_arm(&ctx.dir, name, &ctx.spec).unwrap()
    }

    /// Register arm `name` from its file, as `exp submit` does.
    fn register(&mut self, name: &str) -> ArmCreated {
        let at = self.tick();
        let ctx = self.ctx();
        let arm = spec::load_arm(&ctx.dir, name, &ctx.spec).unwrap();
        let opts = ResolveOptions::new().with_offline(true);
        let resolved = arms::resolve(&registry(), &ctx, &arm, &opts).unwrap();
        let file = ctx.dir.join("arms").join(format!("{name}.toml"));
        let digest = arms::sha256_hex(&std::fs::read(file).unwrap());
        let created = arms::created_record(&ctx, &arm, &resolved, &digest, at)
            .unwrap()
            .unwrap();
        self.append(created.clone());
        created
    }

    /// A scorecard of `arm`'s seed with `accuracy` = `value` and no items.
    fn plain_score(&mut self, arm: &ArmCreated, seed: u64, value: f64) {
        let subject = ScoredSubject::Trial {
            arm: arm.arm.clone(),
            trial_id: trial_id(EXP, &arm.arm, seed),
            seed,
            seed_index: 0,
            run_uid: format!("job-{}-{seed}", arm.arm),
            model_id: sha(&format!("model {} {seed}", arm.arm)),
            config_fingerprint: arm.config_fingerprint.clone(),
        };
        let metric = MetricScore::measured(value, 1, Aggregate::Mean);
        let card = Scorecard::new(
            EXP,
            tenant(),
            subject,
            suite(),
            BTreeMap::from([("accuracy".to_string(), metric)]),
            ScoreProvenance::new(format!("eval-{}-{seed}", arm.arm), Vec::new()),
        );
        let at = self.tick();
        scorecard::record_at(&self.ledger(), &card, at).unwrap();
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

/// `blut exp <args>` in this process; the exit code and the error.
async fn exp(args: &[&str]) -> (i32, String) {
    let argv: Vec<OsString> = ["blut", "exp"]
        .into_iter()
        .chain(args.iter().copied())
        .map(OsString::from)
        .collect();
    match blut::cli::run_from(registry(), argv).await {
        Ok(()) => (0, String::new()),
        Err(error) => (blut::cli::exit_code_of(&error), format!("{error:#}")),
    }
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

/// `exp arm sweep digits --hypothesis … --from defaults` and `more`.
fn sweep(more: &[&str]) -> (i32, String) {
    let mut args = vec![
        "arm",
        "sweep",
        EXP,
        "--hypothesis",
        "a better learning rate",
        "--from",
        "defaults",
    ];
    args.extend_from_slice(more);
    block_on(exp(&args))
}

/// A request over the space `params`, from `defaults`.
fn request(algo: Algo, params: &[&str], n: u32, seed: u64) -> SweepRequest {
    let mut space = SearchSpace::default();
    for p in params {
        let (name, dist) = SearchSpace::parse_param(p).unwrap();
        space.dims.insert(name, dist);
    }
    SweepRequest::new(
        "a better learning rate",
        SweepSource::Space {
            space,
            algo,
            levels: generate::DEFAULT_GRID_LEVELS,
        },
    )
    .with_n(Some(n))
    .with_seed(seed)
    .with_from(Some("defaults".to_string()))
}

fn lr_of(set: &Value) -> f64 {
    set["lr"].as_f64().unwrap()
}

// ── the child process ───────────────────────────────────────────────

/// Runs `blut <args>` with the toy cookbook when the parent asks; a no-op
/// otherwise.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    println!("\n{BEGIN}");
    let result = block_on(blut::cli::run_from(registry(), args));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// Run `blut <args>` in a fresh process: its exit code and what it printed.
fn child(args: &[&str]) -> (i32, String, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().unwrap_or(-1), body, stderr)
}

// ── grids ───────────────────────────────────────────────────────────

#[test]
fn a_two_by_two_grid_makes_four_arms_and_a_rerun_none() {
    let sb = Sandbox::new(16);
    let grid = ["--sweep", "lr=0.01,0.1", "--sweep", "width=8,16"];
    assert_eq!(sweep(&grid), (0, String::new()));
    assert_eq!(sb.arm_files(), ["sweep-1", "sweep-2", "sweep-3", "sweep-4"]);
    let mut configs = Vec::new();
    for (i, name) in sb.arm_files().iter().enumerate() {
        let arm = sb.load_arm(name);
        let generator = arm.generator.clone().expect("a generated arm says so");
        assert_eq!(generator.algo, "grid");
        assert_eq!((generator.index, generator.batch_size), (i as u32, 4));
        assert_eq!(arm.parent.reference, "defaults");
        configs.push((lr_of(&arm.set), arm.set["width"].as_u64().unwrap()));
    }
    configs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(configs, [(0.01, 8), (0.01, 16), (0.1, 8), (0.1, 16)]);
    let batch = sb.load_arm("sweep-1").generator.unwrap().batch_id;

    // The same grid again: every config is tried already.
    assert_eq!(sweep(&grid), (0, String::new()));
    assert_eq!(sb.arm_files().len(), 4, "a rerun makes no arm");

    // A wider grid makes only the new points, under names that continue.
    let wider = ["--sweep", "lr=0.01,0.1,0.2", "--sweep", "width=8,16"];
    assert_eq!(sweep(&wider), (0, String::new()));
    assert_eq!(
        sb.arm_files(),
        [
            "sweep-1", "sweep-2", "sweep-3", "sweep-4", "sweep-5", "sweep-6"
        ]
    );
    let next = sb.load_arm("sweep-5").generator.unwrap();
    assert_ne!(next.batch_id, batch, "each sweep is its own batch");
    assert_eq!(next.batch_size, 2);
    assert_eq!(lr_of(&sb.load_arm("sweep-6").set), 0.2);
}

#[test]
fn a_grid_over_a_space_walks_its_levels_once() {
    let sb = Sandbox::new(16);
    let args = [
        "--param",
        "lr=uniform(0.1,0.3)",
        "--algo",
        "grid",
        "--levels",
        "3",
        "--prefix",
        "g",
    ];
    assert_eq!(sweep(&args), (0, String::new()));
    assert_eq!(sb.arm_files(), ["g-1", "g-2", "g-3"]);
    assert_eq!(sweep(&args), (0, String::new()));
    assert_eq!(sb.arm_files().len(), 3);
}

// ── samplers ────────────────────────────────────────────────────────

#[test]
fn random_with_a_fixed_seed_is_reproducible_in_a_fresh_process() {
    let sb = Sandbox::new(16);
    let args = [
        "blut",
        "exp",
        "arm",
        "sweep",
        EXP,
        "--hypothesis",
        "wider helps",
        "--from",
        "defaults",
        "--param",
        "lr=loguniform(1e-4,1)",
        "--param",
        "width=int(5,64)",
        "--algo",
        "random",
        "--n",
        "3",
        "--seed",
        "7",
        "--dry-run",
        "--json",
    ];
    let (code, one, err) = child(&args);
    assert_eq!(code, 0, "{err}");
    let (code, two, err) = child(&args);
    assert_eq!(code, 0, "{err}");
    let one: Value = serde_json::from_str(&one).unwrap();
    let two: Value = serde_json::from_str(&two).unwrap();
    assert_eq!(one["schema"], generate::SWEEP_REPORT_SCHEMA);
    assert_eq!(one["arms"].as_array().unwrap().len(), 3);
    assert_eq!(
        one["arms"], two["arms"],
        "the same seed draws the same arms"
    );
    assert_eq!(one["batch_id"], two["batch_id"]);
    assert!(sb.arm_files().is_empty(), "a dry run writes nothing");

    let mut other = args.to_vec();
    let at = other.iter().position(|a| *a == "7").unwrap();
    other[at] = "8";
    let (code, three, err) = child(&other);
    assert_eq!(code, 0, "{err}");
    let three: Value = serde_json::from_str(&three).unwrap();
    assert_ne!(one["arms"], three["arms"], "another seed draws other arms");
}

#[test]
fn an_unknown_dimension_fails_before_any_write() {
    let sb = Sandbox::new(16);
    for (args, said) in [
        (
            vec!["--param", "lrr=uniform(0,1)", "--n", "2"],
            "did you mean `lr`",
        ),
        (
            vec!["--sweep", "lr=0.1,0.2", "--sweep", "depth=1,2"],
            "depth",
        ),
        (vec!["--sweep", "data=a,b"], "locked"),
        (vec!["--sweep", "seed=1,2"], "set by each trial"),
    ] {
        let (code, error) = sweep(&args);
        assert_eq!(code, 2, "{args:?}: {error}");
        assert!(error.contains(said), "{args:?}: {error}");
        assert!(sb.arm_files().is_empty(), "{args:?} wrote a file");
        assert!(!sb.spec_dir().join("arms").exists(), "{args:?}");
    }
    // A draw the recipe refuses is not an arm either.
    let (code, error) = sweep(&["--sweep", "width=200,300"]);
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("does not fit the toy GPU"), "{error}");
    assert!(sb.arm_files().is_empty());
}

#[test]
fn schedulers_are_refused() {
    let sb = Sandbox::new(16);
    for algo in generate::SCHEDULERS {
        let (code, error) = sweep(&["--param", "lr=uniform(0,1)", "--algo", algo]);
        assert_eq!(code, 2, "{algo}: {error}");
        assert!(error.contains("scheduler"), "{algo}: {error}");
    }
    assert!(sb.arm_files().is_empty());
}

#[test]
fn a_script_experiment_is_refused() {
    let sb = Sandbox::new(16);
    let text = spec_text(16).replace(
        "[target]\nkind = \"recipe\"\nrecipe = \"toy_train\"\nmodel = \"digits\"\n\
         model_stage = \"command_gpu\"",
        "[target]\nkind = \"script\"\nrun = [\"python\", \"train.py\", \"--seed\", \"{seed}\"]\n\
         model = \"digits\"",
    )
    .replace("seed_arg = \"seed\"\nrun_arg = \"run\"\n", "");
    std::fs::write(sb.spec_file(), text).unwrap();
    let search = SpecSearch::from_env(None).unwrap();
    let ctx = ArmContext::load(Sources::from_env().unwrap(), EXP, "default", &search).unwrap();
    assert!(
        ctx.spec.target.is_some(),
        "the fixture is a script experiment"
    );
    let err = generate::plan(
        &registry(),
        &ctx,
        &request(Algo::Random, &["lr=uniform(0,1)"], 1, 0),
        T,
        true,
    )
    .unwrap_err();
    assert!(err.to_string().contains(generate::SCRIPT_REFUSAL), "{err}");
}

/// `-(log10(lr) + 1.3)^2`: best at lr = 0.05.
fn landscape(lr: f64) -> f64 {
    -(lr.log10() + 1.3).powi(2)
}

#[test]
fn tpe_with_a_planted_history_beats_a_random_baseline() {
    let mut sb = Sandbox::new(64);
    let space = ["lr=loguniform(1e-4,1)"];
    // A scored batch of 16 random arms.
    let first = generate::plan(
        &registry(),
        &sb.ctx(),
        &request(Algo::Random, &space, 16, 1),
        T,
        false,
    )
    .unwrap();
    generate::write(&first).unwrap();
    for draft in &first.drafts {
        let created = sb.register(&draft.arm.name);
        assert!(created.generator.is_some());
        let lr = lr_of(&draft.arm.set);
        sb.plain_score(&created, 0, landscape(lr));
        // A second seed: the history is the mean over seeds.
        sb.plain_score(&created, 1, landscape(lr) - 0.01);
    }

    let ctx = sb.ctx();
    let tpe = generate::plan(
        &registry(),
        &ctx,
        &request(Algo::Tpe, &space, 8, 3),
        T,
        true,
    )
    .unwrap();
    let random = generate::plan(
        &registry(),
        &ctx,
        &request(Algo::Random, &space, 8, 3),
        T,
        true,
    )
    .unwrap();
    assert_eq!(tpe.history.len(), 16, "tpe reads the scored batch");
    assert_eq!(tpe.space_sha, first.space_sha);
    assert_eq!(tpe.drafts.len(), 8);
    let mean = |s: &generate::Sweep| {
        s.drafts
            .iter()
            .map(|d| landscape(lr_of(&d.arm.set)))
            .sum::<f64>()
            / s.drafts.len() as f64
    };
    let (tpe_mean, random_mean) = (mean(&tpe), mean(&random));
    println!("tpe {tpe_mean:.4}, random {random_mean:.4}");
    assert!(
        tpe_mean > random_mean,
        "tpe {tpe_mean} should beat random {random_mean}"
    );

    // Two tpe invocations after the scored batch: the same history and the
    // same arms, and none of them a config tried already.
    let again = generate::plan(
        &registry(),
        &ctx,
        &request(Algo::Tpe, &space, 8, 3),
        T,
        true,
    )
    .unwrap();
    assert_eq!(again.history_digest, tpe.history_digest);
    let sets = |s: &generate::Sweep| -> Vec<Value> {
        s.drafts.iter().map(|d| d.arm.set.clone()).collect()
    };
    assert_eq!(sets(&again), sets(&tpe));
    let tried: Vec<String> = first
        .drafts
        .iter()
        .map(|d| d.resolved.fingerprint.clone())
        .collect();
    for draft in &tpe.drafts {
        assert!(!tried.contains(&draft.resolved.fingerprint));
        let generator = draft.arm.generator.as_ref().unwrap();
        assert_eq!(generator.algo, "tpe");
        assert_eq!(generator.history_digest, tpe.history_digest);
    }
    generate::write(&tpe).unwrap();
    let next = generate::plan(
        &registry(),
        &sb.ctx(),
        &request(Algo::Tpe, &space, 4, 3),
        T,
        true,
    )
    .unwrap();
    assert_ne!(
        next.seed, tpe.seed,
        "the seed moves with the arms generated"
    );
    for draft in &next.drafts {
        assert!(
            !sets(&tpe).contains(&draft.arm.set),
            "the second tpe batch repeats no arm of the first"
        );
    }
}

// ── the cap and killed configs ──────────────────────────────────────

#[test]
fn the_cap_holds_across_invocations() {
    let sb = Sandbox::new(3);
    let (code, error) = sweep(&["--sweep", "lr=0.01,0.1,0.2,0.3"]);
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("max_generated = 3"), "{error}");
    assert!(sb.arm_files().is_empty(), "a refused sweep writes nothing");

    let one = ["--param", "lr=loguniform(1e-4,1)", "--n", "1"];
    for _ in 0..3 {
        assert_eq!(sweep(&one), (0, String::new()));
    }
    assert_eq!(sb.arm_files(), ["sweep-1", "sweep-2", "sweep-3"]);
    let (code, error) = sweep(&one);
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("max_generated is 3"), "{error}");
    let (code, error) = sweep(&["--param", "lr=loguniform(1e-4,1)", "--n", "2"]);
    assert_eq!(code, 2, "{error}");
    assert_eq!(sb.arm_files().len(), 3);
}

#[test]
fn killed_configs_are_skipped() {
    let sb = Sandbox::new(10);
    assert_eq!(sweep(&["--sweep", "lr=0.01,0.1"]), (0, String::new()));
    let (code, error) = block_on(exp(&[
        "arm", "kill", EXP, "sweep-1", "--reason", "diverges",
    ]));
    assert_eq!(code, 0, "{error}");
    std::fs::remove_file(sb.spec_dir().join("arms/sweep-1.toml")).unwrap();

    let ctx = sb.ctx();
    let req = SweepRequest::new(
        "a better learning rate",
        SweepSource::Axes(vec!["lr=0.01,0.1,0.2".to_string()]),
    )
    .with_from(Some("defaults".to_string()));
    let plan = generate::plan(&registry(), &ctx, &req, T, false).unwrap();
    let made: Vec<&str> = plan.drafts.iter().map(|d| d.arm.name.as_str()).collect();
    assert_eq!(made, ["sweep-3"], "names continue past the killed arm");
    assert_eq!(lr_of(&plan.drafts[0].arm.set), 0.2);
    let skipped: Vec<(&str, &str)> = plan
        .skipped
        .iter()
        .map(|s| (s.reason.as_str(), s.of.as_str()))
        .collect();
    assert_eq!(skipped, [("killed", "sweep-1"), ("duplicate", "sweep-2")]);
    assert_eq!(
        plan.generated_before, 2,
        "a killed generated arm still counts"
    );
}

// ── the family ──────────────────────────────────────────────────────

/// 40 accuracy scores, right on every even item: 0.5.
fn weak() -> Vec<f64> {
    (0..ITEMS)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect()
}

/// Right on all but every tenth item: 0.9.
fn strong() -> Vec<f64> {
    (0..ITEMS)
        .map(|i| if i % 10 == 9 { 0.0 } else { 1.0 })
        .collect()
}

impl Sandbox {
    fn job(&mut self) -> String {
        let n = self.tick() - T;
        format!("20261201-10{n:04}-{n:09}")
    }

    fn start(&mut self, arm: &str, seed: u64, role: TrialRole) -> TrialStarted {
        let (job, at) = (self.job(), self.tick());
        let started = TrialStarted::new(tenant(), EXP, at, trial_id(EXP, arm, seed), role, 1, job);
        self.append(started.clone());
        started
    }

    /// Queue, train and score seed 0 of `arm`, whose config is `config`,
    /// with the items `scores`: its model.
    fn trial(&mut self, arm: &str, config: &str, scores: &[f64]) -> String {
        let at = self.tick();
        self.append(
            TrialQueued::new(tenant(), EXP, at, arm, 0, 0, TrialPurpose::Challenger)
                .with_config_fingerprint(config.to_string())
                .with_suite_hash(Some(suite())),
        );
        let train = self.start(arm, 0, TrialRole::Train);
        let at = self.tick();
        self.append(TrialEnded::new(&train, at, TrialOutcome::Completed));
        let model = sha(&format!("model {arm} {}", train.job_id));

        let text: String = scores
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{{\"id\":\"item-{i:03}\",\"scores\":{{\"accuracy\":{s:?}}}}}\n"))
            .collect();
        let ids: String = (0..scores.len())
            .map(|i| format!("item-{i:03}\n"))
            .collect();
        let digest = sha(&text);
        items_store::store(
            &self.path().join("exp"),
            &tenant(),
            &digest,
            text.as_bytes(),
        )
        .unwrap();
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let metric = MetricScore::measured(mean, scores.len() as u64, Aggregate::Mean).with_items(
            Some(ItemScoresRef::new(digest, scores.len() as u64, sha(&ids))),
        );
        let eval = self.start(arm, 0, TrialRole::Eval);
        let subject = ScoredSubject::Trial {
            arm: arm.to_string(),
            trial_id: trial_id(EXP, arm, 0),
            seed: 0,
            seed_index: 0,
            run_uid: train.job_id.clone(),
            model_id: model.clone(),
            config_fingerprint: config.to_string(),
        };
        let card = Scorecard::new(
            EXP,
            tenant(),
            subject,
            suite(),
            BTreeMap::from([("accuracy".to_string(), metric)]),
            ScoreProvenance::new(&eval.job_id, Vec::new()),
        )
        .with_comparability(BTreeMap::from([(
            EVAL_CODE_KEY.to_string(),
            "code-1".to_string(),
        )]));
        let at = self.tick();
        let id = scorecard::record_at(&self.ledger(), &card, at)
            .unwrap()
            .scorecard_id()
            .to_string();
        let at = self.tick();
        self.append(
            TrialEnded::new(&eval, at, TrialOutcome::Completed).with_scorecard_id(Some(id)),
        );
        model
    }

    /// The experiment declared, and arm `base` (not generated) its champion.
    fn with_champion(&mut self) {
        let metrics = MetricSet::new(vec![
            MetricPolicy::new("accuracy", Direction::Maximize, MetricRole::Target)
                .with_min_effect(0.01),
        ]);
        let spec_sha = sha(&std::fs::read_to_string(self.spec_file()).unwrap());
        let at = self.tick();
        self.append(
            ExperimentDeclared::new(
                tenant(),
                EXP,
                at,
                "toy_train",
                MODEL,
                "command_gpu",
                metrics,
            )
            .with_suite_hash(suite())
            .with_comparability(vec![EVAL_CODE_KEY.to_string()])
            .with_spec_dir(self.spec_dir().display().to_string())
            .with_spec_sha256(spec_sha)
            .with_by("tester".to_string()),
        );
        let base_fp = format!("sha256:{}", sha("config base"));
        self.hand_arm("base", &base_fp);
        let model = self.trial("base", &base_fp, &weak());
        let pins = ChampionPins::new(suite(), &base_fp)
            .with_arm(Some("base".to_string()))
            .with_seed(Some(0));
        let to = ChampionRef::new(&model)
            .with_arm(Some("base".to_string()))
            .with_seed(Some(0));
        let at = self.tick();
        self.append(
            ChampionChanged::new(tenant(), EXP, at, MODEL, ChangeCause::Set, to, 1)
                .with_pins(Some(pins)),
        );
    }

    /// A registered arm no sweep made.
    fn hand_arm(&mut self, arm: &str, config: &str) {
        let resolved = ResolvedArm::new(
            EXP,
            arm,
            "toy_train",
            json!({"config": config}),
            config,
            ParentRef::new("defaults"),
        );
        let at = self.tick();
        self.append(ArmCreated::new(
            tenant(),
            at,
            format!("{arm} is better"),
            Author::new(AuthorKind::User, "tester"),
            resolved,
        ));
    }

    fn verdict(&self, arm: &str) -> ExpVerdict {
        let src = verdict::Sources::new(
            self.ledger().path(),
            self.path().join("registry.db"),
            self.path().join("exp"),
        );
        match verdict::record_if_complete(&src, None, EXP, arm).unwrap() {
            VerdictRecord::Recorded { verdict, .. } => *verdict,
            other => panic!("arm {arm}: {other:?}"),
        }
    }
}

#[test]
fn a_generated_arms_family_is_max_generated_however_it_was_made() {
    let mut sb = Sandbox::new(8);
    sb.with_champion();
    let space = ["--param", "lr=loguniform(1e-4,1)"];
    // One call of two arms, then two calls of one.
    let mut batch = space.to_vec();
    batch.extend(["--n", "2"]);
    assert_eq!(sweep(&batch), (0, String::new()));
    let mut single = space.to_vec();
    single.extend(["--n", "1"]);
    assert_eq!(sweep(&single), (0, String::new()));
    assert_eq!(sweep(&single), (0, String::new()));
    assert_eq!(sb.arm_files(), ["sweep-1", "sweep-2", "sweep-3", "sweep-4"]);
    assert_eq!(sb.load_arm("sweep-1").generator.unwrap().batch_size, 2);
    assert_eq!(sb.load_arm("sweep-4").generator.unwrap().batch_size, 1);

    for arm in ["sweep-1", "sweep-4"] {
        let created = sb.register(arm);
        sb.trial(arm, &created.config_fingerprint, &strong());
        let v = sb.verdict(arm);
        assert_eq!(v.family_size, 8, "{arm}: [arms] max_generated");
    }
    sb.hand_arm("hand", &format!("sha256:{}", sha("config hand")));
    sb.trial("hand", &format!("sha256:{}", sha("config hand")), &strong());
    assert_eq!(sb.verdict("hand").family_size, 1, "an arm no sweep made");
}
