// SPDX-License-Identifier: AGPL-3.0-or-later
//! A semantic graph launched through the BLUT executor from a cookbook, end to
//! end, on the CPU.
//!
//! The toy graph is `ramp -> jitter -> total`: `ramp` and `total` are
//! bit-exact, `jitter` is seeded. A cookbook recipe compiles the graph with
//! `blut-graph-core`, adapts it with `blut_semantic::compile_durable_plan`,
//! binds the recipe's `seed`, and returns the durable plan. The tests run that
//! recipe from the catalog through `ParallelExecutor`, and through the CLI's
//! `blut recipe run`, and check what the seed does to the cache: the same seed
//! is served from the cache, another seed reruns only the seeded step and what
//! is downstream of it.

use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use blut::framework::stage::StageDyn;
use blut::framework::{
    Artifact, Catalog, CompiledPlan, ContentHash, Cookbook, ExecCtx, ParallelExecutor, RecipeError,
    Resource, Stage, StageContext, StageError,
};
use blut::recipes::{RecipeCategory, RecipeDef};
use blut_graph_core::{
    Capability, Determinism, Edge, Effect, FidelityContract, Graph, ImplementationId,
    KernelDescriptor, KernelId, KernelRegistry, Layout, NodeDescriptor, NodeId, NodeInstance,
    NodeTypeRef, Partiality, PolicyContract, PortDescriptor, PortRef, ProofContract,
    ResourceEnvelope, Target,
};
use blut_semantic::{
    DurableStepContract, DurableStepResolver, ResolvedDurableStep, compile_durable_plan,
};
use blut_types::semantics::StageSemantics;

// ── the stages ──────────────────────────────────────────────────────────────

static RAMP_RUNS: AtomicU32 = AtomicU32::new(0);
static JITTER_RUNS: AtomicU32 = AtomicU32::new(0);
static TOTAL_RUNS: AtomicU32 = AtomicU32::new(0);
/// The seed `jitter` saw on each run, in order.
static SEEDS_SEEN: Mutex<Vec<Option<u64>>> = Mutex::new(Vec::new());

fn runs() -> (u32, u32, u32) {
    (
        RAMP_RUNS.load(Ordering::SeqCst),
        JITTER_RUNS.load(Ordering::SeqCst),
        TOTAL_RUNS.load(Ordering::SeqCst),
    )
}

fn reset_runs() {
    RAMP_RUNS.store(0, Ordering::SeqCst);
    JITTER_RUNS.store(0, Ordering::SeqCst);
    TOTAL_RUNS.store(0, Ordering::SeqCst);
    SEEDS_SEEN.lock().unwrap().clear();
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Block {
    values: Vec<i64>,
}

impl Artifact for Block {
    const KIND: &'static str = "semantic-toy.block";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        let bytes: Vec<u8> = self.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        ContentHash::of_bytes(&bytes)
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Sum {
    total: i64,
}

impl Artifact for Sum {
    const KIND: &'static str = "semantic-toy.sum";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.total.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct RampArgs {
    len: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// `() -> Block`: `0, 1, ..., len - 1`. Bit-exact.
struct Ramp;

#[async_trait]
impl Stage for Ramp {
    const NAME: &'static str = "semantic_toy_ramp";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Block;
    type Args = RampArgs;
    async fn run(&self, _: &StageContext, _: (), args: &RampArgs) -> Result<Block, StageError> {
        RAMP_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Block {
            values: (0..i64::from(args.len)).collect(),
        })
    }
}

/// SplitMix64: a fixed, portable PRNG step, so a seed means the same draw on
/// every machine.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `Block -> Block`: adds a seeded offset in `0..1000` to every value. Seeded:
/// its output is a function of its input and `StageContext::seed`.
struct Jitter;

#[async_trait]
impl Stage for Jitter {
    const NAME: &'static str = "semantic_toy_jitter";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = true;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::new(
        blut_types::semantics::Determinism::Seeded,
        blut_types::semantics::Effect::Pure,
        blut_types::semantics::Partiality::Atomic,
    ));
    type Input = Block;
    type Output = Block;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, input: Block, _: &NoArgs) -> Result<Block, StageError> {
        JITTER_RUNS.fetch_add(1, Ordering::SeqCst);
        SEEDS_SEEN.lock().unwrap().push(ctx.seed);
        // A run with no seed bound uses a fixed one, as the contract asks.
        let seed = ctx.seed.unwrap_or(0);
        Ok(Block {
            values: input
                .values
                .iter()
                .enumerate()
                .map(|(i, v)| v + (splitmix64(seed ^ i as u64) % 1000) as i64)
                .collect(),
        })
    }
}

/// `Block -> Sum`. Bit-exact.
struct Total;

#[async_trait]
impl Stage for Total {
    const NAME: &'static str = "semantic_toy_total";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Block;
    type Output = Sum;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, input: Block, _: &NoArgs) -> Result<Sum, StageError> {
        TOTAL_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Sum {
            total: input.values.iter().sum(),
        })
    }
}

// ── the semantic graph ──────────────────────────────────────────────────────

const RAMP: &str = "semantic-toy.ramp";
const JITTER: &str = "semantic-toy.jitter";
const TOTAL: &str = "semantic-toy.total";

fn port(name: &str, semantic_type: &str) -> PortDescriptor {
    PortDescriptor {
        layouts: vec![Layout::Canonical],
        ..PortDescriptor::opaque(name, semantic_type, 1 << 16)
    }
}

fn descriptor(
    type_name: &str,
    input: Option<&str>,
    output: &str,
    determinism: Determinism,
) -> NodeDescriptor {
    NodeDescriptor {
        type_name: type_name.into(),
        version: 1,
        inputs: input.map(|ty| port("in", ty)).into_iter().collect(),
        outputs: vec![port("out", output)],
        capabilities: vec![Capability("semantic-toy".into())],
        targets: vec![Target::BlutDurable],
        resources: ResourceEnvelope::bounded(0, 0, 1),
        determinism,
        config: blut_graph_core::ConfigSchema::default(),
        state: blut_graph_core::StateContract::stateless(),
        subgraph: None,
        proof: ProofContract {
            requires: vec![],
            provides: vec![],
            invalidates: vec![],
        },
        policy: PolicyContract {
            requires: vec![],
            adds: vec![],
        },
        fidelity: FidelityContract {
            minimum_input: 0,
            maximum_loss: 0,
        },
        partiality: Partiality::Atomic,
        failure: blut_graph_core::FailureContract { domains: vec![] },
        effect: Effect::Pure,
        retry_limit: 0,
    }
}

/// The trusted registry: one descriptor and one durable kernel per node type.
fn registry() -> KernelRegistry {
    let nodes = [
        (RAMP, None, "toy.block", Determinism::BitExact),
        (JITTER, Some("toy.block"), "toy.block", Determinism::Seeded),
        (TOTAL, Some("toy.block"), "toy.sum", Determinism::BitExact),
    ];
    let mut registry = KernelRegistry::default();
    for (index, (name, input, output, determinism)) in nodes.into_iter().enumerate() {
        registry
            .register_descriptor(descriptor(name, input, output, determinism))
            .unwrap();
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(index as u32),
                implements: vec![NodeTypeRef {
                    type_name: name.into(),
                    version: 1,
                }],
                implementation_id: ImplementationId([index as u8 + 1; 32]),
                conversion: None,
                target: Target::BlutDurable,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::Canonical],
                resources: ResourceEnvelope::bounded(0, 0, 1),
                determinism,
                lowering: "semantic-toy".into(),
            })
            .unwrap();
    }
    registry
}

fn edge(from: u32, to: u32) -> Edge {
    Edge {
        from: PortRef {
            node: NodeId(from),
            port: "out".into(),
        },
        to: PortRef {
            node: NodeId(to),
            port: "in".into(),
        },
    }
}

fn graph() -> Graph {
    Graph {
        version: 3,
        nodes: [RAMP, JITTER, TOTAL]
            .into_iter()
            .enumerate()
            .map(|(id, descriptor)| NodeInstance {
                id: NodeId(id as u32),
                descriptor: descriptor.into(),
                descriptor_version: 1,
                config: Default::default(),
            })
            .collect(),
        edges: vec![edge(0, 1), edge(1, 2)],
        feedback: vec![],
        invocation_inputs: vec![],
        required_capabilities: vec![Capability("semantic-toy".into())],
        required_proofs: vec![],
        policy: vec![],
        minimum_fidelity: 0,
        session: None,
    }
}

/// Binds each authorized step to the compiled-in stage for its node type.
struct ToyResolver {
    len: u32,
}

impl DurableStepResolver for ToyResolver {
    fn resolve(&self, step: &blut_graph_core::CompiledNode) -> Result<ResolvedDurableStep, String> {
        let type_name = step
            .semantic_types
            .first()
            .map(|ty| ty.type_name.as_str())
            .ok_or("a conversion step has no stage")?;
        let (stage, args): (Arc<dyn StageDyn>, _) = match type_name {
            RAMP => (Arc::new(Ramp), serde_json::json!({ "len": self.len })),
            JITTER => (Arc::new(Jitter), serde_json::json!({})),
            TOTAL => (Arc::new(Total), serde_json::json!({})),
            other => return Err(format!("no stage implements {other}")),
        };
        Ok(ResolvedDurableStep {
            stage,
            args,
            contract: DurableStepContract {
                implementation_id: step.implementation_id,
                effect: step.effect,
                state: step.state.clone(),
                rechecked_policy: vec![],
            },
        })
    }
}

// ── the cookbook ────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct ToyArgs {
    len: u32,
    seed: u64,
}

fn toy_args_schema() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(ToyArgs)).expect("schema serializes")
}

/// The recipe's `compile_fn`: semantic graph in, durable BLUT plan out.
fn compile_toy(args: serde_json::Value) -> Result<CompiledPlan, RecipeError> {
    let parsed: ToyArgs =
        serde_json::from_value(args.clone()).map_err(|error| RecipeError::InvalidArgs {
            field: None,
            message: error.to_string(),
        })?;
    let adapted = compile_durable_plan(
        "semantic_toy",
        args,
        &graph(),
        &registry(),
        &ToyResolver { len: parsed.len },
        Some(parsed.seed),
    )?;
    Ok(adapted.into_parts().1)
}

static TOY: RecipeDef = RecipeDef {
    name: "semantic_toy",
    description: "ramp -> seeded jitter -> total, compiled from a semantic graph",
    backend_id: "semantic-toy",
    category: RecipeCategory::User,
    input_kinds: &[],
    output_kind: Sum::KIND,
    schedule: None,
    args_schema_fn: toy_args_schema,
    compile_fn: compile_toy,
};

struct ToyCookbook;

impl Cookbook for ToyCookbook {
    fn name(&self) -> &'static str {
        "semantic-toy"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static RECIPES: &[&RecipeDef] = &[&TOY];
        RECIPES
    }
}

fn catalog() -> Catalog {
    let mut catalog = Catalog::new();
    catalog.register(Box::new(ToyCookbook));
    catalog
}

// ── the sandbox ─────────────────────────────────────────────────────────────

/// One test at a time: they share the run counters and mutate the process
/// environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for name in blut::schedule::ENVIRONMENT_ALLOWLIST {
            sandbox.set(name, None);
        }
        let paths = [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
        ];
        for (name, rel) in paths {
            sandbox.set(name, Some(root.join(rel).into()));
        }
        for name in ["home", "jobs"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("BLUT_SYSTEMCTL", Some("no-systemctl".into()));
        sandbox.set("BLUT_BOOT_ID", Some("semantic-launch-boot".into()));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox.set("BLUT_KILL_ON_NAN", None);
        reset_runs();
        sandbox
    }

    fn set(&mut self, key: &str, value: Option<std::ffi::OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

// ── the tests ───────────────────────────────────────────────────────────────

/// Compile the catalog's `semantic_toy` for `seed` and run it on `cache`.
async fn run_from_catalog(
    sandbox: &Sandbox,
    cache: &Arc<blut::framework::CacheHandle>,
    seed: u64,
) -> (i64, usize, usize) {
    let def = catalog()
        .find("semantic_toy")
        .expect("the cookbook's recipe");
    let plan = (def.compile_fn)(serde_json::json!({ "len": 8, "seed": seed })).unwrap();
    let job = tempfile::tempdir_in(sandbox.root()).unwrap();
    let mut ctx = ExecCtx::new(job.path().to_path_buf());
    ctx.cache = cache.clone();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    let sum: Sum = result.final_output.unwrap().into_typed().unwrap();
    (sum.total, result.n_cache_hits, result.n_cache_misses)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_semantic_recipe_runs_through_the_executor_and_caches_by_seed() {
    let sandbox = Sandbox::new();
    let cache = ExecCtx::new(sandbox.root().join("first-job")).cache;

    let (first, hits, misses) = run_from_catalog(&sandbox, &cache, 7).await;
    assert_eq!((hits, misses), (0, 3), "a cold cache runs every step");
    assert_eq!(runs(), (1, 1, 1));
    assert!(first > (0..8).sum::<i64>(), "jitter added its offsets");

    let (again, hits, misses) = run_from_catalog(&sandbox, &cache, 7).await;
    assert_eq!((hits, misses), (3, 0), "the same seed is served from cache");
    assert_eq!(again, first);
    assert_eq!(runs(), (1, 1, 1), "nothing reran");

    let (other, hits, misses) = run_from_catalog(&sandbox, &cache, 8).await;
    assert_eq!(
        (hits, misses),
        (1, 2),
        "another seed reruns the seeded step and what is downstream of it"
    );
    assert_ne!(other, first, "the seed reached the stage");
    assert_eq!(runs(), (1, 2, 2), "the bit-exact ramp stayed cached");
    assert_eq!(*SEEDS_SEEN.lock().unwrap(), vec![Some(7), Some(8)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn blut_recipe_run_launches_a_semantic_recipe() {
    let _sandbox = Sandbox::new();
    let launch = |seed: u64| {
        let args = serde_json::json!({ "len": 8, "seed": seed }).to_string();
        async move {
            blut::cli::run_from(
                catalog(),
                [
                    "blut",
                    "recipe",
                    "run",
                    "semantic_toy",
                    "--args",
                    &args,
                    "--shared-cache",
                ],
            )
            .await
        }
    };

    launch(7).await.expect("recipe run, seed 7");
    assert_eq!(runs(), (1, 1, 1));
    launch(7).await.expect("recipe run, seed 7 again");
    assert_eq!(runs(), (1, 1, 1), "the second launch is served from cache");
    launch(8).await.expect("recipe run, seed 8");
    assert_eq!(runs(), (1, 2, 2), "a new seed reruns jitter and total");
    assert_eq!(*SEEDS_SEEN.lock().unwrap(), vec![Some(7), Some(8)]);
}
