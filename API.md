# BLUT — API reference

The authoritative, always-current reference is rustdoc:

```bash
cargo doc --no-deps --open
```

This file is a curated map of the load-bearing public surface — what to reach
for and where it lives. Crate root: `blut` (`src/lib.rs`). `blut` is a
**library**; it ships no binary and no domain code.

## What BLUT owns

A domain-agnostic ML-training orchestrator: a compile-time typed DAG (stages →
recipes → plans), a content-addressed cache, never-OOM systemd-cgroup
containment + admission, the `status.jsonl` observability stream, an HPO loop, a
lineage index, and the CLI that drives all of it. It ships **zero** concrete
stages, recipes, backends, or Python — those live in downstream *cookbook*
crates that depend on `blut`.

## The abstraction model

`Stage ▸ Recipe / Plan ▸ Cookbook ▸ BLUT`, mapped to the code (every term is
defined in docs/GLOSSARY.md):

| Layer | What it is | Code |
|---|---|---|
| **Stage** | one unit of work: typed `Input → Output`, cached by content | `framework::Stage` |
| **Plan** | a DAG of stages with their arguments; typed in Rust, or a PlanSpec file | `framework::{Plan, CompiledPlan, PlanSpec}` |
| **Recipe** | a named, argument-driven builder of one plan, listed under a category (`Course`) | `recipes::Recipe` + `register_recipe!` → `RecipeDef`; `recipes::Course` (`RecipeCategory` alias) |
| **Cookbook** | a domain pack (stages, recipes, artifact kinds, optional suites and TUI), loaded into BLUT's catalog | `framework::Cookbook` + `framework::Catalog`; `blut-cookbook.toml` (docs/COOKBOOK_FORMAT.md) |
| **BLUT** | the engine: loads cookbooks, runs a recipe's or any plan as a job over the cache | `cli::run(Catalog)` |

`Course` and `Ingredient` are the names of two public types from an older
taxonomy, not layers: `recipes::Course` is a recipe's category in `recipe list`
and the TUI, and `framework::Ingredient` is one stage row of
`Catalog::ingredient_palette()`.

`use blut::prelude::*;` imports the preview surface below in one line.

See `examples/first_cookbook.rs` for one of each, runnable.

A cookbook's optional `CookbookTui` is discovery/lifecycle glue, not a widget
framework. It may launch any normal Ratatui application or sidecar binary with
its own event loop, layout, component model, and dependency choices. The generic
BLUT cockpit is only a fallback; cookbook authors do not rewrite bespoke TUIs in
BLUT-owned widgets.

## Framework (`framework/`) — the engine

| Item | Role |
|---|---|
| `framework::stage::{Stage, StageContext, StageExecutionBoundary, StageError, StageEvent}` | a typed `Input → Output` unit of work + its run context |
| `framework::stage::StagePlacement`, `Stage::placement` | whether an invocation may run on another machine (`LocalOnly` by default, or `remote(DataClassification)`); the only thing that sends a stage to a peer |
| `framework::compat::Compatible<B>` | compile-time gate: a stage may only join a `Plan<_, B>` it is `Compatible` with |
| `framework::artifact::{Artifact, ArtifactMetadata, ContentHash}` | typed handle to on-disk bytes, content-hashed |
| `framework::plan::{Plan, CompiledPlan, NodeId, PlanError}` | the typed DAG builder (`.start().then().finish().into_compiled()`) |
| `framework::executor::{ExecCtx, SequentialExecutor, ParallelExecutor, PlanResult, execute_plan}` | run a `CompiledPlan` with per-`Resource` + memory-admission semaphores |
| `framework::async_io::{TrainingIoCandidate, TrainingIoHints, TrainingIoProfile, IoMode}` | checked, execution-only retained-I/O admission selected once before execution |
| `framework::cache::{CacheHandle, CacheHit, lru_prune}` | `(stage, schema, input_hash, args_hash, code identity)` → output |
| `framework::code_identity::{BuildIdentity, CodeIdentity, install, current}`, `cookbook_identity!` | the engine and cookbook builds every cache key folds |
| `framework::stage_checkpoint::{CheckpointSlot, collect_slots, …}` | mid-stage checkpoint slots (CONTRACT.md §8) and their collection |
| `framework::resource::Resource` | `Gpu \| Cpu \| Network \| Disk` capacity declarations |
| `framework::retry::{RetryPolicy, Backoff, RetryOn, StageTimeout, RetryHook}` | per-stage retry / timeout / backoff |
| `framework::status::{StatusHub, StageEvent, make_broadcast, spawn_status_writer, spawn_status_writer_checked}` | the `status.jsonl` event stream; the checked writer surfaces flush failures |
| `framework::cookbook::{Cookbook, Catalog, StageDescriptor, ArtifactDescriptor}` | the domain-pack seam |
| `framework::cookbook::{ResolvedStage, ResolvedRecipe, NameError, CatalogError}` | name resolution and catalog validation (below) |
| `framework::cookbook::{KindTable, KindRow, KindFinding}` | the artifact-kind check (below) |
| `framework::graph::{PlanGraph, GraphSnapshot, NodeStatus, graph_snapshot}` | DAG inspection |

### Cache identity

A stage's cache key is `(stage name, SCHEMA, input content, canonical args,
code identity, optional code_fingerprint, optional partition)`. The code
identity is the engine build (name, version, git commit, digest of uncommitted
changes) plus the build of every cookbook the binary registered, so a cookbook
change re-runs its stages even when no `SCHEMA` moved. A cookbook supplies its
build from `Cookbook::identity`:

```rust
fn identity(&self) -> Option<blut::framework::code_identity::BuildIdentity> {
    Some(blut::cookbook_identity!())
}
```

`cookbook_identity!` reads the cookbook crate's `CARGO_PKG_NAME` and
`CARGO_PKG_VERSION` and two variables its `build.rs` sets with
`cargo:rustc-env`:

| Variable | Value |
|---|---|
| `BLUT_COOKBOOK_COMMIT` | the last git commit that touched the cookbook's source; empty without git |
| `BLUT_COOKBOOK_DIRTY` | a digest of the uncommitted changes (tracked diff and untracked files) in that source; empty when clean |

Without git (a crates.io build) the identity is the name and version. A build
from a dirty tree keys differently from the clean build and from every other
dirty state, and the same as a rebuild of the same changes. The standard
cookbooks' `build.rs` shows the whole recipe. The identity is per binary:
every stage key folds every registered cookbook, so a change to any of them
re-runs every stage of that binary. `cli::run` installs the identity before
it computes any key and warns about a registered cookbook that supplies none;
a program that executes plans without `cli::run` keys on the engine alone
unless it calls `code_identity::install` first. Checkpoint slots are keyed by
the cache key, so they follow.

`StageExecutionBoundary` is fail-closed optimizer metadata. Its default is
`Opaque`, so an existing or third-party cookbook stage continues to run as an
ordinary executor task but is never silently folded into another stage's
admission/lifecycle boundary. A stage that performs all work in the current
process may explicitly declare `Stage::EXECUTION_BOUNDARY = InProcess`; a stage
that owns a child process should declare `Subprocess`. Internal fusion requires
`InProcess` in addition to the existing determinism, advisory, resource, and
typed-handoff checks. The engine never infers this property from a stage name,
arguments, or a cookbook's UI implementation.

Stages may declare async-I/O candidates through
`Stage::training_io_candidates(args, hints)` and an exact synchronous envelope
through `Stage::training_io_sync_base_bytes(args, hints)`. Parallel execution
runs the built-in DAG optimizer first, then calls each surviving stage's
candidate method exactly once and stores the selected `TrainingIoProfile` on
that node's `StageContext::training_io_profile`. The profile is execution-only:
it does not enter args, schemas, cache keys, logical hashes, or artifacts.
Direct framework callers without an explicit local selection-budget snapshot,
and callers using an unsupported remote launcher, receive the declared Inline
tail with a distinct downgrade reason.

Bounded `map_output` overlap is a separate, fully opt-in ADR 0102 lane. A
cookbook enables it by doing all of the following:

1. Construct the optimizer with
   `DagOptimizer { pipeline_parallelism: true, ..DagOptimizer::new() }`.
2. Give the list producer a `TrainingIoCandidate` whose `pipeline` is
   `IoMode::Bounded { capacity, max_item_bytes }`, followed by an explicit
   Inline candidate. The three effective environment keys are
   `BLUT_IO_PIPELINE_MODE`, `BLUT_IO_PIPELINE_CAPACITY`, and
   `BLUT_IO_PIPELINE_MAX_ITEM_BYTES`.
3. Certify the deterministic, non-advisory, in-process producer with
   `Stage::PIPELINE_OUTPUT_SAFE = true`; return an ordered
   `PipelineManifest::new(element_hashes)`; and call
   `StageContext::emit_pipeline_item(index, &item)` as items become final.
4. Certify the one-node, no-retry map consumer independently with
   `Stage::PIPELINE_INPUT_SAFE = true` and
   `StageExecutionBoundary::InProcess`.
5. On the emitted element artifact, opt into the engine's bounded standard
   bincode wire with `Artifact::PIPELINE_STANDARD_ENCODING = true` and make
   `pipeline_storage_is_stable` reject every producer-attempt-local backing
   path. Composite artifacts must inspect all of their backing storage.

The queue capacity covers queued plus running items, and the byte cap covers
the complete erased item envelope. The same cap bounds each engine-private
serialized input and prepared child output/status record; an oversized private
record declines overlap and reruns that child through ordinary fan-out. The
executor revalidates kind, content hash, manifest cardinality, and the
producer's authoritative `ListOf` before making any child result canonical. A
warm cache entry, unsupported launcher, resource pressure, failed certificate,
invalid manifest, cancellation, or private-spill corruption declines or
discards overlap and retains ordinary fan-out semantics; an undeletable private
spill is an integrity failure and remains fatal.
The v1 lane is local-only, CPU/in-process, one expansion and one sequential
private consumer; it does not add a `PlanSpec` field or a BLUT-owned TUI API.

A declaring cache miss emits lossless `StageEvent::StageIoConfigured` before
its canonical `StageBegin`; selected speculative work replays the same order.
`StageContext` and `StageEvent` are non-exhaustive so additive execution fields
and lifecycle records do not force source changes in cookbook implementations.
The original `spawn_status_writer` signature remains available; executor code
uses `spawn_status_writer_checked` so persistence failure is part of the plan
result, including when it must be aggregated with an existing stage failure.

### Stage and recipe names (#174)

A stage or recipe is named by its short name or by `<cookbook>.<name>`.
`Catalog::resolve_stage(name)` and `Catalog::resolve_recipe(name)` collect
every entry whose short name or qualified ID equals `name`: one resolves, more
than one is `NameError::Ambiguous { name, candidates }` (qualified IDs, sorted),
none is `NameError::Unknown`. A short name that contains a dot keeps working
while it is unique. `find`, `find_erased_stage` and `default_args` keep their
signatures, delegate to this, and return `None` for an ambiguous name; they
never pick one. `ResolvedStage` is `#[non_exhaustive]`: match it with a
wildcard arm.

`ResolvedStage::instantiate` (or `Catalog::instantiate_stage(name)`) builds
the stage. A stage whose short name another registered cookbook shares is
wrapped so its cache extras carry `cookbook = <name>`: `a.verify` and
`b.verify` with equal args and input never share a cache entry. A unique short
name is not wrapped, so its cache key does not change and `a.only` hits the
entry `only` wrote. Rust recipes that build a typed stage directly do not
resolve by name and get no wrapper; such a recipe must not rely on a short
name another cookbook shares.

Remote dispatch (p2p, mesh, cloud, ssh) names a stage by its short name, so
`Catalog::instantiate_remote_stage` refuses a shared short name before
sending, naming the candidates, and a worker that finds the name ambiguous
refuses it too.

`Catalog::validate()` refuses two cookbooks of one name, a cookbook that
registers a stage or a recipe twice, and a cookbook name that is empty or
contains `.`; the `CatalogError` names both sides. `cli::run` and
`cli::run_from` call it once before dispatch and exit with the usage code (2).

`Catalog::ingredient_palette()` lists every stage, each `Ingredient` with its
`cookbook`; `Catalog::stage_id` and `Catalog::recipe_id` give the short name,
or the qualified ID where the short name is shared. The console builder,
`blut catalog export` and `blut recipe list` use them, so an export with no
shared name is unchanged. `.toml` recipes, `PlanSpec` nodes and `blut recipe
show|run <cookbook>.<recipe>` accept qualified IDs.

### Artifact kinds (#175)

`Cookbook::artifacts()` declares the kinds a cookbook OWNS. A producer exports
its artifact types (or a `pub const` of each kind), and a consumer names a kind
as `<T as Artifact>::KIND` or that constant, never a retyped string literal.
`Cookbook::graph_inputs()` (default empty) lists the kinds its stages accept
from outside any registered producer: files on disk, uploads. Both are
defaulted, so a cookbook that declares nothing keeps working.

`Catalog::validate()` also refuses two cookbooks that declare the same kind
in `artifacts()` (`CatalogError::DuplicateKind`, naming both).

`Catalog::check_kinds()` returns a `KindFinding` for every kind a registered
stage consumes without a source. A kind has a source when a registered stage
produces it (its output kind, or its element kind for a `list`), a cookbook
lists it in `graph_inputs()`, or it needs no producer under the graph
compilers' own rules: `()`, `any_upstream`, or a fan-in `tuple<k>`. A finding
names the cookbook, the stage and the kind, and a registered kind within two
edits as `suggestion`. The check runs over a `KindTable` of `KindRow`s
(`Catalog::kind_table()`), so a caller can add rows (manifest nodes, whose
inputs are also graph inputs) before `KindTable::check()`.

Naming rule for new kinds: `<cookbook>.<kind>`; the engine's own new kinds
use `blut.` or `node.`. Existing kinds are never renamed (a kind is part of
cache identity). `check_kinds` adds a note (`KindFinding::is_note()`, never a
failure) for a declared kind whose prefix is another registered cookbook's
name.

`blut catalog check [--json]` runs `validate` and `check_kinds` and exits 1
on any finding that is not a note: run it in a cookbook's own CI. A normal
run does not check kinds, so it never fails on a finding. A plan-compile kind
break whose expected kind has no source and is close to a registered one says
`did you mean '<kind>'?`: a `.toml` recipe in its message, a `PlanSpec` as
`PlanError::KindBreakSuggestion` wrapping the `KindBreak`
(`Catalog::suggest_for_kind_break`).

### The 0.4 rename: registry → catalog

`framework::Catalog` (the cookbooks a binary loads, and the stages and recipes
they offer) was `framework::Registry` until 0.4, and `blut catalog
export|check` was `blut registry export|check`. The model registry
(`model_registry`, `blut model`) and the dataset registry keep their names. Until 0.5 the old names stay:
`framework::Registry`, `framework::cookbook::RegistryError` and
`cli::check_registry` are `#[deprecated]` aliases of `Catalog`, `CatalogError`
and `cli::check_catalog`. The CLI spelling `blut registry export|check` is
refused with exit 2, naming `blut catalog`; blut-sdk runs `blut catalog
export` and reads only its stdout. The export's JSON (`manifest_version` 1) and `catalog check
--json`'s fields, including `registry_error`, are unchanged.

## Recipes (`recipes/`) — the named catalog

| Item | Role |
|---|---|
| `recipes::recipe::{Recipe, RecipeDef, Course}` | the per-recipe contract: typed `Args`/`Backend`/`Input`/`Output` + a compile fn |
| `register_recipe!` | macro — emits a `pub static DEF: RecipeDef` from a `Recipe` impl |
| `recipes::{find, by_category, args_template}` | lookup, menu grouping, schema-driven args prefill |

A `RecipeDef` carries `name`, `description`, `backend_id`, `category`,
`input_kinds`, `output_kind`, an args JSON-schema fn, and a compile fn that
parses args → a backend-erased `CompiledPlan`.

## Built-in checks (`checks/`, ADR 0091)

Every catalog gets two passthrough guard stages: `check_jsonl` (row-count
bounds, and optionally a per-row schema and required fields) and `assert` (a
literal scalar predicate). Both take and return
`checks::JsonlArtifact`, kind `checks.jsonl`, and edges kind-check by exact
kind, so a check cannot follow a stage that emits a cookbook's own JSONL kind
(the standard cookbook's `dataset.jsonl`, for example). Emit `JsonlArtifact`
from the producing stage, or add an adapter stage whose `run` returns
`JsonlArtifact::from_file(&input.path)`; the module docs carry a compiled
example. `assert` compares the `actual` value in its args; the engine does not
feed a stage's emitted metrics into it.

`check_jsonl` args (`checks::CheckJsonlLinesArgs`, the args of the registered
stage `checks::CheckJsonlLines`), all optional:

| Arg | Meaning |
|---|---|
| `min_rows`, `max_rows` | inclusive bounds on the count of non-blank lines |
| `schema` | field name → rule: a type name (`string`, `number`, `integer`, `boolean`, `object`, `array`, `null`) or `{"type", "nullable", "optional"}` (`checks::{FieldSpec, FieldType}`); set, even to `{}`, every row must be a JSON object |
| `required_fields` | keys every row must carry, non-null unless `schema` allows null for that field |
| `max_reported` | rows each breach code names in its message (default 10, at most 1000; every breaching row is counted) |
| `on_breach` | `block` (default, fail-closed) or `warn` (record and pass through) |

A breach names the 1-based physical line and the field, never row contents.
Codes: `DATA_QUALITY_MIN_ROWS`, `DATA_QUALITY_MAX_ROWS`,
`DATA_QUALITY_INVALID_JSON` (not JSON, or not UTF-8),
`DATA_QUALITY_MISSING_FIELD` (absent, or null where null is not allowed),
`DATA_QUALITY_SCHEMA` (not an object, or a wrong type); `blut catalog errors`
shows them and `blut results --checks <job>` lists each breach. Without
`schema` and `required_fields` no line is parsed, so row-count-only args
behave as they always have. Bad line-check args (an unknown type, an empty or
repeated field name, an unknown rule key) are refused when the plan is built.
The `checks` module docs give the full rules. `checks::CheckJsonl` and
`checks::CheckJsonlArgs` remain as the published row-count form for Rust
callers. ADR 0091's `check_tensor_stats` is not shipped: the engine has no
tensor artifact type for it to check.

## Declared recipes: `.toml` / `.json` / `.star` (ADR 0078)

Beyond compiled `RecipeDef`s, `blut recipe declare <file>` compiles a recipe
authored as data, dispatching by extension. All three resolve stage **names**
against the registered cookbooks (no dynamic code loading) and are fully
kind-checked before anything runs.

| Extension | Shape | Notes |
|---|---|---|
| `.toml` | a linear chain of `{stage, args}` | the original declarative path (`DeclarativeRecipe`) |
| `.json` | a `PlanSpec` (arbitrary DAG + map fan-outs) | the engine-native IR — also the Python-SDK door |
| `.star` | a Starlark script | evaluated OUT OF PROCESS by the `blut-dsl` binary |

**`PlanSpec` (v1)** —
`framework::plan_spec::{PlanSpec, SpecNode, MapSpec, ConditionGateSpec}`, the
stable, versioned wire IR. Evolve additive-only (`#[serde(default)]`); bump
`version` only on a breaking change.

```json
{
  "name": "demo",
  "nodes": [ {"stage": "prepare_data", "args": {"corpus": "tuh"}},
             {"stage": "train_model",  "args": {"tier": 5}} ],
  "edges": [ [0, 1] ],
  "expansions": [
    { "parent": 0,
      "template": {"name": "t", "nodes": [{"stage": "eval_shard"}], "edges": [], "expansions": []},
      "label": "shard" }
  ],
  "version": 1
}
```

- `edges` are `[producer, consumer]` index pairs; **edge order into a node is
  the tuple-element order** a merge consumes (`tuple<N>` input).
- `expansions` are typed runtime fan-outs (`map_output`): when `nodes[parent]`
  completes with a `ListOf<E>` output, the engine runs `template` once per
  element, seeding its single root with the element. The template's root must
  take `E` (kind-checked at compile); nested maps are rejected in v1.
- `condition_gates` are boolean control relations, separate from typed data
  edges. The selector must produce `BranchDecision`; the target keeps its
  ordinary data inputs and cache key, but runs only when the decision equals
  `when`. V1 accepts one exclusive, non-reconvergent gate and rejects composing
  it with `map_output` rather than guessing at phi/select semantics:

  ```json
  {
    "name": "guarded-eval",
    "nodes": [
      {"stage": "choose_eval"},
      {"stage": "prepare_eval"},
      {"stage": "run_eval"}
    ],
    "edges": [[1, 2]],
    "condition_gates": [{"condition": 0, "target": 2, "when": true}],
    "version": 1
  }
  ```

  An unselected target and its exclusive descendants do not run or populate
  cache/lineage; status views report them as `not_selected`.
- `SpecNode.pure` is default-false scheduling metadata for the separate
  default-off speculation pass. It is only an author request: compilation also
  requires the registered stage to declare both deterministic output and
  `Stage::SPECULATION_SAFE = true`. A certified stage keeps all writes and
  backing files under `StageContext::stage_dir`, cooperates with cancellation,
  and leaves scratch ownership/permissions removable by the engine. `pure` and
  condition relations do not enter node cache keys.
- ADR 0102 approves additional default-off optimizer flags during the alpha
  preview. Each added public field is source-breaking for exhaustive struct
  literals; construct with
  `DagOptimizer { speculative_execution: true, ..DagOptimizer::new() }` so the
  documented migration also tolerates later preview passes.
- `PlanSpec::compile(&Catalog) -> CompiledPlan`; `provenance_fingerprint`
  hashes `(source, args, spec)` for lineage.

**`.star` contract** (evaluated by `blut-dsl`, hermetic — no `load()`/IO/clock/
randomness, so a script's plan is a pure function of `(source, args)`):

```python
def build(args):                       # required entry point
    root = add("prepare_data", {"corpus": args["corpus"]})   # -> handle (int)
    heads = []
    for t in args["tiers"]:            # compile-time fan-out: a plain loop
        heads.append(add("train", {"tier": t}, after=root))
    merged = add("compare", after=heads)                     # list after = merge
    def per_shard():                   # a map template (its first add = the root)
        add("eval_item")               # consumes the list element at runtime
    map_output(root_producing_a_list, per_shard, label="shard")
```

`add(stage, args=None, *, after=None) -> int` and
`map_output(parent, body, *, label=None)` are the whole surface; handles are
plain ints. The `blut-dsl` binary emits the resulting `PlanSpec` JSON on
stdout, which the engine consumes via the `.json` path. (Starlark is kept
out-of-process because it forces `serde_json/arbitrary_precision`, which would
break the engine's internally-tagged enums — see ADR 0078.)

## Config (`config/`) — Hydra compose, sweeps, launchers

Native, in-tree **Hydra-style config compose** (`config::hydra` —
`ConfigLoader` / `ConfigValue` / `expand_simple_sweeps`): YAML config dirs, a
`defaults:` list with `@package` + group selection, the `key=val` / `+add` /
`~del` override grammar, and choice/range sweep expansion. `config::compose`
freezes a composed tree to JSON + a content fingerprint; `config::sweep` expands
+ fingerprints each combo. The `Launcher` trait (`LocalSystemd` now; `Slurm` /
`RayJobSubmit` are present but deferred) builds the OS command, optionally inside
a resource-capped systemd unit. `LaunchTarget::P2P` and `LaunchTarget::Cloud`
have no `Launcher`: stages reach peers or the cloud queue only through an
`ExecutionAdapter` installed with `ExecCtx::with_execution_adapter` (feature
`p2p`), and the executor refuses either target without one. `recipe run` and
`recipe declare --run` install the mesh adapter for `--launcher p2p` (below);
`recipe run`, `recipe declare --run` and `plan resume` install the cloud
adapter (see [Cloud dispatch](#cloud-dispatch)). `hpo`, `study` and `partition`
refuse both launchers, and `plan resume` refuses `--launcher p2p`.

### Mesh dispatch (`p2p::mesh_exec`, feature `p2p`)

`recipe run <name> --launcher p2p --p2p-seed <addr@pubkey>` joins the `p2p
node` mesh with this machine's identity (`<data_dir>/p2p/identity.key`, or
`--p2p-key`), lets gossip find the rest, and installs
`MeshExecutionAdapter` on the plan. Which stages leave is the stage's own
declaration, `Stage::placement(&args)`; the executor asks
`DispatchPolicy::remote_class`, whose default returns that declaration's data
class, or `None` for a local-only stage or restricted data. A stage that does
not leave runs on the submitting machine in the same plan, and the decision is
logged. A stage that leaves goes to a connected peer that answers on the stage
plane, runs the same `CodeIdentity`, accepts work from the submitter
(`p2p node --coordinator-pubkey`), holds the trust its data class needs under
the `DispatchMatrix` (`blut p2p peers trust`), and has the declared cores and
memory; among those the fewest in flight, then the least used. A stage that
needs a GPU is not placed: workers have no GPU admission yet. If none
appears within `--p2p-peer-wait` seconds (default 60) the attempt fails as
`EXECUTION_UNAVAILABLE` and, under `--launcher p2p`, so does the run: an
eligible stage is never run on the submitting machine instead. Inputs and
outputs move over the object plane (`MeshObjects`), granted per peer and
verified chunk by chunk and as a whole; the executor restores and re-verifies
the output before anything downstream reads it.

`MeshStageWorker` is the worker side, attached with
`MeshNode::set_stage_worker` (`blut p2p node` does this). It refuses a
submitter it was not told to accept, a dispatch whose signature does not
verify, a submitter whose code identity digest differs from its own, an
unknown stage, a stage its own build declares local-only, and work beyond its
slots (`--max-tasks`) or memory admission. It runs the stage with a
local-placement `StageContext`, so processes a stage starts are contained as on
the submitting machine. The submitter keeps the stage's stream open while it
runs; a cancel message, a closed connection, or the QUIC idle timeout on a
silent one cancels the stage on the worker. `blut cancel <job>` reaches it
that way.

The submitter's queue class travels with the stage (0.4, PARTICIPATION.md
P9): `ExecutionRequest.queue_class` and `TaskManifest.queue_class`
(`Option<QueueClass>`, absent on the wire when `None`). The executor sets it
to the job's `--class`. In the manifest it is signed: appended to
`sign_payload` as `[0xC1, rank]` only when present, so a manifest without it
signs and verifies exactly as before. The worker admits and runs the stage
in the less privileged of that class and its own ceiling: its own class
(`with_queue_class`, default `batch`), and never `interactive`, which a
worker configured `interactive` runs as `ci` (PARTICIPATION.md P4). A
remote `interactive`, or any class above the worker's, is downgraded to the
ceiling, not refused; a class at or below it is honoured; a submitter that
predates the field gets the ceiling. The class orders and weights work
inside the worker host's own caps; it cannot raise them.

Cluster membership (0.4 participation, P9; `blut cluster join`, `blut cluster leave` and
`blut cluster` are hidden until the release, feature `p2p`, module
`blut::p2p::cluster`):

- `blut cluster join ADDR@PUBKEY [--listen HOST:PORT] [--key FILE]
  [--calibrate-runs N] [--timeout-secs N] [--run]`. `ADDR@PUBKEY` names one
  node of the cluster: its address and the `pubkey` line of `blut p2p keys
  show` there (128 hex, or the 64-hex Ed25519 half). The key pins the node's
  TLS identity; the token holds no secret. Join creates this machine's
  identity key if missing, dials the seed with a separate client key
  (`<data_dir>/p2p/cluster-client.key`, so a query never takes over the
  connection this machine's worker holds), reads its advert, gives it
  `registered` trust in the peer registry (never lowering a higher one),
  calibrates this node's speed if it has none (`blut node calibrate`), and
  writes `<data_dir>/p2p/cluster.json` (`blut.cluster/v1`: the seed, its
  peer id and node, this node and its Ed25519 key (`pubkey`, optional), the
  listen address, the join time, and what join changed in the registry).
  When the seed withholds its advert, join prints the `blut p2p peers trust
  <client pubkey line> registered` command its owner runs to let this
  machine see it. It refuses a second cluster while a member
  and a token naming this machine's own key. It prints the worker command,
  `blut p2p node --cluster --listen …`, and a user unit to install by hand;
  it installs and enables nothing. `--run` runs that worker in the
  foreground instead.
- `blut p2p node --cluster` (hidden flag) adds the recorded seed to
  `--seed` and accepts stages from it unless `--coordinator-pubkey` names a
  submitter.
- `blut cluster leave` undoes exactly what join recorded: it removes the seed if
  join added it, or puts back the trust join raised (a trust changed since is
  left alone), then removes the membership and the client key. It keeps the
  identity key, and a running worker keeps running until stopped. Leaving
  when not a member prints so and succeeds.
- Every `p2p node` answers `MeshFrame::AdvertRequest` with
  `MeshFrame::Advert(NodeAdvert)` (additive frames; the mesh protocol version
  is unchanged): `node` (the PT-EST identity), `peer_id`, `pubkey`, `host`,
  `code`, `worker` (whether it accepts a submitter), `capacity {cpus,
  ram_bytes, gpus, max_tasks}`, `profiles` (`present` and `away` with
  `[presence]`), `profile` (the one in force), `speed`, `load {load1,
  ram_available_bytes, tasks_running}`, and `peers` (the connected peers it
  can name an address and key for). Every field has a default, so a newer
  node's advert reads. An advert describes the node and grants nothing.
  Only a member sees it: a peer the node's registry trusts at
  `node::ADVERT_TRUST` (`registered`, the trust `blut cluster join` gives a seed) or
  more, or this machine's own cluster client (`AdvertSource::is_local_client`;
  `LocalAdvert::with_client_key`). Anyone else, an `anonymous` peer that is
  only connected included, gets `NodeAdvert::withheld`: `peer_id`, `pubkey`
  and `withheld: true` (absent on the wire when false), every other field
  empty.
  `MeshNode::set_advert_source(Arc<dyn AdvertSource>)` and
  `MeshNode::request_advert(&conn)` are the library surface;
  `cluster::LocalAdvert` is the source `p2p node` installs.
- `blut cluster status [--json] [--timeout-secs N]` asks the seed, then
  every peer it names, and this machine's own worker (its recorded listen
  address and key), for its advert, and prints one row per node: peer,
  node, host, profile, speed, load, CPUs, free RAM, running and maximum
  tasks, and its role (`seed`, `this machine`, `no stages`, `details
  withheld` when the node does not trust this machine's cluster client, or
  `unreachable` with why). Then it prints the token another machine joins
  with. `--json` prints `{"schema": "blut.cluster-status/v1", "seed",
  "join"?, "nodes": [{peer_id, addr?, seed, local, advert?, error?}],
  "key_conflicts"?: [{node, bound, claimed, pubkey?, reason, first_seen,
  last_seen, accept}]}` (`accept` is `null` for an informational refusal).
  It fails when the seed does not answer or this machine is in no cluster.
  Under the table it lists each new key refused for a node known here (no
  valid rotation statement); for a refused chain that the node's own key
  signed (`rotation::signed_by_bound`), presented by a key the registry
  holds at `registered` or more (`rotation::OFFER_TRUST`), it says to run
  `blut p2p keys show` on that machine itself and gives the command that
  accepts it by hand, `blut
  p2p peers rotate <old> <new pubkey line> --fingerprint <fingerprint read
  on that machine>` (`rotation::FINGERPRINT_PLACEHOLDER`). The fingerprint
  itself is never printed, in text or JSON. Every string a node supplied is
  escaped (`p2p::peer_text::escape`).
- Key rotation (PARTICIPATION.md P11): `blut p2p keys rotate [--key F]
  [--json]` replaces the key and appends a statement signed by the old key
  to the chain beside it (`<key>.rotations.json`, `p2p::rotation`).
  `MeshNode::set_key_rotations(chain)` presents it to each peer on connect;
  `MeshNode::set_node_bindings(Arc<dyn NodeBindings>)` names the bindings an
  accepted rotation moves (`HistoryBindings` in production). The one check
  for a node identity seen with a key is `rotation::check_key(&registry,
  &bindings, node, peer)` or `MeshNode::check_node_key(node, peer).await`:
  `Unbound`, `Current`, `Retired { successor, seq }` or `Conflict { bound }`.
  `rotation::apply(&mut registry, plan, now)` is all or nothing and returns
  `Err(Superseded)` rather than replace another rotation's retirement;
  `rotation::accept_by_hand(&mut registry, &old, new, fingerprint, bindings,
  now)` needs the new key's `PeerInfo::fingerprint()`, and refuses a `new`
  whose X25519 key differs from the registry's entry for the same key. A
  key's fingerprint is `peer::key_fingerprint(ed25519, x25519)`: 64 hex,
  blake3 over `peer::KEY_FINGERPRINT_DOMAIN` (`blut-key-fingerprint-v1\n`),
  the Ed25519 key and the X25519 key, also `KeyPair::fingerprint()` and
  `KeyRotation::new_fingerprint()`; it is not the peer id. A refusal is a
  `KeyConflict`: `KeyConflict::assess(&registry, node, bound, claimed,
  reason, &chain)` offers it (`pubkey` from the registry, `accept_command()`
  with the fingerprint left as `FINGERPRINT_PLACEHOLDER`) only at
  `OFFER_TRUST` or more, and only when `rotation::signed_by_bound(&registry,
  &chain, claimed, bound)`: the chain verifies, ends at `claimed`, and one
  of its statements is signed by `bound` or by a key retired here into it.
  `KeyConflict::new` (a key that brought no statement, such as an advert) is
  informational. `rotation::read_conflicts(&path, &registry)` reads the
  records back through `KeyConflict::as_now(&registry)`: one stays offered
  only while the registry holds its key at `OFFER_TRUST` or more with the
  recorded line, and reads back informational once the key was lowered,
  removed or re-registered with another line. `PeerInfo::pubkey_line()` is
  a key's `pubkey` line.
- Peer text (`p2p::peer_text`): `valid_node_name` / `check_node_name` (1 to
  64 of `A-Z a-z 0-9 - _ .`), `check_free_text(text, max)` (no control or
  text-direction character, at most `max` bytes; `MAX_FREE_TEXT` is 256),
  `is_unsafe(char)` and `escape(text) -> Cow<str>` (`\u{..}` for each unsafe
  character; idempotent). `KeyRotation::verify` and the handshake
  (`PeerCapabilities::check_text`) use them; print and log peer strings
  through `escape`.

Outcomes count in the submitter's peer registry (`MeshNode::record_peer_outcome`:
completed and failed tasks, local reputation), which is saved off the async
path. Library callers build the same thing from a `MeshNode`, its
`MeshObjects`, a `KeyPair` and a `DispatchPolicy`:
`MeshExecutionAdapter::new(..).with_peer_wait(..)`, then
`ExecCtx::with_launch_target(LaunchTarget::P2P).with_execution_adapter(..)`.

`config::tenants::TenantQuotaPolicy` loads `$BLUT_TENANTS_CONFIG` or
`~/.config/blut/tenants.toml`. One file chooses either static equal shares:

```toml
tenants = ["research/dev", "clinical/prod"]
```

or explicit fractions:

```toml
[fractions]
"research/dev" = 0.75
"clinical/prod" = 0.25
```

Without a file, only `default` exists and owns 100% of usable RAM. Explicit
files fail closed on malformed/duplicate tenants, invalid or overcommitted
fractions, mixed modes, and unknown launch tenants.

## Broker (`broker/`) — never-OOM admission

`broker::{decide, Footprint, FootprintStore}` size a per-stage RAM footprint,
gate admission against the box-fit budget (`MemTotal − floor`), and calibrate
the estimate from measured peaks (with an OOM-aware self-heal). The engine
reads the measured-peak store at admission; a cookbook runner that measures
its child's peak writes it (`FootprintStore::record`), so an engine-only
cookbook is billed its declared estimate. This is the
engine behind the containment guarantee: a job that wouldn't fit is refused,
not admitted-then-killed. The declarative surface is
`Stage::resource_envelope` → `blut_types::envelope::ResourceEnvelope`
(ADR 0133): a byte-granular footprint + the ordered calibration dimensions the
measured-peak store keys on (`broker::envelope_calibration_key` composes the
key; a `shared_calibration_group` is the audited opt-in for stages that pool
physics). A plan with no declarations is billed a small compatibility floor —
loudly. Cost terms (`ResourceEnvelope::cost_terms`) make the estimate
re-evaluable: the engine's fit-and-saturate auto-tune and the async-I/O sync
base both derive from the declared affine model — the cookbook enumerates
coefficients and ceilings, the engine owns the search. The transitional
recipe-JSON parser (`Drivers::from_args_json`) is
`doc(hidden)` and NOT part of the public surface; it is deleted when the
ADR 0133 migration completes.

`broker::tenant_quota::TenantQuotaTracker` atomically reserves each admitted
job's resolved footprint against its tenant sub-envelope. Its RAII reservation
releases on success, error, cancellation, or unwind. The executor memory
semaphore is also sized to that tenant ceiling, so one HPO/wide-DAG job cannot
exceed its share through concurrent stages. `ExecCtx::with_tenant` threads the
same tenant into every `StageContext`; cookbook persistence and sidecars should
scope themselves with `ctx.tenant`.

## Backends (`backends/`)

`backends::TrainingBackend` — a marker trait (`ID` + `DESCRIPTION`) that gives a
backend its compile-time identity. The engine ships **no concrete backend**; a
cookbook tags its own. `Plan<Out, B>` is parameterized over `B`, so the compiler
refuses to wire a stage tagged for a different backend.

## Other surface

| Module | Role |
|---|---|
| `hpo` | hyperparameter search (TPE / median / PBT samplers + schedulers) over a recipe |
| `lineage_db` | content-addressed artifact lineage index; its walkers (`trace`, `graph_upstream`, `model_card`, `run_diff`) take `LocalOnly`, the capability of a view that never leaves the box |
| `tenant` | validated `project[/domain]` isolation axis; `clinical`/`restricted` are sealed |
| `trust` | transport-independent `DataClass`/`TrustLevel` custody matrix; Restricted is always node-local |
| `datasets_db` | raw local dataset source records |
| `dataset_registry` | immutable tenant-scoped `dataset://name@version` bindings with live hash verification |
| `model_registry` | governed `model://name@alias` checkpoint pointers with append-only history |
| `experiment_registry` | tenant-scoped `run://recipe/run` lineage views and latest-run comparison (`experiment://` still resolves on read) |
| `export` | the allowlist export boundary: `ExportBoundary::open(&lineage, &Stores)` allows (`allows`) only what it can vouch for, and what it does not know is withheld. `admit_job`, `admit_hash`, `admit_record`, `admit_model`, `admit_tenant`, `admit_experiment` and `admit_path` mint an `Open<K>` id (constructible only in `export::token`), `admit(row)` an `Admitted<R>` row. The export views (`graph`, `card`, `trace`, `diff`, `catalog`) return the typed `export::cloud` forms, built only of admitted ids and classes and emitted through `blut_types::cloud::gatekeeper`; `Stores::from_env` (docs/EXPORT_BOUNDARY.md) |
| `custody` | the launch judge (`judge_launch`, every leaf of a launch's inputs) and its records: `custody::record::record_launch` is the one writer of a job's v2 record (`custody.json`, created once and read-only, with `custody-inputs.json` and the append-only `custody.log.jsonl`); `custody::markers`, the one restriction-marker classifier; the open roots (`custody::roots`) (docs/EXPORT_BOUNDARY.md §3 to §5) |
| `registry_args` | recursive registry-URI resolution before recipe args are typed/deserialized |
| `sensor`, `sensord`, `trigger`, `schedule`, `policy` | readiness sensors; file/spool/cron event dispatch with durable dedupe + exact admission acknowledgement; systemd schedules; auto-retrain policy |
| `sla` | max-runtime, deadline, and fail-closed measured artifact-freshness rules; deduplicated `sla.jsonl` breaches |
| `config::launcher::Launcher` | placement abstraction (local / cluster) |
| `error::TrainError` | top-level error type |

The separate `crates/blut-notify` sidecar consumes the same keystone-owned
`Tenant`, `DataClass`, `SlaBreach`, and `SecretRef` wire types. It durably tails
`status.jsonl` (including rotation) and `sla.jsonl`, applies declarative field
rules, and routes to Slack, Discord, ntfy, SMTP, or exec. Its `deliver` function
checks custody before a sink receives an envelope; Restricted payloads may stay
local but cannot cross an off-box boundary. A job's lines leave only for a job
`JobCustody::of_record` admits (its v2 custody record, Open and validated), as
typed `ExportLine`s (docs/EXPORT_BOUNDARY.md §9). Network credentials are
reference names resolved only at send time.

## CLI (`cli`)

`blut::cli::run(catalog: Catalog).await` — the public entry point
(`blut::cli::run_from(catalog, args)` takes the command line explicitly). A
cookbook binary supplies its `Catalog` and delegates the whole CLI to it
(`recipe`, `jobs`, `logs`, `cancel`, `plan`, `cache`, `queue footprint`, `recipe partition`,
`schedule` (with `schedule sensor` and `schedule policy`), `run`, `queue`, `pause`, …). The cockpit lives in the `crates/blut-tui`
SIDECAR (ADR 0083 M2 — the engine carries no terminal-UI deps): a cookbook
binary that wants the in-process cockpit calls
`blut::cli::run_with_tui(reg, Some(blut_tui::hook())).await` instead (bare
invocation opens the console over its live catalog); with plain `run`, the
`tui` subcommand execs the `blut-tui` binary from PATH via the external
dispatch, and a bare invocation prints help.

`blut dataset` is the sole dataset namespace: `dataset ingest` manages mutable
source records, `dataset pin` and `dataset resolve` govern immutable
`dataset://name@version` bindings, and `dataset catalog` queries the read-only
catalog projection. The removed top-level `data` command, and the dataset verbs
(`search`, `rebuild`, `show`, `tag`) under top-level `catalog`, fail with
their canonical replacement route. Top-level `blut catalog export|check` is
the cookbook catalog (below), not the dataset catalog. `blut compare --by recipe` compares the two newest
lineage runs for an explicit `--experiment` campaign and tenant (falling back
to the recipe name for legacy/default runs), and `blut lineage resolve` turns a
`run://<recipe>/<run>` handle into its run id. Until 0.4 these were `blut exp
compare|resolve` and the handle was `experiment://`: the old verbs are hidden
aliases that print one deprecation line until 0.5, and `experiment://` handles
resolve on read forever; `exp` itself means champion/challenger experiments
only. `blut compare <jobA> <jobB>` is the one comparison of two runs by job id:
launch provenance, outcomes, final metrics with deltas and GPU saturation.
`blut compare` is its hidden alias until 0.5 (one deprecation line on
stderr). `blut results` and `blut hpo run` take `--metric`, else the recipe's
declared primary metric (`Cookbook::primary_metric`), and fail when there is
neither. [docs/CLI.md](docs/CLI.md) says which of the similar commands to use
(`compare`, `compare --by recipe`, `exp verdict`, `exp ledger compare`; `hpo`, `study`,
`exp arm sweep`). Governed `blut model promote`
processes run asynchronously under `--gate-timeout` (default five minutes).
`recipe run`, resumable recipe markers, HPO, declarative TOML, JSON PlanSpecs,
frozen registry PlanSpecs, and Starlark build/stage args resolve these URIs
recursively before cookbook-defined typed args are deserialized. Dataset
handles become a live hash-verified local path, model handles become the
immutable checkpoint hash, and run handles (`run://<recipe>/<run>`) become the
tenant-scoped run id. Restricted dataset/model handles refuse every non-local launcher. Model
and plan commands default to the same `default` tenant as recipe launches;
records made under the older `shared` default remain reachable with explicit
`--tenant shared`.

State locations: with `$BLUT_TRAIN_DATA_DIR` (or its pre-0.4 name
`$LAMU_TRAIN_DATA_DIR`) set, every store of user state
(jobs, stage cache, registries, dataset and catalog databases, policy,
footprints, partitions, tenant and recipe config, and the `~/.blut` files)
lives under that one directory, so two values are two independent installs.
A store's own variable (`BLUT_TRAIN_JOBS_DIR`, `BLUT_REGISTRY_DB`, …) takes
precedence; unset, every path is the historical default. `blut::paths` lists
each store, its variable and its location. When the variable is set, a store
whose own variable is unset, that is empty under the root, and whose old
default location holds data is stranded: `blut` warns once per invocation and
names the variable to set (`BLUT_REGISTRY_DB=~/.blut/registry.db`, …);
`paths::stranded_stores` returns the same list to a cookbook.

Every variable BLUT once read only under a `LAMU_*` name has a `BLUT_*` name;
the `BLUT_*` name wins and the `LAMU_*` name is the fallback when it is unset
or empty. `paths::ENV_RENAMES` lists the pairs, `paths::legacy_env_name` gives
one fallback name, and `paths::env_var_os`, `paths::env_var`,
`paths::env_source` and `paths::env_source_in` read a variable by that rule
(the last two also say which name was set). docs/CLI.md has the table.

### The `--json` envelope

A command's `--json` output is one JSON object, `{"schema":
"blut.<noun>/v<major>", ...}`: `schema` is the first key and the payload's
fields sit beside it. A new field keeps the version; a field removed, renamed
or given another type bumps the major. An optional field is absent, not
`null`, when it has no value, and a reader ignores fields it does not know.
Every command with `--json` prints it (docs/CLI.md, "Every `--json`
output", lists them all); the payloads of the main ones are below.

| Command | Schema | Payload |
|---|---|---|
| `jobs --json` | `blut.jobs/v1` | `jobs[]` |
| `jobs --id <ID> --json` | `blut.job/v1` | one job's fields |
| `recipe show --json` | `blut.recipe/v1` | `name`, `category`; a compiled-in recipe `backend`, `input_kinds`, `output_kind`, `description`, `args_schema`; an installed cookbook's `cookbook`, `plan_spec` |
| `plan inspect --json` | `blut.plan-graph/v1` | `recipe`, `graph` (the `plan.json` structure) |
| `plan history --json` | `blut.plan-history/v1` | `pointer`, `tenant`, `moves[]` (`moved_at`, `plan_fingerprint`, `kind`) |
| `recipe partition list --json` | `blut.partitions/v1` | `sets[]` (`recipe`, `name`) |
| `schedule list --json` | `blut.schedules/v1` | `recipes[]` |
| `dataset ingest list --json` | `blut.datasets/v1` | `datasets[]`, the records `dataset ingest show` prints |
| `cache show --json` | `blut.cache/v1` | `path`, `exists`, `size_bytes` when it exists |
| `schedule policy show --json` | `blut.policy/v1` | `path`, `policy` |
| `cookbook show --json` | `blut.cookbook/v1` | `kind` (`cookbook` or `node`), `name`; a cookbook's `compiled_in`, `nodes`, `recipes` or `stages`, pin and source; a node's `node` declaration and `args_schema` |
| `doctor --json` | `blut.doctor/v1` | `ok` (no check failed), `checks[]` (`id`, `status`: `ok`, `warn`, `fail` or `skip`, `summary`, `detail[]`?, `fix`?) |
| `config path --json` | `blut.config-path/v1` | `path`, `from` (`BLUT_BROKER_CONFIG`, `XDG_CONFIG_HOME` or `default`), `exists` |
| `config show --json` | `blut.config/v1` | the fields of `blut.config-path/v1`, `valid`, `error`?, `text`?, `config`? (the file's tables as JSON) |
| `study report --json` | `blut.study-report/v1` | `job_id`, `path` (`pareto.json`), `report` |
| `run`, `recipe run`, `recipe declare --run`, `plan run`, `cookbook run` with `--json` | `blut.run-result/v1` | `job_id` (absent when no job started), `state` (`done`, `failed`, `cancelled`, `not_started`), `error` (every state but `done`) |

A job in `blut.jobs/v1` and `blut.job/v1` has `id` and `state`, and when known
`pid` (the trainer's, else the live `blut` process driving the job, the one
`blut cancel` signals), `recipe` and `output_name`. The training fields
`last_step`, `last_loss` and `final_loss` are present only for a job that
reports them, so a shell job has none. `--id` takes an id or a unique prefix.

A run command waits for its job and prints its run result on one line, the
last line of stdout, also when the run fails or is refused (the exit code is
the one the command has without `--json`). Its stages may write to stdout
before that line; the lines the command itself prints about the launch go to
stderr. `--json` is refused, as a usage error, for a form that does not run
one job: `--dry-run`, a `recipe run` sweep or config mode, `--launcher k8s`,
and `recipe declare` without `--run`.

`blut hpo run` and `blut study run` isolate trial failures: a failed trial is
recorded with its error and the search continues; the job fails only when no
trial completes with the objective. Trials a policy spawns while the search
runs (TPE and surrogate suggestions, PBT clones) are written to `hpo.json` as
they start and are ranked with the initial population.

`blut recipe partition define` persists a finite set from repeatable `--dim
axis=v1,v2` flags or a WASM-safe `PartitionSpec` JSON (`time`, `categorical`,
or `multi`; time windows are UTC and use `--partitions START:END`). `partition
backfill` accepts explicit keys/first-axis values, an inclusive range,
`--missing`, or `--stale`. Every selected cell is an ordinary broker-admitted
recipe run with its `PartitionKey` appended to the cache key; unpartitioned
keys remain byte-identical. `recipe partition status` derives its five-state matrix
from the canonical status log plus the rebuildable lineage SQLite index.
Restricted policy is evaluated per cell: selecting one refuses before launch
without blocking unrelated safe selector targets.

## Platform

Containment (per-stage systemd-cgroup `MemoryMax`) requires **Linux + systemd**.
Off-systemd, `LocalSystemd::wrap` degrades to a bare spawn with a warning;
`BLUT_NO_CONTAIN=1` forces it. The crate compiles on macOS (containment off).
On Windows the `containment_for()` factory selects the Job Object backend
(`containment::windows`), which caps the tree's committed memory and kills the
tree on cancel; a caller must spawn through `containment::spawn_attached` (or
call `Containment::after_spawn`). A local stage is contained on any host by
`LocalSystemd::spawn_contained`, which applies the launcher's caps through
`containment_for()` and returns a `containment::ContainedChild` (peak after
exit, `kill_tree`, `wait_or_cancel`; the tree never outlives it). On Linux
that is a transient `systemd-run --user` service with `MemoryMax` (systemd 250
or later; the stage keeps the caller's environment), else a delegated cgroup-v2
leaf, else `rlimit` with no cap; one log line names the backend.
`LocalSystemd::wrap` and `launch` stay bare on Windows: a Job Object is not a
wrapper command.

A systemd unit is stopped with SIGTERM and, 10 s later, SIGKILL
(`TimeoutStopSec=10s`, the same grace as `rlimit`/`bare` and `blut cancel`).
It is also the one placement that survives a SIGKILL of the BLUT process that
started it (its direct child is only the `systemd-run` client). So, like a
Slurm job name, the unit is recorded with the job: `spawn_contained` called
inside a job (`jobs::in_job`; the executor runs every local stage attempt in
one) appends the unit name to `<job dir>/systemd_units` before the process
starts and sets its description to `blut job <job id>`. `blut cancel <job>`
stops every recorded unit still running for the job (`jobs::cancel_systemd_units`),
also after its BLUT process died, and prints what it stopped; `plan resume`
refuses while one runs (`jobs::resume_blocker`). Units that have stopped, or
whose description names another job, are ignored. A stage that spawns from a
task of its own wraps that task in `jobs::in_job` too: a task-local does not
reach a spawned task. Recording is best-effort (a failed write is logged).

---

### Cloud dispatch

`recipe run <name> --launcher cloud` and `recipe declare <file> --run
--launcher cloud` run a recipe's stages on `blut cloud worker` processes that
poll a durable queue (feature `cloud`, plus `s3` for a bucket).

```sh
# on each worker, in any binary with the same cookbooks at the same build
AWS_ACCESS_KEY_ID=… AWS_SECRET_ACCESS_KEY=… AWS_REGION=auto AWS_ENDPOINT=https://… \
  blut cloud worker --queue s3://bucket/prefix
# on the submitter, with the same AWS_* variables
BLUT_CLOUD_QUEUE=s3://bucket/prefix blut recipe run my_recipe --launcher cloud
```

- **Location.** `BLUT_CLOUD_QUEUE` / `--queue`: `s3://bucket[/prefix]`,
  `file:///dir` or a directory. Credentials and the endpoint come from the
  `AWS_*` environment only, never a flag, the URL, a job record or a queue
  object. The endpoint must support conditional writes (AWS S3, Cloudflare R2
  and MinIO do; Backblaze B2 does not and is refused). A stage runs in the
  worker's process tree, so it can read the worker's environment: give workers
  a token scoped to the queue's bucket.
- **Queue.** `cloud::object_queue::ObjectQueue` keeps each job as an append-only
  log, `<prefix>/cloud/queue/v1/jobs/<id>/log/<seq>`. Every transition is a
  create-only write of the next slot, so whoever fills it first decides: a
  claim, a completion, a cancellation. The slot of a claim is the assignment
  generation. Leases are renewed by the holder at a third of their length and
  need no writer to expire; a late completion finds its slot taken and is
  refused. Input and output bundles are content-addressed objects beside it.
  Host clocks must agree to well within a lease; a clock error moves when a dead
  worker's stage is requeued, and cannot let two completions land.
- **Every stage is dispatched.** Nothing runs on the submitting machine, and a
  stage the adapter cannot take fails the run naming the reason: its input has
  a file outside the job directory, or it was admitted with a training I/O
  profile. A cache hit runs nothing. A restricted tenant is refused before
  anything is submitted. Every other stage is classified `Internal`, which a
  worker (`Registered` trust) may run. `cloud::policy::CloudDispatchPolicy` is
  this rule.
- **Workers** claim in priority, then enqueue, order, run the stage contained
  like a local stage, and upload the output. They only claim jobs of their own
  code identity (the one cache keys fold: engine and every cookbook), and skip
  GPU stages unless started with `--gpu`; a job left alone records why, and the
  submitter reports it. Arguments are paths on the worker, so a stage that
  reads a path needs that path there. SIGTERM stops the running stage and
  releases it for another worker at once; a killed worker's stage is requeued
  when its lease runs out (`--lease-secs`, default 60).
- **Pickup window.** A stage no worker claims within `BLUT_CLOUD_PICKUP_SECS`
  (default 300, counted again if the stage is requeued) is withdrawn and fails
  the run (`CLOUD_NO_WORKER`, not retried). An `Unavailable` result is a failure
  here, never a local retry.
- **Cancel and resume.** The job directory records the queue (`cloud_queue`) and
  each cloud job id before its enqueue (`cloud_jobs`). `blut cancel <job>`
  cancels what is still queued or running, also after the submitting process is
  gone, and a worker running one stops it within seconds; an `s3://` queue needs
  the run's `AWS_*` variables, and without them the command fails saying so. A
  run withdraws its leftover work when it ends. `plan resume` refuses while a
  stage it submitted still runs, refuses another queue than the job ran on, and
  otherwise finishes the job: finished stages are cache hits, the rest are
  submitted again.
- **Polling cost.** An idle worker lists the queue every `--poll-ms` (default
  5 s, backing off from 0.5 s); a running stage costs one state read every few
  seconds on the worker and about one a second on the submitter.
- **Retention.** Finished jobs' logs and bundles stay in the store. Nothing
  deletes them; expire them with a bucket lifecycle rule longer than any run.

`blut cloud queue` lists what a queue holds. Library surface: `cloud::location`,
`cloud::object_queue`, `cloud::policy`, `cloud::records`, `cloud::worker::serve`,
the defaulted `CloudQueue::{renew, release, refusals}`, and
`CloudSubmitter::{with_pickup_timeout, with_job_record}`. `cli::run_from` runs
the CLI on an explicit argument list.

## General runner

The general runner's public surface, new in `0.3.0-alpha.2`
(docs/GENERAL_RUNNER.md). It is not part of the preview surface below and may
change.

### Command nodes (#137)

Any host command as a plan node, and a TOML file of them as a plan
(`blut run`, docs/GENERAL_RUNNER.md "Command DAG TOML").

- `commands::spec::CommandSpec`: a node's args. `from_argv(node_id, argv,
  cwd)` or `from_shell(node_id, script, cwd)`, then `with_env`,
  `with_env_pass`, `with_inputs`, `with_outputs`, `with_toolchain`,
  `with_label`, `with_success_codes`, `with_effect` and `with_gpus`.
  `validate()` refuses empty argv, both or neither of argv and shell, a
  relative `cwd`, duplicate outputs and `Effect::Pure`; deserializing
  validates too, and unknown fields are refused.
- `commands::stage::{CommandStage, CommandGpuStage}`: stages `command` and
  `command_gpu`. Input `framework::upstream::Upstream` (any predecessors),
  output `commands::output::CommandOutput { exit_code, log_dir, outputs:
  Vec<OutputFile { path, size, sha256 }>, blobs: Vec<OutputBlob>, captured }`
  (kind `command_output`, schema 2). Nondeterministic, with the effect the
  spec declares; cached when the node declares outputs (Node cache (#143)).
- `commands::stage::CommandExited { code }`: the source of a node's
  `StageError::Backend` when the command exits outside its success codes (a
  signal death on unix is `128 + signal`); `command_exit_code(&err)` finds
  it in an error chain.
- `commands::dag_file::{lower_toml, lower_file, apply_default_needs}`: a
  command DAG file to a `PlanSpec`.
- `commands::{CommandsCookbook, register}`: the built-in cookbook, registered
  in every CLI catalog. It uses the engine's build identity, so it leaves
  `Catalog::code_identity()` unchanged.
- `FailurePolicy::ContinueIndependent` (`ExecCtx::with_failure_policy`, the
  default of `blut run FILE.toml`, `--keep-going` elsewhere): a failed node
  stops only its dependants, which emit `StageEvent::StageUpstreamFailed`;
  the plan ends in `PlanError::NodesFailed { failed, not_run }`.

### Resource broker (#138)

Ledger: `broker::ledger::admission(&BrokerConfig)` gives the host's ledger
layer, a `HostAdmission`, when `broker.toml` exists. `broker::ledger::{
queue_entries, pool_usage}` read the ledger without changing it.
`config::broker::pools` types `[pools.<name>]` (`PoolsConfig`, `PoolConfig`)
and `[queue]` (`QueueConfig`, `CapacityConfig`, `SlicesConfig`) and maps a
queue class to its slice (`slice_for`). `[queue.admission]`
(`config::broker::policy::AdmissionConfig`, `cpu` and `ram`, both default
`false`) says which declared needs the ledger gates on;
`[queue.class.<class>.admission]` (`AdmissionOverride`) overrides either for
one class, and `QueueConfig::admission_for(class)` resolves the two. GPU
devices and pools are always gated (docs/HOST_SCHEDULING.md, owner decision
2026-12-19). Commands: `blut queue pools
[--json]` and `blut queue gc [--dry-run]`.

Launch: the `--class`, `--needs`, `--pool` and `--wait` flags of `blut run` and
`plan run` settle as docs/GENERAL_RUNNER.md "Launch" describes. With a `broker.toml`, GPU
exclusivity comes from each node's ledger lease instead of the launch-wide
scheduler lock.

### Admission rules (#139)

`[[rules]]` in `broker.toml`: named host readings compared against a limit
that hold nodes back (docs/GENERAL_RUNNER.md, Rules).

- `broker::rules`: `Rule` (`new` plus `with_credit`, `with_reason`,
  `with_classes`, `with_on_missing`, `with_on_error`; `applies_to`), `Metric`
  (`disk_free_gib`, `command`; `key`, `name`, `label`, `unit`), `Cmp`, `Limit`,
  `Credit` (`new`, `with_on_unknown`), `OnUnreadable`, `OnUnknown`;
  `Reading` (`Value`, `Missing`, `Error`) and the `Readings` trait, with
  `LiveReadings::new(ttl)` and `FixedReadings` (`new`, `from_json`,
  `from_file`); `explain(rules, readings, class) -> Report` (`checks`,
  `readings`, `holds()`, `admitted()`, `render(all)`; `RuleCheck`,
  `RuleVerdict`) and `evaluate(rules, readings, class) -> Vec<HoldReason>`;
  `admission(&BrokerConfig)`, the host-admission layer `rules`;
  `READINGS_ENV` (`BLUT_ADMISSION_READINGS`), `POLL_INTERVAL`,
  `CPU_COUNT_KEY`.
- `broker::probe`: `mem_available_gib`, `load1`, `cpu_count`,
  `disk_free_gib(path)`, each returning a `Reading`.
- `broker::gpu`: `largest_compute_app_mib`, `gpu_used_mib` and the pure
  parser `parse_largest_mib`.
- `config::broker::rules::RulesConfig`: `new`, `rules`, `is_empty`,
  `checked` (always `Ok`: loading rejects an incomplete rule).
- CLI: `blut queue rules [--explain] [--eval] [--all] [--class C]
  [--json] [--readings FILE]`; `--eval` exits 1 when a rule holds.

### Estimates (#141)

Duration history (P141-history). Every node of a finished job that ran to
an end leaves one `blut_types::history::DurationSample` (non-exhaustive;
`DurationSample::new(job_id, node_idx, stage, outcome, elapsed_ms,
finished_unix_ms)` and `with_label`, `with_repo`, `with_host`, `with_node`,
`with_profile`, `with_class`, `with_needs`, `with_queued_ms`): the
repository, the workload (the node's label, else its stage name), stage,
label, host, node, participation `profile` (always written;
`UNKNOWN_PROFILE`, `"unknown"`, when none was recorded), queue class,
declared needs, `elapsed_ms`, `queued_ms`, `outcome` (`SampleOutcome::{Done,
Failed, Cancelled}`), `finished_unix_ms`, `job_id` and `node_idx`.

The status log is the only data path. Elapsed runs from the node's
`stage_admitted` (its `stage_begin` when the host queue did not admit it) to
its end, less the `paused_ms` of its `stage_resumed` lines; `queued_ms` is
`stage_admitted`'s `waited_ms`. Labels and needs come from `plan.json`, the
class and host from `launch.json` (the host from `stage_placed` when the node
was placed), the repository from `provenance.json`. A cache hit, a node that
never ran, a job still running and a job whose status lines carry no `at_ms`
give no sample.

`blut queue history [--repo R] [--workload W] [--json] [--rebuild]`
ingests, then prints one row per repository and workload: the done, failed
and cancelled counts and the estimate the done runs give. `--json` prints
`{"schema": "blut.queue-history/v1", "keys": [{repo, workload, done, failed,
cancelled, estimate, last_finished_unix_ms}]}`. `--rebuild` drops the history
and ingests every job directory again; samples of jobs whose directories are
gone are lost.

Library surface, module `blut::broker::history`:

- `ingest(jobs_dir) -> Result<usize>`: folds the jobs whose `state` became
  done, failed or cancelled since `history/watermark.json` and appends their
  samples under `history/durations.lock`; returns how many it added. It never
  writes to the jobs directory. A sample is recorded once per job, node and
  end time, so ingesting again or a `plan resume` adds no duplicates. Above
  `COMPACT_ABOVE_BYTES` (16 MiB) the file keeps the newest
  `COMPACT_KEEP_PER_KEY` (200) samples of each repository and workload.
- `rebuild(jobs_dir)`, `read_samples()`, `history_dir()` and
  `durations_path()` (`<admission_state_dir>/history/durations.jsonl`).
- `estimate_node(&EstimateKey) -> Estimate`: ingests at most once per
  `INGEST_INTERVAL` (30 s) per process, then takes the last `WINDOW` (50) done
  samples of `(repo, workload)`, or of `(None, workload)` when the repository
  has none. Fewer than `DEFAULT_MIN_SAMPLES` (3) give `NoHistory { samples,
  min_samples }`; otherwise `Known { samples, median_ms, p80_ms, remaining_ms:
  None }`, percentiles by nearest rank. `estimate_from(samples, key)` is the
  same over given samples, with no ingest.

Per-node estimates (0.4 participation, P8 in docs/PARTICIPATION.md; the
commands are hidden until the release):

- Node identity, `blut::broker::node_identity`: `local() -> Result<NodeIdentity>`
  and `local_id() -> Option<String>`. Chosen once and kept in
  `<admission_state_dir>/node.json` (`blut.node-identity/v1`): the p2p mesh
  identity `peer-<short>` when the build has `p2p` and
  `<data_dir>/p2p/identity.key` exists, else `host-<16 hex>` from a BLAKE3 of
  `/etc/machine-id` (never the machine id itself), else a random `host-` id.
  `$BLUT_NODE_ID` overrides it and writes nothing.
- Ingest records the local identity in a sample's `node`
  (`DurationSample::with_node`) when the node ran here; a node placed on
  another host keeps only `host`. Compaction keeps the newest samples per
  repository, workload and node.
- `EstimateKey::with_node(node)` estimates for one node.
  `estimate_detail(samples, key, &NodeContext) -> DetailedEstimate {estimate,
  basis}`: the node's own done samples when there are enough
  (`EstimateBasis::Node`), else every node's samples, each scaled by its
  node's speed over this node's when both are calibrated
  (`EstimateBasis::Calibrated`), else as recorded (`EstimateBasis::AllNodes`).
- Per profile (P5, P8). A sample's `profile` is the participation profile in
  force on its node when the node was admitted: the ledger names it on the
  lease (`HostLease::profile`) and on `stage_admitted` (`profile`, here or
  forwarded from an SSH host), and a mesh placement on `stage_placed`
  (`ExecutionPlacement::profile`, from the peer's own advert); without one
  it is `unknown`. A profile from another machine (the SSH host's line, the
  advert) is kept only when it is a profile name of at most 64 bytes. `EstimateKey::with_profile(profile)` (with a node) counts
  the node's own samples under that profile (`EstimateBasis::Node`), else
  under `unknown` (`EstimateBasis::UnknownProfile`), else under every profile
  (`EstimateBasis::AnyProfile`), else every node's as above; profiles are not
  matched across nodes. Lines written before profiles were recorded read as
  `unknown`, and the first ingest after the upgrade writes `"profile":
  "unknown"` into them, once (`history/watermark.json` records
  `profiles_migrated`). Compaction keeps the newest samples per repository,
  workload, node and profile. `broker::estimate::NodeDiskHistory::with_profile`
  estimates a node under a profile. The profile name `unknown` is reserved in
  `[presence.profiles]`.
  A key without a node estimates exactly as before. `NodeContext::origin`
  places samples from before node identities: no host, or this machine's host
  name, is this node; another host is that host. `estimate_node_detail(key)`
  is the on-disk form; `NodeContext::read()` reads this machine's identity
  and the speeds.
- Calibration, `blut::broker::calibrate`: a deterministic single-thread CPU
  workload (`DEFAULT_ROUNDS` rounds of xorshift fill, sort and BLAKE3 over 1
  MiB; checksum `DEFAULT_CHECKSUM`, `CALIBRATION_VERSION` 1), run
  `DEFAULT_RUNS` times; the fastest counts and `speed = REFERENCE_MS / best`.
  `history::record_speed(NodeSpeed)` and `read_speeds()` keep one
  `blut_types::history::NodeSpeed` per node in `history/speeds.json`
  (`blut.node-speeds/v1`).
- `blut node show [--json]` prints the identity, host and speed; `blut node
  calibrate [--runs N] [--json]` measures and records the speed. Both print
  `{"schema": "blut.node/v1", "node", "host", "speed"?}`.
- `blut queue estimate --node local|ID [--profile NAME]` simulates with
  every duration estimated for that node (`broker::estimate::NodeDiskHistory`)
  under one profile: `--profile`, else this machine's `[presence]` profile in
  force, else (another node) every profile. The text starts with a `node …`
  line (this machine, the profile, the speed) and each node row ends with its
  basis; `--json` adds `"node": {id, local, speed?, profile?}` and a `basis`
  on each `NodeEstimate`. Without `--node` the output is unchanged.

Behaviour change: `provenance.json` records `repo` at launch: the remote URL
of the launch directory's git toplevel (`origin`, else the first remote) with
any `user:password@` removed, else the toplevel path. Old records without it
still parse.

Queue finish estimates (P141-estimate). `blut queue estimate [--json] [--job
ID]` simulates every live job of the host queue and prints one row per job
(its finish, `(p80 …)`, `or later` when it is a lower bound, `blocked by
<rule>`, `refused` or `no estimate`) and one per open node (its duration
estimate with the sample count, start and finish). `--job` (an id or a
unique prefix) filters what is printed, not what is simulated; a job that
matches no live job is an error (exit 1). `--json` prints `{"schema":
"blut.queue-estimate/v1", "now_unix_ms", "jobs": [JobEstimate]}`.

The simulation is discrete-event, from now:

- a running node finishes at its admission plus its median duration (now,
  when it already ran longer; that finish is a lower bound);
- at each event the waiting tickets are decided again in queue order by the
  ledger's own `queue_policy::decide` (class rank with ageing, FIFO,
  conservative backfill, refusal of needs that never fit) until a pass
  admits nothing; time then moves to the next finish or the next ageing step
  of a waiting ticket;
- a node files a ticket when its predecessors (plan edges and condition
  gates) have all finished, with its job's class and its needs (the ledger
  entry's, else `plan.json`'s);
- a node held by an `ambient` or `paused` hold never starts and a paused
  running node never finishes (it keeps what it holds); they and their
  dependants are blocked by that rule and get no time, and a ticket that
  waits only on what such a node keeps is blocked by its own hold (for
  example `pool.build`);
- a node with fewer than 3 samples takes no time: its times, its dependants'
  and those of any later admission that would not have fitted had it still
  run are lower bounds;
- the same run with 80th-percentile durations gives the `p80` figures.

Capacity is the ledger's: `[queue.capacity]` overrides, else the available
parallelism and the probed RAM and GPUs, plus every pool's slots. cpu and
ram count only where `[queue.admission]` gates them, as in the ledger. The probe
runs only when some open node has history. Without `broker.toml` capacity is
unlimited and only the DAG is simulated. Legacy slot holders outside the
ledger hold their slots throughout.

Behaviour change: the queue snapshot (`blut queue status`, `queue view`, the
TUI and blut-web) now fills `QueueJob.estimate_finish_unix_ms` and
`estimate_is_lower_bound` from the same simulation of all live jobs, so
`queue status --job X` and `queue estimate` agree. A job gets a finish only
when no open node is blocked or refused and at least one has history. A
blocked node with history shows `Estimate::Blocked { rule }` in place of its
duration; a blocked node without history keeps `NoHistory { samples,
min_samples }`, so the sample count is always shown. A failure to read the
state leaves the fields empty with a warning.

Library surface, module `blut::broker::estimate` (every struct and enum is
non-exhaustive, with constructors):

- `estimate_queue(state: AdmissionState, history: &dyn HistorySource,
  now_ms) -> QueueEstimate`.
- `HistorySource` (`fn estimate(&self, &EstimateKey) -> Estimate`),
  implemented by `Vec<DurationSample>` (`history::estimate_from`) and
  `DiskHistory::new()` (`history::estimate_node`).
- `AdmissionState::read(now_ms)`: `broker.toml`, `ledger::queue_entries`,
  `ledger::pool_usage`, and every live job's `plan.json`, status log, class,
  repository and pause records. `AdmissionState::replay(cfg, admission_dir,
  jobs_dir, at_ms)`: the state of a recorded queue at `at_ms`, from the
  ledger's `events.jsonl` (an admit without a release is a lease, a hold
  without an admit a ticket waiting since its first hold) and the job status
  logs cut at `at_ms` (lines without `at_ms` are left out). Both read only.
  `AdmissionState::new()` (unlimited, default policy: cpu and ram not
  gated) with `with_capacity`, `with_outside`, `with_age_step_ms`,
  `with_backfill`, `with_admission(AdmissionConfig)`, `with_job` and
  `jobs()` builds one by hand from `JobProgress::new(job_id, class)`
  (`with_repo`, `with_node`), `NodeProgress::new(idx, workload, state)`
  (`with_needs`, `with_preds`) and `NodeState::{Pending, Waiting {
  since_unix_ms, holds }, Running { admitted_unix_ms }, Paused { rule },
  Finished, Dead}` (`waiting`, `running`, `paused`).
- `QueueEstimate { now_unix_ms, jobs }`; `JobEstimate { job_id, class,
  finish_unix_ms, finish_p80_unix_ms, is_lower_bound, blocked_by, nodes }`
  with the job's open nodes; `NodeEstimate { idx, workload, samples,
  estimate, start_unix_ms, finish_unix_ms, finish_p80_unix_ms, lower_bound,
  blocked_by, refused }`. `ESTIMATE_SCHEMA`, `MAX_EVENTS` (100 000 events,
  after which the nodes not yet placed get no time).

### Pause and resume (#142)

`blut pause <job> [--node N] [--reason TEXT]` and `blut resume <job> [--node
N]`. Pause runs the freezer self-test, writes the pause records and
then freezes the job's (or the node's) live systemd units; unpause thaws them
and then removes the records. Neither applies RBAC, like `blut cancel`.

Library surface, module `blut::pause`:

- `pause_job(job, node, reason)` and `unpause_job(job, node)`: what the CLI
  runs. A failed pause rolls back the records and freezes it made.
- `PauseRecord { paused_unix_ms, by, reason, units }` (non-exhaustive;
  `PauseRecord::new(reason)`, `with_units`), one per node at
  `<admission_state_dir>/pause/<job>/<node>.json`; `record_pause`,
  `read_pause`, `clear_pause(job, Option<node>)`, `paused_nodes(job)`,
  `is_paused(job, node)` and `list_all() -> Vec<PausedNode>`.
- `watch(job, node) -> PauseWatch`: `is_paused`, `record` and `changed().await
  -> PauseChange::{Paused(record), Resumed}`, reading the record at most once
  per `POLL_INTERVAL` (1 s).
- `wait_until_unpaused(job, scope)`: what `LocalSystemd::spawn_contained_with`
  awaits before it places a process of a node.

Module `blut::containment::freezer` (Linux; elsewhere every call returns
`FreezerError::Unsupported`): `freeze(unit)`, `thaw(unit)` and `state(unit) ->
FreezerState` through `systemctl --user` (honouring `$BLUT_SYSTEMCTL`),
`self_test(slice)`, `ensure_self_test()` (cached per boot and `systemctl`
version in `<admission_state_dir>/freezer_selftest.json`) and
`selftest_slice()` (`broker.toml` `[queue] freezer_selftest_slice`, default
`DEFAULT_SELFTEST_SLICE` = `blut-selftest.slice`).

Behaviour changes: `jobs::cancel_systemd_units` thaws the live units before it
stops them, `jobs::cancel_job` removes the job's pause records, and
`jobs::resume_blocker` names a paused live job (`job <id> is paused; run blut
unpause <id>`).

Recovery after a reboot (P142-durable; docs/GENERAL_RUNNER.md, "Recovery").
`blut queue recover [--dry-run] [--json]` and `blut queue install-recovery`.
`recover` finds jobs whose state reads `running` and whose driver
ran in an earlier boot, and requeues, restores paused, relaunches (`<binary>
plan resume <job>` in `systemd-run --user --unit=blut-recover-<job>`) or
fails each one; `--json` prints schema `blut.queue-recover/v1` (`boot_id`,
`dry_run`, and per job `job_id`, `decision`, `message`, `relaunch {unit,
argv}` and `nodes [{idx, label, status, action}]`). A job it fails or
relaunches gets `recovery.json` (schema `blut.recovery/v1`). `install-recovery`
writes the user oneshot `blut-recover.service` and enables nothing. `blut
plan resume` now resumes a `plan run` or `blut run` job from its
`planspec.json` and `launch.json`, refusing changed code and at-most-once
nodes that already started.

Library surface, module `blut::jobs`: the driver record carries the boot id
(`<pid>[ <start time>] boot=<id>`). `DriverInfo { identity, boot_id }`
(non-exhaustive; `DriverInfo::new`), `read_driver_info(job)` and
`read_driver_info_at(job_dir)`; `read_driver` reads every form and returns
the identity as before.

### Node cache (#143)

Module `blut::framework::store_backend` (pluggable remote cache stores):

- `RemoteTier` (`Send + Sync + Debug`): `get`, `put_if_absent`, `exists`,
  `delete` and `list_prefix` over `&str` keys and byte values, each returning
  `std::io::Result`. A key is `ObjectKey::relative_path()`,
  `v1/<namespace>/<64 hex>`. `put_if_absent` is atomic and returns whether
  this call stored the bytes; a present key is left as it was. A `get` error
  of kind `InvalidData` means the tier's own integrity check failed; no other
  failure may use that kind.
- `StoreBackend` (`Send + Sync`): `scheme()` and `open(location, prefix) ->
  anyhow::Result<Arc<dyn RemoteTier>>`. `location` is the whole
  `BLUT_REMOTE_CACHE` value and `prefix` is `cache` or `cache/<tenant>`.
- `LocalDirBackend` (non-exhaustive; `new()`, `SCHEME` = `file`,
  `root(location, prefix)`): a plain path or a `file://` URL (empty or
  `localhost` host, percent-decoded), opened as a `BlockingObjectStore` over
  `<path>/<prefix>`, the layout a directory `BLUT_REMOTE_CACHE` always had.
- `conformance::run_conformance(backend, location) -> Result<(), String>`,
  always compiled: scheme syntax, round trip, `put_if_absent` idempotence,
  eight concurrent writers of one key (exactly one stores), `list_prefix`,
  `delete`, atomic visibility of a 4 MiB value, prefix isolation, and that the
  cache rejects and deletes a payload changed in the tier. A backend crate runs
  it from its own tests.
- `impl RemoteTier for BlockingObjectStore`: a `Conflict` on
  `put_if_absent` is `Ok(false)`; `Corrupt`, `HashMismatch` and `TooLarge` read
  as `InvalidData`; `list_prefix` lists the filesystem store only (other
  adapters return `Unsupported`).

`Catalog::register_store_backend(Box<dyn StoreBackend>)`. `BLUT_REMOTE_CACHE`
dispatches by the location's scheme (the text before `://`; a plain path is
`file`): a registered backend wins (the last one registered for a scheme,
matched case-insensitively), then `LocalDirBackend`, then the built-in `s3`
support. The other error texts are unchanged.

`s3://` without the engine's `s3` feature: the sidecar crate `blut-store-s3`
(`crates/blut-store-s3`, not on crates.io). `S3Backend::default()` is a
`StoreBackend` for the scheme `s3`, configured only from `AWS_*`; register it
with `register_store_backend` and it takes precedence over the built-in support.
Its README lists the endpoint requirements.

Module `blut::framework::cache`:

- `CacheHandle.remote_tier: Option<Arc<dyn RemoteTier>>` and
  `with_remote_tier(tier)`. When set it is the remote tier and `remote` is not
  read; `remote` and `with_remote(BlockingObjectStore)` are unchanged.
- `CacheHit.tier: CacheTier`, where `CacheTier` is `Local` (job-local or
  `--shared-cache` global) or `Remote` (non-exhaustive; `as_str()`,
  `Display`). The executor reports it on `stage_skipped` as `tier`: `local` or
  `remote`.
- Corrupt entries. Every read is checked against its address: a record must
  decode and name its key, an object must decode, name its content id and
  restore with its recomputed pack hash and content id. A corrupt local entry
  moves to `<cache_root>/quarantine/<id>-<unix_ms>` (`<id>` is the hex of the
  record's key or the object's content id), a corrupt remote one is deleted
  when the tier allows, and when the object is the bad part the record that
  pointed at it goes too. The lookup is a miss and `quarantined corrupt cache
  entry <id>` is logged at warn, without the payload.

Behaviour changes: a `file://` `BLUT_REMOTE_CACHE` opens `LocalDirBackend` in
every build (it needed the `s3` feature before); a corrupt local entry is
quarantined at lookup instead of being replaced at the next insert; a remote
write-through to an existing key is no longer a logged conflict.

Command nodes (P143-cmd): `command` and `command_gpu` set
`RESOLVES_CACHE_EXTRAS`. Their `cache_extras` digests each `env` and
`env_pass` value, each `toolchain` probe's stdout and each declared input;
`cacheable` is true when the node declares outputs, its inputs exist, nothing
is a glob pattern and every probe succeeded; `restore_on_hit` writes the
captured outputs back atomically, checks each against its recorded SHA-256
and writes `logs/<idx>-<stage>/cache_hit.json` (`{tier, restored}`).

- `commands::output::OutputBlob { rel_path, mode, bytes }` (non-exhaustive;
  `new(rel_path, mode, bytes)` normalises `mode` to `0o644` or `0o755`): one
  captured output file, `rel_path` `/`-separated and relative to the node's
  `cwd` (absolute for an output declared absolute). Its `Debug` prints the
  byte count, not the bytes.
- `CommandOutput.blobs` (sorted by path), `CommandOutput.captured` (false
  when the outputs were over 256 MiB or held a symlink) and
  `CommandOutput::with_blobs(blobs)`. In bincode a blob's bytes are one byte
  string. `CommandOutput::SCHEMA` is 2. Its content hash is unchanged for an
  output without blobs and covers each blob's path, mode and bytes otherwise;
  its portable identity carries each blob's size and SHA-256, not its bytes.

Behaviour changes: a command node that declares outputs is now cached; a
glob pattern (`*`, `?`, `[`, `]`, `{`, `}`) in `inputs` or `outputs` fails
the node when it starts, naming the deferral; the cache's manifest bound is
272 MiB (it was 16 MiB), so an inline artifact of up to 256 MiB can be
stored.

### Multi-host execution (#144)

SSH transport (P144-ssh). `blut node-exec [--probe]` (internal, not listed in
`blut --help`) runs one plan node sent from another host, admitted by that
host's own `broker.toml`, in a job directory `<jobs_dir>/<job_id>.n<node_idx>`
there. The submitter runs it as `ssh -o BatchMode=yes -o ControlMaster=no
-o ControlPersist=no [-p PORT] [-i KEY] [user@]host -- '<blut>' 'node-exec'`
(`$BLUT_SSH_PROGRAM` replaces `ssh`) and speaks newline-delimited JSON over its
standard streams: `hello` with the code identity and `node_exec_request` in; `hello_ack`, `event`s and `result` (the
output as hex of the bincode of a `StoredArtifact`) or `error` out. A
different code identity is refused, naming both digests; the end of standard
input before the result cancels the node. `--probe` reads `{needs, class}` and
answers the host's verdict without taking a lease. The protocol and every
type behind it (`ssh`, `framework::remote_exec`) are crate-internal, so there
is no new library surface; `docs/GENERAL_RUNNER.md` (SSH) has the details.

Routing nodes to hosts (P144-route). A node's `launch` now places it: `ssh:h1,h2`
on the first of those `[hosts.<name>]` of `broker.toml` whose own admission
admits it (`node-exec --probe`), held here meanwhile with `kind: "host"`
reasons that name the host and count against `--wait`; `auto` here when this
host admits it now, else on the first host that does, else here; `p2p`
through the p2p adapter. `stage_placed` reports `target` `ssh` with the host's
name, or `local` for an `auto` node kept here; `GraphNode::host` shows it. The
output artifact comes back and is promoted and cached here; everything else a
remote node writes stays on that host. New public API:
`config::broker::{HostsConfig, HostConfig}` (`BrokerConfig::hosts`, typed
`[hosts.<name>] ssh, port, identity, blut_bin`; `address` is an alias of
`ssh`), both `#[non_exhaustive]` with `new` and `with_*` builders. New
command: `blut queue hosts [--probe] [--needs SPEC] [--class C] [--json]`.
Behaviour change: an `ssh:` or `p2p` node fails, instead of running here,
when it cannot go where its `launch` says (no `[hosts]`, an unknown host, a
host that refuses it, restricted data, a build without `p2p`).
`docs/GENERAL_RUNNER.md` (SSH, Placement) has the details.

Mesh workers (P144-mesh, feature `p2p`). A mesh worker asks its own host's
admission before it runs a task it accepted, as a node of a plan run on that
host would. `MeshStageWorker` (the stage plane behind `--launcher p2p`) and
`SharedCacheRunner` (the task frame behind `p2p node --dispatch-stage`) take
`with_host_admission(Option<Arc<dyn HostAdmission>>)` and
`with_queue_class(QueueClass)`. With no layer given, which is what `blut p2p
node` does, the worker uses `broker::host_admission::configured()`, read at
its first task, so the host's `broker.toml` rules and ledger apply; with no
`broker.toml` nothing changes. The query is job `p2p-<task id>`, node 0, the
stage's label, the needs a local run of the stage asks for (raised to what the
signed manifest requests) and the class the task runs as: the submitter's
signed class capped at the worker's (default `batch`, never `interactive`). The worker files
the task, asks once, and withdraws it unless admitted. A hold goes back on the
stage plane as a typed refusal carrying the `HoldReason`s, each naming the
worker's host, and the worker's poll interval; the submitter offers the stage
to its other peers and asks the held one again after that interval, until
`--p2p-peer-wait` runs out, when the attempt fails as `EXECUTION_UNAVAILABLE`
naming every hold. On the task frame a hold is an error naming the holds. An
admitted task keeps its lease until it ends and runs as its class, on the GPU
devices the lease granted.

### Queue snapshot (#145)

Module `blut::queue` (P145-reader): one read-only `blut_types::queue::
QueueSnapshot` (schema `blut.queue/v1`) of the jobs on this host. How each
field is read is in docs/GENERAL_RUNNER.md "Queue view".

- `snapshot()`: every live job (running, queued, paused) at the current time.
- `snapshot_with(SnapshotOptions)`: `SnapshotOptions` is non-exhaustive, with
  `new()`, `with_all(bool)` (also the last `FINISHED_JOBS_SHOWN` (20) finished
  jobs), `with_job(id or unique prefix)` (that job only, live or finished; no
  match or several is an error) and `at_unix_ms(ms)` (measure elapsed times
  to a fixed time instead of the clock). Jobs come in submission order, live
  ones first.
- `queue::render`: the text forms. `COLUMNS` (`JOB`, `NODE`, `STATE`, `HELD
  BY`, `ELAPSED`, `ESTIMATE`, `RESOURCES`), `rows(&snapshot)` (one row per job,
  then one per node), `table(&snapshot)` (what `blut queue status` prints, with
  the pools), `frame(&snapshot, every)` (what `blut queue view` draws),
  `FOOTER`, `node_state_name`, `job_state_name` and `elapsed(ms)`.

CLI: `blut queue status [--json] [--all] [--job ID]` and `blut queue
view [--follow] [--interval 2s]`. `--json` prints the snapshot; the text is
the `render::table`. `view` prints one frame, or with `--follow` clears the
terminal with `ESC[2J ESC[H` and redraws every `--interval` (at least 200 ms)
until Ctrl-C. Neither pauses nor cancels; the view's footer names `blut pause`
and `blut cancel`.

The sidecars (P145-ui) show the same snapshot, through `snapshot_with` only:

- blut-tui: the Queue view (`Q` from the console or the cockpit; Esc or `b`
  returns). Its table has the `render::COLUMNS`, with the cells of
  `render::rows`. Long HELD BY, RESOURCES and NODE cells are cut in the
  table and shown whole for the selected row below it. `a` adds the finished
  jobs, `r` reads again, and while the view is open it reads on every refresh
  tick. `p` pauses the selected node (or, on a job row, the whole job), `u`
  unpauses it, and `c` cancels its job. Each asks first, and only `y` (or
  `Y`) goes ahead; every other key leaves the job as it is. They call
  `blut::pause::pause_job` (reason `paused from blut tui`), `unpause_job` and
  `jobs::cancel_job` with `blut cancel`'s 10 s grace, on a blocking thread;
  the outcome shows in the status bar. `blut tui --check` renders the view
  from a built-in sample and never reads the queue.
- blut-web: `GET /api/queue[?all=true][&job=ID][&format=json|text]`,
  token-gated like every `/api` read. It serves the `QueueSnapshot` JSON, or
  with `format=text` the `render::frame` that `blut queue view` prints. A job
  whose tenant is restricted (or unreadable) is left out, as from `GET
  /api/jobs`, and `job=` (an id or a unique prefix) is matched among the
  other jobs only: no match is a 404, a prefix of several a 400 that lists
  no ids. `GET /queue` is a static page with
  no data in it that reads the text form every 2 s with the bearer token typed
  into it. Both are read-only: pausing and cancelling from the web are
  deferred.

## Experiments (0.4)

Hidden until `0.4.0-alpha.1` is released: no command below is in the help, and all
of it may change (docs/EXPERIMENTS.md). Each package adds to its own subsection.

### EX-FND: foundation

| Item | Role |
|---|---|
| `blut_types::experiment` | The wire types: `ExperimentSpec`, `ArmSpec`, `ResolvedArm` (`spec`); `ScorecardBlock`, `ItemLine`, `Scorecard`, `ExpVerdict` (`score`); `champion`, `trial`, `ExpRecord` (`record`) |
| `blut_types::experiment::{preflight, headline}` | What a preflight found, with no field for a score; `headline(&ExpVerdict)`, the sentence every front end prints |
| `blut_types::cookbook` | Cookbook format v0.1 as data: `CookbookManifest`, `NodeDecl`, `CodeSnapshot`, `EnvSnapshot`, `NodeArgs`, `NodeOutputFile` |
| `blut::exp::ledger::{ExpLedger, ExpLedgerRead}` | `exp-ledger.jsonl`: `append`, `append_checked`, `update` (read, decide and append under one lock), `read` |
| `blut::exp::ids` | `scorecard_id`, `scorecard_key`, `verdict_id`, `evidence_digest`, `suite_hash`, `policy_hash`, `pins_digest`, `comparability_digest` |
| `blut::exp::fingerprint::arm_fingerprint` | The fingerprint of a config, without its seed and run name |
| `blut::exp::marker::{write_trial_marker, read_trial_marker}` | `<job>/trial.json` |
| `Cookbook::{eval_suites, metric_defs, experiment_hints}` | Defaulted methods with which a cookbook offers suites, describes metrics and says which stage makes the model. `Catalog::{suite, metric_def, experiment_hints}` look them up |
| `Cookbook::primary_metric`, `Catalog::{primary_metric, metric_maximizes}` (POL-compare) | A defaulted method with which a cookbook names a recipe's primary metric. `blut results` and `blut hpo run` use it when `--metric` is not given, and take the metric's direction from `metric_defs`. The engine names no metric of its own |
| `framework::{lru_prune_protected, PruneReport}` | A cache prune that keeps the given artifacts |
| `framework::track::{MetricSink, Fed}`, `StageContext::track`, `ExecCtx::with_run_env` | Where a stage's output lines go, and the variables the engine sets for its processes. Inert for now |
| `LineageDb::{open_read_only_at, metric_series_node}`, `framework::lineage::fold_metrics_at`, `model_registry::open_read_only`, `SnapshotOptions::without_history_ingest` | Reads that create and change nothing |
| `registry_args::{ResolvedHandles, ModelResolution}` | `ResolvedHandles.models`: what `model://` handles pointed at. Empty until EX-alias-core |
| `run_ledger::{DatasetPin, Record::run_started}` | New optional fields of `run_started`, and a constructor that leaves them unset. `LedgerRead.unknown` counts lines of a later version |
| `commands::spec::CommandSpec::checkpoint` | A command node with `checkpoint = true` gets `BLUT_CHECKPOINT_DIR` and `BLUT_RESUME` |
| `commands::node::output::{read_output_file, model_path}` | Where the model is in a node's output or a recipe's checkpoint |
| `blut::cookbooks` | Cookbooks from a manifest. `install::read_installed` works; the rest is CF-manifest's and CF-catalog's |
| `node`, `node_gpu`, `node_to_eval_report` | The engine stages that run a node and that turn its raw scores into an eval report. Not registered before SA-node |
| `cli::launch_trial_plan` (crate-private) | The only way a trial is launched. Its doc comment is the trial ticket contract |

The `blut-stats` crate holds the statistics. It exports `ALGO`, the version a
verdict records, and nothing else yet.

### EX-stats

The `blut-stats` crate (no I/O, no clock, no environment; the same bits on every
platform):

| Item | Role |
|---|---|
| `blut_stats::evaluate(set, champion, challenger, declared_comparability, look) -> Result<Evaluation, StatsError>` | The comparison. `Evaluation {metrics, seeds, decision, level, family_size, alpha_effective, rng_seed, resamples, consumes_look, notes}`; an error only when nothing can be compared (a bad policy, a seed or a champion config seed listed twice) |
| `blut_stats::{SeedEvidence, SeedOutcome, ArmEvidence, ChampionEvidence}` | What it compares: each seed's outcome (`scored`, `early_stopped`, `diverged`, `missing`), scorecard and item tables; the arm's declared seeds, `control` and `family_size`; the champion's checkpoint and one seed per (config fingerprint, seed) |
| `blut_stats::ItemTable::parse_jsonl` | An items file, checked: sorted unique ids, finite numbers, no negative weight |
| `blut_stats::seed_permutation(a, b, Alternative, resamples, seed)` | The seed-level permutation test on its own, for `exp ledger compare` |
| `blut_stats::{paired, seeds, holm, bootstrap, needs, normal, rng, special}` | The parts: the paired sign-flip test, the seed test, Holm, intervals, sample sizes, the normal distribution, the random streams and the `libm` wrappers |
| `blut_stats::ALGO` | `blut.exp.stats/v1`. Any change to a number it returns bumps it (conflict rule 17) |

### EX-overlay

| Item | Role |
|---|---|
| `config::overlay::apply_arm(base, set, overrides, trial, schema, allow_open_paths)` | An arm's arguments: trial keys removed, `[set]` merged, overrides applied in order, trial, fixed and locked keys refused, `trial.fixed` applied last. Returns `Applied {args, deltas, unchecked, touched}` or every `OverlayError` |
| `config::overlay::{merge_tables, apply_overrides}` | The merge (tables merge, everything else replaces) and the strict overrides on their own; `apply_overrides` returns `Touched {paths, unchecked}` |
| `config::overlay::{OverlayError, OverlayErrorKind}` | One problem: its kind, its dotted path and a message that says what to write instead |
| `recipes::recipe::schema_path_status(schema, path)` | `PathStatus::{Known {ty}, Unknown {suggestion, accepted}, Open}` for a dotted path, through `$ref`, `allOf`, `anyOf` and `oneOf` |
| `recipes::recipe::{ArgType, ArgKind}` | The type `Known` reports: its kind, whether `null` is allowed, and a list's item type |
| `recipes::recipe::validate_args_deep(schema, args)` | The shallow check's rules at every depth; every problem, by dotted path |

`recipe run --set`, partitions and the cookbook prefill keep their lenient
reading; docs/EXPERIMENTS.md §9 "EX-overlay" compares them.

### EX-spec

| Item | Role |
|---|---|
| `exp::spec::{parse_experiment, load_experiment}` | Read `experiment.toml` strictly into an `ExperimentSpec`; the error, `SpecErrors {file, errors}`, lists every problem with its line |
| `exp::spec::validate(spec, dir, registry)` | Check it against this binary's cookbooks: `Checked {errors, warnings}` |
| `exp::spec::{parse_arm, load_arm, check_arm}` | Read an arm file strictly, and check it against its experiment |
| `exp::spec::{arm_path, arm_paths, space_paths}` | `arms/<arm>.toml` or `arms/<arm>/arm.toml` (never both), and `spaces/*.yaml` |
| `exp::spec::{find_spec_dir, SpecSearch, FoundSpec, SpecSource}` | Where a spec directory is: `--dir`, `$BLUT_EXP_DIR`, walking up to the git root, the last declaration, `~/.config/blut/experiments` |
| `exp::spec::{suite_canonical, suite_canonical_with, suite_hash, policy_hash}` | The one suite hash: `dataset://` handles by manifest sha256 (or hashed `--offline`), stage schema versions, or a `score` suite's pins |
| `exp::spec::{declared, declared_with, latest_declared}` | The `experiment_declared` record of a spec, and the latest one in a ledger |
| `exp::spec::{project_root, recipe_stages, script_model_stage, tenant_key}` | A script's project folder, the stages `model_stage` may name, `exp-<exp>.train`, a tenant as records hold it |
| `blut exp init` (hidden) | Write `experiment.toml` for a recipe, a script or a command, check it, and declare the experiment. It claims no model name |

### EX-track-wire

The trainer-to-engine metric wire, CONTRACT.md revision 1.2 (§9 to §12). Wasm-safe;
nothing in the engine calls it yet.

| Item | Role |
|---|---|
| `blut_types::track::classify_line(&str) -> TrainerLine` | What one output line is: `Contract`, `Status` (a §1 control line, bare or behind `BLUT_STATUS`), `Metric`, `Params {params, restricted}`, `Summary {values, restricted}`, `Identity {identity, restricted}`, `Error` (never progress), `Tqdm {current, total}`, `Malformed {prefix, reason}` or `Plain`. `restricted` is the payload's `data_class` mark (`trust::line_marked_restricted`), read before the payload is reduced. Bare `NaN`, `Infinity` and `-Infinity` tokens are read as strings. Never panics |
| `TrainerLine::{measurement, to_track}` | A control or metric line as coordinates and values (`Measurement`); the record the tracker keeps of a line, read at a given time from the node a `TrackStamp` names, numbering metric points |
| `blut_types::track::{TrackLine, MetricPoint, ParamRecord, SummaryRecord, IdentityRecord, GapRecord}` | The lines of `<job>/track/*.jsonl`, tagged by `kind` (`metric`, `params`, `summary`, `identity`, `gap`). Each but `gap` has `restricted` (CONTRACT.md §11): `new` makes it `true`, `with_restricted` sets it, and a line without the field reads as `true` |
| `blut_types::track::{MetricValue, NonFinite, MetricSource, ParamOrigin, TrackIdentity}` | A value: a number or `"nan"`, `"inf"`, `"-inf"`; where a point and a parameter came from; the run ledger's identity keys |
| `blut_types::track::{PREFIXES, STATUS_KINDS, COORDINATES, TRACK_VERSION}`, `*_PREFIX` | The wire's names. `step`, `epoch` and `total` are coordinates and never metrics |
| `blut_types::track::{ENV_TRACK, ENV_NODE_IDX, ENV_STAGE_NAME, ENV_RUN_DIR}` | The variables CONTRACT.md §10 adds beside EX-FND's |

`scripts/contract_lint.py --stream` accepts every 1.2 prefix, string non-finite
values and metric-only streams, and fails an invented `BLUT_` prefix or a bare
`NaN`.

### EX-runrec

| Item | Role |
|---|---|
| `run_record::{start_run, LaunchFacts}` (crate-private) | Write a launch's `RunStarted` when it is a run: `recipe run`, `plan run`, `hpo run`, or run facts with the role `train` |
| `run_record::{finish_run, OutcomeSrc}` (crate-private) | The terminal state write: `RunEnded` once per run (outcome, tier, finite headline metrics), then the state |
| `run_record::resume_run` (crate-private) | A `plan resume` attempt: `<job>~a<n>` with its parent, and its processes' variables |
| `recipe run --intent`, `plan run --intent` (hidden) | `smoke`, `probe` (default) or `campaign`, as the run ledger records it |
| `<job>/trial.json` | Written for every launch whose run facts name a whole trial, any role; never for a preflight |
| `<job>/run_attempt` | The `plan resume` attempt in progress, from 2; absent before the first resume |

`Record::RunStarted` lines now carry the optional `experiment`, `seed`, `arm`, `trial`,
`parent_run_uid`, `attempt`, `datasets`, `code_identity`, `host` and `track` fields
when known; a 0.3 reader ignores them.

### EX-alias-core

| Item | Role |
|---|---|
| `model_registry::{AliasClass, classify_alias}` | `Open`, `Governed`, `Champion` or `Arm {arm, seed}`. `promote`, `promote_governed` and `rollback` refuse the reserved two |
| `model_registry::{claim_name, name_owner, claimed_name}` | The one-to-one claim of a model name by an experiment |
| `model_registry::{ModelOrigin, record_origin, origins}` | Which job produced a hash, and where it is |
| `model_registry::{register_arm_model, ArmRegistration}` | Register a trial's checkpoint and point `arm.<arm>.s<seed>` (and, for seed index 0, `arm.<arm>`) at it, in one transaction |
| `model_registry::{list_pointers, PointerRow, history_records, MoveRecord}` | Every pointer; an alias's trail with actor, reason and evidence |
| `model_registry::{champion_gate, ChampionEvidence}` | The pure decision whether evidence may move `@champion` under a policy |
| `model_registry::{promote_champion, rollback_champion, ChampionExpectation, ChampionMove, ChampionMoveError}` | Champion moves as a compare-and-swap; `StaleVerdict` when the champion moved since the caller looked |
| `model_registry::{current_champion, ChampionState, champion_stack_hashes}` | The champion with its pins, generation and `external` flag; every checkpoint on a champion stack |
| `model_registry::parse_model_path_uri` | `model-path://<name>@<alias>` |
| `exp::aliases::{on_train_end, on_train_end_in}` | Register the declared model node of a finished train job |
| `exp::aliases::{model_status, ModelStatus}` | `Unverified`, `Scored`, `Verdict(decision)`, `Champion`, `Archived` or `External`, derived |

`registry_args` records every `model://` and `model-path://` handle in
`ResolvedHandles.models`, with a status for reserved aliases, and refuses an
arm's unverified checkpoint when the experiment's `use_policy` says so.

### EX-view

| Item | Role |
|---|---|
| `blut_types::experiment::view` | The views every front end shows: `ExpList`, `ExpSummary`, `ChampionView`, `VerdictBrief`, `ExpBoard`, `PolicyRow`, `BudgetView`, `ArmRow`, `ArmStatus`, `TrialRow`, `TrialState`, `HeadlineMetric`, `TrackerLink`, `CurveSet`, `CurveSeries`, `CurvePoint`, `ScorecardDiff`, `DiffRow`, `VerdictHistory`, `VerdictEntry`, `ChampionChangeRow`; their schema tags and `RECONCILE_HINT` |
| `exp::view::{list, board, curves, scorecard_diff, verdicts}` | The one reader: each takes `Sources` and `ViewOptions` and returns a view, `None` for an experiment that is absent or withheld |
| `exp::view::{list_export, board_export, curves_export, scorecard_diff_export, verdicts_export}` | Each view's export form, which also takes the `export::ExportBoundary` and leaves out a trial whose job, a scorecard whose checkpoint or eval job, a verdict whose champion, scorecard or seed's trial, and a preflight whose job it withholds, before any row, state, count or sum is drawn (docs/EXPORT_BOUNDARY.md) |
| `exp::view::{Sources, ViewOptions}` | Where it reads (`Sources::from_env`), and for whom: `for_tenant`, `export` (fail closed), `at_unix_ms`, `without_queue`, `all_revisions` |
| `exp::view::{hold_name, trial_state_from_queue, trial_state_from_outcome, downsample, CURVE_POINTS}` | The rules the views apply: hold names, trial states, curve downsampling |
| `exp::render` | The text forms: `COLUMNS`, `rows`, `arm_row`, `trial_row`, `verdict_rows`, `list_row`, `table`, `markdown`, `frame`, `list_table`, `curves_table` |
| `blut exp board\|list\|curves` (hidden) | The CLI, each with `--json` |

### EX-launch

| Item | Role |
|---|---|
| `exp::unit::{spawn_driver, SpawnResult}` | Start a trial's driver as a transient user unit in its class's slice: `Spawned {unit}` or, for a live one, `AlreadyLive {unit}` |
| `exp::unit::driver_unit_name` | `blut-trial-<exp8>-<trial>`, sanitised and capped |
| `exp::unit::{linger_enabled, user_bus_available}` | Whether lingering is on (a file check) and the user manager answers |
| `exp::unit::{SYSTEMD_RUN_ENV, UNIT_PREFIX}` | `BLUT_SYSTEMD_RUN`; `blut-trial-` |
| `blut plan run\|run --wait unlimited` | Wait for host admission without limit; recorded as `wait_unlimited` in `launch.json` |

### EX-notify

### EX-budget

| Item | Role |
|---|---|
| `exp::budget::{project, NodeEstimateInput, ProjectionRequest, Projection, ProjectionSource}` | A job's expected GPU time: arm p80, preflight estimate × 1.2 (train), champion p80, node history, declared timeouts; `Unknown` only under an unlimited budget |
| `exp::budget::{BudgetState, check, reserve}` | Spent, live reservations and queued projections of one experiment; the refusal; a `TrialStarted` checked and appended under the ledger lock |
| `exp::budget::{node_ceiling, Ceiling, CeilingSource, outcome_for_timeout, script_timeout_ms}` | Per-node reservation and hard ceiling in wall-ms; `budget_exhausted` or `timed_out`; a script's default timeout |
| `exp::budget::{check_usd, UsdContext, BudgetRefusal}` | The money check through `cost::budget_guard`, only with `usd` set; a refusal with its hint |
| `exp::budget::{gpu_ms_of_job, preflight_estimate_ms, host_history, gpu_ms_limit, gpu_ms_of_wall, wall_ms_ceil, wall_ms_floor, p80}` | GPU time a job used, net of pauses; the unit conversions |
| `cost::projected_micros` | The price of GPU-ms at a GPU-hour rate, rounded up |

### EX-stop

| Item | Role |
|---|---|
| `exp::stop::ReferenceCurve::{from_jobs, from_series, at, seeds, is_empty}` | The champion config's training curve of one metric from the lineage store, by budget key; at budget `b` each seed's last point at or before `b`, within one reporting interval |
| `exp::stop::ChampionStop::{new, decision_cell}` | The `ControlPolicy` that stops a challenger's train nodes behind the curve by the margin, percentile or ASHA rule; the metric's `Direction` is passed in |
| `exp::stop::DecisionCell::{new, get}` | The `StopDecision` the policy wrote, read by the driver to tell an early stop from another prune |
| `exp::stop::disabled_reason` | Why early stopping is off for a trial that asked for it: no champion curve, a changed invariant key, a model stage that reports no steps |

### EX-score

| Item | Role |
|---|---|
| `artifacts::EvalReport::{new, scorecard_block}` | Build a report without a struct literal; read its `blut.scorecard` block (`None` without one, an error for a malformed one). No field or `SCHEMA` change |
| `exp::scorecard::{from_eval_job, from_eval_job_at}` | The scorecard of an eval job: its subject from `trial.json`, its `eval.report` blocks merged, `blut.eval_code` added, item files checked and kept; without a block, the job's final metrics, each opaque over one item |
| `exp::scorecard::{record, record_at, RecordResult, find_by_key}` | Append a scorecard unless its key holds one (D13): `Recorded {id}`, `Existing {id}` or `Conflict {existing_id}`; `scorecard_id()` is the one that counts |
| `exp::scorecard::ITEM_TOLERANCE` | `1e-6`, relative above 1: how far a mean may be from the mean of its items |
| `exp::items_store::{store, read, path, sha256_hex, ITEMS_DIR}` | Item files by digest under `<exp state dir>/items/<tenant>/`, written once, checked on every read |
| `exp::verdict::{evaluate, missing, record_if_complete, recompute, latest_recorded}` | The verdict on an arm now; the checkpoints it lacks a scorecard of; append it once complete, never twice for the same evidence; compute a recorded one again from the lines before it |
| `exp::verdict::{Sources, NotFound, Side, RescoreNeed, VerdictRecord, Recomputed}` | Where it reads (`Sources::from_env`); an experiment, arm or verdict that does not exist; what to rescore (side, seed, subject, location); what recording did; a recomputation with the paths that differ |
| `blut exp verdict`, `blut exp score` (hidden) | The CLI: exit 3 when not comparable, 1 when a recomputation differs or `ALGO` changed, 2 for a usage error |

`run_ledger::compare` returns `Indeterminate` for a value that is not finite;
finite input gives what it gave before.

### EX-arms

| Item | Role |
|---|---|
| `exp::arms::{ArmContext, ResolveOptions, ArmErrors}` | An experiment with its spec directory, ledger and stores; how to resolve (`control`, `revive`, `resolve_uris`, `offline`); every problem and warning |
| `exp::arms::{resolve, resolve_named}` | The checks every arm passes (docs/EXPERIMENTS.md §9 "EX-arms"); `Ok(ResolvedArm)` or every problem |
| `exp::arms::{resolve_replicate, resolve_bootstrap, EngineArm}` | The engine's `champion-r-<fp12>` and `champion-0`, with the file they would have |
| `exp::arms::{created_record, sha256_hex}` | The `ArmCreated` that `exp submit` appends at the first enqueue: `None` when registered, the next revision while no trial counts, else a refusal naming `arm rebase` |
| `exp::arms::{draft, write, rebase, next_name, arm_text, NewRequest, ScriptSource, Draft}` | `arm new` and `arm rebase` as a library: the checked file, written with `create_new`; `Draft::report` is the `--json` output (`blut.arm-new/v1`) |
| `exp::arms::{set_state, StateChange, revisions, revision, registered, disposition, state_name, trial_status, default_author}` | Kill, park and revive (registering a file-only arm first), and the arm's records |
| `exp::parent::Parent` | What an arm starts from: the filled `ParentRef`, the target, the arguments without trial keys, the parent arm's record |
| `exp::diff::{diff, leaf_deltas, render_deltas, ArmDiff, CodeChange}` | What differs from the parent and from `@champion` (drift rows), and a script arm's code, data and packages |
| `blut exp arm new|list|show|diff|check|kill|park|revive|rebase` (hidden) | The verbs. `check` exits 0, 1 (preflight failed) or 2 (refused) |

### EX-track-store

The engine's store of the CONTRACT.md §9 lines (docs/EXPERIMENTS.md §9).

| Item | Role |
|---|---|
| `framework::track::MetricSink::feed_line` | Classifies one output line: a control or `BLUT_METRIC` line goes out as a `StageStep` and is recorded; a progress bar goes out as `StageStep {step, total}` at most once a second; `BLUT_PARAMS`, `BLUT_SUMMARY` and `BLUT_IDENTITY` are recorded; `BLUT_ERROR` is returned. Blocks while the job's writer is 8192 records behind |
| `framework::track::{TRACK_DIR, METRICS_FILE, PARAMS_FILE}` | `<job>/track/metrics.jsonl` (metric points, summaries, the gap line) and `track/params.jsonl` (params, identity), created on the first record |
| `framework::track::{ENV_TRACK_MAX_MB, DEFAULT_TRACK_MAX_MB}` | `BLUT_TRACK_MAX_MB`, default 2048: the cap of both files; past it one `gap` line says how many records were left out |
| `framework::track::{CHANNEL_CAPACITY, FLUSH_INTERVAL, FLUSH_LINES, BAR_INTERVAL}` | 8192 records, 250 ms, 256 records, 1 s |
| Per-node variables | `BLUT_TRACK=1`, `BLUT_NODE_IDX`, `BLUT_STAGE_NAME`, `BLUT_RUN_DIR`, after the launch's `BLUT_RUN_UID`, `BLUT_JOB_ID`, ... (engine keys win) |
| `framework::lineage::fold_metrics_at` | Reads a node's points from the track file when it has any, else from `status.jsonl`; `wall_unix` = `at_ms / 1000`; a point without `step` goes at the node's latest step, and its epoch under the metric `epoch` (`lineage::EPOCH_METRIC`) |
| `framework::lineage::fold_params_at` | The track file's params as `lineage_db::ParamRow`s |
| `lineage_db::{ParamRow, LineageDb::record_params, LineageDb::params}` | The additive `params` table: `(job_id, node_idx, key, origin)` with the value as JSON and the stage; node `-1` is job-wide |
| `lineage_db::LineageDb::{record_node_stages, metric_series_stage, final_metrics_stage}` | The additive `node_stages` table, and series and finals of one stage's nodes. `SCHEMA_VERSION` stays 5 |

### EX-model-cli

The CLI only; no new library items.

| Item | Role |
|---|---|
| `blut model list [--tenant] [--name] [--experiment] [--json]` (hidden) | Every pointer with its class, status and origin |
| `blut model show <hash\|model://…> [--json]` (hidden) | One checkpoint: origins, pointers, `card_hash`, the verdicts citing it |
| `blut model resolve\|history --json` (hidden flag) | The hash with class and status; the trail with actor, reason and an evidence summary. The text output is unchanged |
| `blut model promote` | Refuses `champion` and `arm.*` before any gate runs, naming `blut exp promote\|rollback` |

### EX-champion-ops

| Item | Role |
|---|---|
| `exp::champion::{apply_policy, PolicyOutcome}` | What the promotion policy does with a recorded verdict: `Promoted`, `AwaitingApproval`, `StaleVerdict`, `Refused` or `NoAction`. Idempotent per verdict |
| `exp::champion::{promote_manual, rollback, RolledBack, reject, Rejected}` | A person's moves: promote on the arm's newest verdict (`Approved`, or `Override` against reject or indeterminate), roll back one step, close an arm on its verdict |
| `exp::champion::{bootstrap, repin, resolve_model_ref, ModelRef}` | The first champion from a hash, `job:<id>` or `model://`; the champion pinned to a new suite |
| `exp::champion::{card, alias_of}` | The model card of an alias's checkpoint, with its experiment section and pointers |
| `exp::champion::{Sources, OpError}` | Where the records are (`Sources::from_env`); why an operation did not happen, which the CLI maps to exit 2, 3 or 1 |
| `exp::reconcile::{reconcile, ReconcileReport}` | Record the champion moves the ledger lacks (outside moves as `External`) and register lost train jobs' checkpoints |
| `exp::retention::{protected_content_ids_in, protected_snapshot_ids_in}` | What `blut cache prune` keeps for experiments, from explicit sources |
| `blut exp use\|promote\|reject\|rollback\|reconcile\|card`, `blut exp champion show` (hidden) | The CLI, each with `--json` |

### EX-trial

| Item | Role |
|---|---|
| `exp::trial::{trial_spec, trial_args, run_name}` | A trial's `TrialSpec` from its experiment, resolved arm and marker; its recipe args with `trial.fixed`, the seed and the run name `<arm>-s<seed>-<uid8>` set last |
| `exp::trial::{build_train_plan, build_train_plan_with, TrainPlan, NodeWorkload}` | The train plan: the model node by stage name or `node` id, the trial's needs and hard timeout on it alone, each node's workload key, GPU count and timeout |
| `exp::trial::{TrainInputs, filled_vram}` | What the host adds: `[queue.default_needs]`, the preflight's GPU memory, a default timeout (`TrainInputs::from_host`) |
| `exp::trial::{build_eval_plan, registry_subject}` | The plan that scores one subject; the subject an alias points at, located by its oldest origin |
| `exp::trial::{invocation_keys, plan_view, PlanView, NodeView}` | Each node's cache key, and a plan as `exp trial plan` prints it |
| `blut exp trial plan` (hidden) | Print a trial's train, eval or champion-eval plan, `--json` too |

### EX-tui

No public items: the Experiments view is internal to `blut-tui` and reads
`exp::view` and `exp::render`. `blut_tui::check` (`blut tui --check`) now also
draws its three levels from a built-in sample.

### EX-web

Routes of the `blut-web` sidecar (preview, may change). Each is token-gated
like every `/api` read, takes `format=json|html` and `tenant=T`, and serves the
`blut_types::experiment::view` struct named or a server-rendered HTML fragment.

| Item | Role |
|---|---|
| `GET /api/exp` | `ExpList` of the experiments the web shows |
| `GET /api/exp/{exp}` | `ExpBoard` |
| `GET /api/exp/{exp}/runs` | The board's arms (`[ArmRow]`); the HTML is the runs table |
| `GET /api/exp/{exp}/arms/{arm}/curves[?metric=M]` | `CurveSet`; the HTML is one SVG per metric |
| `GET /api/exp/{exp}/arms/{arm}/scorecard` | `ScorecardDiff` |
| `GET /api/exp/{exp}/verdicts` | `VerdictHistory` |
| `GET /exp?e=<exp>&arm=<arm>` | The page, without a token: static, polls the fragments every 5 s |

An experiment of a restricted or unparseable tenant is the same 404 as an absent
one; a bad name is 400; any method but `GET` is 405.

### EX-sdk-track

`blut_sdk.track` (Python, stdlib only, preview): a wandb-style subset that prints
CONTRACT.md §9 lines under BLUT and writes the §11 records standalone
(docs/EXPERIMENTS.md §9).

| Item | Role |
|---|---|
| `init(project=None, config=None, *, name, group, job_type, tags, notes, id, resume, dir, mode) -> Run` | Start a run and make it `track.run`. Under BLUT (`BLUT_TRACK=1`) prints `BLUT_CONTRACT 1` and the config as `BLUT_PARAMS`; `Run.id` is `BLUT_JOB_ID`, `Run.dir` is `BLUT_RUN_DIR`. Standalone writes `<dir or ./blut-runs>/<uid>/track/{metrics,params}.jsonl`. `mode="disabled"` and `RANK` other than 0 record nothing |
| `log(data, step=None, commit=True)` | One `BLUT_METRIC` line per committed step. `/`-flattened, booleans dropped, non-finite values as `"nan"`/`"inf"`/`"-inf"`, non-numbers skipped with one warning per key; `step`, `epoch`, `total` are coordinates, `kind` and `phase` labels; a step not above the last committed one is warned about and dropped |
| `define_metric(name, step_metric=None, *, summary=None, goal=None) -> MetricDefinition` | `summary` (`min`, `max`, `mean`, `last`, `first`, `none`) fills the summary at `finish` for the metrics `name` (a glob) matches, unless the program set the key |
| `Run.config` (`track.config`) | `Config`: a mapping whose `update`, `[k] = v` and `.k = v` print `BLUT_PARAMS` of what changed |
| `Run.summary` (`track.summary`) | `Summary`: a mapping printed once, as `BLUT_SUMMARY`, at `finish` |
| `identity(**fields)` | `BLUT_IDENTITY` of the run ledger's identity keys; other keys and wrong types are warned about and dropped |
| `finish(exit_code=None, quiet=None)` | Commit held values, print the summary, close the run; also run at exit |
| `TrackWarning` | The warning category of everything the module drops |

### EX-driver

| Item | Role |
|---|---|
| `exp::driver::{drive, DriveOptions, Driven}` | Run one trial to its end under `<exp state>/<exp>/trials/<trial>.lock`: startup recovery, the gates, train and eval jobs, the classifier, scorecards, verdicts and the promotion policy; detached, the chain of next drivers. `Busy`, `Waiting` (paused, cancelled, awaiting approval or the first champion) and `Refused` record nothing more |
| `exp::driver::run_trial` | The same in this process with no chain, for `exp submit --foreground` (EX-submit) |
| `exp::driver::{classify, JobFact, Classified, Next, ClassifyCtx, error_fact, usage_fact, Usage}` | The classifier table of docs/EXPERIMENTS.md §9 "EX-driver" as a pure function, and what a launch error or a node's `usage.json` says |
| `exp::driver::{Preflighter, HostPreflight, preflight_refusal}` | The preflight gate's seam and the refusal a failed record gives |
| `exp::driver::{Promoter, HostPromoter, run_trial_with, drive_with}` | The promotion policy's seam (public): `HostPromoter` is `champion::apply_policy`; tests pass their own to stop a driver between recording a verdict and applying it, or to move the champion first. A verdict on record whose policy a killed driver never applied is applied by the next driver, and moves the champion once |
| `blut exp trial run EXP TRIAL [--tenant T] [--foreground]` (hidden) | The body of a trial's unit (`exp::unit::spawn_driver`). Exit 0 once something was recorded, when another driver holds the trial, or when it waits; non-zero only when nothing could be recorded |
| `broker::recover` | A job of an earlier boot whose directory has `trial.json` relaunches its trial's driver in the trial's unit, not `plan resume` |

### EX-sweep

| Item | Role |
|---|---|
| `exp::generate::{plan, write, Sweep, Skipped}` | `arm sweep` as a library: every candidate resolved through the strict overlay before anything is written; `Sweep::report` is the `--json` output (`blut.arm-sweep/v1`) |
| `exp::generate::{SweepRequest, SweepSource, Algo}` | What a sweep draws from: Hydra axes, or a `SearchSpace` and `random`, `grid`, `tpe`, `gp` or `mvtpe` (`Algo::parse` refuses the schedulers) |
| `exp::generate::{import, ImportRequest}` | `arm import`: one arm from a trial of an HPO job |
| `exp::generate::{derive_seed, SWEEP_REPORT_SCHEMA, DEFAULT_PREFIX, DEFAULT_GRID_LEVELS, SCRIPT_REFUSAL, SCHEDULERS}` | The sampler's seed from `--seed`, the space and the arms generated before; the defaults and refusals |
| `hpo::space::SearchSpace::dim_paths` | The dimensions' argument paths, in sampling order |
| `blut exp arm sweep|import` (hidden) | The verbs; exit 0, or 2 for a refused space, algorithm, path, cap or arm |

### EX-sinks-core

The tracker sidecar `crates/blut-track` (standalone, not published) and the
engine's hidden `blut exp link` (docs/TRACKING.md, docs/EXPERIMENTS.md §9).

| Item | Role |
|---|---|
| `blut exp link --run-uid R [--root-run-uid ROOT] --sink S --sink-kind K --external-id ID [--url U] [--experiment E] [--tenant T] [--json]` | Hidden. Appends one `tracker_linked` record under the ledger lock; the same (tenant, root run, sink, external id) is a no-op, another external id for the same (tenant, root run, sink) is refused (exit 1); bad names exit 2 |
| `blut track run [--once]`, `sync [--run JOB] [--all]`, `status [--json]`, `doctor` | The sidecar's commands; exit 0, 1 (a poll had errors) or 2 (config or flag) |
| `blut_track::config::TrackConfig` | `track.toml` (`--config`, `$BLUT_TRACK_CONFIG`, `$XDG_CONFIG_HOME/blut/track.toml`): `[track]`, `[[track.sink]]` (`kind = "mlflow"`), `[[track.route]]`; `deny_unknown_fields` throughout; tokens are `SecretRef`s |
| `blut_track::Poller::poll_once(&PollOptions) -> PollReport` | One poll: route, open, link, send, close |
| `blut_track::sinks::{Sink, deliver, Cleared, Custody, Boundary}` | Every sink call needs a `Cleared` that only `deliver` makes, after the custody check |
| `blut_track::sinks::mlflow::MlflowSink` | MLflow over REST: `experiments/get-by-name\|create`, `runs/search\|create\|get\|log-batch\|update` |
| `blut_track::state::State` | `track-state.json` (0600, atomic), keyed by (root run, sink) |

### EX-submit

| Item | Role |
|---|---|
| `exp::submit::{submit, SubmitRequest, Start}` | `exp submit` as a library: resolve the arms, check the suite against the champion's pins, count seeds, build each train plan dry, project the budget and append everything under one lock; then start drivers detached (up to `max_parallel`, default `DEFAULT_MAX_PARALLEL` = 4, round-robin), in the foreground, or not at all (`Start::Queued`). Returns `blut_types::experiment::SubmitReport` |
| `exp::submit::{approve, cancel, pause, unpause, resume}` | `exp approve\|cancel\|pause\|unpause\|resume` |
| `exp::submit::{champion_set, champion_train, champion_rescore, champion_replicate}` | `exp champion set <ref>` (a scorecard sets it now; `job:<id>` adopts the job as `champion-0`'s train job), `champion set --train`, `champion rescore`, `champion replicate --seeds N` |
| `blut exp submit EXP ARM... [--seeds N] [--foreground] [--rerun --reason WHY] [--no-preflight] [--no-follow\|--follow] [--json]` | Exit 0, 1 when a trial was refused, 2 for a usage or spec error (nothing written) |
| `blut exp approve EXP TRIAL...\|--all [--foreground]`, `exp cancel\|pause\|unpause EXP [ARM]`, `exp resume [EXP\|--all] [--foreground]` | The queue verbs |
| `blut exp champion set EXP REF\|--train --reason WHY [--seeds N] [--no-preflight] [--foreground\|--no-wait]`, `champion rescore EXP`, `champion replicate EXP --seeds N` | The champion verbs; detached and followed on a terminal unless `--foreground` or `--no-wait` |

### EX-sinks-py

W&B and Trackio sinks for `blut-track`, through an embedded Python bridge
(docs/TRACKING.md, docs/EXPERIMENTS.md §9).

| Item | Role |
|---|---|
| `[[track.sink]] kind = "wandb"` | `name`, `python`, `project`, `entity`, `dir`, `sync = "never" \| "on-finish"`, `api_key` (a `SecretRef`, given as `WANDB_API_KEY`), `timeout_secs`. Offline; local unless `sync = "on-finish"` |
| `[[track.sink]] kind = "trackio"` | `name`, `python`, `project`, `dir` (`TRACKIO_DIR`), `server_url`, `space_id`, `token` (`HF_TOKEN`), `write_token`, `timeout_secs`. Local unless `server_url` or `space_id` is set |
| `blut_track::sinks::from_spec(&SinkSpec, state_dir)` | The sink a spec describes |
| `blut_track::sinks::bridge::{BridgeSink, BridgeSpec, BridgeKind, BRIDGE_PY, LIMITS}` | One child per sink, JSON lines over stdin/stdout, restarted once per request after a crash; `BridgeSink::probe` imports the library with no credentials |
| `blut_track::sinks::MetricOut::{seq, epoch}` | The line's `seq` (`None` for a summary value) and epoch |
| `blut track doctor` | Also checks each bridge sink's interpreter and that it imports `wandb` or `trackio` |

### EX-sdk-exp

`blut_sdk.Experiment` (Python, stdlib only, preview): a client that runs
`blut exp … --json` and returns its JSON (docs/EXPERIMENTS.md §9).

| Item | Role |
|---|---|
| `Experiment(name, binary=None, dir=None, *, tenant=None, timeout=300.0)` | The binary is the argument, else `$BLUT_BIN`, else `blut`. `dir` goes to `exp arm …` as `--dir`, and to the other verbs as `BLUT_EXP_DIR` (its parent) when the folder is named after the experiment |
| `arm_new(arm, *, hypothesis, …, dry_run=False) -> dict` | `exp arm new --json`: `blut.arm-new/v1` |
| `submit(arms, *, seeds, rerun, reason, no_preflight, foreground) -> dict` | `exp submit --no-follow --json`: the `SubmitReport` |
| `board(*, all_revisions=False) -> dict` | `exp board --json`: `blut.exp-board/v1` |
| `wait(arms=None, *, timeout=3600.0, interval=5.0) -> dict` | Polls `board` until no watched trial is in `UNFINISHED_TRIAL_STATES` |
| `verdict(arm, *, recompute=False) -> dict` | `exp verdict --json`: `blut.exp-verdict/v1` with `headline` |
| `use(arm=None, *, seed=None) -> dict` | `exp use --json` |
| `ExperimentError`, `NotComparable` (exit 3), `SubmitRefused` (exit 1), `WaitTimeout` | The errors; each keeps `argv`, `returncode`, `stdout`, `stderr` and the JSON printed |

### CF-manifest

The cookbook format v0.1 (docs/COOKBOOK_FORMAT.md). Pure functions over files: nothing here starts a process.

| Item | Role |
|---|---|
| `cookbooks::manifest::{load, load_checked, parse}` | Read `blut-cookbook.toml` into a `CookbookManifest`; `Loaded {manifest, warnings}`, or `ManifestErrors {file, errors}` listing every problem with its line. `READS` lists the schemas this binary reads |
| `cookbooks::manifest::{validate_node, DeclSite}` | Every finding about one node declaration; `DeclSite::Experiment` also accepts absolute and `~/` data paths |
| `cookbooks::manifest::parse_args_table` | An `args` table, full or short form, or every error in it |
| `cookbooks::argv::{render, Bindings, CALL_STUB}` | The command line of a node declared with `run` or `call` |
| `cookbooks::argv::shell_line` | That line quoted for a POSIX shell, for display |
| `cookbooks::schema::args_schema` | The declared arguments as an args schema that `validate_args_against_schema` checks |

### SA-snapshot

### SA-node

The stages that run one node (docs/EXPERIMENTS.md §9, SA-node).

| Item | Role |
|---|---|
| `commands::node::stage::{NodeStage, NodeGpuStage}` | The stages `node` and `node_gpu`: args `NodeArgs`, input `Upstream`, output `NodeOutput`. Placement `Restricted`; a smoke run is not cached |
| `commands::node::stage::exit_code` | The exit code of a node's failed process, if it exited |
| `commands::node::stage::{WATCH_OPENS, ENV_OPENS, OPENS_FILE}` | The smoke run's `sitecustomize`, its log variable and file |
| `commands::node::output::NodeOutput` | Kind `node.output`: the output directory, its outputs by name, `hash_dir` of it; `primary()`, `port_path(port)` |
| `commands::node::adapters::{NodeToEvalReport, ItemsReportArgs}` | The stage `node_to_eval_report`: a `blut.items` output becomes an `eval.report` with a scorecard block and `items.jsonl` |
| `commands::node::recipe::{NODE_RECIPE_DEF, compile, scores_items}` | The recipe `node`: one node, and its report stage when it scores items |

### SA-script

### SA-score

### SA-diagnose

### SA-preflight

### CF-catalog

Installed cookbooks and the lowering of their nodes (docs/EXPERIMENTS.md §9, CF-catalog).

| Item | Role |
|---|---|
| `cookbooks::install::{add, update, remove, Added, Updated}` | Pin a folder and change `cookbooks.json` (written whole, under a lock). Nothing from the folder runs |
| `cookbooks::install::{ManifestCookbook, load_into, read_installed}` | An installed cookbook read from its pinned copy (`node`, `recipe`, `python_for`); load every entry into a `Catalog`, warning about broken ones |
| `cookbooks::install::{manifest_changes, manifest_sha256, short_id, RECIPES_DIR}` | What `update` prints; the manifest digest an entry records |
| `cookbooks::lower::{lower_for_check, lower_for_launch, has_cookbook_nodes, one_node_plan}` | A PlanSpec whose cookbook nodes are the stages `node`/`node_gpu` with `NodeArgs`: placeholders for a check, a probed environment and pinned inputs for a launch |
| `cookbooks::check::{check, Report, Finding, FORBIDDEN_DEPENDENCIES, RUN_LIMIT}` | `blut cookbook check`: the static checks, and with `run` the standalone run |
| `Catalog::{register_manifest, register_broken_manifest, manifests, manifest, broken_manifests, compiled_cookbook_names, compiled_stage_names}` | Installed cookbooks in the catalog, beside the compiled ones |
| `ResolvedStage::Manifest { cookbook, node }` | A name that resolves to a node of an installed cookbook. `ResolvedStage` now has a lifetime; `instantiate` refuses it with `NameError::CookbookNode` |
| `NameError::{Broken, CookbookNode}` | A name of an installed cookbook that could not be loaded; a cookbook node built by name |

### CF-examples

| Item | Role |
|---|---|
| `examples/cookbooks/{tinyclf,spikes}` | Complete cookbooks in format v0.1: a Python library and a Rust program, both usable without BLUT |
| `examples/script-arm` | A plain training script, a changed copy and a scoring function: the project of docs/FIRST_EXPERIMENT.md |
| `blut exp try FILE` (hidden) | Make an arm from a script and submit it in one command |

[docs/FIRST_EXPERIMENT.md](docs/FIRST_EXPERIMENT.md) takes that script to a
verdict; docs/GETTING_STARTED.md leads up to it from `blut run`.

## Scheduling track (0.4)

Hidden until `0.4.0-alpha.1` is released: no flag, key or command below is in
the help, and all of it may change (docs/HOST_SCHEDULING.md). Each package
adds to its own block.

<!-- SCH-FND:begin -->
### SCH-FND: foundation

| Item | Role |
|---|---|
| `blut_types::sched` | `TicketMeta`, `SupersedeTag`, `LeaseParentRef`, `CancelOrigin` (and `CANCEL_ORIGIN_FILE`), `PresenceState`, `PresenceView`, `QueuePolicyName`, `BackfillMode`; `normalize_project`, `supersede_key`; the `events.jsonl` kinds |
| `blut_types::trace` | `TRACE_SCHEMA`, `SIM_SCHEMA` |
| `blut_types::admission::HoldKind::{Presence, Dependency}` | External holds: the ticket keeps its place and reserves nothing |
| `blut_types::queue` | `QueueSnapshot.presence`; `QueueNode.{meta, cp_ms}`; `QueueEntry.{meta, estimate, cp_ms, timeout_ms, backfilled, parent, engine}`, each left out of the JSON when unset |
| `config::broker::{classes, policy, presence, protect}` | `[queue.class.<class>]` (with `admission`, an `AdmissionOverride`; `cpu_quota_from_needs` defaults to `false`); the `[queue]` scheduling keys (`policy`, `backfill`, `admission`, `unknown_estimate`, `reserve_depth`, `max_wait`, `weights`, `hybrid`, `fair_share`, `default_needs`, `supersede`); `[presence]` and `[protect]` placeholders |
| `config::broker::pools::{QueueConfig, UNTYPED_QUEUE_KEYS}` | The accessors of those keys; an unknown `[queue]` key is refused naming the closest typed key |
| `broker::HostConfigRefusal` | Every refusal of an objective or backfill mode this build does not implement |
| `broker::rules::{Metric::{SessionIdleSecs, SessionLockedSecs, RemoteSessions, Psi}, RuleNeeds}` | Data-only metrics (the live reader lands with S2a) and `[[rules]] needs = "gpu"` or `"cpu-only"` |
| `broker::host_admission::AdmissionQuery::{with_meta, with_estimate, with_cp_ms, with_timeout_ms, with_parent}` | What a node's ticket carries |
| `cancel_origin::{record, read, cancel_by_user}` | `<job_dir>/cancel_origin.json`, first writer wins |
| `pause::{PauseOrigin, PauseRecord::{origin, expires_unix_ms, event_reason}}` | Who paused a node; a 0.3 record reads as `Manual` |
| `jobs::NodeScope::class_settings` | The node's `[queue.class.<class>]` settings |
| `blut run` / `plan run` hidden flags | `--priority`, `--project`, `--supersede` (`--supersede-ref`, `--generation`), `--freezable`, `--after`, `--retain` |
| `blut host show / setup / presence`, `blut queue tick / install-tick / simulate / trace export / prune-jobs` | Hidden; each says `not implemented in this build (<package>)` |
<!-- SCH-FND:end -->

<!-- S1a-class-props:begin -->
### S1a-class-props: per-class unit properties

| Item | Role |
|---|---|
| `containment::CapSpec::{cpu_idle, oom_score_adjust, oom_policy}` and `with_cpu_idle`, `with_oom_score_adjust`, `with_oom_policy` | `CPUWeight=idle`, `OOMScoreAdjust=` (0..=1000), `OOMPolicy=`; rendered by the `systemd` backend only. A memory knob of `u64::MAX` is `infinity` |
| `containment::node_caps::apply_node_scope` (now public) | The caps of a node: the launcher's, then `[queue.class.<class>]`, then the node's needs, per backend kind |
| `containment::node_caps::IDLE_EXCEPT_WEIGHT` | 100: the weight of a node `idle_except` keeps off idle when the launcher gives it none |
<!-- S1a-class-props:end -->

<!-- S1b-host-show:begin -->
### S1b-host-show: `blut host show`

| Item | Role |
|---|---|
| `blut host show [--json]` (hidden) | Read-only report of the slices, the user manager's ancestors, systemd-oomd, IO schedulers and iocost, the transient `systemd-run` units in `app.slice`, the blut builds deciding in the host ledger and the engine-linked binaries, then findings. Exits 1 when a finding is an error |
| `blut.host/v1` | The `--json` schema; each finding is `{id, severity: info\|warn\|error, message, evidence}` (docs/HOST_SCHEDULING.md, S1b-host-show) |
| `blut.install-manifest/v1` | `$XDG_STATE_HOME/blut/install-manifest.json`: `binaries[]` of `{name, path, sha256, …}`, written by the H packages, read by `host show` |
| `$BLUT_SYSFS_ROOT` | Test seam: stands for `/sys`, in `blut host show` only |
<!-- S1b-host-show:end -->

<!-- S1c-host-setup:begin -->
### S1c-host-setup: `blut host setup`

| Item | Role |
|---|---|
| `blut host setup [--apply\|--undo] [--json]` (hidden) | Dry run by default: the plan of user-manager drop-ins `<unit>.d/50-blut-host.conf` for `[protect]`, with diffs, inert-control warnings, the printed-only root layer and `plan sha256:`. `--apply` and `--undo` need `yes` typed at a terminal; off a terminal exit 2, nothing written |
| `[protect."<unit>.slice"]` | `config::broker::protect::ProtectConfig`: user-manager slices only, properties from `protect::PROPERTIES`; `CPUQuota`, `AllowedCPUs` and non-slice units refused at parse |
| `blut.host-setup-plan/v1` | The `--json` plan (docs/HOST_SCHEDULING.md, S1c-host-setup) |
| `blut.host-setup/v1` | `$XDG_STATE_HOME/blut/host-setup.json`: what `--apply` wrote, read by `--undo` and by `host show` |
| `setup.drift`, `setup.missing` (error), `setup.applied`, `setup.unreadable` | `blut host show` findings for the recorded drop-ins |
<!-- S1c-host-setup:end -->

<!-- S2a-readings-rules:begin -->
### S2a: readings and rule filters

| Item | Role |
|---|---|
| `broker::rules::LiveReadings::{shared, cache_file, seams}` | Live readings shared host-wide through `<admission_state_dir>/readings.json` (`READINGS_CACHE_FILE`), reused for one poll interval; `LiveReadings::new(ttl)` stays per process |
| `broker::rules::{poll_interval, POLL_MS_ENV}` | `$BLUT_RULES_POLL_MS` over `POLL_INTERVAL` |
| `broker::rules::{RuleTarget, explain_for, evaluate_for, RuleVerdict::NotForNode}` | Check the rules for one node (class and resolved needs); `explain` and `evaluate` ask for a node that needs nothing |
| `broker::rules::Rule::{pools, with_pools, applies_to_node}`, `RuleNeeds::as_str`, `PsiResource::Irq`, `Report::node_needs` | `[[rules]] pools = [..]`; the `needs` filter applied; `irq` pressure |
| `broker::probe::{seams, allow_seams, Seams, SeamScope}` and `{LOGINCTL_ENV, PROC_PRESSURE_ENV, CGROUP_ROOT_ENV}` | The one reader of the test seams; `None` outside a `SeamScope` |
| `broker::probe::{psi, parse_psi, user_manager_cgroup, LOGINCTL_TIMEOUT}` | The PSI reader and its parts |
| `blut queue rules --pool NAME --gpu` | Hidden: the node `--explain` and `--eval` check |
<!-- S2a-readings-rules:end -->

<!-- S2b-presence-state:begin -->
### S2b-presence-state: presence and its admission envelope

| Item | Role |
|---|---|
| `config::broker::presence::PresenceConfig` | The typed `[presence]`: `tick_secs`, `away_idle_secs`, `busy_idle_secs`, `lock_away_secs`, `confirm_ticks`, `no_session`, `remote_is_present`, `present_if`, `pressure`, `present`, `away`, `freeze`; `is_enabled` (any key), `profile(state)` (away, else present), `from_toml` |
| `config::broker::presence::{ParticipationMode, Responsive, Window, BACKGROUND_PROFILE}`; `PresenceConfig.{mode, responsive, responsive_profile, background_profile, idle_takes_over, windows}` | `[presence] mode` (`auto`, `responsive`, `background`), `responsive` (`limited`, `paused`), `responsive_profile`, `background_profile`, `idle_takes_over`, `[[presence.windows]]` (`name`, `days`, `hours`, `responsive`): docs/PARTICIPATION.md P16 |
| `config::broker::presence::{PresenceProfile, PressureConfig, PressureSignal, PresentIf, GpuHold, FreezeConfig, NoSession}` | `[presence.profiles.present\|away]` (`classes`, `cpu`, `ram` (a size, or `"free"`: `PresenceProfile.free_ram_reserve`, P15), `ram_reserve`, `io`, `gpu`, `gpu_hold`, per-class GPU sub-caps), `[presence.pressure]` (session CPU PSI only), `[presence.freeze]` (`batch` only, no `on_overdue`) |
| `QueueSnapshot.presence` | Filled from `presence.json` and `presence_override.json` when `[presence]` is configured, read-only |
| `HoldKind::Presence` holds `presence.gpu` | The ledger's envelope: classes over the profile's GPU cap wait, keeping their place and reserving nothing. `presence.cpu` is no longer written (PT-CAP); `presence.ram` holds a capped class at a fixed `ram` or, with `ram = "free"`, at what is free less `ram_reserve` (P14, P15); `presence.paused` holds every new start of a capped class while responsive and paused (P16) |
| `blut host presence show [--explain] [--json] [--readings FILE]`, `set present\|away --for DUR [--reason TEXT]`, `clear`, `mode auto\|responsive\|background [--paused\|--limited] [--for DUR] [--reason TEXT]`, `mode --reset` | Hidden. `--explain --json` output replays as a readings file; `set --for` is required and at most 24h; `mode` writes `presence_mode.json` (`blut.presence-mode/v1`; result `blut.presence-mode-result/v1`). `show --json` carries `rule` (`by`, `why`, `mode`, `mode_source`, `paused`, `window`) and `precedence` |
| `sched::PresenceView.{rule, rule_why}`; `host show` participation `rule`; `blut.queue-tick/v1` `rule` | The rule that chose the profile (`override`, `window`, `mode`, `trigger`, `detection`) and why (P16) |
<!-- S2b-presence-state:end -->

<!-- S2c-tick-freeze:begin -->
### S2c-tick-freeze: the presence tick and opt-in freezing

| Item | Role |
|---|---|
| `blut queue tick [--dry-run] [--json]` (hidden) | One presence tick: writes `presence.json`, thaws presence freezes (away, calm, overdue), freezes at most one `--freezable` batch node under hot session CPU pressure (docs/HOST_SCHEDULING.md, S2c-tick-freeze). The only tick that honours the test seams |
| `blut.queue-tick/v1` | The `--json` schema: `dry_run`, `skipped`, `state`, `why`, `want_freeze`, `want_thaw`, `frozen[]` and `thawed[]` (`job_id`, `node_idx`, `reason`, `units`), `would_freeze`, `no_victim`, `errors` |
| `blut queue install-tick [--apply]` (hidden) | Prints `blut-presence.service` and `blut-presence.timer`, or writes them into `$XDG_CONFIG_HOME/systemd/user/`; never enables them |
| `contrib/systemd/blut-presence.{service,timer}` | The same units: a tick every 10 s once the owner enables the timer |
| `<admission_state_dir>/presence.lock`, `presence_tick.json` (`blut.presence-tick/v1`) | The tick's single-flight lock; its CPU samples and back-offs |
| `events.jsonl`: `presence_state`, `presence_freeze` (`rolled_back` on failure), `presence_thaw` (`reason`: `away`, `calm`, `overdue`, `off`), `presence_no_victim` (`reason`, `detail`) | What the tick did |
| Launches on the ledger | Tick in-process every `tick_secs` while `[presence]` is configured, on live readings only |
<!-- S2c-tick-freeze:end -->

<!-- PT-CAP:begin -->
### PT-CAP: participation caps on BLUT's slice

| Item | Role |
|---|---|
| `config::broker::presence::{SliceCaps, CpuShare, CpuCeiling, SIBLING_CPU_WEIGHT}` | A profile's `cpu` (`"40%"`, `"10-40%"`, CPUs), `ram`, `io`; `PresenceProfile.slice_caps`; `CpuShare::quota_pct(cpus)`, `floor_weight()` |
| `config::broker::presence::{CpuSet, parse_cpu_list, format_cpu_list, MAX_CPU}`, `SliceCaps.cpuset` | PT-PIN: a profile's `cpuset` (`"auto"`, a CPU list, `"off"` as `None`); `"auto"` by default in a non-`away` profile that caps the slice; CPU lists in kernel syntax, written back canonical (`16-18,20`) |
| `PresenceConfig.slice` (`[presence] slice`) | The slice the caps go on; default: the common parent of the capped classes' `[queue.slices]` |
| The presence tick | Reconciles the live slices with the profile in force: BLUT's own drop-ins `$XDG_RUNTIME_DIR/systemd/user.control/<slice>.d/40-blut-participation-<Property>.conf` (`AllowedCPUs` (PT-PIN), `CPUQuota`, `CPUWeight`, `IOWeight`, `MemoryHigh`, then `MemoryMax` once usage fits under the limit the slice shows), each naming its owner state directory, written or removed, then one `systemctl --user daemon-reload` (`$BLUT_SYSTEMCTL` in tests); a lift removes the drop-in, never writes `infinity`; drop-ins on other slices that no ticking BLUT holds are lifted, with `[presence]` on or off; another ticking BLUT's are left and reported; BLUT 0.4's `set-property` drop-ins on the slice its record names are lifted once; freezes batch work (`resource = "memory"`) while usage does not fit |
| `<admission_state_dir>/participation.json` (`blut.participation/v1`) | The last tick: BLUT's drop-ins (`properties`), `live`, `foreign`, `others`, `reload_pending`, `cpuset` (PT-PIN: `wanted`, `cpus`, `controller` `delegated`/`not-delegated`/`unknown`, `note`), errors, `lease_until_unix_ms` (how long this state directory holds its drop-ins); names the slice to lift from when the target moves |
| `events.jsonl`: `presence_caps` (`profile`, `slice`, `from`, `to`, `changes`, `pending_memory_max`); `presence_freeze.resource`; `presence_thaw` reason `uncapped` | What changed |
| `blut.queue-tick/v1` `participation` | `profile`, `slice`, `wanted`, `applied`, `changes`, `set` (the writes of `changes`, as 0.4 named them), `pending_memory_max`, `memory_current`, `live`, `foreign`, `others`, `reload_pending`, `cpuset`, `errors` |
| `blut host show` Participation section, `blut.host/v1` `participation` | The profile in force, slice, wanted, applied and in-force properties, `foreign` drop-ins, `others` (BLUT drop-ins this state directory does not hold), a pending reload, the CPU pin (`cpuset`); `participation.slice` warning when the slice cannot be derived; `participation.cpuset` warning when the user manager lacks the cpuset controller (a note otherwise). Shown while `[presence]` is configured, caps are applied, or a BLUT drop-in is on any slice |
<!-- PT-CAP:end -->

<!-- PT-GAME:begin -->
### PT-GAME: interactive triggers

| Item | Role |
|---|---|
| `config::broker::presence::{Trigger, TriggerSource, DEFAULT_GPU_FOREIGN_MIB, MAX_LINGER_SECS}` | `[[presence.triggers]]`: `source` (`gamemode`, `fullscreen`, `process` with `names`, `gpu_foreign` with `above_mib` and `ignore`), `profile`, optional `name` and `linger_secs`; keys a source does not take are refused |
| `PresenceConfig.{named, triggers}`, `profile_for(state, trigger)`, `profiles()`; `PresenceProfile.freeze_batch` | Named profiles `[presence.profiles.<name>]`, each selected by a trigger (a profile no trigger selects is refused); `freeze_batch = true` freezes `--freezable` batch work while the profile is in force |
| `broker::rules::Metric::{GamemodeClients, FullscreenWindow, ProcessCount, GpuForeignMib}` | The trigger readings, also usable in `[[rules]]` and `present_if`: `gamemode_clients`, `fullscreen_window`, `{ process_count = { names } }`, `{ gpu_foreign_mib = { ignore } }` |
| `broker::probe::{BUSCTL_ENV, XPROP_ENV, PROC_ROOT_ENV}`, `Seams.{busctl, xprop, proc_root}` | Test seams `$BLUT_BUSCTL`, `$BLUT_XPROP`, `$BLUT_PROC_ROOT` |
| `presence.json` `trigger`; `blut.queue-tick/v1` `profile`, `trigger`; `host presence show` and `host show` `trigger` | The trigger in force (`trigger`, `profile`, `since_unix_ms`, `seen_unix_ms`, `why`) |
| `events.jsonl`: `presence_trigger` (`from`, `from_profile`, `to`, `to_profile`, `why`); `presence_freeze.resource = "trigger"`; `presence_thaw` reason `trigger_ended` | What changed |
<!-- PT-GAME:end -->

<!-- S3-sim:begin -->
### S3-sim: queue traces and the simulator

| Item | Role |
|---|---|
| `blut_types::trace::{Trace, TraceHeader, CapacityStep, TraceWindow, TraceJob, TraceNode, TraceOutcome, OnFailure}` | A `blut.trace/v1` trace: a header (host, capacity, `capacity_profile`, window, the `[queue]` table as JSON, `history_seed`), then one job per line sorted by `(submit_ms, job_id)`; `Trace::to_jsonl`, `Trace::from_jsonl` |
| `blut_types::trace::{SimReport, SimRun, TimeStats, WaitGroup, DimUse, SupersedeUse, BackfillUse, StarvationCheck, SimOps}` | The `blut.queue-sim/v1` report: one run per policy, with waits per class and project, flow, makespan, resource-hours, utilisation (overall and during backlog), stranded capacity, supersede, backfill and overruns, Jain's index, the starvation check, the error against recorded admissions, the simulator's counts and a sha256 schedule digest |
| `blut queue simulate --trace FILE [--policy P \| --compare P,Q \| --config broker.toml] [--estimates causal\|oracle\|none] [--poll-ms MS] [--json] [--out FILE] [--schedule FILE]` (hidden) | Replays a trace through the ledger's own `queue_policy::decide`; `--schedule` writes every node's filing, admission and end |
| `blut queue trace export [--since T] [--until T] [--capacity SPEC] [--out FILE]` (hidden) | The jobs directory, `events.jsonl` and `durations.jsonl` as one trace; times are unix ms or RFC 3339. Read-only |
| `events.jsonl` `file` and `withdraw` records | On (`broker::trace::RECORD_FILE_EVENTS`): one `file` record per ticket filed (with its class and ticket metadata), one `withdraw` per ticket withdrawn unadmitted |
<!-- S3-sim:end -->

<!-- S5-retention:begin -->
### S5-retention: job directory retention

| Item | Role |
|---|---|
| `blut queue prune-jobs [--dry-run] [--json]` (hidden) | Removes the directories of jobs launched with `--retain` once they have been finished that long, and nothing else (docs/HOST_SCHEDULING.md, S5-retention). One run at a time, at most 500 directories, one `prune` line each; exits 1 when a directory could not be removed |
| `blut.queue-prune-jobs/v1` | The `--json` schema: `dry_run`, `jobs_dir`, `busy`, `pruned[]` (`job_id`, `state`, `ended_unix`, `retain_secs`, `bytes`, `resumed`), `bytes`, `kept[]` (`job_id`, `reason`, `detail`), `not_retained`, `deferred` |
| `<admission_state_dir>/prune-jobs.jsonl` | One `{"event":"prune", ...}` record per removed directory; moves to `.1` at 4 MiB |
| `contrib/systemd/blut-prune-jobs.{service,timer}` | Runs it every 6 h once the owner enables the timer; installing them enables nothing |
<!-- S5-retention:end -->

## Dataset sources and licences (`dataset_sources`)

A registered dataset declares the sources it was built from, each with the
licence its bytes are under, in its record's `metadata` under `"sources"`:

```json
{"sources": [{"id": "lichess-2026-09", "licence": "CC0-1.0", "sha256": "…", "rows": 120000}]}
```

`id` and `licence` are required, `sha256` and `rows` optional; `license` is
accepted as a spelling of `licence`. Use an SPDX identifier where one exists:
licences compare as exact strings. The declaration is checked when the record
is written, and a malformed one is refused there. A record without the key has
undeclared sources, and its licence is unknown.

- `blut dataset ingest add NAME PATH --source ID=LICENCE` (repeatable) writes
  the declaration; a `--metadata` object that already holds `sources` cannot
  be combined with `--source`.
- `blut dataset licences NAME|dataset://NAME@VERSION [--allow LICENCE]...
  [--json]` (alias `licenses`) prints the declaration. With `--allow`, it
  exits non-zero unless every source's licence is allowed. A dataset with no
  declaration always fails, since its licence is unknown. Run it before
  training as a licence gate.
- `blut dataset catalog show` prints the licences, or `undeclared`.
- `blut lineage card` follows the model card with a `licences` section
  (`LicensedModelCard`). It is the union of every declaration upstream of the
  model, as `<dataset>/<source>` under each licence, plus `undeclared`: the
  upstream inputs reached without passing a declaration, whose licence is
  unknown. A declaration on a derived dataset (a mixture, say) covers
  everything upstream of it. The card inside and its `card_hash` are unchanged;
  `licences_hash` covers the section.

Library: `dataset_sources::{from_metadata, validate, with_cli_sources,
licences_of, check, upstream_licences, model_card_with_licences}`, the
`SourceLicence` record, and `datasets_db::list_by_sha256` (every record holding
the same bytes).

## Preview surface (targeted for the 1.0 contract)

The source is `0.4.0-alpha.1`, in development; the latest release is
`0.3.0-alpha.2`. Both are development previews, not a semver-stable 1.0
release. The following surface is the intended 1.0 contract, but it may
still change before the M6 release gate. Cookbooks should pin the exact preview
version while the campaign is in progress. `blut::prelude` re-exports all of
it (the CLI entry as `cli::run`); every item also stays at its own path.

- **Traits:** `framework::Stage`, `framework::Artifact`, `framework::Compatible`,
  `recipes::recipe::Recipe`, `framework::Cookbook`, `backends::TrainingBackend`,
  `config::launcher::Launcher`, `framework::control::ControlPolicy`.
- **Types:** `framework::{Plan, CompiledPlan, NodeId, ExecCtx, PlanResult,
  Resource, ContentHash, ArtifactMetadata, StageContext,
  StageExecutionBoundary}`,
  `framework::{SequentialExecutor, ParallelExecutor}`,
  `recipes::recipe::{RecipeDef, Course}`,
  `config::partition::{PartitionSpec, PartitionKey, PartitionValue}`,
  `error::TrainError`.
- **Error enums (all variants):** `framework::{StageError, PlanError,
  RecipeError}`.
- **Macro:** `register_recipe!` and the `RecipeDef` field shape it emits
  (`args_schema_fn` / `compile_fn` function pointers included).
- **CLI entry:** `cli::run(Catalog)`.

**Not yet stable** (may change before they're promoted): the cockpit's internal
`tui` module surface (the cockpit is included in the preview, but it is driven
entirely through the intended `cli::run` entry — the `View`/drawer internals are
not a public contract); the `Slurm` / `Ray` launchers (deferred); the
hidden transitional `broker::Drivers` recipe-JSON path (being replaced by
`Stage::resource_envelope` per ADR 0133 — do not build against it); and the non-exhaustive async-I/O profile and status-event variants.
Treat anything not listed under "Preview surface" as subject to change.
