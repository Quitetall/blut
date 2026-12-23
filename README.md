# BLUT — Basically Less Unsound Training

<sub>(affectionately, *Brian Lam's Universal Trainer*.)</sub>

[![CI](https://github.com/Quitetall/blut/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Quitetall/blut/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/blut.svg)](https://crates.io/crates/blut)
[![docs.rs](https://img.shields.io/docsrs/blut)](https://docs.rs/blut)
[![MSRV](https://img.shields.io/badge/rustc-1.100+-blue.svg)](#minimum-supported-rust-version)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

**Local-first job runner and ML experiment engine; any machine can join a
cluster.**

BLUT runs your commands, scripts and typed pipelines on the machines you have,
under one queue with caching, containment and admission. It trains a change
against your current model and tells you whether it is better. Underneath is a
semantic compiler: you declare what each node *means* (how deterministic it
is, what effects it has, whether it may produce gaps) and BLUT
**runs it under the semantics you declared.**

The name is the design goal, hedges included. Not *sound* — soundness is a
strong word and this is alpha software. **Basically less unsound**: every
release should make it harder to express a pipeline whose behaviour does not
match what it claims, and honest about how far that has got.

## Install

**`blut` is a library, not an application.** The root crate is lib-only: there
is no `blut` binary to install from it. You get a `blut` command by writing a
*cookbook* — a crate that registers your stages and calls `blut::cli::run` — and
building that. [Build your own cookbook](#build-your-own-cookbook) is the short
version; `examples/first_cookbook.rs` is the working one, and
`examples/blut_cli.rs` is the engine's own commands with no cookbook
([Getting started](docs/GETTING_STARTED.md#1-get-a-blut-command)).

Use it as a dependency:

```toml
[dependencies]
blut = "=0.4.0-alpha.1"
```

Two binaries do install directly, both published:

```bash
cargo install blut-dsl --version =0.4.0-alpha.1   # .star → PlanSpec front-end
cargo install blut-tui --version =0.4.0-alpha.1   # the terminal cockpit
```

## Quickstart

Build the engine's own command line (no cookbook of your own needed) and put it
on your `PATH` as `blut`. The `p2p` feature adds `blut cluster`:

```bash
git clone https://github.com/Quitetall/blut && cd blut
cargo build --locked --release --example blut_cli --features p2p
cp target/release/examples/blut_cli ~/.local/bin/blut
cargo install --locked --path crates/blut-tui   # for `blut tui`
```

Then, on a new machine:

```bash
blut init                       # shows the first-run plan: config, node speed, host setup
blut init --yes                 # applies it; running it again changes nothing
blut status                     # the queue, presence, this node, the cluster, running jobs
blut run -- python train.py     # any command, under the host queue; exits with its code
blut exp try train_v2.py        # train a changed script against the champion, get a verdict
blut tui                        # the terminal console over all of it
```

`blut exp try` needs an experiment first (`blut exp init`);
[Getting started](docs/GETTING_STARTED.md) goes from a script to `blut run`, a
recipe and a first experiment. `blut --help` lists every command by task, and
`blut doctor` checks the install and prints the command that fixes each
problem.

To see the typed-DAG cache without installing anything:

```bash
cargo run --locked --example first_cookbook   # runs a two-stage DAG cold, then from cache
```

CI runs this same command on every push, so it is never allowed to rot.

## Share a machine, join a cluster

BLUT is meant to run on the machines people use. A presence profile says how
much of a machine BLUT may take: `present` while you are at it (for example
10–40% CPU, a memory cap, no GPU), `away` when you are not (no cap).
Triggers such as a game in GameMode, a fullscreen window or a named process
switch profiles on their own. The caps are live OS limits on BLUT's systemd
slice, not advice, and a preemptible training stage hands its GPU back by
checkpointing and exiting, then resumes when the GPU is free again.

`blut cluster join ADDR@PUBKEY` joins another machine's cluster over the
encrypted p2p mesh. Each node advertises its profile, measured speed and load,
and a stage goes to the node that should finish it first. `blut cluster status`
shows every node. In the source since 0.4.0-alpha.1, not yet released, members
also gossip signed adverts, so `blut cluster status` lists nodes the seed is
not connected to, and `blut p2p keys rotate` hands a node's identity to a new
key that its peers accept on connect. Joins, gossip and rotation are tested
only on loopback nodes in one machine; a run across two real machines is still
owed. Design and status: [docs/PARTICIPATION.md](docs/PARTICIPATION.md).

## Run any host command

`blut run` runs commands as plan nodes, no cookbook code needed. Any binary that
calls `blut::cli::run` has it, the shipped example included
(`cargo run --locked --example blut_cli --`):

```bash
blut run -- cargo test                 # one command; exits with its exit code
blut run ci.toml --class ci            # a file of commands and their dependencies
```

```toml
# ci.toml
version = 1

[[node]]
id = "build"
run = ["cargo", "build", "--release"]
needs = "cpu=4,ram=8G"
inputs = ["Cargo.toml", "Cargo.lock", "src"]
outputs = ["target/release/app"]       # cached: with BLUT_REMOTE_CACHE set, a rerun restores it

[[node]]
id = "test"
run = ["cargo", "test"]
after = ["build"]
```

With a `~/.config/blut/broker.toml`, every launch on the host shares one queue.
Each node waits until its CPU, RAM, GPU and named pools are free and no rule
holds it, with no daemon involved:

```toml
# broker.toml
[pools.licence]
slots = 2

[[rules]]
name = "gpu_trainer_resident"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
```

`blut queue status` shows every job and node with the reason it waits, `blut
queue estimate` when it should finish, and `blut pause` / `blut resume` freeze
and thaw a running job (Linux with systemd). Rules, slices, recovery after a reboot, remote hosts and
every limit: [General runner](https://github.com/Quitetall/blut/blob/blut-v0.4.0-alpha.1/docs/GENERAL_RUNNER.md).

## What BLUT is

Most pipeline tools schedule tasks: they decide *when* things run. BLUT
compiles a graph: it decides whether the graph is *meaningful*, rewrites it, and
emits a plan whose execution protocol follows from the declaration.

Every node carries three declared properties, and they are lattices, not tags:

```
Determinism : BitExact → NumericallyEquivalent → Seeded → Nondeterministic
Effect      : Pure → Idempotent → Transactional → AtMostOnce → AtLeastOnce
Partiality  : Atomic | ExplicitGaps
```

**Those declarations select the runtime protocol.** Declare `Transactional` and
the executor drives prepare / commit / abort with derived idempotency keys;
declare `ExplicitGaps` and a partial result must produce a structured gap
receipt rather than quietly succeeding. The compiler's front end and the
runtime are not two systems agreeing by convention — the declaration *is* the
interface between them, and the executor branches on it.

The same compiled graph targets more than one **execution realm**:

```
McuAot        ahead-of-time plan for a microcontroller
HostStream    streaming host execution
BlutDurable   durable, cache-backed host execution
```

A `BlutDurable` plan runs on this engine's executor through the
[`crates/blut-semantic`](crates/blut-semantic) adapter, which maps the
declarations above onto the engine's own stage semantics: `Transactional` is
refused there, `ExplicitGaps` becomes a partial result, and a `Seeded` step is
cached under the seed its run is bound to.

The compiler core lives in [`crates/blut-graph-core`](crates/blut-graph-core)
— roughly 9k lines, three dependencies (blake3, serde, postcard), `no_std`-capable
— and is published separately so it can be used without the rest of the engine.
Fusion is guarded by an identity property (`fusion_preserves_semantic_identity`):
a fused graph must denote what the unfused graph denoted.

Everything else in this repository — the resource broker, containment,
content-addressed cache, lineage, HPO, P2P, cloud queue — is the **runtime and
standard library** that makes those declarations enforceable on a real machine.

### What is exercised, and what is not

Local, single-box execution is exercised: the engine's own suite runs in CI, and
the codec cookbook that drives this project has hundreds of completed runs in
its ledger. Multi-GPU, cluster, P2P, and cloud paths carry only the bounded
evidence recorded in the [scaling ladder](#scaling-ladder) — **BLUT is a
single-box system in practice today.** Distributed scheduling is designed and
partially built, not proven. Treat the scaling ladder, not this paragraph, as
the authority.

```
┌─────────────────────────────────────────────────────────────────┐
│                    CLI / TUI cockpit                            │
├─────────────────────────────────────────────────────────────────┤
│  Recipes (typed Plan builders)                                  │
├─────────────────────────────────────────────────────────────────┤
│  DAG Orchestrator (Stage → Plan → Executor → Cache)             │
├──────────┬──────────┬──────────┬──────────┬─────────────────────┤
│ Resource │  Async   │  DAG     │ Process  │ Algorithmic         │
│ Broker   │  Runtime │ Opt      │ Opt      │ Opt                 │
├──────────┴──────────┴──────────┴──────────┴─────────────────────┤
│  LaunchTarget (Local / Slurm / Ray / P2P / Cloud)               │
├─────────────────────────────────────────────────────────────────┤
│  Containment (systemd / cgroup2 / rlimit / bare fallback)       │
├─────────────────────────────────────────────────────────────────┤
│  P2P Transport (QUIC + Ed25519 + AES-256-GCM)                  │
├─────────────────────────────────────────────────────────────────┤
│  Platform (Linux / macOS / Windows / AMD / NVIDIA / Apple)      │
└─────────────────────────────────────────────────────────────────┘
```

## The abstraction model

```text
  Stage   ▸   Recipe / Plan   ▸   Cookbook   ▸   BLUT
  a step      a typed DAG         domain pack     engine
```

- **Stage** — one unit of work: a typed `Stage` (`Input → Output`), cached by content.
- **Plan** — a DAG of stages with their arguments; a **recipe** is a named,
  argument-driven builder of one plan.
- **Cookbook** — a domain pack: stages, recipes and artifact kinds, compiled in
  or declared in a `blut-cookbook.toml`.
- **BLUT** — the engine: loads cookbooks into a catalog, runs plans as jobs,
  manages cache, admission and containment.

Every other word (job, run, experiment, arm, champion, class, tenant, …) is
defined in [the glossary](docs/GLOSSARY.md). [Getting started](docs/GETTING_STARTED.md)
goes from a script to `blut run`, a recipe and a first experiment.

## Why

Local ML pipelines accrete ad-hoc shell glue. BLUT replaces it with a typed
pipeline with admission control, available process containment, durable state,
and placement seams that can grow beyond one GPU without rewriting the DAG:

```rust
// Sketch, not a compilable file: the stages, backend and context are yours.
// For something that builds and runs today, see the Quickstart above.
let plan = Plan::<(), MyBackend>::new("train", json!({}))
    .start(PrepareData, prep_args)
    .then(Train, train_args)
    .then(Evaluate, eval_args)
    .finish();

let result = ParallelExecutor::execute(plan.into_compiled(), ctx).await?;
```

## Key features

### v0.4.0-alpha.1 — the latest release ([CHANGELOG](CHANGELOG.md))

| Feature | What |
|---------|------|
| **Semantic compiler** | per-node determinism / effect / partiality; kind-checked graph; fusion guarded by an identity property |
| **Realm lowering** | one graph → `McuAot`, `HostStream`, or `BlutDurable` |
| **Effect-directed runtime** | `Transactional` drives prepare/commit/abort; `ExplicitGaps` requires a structured gap receipt |
| **General runner** | any host command as a plan node, under host-wide admission, a queue, pause and a cache ([below](#run-any-host-command)) |
| **DAG orchestrator** | Stage → Plan → Recipe, typed wiring, content-addressed cache |
| **Parallel executor** | Resource semaphores (GPU/CPU/Disk/Network), box-fit budget |
| **Broker** | RAM admission gate, footprint estimation, OOM-aware calibration |
| **Containment** | systemd → cgroup2 → rlimit → bare fallback chain |
| **Durable resume** | Crash-gated recovery, epoch-level resume |
| **Observability** | status.jsonl, metric store, lineage index |
| **TUI cockpit** | the `crates/blut-tui` sidecar (ADR 0083): in-process via `blut_tui::hook()` in a cookbook binary, or `blut tui` execs the `blut-tui` binary |
| **Multi-tenancy** | tenant-scoped cache/registry/lineage/privacy, RAM sub-envelopes, Restricted node-local custody |
| **Registries** | governed `model://`, immutable `dataset://`, and lineage-backed `run://` handles resolved in recipe args |
| **Experiments** | champion vs challenger: `blut exp try` trains an arm, scores both on the same items and gives a promote / reject / indeterminate verdict with the evidence ([EXPERIMENTS.md](docs/EXPERIMENTS.md)) |
| **Host scheduling** | priorities, projects, supersede, `--after` holds, backfill and fair share across every launch on the host ([HOST_SCHEDULING.md](docs/HOST_SCHEDULING.md)) |
| **Participation** | presence profiles as live CPU, memory, IO and GPU caps; triggers; GPU release by checkpoint-and-exit |
| **Clusters** | `blut cluster join` over the p2p mesh; placement by earliest estimated finish |
| **Command line** | one standard ([CLI_STANDARD.md](docs/CLI_STANDARD.md)): task-grouped help with examples, `--json` with a schema everywhere, one exit-code table, `status`, `init`, `doctor`, completions and man pages |

### In the source, not yet released

Landed since 0.4.0-alpha.1; the crates still say `0.4.0-alpha.1` until the
next release ([CHANGELOG](CHANGELOG.md), Unreleased; [ROADMAP.md](ROADMAP.md)):

| Feature | What |
|---------|------|
| **GUI plan editor** | `blut-web --workspace DIR` opens, checks, saves and runs PlanSpec files at `/plan`, and imports, exports or delegates ComfyUI workflows ([docs/GUI.md](docs/GUI.md)); tested against a fake CLI and a fake ComfyUI only |
| **Semantic graphs on the executor** | `crates/blut-semantic` runs an authorized `blut-graph-core` plan through `blut recipe run`; `Seeded` stages are cached per run seed |
| **Gossip of adverts and key rotation** | `blut cluster status` lists nodes learned by gossip; `blut p2p keys rotate` and `blut p2p peers rotate --fingerprint` ([docs/PARTICIPATION.md](docs/PARTICIPATION.md) P9, P11) |
| **Estimates by profile** | run history keyed by node and participation profile; `blut queue estimate --profile` |

Registry handles are resolved before typed cookbook/declarative args compile,
and resumable jobs retain the original handles so datasets are hash-revalidated
on resume. Model, plan and recipe commands all default to tenant `default`;
use `--tenant shared` to address model and plan records created under the
former default.

### Experimental surface

In the tree, but still under validation. Validation status per capability is
tracked in the
[distributed-validation ledger](https://github.com/Quitetall/blut/blob/blut-v0.4.0-alpha.1/docs/DISTRIBUTED_VALIDATION.md):

| Feature | What |
|---------|------|
| **P2P module** | Trust model, Ed25519, AES-256-GCM, QUIC transport, dispatch policy |
| **RemoteJob trait** | Slurm + Ray launchers |
| **DDP single-node** | `torchrun --nproc_per_node=N`, auto-detect from `WORLD_SIZE` |
| **DDP multi-node** | `MASTER_ADDR`/`MASTER_PORT`/`NODE_RANK` → torchrun rendezvous; real two-machine NCCL run recorded (cookbook training through Slurm) |
| **Multi-GPU discovery** | Per-GPU VRAM via nvidia-smi + rocm-smi |
| **DAG optimizer** | Dead code elimination, critical path scheduling, cache/memory-aware ordering |
| **Event daemon** | `blut schedule daemon`: file-drop, spool-threshold, and cron triggers → durable dedupe → exact recipe admission acknowledgement |
| **Webhook ingress** | `blut-web`: HMAC-SHA256 signed, timestamp-bounded, content-addressed replay-safe events; Restricted stays local |
| **Notify sidecar** | `crates/blut-notify`: durable status/SLA tail → declarative rules → Slack, Discord, ntfy, SMTP, or exec; Restricted is node-local |

See [Eventing, SLA, and notifications](EVENTING.md) for the shared trigger file,
webhook signing contract, SLA rules, notification sinks, and restart semantics.

## Scaling ladder

| Rung | Scale | What you can do | Status |
|------|-------|-----------------|--------|
| **1 GPU** | 1 machine | Typed orchestration and resource admission | Locally exercised; cookbook runtime evidence is separate |
| **Multi-GPU** | 1 machine, N GPUs | `torchrun` argument construction | Component-tested; real training parity is cookbook-owned |
| **Multi-Node** | 1 cluster, N machines | Slurm submit/track/cancel; torchrun rendezvous | Validated on a two-node Slurm cluster and a two-machine NCCL run ([Slurm guide](docs/SLURM.md)) |
| **Cluster** | 1 datacenter | Ray `RemoteJob` submit/stream/poll | Two-node Ray cluster validated; at-scale run pending |
| **P2P Mesh** | N machines, async | Trust-based dispatch and transport | Validated across independent hosts on CPU: a four-continent mesh (signed dispatch, gossip, stage data) and a cookbook plan's stages on three hosts; no GPU stage on a mesh worker yet |

## Platform support

| Platform | Status | Notes |
|----------|--------|-------|
| **Linux x86_64 (NVIDIA)** | Primary | Local systemd/cgroup2/rlimit tests and `nvidia-smi` discovery |
| **Linux x86_64 (AMD)** | Component-tested | `rocm-smi` discovery path; no release-scale training claim |
| **macOS ARM64** | Compile-gated | CI compile-check is specified; containment degrades off-systemd |
| **Windows** | CI-gated | Job Object containment (tree-wide commit cap, tree kill, peak) tested on `windows-latest`, including local stages through `LocalSystemd::spawn_contained`; a CPU training run through BLUT on `windows-latest` is recorded in the validation ledger |

## Build your own cookbook

### Declare your resources — one method, the whole stack

Implement `Stage::resource_envelope` and your stage gets BLUT's entire
resource machinery: the launch gate admits it against real memory, and the
engine auto-tunes any dimension you declare a cost term for — you enumerate
the coefficients and ceilings, the engine owns the search. The calibration
dimensions key the measured-peak store: a launch resolves the estimate
against a peak recorded under the same key (with an OOM-aware self-heal).
The engine reads that store; a cookbook runner that measures its child's
peak fills it (`FootprintStore::record`), and without one the declared
estimate is what is billed. Skip it and your stage still runs, billed a loud
2 GiB compatibility floor.

```rust
fn resource_envelope(&self, args: &Self::Args) -> ResourceEnvelope {
    ResourceEnvelope {
        ram_bytes: 30 << 30,                                    // 30 GiB peak
        calibration_dimensions: vec![("batch".into(), args.batch.to_string())],
        cost_terms: vec![CostTerm {                             // auto-tunable
            dimension: "batch".into(),
            declared_units: args.batch,
            ram_bytes_per_unit: 64 << 20,                       // 64 MiB/unit
            max_units: args.batch,
            ..Default::default()
        }],
        ..Default::default()
    }
}
```

(The full working version lives in `examples/first_cookbook.rs` — run it with
`cargo run --locked --example first_cookbook`; CI runs it too.)


```rust
// 1. Define your backend
struct MyBackend;
impl TrainingBackend for MyBackend { const ID: &str = "my"; }

// 2. Define your stages
struct Train;
#[async_trait]
impl Stage for Train {
    const NAME: &str = "train";
    type Input = Dataset;
    type Output = Checkpoint;
    type Args = TrainArgs;
    // ...
}

// 3. Wire a recipe
fn compile(args: TrainArgs) -> Plan<(), MyBackend> {
    Plan::new("my_recipe", json!(args))
        .start(LoadData, load_args)
        .then(Train, train_args)
        .finish()
}

// 4. Run it
blut::cli::run(registry()).await
```

A cookbook does not have to link BLUT. An ordinary library or program in any
language, plus one file, `blut-cookbook.toml`, is one too: its nodes run as
separate processes, from a plain shell as well as inside BLUT
([cookbook format v0.1](docs/COOKBOOK_FORMAT.md)).
[`examples/cookbooks`](examples/cookbooks) holds two complete ones, a Python
library and a Rust program, and [your first experiment](docs/FIRST_EXPERIMENT.md)
takes a plain training script to a verdict, with the `blut cookbook` and
`blut exp` commands.

Cookbooks may also expose an arbitrary custom TUI. `CookbookTui` only tells the
engine how to discover and launch it; it does not replace Ratatui or prescribe a
widget toolkit, event loop, layout, or component model. A cookbook can ship a
normal Ratatui application or sidecar binary and use BLUT's generic cockpit only
as an optional fallback.

## Status

**Version: 0.4.0-alpha.1**, a development preview: experiments, host
scheduling, participation and the rebuilt command line ([CHANGELOG](CHANGELOG.md),
[ROADMAP.md](ROADMAP.md)). The source also carries the unreleased work listed
[above](#in-the-source-not-yet-released) under the same version until the next
release. Releases go to crates.io and are tagged here. Each
published crate has a `<crate>-v<version>` tag and a GitHub release pointing at
the exact commit it was built from, recovered from the published tarball's own
`.cargo_vcs_info.json`.

Earlier `0.10`/`0.11`/`1.x` tags are gone: they were internal milestones, never
crates.io releases, and they sorted above the real version. The CHANGELOG still
records what they were.

**Experimental:** P2P module, DDP launch wiring, and DAG optimizer remain under
active validation; per-rung status lives in the
[distributed-validation ledger](https://github.com/Quitetall/blut/blob/blut-v0.4.0-alpha.1/docs/DISTRIBUTED_VALIDATION.md).

Engine integration and property tests run in CI; exact counts live in CI, not
this README. The standalone fuzz workspace is not yet CI-gated. The deprecated
worker prototype is not part of the public preview.

**Kubernetes:** `blut-operator` runs `BlutPlan` resources as Jobs and keeps
`BlutWorkerPool` StatefulSets alive. It is validated on a three-node kind
cluster with MinIO, including retries, a node drain and an operator restart;
not on managed Kubernetes or with GPUs. Install, CRD reference and limits:
[docs/OPERATOR.md](docs/OPERATOR.md).

## Minimum supported Rust version

**1.100.1.** Every published crate declares `rust-version = "1.100"` and CI builds,
clippies and tests them on exactly that toolchain — the floor is measured, not
asserted.

- An MSRV increase is a **minor** version bump while the crates are `0.x`, and
  will be called out in [CHANGELOG.md](CHANGELOG.md).
- `blut-operator` is a standalone workspace on the same 1.100 floor, gated in
  its own CI lane.
- Newer toolchains are not assumed to be supersets. A lint that fires only on a
  newer clippy is not a release blocker, and one that fires on 1.100 is.

## License

[GNU AGPL-3.0-or-later](LICENSE). BLUT is free software. The Python SDK in
[`sdk/`](sdk/) is [Apache-2.0](sdk/LICENSE), because you import it into your own
code.

Note the AGPL's **network clause** (§13): if you run a modified version of BLUT
as a network-accessible service, you must offer that service's users the
corresponding source of your modified version.

A **commercial license** is available from the maintainer on request.

## Links

- [Getting started](docs/GETTING_STARTED.md)
- [Glossary](docs/GLOSSARY.md)
- [API reference](API.md)
- [Roadmap](ROADMAP.md) — what 1.0 needs, stated as missing evidence
- [Validation status](https://github.com/Quitetall/blut/blob/blut-v0.4.0-alpha.1/docs/DISTRIBUTED_VALIDATION.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Release procedure](RELEASING.md)
