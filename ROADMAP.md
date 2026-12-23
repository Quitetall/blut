<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Roadmap

What stands between the latest release, `0.4.0-alpha.1` (published to
crates.io on 2026-12-21 from commit `6a056254`), and a 1.0, stated as evidence
that does not exist yet rather than as features. The source still says
`0.4.0-alpha.1`. What has landed since the release is unreleased: gossip of
adverts, automatic key rotation, semantic graphs on the executor and the GUI
(the 0.5 sections below), and the fixes under Unreleased in
[CHANGELOG.md](CHANGELOG.md). The next version number is the owner's choice.
Every command and flag is in `blut --help` (docs/EXPERIMENTS.md D8).

The rule this file follows: a capability is only listed as done when something
ran and was recorded. Everything else is named with the measurement it is
missing. Current per-capability status lives in
[`docs/DISTRIBUTED_VALIDATION.md`](docs/DISTRIBUTED_VALIDATION.md), which grades
each row **Validated / Component-tested / Deferred** — that ledger, not this
page, is the authority.

## Where it is now

The single-node path is exercised: typed DAG compilation, the content-addressed
cache, memory admission, containment selection on Linux, durable resume, the
PlanSpec IR, the Starlark front-end and the Python SDK. That is what
`0.2.0-alpha.1` meant. `0.2.0-alpha.2` adds the distributed work below, each
item with what it still lacks, which is why the version still says `alpha`.
`0.3.0-alpha.2` adds the general runner. `0.4.0-alpha.1` adds
champion-vs-challenger experiments, host scheduling, participation and
clusters. The source since then adds the 0.5 work, none of it released yet.

## Before 1.0

**1. Distributed claims need runs, not command construction.** The Slurm
launcher has run against a live two-node cluster, a two-node Ray cluster has
run jobs to completion, and cookbook training has run across two machines over
NCCL with global-batch parity. A node lost mid-job is detected and the job is
requeued and completes once the node returns. `plan resume` after a node loss
picks up from the cache on the same launcher, and DDP replicas are checked to
be bit-identical across nodes. An interrupted training stage resumes from
its newest checkpoint rather than step 0: after a Slurm requeue, after `plan
resume`, and on a retry, each run on two machines with CPU ranks; the steps
recomputed after each resume reproduced their losses exactly. Still missing: the same on GPUs over NCCL, mid-stage checkpoints for
FSDP, and a cluster with cgroup enforcement and GPU binding.

**2. P2P across independent hosts, including hostile networks.** Done for
dispatch. Stage data and results have crossed the internet between continents,
and a four-continent `p2p node` mesh answered 12 of 12 signed probes. Loss,
latency, partition, NAT and clock skew have run emulated, and loss and
partition have run on a real WAN; the real-WAN runs led to the opt-in BBR
controller. Peers find each other by gossip, and stage data moves over the
mesh without a shared cache: on four hosts on four continents, each seeded
with at most one peer, the mesh formed by gossip and 64 MB of stage data
reached a worker with an empty cache and came back verified. A run's stages now
reach the mesh: `recipe run --launcher p2p` sends each stage that declares it
may leave the machine to a peer with the same code identity, and the run fails
rather than running such a stage at home when no peer can take it. A cookbook
plan ran that way on three hosts on three continents, with outputs byte-equal
to a local run. Still missing: BBR measured against competing traffic before it
can become the default, placement declarations in the published cookbooks, and
GPU stages on mesh workers.

**3. Network object storage.** Done for static credentials. The `s3` feature
round-trips through Cloudflare R2 over public TLS, which enforces the
create-only writes BLUT depends on. It also round-trips through MinIO over
HTTP and over verified TLS. Backblaze B2 lacks conditional writes and is
refused with an error that says so. Still missing: IAM-role / STS credentials
and a run against AWS S3 itself.

Cloud dispatch runs on it: `recipe run --launcher cloud` and `recipe declare
--run --launcher cloud` place every stage on `blut cloud worker` processes
through a durable queue on the bucket, validated on R2 with workers as separate
processes on one host. `blut cancel` and `plan resume` work with the submitter
gone. Still missing: workers on separate hosts, a GPU stage, a large artifact,
`hpo`/`study`/`recipe partition` on the cloud launcher, and retention of finished jobs.

**4. A benchmark baseline that exists.** Done. The `release-0.2` baseline is
committed, recorded at the release commit on a rented machine taken in full,
and `compare` passed there on the same tree. A shared host had drifted −12% to
+8% on unchanged code, and even a whole idle machine failed one single pass in
two, so the gate waits for a quiet host and fails only on a slowdown that
repeats in a second pass. That rule was rehearsed: unchanged code passed, and a
planted +50% slowdown failed in both passes. Still missing: a machine that
stays the same between releases. A rented one does not, so each release records
its own baseline and compares on the same machine, which checks the release
against noise but not against the previous release.

**5. Windows containment.** Local stages are contained on Windows.
`LocalSystemd::spawn_contained` places a stage process in a Job Object: a
tree-wide commit cap, the peak at exit, and a tree kill on cancel, on a stage
timeout, or when the driver dies. The standard and LamQuant cookbook runners
spawn through `spawn_attached`, and a CPU training run through BLUT on
`windows-latest` is recorded in the
[validation ledger](docs/DISTRIBUTED_VALIDATION.md). Still open: `mem_high`
and `swap_max` have no Job Object equivalent; `blut cancel` cannot stop a
driver from another process on Windows; no GPU or DDP run on Windows has been
recorded.

**6. The ADR problem.** Federated and reviewed by the owner. The
engine-facing decision records (41 of them) now live in
[`docs/adr/`](docs/adr/README.md), redacted where marked, so the engine's
citations resolve. Citations of product decisions that were not federated were
rewritten as plain rationale; two citation numbers that predate a renumbering
now point at the records' current numbers. What is left: plain-text
"ADR NNNN" mentions are not hyperlinks (the index resolves them), and captured
data — an SDK test fixture exported from a cookbook, and recorded graph-runtime
evidence — still carries non-federated numbers verbatim.

## General runner (#146)

Run, admit, queue and contain any host command; see docs/GENERAL_RUNNER.md.
Shipped in `0.3.0-alpha.2`; what is missing is under "Known gaps in 0.3".

### #137

Generic command nodes: any host command as a plan node, `blut run`, `--keep-going`.

Status: done. `blut run FILE.toml` and `blut run -- PROGRAM [ARGS...]`; command nodes that declare outputs are cached (#143).

### #138

A resource broker that admits CPU, RAM, GPU, IO and named pools all-or-nothing and queues instead of refusing, across processes.

Status: done for CPU, RAM, GPU and named pools. IO is a systemd `IOWeight=`, not an admitted resource.

### #139

Ambient admission rules (load, free RAM, a busy GPU, a free-disk floor), each with a limit and a reason.

Status: done. `[[rules]]` in `broker.toml`, `blut queue rules`.

### #141

Duration estimates from run history, and queue finish estimates.

Status: done. `blut queue history` and `blut queue estimate`. CI replays a hand-built queue record; a record of real builds is still to come.

### #142

Pause and resume through the cgroup freezer; queued and paused work survives a reboot.

Status: done. `blut pause`, `blut resume`, `blut queue recover` and `blut queue install-recovery`. Recovery is tested with a changed boot id, not yet across a real reboot.

### #143

A content-addressed node cache over inputs, toolchain and declared environment, with pluggable stores.

Status: done, for outputs up to 256 MiB per node and without glob patterns. Stores are registered in code; `crates/blut-store-s3` is the S3 one.

### #144

Per-node placement: local, SSH or P2P, admitted under the same rules.

Status: component-tested. SSH placement ran only through a fake ssh on one host and through loopback tests; mesh workers obey their own host's `broker.toml`.

### #145

A read-only queue snapshot (`blut queue status --json`) and a dashboard in the sidecars.

Status: done. `blut queue status`, `blut queue view`, the cockpit's Queue view (`Q`) and `blut-web`'s `/queue`.

### Known gaps in 0.3

- **Not run on real infrastructure.** SSH placement between two hosts (the
  procedure is in
  [`docs/DISTRIBUTED_VALIDATION.md`](docs/DISTRIBUTED_VALIDATION.md)), and
  `blut-store-s3` against a real bucket (the live test is in
  [`crates/blut-store-s3/README.md`](crates/blut-store-s3/README.md)). A GPU
  node on real devices through the ledger, and recovery across a real reboot,
  have not run either.
- **Queue estimates on a real queue.** Checked live on one host with short
  sleeps, at most 4.3 % off the remaining time (PR #171, commit `a391e62`). A
  recorded queue of real builds has not been compared yet.
- **Queue class on the mesh.** The submitter's class did not travel with an
  `ExecutionRequest`, so a mesh worker admitted every stage in its own class
  (`batch` by default). Fixed in 0.4.0-alpha.1: the class travels with the work and the
  worker runs it at the less privileged of the two classes, never as
  `interactive` (PT-JOIN, #286, #288).
- **Command cache keys depend on the checkout path.** The absolute `cwd` was
  part of the key, so the same repository at another path missed. Fixed in
  0.4.0-alpha.1: inside a git repository the key holds `cwd` relative to the repository
  root; outside one it stays absolute (docs/GENERAL_RUNNER.md, Cache).
- **`blut run` has no `--shared-cache`.** A second `blut run` hit only through
  `BLUT_REMOTE_CACHE`. Fixed in 0.4.0-alpha.1: `blut run --shared-cache` uses
  the global cache as `blut plan run SPEC --shared-cache` does.
- **Cancel from the cockpit's Jobs view** started `current_exe() cancel`, which
  failed from the standalone `blut-tui` binary. Fixed in 0.4.0-alpha.1: every view
  cancels in process (POL-tui, #266).
- **`nix` is an unused dependency on Windows.** Fixed in 0.4.0-alpha.1: `blut` and
  `blut-notify` take it under `[target.'cfg(unix)'.dependencies]`, and
  `tools/check_engine_deps.py` refuses it anywhere else.

## Experiments: champion vs challenger (0.4)

Make a challenger from the current champion in one command, train it under the
general runner, score it on the champion's benchmark suite and get a
statistical verdict. The design and the charter amendments are in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Everything in this section shipped in 0.4.0-alpha.1 (2026-12-21). None of it
is in a 0.3 release. The new commands are in `blut --help` (D8). Each status
below was checked against the merged pull requests on 2026-12-19, and against
the release and the recorded host checks on 2026-12-22. A host check still
owed stays owed until its run is recorded.

### GOLD

Goldens of today's behaviour that 0.4 has to keep.

Status: landed (#178).

### EX-FND

The foundation: experiment types, the experiment ledger, and the seams and reserved commands the other packages fill in.

Status: landed (#181); the commands it reserved were filled in by the packages below.

### EX-stats

The comparison engine: a paired per-item test for checkpoints, a seed permutation test for configs, guardrails, and corrections for repeated looks and for sweeps.

Status: landed (#189); `exp verdict` (EX-score) and the trial driver call it.

### EX-overlay

Strict config overrides for arms, checked against the recipe's argument schema.

Status: landed as a library (`config::overlay`, `schema_path_status`, `validate_args_deep`); `exp arm` (EX-arms) is its first caller.

### EX-spec

`experiment.toml` and arm files, and `blut exp init`.

Status: landed (`exp::spec`, `blut exp init`, #195); script targets came with SA-script (#247).

### EX-track-wire

The metric, parameter and summary lines a trainer prints for the built-in tracker.

Status: landed as a library and a contract (`blut_types::track`, CONTRACT.md revision 1.2); the engine reads the lines from EX-track-store on, and `blut_sdk.track` prints them from EX-sdk-track on.

### EX-runrec

Run-ledger records written by the engine for every recipe, plan and trial training run.

Status: landed (`run_record`, `--intent` on `recipe run` and `plan run`); eval jobs' `trial.json` gets its subject once `RunFacts` can carry one.

### EX-alias-core

Champion and arm aliases in the model registry, with evidence on every move.

Status: landed (`model_registry` champion and arm functions, `exp::aliases`, `model-path://`, #190); the `exp` verbs of EX-champion-ops, EX-driver and EX-submit call it.

### EX-view

One reader behind the CLI, the TUI, the web pages and the SDK: `blut exp board`, `list` and `curves`.

Status: landed (`exp::view`, `exp::render`, `blut_types::experiment::view`, `exp board|list|curves`, #198); the TUI (EX-tui) and web pages (EX-web) read it.

### EX-launch

Launch seams for trials, and the detached unit that drives one.

Status: landed (`exp::unit::spawn_driver`, the trial and preflight tickets, `--wait unlimited`); a live run against the user's systemd is still owed.

### EX-notify

Verdict and champion events through `blut-notify`.

Status: landed (#228: `source = "ledger"` rules over `exp-ledger.jsonl`); a run against a real ntfy topic is a host check still owed.

### EX-budget

GPU budgets: projection, reservation and per-job ceilings.

Status: landed (`exp::budget`, `cost::projected_micros`, #223); `exp submit` and the trial driver call it.

### EX-stop

Early stopping of a losing challenger against the champion's training curve.

Status: landed (`exp::stop`, #232); the trial driver installs it on a trial's training node.

### EX-score

Scorecards from eval jobs, and verdicts: `blut exp verdict` and `score`.

Status: landed (`exp::scorecard`, `exp::items_store`, `exp::verdict`, `exp verdict|score`, #204); the trial driver calls them after each eval job.

### EX-arms

`blut exp arm`: create, compare, check and retire challengers.

Status: landed (`exp::arms`, `exp::parent`, `exp::diff`, `exp arm new|list|show|diff|check|kill|park|revive|rebase`, #239); script arms came with SA-script (#247).

### EX-track-store

The built-in tracker's store: metrics and parameters for every stage that prints them, command nodes included.

Status: landed (`framework::track`, `<job>/track/{metrics,params}.jsonl`, lineage `params` and `node_stages` tables, #242); `blut-track` mirrors it (EX-sinks-core). Compiled cookbook stages feed it once their cookbooks adopt it (CB-R4, in blut-cookbooks).

### EX-model-cli

`blut model list` and `show`, and `--json` output.

Status: landed (`model list|show`, `--json` on `model resolve|history`, reserved aliases refused before any gate).

### EX-champion-ops

Promotion by policy or by approval, rollback, and protection of champion checkpoints from cache pruning.

Status: landed (`exp::champion`, `exp::reconcile`, `exp::retention`, `exp use|promote|reject|rollback|reconcile|card` and `exp champion show`, #217); the trial driver applies the policy after each verdict, and `champion set` came with EX-submit.

### EX-trial

The train and eval plans of a trial.

Status: landed (`exp::trial`, `exp trial plan`, #219); the trial driver launches the plans, and script suites run through SA-score and SA-node.

### EX-tui

An Experiments view in `blut-tui`.

Status: landed (`E` from the console and the cockpit: list, board with seed glyphs and holds, an arm's verdicts and curve chart; read only, #205).

### EX-web

Read-only experiment pages in `blut-web`.

Status: landed (`GET /api/exp…` as JSON or server-rendered HTML fragments, and the `/exp` page, #206).

### EX-sdk-track

`blut_sdk.track`, a small wandb-style API that writes the built-in tracker's lines.

Status: landed (`import blut_sdk.track as wandb`: prints CONTRACT 1.2 lines under BLUT, writes the same track records standalone; the parity gate checks the §12 golden)

### EX-driver

The trial driver: train, score, compare, and resume after a crash.

Status: landed (`exp::driver`, `exp trial run`, trial jobs relaunched by `queue recover`, #260, with a rerun fix in #268); `exp submit` queues and starts it, and a script suite's eval job yields a scorecard.

### EX-sweep

HPO samplers as a generator of arms.

Status: landed (`exp::generate`, `exp arm sweep` and `exp arm import`: grids and random, tpe, gp and mvtpe draws as arm files, the `max_generated` cap across sweeps, killed and duplicate configs skipped)

### EX-sinks-core

The `blut-track` sidecar, with an MLflow mirror.

Status: landed (`crates/blut-track`: `blut track run|sync|status|doctor`, MLflow over REST, one custody chokepoint; `exp link`); W&B and Trackio follow in EX-sinks-py.

### EX-submit

`blut exp submit`, approvals and `champion set`, with an end-to-end test on CPU.

Status: landed (`exp::submit`, `exp submit|approve|cancel|pause|unpause|resume`, `exp champion set|rescore|replicate`, `tests/exp_e2e.rs`); the detached loop on a host with real user systemd and lingering is a host check still owed.

### EX-sinks-py

W&B and Trackio mirrors.

Status: landed (`kind = "wandb"` offline, `sync = "on-finish"` off-box; `kind = "trackio"`; both through an embedded Python bridge, one child per sink, restarted after a crash). A host run on this machine with real `wandb` 0.31.3 (offline) and `trackio` 0.47.0 is recorded (commit `8b7303c7`, 2026-12-14, `artifacts/BLUT/keep/2026-12-14-ex-sinks-py-host/`): 500 points reached each mirror across a `kill -9` of the sidecar mid-stream. A W&B run synced off-box (`sync = "on-finish"`) is still owed.

### EX-sdk-exp

`blut_sdk.Experiment`, which drives `blut exp` from Python.

Status: landed (`arm_new`, `submit`, `board`, `wait`, `verdict`, `use` over `blut exp … --json`; the parity gate checks the fake binary's answers against the engine goldens); a run against a real experiment with a cookbook binary is a host check still owed.

### CF-manifest

The cookbook format `blut-cookbook.toml` v0.1: its parser, its command-line rules and its reference document.

Status: landed (`cookbooks::{manifest, argv, schema}`, docs/COOKBOOK_FORMAT.md, #237); `blut cookbook` came with CF-catalog.

### SA-snapshot

Snapshots: a project's code is copied, its environment and its data are identified; a script's text is read without running it.

Status: landed (#226, `snapshot::{code, env, data}` and the script reader).

### SA-node

The engine stages `node` and `node_gpu`, which run a cookbook node or a script in a contained copy of its project.

Status: landed (#245, the `node` and `node_gpu` stages and the `node` recipe); a node under real systemd containment is a host check still owed.

### SA-script

A plain training script as an experiment's target or as an arm.

Status: landed (#247, `exp init --script`, `exp arm new --script`).

### SA-score

A scoring function in the project as the suite, with the model rebuilt by the arm's own code.

Status: landed (#249, `[suite] score = "file.py:function"`); scoring on a GPU is a host check still owed.

### SA-diagnose

What a run used, how fast it goes and what went wrong; `exp watch`.

Status: landed (#248, `exp::diagnose`, `exp watch`); `run_mem_mib` against a real GPU is a host check still owed.

### SA-preflight

Checks and a short capped run of an arm before its first trial.

Status: landed (#258, in `exp arm new` and `exp arm check`); a GPU preflight is a host check still owed.

### CF-catalog

`blut cookbook`: install, list, show, check and run cookbooks, and a check that they work without BLUT.

Status: landed (`cookbooks::{install, lower, check}`, `blut cookbook`, manifest recipes in `recipe list|show|run`, #252).

### CF-examples

Example cookbooks in Python and Rust, and `exp try`: from a script to a verdict in one command.

Status: landed (#264: `examples/cookbooks/{tinyclf,spikes}`, `examples/script-arm`, `exp try`). The walk-through is [`docs/FIRST_EXPERIMENT.md`](docs/FIRST_EXPERIMENT.md); its run with the torch scripts on a GPU is a host check still owed.

### Polish (POL)

Before the release: one vocabulary and fewer surprises.

Status: landed.
- `run://` handles (#265); `blut exp` means experiments only. The run views
  are `blut compare --by recipe` and `blut lineage resolve`; the old spellings
  are refused, naming the new ones.
- `framework::Catalog` and `blut catalog export|check` (#271); `Registry` is a
  deprecated alias until 0.5, and `blut registry` is refused.
- `blut compare` for two runs, and no built-in metric default (#272).
- Typo suggestions, grouped help and `BLUT_*` names for every `LAMU_*`
  variable (#273); one `--json` envelope (#274); `blut run` shows its
  command's output and `blut logs` shows stage logs (#275).
- Fixes in the queue ledger (#267), the trial driver (#268), `blut-tui`
  (#266) and `blut-web` (#270).
- [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md),
  [`docs/GLOSSARY.md`](docs/GLOSSARY.md) and `blut::prelude`.

### REL

Release 0.4.0-alpha.1, together with the scheduling track.

Status: done. Seven crates (blut, blut-types, blut-stats, blut-notify,
blut-dsl, blut-tui, blut-operator) were published to crates.io on 2026-12-21
from `6a056254`, the merge of #309, after a full CI run at that commit
(evidence in `artifacts/BLUT/keep/release-0.4.0-alpha.1/`). Each crate has a
`<crate>-v0.4.0-alpha.1` tag and the GitHub prerelease is `blut-v0.4.0-alpha.1`.
The quiet-host benchmark was not run for this alpha. The participation runs
listed under Participation were still owed at the release, and still are.

### Cookbook names and artifact kinds (#174, #175)

A short track of its own, in the same release. It starts after the foundation.

- **#174** Stage and recipe IDs qualified by cookbook, `<cookbook>.<name>`. An
  ambiguous short name becomes an error instead of resolving to whichever
  cookbook registered first. Status: landed (#246).
- **#175** Artifact kinds owned and exported by the cookbook that produces them,
  with a check that every kind a stage consumes has a producer. Status: landed
  (#250, `blut catalog check`).

## Scheduling track (0.4)

One desktop that also runs CI and builds: queue policies beyond FIFO,
backfill, fair share between projects, supersede, dependencies between jobs,
per-class systemd settings, presence and opt-in freezing, nested launches,
job-directory retention, and the GitHub Actions sidecar. The contracts are in
[`docs/HOST_SCHEDULING.md`](docs/HOST_SCHEDULING.md). Its commands and flags
are in `blut --help` (D8), and nothing changes without new
configuration. All of it shipped in 0.4.0-alpha.1. Each status below was
checked against the merged pull requests on 2026-12-20, and against the
recorded host runs on 2026-12-22.

### 0.4 scheduling track

- **SCH-FND** The foundation: types, `[queue]` keys, seams, stubs and reserved commands. Status: landed; nothing it adds does anything yet.
- **S1a-class-props** Per-class settings on BLUT's own units. Status: landed (#184).
- **S1b-host-show** `blut host show`: the read-only slice, decider and inert-control report (`blut.host/v1`). Status: landed.
- **S1c-host-setup** `blut host setup` and `[protect]`. Status: landed (#221); applying the drop-ins on the owner's host is still owed.
- **S2a-readings-rules** Session, logind and PSI readings; rules by needs. Status: landed.
- **S2b-presence-state** Presence and its admission envelope. Status: landed. Every presence tick (S2c) writes `presence.json`. Without a record fresher than three ticks (no launch running and no backstop timer installed, for example) presence reads as unknown (the present profile) unless overridden.
- **S2c-tick-freeze** The presence tick: opt-in freezing. Status: landed; nothing is frozen unless `[presence.freeze] classes = ["batch"]` and the node was launched with `--freezable`.
- **S3-sched** Per-node estimates and critical paths, frozen on each ticket and lease. Status: landed; no policy orders by them yet.
- **S3-wspt-cp** The `wspt` and `critical_path` policies. Status: landed.
- **S3-pack** The `pack` policy. Status: landed.
- **S3-fair** Fair share between projects. Status: landed; off unless `[queue.fair_share] enabled = true`.
- **S3-easy** EASY backfill (`[queue] backfill = "easy"`). Status: landed; conservative stays the default.
- **S3-supersede** Supersede. Status: landed; off unless `[queue.supersede] mode` is `report` or `enforce`.
- **S3-after** `--after`. Status: landed (#215).
- **S3-hybrid** The `hybrid` policy. Status: landed.
- **S3-sim** Queue traces and the simulator (`blut queue trace export`, `blut queue simulate`). Status: landed; no real trace replayed yet (host verification).
- **S3-gates** Per-policy acceptance gates. Status: landed (#241).
- **S4-env** `--env-pass`, `--attach`, `--log-max-bytes`. Status: landed (#192); `--attach` is the default since #275.
- **S4-nest** Nested launches under a parent lease: pool slots only, cancelled and paused with the parent. Status: landed.
- **S4-gha-core** `blut-gha`, shadow mode. Status: landed (#218); a run against the real GitHub App is still owed (it needs the owner).
- **S4-gha-live** `blut-gha`, live mode. Status: landed (#220); just-in-time runners on a real repository are still owed (they need the owner).
- **S5-retention** `--retain` and `blut queue prune-jobs`. Status: landed; nothing is pruned until the S5 shims pass `--retain` and the owner enables the timer H2 installs.
- **S5-shims** The `heavy`, `oneoff` and `priority-build` shims on the queue, `interlock.sh` over `blut queue rules`, `ciq` over the queue views, and an example `broker.toml` (`contrib/`). Status: landed as templates; H2 installs them on the host.
- **S6-harness** The responsiveness and utilisation harness (`scripts/responsiveness/`). Status: landed; the bake-off runs of 2026-12-19 and 2026-12-20 used it (S6-record).
- **S6-bakeoff** The H2 bake-off: today's wrappers against blut (`scripts/bakeoff/`, docs/BAKEOFF.md). Status: landed (#238).
- **S6-record** The recorded comparison of the arms. Status: owed. Runs were recorded on 2026-12-19 (`ci4`, `trace13`) and 2026-12-20 (`ci4s`, `trace13`) in `artifacts/BLUT/keep/bakeoff/`, and none proved H2: `ci4` was WORSE on supersede, the first `trace13` WORSE on throughput (median and 95th-percentile completion) and responsiveness, its rerun WORSE on correctness and responsiveness, and `ci4s` NO DIFFERENCE. The verdicts are in [`docs/DISTRIBUTED_VALIDATION.md`](docs/DISTRIBUTED_VALIDATION.md). A recorded rerun that proves H2 is still owed.
- **S7-blender** Adversarial robustness scenarios for the host queue (`scripts/blender/`, docs/BLENDER.md). Status: landed (#235).

### Participation (0.4)

Limits as operating-system caps on BLUT's own slice, and a default that does
not limit, and a cluster any machine can join. The decisions are in
[`docs/PARTICIPATION.md`](docs/PARTICIPATION.md) (2026-12-19). PT-EST, PT-JOIN,
PT-PLACE, PT-GPU and PT-PROOF2 were planned for 0.5 and built in 0.4; all of
this list shipped in 0.4.0-alpha.1 except where a status says it landed after
the release. The release went out without the recorded proof: the `present`,
`away` and `trace13` reruns and the two-machine run are still owed.

- **PT-ADM** Configurable admission (`[queue.admission]`); CPU and RAM admission off by default. Status: landed (#281).
- **PT-CAP** Participation profiles as live caps on BLUT's slice, switched by presence. Status: landed (#282). Since the release (unreleased): each cap is BLUT's own runtime drop-in, reconciled with the live slice on every tick and lifted by removing it; caps another BLUT left are lifted whatever state directory set them, unless a BLUT that still ticks holds them; two BLUTs no longer take turns rewriting one slice; caps 0.4.0-alpha.1 set are lifted on upgrade; and a `MemoryMax` is judged against the limit in force (docs/HOST_SCHEDULING.md).
- **PT-PROOF** Frame-time probe under CI load at the `present` profile, utilisation when away, and the trace13 rerun. Status: landed as a harness (#280); the recorded proof is owed. The runs recorded on 2026-12-20 failed: under `present` (40% of the cores, 6 GB) the frame-time p95 under load was 12.7 and 13.5 ms against 7.0 ms idle, and the `away` runs ran under the `present` runs' leftover caps (fixed since, see PT-CAP). Before a rerun the owner has to decide the `present` profile's policy (for example a cpuset through `AllowedCPUs`, a lower CPU ceiling, or relaxed frame-time thresholds).
- **PT-GAME** Interactive triggers (GameMode, fullscreen, named processes, foreign GPU use). Status: landed (#287).
- **PT-EST** Per-node estimates, a calibration run at join, `queue estimate --node`. Status: landed (#284). History keyed by node and profile, with `unknown` as the fallback for runs from before profiles were recorded, and `queue estimate --profile`, landed after the release (unreleased). `blut node calibrate` on the owner's desktop is owed; it needs the owner's go.
- **PT-JOIN** `blut cluster join`, `blut cluster leave`, `blut cluster status`; the queue class travels with the work. Status: landed (#286, security fixes #288); tested with two loopback nodes on one machine. Since the release (unreleased), text a peer sends is checked where it enters and escaped where it is printed. A join between two machines is owed (the real second machine, below).
- **PT-PLACE** Placement by earliest estimated finish under each node's profile (`blut queue estimate --place`). Status: landed (#289).
- **PT-GPU** GPU release by checkpoint-and-exit. Status: landed (#283); tested end to end with a fake GPU only. A real GPU preemption run is owed (below).
- **PT-PROOF2** The two-node bake-off. Status: landed as a harness (#290), smoke-run with a loopback second node on one host; the recorded run on a real second machine is owed.
- **Follow-ups** #291 (participation status in PARTICIPATION.md, untracked `.pyc`, BAKEOFF path) and #292 (preemption follows the same profile as the caps, mesh runs credited to the peer's node, auto spread). Status: landed.

## Cluster participation (0.5)

What is still 0.5 is evidence and two features the 0.4 packages left out
([`docs/PARTICIPATION.md`](docs/PARTICIPATION.md) §4, §5). Both features
landed after 0.4.0-alpha.1 and are unreleased; both evidence items are owed.

- **A real second machine.** The PT-PROOF2 recorded run (`schedule-cluster.toml`) and a two-machine mesh with real adverts and history. The owner picks the machine; docs/BAKEOFF.md lists what it needs. Status: owed.
- **A real GPU preemption run.** A real trainer preempted and resumed on this desktop, through the systemd path. Status: owed; needs the owner's go.
- **Gossip of adverts.** Each node signs its advert (generation and expiry) and pushes it, with the adverts it verified, to the members it is connected to. Peers take only adverts they verified (signature, expiry, generation, peer text, and the key check of key rotation) into a bounded cache, where each relaying member holds at most a share and an unknown signer never evicts a registered one; stale entries age out. `blut cluster status` lists the nodes it learned this way as indirect, with the advert's age ([`docs/PARTICIPATION.md`](docs/PARTICIPATION.md) P9). Status: landed (unreleased); tested in process with three loopback nodes. A two-machine run is part of the real second machine above.
- **Key rotation detected automatically.** `blut p2p keys rotate` signs the new key over with the old one; a peer that knew the old key accepts the new one on connect, hands it the old key's trust and node, and retires the old key, and no later statement rewrites that retirement. A new key with no valid statement is refused and shown by `blut cluster status` and `blut doctor`; for a refused chain the node's own key signed, presented by a key the registry holds at `registered` or more, they print the command that accepts it by hand, `blut p2p peers rotate --fingerprint`, with the fingerprint (over both halves of the key) left to read on the machine itself (PARTICIPATION.md P11). Peer-supplied text is checked where it enters and escaped where it is printed (`p2p::peer_text`). Status: landed (unreleased); tested on the loopback mesh. A seed's own rotation is not yet followed by its members.

## Semantic graphs on the executor (0.5)

`crates/blut-semantic` turns an authorized `blut-graph-core` plan into a
`CompiledPlan`, and a cookbook recipe runs that plan through the executor. It
refuses whatever the executor cannot honour: a wrong realm, a retry or memory
mismatch, transactional effects, session state, feedback or invocation inputs,
and a stage whose declared semantics are not the projection of its step's.
Everything in this section landed after 0.4.0-alpha.1 and is unreleased.

- **One total mapping of semantics.** `blut_semantic::projection` maps
  graph-core's `Determinism`, `Effect` and `Partiality` onto
  `blut_types::semantics`:
  - `BitExact` and `NumericallyEquivalent` map to `Deterministic`, and
    `Seeded` to the engine's own `Seeded` (next item);
  - `ExplicitGaps` maps to `Partial`;
  - `Transactional` stays refused.

  Each match names every graph-core variant and has no wildcard arm, so a new
  variant fails to compile until it is mapped; a test covers every variant.
  The adapter accepts a step only when its BLUT stage declares exactly the
  projection, so pure, idempotent, at-least-once and at-most-once steps and
  steps with explicit gaps now adapt. Status: landed.
- **Grow `blut_types::semantics` only where the executor acts on the
  difference.** `Determinism::Seeded` landed, because the executor acts on it:
  `CompiledPlan::with_seed` binds a run to a seed, and the executor hands it to
  each seeded stage as `StageContext::seed` and appends it to that stage's
  cache key, so two seeds are two cache entries and the same seed hits. Other
  stages keep their keys. The enum was already `#[non_exhaustive]`, so the
  variant is not a breaking change. A sub-plan a running plan spawns is bound
  to the run's seed unless its policy bound it to its own. Limit: a seeded
  node stays on the machine that launched it, because the SSH, p2p and cloud
  wires do not carry the seed; a placement that promises another machine
  (`ssh:`, `p2p`, `--launcher cloud`) fails the node. Status: landed.
- **A launch path.** A cookbook recipe's `compile_fn` calls
  `blut_semantic::compile_durable_plan` (graph-core compile, adapt, bind the
  seed) and returns the durable plan; `blut recipe run` runs it through the
  executor. `crates/blut-semantic/tests/launch.rs` runs a CPU-only toy graph
  (`ramp -> seeded jitter -> total`) that way, from the catalog and through
  `recipe run`. `plan run` has no semantic-graph form. Status: landed; the
  first real user, a LamQuant graph under BLUT, is still to come.

`blut_types::semantics` stays the engine's own contract. It is not replaced by
graph-core's types: the engine and the wasm32 keystone do not depend on
graph-core, and the dependency arrow keeps pointing from `blut-semantic`
inward.

## The GUI (0.5)

A visual plan editor in the `blut-web` sidecar, built on the read-only
experiment pages of 0.4. It opens, checks, saves and runs the same PlanSpec
files as the CLI, and imports, exports or delegates ComfyUI workflows. The
engine still gets no HTTP server.

Status: landed after 0.4.0-alpha.1, unreleased (`blut-web` is not published
to crates.io). The design is [`docs/GUI.md`](docs/GUI.md); its guard and
workspace seam, and all three packages, are in. Its tests run against a fake
CLI and a fake ComfyUI; no recorded run has driven a real plan run, ComfyUI
server or GPU from it. By package:

- **gui-editor: landed.** `blut-web --workspace DIR` serves the editor at
  `/plan`. It opens the workspace's PlanSpec `.json` files in a graph view
  (SVG, laid out the same way every time on the server, with the nodes, edges,
  gates and expansions also in tables) and a raw JSON view. A node panel picks
  stages from `<cli> catalog export`. Graph edits are typed operations the
  server applies (`set_name`, `add_node`, `set_node`, `remove_node`,
  `add_edge`, `remove_edge`, `move_edge`). Check runs `<cli> plan check`, so
  its verdict is the one `blut plan check` gives. Save writes only over the
  version that was read (409 otherwise), writes nothing when the bytes are
  unchanged, and is audited as `plan_edit` (a viewer token can open and check
  but not save). `.star` scripts open read-only and are evaluated by
  `blut-dsl`. The Run, Import and Export buttons call the gui-run and
  gui-comfy routes. Its answers are bounded as well as its requests (at most
  1000 problems listed, a 2 MiB rendering budget, tool output read to a
  limit, at most 64 edits an `apply`), and at most 4 tools and 4 renderings
  run at once (503 past that). Following a run's event stream on the page is
  not built; the page polls the launch's status and links to `/queue`.
- **gui-run:** landed. `POST /api/plan/run` copies the checked version of a
  workspace file to a private snapshot and runs `<cli> plan run SNAPSHOT
  --json --tenant default` detached, through the CLI's own typecheck, quota,
  queue, admission and run ledger (a dry run is `--dry-run`, waited for);
  `GET /api/plan/runs/{launch}` reports the job id, the exit code and the log
  tail. The guard: a per-launch token (picked up from the URL fragment and
  cleared), Host, Origin and fetch-metadata checks against DNS rebinding and
  CSRF, doubled headers refused, loopback host names accepted only from a
  loopback peer, loopback unless explicitly opted out of (refused before
  binding), confinement to the workspace, and rbac with every allow and deny
  audited. A run starts only the `--cli` resolved at start-up, never a file
  in the workspace, with `PATH`, `LD_LIBRARY_PATH` and `PYTHONPATH` cut to
  their absolute entries. Tested against a fake CLI and an attack matrix on
  every route; no real run is started by the tests.
- **gui-comfy:** landed. `POST /api/comfy/import` and `blut-web comfy import`
  turn a ComfyUI workflow (API format, or UI format of version 0.4 or 1) into
  a one-node `comfy.prompt` plan; `POST /api/comfy/export` and `blut-web comfy
  export` give the prompt back or refuse with every problem named. `blut-web
  comfy run` delegates the prompt to a ComfyUI server as the program of the
  `comfy` manifest cookbook (`crates/blut-web/cookbooks/comfy`). An import
  is bounded in memory and linear in its file, and a run in what it fetches
  (at most 10,000 files and 16 GiB). It is tested against a fake in-process
  ComfyUI only: a run against a real ComfyUI server and GPU is still owed.

## Explicitly not planned

These are charter decisions (ADR 0034, as amended by
[`docs/GENERAL_RUNNER.md`](docs/GENERAL_RUNNER.md) §1 and
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) §1), not gaps:

- **No HTTP server in the engine.** The dashboard is the `blut-web` sidecar.
- **No dynamic plugin loading.** No cookbook code is loaded into the engine. A
  cookbook is compiled in, or is a manifest whose programs run as contained
  processes.
- **No domain code.** No stages, recipes or model knowledge ship here; that is
  what a cookbook is for.
- **No plotting or log aggregation in the engine crate.** Curves belong to the
  `blut-tui` and `blut-web` sidecars, logs to journald.
- **No tracker server or tracker-as-record.** BLUT's own files are the record of
  a run. W&B, MLflow and Trackio are mirrors.
- **No resident experiment service.** Each trial is driven by a transient unit,
  and nothing running in the background proposes arms.

`scripts/scope_guard.sh` and `tools/check_engine_deps.py` enforce part of this
and will reject a PR that drifts.

## How to influence it

Open a Discussion for shape, an issue for a concrete gap. The most useful
contribution is evidence: if you run BLUT across machines and record what
happened, that moves a row in the ledger, which is the only thing that moves
this page.
