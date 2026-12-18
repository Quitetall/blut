<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Roadmap

What stands between `0.3.0-alpha.2` and a 1.0, stated as evidence that does not
exist yet rather than as features.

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
`0.3.0-alpha.2` adds the general runner.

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
`hpo`/`study`/`partition` on the cloud launcher, and retention of finished jobs.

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

Status: done. `blut pause`, `blut unpause`, `blut queue recover` and `blut queue install-recovery`. Recovery is tested with a changed boot id, not yet across a real reboot.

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
- **Queue class on the mesh.** The submitter's class does not travel with an
  `ExecutionRequest`, so a mesh worker admits every stage in its own class
  (`batch` by default).
- **Command cache keys depend on the checkout path.** The absolute `cwd` is
  part of the key, so the same repository at another path misses.
- **`blut run` has no `--shared-cache`.** A second `blut run` hits only through
  `BLUT_REMOTE_CACHE`; `blut plan run SPEC --shared-cache` uses the global cache.
- **Cancel from the cockpit's Jobs view** starts `current_exe() cancel`, which
  fails from the standalone `blut-tui` binary. The Queue view cancels in
  process.
- **`nix` is an unused dependency on Windows.**

## Experiments: champion vs challenger (0.4)

Make a challenger from the current champion in one command, train it under the
general runner, score it on the champion's benchmark suite and get a
statistical verdict. The design and the charter amendments are in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Everything in this section is planned for 0.4.0-alpha.1. None of it is in a 0.3
release, including one cut from a tree that already contains this page.

### GOLD

Goldens of today's behaviour that 0.4 has to keep.

Status: planned

### EX-FND

The foundation: experiment types, the experiment ledger, and the seams and hidden commands the other packages fill in.

Status: landed; every new command is hidden and not implemented yet.

### EX-stats

The comparison engine: a paired per-item test for checkpoints, a seed permutation test for configs, guardrails, and corrections for repeated looks and for sweeps.

Status: landed; the crate is complete and calibrated, and nothing calls it until EX-score.

### EX-overlay

Strict config overrides for arms, checked against the recipe's argument schema.

Status: landed as a library (`config::overlay`, `schema_path_status`, `validate_args_deep`); `exp arm` (EX-arms) is its first caller.

### EX-spec

`experiment.toml` and arm files, and `blut exp init`.

Status: landed (`exp::spec`, hidden `blut exp init` for recipes); script targets wait for CF-manifest and SA-script.

### EX-track-wire

The metric, parameter and summary lines a trainer prints for the built-in tracker.

Status: landed as a library and a contract (`blut_types::track`, CONTRACT.md revision 1.2); the engine reads the lines from EX-track-store on, and `blut_sdk.track` prints them from EX-sdk-track on.

### EX-runrec

Run-ledger records written by the engine for every recipe, plan and trial training run.

Status: landed (`run_record`, hidden `--intent` on `recipe run` and `plan run`); eval jobs' `trial.json` gets its subject once `RunFacts` can carry one.

### EX-alias-core

Champion and arm aliases in the model registry, with evidence on every move.

Status: landed as a library (`model_registry` champion and arm functions, `exp::aliases`, `model-path://`); the `exp` verbs that call it come with EX-champion-ops, EX-driver and EX-submit.

### EX-view

One reader behind the CLI, the TUI, the web pages and the SDK: `blut exp board`, `list` and `curves`.

Status: landed (`exp::view`, `exp::render`, `blut_types::experiment::view`, hidden `exp board|list|curves`); the TUI and web pages that read it come with EX-tui and EX-web.

### EX-launch

Launch seams for trials, and the detached unit that drives one.

Status: landed (`exp::unit::spawn_driver`, the trial and preflight tickets, `--wait unlimited`); a live run against the user's systemd is still owed.

### EX-notify

Verdict and champion events through `blut-notify`.

Status: planned

### EX-budget

GPU budgets: projection, reservation and per-job ceilings.

Status: landed as a library (`exp::budget`, `cost::projected_micros`); the submit and the trial driver that call it come with EX-submit and EX-driver.

### EX-stop

Early stopping of a losing challenger against the champion's training curve.

Status: landed as a library (`exp::stop`); the trial driver that installs it comes with EX-driver.

### EX-score

Scorecards from eval jobs, and verdicts: `blut exp verdict` and `score`.

Status: landed (`exp::scorecard`, `exp::items_store`, `exp::verdict`, hidden `exp verdict|score`); the driver that calls them after each eval job comes with EX-driver.

### EX-arms

`blut exp arm`: create, compare, check and retire challengers.

Status: landed (`exp::arms`, `exp::parent`, `exp::diff`, hidden `exp arm new|list|show|diff|check|kill|park|revive|rebase`); script arms wait for SA-script's resolver and scaffold.

### EX-track-store

The built-in tracker's store: metrics and parameters for every stage that prints them, command nodes included.

Status: landed (`framework::track`, `<job>/track/{metrics,params}.jsonl`, lineage `params` and `node_stages` tables); cookbook stages feed it from CB-R4 on, and `blut-track` mirrors it from EX-sinks-core on.

### EX-model-cli

`blut model list` and `show`, and `--json` output.

Status: landed (hidden `model list|show`, `--json` on `model resolve|history`, reserved aliases refused before any gate); unhidden at the release.

### EX-champion-ops

Promotion by policy or by approval, rollback, and protection of champion checkpoints from cache pruning.

Status: landed (`exp::champion`, `exp::reconcile`, `exp::retention`, hidden `exp use|promote|reject|rollback|reconcile|card` and `exp champion show`); the driver that applies the policy after each verdict comes with EX-driver, and `champion set` with EX-submit.

### EX-trial

The train and eval plans of a trial.

Status: landed as a library (`exp::trial`, hidden `exp trial plan`); EX-driver launches the plans, and the `score` suite path waits for SA-score and SA-node.

### EX-tui

An Experiments view in `blut-tui`.

Status: landed (`E` from the console and the cockpit: list, board with seed glyphs and holds, an arm's verdicts and curve chart; read only); runs on real experiments come with EX-submit.

### EX-web

Read-only experiment pages in `blut-web`.

Status: landed (`GET /api/exp…` as JSON or server-rendered HTML fragments, and the `/exp` page).

### EX-sdk-track

`blut_sdk.track`, a small wandb-style API that writes the built-in tracker's lines.

Status: landed (`import blut_sdk.track as wandb`: prints CONTRACT 1.2 lines under BLUT, writes the same track records standalone; the parity gate checks the §12 golden)

### EX-driver

The trial driver: train, score, compare, and resume after a crash.

Status: landed (`exp::driver`, hidden `exp trial run`, trial jobs relaunched by `queue recover`); `exp submit` that queues and starts it comes with EX-submit, and a script suite's eval job yields a scorecard once the SA-node and EX-score report layouts agree.

### EX-sweep

HPO samplers as a generator of arms.

Status: landed (`exp::generate`, hidden `exp arm sweep` and `exp arm import`: grids and random, tpe, gp and mvtpe draws as arm files, the `max_generated` cap across sweeps, killed and duplicate configs skipped)

### EX-sinks-core

The `blut-track` sidecar, with an MLflow mirror.

Status: landed (`crates/blut-track`: `blut track run|sync|status|doctor`, MLflow over REST, one custody chokepoint; hidden `exp link`); W&B and Trackio follow in EX-sinks-py.

### EX-submit

`blut exp submit`, approvals and `champion set`, with an end-to-end test on CPU.

Status: landed (`exp::submit`, `exp submit|approve|cancel|pause|unpause|resume`, `exp champion set|rescore|replicate`, `tests/exp_e2e.rs`); the detached loop on a host with real user systemd and lingering is a host check still owed.

### EX-sinks-py

W&B and Trackio mirrors.

Status: landed (`kind = "wandb"` offline, `sync = "on-finish"` off-box; `kind = "trackio"`; both through an embedded Python bridge, one child per sink, restarted after a crash); host runs against real `wandb` and `trackio` pending

### EX-sdk-exp

`blut_sdk.Experiment`, which drives `blut exp` from Python.

Status: landed (`arm_new`, `submit`, `board`, `wait`, `verdict`, `use` over `blut exp … --json`; the parity gate checks the fake binary's answers against the engine goldens); a run against a real experiment with a cookbook binary is a host check still owed.

### CF-manifest

The cookbook format `blut-cookbook.toml` v0.1: its parser, its command-line rules and its reference document.

Status: landed as a library (`cookbooks::{manifest, argv, schema}`, docs/COOKBOOK_FORMAT.md); `blut cookbook` waits for CF-catalog.

### SA-snapshot

Snapshots: a project's code is copied, its environment and its data are identified; a script's text is read without running it.

Status: planned

### SA-node

The engine stages `node` and `node_gpu`, which run a cookbook node or a script in a contained copy of its project.

Status: planned

### SA-script

A plain training script as an experiment's target or as an arm.

Status: planned

### SA-score

A scoring function in the project as the suite, with the model rebuilt by the arm's own code.

Status: planned

### SA-diagnose

What a run used, how fast it goes and what went wrong; `exp watch`.

Status: planned

### SA-preflight

Checks and a short capped run of an arm before its first trial.

Status: planned

### CF-catalog

`blut cookbook`: install, list, show, check and run cookbooks, and a check that they work without BLUT.

Status: landed, hidden until the release (`cookbooks::{install, lower, check}`, `blut cookbook`, manifest recipes in `recipe list|show|run`).

### CF-examples

Example cookbooks in Python and Rust, and `exp try`: from a script to a verdict in one command.

Status: planned

### REL

Release 0.4.0-alpha.1, together with the scheduling track.

Status: planned

### Cookbook names and artifact kinds (#174, #175)

A short track of its own, in the same release. It starts after the foundation.

- **#174** Stage and recipe IDs qualified by cookbook, `<cookbook>.<name>`. An
  ambiguous short name becomes an error instead of resolving to whichever
  cookbook registered first. Status: planned
- **#175** Artifact kinds owned and exported by the cookbook that produces them,
  with a check that every kind a stage consumes has a producer. Status: planned

## Scheduling track (0.4)

One desktop that also runs CI and builds: queue policies beyond FIFO,
backfill, fair share between projects, supersede, dependencies between jobs,
per-class systemd settings, presence and opt-in freezing, nested launches,
job-directory retention, and the GitHub Actions sidecar. The contracts are in
[`docs/HOST_SCHEDULING.md`](docs/HOST_SCHEDULING.md). Everything is hidden
until 0.4.0-alpha.1 is released, and nothing changes without new
configuration.

### 0.4 scheduling track

- **SCH-FND** The foundation: types, `[queue]` keys, seams, stubs and hidden commands. Status: landed; nothing it adds does anything yet.
- **S1a-class-props** Per-class settings on BLUT's own units. Status: planned
- **S1b-host-show** `blut host show`: the read-only slice, decider and inert-control report (`blut.host/v1`). Status: landed, hidden.
- **S1c-host-setup** `blut host setup` and `[protect]`. Status: planned
- **S2a-readings-rules** Session, logind and PSI readings; rules by needs. Status: landed, hidden.
- **S2b-presence-state** Presence and its admission envelope. Status: landed; nothing writes `presence.json` until S2c-tick-freeze, so presence reads as unknown (the present profile) unless overridden.
- **S2c-tick-freeze** The presence tick: opt-in freezing. Status: landed, hidden; nothing is frozen unless `[presence.freeze] classes = ["batch"]` and the node was launched with `--freezable`.
- **S3-sched** Per-node estimates and critical paths, frozen on each ticket and lease. Status: landed; no policy orders by them yet.
- **S3-wspt-cp** The `wspt` and `critical_path` policies. Status: landed, hidden.
- **S3-pack** The `pack` policy. Status: landed, hidden.
- **S3-fair** Fair share between projects. Status: landed, hidden; off unless `[queue.fair_share] enabled = true`.
- **S3-easy** EASY backfill (`[queue] backfill = "easy"`). Status: landed, hidden; conservative stays the default.
- **S3-supersede** Supersede. Status: landed, hidden; off unless `[queue.supersede] mode` is `report` or `enforce`.
- **S3-after** `--after`. Status: planned
- **S3-hybrid** The `hybrid` policy. Status: landed, hidden.
- **S3-sim** Queue traces and the simulator (`blut queue trace export`, `blut queue simulate`). Status: landed, hidden; no real trace replayed yet (host verification).
- **S3-gates** Per-policy acceptance gates. Status: planned
- **S4-env** `--env-pass`, `--attach`, `--log-max-bytes`. Status: planned
- **S4-nest** Nested launches under a parent lease: pool slots only, cancelled and paused with the parent. Status: landed, hidden.
- **S4-gha-core** `blut-gha`, shadow mode. Status: planned
- **S4-gha-live** `blut-gha`, live mode. Status: planned
- **S5-retention** `--retain` and `blut queue prune-jobs`. Status: landed, hidden; nothing is pruned until the S5 shims pass `--retain` and the owner enables the timer H2 installs.
- **S5-shims** The `heavy`, `oneoff` and `priority-build` shims on the queue, `interlock.sh` over `blut queue rules`, `ciq` over the queue views, and an example `broker.toml` (`contrib/`). Status: landed as templates; H2 installs them on the host.
- **S6-harness** The responsiveness and utilisation harness (`scripts/responsiveness/`). Status: landed; no recorded run yet (S6-record).
- **S6-record** The recorded comparison of the arms. Status: planned

## The GUI (0.5)

A visual plan editor in the `blut-web` sidecar, built on the read-only
experiment pages of 0.4. It would open, check, save and run the same PlanSpec
files as the CLI, and import, export or delegate ComfyUI workflows. The engine
still gets no HTTP server.

Status: not started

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
