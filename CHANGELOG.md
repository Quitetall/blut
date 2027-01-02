# Changelog

All notable changes to the **blut** engine crate are documented here. Format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`blut` is the domain-agnostic engine (Stage → Plan → Recipe → Registry + CLI +
resource broker). The user-facing binaries live in separate cookbook crates that
depend on this crate.

## [Unreleased]

`blut-graph-core` 0.4.0 is in the source and not published: crates.io keeps
0.3.0 (owner decision 2027-01-01), and no crate of 0.4.0-alpha.2 depends on
it. Its entries wait here until it is released.

### Breaking
- **`blut-graph-core` 0.4.0 closes three compiler gaps.** An input
  port bound at invocation was never checked: its proof and policy
  requirements now must be in the graph's contract, judged by the predicate
  edges use, or the compile fails with `CompileError::InvocationContractMismatch`.
  The same holds for a feedback edge's `Zeroed` or `ContentId` initial value
  (`InvalidFeedback`), and a subgraph's reference graph now assumes only the
  requirements every outer input port shares, not their union.
  The semantic pass dropped the graph's contract at a node mixing edge and
  invocation inputs or fed a feedback initial value, and ignored feedback
  edges, so a proof or fidelity the value had lost could still satisfy a
  requirement; both are now exact. A plan's `propagated_proofs` now covers
  every output it returns, not only those of nodes without an edge successor.
  `max_conversion_states` was reset for every candidate lowering and region
  candidates were held all at once, so a large graph could exhaust memory at
  compile time; both budgets, and the new `max_region_states`, are now spent
  across the whole compile. Graphs that compiled before can be refused; see
  the crate README's "Upgrading from 0.3.0". `blut-semantic` already refused
  invocation and feedback bindings and is unaffected beyond the version bump.
  `CompileLimits` gains `max_region_states`, `max_contract_labels` and
  `max_contract_bytes`, and `CompileError` gains `InvocationContractMismatch`;
  neither is `#[non_exhaustive]`, so a `CompileLimits { .. }` literal needs
  the fields (or `..CompileLimits::default()`) and an exhaustive `match` on
  `CompileError` the arm (recorded in `scripts/semver_exemptions.tsv` against
  0.3.0).

### Security
- **`blut-graph-core` 0.4.0 charges a search candidate for what lowering it
  walks, and checks a plan's contract labels by bisection.**
  `max_region_states` charged a candidate one per semantic region, but
  lowering it copied every port of its regions' node types and bound every
  edge, feedback edge and invocation input of the graph, and each edge's
  ports were found by scanning its node type's port list, there and in
  `verify_edges` and the feedback passes. Node types with many ports, bound by
  many edges, cost far more than they were charged: 12 nodes of 256 inputs
  and 256 outputs with two kernels each were charged 4.7% of the default
  budget and compiled in 24 s, and 16 passed every default limit. Each
  candidate after the compile's first is now charged one per region plus one
  per port of the graph's nodes and one per edge, feedback edge and
  invocation input, and ports are found through an index of each node type's
  port names built once per compile: the 12 nodes are refused with
  `SearchLimitExceeded` in 0.52 s, and a fan-in of 4,096 ports compiles in
  27 ms, where it took 84 ms. The first candidate, which a compile with
  nothing to search lowers alone, is charged its regions only, so any graph
  within `max_semantic_nodes` still fits the default budget. A search that
  fitted the old budget may now exhaust it; raise `max_region_states` for
  such a graph. The fused kernels that may start a region at each node are
  found once per compile, among the registered fused kernels whose first node
  type is that node's, and each node's kernels among those for its type:
  they were found for every kernel assignment by examining every registered
  kernel at every node, so kernels for node types the graph does not use
  multiplied the time per region state charged (4,000 of them made the 1,024
  assignments of a 10-node chain 47 times slower in an unoptimized build).
  `CompiledPlan::from_aot_bytes` checked each consumer
  port's required proof and policy labels by scanning its producer's, on
  untrusted bytes before comparing the `PlanId`: 32,000 required against
  32,000 provided, within the default `PlanLimits`, took 1.39 s per decode
  attempt. Labels are now found by bisection in the producer's list, which
  decode already requires sorted (8.7 ms), and `from_authorized_aot_bytes`,
  and so `decode_authorized_plan`, compares the realm and `PlanId` the bytes
  claim with the trusted ones before any other check (1.8 ms for those bytes
  under a wrong `PlanId`, where it took 1.70 s); bytes both malformed and
  unauthorized now get `RealmMismatch` or `UnauthorizedPlan`. The tests that
  run by default now catch conversion steps placed by matching every route
  against every region (unit tests count a region number's uses as they
  count identifier comparisons), a port found by scanning its node type's
  ports (unit tests count the port index's lookups, one per binding, and
  time a node type of 65,536 ports in every build), and kernels examined
  for every assignment. Times are release builds unless marked. Plans and
  `PlanId`s are unchanged.
- **`blut-graph-core` 0.4.0 no longer lowers a candidate in quadratic time,
  and a subgraph's reference graph no longer assumes the outer node's own
  policy requirement.** The semantic pass meets a node's policy requirement
  when any one input carries the label, so `materialize_subgraph` no longer
  puts that requirement into the contract of a node with inputs; an interface
  port that requires the label of another input is now refused
  (`InvocationContractMismatch`). Lowering a candidate was quadratic in the
  graph (conversion steps were placed once per region per route, buffers
  aliased by scanning every slot, fusion windows and feedback ports found by
  scanning every edge or step), so `max_region_states` did not bound the work
  it charged for; each is now linear up to a logarithmic factor, and a
  candidate is charged for the ports and edges it walks as well as its regions
  (the entry on ports and contract labels above).
  `max_subgraph_entries` was reset for every node instance, and
  `decode_authorized_plan`'s `max_contract_entries` for every plan step: both
  are now spent across the whole compile or decode, and a lowering used by
  many instances is validated once. `max_feedback_edges` was checked only
  after the assignment search had aligned every feedback edge for every
  assignment; it is now checked first. Wire and `PlanId`s are unchanged.
- **`blut-graph-core` 0.4.0 bounds the graph's contract.** The semantic pass
  copied the graph's required proofs and policy labels into the state at
  every node's input and output, and nothing bounded their number or length,
  so a graph of a few megabytes with one long label could make a compile
  hold gigabytes (twice the node count times the label's bytes, measured),
  and a feedback cycle with many proofs was solved over every label held as
  a string at every member. Labels are now held once and a node's state is
  one bit per label, and the new `CompileLimits::max_contract_labels` (1,024)
  and `max_contract_bytes` (64 KiB) refuse a larger contract with
  `CompileLimitExceeded` before any other pass.
- **`blut-graph-core` 0.4.0 no longer copies node configuration into every
  candidate.** `max_region_states` charges one per semantic region the search
  builds, but each region copied its nodes' configurations twice, and a
  configuration may be as large as its schema allows (a `Bytes` or `Text`
  field up to 4 GiB), so the budget bounded regions, not the bytes copied: 8
  fusible pairs with 4 KiB configurations made a compile allocate 39 MB more
  than with none (`tests/compile_bounds.rs` against the old code).
  Candidates now carry no configuration, regions are moved into the plan
  rather than cloned, and the selected plan's steps receive their nodes'
  configurations once. Plans and `PlanId`s are unchanged.
- **`blut-graph-core`'s plan decoder no longer takes time quadratic in a
  step's fan-in or fan-out.** `CompiledPlan::from_aot_bytes`, which
  `from_authorized_aot_bytes` and `decode_authorized_plan` run on untrusted
  bytes before they compare the `PlanId`, checked each buffer by scanning its
  producer's output bindings and each consumer's input bindings, and each
  input binding by scanning its buffer's consumers, so a forged plan in which
  one step binds, or one buffer feeds, tens of thousands of others cost the
  square of that count per decode attempt. Bindings are now indexed once per
  decode, and a buffer's consumers, already checked sorted, are searched by
  bisection.

## [0.4.0-alpha.2] — 2027-01-01

Since 0.4.0-alpha.1. Seeded stages, semantic graphs on the executor, gossip
of adverts, key rotation and the GUI (`blut-web --workspace`) are new in this
cycle; a Fixed or Security entry that names one of them hardens code that no
earlier release had.

### Breaking
- **A present profile that names classes and sets no `ram` now budgets
  free memory (docs/PARTICIPATION.md P15, owner decision 2027-01-01).**
  Its classes' nodes start only while what is in use plus their footprint
  leaves its new `ram_reserve` (8 GiB by default) free, where before only
  the box's 2 GiB reserve applied. `ram_reserve = 0` keeps only
  `[queue.admission] reserve`; a fixed `ram` is unchanged.
  `PresenceProfile` gains `free_ram_reserve`;
  `presence::envelope_holds` takes the admission's memory reading.
- **`PresenceConfig` gains `mode`, `responsive`, `responsive_profile`,
  `background_profile`, `idle_takes_over` and `windows`, and
  `sched::PresenceView` gains `rule` and `rule_why`** (docs/PARTICIPATION.md
  P16). A literal of either names them (or `..Default::default()`); a
  config that names `background` as a profile no trigger selects now
  parses, as BLUT's own `background_profile` when it defines none.
- **A `broker.toml` that uses a key new in this release does not load in
  0.4.0-alpha.1 or older.** Every table of the file refuses a key it does
  not know, so an older `blut` refuses the whole file when it holds the new
  top-level `[trees]` table, one of the new `[presence]` keys (`mode`,
  `responsive`, `responsive_profile`, `background_profile`,
  `idle_takes_over`, `release`, `drain_max_secs`, `[[presence.windows]]`),
  a profile's `ram_reserve`, `cpuset` or `release`, a trigger's `release`,
  or `[queue.admission]`'s `reserve` or `default_ram`. Upgrade every host
  that reads the file before adding them.
- **`custody::LaunchInputs` gains `stages`, `LeafClass` gains `Engine`,
  `record::InputEntry` gains `stage`.** A `LaunchInputs { values }` literal
  needs `..Default::default()` (or `push_staged`); a `match` on
  `LeafClass` needs the `Engine` arm; an `InputEntry` literal names
  `stage`. Records without `stage` still read, their values judged leaf by
  leaf (docs/EXPORT_BOUNDARY.md §3.3, §5.2).
- **`p2p::MeshNode::forward_status` is removed.** It sent any stage event to a peer with no leave check, and nothing called it. A worker's status reaches its submitter through the gated paths only.
- **`LaunchJudge::restriction_epoch` returns `Option<custody::gate::RestrictionEpoch>`**,
  not a `u64` (Security, L3): each store's epoch and generation, compared
  with `custody::gate::same_epoch`; `None` is unknown and never the same.
- **`TrainerLine::Params`, `Summary` and `Identity` are struct variants
  with a `restricted` field** (`{params, restricted}`, `{values,
  restricted}`, `{identity, restricted}`), and `MetricPoint`,
  `ParamRecord`, `SummaryRecord`, `IdentityRecord` and
  `lineage_db::MetricRow` gain `restricted` (Security, EMIT-S1). A record's
  `new` sets it `true`, and a record or row read without it is `true`. A
  `match` on the old tuple variants, and a `MetricRow { .. }` literal, need
  the field; `MetricRow` no longer derives `Default`. In blut-track,
  `DeliverError` gains `Unjudged` (the engine gave no verdict on the names)
  and an off-box delivery needs the engine's CLI
  (`Custody::judging_names_with`).
- **`AdmissionQuery` gains `step`, and `FootprintStore` writes fail closed.**
  `AdmissionQuery::step` (`with_step`) is the node's identity memory
  admission learns its footprint under; code that builds the struct names
  it. `FootprintStore::record`, `record_flat`, `forget` and `forget_recipe`
  return an error, writing nothing, when the store file cannot be read
  (`FootprintStore::health`, `StoreHealth`), where they rewrote it from an
  empty map.
- **Memory is admitted by default (docs/PARTICIPATION.md P14, owner decision
  2026-12-26).** `[queue.admission] ram` now defaults to `true`, for every
  class: on the host queue a node is billed a footprint (its declared `ram=`
  raised to its step's measured peak, else that peak, else the new
  `[queue.admission] default_ram`, 2 GiB) and waits on `capacity.ram` until
  BLUT's committed memory (each running node at the larger of its footprint
  and its units' use now, plus `MemTotal - MemAvailable` outside them) and
  its footprint fit the probed RAM less the new `[queue.admission] reserve`
  (2 GiB), or `[queue.capacity] ram` as it is. A measured or default
  footprint is billed at most that, and only a declared `ram=` above it is
  refused. While present, a profile's `ram` is also an admission cap for
  its classes (`presence.ram`; the free-memory budget since 2027-01-01,
  under Changed). `ram = false` (globally or per class) turns
  it off. CPU stays ungated. `blut queue simulate` bills the default
  footprint too, except for a trace recorded before `[queue.admission]`
  existed. `AdmissionConfig` gains `reserve` and `default_ram`.
- **The launch-wide RAM gates no longer take a floor or read free RAM.**
  `TenantAdmission::executor_budget_gib()` and `TenantAdmission::reserve(fp)`
  lose their `floor_gib` argument: the executor's budget is the tenant's
  share of `MemTotal` less `[queue.admission] reserve`, and a reservation is
  refused only when the footprint could never fit that.
  `live_headroom_hold` and `wait_for_live_headroom` are removed, and no
  launch is held on `free_ram` any more (a `[[rules]]` rule of that name
  still holds as configured). Of this cycle's additions, `LiveRam` and
  `wait_for_live_headroom_reading` are gone again, and
  `TenantAdmission::prepare_from(tenant, snapshot)` takes no `LiveRam`.
- **`StageError::Preempted { detail }` and `run_ledger::Outcome::Preempted`
  are new variants** (GPU release modes, P12). Neither enum is
  `#[non_exhaustive]`, so an exhaustive `match` on them needs an arm. A stage
  returns `Preempted` when its trainer stopped at a checkpoint on request
  (exit 75); it replaces the engine's private `broker::preempt::Preempted`
  error. The run ledger's `outcome` gains `"preempted"`: binaries at or
  before 0.4.0-alpha.1 count such a line as malformed and refuse
  `mark-canonical` and `gc` while it is there (docs/EXPERIMENTS.md D5).
- **`ExecutionRequest` gains `leave_check`, and `p2p::mesh_runner::dispatch_stage`
  takes a `LeaveCheck`.** The request carries the job's custody, which an
  adapter asks right before each send (`ExecutionRequest::may_leave_now`);
  it is not serialized. Code that builds a request names it, usually
  `leave_check: None` (a request with none is judged by its class alone).
  A caller of `dispatch_stage` (also `p2p::dispatch_stage`) passes the check
  its input is sent under (docs/EXPORT_BOUNDARY.md §4.2). The check is an
  `Arc<dyn LeaveCheck>`, so `ExecutionRequest` is no longer `UnwindSafe` or
  `RefUnwindSafe` (recorded in `scripts/semver_exemptions.tsv`).
- **`StageContext` gains `handoff` and `release`.** It is
  `#[non_exhaustive]`; code that builds one uses `StageContext::for_test`.
- **`StageEvent::StageAdmitted` and `StageEvent::StagePlaced` gain a
  `profile` field** (the participation profile, PT-EST). Code that builds
  them names it, usually `profile: None`. Status lines without it still parse.
- **The export boundary is an allowlist: what it does not know is withheld
  (D9 reversed).** In 0.4.0-alpha.1 an export showed what no marker
  restricted, and a hash no store knew was shown. Now a job, hash, record,
  model, tenant or path is shown only when the boundary can vouch for it
  (docs/EXPORT_BOUNDARY.md), and a launch argument that names what no store
  knows (a hash, a job, a `run://`, `dataset://` or `model://` handle, a
  remote URL outside the open prefixes) makes the launch Restricted, so
  `--require-open` and the web's launches refuse it.
- **Legacy jobs are withheld.** A job minted by 0.4.0-alpha.1 or earlier
  has no v2 custody record, so it leaves no export, no web answer and no
  sidecar line, and its outputs are not shown, until it is re-run or `blut
  export attest <job> --open --note TEXT` opens it on the owner's word
  (`--before DATE --tenant T` lists first and needs `--yes`). `blut export
  migrate` (run by the first `lineage reindex`) rewrites every `custody`
  word to `restricted`; `why`, `audit` and `rejudge` say what is withheld
  and why (docs/EXPORT_BOUNDARY.md §12).
- **A job's custody is its v2 record, `custody.json`.** A launch writes it
  once, before the run (owner-only, read-only, beside `custody-inputs.json`
  and the append-only `custody.log.jsonl`), through
  `custody::record::record_launch`, the one writer; the unreleased
  `write_custody` and `write_launch_markers` are removed. The job's
  `custody` marker holds the word `v2`, which `DataClass::from_marker` reads
  as Restricted, so a 0.4.0-alpha.1 binary or sidecar keeps every new job on
  the box. `blut_types::trust::JobCustody::of_markers` (new this cycle)
  reads a missing custody marker as Restricted for every job and an
  unreadable one as Restricted; the sidecars admit a job only by
  `JobCustody::of_record`.
- **The lineage walkers take a `LocalOnly`.** `LineageDb::trace(local,
  hash)`, `graph_upstream(local, hash)`, `model_card(local, hash)` and
  `run_diff(local, a, b)`, and `dataset_sources::upstream_licences(local,
  lineage, datasets, hash)` and `model_card_with_licences`, take the
  capability of a view that stays on this box (`LocalOnly::box_owner()`) in
  place of the trailing `exclude_restricted: bool` (`trace` and `run_diff`
  had none), and walk every artifact: `trace` no longer refuses a restricted
  one, and `run_diff` keeps its refusals. blut-web cannot make a
  `LocalOnly`; an export builds its views through `ExportBoundary` (`graph`,
  `card`, `trace`, `diff`, `catalog`). `trace` and `run_diff` gain a
  parameter (recorded in `scripts/semver_exemptions.tsv`).
- **Exports print typed cloud forms.** `lineage graph|card|trace --json`,
  `dataset catalog search --cloud`, `exp card --json`, the experiment export
  forms and every blut-web export answer are the `blut_types::cloud` forms,
  built only of admitted ids and classed values and emitted through
  `cloud::gatekeeper`: a graph or trace ends at the first withheld hop with
  no placeholder, no form counts what it leaves out, and a refusal is a
  kind and fixed text. The unreleased backstop (`export::redact`, `scrub`,
  the `WITHHELD` placeholder) is removed.
- **`--include-error-text` reaches local sinks only.** In 0.4.0-alpha.1
  blut-notify put an event's error text and a verdict's reason text in
  every sink's summary, off-box ones included, where custody allowed. Now
  an off-box sink receives only an `OffBoxBody`, the JSON of a typed
  `Notice` about a job `JobCustody::of_record` admitted, never free text,
  and the flag adds the text to local sinks' summaries alone, never for
  restricted data.
- **blut-notify holds what it cannot send.** `NotifyError::RestrictedOutbound`
  is replaced by `NotifyError::Held` (an off-box sink, and nothing typed of
  an admitted job to send it); `breach_to_envelope` is removed, and
  `notify_breaches(sink, breaches, jobs_dir, custodian)` admits each
  breach's job before a breach leaves the box. `SlaBreach` gains `admitted`,
  written only when the producer's boundary admitted the job (recorded in
  `scripts/semver_exemptions.tsv`).
- **The stage cache has custody namespaces.** The remote tier is read and
  written under `custody-v2/open/` (after the tenant's `cache/<tenant>/`),
  only by an Open launch, and the global cache under
  `<global>/<tenant>/custody-v2/{open,restricted}/`; entries written before
  are never read, so the first runs after the upgrade miss. An invocation
  record that names its writer is version 3 (`CacheRecord` gains `writer`
  and `seal`, recorded in `scripts/semver_exemptions.tsv`): the host, job id
  and SHA-256 of `custody.json`, sealed by the writer's host (see Security),
  and a lookup takes an `open` entry only on the writer's host while that
  job is Open (docs/EXPORT_BOUNDARY.md §10). `framework::CacheHandle` gains
  a private `custody`, so a `CacheHandle { .. }` literal no longer builds:
  `CacheHandle::job_local` and its `with_*` methods do (recorded in
  `scripts/semver_exemptions.tsv`).
- **`TrainError` gains `NotOpen`**: a launch let through by `--require-open`
  that is not Open once recorded. `TrainError` is not `#[non_exhaustive]`,
  so an exhaustive `match` needs the arm (recorded in
  `scripts/semver_exemptions.tsv`).
- **`ArtifactMetadata` gains `files`**, each file of the artifact by its
  plain SHA-256 (`FileDigest`), `None` when unknown. Code that builds it uses
  `ArtifactMetadata::new` or `legacy`, which leave it `None` (recorded in
  `scripts/semver_exemptions.tsv`).
- **`dataset_registry::export_withholds` and `LineageDb::shows` are removed**
  (unreleased): `ExportBoundary::allows` is the one predicate.
- **`framework::CacheHit` gains `files`**, the SHA-256 of each file of the
  restored artifact, which the cache-hit sidecar records (recorded in
  `scripts/semver_exemptions.tsv`).
- **Exports open every store read-only.** `blut lineage graph|card|trace`
  and `dataset catalog search --cloud` no longer create a missing registry
  or index, and an index a binary from before ingest lowercased hashes wrote
  is refused (`export refused`) until `blut lineage reindex`, which now
  always opens the index for writing, migrates it. The web dashboard's cost
  totals count only the rows an export may show: where the boundary
  withholds a job of an open tenant, the total is below the spend the
  budget guard counts.
- **`run_ledger::exportable` is the export boundary's tenant rule**
  (`export::tenant_allowed`): a label must also be canonical, so `"   "`
  and `" lamquant"`, which were exportable, are not. A behaviour change no
  lint reports (noted in `scripts/semver_exemptions.tsv`).
- **blut-web's answers changed with the export boundary.** Every route that
  reads through it (each route `export::surfaces::WEB_ROUTES` classifies as
  an export: the job list, a job's status, events and cancel, a launch, the
  lineage graph, card and run diff, the model pointer, cost, the queue and
  the experiment views) answers `503 export refused` where the stores cannot
  be read or judged. In 0.4.0-alpha.1 the job list, a job's status and
  events, the lineage graph and card, the model pointer, the queue and the
  experiment views answered 500 with the engine's error there, the run diff
  404 with the engine's error, and cost, a launch and a cancel judged
  nothing. `GET /api/cost` drops `withheld_restricted_rows`. `POST
  /api/jobs/{id}/cancel` answers `message` in place of the CLI's `stdout`
  and `stderr`, and `404 no such job` for a job it does not know or the
  boundary withholds. `POST /api/jobs` drops `log`, and answers 403 for a
  launch that reads restricted data or names what no store knows. The job
  routes answer `no such job` where they answered `job is not exportable`.
  The lineage graph, card and run diff and every `/api/exp` route answer
  `503 export refused` to every request until their typed forms are served:
  the card's `no card for artifact` and the run diff's engine errors are
  gone. A launch
  or cancel whose CLI process fails to start answers 502 with a fixed text
  where it answered `exec <cli> failed: <error>`; in the GUI (`blut-web
  --workspace`, new in this cycle), a CLI that was not found when blut-web
  started is still named in that answer.
- **`p2p::cluster::status` takes a key check, and `StatusRow` gains
  `indirect`, `via` and `age_secs`** (gossip of adverts, see Added). The
  check is `&cluster::KeyChecker`, what this machine makes of a node identity
  claimed by a key (`p2p::rotation::check_key` over its registry and node
  bindings); `|_, _| KeyCheck::Unbound` refuses nothing. Code that builds a
  `StatusRow` names the new fields (`false`, `None`, `None` for a node that
  answered itself). `MeshFrame` gains `AdvertGossip` and, with key
  rotation (see Added), `KeyRotation`; it is not `#[non_exhaustive]`
  (recorded in `scripts/semver_exemptions.tsv`).
- **`rbac::Action` gains `PlanEdit`** (the 0.5 GUI's editor writes, see
  Added). `Action` is not `#[non_exhaustive]`, so an exhaustive `match` on it
  needs the new arm (recorded in `scripts/semver_exemptions.tsv`).
- **`rbac::Action` gains `HostPresence`** (the Computer page's changes, see
  Added), audited as `host_presence`, operator. An exhaustive `match` on
  `Action` needs the new arm (recorded in `scripts/semver_exemptions.tsv`).
  `PlanEdit` and `HostPresence` are declared with the operator's actions,
  before the admin's, so `PlanPromote`, `PlanRollback`, `SecretSet`,
  `TokenAdmin` and `TenantAdmin` cast (`as`) to numbers two higher than in
  0.4.0-alpha.1 (5 → 7 through 9 → 11; recorded in
  `scripts/semver_exemptions.tsv`). Their serialized names are unchanged.
- **`blut_types::semantics::Determinism` and `history::EstimateBasis`
  number their variants differently.** `Seeded` is declared before
  `Nondeterministic`, and `UnknownProfile` and `AnyProfile` before
  `Calibrated`, in the order each list reads (see Added), so three variants
  cast (`as`) to other numbers: `Determinism::Nondeterministic` 1 → 2,
  `EstimateBasis::Calibrated` 1 → 3 and `EstimateBasis::AllNodes` 2 → 4
  (recorded in `scripts/semver_exemptions.tsv`). Both enums are
  `#[non_exhaustive]`, so no `match` breaks, and their serialized names are
  unchanged.

### Added
- **`blut-export-derive` 0.4.0-alpha.2, a new crate:** `#[derive(Classified)]`
  for the export boundary's typed emission (docs/EXPORT_BOUNDARY.md §7.1). A
  struct or enum derives `blut_types::cloud::Classified` only when every field
  it serializes is itself `Classified`, so a field without a class does not
  compile. `blut-types` depends on it at the exact version and re-exports it
  as `blut_types::cloud::Classified`; depend on `blut-types`, not on it.
- **Participation modes: how much BLUT takes while the owner is there is a
  setting** (docs/PARTICIPATION.md P16, PT-MODE, owner decision
  2027-01-01). `[presence] mode` is `auto` (the default, as before:
  presence decides), `responsive` (the desktop first, whatever the
  readings: `responsive_profile`, default `present`, `limited` or
  `paused`) or `background` (finish jobs while present: BLUT's own
  `background` profile, the present classes at what memory is free less
  the reserve with the present GPU caps, no CPU cap or pin; away still
  runs `away`). `blut host
  presence mode MODE [--paused|--limited] [--for DUR]` sets it live and
  `--reset` returns to the config. `[[presence.windows]]` (`days`, local
  `hours`, `responsive`) put the desktop first at set times whatever the
  mode; `idle_takes_over = false` keeps idleness from ever giving BLUT
  the away profile. First match wins: an override > a time window > the
  mode > presence detection, printed by `blut host presence --help`.
  Paused holds new starts of the responsive profile's classes on
  `presence.paused` and freezes their `--freezable` batch nodes under
  `[presence.freeze]`, thawed when it ends; other running work runs on
  under the profile's caps, and GPU work is taken back by the profile's
  release mode. `blut host presence show`, `blut status`, `blut host show`,
  the queue views, the TUI status bar and the web Computer page name the
  rule in force and why.
- **`[trees]` in `broker.toml`: a host prunes the checkouts sent to it.**
  Every `node-exec --receive-tree` prunes the host's received trees by its
  own `max_bytes` (default 4G, all trees together) and `max_age` (default
  7d), least recently used first, never one a node uses or was just sent,
  never the tree being received. The trees are listed in
  `<admission state dir>/received-trees/` (docs/GENERAL_RUNNER.md,
  Placement). `NodeScope::ram_ceiling` / `with_ram_ceiling` carry the host's
  RAM ceiling to containment.
- **`sync = "git"`: a command node placed on an SSH host takes its code
  with it** (docs/GENERAL_RUNNER.md, "Placement"). The submitter sends the
  commit of the git checkout that holds the node's `cwd` (tracked files,
  no uncommitted changes) to the same path on the host
  (`node-exec --receive-tree`), once per commit. Every path of the commit
  lies inside the checkout, which is judged Open here as a whole-directory
  read (withheld for any withheld record, job or link inside it), and
  asked again right before each send; a checkout
  whose archive could differ from its files (skip-worktree or
  assume-unchanged entries, submodules, symlinks out of it, `export-subst`
  or `export-ignore`) is refused. The host unpacks it only
  into an open root of its own and replaces only a tree it received.
  `CommandSpec::sync` (`TreeSync::Git`, absent by default, so no other
  node's cache key moves).
- **Outside jobs: the slot wrappers' work shows in the queue views, read-only
  (docs/HOST_SCHEDULING.md "Outside jobs", owner decision 2026-12-27).**
  Jobs that `heavy`, `oneoff` and `priority-build` run in their own flock
  slots are noted by the wrapper (hidden `blut queue outside wait|run|end`,
  one atomic file per job and phase under `$XDG_RUNTIME_DIR/blut/outside`)
  and listed as their own group, "outside (slot wrappers)", with pool,
  state, time waited and run, pid, session and command, by
  `blut queue status` and `queue view`, the TUI's Queue view and, to the
  launch token on a server only this machine reaches, the Computer page
  (`GET /api/host/outside`). BLUT does not schedule, pause or cancel them;
  the wrappers' slots decide as before. A job whose wrapper is gone is
  dropped, ended ones after 10 minutes, and the records are bounded.
  Outside jobs are local only: they are not in the queue snapshot or its
  JSON, no export, notifier or typed view names them (a source scan holds
  this), and `/api/host/outside` answers anyone but the owner with one
  fixed refusal. The wrapper side is a patch,
  `contrib/slot-wrappers/heavy-outside-notes.patch`, applied by hand: its
  notes run in the background, without the slot locks, and never change
  the job's slot or exit code.
- **While the owner is there, BLUT keeps off the desktop's cores
  (docs/HOST_SCHEDULING.md PT-PIN, docs/PARTICIPATION.md P13).** A presence
  profile gains `cpuset`: `"auto"`, a CPU list (`"16-31"`) or `"off"`. The
  presence tick sets it as `AllowedCPUs=` on BLUT's slice, as one more of
  BLUT's participation drop-ins (`40-blut-participation-AllowedCPUs.conf`),
  so it is lifted the same way: on `away`, with `[presence]` off, and by any
  BLUT's tick after the BLUT that set it stopped ticking. `"auto"` is the
  host's efficiency cores, read each tick from `/sys/devices/cpu_atom/cpus`
  (less offline CPUs, and only while `/sys/devices/cpu_core/cpus` lists
  performance cores); a host without them gets no pin and a note saying
  why. When the user manager lacks the cpuset controller (no `cpuset` in its
  `cgroup.controllers`; stock systemd 262 delegates `pids memory cpu` only),
  `AllowedCPUs=` would not be enforced: nothing is pinned, the other caps
  apply, and `blut host show` (`participation.cpuset`) and `blut doctor`
  (`presence.cpuset`, with the `Delegate=` drop-in to add) warn.
  `participation.json`, `blut queue tick --json` and `blut host show --json`
  report `cpuset` (`wanted`, `cpus`, `controller`, `note`). The bake-off's
  `run.sh` treats `AllowedCPUs` as a cap (lifted between arms, refused in a
  foreign drop-in), `sample.py` records `limits.cpus_allowed`, and
  `participation.py` fails an `away` run with a pin in force.
- **The GPU handoff in the cockpit and the tray (docs/HOST_SCHEDULING.md,
  PT-GPU-UI).** `blut tui` gains `U`, the GPU handoff view: who has the GPU
  and why, each GPU job's state, release, last checkpoint, next checkpoint
  and what stopping it now would lose, and the keys `n` (use the GPU at the
  next checkpoint), `t` (now, behind a confirm that states the loss), `g`
  (give it back), `a` (back to automatic) and `d` (1 hour, 3 hours, until
  morning). The status bar shows who has the GPU on every view. The new
  `blut-tray` sidecar shows the same in the desktop's tray (a
  StatusNotifierItem, KDE Plasma on Wayland included), with the same actions
  in its menu and "Open BLUT"; `contrib/desktop/blut-tray.desktop` starts it
  at login. Both read `blut host presence show --json` and act only through
  `blut host presence set|clear`.
- **GPU release modes (docs/PARTICIPATION.md P12, PT-REL).** The owner
  chooses how a training job gives the GPU back: `next-checkpoint` (it stops
  at its next scheduled checkpoint, losing nothing), `graceful` (SIGTERM, as
  PT-GPU did) or `now` (SIGKILL to the whole node). `release` on
  `[presence]`, on a profile and on a trigger, and `blut host presence set
  --release MODE`, choose it, first the request, then the trigger, then the
  profile; `[presence] drain_max_secs` (default 1800) turns a drain still
  pending into `graceful`. A release only gets stronger, and giving the GPU
  back cancels a pending drain. A command node declares `drain = true`
  (needs `preemptible`) and gets `BLUT_DRAIN_FILE` and
  `BLUT_CHECKPOINT_STATUS`; exit 75 after a request is preempted and costs
  no retry (CONTRACT.md revision 1.3, §13). A library stage declares
  `Stage::preemptible` and `Stage::drains`, reads the two files from
  `StageContext::handoff` (`StageHandoff::apply_to` sets them on its
  trainer's `Command`), puts a `StageRelease` handle (`terminate` for
  SIGTERM, `kill` for SIGKILL) in `StageContext::release`, and returns
  `StageError::Preempted` when its trainer exited 75; the executor watches
  the request for command and library stages alike. `blut host presence set
  --profile NAME` selects a profile by hand. `blut host presence show
  --json` adds `gpu_jobs` (state, the release under way, the last checkpoint
  status, `lose_if_now_secs`, `next_checkpoint_in_secs`), `override`,
  `release`, `profiles`, `participation`, `drain_max_secs` and
  `preempt_grace_secs`; the set result adds `profile`, `release`, `by` and
  `reason`. New API: `blut_types::sched::ReleaseMode`, `TicketMeta::drain`,
  `Stage::drains`, `StageDyn::drains_erased`, `CommandSpec::drain`,
  `framework::{StageHandoff, StageRelease, ReleaseSlot}`,
  `StageContext::{handoff, release}`, `StageError::Preempted`,
  `run_ledger::Outcome::Preempted`,
  `PresenceConfig::{release, drain_max_secs, release_mode, profile_named}`,
  `PresenceProfile::{release, caps_gpu}`, `Trigger::release`,
  `ReleaseSource`, `containment::Signaller` and
  `ContainedChild::signaller`. New `events.jsonl` kind `presence_release`.
- **The Computer page and `blut-web open` (the GPU handoff's GUI,
  [docs/GUI.md](docs/GUI.md) §8–9).** `/host` shows whether you count as
  present, the profile and why, the caps, and each GPU job's state, last and
  next checkpoint and what stopping it now would lose; its buttons run
  `blut host presence set present --release next-checkpoint|now`, `set
  away` and `clear` for 1 h, 3 h or until a time (at most 24 h), with the
  "now" confirmation in the page and a "Stop now instead" on a pending
  drain. The `/api/host` routes are on with `--workspace` or with the new
  `--computer` (loopback only, its own launch token), behind the GUI's
  guard; a change is audited as `host_presence` before its body is read,
  its body (1 KiB, 5 s) is read in an intake slot and only the CLI run holds
  the change slot, and the CLI's answer is parsed into typed, bounded
  structs, re-serialized and escaped. GPU jobs the export boundary withholds
  are left out, uncounted, and the host-wide frozen count is not served.
  `blut-web open` starts `blut-web --computer` when nothing serves
  127.0.0.1:7838 and opens the page through a private 0600 page handed to
  `xdg-open`, so the token is on no command line;
  `contrib/desktop/blut.desktop` (with an icon) and
  `contrib/systemd/blut-web.service` (a user unit, not enabled) make it an
  app.
- **Launch custody and the export boundary's helpers.**
  `export::launch_custody` and `ExportBoundary::launch_class` judge a
  launch; `jobs::write_custody` records it under
  `blut_types::trust::CUSTODY_MARKER`, which `DataClass::{marker,
  from_marker, stricter}` read and compare; `ExportBoundary::redact_typed`
  redacts a value as its own type; `exp::champion::card_with` hands a card
  to its printer with the boundary that judged it; `queue::waiting_order`
  lists the waiting queue; `catalog::open_tags_read_only`;
  `blut_metrics::{status_exportable, line_exportable}`; blut-track's
  `Custody::{with_job_marker, restricted}`.
- **Seeded stages: `Determinism::Seeded`, `CompiledPlan::with_seed` and
  `StageContext::seed`.** A stage that declares `Seeded` (with
  `DETERMINISTIC = true`) is handed the seed its run is bound to, and the
  executor appends that seed to the stage's cache key after the partition: two
  seeds are two cache entries, the same seed hits, and the plan's other nodes
  keep their keys. A plan never bound keys its seeded nodes exactly as before.
  A seeded node with a bound seed never leaves the launching machine, because
  the SSH, p2p and cloud wires do not carry the seed: under `launch = "auto"`
  or an unpinned p2p dispatch it runs here, and under `launch = "ssh:..."`,
  `launch = "p2p"` or `--launcher cloud`, which promise another machine, the
  node fails rather than run anywhere without its seed.
  `blut_types::semantics::Determinism` was already `#[non_exhaustive]`, so the
  new variant breaks no `match` (it moves `Nondeterministic`'s `as` number:
  see Breaking); `Determinism::is_reproducible` and `is_seeded` come with it.
- **Semantic graphs run on the executor (`crates/blut-semantic`).**
  `blut_semantic::projection` is the one total mapping from graph-core's
  determinism, effect and partiality onto `blut_types::semantics`
  (`Transactional` stays refused, `ExplicitGaps` becomes `Partial`, `Seeded`
  stays seeded); the adapter now requires each step's stage to declare exactly
  that projection, and a `DETERMINISTIC` that agrees with it, in place of its
  old one-way determinism check and its blanket refusal of non-pure effects
  and explicit gaps. `compile_durable_plan` is
  what a cookbook recipe's `compile_fn` calls, and `blut recipe run` runs the
  result; `crates/blut-semantic/tests/launch.rs` launches a CPU-only toy graph
  that way.
- **Run history keyed by participation profile** (PT-EST,
  docs/PARTICIPATION.md P8). Each sample records the profile in force on its
  node when it was admitted: the ledger names it on `stage_admitted`, and a
  mesh placement on `stage_placed` from the peer's advert. A node's estimate
  under a profile uses its runs under that profile. With too few, it falls
  back to its runs under `unknown` (history from before profiles), then its
  runs under every profile, then every node's (bases `unknown_profile` and
  `any_profile` are new). `blut queue estimate --node local` estimates under
  the profile in force, and the new `--profile NAME` names another. Placement
  (`--place`, the mesh, `launch = "auto"`) estimates each node under its
  current profile. A profile another machine names (an SSH host's
  `stage_admitted`, a peer's advert) is kept only when it is a profile name of
  at most 64 bytes. The first ingest after the upgrade writes
  `"profile": "unknown"` into every older line of `durations.jsonl`, once. The
  profile name `unknown` is reserved.
- **`p2p::peer_text`: the one module for text a peer supplies.**
  `valid_node_name` (1 to 64 of `A-Z a-z 0-9 - _ .`), `check_free_text`
  (bounded, no control or text-direction character) and `escape` (the display
  form, `\u{..}` for each such character). A rotation statement's node
  identity must be a node name (`KeyRotation::verify`), and so must a node
  bound from a worker's placement.
- **Key rotation detected automatically (PARTICIPATION.md P11).** `blut p2p
  keys rotate` replaces the mesh key and signs a statement, with the old key
  and countersigned by the new one, that hands the node identity on; the
  chain is kept beside the key file. A restarted `p2p node` presents it to
  every peer it connects to (`MeshFrame::KeyRotation`). A peer that knew an
  old key in the chain gives the new key its trust, reputation and node
  bindings, and retires the old key (`PeerRegistry::retired`): a retired key
  is never registered again, its later statements are refused, and no
  statement rewrites its retirement (a chain through a key retired by
  another rotation is refused, and `PeerRegistry::retire` will not replace a
  record that names another successor). A forged, replayed or forked
  statement, a squatter's chain, or a new key advertising a known node with
  no statement is refused and recorded (`key_conflicts.json`, one record per
  node and key, at most 64). `blut cluster status` and `blut doctor`
  (`p2p.rotation`) list each refusal; only for a key this machine's
  registry holds at `registered` or more, whose refused chain the node's
  own key signed, do they offer the command that accepts it by hand, the
  new `blut p2p peers rotate <old> <new> --fingerprint <fingerprint read on
  that machine>`, and
  say to run `blut p2p keys show` on that machine; every other refusal is
  informational. `peers rotate` refuses a fingerprint that does not match
  the new key. `blut p2p keys show`, `generate` and `rotate` print the key's
  fingerprint (`fingerprint` in `--json`), over both its Ed25519 and X25519
  keys (`p2p::peer::key_fingerprint`). `p2p::rotation::check_key` (and
  `MeshNode::check_node_key`) is the one check for a node identity seen with
  a key.
- **Gossip of adverts: `blut cluster status` lists the nodes the seed is not
  connected to** (PARTICIPATION.md P9, 0.5). A `p2p node` with gossip
  running signs its advert with its mesh key, with a generation and an
  expiry (5 minutes by default, at least three gossip intervals, at most an
  hour), and pushes it with the adverts it verified to every connected peer
  its registry trusts at `registered` or more. It takes pushed adverts only
  from such members. A forged, re-signed, expired or replayed advert (an
  older generation, or another advert under the same one), one issued more
  than a minute ahead, one carrying a control or text-direction character
  or an over-long value in any field (`p2p::peer_text`), or one whose key
  the key check of P11 refuses for the node it names (retired, or not the
  key the node is bound to here) is refused, and the reply names why, with
  peer text escaped. The cache holds 256 nodes by default, one entry per
  signer and at most 64 relayed by one member, each until its expiry but at
  most the node's own advert lifetime after a member last relayed it; it
  ranks signers the registry trusts above the rest, so a flood of adverts
  from throwaway keys, or with far-future expiries, cannot push real nodes
  out. A member's advert answer carries the cached adverts, and `cluster
  status` verifies them again, checks their keys against this machine's
  registry and node bindings, and lists the nodes it learned only this way
  as `indirect`, with the relayer and the advert's age (`indirect`, `via`
  and `age_secs` in `blut.cluster-status/v1`, every string escaped in the
  table). A gossiped advert names no peers, grants no trust, is never
  placed on (`queue estimate --place` passes it over), never fills the row
  of a dialed node unless signed by the key dialed, and is dropped when its
  node identity is claimed by another peer. New: `MeshFrame::AdvertGossip`,
  `NodeAdvert::relayed`, `p2p::advert_gossip` (`SignedAdvert`,
  `AdvertCache`, `Standing`), `GossipConfig::with_advert_ttl`,
  `with_advert_cache` and `with_advert_cache_per_member`,
  `MeshNode::gossiped_adverts` and `check_node_keys`,
  `cluster::merge_gossiped`; `cluster::status` takes a key check.
- **The 0.5 GUI: design and seams ([docs/GUI.md](docs/GUI.md)).** `blut-web
  --workspace DIR` turns on the plan editor's routes behind their own guard:
  loopback by default, a per-launch token (written to a 0600 file, printed
  only to a terminal), Host, Origin and fetch-metadata checks against DNS
  rebinding and CSRF, and files confined to the workspace. The packages
  gui-editor, gui-run and gui-comfy (below) fill the routes in.
  `rbac::Action::PlanEdit` (operator) audits an editor write as `plan_edit`.
- **The plan editor in `blut-web` (0.5 GUI, package gui-editor).** With
  `--workspace DIR`, the `/plan` page opens, edits, checks and saves PlanSpec
  `.json` files in that directory: a graph view laid out the same way every
  time, tables of the same nodes and edges, a node panel fed by
  `<cli> catalog export --json`, and the raw JSON. Graph edits are typed
  operations applied on the server (`POST /api/plan/apply`); Check runs
  `<cli> plan check FILE --json` on a private scratch copy and shows its
  verdict as it is. Save (`PUT /api/plan/file`) needs the version that was
  read (409 otherwise), writes nothing when the bytes are unchanged, and is
  authorized and audited as `plan_edit` by the check a run makes as `run`
  (`gui::security::enforce`), so a viewer token can open and check but not
  save. A plan saved from the graph view is pretty JSON in field order,
  which reads back to the same bytes; a hand-written file keeps its bytes until
  its first graph edit. `.star` scripts open read-only and are evaluated by
  `blut-dsl` out of process (`POST /api/plan/star`).
- **The 0.5 GUI runs plans (`blut-web`, package gui-run).** `POST
  /api/plan/run` authorizes and audits `run`, refuses a file that is no
  longer the checked version (409), copies the checked bytes to a private
  snapshot in the state dir, and runs `<cli> plan run SNAPSHOT --json
  --tenant default` detached in its own process group, through the same
  queue and admission as the CLI (a dry run is `--dry-run`, waited for and
  answered with its output). `GET /api/plan/runs/{launch}` reports the job
  id, the exit code and the log's tail. The guard now also refuses a doubled
  `Host`, `Origin`, `Sec-Fetch-Site` or `Authorization` header and a `Host`
  that contradicts the request's authority, marks every answer `nosniff`,
  and the editor's unsafe start-up options are refused before anything is
  bound. Every page takes the launch token from the URL's `#token=` fragment
  into the token box and clears the fragment.
- **ComfyUI in the GUI (package gui-comfy, docs/GUI.md §5).** `POST
  /api/comfy/import` and `blut-web comfy import` turn a ComfyUI workflow into
  a one-node plan whose stage is `comfy.prompt`. The workflow can be in the API
  format or the UI format (version 0.4 or 1). Widget values are named from the
  workflow or from a saved `/object_info` (`blut-web comfy object-info`).
  Reroutes and primitives are resolved, notes are dropped, and a muted node is
  dropped with a warning. A bypassed node, a subgraph, a group node and an
  unnamed widget are refused, naming the node. `POST /api/comfy/export` and
  `blut-web comfy export` give the prompt back, or refuse with one diagnostic
  for each extra node, edge, gate and set knob. `blut-web comfy run` is the
  program of the new `comfy` manifest cookbook. It submits the prompt to a
  ComfyUI server over plain HTTP, polls its history and fetches each output
  file, accepting only plain file names. It writes `comfy-result.json` with
  every file's SHA-256. On a timeout (exit 1, saying it timed out) or SIGTERM
  (exit 130) it deletes the prompt from the queue, or interrupts it by id if
  it is running. Its exit codes are those of BLUT's one table
  (docs/CLI_STANDARD.md §5): a refused prompt exits 2, an unreachable server
  75 (try again later) and a timeout 1.
- **BLUT's one exit-code table is public** as `blut::cli::EXIT_*` and
  `blut::cli::EXIT_TABLE` (docs/CLI_STANDARD.md §5), so the sidecar binaries
  exit by it too; `blut-web comfy` takes its codes from there.

### Changed
- **While the owner is there, BLUT uses what memory is free, less a reserve
  for the desktop (docs/PARTICIPATION.md P15, PT-FREE, owner decision
  2027-01-01), not a fixed share.** A profile's `ram = "free"` (the default
  of every profile but `away` that names classes) admits a node of its
  classes only when every BLUT lease (at the larger of its footprint and
  its units' use), what is in use outside BLUT and its footprint leave
  `ram_reserve` (new, 8 GiB by default, at least `[queue.admission]
  reserve`) of the box free, read at each admission (also with
  `[queue.capacity] ram` set); otherwise it waits on `presence.ram`, which
  names the reserve and the use outside BLUT. It puts nothing on the
  slice: a switch to it writes no `MemoryHigh`/`MemoryMax` and lifts a
  fixed cap's, so no running job is killed or throttled by it. A fixed
  `ram = "6G"` works as before; `away` refuses `ram = "free"` and
  `ram_reserve`. `blut host presence show` says the budget. The bake-off's
  `present` runs at `ram = "free"`, `ram_reserve = "8G"` (the 2026-12-31 run
  held 8 of 14 jobs all hour under `ram = "6G"`), and `participation.py`
  judges the host's free memory in phase L (`memory_available_min = "4G"`)
  instead of a memory cap of at most 6 GB.
- **P144-route ran on two real hosts, the remote rule included**
  (docs/DISTRIBUTED_VALIDATION.md): a `[[rules]]` entry in the laptop's own
  `broker.toml` held the ssh node (`stage_held`, host hold `dev_gate`) and
  admitted it 25 s later; the local node after it ran.
- **`contrib/wrappers/heavy`: the `wd` pool defaults to 4 slots (was 8) and
  `HEAVY_WAIT` to 10800 s (was 3600 s).** The contrib shim, the example
  `[pools.heavy-wd]` and the HOST_SCHEDULING.md pools table now match the
  installed `heavy` they replace, so swapping it in does not double the
  build-drive slots or cut the slot wait to an hour. `HEAVY_POOL=wd
  HEAVY_SLOTS=4` now takes the blut path; only 1 to 3 run the legacy body.
- **Bake-off: arm B of a trace takes the wrappers' pool slots.** In a trace
  schedule that also runs arm W (trace13), each job's `blut run` gets the
  pools the S5 shim would take for its wrapper (`--pool`), so both arms run
  under the same slot limits; the candidate broker's `heavy-wd` is 4.
- **A presence profile that caps BLUT's slice now also pins it to the
  efficiency cores** (PT-PIN): `cpuset = "auto"` is the default of every
  profile but `away` that sets `cpu`, `ram` or `io`, so an existing
  `present` or `game` profile pins on a hybrid Intel host whose user manager
  has the cpuset controller. Write `cpuset = "off"` in the profile to keep
  the old behaviour. `SliceCaps` gains `cpuset` (it is `#[non_exhaustive]`).
- **Docs: the status documents describe the state after 0.4.0-alpha.1.**
  ROADMAP.md names 0.4.0-alpha.1 as the latest release, marks what landed
  since as unreleased, and lists what is still owed (a real second machine,
  a real GPU preemption run, a bake-off and participation rerun that pass,
  the owner's decision on the `present` profile, the real GitHub App runs,
  `blut node calibrate` and `blut host setup` on the owner's host).
  docs/DISTRIBUTED_VALIDATION.md records the bake-off and participation runs
  of 2026-12-19 and 2026-12-20, none of which passed, and docs/BAKEOFF.md and
  docs/PARTICIPATION.md say so. README.md lists the unreleased work and no
  longer calls the P2P mesh loopback-only.
- **Lockfiles no longer pin the yanked serde 1.0.229.** serde, serde_core and
  serde_derive move to 1.0.230 in the root `Cargo.lock` and in the lockfile of
  every sidecar workspace and `fuzz/`; nothing else changes.
- **Internal: large source files are split into submodules, and dead
  crate-private code is gone.** The engine's CLI, experiments, broker, stores,
  framework and p2p modules, the blut-tui and blut-gha sidecars (#310 to #313,
  #315 to #317) and graph-core's `compile.rs` are pure moves: every public
  path still resolves through re-exports from its old module, and #318 gates
  three test imports so the Windows build compiles. #314 deletes dead
  crate-private code (the ssh `sync_up` family, `snapshot::code::remote`,
  `ObjectiveKey::NEUTRAL`), drops 33 stale `#[allow(dead_code)]`, removes two
  bench baselines for benchmarks that no longer exist, and gives `blut-notify
  --ledger`'s help the 0.4 default.
- **Tooling: the fast CI tier caches dependencies and runs cargo-nextest**
  (#320). A shared dependency cache (Swatinem/rust-cache, pinned) per
  feature set or workspace, saved only from `main`; cargo-nextest for the
  engine suites (doctests and `wrappers_shim` still run under `cargo test`);
  `CARGO_INCREMENTAL=0` and line-tables-only debuginfo in the fast-tier
  jobs; the in-tree example smoke runs before the tarball step; and the
  duplicate `--features cloud` clippy step is gone.
- **Tooling: CI verifies the engine chain's tarballs together.** The tarball
  step packaged `blut` alone once `blut-types` and `blut-stats` of its version
  were on crates.io, and so built it against the published crates: after
  0.4.0-alpha.1 was published, the engine's first use of something newer in
  `blut-types` (`history::UNKNOWN_PROFILE`) failed the step. It now runs
  `cargo package -p blut-types -p blut-stats -p blut-notify -p blut`, which
  builds each tarball against the others; blut-dsl's still waits for `blut` to
  be indexed. The same step's check that the package ships no `docs/`,
  `docker/` or `.claude/` file was `! grep ...`, which `bash -e` never stops
  on, so it passed whatever was listed; it now fails the step.
- **Tooling: the secret scan accepts the blut-web tests' fake launch token.**
  `gitleaks` flagged the counting sequence `0011…eeff` cut to 63 characters
  in `crates/blut-web/src/pages.rs` (commit 4e49fe6f) as a
  `generic-api-key`, so the security job's scan of any range holding that
  commit failed, and so did the release candidate gate
  (`gitleaks git --log-opts="--all"`). `.gitleaks.toml` exempts that one
  value, in any case, and nothing else.
- **Tooling: the published-API gate records the `catalog::project` and
  `catalog::build_index` breaks.** Both gained a parameter (see Breaking), but
  `scripts/semver_exemptions.tsv` listed only `Action::PlanEdit`, so the slow
  tier's `semver-compat` job would have failed the next release on
  `function_parameter_count_changed`. `tools/test_semver_exempt.py` now feeds
  `scripts/semver_exempt.py` the Unreleased breaks in cargo-semver-checks'
  output format, in the fast tier.
- **Tests hold the export boundary where the commands choose it.**
  `blut lineage trace`, `graph` and `card` with a hash prefix and
  `blut dataset catalog search --cloud` run against an index holding
  restricted artifacts (a command that chose `Visibility::All`, or a local
  catalog, passed every test before); the cloud catalog is tested with a
  judgement that fails and with every producer exportable; and `blut exp card`
  is tested with no lineage index at all.

### Fixed
- **A node held by its participation profile or by `--after` says so.**
  The ledger's `presence.ram`, `presence.gpu` and `after:<job>` holds kept
  the ticket waiting but were left out of its verdict, so the node's
  `stage_held` and the admission events log showed an empty hold (or only
  `queue.order` behind it). The `present` bake-off of 2026-12-31 held an 8G
  node under the 6G `present` profile for 60 minutes with no reason
  anywhere. The verdict now carries them; the ledger makes them afresh on
  each poll and no longer takes them back from the last poll's holds, so
  one never outlives the profile or dependency that made it.
- **Bake-off: `oom_outside_jobs` counts only kills outside the planted
  hog's unit.** The hog's unit has `OOMPolicy=kill`, so one OOM kills every
  process in it, and `/proc/vmstat` counts each: the ci4s run of 2026-12-31
  read 5 kills per hog, subtracted 1 and judged arm B WORSE on
  resource_safety. `bakeoff.py metrics` now writes `oom_kill_planted`, the
  kernel's count of kills in the hog's slice between the two samples around
  its death, less every other unit's (`sample.py` records `unit_oom_kills`
  per slice); a kill it cannot place in the hog's unit stays outside, and
  `verdict.py` refuses a `metrics.json` without the field
  (docs/BAKEOFF.md).
- **A received tree is never replaced under a node, and trees no longer
  fill the host.** A second plan that sent another commit to the same path
  replaced the tree under a node still running there, and received trees
  were never removed (a laptop keeping them in its 5.9 GB `/dev/shm` filled
  it). A node now holds its tree (`.<name>.blut-tree.use`, and a pin from
  send to start); another commit for a path in use is answered `busy`, and
  the submitter holds the node (`tree_in_use`) and sends again. A node whose
  tree moved before it started is refused, not run in the other tree. Each
  receive prunes by the host's `[trees]`. The marker names a commit only
  over a whole tree (`unsettled` while one is swapped in or pruned), and a
  tree is never received inside or around another indexed tree (one
  index-wide lock covers each whole receive and prune; paths are
  resolved). A folder is replaced or deleted only when its `.blut-tree-id`
  token is the one the marker names; a tree received by an earlier build
  has none and is left alone. A tree is removed with its token last, so a
  prune that stops part way (an entry it cannot remove) leaves a tree that
  is still ours, which the next prune removes; removed in directory order,
  the token could go first, and the rest stayed on disk, dropped from the
  index as not ours, and refused by the next receive to that path.
- **A remote host's node units get that host's memory caps.** Every command
  node got `MemoryMax=44G`/`MemoryHigh=40G`, the launcher's built-in figures
  for a 62 GB box, whatever the RAM of the host it ran on (11 GB on the
  Surface: no cap at all). The figures are now lowered to what BLUT may
  commit of the running host's RAM by its own `broker.toml` (probed
  `MemTotal` less `[queue.admission] reserve`, or `[queue.capacity] ram`;
  `MemoryHigh` seven eighths of it), on this host and on an SSH host alike;
  the host's class settings and the node's `ram=` apply after it.
- **A host whose work lives in `/dev/shm` can run nodes sent to it.** The
  path walker took everything under `/dev` as magic (devices), so an open
  root, a job directory or a node's `cwd` in `/dev/shm`, the POSIX
  shared-memory tmpfs a RAM-only host (a WSL laptop) keeps its work in, was
  `unresolvable` and every node sent there was refused. `/dev/shm` is now
  judged like any folder; a symlink there to a device stays unresolvable.
- **A node sent to another host is judged there with its stage.** An SSH
  host, a mesh worker and a cloud worker judged a node's args with no
  stage, so a command node's `node_id` and `effect` were read leaf by leaf
  there (fail-closed, but a DAG node `id = "local"` working in `/usr` was
  refused on the host though it ran here). `judge_remote_node` records the
  node's stage as its args' stage (`remote_node_inputs`), as a launch's own
  nodes are; another stage's args are judged leaf by leaf as before.
- **A host's refusal of a node can be diagnosed there.** The submitter's
  error pointed at `blut export why <its own job>`, which knows nothing of
  the host's reasons, and the host kept none (`unknown-job`). The host now
  keeps them in `node-exec-refused.json` in the node's job directory there,
  and the error names that directory: `blut export why <job_id>.n0` on the
  host prints each reason with its leaf. Only the reason codes reach the
  submitter.
- **A `blut run` argv no longer exempts the DAG file it names.** Every
  argv entry after `blut run` was taken for the engine's own DAG operand,
  so `blut run -- python f.py x.toml` skipped `x.toml`'s ids though
  python reads them, and any program named `blut` got the exemption. Only
  the launch's own DAG file (the one its PlanSpec's name reads back) has
  its ids, edges and scheduling keys dropped; a nested `blut run` of a DAG
  whose ids name something is over-refused (docs/EXPORT_BOUNDARY.md §3.3).
- **Engine-owned fields are read by stage and reader, and leave only when
  they name nothing (review of the node-id fix).** An engine-owned field
  that names a path, a run, a hash or a record is still judged, though it
  restricts nothing: the record classes it `engine` (a new `LeafClass`),
  which exports show as `withheld` and keep out of the run's tokens; only
  one that names nothing is a token. A command node's `node_id` and
  `effect` are engine-owned only when the engine recorded the value's
  stage as `command` or `command_gpu` (`LaunchInputs::stages`, the
  `stage` of a custody-inputs entry, `RunCustody::gate_staged_node`), not
  by its shape alone; a PlanSpec node's args only when its `stage` says
  so. A DAG file's ids, `after` edges and scheduling keys are dropped only
  when the engine reads the file (the launch's own, or a `blut run` argv
  operand); a DAG file another program names keeps them judged
  (docs/EXPORT_BOUNDARY.md §3.3, §5.2, §7.2, §14).
- **A command DAG's node ids no longer withhold its launch.** The launch
  judge read a node's id as a path, so a multi-node `blut run FILE.toml`
  whose second node was `id = "local"` in a node working in `/usr` was
  Restricted (`unknown-path` at the DAG file's `/node/1/id`, the node's
  `/node_id` and the PlanSpec's `/nodes/1/args/node_id`): `local` read
  `/usr/local`. Fields the engine alone reads are now classed by their text
  and name nothing: a command node's `node_id` and `effect`, a PlanSpec
  node's `needs`, `launch`, `cache`, `retry` and `timeout`, and a DAG file's
  node `id`, `after` edges and scheduling keys (docs/EXPORT_BOUNDARY.md
  §3.3, "Engine-owned fields"). The shape decides, not the key: a
  `node_id` in a node stage's `args`, the recipe args, a config a command
  reads, or an object that is not a command node's args is judged as
  before, and so is the same text in a node's argv, `env` or `inputs`.
- **Every Slurm spelling of `--chdir` and `--output` in the launcher's `extra` is read (L5).** Only `--chdir=DIR` and `-D=DIR` (not Slurm syntax) were: `-D DIR`, `-DDIR` or `--chdir DIR` got a second `--chdir` (the job's directory) beside the caller's, and the batch log was looked for where the job did not start; an `-o FILE` also got the default `--output` line. A value given apart from its option joins its `#SBATCH` line (docs/SLURM.md).
- **Memory admission: a node billed near capacity no longer waits forever
  (P14).** An estimate-billed node (measured or default, not declared) that
  does not fit beside what is in use outside BLUT, which is never 0, waited
  on `capacity.ram` for good, and under conservative backfill held every
  ticket behind it, contrary to "such a node runs alone rather than never".
  It now starts as soon as no BLUT lease holds RAM and some memory is free
  beyond the reserve. Such a start says so (`Decision::Admit::ram_unchecked`)
  and its lease does not claim the memory admitted (`ram_admitted` false),
  so a mesh worker still checks a peer's stage against free memory. An OOM bound is never
  billed above the unit's `MemoryMax=` (a step killed at 44G was billed
  55G, which fits only beside 5G of outside use), and an OOM kill under
  host pressure no longer raises the bill.
- **Memory admission: footprints are keyed by the node, not its display
  text (P14).** The step key was the project and the node's label, else
  the command's first 80 characters or its script's first line, so every
  shell node starting `set -e` shared one footprint and a small clean run
  of one replaced another's OOM bound. A step is now
  `step|<project>|<plan>|<idx>-<stage>|<digest of its arguments>`
  (`AdmissionQuery::step`), and a node without one (a fused chain) is
  billed its declaration or the default and learns nothing. Footprints
  learned under the old keys are not read.
- **`footprints.json` fails closed.** A store that did not parse was read as
  empty (every OOM bound forgotten) and the next record rewrote it from that
  empty map; writers shared one `footprints.json.tmp` and only the host
  ledger's took a lock, so two writers could interleave or lose an update.
  Every writer now holds `footprints.json.lock`, reads the file again,
  writes through a temp file of its own and keeps the file it replaces as
  `footprints.json.bak`. A store that cannot be read is read from that copy,
  or, with none, every bound is treated as unknown (an undeclared node is
  billed the whole capacity and runs alone); nothing is written until the
  file is fixed or moved away, and the log says so (`StoreHealth`).
- **A mesh worker's free-RAM check counts a peer stage once (P14).** A
  stage reserved against what is free now was subtracted from
  `MemAvailable` for its whole life, after its memory already showed there;
  it now counts only until the worker process grows by it, and only while
  it is the one such stage live: with several live, or one left after
  others ended, growth cannot be told whose and each counts whole. A peer stage
  with no envelope RAM is billed `default_ram`, not 1 GiB. A `BLUT_MEMINFO`
  that cannot be read is logged and `/proc/meminfo` read instead, where it
  left RAM capacity unbounded.
- **A launch is no longer refused or held for the box's free RAM.** `blut
  run`, `plan run`, `recipe run`, `plan resume`, `hpo run` and a partition
  backfill read the box as a whole: the executor's memory budget is the
  tenant's share of `MemTotal` less `[queue.admission] reserve`, and only a
  footprint larger than that is refused, with a message that says it can
  never run there. A p2p worker does the same for a peer's stage whose
  memory its host ledger admitted (`HostLease::ram_admitted`, new); one no
  ledger looked at cannot wait there, and is still checked against the
  memory free now and refused (`no_memory`) for its submitter to place
  elsewhere (`TenantAdmission::reserve_now`, new). That check reads the
  free memory again under the tracker's lock and takes every live
  reservation made this way off it, so two stages arriving together cannot
  both fit into the same free memory (`TenantQuotaTracker::reserve_now`). Before, a launch
  that arrived while other jobs held the box failed with exit 1 ("effective
  RAM ceiling 0.000 GiB ... live 0.000 GiB": jobs p11 to p13 of the recorded
  trace13 bake-off of 2026-12-20, at 1.5 GiB free; `tests/command_cache.rs`
  and `tests/command_nodes.rs` on 2026-12-25, at 7.9 GiB free) and, after
  #309, waited for free RAM it had not been told to wait for. On the host
  queue each node now waits for memory instead (P14, under Breaking).
- **An overrun kills the BLUT job, not the desktop.** Every systemd unit
  BLUT starts asks for `OOMScoreAdjust=500` (or the user manager's own, if
  higher) and `OOMPolicy=kill` unless its class sets either, so under host
  memory pressure the kernel's OOM killer picks a BLUT unit first and takes
  the whole unit. That includes the units started with a `systemd-run` line
  of their own: a recovered job's runner (`blut recover`) and an
  experiment's trial driver, which host the engine and its library stages
  (they had neither property before this was fixed in the same cycle). When
  a node's lease is released, the peak its command stage measured
  (`usage.json`, which now records its unit's `MemoryMax=` as
  `mem_max_bytes`) is recorded for its step in `footprints.json`, so the
  next run is admitted with room for it: a successful run's peak, when it
  stayed below 90% of its cap (declared `ram=` or the unit's `MemoryMax=`,
  the smaller), as the step's footprint; an OOM kill of its own (at its
  unit's cap, or above what it was billed) as a bound the next run is
  billed a quarter above, never above the unit's `MemoryMax=`; an OOM kill
  within what it was billed and below its cap (host pressure) as nothing; a
  run that failed, or rode its cap, only as a bound above what it was
  billed, so a crash or an early exit never lowers a step below the default
  or an earlier bound. Library stages write no `usage.json` and learn
  nothing (open).
- **A launch that supersedes others finishes cancelling them before it
  ends.** The cancel ran as a task on the launch's own runtime, so a launch
  whose job ended first (a quick job, or one that failed) took it down: the
  running victim got its SIGTERM, but the units its stages left were never
  stopped and the later victims were never cancelled or told why
  (`tests/queue_supersede.rs` failed this way in CI). The cancel now runs on
  a thread of its own, and the launch waits for it when it ends, for at most
  60 s a victim.
- **A ledger temp file left by a killed writer is removed.** A launch killed
  between writing a ticket's or lease's temp file and renaming it left
  `.<entry>.<pid>.tmp` in the ledger for good. Every entry write holds
  `ledger.lock` until its rename, so the next poll or `blut queue gc`, under
  the lock, now removes any such file.
- **A sub-plan a seeded run spawns is bound to the run's seed.**
  `CompiledPlan::with_seed` bound the plan's nodes and map templates only, so
  a seeded stage in a sub-plan a control policy spawned at run time (HPO, PBT,
  TPE) ran with `StageContext::seed = None` and was keyed with no seed: every
  seed shared its cache entry. The plan now keeps the seed it was bound to,
  and the executor binds a spawned sub-plan's unbound seeded nodes to it; a
  sub-plan the policy bound to a seed of its own keeps that seed. The run's
  seed is part of `execution_fingerprint` even when none of its own nodes is
  seeded.
- **One seed's downstream entries no longer serve another when a seeded stage
  declares `DETERMINISTIC = false`.** The executor keys a nondeterministic
  node's downstream on a fingerprint that held no seed, and only debug builds
  assert that a stage's `SEMANTICS` and `DETERMINISTIC` agree, so in a release
  build two seeds ran such a stage twice but shared everything after it. The
  fingerprint now holds the node's bound seed (no change for a node with
  none), and the semantic adapter refuses a step whose stage's `DETERMINISTIC`
  disagrees with its projected determinism (`DurablePlanError::Determinism`),
  in every build.
- **Participation caps are lifted whatever state directory set them, and a
  lift restores the owner's own limits.** The presence tick compared only
  with `participation.json` in its own state directory, so caps applied from
  another one (the 2026-12-20 bake-off's `present` runs) stayed on
  `ci.slice` through the `away` runs; and a lift wrote `MemoryHigh=infinity`
  (or an empty `CPUWeight=`) with `set-property --runtime`, which overrides
  the owner's own limits, such as `MemoryHigh=40G` in `ci.slice`'s unit
  file. Each cap is now BLUT's own runtime drop-in,
  `<slice>.d/40-blut-participation-<Property>.conf` in
  `$XDG_RUNTIME_DIR/systemd/user.control`, put in force by one
  `systemctl --user daemon-reload`; each tick reconciles the slice's drop-ins
  and `systemctl show` with the profile in force, and a lift removes the
  drop-in. The owner's `set-property` drop-ins (`50-<Property>.conf`) are
  never touched (BLUT 0.4's aside, below): they beat BLUT's cap and are
  reported (`foreign`). The bake-off's `run.sh` lifts BLUT's caps before and
  after each arm and refuses a run while the run's slices carry
  `set-property` caps.
  `blut queue tick --json` keeps `participation.set` under the same
  `blut.queue-tick/v1`, now holding the drop-ins written
  (`<slice> <Property>=<value>`), and adds `changes`, which also lists the
  lifts and the reload.
- **Participation caps another BLUT left are lifted whatever this BLUT
  configures.** A tick lifted leftover caps only when its own config capped
  the same slice: with `[presence]` off, `blut queue tick` returned at once
  ("presence is off") unless its own state directory had a record, and with
  no capping profile, or caps on another slice, the leftovers were never
  read. Caps a killed scratch BLUT left (a bake-off arm that died before its
  exit trap) therefore stayed on `ci.slice`, `MemoryMax=6G` and a CPU quota
  included, until reboot, throttling and OOM-killing the owner's CI there,
  and `blut host show` showed nothing. Each tick now scans the runtime
  control directory and lifts, on every slice, the drop-ins of BLUT's that
  no other ticking BLUT holds; `blut queue tick` runs for them while
  `[presence]` is off; and `blut host show` lists every BLUT drop-in this
  state directory does not hold (`others`).
- **A failed or missed reload can no longer put a `MemoryMax` below usage in
  force.** Whether a `ram` cap was lowered was judged against BLUT's
  `MemoryMax` drop-in on disk, which a failed `daemon-reload` (or a tick
  killed between its write and its reload) leaves unloaded; the next tick
  saw the cap as already set, skipped the `MemoryCurrent` check and reloaded
  it into force under the slice's usage, OOM-killing work there. It is now
  judged against the `MemoryMax` the slice shows; above the cap `MemoryMax`
  waits (`pending_memory_max`, freezing batch work), and an unloaded
  `MemoryMax` drop-in the slice does not fit under is lifted before the
  reload.
- **Two BLUTs capping one slice no longer take turns rewriting it.** Each
  participation drop-in now names the admission state directory that wrote
  it, and `participation.json` holds a lease (`lease_until_unix_ms`, three
  ticks, at least 30 s) that each tick renews. A tick leaves alone the
  drop-ins of another BLUT that still ticks, reports them (`others`) and, on
  the slice it would cap, applies nothing and reports the conflict, where
  both used to rewrite the slice and reload the user manager on every tick.
  The bake-off's `run.sh` lifts caps only on the run's own slices, never
  those another ticking blut holds, and refuses a run (exit 3) while
  `blut-presence.timer` or `.service` is active or another ticking blut
  holds caps on the run's slices.
- **Every drop-in that beats a participation cap is reported, whatever its
  directory.** `foreign` looked only for `50-<Property>.conf` in the runtime
  control directory, and missed `systemctl --user set-property` without
  `--runtime` (`$XDG_CONFIG_HOME/systemd/user.control`) and the owner's
  `override.conf`. It now lists every drop-in the manager loaded for the
  slice (`DropInPaths`) that sorts after BLUT's and sets a capped property.
  The bake-off's `run.sh` refuses such a drop-in in either control
  directory.
- **Caps BLUT 0.4.0-alpha.1 left are lifted on upgrade.** 0.4 capped with
  `systemctl --user set-property --runtime` and lifted with
  `MemoryHigh=infinity` or an empty `CPUQuota=`; those `50-<Property>.conf`
  files beat the new drop-ins, so after an upgrade the slice stayed uncapped
  (or capped, with `[presence]` off) and the owner's own limits stayed
  overridden until reboot. The first tick of a state directory whose
  `participation.json` is 0.4's now removes, on the slice it names, each such
  file that assigns 0.4's recorded cap or its reset value, and reloads.
  docs/HOST_SCHEDULING.md (Upgrading from 0.4) says how to remove the ones
  0.4 forgot.
- **The engine is no longer rebuilt by every cargo command in a fresh clone.**
  The build script asked Cargo to watch git files that need not exist
  (`packed-refs` is absent from a fresh or shallow clone, `logs/HEAD` without
  reflogs, a branch's loose ref once it is packed), and Cargo counts a missing
  watched file as changed, so the script re-ran and `blut`, with everything
  linking it, recompiled on every build, test, clippy or doc run. It now
  watches only files that exist, and a packed branch through its directory;
  the embedded commit still follows every HEAD move.
- **Two saves of one file version no longer both succeed (blut-web GUI).**
  `gui::workspace::Workspace::write` checked the version it was given and
  then renamed over the file, with nothing holding the two together, so
  concurrent saves naming one version (two editor tabs, or two servers on one
  workspace) all answered "written" and every save but the last was lost, and
  two creates of one new file overwrote each other. The check and the rename
  now run under a per-workspace lock and an advisory lock of the target's
  directory, and a new file is linked into place, which never replaces a file
  that appeared meanwhile: of concurrent writes of one version, one is
  written and the others are stale (409).

### Security
- **blut-tray is on ksni 0.4 and zbus 6.12.** Its lockfile held zbus 5.19.0
  (RUSTSEC-2026-0724, -0740 and -0752: one message, or a deadlock, can cut
  a program off from D-Bus or use up its memory) and zvariant 5.15.1
  (RUSTSEC-2026-0741), and zvariant, zbus_names and zvariant_derive are
  unmaintained since zbus 6 took them in (RUSTSEC-2026-0370 to -0372, no
  fix on zbus 5). ksni 0.4 is on zbus 6, which has none of them. blut-tray
  is unpublished; its tray menu and tooltip are unchanged.
- **A host refuses a node another host sent it, Open by the sender, when
  the node names a relative path its `cwd` holds restricted.** The host
  judged a node's relative text against `node-exec`'s own folder and the
  node's job directory only; the command runs in, and reads relative paths
  from, its `cwd`. The host now resolves it there too, as a launch's own
  nodes are (docs/EXPORT_BOUNDARY.md §4.3).
- **blut-web on a loopback bind checks where every request comes from
  (W1).** The read API (`/api/*`) and the static pages had no host or
  origin check: with no token store (the shipped
  `contrib/systemd/blut-web.service`, `--computer --bind 127.0.0.1:7838`),
  any web page could make the browser post to `/api/jobs/{id}/cancel` in a
  loop, each request building the export boundary and appending an audit
  row, and a page that rebound its DNS name to 127.0.0.1 could read the
  exportable answers. On a loopback bind every route now gets the GUI
  guard's host, `Sec-Fetch-Site` and `Origin` checks (`gui::security::Site`;
  a top-level navigation to a page may come from a link elsewhere), except
  the webhook, which its HMAC authenticates. An anonymous mutation is
  refused before the boundary is built or an audit row is written (it was
  denied, and audited, after both). The owner's browser on this machine,
  `blut-web open` and the Computer page work as before.
- **An experiment scorecard drawn from marked numbers stays on this
  machine.** A scorecard of an eval job's final metric values (an eval job
  without a scorecard block) included values from trainer lines marked
  restricted, and was recorded with no mark, so its values and digest
  reached `exp card`, the exported scorecard diff and verdicts. Its record
  now carries `provenance.restricted`, set when any value it folds is
  marked or of unknown mark; a record without the field reads as marked.
  Every export view, `exp card` and the notify relay leave such a scorecard
  out, with the verdicts and champion moves computed from it; local views
  still show it. Scorecards recorded before this read as marked
  (docs/EXPORT_BOUNDARY.md §8, §9).
- **`SSH_CLIENT` and `SSH2_CLIENT` are shell startup variables to the launch
  judge.** Debian's bash sources `~/.bashrc` when either is set, even for a
  non-interactive shell, so a launch that hands one to a command node now
  leaves its shell's startup reads unjudgeable, as `BASH_ENV` does
  (docs/EXPORT_BOUNDARY.md §3.3). blut's own `SSH_CLIENT` (started over
  SSH) never reaches a command, which starts with the base variables only;
  zsh's `~/.zshenv`, read whatever the environment, may change the
  directory its relative paths are read from, and is named in §14 "Not
  judged" (EXP-3).
- **An export shows no champion move whose verdict it withholds (EXP-1).**
  A move of `@champion` was left out of the export views only when the
  checkpoint it moved to was withheld, so a promotion resting on a verdict
  the export withholds (one computed from a scorecard drawn from marked
  lines, say) still showed in `champion_changes` with its cause, made its
  arm read `promoted`, named the champion, its arm and cause on the board,
  marked older verdicts stale and gave the curves a champion arm: the
  comparison's outcome left the machine. A move that names a verdict is
  now shown only when the export of the experiment that wrote it shows
  that verdict (a verdict id with no record backs nothing), and a move
  with no verdict back to a checkpoint such a move moved to is left out
  too; all of the above is drawn from the moves shown. The registry's
  `@champion` pointer at such a checkpoint is not shown on the board, and
  `exp card` resolves `@champion` to nothing and lists no `@champion`
  pointer for it. blut-notify already held such a move; a test now covers
  a verdict id with no record (docs/EXPORT_BOUNDARY.md §8).
- **A scorecard from a block carries its eval job's mark (EXP-2).** A
  scorecard built from a scorecard block was always marked open, though
  the same job's metric lines marked restricted (the trainer's own word
  that the evaluation touched restricted data) would have marked the same
  numbers without a block. On both paths the mark is now an allowlist over
  the job's raw status lines and track records: the scorecard is open only
  when every one is read, parses as a kind this build knows and is
  positively unmarked. A marked line with no numeric value, a marked
  summary, parameters or identity record, a `StepGap` or gap record, a
  line that does not parse and a file that cannot be read each mark it;
  the folded metric rows used before never saw them (docs/EXPORT_BOUNDARY.md
  §9).
- **`@champion` is shown only where a move shown put it.** The pointer was
  hidden only when a move left out named its checkpoint, so with the
  promote line missing from the ledger, or cut short, the board and `exp
  card` still showed `@champion` at the promoted checkpoint. It is now
  shown only at the checkpoint the newest move the export shows moved to,
  and a move shown reads as moving from the checkpoint the move shown
  before it moved to (docs/EXPORT_BOUNDARY.md §8).
- **The web side closes five gaps of the export attack round (EMIT-1 to EMIT-5).** With `--allow-remote-gui` on a loopback bind, the TLS-proxy deployment docs/GUI.md §2 recommends, a client on another machine reached the workspace routes as a loopback peer, and they served every answer unjudged, because the bind decided whether clients were remote: now the flag decides (`GuiState::remote`), so `/api/plan/file`, `/files`, `/apply`, `/check`, `/catalog`, `/star` and `/api/comfy/import` are judged on any bind with it (EMIT-1). `/api/queue?all=true` windowed the last 20 finished jobs before admission, so how many fewer were shown counted the withheld ones among the recent; the window now counts admitted jobs only (`blut::queue::snapshot_admitted`, EMIT-2). The `comfy.prompt` cookbook node runs `blut-web comfy run`, which posted its prompt to any server: the engine now sets `BLUT_MAY_LEAVE_BOX` (`1` or `0`, from `StageContext::may_leave_box`) on every command and cookbook node after the node's own environment, and `comfy run` sends to a server on another machine only when it is exactly `1`; otherwise only to a loopback address or `localhost` (connected to at its loopback addresses only), and any other server is refused with exit 77 before a connection opens. The operator's own ComfyUI on this machine works from a shell as before; one on another machine needs `BLUT_MAY_LEAVE_BOX=1` there. The `EGRESS` entry now says what runs it (EMIT-3). A GUI that remote clients may use answers `GET /api/gui/session` with the principal and its role only, without the workspace's absolute path or the principal's tenant (EMIT-4). A queue pool hold leaves as its kind alone, never naming its pool, which beside the pool's `used` over the jobs shown said that withheld jobs hold its slots (EMIT-5). docs/EXPORT_BOUNDARY.md §8, §10; docs/GUI.md §2 item 7, §5.
- **The launch judge holds to its spec where a review found it Open.**
  (1) A `node` or `node_gpu` stage whose program is a Python function
  (`call`, with no `run` list) runs with a command node's environment, but
  the judge read its args in the launch's: `${X}` read the launch's value
  where the program, not handed `X`, reads none (the clinical `icu` beside
  an absent `izzcu`), and a variable the stage sets (`VIRTUAL_ENV`) read
  the launch's value. Any object with a string `id` and `code` is now read as a node
  stage's args. (2) A command node handed every variable of the launch was
  given the stage environment's own id, so its leaves could read a
  variable it is not handed (`${NOPE}` as empty) and a DAG file it runs was
  read with the run facts the inner run sets anew; a command node is now
  one whatever its environment holds. (3) The forms of a leaf composed in
  one order, so text an expansion, the shell or a JSON escape produced was
  never percent-decoded (`$P` holding `…/%69cu`, `%6'9'cu`, `\u002569cu`,
  `%2569cu`); every reading now applies to every form until none adds one,
  within the 16-form bound, and a leaf's forms hold at most 16 times its
  bytes plus 1 MiB in all, so a value that names itself many times over (`A`
  holding `$A` 64 times, whose fifth reading alone is 2 GiB) is past the
  bound before it is built. (4) A carriage return that does not end a line
  makes a leaf unjudgeable (a tab and a line break still separate words),
  and `compgen` and `complete`, which run a command or a function they are
  given, are not commands in a script. (5) One name asked in another case
  decided whether a directory matches without case, so a filesystem that
  folds that name otherwise (ASCII letters only, or not the dotless `ı`)
  made such a directory look case-sensitive, and a name spelled in another
  case read as absent; any of up to eight probes, each name asked with its
  ASCII letters flipped and with every letter of any script whose case pair
  leads back to it flipped, now decides. The spec now says the judge starts
  over for a config's new directory at most three times, as it does
  (docs/EXPORT_BOUNDARY.md §3.2, §3.3).
- **The sidecars send nothing drawn from a line marked restricted, and
  their clients cannot be steered elsewhere** (EMIT-S1 to S6,
  docs/EXPORT_BOUNDARY.md §9).
  - A trainer line whose `data_class` reads restricted was kept out of the
    status exports, but its track records (metric points, params,
    summaries) carried no mark, so blut-track sent its numbers to an
    off-box MLflow, W&B or Trackio run, and the lineage index folded them
    into the final metrics an export card and the cloud run diff show. Each
    §11 track record now carries `restricted` (CONTRACT.md revision 1.4),
    always written; one without the field, written by an older engine, is
    read as restricted. blut-track sends an off-box sink nothing drawn from
    a restricted record, the index keeps a mark per metric (an additive
    `metrics.restricted` column, 1 for rows indexed before it until
    `blut lineage reindex`), and the card, the cloud run diff and an
    experiment's exported curves read only unrestricted rows. The local
    views still show everything. **An older
    job's track records have no mark, so blut-track no longer mirrors them
    off the box, and its final metrics leave no card, even after a
    reindex.** The standalone SDK writes the mark too.
  - blut-track's MLflow client and blut-notify's HTTP client follow no
    redirect: a 307 or 308 resent the batch or notice, with its token, to
    whatever host the server named, which no custody judged. A redirect is
    now a failed send.
  - The W&B and Trackio bridge child starts with an empty environment plus
    an allowlist (paths, locale, the libraries' local directories; proxies
    and CA files off-box only; `WANDB_BASE_URL` for W&B), so an inherited
    `TRACKIO_WRITE_TOKEN`, `WANDB_API_KEY`, `HF_TOKEN`, `GRADIO_SHARE`,
    `TRACKIO_WEBHOOK_URL` or `WANDB_*` setting no longer reaches it: a
    credential comes only from the sink's config. A W&B run is opened with
    settings that keep system metadata, system metrics, console output,
    git state, code and requirements out of what `wandb sync` uploads, and
    a Trackio run with GPU and CPU logging, console capture and the
    dashboard off (settings checked against wandb 0.31.3 and trackio
    0.47.0, the versions blut-track was last run with; an off-box sink
    whose library will not take them opens no run).
  - An off-box sink is no longer sent the run id `blut exp link
    --external-id` recorded (free text): it finds its run by the job.
  - blut-metrics judges each job again at every scrape: a job revoked
    after a pass read it was served until the next pass ended, and is now
    dropped at the next scrape. It also
    reads a status line's mark by the shared rule, the forwarded update's
    included.
  - blut-track sends a metric name, parameter key or project off the box
    only once the engine judged it (owner decision 2026-12-26), by the rule
    every export holds a chosen name to: new `blut export names [--json]`
    reads names on stdin and prints those an export may show (a `Name`
    holding no withheld record's spelling as a word). A metric or
    parameter whose name the engine does not admit, such as
    `train/ward7_loss` while a clinical record `ward7` is registered, is
    dropped with its value, and a project it does not admit is not sent.
    **If the engine gives no verdict, nothing is sent off the box:** a
    `track.blut` CLI that is missing, fails, takes over 30 s, or predates
    `export names` now stops every off-box mirror (an error each poll,
    the cursor kept; it catches up once the engine answers). A job whose
    custody is not open sends nothing off the box and asks nothing.
    Loopback sinks are unchanged.
- **Every point where a job's bytes leave this machine asks its custody again right before it sends (LAUNCH-1..5, CACHE-1, CACHE-2).** Custody was asked once, at node start, and by `is_open`, which reads only the job's log: a `--launcher p2p` stage that waited for a busy peer (up to an hour), a cloud stage's upload, the remote cache write-through and `connector_store`'s put sent a job whose arguments a registry change had restricted meanwhile. `RunCustody::check_before_leaving` settles the restriction epoch (everything judged so far is judged again when it moved, and a job no longer Open is revoked) and is asked by placement (`NodeEnv::may_leave_box`), `StageContext::may_leave_box`, the remote cache's writes, and by the mesh, cloud and legacy p2p adapters right before each publish, upload, enqueue, grant and offer, through the job's custody the request now carries (`ExecutionRequest::leave_check`, `ExecutionRequest::may_leave_now`). An adapter that refuses answers `EXECUTION_CUSTODY`; the executor places the node again, so it runs here. A mesh dispatch grants its input only to the peer it offers it to, serves it only while the custody still lets it leave, and revokes the grant when that peer refuses or the dispatch ends (it lasted six hours, to every peer offered). A host that runs another host's work (a cloud worker, a mesh worker, the Task-frame `SharedCacheRunner`, which now judges each task by its own stores before it fetches anything, and an SSH host) holds its judgement (`custody::gate::HostJudged`) and asks it again before the output, or an SSH node's events, leave; one no longer Open is stopped and its output stays there (`EXECUTION_WITHHELD`). `p2p node --dispatch-stage` judges its `--input` file by this host's stores and sends nothing not Open, and `mesh_runner::dispatch_stage` takes the `LeaveCheck` its input is sent under. A speculative node publishes under the key its reads salted, not the key it was planned with (docs/EXPORT_BOUNDARY.md §4.2, §4.3, §10).
- **The last off-box points settle the restriction epoch too, and a failure's text is held like the output (L1, L2, L4).** `recipe run --launcher k8s` asked `is_open` (the job's log) right before `kubectl create` and in its follower, so a registry restriction no sweep had reached let the BlutPlan run on; both now ask `check_before_leaving`, and the follower deletes the plan. An SSH host, a mesh worker, the Task-frame `SharedCacheRunner` and a cloud worker re-checked a remote node's output but sent its failure back unchecked, and an error's text can quote what the stage read (`bad row '<record>'`); a failure now goes back only while the work is still Open there, else as the withheld refusal alone. A mesh node granted the dispatcher its task result's content id with no check after the runner returned: once the runner's own checked grant was evicted (or a runner never stored the bytes: the smoke and echo runners echo the task's expected id), that id was served for six hours unchecked. The node grants nothing of its own; `SharedCacheRunner` grants its output, checked (docs/EXPORT_BOUNDARY.md §4.2, §4.3, §4.4).
- **The restriction epoch is a tuple compared whole, and an unreadable one is never 0 (L3).** It was the dataset registry's and the model registry's epochs summed, each 0 when it could not be read: a registry restriction while the model store read as 0 (its triggers gone, or a read error), or while a replaced model store started over, left the sum where it was, and nothing was judged again. `LaunchJudge::restriction_epoch` now returns `Option<custody::gate::RestrictionEpoch>`: each store's epoch and generation (or that it is absent), compared by equality (`same_epoch`), and `None` when any part cannot be read, which is the same as nothing. A launch or resume judged at an unknown epoch is Restricted (`store`), a running job's next send settles to unjudgeable and revokes it, and a `HostJudged` keeps the work. Records and `Revoked` lines still name a number, the epochs summed, which is never compared. **Breaking for `LaunchJudge` implementors** (docs/EXPORT_BOUNDARY.md §5.5).
- **A node placed on a mesh peer or an SSH host is withdrawn too, whatever the plan's launcher.** The withdrawal watcher was chosen by `--launcher` (slurm, ray, cloud), so a node a peer or an SSH host ran while the plan's launcher was local ran on there after its job stopped being Open. It is now chosen by where the node runs: every node placed off this machine is watched by its job's custody, cancelled there and failed, withdrawn (docs/EXPORT_BOUNDARY.md §4.2, §4.3).
- **A cloud node is withdrawn as a Slurm or Ray node is.** The L6 watcher covered only a node that submits itself to the cluster; a node the cloud adapter placed on the queue ran on after its job stopped being Open. It is now asked about every two seconds too: once its job may not leave, the adapter is told to cancel the queue job, given 30 seconds, and the node fails, not retried (docs/EXPORT_BOUNDARY.md §4.4).
- **An SSH host asks again right before an event that carries the stage's text.** A remote node's events went back on a leave check up to a second old, so a failure's text (which can quote what the stage read) could leave between a registry restriction and the gated final reply. A failure, a retry's error, a prune's reason, a checkpoint's detail, a pause's reason and a step's update are now each sent only on a check made right before them, and a no stops the node's events (docs/EXPORT_BOUNDARY.md §4.3).
- **A Slurm or Ray node is withdrawn when its job stops being Open while it runs (L6).** Only a node that had not started was refused; one already on the cluster ran on after its job was tightened, revoked or restricted in the registry (K8s alone deleted its plan). The executor now asks the job's custody every two seconds while such a node runs, cancels the stage's token, gives it 30 seconds and fails the node (not retried); a Slurm job of the node is `scancel`ed. A Ray job is stopped only if the stage stops it, which §14 records (docs/EXPORT_BOUNDARY.md §4.4, §14).
- **What a cluster launcher hands the cluster is judged or withheld**
  (docs/EXPORT_BOUNDARY.md §4.4).
  - Slurm: `srun` and `sbatch` forwarded the submitting process's whole
    environment (`--export=ALL`) to the controller and every task. A job
    is now handed `PATH`, `HOME` and the variables its caller hands the new
    `Launcher::wrap_env` (`SlurmLauncher::submit_async_env`), named with
    `--export=` on the command line; a job step of a multi-task batch job
    the same, with its rendezvous. An `--export` in `extra`, and a name
    `--export` cannot carry, are refused. **Breaking for Slurm users:** a
    variable exported in your shell, or set on `srun` but not handed to
    `wrap_env`, no longer reaches the job (docs/SLURM.md).
  - Slurm: a job started, and logged, in the directory it was submitted
    from, whose path went to the controller. It now starts in its BLUT
    job's directory (`BLUT_JOB_DIR`), else `HOME` (`--chdir`); a batch
    job's `slurm-<id>.out` is written there. `BLUT_SLURM_PARTITION`, `_MEM`
    and `_TIME` are judged with the launch.
  - Ray: `BLUT_RAY_RUNTIME_ENV` went to `ray job submit` unjudged. It must
    be a JSON object whose `working_dir`, `py_modules` and `java_jars`
    entries are absolute paths or URIs, or the launch is refused, and it is
    judged with the launch (origin `Cluster`).
  - K8s: a recipe file's name and stem went to the cluster in the manifest.
    It is shipped as `plan.<ext>` in a plan named `plan-<job>`, and the
    words of the settings the manifest carries (image, command, namespace,
    store, store Secret) are judged with the launch; an `s3://` store needs
    an owner-declared open URL prefix.
  - K8s: a plan kept running after its job was tightened or revoked. The
    plan is created only while the job is Open, and the follower deletes
    it as soon as the job is not; the job ends `cancelled`. A plan whose
    follower is gone is still deleted only by `blut cancel` (§14).
- **A cache entry's writer is sealed by its host.** A writer (host name,
  job id, custody record SHA-256) is in every entry a host writes to a
  shared tier, so anyone who could write the tier could name one of its
  Open jobs over content of their own. A record that names a writer is now
  version 3, sealed by a keyed BLAKE3 under a key kept beside the jobs
  directory (`<jobs>.cache-seal.key`); an entry is taken only under this
  host's seal. Version 2 entries are misses and are replaced on insert
  (docs/EXPORT_BOUNDARY.md §10).
- **The Computer page is served on the export boundary's allowlist.**
  `GET` and `POST /api/host/presence` (blut-web's GPU handoff page) are an
  export route, so every answer of theirs, each refusal included, is now a
  cloud value answered through `CloudResponse`, and the routes are mounted
  from the route table with the class `WEB_ROUTES` gives them (the
  `host::router` and `host::off_router` of the page's first version built
  routers of their own, which the table refuses). A GPU job leaves only
  when the boundary admits its job, as an `Open` job with its numbers drawn
  from its admitted row; the host's own numbers (presence times, the
  override's, drain and grace limits, caps, a change's answer) from a row
  admitted for the `default` tenant the page's changes act in (owner
  decision O18). States, release modes and sources leave as words of the
  code; profile, trigger, class, node and cap names only as names of the
  metric grammar; free text the CLI prints (why you count as present or
  away, a trigger's why, who set the override and their reason, a profile's
  summary) no longer leaves, and a job's release fallback leaves only as
  fixed text. Where the stores refuse, a change is refused (503) before the
  CLI runs, as the view is (docs/GUI.md §8, docs/EXPORT_BOUNDARY.md §8,
  `crates/blut-web/src/host/cloud.rs`).
- **The Computer page shows its owner everything on a server only this
  machine reaches, and the typed view to anyone else** (owner decision O18,
  2026-12-26). Opened with its launch token on a loopback bind without
  `--allow-remote-gui` (`blut-web open`, `--computer`, `--workspace` on
  loopback), `/api/host/presence` serves the whole view and a change's
  answer, marked `"local": true`, without asking the stores: why you count
  as present or away, a trigger's why, who set the override and why, each
  profile's summary, a job's release fallback in the engine's words, and
  every GPU job, one the export boundary withholds included; the page shows
  them and says it shows everything. Everyone else gets the typed export,
  as before: every client of a server remote clients may reach (any other
  bind, the flag), a store token on any server (whatever its id: the guard
  marks the launch token itself, `gui::security::ByLaunchToken`, rather
  than trust a token id a store can share), and a request with a proxy's
  header (`Forwarded`, `X-Forwarded-For`, `-Host`, `-Proto`, `X-Real-IP`,
  `Via`; headers only narrow). Each server decides its reach once at
  start-up from its bind and the flag (`gui::remote_clients`) and holds it
  as a capability (`gui::ThisMachineOnly`); the local answer
  (`stamp::LocalResponse`) takes both capabilities, and it and
  `ThisMachineOnly::of` are in blut-web's `disallowed-methods`. The controls
  alone served beside a GUI that other machines may use are typed too
  (docs/GUI.md §8, docs/EXPORT_BOUNDARY.md §8, §11,
  `crates/blut-web/src/host/local.rs`).
- **`--allow-remote-gui` without `--workspace` is refused with a reason.**
  The Computer page alone (`--computer`) serves this machine only: its
  guard takes loopback names only, which a proxy on this machine would get
  round. `blut-web --computer --allow-remote-gui` stops before it
  listens and says to serve other machines through the editor
  (`--workspace --allow-remote-gui --tokens --public-origin`) instead;
  `host::Computer::standalone` no longer takes the flag (docs/GUI.md §8).
- **A GUI run's plan is parsed and judged on the allowlist in an editor
  `work` slot.** `POST /api/plan/run`, a dry run's answer and
  `GET /api/plan/runs/{launch}` parse the plan (`stamp::json_document`)
  and judge it (`launch_is_open`) only while holding one of the editor's
  `work` slots, on the blocking pool; with none free, a run or a status is
  refused (503, fixed text) and a dry run that has run waits for one. A
  request that is not a run request is refused with fixed text, none of
  serde's message (`tests/gui_run.rs`).
- **Launch custody closes the final round's launch gaps (G10, G11, G12, G17, AL-L10, AL-L11).** A `blut cloud worker` judges each job by its own stores (`custody::gate::judge_remote_node`), as an SSH host and a mesh worker do, and fails one not Open before it makes a stage directory, so a path open on the submitter's host that names a clinical record on the worker's is never read or uploaded. Every job of a trial is handed one scratch directory (`BLUT_TRIAL_DIR`), so a trial job's launch options now name the trial's jobs started before it (`run_facts.trial_jobs`, any tenant), each judged as a job: one not Open makes the launch Restricted, an Open one is a grant a later revocation reaches it through, and a resume of a trial job is judged with the trial's jobs as they are then. A cookbook node handed a declared default its args leave out (from the code snapshot's `blut-cookbook.toml` or an arm's recorded declaration) puts the defaults through the node-start gate before its command starts, so one naming a clinical folder tightens the job; on a host that runs the stage for another under the class it was given (a cloud worker), a default not Open by that host's stores refuses the stage. `record_launch` writes the tenant marker before the lineage-index mirror, so a sweep that finds a new job never revokes it for a marker not yet written. A resume whose recorded environment value the stage environment no longer holds with its digest (unset or changed) is Restricted (`drifted`), and a resumed run's gates judge what the job recorded with the record's bases too when the registry moves. `RunCustody::resume` and `resume_by` take the launch-level values the resumed run is handed beside its plan (`options`).
- **A hash prefix of a running job's artifact is a read at launch (G9 residual).** `blut artifact inspect <prefix>` resolves a prefix of 12 hex digits or more against the artifact sidecars in the job directories (`<job>/stages/*/output.metadata.json`), a running job's included, but the launch judge asked only the lineage index and the registries, which hold a job's artifacts only once it has been indexed. A hex run that began only a running Restricted job's artifact hash was inert, so an Open launch could run `blut artifact inspect` on it and read that artifact's metadata. The boundary now also answers with every sidecar hash (`lineage::sidecar_hashes_under`, the scan `find_by_hash_prefix` reads), read once per judgement and at most 65,536 directory entries; past them, or when a `stages` folder or a sidecar that exists cannot be read or parsed (one cut short as it is written, or unreadable now and readable when a stage asks), the launch is Restricted (`store`): only what is absent is skipped. `ArtifactMetadata::write_to` now writes a sidecar whole (a temporary file beside it, synced, then renamed over it), so no reader finds part of one and a crash leaves no truncated sidecar to refuse. Such a hash is known to no authority, so a launch that names it is Restricted (`unknown-hash`) until its job is indexed (docs/EXPORT_BOUNDARY.md §3.3 item 3).
- **`POST /events/{trigger}` parses a webhook body only after its signature verifies (LG-2.5).** It parsed the body first, so a body that was no JSON object got 400 where a well-formed one got 401: the split told an unsigned caller a stage was passed, and any caller could make the server parse up to axum's 2 MiB default. The HMAC is now checked over the raw bytes first, at most 256 KiB of the body is read (a longer body gets the same 401 `webhook request refused`, never 413), and a verified body that is no JSON object still gets 400 (docs/EXPORT_BOUNDARY.md §8).
- **What leaves through the sidecars and the export views closes four gaps of the second attack round (G1, G2, G3, G7).** An engine export (`blut exp card`, the experiment views, a card's and a run diff's metric names) shows an arm, model, pointer, recipe, trial or metric name only when no spelling of a record the boundary withholds is found in it, as it already held experiment names to (`ExportBoundary::admit_name`); an arm so named is not shown at all. blut-notify's off-box ledger notices carry no arm name (the sidecar cannot ask the registry), and a trial queued, approved or refused is held, since beside the trials started it counted those that ran on withheld data. A status line marked restricted on the trainer update a `stage_step` forwards is withheld as one marked on the line is (`ExportLine::of` refuses both, so the web's status and event stream and blut-notify drop it), and `/api/jobs`'s last step and loss and `/api/queue`'s observed usage are drawn from no marked line (`blut::jobs::open_progress`, `blut_types::trust::line_marked_restricted`). An object key of an Open run's arguments leaves only when the launch judge classed it a token: a key it read a path in, or classed as text, is left out with its value (docs/EXPORT_BOUNDARY.md §7.1, §7.2, §8, §9).
- **The export predicate and the sweep the sidecars trust agree on five more custody-state gaps (STATE-1 to STATE-5).** The predicate holds the name rule itself: a record withheld after a launch withholds every Open job whose custody inputs spell it at once (the job directory's inputs, or the index's mirror once pruned; inputs that cannot be read withhold), where before an export allowed the job until a sweep revoked it; the records are judged by every rule but the name rule, as the sweep judged them, so two jobs spelling each other's outputs are no cycle. The sweep re-judges with the predicate alone, so the sidecars admit exactly what an export allows. The sweep's reach is closed over the bytes, so a job granted an open copy of a tightened job's checkpoint (by record, or by the file's hash) is revoked, not left covered while the predicate withheld it. A pruned job is held to the owner's `judged_env` list by its mirror (the new `custody_env` index table, written by ingest and the prune; none mirrored withholds while the list is not empty), and its index `args_json` must hold only strings its launch judged. A cache-hit row of bytes a job consumed no longer makes them the job's own output, so a consumer of a withheld job's bytes is withheld. A Restricted launch leaves itself pending in the index and makes the validation stale, so the sidecars hold an Open job reading at or around the jobs root until the next sweep revokes it; each Restricted launch pauses the relays for at most one sidecar poll interval (docs/EXPORT_BOUNDARY.md §5.6, §6.2, §9).
- **Three more gaps a review of the custody state found are closed.** A prune that resumes a removal keeps its first run's mirror only while the job's `state` file is as that run read it (or gone) and what is left of the custody record and log does not say the job is not Open; otherwise it holds the mirror restricted. With the digest bridge present, every hash counts as known while a job that is not allowed holds an artifact whose file list is not known, so a remote GUI no longer serves such a file's digest as unknown. The sweep files a reader under every job its read reaches as the predicate places it, spelled and canonical, at, inside or around a job directory, so a read spelled inside one job's directory that resolves into another's is reached by tightening either (docs/EXPORT_BOUNDARY.md §5.6, §6.3, §9).
- **Five gaps a review of the custody state fixes found are closed.** The sweep reaches a job that read a tightened job's directory wherever the predicate places the read (any `train-jobs/<job id>` folder, given or canonical); a file digest of open artifacts is judged by its registry records and models too, so open artifacts never stand in for a withheld record of the same bytes; an index that holds artifacts without a usable digest bridge knows every hash; a prune that resumes a removal keeps the mirror its first run wrote (an older binary's removal leaves the mirror restricted), and the removal deletes the custody record first; and a prune makes the validation stale before a mirror stops holding a job Open, and sweeps whenever the index holds a job pending (docs/EXPORT_BOUNDARY.md §5.6, §6.3, §9).
- **Custody state after launch holds when a job directory is pruned, rejudged or read at runtime.** `blut queue prune-jobs` mirrors each job's custody into the lineage index before it removes the directory (the record, the custody inputs, and an `effective` that is Open only when the boundary allows the job then), keeps a directory it cannot mirror (`unchecked`), and sweeps when the mirror stopped holding a job Open, so a job a runtime gate tightened but no sweep or ingest reached is no longer allowed once pruned (G13); a mirror write never loosens a row the index holds restricted, so an ingest or reindex that read the log before a revocation cannot reopen it (only `attest` and `rejudge` do); a pruned job whose runtime additions were never mirrored is withheld and revoked by the sweep (G14, AL-P13); `blut export rejudge` that finds a job Restricted makes the validation stale and the command sweeps, so the sidecars stop relaying what rests on it (G15); `custody-validated.json`'s schema names the judge floor (`blut.custody-validated/v2+judge1`), so a binary that raises `MIN_ACCEPTED_JUDGE` reads every older validation as stale and sweeps in full (G15); a tightening reaches the jobs that read inside the tightened job's directory at runtime (AL-P12); every status line written while a job is not Open carries `"data_class":"restricted"`, so a blut-notify 0.4.0-alpha.1 keeps it on the box (G16; ledger lines still need the sidecar upgrade, O15); a registry record inside a withheld job's directory under any spelling the jobs root has had (`$LAMU_TRAIN_JOBS_DIR`, the pre-0.4 `lamu/train-jobs`, any `train-jobs/<job id>`) is withheld with the job (the allowlist audit's four KnightLM records); and a file digest a scan recorded of an artifact is judged by the artifacts holding it, while a remote GUI's workspace answer is served with a digest only when the boundary allows it or no store knows it, and only for the route's own `/answer/version` (AL-W4). `ExportBoundary::knows_hash` is new (docs/EXPORT_BOUNDARY.md §5.4, §5.6, §5.7, §6.2, §6.3, §6.4, §9).
- **A script whose environment holds a shell startup variable that the launch set is unjudgeable, at any depth of DAG files.** A shell runs code and takes options from its environment before the script: bash sources `BASH_ENV` and imports each `BASH_FUNC_name%%` as a function (so does `/bin/sh` where it is bash), it takes `SHELLOPTS` and `BASHOPTS` (`xtrace` runs `$PS4`'s substitutions), and zsh and fish read files under `$HOME`. A command node's own `env`, `env_pass` and `[defaults]` already could not set these for a script, and the launching process's variables never reach a command node, which starts clean. But a DAG file a command node hands to `blut run` takes its base variables from that node's environment, so a `HOME` the outer node set reached the inner node's zsh. Now every name a shell reads in a script's environment must be a base variable that has the launching process's own value (`StageEnv::sets_shell_reads`). docs/EXPORT_BOUNDARY.md §3.3.
- **`blut run FILE.toml` launches Open again, and the allowlist judge closes the final round's gaps.** A DAG file a plan-name token reads (`cached` reads `cached.toml`) was judged as a generic config, so its nodes' `sh` and `run` were plain leaves and every DAG with an operator or a redirection launched Restricted (unjudgeable); a `.toml` config that lowers to a plan is now judged with the DAG schema: `sh` as a shell script, `run` as an argv, with `[defaults]` and the node's own `env` and `env_pass`, and a DAG file a command node hands to `blut run` with environments built from that node's, so a name it does not hold is unset there; and a record the engine keeps directly in the job's own directory (`launch.json`, `custody.json`, …) is not parsed when a token found it by a guess at its name, so a plan's `launch` key no longer reads the job's `launch.json` at a node's start and withholds every node placed on another host, while every other config there, a node's output a later node reads among them, is. A node stage's `run` is a command's argv. A reference to a variable the engine sets after a command's own environment (the checkpoint slot's, the drain handoff's, a nested lease's, `CUDA_VISIBLE_DEVICES`, and a node stage's `PATH`, `PYTHONPATH`, `BLUT_OUT_DIR`, …: one list, `commands::stage::ENGINE_ENV` and `commands::node::stage::NODE_ENV`, beside the code that sets them) or to one whose value is not UTF-8 is unjudgeable, and so is an `env_pass` entry naming one. A script that runs a runner which may replace the environment reads no `$` anywhere, since text reaches it through a pipe or a file as well as its words (`echo '…$X' | env -i sh`): the runners that keep it are an allowlist read exactly (a POSIX shell with only `set`'s flags, `-c` and `-s`; `env` with only `-0`, `-v`, the signal flags and assignments of names the shell does not read, so `--ignore-env`, `--unse=X`, `-S '-i …'` in any spelling, `-a -sh` and `env BASH_ENV=f` replace it; `flock` but `flock f -c`, which runs `$SHELL`; `watch`), and a runner the command runs through anything but `env`, `nice`, `nohup`, `timeout` or `flock` read exactly (`docker run i sh`, `stdbuf -oL sh`) replaces it too, as do `sudo`, `ssh`, `tmux`, `zsh`, `bash -l`, `nix-shell`, a batch submitter, and the container, namespace and environment launchers now known as runners (`docker`, `podman`, `kubectl`, `systemd-run`, `setpriv`, `chroot`, `unshare`, `nsenter`, `srun`, `conda`, `direnv`, …); a leaf with a `$` whose reading filled from the environment runs one (`$RUN 'cat $X'`) is unjudgeable too, and `env -S '… ${X}'` is now refused. A name a script binds under quotes (`export D'X'=…`) counts as spelled; `time --` and `wait -fp` no longer hide a binding; zsh's and the other shells' startup variables (`ZDOTDIR`, `NULLCMD`, `XDG_…`) may not be set; the script grammar reads each text once per depth and at most 4 MiB in all; and a `?` inside a list item or a call (`ic?,notes.txt`) is a glob. docs/EXPORT_BOUNDARY.md §3.2, §3.3.
- **The allowlist boundary closes eleven gaps of its second repair round (R2), and records three as owner decisions.** A command node's `${X}` is judged with what the node is handed (the stage base, `env_pass`, its own `env`, the run facts), not the launch's environment, and a variable the node binds is unjudgeable in every field, with 83 script runners (`env -S`, `sbatch --wrap`, `tmux`, `nix-shell --run`, `docker` among them); a job-id prefix of 13 or more characters and a hash prefix of 12 or more read what they name, and the CLI resolves no shorter one; a token reads the entries it cuts short (`tuh` reads `tuh_eeg`); `POST /events/{trigger}` answers 401 `webhook request refused` to every request it cannot verify, whatever the configuration; `/api/queue` no longer shows a pool's capacity or a capacity or presence cap's limit, which beside the jobs shown counted the withheld ones' use; a cloud answer passes the gatekeeper's run-time check in release builds too; reinstalling a changed or missing epoch trigger rotates the store's generation, so the next sweep is full; an empty `-wal` fingerprints as missing, so opens that write nothing keep the validation fresh; a sweep that began before a tightening no longer validates; and a sidecar reports a sweep that fails, is killed at its timeout, or a `blut` without `export sweep`, and holds its jobs. The web launch refusal as a name oracle (O16), the 0.4.0-alpha.1 sidecars against v2 stores (O15: upgrade them with the engine or stop them) and the quick sweep's cost (O17) wait on the owner (docs/EXPORT_BOUNDARY.md §5.4, §13.2, §14).
- **The allowlist boundary closes eleven gaps of its repair round (R1).** A listed directory entry whose name is not UTF-8 is matched by globs and prefixes, so it no longer hides a symlink into a restricted path; an SSH host and a P2P mesh worker judge a remote node's args and handed environment by their own stores before it runs; the restriction epoch is the sum of the dataset and model registries', so a model-registry write moves it; an experiment name leaves only as a short word that is not id-shaped and names no withheld record, and `--experiment` and the run facts are judged with the launch options; a W&B or Trackio sink moved off the box mirrors each run afresh from records kept apart from its local era, and `wandb sync` uploads only the folders the off-box bridge wrote; the Gatekeeper checks every emitted value in release builds too, and the source guard holds `impl Grammar` and hand-written `Serialize` on classes to listed files; a runtime tightening (and a restricted resume) makes the validation stale and runs a quick sweep, so a job resting on the tightened one is held and re-judged (the doc no longer promises a sweep on daemon ticks or at launch, which never ran); `Rejudged` records how many log entries it judged, so a tightening appended while it judged stands; `custody-validated.json` (now v2) names the Open jobs the sweep covered, and the sidecars admit only those and sweep for any other; each store's generation nonce and change-row digest make the sweep full after a registry is replaced in place or restored from a backup; and a name added to `judged_env` reaches the jobs whose stage environment held it, which the predicate withholds when no gate judged that value.
- **An Open run's arguments no longer say which withheld hashes begin with a token, and the run diff no longer counts what it withholds.** A token or key of an Open run's arguments that was hex and began a hash any store held, admitted or not, was `withheld`, at any length: a token of one to eleven hex characters (`bad22`) left as itself in a world without restricted data and as `withheld` where a restricted hash began with it, so an operator who can launch could read prefixes of withheld hashes off a trace a token at a time, and a restricted record registered later flipped a token the same way. No store is asked now: a token long enough to name a hash (12 hex or more) or shaped like a job id is no label and is `withheld` in every world, and a shorter one leaves as itself in every world (`Judge::names_a_hash`, `LineageDb::names_hash_prefix` and its table list are gone). The run diff's input hashes are the inputs of the run's edges whose input and output are both admitted, as the graph draws an edge, with no `withheld` placeholder (an input on an edge to a withheld output said the run made one). The export matrix now classes each leaf of its fixture runs as the launch judge does, so it compares their tokens across the worlds; compares the run diff across them; drives the web's launches through a CLI stand-in that records each argv and refuses as the CLI does, so a launch handed over without `--require-open` fails it; asks the queue without `all`, the experiment routes with `tenant` and `metric`, and `exp card --tenant`; adds pool grants to the worlds; hides only times near the clock, with the restricted jobs' files dated 2100; and its source scans see code inside macros, every socket constructor that dials out and a module file declared both with and without `cfg(test)`. clippy.toml names the client builders it missed (`reqwest::ClientBuilder::new`, the blocking one, `lettre::AsyncSmtpTransport`'s constructors, `hyper_util::client::legacy::Builder::new`); a trait impl's `default()` cannot be named there and the source scan holds it.
- **The export matrix holds the allowlist to its claims, and the egress allowlist to `cargo metadata`.** Every export surface answers two worlds that add only restricted data (jobs, records, pins, models, trials, a withheld job's cost row in an open tenant, queue entries, pool grants, malformed ledger lines, an upstream hop behind a withheld hash) byte for byte as the open-only world does, with no store changed, every id an answer names minted by the boundary and every answer through the Gatekeeper (`KNOWN_LEAKS` and the text heuristics are gone); the web's launches and `recipe`/`plan run --require-open` refuse each read kind and form and an unknown reference; a property test puts adversarial strings (path, percent, JSON and shell encodings, id shapes, hex runs, multi-word names) in arguments, names, stages, log lines, holds, hypotheses and refusals, 10,000 cases per surface (200,000 in the slow tier); the `syn` guards skip only `#[cfg(test)]` items, and a by-hand `impl Classified` stays in the files listed; every off-box client constructor (reqwest, lettre, quinn, the S3 store, hyper's client, kube) is a clippy `disallowed-methods` entry allowed only under an `#[expect]` in a file `EGRESS` classifies, every `Command::new` and off-box crate use is classified, the program runners and transports that were not included, and the list matches the crates `cargo metadata` resolves both ways; `tools/plant_check.py` plants each known bug in the slow tier and requires its guard to fail.
- **blut-notify backs a verdict only with ledger lines it reads.** A verdict, a champion move or an arm disposition resting on one left an off-box sink when a trial behind it had no job line this build could parse (a newer shape, another schema, a later kind, a torn line), since that trial then had no job to admit; now any such line holds every verdict of the experiment it names (of every experiment when it names none), a seed whose outcome says a job ran needs a recorded job of its trial, the verdict judged must be in the ledger read, and a line of another schema leaves in no form (AL-S3).
- **The experiment and argument exports close what the views review left open.** A champion move shown from a checkpoint the boundary withholds reads as the move from the champion shown before it, not as a move from nothing that says one was withheld; `exp card` keeps the verdict and scorecard records the experiment's export shows, not every record under a shown id, so a second record under that id, computed from a withheld checkpoint, no longer puts its decision on the card; a token or an object key that holds a withheld record's spelling as a word (`ward7_eeg`, `WARD7.v2`, the key `data/ward7`) is withheld, matched as the launch judge and the sweep match registry names.
- **A queue hold's numbers leave only when its maker states they are the host's own, and the web judges no JSON with a key twice.** `HoldReason::numbers` (default: none) is set where a hold is made: `/api/queue` shows a reading only for a probe of the whole host and a limit only for such a rule's or a capacity or presence cap, so a lease sum, a process count, one process's GPU memory, a command's output and any hold another host took (relabelled `host`, or a p2p worker's) leave no number (AL-W1, AL-W2); a remote workspace answer and a GUI plan run whose JSON holds a key twice in one object are refused (403), since the judge read only the last value (AL-W3).
- **The launch judge reads a shell script only through an allowlist grammar.** A command's `shell`, each script entry of an `argv`, and an `argv` that runs a shell read whole, are judged only when every form parses into a narrow script grammar (plain and quoted words, `$NAME`, assignments and `export` of names the shell does not read, the usual separators and redirections, `if`/`while` keywords, `set` options); anything else is Restricted (`unjudgeable`): a glob, brace, parenthesis, `~`, comment, here-document, `cd`/`source`/`eval`/`exec`/`command`/`builtin` in any place or quoting, `.` or a binder as a command (`command . f`, `exec . f`), a computed binding (`env $N=…`), and words after `ssh`, `watch` or `sudo` that are not a script themselves; each quoted part is read as a script too. A variable a script reads must be in the stage environment and spelled nowhere else in the launch (a node's `env` key, `env D=…` in another `argv` entry), but an `env_pass` entry; and a scripted command's `env` or `env_pass` may not set a variable the shell reads (`IFS`, `HOME`, `BASH_ENV`). A word ending in `?` in any leaf reads each entry it matches (`ic?` in an `argv` reads `icu`).
- **A launch, spawn, resume and cache entry are held to custody as they are now.** A launch let through only because it was Open (`--require-open`, a slurm, ray, k8s or cloud launcher) is refused when it is no longer Open once recorded (exit 77 for `--require-open`; k8s creates nothing). A spawned sub-plan's `env_pass` values are judged with it. A resume judges everything the job recorded again, and its gates start from all of it. The node-start gate reads the registry's epoch before it judges and commits only at one epoch. Under `--launcher slurm` or `ray`, no node of a job that tightened is run. A shared or remote cache entry names its writer (host, job, custody record digest) in its invocation record: it is taken only on the writer's host while the writer is Open, an insert replaces an entry whose writer is not, and a remote hit copied locally keeps its writer (AL-L1, AL-L2, AL-L4..L9).
- **The sweep reaches what a job read at runtime and what rests on a job restricted between sweeps.** The sweep finds an Open job by the reads its runtime additions name, which the index's `custody_reads` never held: a path inside a folder registered clinical since, a run a runtime gate tightened since, a hash whose bytes were registered clinical since, from the job directory or the index once pruned (AL-P8); and a path a job read at runtime must be covered now by a grant the launch judge would find, so one read through an open root the owner removed withholds the job, as a launch's root grant does. A job the mirror stops holding Open (a sweep cut short, a rejudge, an ingest of a tightened log) stays in a new `custody_pending` table, written in the same transaction, until a sweep has re-judged what rests on it, so a crash no longer leaves its dependents relayed by the sidecars (AL-P9). The name rule decodes percent escapes leniently and repeatedly, so a bad escape (`%57ardname%ZZ`) or an escape of an escape no longer hides a withheld record's name (AL-P10). Tests over the real boundary hold the launch judge to every case the deleted interim gate missed (AL-G1 to AL-G9).
- **The sidecars admit a job by its v2 record.** blut-notify, blut-track and blut-metrics read each job through `JobCustody::of_record` (the v2 record, its log, the tenant marker and the sweep's `custody-validated.json`, whose store files and `-wal` they stat), so a job with no v2 record, a legacy job, the bare word `internal`, a revoked or tightened job, or a stale validation stays on the box; a held sidecar runs `blut export sweep --quick` at most once per poll interval (`--cli`), and notify owes off-box sinks a line it held while the validation was stale (kept in the cursor file) instead of dropping it. Off-box notify sinks get only typed notices: status lines as `ExportLine` (no `after:<job>`, path or record name), SLA breaches as `{rule, kind, job, observed, limit}` when the predicate marked them `admitted` (`sla::judge_breaches` now writes every breach Restricted, so blut-notify 0.4.0-alpha.1 keeps them local), and ledger events as tenant, kind and arm with no hash, a verdict or champion move only when every scorecard and trial behind it is admitted; summaries and `--include-error-text` reach local sinks only, and an `exec` sink is off-box unless it says `boundary = "local"`. blut-track judges the job at each off-box call, after reading what it sends, and leaves the cursor of a refused batch; blut-metrics judges after reading, and finds the engine's data directory without `--data-dir`. MLflow gets parameters whose key is a `Name` and whose value is a JSON number, a JSON boolean or a JSON string that is one of the job's recorded tokens (`"00012345"` is text), metrics by `Name`, and the job, recipe and tenant tags; the scrape labels a series by job, `--stage` and metric `Name` only. For library callers: `NotifySink::send` takes a `Payload` and notify's `deliver` a `Notification`; `ledger_notice` takes a `Backing`; `SlaBreach` has `admitted`; `blut_metrics::status_exportable` is now `status_job` and `scrape_pass`; blut-track's `Custody` is built by `of_run`, its chokepoint is `deliver_open`, `deliver_floor`, `deliver` (of a `Pending` with typed `ParamValue`s) and `deliver_status`, and `PARAM_VALUE_MAX` moved to `sinks`.
- **The web sidecar is on the allowlist.** Every route of `blut-web` comes from one table with the class `WEB_ROUTES` gives it, and a middleware over the whole app answers 500 `export refused` for any answer without a stamp; an export answers only through `CloudResponse`, from cloud types drawn from what the boundary admitted. Jobs, status lines and the event stream are admitted ids and `ExportLine`s; the queue is `QueueCloud`, whose holds carry no rule or reason text and a reading only when it is this host's own (never a capacity or presence cap's sum of leases, nor a remote host's relabelled hold), whose positions rank and whose pool `used` counts only the jobs shown, and which carries no estimate (each is drawn from every live job and every past run); the cost rollup sums admitted rows and drops rows that name no job; `POST /api/jobs` and the GUI's runs are judged with their base (the CLI's folder, the workspace), run with `--require-open` and answered with the CLI's verdict (a refusal is 403 however long the judgement took, a dry run's included), and the GUI's run status carries no log tail; a remote GUI's workspace answers, `POST /api/comfy/import` included, are judged as the file's name and its parsed leaves before they leave; no source file but the route table builds, merges or layers a router or names a stamp-minting middleware (a `syn` scan that skips only `#[cfg(test)]` items), and `serve` refuses an unstamped answer of anything added after the table. The `Exported` trait, the queue's scrub and the typed redaction are gone; lineage and experiment views refuse until their typed forms land.
- **Every launch is judged once, before anything of it is written, and runs by that judgement.** A recipe, plan, cookbook, trial, smoke, `hpo`/study, k8s and `blut run` launch judges every input a stage is given (each compiled node's and map template's args, an HPO choice in the shape a trial runs with, the marker, the PlanSpec, launch options, `env_pass` values, a k8s named recipe compiled here), prints `custody: open` or `custody: restricted (…; blut export why <job>)`, and records `custody.json` first: `run_record::start_run` takes its receipt, and `write_launch_markers`, `write_custody` and the lazy judgement of an unrecorded run are gone (a library run with no record is Restricted for every dispatch). `--require-open` refuses a launch that is not Open before a job exists (exit 77, `not_open`). A spawned sub-plan and a node whose arguments changed or whose reads drifted are judged at run time and tighten the job; a resume is the stricter of its record and `resume-N`; under Open custody a command starts only in a folder the custody was judged in; an SSH host runs a node only for an Open origin naming its record and writes `custody.remote.json`. The shared stage cache is split into `custody-v2/{open,restricted}` (an Open entry is taken only while its writer is still Open), the remote tier is used only while Open under `custody-v2/open/` (never by a cache with no custody record), and an Open node's key is salted with the reads it starts with. The launch judge asks the stores about every bare word (a registry name such as `tuh_eeg`, a job id in `resume_from`) and judges with the stage environment, run-facts variables included; the restriction epoch is read before judging, and a launch whose registry changed before its record reached the index is revoked before it runs. The node-start gate runs again just before each attempt starts (after the cache lookup, the pause gate, a host's hold, admission and retries), judges the node's environment values as they are then, and judges every input again when the restriction epoch moved; a node placed off this machine whose job tightened meanwhile is placed again. A tightening, revocation or resume the custody log cannot record cancels the run instead of running on Open, and `ExecCtx::with_custody` (which could declare a run Internal with no record) is gone.
- **The export boundary allows only what it can vouch for.** A job is allowed only by its v2 custody record (a job without one is withheld until `blut export attest` opens it), with every grant and read checked again at each export, a hash only through a job that computed it (never a cache hit) with a known file list, and bytes a withheld job's directory holds as a registry record stay withheld wherever else they are registered; argument scanners are gone. Registry writes run a sweep that revokes the Open jobs they affect (through the records, artifacts and tightened jobs a change reaches, and any job whose inputs it cannot check for a newly withheld name) and validates the stores for the sidecars; a rejudge keeps a runtime tightening it cannot vouch is gone, a URL with `..` or `%2e%2e` segments lies under no open prefix, and the binary's folder is no longer a built-in open root. New: `blut export why|audit|attest|rejudge|sweep|migrate|open-root`.
- **The allowlist export boundary's seam.** One restriction-marker classifier (`custody::markers`) serves the registry, partitions and the launch judge, and now marks a `classification` that is not a word as every class key does (`{"classification": true}` withholds, as `data_class: true` did); `docs/EXPORT_BOUNDARY.md` is the allowlist design, and the custody record types, the registry triggers, the typed emission classes and `Open<K>` land without changing what an export shows. A job's custody files are owner-only (0400 in a 0700 job directory) and keep an environment value only as its digest; the launch writes the record into the lineage index before the run; the sidecars hold to the judge floor and read the validation before the record; a tightening that gives no reasons can no longer be loosened.
- **The launch judge resolves every leaf.** `custody::judge_launch` reads each string and key of a launch in every form (percent, JSON, backslash, shell, `$VAR`, `~`) and lets the filesystem decide where a path ends, so a restricted record, a job that is not Open, a withheld hash or an unknown job is found through spaces, `=`, `:`, parentheses, `//`, `file:` URLs, glued flags, relative paths from every base (a sibling `root` included), `..`, symlinks, dangling links, truncated or extended names, hex runs, glued job ids, registry handles and names in prose; whatever it cannot resolve, code that builds a path, and a judge past its bounds are Restricted.
- **The launch judge reads a script as a shell would.** In a command's `shell`, or an `argv` that runs a shell or holds a command list, `cd` in any quoting, a variable the script may bind or the environment does not hold, and a `?` glob are Restricted, while any other `argv` entry is read as exec'd (`--title "Brian's run"` and `-m "cd fix"` stay Open); a URL ends where a URL cannot go on, a `/` or `~` after a glued short flag is a path, a directory any input or config names is a base for every leaf, a config is known by the name the leaf spells and is Restricted when larger than 1 MiB or not a regular file, an unlistable directory and a store error on a write target are Restricted, `experiment://` is a run handle, and a URL filled in from the environment is recorded only as its digest.
- **The export views are built from what the boundary admits.** `lineage graph`, `lineage card`, `lineage trace`, `dataset catalog search --cloud`, `exp card` and the experiment export forms (`exp::view::*_export`) are typed cloud builders (`export::cloud`, `blut_types::cloud::experiment`) printed through `json_out::emit_export` and `print_cloud`; `Visibility::Export` and the redaction backstop (`export::redact`, `views`, `tree`) are gone. A graph or trace ends at the first withheld hop with no placeholder; a card is built from admitted content and licences and hashed once, so it verifies and matches the local card's hash when nothing is left out; the catalog keeps an open version's name beside a withheld sibling, and `clinical: false`; a record named `train` no longer refuses the board; a trial with a withheld job is left out before any count or sum, a scorecard with no producer or a withheld champion-eval job is withheld with its verdicts, and a refusal is a kind plus fixed text with no amount; a move of the champion to a withheld checkpoint is not shown and nothing is drawn from it (no arm reads as promoted, no curves name its arm); a verdict citing a scorecard the export does not show, or one the ledger holds no record of, is left out of the board, the history and `exp card`; a run whose index arguments are none of its custody inputs is named by no view; an argument key is checked as a token is; the lineage walkers (`trace`, `graph_upstream`, `model_card`, `run_diff`, `dataset_sources::upstream_licences` and `model_card_with_licences`) take a `LocalOnly` capability that blut-web cannot make (a signature change for library callers); `model show` stays local, with `card_hash` none when the card is refused.
- **blut-web judges every path by identity, a bind mount of part of the
  workspace included (docs/GUI.md §2 item 8).** Only `leads_in` and
  `contains` compared a step with the workspace by device and inode. A list
  entry (`PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH`, `LD_PRELOAD`, `LD_AUDIT`),
  the directory blut-web was started in, `--cli` and `--dsl`, and the state
  dir were compared by name. Through a second name for the workspace,
  `PYTHONPATH` and `LD_PRELOAD` were passed unchanged with nothing logged,
  and a program started from it ran in the workspace, where `./gate.sh`
  named the workspace's script. All six now use `program::leads_in`. That
  test also stops at a mount point that shows a directory or file in the
  workspace elsewhere, such as `/srv/ws/venv` bind-mounted onto
  `/opt/venv`. Such mounts are read from `/proc/self/mountinfo` on Linux,
  and blut-web refuses to start when it cannot read that file. Before, a
  bind mount of a directory in the workspace was not found at all.
  Tests:
  `program::tests::a_list_entry_start_directory_or_program_in_the_workspace_by_another_name_is_in_it`,
  `a_mount_that_shows_a_part_of_the_workspace_elsewhere_is_an_alias`,
  `a_directory_that_holds_the_workspace_under_another_spelling_contains_it`.
  A bind mount itself is tested by
  `a_directory_in_the_workspace_mounted_elsewhere_leads_into_it`, which is
  ignored by default and run by hand under `unshare -Urm`.
- **A default place where programs find code is checked whenever the
  variable that names another is not passed, and more of them are checked
  (docs/GUI.md §2 item 8).**
  - Before, a variable that was set but that the launcher removed counted
    as naming another place. With `HF_HOME=<ws>/hf`, removed, and
    `~/.cache/huggingface` a link into the workspace, the link was never
    checked. A refusal now reads "while X is not passed".
  - The pre-0.4 code store and installed cookbooks are now checked where
    the engine finds them, `<data>/lamu/train-data/code` and
    `cookbooks.json`.
  - These files that BLUT runs are now checked on their own, since a link
    there can lead elsewhere than the directory it is in:
    - the managed venv's interpreter;
    - the installed `trainer.py`;
    - the llama.cpp tools in `build/bin`, under `~/llama.cpp` and under
      `BLUT_LLAMACPP_DIR`.
  - `TEMP` and `TMP` follow `TMPDIR`'s rule. Python's `gettempdir` falls
    back to them, so TorchInductor's cache could be `<ws>/tmp`.
  - `/tmp`, `/var/tmp` and `/usr/tmp` are checked whatever those three
    variables say.
  - A `torchinductor_*` entry of any user in a temporary directory may not
    be a link into the workspace or through `/proc`.
  - ssh's `~/.ssh` is checked under the user database's home directory as
    well, since OpenSSH reads it there whatever `HOME` says. This uses the
    `nix` crate's `user` feature; `nix` was already in the tree.
  - kubectl's `~/.kube` is checked unless `KUBECONFIG` is passed.
    `KUBECONFIG` is a list of files.
  - `CC`, `CXX`, `GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_<n>`,
    `GIT_CONFIG_VALUE_<n>` and `GIT_CONFIG_PARAMETERS` are command lines,
    so a run gets none of them.
  - `TRITON_<TOOL>_PATH` and `TRITON_OVERRIDE_DIR` are code.

  Each of these was passed unchanged before. Tests in `program::tests`:
  `a_code_variable_not_passed_leaves_its_default_place_held_to_the_rule`,
  `every_temporary_directory_and_its_torchinductor_caches_are_held_to_the_rule`,
  `a_torchinductor_cache_in_a_temporary_directory_that_links_into_the_workspace_is_found`,
  `the_pre_0_4_code_store_is_checked_where_the_engine_finds_it`,
  `a_file_blut_runs_from_a_default_place_that_links_into_the_workspace_is_refused`,
  `ssh_configuration_is_checked_under_the_user_databases_home`,
  `compilers_git_configuration_triton_tools_and_kubeconfig_are_named`.
- **One client cannot hold every editor intake slot, and a body must keep
  arriving (docs/GUI.md §2 item 5).** Before, any admitted token could hold
  all 8 intake slots with a byte of body each, renewed every 30 s, and
  every apply, save, check, star and ComfyUI import or export was refused
  (503). Now:
  - one principal holds at most 4 slots;
  - after 5 s, a body must arrive at 64 KiB a second or more, or it is
    refused (408).

  Tests: `gui_editor::one_principal_holds_at_most_half_the_intake_slots`,
  `a_body_that_trickles_is_refused_once_it_falls_below_the_minimum_rate`,
  `a_body_is_read_only_while_its_request_holds_an_intake_slot`, and
  `slots::tests::a_principal_holds_at_most_its_share_of_the_intake_slots`.
- **An `apply` moves its edits into the plan, and its edits are at most
  256 KiB of JSON together.** Each added or set node was cloned while the
  parsed edits were still held, and the edits could be 2 MiB. A
  `serde_json` value of nested objects takes about 120 times its text, so
  a slot's parse is now about 270 MiB at most, where the docs said 250 MiB
  but did not hold. A node larger than 256 KiB is edited in the raw view.
  Test:
  `gui_editor_memory::an_apply_moves_its_edits_into_the_plan_and_parses_at_most_its_limits`.
- **Cutting a parse message holds no more than it keeps.** `bounded` copied
  each piece serde wrote into its tail before trimming it, which was 16 MiB
  for a 16 MiB message. Test:
  `gui_editor_memory::a_parse_message_is_cut_holding_no_more_than_it_keeps`.
- **`POST /api/jobs` authorizes a launch before it parses the body.**
  Before, a viewer's or anonymous body was parsed into a `serde_json` value
  first, and a body that was not a launch got a 400 or 422 for anyone. Now
  anyone who may not launch gets a 403, whatever they send. An operator's
  body that is not a launch is still a 415, 400 or 422, answered with fixed
  text through `CloudResponse` (the route is an export), never serde's
  message. Test: `tests::a_launch_is_authorized_before_its_body_is_parsed`.
- **A test holds the key fingerprint `blut p2p keys` prints to the one
  `blut p2p peers rotate` checks (PARTICIPATION.md P11).** Nothing tied
  the pubkey line and fingerprint that `keys generate`, `keys show` and
  `keys rotate` print, in JSON or in text, to what `peers rotate
  --fingerprint` checks: with all six outputs printing the peer id as the
  fingerprint, as before blake3 over both halves of the line, every test
  passed. Such a slip fails closed (no owner could accept a new key by
  hand; no wrong key is taken), and no release had one.
  `cli::json_schema_tests::every_printed_p2p_key_is_accepted_by_hand_on_another_machine`
  runs the commands for two scratch machines: one trusts the other's key,
  then accepts a new key by hand with the pubkey line and fingerprint read
  from each of the six outputs in turn. Each `keys rotate` must print the
  key `keys show` then reads from the key file, and the new key's whole
  peer id (the fingerprint before) and its 16-hex short form are each
  refused as the fingerprint.
- **A ComfyUI import or export renders through a budget and works in the
  editor's slots, and a server's output names are checked for spaces,
  Windows and look-alikes (blut-web GUI).** `POST /api/comfy/export`
  measured the prompt as compact JSON (120 KiB at most) and then rendered it
  as pretty JSON with no budget, on the server's async workers, with no
  slot: indentation grows with nesting, so a 120 KiB prompt of arrays
  nested 119 deep was answered with 200 and 15.1 MB, its text 121 times the
  prompt, and 40.8 MiB held to make it, as many at once as any admitted
  token sent (eight held 164.8 MiB). `POST /api/comfy/import` rendered the
  plan's canonical text the same way, and neither route took a slot. Now an
  export renders its text through a 2 MiB budget (a file the editor can
  save) and an import its canonical text, and refuses (422) what would pass
  it, never rendering it whole; an export's answer is under 4.2 MiB. Both
  routes read their body as bytes in one of the editor's 8 intake slots (64
  KiB at most for an import, a file and 64 KiB for an export, whose page
  sends a whole buffer: one of 2 MiB was refused before) and parse, convert
  and render only in one of its 4 work slots, on the blocking pool (503 when
  none is free). And a plain name, which a server's output file and a
  prompt's node id must be, now refuses a space of any kind at either end
  (`a.png ` beside `a.png`), a trailing `.` and Windows device names (`NUL`,
  `con.txt`), and on Windows a `:` (`C:evil.exe` was joined to a path on
  drive C, outside `--out`, and `a.png:x` would write a hidden stream);
  each path is checked to be one entry in its folder after it is joined;
  and two outputs of one node whose names differ only in the joiners and
  selectors a name keeps, or in which space they use (`a.png` and
  `a\u{fe0f}.png`), are refused before the first file is fetched. A plain
  name can still look like another, as docs/GUI.md §5 says: letters of
  other scripts (`x.\u{435}\u{445}\u{435}` for `x.exe`), the one-dot
  leader (`invoice\u{2024}pdf`, which has no extension) and an accent
  composed or decomposed. The entry "What a ComfyUI server or file says
  costs a bounded amount to show" said a server's file name could not pass
  for another and could not fake its extension; neither held, and it is
  corrected. No shipped binary was affected by the Windows path:
  blut-web is built for Linux only.
- **A ComfyUI output name's ends are judged by what shows of them, and an
  export holds no copy of the plan (blut-web GUI).** The entry above refused
  a space at either end of a plain name by its first and last characters
  only, so a space followed by a variation selector or a joiner, which
  draws nothing, passed: a server could list `a.png \u{fe0f}` (or
  `a.png\u{a0}\u{200d}`, `\u{200c} a.png`) beside `a.png` for one node,
  and `comfy run` fetched both into one folder, since the look-alike key
  dropped the selector and kept the space. A name made only of such
  characters (`\u{fe0f}`) passed too, and one starting with one
  (`\u{200d}.png`, shown as `.png`). Now the rules for a name's ends (not
  empty, no leading `-`, no blank at either end, no trailing `.`, no
  Windows device name) hold for what shows of it, the name without the
  joiners and selectors it keeps, and a joiner or selector may not start a
  name. The Braille blank (U+2800) and the musical null notehead (U+1D159)
  draw blank space and are neither whitespace nor default-ignorable, so
  nothing took them: they now count as a space, at a name's ends (refused:
  `a.png\u{2800}`) and in the look-alike key (`a b.png` and
  `a\u{2800}b.png` of one node are refused together). And `POST
  /api/comfy/export` and `blut-web comfy export` made a `serde_json::Value`
  copy of the whole plan, held to the end, and one of the node, to read
  their fields, before the prompt was measured: a body of a file and 64 KiB
  could hold its bulk in an argument the prompt does not use, or in an
  expansion, and be held as three `Value` trees, the parsed plan and two
  copies (a plan holding 200,000 numbers: 12.8 MB held by the export beyond
  the plan, 392 bytes now, `tests/gui_comfy_memory.rs`). The fields and
  knobs are now read from the typed plan, each by name, so a field added to
  `PlanSpec` or `SpecNode` does not compile until export refuses it. The
  path checks are tested where they are made (each output's folder and file
  one entry inside `--out`); a test of a drive in a name (`C:evil.exe`) is
  compiled for Windows and runs only there, since no CI job runs blut-web's
  tests on Windows.
- **The export backstop replaces what it missed, and keeps what it must
  not replace.** `redact` and `scrub` now replace a withheld registry
  record's path or name where spaces or delimiters are in it
  (`--data=/srv/EEG Exports/rec.edf`, `trained on Ward 7 ICU`), however a
  path is written (percent-encoded, shell-escaped, a `file://` URL, `//`,
  `/./`, `/x/..`; the text as written is read too, so a later `..` folds
  nothing withheld away), a path inside a withheld directory to the end of its
  argument (`<dir>/Jane Doe 1999.edf` passed from its first space on), a
  withheld job glued into a longer token (a Slurm name `blut-<job>-0`, a
  lease `l-<job>`), a withheld hash or its rendered 12-character prefix
  with more hex glued on either side (a whole hash an authority holds is
  judged by itself, and any other run of hex against the hashes whose
  first 8 characters it holds, by indexed look-ups and one scan of the
  edges' inputs; every 64-character window was judged), and a
  restricted label after
  an `@` (`alice@clinical/icu`). A record's name before `@` and a source id
  it declares are withheld only when no record an export may show shares
  them (an open `tuh@v3` exported as `[withheld]@v3` beside a withheld
  `tuh@v1`); the bare words `clinical` and `restricted` are a label only
  standing whole as data, a value or a map's key (every catalog entry lost
  its `clinical` field, and licence names were cut); a view keeps its type's
  own words, its field and variant names, a flattened struct's field names
  and an internally tagged enum's tag (a restricted record named `train@v1`,
  `known@v1` or `metrics@v1` made the experiment views, a queue estimate or
  a model card answer 503, and one named `recipe` dropped a card's recipe);
  text drawn from a value is drawn from the value redacted
  (`ExportBoundary::export_rendered`; the queue page rendered its snapshot
  unredacted); and a model card is redacted before its hashes are taken
  (`lineage card` and `GET /api/lineage/card` printed cards that failed
  their own verification, and whose hash depended on what was withheld).
  Every `--json` export and every web JSON route is redacted as its type
  serializes it (`ExportBoundary::export_json`).
- **One fail-closed export boundary for every surface that leaves the box
  (`blut::export::ExportBoundary`, docs/EXPORT_BOUNDARY.md).** Restricted
  data leaked through one export path after another, each fixed on its own.
  Every export now asks one predicate, `allows`, which asks every authority
  every time: each run that produced the bytes (artifact rows and edge
  writers) and its tenant in the lineage index, its job directory's tenant
  marker and the run ledger, which must agree; the run's argument markers;
  what the run read (pinned dataset digests, models, other runs, absolute
  paths and 64-hex arguments, scanned from its job directory) and its edge
  inputs, so a run that read clinical data is withheld with its outputs; the
  dataset registry, through a new hash bridge (each artifact's file SHA-256s,
  recorded in its sidecar and the index); and the model registry. Unknown
  and withheld read alike on every surface, an error refuses the whole view
  with one fixed text, and no view counts what it withholds. The CLI
  (`lineage graph|card|trace`, `dataset catalog search --cloud`, `exp
  card`) and every web route (lineage graph, card and diff, jobs, status,
  events, queue, cancel, run, model pointers, experiments, cost) go through
  it. Leaks this closes: the catalog listed a consumer of an entry's bytes
  that the registry withholds (an open run's output registered and pinned
  into a clinical tenant); a produced artifact the registry marks
  restricted was shown in graph and card exports, since the registry was
  asked only about bytes no run produced, and lineage and the registry name
  bytes in different hash domains, so it never matched at all; an open run
  that read a clinical-only artifact or a restricted registered file was
  exported with its outputs; `lineage graph` told a withheld full hash from
  an unknown one; `lineage card` opened the registry read-write; the
  catalog's `tag:` query matched another record's tags; `exp card` exported
  a withheld champion's hash, and named every tenant that declares an
  experiment; web job routes answered `job is not exportable` for a
  restricted job and `no such job` for a missing one; the web cancel relayed
  the CLI's output and was authorised against `default`; the web cost view
  counted the withheld rows; the board relayed the engine's queue error;
  the web launch did not check its arguments; and a job with a tenant
  marker the lineage index contradicts was exported. A surface matrix
  (`crates/blut-web/tests/export_matrix.rs`) runs every export surface
  against every leak shape in two worlds and requires identical answers
  with no restricted identifier; a new CLI command, web route or off-box
  call fails a test until it is classified. Review of the boundary closed
  more: a job held by `--after` on a withheld job named it inside its hold
  (`after:<job>`, `waits for job <job>`) in the status, events and queue
  JSON, since the redaction matched whole strings only (it now replaces an
  identifier inside any string, and drops a key that names one); a run that
  named a clinical record's path inside a longer argument (`--data=/…`) or
  as an object key was judged clean (a path is read wherever an argument
  names it); `exp card --json` printed without the redaction and its
  verdicts named a withheld champion (the card's content is redacted before
  its hash is taken, and printed through the boundary); the experiment
  fragments printed 12-character prefixes of a withheld champion (they are
  drawn from the redacted value); queue positions and `behind N
  higher-priority node(s)` counted withheld work (positions rank the shown
  work, holds lose the count); with an index that lacked the bridge tables,
  a pin judged against a missing registry read as clean; and a status line
  tagged `Public` was dropped. A recipe launch now records its custody
  (`<job>/custody`, what the boundary judges it to read): a Restricted
  launch attaches no remote stage-cache tier (it uploaded a clinical run's
  stage outputs), and blut-notify, blut-track (MLflow) and blut-metrics
  relay nothing of it, where they judged by the tenant label alone. Runs
  indexed before the boundary whose directories are gone are judged by
  their recorded arguments instead of being withheld for good; an artifact
  held only as cache hits is traced again; a cache hit records its files'
  digests. The matrix gained a held job, a path inside arguments, a run
  ledger that contradicts the index, a record inside an artifact directory,
  migrated and unmigrated legacy capitals, artifacts downstream of a hash
  withheld by name, an experiment in every world, launch refusals, counts
  only world B holds, and a check that no export writes a store; its guards
  now see every router combinator, non-literal routes, the other sidecars'
  routes, undriven export routes and commands, sink deliveries, HTTP
  clients and every program run by name.
- **`blut lineage trace <prefix>` no longer reveals restricted artifacts.** It
  counted every match in "N artifacts match", picked the newest even when it
  was restricted, and refused with the full hash. It now resolves as `lineage
  graph` and `card` do: only exportable matches are counted or chosen, and a
  prefix that matches only withheld artifacts reads as unknown, echoing the
  prefix as typed.
- **The export boundary judges a dataset record, and a read of a path, by
  where its bytes lie and what they are, and says why a launch went
  Restricted.** The cloud catalog listed an open directory record that holds
  a clinical record, and a run that pinned it was clean, though a launch
  reading that directory was refused; such a record, an open file inside a
  clinical directory, and an open directory at a clinical directory's path
  are now withheld, with their bytes and the runs that pin them. A launch,
  or a run, that read an open record holding a clinical record's bytes
  under another name or path, or the job directories or the data directory
  around a restricted run's directory, was not restricted; it now is (each
  run in the job directories judged apart from its own reads of them, so
  open runs that read them do not taint one another). Running text no
  longer withholds an open file's path for lying in a directory withheld
  only for the clinical record it holds. `blut model show`, a local view,
  failed with `export refused` where the boundary could not judge the card;
  it now leaves the card hash out. A launch whose stores could not be judged
  went Restricted (no notifications, mirror, scrape or remote cache)
  silently; a warning now names the reason.
- **Lineage export (`graph_upstream`/`model_card` with
  `exclude_restricted`) now fails closed for runs whose tenant cannot be
  parsed and drops restricted dataset sources that have no producing run.**
  The export kept an artifact whose run's tenant did not parse, with
  everything upstream of it, and every raw data source, restricted or not.
  It now withholds an artifact whose run is restricted, has a tenant that does
  not parse or is missing from the index, and asks the dataset registry about
  bytes no indexed run produced: a record marked restricted (a restricted
  tenant tag, `restricted` or `clinical: true`), one whose metadata cannot be
  classified, or bytes pinned into a restricted tenant are withheld. This
  covers `blut lineage graph` and `card`, the card hash `blut model show`
  prints, `blut exp card`, and the blut-web lineage routes. The cloud-surfaced
  catalog now also hides a dataset whose metadata is not valid JSON or whose
  tenant tag does not parse, and an SLA breach of a run whose tenant does not
  parse is `Restricted`.
- **The lineage export judges every run that produced an
  artifact, not only the one its row is attributed to.** Content addressing
  lets a restricted and an unrestricted run produce the same bytes. The export
  judged the run of the one row a lookup by hash picks, then walked the input
  edges every producing run recorded, so a restricted run's inputs (a clinical
  recording no registry entry marks, say) were exported whenever the
  unrestricted run's row was the one picked, or the restricted run left only
  an edge. It now withholds the bytes when any run that produced them (the job
  of any artifact row holding them or of any edge into them) is restricted,
  has a tenant that does not parse or is missing from the index, and walks
  only the edges of the runs it judged. `blut lineage trace` refuses such bytes
  the same way, and every lookup on these walks lowercases the hash. This
  covers `blut lineage graph`, `card` and `trace`, the card hash
  `blut model show` prints, `blut exp card`, and the blut-web lineage routes.
- **Four more paths past the export boundary are closed.**
  `blut dataset catalog search --cloud` listed every consumer of an
  unrestricted dataset and the stage that produced it, naming restricted
  runs' outputs and stages; both now pass the export rule, and a judgement
  that fails leaves the hash out. `blut lineage graph` and `card` listed up to
  three matches of an ambiguous hash prefix, restricted ones included, and
  printed the full hash of a prefix's only restricted match; they now resolve
  a prefix among exportable artifacts only. A lineage db written before
  ingest lowercased hashes could hold a restricted run's rows in capitals,
  which the export never saw; opening it for writing now lowercases them (an
  edge that would collide with a different output refuses the db, which
  `blut lineage reindex` rebuilds), and a read-only open refuses it until
  then. `blut exp card` filled a card whose lineage the export withheld from
  the checkpoint's origin job without checking that job's run was in the
  experiment's tenant; it now leaves the job out unless its run is.
- **`blut dataset catalog search --cloud` no longer lists an entry whose
  bytes a lineage export withholds.** It left out an entry only when that
  record's own metadata was restricted, and listed the name, hash and schema
  of bytes pinned into a restricted tenant (how `dataset ingest`ed data
  becomes clinical), held by another, restricted record, or produced by a
  restricted run, all of which `blut lineage graph` withholds. Such an entry
  is now `clinical` in a cloud view and left out, with no producing stage or
  consumers; a registry or index that cannot judge the bytes withholds them.
- **A peer can no longer write to the terminal or forge log lines through
  `blut cluster status` or the p2p handshake.** `cluster status` printed a
  node's advertised node name, host, profile and error message as sent, so
  an ANSI escape or a newline in them reached the terminal; it now shows
  each control or text-direction character as `\u{..}`
  (`p2p::peer_text::escape`), as do `blut doctor`, `blut p2p peers list` and
  the mesh node's key-rotation and node-binding logs. A handshake whose GPU
  model is longer than 256 bytes or holds such a character is refused, so
  it never reaches the peer registry.
- **Accepting a rotated p2p key by hand needs a fingerprint read on that
  machine, pins the key inputs are sealed to, and is offered only for a
  hand-over the node's own key signed, while its key keeps its trust.**
  Four holes in the by-hand path of key rotation (PARTICIPATION.md P11),
  none in a release. (1) `blut cluster status`, `blut doctor` and the
  `accept` JSON field printed `blut p2p peers rotate` with the new key's
  fingerprint filled in, so running the command
  as printed passed the check meant to prove the owner read it on the
  machine; the command now ends `--fingerprint <fingerprint read on that
  machine>`, says to run `blut p2p keys show` there, and no output (text or
  JSON) gives the fingerprint. The `fingerprint` field of a
  `cluster status --json` key conflict is gone. (2) The fingerprint was the
  peer id, a hash of the Ed25519 key alone, and `peers rotate` kept a
  registered new key's X25519 key, or took the given line's, unchecked, so
  the key dispatched inputs are sealed to was never confirmed. The
  fingerprint is now blake3 over `blut-key-fingerprint-v1\n`, the Ed25519
  key and the X25519 key (`p2p::peer::key_fingerprint`,
  `PeerInfo::fingerprint`; `PeerId::fingerprint` is removed), and
  `peers rotate` refuses a line whose X25519 key differs from the one
  registered for the same key. (3) Any `registered` member could be
  offered a node bound to another key: a refused chain counted as naming a
  key known here whenever its error was not `UnknownKeys`, and even asked
  of the chain's old keys that test is one the presenter passes by writing
  the bound key, or its own, into a statement with garbage signatures, or
  by having a key connect once and signing a valid chain from it; an
  advert with no statement at all was offered on trust alone. A refusal is
  now offered only for a hand-over the node's own key signed
  (`rotation::signed_by_bound`: the chain verifies, ends at the key that
  presented it, and one of its statements is signed by the key the node is
  bound to here or by a key retired here into it), presented by a key held
  at `registered` or more; a forged, malformed or broken chain, a chain
  signed only by other keys, and an advert are informational, whatever the
  key's trust. `rotation::names_known_key` is removed, and
  `KeyConflict::assess` takes the refused chain in place of a flag. (4) A
  record was shown as offered as it was stored, so after the owner lowered
  the refused key (`blut p2p peers trust`) or removed it, `cluster status`
  and `doctor` still printed the command that hands it the node until it
  presented again, or forever. `rotation::read_conflicts` now takes the
  registry and checks each record against it (`KeyConflict::as_now`): it is
  offered only while the registry holds the key at `registered` or more
  with the recorded pubkey line.
- **A run from the plan editor starts the CLI blut-web was started with,
  never a `blut` in the workspace (blut-web GUI).** `--cli` was stored as
  given and started with the workspace as the working directory, so a
  relative `--cli bin/blut`, or a bare `blut` found through a relative
  `PATH` entry, ran the workspace's file, while the exec bridge, started
  elsewhere, ran another. blut-web now resolves `--cli` once, before it
  binds (`blut_web::program::resolve`): a path from the directory it was
  started in, a bare name in the absolute `PATH` directories only, and an
  executable regular file either way. The GUI, `GuiState::new` included,
  starts only that absolute path. With `--workspace`, blut-web refuses to
  start when `--cli` does not resolve, or resolves inside the workspace,
  directly or through a symlink. `--dsl` is held to the same rule, except
  that a bare `blut-dsl` that is not installed is a warning. Without the
  GUI nothing changes: the exec bridge starts `--cli` by the name given,
  looked up each time, as in 0.4, and one that does not resolve is a
  warning.
- **A plan editor run finds nothing in the workspace through a relative
  search-list entry, a symlink or a relative state dir (blut-web GUI).**
  Three gaps were left after `--cli` was resolved at start-up. The
  CLI was resolved to its directory, canonical, with its own name kept, so
  a symlink chain that passed through the workspace was followed again on
  every run: pointing that link at a workspace file changed what ran. The
  CLI inherited blut-web's `PATH`, so a program it started by name (the
  engine starts `systemctl` and `systemd-run`) was found through an empty
  or relative entry in the workspace, where a run starts. And a relative
  `--audit` left the state dir relative, so the CLI was handed a snapshot
  path it looked for in the workspace. Now `--cli` and `--dsl` resolve to
  the file itself, every symlink followed once at start-up, and with the
  GUI on the exec bridge starts that same file. A program the GUI starts
  (a run, `plan check`, `catalog export`, `blut-dsl`) gets `PATH`,
  `LD_LIBRARY_PATH` and `PYTHONPATH` with their absolute entries only (a
  list with none left is unset). The state dir is canonicalized at
  start-up, so every path a run is handed is absolute.
- **The plan editor's answers are bounded, not only its requests (blut-web
  GUI).** The structural check listed every problem it found: a 240 KB plan
  of 40,000 bad edges got 80,000 diagnostics, a 10.7 MB answer. It followed
  expansion templates as deep as serde parses them, about 41 levels, and
  copied each template's path into every message. The same edges 41
  templates down gave more than 40 MB of canonical text. `apply` read a
  3 MiB buffer that `check` refused. A node's args, the canonical text and
  the view were rendered as pretty JSON with no budget, and indentation
  grows with nesting: a 262 KB plan of deeply nested args gave a 59.8 MB
  answer from `apply` and 29.6 MB from `open`. `blut-dsl`, `plan check` and
  `catalog export` were read to the end under only a timeout, so a script
  printing 64 MiB was read in full and accepted. Now the check lists at most
  1000 problems, then one saying there are more. It follows templates 8
  deep and keeps the path out of messages. A long cycle names its first 20
  nodes. What a node removal takes with it is capped the same way. `apply`
  refuses a buffer over 2 MiB. Plans and node args render through a 2 MiB
  budget: past it, `apply` and `star` answer 413, and `open` and `save` show
  no graph and say why. A tool's stdout and stderr are read through limits,
  and a tool past one is killed: the CLI past 15 MiB of stdout (502),
  `blut-dsl` past 2 MiB (413), and either past 64 MiB of stderr (502), of
  which only the first and last 32 KiB are kept. `blut-dsl` also runs with
  `RLIMIT_AS` at 1 GiB, set through the engine's rlimit containment rung.
- **The plan editor bounds how much runs at once, and keeps a verdict
  whatever the CLI prints on stderr (blut-web GUI).** Any admitted token,
  a viewer's included, could start as many `blut-dsl` and `plan check`
  children as it sent requests, each up to 1 GiB or uncapped, and as many
  in-process plan renderings, each holding an async worker while it ran.
  An `apply` carried as many edits as its 4 MiB body held, and each cost
  time in proportion to the plan (a node removal moves every node after
  it), all before the answer was refused. `plan check` ran with no address-space cap on the client's buffer. A
  CLI that repeated a long refusal on stderr (the real CLI quotes the
  buffer back) was killed at 1 MiB, and its valid verdict thrown away; a
  2 MiB buffer of combining marks gives a verdict of 8,388,506 bytes,
  at the CLI's 8 MiB stdout limit. `apply` still rendered the whole
  canonical text of a buffer to compare it, and tests did not notice the
  bounds of the earlier fix being reverted. Now at most 4 tools and 4
  in-process plan renderings run at once, on the blocking pool; a request
  that finds no free slot is refused (503) before its body is parsed, and
  work keeps its slot until it is done. `apply` takes at most 64 edits (413).
  The CLI runs with `RLIMIT_AS` at 1 GiB like `blut-dsl`, and both with
  `MALLOC_ARENA_MAX=2` and `TOKIO_WORKER_THREADS=2`, so the cap does not
  depend on the core count: the CLI reserved about 2 GiB on 32 cores, 14
  MiB of it resident. A tool's stderr is read up to 64 MiB and its first
  and last 32 KiB kept; the CLI's stdout limit is 15 MiB. New tests fail
  when the size check in `apply`, or the bound on the canonical
  comparison (`is_canonical` and the editor's), is reverted; the latter
  counts allocations.
- **The plan editor parses a request only in a slot, cuts every parse
  message, and keeps the CLI's longest verdict (blut-web GUI).** `apply`,
  `star`, `save` and `check` parsed the request body before taking their
  slot, and `star` read its script too, so a request refused as busy (503)
  had already done the costly part: an edit's args and a script's `args`
  parse to about 60 times their text, and one 4 MiB `apply` peaked at 258
  MiB, eight at once at 2 GiB, all refused. serde quotes a string it did not
  expect whole, escaped as Rust's `Debug` writes it, and every refusal
  carried that message: a 2 MiB buffer of U+007F gave a 14.7 MB `apply`
  refusal and a 16.8 MB `open` answer. The CLI's refusal quotes the buffer
  the same way, up to 7 times its length, not 4 as its 9 MiB stdout limit
  assumed, so a buffer of about 1.35 MB of such text lost its verdict
  (502). `apply` and `star` refused a plan too large to show (413) without
  its structural diagnostics, so the raw view lost a plan's problems after
  the first keystroke. And no test held the work slots for `star`. Now a
  body is read as bytes first, so a slow client holds no slot, and parsed
  only in the slot; a refused request costs about its body. `apply` counts
  its edits and checks the buffer's size before it parses an edit, and
  `star` hands `args` to `blut-dsl` as the text sent. A parse message keeps
  its first and last 512 bytes. The CLI's stdout limit is 15 MiB, 7 times
  the largest buffer and 1 MiB. A 413 from `apply` or `star` lists the
  diagnostics `open` lists. New tests fail when any of these is reverted;
  the one for the slots counts allocations.
- **The GUI cuts every parse message it answers with, parses a run's plan
  only in a slot, and reads request bodies a few at a time within 30 s
  (blut-web GUI).** The verdict `check` answered with carried the CLI's
  refusal whole: 14.7 MB for 2 MiB of U+007F, and the page put about 27
  million characters of it into the DOM. `POST /api/comfy/export` answered
  a body that was not its request with axum's whole message (14.0 MB for a
  2 MB body), and `POST /api/plan/run` with serde's (14.0 MB). Each status
  of a run (`GET /api/plan/runs/{launch}`, any admitted token) parsed the
  launch's plan, up to 2 MiB and about 60 times that as a `serde_json`
  value, with no bound on how many at once, and so did each launch.
  `apply` kept one boxed edit for each element sent before counting them
  (66 MiB for 2 million) and parsed one edit of 4 MiB of nested args (258
  MiB) although no plan it shows could hold it. And editor bodies were
  read before any slot, as many at once as were sent and for as long as
  each client took. Now the verdict's `error`, the export rejection and
  the run request's message keep their first and last 512 bytes
  (`gui::types::bounded`). A run's plan is parsed and judged in one of the
  editor's 4 work slots: a status or launch that finds none free is
  refused (503), and a dry run's answer waits for one. `apply` keeps the
  first 64 edits as text borrowed from the body, counts the rest without
  keeping them, and refuses edits over 2 MiB of JSON together (413) before
  it parses one. `star` refuses `args` over 64 KiB (413), which no command
  line could pass to `blut-dsl`. An editor body is read in one of 8 intake
  slots (503 when none is free) and within 30 s (408). New tests fail when
  any of these is reverted, two of them counting allocations: `star` and
  `apply` with a free slot, and `apply` refused for its limits (413), not
  for an edit it parsed (422). An answer is still held until its client
  reads it, and blut-web caps neither connections nor write time
  (docs/GUI.md §7, Q12).
- **No program blut-web starts with the GUI on finds a program, library,
  module or script in the workspace through a variable blut-web names in
  its environment (blut-web GUI).** Gaps were left in the cut search lists. The dynamic loader
  splits `LD_LIBRARY_PATH` at `;` as well as `:`, and blut-web split it at
  `:` only, so `/abs;lib` passed as one absolute entry and the loader then
  searched the relative `lib` in the workspace (and `/abs;` the workspace
  itself). An absolute entry that led into the workspace
  (`PATH=/srv/ws/bin:…`) was kept. With the GUI on, the exec bridge started
  the CLI with blut-web's environment unchanged and in blut-web's working
  directory, which could be the workspace. And every other variable
  reached a program unchanged: `LD_PRELOAD=lib/x.so` was loaded from the
  workspace into the CLI's shell, `BASH_ENV=lib/env.sh` was sourced from
  it by a bash script, `GCONV_PATH=gconv` loaded `iconv` modules from it,
  and a relative `BLUT_SYSTEMCTL`, `BLUT_TRAIN_PYTHON` or
  `BLUT_USER_RECIPES_DIR` named a file there. Now one
  `blut_web::program::Launcher`, made at start-up, starts every program the
  GUI starts (a run, `plan check`, `catalog export`, `blut-dsl`) and the
  exec bridge's. `LD_LIBRARY_PATH` is split at `:` and `;`, and an entry
  with a `$` token in it is dropped. A search-list entry (`PATH`,
  `PYTHONPATH`, `PYTHONHOME`, `LD_LIBRARY_PATH`, `GCONV_PATH`, `LOCPATH`,
  Perl's, Ruby's and Node's module paths) is kept only when it is absolute
  and leads to a directory that exists outside the workspace, and is passed
  as that canonical path, so a link on the way that later becomes a
  directory in the workspace changes nothing. `LD_PRELOAD` and `LD_AUDIT`
  keep bare names and absolute files outside the workspace, canonical. An
  entry whose canonical path holds a separator of its list, or a `$` the
  loader expands, is dropped and the rest of the list kept: a link to
  `/opt/Vendor Build/lib/libpre.so` in `LD_PRELOAD` would be split at the
  space, and one to `/opt/a:lib` would leave `PATH` unset. A
  variable that names one program, script or directory of code (BLUT's
  programs and trainer scripts, `BASH_ENV`, `VIRTUAL_ENV`, Python's,
  Cargo's, rustup's and Git's code paths, glibc's `GETCONF_DIR` and
  `LD_ORIGIN_PATH`) is made absolute against the directory blut-web was
  started in and must not lead into the workspace at any step, a symlink
  or `..` included, nor through `/proc` or `/dev/fd`, whose links
  (`/proc/self/cwd`) each program resolves for itself: blut-web refuses to start when one of BLUT's own does
  (`BLUT_TRAIN_PYTHON=/srv/ws/venv/bin/python`), as it refuses a `--cli`
  there, and does not pass any other. The home directory and the XDG base
  directories are held to the same rule, and blut-web refuses to start
  when one fails it (see the next entry). A variable that names data or
  configuration (BLUT's stores and policies) is made absolute against that
  directory, which is how blut-web
  itself reads it, even when blut-web was started in the workspace, so a
  run uses the store, queue and tenant quotas blut-web uses. Such a value
  in the workspace is passed and logged, since blut-web reads the same
  file: keep stores and policies out of the workspace. A relative XDG base
  directory and `NLSPATH` are not
  passed, and a command line
  (`BLUT_MODEL_GATE_CMD`, `BLUT_REBUILD_CMD`) reaches only a program that
  runs in the directory blut-web was started in. The exec bridge and the
  editor's tools run there, or in the state dir when blut-web was started
  in the workspace. blut-web logs each entry and variable it drops. A
  variable the launcher does not name is passed as it is. Without the GUI
  the exec bridge is unchanged from 0.4.
- **The GUI's programs find no code under a home directory, BLUT data
  root or code cache in the workspace (blut-web GUI).** The launcher above
  sorted these variables as data, passed them with a note, and passed some
  with no note at all. Yet programs find code under each by name. With
  `HOME=/srv/ws` a run's Python ran a `.pth` from `/srv/ws/.local`, and
  BLUT would run `$HOME/local-llm/.venv/bin/python`, though
  `BLUT_TRAIN_PYTHON` naming that same file was refused.
  `XDG_CONFIG_HOME` and `XDG_DATA_HOME` there gave Git a global
  configuration and BLUT a code store from the workspace. Both were
  passed, while `GIT_CONFIG_GLOBAL` naming the same file was not.
  `BLUT_LLAMACPP_DIR`, whose `build/bin` tools BLUT runs, was passed into
  the workspace with a note, and through `/proc/self/cwd` with none. Now
  `HOME` and the XDG base directories are held to the rule for code: they
  must not lead into the workspace or through `/proc` or `/dev/fd`, and
  blut-web refuses to start when one does. Not passing them would not
  help: a program with no `HOME` takes the user database's home
  directory, which blut-web also checks when `HOME` is unset or empty.
  The following are now code too, so BLUT's own is refused and any other
  is not passed: `BLUT_LLAMACPP_DIR`; BLUT's data root, code store and
  installed cookbooks (`BLUT_TRAIN_DATA_DIR`, `BLUT_CODE_DIR`,
  `BLUT_COOKBOOKS_FILE`); its containment script and the directory it is
  written to (`BLUT_RUN_CONTAINED`, `BLUT_HOME`); the caches PyTorch,
  Triton, CUDA and Numba load compiled code from, and `TMPDIR`, under
  which TorchInductor keeps its by default; Hugging Face's and Torch Hub's remote code; and OpenSSL's
  configuration, providers and engines. `GIT_SSH`, `GIT_ASKPASS` and
  `SSH_ASKPASS` are programs, and `GIT_SSH_COMMAND` is a command line. A
  data path through `/proc/self`, `/proc/thread-self`, `/proc/<pid>` or
  `/dev/fd` is now logged. The guarantee still covers only the variables
  blut-web names, as docs/GUI.md item 8 lists them.
- **A stage in a systemd unit gets no variable of the user manager's that
  its run lacks.** A `systemd-run --user` unit starts from the user
  manager's environment, and `--setenv` only adds to it. So a variable
  blut-web's launcher removed from a GUI run (`TMPDIR`, `HF_HOME` or
  `VIRTUAL_ENV` in the workspace, a `PYTHONPATH` or `LD_PRELOAD` left with
  nothing) reached the trainer's unit with the value the manager had
  imported from the login session, which blut-web never checked. A
  command stage passes only `PATH`, `HOME`, `USER`, `LANG`, `TMPDIR` and
  its `env_pass`, so it got every other variable of the manager's, even a
  `PYTHONPATH` the launcher had cut. Now the engine reads the manager's
  environment (`systemctl --user show-environment`) before it starts a
  unit and unsets (`UnsetEnvironment=`) each variable there that the unit
  is not given, except those systemd sets to describe the unit
  (`INVOCATION_ID`, …). It starts no unit when that environment cannot be
  read. A command stage under systemd now gets what it gets under the
  other backends: a variable it needs from the session (`DISPLAY`,
  `DBUS_SESSION_BUS_ADDRESS`) must be in its `env_pass`.
- **blut-web refuses a workspace that holds, or lies in, a place programs
  find code in by default (blut-web GUI).** The launcher held `HOME` and
  the XDG base directories to the rule for code, but not the places under
  them that programs reach by name while no variable names another. With
  `BLUT_TRAIN_PYTHON` unset, `--workspace ~/local-llm` started, and BLUT
  ran `~/local-llm/.venv/bin/python` from the workspace, though
  `BLUT_TRAIN_PYTHON` naming that file was refused. So did
  `--workspace ~/llama.cpp`, `~/.local/share/blut/train-data` (BLUT's code
  store and `cookbooks.json`), `~/.cache/blut` (where BLUT writes and runs
  `run_contained.sh`), `/tmp` with `TMPDIR` unset (TorchInductor's cache),
  and a workspace one of these is a link into. And a directory of code
  named by a variable (`VIRTUAL_ENV`, `BLUT_LLAMACPP_DIR`,
  `XDG_CONFIG_HOME`) was checked only for leading into the workspace, not
  for containing it. Now the places docs/GUI.md item 8 lists (Python's user
  site, Git's and ssh's configuration, Cargo's, rustup's, Triton's, CUDA's,
  Hugging Face's and Torch Hub's homes, the XDG base directories, and
  BLUT's default interpreter, llama.cpp checkout, managed venv, trainer
  scripts, code store, cookbooks and containment script) must neither lead
  into the workspace nor contain it while the variable that would name
  another is unset, under the home directory a program gets, and blut-web
  refuses to start when one does. So must `/tmp` and its TorchInductor
  caches while `TMPDIR` is not passed. A directory of code named by a
  variable must not contain the workspace either (for BLUT's data root
  and home, Triton's home and `TMPDIR`, the code in them). A workspace in
  the home directory is still the rule. These are the defaults blut-web
  checks, not every place a program finds code.
- **A path that names the workspace under another spelling leads into it
  (blut-web GUI).** The launcher compared each step of a path with the
  workspace's canonical root by name. On a case-insensitive file system
  (macOS's APFS, an ext4 `casefold` directory, vfat, CIFS),
  `BLUT_TRAIN_PYTHON=/Users/u/WS/venv/bin/python` or `HOME=/Users/u/WS`
  for the workspace `/Users/u/ws` matched no step, and was passed. A bind
  mount gave the same. A step is now the workspace when it is the same
  directory, by device and inode on Unix.
- **The plan editor accepts its loopback host names only from this machine
  (blut-web GUI).** On a wildcard bind (`--bind 0.0.0.0:PORT
  --allow-remote-gui`), a client on another machine could send
  `Host: localhost:PORT` over plain HTTP and pass the Host, Origin and
  fetch-metadata checks, so its token, sent in clear text, was all that was
  checked. The guard now reads the connection's peer address, which
  `blut_web::serve` records, and refuses a loopback name from any other
  peer. docs/GUI.md no longer says the Host check refuses all plain HTTP: a
  client that is not a browser can still send the public name to a bind that
  is not loopback, so blut-web warns at start-up in that case. A loopback
  bind behind a TLS proxy on the same machine refuses plain HTTP outright.
- **A ComfyUI import is bounded in memory, and `blut-web comfy run` in what it
  fetches (blut-web GUI).** An import copied a `PrimitiveNode`'s value into
  every input it fed before the 120 KiB prompt limit was checked, and wrote
  the whole prompt out once more to measure it. Each further input costs the
  file about 25 bytes, so a workflow under the 2 MiB file limit could make
  tens of thousands of copies of a value near 1 MiB, tens of GiB, in the web
  server (`POST /api/comfy/import`) or `blut-web comfy import`. The limit
  now holds while the prompt is built (each value is measured, by counting
  and without writing it, before it is copied), and a long class or node id
  is cut short in the problems that name it, which also copied it once per
  problem. `blut-web comfy run` capped each output file at 16 GiB but not
  their number or total, and checked a history answer for repeated names in
  time quadratic in its length, which neither the timeout nor SIGTERM could
  interrupt. One run now fetches at most 10,000 files, refused before the
  first is fetched, and 16 GiB over all of them; a run that fails while
  fetching, at a limit, on an error, at its timeout or when stopped, removes
  what it fetched. `blut-web comfy import` and `export` printed names from
  the file (an input's, an argument's, a field serde did not expect) raw on
  stderr, so a file could write terminal escapes; each control or
  text-direction character is now printed as `\u{..}`.
- **A ComfyUI import takes time in proportion to its files, and nothing from
  a file or a server reaches the terminal raw (blut-web GUI).** An input was
  followed through reroutes once per input, to the length of the node list,
  so a loop of two reroutes feeding many inputs took time quadratic in the
  file; a node saving its widget values by name rebuilt its class's name
  set from the saved `/object_info`, once per node; and reading an
  `/object_info` scanned a class's inputs once per name. Each link is now
  followed once, the names are a set made once per class, and the inputs are
  looked up by hash, in `POST /api/comfy/import` and `blut-web comfy import`
  alike. An API-format prompt over the 120 KiB limit made a message for every
  bad node and input before its size was checked, each message larger than
  the bytes that caused it; it is now measured first and refused for its
  size alone,
  and `export` measures the prompt it is given the same way. The JSON
  `comfy import`, `export` and `object-info` print on stdout held an 8-bit
  CSI or a text-direction override from the file or the server as it was
  (serde_json escapes only the controls below U+0020); each is now a JSON
  escape, and the text parses to the same value. A file name from the server
  in a `comfy run` write error is escaped too.
- **What a ComfyUI server or file says costs a bounded amount to show, and a
  server's file name cannot reorder its text or hide a character (blut-web
  GUI).** A `comfy run`
  refused with HTTP 400 wrote one line per node error, with no cap, and
  escaped the node's whole id again for each line before cutting it, in a
  step neither the timeout nor SIGTERM could interrupt: an answer of a few
  hundred KB could print hundreds of MB and run on past `--timeout`. It now
  lists the first 50 errors and counts the rest, escapes each id and class
  once, and escapes (or writes out, for a JSON value) only the part of any
  server text it keeps. `comfy object-info` pretty-printed the whole answer
  into one string and then made an escaped copy; two spaces of indent per
  level make an answer nested 126 deep about 128 times larger, so the 64 MiB
  the client reads could become GiB of text. It now writes the text as it
  is read, escaping as it goes, after measuring it by writing nowhere, and
  past 256 MiB prints nothing and exits 1; `import` and `export` print their
  JSON without the copy too. (Parsing the answer was its own GiB problem,
  fixed in the entry below.) An import cut a class or node id to 80
  characters before escaping it, so a character that escapes long
  (`\u{e0001}`, nine bytes for four) made each message 766 bytes; it kept a
  message per bad input; and it parsed the file twice, once to tell its
  format, holding both (259 MB for a 2 MiB file that parses to 130 MB), in
  `comfy import` and in the 422 of `POST /api/comfy/import`. A name from the
  file is now cut after it is escaped, by its bytes (80), a refusal, or an
  import's warnings, keeps the first 100 and ends with one that counts the
  rest (the command's "refused, N problems" and the route's message still
  count them all), and the file is parsed once. And a plain name, which a
  server's output file and a prompt's node id must be, now also refuses a
  leading `-`, every character that reorders text (the text-direction
  marks, overrides and isolates) and every invisible character that only
  hides (Unicode's default-ignorable characters, such as the zero-width
  space, the soft hyphen, the tag characters, the fillers and the
  byte-order mark): a server could name an output `invoice\u{202e}fdp.exe`,
  written to disk under that name and shown as `invoiceexe.pdf`, or
  `a\u{e0041}.png` beside `a.png`. The joiners and selectors ordinary text
  needs stay allowed, since ComfyUI names an output after the prefix a
  person typed: the zero-width non-joiner and joiner (Persian and Indic
  spelling, emoji sequences such as the astronaut), the variation
  selectors, the Mongolian selectors and vowel separator, and the
  combining grapheme joiner. A plain name can still look like another
  (letters of two scripts, or a joiner where it changes nothing); the
  entries "A ComfyUI import or export renders through a budget" and "A
  ComfyUI output name's ends are judged by what shows of them", at the top
  of this section, narrow that.
- **A ComfyUI server's answer costs `comfy run` and `object-info` its bytes,
  not a hundred times them (blut-web GUI).** The client parsed every answer
  of up to 64 MiB into a `serde_json::Value`, which for many small values
  (`{"":0}`, 7 bytes of text, is some 640 as a `Value`) holds about a
  hundred times the answer, in a parse the timeout could not interrupt:
  for 4 MiB answers `object-info` held 417 MB at once, `comfy run` 802 MB,
  and a run stopped at its timeout 829 MB (the history poll, the queue read
  to stop the prompt and the answer to `/interrupt` each parsed again), for
  a `comfy.prompt` stage that declares 256 MiB; the 64 MiB limit allowed
  GiB. Now no answer is parsed into a value: each is read once, as it is
  parsed, keeping only what the client uses (the prompt id and the first 50
  node errors, the prompt's status and its output files, checked as they
  are read, whether it is queued), and `object-info` writes the definitions
  out as it reads them, in the server's order. Each request reads at most
  its own limit: 8 MiB for `POST /prompt`, 16 MiB for the history, 64 MiB
  for the queue and `/object_info`. The answers to `POST /interrupt` and to
  deleting from the queue are not read at all. The same answers now hold
  5.1 to 5.4 MB (`tests/gui_comfy_memory.rs`, debug build, counting
  allocations).
- **The sidecars, SLA breaches and every dispatch off the box obey the launch
  custody (docs/EXPORT_BOUNDARY.md, "Launch custody").** hpo and k8s
  launches wrote no custody marker, and notify, track and metrics read a
  missing one as Internal, for every job launched before the cutover too, so
  a study or run that read clinical data had its status lines posted,
  mirrored and scraped; they now read both job markers by one rule
  (`blut_types::trust::JobCustody::of_markers`), under which a missing
  custody marker and an empty tenant marker are Restricted, every path that
  mints a job writes both (`jobs::write_launch_markers`), and `blut lineage
  reindex` judges each older job as an export of its job and writes its
  marker. An SLA breach took its class from the run's tenant only; `sla
  check` now evaluates first and asks the boundary about each job in breach,
  once, and notify adds the job's markers. p2p, cloud and SSH placement
  checked only the tenant, slurm and ray only the tenant and argument
  markers, k8s nothing, and `connector_store` put a job's bytes unchecked,
  with no custody at all for a library caller; each now obeys the launch
  custody (`ExecCtx::with_custody`, `export::require_placeable`,
  `StageContext::may_leave_box`), a run no launcher judged is judged by the
  boundary when first asked, a host running another's node refuses a
  restricted one and records its markers, and a resume records the stricter
  custody it runs under.
- **The export boundary reads every way an argument names a path, and every
  job-minting launch records its custody (docs/EXPORT_BOUNDARY.md, reading
  the arguments).** A run or launch that read a clinical record was judged
  clean when its arguments wrote the path with a space or delimiter in it
  (`/srv/EEG Exports/Patient 001/rec.edf`, `--data=… --epochs 3`), as
  `file://…`, `-i/…`, `@/…`, `//…`, `~/…`, `~` or a relative path or
  folder (`site/ward`, `.`, `..`, a bare folder name), or named it through
  a `dataset://` or `model://` handle at a web launch; each is now a read,
  a relative one resolved against the launch folder (`provenance.json`
  records `cwd` and `home`; a web launch, the folder its CLI runs in), a
  command node's `cwd`, and, of two or more components, the records that
  hold it wherever they are (a stage runs in its own folder). The argument
  marker rule is the registry's (`args_marked`), and pinning and resolving
  a `dataset://` binding obey it too: `clinical`, keys in any case, a
  restricted, unparseable or `null` `tenant`, `null` markers and a class
  that is not a word mark, while a `classification` that is not a word (an
  ML setting) does not; a binding pinned with its clinical bit clear no
  longer resolves off the node when its source is restricted now. Every
  launch (`plan run`, GUI runs, `hpo` over its search space, `k8s`)
  records its custody over every argument it gives a stage, and
  `launch-args.json` with what it judged, which an export reads as the
  run's arguments; a Restricted custody withholds the run (J3). The reads
  and file lists an older scan recorded are no longer trusted: such a run
  is scanned again from its job directory and such a file list is unknown
  (D2) until `blut lineage reindex` records them again (run it after
  upgrading; the list of an artifact whose job directory is gone stays
  unknown, docs/EXPORT_BOUNDARY.md, "Not yet covered"). A legacy run with no recorded arguments and no directory is
  no longer clean (J4); the scan bound counts distinct reads; a stage file
  list with a FIFO or an outside link is unknown rather than short.
- **The web's experiment views and the GUI's runs pass the export boundary
  (blut-web, docs/EXPORT_BOUNDARY.md).** The board showed a trial whose job
  the boundary withholds (its phase, holds, host, times, outcome, score,
  scorecard and tracker links) and counted it in its arm's state and the
  budget; the verdict history and the board showed verdicts against a
  withheld champion; and the scorecard diff showed a withheld side's
  scorecard and scores. The views now have export forms
  (`blut::exp::view::*_export`) that leave such trials, scorecards and
  verdicts out before anything is drawn, and also a scorecard whose eval
  job the boundary withholds, a verdict that names a withheld trial's seed,
  and a preflight whose job it withholds (with the refusal drawn from it);
  a trial is judged by its own revision's jobs; `exp card` leaves out the
  scorecards and verdicts drawn from a job the boundary withholds too.
  `POST /api/plan/run` now judges
  the whole PlanSpec, expansion templates included, and refuses (403) one
  that reads restricted data, as `POST /api/jobs` does; `GET
  /api/plan/runs/{launch}` and a dry run's answer withhold a launch whose
  plan or job the boundary withholds (404), scrub the log, and show no line
  before the job is named (the editor keeps asking while the stores refuse,
  503). Both routes are export surfaces driven by the matrix, and a web
  route classified as reading no tenant data now fails a test if its code,
  or any function it reaches, reaches a store.

## [0.4.0-alpha.1] — 2026-12-21

Champion-vs-challenger experiments (docs/EXPERIMENTS.md,
docs/FIRST_EXPERIMENT.md), host scheduling (docs/HOST_SCHEDULING.md),
participation and clusters (docs/PARTICIPATION.md), and a command line rebuilt
to one standard (docs/CLI_STANDARD.md, docs/CLI.md). Every command and flag
below is in `blut --help`; only the internal `node-exec`, `queue tick`,
`queue install-tick` and `queue prune-jobs` stay hidden. Copied from the
`Changelog:` blocks of the pull requests merged since 0.3.0-alpha.2 (#177 to
#309; #308 and #309 were recorded late). Entries name commands as they are spelled in 0.4; the table under
Breaking maps the old spellings.

### Breaking
- **Renamed commands are refused, not aliased** (#303). Each old spelling
  exits 2 with `blut: error:` naming the new one. The hidden aliases that
  #265, #271 and #272 added earlier in this cycle are gone too.

  | Old | New |
  |---|---|
  | `blut log` | `blut logs` |
  | `blut unpause` | `blut resume` |
  | `blut runs`, `blut runs compare`, `blut exp compare` | `blut compare --by recipe` |
  | `blut runs diff` | `blut compare <jobA> <jobB>` |
  | `blut lineage diff` | `blut compare --by lineage` |
  | `blut runs resolve`, `blut exp resolve` | `blut lineage resolve` |
  | `blut ledger` | `blut exp ledger` |
  | `blut ledger promote` | `blut exp ledger mark-canonical` |
  | `blut registry` | `blut catalog` |
  | `blut errors`, `blut errors show` | `blut results --errors` |
  | `blut errors list` | `blut catalog errors` |
  | `blut checks` | `blut results --checks` |
  | `blut connectors` | `blut catalog connectors` |
  | `blut partition` | `blut recipe partition` |
  | `blut footprint` | `blut queue footprint` |
  | `blut policy` | `blut schedule policy` |
  | `blut sensor` | `blut schedule sensor` |
  | `blut sensord` | `blut schedule daemon` |
  | `blut sla` | `blut schedule sla` |
  | `blut catalog rebuild\|search\|show\|tag` | `blut dataset catalog rebuild\|search\|show\|tag` |
  | `blut data` | `blut dataset ingest` |
  | `blut join`, `blut leave` | `blut cluster join`, `blut cluster leave` |

- **JSON shapes** (#274, #305). Every `--json` output is one object with
  `"schema": "blut.<noun>/v<major>"`. `blut jobs --json` is
  `{"schema": "blut.jobs/v1", "jobs": [...]}`. Lists that were bare arrays
  are objects with the list under a key: `cookbook list` (`cookbooks`),
  `recipe list` (`recipes`), `exp ledger list` (`runs`), `catalog connectors`
  (`connectors`), `dataset catalog search` (`hits`), `schedule sensor list`
  (`sensors`), `schedule sla check` and `results --checks` (`breaches`),
  `artifact ls` (`artifacts`), `lineage show` (`nodes`), `lineage trace`
  (`steps`), `p2p peers list` (`peers`), `queue pools` (`pools`),
  `queue hosts` (`hosts`), `catalog errors` (`domains`), `exp arm list`
  (`arms`). `hpo best --json` is `blut.hpo-best/v1` with the overlay under
  `overlay`; `queue footprint list --json` is `{path, footprints}`;
  `catalog export --json` wraps the catalog under `blut.catalog/v1`.
- **Exit codes** (#298): one table, printed in `blut --help` (0 ok, 1 failed,
  2 usage or refusal, 3 not ready, 75 retry later, 127 a needed program is
  missing, 130 interrupted). `--json` on a command without JSON output exits 2
  instead of being a parse error; a missing companion program exits 127.
- **Default locations** (#301): BLUT's files live under XDG `blut/`
  directories (`~/.local/share/blut`, `~/.config/blut`, `~/.local/state/blut`,
  `~/.cache/blut`). Pre-0.4 locations (`~/.local/share/lamu/train-*`,
  `~/.config/lamu/train-policy.toml`, `~/.blut/*`) stay in use until they are
  moved; `blut doctor` (`stores.legacy`) prints the commands that move them.
- **Admission defaults** (#281): `broker.toml` cpu and ram admission are off;
  a node's declared `cpu=`/`ram=` no longer waits on host capacity, and
  `[queue.class.<class>] cpu_quota_from_needs` defaults to `false`. GPU
  devices and pools are still gated. For the 0.3 behaviour set
  `[queue.admission] cpu = true` and `ram = true`, and
  `cpu_quota_from_needs = true` in each class table.
- **Presence holds only the GPU** (#282): `presence.cpu` and `presence.ram`
  holds are no longer written, and per-class presence sub-caps take only
  `gpu`. Participation caps (below) limit CPU, memory and IO instead.
- **No LamQuant defaults in the engine** (#272, #303): `blut results` and
  `blut hpo run` no longer default to `val_r` (they use `--metric`, else the
  cookbook's primary metric, else fail); `blut results` drops `per_band_prd`
  and lists `final_metrics`; `blut exp ledger compare` requires `--metric`;
  `blut exp ledger verify` takes `--citations FILE [--project P]` instead of
  reading TRUTH_LEDGER.
- **Command cache keys** (#294): a command node's key holds its `cwd`
  relative to the git repository root, so entries from before miss once.
- **Library API** (pre-release, recorded in `scripts/semver_exemptions.tsv`):
  `run_ledger::Record`, `LedgerRead` and `registry_args::ResolvedHandles` are
  `#[non_exhaustive]` (#181); `ExecutionRequest` and `p2p::TaskManifest` gain
  `queue_class`, and `MeshFrame` gains `AdvertRequest` and `Advert` (#297);
  `paths::blut_home`, `paths::stranded_stores`, `paths::warn_stranded_stores`
  and `paths::StrandedStore` are gone: `paths::store_default`/`store_path`
  and `paths::migration_plan`/`migrate` replace them (#301);
  the other exempted changes are listed per work package in that file.
- The Python SDK's `Run.submit()` needs a 0.4 `blut` (#274).

### Added: experiments
- **Foundation** (#181): `blut_types::experiment`, `blut_types::cookbook`,
  `blut::exp`, `blut::cookbooks`, `framework::track`,
  `framework::{lru_prune_protected, PruneReport}`,
  `Cookbook::{eval_suites, metric_defs, experiment_hints}`,
  `LineageDb::{open_read_only_at, metric_series_node}`,
  `framework::lineage::fold_metrics_at`, `model_registry::open_read_only`,
  `SnapshotOptions::without_history_ingest`, `ExecCtx::with_run_env`,
  `StageContext::track`; docs/SCORECARD.md, the scorecard block and items file
  of eval reports.
- **`blut-stats` 0.4.0-alpha.1** (#189): the comparison engine behind verdicts.
  `evaluate` compares an arm with the champion (paired sign-flip test per item
  or cluster for a checkpoint, seed permutation test for a config, Holm over
  targets, guardrails, looks and generated families, bootstrap intervals, the
  items or seeds that would settle it); `ItemTable::parse_jsonl` reads a
  `blut.items/v1` file; `seed_permutation` is the seed test alone. Algorithm
  `blut.exp.stats/v1`; transcendental functions come from `libm`, so a verdict
  has the same bits on Linux, Windows and wasm32.
- **Strict arm overlay** (#185): `config::overlay` (`apply_arm`,
  `apply_overrides`, `merge_tables`, `Applied`, `Touched`, `OverlayError`,
  `OverlayErrorKind`): unknown paths, missing tables, `+k=v` on an existing key
  and `~k` on a missing one are errors; values are typed by the recipe's
  schema. `recipes::recipe::{schema_path_status, validate_args_deep,
  PathStatus, ArgType, ArgKind}` look up and validate arguments at every depth.
- **Experiment and arm files** (#195): `exp::spec` reads `experiment.toml` and
  arm files strictly, checks the experiment, finds spec directories and hashes
  the suite and policy. `blut exp init` writes and checks `experiment.toml` for
  a recipe, a script or a command and declares the experiment in
  `exp-ledger.jsonl` without claiming the model name.
- **Champion and arm aliases** (#190): reserved aliases, model-name claims,
  checkpoint origins and champion moves in `model_registry`
  (`promote_champion`, `rollback_champion`, `current_champion`, …);
  `exp::aliases`; `model-path://<name>@<alias>` in recipe arguments, the
  directory of the pointed checkpoint on this host.
- **Views** (#198): `blut_types::experiment::view` (`ExpList`, `ExpBoard`,
  `CurveSet`, `ScorecardDiff`, `VerdictHistory`, schemas `blut.exp-*/v1`),
  `exp::view::{list, board, curves, scorecard_diff, verdicts}` (one read-only
  reader of the experiment ledger, host queue, lineage index and model
  registry), `exp::render`, and `blut exp board|list|curves [--json]`.
- **Scorecards and verdicts** (#204): `exp::scorecard` (an eval job to a
  scorecard, first measurement per checkpoint, suite and comparability map),
  `exp::items_store`, `exp::verdict` (looks counted per config, champion and
  suite), `EvalReport::{new, scorecard_block}`, and `blut exp verdict|score`.
- **Trainer wire lines, CONTRACT.md revision 1.2** (#211): `BLUT_STATUS`,
  `BLUT_PARAMS`, `BLUT_SUMMARY`, `BLUT_IDENTITY` and `BLUT_ERROR` lines;
  non-finite values as the strings "nan", "inf" and "-inf"; the environment of
  a run (`BLUT_RUN_UID`, `BLUT_JOB_ID`, `BLUT_NODE_IDX`, `BLUT_STAGE_NAME`,
  `BLUT_RUN_DIR`, `BLUT_TRACK`, …) and of a node or script (`BLUT_OUT_DIR`,
  `BLUT_SEED`, `BLUT_SMOKE`). `blut_types::track` (`classify_line` and the
  track records), `scripts/contract_lint.py --stream`, fuzz target
  `fuzz_classify_line`.
- **Run-ledger records from the engine** (#212): `RunStarted` and `RunEnded`
  for `recipe run`, `plan run`, `hpo run`, train-role trial jobs and a
  `plan resume` of one (`<job>~a<n>`). Eval jobs, preflights, bare `blut run`
  and `recipe declare --run` write none. `--intent smoke|probe|campaign`
  on `recipe run` and `plan run`; `<job>/trial.json` and `<job>/run_attempt`.
- **Trial launches** (#214): `--wait unlimited` on `blut plan run` and
  `blut run`; every launch sets `BLUT_RUN_UID`, `BLUT_JOB_ID` and
  `BLUT_JOB_DIR`; `exp::unit::spawn_driver` runs a trial's driver as a
  transient systemd user unit in its class's slice.
- **Champion operations** (#217): `blut exp use|promote|reject|rollback|
  reconcile|card` and `blut exp champion show`. `@champion` moves by the
  experiment's promotion policy (`auto` or `approve`), by approval or override,
  by bootstrap, repin or rollback, each move recorded once in the experiment
  ledger. `blut cache prune` keeps the checkpoints of champions, rollback
  targets and open arms' first seeds, and the code snapshots they need.
- **Trial plans** (#219): `exp::trial` builds a trial's train and eval plans
  deterministically (seed and run name `<arm>-s<seed>-<uid8>` injected last,
  needs and hard timeout on the model node only); `blut exp trial plan`.
- **GPU budgets** (#223): `exp::budget` (projection, accounting, reservation
  under the ledger lock, per-node ceilings, script default timeouts, the USD
  check, `gpu_ms_of_job`) and `cost::projected_micros`.
- **Early stopping** (#232): `exp::stop::ChampionStop` stops a challenger that
  is behind the champion's curve by the margin, percentile or ASHA rule;
  `ReferenceCurve` comes from the lineage store, and `disabled_reason` says why
  early stopping is off for a trial.
- **Arms** (#239): `blut exp arm new|list|show|diff|check|kill|park|revive|rebase`.
  `arm new` runs the full check (strict overlay, validation, a compile dry run,
  identity by config fingerprint) and writes `arms/<arm>.toml`; `arm check`
  exits 0, 1 (preflight failed) or 2 (refused). `exp::{arms, parent, diff}`.
- **The built-in tracker's store** (#242): `BLUT_METRIC`, control,
  `BLUT_PARAMS`, `BLUT_SUMMARY` and `BLUT_IDENTITY` lines of command and node
  stages go losslessly to `<job>/track/{metrics,params}.jsonl`
  (`BLUT_TRACK_MAX_MB`, default 2048, caps them with one gap line). Each node's
  processes get `BLUT_TRACK=1`, `BLUT_NODE_IDX`, `BLUT_STAGE_NAME` and
  `BLUT_RUN_DIR`; runs record one engine params record per node; a tqdm bar on
  a command's output gives progress steps; lineage.db gains additive `params`
  and `node_stages` tables; `RunEnded.metrics` holds the trainer's finite
  `BLUT_SUMMARY` values.
- **Scripts as targets and arms** (#247): `exp init --script` and
  `exp arm new --script` read the script without running it and write its
  declaration. An arm freezes its code and pins its environment and data; a
  default edited in the arm's script is what the arm trains, and `[set]` wins.
- **Diagnosis** (#248): `blut exp watch <exp> [<arm>...]`, one line per live
  trial with findings, fixes and the verdict's headline;
  `exp::diagnose::{progress, measured, findings, findings_with, Watch}`. The GPU
  sampler's `gpu_gauge` events carry `run_mem_mib`.
- **Scoring from user code** (#249): `[suite] score = "file.py:function"`
  scores any checkpoint with a function in your project; the arm's own
  `load_model` rebuilds the model.
- **Preflight** (#258): `blut exp arm new` and `blut exp arm check` check a
  script arm's snapshot without running it, then run a capped smoke run of the
  trial's train and scoring jobs, measure VRAM, RAM and step time and estimate
  the full run. Scores are checked, never stored.
- **Sweeps** (#255): `blut exp arm sweep` and `blut exp arm import` make arms
  from HPO samplers (grid, random, tpe, gp, mvtpe) or Hydra axes, capped by
  `[arms].max_generated`, skipping duplicate and killed configs;
  `SearchSpace::dim_paths`.
- **The trial driver** (#260): `blut exp trial run` trains, scores each
  subject, records verdicts, applies the promotion policy and resumes by phase
  after a crash; `queue recover` relaunches a trial's driver instead of
  resuming its job. `exp::driver::{Promoter, HostPromoter, run_trial_with}` is
  the promotion policy's seam for tests (#268).
- **Submit** (#262): `blut exp submit|approve|cancel|pause|unpause|resume` and
  `blut exp champion set|rescore|replicate`; `exp::submit`.
- **`blut exp try FILE`** (#264): make an arm from a script and submit it in
  one command.
- **`blut model list` and `blut model show`**, and `--json` on
  `blut model resolve|history` (#256).
- **Notifications** (#228): `blut-notify` rules with `source = "ledger"` tail
  `exp-ledger.jsonl` and route verdicts and champion moves (presets
  `exp-verdict`, `champion-moved`, `awaiting-approval`; at-least-once
  delivery). Rules take `also = [{ field, equals }, …]`. A ledger line's tenant
  is its own; a missing or unparseable one is restricted and stays on the box.
- **Sidecar views** (preview): an Experiments view in `blut tui` (`E`, #205)
  and read-only experiment pages in `blut-web` (`GET /api/exp…`, `/exp`, #206).

### Added: cookbooks, snapshots and nodes
- **Cookbook format v0.1** (#237): `blut-cookbook.toml`, as a library
  (`cookbooks::{manifest, argv, schema}`); docs/COOKBOOK_FORMAT.md.
- **`blut cookbook add|update|remove|list|show|check|run`** (#252): install
  cookbooks as pinned copies, run their nodes and recipes in plans, and check
  that a cookbook works without BLUT. `blut catalog export` lists installed
  nodes with `source`, `inputs` and `outputs`.
- **Snapshots** (#226): a project's files are copied by content without running
  anything from the folder, Python environments are listed with `python -I`
  and checked again before a trial, and data files are pinned by digest. A
  script reader parses argparse arguments, path defaults, download calls and
  the import closure with `ast`, without importing it.
- **Node stages** (#245): `node` and `node_gpu` run one node of a cookbook or a
  script from its pinned arguments in a fresh copy of its code snapshot;
  `node.output`; `node_to_eval_report`; the recipe `node`; a Python node's
  smoke run lists the files it read (`BLUT_OPENS`).
- **Artifact-kind check** (#250): `Cookbook::graph_inputs()` and
  `Catalog::check_kinds()`: every consumed kind must have a producer, be a
  graph input or be structural; findings suggest a spelling.
  `blut catalog check [--json]` runs validation and the kind check for a
  cookbook's own CI. `PlanError::KindBreakSuggestion`.
- **Examples** (#264): `examples/cookbooks/tinyclf` (Python) and
  `examples/cookbooks/spikes` (Rust), both usable without BLUT;
  `examples/script-arm` and docs/FIRST_EXPERIMENT.md.
- `Cookbook::primary_metric` and `Catalog::{primary_metric, metric_maximizes}`
  (#272).

### Added: host scheduling
- **Foundation** (#183): launch flags `--priority`, `--project`, `--supersede`
  (`--supersede-ref`, `--generation`), `--freezable`, `--after` and `--retain`,
  recorded in `launch.json`; `broker.toml` keys `[queue.class.<class>]`,
  `[queue] policy`, `backfill`, `unknown_estimate`, `reserve_depth`,
  `[queue.max_wait]`, `[queue.weights]`, `[queue.hybrid]`,
  `[queue.fair_share]`, `[queue.default_needs]`, `[queue.supersede]`,
  `[presence]` and `[protect]`; `blut_types::{sched, trace}`;
  `HoldKind::{Presence, Dependency}`; `blut::cancel_origin`; `PauseOrigin`.
- **Per-class unit properties** (#184): `CPUWeight` (or idle), `IOWeight`,
  `OOMScoreAdjust`, `OOMPolicy`, `MemoryMax`, `MemoryHigh` and `MemorySwapMax`
  from `[queue.class.<class>]` on BLUT's own units;
  `cpu_quota_from_needs = false` and `mem_high_from_needs = true`;
  `containment::CapSpec::{cpu_idle, oom_score_adjust, oom_policy}`.
- **`blut host show [--json]`** (#186), a read-only slice, decider and
  inert-control report (`blut.host/v1`), and **`blut host setup`** (#221): a
  dry-run plan of user-manager drop-ins for `[protect]`, `--apply`/`--undo`
  with typed consent, drift in `host show`.
- **Readings** (#187): rule metrics `psi`, `session_idle_secs`,
  `session_locked_secs` and `remote_sessions` read the host; a rule's pools
  selector and needs filter; `blut queue rules --pool NAME`; a host-wide
  readings cache; `$BLUT_RULES_POLL_MS`; example command metrics in
  `contrib/metrics`.
- **Presence** (#188, #225): `[presence]` present/away admission profiles,
  `blut host presence`, presence ticks and opt-in freezing (`--freezable`,
  batch, session CPU pressure) and thawing, `blut queue tick|install-tick`.
- **Estimates on tickets** (#196): every host-queue ticket and lease records
  its node's frozen duration estimate and remaining critical path
  (`jobs[].nodes[].cp_ms` in `blut queue status --json`).
- **Queue policies**: `wspt` and `critical_path` (#197), `pack` (#209) and
  `hybrid` (#229), set by `[queue] policy`; integer keys only.
- **Fair share between projects** per class, `[queue.fair_share]`, off by
  default (#208).
- **EASY backfill**, `[queue] backfill = "easy"`; conservative stays the
  default (#210).
- **`--after JOB`** dependency holds (#215) and **supersede**,
  `[queue.supersede] off|report|enforce`, per workflow and ref (#216).
- **Nested launches** inside an admitted node take pool slots only (#199), and
  `blut pause`/`resume` reach a job's nested launches one level down (#222).
- **`blut queue prune-jobs`** for jobs launched with `--retain` (#201), with
  `contrib/systemd/blut-prune-jobs.{service,timer}`.
- **`blut run --env-pass NAME`, `--env-pass-prefix P`, `--attach`, `--label`,
  `--log-max-bytes N`** (#192); command nodes write `usage.json`
  (`peak_ram_bytes`, `oom_kills`, `exit_code`, `wall_ms`);
  `ContainedChild::{pump_stdout, pump_stderr_to}`; `CommandSpec::log_max_bytes`.
- **Queue traces and the simulator**: `blut queue simulate|trace export`
  (#227), with per-policy acceptance gates in `tests/queue_policy_sim.rs`
  (#241).
- **`blut-gha`** (#218, #220): the GitHub Actions sidecar. Shadow mode decides
  just-in-time runner tickets and starts nothing; live mode files each ticket
  as a `blut run` driver in `ci.slice`. GitHub App credentials only
  (`BLUT_GHA_APP_ID`, `BLUT_GHA_APP_KEY_B64` through `secrets run`);
  `contrib/systemd/blut-gha-poll.{service,timer}`, `contrib/gha.toml.example`.
- **Wrapper templates** over `blut run` (#224):
  `contrib/wrappers/{heavy,oneoff,priority-build,interlock.sh,ciq}` and
  `contrib/broker.toml.example`.

### Added: tracking and the SDK
- **`blut track`** (the `blut-track` sidecar, not published): mirrors runs to
  MLflow over REST (#251) and to W&B and Trackio through a built-in Python
  bridge (#254). `run [--once]`, `sync`, `status [--json]`, `doctor`;
  configured in `track.toml`. Runs of clinical, restricted or unparseable
  tenants never reach a non-loopback tracker. `blut exp link` records a
  tracker link. docs/TRACKING.md.
- **`blut_sdk.track`** (#253): a wandb-style tracking API with no dependencies
  that prints CONTRACT.md 1.2 lines under BLUT and writes the same track
  records standalone; `import blut_sdk.track as wandb` works for common
  scripts. The parity gate checks its golden stream.
- **`blut_sdk.Experiment`** (#263): drives `blut exp` from Python (`arm_new`,
  `submit`, `board`, `wait`, `verdict`, `use`), with `NotComparable`,
  `SubmitRefused` and `WaitTimeout`. `tests/goldens/exp_submit_report_v1.json`
  pins `blut exp submit --json`.

### Added: CLI and library
- **One command-line standard** (#298, #300, #303, #305, #306,
  docs/CLI_STANDARD.md): shared flags `--json`, `-y/--yes`, `-q/--quiet`,
  `-v/--verbose` and `--color` (honouring `NO_COLOR` and `CLICOLOR_FORCE`);
  errors as `blut: error: …` with `hint:` lines, and a `blut.error/v1` object
  on stdout under `--json`, parse errors included; top-level help grouped by
  task (Daily, Work, Results, Queue, Triggers, Setup) with the exit table;
  every leaf command's help ends with examples; docs/CLI.md has a command
  reference generated from the command tree and held to it by a test.
- **`blut status`** (`blut.status/v1`): the queue, presence, this node, the
  cluster and running jobs on one screen. **`blut init`** (`blut.init/v1`):
  first run on a machine; writes a commented `broker.toml` if there is none,
  calibrates the node, and prints the `blut host setup` plan. It asks at a
  terminal, `--yes` applies, and running it again changes nothing (#303).
- **`blut doctor [--json]`** (read-only install checks, each with the command
  that fixes it), **`blut config path|show`**, **`blut completions <shell>`**
  and **`blut man <dir>`** (#300).
- `--json` with a `blut.<verb>-result/v1` object on `cancel`, `pause`,
  `resume`, `plan resume|publish|promote|rollback`,
  `model register|promote|rollback`, `dataset ingest add|rm|show`,
  `dataset pin`, `dataset catalog rebuild|tag`, `cache prune`,
  `queue footprint forget`, `queue gc`, `queue install-recovery`,
  `schedule install|uninstall`, `schedule policy enable|disable`,
  `recipe partition define|backfill`, `cookbook add|update|remove`,
  `lineage reindex`, `exp ledger mark-canonical|gc|verify`,
  `exp approve|cancel|pause|unpause|resume`,
  `exp champion set|rescore|replicate`, `host presence set|clear`,
  `cluster leave`, `hpo run`, `study run`, `update`,
  `p2p keys generate|show`; `blut logs --json` lines carry
  `blut.log-line/v1` or `blut.progress/v1` (#305).
- **One `--json` envelope** (#274), `{"schema": "blut.<noun>/v1", ...}`
  (API.md), on `recipe show`, `plan inspect`, `plan history`, `recipe partition list`,
  `schedule list`, `dataset ingest list`, `cache show`, `schedule policy show`,
  `cookbook show` and `study report`. On `blut run`, `recipe run`,
  `recipe declare --run`, `plan run` and `cookbook run` the last line of stdout
  is `blut.run-result/v1` (`job_id`, `state`, `error`).
  `blut jobs --id <ID>` (with `--json`, `blut.job/v1`).
- Global **`-v/--verbose`** for BLUT's debug notices; `blut logs --stage STAGE`,
  `--follow`/`-f` and `--json` lines for stage output (#275).
- `blut compare <jobA> <jobB> [--all] [--json]`: launch provenance, outcomes,
  final metrics with deltas and GPU saturation (#272); docs/CLI.md says which
  comparison and search command to use.
- `experiment_registry::{RUN_SCHEME, LEGACY_RUN_SCHEME, run_uri,
  parse_run_uri, is_run_uri}` (#265);
  `blut::paths::{ENV_RENAMES, legacy_env_name, env_source, env_source_in,
  env_var, env_var_os}` (#273).
- **`blut::prelude`**: `use blut::prelude::*;` imports the preview surface API.md
  lists (traits, plan and executor types, errors, `register_recipe!`, and
  `cli` for `cli::run`). Every item stays at its own path.
- **docs/GETTING_STARTED.md** (a script to `blut run`, a recipe and a first
  experiment, and how to get a `blut` binary from `examples/blut_cli`) and
  **docs/GLOSSARY.md** (one definition per concept, and how tenant and class
  relate).

### Added: participation and clusters
- **Participation caps** (#282): `[presence.profiles.present|away]` take
  `cpu = "40%"`, `"10-40%"` or a number of CPUs, `ram`, `io` and
  `gpu = true|false|N`. The presence tick applies them live to BLUT's slice
  (`[presence] slice`, or the common parent of the capped classes'
  `[queue.slices]`) with `systemctl --user set-property --runtime`: CPUQuota,
  a best-effort CPUWeight floor, IOWeight, and MemoryHigh, then MemoryMax once
  usage fits. Batch work is frozen meanwhile, so a switch never OOM-kills.
  `participation.json`, the `presence_caps` event, and a participation section
  in `blut host show`.
- **GPU release by checkpoint-and-exit** (#283): a command node with
  `preemptible = true` (it needs `checkpoint = true`) gives its GPU back when
  the profile in force takes it. BLUT sends SIGTERM, waits
  `[presence] preempt_grace_secs` (default 120), requeues the node, and it
  resumes from its checkpoint slot. A GPU node that is not preemptible is
  refused where a profile switch could take its GPU. `presence_preempt` event,
  `Stage::preemptible`, `TicketMeta.preemptible`.
- **Interactive triggers** (#287): `[[presence.triggers]]` with
  `source = "gamemode" | "fullscreen" | "process" | "gpu_foreign"` select a
  named profile `[presence.profiles.<name>]`, which reverts when the trigger
  ends (`linger_secs`); an override wins. A profile can cap, take the GPU or
  `freeze_batch`. Rule metrics `gamemode_clients`, `fullscreen_window`,
  `process_count`, `gpu_foreign_mib`; test seams `$BLUT_BUSCTL`,
  `$BLUT_XPROP`, `$BLUT_PROC_ROOT`; `presence_trigger` event.
- **Per-node estimates** (#284): run history records the node it ran on
  (`node.json`); `blut node calibrate` measures relative CPU speed,
  `blut node show` prints identity and speed, and
  `blut queue estimate --node local|ID` estimates from that node's runs, else
  every node's scaled by speed.
- **Clusters** (#286, #288, #289): `blut cluster join ADDR@PUBKEY` joins a
  cluster over the p2p mesh in one command (identity, seed trust, calibration,
  membership; it prints the worker command and a user unit and installs
  nothing; `--run` starts the worker). `blut p2p node --cluster` serves it,
  `blut cluster leave` undoes it, `blut cluster status` lists every node with
  its profile, speed and load. Mesh-dispatched stages go to the peer that
  should finish first (run history or calibrated speed, profile headroom,
  load, input locality), never to a peer whose profile caps BLUT below the
  stage's needs; `launch = "auto"` over SSH hosts uses the same estimate.
  `blut queue estimate --place WORKLOAD` (`blut.place/v1`) shows where a job
  would go and why.
- `blut node` view in the TUI, and `blut status` (below) show the profile in
  force, its caps and the cluster.
- `blut run --shared-cache`, as `blut plan run --shared-cache` (#294).
- Presence: `[presence] remote_idle_secs` and the metric
  `remote_session_idle_secs` (#295).

### Changed
- Version 0.4.0-alpha.1 for blut, blut-types, blut-notify, blut-dsl, blut-tui
  and blut-operator (#181).
- `run_ledger::Record`, `LedgerRead` and `registry_args::ResolvedHandles` are
  `#[non_exhaustive]`. `Record::RunStarted` gains optional `arm`, `trial`,
  `parent_run_uid`, `attempt`, `datasets`, `code_identity`, `host` and
  `track`; build one with `Record::run_started`. `LedgerRead.unknown` counts
  lines of a kind a later version wrote; they no longer block `exp ledger mark-canonical`
  and `exp ledger gc` (#181).
- `hpo::pareto::Direction` is `blut_types::experiment::Direction`, re-exported
  at the old paths. `CardContent` gains an optional `experiment` section;
  `ModelCard` gains `pointers`, outside `card_hash` (#181).
- A command node may set `checkpoint = true` to get `BLUT_CHECKPOINT_DIR` and
  `BLUT_RESUME` (#181).
- The Python SDK (`blut-sdk`) is licensed Apache-2.0; the engine stays
  AGPL-3.0-or-later (#182). Its `Run.submit()` launches with
  `recipe declare --run --json` and needs a 0.4 `blut`; `Run.status()` reads
  `blut jobs --id <ID> --json`; a paused job no longer counts as finished
  (#274). `VERIFIED_AGAINST_ENGINE` is `0.4.0-alpha.1`.
- An unknown `[queue]` key in `broker.toml` is refused, naming the closest
  typed key (#183).
- `model_registry::promote`, `promote_governed` and `rollback`, and
  `blut model promote`, refuse the `champion` and `arm.*` aliases; only
  `blut exp` moves them (#190, #256). `registry.db` gains nullable `actor`,
  `reason` and `evidence` columns and the tables `model_origins` and
  `model_experiments`; older binaries keep reading and writing it. Launch
  records list every `model://` handle under `resolved_handles.models` (#190).
- A command node's `stderr.log` holds the stream's bytes unchanged, and its
  stdout is pumped so each complete line reaches the stage's `MetricSink`
  (#192).
- `blut cancel`, `queue recover` and every launcher end a job's run in the run
  ledger when they write its terminal state (#212). Trial and preflight
  launches file top-level tickets with only project and priority (#214).
- The host ledger writes `file` and `withdraw` records to `events.jsonl`
  (#227).
- The GPU sampler reads the devices a node was granted and samples every
  500 ms for a node's first 30 s (#248). The metric index reads a node's
  points from its track file when it has one (#242).
- Stage and recipe names resolve to exactly one cookbook (#246):
  `<cookbook>.<name>` names one explicitly, a short name two cookbooks share is
  refused with the candidates, and `cli::run`/`run_from` refuse (exit 2) a
  catalog with duplicate cookbook names, a stage or recipe registered twice,
  or an empty or dotted cookbook name. `Ingredient` gains `cookbook`.
- `Cookbook::artifacts()` declares the kinds a cookbook owns, and two
  cookbooks may not declare the same kind (`CatalogError::DuplicateKind`,
  #250).
- A mistyped `blut <command>` fails with `unknown subcommand` (exit 2) and
  suggests the nearest command. `blut --help` has a "Commands by task" index,
  and help text no longer cites ADR or issue numbers (#273).
- `blut jobs --json` leaves unknown fields out instead of `null`, and a
  failed plan run's error carries its job id and state (#274).
- `blut run` shows the command's stdout and stderr as it runs (`--attach` is
  the default); with `--json` the command's output goes to stderr. `blut logs
  JOB` prints stage output when a job has no trainer progress. BLUT's internal
  notices (envelope floor, scheduler lock path, containment placement lines)
  are debug lines, shown with `-v` or `RUST_LOG` (#275).
- `blut-tui`: cancel is `x` with a y/N confirm everywhere, and the periodic
  refresh runs off the UI thread (#266).
- `scripts/scope_guard.sh` also refuses HTTP clients in `src/` and PSI, cgroup
  and `/proc/<pid>` readers outside its allowlist; `tools/check_engine_deps.py`
  refuses direct HTTP dependencies in the engine crate (#177, #187).
- Docs: docs/EXPERIMENTS.md (the 0.4 design and charter amendments),
  docs/HOST_SCHEDULING.md, and ROADMAP 0.4 and 0.5 sections (#177). The
  Course/Ingredient metaphor is gone from README, API.md and the examples; the
  model is Stage → Recipe/Plan → Cookbook, and `Course` and `Ingredient`
  remain only as public type names.

- `blut update` asks at a terminal when `--yes` is not given (#298).
- The datasets registry defaults to `datasets.db`; LAMU's `conversations.db`
  is still used when it exists and is never moved (#301).
- `blut tui` (#302): the key legend and a `?` help come from the keymap; Esc
  never quits; destructive actions confirm in a modal; a status bar shows the
  presence profile, trigger, caps and pending or frozen state; a Node view
  (`N`) shows node, speed and cluster; "Training Cockpit" is now "Overview";
  the leaderboard ranks by the cookbook's primary metric; privacy and
  clinical panels appear only with such data.
- `cookbook`, `node`, `host`, `cluster`, `queue simulate` and `queue trace`
  are listed in `blut --help` (#303, #306).
- `exp arm new --json` writes its preflight lines to stderr; the SDK reads
  them from either stream. `exp ledger compare --json` is pretty-printed
  (#305).
- A `[presence.profiles.<name>]` that no trigger selects is refused with
  "no trigger selects the profile" (#287).
- Security: a mesh worker runs a remote task at the less privileged of the
  submitter's queue class and its own, never as `interactive`; a `p2p node`
  sends its advert only to peers trusted at `registered` or more and to its
  own cluster client (#288).
- Deprecated, removed in 0.5: `framework::Registry` is `framework::Catalog`,
  `framework::cookbook::RegistryError` is `CatalogError` and
  `cli::check_registry` is `cli::check_catalog`, with `#[deprecated]` aliases
  (#271); the `experiment://<recipe>/<run>` handle still resolves beside
  `run://` (#265); every `LAMU_*` environment variable has a `BLUT_*` name
  that wins, and the `LAMU_*` name remains a fallback (#273, docs/CLI.md).
- Docs and comments use the 0.4 command spellings throughout (#304).

### Fixed
- **A launch on the host queue waits for free RAM instead of failing.**
  `blut run`, `plan run` and trials on a host with `broker.toml` refused a job
  with exit 1 ("effective RAM ceiling 0.000 GiB ... below the executor's 1 GiB
  accounting quantum") whenever the box's free RAM was momentarily below the
  6 GiB floor plus the plan's footprint, though the launch had asked to wait
  (`--wait`). It now holds on `free_ram` within `--wait`, probing every 5
  seconds, and exits 75 when the wait ends. A footprint the box can never fit
  is still refused at once. Found by the recorded trace13 bakeoff (p11 to
  p13). (#309, merged at the release commit and recorded here late.)
- A dataset tagged only `restricted: true` no longer appears in
  cloud-surfaced catalog views: `catalog::project` looked only at
  `clinical`. Both checks share `dataset_registry::metadata_restricted_flag`,
  and the catalog view counts a value that is not a boolean as restricted
  (#308, recorded here late).
- A node whose declared input was edited while it waited for admission stored
  its result under the old content's key (#179, #202).
- `blut run --needs X --pool P` takes a slot of pool P (#194, #213).
- A nested launch whose stage declares its own cpu or ram is no longer held by
  capacity behind its own parent (#207).
- `run_ledger::compare` (`blut exp ledger compare`) returned p = 0, "significant",
  when a value was NaN; a non-finite value now gives an indeterminate result
  (#204).
- A job directory without a state file no longer reads as running forever
  (#193, #234), nor does a launch killed between writing `running` and
  recording its driver (#243, #267).
- systemd containment runs a relative program from the node's `cwd` (#180,
  #236).
- Queue ledger: an `events.jsonl` record appended after a partial line is no
  longer lost, a failed append leaves no partial record (#230), and a failed
  ticket or lease write leaves no temp file (#231). A waiting job superseded by
  a later generation ends `cancelled`, never `failed` (#233) (#267).
- A script suite's eval job yields a scorecard (#260). A driver killed between
  recording a promote verdict and applying the `auto` policy no longer leaves
  the verdict pending (#268).
- `blut-tui` (#266): cancelling from the Jobs/Log views or the cockpit runs in
  process (it failed with exit 2 from the standalone binary while claiming
  SIGTERM); the engine views open from the console; mouse capture is off; a
  recipe run that exits non-zero is reported.
- `blut-web` (#270): release binaries embed the dashboard (they served the
  API-only stub); `/queue` has the same content security policy as `/exp`;
  GET routes open `lineage.db` and `registry.db` read-only and create nothing;
  the dashboard applies the token on change and shows network errors.
- The fair-share decay property test allows for integer truncation (#244,
  #257).

- The submitter's queue class travels with a mesh-dispatched stage (signed in
  the task manifest), and the worker admits and runs it in that class (#286).
- The presence tick's GPU preemption uses the same profile as the
  participation caps. Stages run on a mesh peer are recorded under the peer's
  node identity, bound only for a peer trusted at `registered` or above.
  `launch = "auto"` spreads concurrent work over equal SSH hosts (#292).
- A remote session counts as present only with recent input; an open SSH
  shell nobody types in no longer keeps the machine present. A trigger's end
  is logged even when the tick after it comes late (#295).
- `nix` is no longer a dependency on Windows (#294); blut and its tests build
  on macOS and Windows again, and on Windows a ledger write that fails
  part-way leaves no partial record (#297).
- `plan check` (on refusal), `host show`, `queue rules --eval` and
  `exp ledger verify` no longer print a second (error) object after their
  JSON (#305).
- `blut completions <shell> | head` no longer panics (exit 101) when the
  reader closes the pipe early.

### Changed: tooling
- Goldens of 0.3 behaviour for the 0.4 work (#178).
- The responsiveness and utilisation harness, `scripts/responsiveness/`
  (#200, #203, #259), the H2 bake-off, `scripts/bakeoff/` (#238, #257, #269),
  and the host-queue robustness suite, `scripts/blender/` (#235). Bake-off and
  harness times come from bash's `EPOCHREALTIME`, not `date +%s%3N`.
- CI runs Windows, the kind end-to-end test and semver checks nightly, not per
  pull request (#261).
- The participation proof harness (`scripts/responsiveness/frametime.py`,
  `schedule-present.toml`, `schedule-away.toml`, `participation.py`, #280)
  and the two-node bake-off (`scripts/bakeoff/cluster.py`,
  `schedule-cluster.toml`, docs/BAKEOFF.md "Two nodes", #290).
- `tools/check_engine_deps.py` refuses a Unix-only crate outside a
  `cfg(unix)` table (#294). Python bytecode is untracked (#291).
- `blut-stats` joins the publish chain after `blut-types` (RELEASING.md,
  `release.yml`): `blut` depends on it at the exact version.

## [0.3.0-alpha.2] — 2026-12-10

The general runner (epic #146): BLUT runs arbitrary commands and plan nodes
under host-wide admission, a queue, pause, a node cache and placement on other
hosts, with no daemon. Design and limits: `docs/GENERAL_RUNNER.md`.

### Added
- **Command nodes and `blut run`** (#137). `blut run -- PROGRAM [ARGS...]` runs
  one command as a plan node, and `blut run FILE.toml` runs a command DAG
  (`commands::dag_file::lower_toml`), both on the `command` and `command_gpu`
  stages (`CommandSpec`, `CommandOutput`, `CommandExited`).
  `FailurePolicy::ContinueIndependent` is honoured: a failed node stops only
  its dependants, which report `stage_upstream_failed`, and the plan ends in
  `PlanError::NodesFailed`. New launch flags on `blut run` and `plan run`:
  `--needs`, `--class`, `--pool`, `--wait`, `--keep-going` and `--fail-fast`.
- **Host admission ledger** (#138). With a `broker.toml`, every launch admits
  each plan node through a file ledger under the admission state directory:
  all-or-nothing over CPU, RAM, GPU and named pools, ordered by queue class
  with ageing and conservative backfill. GPU leases lock their devices and
  share the box-wide `scheduler.lock`; pools can mirror legacy `heavy` slot
  files. New typed `[pools.<name>]` and `[queue]` sections (capacity
  overrides, `age_step_secs`, `backfill`, `legacy_gpu_lock`, `[queue.slices]`),
  and `blut queue pools [--json]` and `blut queue gc [--dry-run]`.
- **Node slices** (#138). A node's declared needs and queue-class slice reach
  its transient systemd unit as `--slice=`, `CPUQuota=` (CPU millicores / 10,
  rounded up), `IOWeight=` and a lowered `MemoryMax=`. `cgroup2` and the
  Windows Job Object apply the RAM need only; `rlimit` and `bare` apply none.
  A node whose scope carries a slice is refused on every backend but systemd,
  naming the node, class and slice. Invalid slice names and out-of-range
  weights are refused before `systemd-run` runs.
- **Ambient admission rules** (#139). `[[rules]]` in `broker.toml` holds nodes
  while a host reading (free RAM, load or load per core, free disk, the
  largest GPU compute process, device GPU memory, or a number a configured
  command prints) is on the wrong side of its limit. Limits may be per core
  and raised by credits; unreadable readings follow `on_missing`/`on_error`
  (default hold). Holds name the rule, the reading and the limit.
  `blut queue rules` lists, explains and evaluates them;
  `BLUT_ADMISSION_READINGS` or `--readings FILE` replays readings from JSON.
- **Duration history and estimates** (#141). Every finished node leaves a
  `DurationSample` in `<admission_state_dir>/history/durations.jsonl`, folded
  from its job's status log (`broker::history`; `blut queue history [--repo]
  [--workload] [--json] [--rebuild]`). `blut queue estimate [--json]
  [--job ID]` (schema `blut.queue-estimate/v1`) says when each live job and
  its open nodes should start and finish, with 80th-percentile figures, sample
  counts, lower bounds and the rules blocking them (`blut::broker::estimate`).
  `provenance.json` records the launch's `repo`.
- **Pause** (#142). `blut pause <job> [--node N] [--reason TEXT]` and
  `blut unpause` freeze and thaw a job's systemd units through the cgroup
  freezer, after a cached freezer self-test. A paused node that has not been
  admitted keeps its queue ticket and reports `stage_held` (rule `paused`); a
  running one reports `stage_paused`/`stage_resumed`, and paused time does not
  count against its stage timeouts. `blut cancel` thaws before it stops.
  Library: `blut::pause`, `blut::containment::freezer`.
- **Recovery after a reboot** (#142). `blut queue recover [--dry-run] [--json]`
  resumes interrupted jobs: waiting nodes keep their place, paused nodes stay
  paused, running nodes run again, and a job whose at-most-once node had
  started is marked failed. `blut queue install-recovery` writes the user
  oneshot `blut-recover.service` (it enables nothing; running at boot needs
  `loginctl enable-linger`). `blut plan resume` resumes `plan run` and
  `blut run` jobs from their recorded PlanSpec and launch options, refusing
  changed code and at-most-once nodes that already ran.
- **Node cache** (#143). Pluggable remote cache stores
  (`framework::store_backend`: `RemoteTier`, `StoreBackend`, `LocalDirBackend`
  and an always-compiled conformance suite); `Registry::register_store_backend`
  lets a binary serve a `BLUT_REMOTE_CACHE` scheme. A hit records its tier
  (`CacheHit.tier`; `stage_skipped` reports `tier: "local" | "remote"`).
  Command nodes that declare `outputs` are cached: the key also covers each
  `env` and `env_pass` value's digest, each `toolchain` probe's stdout and each
  declared input; outputs up to 256 MiB are captured (`CommandOutput` schema 2)
  and written back atomically and checked on a hit. A glob pattern in `inputs`
  or `outputs` fails the node. The new sidecar crate
  `blut-store-s3` (not published) serves `s3://bucket[/prefix]` for
  S3-compatible endpoints with create-only PUTs, configured only from `AWS_*`.
- **Placement on other hosts** (#144). `blut node-exec [--probe]` (not listed in
  help: ssh starts it) runs one plan node sent over SSH under that host's own
  `broker.toml`, refusing a different code identity. A node with `launch = "ssh:h1,h2"` runs on the first
  `[hosts.<name>]` (`ssh`, `port`, `identity`, `blut_bin`) whose admission
  admits it, and is held here with `kind: "host"` reasons until one does;
  `launch = "auto"` runs it here when this host admits it now, else on the
  first host that does. `stage_placed` reports the target. Cancelling closes a
  remote node's input; ssh is killed if it has not exited 10 s later.
  `blut queue hosts [--probe]` lists the hosts and their verdicts. `p2p node`
  mesh workers obey their own host's admission and send holds back to the
  submitter, which tries its other peers (`MeshStageWorker::with_host_admission`,
  `with_queue_class`, and the same on `SharedCacheRunner`).
- **Queue views** (#145). `blut queue status [--json] [--all] [--job ID]` and
  `blut queue view [--follow] [--interval 2s]`: one row per job and node with
  its state, every hold, elapsed time, estimate, needs, granted GPUs, observed
  usage and pool use, read-only (`blut::queue::snapshot_with`, `render`).
  blut-tui gains a Queue view (`Q`) with pause, unpause and cancel behind a
  confirm; blut-web gains `GET /api/queue` and a `/queue` page.
- Foundation types in blut-types (admission, queue, semantics, history), a
  host-admission hook in the executor with `stage_held` and `stage_admitted`
  events, per-node `needs`, `launch` and `cache` on PlanSpec nodes (outside the
  cache key), `any_upstream` fan-in, `cache_extras` and `restore_on_hit` stage
  hooks, and typed CLI exit codes (`blut::cli::exit_code_of`: 2 for usage, 75
  for not admitted).
- **Per-source dataset licences** (PR #173): a dataset's metadata may declare
  `sources: [{id, licence, sha256?, rows?}]`, checked at registration.
  `blut dataset ingest add --source ID=LICENCE` writes it.
- `blut dataset licences NAME|dataset://… [--allow LICENCE]...` shows a
  dataset's sources and, with `--allow`, fails unless every licence is allowed
  (undeclared sources always fail).
- `blut dataset catalog show` prints a dataset's licences; `blut lineage card`
  adds a licences section (upstream declarations plus undeclared inputs) with
  its own `licences_hash`. `card_hash` is unchanged.

### Changed
- Launches settle `--class` (interactive at a terminal, else batch), `--wait`
  (unlimited for interactive, 6 h for ci and batch) and `--pool`, and record
  them in `launch.json`. Without a `broker.toml` a launch runs as before.
- `plan run` exits 75 when a node is not admitted within `--wait`, and a plan
  whose nodes declare `needs` or that has command nodes runs independent nodes
  concurrently without `BLUT_EXECUTOR=parallel`.
- In-process admission is all-or-nothing: a node takes every CPU, GPU and
  memory permit it needs at once or none, so crossing needs can no longer
  deadlock, and a node held by host admission returns its local permits while
  it waits. A node's `needs` size its in-process admission; a need that can
  never fit fails at once, naming both numbers.
- Loading `broker.toml` rejects a `[[rules]]` entry missing `metric`, `cmp` or
  `limit`, naming each missing key.
- A node whose `launch` is `ssh:` or `p2p` fails, instead of running locally,
  when it cannot go there.
- A cache entry that fails its hash check is a miss: a local one is moved to
  `<cache_root>/quarantine/`, a remote one is deleted.
- Every status line carries `at_ms`; `blut jobs` can show `queued` and
  `paused`; `plan run` jobs record `planspec.json` and `launch.json`; a job's
  `driver` record ends in `boot=<boot id>` (older records still read).
- `blut::cli::run_from` returns an error with exit code 2 on a usage error
  instead of exiting the process. `blut run` is a built-in subcommand instead
  of a fall-through to an external `blut-run`.
- **Breaking** (pre-release API, listed in `scripts/semver_exemptions.tsv`):
  `JobState`, `NodeStatus`, `PlanError`, `HostedEvent` and `CapSpec` are
  `#[non_exhaustive]`; `CapSpec` is no longer `Copy` (build it with
  `CapSpec::new().with_*`); `SpecNode`, `PlanGraphNode` and `GraphNode` gain
  fields (use `SpecNode::new` or `..Default::default()`);
  `StageEvent::StageSkipped` and `CacheHit` gain `tier`, and `CacheHandle`
  gains `remote_tier`. `ExecutionRequest` and `p2p::TaskManifest` gain
  `queue_class`, and `MeshFrame` gains `AdvertRequest` and `Advert` (cluster
  status over the mesh; additive on the wire).

### Fixed
- A node waiting for in-process permits wakes as soon as a pre-acquired lease
  releases them, instead of at the next 1 s retry.
- Without a host admission layer, a node that reported `StageBlocked` emits
  `StageAdmitted` when its wait ends, so status views show it running.
- Reading pause or ledger state no longer creates the admission state
  directory; only writes do.

### Security
- lettre 0.11.26 (RUSTSEC-2026-0665 to -0669, through blut-notify).

## [0.3.0-alpha.1] — 2026-12-07

### Changed
- **Minimum supported Rust version 1.99 → 1.100** (CI on 1.100.1), which is why
  this is a minor bump.
- **Breaking (feature `p2p`):** `PeerInfo::last_seen`, `Introduction::expires_at`
  and the functions taking those times use `jiff::Timestamp` instead of
  `chrono::DateTime<Utc>`. Signed bytes are unchanged, and both types serialize
  as RFC 3339 strings.
- The engine no longer depends on `chrono`, `cron` or `humantime`, which are
  unmaintained or depend on what is; dates use `jiff`. Cron triggers accept the
  same expressions and fire at the same instants. Durations accept the same
  units, but every number must now carry its own unit (`1 000s` is refused), and
  error messages are worded differently. Only `object_store` (features `cloud`
  and `s3`) still brings `chrono` and `humantime` in.
- Every workspace's dependencies updated to their latest compatible versions.
- `ed25519-dalek` 2 → 3 and `x25519-dalek` 2 → 3 (feature `p2p`), which bring
  `curve25519-dalek` 5.1. Key formats are unchanged: a stored
  `identity.key` loads as before.

### Fixed
- Hourly partition ranges (`2026-01-31T22:2026-02-01T00`) parse. They were always
  refused, because the old parser needed minutes the format does not have.

### Security
- RUSTSEC-2026-0620 (`curve25519-dalek` AVX-512 scalar multiplication),
  RUSTSEC-2026-0592 (`url` stack overflow in `Url::origin()`) and
  RUSTSEC-2026-0600 (`kube-client` `openssl-tls` trusting the default CA
  store, operator) resolved by the updates above.

## [0.2.0-alpha.2] — 2026-11-19

### Added
- **Recipe-level dispatch over the `p2p node` mesh** (feature `p2p`).
  `recipe run <name> --launcher p2p` and `recipe declare <file> --run
  --launcher p2p` join the mesh (`--p2p-seed addr@pubkey`, repeatable, or
  `BLUT_P2P_SEEDS`; identity `--p2p-key`/`BLUT_P2P_KEY`, default
  `<data_dir>/p2p/identity.key`; `--p2p-listen`, `--p2p-advertise`,
  `--p2p-peer-wait`) and run every stage that declares it may leave the
  machine on a connected peer that runs the same code identity, accepts work
  from the submitter, holds the trust the stage's data class needs, and has
  the declared cores and memory. Stages spread over the peers (fewest in
  flight, then least used). Inputs and outputs move over the mesh's
  pull-based object plane and are verified on both ends. Stages that do not
  declare it run on the submitting machine in the same plan, contained as
  usual, and each such decision is logged. A stage that needs a GPU is not
  placed: workers have no GPU admission yet. A missing identity, no seed, or
  no seed answering is refused before a job exists. Library:
  `p2p::mesh_exec::{MeshExecutionAdapter, MeshStageWorker}`,
  `MeshNode::{set_stage_worker, record_peer_outcome,
  peer_trust_and_reputation, shutdown}`.
- `Stage::placement(&args) -> StagePlacement` (and
  `StageDyn::placement_erased`): a stage declares whether an invocation may run
  on another machine and the class of the data it handles
  (`StagePlacement::remote(DataClassification::…)`). The default is
  `LocalOnly`. `DispatchPolicy::remote_class` (default: the stage's
  declaration) is what the executor and the mesh worker ask.
- `blut p2p node` runs dispatched stages of every registered cookbook for the
  submitter named by `--coordinator-pubkey`, at most `--max-tasks` at once
  (default: the CPU count, at most 16), each admitted against free memory as a
  local run is and run with a local-placement context, so a stage's processes
  are contained as on the submitting machine. It refuses a stage from a
  submitter whose code identity differs from its own, an unknown stage, a
  stage its build declares local-only, and a submitter it was not told to
  accept. The startup lines name the stage plane and the code identity.
- `blut cancel <job>` on a `--launcher p2p` run stops the stages running on
  peers: the submitter sends a cancel and then closes its connections. A
  worker whose submitter closes the connection, or goes silent past the QUIC
  idle timeout, stops the stage.
- `blut p2p peers trust` takes a peer's whole `pubkey` line (as `blut p2p keys
  show` prints it) and adds the peer if this machine has not registered it,
  so a dialed or gossip-learned worker can be given the trust an `internal`
  stage needs.
- `blut::cli::run_from(registry, args)`: `cli::run` with an explicit command
  line.
- Cloud dispatch. `recipe run <name> --launcher cloud`, `recipe declare <file>
  --run --launcher cloud` and `plan resume` of such a job run every stage on
  `blut cloud worker` processes that poll a durable queue in a bucket (S3, R2,
  MinIO, with the `s3` feature) or a directory, named by `BLUT_CLOUD_QUEUE`.
  Nothing runs on the submitting machine: a stage the adapter cannot take fails
  the run, and a stage no worker claims within `BLUT_CLOUD_PICKUP_SECS` (default
  300) is withdrawn and fails it. A worker only claims stages of its own code
  identity, renews its lease, and on SIGTERM hands its stage back; a killed
  worker's stage is requeued when its lease runs out. `blut cancel` stops queued
  and running cloud stages, also after the submitter is gone. `blut cloud queue`
  lists a queue. `hpo`, `study` and `partition` still refuse `--launcher cloud`.
  Library: `cloud::object_queue::ObjectQueue`, `cloud::location`,
  `cloud::policy::CloudDispatchPolicy`, `cloud::records`,
  `cloud::worker::serve`; `CloudQueue` gains defaulted `renew`, `release` and
  `refusals`; `CloudSubmitter` gains `with_pickup_timeout` and
  `with_job_record`. See API.md, "Cloud dispatch".
- `cli::run_from` runs the CLI on an explicit argument list.
- `schedule install` takes `--tenant`, `--shared-cache`, `--no-cache`,
  `--sync-io` and `--experiment`, passed to the scheduled `recipe run`; the
  tenant is checked against the quota policy at install, as `recipe run`
  checks it. Library: `schedule::install_with` with `ScheduleOptions`, and
  `schedule::ENVIRONMENT_ALLOWLIST`; `schedule::install` is unchanged in
  signature.
- `plan promote` takes an unambiguous prefix of a deployment fingerprint, as
  other commands take job ids and content hashes; a prefix matching no
  deployment or several is refused. `registry_db::resolve_fingerprint` does the
  resolution.
- `checks::JsonlArtifact::from_file(path)`, and documentation of the checks
  stages' input contract: `check_jsonl` and `assert` take only `checks.jsonl`,
  so a cookbook guards its own JSONL by emitting `JsonlArtifact` or through a
  one-line adapter stage (a compiled example is in the `checks` module docs).
  `assert` compares the literal `actual` it is given.
- `check_jsonl` checks rows, not only their count: the `schema` and
  `required_fields` arguments ADR 0091 decided. `schema` maps a top-level field
  to a type (`string`, `number`, `integer`, `boolean`, `object`, `array`,
  `null`) or to `{"type", "nullable", "optional"}`; `required_fields` lists keys
  every row must carry, non-null unless the schema allows null. A row that is
  not JSON is `DATA_QUALITY_INVALID_JSON`, an absent or null required field is
  `DATA_QUALITY_MISSING_FIELD`, a non-object row or a wrong type is
  `DATA_QUALITY_SCHEMA`; each breach names the line and field (never row
  contents), `max_reported` (default 10) caps how many rows each code names,
  and every breaching row is counted. The codes are in the `checks` domain
  (`blut errors list`) and appear in `blut checks report`. The file is still
  streamed in constant memory, a pass still returns the input byte-identical,
  and `block`/`warn` work as for the row bounds. An unknown type, an empty or
  repeated field name or an unknown rule key is refused when the plan is
  built. Without the new arguments nothing changes: no line is parsed, and the
  args serialize to the same three keys. Library: `check_jsonl` now resolves to
  `checks::CheckJsonlLines` with `checks::{CheckJsonlLinesArgs, FieldSpec,
  FieldType}`; `checks::{CheckJsonl, CheckJsonlArgs}` are unchanged and count
  rows only. `check_tensor_stats`, the ADR's other stage, is still not shipped:
  the engine has no tensor artifact type.
- `--launcher k8s` submits to a cluster. `recipe run <name> --launcher k8s` and
  `recipe declare <file> --run --launcher k8s` check the recipe locally (a
  named recipe's args against its schema, a file by compiling it), create a
  `BlutPlan` for blut-operator (`planSource.recipe` or an inline
  file), follow its status, and exit with its result; Ctrl-C, SIGTERM and
  `blut cancel <job>` delete the plan. Settings come from `BLUT_K8S_*`
  (image, namespace, store and the name of its credentials Secret, resources,
  retries); credentials never enter the manifest. Without a kubeconfig, or on a
  cluster without the operator's CRD, the command refuses before submitting.
  The operator gains `planSource.recipe` (a recipe run by name).
- `BLUT_REMOTE_CACHE` for `recipe run` and `recipe declare --run`: a directory,
  or with the `s3` feature an `s3://bucket[/prefix]` URL, used as the cache's
  content-addressed remote tier. Stage outputs are written through to it and a
  cold machine or pod reads them back instead of recomputing. The store is
  probed once at launch, so a wrong endpoint or rejected credentials fail the
  run before any stage starts. Credentials come from `AWS_*` only.
- `BLUT_RUN_SUMMARY` for the same commands: a file that receives a one-object
  JSON summary when the run ends (state, per-stage state, cache counts, the
  error), at most 4096 bytes, including for failures before any stage starts.
  Without the variable nothing changes.
- `blut-operator` is supported: it runs `BlutPlan` resources as Jobs with
  status (phase, per-stage state, cache counts, retries, lost pods), store
  credentials from a Secret, immutable specs, schema and operator-side
  validation, and a disruption policy that retries drained or evicted pods
  without spending a retry. Shipped manifests in `crates/blut-operator/deploy`
  (CRDs, least-privilege RBAC, Deployment), `docker/Dockerfile.operator` and
  `docker/Dockerfile.cookbook`, `scripts/k8s_kind_e2e.sh` and a CI job running
  it, and [docs/OPERATOR.md](docs/OPERATOR.md).
- `docs/adr/`: the 41 engine-facing architecture decision records, federated
  from the project's decision log with private material redacted inline as
  `[redacted: <category>]`, plus an index. "ADR NNNN" citations in the engine
  now resolve to a document in this repository; `book_src/adrs.md` points at
  the index instead of describing the gap.
- Mid-stage checkpoint slots (CONTRACT.md §8, trainer contract revision 1.1).
  A stage that returns `true` from the new `Stage::checkpoint_slot` gets a
  durable directory keyed by its cache key and an engine decision, in
  `StageContext::checkpoint`, on whether the attempt resumes. The trainer
  receives `BLUT_CHECKPOINT_DIR`, `BLUT_RESUME`, `BLUT_RUN_ID` and
  `BLUT_ATTEMPT_ID`. A retry, a `plan resume` and a Slurm requeue that re-runs
  the recipe all resume from the newest checkpoint instead of step 0; a trainer
  that may still be running is refused (`CheckpointBusy`) rather than raced.
  Each decision is a `stage_checkpoint` event in `status.jsonl`, and the slot
  is deleted once the stage's output is in the cache. New module
  `framework::stage_checkpoint`; `ExecCtx::with_checkpoint_root` and
  `$BLUT_CHECKPOINTS_DIR` choose where slots live.
- Cache keys identify the cookbook code that produced an entry
  (`framework::code_identity`). A cookbook returns
  `Some(blut::cookbook_identity!())` from the new `Cookbook::identity`, and
  every stage key folds the engine's and each registered cookbook's crate
  name, version, git commit and a digest of uncommitted changes. A cookbook
  change re-runs its stages without a `SCHEMA` bump; a build from a dirty
  tree never shares entries with the clean build or with another dirty
  state; a crates.io build falls back to name and version. `cli::run`
  installs the identity, warns about a cookbook that supplies none, and job
  provenance records it. The engine's `build.rs` now stamps
  `BLUT_GIT_DIRTY`. API.md, "Cache identity", has the `build.rs` contract.
- `cache prune` also deletes checkpoint slots unused for
  `--checkpoint-max-age-hours` (default 168), never one whose stage is
  running or whose trainer may still be alive
  (`stage_checkpoint::collect_slots`).
- Slurm jobs a stage starts are named `blut-<job id>-<node index>`
  (`StageContext::slurm_job_name`) and recorded with the BLUT job
  (`jobs::record_slurm_job_name`). Killing `srun` does not end its Slurm job,
  so: `blut cancel` now `scancel`s the job's recorded Slurm jobs, also after
  the BLUT process that started them died; `plan resume` refuses while any of
  them still runs and says to cancel them; and when an attempt fails under
  `--launcher slurm`, the executor cancels the Slurm job of that attempt.
- `ContainedChild::pump_stderr`: relays a contained child's piped stderr to a
  sink line by line and, for the systemd backend, records the `Memory peak:`
  line, so `peak_bytes` reports it. `ContainedChild::tears_down_tree` says
  whether the backend can kill the whole tree itself (systemd, cgroup v2, Job
  Object) or the caller must signal the process group (`rlimit`, `bare`).
- The systemd unit a stage runs in is recorded with the BLUT job, the way
  Slurm job names are. A transient `systemd-run --user` service keeps running
  when the BLUT process that started it is SIGKILLed (only its `systemd-run`
  client dies), and `blut cancel` used to reach nothing but that client. Now
  `LocalSystemd::spawn_contained`, called inside a job, writes the unit name
  to `<job dir>/systemd_units` before the process starts and describes the
  unit as `blut job <job id>`; the executor runs every local stage attempt
  inside its job (`jobs::in_job`). `blut cancel` stops the recorded units that
  still run for the job (`systemctl --user stop`), also when its BLUT process
  is dead or the job already finished, and prints each one it stopped;
  `plan resume` refuses while one runs, names it and says to cancel. A unit
  that has stopped, or that now belongs to another job (same name, other
  description), is ignored, so an old record never blocks a resume. New:
  `jobs::{in_job, record_systemd_unit, systemd_unit_names,
  live_systemd_units, systemd_resume_blocker, cancel_systemd_units,
  resume_blocker}`.

### Fixed
- **A run is an OOM only when the kernel says so.** `ContainedChild::oom_kills()`
  reports the kernel's OOM kills in the contained tree after exit: the
  `oom_kill` counter of `memory.events` on the cgroup-v2 backend, and the
  unit's `oom-kill` result on the systemd backend (`Some(0)` when it looked and
  found none; `None` on rlimit, bare and Windows). A cookbook that inferred an
  OOM from the exit status or the memory peak recorded crashes, and runs that
  mapped large files, as OOM bounds. `Containment` gains the defaulted methods
  `parse_oom_kill` and `read_oom_kills`.

- **`plan resume` on Windows after a trainer died.** A checkpoint slot whose
  trainer had exited was treated as busy until its heartbeat went stale,
  because the engine could not probe a PID on Windows. It can now.
- **The benchmark gate no longer fails on one noisy pass.**
  `scripts/run_benchmarks.sh` builds first and waits for the host's load to
  fall to `BLUT_BENCH_MAX_LOAD` before measuring, and `compare` fails only
  when a benchmark is over the limit in two passes. On a whole idle machine,
  unchanged code had failed one single pass in two.
- **Concurrent stages on the cgroup-v2 backend no longer lose their cap.**
  Each spawn probed its cgroup base with a directory of one fixed name. Two
  spawns at once collided, the loser read the base as unwritable and fell back
  to the process's own cgroup, where `memory.max` cannot be written, so the
  stage failed with "Permission denied". Probe names are now unique.

### Security
- `blut-notify` requires `lettre` 0.11.24, which fixes RUSTSEC-2026-0560 to
  0565: STARTTLS reply injection, SMTP command injection through a bare LF or
  CR, two panics on crafted input, mail for a quoted local part going to a
  different address, and unbounded buffering of a server reply.
- `deny.toml` waives RUSTSEC-2026-0543 (`chrono`) and RUSTSEC-2026-0542
  (`humantime`), both unmaintained-only, until 0.3 removes them.
- `quinn-udp` 0.5.16, for RUSTSEC-2026-0538 (a receive loop that can spin on a
  truncated datagram).
- `rusqlite` moves from 0.32 to 0.41, whose bundled SQLite fixes
  RUSTSEC-2026-0459 (uninitialized memory read through a crafted write-ahead
  log). A cookbook that depends on `rusqlite` directly must move with it.

### Changed
- **MSRV.** Every crate now requires and is tested on Rust 1.99 (was 1.88).
  `blut-operator` moves to the current kube release, which the old floor held
  back. The CI lanes `operator · Rust 1.88` and `operator gate (Rust 1.88)` are
  now `operator · MSRV` and `operator gate (MSRV)`.
- **Behaviour change:** `DefaultDispatchPolicy::new` no longer names any
  cookbook's stages: the engine shipped a list of one cookbook's stage names
  as dispatchable, domain code in a domain-neutral engine. Its name list now
  holds only the built-in `p2p-echo` probe (which itself declares public
  placement), and serves only the name-based `p2p serve`/`p2p connect` and
  cloud-smoke paths. The executor, `SharedCacheRunner` and `dispatch_stage`
  decide by the stage's own declaration. A cookbook whose stages should leave
  the machine overrides `Stage::placement`.
- **Behaviour change:** under `--launcher p2p` an eligible stage that no peer
  can take within the wait fails the run (`EXECUTION_UNAVAILABLE`, not
  retried), naming each peer seen and why it was passed over. It used to run
  on the submitting machine with a warning. A library caller that installs an
  adapter without a remote launch target keeps the local fallback. An
  eligible stage whose input cannot be packed for transfer also fails under
  `--launcher p2p`.
- `--launcher p2p` is no longer refused by `recipe run` and `recipe declare
  --run` in a build with the `p2p` feature; `hpo`, `study`, `partition` and
  `plan resume` still refuse it, now saying which commands place it. `--p2p-*`
  flags with another launcher are refused rather than ignored.
- **Breaking:** `HfCheckpoint::final_loss` is `Option<f32>` and the artifact's
  `SCHEMA` is 2. A trainer that reported no loss used to be recorded as `0.0`,
  which reads as a perfect run.
- `blut cloud smoke` without `--store` uses a fresh private temporary
  directory (`blut-cloud-smoke-*`, mode 0700), names it, and removes it when
  the smoke ends. The default was the fixed shared path `/tmp/blut-cloud-smoke`,
  left behind after every run. An explicit `--store` is unchanged.
- `blut-notify` status summaries name the event kind and the stage: `status
  event for job J: stage_failed in stage 'train'`. They said only "status event
  for job J". Error text is free-form and can hold paths or credentials, so it
  stays out unless the daemon runs with `--include-error-text`, and even then
  never for a restricted tenant or a `restricted` line. When on, it is cut to
  200 characters with control characters replaced.
- `blut jobs`' `output` column is now `recipe`: the recipe, deploy pointer or
  plan name the job ran (from its resume marker or `plan.json`), else a legacy
  single-trainer job's output name. The output name is set only by that legacy
  launch, so the column read `-` for every job a recipe ran. `--json` rows gain
  `recipe`; `output_name` is unchanged.
- A stage output whose artifact type declares external paths
  (`ALLOW_EXTERNAL_PATHS`, such as `checks.jsonl` and `dataset.jsonl`) is
  logged as "not portable and will not be cached" at debug instead of as a
  warning: it is the type's declared contract, and the warning was printed on
  every run of `check_jsonl`, `load_dataset` and the like. The output's sidecar
  still records `persisted: false`.
- **Behaviour change:** `plan publish`, `plan promote`, `plan rollback` and
  `plan history` default to tenant `default` (was `shared`), the tenant
  `recipe declare`/`recipe run`, `plan run`, the model registry and sensord
  already used. Publish → promote → `recipe declare registry://plan@prod --run`
  now works with default configuration; before, the pointer was written under
  `shared`, looked up under `default`, and `shared` was not an admitted quota
  tenant. Deployments and pointers made under `shared` stay where they are:
  address them with `--tenant shared`, and a lookup under `default` that misses
  names the tenant holding the pointer. blut-web authorises run and cancel
  against `default`, the tenant the launched run uses.
- `plan rollback` walks the promotion history like an undo stack: each
  rollback moves one promotion further back (promote A, B, C, then two
  rollbacks land on A), a promotion after a rollback continues from there, and
  a rollback at the first promotion is refused. It used to toggle between the
  last two targets. The trail records each move's kind, shown by `plan
  history`; registries created earlier gain the column on open, and their old
  moves count as promotions.
- `model rollback` walks an alias's promotion history the same way (owner
  decision): promote A, B, C and two rollbacks land on A, a promotion after a
  rollback continues from there, re-promoting the current target is not a new
  step, and a rollback at the first promotion is refused ("nothing earlier to
  roll back to"). It used to toggle between the last two targets. The model
  trail records each move's kind, which `model history` prints after the hash
  (`promote` or `rollback`); a registry created earlier gains the column on
  open, and its old moves count as promotions.
- SLA `max_runtime_secs` judges the newest matching run per tenant (on its
  runtime so far if still running), like `freshness_secs`, so an old breach
  stops failing `sla check` once a newer run meets the rule. It was judged per
  run: one historical slow run kept `sla check` non-zero forever.
  `deadline_unix` still judges every run still running.
- Every cache key changes once: the engine build commit alone is replaced by
  the code identity above. Existing entries miss on the first run.
- A refused checkpoint slot reads `resume checkpoint busy: stage '<name>':
  <holder>` instead of saying "busy" twice.
- A `ContainedChild` no longer outlives its tree. Under the systemd backend
  the direct child is the `systemd-run` client, and killing it left the
  transient service running. The backend's teardown now runs whenever the
  direct child exits, and again, best-effort, when the value is dropped before
  that (a hard stage timeout drops the stage future); for `rlimit` and `bare`
  a drop kills the child's process group.
- `LocalSystemd::spawn_contained` serves every local stage, not only Windows
  ones:
  - Under systemd the stage now gets the caller's environment (a
    `systemd-run --user` service otherwise starts from the user manager's
    minimal one), forwarded by name. That needs systemd 250; with an older
    systemd the stage runs under the next backend, and an explicit
    `BLUT_CONTAINMENT=systemd` is refused.
  - Under `rlimit` no cap is applied: an address-space cap at the launcher's
    default would refuse the reservations a CUDA process makes.
  - Unit names are `<unit>-<pid>-<seq>`, so concurrent and repeated stages
    never collide.
  - One log line names the backend, what it applies, and why it is not
    systemd when it is not (`BLUT_NO_CONTAIN`, no user bus, an old systemd).
  - A systemd unit is stopped with SIGTERM and, 10 s later, SIGKILL
    (`TimeoutStopSec=10s`), the grace `rlimit`, `bare` and `blut cancel`
    give a process group. It used to inherit the user manager's
    `DefaultTimeoutStopSec=` (90 s by default), so a trainer that ignored
    SIGTERM lingered that long after a cancel. `ContainedChild` waits up to
    15 s (was 10 s) for the backend's teardown command, so it no longer gives
    up on `systemctl stop` just before the SIGKILL.
- `$LAMU_TRAIN_DATA_DIR` is now the root of a whole separate install: when set,
  the jobs directory, the global stage cache, `registry.db`, `catalog.db`, the
  dataset database, the auto-train policy, the footprint store, partitions,
  tenant quotas, declarative recipes, the backend registry config and the
  `~/.blut` files (SLA, cost, budget, triggers, events) resolve under it.
  Each store's own variable (`LAMU_TRAIN_JOBS_DIR`, `BLUT_REGISTRY_DB`, …)
  still wins; with the variable unset every path is unchanged. The table is in
  the `blut::paths` docs. **Migration:** an install that already set
  `$LAMU_TRAIN_DATA_DIR` (it used to hold only materialized training data)
  now sees an empty jobs list and registries; set the per-store variables to
  the old locations to keep them. `blut` warns once per invocation when that
  has happened: each store whose own variable is unset, that is empty under
  the root, and whose old default location holds data is named with the
  variable that points back at it (`paths::stranded_stores`,
  `paths::warn_stranded_stores`). The scheduler lock stays machine-wide.
  `blut-web` and `blut-notify` follow the same rule.
- HPO trials are isolated: a trial whose stage fails (after its retries,
  including an exhausted divergence) is recorded as `failed` with its error
  and the search continues; it no longer cancels its siblings and fails the
  job. `blut hpo run` / `blut study run` succeed when at least one trial
  completes with the objective and exit non-zero, naming the cause, when none
  does. `blut hpo show` prints each failed trial's error, and `blut hpo best`
  prefers a completed trial.
- `blut hpo show` statuses: `stopped` (early-stopped by the scheduler),
  `cancelled` (the plan was cancelled) and `failed` replace `killed`, which
  covered the first two. A policy prune's status line now reads "cancelled by
  the control policy (branch pruned)".
- Run comparisons (`blut exp compare`, `LineageDb::run_diff`) of an HPO search
  use the final metrics of its best completed trial instead of a job-wide
  aggregate over every trial; `exp compare` names the trial.
- `blut model history` prints UTC timestamps and marks the current row.
- `blut-operator` moves to the engine's MSRV, Rust 1.88 (was 1.89), and from
  kube 0.96 to kube 4.0 / k8s-openapi 0.28 (Kubernetes 1.32 API). It is
  publishable (`publish = ["crates-io"]`, 0.2.0-alpha.2) but not yet published.
  CRD changes since the prototype: `planSource.inline.filename`, `command`,
  `store`, `resources`, `gpus`, `maxRetries`, `timeoutSeconds`; status gains
  `attempts`, `pod`, `lastPodFailure`, `cacheHits`, `cacheMisses`,
  `observedGeneration`; a `configMapRef` is mounted whole; the spec is
  immutable; `BlutWorkerPool` gains `coordinatorPubkey`. The prototype's Job
  could not run (it read the recipe from an empty stdin, never mounted the
  ConfigMap, and set environment variables the engine does not read), a PVC
  cache was mounted without `--shared-cache`, pool pods crash-looped for want
  of an identity key, and the pool's mesh port was TCP instead of UDP.
- Citations of decisions that were not federated (product, codec and platform
  records) are rewritten as the rationale they stood for. Citations written
  before the decision log renumbered two records now use the current numbers:
  experiment-execution UX is ADR 0156 (was 0071), cookbook taxonomy is ADR 0055
  (was 0051).

### Fixed
- An inbound mesh handshake saved the peer registry (write, `fsync`, rename)
  while holding the registry lock inside the async accept path; on a loaded
  disk one save took seconds and dials hit their 10 s handshake timeout. The
  registry is now marked dirty and saved by one background task on a blocking
  thread (coalescing saves, the same fsync and rename), and flushed when a
  node shuts down. Reputation updates after served work use the same path.
- `blut p2p peers list` showed reputation 0.50 and no completed tasks for
  peers that had run dispatches: the dispatching side never recorded the
  outcome. A mesh dispatch (and `p2p node --dispatch-stage` for a registered
  peer) now counts the worker's completed or failed task and moves its
  reputation.
- Test helpers no longer leave temporary directories behind on every run
  (`TempDir::keep` / `mem::forget` in the lineage, stage-context, run-ledger,
  executor-partition and p2p CLI test helpers and one bench): each now holds
  its guard, so a run with a fresh `TMPDIR` leaves nothing from them.
- A stage placed in a cgroup-v2 leaf (the `cgroup2` backend: a delegated
  subtree, no systemd user bus) was not recorded with its job, so a SIGKILLed
  driver left its trainer running where `blut cancel` and `plan resume` could
  not see it. Inside a job the backend now records the leaf (path and inode,
  `<job dir>/cgroup_leaves`) before the process starts. `blut cancel` stops a
  populated recorded leaf (SIGTERM, 10 s, then `cgroup.kill`), removes it and
  prints it, also for a finished job or a dead driver; `plan resume` refuses
  while one is populated and names it. A leaf recreated under the same name
  (another inode) is not the job's. New: `jobs::{record_cgroup_leaf,
  cgroup_leaf_paths, live_cgroup_leaves, cgroup_resume_blocker,
  cancel_cgroup_leaves}`.
- `blut-dsl` turned a Starlark script whose `build(args)` never calls `add()`
  into an empty PlanSpec and exited 0; the engine refused it only at compile
  time. It is now an evaluation error naming the script ("build(args) added
  no stages; a plan needs at least one add() call").
- `examples/first_cookbook.rs`, the README and API.md said a stage that
  declares an envelope is calibrated by the measured-peak store run over run.
  The engine reads that store at admission but never writes it; a cookbook
  runner that measures its child's peak does (`FootprintStore::record`), and
  without one the declared estimate is billed. The text now says so.
- `recipe run --dry-run` reported "≈ 2.0G" for a stage declaring a 256 MiB
  envelope: it printed the legacy whole-GiB estimate with the 2 GiB floor
  applied to every plan, while a launch bills the largest declared envelope
  byte for byte and the floor only when no stage declares one. The dry run now
  computes the launch's footprint (before auto-tune) and says its basis:
  "≈ 256.00 MiB (the largest declared envelope, stage 'x'; …)" or "≈ 2.00 GiB
  (the compatibility floor: no stage declares an envelope; …)".
- `blut log` printed the `saved` and `done` paths a trainer reported, which
  name the stage's attempt directory (`stages/.tmp-<idx>-<stage>-<key>`); the
  directory is renamed to `stages/<idx>-<stage>` when the stage commits, so the
  paths pointed nowhere. A committed attempt's paths are now shown under the
  committed directory (also with `--json`); a path still in an attempt
  directory (the stage is running, or the attempt did not commit) is kept and
  marked "attempt directory; it becomes stages/<idx>-<stage> when the stage
  commits".
- `blut-notify`'s default jobs directory was `$HOME/.local/share/lamu/train-jobs`
  even when `$XDG_DATA_HOME` moved the engine's elsewhere, so the daemon tailed
  an empty directory. It now follows `blut::paths::jobs_dir`
  (`$LAMU_TRAIN_JOBS_DIR`, `$LAMU_TRAIN_DATA_DIR/train-jobs`, then the platform
  data directory), and its default SLA log honours `$BLUT_SLA_PATH` like the
  engine's.
- TPE and multivariate TPE could suggest a value equal to the exclusive upper
  bound of a `uniform` or `log_uniform` dim (`wd = 1.0` for `uniform(0, 1)`):
  a candidate jittered past the support was clamped to `high` inclusive. A
  suggestion is now kept inside `[low, high)` (the largest value below `high`
  at most). `int_uniform` stays inclusive, `quniform` rounds as the random
  sampler does, and the grid sampler still evaluates both endpoints by design.
- A scheduled unit ran a different launch from the interactive one: it carried
  no tenant, no cache flags, no working directory and none of the installer's
  environment, so a timer ran under `default`, with a private cache, from the
  user manager's directory, against the default data, jobs, registry and
  catalog locations. The service now passes `--tenant` (always) and the
  launch flags given, sets `WorkingDirectory=` to the installer's directory,
  and sets `Environment=` for each variable of
  `schedule::ENVIRONMENT_ALLOWLIST` that is set (state locations such as
  `LAMU_TRAIN_DATA_DIR`, `LAMU_TRAIN_JOBS_DIR`, `BLUT_CHECKPOINTS_DIR`,
  `BLUT_REGISTRY_DB` and `BLUT_CATALOG_DB`, the remote cache location, the
  policy files, the interpreter, device and containment selection). Nothing
  outside the list is copied, so credentials (`AWS_*`, API keys, tokens) never
  reach a unit file, and a `BLUT_REMOTE_CACHE` URL with userinfo, a query or a
  fragment is refused.
- `blut log` printed only "no trainer progress" and `blut jobs` no step, loss or
  final loss for every job a recipe ran. A plan launch records trainer progress
  as `stage_step` events (a trainer stage forwards each `StatusUpdate` its
  trainer prints), and `jobs::read_status` read only bare update lines. It now
  also returns the updates stages forwarded, which the TUI's log pane reads
  too. When more than one stage reported progress, `blut log` prefixes each
  line with the stage (`[1 train] step 3/10 …`), and `blut log --json` lines
  carry `node_idx` and `stage_name`.
- `plan publish --tenant` stored any string, so a deployment could be published
  under a tenant no run can resolve (`a b`, `../x`). `plan publish`, `promote`,
  `rollback` and `history` parse `--tenant` like every other tenant input and
  use its canonical form (` lab/vision ` is `lab/vision`).
- `ledger show` printed each record as Rust `Debug`
  (`RunStarted { schema: "blut.run-ledger/v1", … }`). It prints one line per
  record (time in UTC, recipe, intent, tenant, outcome, tier, duration,
  promotion reason) with the run identity fields each record adds indented
  below it; `--json` is unchanged.
- An SLA rule could not select runs launched from a deploy pointer: such a run
  is recorded under the recipe `registry://plan@<name>`, and a rule's `recipe`
  refused that URI, so only a rule with no recipe (matching every run) judged
  them. A rule's `recipe` may now be the pointer URI. `lineage reindex` also
  rebuilt such a run under the published spec's name (refusing it as a recipe
  change when the run was already indexed); a pointer launch's `plan.json` now
  carries the URI it ran under, so `blut dag` shows it and a rebuilt index
  matches the live one.
- `lineage card` and `lineage graph` attributed an artifact to the newest job
  holding it, often a cache-hit job that never produced it, so a model card
  showed none of the training run's metrics. The index records whether each
  job produced or reused an artifact and prefers the producing job (existing
  indexes treat every row as produced until `lineage reindex`).
- `recipe declare registry://plan@<name> --run` defaulted the run's experiment
  to the URI, which is not a valid experiment name, and failed after creating
  the job directory but before its state, leaving a job that read `running`
  forever. Pointer launches group as experiment `plan.<name>`, any launch name
  becomes a valid label, the label is checked before anything is written, and
  a failure while writing a starting job's records removes the partial job.
- The systemd containment backend rewrote arguments that contain `$`: a
  `systemd-run` service's command line is expanded like `ExecStart=`, so
  `$VAR`, `${VAR}` and `$$` changed on the way to the stage (a JSON spec, a
  password, a regex). It now passes `--expand-environment=no` (systemd 254 and
  later) or doubles each `$`.
- The cgroup-v2 containment backend reported itself usable wherever it could
  create a directory in its own cgroup. That cgroup is usually a terminal's
  scope or a service with processes in it, where cgroup v2 will not enable the
  memory controller for children, so the first `memory.max` write failed and
  the stage with it. It now probes with a throwaway leaf and is usable only if
  the leaf gets `memory.max`; otherwise the factory falls through to `rlimit`.
- The systemd containment backend put every environment value it passed on
  `systemd-run`'s command line, which any user on the host can read. With
  systemd 250 and later only the names go there; the values travel in the
  client's own environment.
- `--launcher k8s` used to fall through to the local launcher and run the
  recipe on the submitting machine. `hpo`, `partition` and `plan resume` now
  refuse it, and the local launch path refuses any k8s placement that reaches
  it.
- `--launcher p2p` and `--launcher cloud` were accepted by `recipe run`
  (including `--dry-run` and config sweeps), `hpo run`, `study run`,
  `partition` and `plan resume`, and every stage ran on the submitting machine
  while the job recorded the remote placement: `launcher_for` mapped both to
  the local launcher, and no command installs the execution adapter that
  places stages on peers or on the cloud queue. Each of these commands now
  refuses both before writing a job, naming what does dispatch there
  (`blut p2p node --dispatch-stage`, `blut cloud smoke`, or for library callers
  `ExecCtx::with_execution_adapter`); `recipe declare --run` no longer points
  them at `recipe run`, and `plan resume` refuses a job recorded with either.
  The local launch path refuses them too, and the executor refuses a p2p or
  cloud placement with no execution adapter installed, and any k8s placement,
  before a stage runs.
- Trials spawned during an HPO search (TPE and surrogate suggestions, PBT
  clones) ran but were never recorded: they are now added to `hpo.json` as
  they are injected (`ControlPolicy::on_spawned`, `hpo::TrialBook`), ranked by
  `blut hpo show` / `best` and a study's `pareto.json`, and fed back to the
  policy that suggested them, so TPE learns from its own suggestions and PBT
  can exploit a clone.
- `blut cloud smoke` printed the object store's error once per error layer
  (an S3 XML body five times); it prints it once. A plain-HTTP S3 endpoint
  without `AWS_ALLOW_HTTP=true` is refused up front with that hint instead of
  failing on the first request with "URL scheme is not allowed".
- `blut p2p connect` printed nothing while it waited up to 30 s for a
  coordinator; it says it is connecting.
- `blut dag` showed a node that failed and was then re-run to completion by
  `plan resume` as `failed`, because the first terminal event in the job's
  status log won. A later attempt (`stage_begin` or a cache hit) now reopens
  a failed or killed node. `blut errors show` likewise reported the recovered
  failure as the job's terminal failure next to `outcome : done`.
- The lineage index took a run's git SHA, end time and host from the process
  that indexed it: `git rev-parse HEAD` of wherever `blut` ran and "now". A
  `lineage reindex` from another directory rewrote every run's SHA, and no run
  ever had a start time. A job now records `provenance.json` at launch (launch
  directory HEAD, engine build commit, start time); the index reads it, and the
  end time is when the job's state became terminal.
- `blut sla check` evaluated "0 run(s)" whatever the lineage held, because no
  run row had a start time, so no SLA rule could breach. It now sees every
  indexed run. An explicit `--rules` or `$BLUT_SLA_RULES` file that does not
  exist is an error instead of "0 rules". A freshness rule now judges the
  newest measured run per tenant: judged per run, every run older than the
  window breached forever, and one run that failed before producing anything
  made the rule unmeasured.
- `blut lineage freshness` (and partition staleness) compared the launch
  directory's git HEAD with the current directory's and reported `STALE — a
  re-run re-executes` for runs a re-run then served from cache. It now
  compares the engine build commit the cache key folds in. `--data-version`
  with no artifact recording a data version reports `UNKNOWN`, not `FRESH`.
- `blut ledger compare` accepted `--alpha 2` (an underpowered comparison then
  read `SIGNIFICANT`), compared an empty arm for an unknown fingerprint
  prefix, pooled every run for the empty prefix, and printed `NaN` in
  `--json`. It now refuses an alpha outside (0, 1), a prefix that matches no
  arm or several, the same arm twice, and a metric no run recorded.
  `ledger list` marks collected runs and prints tiers as `--tier` spells them;
  `ledger verify` has help text (it had been attached to `compare`).
- `recipe run --config-dir … --set lr=1e-3` (the flag's own example) and
  `--sweep seed=1,2` changed nothing: every dot-less key was taken as a config
  group selection, so a sweep ran N identical combos. As in Hydra, a dot-less
  key is a group selection only when it names a config group. A sweep whose
  combos give the recipe identical args is refused before anything runs.
- `blut artifact inspect` refused an artifact reused by a cache hit as
  ambiguous, even given its full hash. `lineage graph` and `lineage card`
  accept a unique hash prefix, as `lineage trace` does.
- `blut lineage reindex` failed on a fresh install, and skipped every job
  launched from a plan file (`plan run`, `recipe declare --run`).
- A launch refused by tenant admission or the scheduler lock left a `failed`
  job behind. A job stopped by `blut cancel` was recorded as `failed` in the
  lineage index beside a `cancelled` job state.
- `recipe run --launcher slurm` on a host without the Slurm client ran every
  stage locally and reported success; it now requires `sbatch` and `scontrol`
  on PATH.
- `partition define` accepted an axis that is not a recipe arg (every cell
  then failed at backfill) and repeated values (duplicate cells), and replaced
  an existing set without a word.
- `blut sensord` started with a `--cli` that does not exist and retried every
  event against it forever; it now refuses to start. `--once` exits non-zero
  when a dispatch was refused or a poll failed.
- `schedule install` left its unit files behind when systemd refused to enable
  the timer, so `schedule list` reported it installed; `schedule uninstall` of
  a recipe with no timer reported "removed timer".
- Smaller: `plan inspect` defaults `--args` to `{}`; `recipe declare` refuses
  `--shared-cache`, `--no-cache`, `--sync-io` and `--experiment` without
  `--run` instead of ignoring them; `cache show`/`prune` print small sizes in
  bytes or KiB instead of `0.00 GiB`; `runs diff --json` outcomes carry no
  column padding; `blut jobs` shows the driving `blut` pid of a running
  in-process job; `results` labels its path as the output sidecar; `recipe
  list` says when a binary registers no recipes; the scheduler-lock sensor no
  longer names a nonexistent `--allow-evict` flag.

### Earlier in 0.2.0-alpha.2 (recorded 2026-10-09)

`blut-types`, `blut`, `blut-dsl`, `blut-notify` and `blut-tui`, all at
0.2.0-alpha.2. `blut-types` carries no code change; it moves because the
train shares one exact version.

#### Added
- `BLUT_P2P_CONGESTION=bbr` selects BBR congestion control for P2P QUIC
  connections (default `cubic`; any other value is refused). On a real
  Australia-Korea-Germany path at 5% random loss, 1 MiB each way took 14.2 s
  with BBR and did not finish in 300 s with Cubic. quinn marks its BBR
  experimental, hence opt-in.
- `blut p2p node --probe`: dial every `--seed`, dispatch one signed task to
  each, verify each signed reply against the seed's pinned key, print one line
  per seed, and exit 0 only if all answered. Until now no shipped command could
  dispatch over the mesh: `p2p node` connected to its seeds and waited.
- Peer exchange (gossip) in `blut p2p node`, on by default (`--no-gossip` turns
  it off). A node sends its neighbours a signed list of the peers it has
  reached, on every new connection and every `--gossip-interval` seconds
  (default 30). It dials the peers it learns, pinning the key each was
  advertised with. Dials are bounded by `--max-peers` (default 32), a 10 s
  timeout, eight in flight, and a backoff that doubles from 5 s to 10 min.
  Seeds are redialed after a drop. A receiver refuses an exchange in these
  cases:
  - its `from` is not the TLS identity of the connection it arrived on;
  - it does not verify against that connection's key;
  - it is stale, oversized, or older than the last one from that peer;
  - it exceeds a per-peer rate limit.

  Gossip never writes the peer registry, so it cannot change any peer's trust.
  `--advertise host:port` sets the address a node advertises (needed behind
  NAT or a port forward). With a wildcard listen address and no `--advertise`,
  receivers use the IP they observe on the connection. Library:
  `MeshNode::start_gossip`, `GossipConfig`, `mesh_view`, `connected_peers`,
  `connection_to`, `add_seed`, `set_advertise_addr`.
- Stage data over the mesh without a shared cache (`p2p::objects`). A worker
  that lacks a task's input fetches it by content id from the node that
  dispatched the task, and the dispatcher fetches the output back the same
  way. The fetch reuses the deduplicated chunk transfer.
  - **Access:** a node serves an object only to a peer it was granted to (the
    task's worker for an input, the dispatching peer for an output), and only
    after the task's signature has been checked.
  - **Verification:** every chunk is hash-checked; the object must name the
    requested content id and match its manifest; the full content-id check
    runs before the object is used or stored.
  - **Limits:** size is capped before any chunk is requested
    (`--max-object-mb`, default 2048); every read stops after 60 s of silence;
    the whole fetch is bounded by the task timeout.
  - **Shared stores:** `--shared-store <dir|file://…|s3://…>` still lets
    nodes share a store; an object already present is not fetched.

  Library: `MeshObjects`, `SharedCacheRunner::with_mesh_objects`,
  `mesh_runner::dispatch_stage`, and `MeshTaskRunner::run_from`, a provided
  method, so existing runners are unaffected.
- `blut p2p node --dispatch-stage p2p-echo --input FILE --to PEER`: dispatch a
  real stage with real data over the mesh from the shipped CLI. PEER is a
  learned peer's id prefix or `addr@pubkey`. The command verifies the signed
  result and the output, then prints the timings. `--probe` now probes every
  connected peer, learned ones included, after a `--discover-secs` window.
- `s3` cargo feature: network object storage. `ObjectStore::from_url` opens
  `s3://bucket/prefix` (AWS S3, or an S3-compatible endpoint that supports
  conditional writes) and `file://` stores, and `blut cloud --store` accepts a
  URL as well as a directory. Credentials come only from the standard AWS
  environment variables, never from flags. Validated end to end against
  Cloudflare R2 over public TLS (which enforces the create-only writes) and
  MinIO.
  An endpoint without conditional writes (Backblaze B2) is refused with an error
  that says so, instead of a generic 501 after ten retries; objects are never
  written without the create-only guarantee.
- `blut update` reports whether the binary cargo installed (per its install
  ledger) is behind the newest version on crates.io, and with `--yes` runs the
  pinned `cargo install --locked`. A stable install is never moved onto a
  prerelease.

- Windows Job Object containment (`containment::windows::WindowsJobObject`),
  selected by `containment_for()` on Windows or `BLUT_CONTAINMENT=windows-job-object`.
  One job per run: `mem_max` (else `$MEMMAX`) becomes a tree-wide committed-memory
  cap (`JOB_OBJECT_LIMIT_JOB_MEMORY`; an allocation past it fails rather than
  killing the tree), `cancel` is `TerminateJobObject`, the peak is
  `PeakJobMemoryUsed`, and closing the job kills whatever is left in it.
  `mem_high` and `swap_max` are not mapped; `CapSpec` has no CPU field, so no
  CPU rate limit is set. CI-gated on `windows-latest`.
- `Containment::before_spawn` and `Containment::after_spawn` (provided,
  default no-op) and `containment::spawn_attached`, which calls both. On
  Windows, `before_spawn` starts the child suspended and `after_spawn` assigns
  it to the job before it runs, so use `spawn_attached`. A caller that spawns
  the wrapped command itself gets a running child outside the job (uncapped,
  not killed by cancel), and a warning naming `spawn_attached` when the run's
  teardown handle is dropped; it is never left suspended. A failed `spawn()`
  is returned as `TrainError::Io` (program as `path`, the OS error as
  `source`), so a caller can still tell a missing program from other failures.
- `containment::ContainedChild`: a spawned child together with its
  containment. It spawns through `spawn_attached`, keeps the backend and
  teardown handle until the child exits, reads the peak after exit
  (`peak_bytes`), and kills the whole tree on `kill_tree`, on
  `wait_or_cancel` when the token fires, or (Windows) when dropped.
- `LocalSystemd::spawn_contained` and `LocalSystemd::cap_spec`: spawn a local
  stage under `containment_for()` with the launcher's `mem_max`/`mem_high`/
  `swap_max` as the cap. On Windows this is the Job Object, so a local stage
  gets the memory cap, peak reporting and tree kill; `LocalSystemd::wrap`
  cannot express a Job Object as a command line and now says so, naming
  `spawn_contained`, instead of blaming a missing `systemd-run`.

#### Changed
- **Breaking (P2P API):** `p2p::transport::WireMessage` gains `Goodbye`, the
  orderly end of a session, and is now `#[non_exhaustive]` so later messages
  are not breaking. Code outside `blut` that matches on it needs a wildcard
  arm. This is the only finding `scripts/semver_checks.sh` accepts against
  0.2.0-alpha.1, recorded in `scripts/semver_exemptions.tsv`.

#### Fixed
- A mesh node served only the connections it accepted, so a peer it dialed
  could not send it anything back over that connection. It now serves every
  connection in both directions. It also handled requests one at a time per
  connection with no read timeout: a long task blocked every other request,
  and a stream opened and left silent blocked the connection forever. Each
  request now runs in its own task, 16 at a time per connection, with 30 s for
  the first byte and 300 s for the frame.
- A mesh node completed inbound handshakes one at a time. While one peer's
  handshake was slow, stalled or deliberately silent (up to the 10 s handshake
  bound), every other peer trying to connect waited behind it, and under load
  dials timed out. Handshakes now run concurrently, at most 64 at once.
- One malformed or too-new frame ended service of the whole connection. It
  now fails only its own stream, with an error reply.
- `p2p node --coordinator-pubkey` accepted only the 64-hex Ed25519 key; it now
  also takes the whole 128-hex `pubkey` line that `keys show` prints, as
  `--seed` does.
- The Slurm launcher's `sbatch` path (`SlurmLauncher::submit_async` and its
  `RemoteJob`) now works on a real cluster. Against a two-node Slurm 21.08
  cluster the previous code failed 7 of 8 live checks without accounting and 6
  of 8 with it:
  - Job state came only from `sacct`, which fails outright on a cluster
    without `slurmdbd` and prints nothing for a job it has not recorded yet, so
    `stream` gave up on every job straight after submitting it. State now comes
    from `scontrol show job`, with `sacct -X -P` only for a job the controller
    has purged; a transient query failure is retried for five minutes.
  - A multi-node batch job ran its command once, on the first node, with
    `NODE_RANK=0`. The command now runs as a job step on every task, each
    reading its own `NODE_RANK`.
  - A job that waited in the queue for an hour was reported as timed out while
    it was still queued. Streaming now waits until the job ends; the job's
    `--time` limit bounds it.
  - When Slurm reused a job id, the previous job's `slurm-<id>.out` was
    streamed as the new job's output. The log is now made absolute at submit
    time, honours `--output` and `--chdir` passed in `extra`, and is ignored
    until this job writes it.
  - `CANCELLED by <uid>`, `PREEMPTED`, `COMPLETING`, `REQUEUED` and the other
    states Slurm reports are recognised rather than ending the stream as
    unknown.
  - A job requeued after a node failure went back to waiting without a word.
    The stream now notes a requeue, suspension or hold, and anything other
    than ordinary queueing, once each with Slurm's reason, and notes when the
    job is running again.
  `tests/slurm_live.rs` holds the live checks.
- A `BLUT_SLURM_*` or `BLUT_RAY_NUM_GPUS` value that is not a positive integer
  (`BLUT_SLURM_NODES=two`) was silently ignored, so the job ran with the default
  allocation. `blut recipe run --launcher` now refuses it before any work starts.
- `SlurmLauncher::gpus` was documented as a per-node count; it is Slurm's
  `--gpus`, the job's total. The documentation now says so and points to
  `--gpus-per-node` for a per-node count.
- `EvalReport` artifacts can cross the stage boundary. Their free-form
  `metrics` (a `serde_json::Value`) could not be decoded from the engine's
  bincode transport, so every stage that produced one — any evaluation stage in
  any cookbook — failed at finalization with "artifact handle did not decode as
  the selected stage role", after its evaluation had already run. Binary
  encodings now carry the metrics as a JSON string; JSON is unchanged.
  `EvalReport::SCHEMA` is 2.
- The Ray launcher's job-status parser matched a line format Ray never emits,
  so it could never report success or failure. It now parses Ray 2.x output,
  and stops at `Status message:` so a failed job's log tail containing
  "succeeded", or a child job's `Status for job …: SUCCEEDED` line, cannot
  read as success.
- Enabling `s3` alongside `p2p` made rustls panic on the first QUIC
  connection ("Could not automatically determine the process-level
  CryptoProvider"), because `object_store/aws` pulls in a second provider.
  The P2P transport now builds its TLS configs with `ring` passed explicitly
  and never installs a process-wide provider, so an embedder that installs
  its own later is unaffected.
- `blut cancel` on a job whose stages run in the blut process (no trainer
  subprocess) printed "cancelled." and exited 0 while the job ran on to
  `done`. Each job now records the blut process executing it, and `cancel`
  stops that process through its own SIGTERM handler, escalating to SIGKILL
  after `--grace`. A process running several jobs (a sweep or backfill) is
  not stopped to cancel one of them; the refusal names the batch.
- `blut cancel` on a finished job rewrote `done` or `failed` as `cancelled`.
  It now reports that the job already finished and changes nothing.
- A job whose blut process was killed (SIGKILL, OOM killer, power loss), or
  that exited without being able to write its final state (a full disk),
  stayed `running` in `blut jobs` forever when no trainer subprocess had
  recorded a pid. It is now reported `failed`.
- `blut plan resume` on a job that is still running started a second executor
  in the same job directory, and when the scheduler lock refused it marked the
  live job `failed`. It now refuses with the running pid. A resume refused by
  admission or the scheduler lock no longer rewrites the job's state.
- Ctrl-C or SIGTERM during `blut plan resume` killed blut outright, leaving
  the job `running` and any trainer subprocess (which runs in its own session)
  orphaned. Resume now installs the same cancel handler as `recipe run`.
- `blut update` printed `cargo install --path /my%20dir` for a checkout whose
  path contains a space (cargo records it as a URL), and reinstalled without
  the features the binary was installed with, so `--yes` on a
  `--features cloud` install silently removed `blut cloud`. The path is now
  decoded and shell-quoted, and the feature selection recorded in
  `.crates2.json` is passed back to `cargo install`.
- A misspelled recipe or stage argument was dropped without a word: serde
  ignores unknown keys unless the args type opts out, so
  `--args '{"epoch": 50}'` against an `epochs` field trained on the default.
  Recipe args (`recipe run`, `--set`, sweeps, HPO) and stage args in
  `.toml`, `.json` and `.star` plans now refuse a key the args schema does not
  declare, naming the accepted keys. Schemas that admit extra keys (a
  flattened map) are unaffected. A `.toml` recipe also refuses unknown keys
  of its own, so `arg = {…}` for `args` is an error instead of a stage run
  with no arguments.
- Stage args in `.toml`, `.json` and `.star` plans were checked only when the
  executor reached each node, so `plan check` and `recipe declare` reported
  success for a plan whose last stage could not decode its args, and the
  earlier stages ran (for hours, in a training plan) before it failed. They
  are now checked when the plan is built.
- A plan node that omits `args` passed JSON `null`, which an args struct
  whose fields all have defaults rejects at run time. `null` and `{}` are
  now each tried in place of the other, as recipe args already were.
- `blut cache prune --max-gb=-1` (or `NaN`) cast the cap to 0 bytes and
  emptied the whole shared cache, then printed the cap it was given. A
  negative or non-finite cap is now refused, and so is an unparseable
  `LAMU_CACHE_MAX_GB`, which silently meant 50 GiB. `--max-gb 0` still
  empties the cache on purpose.
- `blut policy enable` printed a crontab line running `blut auto`, a verb
  `blut` does not have, so the advertised auto-trigger failed every 30
  minutes into its log. It now prints a line that gates on
  `blut sensor eval auto-train-policy` and runs a recipe the operator names,
  with paths shell-quoted.
- Error messages named commands that do not exist: `lamu-train jobs` and
  `lamu-train policy enable` (now `blut jobs`, `blut policy enable`), and
  `--allow-evict` when the scheduler lock is held (now: wait, or
  `blut cancel <job>`). "recipe not in catalog" now points at
  `blut recipe list`.
- On/off environment switches parsed inconsistently. `BLUT_NO_CONTAIN` and
  `BLUT_AUTO_REBUILD` were on whenever set, so `BLUT_NO_CONTAIN=0` switched
  memory containment off and `BLUT_AUTO_REBUILD=0` switched rebuild-and-re-exec
  on; `BLUT_KILL_ON_NAN` and `BLUT_STRICT_DECLARATIONS` accepted only `1`. All
  of them, with `BLUT_STRICT_ADVISORY`, now read `1/true/yes/on` as on and
  `0/false/no/off` or empty as off, and warn on anything else.
- Path variables (`LAMU_TRAIN_JOBS_DIR`, `BLUT_HOME`, `BLUT_DSL_BIN` and the
  other `*_DIR`/`*_PATH`/`*_DB` overrides) were read as UTF-8 strings, so a
  non-UTF-8 value was ignored without a word and jobs, caches and registries
  went to the default location instead. They are read as OS strings now,
  except `LAMU_TRAIN_JOBS_DIR` and `LAMU_TRAIN_DATA_DIR`, whose paths are
  recorded in JSON: a non-UTF-8 value there is refused, naming the variable.
- `blut log` printed nothing, with exit 0, for a job whose stages run
  in-process: it renders trainer progress only, and such a job records stage
  events instead. It now says so on stderr and points at `blut dag <job>`.
- `blut schedule install` checked only that `--args` was JSON, so args the
  recipe rejects installed a timer that failed every time it fired, visible
  only in the journal. The args are now compiled at install. The generated
  `ExecStart=` also left the binary path unquoted (a path with a space ran
  the wrong program) and used shell escaping, which systemd does not
  understand; `%` and `$` in args were open to systemd's specifier and
  variable expansion. Words are now quoted and escaped per systemd.syntax(7).
- `RayLauncher::submit_async` built its own `ray job submit` argv without
  `--entrypoint-num-gpus`, so an asynchronously submitted job reserved no GPU.
  Both paths now share one argument builder. A non-numeric
  `BLUT_RAY_NUM_GPUS` (or any `BLUT_SLURM_*` count) was dropped without a
  word; it is still ignored but now warns, and an empty `RAY_ADDRESS` (or
  other launcher setting) counts as unset instead of producing `--address=`.
- `recipe run --sweep … --dry-run` listed the expanded combos without
  compiling them, so a sweep whose every combo would fail (a misspelled
  `--sweep` key) dry-ran clean. Each combo is now resolved and compiled, as
  the single-run `--dry-run` already did, and the dry run fails if any would.
- `blut plan resume` on a job launched from a plan file (`recipe declare
  --run`, `plan run`) failed with a bare "No such file or directory". It now
  says such a job has no recipe to re-compile and must be launched again.
- The crate builds on Windows. `python_kill::graceful_kill_group` had no
  non-Unix definition, the run ledger's non-Unix lock fallback did not
  type-check, and `blut-notify` took its cursor lock with `flock`
  unconditionally (on Windows it now holds the lock file open with share
  mode 0).
- On Windows a checked run-ledger append was refused outright, so a promotion
  or clear could never win; it now takes an exclusive `LockFileEx` lock (on one
  byte far past the end, so concurrent readers are not blocked).
- On Windows a scheduler lock left by a dead process could never be reclaimed:
  liveness always answered "alive". It now asks the OS whether the pid has
  exited; a pid it cannot open for any other reason still counts as alive.
- `blut plan resume` dropped the job's `--launcher`, so a Slurm job resumed
  on the local machine; a multi-node one failed at once ("multi-node training
  needs MASTER_ADDR"). The launcher is now recorded with the job and restored
  on resume. Jobs recorded before this resume locally, as before.
- `blut p2p node --seed addr@key` accepted only the 64-hex Ed25519 key, and
  the whole `pubkey` line that `blut p2p keys show` prints (128 hex) failed with
  "Invalid input length". Both are accepted now. A pin mismatch no longer
  names `--coordinator-pubkey` when the key came from `--seed`.
- `blut p2p connect` checked only the identity (Ed25519) half of
  `--coordinator-pubkey`. With the right first half and a wrong second (X25519)
  half, a worker connected, ran the task, sealed the result to a key nobody
  holds, and exited 0; only the coordinator saw "failed to unseal". The
  coordinator's TLS certificate now also publishes its X25519 key, and the
  worker refuses a mismatch before any work, naming both keys. A coordinator
  from an earlier release publishes none and is not checked. Found on a real
  Nevada-to-France run.
- P2P sessions under hostile network conditions (found on emulated latency,
  loss, partition, NAT and clock skew between containers, and on a real
  Oregon-to-France run):
  - A worker exited about 30 s after the smoke coordinator. The coordinator
    exited without a close the worker reliably received, so the worker waited
    out the QUIC idle timeout. Coordinators now end each session with a
    `Goodbye` on a reliable stream, close with an application code, and wait
    (at most 5 s) for the close to go out. `p2p serve` does the same on Ctrl-C.
    The worker acknowledges the `Goodbye` and lets the coordinator close
    first, so neither side waits on a close the other never sent.
  - `p2p serve` never exited on Ctrl-C: once the endpoint closed, its accept
    loop spun without yielding, flooding the log with "QUIC endpoint closed".
  - An idle worker was disconnected after 30 s, and a session did not survive
    a 20 s partition even after it healed, because nothing was sent between the
    heal and the idle timeout. Every P2P connection now sends a keep-alive
    every 5 s; the idle timeout stays 30 s.
  - A worker that lost its coordinator (partition, crash) printed "coordinator
    connection closed." and exited 0. It now exits nonzero and says why, for
    example "timed out: nothing heard from the other side for 30s".
  - A worker whose clock ran ahead of the coordinator's read the task's
    absolute deadline as already passed, so any stage that yielded was killed
    with a hard-deadline failure. When the clocks disagree by more than 5 s the
    worker now uses the coordinator's relative budget and logs the skew.
  - A transfer abandoned on its deadline kept sending: `send_blob` returned
    once quinn had buffered a chunk, so the data went on being transmitted for
    nobody, and under congestion it held the connection's CLOSE frame back
    (quinn gates it behind pending stream data), so the worker again waited
    out the idle timeout. Each chunk now waits for the peer's acknowledgement
    and is reset if the transfer is abandoned; the worker sees "stream reset
    by peer" at once.
  - The coordinator's connect hint named its bind address (`0.0.0.0:9320`); it
    now prints `<this-host>:9320` for a wildcard bind.
  - Dial errors say what to check: an unanswered dial names the 30 s bound and
    the UDP port; a wrong `--coordinator-pubkey` names the presented and the
    pinned key instead of "ApplicationVerificationFailure"; a pubkey of the
    wrong length says 128 hex characters are expected; a lost transfer names
    the connection's close reason. `p2p connect` accepts a host name.
  - One failed handshake (a worker with the wrong pin, a port scanner) made
    `p2p serve --smoke-stage` exit; it now reports it and keeps waiting. The
    application handshake after QUIC connects is bounded to 10 s, so a silent
    client cannot hold the accept loop.

#### Security
- rustls-webpki 0.103.16 and webpki-roots / webpki-root-certs 1.0.10 in
  every lockfile, closing RUSTSEC-2026-0381, -0382 and -0383 (distrusted
  emSign intermediates could be trusted). `blut` now requires rustls-webpki
  0.103.16 or later.
- rustls 0.23.45 everywhere, closing RUSTSEC-2026-0285 (TLS 1.3 handshake
  messages accepted across encryption-level boundaries). `blut-tui`
  0.2.0-alpha.1 shipped a lockfile pinning 0.23.43, which `cargo install
  --locked blut-tui` would use; 0.2.0-alpha.2 does not.
- `faster-hex` floor raised to 0.10.1 in `blut` and `blut-types`, closing
  RUSTSEC-2026-0306 (the safe `hex_decode_unchecked` AVX2 path read past its
  input). Every committed lockfile now resolves 0.10.1.

## [0.2.0-alpha.1] — published 2026-08-27

Published to crates.io from two commits, recorded here because the tarballs are
the only place that pairing is visible: `blut`, `blut-types` and `blut-notify`
from `e34c557`; `blut-dsl` from `ffecee5` on 2026-09-06. `blut-graph-core` is
not part of this train and released separately as 0.3.0 from `e01f32f`.

### Changed
- **Version truth repair.** The package family is reset to
  `0.2.0-alpha.1`. The local 1.x tags are retained as internal milestone
  history; they were not crates.io releases. A real 1.0 remains gated on the
  M6 release train.
- **Public preview boundary.** `blut-types`, `blut`, and `blut-dsl` form the
  publishable preview. Deprecated worker and experimental operator crates are
  explicitly unpublished. Network object-store support is deferred; the cloud
  queue keeps its local-filesystem proof path.
- **MSRV.** Public preview crates now require and test Rust 1.88. The
  unpublished operator requires Rust 1.89.
- **Package hygiene.** Crate contents use a fail-closed allowlist; internal
  agent memory, deployment fixtures, and private host paths are excluded.

### Added
- **Typed dynamic DAGs (ADR 0078).** `blut recipe declare` now accepts a
  `.json` [`PlanSpec`](API.md) (arbitrary kind-checked DAG) and a `.star`
  Starlark script alongside the existing linear `.toml`. `PlanSpec` is the
  engine-native, versioned plan IR — also the door for a future Python SDK.
  - `CompiledPlan::from_erased_graph` extends the before-execution kind check
    from linear chains to arbitrary fork/merge DAGs.
  - **`map_output`** typed runtime fan-out: a stage whose output is a
    `ListOf<E>` fans out one sub-plan (template) per element, executed on the
    parallel executor's completion seam with cache-stable shard keys.
  - The Starlark front-end ships as a SEPARATE binary, `crates/blut-dsl`
    (`blut-dsl <script.star> --args <json>` → `PlanSpec` JSON), which the
    engine shells out to. `starlark` is kept out of the engine binary because
    it forces `serde_json/arbitrary_precision` — incompatible with the
    engine's internally-tagged enums under Cargo feature unification.
- **Runtime governance.** Tenant-namespaced cache and admission, capability
  RBAC, audited `SecretRef` handling, deployment/model registries, built-in
  fail-closed checks, typed connectors, model cards, provenance graphs, and
  run-diff reporting.
- **Scheduling and recovery.** GPU-aware per-device admission, per-node retry
  and timeout overrides, step-granular resume state, partition status cells,
  user-priority DAG scheduling, and opt-in auto-tune proposals.
- **Engine console.** Live run, broker, cache, lineage, mesh, privacy, recipe,
  and plan-builder views plus cookbook TUI extension hooks.
- **Public release gates.** Rustdoc with warnings denied, declared-MSRV builds,
  package-content checks, dependency/advisory/license policy, secret scanning,
  and in-tree public-example coverage.
- ADR 0094 eventing is complete: file-drop, threshold-spool, and cron triggers;
  signed/replay-safe webhooks; durable exact-admission acknowledgement; measured
  SLA freshness; and a rule-driven notification daemon with Slack, Discord,
  ntfy, SMTP, and exec sinks.

### Fixed
- P2P certificate pinning, signed-task argument coverage, authenticated receive
  ordering, encrypted blob transfer, dispatch races, and peer-registry
  persistence now fail closed.
- Cache atomic writes preserve `fsync` failures; containment cleans failed
  cgroup setup; lineage, tenant, registry, RBAC, connector, and auto-tune edge
  cases now preserve their safety invariants.
- Public documentation, packaged links, version claims, and rustdoc links match
  the library-only preview surface.
- Web job/status/SSE exports now fail closed for restricted tenants and unknown
  GETs no longer create job directories.
- SLA breach rows and webhook events deduplicate durably across repeated checks
  and daemon restarts.

### Security
- Deprecated worker job IDs are validated as flat ASCII identifiers at API and
  queue boundaries; duplicate submissions cannot overwrite files. Its
  plaintext prototype now refuses every non-loopback bind.
- Absolute source paths are no longer embedded by default. Local stale-source
  detection requires explicit `BLUT_EMBED_SRC_DIR=1` opt-in.
- Locked dependencies were updated for active RustSec findings. `bincode 1.3`
  remains temporarily under a documented unmaintained-only exception because
  replacement changes cache and P2P wire formats; migration is required before
  1.0.

## [1.0.0] — 2026-06-19 (historical internal milestone; never published)

This local milestone recorded the engine carve. It was not a public crates.io
release; the package version was later corrected to the `0.2.0-alpha.1`
development line. The architectural changes below remain historical facts.

### Changed
- **License: AGPL-3.0-or-later** (with a commercial license offered separately).
  Per-file SPDX headers on every source file; the canonical AGPL text in `LICENSE`.
- **Interactive TUI cockpit ships (default-on `tui` feature).** Bare `blut`
  opens a ratatui cockpit whose panels read the engine's OWN state — jobs, log,
  run DAG (`graph_snapshot`), lineage/provenance, artifacts, run history,
  metric leaderboard, compare, run metrics, and a registry-driven recipe
  catalog — instead of any domain file convention. `--no-default-features`
  drops `ratatui`/`crossterm`/`fuzzy-matcher` for a lean CLI-only binary (bare
  `blut` then prints help). The cockpit is fully domain-clean and covered by a
  headless render/interaction test harness (`tui --check` + 57 unit tests).
- **Proposed stable surface contract.** This milestone drafted the future 1.0
  additive-only contract; the current preview terms live in `API.md`.

### Removed
- The bundled generic-LLM cookbook (concrete stages + lamu/hf backends + the
  Python payload) — extracted to a separate `blut-backends` crate. The engine
  ships zero concrete stages/recipes/backends and zero Python.
- The `lerna` git-dependency (the sole `cargo publish` blocker) — replaced by a
  native, Hydra-compatible `config::hydra` compose module (serde_yaml only).
- The `meta_repo_root()` meta-repo assumption — the engine no longer assumes it
  lives inside a parent repo; meta-repo detection moved to the cookbook.

### Added
- `examples/first_cookbook.rs` — a runnable end-to-end demo (typed stages → plan
  → executor → content-addressed cache hit), doubling as an integration test.
- Off-systemd graceful degrade: containment falls back to a bare spawn (with a
  warning) when `systemd-run` is absent or `BLUT_NO_CONTAIN` is set.
- `run_contained.sh` embedded via `include_str!` so containment works from a
  clean install with no repo-layout dependency.
- A `macos-latest` CI compile-check; a `tui`-feature CI lint/test pass.
- crates.io publish hygiene: a trimmed package (`exclude` of dev artifacts) plus
  `homepage`/`documentation` metadata.

## [0.11.0] — 2026-06-17

**Feature-complete milestone (pre-1.0, ADR 0044).** This release lands the last
permitted breaking core edits before the optimization gate and 1.0.0 — all of
the BLUT-API phases A–G plus the cookbook taxonomy rebuild.

*Version note.* A forward minor bump for breaking pre-1.0 changes (semver 0.x).
The "feature-complete, pre-optimization" milestone semantics live in the 1.0
charter (ADR 0044), not in the version integer — `v0.10.0` was already
published, so the milestone moves forward rather than down to a `0.9.0` marker.

### Added

#### Cookbook taxonomy + ingredient registry (ADR 0055)

- **Course** — `RecipeCategory` renamed to `Course`, the culinary layer in
  BLUT ▸ Cookbook ▸ Course ▸ Recipe ▸ Ingredient, with new `Pretraining` and
  `Gate` variants and a compiler-forced exhaustive `order()` driving the TUI menu
  sort. `pub type RecipeCategory = Course` is kept as a transitional alias.
- **Ingredient registry** — `IngredientSpec` + a fail-closed
  `build_ingredient(kind, name, cfg, **extra)` over 13 kinds (data / sampler /
  preprocess / model / forward / loss / optimizer / scheduler / step / ema /
  eval / checkpoint / logging), generalizing the lamquant cookbook's optimizer registry. Each
  spec coerces a frozen dataclass config and declares whether its selection
  changes the cached artifact (`cache_relevant`).
- **Trainer decomposition** — the canonical trainers' sub-stages are extracted
  into byte-identical ingredients (optimizer construction, the WSD scheduler,
  EMA, the QAT generator step, the shared SNN SSM step, the joint / 4-state / MAE
  / teacher losses, the joint + 4-state evals, atomic-save / manager /
  durable-resume checkpointing, and the LMA data adapters), and all five canon
  trainers (`train_l3_teacher`, `pretrain_mae`, `pretrain_ssl_tueg`,
  `train_4state_controller`, `train_joint`) call `build_ingredient` instead of
  inlining the primitive.

#### Durable + auto resume (Phase D)

- **Durable resume.** A killed training run no longer restarts from scratch. The
  orchestrator owns a crash-gated *policy* (`framework::resume`): a stable
  per-config resume directory keyed on the stage cache key, a `state.json`
  run-state marker with a heartbeat, and a 5-row decision (resume an in-process
  retry or a crashed prior run; refuse a live concurrent run; start fresh
  otherwise). The trainer owns the *mechanics* (`durable_resume.py`): atomic,
  prev-rotated recovery checkpoints at each validation embedding the optimizer +
  RNG state, and a `--resume` that restores model + **optimizer** + RNG (a
  continuous loss curve, no cold-optimizer dip). Covers in-process OOM retry,
  cross-invocation re-run after a crash, and clean optimizer resume. A
  `no_resume` recipe arg forces a fresh start. (Epoch-boundary granularity;
  mid-epoch dataloader-position resume remains out of scope.)
- **Auto-resume on retry** — a retried stage reuses `decide_resume`; on
  attempt ≥ 2 with the same run id the decision is deterministically `Resume` and
  the trainer is relaunched with `--resume`.
- **`StageError::Diverged`** — a new transient, retryable error; a `KillOnNaN`
  divergence is reclassified as `Diverged`, so a NaN kill becomes a bounded
  retry → auto-resume instead of a hard failure.
- **Stage hooks** — defaulted `preflight` / `resume_handle` / `divergence_check`
  methods on the `Stage` trait, mirrored on the dyn shim (zero ripple to existing
  `impl Stage`).

#### Hyperparameter optimization

- Search space + samplers, `blut hpo run` fan-out, a median/percentile early-stop
  scheduler, **ASHA** async successive halving, **PBT**, a **TPE** Parzen-window
  sampler, trial tracking with `blut hpo show` / `best`, `Control::Spawn` runtime
  sub-plan injection, and a queryable graph backend behind `blut dag`.

#### Metric store + GPU saturation (Phase E)

- A queryable metric store — additive `metrics` / `gauges` tables folded from
  `status.jsonl` at run-end — with `blut compare A B`; a live GPU-saturation
  sampler recording `gpu_util / mem / temp / power` per run, deriving the
  `gpu_saturation` / `gpu_wasted` headline numbers with a starvation sentinel; and
  a per-epoch `BLUT_METRIC` val_r line surfaced as a `StageStep`.

#### Partitions, declarative recipes, sensors, scheduler (Phase G)

- A Dagster-class partition primitive with `blut partition {define,list,status,
  backfill}`; a `.toml` declarative-recipe engine over an erased stage registry;
  lineage **freshness** (flag outputs stale vs code/data drift); **named sensors**
  (the resume policy reconciled as a `Sensor`); and a per-device parallel backfill
  scheduler with multi-GPU locks (one cell per GPU).

#### Schema, TUI, launcher

- Schema-preflight args validation (`recipe show` lists typed fields; bad-type
  args rejected pre-dispatch); a real `blut tui --check` flag; in-TUI arg
  validation + auto-focus on the launched job's log; a `Launcher::capacity()`
  device probe.

### Changed

- **`code_sha` in the cache key (one-time global cache bust).** Stage cache keys
  and the nondeterministic-output fingerprint now fold a `code_sha` (cookbook git
  SHA ‖ resolved script content hash), so editing a trainer re-runs the stage
  instead of serving a stale checkpoint. Key tag bumped `v1 → v2` — a one-time
  global invalidation; pre-1.0, no migration is owed.
- Build hash re-stamped on commits, not only branch switches.
- Sequestered 15 dead scripts + 5 tests to `deprecated/`, relocated the optimizer
  modules under `lamquant/ingredients/optimizers/`, and retired the archived
  mamba-SNN + per-arch student trainers.

### Fixed

- `blut footprint list|forget` (audited calibration heal); the warm fork pool
  sized to the measured ~8 G/worker peak; per-worker peak-RSS logging
  (`LAMQUANT_RSS_DEBUG`); recovery checkpoints load with `weights_only=False`; and
  assorted HPO / executor / partition / scheduler review hardening.

## [0.10.0] — 2026-06-12

First tagged release. The engine has graduated from the early `0.1` prototype
to a memory-admitting, parallel DAG orchestrator with a distributed launch
seam, run lineage, and declarative scheduling.

### Highlights

- **Memory-admission resource broker (ADR 0046).** Every memory-spending
  stage runs inside a cgroup-capped systemd unit sized from a *scaling*
  footprint model, gated by a live admission probe. A wrong (too-small)
  estimate is caught by the cgroup as a clean unit kill — never the OS OOM
  killer taking the host.
- **Parallel DAG execution.** The `ParallelExecutor` runs independent stages
  concurrently (the long-missing piece), with capacity-aware memory admission
  so concurrency never overcommits the box.

### Added

- **Resource broker / footprint model** — system probe, conservative-high
  scaling RAM estimate (`workers × prefetch + tier + latent + batch + in_ch`),
  and a fail-closed admission gate that refuses or right-sizes a run against
  live free RAM (slice-1).
- **Calibration store** — measured cgroup peaks are recorded and MAX-merged per
  config key so the broker stops over-refusing the conservative estimate
  (slice-2); an OOM records an `OomCorrected` lower bound that the next
  admission **escalates** (self-heal), box-fit clamped so an escalation can
  never push the cgroup past the host.
- **Self-healing OOM retry** — `RetryOn::OutOfMemoryOnly`: an OOM-killed stage
  re-admits at the escalated cap on retry instead of re-sitting on the same
  failing cap.
- **Capacity-aware parallel admission** — the parallel executor reserves each
  stage's footprint before scheduling it concurrently.
- **`in_ch` (input-channel) footprint term** — a 168-channel fullband run is no
  longer billed like a 21-channel L3 run (the under-bill that caused
  admit-then-cgroup-kill on every fullband launch).
- **Distributed launch seam** — `blut … --launcher local|slurm|ray`. A
  backend-agnostic `WrappedCommand` + `LaunchTarget` routes a train stage to a
  cluster (which owns its own memory); `Local` keeps the cgroup-contained
  this-box path byte-identical.
- **LineageDB** — an embedded, rebuildable SQLite index of every run with git +
  hardware provenance captured on completion; `blut lineage trace <hash>` /
  `reindex`.
- **Declarative recipe schedules** — `blut`-managed systemd timers install
  recurring recipe runs (charset-validated unit names).
- **`register_recipe!` macro** + `schema_of` / `compile_erased` helpers for
  registering cookbook recipes with typed args.
- **Runtime DAG mutation** — `KILL-on-NaN` branch pruning: a stage emitting NaN
  cancels its branch + descendants and frees the GPU while sibling branches
  continue (a no-op policy path is byte-identical to static execution).
- **Subprocess liveness watchdog + heartbeat**, per-stage **retry policy** and
  **soft/hard timeouts**.
- **CLI** — `--json` output flags, `blut runs diff`, cache-stats + artifact
  inspection, and a **build-commit stamp** (`blut --version` →
  `0.10.0+<commit>[-dirty]`) with a **stale-binary warning** at startup when the
  source tree has moved past the running binary (the "git pull, forgot
  `cargo install --force`" trap).

### Fixed

- Footprint drivers are now the single cross-crate source of truth, fixing a
  calibration key-parity bug where the CLI (RESOLVE) and the stage (RECORD)
  keyed differently and the calibration never hit.
- The warm fullband-cache precompute stage (`lamquant_warm_fb_cache`, cookbook)
  was the last uncontained stage — it forked a worker pool under a flat
  reservation and could OOM the **box**. It now runs contained, sized from a
  dedicated fork-pool model, box-fit clamped, with its worker count pinned to
  the billed cap; a warm OOM is non-fatal (the contained trainer re-decodes).
- Footprint right-sized to the measured envelope (tier-3 ~35G → ~23G) so the
  broker stops over-refusing; honest per-worker term + conservative worker cap.
- Numerous review-driven hardening fixes across the broker, executor, launcher,
  and lineage paths (see commit history).

### Known limitations

- **No mid-epoch durable resume yet** (BLUT-API Phase D). Stages retry on OOM,
  but a killed run restarts from scratch rather than resuming a checkpoint. This
  does not block normal runs.
- **Warm fork-pool sizing is clamped against total box RAM, not live-free
  RAM.** On a heavily loaded box the warm default may not complete (the run
  falls back to a slower decode-bound path and warns you to lower the worker
  count). Tune it down per run where needed.
- The LamQuant python payload still lives under this crate's `python/`
  transitionally; it moves to `blut-lamquant` in a later migration.

[Unreleased]: https://github.com/Quitetall/blut/commits/main
