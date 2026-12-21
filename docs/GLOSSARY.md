# Glossary

One short definition per word BLUT uses for something you work with. Each entry
names where the thing lives in the code or on disk. docs/EXPERIMENTS.md §2 has
the longer experiment vocabulary (suite, metric policy, look, preflight), and
[docs/CLI.md](CLI.md) says which command to use when two sound alike.

## How the pieces fit

```text
Stage  ->  Recipe / Plan  ->  Cookbook  ->  BLUT
 one        a typed DAG of     a pack of      the engine: loads cookbooks
 step       stages, with args  stages and     into a catalog, runs plans as
                               recipes        jobs, records runs
```

A stage is one step. A plan wires stages into a DAG; a recipe is a named plan
builder with typed arguments. A cookbook ships stages and recipes for one
domain. The engine loads cookbooks into its catalog and runs a recipe's plan,
or any plan, as a job.

## Building blocks

| Term | Definition | Where |
|---|---|---|
| **Stage** | One unit of work with a typed input, output and arguments (`Input -> Output`). The engine caches its output by content. | `framework::Stage`; `blut catalog export` lists them |
| **Plan** | A DAG of stages with their arguments. Wrong wiring fails to compile (typed `Plan`) or fails `plan check` (a PlanSpec file). | `framework::Plan`, `CompiledPlan`; `framework::PlanSpec` for JSON plans; `blut plan check\|run` |
| **Recipe** | A named, argument-driven builder of one plan. `blut recipe run NAME` compiles it and runs the plan. | `recipes::Recipe`, `register_recipe!`, `RecipeDef`; `.toml` recipes in a cookbook |
| **Cookbook** | A domain pack: stages, recipes, artifact kinds and, optionally, eval suites, metric definitions and a TUI. Either compiled into a binary (a crate that implements `framework::Cookbook`) or a folder with a `blut-cookbook.toml` whose nodes run as separate processes. | `framework::Cookbook`; docs/COOKBOOK_FORMAT.md; `blut cookbook` |
| **Catalog** | The cookbooks a binary has loaded and the stages and recipes they offer. Called the registry before 0.4. Not the dataset catalog (`blut dataset catalog`), which is a read-only index of registered datasets. | `framework::Catalog`; `blut catalog export\|check` |

Two words from older releases are still public types, and nothing else:

- `recipes::Course` (alias `RecipeCategory`) is the category a recipe is listed
  under in `blut recipe list` and the TUI: data prep, pretrain, train, eval,
  gate, export, pipeline or user. It is a tag on the recipe, not a layer of
  its own.
- `framework::Ingredient` is one row of `Catalog::ingredient_palette()`: a
  stage with its cookbook and its input and output kinds, as the TUI's plan
  builder lists them. An "ingredient" is a stage, and the `done — N
  ingredients` line a run prints counts stages.

## Running things

| Term | Definition | Where |
|---|---|---|
| **Job** | One launch: a `blut run`, `recipe run` or `plan run`, with its own id and directory of state, logs and outputs. A job runs one plan. | `<jobs dir>/<job id>/`; `blut jobs`, `blut logs`, `blut cancel`, `blut pause` |
| **Run** | A training or evaluation run as a record: what ran, with which config and code, and how it ended. A recipe, plan or trial job writes one to the run ledger; a bare `blut run` writes none. `run://<recipe>/<run>` names one in the lineage index (`experiment://` before 0.4). | `run_ledger` (`run-ledger.jsonl`); `blut runs`, `blut ledger`, `blut compare` |
| **Pool** | A named set of slots in `broker.toml` (`[pools.<name>] slots = N`). A node that names a pool waits for a free slot. Use one for anything scarcer than CPU and RAM: a licence, a build lock, a device. | `--pool NAME`, `--needs pool=NAME`; `blut queue pools` |
| **Class** | How urgent a launch is to the host queue: `interactive`, `ci` or `batch`. It sets the order in which waiting nodes are admitted and, with `[queue.slices]` and `[queue.class.<class>]`, the systemd slice and unit settings a node runs under. Default: `interactive` at a terminal, else `batch`. | `--class`; `[queue]` in `broker.toml`; docs/GENERAL_RUNNER.md, docs/HOST_SCHEDULING.md |
| **Tenant** | Whose data a command works on: `project` or `project/domain`, `default` when not given. Cache entries, registry and lineage records, the RAM sub-envelope and the privacy rules are kept per tenant. A tenant named `clinical` or `restricted` is restricted data: it never leaves the host and is left out of remote and web views. | `--tenant`; `blut_types::tenant::Tenant` |

**Tenant and class are independent.** A tenant scopes data: which cache,
records and privacy rules a launch uses. A class schedules work: when a node is
admitted on this host and under which slice. A `clinical` job can be
`interactive` or `batch`; changing its class never lets its data leave the
host, and changing its tenant never moves it in the queue. The one place the
two meet is RAM: the tenant's sub-envelope is reserved once per launch, and the
host queue admits each node's declared RAM against the host's capacity, a
separate account. Fair share between projects (`[queue.fair_share]`) uses the
launch's `--project`, which is a scheduling name, not a tenant.

## Experiments

| Term | Definition | Where |
|---|---|---|
| **Experiment** | A target (a recipe, a script or a command), a model name, a benchmark suite, a metric policy and a promotion policy, declared in `experiment.toml`. It answers one question: is this change better than the current model? | `blut exp init`; `exp::spec` |
| **Arm** | A challenger: a changed config or script with a stated hypothesis, identified by its experiment and config fingerprint. Its parent is the champion unless stated otherwise. A control arm is scored and reported but never promoted. | `arms/<arm>.toml`; `blut exp arm` |
| **Trial** | One arm trained with one seed, then scored on the suite. An arm's verdict pools its trials. | `blut exp submit`; `exp::trial`, `exp::driver` |
| **Champion** | The model the experiment's `@champion` alias points at, with the config and suite it was scored on. Only `blut exp` moves it. | `blut exp champion show\|set`; `model://<name>@champion` |
| **Scorecard** | One checkpoint measured on one suite: a value per metric and, for paired tests, a value per item. A measurement, not a record of a job. | `exp::scorecard`; docs/SCORECARD.md |
| **Verdict** | The comparison of an arm with the champion on their scorecards: promote, reject, indeterminate or not comparable. The promotion policy (`auto` or `approve`) decides whether a promote verdict moves the champion. | `blut exp verdict`; `blut_stats::evaluate` |
| **Model alias** | A named pointer to a registered checkpoint: `model://<name>@<alias>`. `@champion` and `@arm.*` are reserved for `blut exp`; governed aliases such as `@prod` move only with a passing gate; any other alias moves with `blut model promote`. Every move is kept in the alias's history. | `model_registry`; `blut model list\|show\|resolve\|history\|promote` |
