# Which command

Some BLUT commands sound alike. This page says which one to use. The terms are
defined in [GLOSSARY.md](GLOSSARY.md); docs/EXPERIMENTS.md §2 (Vocabulary) has
the longer experiment vocabulary.

## Comparing runs

| You want to… | Use | What it reads |
|---|---|---|
| see how two runs you name by job id differ | `blut compare <jobA> <jobB> [--all] [--json]` | each job's launch args (`recipe.json`, or `spec.json` for old jobs), its outcome, its final metrics from the metric store with Δ(B−A), and GPU saturation |
| compare the two newest runs of a recipe or campaign | `blut compare --by recipe <recipe> [--tenant T]` | the lineage index, for that tenant |
| decide whether an experiment's arm beats its champion | `blut exp verdict <exp> <arm>` | the arm's scorecards on the experiment's benchmark suite, judged under its metric policy |
| ask whether two configurations differ by more than seed noise, from the run ledger | `blut exp ledger compare <experiment> <baseline> <candidate> --metric M` | `run_ended` metrics in `run-ledger.jsonl`, grouped by config fingerprint |
| see the lineage difference of two runs (fingerprints, input hashes, gate outcome) | `blut compare --by lineage <runA> <runB>` | the lineage index |
| read one run's best value and trajectory of a metric | `blut results <job> [--metric M]` | the metric store |

`blut compare` is the one command for comparing runs. Before 0.4 its first
half was `blut runs diff`; that spelling is now refused with exit 2 and a
message naming `blut compare`. `--by recipe NAME` compares a recipe's two
latest runs, and `--by lineage A B` the lineage of two runs. The `--json`
object keeps the `left`, `right` and `diff` fields `runs diff --json` had, and adds
`metrics` (one `{metric, a, b, delta}` per metric) and `gpu_saturation`.

`blut exp verdict` is different in kind. Two runs can differ by chance, so a
verdict compares an arm with the champion only under a declared metric policy,
and it can come back indeterminate. Use `compare` to look, and `exp verdict` to
decide.

## Which metric

The engine names no metric of its own. `blut results` and `blut hpo run` use
`--metric` when it is given. Otherwise they use the primary metric that the
recipe's cookbook declares with `Cookbook::primary_metric`. When there is
neither, the command fails and says so. `blut results` also lists the metrics
the run recorded.

The direction (is higher better?) works the same way:
- `blut results`: `--maximize` or `--minimize` wins. Otherwise it uses the
  direction a cookbook's `metric_defs` gives for the metric. Otherwise a name
  heuristic decides: a loss- or error-shaped name is minimized, and anything
  else is maximized.
- `blut hpo run`: `--mode` wins. Otherwise it uses the cookbook's direction.
  Otherwise it maximizes.

## Searching over hyperparameters

| You want to… | Use | What you get |
|---|---|---|
| tune one recipe's arguments for one objective, with early stopping | `blut hpo run <recipe> --param … [--metric M]` | one HPO job. Its trials run as parallel nodes of one plan. `blut hpo show` ranks them and `blut hpo best` prints the winning overlay |
| trade off several objectives | `blut study run <study.toml>` | the same HPO launch path, with the objectives declared in a spec file. It reports the Pareto front instead of one winner |
| try candidate configurations as arms of an experiment, so each one gets a verdict against the champion | `blut exp arm sweep <exp> --hypothesis WHY (--sweep k=a,b \| --space FILE --algo ALGO)` | arms of the experiment. A sweep only makes arms; their trials, scorecards and verdicts follow the experiment's rules |

The three stay separate. `hpo` and `study` find good settings. `exp arm sweep`
turns candidate settings into arms that must earn a verdict before anything is
promoted. To bring a good HPO trial into an experiment, use
`blut exp arm import`.

## Output for scripts: `--json`

The commands that list or show state, and the commands that run a job, take
`--json`. The output is one object whose `schema` key names its shape,
`blut.<noun>/v<major>`; the table below lists them, and API.md ("The
`--json` envelope") describes the payloads of the main ones.

| You want to… | Use |
|---|---|
| list jobs | `blut jobs --json` (`{"schema": "blut.jobs/v1", "jobs": [...]}`) |
| check one job | `blut jobs --id <ID> --json` (`blut.job/v1`) |
| start a job from a script and learn its id and how it ended | `blut run --json -- CMD`, `blut recipe run NAME --json`, `blut plan run SPEC --json`: the last line of stdout is `{"schema": "blut.run-result/v1", "job_id": ..., "state": ...}` |

A job's training fields (`last_step`, `last_loss`, `final_loss`) are absent
when the job reports none, as for a shell command.

`--json` is a shared flag, as are `-y/--yes`, `-q/--quiet`, `-v/--verbose` and
`--color`: each goes before or after the command name. A command with no JSON
output refuses `--json` (exit 2). Under `--json` an error is one
`blut.error/v1` object on stdout, `{"schema", "code", "message", "hint"?,
"remedy"?}`, argument errors included; `blut: error: …` goes to stderr either
way. The exit codes are listed at the end of `blut --help`. The rules behind
all of this are in [CLI_STANDARD.md](CLI_STANDARD.md).

### Every `--json` output

Every command that prints data takes `--json`, and so does every command that
changes state and reports what it did (a `*-result` object). Each prints one
object whose first key is `schema`; `blut logs --json` prints JSON lines, each
an object with its own `schema`. A run command prints its stages' output, then
`blut.run-result/v1` as the last line, also when the run fails or is refused.
A command that fails before it has printed its object prints one
`blut.error/v1` object instead. A test runs every command below against a
scratch state and checks this (`src/cli/json_schema_tests.rs`), and it fails
when a new command is in none of its tables.

| Command | Schema |
|---|---|
| `run`, `recipe run`, `recipe declare --run`, `plan run`, `plan resume`, `cookbook run`, `hpo run`, `study run` | `blut.run-result/v1` |
| `jobs` | `blut.jobs/v1`; with `--id`, `blut.job/v1` |
| `logs` | JSON lines: `blut.progress/v1` (a trainer's progress update), else `blut.log-line/v1` (a line a stage wrote) |
| `status` | `blut.status/v1` |
| `cancel` | `blut.cancel-result/v1` |
| `pause`, `resume` | `blut.pause-result/v1`, `blut.resume-result/v1` |
| `recipe list`, `recipe show` | `blut.recipes/v1`, `blut.recipe/v1` |
| `recipe partition list`, `status`, `define`, `backfill` | `blut.partitions/v1`, `blut.partition-status/v1`, `blut.partition-define-result/v1`, `blut.partition-backfill-result/v1` |
| `plan check`, `plan inspect`, `plan history` | `blut.plan-check/v1`, `blut.plan-graph/v1`, `blut.plan-history/v1` |
| `plan publish`, `plan promote`, `plan rollback` | `blut.plan-publish-result/v1`, `blut.plan-promote-result/v1`, `blut.plan-rollback-result/v1` |
| `exp ledger list`, `show`, `compare`, `verify` | `blut.ledger-runs/v1`, `blut.ledger-run/v1`, `blut.ledger-compare/v1`, `blut.ledger-verify/v1` |
| `exp ledger mark-canonical`, `gc` | `blut.ledger-mark-canonical-result/v1`, `blut.ledger-gc-result/v1` |
| `exp init`, `exp list`, `exp board`, `exp curves` | `blut.exp-init/v1`, `blut.exp-list/v1`, `blut.exp-board/v1`, `blut.exp-curves/v1` |
| `exp arm new`, `exp arm rebase`, `exp arm import` | `blut.arm-new/v1` |
| `exp arm check` | `blut.arm-resolved/v1` |
| `exp arm list`, `show`, `diff` | `blut.arm-list/v1`, `blut.arm-show/v1`, `blut.arm-diff/v1` |
| `exp arm kill`, `park`, `revive` | `blut.arm-state-result/v1` |
| `exp arm sweep` | `blut.arm-sweep/v1` |
| `exp submit` | `blut.exp-submit/v1` |
| `exp approve`, `cancel`, `pause`, `unpause`, `resume` | `blut.exp-approve-result/v1`, `blut.exp-cancel-result/v1`, `blut.exp-pause-result/v1`, `blut.exp-unpause-result/v1`, `blut.exp-resume-result/v1` |
| `exp trial plan` | `blut.exp-trial-plan/v1` |
| `exp champion set`, `rescore`, `replicate` | `blut.exp-champion-queued/v1` |
| `exp champion show` | `blut.exp-champion/v1` |
| `exp use`, `exp card` | `blut.exp-use/v1`, `blut.model-card/v1` |
| `exp promote`, `reject`, `rollback` | `blut.exp-promote-result/v1`, `blut.exp-reject-result/v1`, `blut.exp-rollback-result/v1` |
| `exp verdict` | `blut.exp-verdict/v1`; with `--recompute`, `blut.exp-verdict-recompute/v1` |
| `exp score`, `exp link`, `exp reconcile` | `blut.exp-score-result/v1`, `blut.exp-link-result/v1`, `blut.exp-reconcile/v1` |
| `hpo show`, `hpo best` | `blut.hpo-study/v1`, `blut.hpo-best/v1` |
| `study report` | `blut.study-report/v1` |
| `cookbook list`, `show`, `check` | `blut.cookbooks/v1`, `blut.cookbook/v1`, `blut.cookbook-check/v1` |
| `cookbook add`, `update`, `remove` | `blut.cookbook-add-result/v1`, `blut.cookbook-update-result/v1`, `blut.cookbook-remove-result/v1` |
| `catalog export`, `check`, `errors`, `connectors` | `blut.catalog/v1`, `blut.catalog-check/v1`, `blut.error-domains/v1`, `blut.connectors/v1` |
| `compare` | `blut.compare/v1`; `--by lineage`, `blut.lineage-diff/v1`; `--by recipe`, `blut.compare-recipe/v1` |
| `results` | `blut.results/v1`; `--checks`, `blut.results-checks/v1`; `--errors`, `blut.results-errors/v1` |
| `dag` | `blut.dag/v1` |
| `lineage show`, `trace`, `graph`, `card` | `blut.lineage/v1`, `blut.lineage-trace/v1`, `blut.lineage-graph/v1`, `blut.model-card/v1` |
| `lineage resolve`, `freshness`, `reindex` | `blut.lineage-resolve/v1`, `blut.lineage-freshness/v1`, `blut.lineage-reindex-result/v1` |
| `export names` | `blut.export-names/v1` |
| `model list`, `show`, `resolve`, `history` | `blut.models/v1`, `blut.model/v1`, `blut.model-resolve/v1`, `blut.model-history/v1` |
| `model register`, `promote`, `rollback` | `blut.model-register-result/v1`, `blut.model-promote-result/v1`, `blut.model-rollback-result/v1` |
| `artifact ls`, `artifact inspect` | `blut.artifacts/v1`, `blut.artifact/v1` |
| `dataset ingest list`, `show`, `add`, `rm` | `blut.datasets/v1`, `blut.dataset/v1`, `blut.dataset-add-result/v1`, `blut.dataset-rm-result/v1` |
| `dataset pin`, `resolve`, `licences` | `blut.dataset-pin-result/v1`, `blut.dataset-binding/v1`, `blut.dataset-licences/v1` |
| `dataset catalog rebuild`, `search`, `show`, `tag` | `blut.catalog-rebuild-result/v1`, `blut.catalog-search/v1`, `blut.catalog-entry/v1`, `blut.catalog-tag-result/v1` |
| `queue status`, `estimate`, `history`, `simulate` | `blut.queue/v1`, `blut.queue-estimate/v1`, `blut.queue-history/v1`, `blut.queue-sim/v1` |
| `queue pools`, `hosts`, `rules` | `blut.queue-pools/v1`, `blut.queue-hosts/v1`, `blut.queue-rules/v1`; `rules --explain` or `--eval`, `blut.queue-rules-check/v1` |
| `queue gc`, `recover`, `tick`, `prune-jobs` | `blut.queue-gc-result/v1`, `blut.queue-recover/v1`, `blut.queue-tick/v1`, `blut.queue-prune-jobs/v1` |
| `queue install-recovery` | `blut.queue-install-recovery-result/v1` |
| `queue outside list` (hidden) | `blut.outside-jobs/v1` |
| `queue footprint list`, `forget` | `blut.footprints/v1`, `blut.footprint-forget-result/v1` |
| `node show`, `node calibrate` | `blut.node/v1` |
| `cluster status`, `cluster leave` (`p2p` builds) | `blut.cluster-status/v1`, `blut.cluster-leave-result/v1` |
| `p2p keys generate`, `p2p keys show`, `p2p peers list` (`p2p` builds) | `blut.peer-key/v1`, `blut.peers/v1` |
| `p2p keys rotate`, `p2p peers rotate` (`p2p` builds) | `blut.key-rotation/v1`, `blut.key-rotation-accepted/v1` |
| `host show` | `blut.host/v1` |
| `host setup` | `blut.host-setup-plan/v1`; `--apply`, `blut.host-setup-apply/v1`; `--undo`, `blut.host-setup-undo/v1` |
| `host presence show`, `set`, `clear` | `blut.presence-show/v1`, `blut.presence-set-result/v1`, `blut.presence-clear-result/v1` |
| `schedule list`, `install`, `uninstall` | `blut.schedules/v1`, `blut.schedule-install-result/v1`, `blut.schedule-uninstall-result/v1` |
| `schedule policy show`, `enable`, `disable` | `blut.policy/v1`, `blut.policy-result/v1` |
| `schedule sensor list`, `eval`, `schedule sla check` | `blut.sensors/v1`, `blut.sensor-eval/v1`, `blut.sla-check/v1` |
| `init`, `doctor`, `update` | `blut.init/v1`, `blut.doctor/v1`, `blut.update/v1` |
| `config path`, `config show` | `blut.config-path/v1`, `blut.config/v1` |
| `cache show`, `stats`, `prune` | `blut.cache/v1`, `blut.cache-stats/v1`, `blut.cache-prune-result/v1` |
| any command, on an error | `blut.error/v1` |

Commands without `--json`, which refuse it: `tui`, `queue view` and `exp
watch` (views for a terminal; `queue status --json` and `exp board --json`
print their data), `exp try` (it runs `arm new`, `submit` and `watch`, which
each take `--json`), `exp trial run` (it drives one trial for the unit that
runs it), `queue trace export` (it writes a trace file, JSON lines of
`blut.trace/v1`), `queue outside wait`, `queue outside run` and `queue outside
end` (the slot wrappers' plumbing; they print nothing), `schedule daemon`, `cluster join`, `p2p serve`, `p2p
connect`, `p2p node` and `cloud worker` (they serve until stopped), `p2p peers
trust`, `p2p peers remove`, `cloud smoke`, `cloud queue`, `completions` and
`man`. The box owner's `blut export` commands (`export why`, `export audit`,
`export rejudge`, `export attest`, `export sweep`, `export migrate` and
`export open-root add`, `rm` and `list`) are local owner acts, and print
for the owner alone (docs/EXPORT_BOUNDARY.md §11, §12). `export names`, the
question the track sidecar asks, is local too, and takes `--json`.

## Setting up and checking an install

| You want to… | Use |
|---|---|
| set up a new machine | `blut init`: writes a commented default `broker.toml` if there is none, calibrates the node if it has no speed yet, and prints the `blut host setup` plan without applying it. It asks at a terminal; `--yes` applies, and a pipe or `--json` (`blut.init/v1`) only prints the plan. Running it again changes nothing |
| one screen of what is happening | `blut status` (`--json`: `blut.status/v1`): the queue, presence, this node, the cluster and running jobs |
| find what is wrong with this install, and how to fix it | `blut doctor` (`--json`: `blut.doctor/v1`). It only reads, and exits 1 when a check fails; each problem comes with the command that fixes it |
| see where the config file is and what it holds | `blut config path`, `blut config show` |
| tab completion | `blut completions bash\|zsh\|fish\|elvish\|powershell` |
| man pages | `blut man ~/.local/share/man/man1` |
| a newer release | `blut update` |

BLUT's one user config file is the host broker config, `broker.toml`:
`$BLUT_BROKER_CONFIG`, else `$XDG_CONFIG_HOME/blut/broker.toml`, else
`~/.config/blut/broker.toml`. A key is set by editing it; `blut config show`
then says whether it still parses.

`blut doctor` checks, in order: that `broker.toml` parses; on Linux, that the
systemd user manager answers, that the slices `[queue.slices]` maps exist, and,
with `[presence]` set, that `blut-presence.timer` is installed and enabled
and that a profile's CPU pin can hold (`presence.cpuset`, a warning when the
host shows no efficiency cores for `cpuset = "auto"` or the user manager
lacks the cpuset controller; docs/HOST_SCHEDULING.md PT-PIN);
that this machine has a node identity and a calibrated speed; that the binary
was built from its source tree's commit and is the `blut` on `PATH`; that no
store was left behind by `$BLUT_TRAIN_DATA_DIR`, and that none is still at
its pre-0.4 location (a warning); that the state directories
have free space; and, in a build with `p2p`, the mesh identity key.

## A mistyped command

`blut <name>` runs a built-in command, or else a `blut-<name>` program on
`PATH` (that is how `blut web` and `blut notify` reach their own binaries).
When neither exists, `blut` exits 2 with `unknown subcommand` and names the
nearest built-in command when one is a likely typo:

```
$ blut jbos
blut: error: unknown subcommand `jbos`

  tip: a similar command exists: `blut jobs`

Run `blut --help` for the commands.
```

A `blut-<name>` program on `PATH` always runs, as in cargo. Hidden commands
are never suggested.

## Environment variables: `BLUT_*` and `LAMU_*`

Before 0.4 some variables had only a `LAMU_*` name. Each now has a `BLUT_*`
name. When both are set, the `BLUT_*` name wins. The `LAMU_*` name is read only
when the `BLUT_*` one is unset or empty, so existing setups keep working. The
`LAMU_*` fallbacks stay for the 0.4 releases.

| `BLUT_*` name (preferred) | `LAMU_*` fallback | What it sets |
|---|---|---|
| `BLUT_TRAIN_DATA_DIR` | `LAMU_TRAIN_DATA_DIR` | the root of a separate install: every store of user state goes under it |
| `BLUT_TRAIN_JOBS_DIR` | `LAMU_TRAIN_JOBS_DIR` | the jobs directory |
| `BLUT_TRAIN_CACHE_DIR` | `LAMU_TRAIN_CACHE_DIR` | the global stage cache |
| `BLUT_CACHE_MAX_GB` | `LAMU_CACHE_MAX_GB` | the `blut cache prune` cap in GiB (default 50) |
| `BLUT_STATUS_MAX_MB` | `LAMU_STATUS_MAX_MB` | the size at which a job's `status.jsonl` rotates (default 64, 0 never rotates) |
| `BLUT_MEMORY_DB` | `LAMU_MEMORY_DB` | the datasets registry database |
| `BLUT_TRAIN_POLICY` | `LAMU_TRAIN_POLICY` | the auto-train policy file |
| `BLUT_REGISTRY_PATH` | `LAMU_REGISTRY_PATH` | the backend registry config (`registry.yaml`) |
| `BLUT_LLAMACPP_DIR` | `LAMU_LLAMACPP_DIR` | the llama.cpp checkout |
| `BLUT_TRAIN_PYTHON` | `LAMU_TRAIN_PYTHON` | the Python interpreter that runs trainer scripts |
| `BLUT_TRAINER_PY` | `LAMU_TRAINER_PY` | `trainer.py` |
| `BLUT_<NAME>_PY` | `LAMU_<NAME>_PY` | a paradigm trainer script, such as `BLUT_TRAINER_DPO_PY` for `trainer_dpo.py` |

Experiment drivers receive every `BLUT_CACHE_*` and `LAMU_CACHE_*` variable of
the shell that starts them, except names that end in `_TOKEN`, `_KEY` or
`_SECRET`. `blut schedule install` copies both names of each variable above
that it copies into a timer unit. The engine's list is
`blut::paths::ENV_RENAMES`.

The `blut-notify`, `blut-track` and `blut-gha` programs follow the same rule
for the jobs and data directories, and the Python `blut-sdk` for the jobs
directory.

## Where BLUT keeps its files

Since 0.4 every store defaults to an XDG base directory, under `blut/`:

| Base | Variable | Default on Linux | Holds |
|---|---|---|---|
| data | `XDG_DATA_HOME` | `~/.local/share/blut/` | `train-jobs/`, `train-jobs-checkpoints/`, `train-data/` (ledgers, lineage, experiments, code snapshots, installed cookbooks), `registry.db`, `catalog.db`, `datasets.db`, `cost.jsonl` |
| config | `XDG_CONFIG_HOME` | `~/.config/blut/` | `train-policy.toml`, `footprints.json`, `registry.yaml`, `partitions/`, `tenants.toml`, `recipes/`, `sla.toml`, `budget.toml`, `triggers.toml`, `web-tokens.toml`, `broker.toml` |
| state | `XDG_STATE_HOME` | `~/.local/state/blut/` | `sla.jsonl`, `events/`, `audit.jsonl`, `notify-cursors.json`, `admission/`, `train-auto.log` |
| cache | `XDG_CACHE_HOME` | `~/.cache/blut/` | `train-cache/` |

On macOS and Windows the bases are the platform's own folders. Each store's
own variable (`BLUT_TRAIN_JOBS_DIR`, `BLUT_REGISTRY_DB`, ...) still wins, and
`BLUT_TRAIN_DATA_DIR` still puts every store under one root.

Before 0.4 the defaults were `~/.local/share/lamu/train-jobs`,
`~/.local/share/lamu/train-cache`, `~/.local/share/lamu/train-data`,
`~/.local/share/lamu/conversations.db`, `~/.config/lamu/train-policy.toml` and
the files in `~/.blut/`. A store whose new location is absent while its old
one exists stays where it is. At a terminal, BLUT then prints one note per
command (never on a pipe or under `--json`) pointing at `blut doctor`, whose
`stores.legacy` check lists each store with the `mv` commands that move it
(stop running jobs first; a database moves with its `-wal` file).
`~/.local/share/lamu/conversations.db` is LAMU's memory database too, so it is
used in place and never moved. The scheduler lock stays at
`~/.local/share/lamu/scheduler.lock`, so older binaries still share it.

## Command reference

Every visible command, what it does and its flags, generated from the command
tree. `blut <command> --help` has the full text and examples.

<!-- BEGIN generated: command reference (src/cli/reference_tests.rs) -->

Flags on every command: `--json` `--yes` `--quiet` `--verbose` `--color`.

Behind a cargo feature, and not listed here: `blut cluster`, `blut p2p`, `blut cloud`.

| Command | What it does | Flags and arguments |
|---|---|---|
| `blut run` | Run a command or a command DAG file as a queued job | `--needs` `--class` `--pool` `--wait` `--keep-going` `--fail-fast` `--require-open` `--priority` `--project` `--supersede` `--supersede-ref` `--generation` `--freezable` `--after` `--retain` `--dry-run` `--json` `--env-pass` `--env-pass-prefix` `--attach` `--label` `--log-max-bytes` `--shared-cache` `<FILE>` `<COMMAND>` |
| `blut jobs` | List jobs, running and finished | `--id` `--json` |
| `blut logs` | Print a job's output, or follow it as it grows | `<ID>` `--tail` `--json` `--stage` `--follow` |
| `blut cancel` | Stop a running job: SIGTERM, then SIGKILL after a grace period | `<ID>` `--grace` `--json` |
| `blut pause` | Pause a job, or one node of it | `<JOB>` `--node` `--reason` `--json` |
| `blut resume` | Resume a paused job, or one node of it | `<JOB>` `--node` `--json` |
| `blut status` | Show the queue, presence, this node, the cluster and running jobs | `--json` |
| `blut tui` | Open the terminal UI: jobs, logs, queue, experiments, node and runs | `--check` |
| `blut recipe` | List, show, declare and run recipes |  |
| `blut recipe list` | List the recipes the loaded cookbooks offer | `--json` |
| `blut recipe show` | Show one recipe and the JSON schema of its arguments | `<NAME>` `--json` |
| `blut recipe declare` | Compile a recipe file into a checked plan and draw it; `--run` runs it | `<FILE>` `--args` `--run` `--shared-cache` `--no-cache` `--sync-io` `--tenant` `--experiment` `--launcher` `--p2p-seed` `--p2p-key` `--p2p-listen` `--p2p-advertise` `--p2p-peer-wait` `--json` |
| `blut recipe run` | Run a recipe, or a sweep over its config | `<NAME>` `--args` `--shared-cache` `--no-cache` `--sync-io` `--config-dir` `--config-name` `--config-key` `--set` `--sweep` `--dry-run` `--launcher` `--tenant` `--experiment` `--intent` `--p2p-seed` `--p2p-key` `--p2p-listen` `--p2p-advertise` `--p2p-peer-wait` `--json` `--require-open` |
| `blut recipe partition` | Declare a recipe's partitions and backfill them cell by cell |  |
| `blut recipe partition define` | Declare a set of partitions of a recipe, one axis per `--dim` | `<RECIPE>` `<NAME>` `--dim` `--spec` `--partitions` `--json` |
| `blut recipe partition list` | List the declared partition sets | `--json` |
| `blut recipe partition status` | Show which cells of a partition set have run, and which are stale | `<RECIPE>` `<NAME>` `--args` `--launcher` `--tenant` `--json` |
| `blut recipe partition backfill` | Run the recipe for every cell that has not run yet, one at a time | `<RECIPE>` `<NAME>` `--force` `--missing` `--stale` `--partitions` `--args` `--launcher` `--tenant` `--sync-io` `--json` |
| `blut plan` | Check, run, publish and resume plans |  |
| `blut plan resume` | Re-run a job's plan, starting from the stage that failed or stopped | `<ID>` `--shared-cache` `--sync-io` `--json` |
| `blut plan inspect` | Compile a recipe into a plan and draw its graph, without running it | `<NAME>` `--args` `--json` |
| `blut plan check` | Check a `.json` plan spec against the loaded stages, without running it | `<SPEC>` `--json` |
| `blut plan run` | Check a `.json` plan spec, then run it as a job on this machine | `<SPEC>` `--shared-cache` `--no-cache` `--sync-io` `--tenant` `--dry-run` `--needs` `--class` `--pool` `--wait` `--keep-going` `--fail-fast` `--require-open` `--priority` `--project` `--supersede` `--supersede-ref` `--generation` `--freezable` `--after` `--retain` `--intent` `--json` |
| `blut plan publish` | Store a checked `.json` plan spec in the plan registry, under its hash | `<SPEC>` `--tenant` `--json` |
| `blut plan promote` | Point a named alias (`registry://plan@NAME`) at a published plan | `<FINGERPRINT>` `<POINTER>` `--tenant` `--json` |
| `blut plan rollback` | Move an alias back one step through its history | `<POINTER>` `--tenant` `--json` |
| `blut plan history` | Print where an alias has pointed, oldest first | `<POINTER>` `--tenant` `--json` |
| `blut exp` | Run champion/challenger experiments and keep the run ledger |  |
| `blut exp ledger` | Read and curate the run ledger: tiers, citations, arm comparisons |  |
| `blut exp ledger list` | List recorded runs and their tier: scratch, recorded or canonical | `--tier` `--json` |
| `blut exp ledger show` | Show every record of one run, in the order it was written | `<UID>` `--json` |
| `blut exp ledger mark-canonical` | Mark a run canonical: the run a result cites. Appends; never rewrites | `<UID>` `--reason` `--by` `--json` |
| `blut exp ledger gc` | Collect scratch runs, leaving a tombstone so citations still resolve | `--commit` `--json` |
| `blut exp ledger compare` | Compare two configurations on a metric, and refuse to overclaim | `<EXPERIMENT>` `<BASELINE>` `<CANDIDATE>` `--metric` `--alpha` `--json` |
| `blut exp ledger verify` | Check the ledger's structure, and optionally that citations resolve | `--citations` `--project` `--json` |
| `blut exp init` | Declare an experiment | `<EXP>` `--recipe` `--model` `--model-stage` `--suite` `--suite-recipe` `--model-arg` `--script` `--score` `--metric` `--dir` `--tenant` `--offline` `--json` `<PROGRAM ARGS>` |
| `blut exp arm` | Make and manage arms |  |
| `blut exp arm new` | Make an arm | `<ARGS>` |
| `blut exp arm list` | List the arms of an experiment | `<ARGS>` |
| `blut exp arm show` | Show one arm | `<ARGS>` |
| `blut exp arm diff` | Show what an arm changes | `<ARGS>` |
| `blut exp arm check` | Check an arm before it is submitted | `<ARGS>` |
| `blut exp arm kill` | Close an arm for good | `<ARGS>` |
| `blut exp arm park` | Set an arm aside | `<ARGS>` |
| `blut exp arm revive` | Open a closed arm again | `<ARGS>` |
| `blut exp arm rebase` | Make the arm again from the current champion | `<ARGS>` |
| `blut exp arm sweep` | Make arms with an HPO sampler | `<ARGS>` |
| `blut exp arm import` | Make an arm from a trial of an HPO job | `<ARGS>` |
| `blut exp submit` | Queue the trials of arms | `<EXP>` `<ARMS>` `--seeds` `--foreground` `--rerun` `--reason` `--no-preflight` `--no-follow` `--follow` `--tenant` `--json` |
| `blut exp approve` | Approve queued trials | `<EXP>` `<TRIALS>` `--all` `--foreground` `--tenant` `--json` |
| `blut exp cancel` | Cancel queued and running trials | `<EXP>` `<ARM>` `--tenant` `--json` |
| `blut exp pause` | Start no new trials | `<EXP>` `<ARM>` `--tenant` `--json` |
| `blut exp unpause` | Start trials again | `<EXP>` `<ARM>` `--tenant` `--json` |
| `blut exp resume` | Drive trials that lost their driver | `<EXP>` `--all` `--foreground` `--tenant` `--json` |
| `blut exp trial` | Plan and run one trial |  |
| `blut exp trial plan` | Print the plans of a trial | `<EXP>` `<TRIAL>` `--role` `--tenant` `--dir` `--json` |
| `blut exp trial run` | Run a trial to its end | `<EXP>` `<TRIAL>` `--tenant` `--foreground` |
| `blut exp champion` | Set and show the champion |  |
| `blut exp champion set` | Set the first champion | `<EXP>` `<REFERENCE>` `--train` `--reason` `--seeds` `--no-preflight` `--foreground` `--no-wait` `--json` `--tenant` |
| `blut exp champion rescore` | Score the champion on the suite as it is now | `<EXP>` `--foreground` `--no-wait` `--json` `--tenant` |
| `blut exp champion replicate` | Train more seeds of the champion's config | `<EXP>` `--seeds` `--foreground` `--no-wait` `--json` `--tenant` |
| `blut exp champion show` | Show the champion and its history | `<EXP>` `--tenant` `--json` |
| `blut exp use` | Show how to use an arm's model, or the champion | `<EXP>` `<ARM>` `--seed` `--path` `--tenant` `--json` |
| `blut exp promote` | Make an arm the champion | `<EXP>` `<ARM>` `--reason` `--override` `--tenant` `--json` |
| `blut exp reject` | Reject an arm after its verdict | `<EXP>` `<ARM>` `--reason` `--tenant` `--json` |
| `blut exp rollback` | Go back to the previous champion | `<EXP>` `--reason` `--tenant` `--json` |
| `blut exp reconcile` | Record champion moves made outside `blut exp` | `<EXP>` `--tenant` `--json` |
| `blut exp card` | Print the model card of an arm or the champion | `<EXP>` `<ARM>` `--seed` `--tenant` `--json` |
| `blut exp verdict` | Print or recompute an arm's verdict | `<EXP>` `<ARM>` `--tenant` `--json` `--md` `--recompute` `--changed-only` |
| `blut exp score` | Record the scorecard of an eval job | `<EXP>` `--job` `--json` |
| `blut exp board` | Show an experiment: its champion, its arms and their verdicts | `<EXP>` `--tenant` `--json` `--format` `--follow` `--interval` `--all-revisions` |
| `blut exp list` | List experiments | `--tenant` `--json` |
| `blut exp curves` | Print the training curves of an arm beside the champion's | `<EXP>` `<ARM>` `--metric` `--tenant` `--json` `--all-revisions` |
| `blut exp link` | Record where a tracker mirrors a run | `--run-uid` `--root-run-uid` `--sink` `--sink-kind` `--external-id` `--url` `--experiment` `--tenant` `--json` |
| `blut exp watch` | Follow live trials | `<EXP>` `<ARMS>` `--tenant` `--interval` |
| `blut exp try` | Take a script from file to verdict in one command | `<FILE>` `--exp` `--name` `--why` `--set` `--seeds` `--foreground` `--no-follow` `--run-secs` `--tenant` |
| `blut hpo` | Search a recipe's hyperparameters |  |
| `blut hpo run` | Tune a recipe's hyperparameters: run trials, stop the weak ones early | `<NAME>` `--args` `--space` `--param` `--algo` `--metric` `--mode` `--objectives` `--max-trials` `--seed` `--metric-budget-key` `--eta` `--min-budget` `--max-budget` `--grace` `--percentile` `--shared-cache` `--launcher` `--sync-io` `--tenant` `--experiment` `--json` |
| `blut hpo show` | Show a tuning job's trials, best first, with each trial's status | `<JOB>` `--json` |
| `blut hpo best` | Print the best trial's hyperparameters, ready for `recipe run --args` | `<JOB>` `--json` |
| `blut study` | Search several objectives at once and report the Pareto front |  |
| `blut study run` | Run a study with several objectives and write its Pareto front | `<SPEC>` `--args` `--max-trials` `--tenant` `--launcher` `--json` |
| `blut study report` | Rebuild `pareto.json` from a finished study without running it again | `<JOB>` `--spec` `--json` |
| `blut cookbook` | Install, list and update cookbooks from a manifest |  |
| `blut cookbook add` | Install the cookbook in a folder by pinning a copy. Nothing in it runs | `<DIR>` `--python` `--json` |
| `blut cookbook update` | Pin the folder a cookbook was added from again, showing what changed | `<NAME>` `--json` |
| `blut cookbook remove` | Remove an installed cookbook. Its pinned copy stays, for the jobs that ran it | `<NAME>` `--json` |
| `blut cookbook list` | List the installed cookbooks and those compiled in | `--json` |
| `blut cookbook show` | Show a cookbook or a node (`<cookbook>.<node>`) | `<ID>` `--shell` `--json` |
| `blut cookbook check` | Check that a cookbook works without BLUT. Exits 1 on any error | `<DIR>` `--run` `--json` |
| `blut cookbook run` | Launch one node of an installed cookbook | `<ID>` `--in` `--set` `--dry-run` `--no-cache` `--tenant` `--json` |
| `blut catalog` | Show what the loaded cookbooks offer: stages, recipes, errors, connectors |  |
| `blut catalog export` | Print every stage and recipe the cookbooks offer, with arg schemas, as JSON | `--pretty` `--json` |
| `blut catalog check` | Check the loaded cookbooks for kind and naming problems | `--json` |
| `blut catalog errors` | List the error domains the cookbooks register, with their codes | `--json` |
| `blut catalog connectors` | List the connector stages and the kinds each reads and writes | `--check` `--json` |
| `blut compare` | Compare two runs: arguments, outcomes and final metrics | `<RUN>` `--by` `--tenant` `--all` `--json` |
| `blut results` | Show one run's metrics, its failure, or its data-quality findings | `<JOB>` `--json` `--metric` `--maximize` `--minimize` `--errors` `--checks` |
| `blut dag` | Show a job's graph: each node's state and its edges | `<JOB>` `--json` |
| `blut lineage` | Trace where a run's outputs came from, and resolve run handles |  |
| `blut lineage show` | Show a job's inputs and outputs, stage by stage, with cache hits | `<ID>` `--json` |
| `blut lineage trace` | Trace what produced an output: commit, hardware and input hashes | `<HASH>` `--json` |
| `blut lineage graph` | Draw every input that led to an artifact, as a Graphviz graph | `<HASH>` `--json` |
| `blut lineage card` | Build a model card: data sources, recipe, config, metrics and gates | `<HASH>` `--json` |
| `blut lineage resolve` | Resolve a `run://RECIPE/RUN` handle to its job id | `<URI>` `--tenant` `--json` |
| `blut lineage reindex` | Rebuild the lineage index from the job directories | `--json` |
| `blut lineage freshness` | Check whether a job's output is stale: built by other code or data | `<ID>` `--data-version` `--json` |
| `blut export` | Explain and manage what the export boundary withholds (local only) |  |
| `blut export why` | Why a job, hash or dataset record is withheld, with reason codes | `<ID>` |
| `blut export audit` | List every withheld job, artifact hash and dataset record |  |
| `blut export names` | Which of the names on stdin, one per line, an export may show | `--json` |
| `blut export rejudge` | Rerun the judge over a job's persisted inputs and record its verdict | `<JOB>` `--all` |
| `blut export attest` | Open a job on the owner's word, with a note kept in its log | `<JOB>` `--open` `--note` `--before` `--tenant` |
| `blut export sweep` | Revoke the Open jobs registry changes affect; validate the stores | `--quick` |
| `blut export migrate` | Install the custody tables and mark every legacy job restricted |  |
| `blut export open-root` | Manage the folders and URL prefixes a launch may read openly |  |
| `blut export open-root add` | Declare an open root | `<VALUE>` `--url` `--note` |
| `blut export open-root rm` | Remove an open root | `<VALUE>` `--url` |
| `blut export open-root list` | List the open roots, the built-in ones first |  |
| `blut model` | Name checkpoints and move their aliases, with an audit trail |  |
| `blut model register` | Register a checkpoint hash under a model name | `<HASH>` `<NAME>` `--tenant` `--source` `--json` |
| `blut model promote` | Point `model://NAME@ALIAS` at a registered checkpoint | `<HASH>` `<POINTER>` `--tenant` `--change-id` `--gate-cmd` `--gate-timeout` `--json` |
| `blut model rollback` | Move an alias back one step through its history | `<POINTER>` `--tenant` `--json` |
| `blut model resolve` | Print the checkpoint hash an alias points at | `<POINTER>` `--tenant` `--json` |
| `blut model history` | Print where an alias has pointed, oldest first | `<POINTER>` `--tenant` `--json` |
| `blut model list` | List every alias: model, alias, checkpoint, when it moved and its class | `--tenant` `--name` `--experiment` `--json` |
| `blut model show` | Show one checkpoint: its record, status, aliases and verdicts | `<MODEL>` `--tenant` `--json` |
| `blut artifact` | List and inspect the artifacts a job produced |  |
| `blut artifact ls` | List a job's output artifacts: kind, hash and stage | `<ID>` `--json` |
| `blut artifact inspect` | Print an artifact's full record, found by hash prefix in any job | `<HASH>` `--json` |
| `blut dataset` | Register, pin, resolve and search datasets |  |
| `blut dataset ingest` | List, add, remove or show registered dataset sources |  |
| `blut dataset ingest list` | List registered datasets, newest first | `--json` |
| `blut dataset ingest add` | Register a source file under a name | `<NAME>` `<PATH>` `--kind` `--n-examples` `--metadata` `--source` `--json` |
| `blut dataset ingest rm` | Remove a registered dataset's record (the file on disk is kept) | `<NAME>` `--json` |
| `blut dataset ingest show` | Print one dataset's record as JSON | `<NAME>` `--json` |
| `blut dataset pin` | Pin a registered source to an immutable `dataset://NAME@VERSION` | `<SOURCE>` `<URI>` `--tenant` `--json` |
| `blut dataset resolve` | Resolve a pinned version to its local path, checking its hash | `<URI>` `--tenant` `--launcher` `--json` |
| `blut dataset catalog` | Search and inspect the dataset catalog |  |
| `blut dataset catalog rebuild` | Rebuild the dataset catalog from the dataset records and lineage | `--json` |
| `blut dataset catalog search` | Search the dataset catalog with `key:value` terms (all must match) | `<QUERY>` `--cloud` `--json` |
| `blut dataset catalog show` | Show a dataset's schema, producer, consumers and tags | `<NAME>` `--json` |
| `blut dataset catalog tag` | Add a tag to a dataset (kept across a rebuild) | `<NAME>` `<TAG>` `--json` |
| `blut dataset licences` | Show a dataset's sources and licences; `--allow` fails on any other | `<DATASET>` `--allow` `--tenant` `--json` |
| `blut queue` | Show and manage this host's job queue |  |
| `blut queue status` | Show the queue as a table: each job and node, its state and holder | `--json` `--all` `--job` |
| `blut queue view` | Watch the queue live | `--follow` `--interval` |
| `blut queue estimate` | Estimate when a queued job will start and finish | `--json` `--job` `--node` `--profile` `--place` `--cpu` `--ram-gib` `--gpus` `--class` `--input-bytes` `--input-on` `--nodes` |
| `blut queue history` | Show the run durations that estimates are built from | `--repo` `--workload` `--json` `--rebuild` |
| `blut queue pools` | Show the configured pools and how much of each is in use | `--json` |
| `blut queue gc` | Remove stale leases and tickets from the queue's records | `--dry-run` `--json` |
| `blut queue rules` | Show the admission rules and what each reads now | `--explain` `--eval` `--all` `--class` `--json` `--readings` `--pool` `--gpu` |
| `blut queue hosts` | Show the configured remote hosts and whether each is reachable | `--probe` `--needs` `--class` `--json` |
| `blut queue recover` | Restart queued and paused jobs after a reboot | `--dry-run` `--json` |
| `blut queue install-recovery` | Install the login service that runs `queue recover` | `--json` |
| `blut queue footprint` | List or forget the memory each recipe step was measured to need |  |
| `blut queue footprint list` | List the memory each recipe step was measured to need | `--json` |
| `blut queue footprint forget` | Forget a measured memory need, so admission uses the default again | `<KEY>` `--recipe` `--json` |
| `blut queue simulate` | Replay a recorded queue trace under another policy | `--trace` `--policy` `--config` `--compare` `--estimates` `--poll-ms` `--json` `--out` `--schedule` |
| `blut queue trace` | Export the queue's history as a trace for `queue simulate` |  |
| `blut queue trace export` | Export the queue's events and the jobs' status logs as a trace | `--since` `--until` `--capacity` `--out` |
| `blut node` | Show and calibrate this machine as a node |  |
| `blut node show` | This machine's node identity and calibrated speed | `--json` |
| `blut node calibrate` | Measure this node's relative CPU speed with a short fixed benchmark | `--json` `--runs` |
| `blut host` | Set this host up for the queue, and track whether its owner is present |  |
| `blut host show` | Show what this host offers the queue: systemd, cgroups, slices, limits | `--json` |
| `blut host setup` | Set up the user's systemd manager for the queue classes | `--apply` `--undo` `--json` |
| `blut host presence` | Whether the owner is at the machine, and how much BLUT takes |  |
| `blut host presence show` | Presence now, why, and the GPU jobs it can stop | `--explain` `--json` `--readings` |
| `blut host presence set` | Override presence for a while, and choose how the GPU is taken back | `<STATE>` `--for` `--profile` `--release` `--reason` `--json` |
| `blut host presence clear` | Drop the override | `--json` |
| `blut host presence mode` | Set how much BLUT takes: auto, responsive or background | `<MODE>` `--paused` `--limited` `--for` `--reason` `--reset` `--json` |
| `blut schedule` | Run recipes on timers, sensors, triggers and deadline rules |  |
| `blut schedule list` | List the installed recipe timers | `--json` |
| `blut schedule install` | Install (or replace) a timer that runs a recipe on a schedule | `<RECIPE>` `--calendar` `--args` `--tenant` `--shared-cache` `--no-cache` `--sync-io` `--experiment` `--json` |
| `blut schedule uninstall` | Remove a recipe's timer and its service | `<RECIPE>` `--json` |
| `blut schedule policy` | Show, enable or disable the auto-run policy |  |
| `blut schedule policy show` | Print the auto-run policy | `--json` |
| `blut schedule policy enable` | Turn the auto-run policy on, and print a cron line that uses it | `--json` |
| `blut schedule policy disable` | Turn the auto-run policy off; its thresholds are kept | `--json` |
| `blut schedule sensor` | List and check sensors: named readiness checks for scheduled runs |  |
| `blut schedule sensor list` | List the sensors and what each reports now | `--json` |
| `blut schedule sensor eval` | Check one sensor: exit 0 when it reports READY, 1 for SKIP or WAIT | `<NAME>` `--json` |
| `blut schedule sla` | Check recorded runs against runtime, deadline and freshness rules |  |
| `blut schedule sla check` | Check recorded runs against the deadline rules and record any breach | `--rules` `--out` `--json` |
| `blut schedule daemon` | Watch for file, spool and timer events and launch the bound plans | `--triggers` `--once` `--interval` `--cli` |
| `blut init` | Set up blut on this machine: config, node speed and host plan | `--json` |
| `blut update` | Check for a newer blut, and install it with `--yes` | `--check` `--json` |
| `blut doctor` | Check this install and print the command that fixes each problem | `--json` |
| `blut config` | Show where the config file (broker.toml) is, and what it holds |  |
| `blut config path` | Print where the config file is, and which setting chose it | `--json` |
| `blut config show` | Print the config file, and whether it parses | `--json` |
| `blut completions` | Print a shell completion script on stdout | `<SHELL>` |
| `blut man` | Write a man page for blut and each of its commands into a directory | `<DIR>` |
| `blut cache` | Show, prune and count the stage cache |  |
| `blut cache show` | Show where the shared cache is and how big it is | `--json` |
| `blut cache prune` | Shrink the shared cache to its cap, oldest-used first | `--max-gb` `--checkpoint-max-age-hours` `--json` |
| `blut cache stats` | Count a job's cache hits and misses, stage by stage | `<ID>` `--json` |

<!-- END generated: command reference -->
