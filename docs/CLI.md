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
| ask whether two configurations differ by more than seed noise, from the run ledger | `blut exp ledger compare <experiment> <baseline> <candidate> [--metric M]` | `run_ended` metrics in `run-ledger.jsonl`, grouped by config fingerprint |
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
`blut.<noun>/v<major>`; API.md ("The `--json` envelope") lists them.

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
with `[presence]` set, that `blut-presence.timer` is installed and enabled;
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
