# Which command

Some BLUT commands sound alike. This page says which one to use. The terms are
defined in `docs/GLOSSARY.md` once it exists, and in docs/EXPERIMENTS.md §2
(Vocabulary) until then.

## Comparing runs

| You want to… | Use | What it reads |
|---|---|---|
| see how two runs you name by job id differ | `blut compare <jobA> <jobB> [--all] [--json]` | each job's launch args (`recipe.json`, or `spec.json` for old jobs), its outcome, its final metrics from the metric store with Δ(B−A), and GPU saturation |
| compare the two newest runs of a recipe or campaign | `blut runs compare <recipe> [--tenant T]` | the lineage index, for that tenant |
| decide whether an experiment's arm beats its champion | `blut exp verdict <exp> <arm>` | the arm's scorecards on the experiment's benchmark suite, judged under its metric policy |
| ask whether two configurations differ by more than seed noise, from the run ledger | `blut ledger compare <experiment> <baseline> <candidate> [--metric M]` | `run_ended` metrics in `run-ledger.jsonl`, grouped by config fingerprint |
| see the lineage difference of two runs (fingerprints, input hashes, gate outcome) | `blut lineage diff <runA> <runB>` | the lineage index |
| read one run's best value and trajectory of a metric | `blut results <job> [--metric M]` | the metric store |

`blut compare` is the one command for two runs you name. Before 0.4 its first
half was `blut runs diff`. That spelling still works until 0.5: it prints
`` warning: `blut runs diff` is deprecated and will be removed in 0.5; use `blut compare` ``
on stderr, then gives the same output and exit code. The `--json` object keeps
the `left`, `right` and `diff` fields `runs diff --json` had, and adds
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
