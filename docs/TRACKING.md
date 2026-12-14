# Mirroring runs to a tracker: `blut track`

BLUT records every run in its own files: `run-ledger.jsonl`, `exp-ledger.jsonl`
and each job's `track/metrics.jsonl` and `track/params.jsonl` (the built-in
tracker, docs/EXPERIMENTS.md §9). A tracker such as MLflow is a **mirror** of
those files, never the record: verdicts, champions and comparisons are decided
from BLUT's ledgers, and a mirror that is down or wrong changes none of them.

The mirror is a separate program, `blut-track`, reached as `blut track` (ADR
0083). The engine opens no socket; the sidecar owns every byte of network I/O,
and every request it makes passes one custody check.

Status: preview (0.4). MLflow is the first sink; W&B and Trackio follow
(EX-sinks-py).

## Commands

```
blut track run [--once]          poll every poll_secs seconds (or once)
blut track sync [--run JOB] [--all]
                                 poll once now; --run mirrors one run whenever it
                                 started; --all also mirrors runs from before the
                                 state was made
blut track status [--json]       what the state holds; no network
blut track doctor                check track.toml, the paths, the tokens and the
                                 `blut` program; no network
```

All take `--config PATH`. Exit codes: 0 done; 1 a poll had errors (each is
printed, and the next poll retries); 2 the config or a flag is wrong.

`blut track run` is a foreground loop. To keep it running, start it from a user
unit or a terminal multiplexer yourself; BLUT installs no unit for it.

## track.toml

Found at `--config`, else `$BLUT_TRACK_CONFIG`, else
`$XDG_CONFIG_HOME/blut/track.toml` (`~/.config/blut/track.toml`). It is never
part of `broker.toml`. Every table refuses keys it does not know.

```toml
[track]
poll_secs = 10              # between polls of `run`
blut = "blut"               # the program `exp link` is run with
max_lines_per_poll = 20000  # metric lines read from one run in one poll

[[track.sink]]
name = "lab"                # letters, digits, - _ .
kind = "mlflow"
url = "http://127.0.0.1:5000"
token = { name = "MLFLOW_TRACKING_TOKEN" }   # optional, a reference, never a value
experiment = "blut"         # the MLflow experiment when a run's [track] project is unset

[[track.route]]
name = "research"
sinks = ["lab"]
tenant = "research"         # optional: a tenant, or a project (matches its domains)
experiment = "lr"           # optional
recipe = "train"            # optional
```

A run goes to the sinks its experiment's `[track] mirror` names (recorded in
`RunStarted.track`), else to the sinks of every route that matches it. A route
with no matcher matches every run. A `mirror` that names a sink the config does
not have is reported on each poll.

The token is a `SecretRef`: the name of an environment variable, resolved at
each request and never written anywhere. A `restricted = true` reference is
refused, since a restricted credential never resolves in a sidecar. Run with
`secrets run -- blut track run` (or any way that puts the variable in the
environment).

## What a run looks like in MLflow

- **Experiment**: the run's `[track] project`, else the sink's `experiment`.
- **Run**: one MLflow run per BLUT run. A `plan resume` attempt
  (`<job>~a2`) continues the same MLflow run: its status goes back to
  `RUNNING`, and the tag `blut.attempt_run_uid` names the attempt.
- **Tags**: `blut.run_uid` (the job id), `blut.tenant`, `blut.recipe`, and when
  set `blut.intent`, `blut.experiment`, `blut.arm`, `blut.trial`, `blut.seed`,
  `blut.group`, `blut.tag.<tag>` for each `[track] tags` entry, and
  `blut.identity.*` from `BLUT_IDENTITY` lines. `blut.seq` is the last metric
  line delivered.
- **Params**: every `BLUT_PARAMS` key and the engine's per-node params, each
  sent once. A later value for a key already sent is not sent (MLflow params do
  not change).
- **Metrics**: `<stage>/<key>` at the line's step (a line without a step goes at
  the run's latest step), with its time. `BLUT_SUMMARY` values are
  `summary/<key>`. Non-finite values are skipped.
- **Status**: `FINISHED` for a completed run, `KILLED` for a killed one,
  `FAILED` otherwise, set once the last attempt has ended and its files are
  read to the end.

The link from a BLUT run to its MLflow run is recorded in `exp-ledger.jsonl`
with `blut exp link` (hidden; the sidecar calls it), so `blut exp board` and the
web pages can show it.

## Delivery

Per run and sink, each poll opens the MLflow run (the state's id, else the
recorded link, else a search on the tag `blut.run_uid`, else a new run),
records the link, then sends what is new in batches of at most 1000 metrics,
100 params and 100 tags. The state's cursor moves only after MLflow accepted a
batch.

Nothing is sent twice. The first time a process touches a run it reads the
MLflow run back (`runs/get`) and skips every line at or below its `blut.seq`
tag, and every value at or below the latest step MLflow holds for that key. So
a crash between a batch and its cursor, a lost state file, or a resumed attempt
that restarts from an earlier checkpoint all continue without duplicates. (A
resumed attempt's values at or below the step MLflow already has are not
mirrored; they stay in BLUT's own track files.)

The state is `$XDG_STATE_HOME/blut-track/track-state.json` (else
`~/.local/state/blut-track/`), mode 0600, written atomically. It holds no
token. One poller runs at a time (a lock file beside it). A new state mirrors
runs that start from then on; `sync --all` or `sync --run JOB` mirror older
ones.

## Custody

A run whose tenant is `clinical` or `restricted` (any case), or whose tenant
does not parse, or is not written in its canonical form, never reaches a sink
off this machine: not its tags, not its params, not its link. It may reach a
sink on a loopback address (`localhost`, `127.0.0.0/8`, `::1`). Any other host,
including a name that might resolve to loopback, counts as off this machine.

The refusal is recorded in the state (`blut track status` shows it), and the
run is not tried again for that sink.

## Paths

The sidecar reads the engine's files where the engine writes them:
`$LAMU_TRAIN_DATA_DIR` (else `~/.local/share/lamu/train-data`) for the two
ledgers, and `$LAMU_TRAIN_JOBS_DIR` (else `$LAMU_TRAIN_DATA_DIR/train-jobs`,
else `~/.local/share/lamu/train-jobs`) for job directories. Run it with the
same environment as the engine.

## A local MLflow

```
python -m venv /tmp/mlflow-venv && /tmp/mlflow-venv/bin/pip install mlflow
/tmp/mlflow-venv/bin/mlflow server --host 127.0.0.1 --port 5000
```

with the sink `url = "http://127.0.0.1:5000"` and a route, then
`blut track run`. Each run's page is printed by `blut track status`.
