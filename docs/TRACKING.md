# Mirroring runs to a tracker: `blut track`

BLUT records every run in its own files: `run-ledger.jsonl`, `exp-ledger.jsonl`
and each job's `track/metrics.jsonl` and `track/params.jsonl` (the built-in
tracker, docs/EXPERIMENTS.md §9). A tracker such as MLflow is a **mirror** of
those files, never the record: verdicts, champions and comparisons are decided
from BLUT's ledgers, and a mirror that is down or wrong changes none of them.

The mirror is a separate program, `blut-track`, reached as `blut track` (ADR
0083). The engine opens no socket; the sidecar owns every byte of network I/O,
and every request it makes passes one custody check.

Status: preview (0.4). Sinks: MLflow (REST), W&B and Trackio (through a
Python bridge, below).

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
with `blut exp link` (the sidecar calls it), so `blut exp board` and the
web pages can show it.

## Delivery

Per run and sink, each poll opens the MLflow run (the state's id, else the
recorded link for a loopback sink, else a search on the tag `blut.run_uid`,
else a new run),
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

A run reaches a sink off this machine only when its job's custody, read by
`JobCustody::of_record` (docs/EXPORT_BOUNDARY.md §9), admits it: the job's v2
`custody.json` is Open and this job's, its tenant marker agrees with it and
with the run's tenant, its custody log holds no `Tightened`, `Revoked` or
restricted `Resumed`, and the sweep's `custody-validated.json` still matches
the store files it names. A job without a v2 record (every job launched
before it), a clinical or restricted tenant, and a stale validation all hold
the run here: not its tags, not its params, not its names, not its link. It
may reach a sink
on a loopback address (`localhost`, `127.0.0.0/8`, `::1`), which gets
everything. Any other host, including a name that might resolve to loopback,
counts as off this machine.

An off-box sink gets only what a tracker may hold (§8): the run, named by its
job; parameters whose key matches the `Name` grammar and whose value is a
number, a boolean or one of the job's recorded tokens (`custody-inputs.json`,
checked against the record's digest); metrics whose key is a `Name`; and the
tags `blut.run_uid` (the job), `blut.tenant`, `blut.recipe` when a route
names the recipe, and the mirror's numbers (`blut.seq`, `blut.attempt`,
`blut.track.gap_dropped`). A project leaves only when it is a `Name`.
Nothing drawn from a track record marked `restricted` leaves (a trainer line
whose `data_class` reads restricted; CONTRACT.md §11), nor from one without
the field, which an engine before the mark wrote: older jobs stay here. A
run id `blut exp link --external-id` recorded is not sent off the box; the
run is found by its `blut.run_uid` tag. The MLflow client follows no
redirect: one fails the call.

**Names.** Each metric name, parameter key and project leaves only once the
engine judged it: the sidecar asks `<blut> export names` (`track.blut`),
which holds a name to the rule every export does (docs/EXPORT_BOUNDARY.md
§9): a `Name` in which no withheld record's spelling appears as a word, in
any case. A metric `train/ward7_loss` while a clinical record `ward7` is in
the registry never reaches MLflow, W&B or Trackio, nor does its value; the
loopback sink still gets it. If the engine gives no verdict (the CLI is not
there, fails, takes over 30 s, or is a `blut` without `export names`), the
run sends nothing off the box at that poll, the error shows in `blut track
status`, and the run's cursor stays, so the next poll that gets an answer
sends it.

A held run is recorded in the state (`blut track status` shows it) and judged
again at the next poll. While a run is held and the validation is stale, the
sidecar runs `<blut> export sweep --quick` (`track.blut`) with a 30-second
timeout, at most once per `poll_secs`.

## Paths

The sidecar reads the engine's files where the engine writes them:
`$BLUT_TRAIN_DATA_DIR` (else `~/.local/share/blut/train-data`) for the two
ledgers, and `$BLUT_TRAIN_JOBS_DIR` (else `$BLUT_TRAIN_DATA_DIR/train-jobs`,
else `~/.local/share/blut/train-jobs`) for job directories; a pre-0.4
`~/.local/share/lamu/...` directory is read while the new one is absent (see
CLI.md, "Where BLUT keeps its files"). Run it with the same environment as the
engine.

## W&B and Trackio

Both are Python libraries, so `blut-track` runs them in a child process: the
interpreter the sink names, running a bridge script built into `blut-track`.
Install the library in that interpreter's environment yourself; BLUT never
installs it, and `blut_sdk` never depends on it. `blut track doctor` checks
that the interpreter is there and imports the library.

```toml
[[track.sink]]
name = "wb"
kind = "wandb"
python = "/opt/wandb-venv/bin/python"   # default: python3
project = "blut"            # when a run's [track] project is unset
entity = "my-team"          # optional
dir = "/data/wandb"         # optional; default: the sink's folder in the state dir
sync = "never"              # or "on-finish": upload each run when it closes
api_key = { name = "WANDB_API_KEY" }    # optional; needed only to sync

[[track.sink]]
name = "tio"
kind = "trackio"
python = "/opt/trackio-venv/bin/python"
project = "blut"
dir = "/data/trackio"       # optional: TRACKIO_DIR
# server_url = "https://trackio.example.org"   # off-box
# write_token = { name = "TRACKIO_WRITE_TOKEN" } # with server_url
# space_id = "me/my-space"                      # off-box
# token = { name = "HF_TOKEN" }                 # for a Space
```

**W&B** runs are written offline. The run id is `blut-<job id>`, so a resumed
attempt continues the same W&B run; its name is the job id, its group the
experiment, its job type the arm, its tags the run's `[track] tags`, and its
config the `blut.*` tags and the params. Each metric line is logged once at
W&B step = the line's `seq` (the engine's line counter, always increasing),
with `blut/step` and `blut/epoch` beside the values; summary values go to the
run's summary, and closing sets `blut/outcome` and finishes the run (exit code
0 for a completed run, 1 otherwise). Each process that opens the run (a
restarted bridge, a new `blut-track`, a resumed attempt) writes its own
`<dir>/wandb/offline-run-<time>-blut-<job id>` folder; upload them all with
`wandb sync <dir>/wandb/offline-run-*-blut-<job id>*`, or set
`sync = "on-finish"` to have `blut-track` run `wandb sync` over every folder of
the run the off-box bridge wrote when it closes it. With `on-finish` the sink
counts as off this machine, and keeps its records (and, unless `dir` is set,
its folders) under `<state>/bridge/<sink>/off-box/`: a folder the sink wrote
before `on-finish` was set is never uploaded.

**Trackio** runs are named by the job id and opened with `resume = "allow"`,
so a resumed attempt continues the same run. Each metric line is logged at
`step = seq` when the installed Trackio's `log` takes a step. `trackio show`
lists them. A `server_url` or a `space_id` makes the sink off-box; a write
token is given by reference and added to the URL by the bridge, never written
in `track.toml`.

**Credentials** are `SecretRef`s, resolved when the child starts and passed
only in its environment (`WANDB_API_KEY`, `HF_TOKEN`), never in its arguments,
the state or a log. The child starts with an empty environment and takes from
`blut-track`'s only `PATH`, `HOME`, the user and locale variables, `TMPDIR`,
the XDG directories, `HF_HOME`, `TRACKIO_DIR` and wandb's config, cache and
data directories; an off-box child also takes the proxy and CA variables, and
a W&B child `WANDB_BASE_URL` (the W&B server is wandb's to find; the sink does
not name it). So a local sink stays local, and a credential set in the
sidecar's environment (`WANDB_API_KEY`, `TRACKIO_WRITE_TOKEN`, `HF_TOKEN`)
is not used: give it in the sink's config.

**What a run holds** is what the sidecar sends. W&B runs are opened with
settings that leave system metadata, system metrics, console output, git
state, code and requirements out of the offline folder (`x_disable_meta`,
`x_disable_stats`, `x_disable_machine_info`, `console = "off"`,
`disable_git`, `disable_code`, `save_code = False`, `x_save_requirements =
False`, `disable_job_creation`, `host = "blut-track"`; wandb 0.31.3). Trackio
runs are opened with `auto_log_gpu`, `auto_log_cpu`, `capture_console` and
`embed` off (trackio 0.47.0), and Gradio may serve only on `127.0.0.1`,
never shared. An off-box sink whose library does not take these opens no
run; a local one opens with the library's defaults.

**Crashes.** A child that exits or stops answering (`timeout_secs`, default
120) is started again and the request retried once. The bridge records, per
run, what it has logged (`<state>/bridge/<sink>/<run id>.json`, or under
`off-box/` for an off-box sink) before it
answers, so neither a new child nor a new `blut-track` logs a value twice.
The libraries' own output goes to `<state>/bridge/<sink>/bridge.log`.

**Custody** is as for MLflow: a clinical, restricted or unparseable tenant
never reaches a W&B sink with `sync = "on-finish"` or a Trackio sink with a
server or a Space.

## A local MLflow

```
python -m venv /tmp/mlflow-venv && /tmp/mlflow-venv/bin/pip install mlflow
/tmp/mlflow-venv/bin/mlflow server --host 127.0.0.1 --port 5000
```

with the sink `url = "http://127.0.0.1:5000"` and a route, then
`blut track run`. Each run's page is printed by `blut track status`.
