# BLUT Trainer Contract v1

Frozen 2026-08-08 (ADR 0037 Stage 0); revision 1.1 (2026-10-23) adds §8, mid-stage
checkpoint slots; revision 1.2 (2026-12-11) adds §9 to §12: the tracking lines, the
environment of a run, the standalone rule and the stored track records; revision 1.3
(2026-12-23) adds §13, stopping at the next checkpoint on request, from a command or a
library stage; revision 1.4 (2026-12-25) adds `restricted` to the §11 records. This is the
wire contract between the orchestrator
(the Rust engine) and every trainer subprocess, across all cookbooks (LLM, LamQuant/EEG).
The reference implementation will ship publicly as `tritium.torch.contract` (ADR 0037
Stage 1); this document is
the authority, and the golden fixtures under `tests/contract/` are its executable form.
Both this repo's CI and consumers' CIs validate against those fixtures.

Versioning: additive changes (new optional fields, new `BLUT_*` line prefixes) bump the
minor revision of this document only; anything a v1 reader would misparse requires
`BLUT_CONTRACT 2` and a new fixture set. Readers MUST treat streams with no announcement
line as v0-legacy and still parse channel 1.

## 1. Control channel — kind-tagged JSON status lines (stdout)

One JSON object per line, no envelope, each line standing alone (a trainer that crashes
mid-line must leave parseable lines up to the crash). Serde-style `kind` tag:

| kind | required fields | notes |
|---|---|---|
| `step` | `step:u32, total:u32, loss:f32, lr:f32, vram_mb:u32` | 1-indexed |
| `eval` | `step:u32, eval_loss:f32` | step at which eval triggered |
| `saved` | `path:string` | many per run is normal |
| `done` | `final_loss:f32, checkpoint_dir:string` | terminal |
| `failed` | `error:string` | terminal; process then exits non-zero; `error` is human-readable, never parsed |
| `heartbeat` | — (optional `phase:string`, `vram_mb:u32`) | liveness only; SHOULD be emitted every ≤30 s during legitimately silent phases (model load, tokenization, checkpoint save) |

Rules:
- Emitters MUST NOT invent kinds. Readers reject unknown kinds as protocol errors but
  MUST tolerate and log (not stall on) malformed lines.
- Extra fields on known kinds are ignored by readers (serde default) — emitters MAY add
  fields, but a field needed for correctness belongs in this table first.
- Exactly one terminal event (`done` | `failed`) per run, as the last control-channel line.
- Exit-code semantics: `0` means the process ran to completion; quality gating is the
  orchestrator's job (PCCP stages), never the trainer's exit code.

### Contract announcement (RECOMMENDED in v1)

First stdout line: `BLUT_CONTRACT 1`. Current readers treat non-JSON lines as malformed —
warn-log-and-continue, never stall — so this is backward-compatible today; contract-aware
readers (from Stage 2) recognize the prefix explicitly. Absence ⇒ v0-legacy stream.

## 2. Metric channel — `BLUT_METRIC <json>` lines (stdout, multiplexed)

Free-form observability that must not bloat the typed enum:

```
BLUT_METRIC {"kind":"epoch","phase":"quant","val_r":0.912,"prd":4.31,...}
```

- Payload values MUST be numeric (int/float, bools excluded); `kind` tags the event
  (`"epoch"` is the per-epoch line), `phase` is optional.
- Readers route these to metric logs/ledger; they carry no control semantics and never
  terminate a run.

## 3. Liveness and crash gating

Two mechanisms, both frozen:
- **In-band**: the `heartbeat` control kind (above) feeds the engine's liveness watchdog.
- **Durable**: trainers with resumable state write `heartbeat_unix` into their
  `state.json` every `HEARTBEAT_INTERVAL = 60` seconds. This constant MUST equal the Rust
  engine's `resume::HEARTBEAT_INTERVAL_SECS`; the engine — never the trainer — decides
  whether a prior run crashed (stale heartbeat) and whether resume is permitted.

## 4. Checkpoint envelope

A checkpoint is a dict (torch.save or equivalent) with keys:

| key | v1 status | contents |
|---|---|---|
| `model` | REQUIRED | model state_dict |
| `opt` | REQUIRED | optimizer state_dict |
| `config` | REQUIRED | the run's resolved config (dict), hashable canonically |
| `step` | REQUIRED | int global step |
| `rng` | REQUIRED (new in v1) | `{python, numpy, torch, cuda?}` RNG states |
| `ema` | optional | EMA weights state |
| `sched` | optional | LR-schedule state (needed for stateful schedules, e.g. WSD∞) |
| `manifest_ref` | optional | path/digest of the RUN_MANIFEST this checkpoint belongs to |

**v1 key aliases** (readers MUST accept; writers SHOULD emit canonical; the reference
implementation reads both and writes canonical):

| canonical | accepted alias | source |
|---|---|---|
| `model` | `state_dict` | LamQuant `checkpoint_manager.py` |
| `opt` | `optimizer` | LamQuant |
| `rng` | `rng_state` | LamQuant |
| `config` | `training_config_hash` (config-by-hash in provenance) | LamQuant; full config becomes canonical going forward |

Extra keys (e.g. LamQuant's `epoch`, `data_cursor`, `saved_at`, provenance fields) are
allowed and preserved by readers.

Writers MUST save atomically (tmp + fsync + rename, keeping the previous checkpoint until
the new one is durable) and SHOULD perform a post-save reload + forward smoke check. The
reference implementation (`tritium.torch.checkpoint`, Stage 1) provides both.

Known v1 deviations (documented per Stage-0 acceptance; to be closed in Stage 3/4):
- `~/blut python/trainer_distill.py` saves `{model, opt, config, step}` — missing `rng`,
  non-atomic save, no heartbeat, no announcement line.
- LamQuant satisfies the envelope via aliases (above) split across
  `checkpoint_manager.py`/`durable_resume.py`; its `resume_key` guard predates §5's
  derivation; no announcement line.

## 5. Resume key

Pinned composition (every implementation, the Rust engine included, must byte-match):

```
config_hash = blake3_hex( canonical_json(config) )
resume_key  = blake3_hex( config_hash + 0x1F + data_digest + 0x1F + contract_version )
```

where `canonical_json` is EXACTLY Python's
`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`
(sorted keys, no whitespace, `\uXXXX`-escaped non-ASCII, shortest-round-trip float repr,
NaN/Inf rejected; `1` and `1.0` canonicalize differently — configs are single-sourced and
type-stable), 0x1F is the unit-separator byte, all pieces UTF-8, and `data_digest` is the
ABIR snapshot digest (LamQuant) or the dataset content hash (LLM cookbook). The engine
derives cache keys and resume admission from it; a trainer handed a checkpoint whose
stored resume key mismatches MUST refuse to resume. Reference:
`tritium.torch.contract.resume_key`.

## 6. RUN_MANIFEST

Written once per run (ULID id), stored by the engine in the ledger/lineage DB and
referenced by the registry entry: argv, canonical config hash, data digests (ABIR or
dataset hashes), tritium version + conformance-manifest hash, git SHAs of every involved
repo, torch/numpy/CUDA versions, GPU + driver, seed, final checkpoint SHA-256.

## 7. Golden fixtures

- `tests/contract/status_stream_v1.golden.jsonl` — a complete valid run stream exercising
  every kind, the announcement line, and interleaved `BLUT_METRIC` lines.
- `tests/contract/envelope_v1.example.json` — the envelope key schema with example values
  (JSON description; real envelopes are torch pickles).
- `scripts/contract_lint.py` — validates a stream (`--stream`) or statically checks a
  trainer source (`--source`) for REQUIRED/RECOMMENDED conformance.

The Rust engine's golden test (`tests/contract_golden.rs`) parses the fixture stream with
the engine's own `protocol.rs` reader — all six kinds including `heartbeat`, prefix
recognition for both `BLUT_*` channels, one-terminal-event ordering, and unknown-kind
rejection.

## 8. Mid-stage checkpoint slots (revision 1.1)

Without this section, an interrupted stage restarts from step 0: each attempt runs in a
fresh stage directory. A stage that opts in (`Stage::checkpoint_slot` returns `true`)
gets a **slot**, a directory that outlives the attempt, and its trainer resumes from
the newest checkpoint in it. The section is additive: a trainer that ignores the
variables below writes no marker, every attempt starts fresh, and nothing else changes.

### Where the slot is

`<root>/<tenant>/<stage>-<cache key>`. The cache key covers the stage's arguments,
schema, code fingerprint and the content of its inputs, so a changed config or input
gets a different slot and cannot resume a stale checkpoint. `<root>` is
`$BLUT_CHECKPOINTS_DIR`, or by default a sibling of the jobs directory named
`<jobs-dir-name>-checkpoints`; it is outside every job directory, so a requeued run,
which is a new job, finds the slot its predecessor used. Rank 0 must be able to reach
it; other ranks never read it.

### Environment the trainer receives

| variable | meaning |
|---|---|
| `BLUT_CHECKPOINT_DIR` | the slot; checkpoints and the marker go here |
| `BLUT_RESUME` | `1`: resume from the newest valid checkpoint; `0`: start at step 0 |
| `BLUT_RUN_ID` | the job id, copied into the marker's `run_id` |
| `BLUT_ATTEMPT_ID` | this attempt's identity, copied into the marker's `attempt_id` |

The stage forwards them with `CheckpointSlot::apply_to`. `srun` and `torchrun` pass the
environment on to every rank.

### What the trainer does

- Writes checkpoints atomically: temp file, fsync, rename, then fsync the directory. The
  envelope is §4's, with canonical keys. Keeps at least the previous checkpoint until the
  new one is durable.
- Under DDP, only rank 0 writes; the others receive the loaded state from rank 0.
- On `BLUT_RESUME=1`, loads the newest checkpoint that verifies and skips, saying why,
  any that is partial (missing or mismatched integrity record), unloadable, missing an
  envelope key, or written for another config or world size. If none verifies, it starts
  at step 0.
- Restores model, optimizer, schedule, RNG and the position in the data, so the step
  count and the loss continue rather than restart.
- Maintains the marker `state.json` (§3) with these fields: `status` (`running`),
  `run_id`, `pid` and `host` (`gethostname`) of the writing process, `heartbeat_unix`,
  `step` and `epoch` of the newest durable checkpoint, `attempt_id`, and
  `resumed_from_step` (the step it loaded, or `null`). It writes the marker atomically
  and refreshes the heartbeat at least every `HEARTBEAT_INTERVAL` seconds.

### What the engine does

For each local attempt it takes an exclusive, non-blocking lock on the slot (held until
the node finishes, released if the process dies). If another process holds it, the
attempt fails with `CheckpointBusy`. Otherwise it reads the marker and its own
`owner.json` record of the last attempt, and decides:

| marker | decision |
|---|---|
| absent, unparseable, or `status: finished` | fresh: the slot is cleared |
| `running`, writer abandoned, `step` set | resume |
| `running`, writer abandoned, no `step` | fresh |
| `running`, writer may be alive | refuse with `CheckpointBusy` |

The writer counts as abandoned when the last attempt belonged to the same engine
invocation (an in-process retry: the previous attempt has returned), when the last
attempt ran in the same Slurm job with a lower `SLURM_RESTART_COUNT` (Slurm requeued the
job), when the marker's `host` is this host and its `pid` no longer exists, or when the
heartbeat is at least `DEFAULT_STALE_AFTER_SECS` old. The engine records each step in the
job's `status.jsonl` as a `stage_checkpoint` event: `fresh`, `resume_offered` (with the
marker's step), `resumed` (with the step the trainer recorded), and after the output is
committed to the cache, `cleaned` (slot deleted) or `kept` (with the reason, e.g. a
failed cache insert). A slot whose stage failed is kept for the next attempt.

The engine never reads checkpoint files. Slots are not created for remote (P2P) attempts,
pipelined or speculative execution.

### Relation to ADR 0088 and `resume::decide_resume`

ADR 0088 planned mid-epoch resume through the `--resume`/`--resume-dir` flags and
`decide_resume`, which the executor consults only on a retry. That path is unchanged and
still serves stages that implement `Stage::resume_handle`. Slots differ in three ways:
the trainer is told through the environment rather than flags; the decision is made for
every attempt, so `plan resume` and a requeued job resume too, not only retries; and a
marker with this job's `run_id` is not taken as proof that its writer is gone.
`decide_resume` assumes that, which holds for a retry but not for a `plan resume` started
while a trainer orphaned by a killed engine is still running. `decide_slot` judges such a
marker by process liveness, Slurm restart count and heartbeat instead.
## 9. Tracking lines (revision 1.2)

Revision 1.2 is additive under the versioning rule above: streams still announce
`BLUT_CONTRACT 1`, and a reader of §1 and §2 alone still reads them. It amends §2 in
three places, each marked below.

### Line forms

| line | what it carries |
|---|---|
| a JSON object whose `kind` is one of §1's six | a control line (§1) |
| `BLUT_CONTRACT <n>` | the announcement (§1) |
| `BLUT_STATUS <json>` | a control line, marked as one; the cookbook runners print these |
| `BLUT_METRIC <json>` | metric values at one point of the run (§2) |
| `BLUT_PARAMS <json>` | parameters of the run, such as its config |
| `BLUT_SUMMARY <json>` | the run's headline values |
| `BLUT_IDENTITY <json>` | the run's join keys |
| `BLUT_ERROR <json>` | an unhandled exception (ADR 0072 B3). Never progress |

Each prefix is followed by exactly one space, and `<json>` is one JSON object on the
same line. A line with `<int>/<int>` followed by spaces and `[`, as in tqdm's
`42/100 [00:05<00:07, 8.40it/s]`, is progress and never a metric. Every other line is
plain output. A reader takes these in order: prefixes, control lines, progress, plain
output. It reads stderr the same way, but a trainer prints its `BLUT_` lines on
stdout, one per `print`, flushed.

A reader:

- treats a line that starts with any other `BLUT_` word as plain output, so a later
  revision's lines pass through it. Emitters MUST NOT invent prefixes, and the lint
  fails one;
- treats a JSON object without a prefix whose `kind` is not one of §1's as plain
  output: a program's own JSON logging is not a protocol error. Behind `BLUT_STATUS `
  an unknown kind is still the protocol error §1 describes;
- reports a line with a known prefix whose payload it cannot read, and treats it as
  neither plain output nor progress.

A stream need not hold control lines. A script may print only `BLUT_` lines, and its
exit code ends it. When a stream holds control lines, §1's terminal rule applies.

### Values that are not finite

A value that is not a finite number is the string `"nan"`, `"inf"` or `"-inf"`
(amends §2, which allowed numbers only). Readers also take, outside strings, the bare
tokens `NaN`, `Infinity` and `-Infinity` that Python's `json.dumps` writes by
default, and read each as its string; and they take the strings in any case, with
`infinity` for `inf`. Emitters SHOULD write the three strings: a bare token is not
JSON (RFC 8259), and the lint fails it. `RunEnded.metrics` in the run ledger never
holds a value that is not finite.

### Coordinates

`step`, `epoch` and `total` say where a line is: the optimizer step, the epoch, and
the number of steps the run takes. They are integers. They are coordinates in every
line, control lines included, and are never folded as metrics. A reader takes a float
with no fraction as an integer and ignores any other value of a coordinate (amends §2,
where they were payload values like any other).

In a `BLUT_METRIC` line `kind` is optional (amends §2, which required it), and so is
`phase`. Both are strings and neither is a metric. Every other value is a number or
one of the three strings; readers ignore booleans, other strings, lists and objects,
and the lint fails them. A line with coordinates and no values is progress only:

```
BLUT_METRIC {"step":10,"total":3000}
```

### The other payloads

- `BLUT_PARAMS`: any JSON object. Readers name a nested value by its dotted path, so
  `{"model":{"depth":2}}` is `model.depth`. Lines add up, and a later value for a name
  replaces an earlier one. Never a secret, and never the value of an environment
  variable.
- `BLUT_SUMMARY`: numbers or the three strings, by name: the values the run is
  summed up with. A later value for a name replaces an earlier one. The engine copies
  the finite ones into the run's `RunEnded.metrics`.
- `BLUT_IDENTITY`: the run ledger's identity keys. `trainer_run_id`, `git_sha`,
  `config_fingerprint`, `pccp_change_id` and `attestation_ref` are strings;
  `checkpoint_sha256` and `ledger_rows` are lists of strings. `blut_job_id` is allowed
  and ignored, since the engine knows the job. A later line's key replaces an
  earlier one.
- `BLUT_ERROR`: any JSON object. The `blut_error` logging helper writes
  `exception_type`, `exception_message`, `traceback` and `stage`, then re-raises.

## 10. The environment of a run (revision 1.2)

These add to §8's table. Each is set when the engine knows its value, and a program
treats every one as optional.

| variable | meaning |
|---|---|
| `BLUT_RUN_UID` | the run in the run ledger: the job id, and `<job>~a<n>` for the n-th attempt of `plan resume` |
| `BLUT_JOB_ID` | the job. A resume does not change it, so trackers key on it |
| `BLUT_JOB_DIR` | the job's directory |
| `BLUT_NODE_IDX` | the index of this node in its plan |
| `BLUT_STAGE_NAME` | the node's stage |
| `BLUT_RUN_DIR` | the stage's directory for this attempt |
| `BLUT_EXPERIMENT`, `BLUT_ARM`, `BLUT_TRIAL` | the experiment, arm and trial the run belongs to |
| `BLUT_SEED` | the seed, a decimal integer from 0 to 2^63 - 1 |
| `BLUT_TRIAL_DIR` | scratch that the trial's jobs share |
| `BLUT_TRACK` | `1`: the engine reads stdout and records the §9 lines. The trainer prints `BLUT_IDENTITY` and `BLUT_SUMMARY` lines and does not write the run ledger itself |

### What a node or script receives

A cookbook node or a script also gets these. Each is optional for the program:

- `BLUT_OUT_DIR`: an existing, empty directory. Everything the program wants kept goes
  there;
- `BLUT_SEED`, as above;
- `BLUT_SMOKE` = `1`: a short preflight run. The program may take fewer steps or less
  data, but runs the same code;
- §8's checkpoint variables, when the node asks for a slot.

`BLUT_RUN_DIR` is the stage's attempt directory. What is left there is not an output.

### The standalone rule

A program MUST also run when no `BLUT_` variable is set: from a plain shell, with
BLUT not installed, it does the same work and writes its outputs where its arguments
say. Whether it then prints §9 lines is its choice. Inside BLUT the same program runs;
there is no second implementation (docs/EXPERIMENTS.md, D20).

## 11. Track records (revision 1.2)

What the engine keeps of the §9 lines: one JSON object per line in `<job
dir>/track/metrics.jsonl` and `track/params.jsonl`. `blut_sdk.track` writes the same
records when it runs without BLUT. They are tagged by `kind`; the Rust types are in
`blut_types::track`.

| kind | fields (`?`: left out when unset) |
|---|---|
| `metric` | `v` (1), `seq`, `at_ms`, `attempt?`, `node_idx`, `stage`, `step?`, `epoch?`, `total?`, `event?`, `phase?`, `source`, `values`, `restricted` |
| `params` | `at_ms`, `node_idx?`, `stage?`, `origin`, `params`, `restricted` |
| `summary` | `at_ms`, `node_idx`, `stage`, `values`, `restricted` |
| `identity` | `at_ms`, `node_idx`, `stage`, `identity`, `restricted` |
| `gap` | `at_ms`, `dropped`, `reason` |

- `at_ms` is when the engine read the line, in unix milliseconds.
- `seq` numbers a job's metric points from 0 and continues across `plan resume`.
  `attempt` is the resume attempt, from 2.
- `event` holds the line's `kind`, such as `epoch`, or a control line's kind, since
  `kind` tags the record.
- `source` is `status` (a control line), `metric` (a `BLUT_METRIC` line), `sdk`
  (written by the SDK) or `tqdm`.
- `values` and summary values are numbers or the three strings. A control line gives a
  metric point too, from its numbers: a `step` line's `loss`, `lr` and `vram_mb`. A
  line with no values gives no point, and progress and `BLUT_ERROR` lines give none.
- `params` are flat, by dotted name. `origin` is `engine` (what the engine launched),
  `trainer` (a `BLUT_PARAMS` line) or `sdk`.
- `gap` says that `dropped` lines were not recorded, and why.
- `restricted` (revision 1.4) says whether the line carried restricted data: a
  `data_class` on its payload, or on the `update` it forwards, that is not a string or
  does not read `public` or `internal` in any case (docs/EXPORT_BOUNDARY.md §9). It is
  read before the payload is reduced to the record and is always written. A record
  without it was written before revision 1.4 and is read as restricted. No export draws
  from a restricted record; the local views show it. The engine's own `params` record
  (`origin` `engine`) is never restricted.

Readers ignore fields they do not know.

## 12. The reference call script (revision 1.2)

`tests/contract/track_stream_v1.golden.jsonl` is, byte for byte, what this script
prints with `BLUT_TRACK=1`, and `blut_sdk.track` must print the same. Each line is a
prefix and `json.dumps(payload, sort_keys=True, separators=(',', ':'))`.

```python
# CONTRACT.md §12 reference call script: prints track_stream_v1.golden.jsonl.
import blut_sdk.track as track

run = track.init(
    project="demo",
    config={"lr": 0.001, "seed": 7, "model": {"depth": 2, "name": "mlp"}},
)
track.log({"loss": 2.5, "acc": 0.1}, step=1)
track.log({"loss": 1.25, "acc": 0.4, "debug": True}, step=2)
track.log({"val": {"loss": 1.5, "acc": 0.35}, "epoch": 1}, step=3)
track.log({"loss": float("nan")}, step=4)
track.log({"grad_norm": float("inf"), "lr_scale": float("-inf")}, step=5)
run.config.update({"batch_size": 32})
track.identity(git_sha="0123abc", config_fingerprint="cfg-1")
run.summary["best_acc"] = 0.4
run.summary["final_loss"] = float("nan")
track.finish(0)
```

What each of its calls prints:

| call | prints |
|---|---|
| `init(project, config=c)` | `BLUT_CONTRACT 1`, then `BLUT_PARAMS` of `c` when `c` is not empty |
| `log(d, step=n)` | `BLUT_METRIC` of `d` with `"step": n`. Nested objects are flattened with `/`, booleans are dropped, and a value that is not finite is its string |
| `run.config.update(d)` | `BLUT_PARAMS` of `d` |
| `identity(**f)` | `BLUT_IDENTITY` of `f` |
| `run.summary[k] = v` | nothing yet |
| `finish(exit_code)` | `BLUT_SUMMARY` of the summary, when it is not empty |

`tests/contract/track_stream_v1.expected.jsonl` holds the §11 records the engine
makes of that stream, read from node 0, stage `train`, attempt 2, the n-th line at
`at_ms` 1765400000000 + 1000·n. `tests/contract_golden.rs` checks both golden streams
through `blut_types::track::classify_line`, and `scripts/contract_lint.py --stream`
passes both.

## 13. Stopping at the next checkpoint on request (revision 1.3)

A preemptible stage gives its GPU back when a participation profile takes it
(docs/PARTICIPATION.md P7, P12). Without this section it is asked with SIGTERM: it
checkpoints at the next safe point and exits. This section lets it be asked instead to
stop at its **next scheduled checkpoint**, so no work is lost and no extra checkpoint is
written. It is additive: a stage that does not declare it sees none of the variables
below, and nothing else changes.

### Declaring it

A command node declares `drain = true` in its DAG file. It needs `preemptible = true`,
which needs `checkpoint = true` (§8). A library stage declares it with
`Stage::checkpoint_slot`, `Stage::preemptible` and `Stage::drains` all `true`, and
forwards the files to its trainer ("Library stages" below).

### Environment the command receives

Beside §8's variables, only when the node declares `drain` and has a slot:

| variable | meaning |
|---|---|
| `BLUT_DRAIN_FILE` | an absolute path that does not exist at launch. When it exists, stop at the next scheduled checkpoint |
| `BLUT_CHECKPOINT_STATUS` | an absolute path the command may write its checkpoint status to |

Both are in the job's state area, outside the slot, and the directory holding them
exists at launch.

### The drain file

The engine creates it atomically when a drain is asked. Its content is one JSON object:

```json
{"schema":"blut.drain-request/v1","requested_unix_ms":1766448000000,"reason":"...","profile":"game"}
```

The command needs only to know that the file exists; the content is for logs. Each time
it writes a scheduled checkpoint, the command checks for the file once that checkpoint
is durable (§8: renamed and the directory synced). If the file is there, it exits with
status **75**. If the engine removes the file before that, the drain is cancelled and
the command runs on. The engine removes a drain file left from an earlier attempt
before it starts the next.

### The checkpoint status file

The command may write, atomically (a temp file, then rename), after each checkpoint and
at most every 10 s otherwise:

```json
{"schema":"blut.checkpoint-status/v1","step":1200,"last_checkpoint_step":1000,
 "last_checkpoint_unix_ms":1766448000000,"next_checkpoint_step":2000,
 "next_checkpoint_eta_unix_ms":1766448300000,"updated_unix_ms":1766448120000}
```

Every key but `schema` may be `null` or left out. The engine treats the file as
untrusted peer text: a regular file of at most 64 KiB, never read through a symlink,
whose `schema` is `blut.checkpoint-status/v1`; it keeps only whole numbers from 0 to
2^64 - 1 and ignores other keys. It shows what an immediate stop would lose and when the
next checkpoint is due. The file is kept across a resume and removed on a fresh start.

### Exit status

| status | meaning |
|---|---|
| `75` after a drain or SIGTERM | stopped at a checkpoint on request; resume me. Preempted: not done, not failed, and no retry is spent |
| `0` (a success code) | finished, even after a request |
| any other, after SIGTERM or SIGKILL | preempted, as in P7 |
| any other, without a request | a failure, as before; `75` with no request included |

On SIGTERM the command checkpoints at the next safe point and exits 75, with or without
`drain`. SIGKILL needs nothing from the command.

### Library stages

A compiled-in stage (`blut::framework::Stage`) that runs a trainer subprocess takes part
through its context. Everything named here is exported from `blut::framework`.

| item | what |
|---|---|
| `fn preemptible(&self, args: &Self::Args) -> bool` | it gives its GPU back when asked (P7). Default `false` |
| `fn drains(&self, args: &Self::Args) -> bool` | it can also stop at its next checkpoint (this section). Default `false`; counts only with `preemptible` and a slot |
| `StageContext::handoff: Option<StageHandoff>` | set by the engine when the stage drains and has a slot: `drain_file()`, `status_file()`, `env_vars()` (the two variables above, as `(&'static str, String)` pairs) and `apply_to(&mut std::process::Command)` |
| `StageContext::release: ReleaseSlot` | where the stage puts its handle: `set(handle)` once the trainer runs, `clear()` when it has ended |
| `#[async_trait] trait StageRelease: Send + Sync` | `async fn terminate(&self) -> bool` (SIGTERM, for `graceful`) and `async fn kill(&self) -> bool` (SIGKILL, for `now`, and when the grace ends); each returns whether a signal was sent |
| `StageError::Preempted { detail: String }` | what the stage returns when its trainer exited 75 |

The engine watches the node's release request while the stage runs. For a drain it
creates the drain file; for `graceful` it calls `terminate`, then `kill` after
`preempt_grace_secs`; for `now`, `kill`. A stage with no handle in the slot, or whose
handle returns `false`, is stopped through `StageContext::cancel` instead. How the
attempt ends:

| the stage returns | after | it counts as |
|---|---|---|
| `Err(StageError::Preempted { .. })` | a request | preempted: requeued, resumed from its slot, no retry spent |
| `Err(StageError::Preempted { .. })` | no request | a failure (so a stage cannot requeue itself) |
| any other `Err` | `terminate`, `kill` or the cancel token | preempted |
| `Ok` | anything but the cancel token | done |
| `Ok` | the cancel token | preempted: its output is not trusted |
| any other `Err` | no signal | as before |

A run ledger record of a run that ends here has the outcome `preempted` (§ run ledger in
docs/EXPERIMENTS.md).
