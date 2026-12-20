# The H2 bake-off: is blut better than today's wrappers?

The owner, 2026-12-11: "H2 is also approved once we know and prove blut does
the job better, through running ci through it and testing if it works,
putting in the blender." H2 replaces the host's `heavy`, `oneoff` and
`priority-build` with the S5 shims, which send every job through `blut run`.
This bake-off is the proof: the same jobs, on the same schedule, through both,
judged by criteria written down before any recorded run.

Everything lives in `scripts/bakeoff/`:

| File | What it is |
|---|---|
| `criteria.toml` | What "better" means: each criterion's metrics, direction, threshold and floor. An unknown key is refused. |
| `jobs.toml` | The jobs: real CI commands of the owner's repositories at pinned commits, and one planted memory hog. |
| `schedule-ci4.toml` | Who submits what, when: four agents push to four repositories within two minutes, then one pushes again (a supersede), with a batch memory hog in the middle. |
| `schedule-ci4s.toml` | ci4 with the superseding push 2 s after the first, so supersede is exercised while the first job is still live (in ci4 a warm first job ends long before the second push). |
| `schedule-trace13.toml` | The S6-harness synthetic trace (`trace-ci13.jsonl`) through `load.py`, for a repeatable shape with no repositories. |
| `schedule-smoke.toml` | One short job: the plumbing check. |
| `broker.candidate.toml` | The broker configuration arm B runs with, in scratch state. |
| `run.sh` | The orchestrator: guards, clones, warm-up, the runs, the verdict. |
| `bakeoff.py` | The job side: `plan`, `prepare`, `replay`, `wlat`, `metrics`. |
| `stamp.sh` | Put between each wrapper and its job: records the start, the unit and its limits. |
| `verdict.py` | Turns the runs into BETTER, WORSE or NO DIFFERENCE. |
| `schedule-present.toml`, `schedule-away.toml` | Participation (below): trace13's CI load through blut alone under the `present` or `away` profile. |
| `schedule-present-smoke.toml`, `schedule-away-smoke.toml`, `trace-participation-smoke.jsonl` | Their plumbing checks: two small jobs. |
| `broker.participation.toml` | The `present` and `away` profiles, appended to arm B's broker.toml by those schedules. |
| `participation.py` | Judges participation runs: PASS or FAIL. |

The committed criteria, jobs and schedules are the contract. Do not edit them
to fit a result: a changed file has a new sha256, every run records the
sha256 of the files it used, and `verdict.py` refuses to compare runs of
different schedules or jobs files.

## The arms

- **W, the wrappers as installed.** Each job runs as
  `~/.local/bin/<wrapper> stamp.sh … -- timeout … CMD`, the way the owner's
  scripts call them today (HPR's `check_ci.sh` exports `HEAVY_SLOTS=4` on the
  4tb pool, as its runners do).
- **B, blut through the S5 shims of this tree.** The same command line, but
  the wrapper is `contrib/wrappers/heavy` (and `oneoff` and `priority-build`
  rewritten to call it), and `blut` on PATH is the binary under test
  (`--blut`). The shim runs `blut run --class ${HEAVY_CLASS} --needs
  pool=heavy-<pool>:1 … --attach`; `HEAVY_CLASS` is the job's class (`ci`, or
  `batch` for heavy non-CI work). The shim has no supersede or extra-needs
  flags, so a small `blut` wrapper in the run's `bin/` adds the submission's
  `--supersede KEY --supersede-ref REF --generation N` and appends
  `needs_extra` to `--needs`. blut's state is scratch under the run directory:
  `BLUT_BROKER_CONFIG` (a copy of `broker.candidate.toml`),
  `BLUT_ADMISSION_DIR`, `BLUT_EXP_STATE_DIR`, `BLUT_REGISTRY_DB`, `LAMU_TRAIN_*`
  and `XDG_{CONFIG,DATA,STATE,CACHE}_HOME`. Nothing under `~/.config`,
  `~/.local/state` or the user's systemd configuration is written.
- **A, idle.** Each run starts with phase A, the probe's idle baseline. The
  load phase is L.

Arms alternate **ABBA** across repetitions (W B, then B W; `--order ABAB` for
W B, W B), with at least two repetitions per arm. Before the first recorded
run, one unrecorded pass through arm W warms the build caches, so neither arm
pays for a cold cache the other does not. A difference inside the run-to-run
spread is NO DIFFERENCE, not a win.

Both arms share the host's legacy flock files (`$XDG_RUNTIME_DIR/heavy`): the
candidate's heavy pools mirror them, so other sessions' `heavy` jobs count
against both arms alike.

## Running it

Build blut from this tree, then:

```sh
# Print both arms' exact commands; touches nothing.
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-ci4.toml --dry-run

# The plumbing check: one job per arm, no quiet-host preflight, marked SMOKE.
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-smoke.toml --smoke \
  --blut "$PWD/target/release/blut" --out /tmp/blut-bakeoff-smoke --yes

# The recorded run (a quiet host; about 2 hours for ci4).
d=/mnt/4tb/artifacts/BLUT/keep/bakeoff/$(date -u +%F)
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-ci4.toml \
  --blut "$PWD/target/release/blut" --reps 2 --out "$d/ci4" --yes
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-trace13.toml \
  --blut "$PWD/target/release/blut" --reps 2 --out "$d/trace13" --yes
```

`run.sh` refuses (exit 3) when `/mnt/4tb` has under 200 GB free or `/` under
80 GB, and, except with `--smoke`, when the S6 preflight
(`scripts/responsiveness/sample.py --preflight`) finds the host loaded. Other
sessions load this box heavily: when the preflight refuses, wait. Never stop
or pause another session's jobs or runners to get a quiet host. Nothing
starts without `--yes`.

Each run is `<out>/r<rep>-<arm>/`: `meta.json`, `phases.jsonl`,
`probe.jsonl`, `samples.jsonl`, `wlat.jsonl`, `jobs.jsonl`, `logs/`,
`summary.json` (S6-harness `report.py`), `metrics.json`, and for arm B the
`broker.toml` it ran with. The verdict is `<out>/verdict.json` and
`verdict.md`, with `verdict.json.sha256`. Recorded results go to
`/mnt/4tb/artifacts/BLUT/keep/bakeoff/<date>/` and are cited by path and
sha256; they are never committed.

Exit codes of `run.sh` and `verdict.py`: 0 BETTER; 1 WORSE or NO DIFFERENCE
(H2 is not proven); 2 usage, missing `--yes`, or an incomplete run or input
(fails closed); 3 (`run.sh` only) the host is not quiet or short of disk. A
`--smoke` run exits 0 when the plumbing worked, and its verdict reads
`SMOKE (...; not a verdict)`. `verdict.py` refuses SMOKE runs without
`--smoke`.

The clones are `git clone --shared` copies under
`/mnt/4tb/tmp/blut-bakeoff/` (`<project>-<commit12>`), detached at the
pinned commit, so the owner's checkouts gain no worktree entries. Delete the
directory when the bake-off is over. Cargo build folders follow the global
cargo config (`/mnt/4tb/build`).

## The criteria

`verdict.py` takes the median of each metric over each arm's repetitions. The
**spread** is the larger of the two arms' ranges (max minus min). For a
metric:

- **BETTER** when blut's median is better by more than the spread and the
  metric's floor;
- **WORSE** when it is worse by more than the spread, the floor and the
  tolerance (a fraction of the wrappers' median), or when any repetition of
  arm B exceeds the metric's `max`;
- **NO DIFFERENCE** otherwise.

A criterion is WORSE if any of its metrics is, else BETTER if any is, else NO
DIFFERENCE. **Overall BETTER** needs correctness, no criterion WORSE, and a
BETTER on throughput or responsiveness (`strict_win`). Any WORSE makes the
overall WORSE.

| Criterion | What it measures | Kind |
|---|---|---|
| correctness | Every submission that is neither superseded nor planted ends with the same exit status and the same test counts (cargo, nextest and pytest summaries in its log) in every repetition of both arms. One loss makes the verdict WORSE whatever else improves. A job that differs between repetitions of arm W alone is flaky: the verdict is then at most NO DIFFERENCE. | guard |
| throughput | `makespan_s` (first submit to last exit), `completion_p50_s` and `completion_p95_s` (submit to exit) of the compared jobs. | compared |
| responsiveness | The S6 probe SLOs during phase L, from `summary.json`: P1 tick p99, p999 and janky share; P2 session.slice stall shares; P3 the probe unit's (app.slice) stall shares; P4 and P5 against the idle baseline; P6 IO p99. | compared |
| resource_safety | `oom_outside_jobs` (system OOM kills beyond the planted hog's, ceiling 0), peak memory pressure on session.slice and the probe's unit, peak swap use, and the p99 of a 4 KiB write + fdatasync on `/mnt/4tb` every 2 s. | compared |
| fairness | `wait_share_excess`: the largest share of all queue wait (submit to start) one project bore, beyond its equal share. | compared |
| supersede | Arm B: the superseded submission (`a1`) is cancelled (ends non-zero) or never starts. The wrappers cannot supersede, so a pass is NO DIFFERENCE and the win shows in throughput; a failure is WORSE. | guard |
| limits | Arm B: each job's unit (from `/proc/self/cgroup`, read by `stamp.sh`) is in its class's slice with the class's `MemoryMax`, `MemorySwapMax`, `CPUWeight` and `IOWeight` (`systemctl --user show`), and the planted hog (`ram=1G`, touches 3 GiB, swap capped at 1 GiB) dies. That it dies alone is correctness plus `oom_outside_jobs`. | guard |
| overhead | Arm B: blut's own CPU per job (the driver's rusage: the shim and `blut run`, never the job, which runs in its own unit) at p95, at most 2 s; and the time to start the first submission of a repetition, at most 5 s beyond arm W's. | guard |

A guard that holds is NO DIFFERENCE; a guard that fails is WORSE.

`verdict.py` fails closed (exit 2) on: a missing or truncated
`summary.json`, `jobs.jsonl` or `metrics.json`; a job that did not finish
inside the schedule's window; a run whose idle baseline broke an SLO (the host
was not quiet); fewer repetitions than `min_reps`; runs of different schedule
or jobs files; a run given as the wrong arm; a SMOKE run without `--smoke`; or
a criteria file with an unknown key.

## Participation

docs/PARTICIPATION.md asks for proof, on this desktop, that blut can take all
of the machine when nobody uses it and stay out of the way when someone does
(PT-PROOF). Two schedules carry it; both run arm B only, and
`participation.py` judges them against `[participation]` in `criteria.toml`.
No recorded run exists yet: it runs before the 0.4 release, after PT-CAP
puts the profile caps on blut's slice.

| Schedule | Profile | What it proves |
|---|---|---|
| `schedule-present.toml` | `present`: 40% of the cores, 6 GB, no GPU | A scripted 144 Hz renderer keeps its frame times under full CI load: phase L's frame-time p50, p95 and p99 and missed-frame fraction against the same run's idle phase A. |
| `schedule-away.toml` | `away`: no cap | The host's CPU is busy (at least 90%) whenever the trace's declared demand is at or above its cores (P1). |

The load is trace13's shape (13 CI projects and a trial-like batch job,
about 49 cores of declared demand at the start, at half time scale) through
`load.py`, so it needs no repositories and repeats exactly. The trace13 rerun
that docs/PARTICIPATION.md also asks for is the H2 schedule above, run again
with `broker.candidate.toml` as PT-ADM leaves it.

**The frame-time probe** (`scripts/responsiveness/frametime.py`) stands in
for a game: a frame loop paced to a 144 Hz display, each frame a fixed CPU
workload calibrated at start to half the frame budget. A frame starts at a
vsync deadline, works, and is shown at the first deadline after it is ready;
each deadline it passed while not ready is a missed frame. The frame time is
the time between two frames becoming ready, as a frame-time overlay shows
it. It is a CPU loop, not a GL or Vulkan renderer, on purpose: the bake-off
may not touch the GPU (that needs the owner's go), a headless GL context would
land on the GPU the owner's games use, and the GPU side of participation is
PT-GPU's (P7). What the `present` cap has to protect is the CPU time a
game's main thread needs to make its deadline, which is what the loop
measures. It runs in `app.slice` beside the S6 probe, in its own unit.

**How a run forces the profile.** For a schedule with a `profile`, `run.sh`
appends `broker.participation.toml` to arm B's scratch broker.toml, runs
`blut host presence set PROFILE --for …` in the run's scratch state before
phase A (so the owner's own session does not decide it), and runs `blut
queue tick` every 10 s in a transient unit, as the installed timer would.
After phase L it clears the override. Nothing outside the run's scratch state
is written by the harness; the caps themselves are blut's (PT-CAP).

**Judging.** `participation.py` reads the run, not the configuration:

- the profile was in force: every phase-L sample shows presence forced to
  the profile, and the caps the kernel enforces on blut's queue slices (the
  tightest `cpu.max`, `memory.high` and `memory.max` on each slice's cgroup
  path, which `sample.py` now records as `limits`) are at most 40% of the
  host's cores and 6 GB under `present`, and absent under `away`;
- `present`: each of p50, p95 and p99 under load at most 1.10, 1.25 and 1.50
  times idle (a rise under 1 ms is no difference), and at most 1 more missed
  frame in 100 than idle;
- `away`: the CPU busy fraction (`/proc/stat`) over the seconds where the
  trace's nodes, started as soon as their job was submitted and their
  dependencies ended, declare at least the host's cores, skipping the first
  10 s of each such span, is at least 0.90.

A run PASSes when all of its checks hold; the verdict is PASS when every
repetition passes and there are at least two. It fails closed (exit 2) on a
missing or truncated input, a run of another schedule, a SMOKE run without
`--smoke`, an idle phase that missed more than 1% of its frames (the host was
not quiet), or a load that saturated the host for under 60 s (nothing to
judge).

```sh
# Plumbing checks (short and light; marked SMOKE, never cited):
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-present-smoke.toml --smoke \
  --blut "$PWD/target/release/examples/blut_cli" --out /tmp/blut-participation-smoke-present --yes
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-away-smoke.toml --smoke \
  --blut "$PWD/target/release/examples/blut_cli" --out /tmp/blut-participation-smoke-away --yes

# The recorded runs (a quiet host; after PT-CAP):
d=/mnt/4tb/artifacts/BLUT/keep/bakeoff/$(date -u +%F)
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-present.toml \
  --blut "$PWD/target/release/examples/blut_cli" --reps 2 --out "$d/present" --yes
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-away.toml \
  --blut "$PWD/target/release/examples/blut_cli" --reps 2 --out "$d/away" --yes
```

Each run directory also holds `frametime.jsonl` (schema
`blut.frametime/v1`); `python3 scripts/responsiveness/frametime.py summarize
RUN/frametime.jsonl --phases RUN/phases.jsonl` folds it. The verdict is
`<out>/verdict.json` (`blut.participation-verdict/v1`) and `verdict.md`. The
results go in docs/DISTRIBUTED_VALIDATION.md when recorded.

Before the recorded run, `broker.participation.toml` follows PT-CAP's profile
syntax (it uses the S2b presence envelope as parsed today). Until PT-CAP
lands, a `present` run fails its cap check, which is the point: the proof
reads the caps the kernel enforces, not the configuration that asks for them.

## What this does not cover

- HPR's self-hosted runner guard (`RUNNER_NAME=hpr-local-N` makes
  `check_ci.sh` take its own slots and headroom checks) is not exercised: the
  bake-off does not pose as a GitHub runner. `check_ci.sh lint` runs with HPR's
  4-slot setting through the wrapper instead. The LamQuant runner interlock
  (`interlock.sh`) gates only the GitHub runner, so no bake-off job passes it.
- The synthetic trace's jobs carry no test counts or units: on that schedule
  correctness is the exit status, and supersede and limits are not exercised.
- GPU work, the GitHub App (blut-gha) and presence freezing are out of scope:
  each needs the owner's go. The participation proof's frame-time probe is a
  CPU loop for the same reason; GPU release (PT-GPU) is proved separately.

Tests: `tools/test_bakeoff.py` (fixtures in `tools/fixtures/bakeoff/`,
written by `gen_fixtures.py` there; the participation fixtures are built in
the tests), run by CI's release-gates job.
