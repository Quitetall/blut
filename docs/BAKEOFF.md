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
| `schedule-cluster.toml`, `schedule-cluster-smoke.toml` | Two nodes (below): trace13's CI load, or two small jobs, on one node against spread over two, each node under its own profile. |
| `loopback-ssh.sh` | The `ssh` a loopback node is reached through: runs `blut node-exec` on this host with that node's own scratch state. |
| `cluster.py` | Judges two-node runs: BETTER, WORSE or NO DIFFERENCE on makespan and per-job completion. |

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
  `needs_extra` to `--needs`. A trace schedule (trace13) makes no shim call:
  each job is a `load.py` DAG file, which arm W runs node by node through the
  job's wrapper and arm B as one `blut run` with the job's class. That `blut
  run` gets a `--pool` for each pool the shim takes for the wrapper, so every
  node holds one slot of each (`priority-build` and `heavy:wd`: `heavy-wd`;
  `oneoff`: `heavy-oneoff`; `heavy`: `heavy-4tb` and `heavy-4tb-default`).
  `broker.candidate.toml` gives the pools the installed wrappers' slot counts
  (4tb 2, or 4 with `HEAVY_SLOTS=4`; wd 4; oneoff 2), so both arms run as many
  nodes at once. A pooled node never gets the idle weight (`idle_except`,
  docs/HOST_SCHEDULING.md), so the trial-like batch job's nodes, which hold
  `heavy-4tb` slots, run at a numeric weight (100 unless set), not idle. The
  trace13 runs of 2026-12-20 predate this: their arm B took no slots, so the
  11 jobs that arrive at 0 s all started at once.
  blut's state is scratch under the run directory:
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
  --blut "$PWD/target/release/examples/blut_cli" --out /tmp/blut-bakeoff-smoke --yes

# The recorded run (a quiet host; about 2 hours for ci4).
d=/mnt/4tb/artifacts/BLUT/keep/bakeoff/$(date -u +%F)
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-ci4.toml \
  --blut "$PWD/target/release/examples/blut_cli" --reps 2 --out "$d/ci4" --yes
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-trace13.toml \
  --blut "$PWD/target/release/examples/blut_cli" --reps 2 --out "$d/trace13" --yes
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
| resource_safety | `oom_outside_jobs` (system OOM kills, `/proc/vmstat`, less those the kernel made in a planted hog's unit, ceiling 0: a hog's unit has `OOMPolicy=kill`, so one OOM kills every process in it and each counts. `bakeoff.py metrics` writes `oom_kill_planted`: between two samples where a dead hog lived, its slice's kills (`memory.events`) less every other unit's (`sample.py` `unit_oom_kills`). Kills stay outside when the slice was not sampled, another unit of it ended or a run's job ran there unseen in that interval, or, for samples without unit counts, any other job of the run shared the slice then; a `metrics.json` without `oom_kill_planted` is refused), peak memory pressure on session.slice and the probe's unit, peak swap use, and the p99 of a 4 KiB write + fdatasync on `/mnt/4tb` every 2 s. | compared |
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
The runs recorded on 2026-12-20 failed (verdicts in
docs/DISTRIBUTED_VALIDATION.md): `present` missed its frame-time limits, and
`away` ran under the `present` runs' leftover caps (see "Caps between arms").
A recorded rerun that passes is still owed.

| Schedule | Profile | What it proves |
|---|---|---|
| `schedule-present.toml` | `present`: 40% of the cores, what memory is free less 8 GB (P15; 6 GB until 2027-01-01), no GPU | A scripted 144 Hz renderer keeps its frame times under full CI load: phase L's frame-time p50, p95 and p99 and missed-frame fraction against the same run's idle phase A. |
| `schedule-away.toml` | `away`: no cap | The host's CPU is busy (at least 90%) whenever the trace's declared demand is at or above its cores (P1). |

The load is trace13's shape (13 CI projects and a trial-like batch job,
about 49 cores of declared demand at the start, at half time scale) through
`load.py`, so it needs no repositories and repeats exactly. With no arm W to
match, its jobs take no `heavy-*` pool slots: every node starts as soon as
its job is submitted and its dependencies end, as the `away` check assumes.
The trace13 rerun that docs/PARTICIPATION.md also asks for is the H2
schedule above, run again with `broker.candidate.toml` as PT-ADM leaves it.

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

**Caps between arms.** blut's caps are its own runtime drop-ins
(`$XDG_RUNTIME_DIR/systemd/user.control/<slice>.d/40-blut-participation-*.conf`,
each naming the state directory that wrote it) and outlive a run's scratch
state: the 2026-12-20 `away` runs ran under the `present` runs' caps. So
`run.sh` removes such drop-ins on the slices arm B's broker.toml runs work
in or caps (`sched_cap_slices`: `[queue.slices]`, `[presence] slice` and
their parents; `ci.slice` here), with one `systemctl --user daemon-reload`
when there were any, before and after each arm (W included) and on exit.
Drop-ins on other slices, and those another blut that still ticks holds
(PT-CAP Owners), are never touched. The run is refused (exit 3) while
`blut-presence.timer` or `blut-presence.service` is active (the installed
blut's ticks would cap, freeze and thaw beside the run's), while another
ticking blut holds caps on those slices, or while those slices have, in the
runtime or the persistent control directory
(`$XDG_CONFIG_HOME/systemd/user.control`, where `set-property` without
`--runtime` writes), a drop-in that sorts after blut's and sets a capped
property (`50-CPUQuota.conf`, `50-MemoryHigh.conf`, `50-AllowedCPUs.conf`,
an `override.conf`, …). PT-PIN's `AllowedCPUs` drop-in is one of blut's
caps here like the others: lifted between arms, so the `away` arm starts on
every CPU.
Such a drop-in is the owner's, or an older blut's, and would decide the caps
in both arms. `--dry-run` prints both.

**Judging.** `participation.py` reads the run, not the configuration:

- the profile was in force: every phase-L sample shows presence forced to
  the profile, and the caps the kernel enforces on blut's queue slices (the
  tightest `cpu.max`, `memory.high` and `memory.max` on each slice's cgroup
  path, which `sample.py` now records as `limits`) are at most 40% of the
  host's cores under `present`, and absent under `away`; under
  `away` no slice may be pinned either (`limits.cpus_allowed`: the CPUs in
  the slice's `cpuset.cpus.effective` when fewer than the user manager's,
  PT-PIN). `present` records the pin but does not require it (a host
  without efficiency cores or the cpuset controller has none);
- `present`: the host kept memory for the desktop: `MemAvailable` in every
  phase-L sample at least `memory_available_min` (4 GB, half the profile's
  8 GB `ram_reserve`). Its `ram = "free"` admits by what is free and caps no
  slice (docs/PARTICIPATION.md P15), so no memory cap is required; until
  2027-01-01 the check was a cap of at most 6 GB, under which the
  2026-12-31 run held 8 of its 14 jobs all hour;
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

`broker.participation.toml` uses PT-CAP's profile syntax (`cpu = "40%"`,
`ram = "free"` with `ram_reserve = "8G"`, `gpu = false`): the presence tick
puts the CPU cap and pin on `ci.slice`, the common slice of arm B's ci and
batch classes, and the ledger admits its jobs by what memory is free. The proof reads the caps the
kernel enforces, not the configuration that asks for them.

## Two nodes

docs/PARTICIPATION.md asks for evidence that CI spread across the desktop and
a second machine, each under its own participation profile, does better than
the same CI on one machine (PT-PROOF2). A schedule with a `[cluster]` table
carries it. It runs two arms of blut, never the wrappers:

- **B, one node**: every job of the trace on the first node (the submitter),
  under that node's profile;
- **C, the cluster**: the same jobs, the same submissions, spread over every
  node, each node under its own profile.

```toml
arms = ["B", "C"]
broker_extra = "broker.participation.toml"   # defines the profiles

[cluster]
placement = "split"                          # or "auto"

[[cluster.node]]                             # the first node submits
name = "desk"
profile = "present"

[[cluster.node]]
name = "spare"
profile = "away"
```

| Schedule | What it runs |
|---|---|
| `schedule-cluster.toml` | trace13 at half time scale: `desk` under `present` (40% of the cores, free memory less 8 GB) alone, against `desk` and `spare` (`away`, no cap). |
| `schedule-cluster-smoke.toml` | The plumbing check: the two participation smoke jobs, one per node in arm C. |

**Nodes.** Each node has its own scratch state (`BLUT_BROKER_CONFIG`,
`BLUT_ADMISSION_DIR`, `XDG_*`, ..., and `BLUT_NODE_ID` set to its name), so
its own admission ledger, run history and presence. Its `broker.toml` is
`broker.candidate.toml` with its own `[queue.slices]`
(`blutbko<run>n<i>-ci.slice` and `-batch.slice`, under
`blutbko<run>n<i>.slice`), then `broker_extra`. `bakeoff.py cluster-setup`
writes them, and `nodes.json` in the run directory records them. Before
phase A, run.sh forces each node's presence to its profile in that node's
state and starts a presence tick per node, so PT-CAP puts each profile's caps
on that node's own slice only (P4). After phase L, `bakeoff.py
cluster-snapshot` records in `nodes.json` the participation each node had in
force (`blut host show --json`). Then run.sh clears the overrides, stops the
run's slices, and reverts the runtime properties the caps set on them
(`systemctl --user revert`), so nothing of the run outlives it.

**Placement.** In arm C, the first node's `broker.toml` lists every other
node as `[hosts.<name>]` (docs/GENERAL_RUNNER.md, Placement), and every job
is still submitted on the first node with `blut run`. With `placement =
"split"`, the trace's jobs in arrival order go to node 1, 2, 1, 2, and so on:
a job for the first node runs there as in arm B, and a job for another node
has `launch = "ssh:<node>"` on every plan node, so it waits for that node's
own admission (P4) and never runs on the submitter instead. With `placement =
"auto"`, every plan node has `launch = "auto"` and blut places it (PT-PLACE).
Under the P1 defaults the submitter's admission starts everything at once,
so without run history auto keeps every job on the submitter, and its
verdict is at most NO DIFFERENCE. Each job record in `jobs.jsonl` gains
`assigned` (the split's node, or `auto`) and `ran_on`, the nodes its plan
nodes ran on. `ran_on` is read from the submitter's job directories:
`stage_placed` with `target: "ssh"` names the host.

**Loopback nodes.** Until the owner picks the second machine
(docs/PARTICIPATION.md section 5), every node after the first is a loopback
node on this host. blut reaches it through `loopback-ssh.sh` as its
`BLUT_SSH_PROGRAM`. The script takes ssh's arguments, looks up the
destination's environment file (`<run>/loopback/<node>.env`), and runs the
remote command (`blut node-exec`) through `sh` with that node's state in
place of the submitter's. A destination without a file is refused with exit
255, as ssh refuses an unreachable host. A loopback node shares this host's
CPU, memory and disks with the first node, so a loopback run proves the
plumbing and the profiles, not a speed-up. It is a smoke run, never cited.

**Judging.** `cluster.py` reads `[cluster]` of `criteria.toml`. Arms
alternate BC, then CB, as the H2 arms do.

| Criterion | What it measures |
|---|---|
| correctness | Every job ends with the same exit status in every repetition of both arms. One difference is WORSE. |
| spread | Arm C ran work on at least `nodes_used_min` (2) nodes, or the cluster was not used and the verdict is at most NO DIFFERENCE. Under `split`, a job that ran anywhere but its pinned node is WORSE. |
| throughput | `makespan_s` (first submit to last exit), `completion_p50_s` and `completion_p95_s` (submit to exit), each the median over an arm's repetitions. BETTER when arm C is lower by more than the run-to-run spread and 5 s. WORSE when it is higher by more than those plus 10% of arm B's. |
| per_job | Each job's median completion under arm C against arm B's. A job is slower when it takes 10 s and 25% more. Any slower job is WORSE: a spread that shortens the makespan by starving one job is not better. The verdict lists every job with both times and where it ran. |

BETTER overall needs correctness, no WORSE, the cluster used, and a BETTER
on the makespan or the p95 completion. `cluster.py` fails closed (exit 2) on
a missing or truncated input, a job that did not finish, a run of another
schedule or given as the wrong arm, an arm-B job that ran off the first
node, a node whose profile in force (`nodes.json`) was not the schedule's,
fewer than 2 repetitions per arm, or a SMOKE run without `--smoke`. The
verdict is `<out>/verdict.json` (`blut.cluster-verdict/v1`) and
`verdict.md`.

```sh
# The plumbing check: two loopback scratch nodes on this host (SMOKE, never cited).
scripts/bakeoff/run.sh --schedule scripts/bakeoff/schedule-cluster-smoke.toml --smoke \
  --blut "$PWD/target/debug/examples/blut_cli" --out /tmp/blut-cluster-smoke --yes
```

The smoke run of 2026-12-20 (debug `blut_cli` of this branch, `--smoke`,
one repetition per arm) put both jobs on `desk` in arm B, and in arm C `s01`
on `desk` and `s02` on `spare`, with `desk` under `present` and `spare`
under `away` in force, and ended `SMOKE (NO DIFFERENCE; not a verdict)`: on a loopback node both
jobs share one CPU, and two light jobs never contend under the cap. Each
node's `nodes.json` showed its own profile in force, and `desk`'s caps
(`CPUQuota=1280%`, `MemoryMax=6G`) on its own slice only. No recorded run
exists.

### What a real second machine needs

The recorded run waits for the owner to pick the second machine. Each item
below is a precondition, not something the harness sets up:

- **The same blut.** `node-exec` refuses a submitter whose code identity
  differs, so the second machine runs a blut built from the same commit as
  `--blut`, at a path the first node's `[hosts.<name>] blut_bin` names.
- **Non-interactive ssh** from the desktop to it: a key the desktop's
  `ssh` uses without a prompt (`BatchMode=yes`), and the host key already
  in `known_hosts`. `BLUT_SSH_PROGRAM` is left unset, so blut runs `ssh`.
- **Its own `broker.toml`, set by its owner** (P4): the profile the schedule
  names, its own `[queue.slices]` for `ci` and `batch`, and the same
  `[queue.class.*]` limits as `broker.candidate.toml`, so a job is limited
  alike on both machines. The harness cannot write it and must not: the
  machine's owner decides what it gives.
- **The presence override and tick on that machine**: `blut host presence
  set <profile> --for <window>` there before phase A, its presence timer (or
  a `blut queue tick` loop) running during the load, and `blut host presence
  clear` after. A `[[cluster.node]]` with an ssh destination is then the one
  change to `cluster-setup`: no scratch state, no loopback file, the
  presence commands run over ssh, and `cluster-snapshot` runs `blut host show
  --json` over ssh.
- **The workload's programs**: `stress-ng` on its `PATH`, and the scratch
  directories the trace's plan nodes name (`cwd`) writable there. A command
  node's `cwd` is a path on the machine it runs on.
- **No GPU work and no secrets**: the trace has none; a GPU stub node needs
  the owner's go on both machines.
- **Clocks in step** (NTP): completion times are measured on the desktop,
  from submit to the `blut run` driver's exit, so the second machine's clock
  matters only for its own logs.
- **Its own quiet check**: the S6 preflight runs on the desktop only. The
  second machine must be idle apart from the run, or its profile's caps are
  not what limits the jobs sent there.

Then run `schedule-cluster.toml` with `--reps 2` into
`/mnt/4tb/artifacts/BLUT/keep/bakeoff/<date>/cluster/` and cite
`verdict.json` by path and sha256, with both machines' core counts, RAM and
profiles.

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
