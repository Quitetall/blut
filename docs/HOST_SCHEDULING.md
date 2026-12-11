# Host scheduling (0.4)

The 0.4 scheduling track turns the general runner's host queue
([GENERAL_RUNNER.md](GENERAL_RUNNER.md)) into a scheduler for one desktop
that also runs CI and builds: queue policies beyond FIFO, backfill, fair
share between projects, supersede, dependencies between jobs, per-class
systemd settings, presence (is the owner at the machine?) and opt-in
freezing, nested launches, job-directory retention, and the GitHub Actions
sidecar `blut-gha`.

Everything here is hidden until 0.4.0-alpha.1 is released: no flag, key or
command below is in the help, and all of it may change. With no new
configuration nothing behaves differently from 0.3: fifo, conservative
backfill, `cpu_quota_from_needs = true`, no `[presence]`, no `[protect]`,
supersede off, nothing freezable, nothing pruned.

The first part of this page holds the contracts every package codes against.
The second has one section per package, between its own markers; a package
edits only its own section.

## Owner decisions of 2026-12-10

1. **Freezing is allowed and opt-in.** Only nodes launched with
   `--freezable` may be frozen, and only while the owner is present and
   session CPU pressure stays high. Never CI, GPU work, cargo builds, nested
   drivers, or lock and pool holders; never for memory pressure. A frozen
   node is thawed when the owner leaves or after `max_freeze_secs`.
   `README-ci.md:27` is amended in H3 to say so.
2. The ten repositories on GitHub-hosted runners stay on GitHub. BLUT
   schedules the HPR, WMD and LamQuant CI, and local builds, tests and gates
   through the `heavy`, `oneoff` and `priority-build` shims.
3. #140 uses a GitHub App with one-hour installation tokens, its private key
   in the secrets store. Not a personal access token.

## Ticket metadata

Every host-queue ticket and lease, `launch.json`, and `blut queue status
--json` (at `jobs[].nodes[].meta`) carry a `TicketMeta`
(`blut_types::sched`). Each field is left out of the JSON at its default, so
a 0.3 ticket and a 0.4 ticket without metadata are byte-identical.

| Field | Flag | Meaning |
|---|---|---|
| `project` | `--project NAME` | Fair share accrues per project. Default: `normalize_project` of the launch repository |
| `priority` | `--priority N` | -8..=8, higher first within the class; 0 is the 0.3 order. Anything else is refused by the flag, `TicketMeta::with_priority` and serde |
| `supersede` | `--supersede KEY [--supersede-ref REF] [--generation N]` | `{key, generation, ref_name}`: a later generation replaces this one |
| `freezable` | `--freezable` | See [the `--freezable` contract](#the---freezable-contract) |
| `after` | `--after JOB` (repeatable) | Start only after these jobs finished |

`--retain DUR` is recorded in `launch.json` only: the job directory may be
pruned that long after the job finishes (S5-retention). Without it nothing is
pruned.

**Project names** (`normalize_project`): an `https://`, `ssh://` or
scp-style (`git@host:owner/repo.git`) URL becomes `host/owner/repo`, without
the scheme, `user@`, a port or `.git`, and with the host lowercased. A
repository without a remote is `local:<path of its main worktree>` (from `git
rev-parse --path-format=absolute --git-common-dir`), so every worktree of one
repository is one project and two checkouts at different paths are two.

**Supersede keys** (`supersede_key`): `<project>:<workflow>@<ref>`, or
`<project>:<workflow>` without a ref. The engine and blut-gha both build keys
with it. `[queue.supersede].protect` globs match the separate `ref_name`,
never the key.

## Cancel origins

`<job_dir>/cancel_origin.json` records who cancelled a job, as a
`CancelOrigin` tagged by `origin`: `user {by}`, `supersede {by_job}` or
`cascade {parent_job}`. It is written before the job is cancelled, the first
record wins, and a later one never replaces it.

Writers: `blut cancel` of a live job and the TUI's cancel
(`cancel_origin::cancel_by_user`), supersede (`broker::supersede`) and the
nested cascade (`jobs::cancel_job` of a parent). blut-web needs nothing: it
runs `blut cancel`. `blut cancel` of a job that already finished stops its
leftovers and writes no record.

**Signals never write one.** A driver ended by SIGTERM (`install_cancel_handler`),
a logout, a shutdown, a crash or an OOM kill finishes cancelled or failed
with no record, which blut-gha reads as "not cancelled by a person". EX-runrec
may read the record to refine a run's outcome; nothing depends on that.

## Presence files

Under the admission state directory, on the system disk:

- `presence.json`: the state the last tick saw, with `source` `live`,
  `override` or `seam`. A state written under a test seam (`source = "seam"`)
  reads as `unknown` in any process without the same seams.
- `presence_override.json`: `{state, until_unix_ms, by, reason}`, written by
  `blut host presence set present|away --for DUR`. `until_unix_ms` is
  mandatory: an override always ends.

`QueueSnapshot.presence` shows it (`PresenceView`). `broker::presence::view`
is read-only: it reads those two files and nothing else (no probes, no
`loginctl`, no lock waits, nothing created), and is `None` without
`[presence]`.

## `events.jsonl` kinds

The track adds `file`, `withdraw`, `supersede`, `backfill_overrun`,
`after_failed`, `presence_state`, `presence_freeze`, `presence_thaw` and
`presence_no_victim` (`blut_types::sched::SCHED_EVENT_KINDS`). `file` and
`withdraw` are written only once S3-sim turns
`broker::trace::RECORD_FILE_EVENTS` on, together with the readers that count
the ledger's records.

## Test seams

`$BLUT_SYSFS_ROOT`, `$BLUT_CGROUP_ROOT`, `$BLUT_PROC_PRESSURE` and
`$BLUT_LOGINCTL` are honoured only by the read-only CLI entries (`queue
rules`, `queue tick`, `host show`, `host presence show`) and in `cfg(test)`,
never inside a launch or its in-process ticker. Nothing derived from a seam is
written to the shared `readings.json`. `$BLUT_RULES_POLL_MS` (a rate only),
`$BLUT_SYSTEMCTL` and `$BLUT_SYSTEMD_RUN` keep their 0.3 meaning.

## The `--freezable` contract

- Batch only: `--class ci` and `--class interactive` are refused, and so is
  `--freezable` together with any pool need, any GPU need, or a parent lease
  (a nested launch). Each refusal exits 2 and names the rule.
- The flag is a promise that the node holds no lock another job waits on.
  Cargo, package managers and database clients are not freezable; the S5
  shims never set the flag.
- A legacy slot taken inside a node is announced with
  `<legacy_dir>/held/<job>.<node>.<pid>`, which names the slot file, so the
  freeze never takes a slot holder.
- A presence freeze writes the node's pause record (origin `presence`) before
  it freezes, like `blut pause`, so the executor reports `StagePaused` and
  `StageResumed` and the frozen time stays out of the node's timeouts. It
  freezes with `FreezeMode::Once`: each `systemctl` call is bounded, any
  failure thaws and removes the record, and it never runs the freezer
  self-test (it needs one that passed in this boot).

## The trial contract (with the experiments track)

EX trials are class batch, with project and priority from the experiment
(`ExperimentSpec.project`, else `normalize_project` of the spec directory's
repository). They are never `--freezable`, never superseded and never
`--after`, and always top-level (`LaunchOptions::top_level`): never nested
under a lease. Their driver units run in the class's slice. Each declares a
hard timeout, which bounds EASY backfill. Fair share is accounted per class.
Budget is charged from `StageAdmitted` net of pauses, so queue holds and
presence freezes cost nothing. Both tracks estimate through
`broker::history` (`EstimateKey(repo, workload)`), and neither forks it.

## Configuration rules

- `[queue.default_needs].<class>` never injects a GPU: a spec with `gpu` or
  `vram` is refused at parse, or every node without needs would take a GPU
  lease and `scheduler.lock`.
- An unknown `[queue]` key is refused, naming the closest typed key, except
  the keys another unit reads (`UNTYPED_QUEUE_KEYS`: `freezer_selftest_slice`).
- `policy` and `backfill = "easy"` whose package has not landed parse, and are
  refused at use by `Policy::from_config` with a `broker::HostConfigRefusal`
  naming the package. Callers classify it by a downcast, never by its text.
- A non-empty `[presence]` or `[protect]` is refused until S2b or S1c lands.
- `[queue.supersede] mode = "enforce"` needs an explicit `protect` key; the
  engine ships no branch names.
- `[queue.class.<class>] oom_score_adjust` is 0..=1000: an unprivileged user
  manager cannot lower it.

## The heavy-shim contract

- `HEAVY_CLASS` defaults to `ci`.
- `HEAVY_SLOTS_NEEDED=N` is checked first and becomes `pool:N`, with
  `HEAVY_BACKEND=blut` exported; otherwise `HEAVY_SLOTS` below the pool
  default runs the legacy body.
- The environment passes by allowlisted names and prefixes, plus
  `HEAVY_ENV_PASS`.
- Every shim call passes `--retain 2d` and `--log-max-bytes 16M`.

## No runner hooks

BLUT never installs or edits a CI runner's hooks. Runners reach the queue
through the shims and blut-gha only.

## Packages

<!-- SCH-FND:begin -->
### SCH-FND: foundation

The types, config keys, seams and hidden commands every package codes
against, with no behaviour change: `blut_types::sched` and `trace`, the
`[queue]` scheduling keys and `[queue.class.<class>]`, placeholders for
`[presence]` and `[protect]`, the `queue_policy` seams (`Waiting`, `Policy`,
`OrderCtx`, `LeaseView`, `Decision::Admit { backfilled }`,
`HostConfigRefusal`), `starvation`, the objective files and one stub file per
package, the ledger's `LeaseRelease` and release hooks, `PauseOrigin` and
`pause_node_with` / `unpause_origin`, `cancel_origin`, the hidden launch flags
and the hidden `blut host` and `blut queue` stubs.
<!-- SCH-FND:end -->

<!-- S1a-class-props:begin -->
### S1a-class-props
<!-- S1a-class-props:end -->

<!-- S1b-host-show:begin -->
### S1b-host-show
<!-- S1b-host-show:end -->

<!-- S1c-host-setup:begin -->
### S1c-host-setup
<!-- S1c-host-setup:end -->

<!-- S2a-readings-rules:begin -->
### S2a-readings-rules

Generic readers for `[[rules]]`, a host-wide readings cache, and two node
filters. Site-specific probes stay `command` metrics (GENERAL_RUNNER.md,
section 1); the readers live in `broker/probe.rs`, the one allowlisted file.

**Metrics.**

| Metric | Unit | Reading | Missing when |
|---|---|---|---|
| `{ psi = { cgroup = "/", resource, kind = "some", window = "avg10" } }` | % | The `kind` line's `window` average of a PSI file. `cgroup = "/"` reads `/proc/pressure/<resource>`; any other cgroup is relative to the user manager's cgroup (`user@<uid>.service`, found in `/proc/self/cgroup`; `.` is that cgroup) and reads `<cgroup>/<resource>.pressure`. `*` and `?` match directory names, and the reading is the maximum over the matches. `resource` is `cpu`, `memory`, `io` or `irq` (whose file has a `full` line only). | nothing matches; the file has no `kind` line (`full` of a 5.10 kernel's `cpu`, `some` of `irq`); PSI is off; the process is not under a user manager (any cgroup but `/`); not Linux |
| `"session_idle_secs"` | s | The Display session's idle time: now minus `IdleSinceHint` while `IdleHint=yes`, else 0 | no Display session; no `loginctl`; not Linux |
| `"session_locked_secs"` | s | How long the Display session has been locked (`LockedHint=yes`), timed from the first poll that saw it; 0 while unlocked. The start is kept in the readings cache, so it survives between processes | as `session_idle_secs` |
| `"remote_sessions"` | | This user's sessions with `Remote=yes` and `State=active` (`Active=yes` where logind has no `State`); 0 when the user has no session | no `loginctl`; not Linux |

The logind readings come from `loginctl show-user <uid> -p Display -p
Sessions`, then `loginctl show-session <id> -p Remote -p State -p Active -p
IdleHint -p IdleSinceHint -p LockedHint` for each session, each call bounded
by 5 s. A failed call is an error (the rule's `on_error`); it keeps a lock's
start, while an unlock or a missing Display session resets it. A `psi` cgroup
that is absolute (other than `/`) or holds `..` is refused at load.

**The readings cache.** Live readings are shared host-wide through
`<admission_state_dir>/readings.json`:

```json
{"version": 1,
 "readings": {"load1": {"at_ms": 1796126430300, "reading": 2.5},
              "session_idle_secs": {"at_ms": 1796126430300, "reading": {"missing": "no Display session"}}},
 "locked_since_ms": 1796126400000}
```

A reading is reused for one poll interval. A process that needs a stale or
absent one takes `readings.lock` with a try-lock, reads the file again, probes,
and replaces the file (write and rename). Others wait for its result (up to a
bound: the command's timeout plus 2 s, 22 s for the GPU readings, 20 s for
logind, 2 s for the rest), then probe on their own without writing. N waiting
processes thus run each probe once per interval. A corrupt or foreign file is
ignored and rewritten. The CPU count is never shared (it is per process).
`$BLUT_ADMISSION_READINGS` and `--readings FILE` bypass the cache.
`broker::rules::LiveReadings::shared` is the cached reader;
`LiveReadings::new(ttl)` stays per process.

**Poll interval.** `$BLUT_RULES_POLL_MS` (a positive whole number of
milliseconds) replaces the 5 s poll interval of the rules layer, and with it
the cache's time to live (`rules::poll_interval`). It changes only the rate,
so every process honours it, launches included.

**Seams.** `probe::seams()` is the one reader of `$BLUT_LOGINCTL` (the program
run instead of `loginctl`), `$BLUT_PROC_PRESSURE` (read instead of
`/proc/pressure`) and `$BLUT_CGROUP_ROOT` (read instead of `/sys/fs/cgroup`).
It returns `None` unless a `probe::SeamScope` is alive in the process. Only
the read-only entries take one (`probe::allow_seams()`): `blut queue rules`
now, and `queue tick`, `host show` and `host presence show` when they land. A
launch, its admission polls and its in-process ticker never do. Readings taken
through seams go to `readings.seam.json` (which records the seams; a file
written under other seams is not read), never to `readings.json`.

**Which nodes a rule holds.** Besides `classes`, a rule takes:

| Key | Applies to |
|---|---|
| `needs = "gpu"` | nodes whose resolved needs ask for a GPU device or VRAM |
| `needs = "cpu-only"` | every other node |
| `pools = ["NAME", ..]` | nodes that need a slot of one of these pools |

Each left out applies to every node, as in 0.3. The filters are checked before
the metric is read, so a CPU-only node never runs `nvidia-smi` for a GPU rule,
and a job whose first node is CPU-only runs it at once while only its GPU node
waits. `pools` lets the interlock thresholds guard GitHub-runner leases
without holding every `ci` build (the S5 shims map `heavy` to `ci`).

`blut queue rules` lists the filters (`nodes    needs gpu; pools
gha-lamquant`). `--explain` and `--eval` check a node of `--class` that needs
the hidden `--pool NAME` (repeatable) and `--gpu`; a rule whose filter does not
match reads `n/a` (`not_for_node` in `--json`) with a note such as `only for
nodes that need a GPU`, and the verdict line names the node's needs.

An example, the interlock rules of GENERAL_RUNNER.md with the filters:

```toml
[pools.gha-lamquant]
slots = 1

[[rules]]
name = "gpu_trainer_resident"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
on_missing = "admit"
on_error = "hold"
needs = "gpu"

[[rules]]
name = "runner_free_ram"
metric = "ram_available_gib"
cmp = ">="
limit = 12
pools = ["gha-lamquant"]

[[rules]]
name = "desktop_gpu_app"
metric = { command = { argv = ["/opt/blut/contrib/metrics/gpu-foreign-mib"], timeout_secs = 10 } }
cmp = "<="
limit = 2048
needs = "gpu"
on_error = "admit"

[[rules]]
name = "session_pressure"
metric = { psi = { cgroup = "session.slice", resource = "cpu", window = "avg60" } }
cmp = "<"
limit = 40
classes = ["batch"]
```

**Examples in `contrib/metrics/`** (`command` metrics, not engine code):
`kde-screensaver-active-secs` (KDE's `org.freedesktop.ScreenSaver.GetActiveTime`
through `busctl`) and `gpu-foreign-mib` (the largest process on the GPU whose
cgroup is not a `blut-*` unit or one of `$GPU_OWN_GLOBS`, from `nvidia-smi pmon`).
`broker/gpu.rs` is unchanged, so its "one-shot inventory" allowlist entry keeps
its meaning.

**Holds.** A ticket that only its own holds keep waiting (a rule, a pause),
with nothing ahead of it, gets no `queue.order` hold: no hold says `behind 0
higher-priority node(s)` any more. The ledger then holds it with no reason of
its own, and a composite layer holds whenever any layer holds, reasons or not.

**Scope guard.** `scripts/scope_guard.sh` refuses `/proc/pressure`, a string
literal ending in `.pressure`, `/proc/self/cgroup` and `/proc/{`/`/proc/<digit>`
(the `format!("/proc/{pid}/stat")` form) outside the allowlist: `probe.rs`,
`containment/cgroup2.rs` (its own cgroup) and `python_kill.rs` (ADR 0034 step
6). `tools/test_scope_guard.py` plants each.
<!-- S2a-readings-rules:end -->

<!-- S2b-presence-state:begin -->
### S2b-presence-state
<!-- S2b-presence-state:end -->

<!-- S2c-tick-freeze:begin -->
### S2c-tick-freeze
<!-- S2c-tick-freeze:end -->

<!-- S3-sched:begin -->
### S3-sched
<!-- S3-sched:end -->

<!-- S3-wspt-cp:begin -->
### S3-wspt-cp
<!-- S3-wspt-cp:end -->

<!-- S3-pack:begin -->
### S3-pack
<!-- S3-pack:end -->

<!-- S3-fair:begin -->
### S3-fair
<!-- S3-fair:end -->

<!-- S3-easy:begin -->
### S3-easy
<!-- S3-easy:end -->

<!-- S3-supersede:begin -->
### S3-supersede
<!-- S3-supersede:end -->

<!-- S3-after:begin -->
### S3-after
<!-- S3-after:end -->

<!-- S3-hybrid:begin -->
### S3-hybrid
<!-- S3-hybrid:end -->

<!-- S3-sim:begin -->
### S3-sim
<!-- S3-sim:end -->

<!-- S3-gates:begin -->
### S3-gates
<!-- S3-gates:end -->

<!-- S4-env:begin -->
### S4-env
<!-- S4-env:end -->

<!-- S4-nest:begin -->
### S4-nest
<!-- S4-nest:end -->

<!-- S4-gha-core:begin -->
### S4-gha-core
<!-- S4-gha-core:end -->

<!-- S4-gha-live:begin -->
### S4-gha-live
<!-- S4-gha-live:end -->

<!-- S5-retention:begin -->
### S5-retention
<!-- S5-retention:end -->

<!-- S5-shims:begin -->
### S5-shims
<!-- S5-shims:end -->

<!-- S6-harness:begin -->
### S6-harness
<!-- S6-harness:end -->

<!-- S6-record:begin -->
### S6-record
<!-- S6-record:end -->

<!-- H1-install:begin -->
### H1-install
<!-- H1-install:end -->

<!-- H1b-lq-runner:begin -->
### H1b-lq-runner
<!-- H1b-lq-runner:end -->

<!-- H2-wrappers:begin -->
### H2-wrappers
<!-- H2-wrappers:end -->

<!-- H3-desktop:begin -->
### H3-desktop
<!-- H3-desktop:end -->

<!-- H4-gha:begin -->
### H4-gha
<!-- H4-gha:end -->
