# Host scheduling (0.4)

The 0.4 scheduling track turns the general runner's host queue
([GENERAL_RUNNER.md](GENERAL_RUNNER.md)) into a scheduler for one desktop
that also runs CI and builds: queue policies beyond FIFO, backfill, fair
share between projects, supersede, dependencies between jobs, per-class
systemd settings, presence (is the owner at the machine?) and opt-in
freezing, nested launches, job-directory retention, and the GitHub Actions
sidecar `blut-gha`.

Everything here is new in 0.4.0-alpha.1 and may still change; the flags and
commands are in `blut --help`, except `queue tick`, `queue install-tick` and
`queue prune-jobs`, which are the timer's plumbing. With no new
configuration the queue keeps 0.3's order and policy: fifo, conservative
backfill, no `[presence]`, no `[protect]`, supersede off, nothing freezable,
nothing pruned. Two defaults differ from 0.3 (owner decision 2026-12-19,
[below](#owner-decision-of-2026-12-19-admission-does-not-limit-by-default)):
the ledger no longer holds a node on its declared `cpu=`
(`[queue.admission] cpu` is off), and a declared `cpu=` no longer becomes
`CPUQuota=` (`cpu_quota_from_needs = false`). GPU devices and pool slots are
gated as before. Since 2026-12-26 RAM is gated by default again, against
what is committed rather than what is declared (docs/PARTICIPATION.md P14).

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

## Owner decision of 2026-12-19: admission does not limit by default

"Make admission configurable and make the default behavior not be limiting."

The recorded bakeoff (trace13, `r1-B`) put BLUT's per-job completion at 3x
the plain wrappers' (median 822 s against 262 s). The cause was the ledger
reserving each node's declared `cpu=` against the probed cores: a batch
trial took 16 of 32 "cores" at t=0 and CI waited minutes on `capacity.cpu`,
and small link nodes queued behind compile nodes, while the kernel was
already sharing the CPU through the `CPUWeight=` and `cpu.idle` BLUT sets on
every unit. BLUT lets the OS do that: cgroups and systemd share CPU and
memory, and BLUT is not a replacement scheduler unless asked to be.

```toml
[queue.admission]
cpu = false              # default false: gate on declared cpu= against [queue.capacity] cpu
ram = true               # default true since 2026-12-26 (P14): wait until the footprint fits
reserve = "2G"           # left to the OS when [queue.capacity] ram is not set
default_ram = "2G"       # the footprint of a node with nothing declared or measured

[queue.class.ci.admission]   # one class's override; a key left out inherits
cpu = true
```

**Memory admission (P14, 2026-12-26).** `ram` is on by default. A node is
billed its declared `ram=` raised to its step's measured peak, else that
peak, else `default_ram`; it waits on `capacity.ram` until that fits beside
what is committed: each lease at the larger of its footprint and its units'
use now, plus `MemTotal - MemAvailable` less the units' use. The RAM
capacity is the probed `MemTotal` less `reserve`, or `[queue.capacity] ram`
as it is (then nothing outside BLUT is read). Only a footprint above the
capacity is refused. The design and its reasons are in
docs/PARTICIPATION.md.

- **A resource that is off** is never a hold: no ticket waits on
  `capacity.cpu` or `capacity.ram`, a ticket ahead reserves none of it for
  backfill, the fair-share cap ignores it, and a need beyond the whole host
  is not refused. The need is still recorded on the ticket, the lease, in
  `events.jsonl` and history, so estimates and `queue status` still show it.
  `queue status` prints only the holds the ledger wrote, so it names no
  ungated resource.
- **A resource that is on** works as in 0.3, against `[queue.capacity]`
  (else the probe). Per class: a node of a class that gates cpu is held
  until its need fits beside the cpu held by leases of classes that also
  gate cpu. A lease of a class that does not gate cpu holds none, since the
  kernel shares it.
- **GPU devices and pools have no switch.** A GPU lease is an exclusive
  device assignment, and a pool slot (`heavy-*`, a legacy flock slot) is a
  slot someone asked for; neither is a throughput throttle, so both stay
  gated.
- **The protection is the cgroup settings per class**:
  `[queue.class.<class>]` `cpu_weight` (`idle` for batch), `io_weight`,
  `mem_high`, `mem_max`, `swap_max`, and a node's own `ram=`, which still
  lowers its unit's `MemoryMax=`.
- **`cpu_quota_from_needs` defaults to `false`**: `cpu=` sets no
  `CPUQuota=`, so a build may use idle cores. `true` in a class table gives
  0.3's quota.
- **In-process CPU permits follow the switch.** The executor gives a node
  with a declared `cpu=` that many of its CPU permits
  (`available_parallelism` of them) only when its class gates cpu; off, the
  node takes the permits its stage declares, as a node without needs does,
  and a `cpu=` above the machine's cores is not an error. Memory permits
  are unchanged: they are the job's own reserved budget (`--memory`, the
  tenant reservation), not the host's capacity.
- **The launch-wide RAM gates never read the free RAM** (since 2026-12-26,
  P14), with or without the queue: a launch's executor memory budget is the
  tenant's share of the box (`MemTotal` less `[queue.admission] reserve`),
  and only a footprint larger than the box less the reserve is refused.
  Waiting for memory in use is the ledger's, per node. Until 2026-12-24
  every launch on the queue was gated on its free RAM: the trace13 bake-off
  of 2026-12-20 had jobs p11 to p13 exit 1 ("effective RAM ceiling 0.000
  GiB (tenant 56.554 GiB, live 0.000 GiB)") because the jobs started before
  them held the box (1.5 GiB free), and #309 then held them on `free_ram`
  instead.
- **Replaying a trace**: `blut queue simulate` replays a trace whose
  recorded `[queue]` table has no `admission` key with cpu and ram gated and
  no default footprint, which is what the host that recorded it did.
  Otherwise a node that declares no `ram=` is billed `default_ram`, as the
  ledger bills it; a trace holds no reading of memory in use outside BLUT.
  `--config` replays under that file's table.

The 0.3 behaviour back, for every class:

```toml
[queue.admission]
cpu = true
ram = true

[queue.class.interactive]
cpu_quota_from_needs = true
[queue.class.ci]
cpu_quota_from_needs = true
[queue.class.batch]
cpu_quota_from_needs = true
```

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
`after_failed`, `presence_state`, `presence_freeze`, `presence_thaw`,
`presence_no_victim` and `presence_preempt` (PT-GPU)
(`blut_types::sched::SCHED_EVENT_KINDS`). PT-CAP adds `presence_caps`
(`broker::presence_caps::EVENT_PRESENCE_CAPS`), PT-GAME `presence_trigger`
(`broker::presence_triggers::EVENT_PRESENCE_TRIGGER`), PT-REL
`presence_release` (`broker::preempt::EVENT_PRESENCE_RELEASE`), one per
release step after the request. `file` and
`withdraw` are written only once S3-sim turns
`broker::trace::RECORD_FILE_EVENTS` on, together with the readers that count
the ledger's records.

## Test seams

`$BLUT_SYSFS_ROOT`, `$BLUT_CGROUP_ROOT`, `$BLUT_PROC_PRESSURE`,
`$BLUT_LOGINCTL`, and PT-GAME's `$BLUT_BUSCTL`, `$BLUT_XPROP` and
`$BLUT_PROC_ROOT` are honoured only by the read-only CLI entries (`queue
rules`, `queue tick`, `host show`, `host presence show`, and `doctor`'s
`presence.cpuset`) and in `cfg(test)`,
never inside a launch or its in-process ticker. Nothing derived from a seam is
written to the shared `readings.json`. A `loginctl` stand-in may name an
absolute path as a session's `TTY`, which is read as it is, so a test sets a
remote session's input time without a device in `/dev`.
`$BLUT_RULES_POLL_MS` (a rate only),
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
- `[queue.admission]` takes `cpu` and `ram` (booleans) and `reserve` and
  `default_ram` (sizes); `[queue.class.<class>.admission]` takes only `cpu`
  and `ram`. Any other key (`gpu`, `pools`) is refused at parse.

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

## Outside jobs

Owner decision 2026-12-27: the jobs the machine's slot wrappers (`heavy`,
`oneoff`, `priority-build`) run in their own flock slots are shown in
BLUT's queue views now, read-only, with no change to how they are
scheduled. BLUT scheduling them waits for the bakeoff (docs/BAKEOFF.md).

**The wrapper notes, BLUT shows.** The wrapper calls a hidden plumbing
command at three points, each in the background:

| When | Call |
|---|---|
| before it first tries for a slot | `blut --quiet queue outside wait --id ID --pool POOL --pid $$ --cwd "$PWD" -- CMD...` |
| when it holds slot `i` | `blut --quiet queue outside run --id ID --pool POOL --pid $$ --slot POOL-sloti` |
| after the command, or when no slot came (75) | `blut --quiet queue outside end --id ID --pool POOL --pid $$ --exit CODE` |

`ID` is the wrapper's (`$$-$EPOCHREALTIME`), the same on each phase; `$$` is
the wrapper's own process, which lives as long as the job.

**Off the job's path.** The patch (`contrib/slot-wrappers/heavy-outside-notes.patch`,
applied to `~/.local/bin/heavy` by hand; `oneoff` and `priority-build`
exec `heavy`) runs each note in a detached background process, cut off
after 2 s (`timeout -k 1 2`), with stdin, stdout and stderr on `/dev/null`
and the slot lock (fd 9) and build-folder lock (fd 7) closed, so a hung
`blut` can neither hold a slot nor keep a caller's pipe open. Its result is
ignored. A missing, stale, slow or failing `blut` leaves the job exactly as
before: same slots, same waits, same exit code. `HEAVY_NO_BLUT_NOTE=1`
turns the notes off. The `cargo fmt` fast path notes nothing.

**Records.** `blut::queue::outside`: one JSON file per job and phase,
`<id>.wait.json`, `<id>.run.json`, `<id>.end.json`, in
`$BLUT_OUTSIDE_DIR`, else `$XDG_RUNTIME_DIR/blut/outside` (mode 0700; gone
at logout or reboot, as the slots' own lock files are), else the admission
state directory's `outside/`. Each file is written once, to a temporary
name, and renamed into place, so a reader never sees half a record and
writers never share a file: any number may write at once without a lock,
and phases that land out of order merge the same. A note costs one process
start and one small file (`blut` starts in about 6 ms here).

- The `wait` phase holds the command (words joined by spaces, one with a
  space quoted), the folder, and the session: the `--session` given, else
  a Claude Code scratchpad named in the folder or the command
  (`claude <project> <session8>`), else an agent worktree
  (`<project>-worktrees/<name>`, `<project>/.claude/worktrees/<name>`,
  `<project>/worktrees/<name>` as `<project>/<name>`), else the folder's
  last two parts. Text is cut to 240 characters, control characters
  blanked.
- **Bounded.** Readers drop a job whose wrapper is gone without an `end`
  (its pid is not running, or runs with another start time: a reused pid),
  an ended job after 10 minutes, and any record older than 7 days. Each
  `wait` also prunes: it deletes those, stale temporary files, the oldest
  ended jobs past 32 and the oldest jobs past 256. Reading writes nothing.

**Shown.** As one group, `outside (slot wrappers; read-only, not scheduled
by blut)`, with POOL, STATE (`waiting`, `running`, `ended (CODE)`), WAITED,
RAN, PID, SESSION and COMMAND; waiting jobs first, then running, then
ended:

- `blut queue status` (not with `--job`) and `blut queue view`, below the
  pools. `queue status --json` is unchanged (the `blut.queue/v1` snapshot
  has no outside jobs); `blut queue outside list [--json]` prints them
  alone (`blut.outside-jobs/v1`).
- The TUI's Queue view, below the pools. The rows are not selectable, and
  no key acts on them.
- blut-web's Computer page (`/host`), from `GET /api/host/outside`, only to
  the launch token on a server only this machine reaches
  (docs/EXPORT_BOUNDARY.md §11).

No cancel, pause or reorder in v1: the wrapper's slots decide.

**Local only.** A command line, a folder and a session name never leave the
machine. Outside jobs are not part of the queue snapshot, so `/api/queue`,
notifications, metrics and every typed or remote view cannot carry one.
`/api/host/outside` answers anyone but the owner (a store token, a proxied
request, any server other machines reach) with one fixed refusal (404,
`outside jobs are a local view of this machine's owner`), with nothing
read. `outside_jobs_are_named_only_by_the_local_views` scans every source
for the outside types and readers and fails on any file beyond the local
views it lists (plant-checked), and the readers are in blut-web's
`disallowed-methods`.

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

BLUT's own transient units get their class's `[queue.class.<class>]`
settings as unit properties. BLUT owns those units, so no one's consent is
needed, and no controller is involved: CPU weights and `cpu.idle` are
work-conserving, so the owner's work wins while they are present and batch
gets the whole machine while they are away. The engine ships no values;
`broker.toml` sets them.

`containment::node_caps::apply_node_scope` applies three layers in order:
the launcher's caps, then the class settings, then the node's needs.

| Setting | `systemd` | other backends |
|---|---|---|
| `cpu_weight = N` | `CPUWeight=N` | dropped |
| `cpu_weight = "idle"` | `CPUWeight=idle`; before systemd 252 `CPUWeight=1`, and the launch warns | dropped |
| `io_weight` | `IOWeight=`; a node's `io=` need replaces it | dropped |
| `mem_max`, `mem_high`, `swap_max` | replace the launcher's `MemoryMax=`, `MemoryHigh=`, `MemorySwapMax=`; `infinity` is none | dropped |
| `oom_score_adjust`, `oom_policy` | `OOMScoreAdjust=`, `OOMPolicy=` | dropped |
| `mem_high_from_needs = true` | `MemoryHigh=` lowered to the node's `ram=` | dropped |
| `cpu_quota_from_needs` (default `false` since 2026-12-19; was `true`) | with `true`, `cpu=` becomes `CPUQuota=`; with `false` it is admission-only | `cpu=` is admission-only |
| (any class) `ram=` need | lowers `MemoryMax=`, never raises it | the same on `cgroup2` and `windows-job-object` |

"Dropped" is how the `cpu` and `io` needs already behave off systemd: the
node runs, and the setting does nothing there.

**Idle and what a node holds.** A node whose needs hit the class's
`idle_except` (`gpu`: any GPU; `pools`: any pool slot; both by default)
never gets the idle weight: it gets the launcher's numeric weight, else 100
(systemd's default). An idle unit runs only on CPU time nothing else wants,
so an idle node holding a GPU or a pool slot could keep a waiting `ci` node
from it for as long as the desktop is busy. `idle_except = ["gpu"]` lets a
pooled batch node go idle; host verification measures what that costs a
waiting `ci` node before the owner drops `pools`.

**Refused at launch**, before a unit is started:
- a class memory setting of 0 bytes, or a percentage (`50%`): `broker.toml`
  parses one, but turning it into bytes would take the host's memory size,
  which only the admission probe reads (ADR 0034), and
  `mem_high_from_needs` compares bytes. Give a size such as `48G`, or
  `infinity`;
- `CPUWeight=idle` together with a numeric weight
  (`containment::systemd::check_unit_caps`);
- an `OOMScoreAdjust=` above 1000 (`CapSpec` holds a `u16`, and
  `broker.toml` refuses a negative one at parse);
- an `OOMScoreAdjust=` below the user manager's own. An unprivileged
  manager cannot give a child less than its own `oom_score_adj` (on the
  owner's machine `user@1000.service` has `OOMScoreAdjust=100`). BLUT reads
  it once per process with `systemctl show user@<uid>.service -p
  OOMScoreAdjust` (`$BLUT_SYSTEMCTL` in tests), and the refusal names both
  values. If the answer cannot be read, the launch warns and goes on.

With `cpu_quota_from_needs = false` (the default) a node's `cpu=` is
admission-only: it counts against the host's CPU capacity only where
`[queue.admission] cpu` is on, and the unit gets no quota, so a build may
use idle cores. This honours `README-ci.md:25`. `true` restores 0.3's
quota for a class.
<!-- S1a-class-props:end -->

<!-- S1b-host-show:begin -->
### S1b-host-show

`blut host show [--json]` (hidden) reports what this host offers the queue
and which of its controls act. It only reads: every `systemctl` call is a
`show` through `$BLUT_SYSTEMCTL` (default `systemctl`), each bounded to 10
seconds. It never writes, never runs `sudo`, reads nothing under `/proc`
and queries no GPU. It exits 1 when any finding is an error, else 0.

What it reads:

- **Slices.** `systemctl --user show` of `session.slice`, `app.slice`,
  `background.slice`, `ci.slice` and every `[queue.slices]` target:
  `LoadState`, `ActiveState`, `CPUWeight`, `IOWeight`, `MemoryLow`,
  `MemoryHigh`, `MemorySwapMax`, the four `ManagedOOM*` properties,
  `FragmentPath` and `DropInPaths`. A mapped target that is not loaded, or
  is loaded with neither a unit file nor a drop-in of its own, is the error
  `slice.missing`. systemd loads any slice name (its generator's `slice.d`
  drop-ins apply to all of them), so a typo such as `ci = "ci-typo.slice"`
  shows `LoadState=loaded` with an empty `FragmentPath`; `systemd-run` would
  create it empty.
- **The user manager's ancestors.** The user manager's `ControlGroup`
  (`systemctl --user show`) names them, so no uid is needed; then
  unprivileged `systemctl show user.slice user-<uid>.slice
  user@<uid>.service` for `MemoryLow` and `OOMScoreAdjust`. Any ancestor
  with `MemoryLow=0` makes `MemoryLow` on user slices inert
  (`memory_low.inert`). `user@<uid>.service`'s `OOMScoreAdjust` is the floor
  S1a enforces (`oom.floor`); a `[queue.class.<class>] oom_score_adjust`
  below it is the error `oom.below_floor`.
- **systemd-oomd.** `systemctl show systemd-oomd.service`'s `ActiveState`.
  Inactive while a slice sets `ManagedOOM*=kill` is `oomd.inactive` (warn).
- **systemd's version**, from `systemd-run --version`.
- **IO.** `/sys/block/<dev>/queue/scheduler` and `/sys/block/<dev>/dev` of
  every drive (`loop`, `ram`, `zram`, `dm-`, `md`, `nbd`, `sr` and `fd`
  devices are skipped) and `/sys/fs/cgroup/io.cost.qos`. `IOWeight` acts on
  a drive with BFQ or with iocost enabled for its `MAJ:MIN`; with another
  scheduler and iocost off it is inert (`io.weight_inert`). A file that
  cannot be read makes the verdict `unknown` (`io.weight_unknown`), never
  fine.
- **Transient units.** `systemctl --user show '*.service' '*.scope'`, kept:
  running units in `app.slice` with `Transient=yes` whose `Description`
  starts with `[systemd-run]`, largest `MemoryCurrent` first
  (`app_slice.transient`). They run outside every queue class.
- **Deciders.** The live ledger entries (`broker::ledger::queue_entries`),
  grouped by `engine` (`decider.census`). An entry without one was written
  by a blut before 0.4: `pre-0.4 decider active (ignores
  [queue.class|policy] and [presence])` (`decider.pre_0_4`, warn).
- **Engine-linked binaries.** `blut`, `blut-tui` and `blut-web` in every
  `PATH` directory and in `$CARGO_HOME/bin` (default `~/.cargo/bin`), each
  with its sha256, compared with the install manifest. A binary whose
  sha256 the manifest does not record is `<path>: unknown build (may be
  pre-0.4)` (`binary.unknown_build`, warn).

The deciders and the binaries together are H3's version-skew gate: it
passes when `host show` has no `decider.pre_0_4` and no
`binary.unknown_build` finding.

**Test seam.** `$BLUT_SYSFS_ROOT` stands for `/sys`: the probe reads
`$BLUT_SYSFS_ROOT/block/<dev>/queue/scheduler` and
`$BLUT_SYSFS_ROOT/fs/cgroup/io.cost.qos`. Only `blut host show` reads it
(`host_setup::probe::ProbeInputs::host()` has no seam). Paths in the report
are always the `/sys` ones.

**The install manifest** is `$XDG_STATE_HOME/blut/install-manifest.json`
(default `~/.local/state/blut/install-manifest.json`), written by the H
packages for every engine-linked binary they install:

```json
{
  "schema": "blut.install-manifest/v1",
  "binaries": [
    {
      "name": "blut",
      "path": "/home/me/.local/bin/blut",
      "sha256": "<64 hex digits>",
      "commit": "<the blut commit it was built from>",
      "installed_by": "H1-install",
      "installed_unix_ms": 1765400000000
    }
  ]
}
```

`host show` reads `binaries[].sha256` (any case) and `binaries[].path`, and
ignores other fields. A binary is a recorded build when any entry has its
sha256; when the entry for its path has another sha256 it was replaced. A
missing manifest is a note (`manifest.missing`); an unreadable one, or one
with another `schema`, is a warning.

**`blut.host/v1`** (`--json`): `schema`, `systemd_version` (null when
unknown), `broker_config` (`path`, `slices`, `oom_score_adjust`, `error`),
`slices[]` (`unit`, `classes`, `standard`, `properties`, `error`),
`user_manager` (`cgroup`, `units[]` of `unit` and `properties`, `error`),
`oomd`, `io` (`cost_qos`: `empty`, `set` or `unknown`; `cost_qos_lines`;
`devices[]` of `name`, `dev`, `scheduler`, `iocost`, `io_weight`;
`devices_error`), `transient_units[]` (`unit`, `memory_current_bytes`,
`active_state`, `description`), `deciders[]` (`engine`, `tickets`,
`leases`, `entries`), `binaries[]` (`name`, `path`, `sha256`, `manifest`:
`match`, `absent`, `differs` or `unknown`), `install_manifest` (`path`,
`state`, `entries`, `error`) and `findings[]`. Each finding is `{id,
severity, message, evidence}`: `severity` is `info`, `warn` or `error`, and
`evidence` lists what was read as `<source>: <value>`. Finding ids:
`config.none`, `config.unreadable`, `systemd.version`, `slice.missing`,
`slice.absent`, `slice.unreadable`, `memory_low.inert`,
`memory_low.unknown`, `memory_low.ancestors`, `oom.floor`,
`oom.below_floor`, `oomd.active`, `oomd.inactive`, `oomd.unknown`,
`io.weight_inert`, `io.weight_effective`, `io.weight_unknown`,
`app_slice.transient`, `app_slice.unknown`, `decider.census`,
`decider.pre_0_4`, `decider.unreadable`, `manifest.missing`,
`manifest.unreadable`, `binary.none`, `binary.known`,
`binary.unknown_build`, `binary.unreadable`.

On the owner's desktop as measured on 2026-12-10 (the golden in
tests/fixtures/host/measured.json) it reports systemd 262, `ci.slice`
with `CPUWeight=20` and `MemoryHigh=40G`, `MemoryLow` inert under
`user.slice`, `user-1000.slice` and `user@1000.service` (all 0), the floor
100, `ManagedOOM*` inert with systemd-oomd inactive, and `IOWeight` inert on
nvme0n1 and nvme1n1 (scheduler none, `io.cost.qos` empty).
<!-- S1b-host-show:end -->

<!-- S1c-host-setup:begin -->
### S1c-host-setup

`blut host setup [--apply|--undo] [--json]` (hidden) writes the user-manager
drop-ins `[protect]` asks for. Without a flag it is a dry run: it prints the
plan and writes nothing.

**`[protect]`** in `broker.toml` names user-manager slices and what protects
them:

```toml
[protect."session.slice"]
MemoryLow = "8G"
IOWeight = 200
IODeviceLatencyTargetSec = "/dev/nvme0n1 25ms"
```

- Properties come from an allowlist: `MemoryLow`, `MemoryMin`, `MemoryHigh`,
  `MemorySwapMax`, `CPUWeight`, `IOWeight`, `IODeviceLatencyTargetSec`,
  `ManagedOOMPreference` and `ManagedOOMMemoryPressureLimit`. Values are
  strings or non-negative integers. `MemoryLow` and `MemoryMin` must be
  exact sizes (bytes, or an integer with `K`, `M`, `G` or `T`), because the
  root layer sums `MemoryLow`.
- Only user-manager `*.slice` units with plain names. `user.slice`,
  `user-<uid>.slice`, `system.slice`, `machine.slice` and `-.slice` belong to
  the system manager and are refused; so are services and scopes.
- `CPUQuota`, `AllowedCPUs`, `StartupAllowedCPUs` and `CPUQuotaPeriodSec` are
  refused by name, in line with `README-ci.md:25`: CPU policy is
  `CPUWeight`.
- Every refusal happens when `broker.toml` is parsed, so every engine
  binary refuses the same file.

**The plan** (`host_setup::plan::plan`, pure) has, for each protected slice,
`<unit dir>/<unit>.d/50-blut-host.conf` (`<unit dir>` is
`$XDG_CONFIG_HOME/systemd/user`, default `~/.config/systemd/user`):

- the rendered text, whose header names `blut host setup`, `README-ci.md` and
  the undo command;
- `create`, `replace` or `unchanged`, the unified diff against the file on
  disk, and a property table: the value `systemctl --user show` read (`-`
  for not set, `?` for not read) and the value planned;
- the `blut host show` findings about controls the plan sets that would not
  act (`memory_low.*` for `MemoryLow`/`MemoryMin`, `io.weight_*` for
  `IOWeight`, `oomd.*` for `ManagedOOM*`, `slice.*` for a protected slice),
  plus its own: `protect.unread` (a slice `host show` did not read),
  `protect.memory_min` and `protect.io_latency_device` (a device that is not
  a drive under `/sys/block`);
- the root layer;
- `plan sha256:<hash>`: the sha256 of the plan's JSON, including the sha256
  of each file on disk now.

`--json` prints the plan as `blut.host-setup-plan/v1`: `schema`, `files[]`
(`unit`, `path`, `change`, `text`, `sha256`, `current_sha256`, `diff`,
`properties[]` of `property`, `before`, `after`), `warnings[]` (`id`,
`message`), `root_layer` and `sha256`.

**The root layer** is printed, never run: blut never runs sudo. `MemoryLow`
on a user slice acts only when every ancestor of the user manager has
`MemoryLow` too; on the measured host `user.slice`, `user-1000.slice` and
`user@1000.service` all have 0. So the plan prints a drop-in
`/etc/systemd/system/<unit>.d/50-blut-host.conf` for each ancestor `host
show` read, with `MemoryLow` exactly the sum of the user-level `MemoryLow`
values (`[Slice]`, or `[Service]` for `user@<uid>.service`), then `sudo
systemctl daemon-reload`. Two optional items come with their risks:

- `oomd`, when `ManagedOOMPreference` or `ManagedOOMMemoryPressureLimit` is
  set and systemd-oomd is not active: `sudo systemctl enable --now
  systemd-oomd.service`. Risk: oomd then acts on every slice with
  `ManagedOOM*=kill` (on this host the generator's
  `10-oomd-per-slice-defaults.conf` sets it on session, app, background and
  ci): under swap or memory pressure it kills a whole cgroup, such as a
  browser, an editor or a build.
- `iocost`, when `IOWeight` is set and a drive's `IOWeight` is inert:
  `echo '<MAJ:MIN> enable=1' | sudo tee /sys/fs/cgroup/io.cost.qos`. Risk:
  the default cost model is not calibrated for the drive and can cap its
  throughput; it is lost at reboot. Measure first (S6, P3).

**`--apply`** writes the plan.

- Consent: the plan is shown again and `yes` must be typed at a terminal
  (`host_setup::apply::TtyConsent`, the only consent reachable at runtime).
  Off a terminal (stdin or stderr not a TTY) it is refused with exit 2 and
  nothing is written. No flag or environment variable skips it.
- With every file already as planned it prints `nothing to do`, asks
  nothing and does not reload. A file that changed between the plan and the
  write is refused.
- Each file is written to a temp file in its own directory, synced and
  renamed. A file there that blut did not write is first kept as
  `<file>.blut-prev`; an existing `.blut-prev` refuses the apply.
- The manifest `$XDG_STATE_HOME/blut/host-setup.json` (default
  `~/.local/state/blut/host-setup.json`), `blut.host-setup/v1`, records
  `blut_version`, `systemd_version`, `written_unix_ms`, `plan_sha256` and,
  per file, `unit`, `path`, `sha256`, `previous_sha256`, `backup` and
  `created_dir`. Entries of slices since dropped from `[protect]` stay, so
  `--undo` still removes them.
- Then exactly one `systemctl --user daemon-reload` (`$BLUT_SYSTEMCTL` in
  tests). If it fails, every file, backup, directory and the manifest is put
  back as it was and the manager is reloaded once more, as `schedule.rs`'s
  `write_and_enable` does.

**`--undo`** deletes each recorded file whose sha256 still matches the
manifest and restores its `.blut-prev`, keeps and reports files edited since
(and their backups), asks for the same typed consent, and reloads once.
Kept files stay in the manifest.

**Drift.** `blut host show` compares each recorded file with its sha256: a
file edited since is the error `setup.drift`, a deleted one `setup.missing`,
so a gate on `host show` fails; unchanged files are one `setup.applied`
note, and an unreadable manifest or file is `setup.unreadable` (warn).
Without a manifest it adds nothing.

It never writes `/sys/fs/cgroup` or `/etc`, never runs sudo, never calls
`systemctl revert`, and never edits `ci.slice` itself, only
`ci.slice.d/50-blut-host.conf` when `[protect]` names `ci.slice`; so
LamQuant's mirror `tools/ci-runner/ci.slice` stays exact.

**Host verification (owner, pending).** That `daemon-reload` applies new
`memory.low` and `io.latency` to the running slices without a restart, and
that `IODeviceLatencyTargetSec` on nvme0n1 (scheduler none, btrfs) works
without slowing `app.slice` too much (S6's P3).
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
| `"remote_session_idle_secs"` | s | Seconds since the input of the active remote session that saw input last. A session's idle time is now minus `IdleSinceHint` while `IdleHint=yes`; else, with a `TTY`, now minus the access time of `/dev/<TTY>` (the kernel moves it when the session reads input; logind's own idle rule for a TTY session), or minus `IdleSinceHint` when the device cannot be read; else 0 with `IdleHint=no` and an `IdleSinceHint` (logind tracks the session and says it is active). A session with none of these shows no activity: logind reports `IdleHint=no`, `IdleSinceHint=0` and no `TTY` for a Tailscale SSH session | no active remote session; no active remote session shows activity; as `remote_sessions` |

The logind readings come from `loginctl show-user <uid> -p Display -p
Sessions`, then `loginctl show-session <id> -p Remote -p State -p Active -p
IdleHint -p IdleSinceHint -p LockedHint -p TTY` for each session, each call bounded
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

Presence is whether the owner is at the machine. It decides which
`[presence.profiles.*]` envelope admission uses (HTCondor's `START`); it
freezes nothing (that is S2c). A non-empty `[presence]` is now parsed and
typed, so the configuration rule above that refuses it no longer applies to
`[presence]`. An empty `[presence]` table is the same as none: presence is
off and nothing changes.

```toml
[presence]
tick_secs = 10          # presence.json older than 3 ticks reads as unknown
away_idle_secs = 900    # idle this long: away
busy_idle_secs = 60     # idle below this, unlocked: activity
lock_away_secs = 60     # locked this long: away
confirm_ticks = 2       # activity ticks in a row before away turns present
no_session = "unknown"  # or "away"; unknown admits as present, so SSH use never reads as away
remote_is_present = true
remote_idle_secs = 900  # default away_idle_secs: a remote session idle this long is not presence
present_if = [{ metric = { command = { argv = ["/usr/local/bin/sunshine-clients"] } }, above = 0 }]
mode = "auto"           # or "responsive" (the desktop first) or "background" (finish jobs); P16
responsive = "limited"  # or "paused": no new start of the responsive profile's classes
responsive_profile = "present"      # what responsive and windows run; any profile but away
background_profile = "background"   # BLUT's own unless defined: present's classes and GPU caps, free memory, no slice cap
idle_takes_over = true  # false: idle or locked never gives BLUT the away profile

[[presence.windows]]    # local times when the desktop comes first, whatever the mode
name = "work"
days = ["mon", "tue", "wed", "thu", "fri"]   # every day when left out
hours = "09:00-17:30"   # "22:00-06:00" ends the next day; all day when left out
responsive = "paused"   # else [presence] responsive

[presence.pressure]     # read by S2c; resource = "cpu" only
signals = [{ psi = { cgroup = "session.slice/*", resource = "cpu" }, above = 10 }]
hot_ticks = 2
calm_ticks = 6

[presence.profiles.present]   # also used while unknown
classes = ["ci", "batch"]
cpu = "10-40%"          # participation caps on BLUT's slice (PT-CAP, below)
ram = "free"            # the default: what is free less ram_reserve (P15); or a fixed cap, "6G"
ram_reserve = "8G"      # the default: kept free for the desktop while present
gpu = 1                 # admission cap; true, false or a device count
gpu_hold = { metric = "gpu_used_mib", above = 2048 }

[presence.profiles.present.batch]   # a GPU sub-cap of one class
gpu = 0

[presence.profiles.away]      # empty: nothing capped beyond [queue].capacity

[presence.freeze]       # read by S2c; empty classes (the default) is off
classes = ["batch"]
max_frozen = 4
cooldown_secs = 20
min_run_secs = 90
continue_idle_secs = 300
max_freeze_secs = 1800
```

Every table refuses unknown keys, naming this section. Owner decision 1 is
enforced at parse: `[presence.freeze] classes` takes only `batch`, a
pressure signal with `resource = "memory"` or `"io"` is refused, and
`on_overdue` is refused (thawing is the only overdue action). A profile with
caps but no `classes`, a sub-cap for a class not in `classes`, `interactive`
in a profile, and `gpu_hold` in the away profile are refused too.

**The state machine** (`broker::presence::step`, pure). Each tick reads
`session_idle_secs`, `session_locked_secs`, `remote_sessions` and
`remote_session_idle_secs` (both only with `remote_is_present`), the
`present_if` metrics, the pressure signals and the `gpu_hold` metric, and
decides in this order:

1. present at once on an active remote session that saw input within
   `remote_idle_secs` (`remote_is_present`; `remote_session_idle_secs` below
   it), or on any `present_if` reading above its `above` (default 0). An open
   SSH shell nobody types in is not presence: a remote session idle for
   `remote_idle_secs`, or one that shows no activity at all, does not count,
   so the away profile applies while shells stay open (PARTICIPATION.md P1,
   P2). `remote_is_present = false` reads neither remote metric;
2. unknown on any reading error;
3. `no_session` when idle and lock are both missing (no graphical session);
4. away when locked for at least `lock_away_secs`, or idle for at least
   `away_idle_secs`;
5. present on unlocked activity (idle below `busy_idle_secs`): at once from
   present or unknown; from away only after `confirm_ticks` ticks in a row
   that each saw new input (idle shorter than the time since the previous
   tick), so one bump of the mouse, which leaves idle short for a while, is
   not a return;
6. otherwise (the band between the thresholds) the previous state.

It also counts pressure ticks: hot when any signal is above its threshold,
calm when every signal is at or below it, neither when one is unreadable. It
returns `want_freeze` (present and hot for `hot_ticks`) and `want_thaw`
(away, or present with calm for `calm_ticks` ticks and `continue_idle_secs`).
Unknown wants neither.

**Files.** `presence.json` (schema `blut.presence/v1`) holds the state, since
when, the tick time, the source, the rule that decided, the counters, the
`gpu_hold` reading, the frozen count and the readings; S2c writes it every
tick through `store_record`, atomically. A record written with any of
`$BLUT_LOGINCTL`, `$BLUT_PROC_PRESSURE`, `$BLUT_CGROUP_ROOT` or
`$BLUT_SYSFS_ROOT` set carries `source = "seam"` and their values, and reads
as unknown in any process without exactly those values.
`presence_override.json` (schema `blut.presence-override/v1`) holds `{state,
set_unix_ms, until_unix_ms, by, reason, source = "override"}`; an expired,
unreadable or malformed override, or one ending more than 24h ahead, is
ignored.

**The effective state** is a valid override, else a `presence.json` fresher
than three ticks that this process believes, else unknown, which uses the
present profile. Admission and `QueueSnapshot.presence` both read it. A tick
steps from the same fresh record, else from a blank unknown one that keeps
the believed record's trigger even when the record is stale: the trigger's
profile was applied, so its end is logged and its linger timed from when its
source was last seen, however late the tick (PT-GAME).

**The envelope** (`envelope_holds`, called by the ledger on every poll). For a
ticket whose class the profile in force caps: when the live leases of the
capped classes plus the ticket exceed `gpu`, or the leases of the ticket's
class plus the ticket exceed its sub-cap, the ticket is held with
`presence.gpu` (`HoldKind::Presence`). Since PT-CAP, `cpu` is no admission
cap: it is an operating-system limit on BLUT's slice (PT-CAP, below), and
`presence.cpu` holds are no longer written. A fixed `ram` (`"6G"`) is
both: the slice's `MemoryMax=`, and since 2026-12-26
(docs/PARTICIPATION.md P14) an admission cap again, so a node of a capped
class whose footprint, beside the capped classes' leases (each at the
larger of its footprint and its units' use), would not fit it is held with
`presence.ram` instead of being started into the slice's limit. `ram =
"free"` (P15, the default of every profile but `away` that names classes)
is admission only: a node of a capped class is held with `presence.ram`
when every BLUT lease (at the larger of its footprint and its units' use),
what is in use outside BLUT (`MemTotal - MemAvailable` less the units' use)
and its footprint would leave less than the profile's `ram_reserve` (8G by
default, at least `[queue.admission] reserve`) of `MemTotal` free, read at
each poll; nothing is set on the slice. While
the state is present (not unknown) and the last `gpu_hold` reading is above
its threshold, GPU work of those classes is held with `presence.gpu` too.
Presence holds are external: the ticket keeps its place and reserves nothing,
and a change of state reaches it at its next poll. Interactive work is never
capped, and a nested ticket is never held (its parent holds the lease). A
node that declares no GPU adds nothing to the cap.

**The CLI.** The owner uses these, so they are not hidden. `blut host
presence show [--explain] [--json] [--readings FILE]` prints the effective
state, the profile and release mode in force and the local GPU jobs
(PT-REL), and what the next tick would conclude from the readings, without
writing anything; `--readings` (or `$BLUT_ADMISSION_READINGS`) replaces the
host's readings, and the output of `--explain --json` is itself a readings
file. `set present|away --for DUR [--profile NAME] [--release MODE]
[--reason TEXT]` writes the override: `--for` is required and at most 24h,
`--profile` must name a profile of the config (PT-REL), and `set` refuses
while `[presence]` is off. `clear` removes it. `mode auto|responsive|background
[--paused|--limited] [--for DUR] [--reason TEXT]` sets the participation mode
live instead of `[presence] mode` (`presence_mode.json`; without `--for` it
lasts until `mode --reset`). What decides the profile in force, first match
first (docs/PARTICIPATION.md P16): an override (`blut host presence set`) > a
time window (`[[presence.windows]]`) > the mode (`blut host presence mode`,
else `[presence] mode`) > presence detection (triggers, idle and the lock).
`show` prints the rule in force and why (`rule` in `--json`); so do `blut
status` and the queue views' presence (`rule`, `rule_why`). Responsive and
paused holds new starts of the responsive profile's classes on
`presence.paused` and freezes their `--freezable` batch nodes under
`[presence.freeze]`.

**HTCondor mapping.**

| HTCondor | Here |
|---|---|
| `START` | the profile envelope: `presence.gpu`, `presence.ram` and `presence.paused` holds; CPU and RAM are slice caps (PT-CAP) |
| `KeyboardBusy` (`KeyboardIdle < 60`) | `busy_idle_secs` |
| `StartIdleTime` | `away_idle_secs`; a lock counts after `lock_away_secs` |
| Owner state | present (or unknown) uses `profiles.present` |
| `SUSPEND` | S2c freezes a `--freezable` batch node on `want_freeze` |
| `CONTINUE`, `ContinueIdleTime` | `want_thaw`: away, or session CPU pressure calm for `calm_ticks` and `continue_idle_secs` (pressure, not the keyboard: the owner stays present) |
| `MaxSuspendTime` | `max_freeze_secs`, after which the node is thawed |
| `PREEMPT`, `KILL` | none: a frozen node is never stopped or re-filed (owner decision 1) |
| `ActivationTimer` | `min_run_secs` |

**The zero-code LockedHint rule.** Without `[presence]`, one `[[rules]]`
entry gives `START` alone: batch work starts only while the screen is locked
(Meta+L means "run at full speed"). There are no profiles or hysteresis, a
batch node already running keeps running after unlock, and with no graphical
session (SSH only) the command prints 0 and batch work is admitted.

```toml
[[rules]]
name = "batch-while-locked"
metric = { command = { argv = ["sh", "-c", "loginctl show-session \"$(loginctl show-user \"$(id -u)\" -p Display --value)\" -p LockedHint --value | grep -cx no || true"] } }
cmp = "<="
limit = 0
classes = ["batch"]
reason = "batch work runs only while the screen is locked"
```
<!-- S2b-presence-state:end -->

<!-- S2c-tick-freeze:begin -->
### S2c-tick-freeze

The presence tick: HTCondor's `SUSPEND` and `CONTINUE`, limited to what owner
decision 1 allows. Each tick reads the readings, runs S2b's `step`, writes
`presence.json`, thaws, and then freezes at most one node. Nothing is ever
stopped, killed or re-filed (no `PREEMPT`), and a person's pause is never
thawed. With `[presence.freeze] classes` empty (the default) nothing is
frozen; with no `[presence]` the tick does nothing, except thaw presence
freezes left from before it was turned off.

**Tick sources.** There is no daemon.

- Each launch on the ledger runs an in-process ticker (`ticker_guard`) while
  `[presence]` is configured: it ticks at once and then every `tick_secs`, on
  live readings only (never on a test seam, even when one is set).
- `blut queue tick [--dry-run] [--json]` (hidden) runs one tick, from the
  backstop timer. It is the only tick that honours the test seams; a state
  read through one is written with `source = "seam"`. `--json` prints
  `blut.queue-tick/v1`: `skipped`, `state`, `want_freeze`, `want_thaw`,
  `frozen[]`, `thawed[]`, `would_freeze` (dry run), `no_victim`, `errors`.
- `blut queue install-tick` (hidden) prints `blut-presence.service` and
  `blut-presence.timer` (every 10 s, the default `tick_secs`;
  `contrib/systemd/` holds the same files); `--apply` writes them into
  `$XDG_CONFIG_HOME/systemd/user/`. It never enables them and never runs
  `systemctl`; the owner runs
  `systemctl --user daemon-reload && systemctl --user enable --now blut-presence.timer`.

A tick is single-flight: `presence.lock` is a try-lock (a second tick does
nothing), and a tick less than half of `tick_secs` after the last one does
nothing. The whole tick is synchronous, on a blocking thread.

**Victims.** A node is frozen only when all of these hold:

- its lease is class `batch`, and `batch` is in `[presence.freeze] classes`;
  ci and interactive never are;
- it was launched with `--freezable` (the lease's metadata);
- neither its lease nor its `launch.json` needs a pool or a GPU (checked
  again here, whatever the launch refused);
- it is not nested under another lease, and no launch runs nested under its
  job (`nested::children_of`);
- no live legacy-slot marker: a `<legacy_dir>/held/<job>.<node>.<pid>` file
  in a configured pool's `legacy_flock_dir` or `$XDG_RUNTIME_DIR/heavy`
  names a slot file that is locked (tried as `LegacyPool::take` does; a
  marker that cannot be read counts as live);
- it runs as systemd units (not inside the BLUT process), on this host, with
  a live unit, is not paused already, has held its lease for `min_run_secs`,
  and was not thawed after `max_freeze_secs` within the last
  `max_freeze_secs`.

Among those, the node whose units used the most CPU since the last sample
(`systemctl show -p CPUUsageNSec`; the whole count on a first sample) is the
victim, while fewer than `max_frozen` nodes are frozen for presence and the
last freeze is `cooldown_secs` old. Only `[presence.pressure]` session CPU
signals make a freeze wanted; memory and IO pressure never freeze, never
block a thaw and stop nothing (they only hold new admission, through the
profiles and the RAM floor). When a freeze is wanted and nothing can be
frozen, `presence_no_victim` is written once per hot spell (the futility
guard), with the reason (`none_eligible`, `max_frozen`, `cooldown`,
`selftest`) and why each node was skipped.

**The freeze** is bounded:

1. pick the victim outside `ledger.lock`;
2. a freezer self-test must have passed in this boot
   (`freezer_selftest.json`); otherwise `presence_no_victim` with
   `reason = "selftest"` (`blut pause` runs one; a tick never does);
3. `try_lock_ledger(dir, 2 s)`; when it stays held, nothing is frozen this
   tick;
4. re-check the victim (still leased, not paused, no nested child, no
   legacy slot);
5. `pause_node_with` with origin `presence {resource = "cpu", signal}`, an
   expiry of now plus `max_freeze_secs`, and `FreezeMode::Once` with 3 s per
   `systemctl` call;
6. let the lock go.

One unit per tick, and `ledger.lock` is held for the re-check plus at most
3 s per call; no process of the victim can be inside it when it freezes. A
failure (a timeout included) thaws, removes the record, writes
`presence_freeze` with `rolled_back`, and backs off for a minute (or
`cooldown_secs`, if longer). The pause record is the one `blut pause`
writes, so the node's executor reports `StagePaused` and `StageResumed` and
keeps the frozen time out of its timeouts.

**Thaw** never takes `ledger.lock`, and only touches presence records:

- any record past its expiry (`max_freeze_secs`) is thawed (`overdue`) and
  that node is not frozen again for another `max_freeze_secs`;
- away: every presence record, newest first;
- present with calm session CPU pressure for `calm_ticks` and
  `continue_idle_secs`: the newest one per tick;
- `[presence.freeze] classes` empty, or `[presence]` gone: every presence
  record.

A tick that thawed freezes nothing. Each thaw writes `presence_thaw` with
its reason; a change of state writes `presence_state`.

**Files** (admission state directory): `presence.lock` (the single-flight
lock); `presence_tick.json` (`blut.presence-tick/v1`: the last CPU sample per
unit, the failed-freeze back-off, the refreeze back-offs and the futility
flag). `presence.json` carries `frozen` and `last_freeze_unix_ms`.

**Recovery.** `blut queue recover` drops presence pause records whose node
has no live unit (after a reboot, none has) and `presence_tick.json`; a
person's pause is kept.
<!-- S2c-tick-freeze:end -->

<!-- PT-CAP:begin -->
### PT-CAP: participation caps on BLUT's slice

Decided in docs/PARTICIPATION.md (P1, P2, P4, P5). A presence profile's
`cpu`, `ram` and `io` are operating-system limits on the slice that holds
BLUT's work, applied live by the presence tick as BLUT's own runtime
drop-ins on that slice and one `systemctl --user daemon-reload`, so the
kernel enforces them and nothing restarts.
They are not admission resources, except `ram` since 2026-12-26 (P14):
`gpu` and `ram` are admission caps too (the envelope above). With no caps configured and no drop-in of BLUT's left to
lift, nothing is called or written, and BLUT is not limited (P1).

**Syntax.** The profiles stay `[presence.profiles.present|away]`: presence
already picks the profile in force (an override included), a node's caps
belong in its own `broker.toml` (P4), and PT-GAME's named profiles extend the
same table. A second `[participation.<name>]` namespace would need its own
switching rules for the same thing.

```toml
[queue.slices]
ci = "blut-ci.slice"        # both under blut.slice, which the caps go on
batch = "blut-batch.slice"

[presence]
slice = "blut.slice"        # optional; default: the common parent of the capped classes' slices

[presence.profiles.present]
classes = ["ci", "batch"]
cpu = "10-40%"              # or "40%", or a number of CPUs (cpu = 4)
ram = "6G"                  # a fixed cap; "free" (the default) caps no slice (P15)
io = 50                     # IOWeight, 1 to 10000
cpuset = "auto"             # PT-PIN: the efficiency cores (the default here), "off", or "16-31"
gpu = false                 # admission: no GPU work while present (true: no cap)

[presence.profiles.away]    # no caps: everything lifted while away
```

| Key | Property on the slice |
|---|---|
| `cpu = "40%"` | `CPUQuota=` 40% of the machine: `40 × CPUs` in systemd's percent (100% is one CPU); a ceiling |
| `cpu = "10-40%"` | the same ceiling, and `CPUWeight=` for the floor |
| `cpu = 4` | `CPUQuota=400%` |
| `ram = "6G"` | `MemoryHigh=` seven eighths of it, then `MemoryMax=6G` |
| `ram = "free"`, `ram_reserve = "8G"` | none: admission by what is free less the reserve (the envelope above, P15); a switch to it lifts BLUT's `MemoryHigh`/`MemoryMax`, never lowers them |
| `io = 50` | `IOWeight=50` |
| `cpuset = "auto"`, `"16-31"`, `"off"` | `AllowedCPUs=` the efficiency cores, the list, or none (PT-PIN, below) |
| `gpu = false`, `true`, `N` | none: an admission cap of 0, none, or N devices |

**The floor is best effort.** cgroup v2 has no CPU floor. The floor `f` of
`"f-c%"` becomes the weight `w` with `w / (w + 230) = f`, where 230 is the sum
of the user manager's default top-level weights (`session.slice` 100,
`app.slice` 100, `background.slice` 30): with all of them busy, the slice gets
about `f`. `"10-40%"` gives `CPUWeight=26`. A foreground application of
higher weight still wins, and the per-class weights inside the slice (S1a)
share what the slice gets.

**Refused at parse**, naming this file's S2b section: a ceiling of 0% or
above 100%, a floor above the ceiling, a string without `%`, a number of CPUs
of 0 or less, a `ram` that is not `"free"` or a size above 0, a
`ram_reserve` that is not a size or goes with a fixed `ram`, `ram = "free"`
or `ram_reserve` in `away`, an `io` outside 1 to 10000,
a `gpu` that is not a boolean or a count, `cpu` or `ram` in a per-class
sub-cap (only `gpu` is per class), a `slice` that is not a slice name, and a
`cpuset` that is not `"auto"`, `"off"` or a CPU list, names a CPU above 8191,
or stands in a profile that caps nothing else.

**The slice.** `[presence] slice` when set. Otherwise the capped classes'
`[queue.slices]` targets must share a parent: one slice (`ci.slice` for both)
is that slice, and `blut-ci.slice` with `blut-batch.slice` give `blut.slice`.
A capped class with no `[queue.slices]` entry runs in `app.slice` beside the
desktop, and a slice that holds the `interactive` slice would cap interactive
work; both are reported (in the tick's errors, `participation.json` and a
`participation.slice` warning of `blut host show`) and nothing is set.

**BLUT's drop-ins.** Each capped property is one file of BLUT's own,
`<slice>.d/40-blut-participation-<Property>.conf` in the user manager's
runtime control directory (`$XDG_RUNTIME_DIR/systemd/user.control`, where
`systemctl --user set-property --runtime` writes too), holding a header that
names its owner (`# Owner: "<admission state directory>"`), `[Slice]` and
the one assignment. The files are the record of what BLUT applied: any BLUT
process sees them, whatever its state directory, and like a runtime
property they go at reboot. Lifting a cap removes its file and reloads, so
the slice falls back to the owner's own configuration (its unit file and
drop-ins): BLUT never writes `infinity` or an empty reset, never runs
`set-property`, and never touches a file it did not name, save once for
those BLUT 0.4 left (below). Until 2026-12-22
BLUT set caps with `set-property --runtime` and lifted them by writing
`infinity` or an empty value, which overrides the owner's own limits (such
as `MemoryHigh=40G` in `ci.slice`'s unit file); and caps applied from
another state directory were never lifted: the 2026-12-20 participation
bake-off's `away` runs found `ci.slice` still capped at 12.8 cores, the
`present` runs' cap.

**Owners.** A BLUT holds its drop-ins while it ticks: its
`participation.json` names the slice and the property under a lease,
`lease_until_unix_ms`, three ticks (at least 30 s) past each tick, which the
next tick renews. Another state directory leaves a held drop-in alone and
reports it (`others`, `<slice> <Property>=<value> (<owner>)`); on the slice
it would cap itself it applies nothing, lifts its own drop-ins there and
reports the conflict in its errors, so two BLUTs capping one slice never
take turns rewriting it and reloading the manager. A drop-in whose owner no
longer ticks (its lease ran out, or its state is gone) or that names no
owner (written before 2026-12-22) is anyone's to lift or take over.

**Precedence.** systemd reads drop-ins in file-name order across its
directories, the last assignment winning. `40-` sorts before
`50-<Property>.conf`, the name `set-property` gives (with `--runtime` in the
runtime control directory, without it in `$XDG_CONFIG_HOME/systemd/
user.control`), so the owner's own `set-property` on a capped property beats
BLUT's cap and stays in force across BLUT's reloads; so does any
later-sorting drop-in of the owner's, such as `systemctl edit`'s
`override.conf`. BLUT's cap beats the slice's unit file. Every drop-in the
manager loaded for the slice (`DropInPaths`, whatever its directory) that
sorts after BLUT's drop-in of a capped property and sets that property is
reported (`foreign`), and so is every cap the slice does not show after the
reload; neither makes BLUT reload again.

**Upgrading from 0.4.** BLUT 0.4.0-alpha.1 capped with `set-property
--runtime`, leaving `50-<Property>.conf` in the runtime control directory
(a lift wrote `MemoryHigh=infinity`, `MemoryMax=infinity` or an empty
`CPUQuota=`, `CPUWeight=`, `IOWeight=`); they beat BLUT's drop-ins and the
owner's unit file. The first tick of a state directory whose
`participation.json` is 0.4's (no lease, no `live`) removes, on the slice it
names, each such file that holds `[Slice]` and one assignment of 0.4's
recorded cap there or of 0.4's reset value, and reloads, `[presence]` on or
off (`changes`: `<slice> <Property> lifted (BLUT 0.4's set-property
drop-in)`). Every other `50-<Property>.conf` is the owner's and stays.
Leftovers 0.4 forgot (its record was removed once nothing was applied, as
when `[presence]` was turned off) stay too, reported as `foreign` on the
target slice; remove them with `rm
$XDG_RUNTIME_DIR/systemd/user.control/<slice>.d/50-{CPUQuota,CPUWeight,IOWeight,MemoryHigh,MemoryMax}.conf`
(those that are not yours) and `systemctl --user daemon-reload`, or reboot.

**Each tick** (`broker::presence_caps::tick_caps`, after the state step)
takes the profile of the effective state (a valid override wins) and
reconciles the live slices, not a state file:

0. On every slice but the target with drop-ins of BLUT's (a scan of the
   runtime control directory), the previous target first, it lifts each one
   no other ticking BLUT holds. A previous target it cannot clear keeps the
   tick from capping the new one until a later tick.
1. It reads `systemctl --user show` of the slice (`AllowedCPUs`,
   `CPUQuotaPerSecUSec`, `CPUWeight`, `IOWeight`, `MemoryHigh`, `MemoryMax`,
   `MemoryCurrent`, `DropInPaths`, `NeedDaemonReload`) and BLUT's drop-ins on
   it; a profile with a `cpuset` also reads the host's CPUs (PT-PIN).
2. It writes the drop-in of each property the profile wants that is
   missing or different, and removes each BLUT drop-in the profile does not
   want. Raising or removing a `ram` cap changes `MemoryHigh` and
   `MemoryMax` at one reload.
3. Lowering memory: `MemoryHigh` at once, so the kernel reclaims and
   throttles. A cap is lowered when it is below the `MemoryMax` the slice
   shows (not BLUT's drop-in on disk, which a failed reload, or a process
   that died before its reload, leaves unloaded). `MemoryMax` only when the
   slice's `MemoryCurrent` (`[not set]`, a slice holding nothing, is 0) is
   at or below the cap. Above it, `MemoryMax` waits (`pending_memory_max`),
   BLUT's `MemoryMax` drop-in stays only when it is the limit in force or
   the slice fits under it (otherwise it is lifted, so the next reload cannot
   put it in force), and the tick freezes one `--freezable` batch node, by the S2c
   victim rules, with a presence pause of `resource = "memory"`; the next
   tick tries again. A switch never sets `MemoryMax` below what the slice
   uses, so it never OOM-kills; neither does a reload a failed one owed.
4. It reloads once when a drop-in changed, a reload failed before
   (`reload_pending`), or the manager reports `NeedDaemonReload=yes` and has
   not loaded BLUT's drop-ins as they are (one in `DropInPaths` is gone, one
   on disk is not there, or the slice does not show a cap): a process that
   died between its write and its reload is caught up. Without
   `NeedDaemonReload` (a manager that does not read this control directory,
   another `$XDG_RUNTIME_DIR`) it does not reload again; step 5 reports it.
5. It reads the slice again and reports each cap of BLUT's the slice does
   not show.

So caps left by another state directory that no longer ticks, or by a
process whose state is gone, are lifted like any other, on any slice: by a
tick with `[presence]` off (`blut queue tick` runs while the control
directory holds such a drop-in, even with nothing else to do), with no caps
configured, or with caps on another slice. A steady profile costs one
`systemctl show` and writes nothing. A failed write, removal or reload is
reported and retried at the next tick. A new slice (changed `slice` or
`[queue.slices]`) has BLUT's drop-ins on the old one lifted first.
`[presence]` turned off, or a profile without caps, lifts everything BLUT
set, and with nothing left applied `participation.json` is removed. More
than one BLUT capping the same slice (two state directories ticking at once)
is not supported: the first to hold it keeps it, and the other reports the
conflict (Owners, above).

**Freezes for memory.** P5 (2026-12-19) adds memory to what may freeze, after
owner decision 1 of 2026-12-10 allowed only session CPU pressure; only for a
lowered `ram` cap, and still only `batch` (`[presence.freeze] classes`, off
when empty). While `MemoryMax` waits, no presence freeze is thawed except an
overdue one. A memory freeze is thawed (`reason = "uncapped"`) once the
profile in force has no `ram` cap, or when it is overdue (`max_freeze_secs`);
the CPU-pressure thaws (away, calm) leave it alone.

**Files and events.** `participation.json` (`blut.participation/v1`, in the
admission state directory) reports the last tick: the profile and slice,
`properties` (BLUT's drop-ins and their values), `pending_memory_max`,
`memory_current`, `live` (the capped properties as `systemctl show` printed
them), `foreign`, `others`, `reload_pending`, `cpuset` (PT-PIN), the errors,
the time and `lease_until_unix_ms`. `presence_caps`
in `events.jsonl` when a drop-in was written or removed (`profile`, `slice`,
`from`, `to`, `changes`, `pending_memory_max`). `presence_freeze` carries
`resource` (`cpu` or `memory`). `blut queue tick --json` has a
`participation` object (`profile`, `slice`, `wanted`, `applied`, `changes`
(`<slice> <Property>=<value>` a drop-in written, `<slice> <Property> lifted`
one removed, `daemon-reload`; on `--dry-run` what it would do, having read
the slice and changed nothing), `set` (the writes of `changes`, the field
0.4 named its `set-property` calls), `pending_memory_max`, `memory_current`,
`live`, `foreign`, `others`, `reload_pending`, `cpuset`, `errors`).

**`blut host show`** prints a Participation section (and `--json` a
`participation` object) while `[presence]` is configured, caps are applied,
or the runtime control directory holds a drop-in of BLUT's: the profile in
force and its state and source, the slice, what the profile wants, what is
applied and by which profile, what the slice showed (`in force`), a pending
reload or `MemoryMax`, `foreign` drop-ins, `others` (each BLUT drop-in this
state directory does not hold: another ticking BLUT's, or a leftover the
next tick lifts), the CPU pin (PT-PIN) and the last errors. It reads files
only.

**Tests.** tests/participation_caps.rs drives `blut queue tick` and `blut
host show` with `$XDG_RUNTIME_DIR` in a temp dir and a `$BLUT_SYSTEMCTL`
stand-in (tests/fixtures/participation/systemctl-shim.sh) that models the
user manager: a slice's unit file, the drop-ins in the runtime and the
persistent control directories, `set-property --runtime`, `daemon-reload`
and `show`. The unit tests in `broker::presence_caps` run `converge` and
`tick_caps` against a fake manager over temp control directories. The
user's systemd manager is never called.
<!-- PT-CAP:end -->

<!-- PT-PIN:begin -->
### PT-PIN: off the desktop's cores while the owner is there

Decided in docs/PARTICIPATION.md (P13, owner 2026-12-24): while the owner is
present, BLUT's slice runs on the efficiency cores only, so builds and the
like slow down instead of sharing the cores the desktop uses; away gives
every core back. It is one more PT-CAP property, `AllowedCPUs=` (cgroup
`cpuset.cpus`), on the same slice, as BLUT's drop-in
`40-blut-participation-AllowedCPUs.conf`, so it has PT-CAP's whole life:
written and lifted at the tick's one reload, removed when the profile in
force does not want it (away, `[presence]` off, a profile without it), held
under the lease, and lifted by any BLUT's tick when the BLUT that set it
stopped ticking or its state is gone. Nothing outlives a reboot. A crash
leaves the pin only until the next tick of any BLUT on the host.

**Key.** `cpuset` in a profile:

| Value | `AllowedCPUs=` |
|---|---|
| `"auto"` | the efficiency cores this host reports (below) |
| `"16-31"`, `"0,2,16-31"` | that CPU list (kernel syntax; written back canonical) |
| `"off"` | none: the slice runs on every CPU |

The default is `"auto"` in every profile but `away` that caps the slice
(`cpu`, `ram` or `io`), so the owner's decision holds without a new key;
`away`'s default is no pin, and a profile that caps only `gpu` has none (it
holds no slice). `cpuset` alone, in a profile that caps nothing else, is
refused: the pin needs the slice the other caps name. CPUQuota is still a
fraction of the machine's CPUs: `cpu = "40%"` of 32 is 12.8 CPUs, run on the
16 efficiency cores.

**The efficiency cores** are read each tick from the kernel, never assumed:
`/sys/devices/cpu_atom/cpus` (the hybrid Intel PMU's E-cores, `16-31` on an
i9-14900K), less the CPUs not in `/sys/devices/system/cpu/online`, provided
`/sys/devices/cpu_core/cpus` lists the performance cores. Without
`cpu_atom` (not a hybrid CPU), with no online E-core, or with no
`cpu_core` (every CPU an E-core, nothing left for the desktop), `"auto"`
pins nothing and says why. A CPU list is the fallback for such hosts (or for
AMD parts with dense cores, which the kernel does not mark): it is written
as given, and refused at the tick (no pin, a note) only when it names no
online CPU.

**Delegation.** systemd enforces `AllowedCPUs=` on a user slice only when
the user manager has the cpuset controller: `cpuset` in
`/sys/fs/cgroup/<manager>/cgroup.controllers`, where `<manager>` is the
`user@<uid>.service` cgroup from `/proc/self/cgroup`. systemd's own
`user@.service` delegates `pids memory cpu` only (systemd 262.3); some
distributions add `cpuset` (this desktop's CachyOS ships
`/usr/lib/systemd/system/user@.service.d/delegate.conf` with `Delegate=cpu
cpuset io memory pids`, from `cachyos-settings`). Without it, the pin is not
written (an existing one is lifted), the other caps are, and the tick
reports it as a note, not an error: `participation.json` and `blut queue tick
--json` carry `cpuset.controller = "not-delegated"` and the note, the tick
logs it once at warn, `blut host show` warns (`participation.cpuset`), and
`blut doctor` warns (`presence.cpuset`) with the fix:

```sh
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nDelegate=cpu cpuset io memory pids\n' |
  sudo tee /etc/systemd/system/user@.service.d/cpuset.conf
sudo systemctl daemon-reload   # then log out and in again
```

When the files cannot be read (no `/proc/self/cgroup`, a process not under a
user manager), whether it holds is unknown: the pin is written and the note
says so.

**Reported.** `participation.json` and the tick's `participation` object
carry `cpuset`: `wanted` (`auto` or the list), `cpus` (the `AllowedCPUs=`
written, absent when none), `controller` (`delegated`, `not-delegated`,
`unknown`), and `note` (why there is no pin, or why it may not hold).
`live.AllowedCPUs` is what the slice shows (systemd prints ranges apart by
spaces: `16-23 28`); it is in force when it names the same CPUs. `blut host
show` prints `cpuset   CPUs 16-31 (cpuset = "auto")`, or `no pin` and the
note.

**Tests.** The unit tests in `broker::presence_caps` read a fake `/sys`,
`/proc/self/cgroup` and cgroup tree from temp dirs. tests/participation_caps.rs
sets `$BLUT_SYSFS_ROOT`, `$BLUT_PROC_ROOT` and `$BLUT_CGROUP_ROOT` to an
i9-14900K's files with and without `cpuset` delegated, and `AllowedCPUs` in
the `systemctl` stand-in, which models the manager; its other tests, and
tests/presence_triggers.rs, point `$BLUT_SYSFS_ROOT` at an empty `/sys`, so
the default `"auto"` pins nothing whatever CPU runs them. The pin only reads
the host's `/sys`, `/proc` and cgroup files; the user's slices are never
touched.
<!-- PT-PIN:end -->

<!-- PT-GAME:begin -->
### PT-GAME: interactive triggers

Decision P6 of [PARTICIPATION.md](PARTICIPATION.md). Besides idle time, a
profile can be selected by what the owner does: a game started through Feral
GameMode, a fullscreen window, a named process, or another program using the
GPU. The trigger picks a profile, the profile says what to do (cap further
with PT-CAP's `cpu`, `ram` and `io`, take the GPU with `gpu = false`, which
PT-GPU's preemption acts on, or freeze batch work), and the profile reverts
when the trigger ends. Hidden with the rest of 0.4.

```toml
[presence.freeze]
classes = ["batch"]                 # needed by freeze_batch

[presence.profiles.game]            # a named profile: some trigger must select it
classes = ["ci", "batch"]
cpu = "10%"
ram = "4G"
gpu = false
freeze_batch = true                 # freeze --freezable batch work while in force

[[presence.triggers]]               # in priority order: the first active one wins
source = "gamemode"
profile = "game"
linger_secs = 30                    # stay 30 s after the game ends (default 0, at most 3600)

[[presence.triggers]]
name = "steam"                      # optional; reports name it, default the source
source = "process"
names = ["steam", "Game.exe"]       # comm, or the last part of argv[0]
profile = "game"

[[presence.triggers]]
source = "fullscreen"
profile = "present"                 # present and away can be selected too

[[presence.triggers]]
source = "gpu_foreign"
above_mib = 1024                    # default 1024
ignore = ["kwin_wayland", "firefox"]
profile = "game"
```

Every table refuses keys it does not know, and keys its source does not take
(`names` on `gamemode`, `above_mib` on `process`). A trigger naming a profile
that does not exist is refused, and so is a named profile no trigger selects.
Profile names are lowercase letters, digits, `-` and `_`. `freeze_batch` is
for a trigger's profile only (present freezes on session CPU pressure), needs
`batch` in its classes and `[presence.freeze] classes = ["batch"]`. `gpu_hold`
stays a present-only key.

**Sources.** Each is a reading (`broker::rules::Metric`), so it is also
usable in `[[rules]]` and `present_if`, and appears in `presence.json`'s
readings. A trigger is active while its reading is above 0 (`above_mib` for
`gpu_foreign`); a reading that is missing or failed is not active.

| `source` | Metric | Read with | Missing when |
|---|---|---|---|
| `gamemode` | `gamemode_clients` | `busctl --user get-property com.feralinteractive.GameMode /com/feralinteractive/GameMode com.feralinteractive.GameMode ClientCount` (`i N`), bounded by 5 s | GameMode is not running (its bus name is not activatable or not provided); no `busctl` |
| `fullscreen` | `fullscreen_window` | `xprop -root _NET_ACTIVE_WINDOW`, then `xprop -id W _NET_WM_STATE` holding `_NET_WM_STATE_FULLSCREEN` (1, else 0), each bounded by 5 s | no X display (`DISPLAY` unset or unreachable); no `xprop` |
| `process` | `{ process_count = { names } }` | A `/proc` scan: a process matches by `comm` (its first 15 bytes) or by the last part of `argv[0]` split on `/` and `\`, so a Wine `Game.exe` matches | not Linux |
| `gpu_foreign` | `{ gpu_foreign_mib = { ignore } }` | `nvidia-smi pmon -c 1 -s m` (compute and graphics processes, through the existing `nvidia-smi`-on-`PATH` seam), the largest `fb` of a process whose `/proc/<pid>/cgroup` names no `blut-*` unit or slice and whose name is not in `ignore`, bounded by 20 s | no `nvidia-smi` |

The fullscreen reading sees X11 windows only: every window of an X11 session,
and under Wayland the XWayland windows (most games under Proton or Wine). No
Wayland protocol lets another client read a native window's fullscreen state,
and the compositors' own interfaces (KWin scripting over D-Bus, GNOME
Shell's `Eval`) are neither cheap nor generally open, so a native Wayland
window in front reads as 0. Use `gamemode` or `process` for those. A desktop
always has small GPU clients (the compositor holds about 150 MiB here), so
`gpu_foreign` counts only a process above `above_mib`. BLUT's own work is
recognised by its cgroup, so a node run without systemd containment counts as
foreign; name it in `ignore`.

**Selection and revert.** The presence tick (no daemon: the timer or a
launch's in-process tick) reads every trigger, and the first active one in
file order selects its profile, whatever the presence state. With none
active, the trigger that was in force stays for `linger_secs` after the last
tick that saw it active, then the profile of the presence state is in force
again. An override (`blut host presence set`) wins over any trigger while it
lasts. `presence.json` keeps the trigger in force (`trigger`, `profile`,
`since_unix_ms`, `seen_unix_ms`, `why`), so admission (the GPU envelope),
PT-CAP's caps, PT-GPU's preemption and the views all use the same profile.
A record whose trigger names a profile the configuration no longer has falls
back to the state's profile.

**Freezing.** While a profile with `freeze_batch` is in force, each tick
freezes one eligible `--freezable` batch node under the `[presence.freeze]`
rules (`max_frozen`, `cooldown_secs`, `min_run_secs`, the self-test), after
session CPU pressure and a pending `MemoryMax` have had their turn. Its pause
record and `presence_freeze` carry `resource = "trigger"`. The calm and away
thaws leave such a freeze alone; it is thawed (`reason = "trigger_ended"`)
on the first tick whose profile has no `freeze_batch`, or when it is overdue.

**GPU.** A trigger's profile counts for PT-GPU's refusal: a class that a
named profile lets hold fewer GPUs than present does is a class whose GPUs a
trigger can take, so non-preemptible GPU work of it is refused at filing.

**Reports and events.** `blut queue tick --json` has `profile` (the profile
in force) and `trigger`; `blut host presence show` prints a `trigger` line
(and `--json` `trigger`, and `next.trigger`); `blut host show`'s
participation object has `trigger` while one is in force. `presence_trigger`
in `events.jsonl` when the trigger in force changes (`from`, `from_profile`,
`to`, `to_profile`, `why`), the end of a trigger included when the tick after
it comes more than three ticks late.

**Tests.** tests/presence_triggers.rs drives `blut queue tick` for each
source with a stand-in (`$BLUT_BUSCTL` and `$BLUT_XPROP` scripts reading
files, a fake `$BLUT_PROC_ROOT`, `nvidia-smi` on `PATH` printing a recorded
`pmon` table) and the participation `systemctl` stand-in, and checks that the
profile's cap is set while the trigger is active and lifted when it ends, the
linger, an override, and the `freeze_batch` freeze and thaw.
`broker::presence_triggers` unit-tests the selection and the parsers;
`config::broker::presence` the syntax and its refusals.
<!-- PT-GAME:end -->

<!-- S3-sched:begin -->
### S3-sched

Every host-queue ticket, and the lease it becomes, carries two facts about
its node: a duration estimate (`estimate`) and the remaining critical path
(`cp_ms`). The executor computes them once per plan, before it files any
node (`broker::sched::plan_facts`), and they are frozen at filing: a waiting
ticket is never estimated again, so every process that decides the queue
reads the same numbers, whatever history arrives in the meantime.

- **Estimate.** The duration history's estimate for the node's
  `EstimateKey`: the launch repository (as `provenance.json` records it) and
  the workload (the node's label, else its stage name). It comes from
  `broker::history`, the same source as `blut queue status`, `blut queue
  estimate` and the experiments track. It uses the last 50 done samples, and
  gives the median and p80 by nearest rank. With fewer than 3 done samples it
  is `no_history`, and stays that way on the ticket: each decider substitutes
  `[queue] unknown_estimate` (default 30m) itself. When the repository has no
  samples of the workload, the samples recorded without a repository count.
- **Critical path.** `cp_ms(n) = d(n) + max over the successors s of
  cp_ms(s)`, over plan edges and condition gates, in saturating `u64`
  milliseconds. `d(n)` is the median of a known estimate, else
  `unknown_estimate`. This is the node's upward rank: from its admission,
  how long until the last node that depends on it could finish, given
  unlimited parallelism. A node without successors has its own duration.
- **Not a fact here:** the hard timeout. The executor files the node's own
  hard timeout as `timeout_ms`.

Nodes added while a plan runs (map expansions, spawned trials) are filed
without facts. A launch without a host queue computes none and reads no
history. `blut queue status --json` shows a filed node's critical path at
`jobs[].nodes[].cp_ms`.

Nothing orders by these facts yet. `fifo` and conservative backfill ignore
them, so the queue orders and admits exactly as before. The policies and the
backfill mode that use them (S3-wspt-cp, S3-hybrid, S3-easy) read them from
the ticket.

**GitHub CI.** A CI job reaches the queue as a one-node plan (a `heavy` shim
call or a blut-gha job), so its `cp_ms` equals its own duration: the critical
path sees nothing beyond the job. Dependency order inside a workflow run
comes from GitHub's own `needs:`, and across jobs from `--after` (S3-after).

Example (tests/sched_facts.rs): fetch, then build, then unit and lint side by
side, then report after unit. The medians are fetch 2 s, build 6 s and unit
25 s; lint and report have too little history, so each counts as
`unknown_estimate = "10m"`. The critical paths are report 600 000 ms, lint
600 000, unit 625 000, build 631 000 and fetch 633 000.
<!-- S3-sched:end -->

<!-- S3-wspt-cp:begin -->
### S3-wspt-cp

`[queue] policy = "wspt"` ("time saved") and `policy = "critical_path"`
("dependency order"). Each takes the place `fifo`'s priority has in the order
key: after starvation, the aged class band and fair share, and before
arrival. So they reorder tickets within a band, never across one. Both are
integers only; nothing in their keys is a float.

**wspt** is Smith's rule. A ticket's weight is `w = [queue.weights].<class> ×
2^(priority + 8)` (class weights default to interactive 4, ci 2, batch 1;
priority is -8..=8, so each step doubles the weight). Tickets run in
ascending `est / w`, where `est` is the median of the ticket's estimate, and
`[queue] unknown_estimate` when it has none, has no history yet or is blocked.
Priority is folded into the weight, not a key of its own: a short
low-priority ticket can go ahead of a long high-priority one. Two tickets
compare exactly as `est_a × w_b` against `est_b × w_a`. The key that does it
is `est × 2^(8 - priority) × L / class weight`, with `L` the least common
multiple of the positive class weights; estimates are capped at 2^42 - 1 ms
(about 139 years) so it fits a `u128`. A class weight of 0 is an infinite
`est / w`: its tickets go after every other ticket in their band.

**critical_path** is HLFET's upward rank, across every waiting ticket:
the longest remaining critical path first. A ticket's path is its `cp_ms`,
its own estimate plus the longest path of its successors in its plan
(`broker::sched`, S3-sched); a ticket without one counts its own estimate.
Equal paths go to the higher priority, then to the wspt order. The key packs
42 bits of path (capped like estimates), 5 of priority and 81 of the wspt
tie-break (`est × L / class weight`). The tie-break is exact whenever every
class weight is at most 2^19; with larger weights two nearly equal ratios may
tie and fall to arrival, but never swap. A GitHub CI ticket is a one-node
plan, so its path is its estimate: across CI jobs critical_path runs the
longest first.

**What they promise.** On one resource with exact estimates, wspt minimises
Σ w·C, the weighted sum of completion times. On unit-time in-forests (every
node has at most one successor) on identical machines, critical_path is Hu's
algorithm, which minimises the makespan. Beyond those cases both are
heuristics: minimising the makespan of a DAG on several machines is NP-hard,
and critical_path can lose to another order. With two cores, a chain A (1 ms)
-> B (1 ms) and two independent 5 ms jobs, critical_path starts both 5 ms jobs
first and finishes at 7 ms, where 6 ms is possible. Until a workload has
history every estimate is `unknown_estimate`, and wspt orders by priority and
class weight alone.

**The starvation bound.** A ticket `k` whose class has a `[queue.max_wait]`
starts to starve at `t_s = filed + max_wait` and from then on sorts ahead of
every ticket that does not starve (`broker::starvation`). Starving tickets
keep their band, fair-share and objective order among themselves. `k` starts
at the latest at

```
t_s + R_max + Σ D_j   (j in S)
```

- `R_max`: the longest remaining run, at `t_s`, of the leases live at `t_s`;
- `S`: the tickets started ahead of `k` while it starves. All of them starve,
  and `S` includes tickets that start to starve after `k` and sort ahead of
  it;
- `D_j`: their run times.

So the k-th starving ticket waits at most `max_wait` + the sum of `D_j` over
the starving tickets ahead of it + `R_max`. Under `backfill = "easy"` add
the time backfilled leases overrun their bound (`backfill_overrun` events).

This holds with `backfill = "off"` on any resources, and with conservative
backfill when the tickets compete for one resource: there nothing starts
behind a ticket that does not fit. With conservative backfill over several
resources, a ticket that starts to starve after `k` and sorts ahead of it can
also wait for a lease that was backfilled behind `k` before it starved, which
adds up to one more such lease run per ticket. `S` is finite unless the host
is overloaded: if starving tickets that sort ahead of `k` keep arriving, `k`
keeps waiting. `max_wait` puts starving tickets ahead of the rest; it does
not make them first come, first served.

**Tests.** In `src/broker/objective/` (the queue policy's types are
crate-internal), over the real `queue_order` and `decide` through a
list-scheduling simulator:
- wspt's order and simulated schedule against the brute-force Σ w·C optimum,
  n ≤ 7, priorities and class weights included;
- critical_path against the brute-force best list schedule on unit-time
  in-forests, n ≤ 7 on 1 to 3 machines, and a chain-plus-fan DAG whose chain
  head starts first;
- both keys against a cross-multiplication reference;
- never over-committing, and permutation determinism of the order and of
  whole schedules, for both objectives with backfill off and conservative;
- the starvation bound against random streams of short high-priority
  tickets, and a fixed stream that starves its victim until `max_wait`.

`tests/queue_objectives.rs` loads both names through the ledger and checks
the order `broker::ledger::queue_entries` gives filed tickets.
<!-- S3-wspt-cp:end -->

<!-- S3-pack:begin -->
### S3-pack

`[queue] policy = "pack"` ("resources") is Tetris alignment (Grandl et al.,
SIGCOMM 2014). Like wspt and critical_path it takes the place `fifo`'s
priority has in the order key: after starvation, the aged class band and fair
share, and before arrival. So it reorders tickets within a band, never across
one. It uses integers only.

**The key.** A ticket's alignment is

```
A = Σ_d  need_d / cap_d  ×  free_d / cap_d
```

over the dimensions it needs: cpu (millicores), ram (bytes), gpu (devices)
and each pool it names. `cap` is the host's capacity (`[queue] capacity`,
else probed). `free` is what the live leases and use outside the ledger
(legacy `heavy` slot holders) leave of it when the decision is made. `A` is
counted in parts per million: each term is the exact floor of `10^6 × need ×
free / cap²`, so a term is at most 10^6, reached when a ticket needs all of a
dimension and all of it is free. A ticket that does not fit what is free gets
`A = 0`: some `need_d > free_d`, more VRAM than the largest device has, or a
pool the host does not have.

Tickets run in this order:
1. higher priority (priority comes before `A` and is not folded into it);
2. every ticket that fits, ahead of every one that does not;
3. descending `A`;
4. the wspt order (`est / w`);
5. arrival.

Rule 2 keeps "a ticket that does not fit sorts last" true for a ticket that
fits but whose `A` floors to 0, because it needs nothing or only a millionth
of a dimension. The key packs 5 bits of `8 - priority`, 1 bit for "does not
fit", 41 bits of `2^41 - 1 - A` (`A` is capped there, at about 2.2 million
whole dimensions) and 81 bits of the wspt tie-break. That tie-break is the
same as critical_path's: exact while every class weight is at most 2^19.
Every step fits a `u128` at any capacity, up to `u32::MAX` millicores and
`u64::MAX` bytes. Leases that sum past the capacity saturate, and leave
nothing free.

The dot product favours a ticket that is large where the host has room. With
a cpu-heavy lease running, a ram-heavy ticket aligns better than a cpu-heavy
one, and with a ram-heavy lease the opposite holds. On an idle host `free =
cap`, so `A` is the ticket's share of the host, and larger tickets go first.
`A` changes as leases come and go, so every decision recomputes the order,
and the same tickets can sort differently a moment later.

**What it changes, and what it cannot.** Ordering cannot reduce total work.
Every ticket still runs for as long as it runs and holds what it needs, so
the total resource-hours are the same under every policy. pack lowers
stranded capacity-hours (capacity left idle while a ticket that would fit
waits) and the makespan. Total resource-hours drop only through supersede
(S3-supersede: a superseded run never starts), command caching (#143, merged:
a cached node does not run) and right-sized needs (a node that declares what
it uses leaves the rest to others).

`complementary_shapes_shorten_the_makespan_not_the_work` pins an example. The
host has 4 cores and 16 GiB, and a 3-core lease runs for 100 ms. At 1 ms a
cpu-heavy ticket (2 cores, 100 ms) is filed, then a ram-heavy one (1 core,
12 GiB, 150 ms). fifo holds the ram-heavy ticket behind the cpu-heavy one,
which does not fit, so both start at 100 ms and the last ends at 250 ms. pack
starts the ram-heavy ticket at 1 ms beside the lease, and the last ends at
200 ms. Both schedules run 350 ms of work.

**The cost.** pack is a greedy heuristic, and it ignores durations except as
a tie-break. A ticket that does not fit sorts after every ticket that does,
so conservative backfill stops reserving for it: a wide ticket (one that
needs the whole host) waits for as long as smaller tickets keep fitting
beside what runs. `a_wide_ticket_waits_behind_tickets_that_fit_until_max_wait`
pins this case. fifo starts the wide ticket at 100 ms, when the lease ends.
pack lets a stream of twenty one-core tickets pass and starts it at 527 ms,
when the stream is over. Set `[queue.max_wait]` for the classes that file
wide tickets. A starving ticket sorts ahead of every other, conservative
backfill reserves for it again, and the starvation bound of S3-wspt-cp
applies. With `max_wait = 200ms` the wide ticket starts at 227 ms.

The read-only listing (`broker::ledger::queue_entries`, behind `blut queue`)
reads no capacity: it orders with an empty one. Under pack it lists tickets
by priority, then the tickets that need nothing, then wspt and arrival, which
is not the order decisions use. The decision path (`try_admit`) reads the
real capacity, and so does the queue estimate whenever it simulates one.

**Tests.** The unit tests are in `src/broker/objective/pack.rs`, because the
queue policy's types are crate-internal. They run over the real
`queue_order` and `decide`, and S3-wspt-cp's list-scheduling simulator:
- the formula on hand-computed cases;
- complementary shapes in both directions, where with backfill off only the
  better-aligned ticket starts;
- a ticket that does not fit sorts after one that does, also when the one
  that fits has `A = 0`;
- priority before fit and alignment, and equal alignment falling to wspt and
  then arrival;
- every term is the exact floor, checked in 256 bits for any 64-bit amounts;
- no overflow at any capacity;
- keys against a reference order recomputed in `u128`;
- never over-committing, and permutation determinism of the order and of
  whole schedules, with backfill off and conservative;
- the makespan and wide-ticket examples above.

`tests/queue_pack.rs` sets `[queue] capacity`, takes a lease and files
tickets through `broker::ledger::admission`, and checks which ticket
`try_admit` starts under fifo and under pack.
<!-- S3-pack:end -->

<!-- S3-fair:begin -->
### S3-fair

`[queue.fair_share]` shares the host between projects by their recent use.
It is off by default; with it off nothing is read or written and every
ticket's fair-share rank is 0, which is the 0.3 order.

```toml
[queue.fair_share]
enabled = true
half_life = "6h"                    # default
default_weight = 1                  # default
weights = { "github.com/o/r" = 2 }  # any spelling of the repository
cap_permille = 600                  # optional
```

**Accounts.** Use is kept per class and project. The project is the
ticket's `meta.project` through `normalize_project`, so every spelling of
one repository, and every worktree of a repository without a remote, is one
account. A ticket without a project shares the account `""`. Because the
class is part of the account, a project's batch work never pushes back its
own CI tickets: after six hours of batch, its CI tickets rank exactly like a
fresh project's.

**Use.** A lease that held `needs` of the host's `capacity` for `t` ms costs
`dominant_share_permille(needs, capacity) × t`: the largest share it took of
cpu, ram, GPU count or any pool, in permille, rounded up so any use counts. A
nested lease counts only its pools, because its parent's lease holds its cpu,
ram and GPU. A lease with no needs costs nothing.

**History.** When a lease ends, the ledger calls `fair_share::on_release`
under `ledger.lock`. It decays `<admission dir>/fairshare.json` to the
release time, adds the lease's use and writes the file back atomically:

```json
{
  "schema": "blut.fairshare/v1",
  "as_of_ms": 1765400000000,
  "half_life_ms": 21600000,
  "capacity": {"cpu_millis": 32000, "ram_bytes": 66571993088, "gpu": {"count": 1, "min_vram_mib": 24576}, "io": null, "pools": {"heavy": 2}},
  "usage": {"batch": {"github.com/o/r": 1800000000}, "ci": {"local:/home/me/Projects/x/code": 4200000}}
}
```

Values are permille × ms as of `as_of_ms`: 1 800 000 000 is half the host
for an hour. Decay is integer only: `v × 2^(-t/half_life)`, with whole
half-lives as shifts and the rest interpolated between sixteenths of a
half-life (relative error below 3·10⁻⁴). An account that decays to 0 is
dropped, so the file stays small. A missing, unreadable or corrupt file, or
one of another schema, reads as empty, and the next release replaces it.

A release does not carry the fair-share settings, so it decays with the
`half_life` that the process holding the lease last decided with. Every
lease is granted by a decision in the same process, and that decision reads
the history first. A process whose last decision had fair share off records
nothing. After `half_life` changes, each process uses the value it loaded.

**Order.** `fair_share::usage` is the history decayed to now plus what each
live lease has accrued so far: its dominant share × the time since
admission, measured against the capacity the last release recorded. Before
the first release on a host there is no recorded capacity, and live leases
are charged nothing. A ticket's rank is its account's use in its own class
divided by the project's weight, as `use × 2^32 / weight` in a `u128`. A
weight of 2 halves the rank, and the ratio is never reversed. An account with
no use ranks 0 whatever its weight. One with use and weight 0 ranks last. The
rank sits in the order key after starvation and the aged class band and
before the objective, so it reorders tickets within a band but never across
bands. Equal ranks fall through to the objective, then arrival.

So when one project floods the queue, the others take turns with it. In the
flood fixture (one core; 50 tickets from A and 2 each from B and C, filed
together; 60 s each), the admissions start a01, b1, c1, a02, b2, c2. With
weights 1:1:1, 2:1:1 and 1:2:1 the test checks that the k-th ticket of B or
C, with weight w, is among the first ⌈k × W / w⌉ admissions, where W is the
sum of the three weights. Without fair share, B's first ticket is the 51st
admission.

**The cap.** With `cap_permille`, the ledger holds a ticket of project P
with rule `fair.cap` (`HoldKind::Queue`) when all of these are true:

- P's live leases of the ticket's class hold at least `cap_permille` of a
  dimension of the host;
- the ticket needs that dimension;
- an unheld, non-nested ticket of the same class, from a project under the
  cap in that dimension, also waits for it.

The hold reads, for example, `held by fair.cap: 62.5% (limit < 60%) -
project github.com/o/r holds its cap of cpu in class batch while
github.com/o/s waits`. A capped ticket counts as held: it keeps its place and
reserves nothing, so a ticket behind it may start, and the cap never idles
what nobody else waits for. Nested tickets are never capped, so a capped
parent cannot deadlock its own children. The cap is soft: P may pass it by
one admission, since only use already held counts.

**Tests.** `src/broker/fair_share.rs` has these unit tests, because the queue
policy's types are crate-internal:

- decay against a reference table at 0, 1, 2 and 10 half-lives, and against
  `2^(-t/h)` in between;
- a corrupt history falls back to the base order;
- the flood fixture with equal and unequal weights, against the
  weight-proportional bound;
- weights read from `FairUsage`, with the policy unchanged;
- the cap, with the backfill check;
- never over-committing with fair share and a cap on;
- six hours of batch use leave the project's CI rank at 0.

`tests/queue_fair_share.rs` covers the same behaviour through the ledger's
public API: a released lease writes `fairshare.json` under the normalized
project, `queue_entries` and `try_admit` follow it, a corrupt file falls
back to FIFO, `fair.cap` holds only while another project waits, and a capped
ticket reserves nothing.
<!-- S3-fair:end -->

<!-- S3-easy:begin -->
### S3-easy

`[queue] backfill = "easy"`: EASY backfill, with `reserve_depth`
reservations (default 1). Conservative backfill stays the default. Under
easy, a node behind unheld tickets may start now when it does not delay the
tickets ahead that EASY protects, judged by how long each node may run.

**Bounds.** A node's bound is its declared hard timeout (`task.timeout.hard`,
which the executor files as `timeout_ms`), else the p80 of its estimate
(S3-sched), else unknown. `[queue] unknown_estimate` is never a bound. EX
trials declare a hard timeout (the trial contract above), so their timeout,
not their p80, is what bounds them.

**The decision** (`broker::backfill`; `decide` asks it only when the node
fits now and unheld tickets are ahead of it):

1. An availability profile from now on. Each live lease holds its needs
   until `admitted + bound`. A lease with an unknown bound, with no
   admission time (use outside the ledger, such as a legacy `heavy` slot) or
   with its bound already passed holds them for good.
2. The unheld tickets ahead, in queue order:
   - one that can start now (it fits from now for its whole bound, beside
     everything placed before it) is placed from now, since it starts at its
     own next poll;
   - one that cannot is reserved at its shadow time, the earliest time it
     fits for its whole bound, when it starves (`broker::starvation`) or is
     among the first `reserve_depth` that cannot start now. The others are
     not protected;
   - one with no shadow time, because an unknown end is in its way, is held
     for from now on, for good, whatever the depth: conservative backfill
     for that ticket.
3. The node starts when it fits from now for its own bound beside all of
   that. For each reservation at `S`: it ends by `S` (`now + bound ≤ S`), or
   it fits in what is spare at `S`. A node with an unknown bound has only
   the second way.

A hold reads as conservative's: `held by queue.order - behind N
higher-priority node(s)`. With every bound unknown nothing ever ends, every
ticket ahead is placed or held for from now, and easy decides exactly as
conservative does. `blut queue estimate` simulates tickets and leases
without bounds until S3-sim gives them theirs, so its forecast under easy is
the conservative one.

**The weaker guarantee.** Conservative backfill never delays a ticket ahead,
whatever the run times. Easy promises less:

- It keeps only the protected tickets: the starving ones and the first
  `reserve_depth` that cannot start now. A ticket beyond the depth can be
  passed by backfilled nodes until it moves up into the depth.
- A protected ticket starts by its shadow time only if every lease and
  reservation ahead of it ends by its bound. A p80 is passed one run in five
  by design. A hard timeout is passed by the time a node is paused or frozen
  (its timeout does not count that time) and by the time it takes to stop.
  Where an end is unknown, the ticket is held for conservatively instead.
- With exact bounds (every node runs exactly its bound), every protected
  ticket starts when the plan made before any backfill said, and the head of
  the queue starts exactly when it would with backfill off.

So under easy the starvation bound of S3-wspt-cp grows by the time
backfilled leases overrun their bounds.

**`backfill_overrun`.** When a backfilled lease (`LeaseRelease.backfilled`)
is released after holding its needs longer than its bound (its timeout,
else its p80), the release hook writes one record to `events.jsonl`:

```json
{"at_ms": 1765400002500, "event": "backfill_overrun", "job_id": "J", "node_idx": 0,
 "lease_id": "L", "class": "batch", "held_ms": 2500, "bound": "timeout",
 "bound_ms": 2000, "overrun_ms": 500}
```

`held_ms` is wall-clock time from admission to release, pauses included,
because the reservations behind the lease count wall-clock time. A lease
without a bound, or not backfilled, records nothing. Conservative backfill
marks its leases backfilled too, and their overruns are recorded the same
way; they delay nobody, since conservative relies on no bound.

**Tests.** In `src/broker/backfill.rs`, because the queue policy's types are
crate-internal:

- with oracle bounds, a simulation over the real `queue_order` and `decide`:
  every protected ticket starts exactly when the plan made before any
  backfill said, and the head starts exactly as with backfill off. This
  runs under fifo, wspt and critical_path, whose order holds still as time
  passes; under `pack` the order itself moves as leases end;
- never over-committing under easy for fifo, wspt, critical_path and pack,
  with leases that end, overrun or never end;
- with every bound unknown, easy and conservative give the same decision for
  every ticket;
- every starving ticket ahead is protected (checked against
  `starvation::is_starving`), and at most `reserve_depth` others get a
  shadow time;
- table cases: a declared timeout bounds a node, not its p80; a lease ends
  at its timeout; an unknown bound has only the spare path; unknown and
  passed lease ends degrade to conservative; the depth; a starving ticket
  beyond it; `backfill_overrun` only for a backfilled lease past its bound.

`tests/queue_backfill.rs` runs it through the ledger: easy is accepted where
the ledger loads it; a node with a 5 ms timeout starts ahead of a
reservation that one with an hour's timeout (and a 5 ms p80) may not pass;
conservative holds the same node; and the backfilled lease's release writes
`backfill_overrun`.
<!-- S3-easy:end -->

<!-- S3-supersede:begin -->
### S3-supersede

A launch tagged `--supersede KEY [--supersede-ref REF] [--generation N]`
replaces the live work of earlier generations of the same key on the same
ref. It is off by default:

```toml
[queue.supersede]
mode = "enforce"              # off (default) | report | enforce
classes = ["ci"]              # the classes it applies to (default ["ci"])
cancel_running = true         # also cancel running victims (default true)
protect = ["refs/heads/main"] # ref globs never superseded; required for enforce
```

**Victims.** A live job is a victim of a new launch when one of its
tickets, leases or (for a job with neither) its `launch.json` carries a tag
with an equal key, an equal `ref_name` and a smaller generation, it is in one
of `classes`, it is not nested under a lease (a nested launch goes with its
parent), and no `protect` glob (`*` any run, `?` any one character) matches
its `ref_name`. Equal generations (reruns) never supersede each other.
`protect` matches the ref, never the key. The ref is compared even though
`supersede_key` puts it in the key: GitHub's `run_number` grows per workflow
across all branches, so a caller-made key without the ref would otherwise
let a push to one branch cancel another. Finished jobs and entries of an
earlier boot are never victims. The engine never reads `GITHUB_*`, and EX
trials never carry a tag.

**When.** At launch, with the ledger active (`broker.toml` present), before
anything is written for the new job:

1. `broker::supersede::mark` runs under `ledger.lock`. `report` writes one
   `supersede` event per victim to `events.jsonl` and nothing else.
   `enforce` also writes `superseded/<job>.json` under the admission state
   directory for each victim it cancels, and returns them. With
   `cancel_running = false` a running victim (one holding a lease, or a job
   that runs between nodes) is only reported (`cancelled: false`).
2. `broker::supersede::cancel_victims` runs on a thread of its own after the
   lock is released. For each victim it records
   `cancel_origin.json = {origin: "supersede", by_job}`, then calls
   `jobs::cancel_job`, which SIGTERMs the driver and stops the systemd units,
   cgroup leaves and Slurm jobs its stages left behind, including those of a
   driver that was SIGKILLed. blut-gha reads the origin and never re-tickets
   the job. The launch waits for this cancel before it ends (at most 60 s a
   victim), so a launch whose own job ends first still finishes it.
3. Each poll of a waiting ticket calls `broker::supersede::check`: a ticket
   whose job has a marker is withdrawn, and its node is refused with
   `host ledger: superseded: ...`. A waiting victim therefore never starts,
   even if its driver outlives the cancel.

The event: `{at_ms, event: "supersede", mode, job_id, by_job, key, ref_name,
generation, by_generation, running, cancelled}`. Markers older than 7 days
are removed by the next `mark`. `broker::supersede::victims` is the same
selection as a pure function over `QueueEntry`s (none when `mode = "off"`),
for blut-gha's poller and the simulator.

Failures are logged and never refuse the new launch.
<!-- S3-supersede:end -->

<!-- S3-after:begin -->
### S3-after

`--after JOB` (repeatable) starts a launch only after the named jobs have
finished, for example a downstream repository's local CI after an upstream
repository's job. The ids are job directory names (`blut jobs`), matched
exactly. Each poll of the ticket reads every named job's state from the jobs
directory (`broker::after::holds`):

| The job is | The ticket |
|---|---|
| running, queued or paused, or has no `state` file yet | held: rule `after:<job>`, kind `dependency` |
| done | not held by it |
| failed or cancelled | refused: `dependency <job> failed` (`... failed (cancelled)`), and `events.jsonl` gets an `after_failed` record `{dependency, state}` |
| missing (or not a plain directory name) | refused: `--after <job>: no such job` |

A live job whose recorded driver is gone (a crash or `kill -9`; without a
driver record, a trainer pid that is gone) counts as failed, as in `blut
jobs`. A dependency hold is external, like an ambient rule or a pause: the
ticket keeps its place in the queue and reserves nothing, so a later ticket
that fits starts. It is admitted at the first poll after the last named job
is done. A refusal withdraws the ticket, and the launch fails with the
message; a job launched `--after` a refused one is then refused in turn.

A launch is also refused when the live jobs reachable through `--after`
(each job's `launch.json`, plus the launch itself) wait for each other in a
cycle: `--after: dependency cycle A -> B -> A`. A cycle through a finished
job is no deadlock and is not refused. Since ids are created at launch and an
unknown id is refused, a cycle needs a hand-edited or reused job directory;
the check keeps such a queue from waiting forever.

`--after` acts only through the host ledger, so a launch without a
`broker.toml` ignores it. EX trials never use it (the trial contract). A
critical path across `--after` edges (dependents-aware `cp_ms`) is deferred.

**Tests.** `src/broker/after.rs` maps each state to a hold, no hold or a
refusal, refuses unknown and unsafe ids, and refuses cycles (with and without
the launch's own id, and a self-dependency) but not chains, diamonds or a
cycle through a finished job. `tests/queue_after.rs` goes through the ledger:
B `--after` A is held while A runs, admitted at the next poll after A is done,
and refused (with one `after_failed` record) when A failed or was cancelled;
a dependency hold keeps its place and reserves nothing; the cycle A -> B -> A
and an unknown id are refused. Its launch case runs `plan run --after` after a
finished job, and is refused after an unknown and a failed one, with one
`after_failed` record.

The record does not name the refused job: the ledger polls on a blocking
thread, outside the job's task scope, and `holds` receives only the ticket's
metadata. Naming it needs the ticket id passed to `holds` (a foundation
follow-up).
<!-- S3-after:end -->

<!-- S3-hybrid:begin -->
### S3-hybrid

`[queue] policy = "hybrid"` orders tickets by a weighted score over the
other objectives' measures, with the weights of `[queue.hybrid]`:

```toml
[queue.hybrid]   # each a whole number, default 1
time = 1         # shortest est/w first, as wspt
dependency = 1   # longest remaining path first, as critical_path
pack = 1         # best Tetris alignment first, as pack
age = 1          # longest wait first
fair = 1         # least fair-share use first
```

Like the other objectives it takes the place of `fifo`'s priority in the
order key: after starvation, the aged class band and fair share, and before
arrival. It uses integers only.

**The score.** `S = Σ w_i × term_i`. Each term is a whole number from 0 to
10^6 (one), measured against the tickets waiting with it:

| Term | Value | Where the measure comes from |
|---|---|---|
| time | `min(est/w) / (est/w)` | wspt's exact ratio; `w` is the class weight × 2^(priority+8). A class that weighs 0 scores 0. |
| dependency | `cp / max cp` | critical_path's path: `cp_ms`, else the ticket's own estimate |
| pack | `A / max A` | pack's alignment against the free capacity; 0 for a ticket that does not fit |
| age | `min(1, waited / max_wait)` | `[queue.max_wait]` of the ticket's class; without one, the longest wait among the waiting tickets |
| fair | `1 − rank / max rank` | the fair-share rank (decayed use in the class per weight, from `FairUsage`) |

Each ratio is the exact floor of `10^6 × n / d`, computed by long
multiplication in `u128`, so any estimate, path, alignment or rank works.
With weights up to `u32::MAX`, `S` stays below 2^55.

A higher score runs first. Equal scores go to the higher priority, then to
arrival and id. With every weight 0 the score is 0 for everyone, so the
order is `fifo`'s, priority included. The brief named only arrival as the
tie-break. Priority comes before arrival so that zero weights give exactly
`fifo`'s order on any set, which the brief also asks for.

**What the differential test can promise.** wspt compares its ratios exactly
in `u128`, while hybrid's terms are quantized to millionths. critical_path
and pack also carry a priority and a wspt tie-break that a single term does
not. So a weight vector with one term at 1 (and the rest at 0) orders like
wspt, critical_path or pack only on sets where every ticket has priority 0
and the term's measures are pairwise separated by more than one part in 10^6
of their maximum. For dependency and pack the measures are `cp` and `A`. For
time the separated measure is `w/est`, the reciprocal of wspt's ratio,
because the term is `min(est/w) / (est/w)`: separation of `est/w` itself is
not enough, since a ticket with a far smaller ratio pushes every other time
term towards 0. The generator draws only such sets.

`nearly_equal_ratios_are_outside_the_differential` pins a counter-example.
Beside a 1 ms ticket, two priority-0 tickets of 3,000,001 ms and 3,000,000 ms
both get a time term of 0, so hybrid starts them by arrival, while wspt starts
the shorter one first. The test asserts nothing about the two orders.

**Two terms overlap other layers.**
- fair: fair share already sorts the whole order by the same rank, ahead of
  the objective, whenever `[queue.fair_share] enabled = true`. Tickets that
  reach the objective with different fair terms have already been ordered by
  fair share, so the fair term changes nothing then. With fair share off
  every rank is 0, so the term is one for everyone. The term matters only if
  a later change lets the objective see fair use without the fair-share
  layer.
- age: a ticket past its class's `max_wait` is starving and sorts ahead of
  everything else anyway. Below that, the age term moves older tickets up
  smoothly, before the class band's `age_step` would.

**Cost.** Each term reads the whole waiting set, so one key costs `O(n)` and
one queue order `O(n²)`, with `n` the tickets waiting on the host. Terms
whose weight is 0 are not computed.

**The read-only listing** (`broker::ledger::queue_entries`, behind
`blut queue`) orders with an empty capacity, as described for pack. With a
pack weight above 0 it can therefore list tickets in an order the decisions
do not use. The decision path (`try_admit`) reads the real capacity.

**Tests.** The unit tests are in `src/broker/objective/hybrid.rs`, over the
real `queue_order` and `decide`:
- each term on a hand-computed case, age capped at `max_wait`, the fair term
  from `FairUsage`, a class that weighs 0, and equal scores falling to
  priority and then arrival;
- the differential: over 200 random separated sets each, unit time, dependency
  and pack weights give wspt's, critical_path's and pack's order; all-zero
  weights give fifo's order on any random set (priorities, classes, ageing
  and fair share on or off);
- the counter-example above;
- `fraction` is the exact floor, checked in 256 bits for any `u128`;
- no term leaves `0..=10^6` and no score overflows, with weights up to
  `u32::MAX` and capacities, estimates and use up to their type's maximum;
- never over-committing, and permutation determinism of the order and of
  whole schedules, with backfill off and conservative.

`tests/queue_hybrid.rs` files tickets through `broker::ledger::admission`
and checks which ticket `try_admit` starts under zero weights (fifo, with
priority), each single term, and two competing terms.
<!-- S3-hybrid:end -->

<!-- S3-sim:begin -->
### S3-sim

A trace-replay simulator, the acceptance harness for every objective. Both
commands are hidden and read-only.

**Traces.** `blut queue trace export [--since T] [--until T] [--capacity
SPEC] [--out FILE]` writes `blut.trace/v1` (`blut_types::trace`): a header
(host, capacity, `capacity_profile` steps, window, the `[queue]` table as
JSON, and a `history_seed` of the `durations.jsonl` samples that ended before
the window), then one job per line sorted by `(submit_ms, job_id)`. A job
carries its class, ticket metadata, repository, failure policy and nodes; a
node its workload, needs, predecessors, duration (from admission, else
begin, to end, less paused time), timeout, outcome, and the recorded
admission, wait and paused time. A job arrives at its first `file` record in
`events.jsonl`, else its first `stage_begin`, else the time its id encodes;
the `file` record's class and metadata win over `launch.json`. The ledger
now writes `file` and `withdraw` records
(`broker::trace::RECORD_FILE_EVENTS`). A trace does not yet record a node's
timeout: the plan and the ledger's records do not carry it.

**Replay.** `blut queue simulate --trace FILE [--policy P | --compare P,Q,...
| --config broker.toml] [--estimates causal|oracle|none] [--poll-ms MS]
[--json] [--out FILE] [--schedule FILE]` replays the trace under the trace's
`[queue]` table, another objective, or a broker.toml's table
(`broker::sim`). Events are arrivals (root nodes file), ends (the lease is
released through `fair_share::on_release` and `backfill::on_release`, then
successors file), capacity steps, ageing steps and
starvation bounds, and poll ticks when `--poll-ms` is set. At each event the
waiting tickets go to the real `queue_policy::decide` in `queue_order`, with
an `OrderCtx` built from the simulated leases, tickets and fair-share usage,
until a pass admits nothing. A ticket whose needs do not fit what the leases
leave free is skipped without asking: `decide` holds every such ticket.
Durations come from the record; a cache hit costs nothing and files no
ticket. A failure stops a fail-fast job (tickets withdrawn, running nodes
cancelled) or only the failed node's dependants under keep-going.
`supersede::victims` runs on each arrival. `--after` holds a ticket until the
named jobs end and refuses it when one failed; a job missing from the trace
counts as ended. Estimates are frozen per job at its arrival, as the
executor freezes them: `causal` asks `history::estimate_from` over the seed
and the samples of nodes the replay has ended by then, `oracle` gives the
recorded duration, `none` nothing.

**Report** (`blut.queue-sim/v1`, one run per policy): wait p50, p95, max and
mean per class and per project; flow time and makespan; resource-hours,
utilisation, utilisation during backlog (an unheld ticket waiting) and
stranded capacity-hours per dimension (cpu, ram, gpu, each pool); superseded
jobs with the run time saved and wasted; backfill admissions and
`backfill_overrun` records; Jain's index over the projects' mean slowdowns
(flow over the job's critical path of recorded durations); each class's
longest wait against `[queue.max_wait]`; the admission error against the
record, when the trace has one; the simulator's counts (events, passes,
`decide` calls, causal reads and reads of samples from after the decision);
and a sha256 digest of every node's filing, admission, end and outcome.
`--schedule` writes the per-node schedule as JSON lines.

**Cost.** Each `decide` scans the waiting set, so a replay costs about
events × W × log W. At a sustained load the host drains, the counted cost
(events plus `decide` calls) stays within 2·N·log2 N
(`tests/queue_sim_core.rs`, N = 1,000). Under a backlog that keeps growing,
every ticket that fits what is free but waits behind the queue is asked
again at each event, so `decide` calls grow with the backlog.

**Tests.** `src/broker/sim.rs` covers FIFO on free slots, DAG filing, cache
hits, fail-fast against keep-going, refusal and a capacity step, class
order, causal and oracle estimates, `wspt`, `--after`, enforced supersede,
EASY backfill with an overrun from the release hook, the figures and the
digest. `src/broker/trace.rs` exports a recorded job and a window.
`tests/queue_sim_core.rs` (support: `tests/support/trace_synth.rs`, seeded
splitmix64) checks that the six fixtures in `tests/fixtures/queue_sim`
(`ci13-burst`, `dag-heavy`, `mixed-shape` with a batch trial set of long CPU
nodes with hard timeouts, `flood`, `supersede-pushes` on two branches,
`adversarial-starve`) are what the generator makes, and replay under fifo to
the digests in `goldens.json` across three permutations of their lines and
nodes and on a second run (`BLUT_UPDATE_QUEUE_SIM=1` rewrites both); that a
trace whose admissions an independent FIFO model fixed replays to them
exactly; that causal mode reads no sample from after a decision; the cost
bound; `--json`, `--compare`, `--config` and `--schedule`; and `queue trace
export` over `tests/fixtures/queue`. The host check `cargo test --release
--test queue_sim_core -- --ignored sim_10k` replays 10,000 nodes.

**Owed (host verification).** After a week of S4(a) CI, export a real trace
and replay it under the live policy; proposed target: median admission error
at most one poll interval plus 5% of the node's duration.
<!-- S3-sim:end -->

<!-- S3-gates:begin -->
### S3-gates

Per-policy acceptance gates, `tests/queue_policy_sim.rs`: each policy against
fifo on the committed fixtures of S3-sim, replayed through `blut queue
simulate` (debug, in process, every state directory in a temp dir). Each
gate prints what it measured (`--nocapture`), and every report it reads is
pinned by the sha256 of its JSON in `tests/fixtures/queue_sim/goldens/`
(`BLUT_UPDATE_QUEUE_SIM=1` rewrites them). A missed target stays as stated:
`missed_targets` (ignored) asserts it exactly and fails, listing each miss.

**Measured** at e88cc91e with `cargo test --test queue_policy_sim --
--nocapture` (toolchain 1.100.1, debug). Times are ms; estimates are named
per row.

| Gate | Fixture, estimates | Target | Measured | |
|---|---|---|---|---|
| wspt | ci13-burst, oracle | mean flow ≤ 0.8 × fifo | 1,855,928 vs 2,382,785 (0.779) | met |
| wspt | ci13-burst, causal | mean flow ≤ 0.8 × fifo | 2,437,714 vs 2,382,785 (1.023) | **missed** |
| critical_path | dag-heavy, causal / oracle | makespan ≤ 1.25 × LB | 10,452,000 / 10,243,000; LB 9,411,625 (1.111 / 1.088) | met |
| critical_path | dag-heavy, causal / oracle | makespan ≤ 0.9 × fifo | 0.996 / 0.976 × fifo's 10,498,000 | **missed** |
| pack | mixed-shape, causal (oracle) | gpu backlog utilisation ≥ fifo + 0.05 | 0.8378 (0.8323) vs 0.7026 | met |
| pack | mixed-shape, causal (oracle) | gpu stranded hours ≤ 0.8 × fifo | 0.329 vs 0.719 | met |
| pack | mixed-shape, causal (oracle) | makespan ≤ fifo | 8,790,000 vs 10,195,000 | met |
| easy | mixed-shape, oracle, fifo / wspt | mean wait ≤ conservative | 947,080 vs 1,712,670 / 571,977 vs 658,205 | met |
| easy | mixed-shape, oracle | no backfill overrun | 0 of 70 (fifo), 0 of 39 (wspt) | met |
| easy | reservation trace, oracle | reserved ticket on time; a hard timeout past it waits | starts at its shadow time (+3,600,000); the 90-min-timeout node waits for it | met |
| fair | flood, ageing off | small p95 ≤ 1.5 × no-flood | 0 vs 0 (fifo without fair share: 3,240,000 / 3,180,000) | met |
| fair | flood, default ageing (300 s) | small p95 ≤ 1.5 × no-flood | 600,000 vs 0 for both | **missed** |
| fair | contended flood, either ageing | share within ±10% of weight | 0.4962 / 0.2474 / 0.2564 for weights 2 / 1 / 1 | met |
| supersede | supersede-pushes, causal | wasted ≤ running when the newer generation arrived | 1,922,000 ≤ 1,922,000 (waiting-only: 0) | met |
| supersede | supersede-pushes, shared key | nothing on the other branch superseded | same schedule digest as per-ref keys; 17 stopped, each by its own ref | met |
| hybrid | mixed-shape, causal | beats fifo on ≥ 3 of 4 | 4 of 4: mean flow 2,360,181 vs 3,768,727; makespan 9,024,000 vs 10,195,000; gpu stranded hours 0.394 vs 0.719; 1 − Jain 0.455 vs 0.582 | met |
| hybrid | mixed-shape, causal | none worse than the worst single + 5% | every metric at or below the worst single policy's | met |
| all | adversarial-starve | starving wait ≤ starvation bound | each starving node starts exactly at its bound (waits 1,823,000 to 1,979,000; 6 of the 10 runs have one) | met |
| all | every fixture | digest stable across permutations | 2 permutations × 5 policies × 6 fixtures | met |
| all | ci13-burst, away profile | idle-with-work ≤ 5% | 0.0000 under every policy | met |

**What each gate measures.**

- critical_path: LB = max over jobs of (submit − first submit + longest chain
  of recorded durations, cache hits free), and max over dimensions of Σ work
  / capacity. Also guarded: makespan ≤ fifo's.
- pack: the binding dimension is the one with the largest Σ work / capacity
  (on mixed-shape the GPU).
- easy: `[queue] backfill = "easy"` against `"conservative"`. The
  reservation trace is built in the test: a 12-core lease of 60 min, a
  16-core ticket behind it (reserved at +60 min), a 30-min node that ends
  before the reservation (backfilled), a 10-min node with a 90-min hard
  timeout and a 50-min node (both held until after the reserved ticket).
- fair: `fair_share = {enabled = true, weights = {"big/flood" = 2, "small/a"
  = 1, "small/b" = 1}}`. The no-flood value replays flood without
  `big/flood`'s jobs. The share is each project's cpu share while every
  project still has a ticket waiting, on a contended flood built in the
  test (each small project files 75 jobs at T0 beside the flood).
- supersede: a job is stopped by supersede when a node of it is withdrawn or
  cancelled. Its stopper must be a newer generation with the same key and
  the same ref, which arrived after the stopped nodes filed (and exactly at
  the cancellation, when a node was cancelled). None of its nodes may start
  after that. The work running then bounds the report's `wasted_ms`. The
  shared-key variant gives both branches one key, as a caller-made key
  would, so only the ref check keeps them apart.
- hybrid: the four metrics are mean flow, makespan, stranded hours of the
  binding dimension and 1 − Jain's index. The single policies are fifo,
  wspt, critical_path and pack.
- starvation: for each node waiting past its class's `max_wait`, the bound
  of S3-wspt-cp, `max_wait + R_max + Σ D_j`, taken from the schedule. It
  runs under the trace's own table (conservative, ageing on) and under easy
  with `reserve_depth = 0`, ageing off and oracle estimates (no overrun),
  where only the starving reservation protects the wide ticket.
- away: ci13-burst with `capacity_profile` present (half the cpu and RAM)
  until T0 + 2 min, then away (the whole host). Idle-with-work is S6's U2
  in the simulator: the share of the away window (from 60 s after the flip
  to the last end) in which cpu is under 80% busy while a ticket waits and
  every pool it needs has a free slot.

**Missed targets** (`cargo test --test queue_policy_sim -- --ignored
missed_targets --nocapture`):

- wspt with causal estimates. Causal estimates are one per repository and
  workload, so on ci13-burst all thirteen pipelines get the same build
  estimate, and wspt has nothing to order them by. With oracle estimates
  the target is met (0.779).
- critical_path at 0.9 × fifo on dag-heavy. fifo's makespan is already
  1.115 × LB, and LB is dominated by Σ work / capacity. 0.9 × fifo is
  1.004 × LB, which no list schedule of this fixture reaches.
- fair with the default ageing. After two ageing steps (10 min) the flood's
  tickets rank in a higher band than a small project's fresh ticket, and the
  band sorts before fair share (`order_key`), so small tickets wait for the
  aged flood: p95 600,000 against 0 without the flood. With ageing off they
  wait 0. The no-flood value is 0 either way, so the 1.5 × target admits no
  wait at all.

**Planted regressions** (applied by hand, measured, reverted; each gate fails
on its own target):

| Plant | Fails |
|---|---|
| wspt key reversed (`u128::MAX - key`) | wspt: mean flow 2,406,071 > 0.8 × 2,382,785 |
| backfill drops the starving reservation (`if !within`) | starvation: job-00000 waits 3,791,000 > its bound 1,979,000 (fifo, easy depth 0) |
| supersede ignores `ref_name` | supersede (shared key): job-00001 on `topic` stopped by no push on its own ref |
| backfill always admits | easy: the reserved ticket starts at +5,520,000, not +3,600,000 |
| fair-share rank always 0 | fair: small/a p95 3,240,000 > 1.5 × 0 |
| the simulator ignores capacity steps after the first | away: idle-with-work 0.9871 |
| pack alignment reversed | pack: backlog utilisation 0.5814 < 0.7026 + 0.05 |
| hybrid score reversed | hybrid: beats fifo on 1 of 4 |
| critical_path order reversed | critical_path: makespan 10,861,000 / 11,128,000 > fifo's (the guard). It stays within 1.25 × LB (1.154 / 1.182), so the LB target alone cannot catch it on this fixture |

**CI.** The gates run under `cargo test --workspace` on ubuntu-latest and
Windows. They are portable: no shims, temp dirs from `tempfile`.
<!-- S3-gates:end -->

<!-- S4-env:begin -->
### S4-env: a command's environment and output

Hidden `blut run` options. `--env-pass`, `--env-pass-prefix`, `--label` and
`--log-max-bytes` belong to the single-command form (`blut run -- PROGRAM
...`); with a DAG file they exit 2, since the file sets them per node.
`--attach` works with both forms, and since 0.4 is the default.

| Option | Effect |
|---|---|
| `--env-pass NAME` (repeatable) | Pass `NAME` from the launching environment |
| `--env-pass-prefix PREFIX` (repeatable) | Pass every variable whose name starts with `PREFIX` |
| `--label LABEL` | The node's `label`, shown in graphs and queue views |
| `--log-max-bytes N` | Cap each of `stdout.log` and `stderr.log` at N bytes (`4096`, `16M`) |
| `--attach` | Copy the commands' stdout and stderr to the caller as they arrive (the default since 0.4; with `--json`, both go to stderr) |

**The environment is an allowlist.** A command starts with `PATH`, `HOME`,
`USER`, `LANG` and `TMPDIR` from the launching process, then the passed
names, then what the engine sets. A prefix is expanded at launch, against the
launching environment, into the names it matches. Those names are stored in
the node's `env_pass` (sorted, after the names given with `--env-pass`).
Only names reach `plan.json` and `planspec.json`. `blut plan resume` reads
the values again from its own environment.

**The deny-list holds on top**, shared with cookbook manifests
(`secret_names::is_secret_env_name`):

- names ending in `_TOKEN`, `_KEY`, `_SECRET`, `_PAT` or `_DSN`, or holding
  `PASSWORD`;
- `GITHUB_TOKEN`, `GH_TOKEN`, `SSH_AUTH_SOCK`, `ACTIONS_RUNTIME_*` and
  `ACTIONS_ID_TOKEN_*`;
- every `BLUT_*` name: the engine's own (`BLUT_RUN_UID`, `BLUT_JOB_ID`,
  `BLUT_RUN_DIR`, `BLUT_OUT_DIR`, `BLUT_SMOKE`, `BLUT_SEED`, `BLUT_TRIAL*`,
  `BLUT_PARENT_*`) and the CI bridge's credentials (`BLUT_GHA_*`);
- any variable whose value holds a URL with a password
  (`scheme://user:pass@host`).

`--env-pass` naming one of them exits 2 and prints the name, never the value.
A prefix skips them, so `--env-pass-prefix BLUT_` adds nothing and
`--env-pass-prefix CARGO_` leaves `CARGO_REGISTRY_TOKEN` behind.

A variable exported empty passes set and empty. `RUSTC_WRAPPER= blut run
--env-pass RUSTC_WRAPPER -- cargo build` overrides a `rustc-wrapper` in
`~/.cargo/config.toml`, as WMD's and LamQuant's CI runners rely on. A named
variable that is unset is left unset.

**The visibility boundary is the uid.** Under the `systemd` backend each
variable reaches the unit as `--setenv=NAME`: `systemd-run` (250 or later)
reads the value from its own environment, so no value is on a command line,
where every user could read it. Once in the unit a value is the unit's
`Environment=`:

- the same uid can read it with `systemctl --user show <unit> -p
  Environment`;
- it is stored in `/run/user/<uid>/systemd/transient/<unit>.service`.

Other users see neither. Any process of the same user does, which is why
credentials never pass, whatever the allowlist names.

**Output.** Both of a command's streams are piped and pumped:

- `stdout.log` and `stderr.log` get the bytes unchanged, a partial last line
  and every `\r` included.
- Each complete line goes once to the stage's `MetricSink::feed_line`, which
  the experiments track's tracker fills. A line ends at `\n`, `\r\n` or a lone
  `\r`, so a tqdm bar (which redraws itself with `\r`, on stderr by default)
  arrives while it runs. A lone `\r` with nothing before it ends no line. The
  partial last line never arrives, nor does a line over 1 MiB.
- systemd's `Memory peak:` and `Finished with result:` lines are still read
  from stderr.
- `blut run` copies both streams to the caller's own, byte for byte
  (`--attach`, the default since 0.4). With `--json` both go to the caller's
  stderr, so its stdout holds only the run result. stdin stays closed, the
  logs are still written, and a caller that stops reading stops the copy,
  not the command. `blut logs JOB` prints the logs again (`--stage`,
  `--follow`).
- `--log-max-bytes N` (the node's `log_max_bytes`, left out of the JSON when
  absent, never 0) keeps the first N bytes of each log. When more arrives the
  log gets one `[blut: log truncated at N bytes]` line, after a newline of
  its own when byte N ended no line, and stops growing. The command runs on,
  and `--attach` still copies everything. The heavy shims pass `16M`.

**`usage.json`.** Once the command has exited, whatever its code, its log
directory (`<job>/logs/<node>-<stage>/attempt-<n>/`) gets
`{"peak_ram_bytes", "oom_kills", "exit_code", "wall_ms"}`. The first two
come from the containment backend: `null` when it cannot tell (bare, rlimit
and Windows). The systemd backend reports `oom_kills` 1 when the unit's
result was `oom-kill`, and 0 otherwise. A cancelled command gets none. A
failure to write the file is logged and changes nothing else.

**Exit codes** of the single-command form: 0; the command's own code when it
fails; 2 for a usage error or a refused name; 75 when the node is not
admitted within `--wait`; 130 when cancelled.
<!-- S4-env:end -->

<!-- S4-nest:begin -->
### S4-nest

A blut launch started by a node's command runs nested under that node's
lease (`broker::nested`). The usual case is a `heavy` shim call inside a CI
job: the job's lease holds the cpu and ram, and the build inside it asks only
for a pool slot.

**The marker.** While a node holds a live ledger lease, every command it
starts gets three variables, set after the spec's own `env` and before
`CUDA_VISIBLE_DEVICES`:

| Variable | Value |
|---|---|
| `BLUT_PARENT_LEASE` | The absolute path of the node's lease file, `<admission dir>/leases/<lease id>.json` |
| `BLUT_PARENT_JOB` | The node's job id |
| `BLUT_PARENT_NODE` | The node's index |

A node without a live lease (no `broker.toml`, or admitted by another layer)
gets none of them from blut.

**The check.** A launch that finds `BLUT_PARENT_LEASE` checks it once per
process, before anything is filed:

1. the path is absolute and names a `*.json` file directly in this host's
   `leases/` directory (`BLUT_ADMISSION_DIR`, resolved through symlinks);
2. the file parses as a ledger lease whose id is its file name;
3. it is the lease of node `BLUT_PARENT_NODE` of job `BLUT_PARENT_JOB`;
4. it was recorded in this boot;
5. it is alive as the ledger counts it: its `.lock` is held, or a systemd
   unit recorded for its node still runs (a driver killed with SIGKILL).

A marker that fails a check is stale or forged. The launch prints one line on
stderr and is admitted as a top-level launch, with its own class and needs:

```
warning: BLUT_PARENT_LEASE=/home/u/.local/state/blut/admission/leases/<id>.json: the lease is dead: its lock is free and no unit of its node runs; this launch is admitted as a top-level launch, not nested under it
```

The other reasons are `the lease has ended (its file is gone)`, `the lease is
from an earlier boot (<boot id>)`, `the lease is node N of job J, not
BLUT_PARENT_NODE=… of BLUT_PARENT_JOB=…`, `not a lease file of this host's
ledger (<dir>)`, `not an absolute path`, `the file's lease id does not match
its name` and `not a ledger lease`. A test suite run inside a node sees its
node's marker; under its own `BLUT_ADMISSION_DIR` the marker is not that
ledger's, so its launches are top-level and say so once each. EX trials
(`LaunchOptions::top_level`) never look.

**What a nested launch gets** (`LaunchOptions::resolve_sched`):

- the parent's class, and the slice `[queue.slices]` maps it to;
- its `--needs` and `--pool` reduced to their pools, and no
  `[queue.default_needs]`;
- `parent` (`LeaseParentRef`: lease id, job, node) on every ticket and lease
  file, and on its `QueueEntry` (`broker::ledger::queue_entries`);
- `--freezable` is refused (exit 2).

The ledger counts a nested entry's pools only, even when its stage declares
its own cpu or ram (SCH-FND-2), so nothing is counted twice: the ledger's
leases and the running nodes of `blut queue status` add up to the parent's
needs plus the child's pool slots, and a nested lease adds nothing to the
presence envelope (a nested ticket is never presence-held either). Pools are
counted as usual, legacy slot files flocked outside the ledger included, so a
nested launch waits for a `heavy` slot like any other.

**The boundary.** The nested launch's units are siblings of the parent's in
the same slice, not units inside the parent's cgroup. Only the nested blut
process itself runs in the parent's unit. The parent's `CPUQuota` and
`MemoryMax` do not cover the child's units; the slice's do.

**Cascades.** `children_of(job)` lists the jobs with a live ticket or lease of
this boot whose parent is a node of `job`, in the order they were filed.

- `blut cancel` of the parent first cancels each child, after writing
  `{"origin": "cascade", "parent_job": "<parent>"}` to the child's
  `cancel_origin.json`; a child's own children go the same way. A child whose
  driver was SIGKILLed but whose unit still runs is a child too, and its unit
  is stopped.
- `blut pause JOB` (and the TUI's pause, `pause::pause_job`) pauses each
  child as well, one level down, with pause origin
  `{"kind": "cascade", "parent_job": "<parent>"}`; a child's node that is
  paused already keeps its own record. `blut resume JOB` resumes only the
  cascade-paused nodes of each child, so a child its own user paused stays
  paused. Neither cascades with `--node`. The CLI prints each child's report
  and warns on a child's error (SCH-FND-3, `tests/sched_fnd3.rs`).
- S2c-tick-freeze reads `children_of` to never freeze a job with children,
  and FND refuses `--freezable` under a parent lease.

Tests: `tests/nested_admission.rs` (a real nested `blut run` under a parent
holding the whole capacity, stale markers, the presence envelope, legacy slot
files, and the cascades through a `systemctl` shim) and the unit tests of
`broker::nested`.
<!-- S4-nest:end -->

<!-- S4-gha-core:begin -->
### S4-gha-core
<!-- S4-gha-core:end -->

<!-- S4-gha-live:begin -->
### S4-gha-live

`mode = "live"` in `~/.config/blut/gha.toml` makes blut-gha act on
reconcile's decisions for that repository (`crates/blut-gha/README.md` has
the details; `contrib/gha.toml.example` and
`contrib/systemd/blut-gha-poll.{service,timer}` are the files to install).

**Tickets.** A FileTicket is a transient driver in ci.slice, started from an
empty environment:

```
systemd-run --user --collect --slice=ci.slice --unit=<id> -- blut run --class ci \
  --pool <pool> --wait 23h --project github.com/<o>/<r> \
  --supersede github.com/<o>/<r>:<workflow>@refs/heads/<branch> \
  --supersede-ref refs/heads/<branch> --generation <run_number> <state>/tickets/<id>.toml
```

`run_number` grows per workflow across branches, so the key carries the ref
and supersede compares equal refs only (S3-supersede). The ticket file
(mode 0600, no secrets) holds one `effect = "at_most_once"` node running
`blut-gha runner`, with the repository's `needs`, `env`, the label
`gha <o/r> <workflow>/<job>` (`--label` is refused with a DAG file) and
`env_pass = ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"]`. The ticket id is
the PlanSpec's name, which is how blut-gha finds the job directory again.

**Admission to runner.** The admitted node takes a slot lock, writes
`$XDG_RUNTIME_DIR/blut-gha/<id>/admitted.json` and starts
`blut-gha-poll.service`. That tick (it skips the interval for a waiting
marker) mints the jitconfig with an `administration:write` token and writes
it mode 0600 beside the marker; the runner deletes it before `run.sh` starts.
No config within 90 s exits 75 and releases the lease.

**Reading a job's end** (`cancel_origin.json`, FND): origin `user` (and
`cascade`) is never re-ticketed and, with `on_blut_cancel = "cancel-run"`,
cancels the run once; origin `supersede` is never re-ticketed and, with
`on_supersede = "cancel-run"` (the default), cancels the older run once. No
record (SIGTERM from a logout or shutdown, a reboot, a crash, an OOM kill), a
live job directory from an earlier boot, or a driver whose process is gone is
re-ticketed and never cancels anything. A job that leaves GitHub's queue makes
reconcile withdraw the newest waiting ticket with `blut cancel`.

**Reaper.** Every 10 minutes, or after a ticket whose runner ran ends,
blut-gha lists the repository's runners (admin token) and deletes offline,
idle ones named `<runner_prefix>-<number>` that no live ticket holds.

Ported from supervise.sh and host-runner.sh: exit codes (75 temporary, 78
configuration), deregistration by name (409 on generate-jitconfig deletes the
same-name registration and retries once), the bounded lifetime
(`max_job_secs`, SIGTERM then SIGKILL, exit 124) and the fast-failure
throttle (5 runners failing within 60 s of admission hold filing 10 minutes).

Tests: `crates/blut-gha/tests/live_actions.rs` (the built binary against a
loopback GitHub, recording shims, a real `blut-gha runner`, SIGTERM then
restart, credential hygiene) and the unit tests of `ticket.rs`, `runner.rs`
and `main.rs`.
<!-- S4-gha-live:end -->

<!-- S5-retention:begin -->
### S5-retention

Once H2 puts the shims on the queue, every `heavy` and `oneoff` call is a job
with its logs under `~/.local/share/lamu/train-jobs`, on `/`. S4-env's
`--log-max-bytes` caps each log; `blut queue prune-jobs [--dry-run] [--json]`
(hidden) removes old directories. It removes a job directory only when all of
these hold:

- `launch.json` records `retain_secs`. Only `--retain DUR` sets it, and only
  the S5 shims pass it (`--retain 2d`);
- the job's on-disk state is `done`, `failed` or `cancelled`. A job that
  crashed still reads `running` and is never removed;
- its `state` file, rewritten when the job ended, is at least `retain_secs`
  old;
- no live driver (`jobs::live_driver`), systemd unit, cgroup leaf or Slurm job
  is recorded for it;
- it has no pause record;
- no live ticket or lease in the host ledger names it.

A job launched without `--retain` is never touched: only its `launch.json`
(and a `.pruning` marker, below) is read, so 0.3 behaviour is unchanged. A
check that cannot be made keeps the directory, with the reason `unchecked`:
`systemctl` cannot be asked about a recorded unit, or a driver or pause
record cannot be read. A host ledger that cannot be read fails the run
before anything is removed.

**One run at a time.** A run that removes holds
`<admission_state_dir>/prune-jobs.lock` (a try-flock). A second run that
finds it held looks at nothing, prints that another run is going, reports
`busy` and exits 0. A run removes at most 500 directories, earliest expiry
first; the rest are `deferred` to the next run. `--dry-run` takes no lock,
writes nothing, and lists what a run would remove.

**One `prune` line per directory.** The text output has a line per removed
directory as it goes (`prune <job> <state> ended=<time> retain=<secs>s
bytes=<n>`, or `would prune …` on a dry run). Then come `keep <job> <reason>`
lines for expired directories that something kept, and a summary. Each
removed directory also gets a record in
`<admission_state_dir>/prune-jobs.jsonl`: `{"event":"prune", at_unix,
jobs_dir, job_id, state, ended_unix, retain_secs, bytes}`. The file moves to
`prune-jobs.jsonl.1` at 4 MiB. `--json` prints the whole report, schema
`blut.queue-prune-jobs/v1`:

| Field | Meaning |
|---|---|
| `dry_run`, `jobs_dir` | How the run was asked for |
| `busy` | Another run held the lock; nothing was looked at |
| `pruned[]` | `{job_id, state, ended_unix, retain_secs, bytes, resumed}` per directory removed (or, on a dry run, found) |
| `bytes` | The bytes of the files in `pruned` |
| `kept[]` | `{job_id, reason, detail}` per retained directory kept. Reasons: `not_terminal`, `young`, `live_driver`, `live_units`, `paused`, `ledger`, `unchecked`, `remove_failed` |
| `not_retained` | Directories without `retain_secs`, not looked at |
| `deferred` | Expired directories left for the next run |

The command exits 1 when a directory could not be removed (`remove_failed`),
after printing the report.

**Removal resumes.** A directory is removed in this order: a `.pruning`
marker holding its `prune` record is written into it; everything but `state`
and the marker goes; then `state`, the marker and the directory itself. A
run stopped part-way (the timer is stopped at shutdown, say) leaves the
marker, and the next run finishes that directory first, reported with
`resumed: true` and the marker's fields. Until then `blut jobs` still reads
the job's state. A marker that is not the record of its own directory's job
is ignored. The state and the driver are read
once more right before a directory is removed. A symlink inside a job
directory is removed, never followed.

**The timer.** `contrib/systemd/blut-prune-jobs.service` is a oneshot of
`%h/.local/bin/blut queue prune-jobs` at `Nice=19` and idle IO, with no
`[Install]` section. `blut-prune-jobs.timer` starts it 15 minutes after boot,
then 6 hours after each run (with up to 10 minutes of random delay). Its one
install target is `timers.target`. H2 copies both into
`~/.config/systemd/user/`, which enables nothing; the owner enables the
timer with `systemctl --user enable --now blut-prune-jobs.timer`.

**Lineage and `blut logs`.** The lineage index may still name a pruned shim
job. Shim jobs declare no outputs, so no artifact is lost. `blut logs` of a
pruned job reads `no job matches` for now: `blut logs` lives in
`src/cli/runs.rs`, frozen in this wave. `job_retention::pruned_record(job)`
returns the job's `prune` record for it to report the directory as pruned,
in a follow-up.
<!-- S5-retention:end -->

<!-- S5-shims:begin -->
### S5-shims

Templates for the host's slot wrappers, in `contrib/wrappers/`, with an
example `broker.toml` in `contrib/broker.toml.example`. They are installed on
a host by hand (package H2), not by the engine.

| File | What it does |
|---|---|
| `heavy` | Runs a command in a slot of `heavy-$HEAVY_POOL` through `blut run`, or in the old flock body |
| `oneoff` | Unchanged: `TMPDIR=/tmp`, `HEAVY_POOL=oneoff`, `HEAVY_INCREMENTAL=0`, then `heavy` |
| `priority-build` | Unchanged: `HEAVY_POOL=wd`, `HEAVY_INCREMENTAL=profile`; it gets the `ci` default like every caller |
| `interlock.sh` | `blut queue rules --eval --class ci --pool gha-lamquant`; `--explain` adds `--all --explain` |
| `ciq` | `blut queue status`, `queue pools`, `queue rules` and `blut-gha status`, then the GitHub ETA, which stays in Python until blut's estimate covers GitHub runs |

**`heavy`'s paths**, checked in this order. Its lines 9-23 (pool check,
`HEAVY_WAIT`, the `CARGO_INCREMENTAL` rules) are the old script's, unchanged.

1. `HEAVY_LEGACY=1`, no `blut` on PATH, no `broker.toml` (`$BLUT_BROKER_CONFIG`,
   else `$XDG_CONFIG_HOME/blut/broker.toml`, else `~/.config/blut/broker.toml`),
   or a `broker.toml` without `[pools.heavy-<pool>]`: the legacy body.
2. `HEAVY_SLOTS_NEEDED=N`: N slots of `heavy-<pool>` through blut, whatever
   `HEAVY_SLOTS` says. This comes before 3 because HPR passes `HEAVY_SLOTS=1`
   on its oneoff-exclusive path.
3. `HEAVY_SLOTS` below the pool's default (2, or 8 for `wd`) without
   `HEAVY_SLOTS_NEEDED`: the legacy body. Old HPR branches pair
   `oneoff-exclusive 1` with a raw flock of `oneoff-slot2`, and a ledger pool
   cannot express slot indices. The ledger still counts those flocks: a lease
   try-locks the legacy files.
4. Otherwise one slot of `heavy-<pool>`, plus one of `heavy-4tb-default` when
   the pool is `4tb` and `HEAVY_SLOTS` is unset or 2 (the legacy body runs
   instead when that pool is not configured).

The blut path is

```text
exec blut run --class ${HEAVY_CLASS:-ci} --needs pool=heavy-<pool>:<n>[,pool=heavy-4tb-default:1]
     --wait ${HEAVY_WAIT}s --attach --retain 2d --log-max-bytes 16M <env flags> -- CMD...
```

with `HEAVY_BACKEND=blut` exported, so a caller's script can skip raw flocks
of its own. Exit codes are blut's: the command's own, or 75 when no slot came
within `HEAVY_WAIT`, as before. The shim never passes `--freezable`, and the
node declares no outputs, so the command cache never skips a build. Plain
`heavy` and `oneoff` calls (HPR's and WMD's CI) stay in `ci`; only a caller
that sets `HEAVY_CLASS=batch` is batch.

**Pools** (`contrib/broker.toml.example`):

| Pool | Slots | Legacy files | Who takes it |
|---|---|---|---|
| `heavy-4tb` | 4 | `4tb-slot1..4` | every 4tb call |
| `heavy-4tb-default` | 2 | none | 4tb calls with `HEAVY_SLOTS` unset or 2, so they stay at 2 while HPR (`HEAVY_SLOTS=4`) may use 4 (owner decision 2026-11-13) |
| `heavy-wd` | 4 | `wd-slot1..4` | `HEAVY_POOL=wd` (priority-build) |
| `heavy-oneoff` | 2 | `oneoff-slot1..2` | `oneoff` |

The legacy files live in `${XDG_RUNTIME_DIR:-/tmp}/heavy`, the old script's
directory. An old `heavy` that is still running counts in `heavy-4tb`, not in
`heavy-4tb-default`, so while both versions run, up to two old and two new
default 4tb calls can overlap.

**Environment.** blut passes a command only the base variables and these:

- names: `CC CXX HOST_CC HOST_CXX AR CFLAGS CXXFLAGS LDFLAGS RUSTFLAGS
  RUSTDOCFLAGS LD_LIBRARY_PATH LIBRARY_PATH LIBCLANG_PATH PROTOC CI TMPDIR
  XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS` (each passed when set);
- prefixes: `CARGO_ RUST CC_ CXX_ AR_ CFLAGS_ CXXFLAGS_ PKG_CONFIG HEAVY_
  NEXTEST_ SCCACHE_ CUDA_ ROCM_ HIP_ HPR_ WMD_ LAMQUANT_ TRITIUM_ GITHUB_
  RUNNER_` (`RUST` covers `RUSTC*`, `RUSTDOC*`, `RUSTUP_*` and `RUST_*`);
- `HEAVY_ENV_PASS` (names) and `HEAVY_ENV_PASS_PREFIX` (prefixes), space
  separated.

S4-env's deny-list holds on top: a credential name (`GITHUB_TOKEN`,
`*_TOKEN`, `*_KEY`, `*PASSWORD*`, ...), `BLUT_*`, or a value holding a URL
with a password never passes. The shim drops such a name from
`HEAVY_ENV_PASS` with a warning that names it (never its value), because
blut refuses a launch that names one; blut skips one a prefix matches. An
exported empty variable passes set and empty (WMD's `RUSTC_WRAPPER=`).

**The held marker.** The legacy body, run inside a blut node
(`BLUT_PARENT_JOB` and `BLUT_PARENT_NODE` set), writes
`<legacy dir>/held/<job>.<node>.<pid>` holding the slot file's path, and
removes it on exit. In that case the command runs in the background and a
trap forwards SIGTERM and SIGHUP to it (SIGINT as SIGTERM, which a background
command does not ignore), so the marker goes as soon as the command has
exited, and a node holding a raw slot is never frozen.

**interlock.sh.** The thresholds of the shell interlock are `[[rules]]` in
the example, each with `pools = ["gha-lamquant"]`, so they hold runner
leases and never a plain `heavy` build. Differences from the shell version:

- Disk: `df -BG` rounded up, so 29.5 GiB free passed as 30; `disk_free_gib`
  compares the exact value, so it holds.
- No `blut` on PATH, or no `broker.toml`: it refuses (exit 1); `--explain`
  says which. The shell version read the host itself.
- The `CI_*` environment overrides are gone: the limits are edited in
  `broker.toml`, and `CI_MAX_LOAD_RATIO=off` is deleting the `runner_load`
  rule. The disk rules' paths are written out (no `$HOME`).
- `--explain` prints blut's table and a `verdict: admitted|held (...)` line,
  followed by one line per hold; the last line is the reason the runner logs.
  The exit code follows the verdict, as before.

The rest matches, and `tests/wrappers_shim.rs` checks it on synthetic
readings: RAM below 12 GiB, unreadable RAM, the largest GPU process over
6144 MiB and a failing nvidia-smi hold; no nvidia-smi, an unreadable load
and a missing disk path admit; load over 3 per core holds.

**Tests.** `tests/wrappers_shim.rs` has `harness = false`. Its `main` acts as
`blut` when `BLUT_TRAMPOLINE=1` (through `blut::cli::run_from`), so a `blut`
script on the sandbox PATH runs the real engine; a stub `blut`
(`tests/wrappers/stub-blut`) records argv and environment instead. The
concurrency cases run `tests/wrappers/conc.sh` through the shims. Everything
runs in a temp dir with containment off; the cases are Linux only.
<!-- S5-shims:end -->

<!-- S6-harness:begin -->
### S6-harness

The responsiveness and utilisation harness in `scripts/responsiveness/`:
stdlib Python 3.11+ and one bash orchestrator, outside `src/`, so the engine
gains no monitoring and `scope_guard.sh` does not apply. It measures whether
the desktop stays responsive while CI runs (present) and whether the machine
stays busy while the owner is away. S6-record runs it and records the result;
S6-bakeoff replays the same trace through today's wrappers and through blut.

```sh
scripts/responsiveness/run.sh --preflight           # read-only: exit 0 quiet, 3 not
scripts/responsiveness/run.sh --dry-run --out DIR   # the plan and every command, nothing run
scripts/responsiveness/run.sh --out DIR --yes [--owner-away] [--with-overhead]
```

| Phase | Kind | Gated | What runs |
|---|---|---|---|
| A | `idle` | yes | nothing, 180 s; must itself meet the present SLOs |
| B | `present` | no | the trace through `heavy`, `oneoff` and `priority-build` (ci.slice as today), 600 s |
| C | `present` | yes | the trace through `blut run`, with the classes, rules and presence configured, 600 s |
| D | `away` | yes | presence override away (`blut host presence set away`), the trace through `blut run`, 600 s |
| E | `return` | yes | under D's load, three flips to present 180 s apart, each after 60 s away |
| O | `overhead` | yes | with `--with-overhead`: 50 waiting tickets (`--overhead-cmd`), nothing else |
| F | `drain` | no | always, also on exit: stop the harness's units by name, `blut cancel` every live `blut-resp-*` job, clear the override, check nothing is left or frozen, delete scratch, copy the run to `--out`, run report.py |

`--secs A=..,B=..,C=..,D=..,O=..`, `--flip-every` and `--flip-away` change
the lengths; `--time-scale` scales the load.

**Consent and safety.** The preflight (`sample.py --preflight`, read-only)
refuses with exit 3 when load1 is above 2, ci.slice used more than a tenth of
a core over 5 s (a CI unit is busy), non-desktop units in app.slice (anything
but `app-*` and `dbus-*`) used more than 5% of the CPU, or SwapFree is below
25% of swap. Nothing starts without `--yes`: arm B degrades the desktop on
purpose. D and E run only while logind's `LockedHint` is `yes` or with
`--owner-away`; while they run, the session is checked every 5 s, and an
unlock clears the override and aborts the phase. The harness never fakes
input, never calls KDE and never runs `set-property` on the owner's slices.
Its units are `app-blut-resp-probe-<id>.service` (in app.slice),
`blut-resp-sample-<id>.service` (in background.slice) and
`blut-resp-load-<phase>-<id>.service` in its own `blut-resp-<id>.slice`, and
it stops them by name, never with `pkill`. Samples stream to
`/tmp/blut-resp-<id>` and are copied once to `--out`. Stress-ng scratch goes
on the system disk; load.py refuses a scratch path under `/mnt/4tb` (or any
`--forbid` root), symlinks resolved. A recorded run cites `summary.json` by
path and sha256; it is not committed.

**The pieces.**

- `probe.py`, the stand-in for the owner's apps, in app.slice: a 250 Hz tick
  (lateness and completion), a 50 ms CPU burst every 2 s (calibrated once;
  `--burst-iters` pins it), a 1 GiB working set rewritten every 30 s (time and
  major faults), and a 4 KiB write, `fdatasync`, page-cache drop and read
  every 2 s under `~/.cache/blut-resp`. Each loop is its own process with gc
  off. One `blut.resp-probe/v1` line a second: the tick histogram in log
  buckets about 9% wide (`n`, `missed`, `p50_us`, `p99_us`, `p999_us`,
  `max_us`, `over_7ms`, `over_17ms`, `done_max_us`, `hist`) and the burst,
  mem and io events of that second. `--check FILE` validates a file.
  Because the probe sits in app.slice, its P3 and P6 SLOs are app.slice's own
  stalls and IO latency, which catches an `io.latency` target on
  session.slice throttling the owner's apps.
- `sample.py`, one `blut.resp-sample/v1` line a second: PSI `avg10` and
  `total` (cpu, memory, io; system-wide also irq) for the system,
  session.slice, app.slice (`contaminated`: it holds batch work too), the
  probe unit, ci.slice, every `[queue.slices]` target and the harness's
  drivers slice; their `cpu.stat` usage, `memory.events`, refault counters of
  `memory.stat` and `io.stat`; `/proc/stat` busy time (iowait counts as idle),
  load, `/proc/vmstat` swap, fault, refault, allocstall and `oom_kill`
  counters, `MemAvailable` and `SwapFree`, each nvme disk's `io_ticks`; the
  presence state and frozen count from `presence.json` and
  `presence_override.json` (files only), the frozen cgroups under the watched
  slices, the `at_ms` of the GPU readings in `readings.json`, `LockedHint`
  every 5 s, and every 10 s `blut queue status --json` and `blut queue pools
  --json` folded to counts (`held_capacity_only`: held nodes whose every hold
  is `capacity.*` or `queue.order`).
- `load.py emit` turns a trace into one job per line of `launch.jsonl`
  (`blut.resp-launch/v1`): with `--arm blut` a command DAG file
  `jobs/blut-resp-<job>.toml` started by `blut run --class <class> --project
  <project> --wait 2h`, with `--arm wrappers` a bash script running the same
  nodes, in the same dependency order (a failed node stops only its
  dependants), each through the job's wrapper (`heavy`, `heavy:wd`,
  `heavy:4tb`, `oneoff` or `priority-build`, from `$BLUT_RESP_WRAPPERS`,
  default `~/.local/bin`) under `timeout -k 30`, blut's soft and hard limits.
  A node is a stress-ng run of its duration with its `cpu`, 90% of its `ram`
  and, for `test` and `gate`, an `--iomix` in the scratch directory; its
  timeout is 1.5 times the duration plus 60 s unless the trace sets one. The
  trace is `trace-ci13.jsonl` (`blut.resp-trace/v1`: compile, link, test and
  container-gate shapes for 13 projects, and one trial-like batch job of four
  900 s CPU nodes with 1200 s timeouts, never freezable, plus a
  `command_gpu` stub that only `--gpu-stub` emits), a `durations.jsonl`
  history (one job per `job_id`, nodes chained), or with `--manifest` a
  projects manifest (`blut.resp-projects/v1`, `projects.example.toml`: real
  mode, one job per project). Arrivals come from the trace, all at once
  (`--arrival storm`) or Poisson (`--arrival poisson --rate N --seed S`);
  the output is byte-identical for a seed. An unknown key is refused by name,
  and so is a trial-like job that is not batch or is freezable. `load.py
  replay --dir DIR` starts the jobs at their offsets, writes `results.jsonl`
  and passes SIGTERM on; `--dry-run` prints the commands.
- `report.py --run DIR [--phases C,D,E]` reads `phases.jsonl`
  (`blut.resp-phase/v1`), the probe and sample files, `meta.json` and the
  run's copy of `slo.toml`, and writes `summary.json`
  (`blut.responsiveness/v1`) and `summary.md`, a table for
  DISTRIBUTED_VALIDATION.md. Stall shares are deltas of PSI `total` over the
  window, exact; a phase's tick percentiles merge its histograms.

**SLOs** (`slo.toml`, a site file; the defaults await the owner's
confirmation, and every summary records the file's sha256):

| Id | Phase kind | Default |
|---|---|---|
| P1 | present | tick lateness p99 ≤ 4 ms, p99.9 ≤ 16 ms; seconds whose worst tick is over 33 ms ≤ 1% |
| P2 | present | session.slice stall share: cpu some ≤ 2%, memory full ≤ 0.5%, io full ≤ 2% |
| P3 | present | the probe unit: cpu some ≤ 5%, memory full ≤ 1%, io some ≤ 10% |
| P4 | present | burst wall time p95 ≤ 1.3 × the idle phase's median |
| P5 | present | mem-retouch p95 ≤ 2 × the idle median, and p95 major faults 0 |
| P6 | present | io probe p99 ≤ 25 ms |
| P7 | present, return | no OOM kill in app.slice or session.slice |
| U1 | away | CPU busy ≥ 90%, from 60 s after the flip |
| U2 | away | seconds with busy < 80% while work is held only by capacity or queue order ≤ 5% |
| U3 | away | busy reaches 90% within 60 s |
| U4 | away | no OOM kill host-wide; the swap-in rate is recorded |
| R1 | return | after each flip to present, P1 holds from 15 s to 45 s |
| O1 | overhead | the drivers slice uses ≤ 1% of a core; ≤ 1 GPU probe run per 5 s (readings refreshes, or `nvidia-smi` processes seen) |

The idle phase is held to P1, P2, P3, P6 and P7; when it breaks one the host
was not quiet. Exit codes of report.py and run.sh: 0 pass; 1 an SLO failed
in a gated phase (or, for run.sh, a unit was left running or frozen); 2 an
input is missing, unreadable, truncated (a phase with probe lines or samples
for under 90% of its seconds, a last line without a newline) or of an
unknown schema, a gated phase was aborted, or for run.sh a usage error or no
`--yes`; 3 the host was not quiet.

**CI and the host.** CI's release-gates job runs
`tools/test_responsiveness_report.py` and `tools/test_responsiveness_load.py`
(fixtures in `tools/fixtures/responsiveness/`; the good run is written by
`gen_good_run.py` there) and a 2 s probe smoke that checks only the schema.
No latency, PSI or utilisation number from a hosted runner is ever asserted:
real runs happen on the host, on demand (S6-record).
<!-- S6-harness:end -->

<!-- S6-record:begin -->
### S6-record
<!-- S6-record:end -->

<!-- S6-bakeoff:begin -->
### S6-bakeoff: the H2 proof

The owner approved H2 (2026-12-11) once it is proven that blut does the
job better than today's wrappers. `scripts/bakeoff/` replays one committed
schedule of real CI jobs (and the synthetic trace) through both, in
alternating repetitions under the S6 probe, and `verdict.py` judges the runs
against `criteria.toml`, which is fixed before any recorded run: BETTER only
when every job ends the same, nothing regresses beyond its threshold, and
throughput or responsiveness wins beyond the run-to-run spread. How to run
it, what each criterion means and where results go: [BAKEOFF.md](BAKEOFF.md).
H2 cites a recorded verdict by path and sha256; a SMOKE run never counts.
<!-- S6-bakeoff:end -->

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

<!-- PT-GPU:begin -->
### PT-GPU: GPU release by checkpoint-and-exit

Decision P7 of [PARTICIPATION.md](PARTICIPATION.md). A frozen trainer keeps
its VRAM, so presence never freezes GPU work. A GPU node gives the GPU back
by checkpointing and exiting instead, and runs on from its checkpoint when
the GPU is offered again. Hidden with the rest of 0.4.

**Declaring it.** A command node declares `preemptible = true` in its DAG
file (`[defaults]` or per node). It needs `checkpoint = true`, since the
node resumes from its checkpoint slot (CONTRACT.md §8); without it the file
is refused. The ticket carries `meta.preemptible`. Library stages declare it
with `Stage::preemptible`; only a stage that stops when asked may (the
command stages do).

```toml
[[node]]
id = "train"
run = ["python", "train.py"]
needs = "cpu=4,ram=16G,gpu=1"
checkpoint = true
preemptible = true
```

**Which configurations take the GPU.** A profile switch takes GPUs from a
class when `[presence.profiles.present]` and `[presence.profiles.away]` let
it hold different numbers of GPUs (the lower of the group `gpu` cap and the
class's own `gpu` sub-cap; no cap, or a cap at or above the host's GPU
count, counts as unlimited). PT-CAP's `gpu = false` is a cap of 0. `gpu_hold` only holds new admissions and takes
nothing back.

**Refusal.** The ledger refuses a top-level GPU node that is not
preemptible, in a class whose GPUs a switch can take, before it starts:
`host ledger: refused: this node needs a GPU and is not preemptible; ...`,
naming both profiles' limits and the fix (declare `preemptible = true`, or
run the node in a class the profiles do not cap). Nested nodes, interactive
work and nodes without a GPU are never refused for this.

**The preemption.**

1. Each presence tick takes the profile in force (a valid override wins),
   and for the classes it caps, sums the GPUs of the live local top-level
   leases. While that is above the group cap or a class's own cap, it picks
   preemptible leases, newest admitted first, and writes
   `preempt/<job>/<node>.json` (`blut.preempt-request/v1`: the lease, the
   profile, the reason and `grace_ms`) in the admission state directory,
   with a `presence_preempt` event. A lease already asked is picked first
   and is not asked again, so no second node is asked while the first is on
   its way out. Caps still exceeded because nothing left is preemptible are
   reported in `blut queue tick --json` as `preempt_stuck`; `--dry-run`
   lists `would_preempt` and writes nothing. Requests whose lease is gone
   are removed. The tick is the request's only writer (PT-REL).
2. The executor running the node polls its request (every 250 ms)
   and acts on its release mode (PT-REL). For `graceful` it calls the
   stage's release handle's `terminate`; a command node's sends SIGTERM to
   every process of its systemd unit (`systemctl --user kill
   --signal=SIGTERM`), else the child's process group when it leads one,
   else the child. A `sh` node should `exec` its trainer. The stage has
   `[presence] preempt_grace_secs` (default 120, 1 to 3600) to checkpoint
   and exit; then the handle's `kill` sends SIGKILL the same way. The
   executor acts only on a request written for its own lease; the tick
   removes the request once that lease is gone.
3. The trainer, on SIGTERM, writes a checkpoint and its `running` marker
   with the checkpoint's `step` (CONTRACT.md §8) and exits. A command that
   exits with a success code within the grace is simply done.
4. The attempt ends as preempted. The executor retries it at once without
   spending one of the node's `retry` attempts: the lease and its GPU are
   released, the node files a new ticket, and the presence envelope holds it
   (`presence.gpu`) while the profile takes the GPU. When the GPU is offered
   again it is admitted, and the slot decision (same invocation, the
   previous attempt returned) resumes it with `BLUT_RESUME=1`. The wait
   counts toward `--wait` afresh.

A cancel or a kill during the grace wins over the preemption.

**Tests.** `tests/preempt_gpu.rs` runs the whole cycle through `blut run
FILE.toml`, the ledger and `blut queue tick` with a fake GPU
(`BLUT_GPU_INVENTORY=1`), a failing `nvidia-smi` stand-in and a CPU-only
shell trainer that checkpoints on SIGTERM; it checks that every step runs
exactly once. `broker::preempt` unit-tests the victim rule and the refusal.
Running it with a real GPU trainer needs the owner's go.
<!-- PT-GPU:end -->

<!-- PT-REL:begin -->
### PT-REL: GPU release modes

Decision P12 of [PARTICIPATION.md](PARTICIPATION.md): the owner chooses how
the GPU is taken back from training, at the next checkpoint or now, by hand
or through a profile and its triggers, and it goes back to training at lock
or bedtime. PT-REL extends PT-GPU; everything there still holds.

**The modes.** `next-checkpoint` < `graceful` < `now`
(`blut_types::sched::ReleaseMode`).

| Mode | What the executor does to the node | Work lost | GPU back |
|---|---|---|---|
| `next-checkpoint` | creates the node's drain file; the command writes its next scheduled checkpoint and exits 75 | none | at that checkpoint |
| `graceful` | SIGTERM, `preempt_grace_secs`, then SIGKILL (PT-GPU) | none if the command checkpoints on SIGTERM | seconds to minutes |
| `now` | SIGKILL through the stage's handle (a command node's: every process of its unit with `systemctl --user kill --signal=SIGKILL`, else its process group, else the child); the stage's cancel token fires if it outlives that by 15 s | since the last checkpoint | at once |

**Configuration.**

```toml
[presence]
no_session = "away"            # training before login keeps the GPU
release = "next-checkpoint"    # default graceful
drain_max_secs = 1800          # a drain pending this long becomes graceful; 60 to 86400

[presence.profiles.present]
classes = ["batch"]
gpu = false

[presence.profiles.game]
classes = ["batch"]
gpu = false
release = "now"

[[presence.triggers]]
source = "gamemode"
profile = "game"
linger_secs = 60
release = "now"                # optional; wins over the profile's
```

`release` on a profile, or on a trigger, whose profile caps no GPU is
refused at parse, as is an unknown mode or a `drain_max_secs` out of range.

**Which mode.** First match wins (`PresenceConfig::release_mode`): the
override's `--release` (`request`), the trigger in force (`trigger`; none
while an override is in force), the profile in force (`profile`), else
`[presence] release` (`default`). `blut host presence show` and `blut queue
tick --json` name the mode and its source.

**Declaring a drain.** A command node with `drain = true` (it needs
`preemptible = true`, which needs `checkpoint = true`) gets
`BLUT_DRAIN_FILE` and `BLUT_CHECKPOINT_STATUS` (CONTRACT.md §13): absolute
paths in `<job dir>/gpu-handoff/<node>/`, `drain.json` and
`checkpoint-status.json`. The executor removes any drain file before an
attempt starts, and the status file on a fresh start (not on a resume).
The ticket carries `meta.drain`. A node without it cannot drain:
`next-checkpoint` falls back to `graceful` for it, and the request, the
`presence_preempt` event and `gpu_jobs` say so (`release_asked`,
`release_fallback`).

**Library stages.** A compiled-in stage declares the same with
`Stage::checkpoint_slot`, `Stage::preemptible` and `Stage::drains`
(CONTRACT.md §13). The executor sets `StageContext::handoff`
(`StageHandoff`: `drain_file()`, `status_file()`, `env_vars()`,
`apply_to(&mut Command)`) when all three hold, and the stage forwards the two
variables to its trainer. The stage puts a `StageRelease` handle (`async fn
terminate(&self) -> bool`, SIGTERM; `async fn kill(&self) -> bool`, SIGKILL)
in `StageContext::release` (`ReleaseSlot::set`) once its trainer runs; a
stage with no handle there is stopped through its cancel token. It returns
`StageError::Preempted { detail }` when its trainer stopped at a checkpoint
on request (exit 75). A command node is one such stage: it registers its
process (`containment::Signaller`) and turns exit 75 into `Preempted`.

**The tick.** `preempt_pass` (`broker::preempt::plan`, pure) decides:

- a lease the profile in force takes that is not releasing gets a request
  with the mode in force, or its fallback (`presence_preempt`, with
  `release`, `asked`, `fallback` and `source`);
- a lease already releasing with a milder mode than the one in force is
  raised to it, and a drain pending `drain_max_secs` or more is raised to
  `graceful`; a release is never lowered (`presence_release`, step
  `escalated`, with `from`, `to` and `why`);
- a draining lease the profile no longer takes (`away`, `clear`, a trigger
  that ended) has its request removed (`presence_release`, step
  `cancelled`). A `graceful` or `now` release stays: a signal cannot be
  taken back, and the node resumes once the GPU is offered again.

`blut queue tick --json` lists `release`, `preempted`, `escalated` and
`cancelled`; `--dry-run` lists `would_preempt`, `would_escalate` and
`would_cancel` and writes nothing.

**The node.** While a preemptible stage runs, the executor
(`framework::executor::release::guard`) polls its request every 250 ms and
acts once per mode, never weaker: `drain` (the drain file is created),
`drain_withdrawn` (the request is gone while only the drain was asked: the
drain file is removed and the stage runs on), `sigterm` (the handle's
`terminate`; `kill` when the grace ends), `sigkill` (the handle's `kill`),
and `stopped` (with `how`) when the attempt ends as preempted, each a
`presence_release` event. The drain file is removed when the attempt ends,
whatever the end.

**The end of the attempt** (`framework::executor::release::judge`):

- `StageError::Preempted` after a request: preempted (it stopped at a
  checkpoint); a command node reports exit 75 as `Preempted`;
- a success: done, even after a request, unless the stage had no handle and
  was stopped through its cancel token, when it is preempted;
- any other error after a signal (or the cancel token): preempted;
- anything else is unchanged, and `Preempted` without a request is a
  failure.

A preempted attempt is retried without spending a retry, as in PT-GPU. The
run ledger has the outcome `preempted` (`run_ledger::Outcome::Preempted`,
`"preempted"` on the wire): a trainer that writes its own run record ends a
handed-off run with it, and a plan that ends on a `Preempted` stage error
(not cancelled) is recorded so. Binaries at or before 0.4.0-alpha.1 count
such a line as malformed (docs/EXPERIMENTS.md D5).

**What the console reads.** `blut host presence show --json`
(`blut.presence-show/v1`, additive) adds `override` (`state`,
`since_unix_ms`, `until_unix_ms`, `by`, and `profile`, `release` and
`reason` when set; absent when there is none), `release` (`mode`,
`source`), `profiles` (`name`, `caps_gpu`, `summary`, and `release` when
set), `drain_max_secs`, `preempt_grace_secs`, `participation` (the caps
applied, as `blut host show`), and `gpu_jobs`: one entry per local
top-level GPU node in the ledger, leased or waiting. Unlike the top level,
every key of an entry is always there, null when it is not known, as the
console contract asks:

| Key | What |
|---|---|
| `job`, `node`, `gpus`, `class`, `preemptible`, `drain` | the node |
| `state` | `running`, `draining` (a drain is asked), `stopping` (a signal is asked), `waiting_for_gpu` (not leased), `resuming` (leased, and its last status is from before this attempt) |
| `release`, `release_requested_unix_ms` | the release under way |
| `release_asked`, `release_fallback` | the mode asked when it got a fallback, and why |
| `release_deadline_unix_ms` | when the release gets stronger by itself: a drain at `drain_max_secs`, `graceful` at the end of its grace |
| `checkpoint` | the command's last status: `schema` and its six numbers, each null unless a whole number |
| `lose_if_now_secs` | seconds since the last checkpoint of this attempt, or since the attempt was admitted when that is later |
| `next_checkpoint_in_secs` | seconds to `next_checkpoint_eta_unix_ms`, rounded up, 0 when past |

The status file is untrusted: it is opened without following a symlink and
without blocking on a FIFO, must be a regular file of at most 64 KiB holding
a JSON object with `"schema": "blut.checkpoint-status/v1"`, and only whole
numbers from 0 to 2^64 - 1 are kept.

`blut host presence set present --for 3h --profile game --release now` is
the button: `--profile` must name a profile of the config (else exit 2,
listing them, and nothing is written), and the result
(`blut.presence-set-result/v1`) adds `profile` and `by`, and `release` and
`reason` when given. `blut host presence clear`, or the override ending, gives the
GPU back.

**Tests.** `tests/gpu_release.rs` drives each mode through `blut run
FILE.toml`, the ledger, `blut host presence set` and `blut queue tick`, with
a fake GPU and stub trainers that drain and exit 75, checkpoint on SIGTERM,
or ignore every request: each mode end to end, escalation, a drain cancelled
when the GPU is given back, `drain_max_secs`, the fallback for a node
without `drain`, a malicious status file, and `--profile` naming a missing
profile. `broker::preempt` unit-tests the plan, the exit rule and the status
reader. Running it on a real GPU is the owner's.
<!-- PT-REL:end -->

<!-- PT-GPU-UI:begin -->
### PT-GPU-UI: taking the GPU from the terminal and the tray

Training holds the GPU while nobody is at the desk. When the owner sits down
to play or work, they take the GPU, either at the job's next checkpoint (no
work lost) or now (the work since its last checkpoint is lost): PT-REL's
`next-checkpoint` and `now`. At night they
give it back, or the override they set simply ends. Two clients do this:
the cockpit (`blut tui`, key `U`) and a desktop tray icon (`blut-tray`). Both
read `blut host presence show --json` and act only through `blut host
presence set|clear`. They never signal a job, write a lease or read a store.
That one path means a take from the tray, the cockpit or a shell is the same
audited override.

**What the clients read.** They read the `gpu_jobs` list of `presence show
--json` (schema `blut.presence-show/v1` or `/v2`; PT-REL lists every key).
Each entry gives the job,
node, GPUs, class, `preemptible`, `drain`, its state (`running`, `draining`,
`stopping`, `waiting_for_gpu`, `resuming`), the release asked for, its
last checkpoint, `lose_if_now_secs` and `next_checkpoint_in_secs`. From this
list a client works out who has the GPU:

| State | When | Tray icon |
|---|---|---|
| draining | a job is `draining` or `stopping` | `appointment-soon` |
| training | a job is `running` or `resuming` | `media-playback-start` |
| yours | presence is `present` and no job holds the GPU | `input-gaming` |
| away | presence is away or unknown, and no job holds the GPU | `weather-clear-night` |
| off | no `[presence]` in the broker config | `dialog-information` |

When the status cannot be read (the CLI is missing, fails, hangs past its
20 s bound, or prints something that is not this schema), the icon is
`dialog-warning` and the first error line is shown. The actions stay enabled,
because a failed read is no reason to block a take. A blut that prints no
`gpu_jobs` (one older than the handoff) is shown as such, and presence still
works.

**The actions.** Each action is one command line. Durations are 1 hour,
3 hours, or until morning (08:00 local by default, `--morning HH:MM` on the
tray). A duration is sent as whole minutes rounded up, at most `24h`.

| Action | Command line |
|---|---|
| Use GPU at the next checkpoint | `blut host presence set present --for D --release next-checkpoint --reason "<client>: use the GPU at the next checkpoint" --json` |
| Use GPU now | `blut host presence set present --for D --release now --reason "<client>: use the GPU now" --json` |
| Give GPU back | `blut host presence set away --for D --reason "<client>: give the GPU back" --json` |
| Back to automatic | `blut host presence clear --json` |

"Give GPU back" is an `away` override with a duration, not `clear`. Under
`clear`, live presence takes over again, and live presence says the owner is
at the desk, so it would take the GPU straight back. The `away` override ends
on its own, after which live presence and the triggers decide again. While
it lasts it also outranks a trigger (`gamemode`), as every override does.
"Back to automatic" drops any override at once; the tray offers it only
while one is in force.

**The cockpit.** `U` opens the GPU handoff view from every view, and `b` or
Esc returns to the view it was opened from. The view shows who has the GPU
and why, then a table with the columns JOB, NODE, GPU, STATE, RELEASE, LAST
CHECKPOINT, NEXT, LOSE NOW and NOTE, then the actions with their keys:

| Key | Action |
|---|---|
| `n` | use the GPU at the next checkpoint |
| `t` | use the GPU now; a confirm states what is killed and how much work it loses (`y` confirms, any other key cancels) |
| `g` | give the GPU back |
| `a` | back to automatic |
| `d` | duration: 1 hour, 3 hours, until morning (08:00) |
| `r` | read the status again |

The keys and the legend come from the keymap (`crates/blut-tui/src/keymap.rs`).
The status bar shows who has the GPU on every view, after the profile and
its trigger: `GPU: training (next checkpoint ~6 min)`, `GPU: draining (yours
at the checkpoint, ~4 min)`, `GPU: yours until 23:00`, or `GPU: ? (U shows
why)`. It is read every 10 s, and every 3 s while the view is open. Reads and
actions run off the UI thread. The CLI is `$BLUT_CLI`, else the binary
running the cockpit when that is a cookbook binary (`lqt tui`), else `blut`.

**The tray.** `crates/blut-tray` is a sidecar in its own workspace. It
depends on nothing in the engine: it runs the CLI and parses the JSON. It is
a StatusNotifierItem (KDE Plasma, also on Wayland, and any desktop with an
SNI host) built on `ksni`, which speaks D-Bus through pure-Rust `zbus` and
needs no GTK or system libraries. Its menu:

```
GPU: training (next checkpoint ~6 min)
presence away (live) · profile away
last: done: blut tray: use the GPU at the next checkpoint
----
Use GPU at next checkpoint (~6 min) >  for 1 hour / for 3 hours / until morning (08:00)
Use GPU now (lose ~12 min)          >  for 1 hour / for 3 hours / until morning (08:00)
Give GPU back                       >  for 1 hour / for 3 hours / until morning (08:00)
Back to automatic
----
Open BLUT
Refresh
Quit tray
```

The `last:` line appears only after an action. The tooltip lists each job
with its checkpoint age. "Open BLUT" runs `blut-web open` when `blut-web` is
on PATH. Otherwise it opens `blut tui` in a terminal: `$TERMINAL`, else the
first of konsole, gnome-terminal, kgx, kitty, alacritty, foot and xterm.

Build it, then run it once without a desktop to see what it would show:

```sh
cargo build --release --locked --manifest-path crates/blut-tray/Cargo.toml
crates/blut-tray/target/release/blut-tray --once            # blut on PATH
crates/blut-tray/target/release/blut-tray --once --cli lqt  # a cookbook binary
```

`blut-tray` with no options shows the icon and reads the status every 5 s
(`--interval`, 2 to 300). To start it at login, copy
`contrib/desktop/blut-tray.desktop` to `~/.config/autostart/`. Nothing
installs it for you.

**Tests.** Both clients are tested against the same fixtures,
`tests/fixtures/gpu_handoff/*.json`, which cover each state, presence off,
an older blut, two jobs, and a hostile file with escapes, bidi marks, wrong
types and huge numbers. `crates/blut-tui/src/gpu_tests.rs` draws every state
against golden frames (`crates/blut-tui/tests/goldens/gpu/`,
`BLUT_UPDATE_TUI_GOLDENS=1` rewrites them). It also checks the command line
each key runs, the confirm and its loss, the status bar segment, that the
legend comes from the keymap, and that the runner is bounded. The tray's
tests (`crates/blut-tray/tests/`) check the state, icon and menu of every
fixture against goldens (`BLUT_UPDATE_TRAY_GOLDENS=1`) and the command line
of every menu entry. They click the `ksni` menu without D-Bus, behind the
`Surface` trait, and run the runner against stub programs that hang, flood,
fail, print binary output or leave a grandchild holding stdout. No test runs
`blut` or touches a session bus.
<!-- PT-GPU-UI:end -->
