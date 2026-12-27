# General runner (#146)

BLUT runs any host command as a plan node, admits it against the host's
resources, queues it while the host is busy, contains it with systemd, and
shows the queue. This file is the decision record for that work (epic #146,
issues #137-#145, no #140). The federated ADR log is frozen
(docs/adr/README.md), so the charter amendment lives here and no file under
docs/adr/ is edited.

Status: shipped in `0.3.0-alpha.2`. What has not been verified or is missing is
listed in ROADMAP.md, "Known gaps in 0.3". A host without a `broker.toml` has
no host queue and launches run as before, apart from the items in section 18.

## 1. Charter amendment

Owner decision, 2026-11-12, verbatim:

> Widen the charter: BLUT admits and contains any host command

ADR 0034's in-scope test (docs/adr/0034-blut-scope-charter.md, "The
falsifiable 'in scope?' test"; rationale under "Rationale") is amended: clause
(1) is also met by a feature that admits, contains, queues or observes a host
command or a plan node. Clause (2) is unchanged, and it is why the mechanisms
stay delegated:

- Enforcement is delegated to systemd: slices and unit properties on
  `.service` units. The broker and the ledger never write cgroup files.
- There is no daemon. The queue is a file ledger polled by each waiting blut
  process. Recovery after a reboot is a user systemd oneshot; it needs
  `loginctl enable-linger`, which the engine never enables.
- There is no HTTP server in the engine. The UI is the `blut-web` sidecar and
  remote cache stores are sidecar crates.
- There are no dynamic plugins. Store backends are registered in code.
- `scripts/scope_guard.sh` still keeps host probes (`nvidia-smi`, `/proc`,
  `df`, process-group calls) in their allowlisted files. Site-specific probes
  are `command` metrics in `broker.toml`, never engine code (orchestrator
  decision 6: the engine ships generic metrics only).

## 2. Fail closed on slices

A node whose scope resolves to a slice (its class is mapped in
`[queue.slices]`, or a slice is given explicitly) runs only under the
`systemd` containment backend. Every other backend refuses it with an error
naming the node and the slice; nothing runs silently outside its slice
(orchestrator decision 5). A class or `--pool` with no configured slice is
admission-only and runs on any backend.

`containment::node_caps::apply_node_scope` maps a node's scope to its caps
(P138-slices). Under `systemd` the slice becomes `--slice=` on the node's
transient `.service` unit, `cpu` a `CPUQuota=` (millicores / 10, rounded up:
`cpu=4` is 400 %), `io` an `IOWeight=`, and `ram` lowers `MemoryMax=`.
`cgroup2` and `windows-job-object` apply `ram` only; `rlimit` and `bare`
apply no caps. Off `systemd` the refusal reads `node <idx>: class <class>
runs in <slice>, which needs the systemd containment backend; this host
selected <kind>. Start a user systemd manager or remove
[queue.slices].<class>`. Scope units are not used.

The 0.4 scheduling track adds per-class unit settings (`[queue.class.<class>]`:
CPU and IO weights, memory limits, OOM settings) on top of the slice; see
[HOST_SCHEDULING.md](HOST_SCHEDULING.md).

## 3. GPU

Once a `broker.toml` exists, every GPU path is admitted by the ledger: `plan
run`, `blut run`, `recipe run`, partitioned recipes, HPO, `plan resume`, the
pipelined and speculative pre-acquire (both decline while host admission is
active) and fusion (which goes through `acquire_admission`). A ledger GPU node
runs on the devices the ledger locked: `StageContext::gpu_devices` follows the
host lease's grant, not the in-process `GpuScheduler`'s pick. While the
ledger is active the launch-wide scheduler lock is not taken; GPU exclusivity
comes from each node's lease.

## 4. SSH

Remote nodes (#144) run over `ssh` with `ControlPersist=no`: one process per
call, no resident master (orchestrator decision 4). The program is
overridable with `BLUT_SSH_PROGRAM`.

## 5. Remaining owner decisions

Decided by the orchestrator: 1, the version moves to `0.3.0-alpha.2`; 2,
after a reboot, queued and paused nodes are restored and running nodes come
back only when rerun-safe; 4, no resident SSH master; 5, fail closed on
slices; 6, generic metrics only, site specifics in `broker.toml`.

Open for the owner, verbatim from the plan:

1. Fail-closed scope (decision 5) is interpreted as follows: a launch is
   refused on a non-systemd backend when its resolved node scope carries a
   slice, meaning its class is mapped in `[queue.slices]` or a slice is given
   explicitly. A class or `--pool` with no configured slice is admission-only
   and runs on any backend; otherwise every `--class batch` launch (the
   non-TTY default) would be refused on CI runners without a user systemd. Is
   that the intended reading? The alternative is to refuse any non-interactive
   class or pool launch on non-systemd backends.
2. `[queue] legacy_gpu_lock` defaults to true. Ledger GPU leases then share
   the box-wide scheduler.lock host-wide (handing it between processes), so
   GPU nodes on different devices no longer serialise each other, but any
   pre-ledger blut binary is kept off the GPU entirely while a ledger GPU
   lease is live, and after a SIGKILLed ledger holder there is a window until
   the next ledger GPU admission re-takes the lock. Keep that default until
   every binary on the host runs 0.3.0-alpha.2?
3. Launch defaults (P138-ledger):
   - class is interactive when stdin is a TTY, else batch;
   - --wait is unlimited for interactive and 6h for ci and batch.

   Are these right for the CI wrapper and for cron jobs?
4. A command node's cache key includes its TOML node id, so two identical
   commands never share a key or get merged, but renaming a node invalidates
   its cache. Acceptable?

## 6. Issues and packages

| Issue | What | Packages |
|---|---|---|
| #137 | Generic command nodes, `blut run`, `--keep-going` | P137, P143-cmd |
| #138 | Resource broker: ledger, slices, GPU leases, pools | P138-ledger, P138-exec, P138-slices |
| #139 | Ambient admission rules | P139-rules |
| #141 | Duration history and queue estimates | P141-history, P141-estimate |
| #142 | Pause, resume, recovery after reboot | P142-pause, P142-durable |
| #143 | Content-addressed node cache, remote stores | P143-cache, P143-cmd, P143-s3 |
| #144 | Multi-host execution over SSH and P2P | P144-ssh, P144-mesh, P144-route |
| #145 | Queue snapshot and dashboard | P145-reader, P145-ui |
| #146 | Release | REL-blut |

The foundation (FND) added every shared type and seam first; later packages
fill named functions and files.

## 7. Admission state directory

`paths::admission_state_dir()`: `$BLUT_ADMISSION_DIR` (absolute), else
`%LOCALAPPDATA%\blut\admission` on Windows, else
`$XDG_STATE_HOME/blut/admission`, else `~/.local/state/blut/admission`. Never
`XDG_RUNTIME_DIR` (it is cleared at logout), except for the legacy `heavy`
slot shim.

```text
<admission_state_dir>/
  ledger.lock               flock serialising ledger updates
  leases/                   one file per admitted node
  tickets/                  one file per waiting node
  events.jsonl              ledger transitions
  pause/                    pause records per job and node
  history/durations.jsonl   one duration sample per finished node
  history/speeds.json       calibrated node speeds (0.4, `blut node calibrate`)
  node.json                 this machine's node identity (0.4)
  freezer_selftest.json     result of the cgroup freezer self-test
```

## 8. Job directory additions

```text
<job_dir>/
  planspec.json             the PlanSpec a `plan run` / `blut run` job ran
  launch.json               how the job was launched (schema blut.launch/v1)
  systemd_units_by_node     `<node_idx> <unit>` per line
  logs/<idx>-<stage>/attempt-<n>/   command stdout.log, stderr.log, exit_code
```

`launch.json` holds the class, default needs, pools, wait, failure policy,
the launching binary's code identity and path, the boot id and the host. It
never holds argv or environment values.

## 9. `broker.toml`

`paths::broker_config_path()`: `$BLUT_BROKER_CONFIG`, else
`$XDG_CONFIG_HOME/blut/broker.toml`, else `~/.config/blut/broker.toml`. A
missing file means no host admission. Unknown keys are an error.

```toml
[pools.<name>]   # named slot pools: slots = 2           (section 17, Ledger)
[queue]          # ageing, backfill, capacity, slices     (section 17, Ledger)
[[rules]]        # ambient rules: metric, limit, reason   (section 17, Rules)
[hosts.<name>]   # hosts nodes can be placed on over ssh  (section 17, Placement)
```

## 10. Events

New `StageEvent` variants, all on the lossless lane: `stage_held` (holds),
`stage_admitted` (waited_ms, grant, and the participation profile in force
when the host has `[presence]`), `stage_paused` (reason), `stage_resumed`
(paused_ms), `stage_upstream_failed` (upstream_idx) and `stage_placed`
(target, host, and the machine's node identity and profile in force when the
placement knows them). `stage_skipped` gains an optional `tier`. Every status line
the writer emits carries `at_ms` (unix milliseconds); a forwarded remote line
keeps its own.

Order per node: `stage_begin`, then zero or more `stage_held` (one per change
of the hold set), then `stage_admitted`, then `stage_end` / `stage_failed`.
A held node has begun.

`HoldReason` displays as `held by <rule>: <current><unit> (limit <cmp>
<limit><unit>) on <host> - <reason>`, each tail part only when present; a
missing reading prints `unreadable`; a hold with neither reading nor limit is
just `held by <rule>`.

## 11. Queue classes

`interactive` (a person waits on it), `ci` and `batch`, admitted in that order
when resources free up. The class maps to a slice when `[queue.slices]` says
so, and to its default `--wait`.

Queue policies, priorities, fair share, supersede, `--after`, presence and
`--freezable` (0.4 scheduling track) are in
[HOST_SCHEDULING.md](HOST_SCHEDULING.md).

## 12. Command DAG TOML

`blut run FILE.toml` lowers a file of command nodes and their dependencies to
a PlanSpec of command stages (`commands::dag_file::lower_toml`, P137).

## 13. Exit codes

`blut run`: 0 ok; 1 a node failed (the single-command form exits with the
command's own code); 2 usage or spec error; 75 a node was not admitted within
`--wait` (as `heavy` does); 130 cancelled.

`plan run`: 75 when a node is not admitted within `--wait`; otherwise as
before.

No launch is held or refused for the box's free RAM (docs/PARTICIPATION.md
P14, 2026-12-26): its executor budget is the tenant's share of the box
(`MemTotal` less `[queue.admission] reserve`), and only a footprint larger
than that is refused, at once. On the host queue each node waits for memory
instead: it is held on `capacity.ram` while its footprint does not fit beside
what is committed, for at most `--wait` (exit 75 when it ends). Without
`broker.toml` nothing waits for memory.

Library callers read the code from the error: `blut::cli::run_from` never
exits the process, and `blut::cli::exit_code_of(&err)` gives the code.

`blut run` used to fall through to an external `blut-run` binary on PATH; it
is now a built-in subcommand.

## 14. `any_upstream` fan-in

A stage whose `Input` is `framework::upstream::Upstream` accepts any
predecessor set (none, one, many, of any kinds) and receives every
predecessor's output in edge order. Plan compilation skips its kind checks.

## 15. `EnvMode::Clean`

`LocalSystemd::spawn_contained_with` with `EnvMode::Clean` does not forward
the caller's environment, only the request's `env`. A systemd unit gets
`PATH` and `HOME` too, and nothing else of the user manager's environment:
a unit starts from that environment and `--setenv` only adds to it, so
BLUT reads it (`systemctl --user show-environment`) and unsets
(`UnsetEnvironment=`) each variable the unit is not given, in either mode.
Those systemd sets to describe the unit itself (`INVOCATION_ID`,
`JOURNAL_STREAM`, …) are left to it. A unit is not started when that
environment cannot be read. A variable the manager gains between the read
and the start is not unset.

## 16. Test overrides

| Variable | Effect |
|---|---|
| `BLUT_ADMISSION_DIR` | admission state directory |
| `BLUT_BROKER_CONFIG` | `broker.toml` path (a missing file means none) |
| `BLUT_SYSTEMCTL` | the `systemctl` program for job-unit queries |
| `BLUT_BOOT_ID` | the boot id recorded in leases and `launch.json` |
| `BLUT_SSH_PROGRAM` | the `ssh` program (#144) |
| `BLUT_REQUIRE_SYSTEMD_LIVE`, `BLUT_REQUIRE_FREEZER_LIVE`, `BLUT_REQUIRE_GPU_LIVE`, `BLUT_REQUIRE_SSH_LIVE`, `BLUT_REQUIRE_S3_LIVE` | make the matching live test fail instead of skip |

## 17. Sections the packages fill in

### Command DAG TOML

`blut run FILE.toml` runs a file of command nodes; `blut run -- PROGRAM
[ARGS...]` runs one command in the current directory. Both go through the
same typecheck and launcher as `plan run`, so the job directory holds
`planspec.json` and `launch.json`, and `--dry-run` prints the PlanSpec
instead of running it.

```toml
version = 1                      # required

[defaults]                       # optional; every key is optional
cwd = "."                        # relative to the file's directory
env = { RUST_LOG = "info" }
env_pass = ["GITHUB_TOKEN"]      # names; values come from the caller
needs = "cpu=2,ram=4G"
timeout = "30m"                  # units required
retry = 2                        # attempts, counting the first

[[node]]
id = "build"                     # [a-z0-9_-]+, unique
run = ["cargo", "build", "--release"]
outputs = ["target/release/app"]

[[node]]
id = "test"
sh = "cargo test 2>&1 | tee test.log"
after = ["build"]
inputs = ["target/release/app"]
```

Node keys:

| Key | Meaning |
|---|---|
| `id` | the node's name, used in messages |
| `run` / `sh` | exactly one: an argv, or a `/bin/sh -c` script (refused on Windows) |
| `after` | ids this node waits for |
| `needs` | resources (`cpu=4,ram=16G,gpu=1,vram=10G`); a GPU need makes the node `command_gpu` |
| `launch`, `cache` | the PlanSpec node fields (`cache = "auto"` or `"never"`) |
| `timeout` | soft limit, which cancels the node; the hard limit is 30 s later |
| `retry` | a number of attempts, or a `RetryPolicy` table |
| `inputs`, `outputs` | paths relative to `cwd`; a missing input refuses the node, a missing output fails it |
| `env`, `env_pass`, `cwd` | as in `[defaults]` |
| `toolchain` | probe commands, such as `rustc -Vv`, whose stdout is part of the node's cache key (see Cache) |
| `label` | the display label (default: the command, cut to 80 characters) |
| `effect` | `at_least_once` (default), `idempotent` or `at_most_once`; `pure` is refused |
| `success_codes` | exit codes that count as success (default `[0]`) |

A node's `env` and `env_pass` add to the defaults; its `needs`, `timeout`,
`retry` and `cwd` replace them. `cwd` and `success_codes` are additions to the
keys the plan listed.

Lowering refuses, naming the node and its line: a missing or other
`version`, an unknown key, a bad or duplicate id, an `after` id that names no
node, a dependency cycle (printed as a path) and `effect = "pure"`. Nodes are
ordered topologically with ties broken by file order, the order the executor
itself uses, so a node's index in `logs/<idx>-command/` and in `blut dag` is
its position in that order.

A command runs under the host's containment backend with a clean
environment: `PATH`, `HOME`, `USER`, `LANG` and `TMPDIR` (plus `SYSTEMROOT`,
`COMSPEC` and `PATHEXT` on Windows) from `blut`, then the `env_pass`
variables, then `env`. `command_gpu` sets `CUDA_VISIBLE_DEVICES` to the
devices it was granted. `env_pass` values never reach the PlanSpec,
`launch.json` or anything else `blut` writes. Each attempt writes
`stdout.log`, `stderr.log`, `exit_code` and, when outputs are declared,
`outputs.json` (path, size and SHA-256 of each) under
`logs/<idx>-<stage>/attempt-<n>/`. A node that declares outputs is cached
(see Cache). `blut run` copies each command's output to its own as it
arrives, and `blut logs JOB` prints the latest attempt's logs again:
`--stage` picks a node by index, stage name, label or id, `--tail N` keeps
the last lines, `--json` prints one object per line and `--follow` waits for
more until the job ends.

A failed node in a file stops only the nodes that depend on it: each reports
`stage_upstream_failed` (`upstream_failed` in `blut dag`), the other branches
run to the end, and the run exits 1 naming the failed nodes. `--fail-fast`
cancels everything at the first failure instead. A node not admitted within
`--wait`, a cancellation and an advisory stage keep their own paths. The
single-command form is always fail-fast and exits with the command's own
code.

### Ledger

`broker::ledger` (P138-ledger). Every blut process that launches work on a
host with a `broker.toml` admits each plan node through the same files under
the admission state directory (section 7). There is no daemon: the waiting
process polls.

- `ledger.lock` is flocked only while a process decides: it collects dead
  entries, reads the tickets and leases, and admits or holds its own ticket.
- A waiting node is a ticket, `tickets/<enqueued_ms>-<job>-<node>.json`,
  whose `.lock` the waiting process holds. An admitted node is a lease,
  `leases/<lease_id>.json`, with its own `.lock`. Both record the pid, boot
  id, host, class and needs. A ticket also records the holds of earlier
  layers (ambient rules, pause); a lease records the GPU devices and legacy
  slots it holds.
- An entry is alive while its `.lock` is held, or while a systemd unit
  recorded for its node still runs for its job (`systemctl --user show`
  through `$BLUT_SYSTEMCTL`; an error counts as no unit). A driver killed
  with SIGKILL frees its lease at once, unless its unit still runs.
- Dead entries of the current boot are removed by the next decision or by
  `blut queue gc`. Entries of an earlier boot are kept for recovery and never
  count. The next process that files the same job and node adopts an
  earlier boot's ticket, with its place in the queue.
- `events.jsonl` gets an `admit`, a `hold` (once per change of a node's hold
  set) and a `release` record, each with `at_ms`. It moves to
  `events.jsonl.1` at 8 MiB.

Capacity: `cpu` is `available_parallelism` cores, `ram` is MemTotal less
`[queue.admission] reserve` (2 GiB), `gpu` the probed devices;
`[queue].capacity` overrides each. Only the gated resources count: GPU
devices and pools always, `ram` unless `[queue.admission]` (or
`[queue.class.<class>.admission]`) turns it off, and `cpu` only where it
turns that on (HOST_SCHEDULING.md, owner decisions of 2026-12-19 and
2026-12-26). With the capacity probed, memory in use outside BLUT's leases
counts against `ram` too (docs/PARTICIPATION.md P14). An ungated need is
recorded but never held or refused. IO is not an admitted
resource: a node's `io` weight is passed as systemd `IOWeight=`
(P138-slices), which has no effect unless the block device uses the BFQ
scheduler or the cgroup iocost controller is configured (`io.cost.qos`). On
the reference host both NVMe drives use scheduler `none` and `io.cost.qos` is
empty, so there it changes nothing.

Order: class rank (interactive, ci, batch), less one rank per
`age_step_secs` waited (300 by default, so a batch ticket can be overtaken
by later interactive work only during its first two steps), then arrival.
A node is admitted all-or-nothing. With `backfill` (the default) a node
behind others starts only if it still fits after reserving the needs of every
ticket ahead of it that no earlier layer holds, so it never delays them. A
ticket an earlier layer holds keeps its place and reserves nothing.

Holds: `capacity.cpu` and `capacity.ram` (only while gated), `capacity.gpu`
(reading: in use, limit: capacity), `pool.<name>` (slots in use, limit: slots) and
`queue.order` (`behind N higher-priority node(s)`). A node whose needs exceed
the whole capacity, or that names a pool `broker.toml` does not declare, is
refused.

GPU: a GPU lease takes the lowest free device indices whose
`scheduler-gpu-<i>.lock` it can take, and the node runs on those devices.
With `legacy_gpu_lock` (the default) the ledger's GPU leases also share the
box-wide `scheduler.lock` under the holder name `blut-ledger`, so a blut that
predates the ledger sees the GPU held. The first process takes it and later
ones share it. The last process to drop its GPU lease removes it, or hands it
to another process that still holds a ledger GPU lease. While any other live
holder has `scheduler.lock`, GPU nodes are held with `capacity.gpu` -
`held by a pre-ledger blut (scheduler.lock)`. Remaining gap: after a holder
is killed with SIGKILL the lock names a dead pid, which the next checker
treats as free. Until the next ledger GPU admission takes it again, a blut
that predates the ledger could take the GPU.

Pools: `[pools.<name>] slots = N`. With `legacy_flock_dir` (for example
`"${XDG_RUNTIME_DIR}/heavy"`, the one piece of state outside the admission
directory) a lease also flocks one free `<legacy_prefix><i>` file per slot
(`i` from 1; the prefix defaults to `<name>-slot`). `heavy` then sees blut's
slots taken, and slot files `heavy` holds count as used. Slot files are never
deleted.

`blut queue pools [--json]` prints each pool's slots, ledger use and legacy
use. `blut queue gc [--dry-run]` removes (or lists) the dead entries of this
boot.

### Launch

`cli::launch_options` (P138-ledger). Every launch (`plan run`, `blut run`,
`recipe run`, `hpo run`, `plan resume`) settles its options against the host
before it starts:

- class: `--class`, else `interactive` when stdin is a terminal, else
  `batch`;
- default needs: `--needs` plus one slot of each `--pool`, given to every
  node that declares no needs of its own. A `--pool` that `broker.toml` does
  not declare is an error;
- wait: `--wait`, else unlimited for interactive work and 6 h for ci and
  batch; `0` tries once;
- slice: the class's `[queue.slices]` entry, which every node of the launch
  runs in (P138-slices enforces it);
- host admission: the layers `broker.toml` configures.

`launch.json` records the settled class, needs and wait, so `plan resume`
admits the job as it was launched.

With the ledger active a launch does not take the job-wide `scheduler.lock`:
each GPU node's ledger lease takes its devices and shares the box-wide lock
instead. The tenant RAM reservation (`broker/tenant_quota.rs`) is still
taken once per launch and stays authoritative. With `[queue.admission] ram`
on (the default), the ledger admits each node's footprint against the
host's capacity, a separate account, so nothing is counted twice. Without a `broker.toml` a launch runs exactly as
before.

### Rules

`[[rules]]` in `broker.toml` declares ambient admission rules (#139). Each rule
compares one host reading against a limit; while the reading is on the wrong
side, nodes of the classes the rule applies to are held, and the hold names the
rule, the reading and the limit:

```text
held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB) - a training process holds the GPU
```

The rules layer (`broker::rules::admission`) runs before the ledger, files
nothing and re-reads every 5 s while a node waits. Live readings are reused for
that interval, so many waiting nodes share one `nvidia-smi` call.

| Key | Meaning |
|---|---|
| `name` | Required, unique. Holds report it. |
| `metric` | What to read (below). |
| `cmp` | `"<="`, `"<"`, `">="` or `">"`: the comparison that admits. |
| `limit` | A number, or `{ per_core = N }` (N times the CPU count). |
| `credits` | `[{ metric, scale = 1, on_unknown = "hold" \| "zero" }]`: each adds `scale x reading` to the limit. |
| `reason` | Shown after each hold. |
| `classes` | `["interactive", "ci", "batch"]`; empty (the default) means every class. |
| `on_missing` | `"hold"` (default) or `"admit"` when the reading does not exist here. |
| `on_error` | `"hold"` (default) or `"admit"` when the reading exists but cannot be taken. |

Effective limit = `limit` (times the CPU count for `per_core`) + the sum of
`credit reading x scale`. A credit that cannot be read holds the node, or with
`on_unknown = "zero"` counts as 0. When a `per_core` limit cannot get the CPU
count, `on_missing`/`on_error` decide as for the reading itself.

| Metric | Unit | Missing when | Error when |
|---|---|---|---|
| `"ram_available_gib"` | GiB | not Linux | `/proc/meminfo` unreadable |
| `"load1"` | | not Linux | `/proc/loadavg` unreadable |
| `"load1_per_core"` | | as `load1` | as `load1` |
| `{ disk_free_gib = { path = "..." } }` | GiB | the path does not exist; not Unix | `statvfs` fails |
| `"gpu_largest_proc_mib"` | MiB | no `nvidia-smi` | `nvidia-smi` fails, times out or prints a non-number such as `[N/A]` |
| `"gpu_used_mib"` | MiB | no `nvidia-smi` | as above |
| `{ command = { argv = [...], timeout_secs = 10 } }` | | the program does not exist | non-zero exit, timeout (the command is killed), or stdout that is not a number |

`gpu_largest_proc_mib` is the largest single compute process
(`--query-compute-apps=used_memory`), 0 when none runs; `gpu_used_mib` is the
used memory of the busiest device. `disk_free_gib` is the space unprivileged
users may use (`statvfs` available blocks times the fragment size). A `command`
runs without a shell; site-specific readings are `command` metrics, never engine
code.

Loading `broker.toml` rejects, naming the rule, an unknown key, an unknown
metric, a wrong type, a duplicate name, an empty `argv`, `timeout_secs = 0` and
an incomplete rule: one without `metric`, `cmp` or `limit` fails to load with a
message naming each missing key.

`blut queue rules`:

- no flags: list the rules;
- `--explain`: read every rule and print the reading, the effective limit, the
  verdict and a note (how the limit was computed, why a reading was missing);
- `--eval`: exit 0 when a node of `--class` would be admitted now, 1 (with the
  holds as the error) when a rule holds it;
- `--class interactive|ci|batch` (default interactive), `--all` (also show
  rules for other classes), `--json`;
- `--readings FILE`, or `$BLUT_ADMISSION_READINGS`, takes the readings from a
  JSON file instead of the host. The admission layer reads
  `$BLUT_ADMISSION_READINGS` too, again on every poll.

A readings file maps reading keys to a number, `{"missing": "why"}` or
`{"error": "why"}`. Keys are the metric names, `disk_free_gib:<path>`,
`command:<argv joined by spaces>` and `cpu_count`. A key the file lacks reads as
missing (`load1_per_core` is derived from `load1` and `cpu_count` when absent).
The `readings` object of `--explain --json` output is a readings file, so a
live check can be replayed.

#### From `interlock.sh` to rules

A CI host's `interlock.sh` (the installed copy, which credits running CI
containers) answers "is it safe to start a CI job now?" with four gates. Each
becomes a rule; these thresholds are that host's, an example and not engine
defaults.

| Gate in `interlock.sh` | Rule | Unreadable |
|---|---|---|
| free RAM: `MemAvailable` >= `CI_MIN_FREE_RAM_GB` (12) | `free_ram`: `ram_available_gib >= 12` | refuses: the default `hold` |
| GPU: largest compute process <= `CI_MAX_GPU_USED_MB` (6144) | `gpu_trainer_resident`: `gpu_largest_proc_mib <= 6144` | no `nvidia-smi` is idle: `on_missing = "admit"`; failing is unknown: `on_error = "hold"` |
| load: `load1` <= cores x `CI_MAX_LOAD_RATIO` (3.0) + CI containers x `CI_RUNNER_CPUS` (6) | `load`: `load1 <= { per_core = 3.0 }`, credit `command` (count of CI containers) x 6 | unreadable load is skipped: `on_missing = on_error = "admit"`; a failing `podman` counts 0: `on_unknown = "zero"` |
| disk: free >= `CI_MIN_FREE_DISK_GB` (30) on each of `CI_DISK_PATHS` | one rule per path: `disk_free_gib >= 30` | a missing path is skipped: `on_missing = "admit"`; unreadable refuses: `on_error = "hold"` |

```toml
[[rules]]
name = "free_ram"
metric = "ram_available_gib"
cmp = ">="
limit = 12
reason = "a job that starts must be able to reach its 12 GB memory cap"

[[rules]]
name = "gpu_trainer_resident"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
on_missing = "admit"
on_error = "hold"

[[rules]]
name = "load"
metric = "load1"
cmp = "<="
limit = { per_core = 3.0 }
credits = [{ metric = { command = { argv = ["sh", "-c", "podman ps --filter 'name=^lamquant-ci-' --format '{{.Names}}' | grep -c . || true"], timeout_secs = 5 } }, scale = 6, on_unknown = "zero" }]
reason = "the box is thrashing"
on_missing = "admit"
on_error = "admit"

[[rules]]
name = "disk_containers"
metric = { disk_free_gib = { path = "/home/ci/.local/share/containers" } }
cmp = ">="
limit = 30
reason = "jobs die mid-step on a full disk"
on_missing = "admit"
on_error = "hold"

[[rules]]
name = "disk_host_runner"
metric = { disk_free_gib = { path = "/home/ci/.local/share/lamquant-ci-host-runner" } }
cmp = ">="
limit = 30
reason = "jobs die mid-step on a full disk"
on_missing = "admit"
on_error = "hold"
```

Paths are taken as written (`$HOME` and `~` are not expanded).

`blut queue rules --all --class ci --explain` is the counterpart of
`interlock.sh --explain`, and `blut queue rules --eval --class ci` of its exit
status. They differ in three small ways:

- the script truncates free RAM to whole GiB and `df -BG` rounds free disk up;
  rules compare the unrounded GiB;
- the script counts `[N/A]` process memory as 0; the rule reads it as an error,
  which holds under `on_error = "hold"`;
- `nproc` honours CPU affinity; the CPU count here
  (`available_parallelism`) also honours a cgroup CPU quota.

`CI_MAX_LOAD_RATIO=off` corresponds to leaving the `load` rule out.

### Pause

`blut pause <job> [--node N] [--reason TEXT]` freezes a job, or one node of
it, through systemd's cgroup freezer, and `blut resume` thaws it. A paused
node keeps every admission it holds. Neither command applies RBAC, like `blut
cancel`.

Pause, in order:

1. The freezer self-test. A throwaway `systemd-run --user --slice=<slice>
   sleep 30` unit is frozen, checked frozen, thawed, checked running and
   stopped. The slice is `[queue] freezer_selftest_slice` in `broker.toml`,
   default `blut-selftest.slice`. The outcome, pass or fail, is cached in
   `<admission_state_dir>/freezer_selftest.json` per boot id, `systemctl
   --version` and slice; delete the file to test again. A failed self-test
   refuses the pause. Off Linux there is no freezer, and pause is refused.
2. The records, one per node, `<admission_state_dir>/pause/<job>/<node>.json`
   with `paused_unix_ms`, `by` (`user@host`), `reason` and `units`. A whole-job
   pause covers every unfinished node of `plan.json` and every unfinished node
   with a recorded unit; nodes added later at run time are not covered.
3. The freeze: `systemctl --user freeze` of every live unit of the job (or of
   the node, from `systemd_units_by_node`), read back with `show -p
   FreezerState`. The unit records are read again until two reads in a row
   find nothing new, so a node that started just before the records were
   written is frozen too. A unit that cannot be frozen rolls back the whole
   pause.

The records come before the freeze, so every node that starts later sees
them:

- a node that has not been admitted waits at a gate before its admission,
  holding no lease. With host admission its ticket is filed first, so it
  keeps its place in the queue. It reports `stage_held` with rule `paused`
  and the record's reason, and once unpaused either host admission's own
  events follow or, without host admission, `stage_admitted` with no grant;
- a running node reports `stage_paused` (with the reason) and, once
  unpaused, `stage_resumed` (`paused_ms`). Its soft and hard timeouts do not
  count paused time and do not fire while it is paused. The plan deadline is
  wall-clock and still applies;
- a process a paused node starts waits in `pause::wait_until_unpaused` before
  it is placed.

Every record read is a poll, at most once a second per node. `blut jobs`
shows a live job with any record as `paused`.

What is not frozen: a stage that runs inside the BLUT process (no unit of its
own) keeps running, and `blut pause` warns about it; only a process it starts
later waits. Remote nodes are not frozen. A frozen node keeps its RAM, VRAM
and any locks it holds; peers and watchdogs of the workload see a jump in
wall-clock time on thaw. systemd thaws a unit before any job against it, so
`systemctl --user stop` or `restart` of the unit by hand ends its freeze.
Pause records survive a reboot; frozen processes do not (P142-durable).

`blut resume` thaws the live units first and then removes the records, so
a waiting node starts only once its units run again. `blut cancel` thaws a
job's units before it stops them and removes its pause records. `blut plan
resume` of a paused live job says `job <id> is paused; run blut resume <id>`.

Every `systemctl` call here goes through `$BLUT_SYSTEMCTL` when set; with it
set the self-test starts no unit and asks the shim for the states.
`BLUT_REQUIRE_FREEZER_LIVE=1 cargo test --test pause_records` runs the live
self-test.

The first plan run on a host creates the admission state directory: every
node checks for its pause record there.

### Recovery

A reboot ends every blut process and every unit it started. What survives is
on disk: the job directory, the host-queue tickets and the pause records. A
job's `driver` record now ends in `boot=<boot id>` (`<pid>[ <start time>]
boot=<id>`; older records without it still read), so a job whose state still
reads `running` and whose driver ran in an earlier boot is recognised as one
a reboot interrupted. A record without a boot id, written by an older blut,
is not.

`blut queue recover [--dry-run] [--json]` decides, for every such job:

| decision | when | what happens |
|---|---|---|
| `requeue` | no node was running | the job resumes; each waiting node's ticket is adopted with its `enqueued_ms`, so it keeps its place |
| `restore-paused` | a node has a pause record | the job resumes; the record stays, so the node waits at the pause gate until `blut resume` |
| `relaunch` | a node was running and may run again | the job resumes; the node runs again, an ML stage from its newest checkpoint |
| `fail` | an at-most-once node already started | the job is marked failed: `interrupted by reboot: node <idx> (<label>) is at-most-once` |
| `skip` | the job cannot be resumed from here | nothing; the reason says what to run instead |

A node "already started" when it was running or frozen when the job stopped,
or finished without a result in the cache (its stage does not cache it, or
the node says `cache = "never"`). "May run again" is
`StageSemantics::may_rerun`: true for pure, idempotent and at-least-once
effects, false for at-most-once. A node that waited for admission never
started. A node that failed is run again, as `plan resume` always did.

A job that resumes is relaunched as `<binary> plan resume <job>` in a
transient user unit: `systemd-run --user --unit=blut-recover-<job> --collect`.
`<binary>` is the one `launch.json` names, which has the registry the job ran
with; when it is gone the job is skipped. The relaunched process gets the
state variables of `blut schedule install`'s allow-list plus
`BLUT_ADMISSION_DIR`, `BLUT_BROKER_CONFIG`, `XDG_STATE_HOME`, `PATH`, `HOME`
and `BLUT_BOOT_ID`, and otherwise the user manager's environment: an
`env_pass` variable that only the launching shell had is not there. Each job
recovery failed or relaunched gets a `recovery.json` (decision, message, boot
id, time). `--dry-run` writes nothing. Recovery is one-shot: it is safe to
run again, since a resumed job's driver record names the current boot.

Semantics are read by compiling the job's `planspec.json` (or, for a recipe
job, its `recipe.json`) against the recovering binary's registry. When that
fails, a PlanSpec job is still relaunched, because its resume checks again in
the binary that launched it; a recipe job is skipped, because the recipe
resume has no such check. Install the unit from the binary that launches
your jobs.

`blut plan resume` of a `plan run` or `blut run` job (one with
`planspec.json` and no `recipe.json`):

1. checks `planspec.json` through the gate `plan check` and `plan run` use;
2. refuses when `launch.json`'s code identity is not this binary's: `code
   changed since launch; start a new run`. A job without `launch.json` is
   refused the same way;
3. refuses when an at-most-once node already started. A job whose state
   still reads `running` is then marked failed with the message above
   (`interrupted:` instead of `interrupted by reboot:` when its driver died in
   this boot); a finished job keeps its state;
4. runs the plan again in the same job directory under the recorded launch
   options, through the same admission and scheduler lock as `plan run`.
   Finished nodes whose stage caches them are cache hits; the others run
   again.

`blut queue install-recovery` writes
`$XDG_CONFIG_HOME/systemd/user/blut-recover.service` (`~/.config/...` by
default):

```ini
[Unit]
Description=blut: resume queued and paused jobs after a reboot

[Service]
Type=oneshot
Environment="LAMU_TRAIN_JOBS_DIR=/data/jobs"
ExecStart='/home/me/.cargo/bin/blut' queue recover

[Install]
WantedBy=default.target
```

with one `Environment=` line per state variable set in the installing shell.
It prints how to enable it (`systemctl --user daemon-reload && systemctl
--user enable blut-recover.service`); it enables nothing itself. The unit
runs when the user manager starts, at login. To run it at boot, before
anyone logs in, the user needs lingering (`loginctl enable-linger $USER`),
which an administrator turns on; blut never runs `loginctl`.

### Estimates

Every finished node leaves one duration sample, keyed by repository and
workload (its label, else its stage name), in
`<admission_state_dir>/history/durations.jsonl`. `blut queue history` lists
them; `blut queue estimate` says when each live job and its open nodes should
start and finish. It plays the queue forward from now with the ledger's own
admission policy and the median duration of each workload; the 80th
percentiles give the upper figure. A workload needs 3 samples. With fewer, the
times that depend on it are lower bounds, and a node held by a rule or a pause
has no time at all. API.md "Estimates (#141)" has the details and the library.

Per node (0.4, docs/PARTICIPATION.md P8): a sample
of a node that ran here also records this machine's node identity (the p2p
mesh identity if one existed when it was first chosen, else a host id; kept
in `node.json`). `blut queue estimate --node local|ID` estimates each
duration from that node's own runs, and when it has too few, from every
node's runs scaled by the speeds `blut node calibrate` measures: a few
seconds of a fixed, deterministic, single-thread CPU workload. Samples from
before node identities are still read, as this machine's when they name no
other host.

Per profile (0.4, docs/PARTICIPATION.md P8): a sample also records the
participation profile in force on its node when the node was admitted
(`profile`; `unknown` when none was recorded). An estimate for a node under a
profile counts that node's runs under it first, then its runs under
`unknown`, then its runs under every profile, then every node's as above.
Lines from before profiles were recorded read as `unknown`, and the first
ingest after the upgrade writes it into them, once.

### Cache

A node's cache key is `sha256(stage name, schema, input hash, code identity,
canonical args)`. A stage that sets `RESOLVES_CACHE_EXTRAS` also reports
`NodeCacheExtras` before its lookup: environment variables, toolchain
versions and input files, each as a digest. The executor folds their digest
into the canonical args, so a change to any of them is a miss. Raw values
never reach a key, the cache or a log: the stage hands over digests only.

Downstream nodes see the change too when the node is nondeterministic,
because a nondeterministic node passes on a fingerprint of its canonical
args. A deterministic node passes on the content hash of its output instead,
so when it reruns and produces the same bytes its downstream nodes stay
cached.

A seeded node (its stage declares `Determinism::Seeded`) is also keyed on the
seed its plan is bound to with `CompiledPlan::with_seed`, appended after the
partition, and its stage reads that seed from `StageContext::seed`. Two seeds
are two entries; the plan's unseeded nodes keep their keys. A seeded node
passes on its output's content hash, as a deterministic node does. A plan
bound to no seed gives its seeded nodes no seed and no seed in their keys.
A sub-plan the run spawns (a control policy's `Spawn`: HPO, PBT, TPE) is bound
to the run's seed too, unless the policy bound it to a seed of its own. A
stage that declares `Seeded` must also declare `DETERMINISTIC = true`; should
one not, the executor still folds its seed into the fingerprint it passes
downstream, and the semantic adapter refuses it.

A seeded node with a bound seed is never placed on another machine: the SSH,
p2p and cloud wires carry its args and input but not its seed. Under
`launch = "auto"` or an unpinned p2p dispatch it runs here. Under
`launch = "ssh:..."`, `launch = "p2p"` or `--launcher cloud`, which promise
another machine, the node fails rather than run anywhere without its seed.

The extras are resolved again once the node is admitted, just before its
program starts, and once more when the program has ended (#179). An input
edited while the node waited in the queue gives it the new content's key:
the node looks the cache up again under that key, and a hit gives its
admission lease back without running. If anything changed while the program
ran, its output is kept but not cached, a warning names each changed input,
`env` or `toolchain` entry, and downstream nodes get the output's content
hash instead of the fingerprint. A node served at its first lookup resolves
the extras once; a node that runs resolves them three times, plus once per
retry. For a command node each resolution reads every declared input.

Tiers, searched in order:

1. the global cache, with `--shared-cache`;
2. the job's own cache;
3. the remote tier named by `BLUT_REMOTE_CACHE`, if set.

A remote hit is copied into the local write tier. `stage_skipped` says which
kind of tier served the hit, in `tier`: `local` or `remote`.

`BLUT_REMOTE_CACHE` picks a store backend by the scheme of its value:

- a backend the binary registered for that scheme
  (`Catalog::register_store_backend`); store backends are registered in
  code, never loaded at run time;
- otherwise a plain path or `file://` URL opens a directory, keys under
  `<path>/cache` (`cache/<tenant>` for a tenant);
- otherwise `s3://bucket/prefix` uses the engine's built-in S3 support (feature
  `s3`), with credentials from `AWS_*` only.

Two ways serve `s3://bucket[/prefix]`: that engine feature, or the sidecar
crate `blut-store-s3` (`crates/blut-store-s3`, not on crates.io), whose
`S3Backend` a binary registers with `Catalog::register_store_backend`. The
sidecar keeps the network client out of the engine, takes precedence when both
are present, and reads its endpoint and credentials from `AWS_*` only. Both
write the same envelope and layout with create-only PUTs, so binaries built
either way can share a bucket.

The tier is probed once at launch, so an unreachable store fails the launch
before any node runs. A backend is a `StoreBackend` that opens a
`RemoteTier`, five calls over content-addressed keys.
`store_backend::conformance::run_conformance` is its contract; a backend
crate runs it from its own tests.

A corrupt entry is a miss, never a wrong result. Every read is checked
against its address: the invocation record must name its key, and the
content object must name its content id and restore with its recomputed
hashes matching. A corrupt local entry is moved to
`<cache_root>/quarantine/<id>-<unix_ms>`, where it stays for inspection and
can be deleted at any time. A corrupt remote entry is deleted if the store
allows it. The node then runs and publishes a fresh entry. The log line is
`quarantined corrupt cache entry <id>`, without the payload.

#### Command nodes

A command node is cached when it declares `outputs`, every declared input
exists, no input or output is a glob pattern (globs are not supported yet)
and every `toolchain` probe succeeds; `cache = "never"` turns it off. Before
the lookup the node resolves its extras:

- `env`: a digest of each `env` value and each `env_pass` value, by name. An
  `env_pass` variable that is not set keys as `unset`. Other variables of the
  caller's environment (`PATH`, `HOME`, `LANG`) are not keyed: declare a
  variable that changes the result.
- `toolchain`: the SHA-256 of each probe's stdout. A probe is split on
  whitespace and run without a shell, in the node's `cwd` with its
  environment, for at most 60 s. Its result is reused within one `blut`
  process while the command line, directory, environment and the program
  file (size and modification time) stay the same. A probe that fails or
  exits non-zero makes the node uncacheable, with a warning.
- `input_digests`: the SHA-256 of each declared input file. A directory is
  walked in sorted order, hashing each entry's relative path, type and
  content; a symlink inside it is hashed as its target and not followed.

The node's spec is its args, so its command, `cwd`, node id and declared
paths are part of the key as well: a renamed node is another key. When `cwd`
is inside a git repository (the nearest ancestor that holds a `.git`
directory or file, as a worktree has), the key holds `cwd` relative to that
root (`cwd_in_repo`) instead of the absolute path, so the same repository
checked out at another path hits. Outside a repository the absolute `cwd` is
kept, and a copy at another path is another key. An entry stored under one
form is not found under the other: the node runs once and is stored again;
nothing fails. The key still trusts the declared inputs: two repositories
with the same relative `cwd`, command and inputs share a key, even when the
command reads files it does not declare.

After the command exits, its outputs are captured into the node's output
(`CommandOutput.blobs`: path, mode `0o644` or `0o755`, bytes; sorted by
path) when they total at most 256 MiB and hold no symlink. Larger outputs
are recorded without bytes, and a hit on them runs the node again. On a hit
every output is written back through a temp file and a rename, and checked
against the SHA-256 recorded when it was produced; a file already holding the
same bytes is left as it is. Any mismatch (a stale extra file in an output
directory, say) runs the node instead. A hit writes
`logs/<idx>-<stage>/cache_hit.json`, `{"tier": "local" | "remote",
"restored": <files>}`.

`blut run` uses the job's own cache and `BLUT_REMOTE_CACHE`, so a second
`blut run` of the same file hits only through a remote tier. `blut run
--shared-cache` uses the global
cache as `blut plan run SPEC --shared-cache` does: lookups try it first and
results are written there.

### SSH

`blut node-exec` runs one plan node that another host sent. It is an internal
transport and not listed in `blut --help`. The submitter starts it with one `ssh` process per call and no resident master:

```text
<ssh> -o BatchMode=yes -o ControlMaster=no -o ControlPersist=no [-p PORT] [-i KEY] [user@]host -- '<blut_bin>' 'node-exec'
```

`<ssh>` is `$BLUT_SSH_PROGRAM`, else `ssh`. sshd runs the remote command
through the login shell, so each word is single-quoted for a POSIX shell (a
`'` becomes `'\''`). A host or user that is empty, starts with `-` or holds
whitespace is refused before anything runs. `blut_bin` defaults to `blut`; a
non-interactive ssh session often lacks `~/.cargo/bin` on `PATH`, so give the
absolute path. The argv holds only the host, user, port, key path and that
command: the request travels on standard input, and no environment is
forwarded.

The protocol is one JSON object per line in each direction:

```text
submitter -> remote   {"type":"hello","code_identity":"<hex>","protocol":1}
                      {"type":"node_exec_request","job_id":..,"node_idx":..,"stage":..,"args":..,
                       "input":"<hex>","needs":..,"class":..,"timeout":..}
remote -> submitter   (an empty line)
                      {"type":"hello_ack","code_identity":"<hex>"}
                      {"type":"event","event":{..}}            any number
                      {"type":"result","output":"<hex>","content_id":".."}
                   or {"type":"error","message":".."}
```

`input` and `output` are the hex of the bincode of a stored artifact: the
typed handle and every backing byte, so neither side needs the other's paths.
A request without `input` runs on the graph input `()`. The submitter skips
every output line that is not a protocol message, so login banners do no
harm. Different code identities refuse the node, naming both digests; so does
another protocol version. The submitter keeps the remote's standard input open
until it has the result: the end of input before then cancels the node.
Cancelling on the submitter closes that input, so `node-exec` stops the node
and its unit itself; its `ssh` process is killed only if it has not exited
10 s later.
`node-exec` exits 0 after a result and 1 after an error.

The remote host admits the node itself: `node-exec` composes its admission
from that host's `broker.toml` (rules and ledger), so the node waits in that
host's queue and runs in that host's slice for its class. It runs as a
one-node plan in a job directory of its own, `<jobs_dir>/<job_id>.n<node_idx>`
(`.1`, `.2`, ... when that exists), with its own `status.jsonl`. A stage whose
placement says restricted data is refused there too, whatever the submitter
decided. A GPU stage gets a scheduler over that host's GPUs.

On the submitter, each remote event is re-emitted with the submitter's node
index. The remote's `stage_begin`, `stage_end`, `stage_failed`,
`stage_skipped`, `stage_pruned`, `stage_upstream_failed` and `stage_placed`
are not, because the submitter's executor reports those itself. Every hold
reason without a host gets the target's, so a remote hold reads `held by
<rule>: ... on <host>`. A transport failure (ssh could not connect, `blut` is
missing, the remote ended without an answer) is retryable and carries the exit
code and the end of the remote's standard error; a refusal or a stage failure
there is not.

`node-exec --probe` reads one `{"needs":..,"class":..}` line and answers
`{"code_identity":..,"host":..,"verdict":"admit"|"hold"|"refuse",..}` with
what that host's admission says now. It takes no lease and leaves no ticket.

A node's typed input and output travel in the conversation. The only files
copied are a git checkout a command node asks for with `sync = "git"` (see
Placement).

Tests stand in for ssh with `tests/fixtures/ssh/fake-ssh.sh`, which drops
every option up to `--` and runs the rest through `sh` on the same host. A
real second host is checked by hand and recorded in
`docs/DISTRIBUTED_VALIDATION.md` (P144-route).

#### Placement

A plan node's `launch` (a PlanSpec node field; `launch = ".."` in a command
DAG TOML) says where it may run (P144-route):

| `launch` | Where the node runs |
|---|---|
| none, `local` | this host, as before |
| `ssh:h1,h2` | the first listed host whose own admission admits it now |
| `auto` | this host if its admission would start the node now, else the first configured host that admits it now, else this host (in its local queue) |
| `p2p` | a peer, through the p2p adapter (`--features p2p`); without a peer that takes it the node fails |

The hosts are the `[hosts.<name>]` tables of the submitter's `broker.toml`:

```toml
[hosts.gpu-box]
ssh = "me@gpu-box.lan"                # [user@]host; default: the table's name
port = 2222                           # default: ssh's own configuration
identity = "~/.ssh/id_ed25519"        # passed with -i; default: ssh's own
blut_bin = "/home/me/.cargo/bin/blut" # default: blut on the remote PATH
```

A name is ASCII letters, digits, `.`, `_` and `-`. Unknown keys are an error,
and so is a destination ssh could read as an option. `address` is read as
another name for `ssh`.

To place an `ssh:` node, the submitter asks each listed host in order with
`node-exec --probe`, which takes no lease. The node goes to the first host
that admits it. While none does, the node is held here: `stage_held` carries
one reason per held host, with `kind: "host"`, the host's name, and the
remote rule, reading and limit (`held by free_ram: 4G (limit >= 12G) on
gpu-box`). An unreachable host holds the node with the rule `ssh`. The hosts
are asked again every 5 seconds. That wait counts against `--wait`, and its
clock starts at the first probe; `--wait 0` asks once, and a node still held
fails with exit 75 and its holds. These fail the node instead of holding it:

- a name that `broker.toml` does not configure, or no `[hosts]` at all;
- a host that refuses the node;
- a host that runs other code (its code identity differs).

`auto` takes one round and never holds a node for a remote host. It first
asks this host's own admission: the in-process envelope and, when a
`broker.toml` is active, the host admission layer. If both would admit the
node now, it runs here. Otherwise the configured hosts are asked in name
order, and the node goes to the first that admits it, or stays here when
none does.

With run history of the node's workload (PT-PLACE), `auto` picks the
earliest estimated finish among this host and the hosts that admit the node
now. On a tie, the machine whose admission runs the fewest nodes now wins:
this host counts the live leases of its ledger, and an SSH host reports its
own in the `node-exec --probe` answer (`running`). A host is asked only
when it could win: an earlier finish, or a tie while this host already runs
work. Concurrent work therefore spreads over equal hosts instead of all
staying here. A host whose probe does not report the count (an older blut,
or no ledger) counts as running nothing.

A node is placed on another host only when its data may leave this one. A
node stays here under `auto`, and fails under `ssh:`, when its stage handles
restricted data, its tenant is restricted, it is a training-I/O node, it is
part of a fused chain, or a lease was taken for it in advance. An
`any_upstream` stage other than a command that reads upstream artifacts
cannot be sent yet. The remote host checks restricted data again itself.

The executor emits `stage_placed` with `target: "ssh"` and the host's
configured name when a node goes to a host, and with `target: "local"` when
`auto` keeps it here. A stage the mesh adapter (`--launcher p2p`) runs on a
peer emits `stage_placed` with `target: "p2p"`, the peer's host, its node
identity and its profile in force from its advert, so the submitter's
duration history records the run as that node's, under that profile (PT-EST),
rather than its own. The advert counts only when
its `peer_id` is the authenticated peer of the connection, its node is not
this machine's own identity, and no other peer holds that node: the first
peer that runs a stage under a node identity is bound to it
(`history/node_peers.json`), and a second peer naming it is refused. A peer
whose advert does not count is recorded under its short peer id and no node. A node without `launch` emits none, as before. The
job's graph snapshot gives each placed node its `host`. An SSH-placed node
takes no local lease:
the remote host's `broker.toml` admits it and runs it in that host's slice
for its class, under that host's memory caps: the launcher's built-in
`MemoryMax=44G`/`MemoryHigh=40G` are lowered to what BLUT may commit of
that host's RAM (its probed `MemTotal` less its `[queue.admission]
reserve`, or its `[queue.capacity] ram`; `MemoryHigh` to seven eighths of
it), then its `[queue.class.<class>]` memory settings and the node's
`ram=` apply as on any host. Its events stream back under the submitter's node index.
Cancelling the plan, or passing its deadline, closes the remote's input,
which cancels the node there; its `ssh` process is killed if it has not
exited 10 s later. A failure on the remote host is a stage failure that
the node's `retry` decides about. A transport failure is retryable.

Outputs stay remote unless cached. The node's output artifact comes back
byte for byte, and this host promotes and caches it like a local one.
Everything else stays on the remote host: its job directory
`<job_id>.n<node_idx>` there, with its logs and `status.jsonl`, and every
file a command writes into its working directory. A command node's `cwd`
names a path on the remote host. A later node that reads such a file needs
shared storage, a cached output, or to run on that host too.

The code a command runs comes with it when the node says `sync = "git"`
(a node key, or `[defaults]`). Before an SSH-placed node runs, the
submitter finds the git checkout that holds its `cwd` and sends the commit
it is at (`git archive --format=tar.gz HEAD`: tracked files only, no `.git`,
no untracked or ignored files) to the same path on the host, over the same
ssh, as `node-exec --receive-tree PATH --commit SHA`. The node then runs
there in the same `cwd`. Rules:

- What is sent must be what the files here hold, or the node is refused
  (it stays here under `auto`): no uncommitted or missing tracked file, no
  index entry git does not compare with its file (skip-worktree,
  assume-unchanged), no submodule, no symlink whose target leaves the
  checkout, and no path whose `export-subst` or `export-ignore` attribute
  is set (which `git archive` would rewrite or leave out).
- Only a checkout this host's stores judge Open is sent: the checkout, read
  as a whole directory, which is withheld for any record, job directory or
  symlink inside it that is not Open, and so covers every path of the
  commit (each lies inside it). A path is not judged as a read of its own,
  which would read a JSON, YAML or TOML file as a config and judge what its
  text names. That judgement is asked again
  right before each send; a tree no longer Open is not sent. The host
  judges the path by its own stores too, as a place to write: it must lie
  in an open root there.
- The host unpacks the archive with `tar` beside the path and swaps it in,
  and writes the commit into `.<name>.blut-tree` beside it. It replaces only
  a tree it received before; a directory it did not put there is refused. A
  tree already at that commit is kept, so the nodes of one plan send it
  once.
- A tree is never replaced under a node. It is in use while a node runs in
  it (the node holds a shared lock on `.<name>.blut-tree.use` for its whole
  run) and from the moment it is sent for a node until that node starts (a
  pin in `.<name>.blut-tree.pins/`, named in the host's reply; the node's
  request names it and the node removes it when it starts; a pin older than
  5 minutes no longer counts). Another commit sent to a path in use is
  answered `busy` and nothing changes there: the submitter holds the node
  (`stage_held`, a host hold `tree_in_use` naming the host, shown by `blut
  queue view`) and sends again every 5 s until the tree goes in, then
  reports `stage_admitted`. A node whose tree is no longer at the commit it
  was sent with when it starts (replaced after its pin lapsed, or pruned)
  is refused with "no longer at commit"; its `retry` sends it again. The
  path is the same on both hosts throughout: no node runs in a tree mapped
  elsewhere, so the submitter and the host judge the same `cwd`.
- The marker names a commit only over a whole tree. Before a tree is
  swapped in or pruned, the host rewrites `.<name>.blut-tree` to
  `unsettled` (synced), and writes the new commit only once the new tree
  is in place; a stop part way leaves an `unsettled` path that no node
  runs in and that the next receive replaces or the next prune removes
  (what there is the host's, by its token). A receive takes the exclusive
  `.use` lock on every install, a new path included.
- The host resolves the path before anything else (its deepest existing
  folder with symlinks followed, the rest appended) and uses that for every
  check, its index and every file it touches, so two spellings of one
  folder are one tree; the judge is asked about both. A path through a
  `.<name>.blut-tree*` name is refused.
- A tree is never received inside or around another tree the host has in
  its index (refused, naming the other): pruning or replacing the outer one
  would remove the inner one under its nodes. One receive or prune runs at
  a time on a host: an index-wide lock (`received-trees/.lock`) covers each
  whole, from the nesting check through the unpack, swap and record
  (receives are seconds and rare). Running nodes hold only their own
  shared `.use` locks.
- Each tree the host installs holds a random token in `.blut-tree-id` at
  its top (an untracked file the node sees in its `cwd`; a commit that
  holds one is refused), and the marker names it (`<commit> <token>`,
  `unsettled <token>...` part way). A folder at the path is replaced or
  deleted only when its token is one the marker names; anything else there
  is left alone and dropped from the index, and only `.new`/`.old`
  leftovers that carry a token are removed. A tree received by a build
  before tokens (no `.blut-tree-id`) is left alone too: delete it by hand.
- Each receive prunes the host's received trees by its own `[trees]` in
  `broker.toml` (the receiving host's file, not the submitter's):

  ```toml
  [trees]
  max_bytes = "4G"   # default: all received trees together, measured on disk
  max_age = "7d"     # default: a tree unused this long goes
  ```

  First every tree unused for `max_age` goes, then the least recently used
  (last received, sent again or run in) until the rest fit in
  `max_bytes`. A tree in use is kept, and so is the one being received,
  even alone over `max_bytes`. A directory the host did not receive is
  never touched. The trees are listed in the host's index,
  `<admission state dir>/received-trees/` (one JSON file per path); a tree
  received by a build before this index existed is not listed and stays
  until it is deleted by hand. A pruned tree's empty `.use` file stays
  beside its path (a process waiting on one must not find a new
  file in its place). Where a host keeps trees in RAM (an open root on a
  tmpfs, such as `/dev/shm`), a restart drops them and the index together,
  and the next node sends its tree again.

When a host refuses a node because its own stores do not judge it Open, the
submitter's error names the host, the reason codes and a job directory
(`custody: restricted (unresolvable, ...; blut export why <job_id>.n0)`).
The reasons, with the leaf each is about, stay on that host:
`blut export why <job_id>.n<node_idx>` there prints them
(`node-exec-refused.json` in that directory, which nothing exports).

`blut queue hosts` lists the configured hosts: name, ssh destination, port
and remote blut. `--probe` adds each host's verdict for a node with `--needs
SPEC` in `--class` (default `batch`): `admit`, `hold: <reasons>`,
`refuse: <message>` or `error: <message>` (unreachable, other code). The
probes run in parallel. `--json` prints the rows as JSON.

### Queue view

`blut::queue` (P145-reader). `blut queue status` prints one read-only
`QueueSnapshot` of the host; `--json` prints it whole (schema
`blut.queue/v1`), `--all` adds the 20 most recently submitted finished jobs,
`--job ID` shows one job (an id or a unique prefix, live or finished).
`blut queue view` prints the same table under a heading, and with `--follow`
clears the terminal (`ESC[2J ESC[H`) and redraws it every `--interval`
(default 2 s). The view never pauses or cancels: its footer names `blut pause
<job> [--node N]` and `blut cancel <job>`.

```text
JOB                        NODE            STATE    HELD BY                                                   ELAPSED  ESTIMATE                     RESOURCES
20261201-100000-000000001  train-gpu       queued   -                                                         15m00s   -                            class=ci
                           0 prep          done     -                                                         3s       no history (0 of 3 samples)  cpu=1,ram=0,gpu=0
                           1 train fold 1  held #1  held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)  14m55s   no history (0 of 3 samples)  cpu=4,ram=16G,gpu=1,vram=8G
                           2 report        pending  -                                                         -        no history (0 of 3 samples)  -
```

(`blut queue status --job 20261201-100000` over the test fixture,
tests/fixtures/queue, without its pools.) A job row shows the
job's name, state, time since submission, finish estimate and class; a node
row its index and label (else stage), state and `#<queue position>`, every
hold, elapsed time, duration estimate, and declared needs followed by the
granted GPU devices (`gpu#0,1`) and the last observed usage (`used
cpu=..%,rss=..,vram=..MiB`). Pools follow the table.

Every field comes from what jobs and the ledger already record; nothing is
copied or cached:

| Field | Source |
|---|---|
| jobs, job state | `jobs::list_jobs`: live jobs (`running`, `queued`, `paused`, as `blut jobs` shows them), in submission order, then the finished ones `--all` adds |
| job class | `launch.json` (`interactive` for a job launched before it existed) |
| submitted | the job id's timestamp, else `provenance.json` `started_unix` |
| node state, holds, host, grant, times | the job's `status.jsonl`, folded by `graph::fold_job` (the fold `blut dag` uses) |
| needs, label | `plan.json` |
| observed usage | the node's last progress payload in the same log: a `telemetry` gauge naming the node (`node_idx`) called `cpu_pct`, `rss_bytes` or `gpu_mem_mib`, or a `stage_step` update carrying those keys (the GPU sampler's `gpu_gauge` carries `gpu_mem_mib`) |
| queue position | the node's waiting ticket in `ledger::queue_entries()` (1 is next), the ledger's own order |
| pools | `ledger::pool_usage()` |
| estimate | `broker::history::estimate_node` with the job's repository and the node's workload |

Node states, from the folded status:

- `stage_begin` makes a node `running`. The executor emits it before
  admission, so a node that then reports `stage_held` reads `held`, or
  `paused` when a hold is of kind `paused` (a paused node not yet admitted);
  `stage_admitted` turns it `running` again. `stage_paused` reads `paused`
  until `stage_resumed`.
- A node waiting with no hold (`stage_blocked`, in-process permits) and a node
  no event names whose predecessors all finished read `queued`; one whose
  predecessors have not finished reads `pending`.
- `stage_end` reads `done`; a cache hit or an unselected branch `skipped`;
  `stage_failed` `failed` (`cancelled` when its error names a cancel);
  `stage_upstream_failed`, and a node no event names under a failed
  predecessor, `upstream_failed`.
- In a job that is no longer live, a node that never finished reads
  `cancelled`.

`held_by` lists the node's current holds while it is `held` or `paused`.
Elapsed time runs from the node's `stage_admitted` (its `stage_begin` when it
was never admitted, so a held node shows how long it has waited) to now, or
to its end once it finished; status lines without `at_ms` fall back to the
elapsed time `stage_end` records. A running node with a known estimate gets
`remaining_ms` = median less elapsed. A job's finish estimate
(`estimate_finish_unix_ms`, `estimate_is_lower_bound`) comes from the same
simulation of all live jobs as `blut queue estimate` (`blut::broker::estimate`,
API.md "Estimates (#141)"). It is empty when an open node is blocked or
refused, or when no open node has history. A node held by a rule or a pause
shows `blocked by <rule>` in place of its duration once it has enough history.

Reading creates no job directory, writes nothing into one and takes no ledger
or job lock (the ledger's liveness probe only tries each entry's `.lock`).
`estimate_node` may first ingest finished jobs into the duration history
under the admission state directory, at most once per 30 s per process.

The cockpit and the web sidecar show the same snapshot (P145-ui). In `blut
tui`, `Q` opens the Queue view: the same columns, the selected row in full
under the table, `a` for finished jobs. `p`, `u` and `c` pause, unpause and
cancel the selected node or job, each after a `y` to confirm, through
`blut::pause` and `jobs::cancel_job`; a paused node then reads `paused` on the
next refresh. blut-web serves `GET /api/queue` (the JSON, or the view frame
with `format=text`, without restricted tenants) and a `/queue` page that
polls it. Both are read-only; web writes are deferred.

## 18. Behaviour changes without a `broker.toml`

With no `broker.toml`, no new flag and no new TOML field, these change from
`0.3.0-alpha.1`:

- every status line carries `at_ms`, and `stage_skipped` names the cache tier;
- `blut::cli::run_from` returns an error with exit code 2 on a usage error
  instead of exiting the process;
- a `plan run` job also records `planspec.json` and `launch.json`,
  `provenance.json` records the launch's `repo`, and the `driver` record ends
  in `boot=<boot id>`;
- `blut jobs` shows `paused` for a job `blut pause` holds;
- in-process admission takes every permit a node needs at once or none;
- a corrupt cache entry is a miss and is quarantined or deleted;
- `blut run` is a built-in subcommand.
