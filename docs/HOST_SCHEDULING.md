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
<!-- S1c-host-setup:end -->

<!-- S2a-readings-rules:begin -->
### S2a-readings-rules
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
### S4-env: a command's environment and output

Hidden `blut run` options. `--env-pass`, `--env-pass-prefix`, `--label` and
`--log-max-bytes` belong to the single-command form (`blut run -- PROGRAM
...`); with a DAG file they exit 2, since the file sets them per node.
`--attach` works with both forms.

| Option | Effect |
|---|---|
| `--env-pass NAME` (repeatable) | Pass `NAME` from the launching environment |
| `--env-pass-prefix PREFIX` (repeatable) | Pass every variable whose name starts with `PREFIX` |
| `--label LABEL` | The node's `label`, shown in graphs and queue views |
| `--log-max-bytes N` | Cap each of `stdout.log` and `stderr.log` at N bytes (`4096`, `16M`) |
| `--attach` | Copy the commands' stdout and stderr to the caller as they arrive |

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
- `--attach` copies both streams to the caller's own, byte for byte. stdin
  stays closed, the logs are still written, and a caller that stops reading
  stops the copy, not the command.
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
