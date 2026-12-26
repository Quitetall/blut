# The blender

An adversarial robustness suite for the host queue (S7-blender, 0.4
scheduling track). It runs a `blut` built from this tree against scratch state
only, puts the queue through kills, storms, full disks, corrupt files and
clock jumps, and checks after each scenario that the queue still keeps its
promises. Every failure is a defect: it gets a failing test, and a fix in its
own small PR or an issue with the reproduction.

## Running it

```sh
cargo build --locked --example blut_cli    # the engine CLI, no cookbook
scripts/blender/run.sh --list                  # every scenario: name, tier, invariant
scripts/blender/run.sh --out DIR               # the ci tier
scripts/blender/run.sh --tier all --out DIR    # everything, on a host
scripts/blender/run.sh --out DIR corrupt clock # by name, any tier
```

The binary is `$BLUT_BIN`, else `target/debug/examples/blut_cli`, else
`target/release/examples/blut_cli`: the engine's CLI over an empty registry,
which is all the queue needs. Each scenario writes `DIR/<scenario>.jsonl`, one
record (schema `blut.blender/v1`), and the run writes `DIR/summary.json`
(`blut.blender.summary/v1`). Without `--out` they go to a new directory under
`$TMPDIR`. `BLENDER_KEEP=1` keeps each scenario's sandbox for a post-mortem.

A record holds the scenario, its tier and invariant, a `status`, its
`checks` (`name`, `ok`, `detail`, and `known` for a filed defect), the
scenario's `metrics` and its duration. Status is `pass`; `known` when only
checks of filed defects failed (`blender.KNOWN_DEFECTS`); `fail`; `skip` (a
program it needs is missing, or the host cannot do it, with a `note`); or
`error` (the harness itself broke, which is never a pass).

Exit codes: 0 when every scenario passed, was skipped or is `known`; 1 when one
failed; 2 for usage or no binary.

## Tiers and host safety

Every scenario gets its own sandbox under `$TMPDIR`: `HOME`, every `XDG_*`
directory, `BLUT_ADMISSION_DIR`, `BLUT_BROKER_CONFIG`, `LAMU_TRAIN_*`,
`BLUT_REGISTRY_DB` and `BLUT_EXP_*` point into it, `BLUT_BOOT_ID` is fixed, and
`CUDA_VISIBLE_DEVICES` is empty. Its `broker.toml` fixes the capacity (4 CPUs,
8 GiB, no GPU, a pool `lic` of 2 slots), turns cpu and ram admission on
(`[queue.admission]`: cpu is off by default; `default_ram = 0` bills a node
only the `ram=` it declares, so that capacity holds create the contention the
scenarios check) and turns `legacy_gpu_lock` off, so
nothing depends on the machine and nothing touches the box-wide GPU lock. No
scenario launches GPU work: GPU holders and pressure come from readings
fixtures (`$BLUT_ADMISSION_READINGS`).

- **ci** needs no systemd: containment is off (`BLUT_NO_CONTAIN=1`),
  `$BLUT_SYSTEMCTL` is `scripts/blender/shims/systemctl` (every unit reads
  inactive) and `$BLUT_SYSTEMD_RUN` names a program that does not exist. These
  run in GitHub CI through `tools/test_blender.py`.
- **host** starts real transient user units through the engine's normal
  containment, in the user's own manager. They are `blut-cmd-*` units of the
  sandbox's jobs; after each host scenario the blender stops every
  `blut-cmd-blender-*` unit by name. It never touches a runner, a slice, a unit
  file, `~/.config`, `/sys/fs/cgroup` or the real queue, and enables nothing.
  `run.sh --tier host|all` first waits while load1 is above 64 or
  MemAvailable below 8 GiB (`BLENDER_NO_GATE=1` skips the wait).

## Scenarios

| Name | Tier | Invariant |
|---|---|---|
| `kill9` | ci | kill -9 of a waiting submitter, of an admitted job's driver, and of blut at random points of its first 0.4 s (many inside `ledger.lock`): the ticket and lease are reaped, `ledger.lock` is free, `events.jsonl` parses, the next job is admitted within one poll (2 s, bound 3.5 s), and no killed job shows live after `queue gc` (a launch killed before it wrote its state file reads running for the 60 s grace of #193, which the scenario waits out) |
| `kill9-units` | host | the same with real units; also no unit is left behind |
| `contention` | ci | 100 concurrent submitters (interactive, ci and batch; a quarter with a pool slot; a fifth on one supersede key in rising generations, `mode = "enforce"`): every submitter exits (no deadlock), each got one job id (none lost or duplicated), no node is admitted twice and no command runs twice, every job ends admitted, superseded (with a cancel origin) or refused with a message, `ledger.lock` waits stay bounded (p99 < 2 s, max < 15 s, both reported), and admission order follows the policy |
| `storms` | ci | 40 launches, half on one supersede key, a third cancelled with `blut cancel` at random moments while others are admitted and released: every launch exits, no command runs without an `admit` record, every job ends in a terminal state, a cancelled job does not finish its command, the newest generation is never superseded, and the ledger is clean |
| `limits` | host | with `[queue.class.batch] mem_max = "256M"`, a job allocating 2 GiB is OOM-killed inside its own unit while a sibling survives; four batch CPU hogs at `cpu_weight = "idle"` keep the S6 probe (`scripts/responsiveness/probe.py`) under 50 ms p99 |
| `disk-full` | host | the admission dir, then the job dir, on a full 1 MiB tmpfs (in an unprivileged user and mount namespace, so nothing is mounted on the host): a launch fails closed with a clear error and leaves no partial ticket, lease or event; once space returns the next launch runs |
| `corrupt` | ci | a truncated and a garbage `events.jsonl` line, an unknown event kind, garbage ticket and lease files: admission and the readers carry on, and a new event starts on a line of its own; a `broker.toml` with an unknown key is refused, naming the file; a readings file with missing and error values honours `on_missing` and `on_error`; a job directory without a state file is not shown live (#193) |
| `readings` | ci | a GPU-holder rule (`gpu_largest_proc_mib`) and a pressure rule (`load1_per_core`) from readings fixtures: a hold names its rule, lifts within one poll of the reading clearing, applies only to the rule's classes, `queue rules --eval` agrees, and a per-core limit without `cpu_count` follows `on_missing` |
| `pause` | host | `blut pause` freezes one running job under load (its ticks stop) and not its neighbour; `blut resume` thaws it; everything finishes and the ledger is clean. The freezer self-test runs in `blut-blender.slice` |
| `reboot` | ci | a simulated reboot (both processes killed, a lease and a ticket left, a new boot id): the earlier boot's lease never blocks, `queue recover --dry-run` decides every interrupted job (the running one `relaunch`, the waiting one `requeue`), and none shows running. The ci tier stops at the dry run: a real recovery relaunches through `systemd-run --user` |
| `clock` | ci | leases dated ten years ahead and in 1970 whose pid is alive but whose lock is free (PID reuse), and job directories dated 2099 and 1971 whose driver pid was reused: `queue status` survives with no negative or absurd elapsed time, the leases are reaped, the jobs are not live, and admission works |

**The order check** (`contention`). Each waiting process decides for its own
ticket when it polls, so a lower-ranked job admitted before a higher-ranked one
is fine as long as the higher-ranked one still fits. A violation is a job X
admitted while tickets that outrank it (a better class, or the same class
filed earlier; one rank better per 300 s waited), held by no earlier layer,
no longer fit beside what was in use, X included: conservative backfill must
reserve them. The harness reconstructs use from the `admit` grants and
`release` records in `events.jsonl`, and sees the tickets through a probe that
reads `tickets/` between its takes of `ledger.lock`. The same probe measures
how long each take waited, an upper bound on any holder's hold time.

**Presence freezing** (`--freezable`, S2c) is not covered yet: it lands with
S2c, and its scenario (no freeze of a non-freezable node) is owed then.

## Proving the checks can fail

`tools/test_blender.py` holds, for every scenario, a good observation and a
list of planted defects. Each plant must fail the check it names, and every
check a scenario reports must be failed by at least one plant, so no check is
silent. The order check has its own hand-made ledgers. These tests need no
binary and run in the `release-gates` job; the ci-tier scenarios run end to
end in the build job, against the `target/debug/examples/blut_cli` it just built.

## Defects found

| Defect | Scenario | Disposition |
|---|---|---|
| #193: a job directory without a state file shows as running forever | `corrupt` | fixed in `jobs::summarize`: once older than 60 s with no driver and no pid record it reads `failed` (agent/s7-fix-1) |
| #230: an event appended after a partial `events.jsonl` line is glued to it and lost | `corrupt` | fixed in `ledger::append_event`: a newline first when the file ends inside a line, one write per record, and a failed write is cut back (agent/pol-ledger) |
| #231: a ticket or lease write that fails (a full disk) leaves its `.tmp` file behind for good | `disk-full` | fixed in `ledger::write_json_atomic`: a failed write removes its temp file (agent/pol-ledger) |
| a ticket or lease write whose writer is killed between its temp file and the rename leaves the `.tmp` file behind for good | `kill9` (its random kills can land in that window; found by reading, not seen in a run) | fixed in the ledger's `Scan::collect`: every entry write holds `ledger.lock` until its rename, so a temp file seen under the lock has no writer left, and the next poll or `blut queue gc` removes it (agent/suite) |
| #243: a launch killed between writing `state = running` and recording its driver reads running for good | `kill9` (seen in CI) | fixed in `jobs::write_state`: writing `running` records the writer as the driver first, so a killed launch reads `failed` at once (agent/pol-ledger) |
| #233: a waiting supersede victim whose own poll sees the marker before the superseder's cancel ends `failed`, not `cancelled` | `contention` | fixed: the ledger records the supersede as the cancel origin and answers `HostVerdict::Cancel`, so the job ends `cancelled` either way; `contention` now counts such a job as `superseded` (agent/pol-ledger) |

A filed defect is listed in `blender.KNOWN_DEFECTS` with its issue (a race
that only sometimes reproduces, in `blender.RACY_DEFECTS`). Its check
reports `known` instead of failing the run; once the fix lands the check
passes, and `tools/test_blender.py` fails until the entry is removed.
