# blut-gha

Just-in-time GitHub Actions runners for **private** repositories, admitted
through the BLUT queue (#140). A standalone AGPL workspace: the engine never
links it, and it links only `blut-types`. There is no daemon and no HTTP
server: `blut-gha poll --once` is a user-timer oneshot.

```
blut-gha poll --once      # one tick (contrib/systemd/blut-gha-poll.{service,timer})
blut-gha status [--json]  # the last snapshot; no API calls
blut-gha runner ...       # a ticket's node; blut starts it once admitted (hidden)
```

Config: `~/.config/blut/gha.toml` (`$BLUT_GHA_CONFIG`); see
[`contrib/gha.toml.example`](../../contrib/gha.toml.example). State:
`~/.local/state/blut-gha/` (`snapshot.json`, `live.json`, `tickets/`, all mode
0600, none holding a credential).

## Credential

A GitHub App, never a PAT. `secrets run` provides `BLUT_GHA_APP_ID` and
`BLUT_GHA_APP_KEY_B64` (the PEM, `base64 -w0`). Each tick signs an RS256 JWT
and mints 1-hour installation tokens narrowed to the gha.toml repositories,
one per purpose:

| Purpose | Permissions | When |
|---|---|---|
| poll | `actions:read`, `metadata:read` | every polling tick |
| admin | `administration:write` | a jitconfig mint, the reaper's runner list, a runner delete |
| cancel | `actions:write` | cancelling a run |

Tokens live in process memory only. A grant wider than the request is
refused. Every child (`systemd-run`, `systemctl`, `blut`) starts from an empty
environment plus `PATH`, `HOME`, `LANG`, `XDG_RUNTIME_DIR` and
`DBUS_SESSION_BUS_ADDRESS`.

## Modes

`mode = "shadow"` (the default) records reconcile's decisions in the snapshot
and starts nothing. `mode = "live"` carries them out:

- **FileTicket**: `tickets/<id>.toml` (one `at_most_once` node running
  `blut-gha runner`, its needs, its env) and a driver in ci.slice:

  ```
  systemd-run --user --collect --slice=ci.slice --unit=<id> -- \
    blut run --class ci --pool <pool> --wait 23h --project github.com/<o>/<r> \
      --supersede github.com/<o>/<r>:<workflow>@refs/heads/<branch> \
      --supersede-ref refs/heads/<branch> --generation <run_number> tickets/<id>.toml
  ```

  The ticket id (`blut-gha-<repo>-<job>-<filed_at>`) is the unit name and the
  PlanSpec's name, so the next tick finds the ticket's blut job by it. The
  wait is 23 h because GitHub fails a job queued 24 h. The node's label
  (`gha <o/r> <workflow>/<job>`) is in the ticket file: `blut run --label`
  applies to the single-command form only.
- **CancelTicket** (the job left the queue, on GitHub or to another runner):
  `blut cancel <job>`, or `systemctl --user stop <id>.service` before the job
  directory exists.
- **CancelRun** and **Reap** use the cancel and admin tokens.

### The runner

Once the ledger admits the ticket, blut runs `blut-gha runner`, which holds no
credential:

1. it locks one of `slots` slot directories (`<work_root>/.slot-N.lock`);
   slot N's agent is `<work_root>/N/run.sh` and registers as
   `<runner_prefix>-N` (HPR's `hpr-local-N`);
2. it writes `$XDG_RUNTIME_DIR/blut-gha/<id>/admitted.json` and runs
   `systemctl --user start --no-block blut-gha-poll.service` (again every
   15 s while it waits);
3. that poll, between polls if need be, mints the config with the admin token
   (`generate-jitconfig`; a 409 deletes the same-name registration and retries
   once) and writes `jitconfig` beside the marker, mode 0600;
4. the runner refuses a file any wider, reads it, deletes it, and starts
   `run.sh` with `ACTIONS_RUNNER_INPUT_JITCONFIG` (`jitconfig_via = "env"`) or
   `--jitconfig` (`"arg"`);
5. no config within 90 s: exit 75, and the lease is released;
6. `run.sh` lives at most `max_job_secs` (SIGTERM, SIGKILL 60 s later, exit
   124).

The registration is deleted by the reaper once it is offline and idle. The
reaper lists runners every 10 minutes, or on the next tick after a ticket
whose runner ran ends; it deletes offline, idle runners named
`<runner_prefix>-<number>` that no live ticket holds.

### How a ticket ended

| blut job | Read as | Re-ticketed | Run cancelled |
|---|---|---|---|
| `done` | its runner ran | yes, if a matching job is still queued | no |
| `failed` (75: wait ran out, no config) | temporary | yes, unless queued 23 h | no |
| `cancelled`, `cancel_origin.json` origin=user or cascade | a person | never | once, with `on_blut_cancel = "cancel-run"` |
| `cancelled`, origin=supersede | an older run of the same workflow and ref | never | once, with `on_supersede = "cancel-run"` (the default) |
| `cancelled` with no record; live but from an earlier boot; driver process gone; no job dir 5 min after filing | a signal, a reboot, a crash | yes | never |

Five runners in a row that fail within 60 s of admission hold the
repository's filing for 10 minutes (supervise.sh's fast-failure throttle).

## Security boundary

A runner runs as the owner's uid and can read anything the owner can,
`gh auth token` included, and a job sees its runner's JIT config (in its
environment or the agent's argv). Serving **private** repositories only is
the real boundary: a repository that reads public is refused for good
(exit 78) until its refusal file is deleted. `launcher = "podman"` and a
separate user are deferred.

## Not verified offline

Everything above is tested against fixture GitHubs and shims. Which of
`ACTIONS_RUNNER_INPUT_JITCONFIG` and `--jitconfig` a repository-level JIT
config needs, the permissions GitHub actually demands for generate-jitconfig,
runner deletion and run cancellation, and ETag behaviour across token
rotation are host verification (H4-gha).
