# blut-notify

`blut-notify` is BLUT's out-of-process notification boundary
(docs/EXPORT_BOUNDARY.md §8, §9). A local sink (stdout, or an `exec` sink
that says `boundary = "local"`) gets the full message: its tenant, class and
free-text summary. An off-box sink (Slack, Discord, ntfy, SMTP, and an
`exec` sink that does not say `local`) gets only a typed notice of a job
that `JobCustody::of_record` admits, and never a summary. Everything else is
held on this machine.

A job is admitted only when its v2 `custody.json` is Open and this job's, its
tenant marker agrees and is open, its `custody.log.jsonl` holds no
`Tightened`, `Revoked` or restricted `Resumed`, and the sweep's
`custody-validated.json` in the data directory still matches every store file
it names (`-wal` included). The `custody` word is not read. While a job is
held and the validation is stale, the daemon runs `blut export sweep --quick`
(`--cli`, default `blut`) with a 30-second timeout, at most once per poll
interval, and judges the job again. A line held from off-box sinks while the
validation is stale is owed to them, not dropped: local sinks get it at
once, and off-box sinks get it, and what came after it in its file, in
order, once the validation is fresh and its job is admitted. The debt is
kept in the cursor file. A line held under a fresh validation is held for
good.

The one-envelope stdin mode is for local composition. An envelope arrives as
JSON on stdin, never as a command-line payload, and reaches a local boundary
only; with `--boundary off-box` it is refused ("notification held on this
machine", a nonzero exit):

```bash
printf '%s' '{"tenant":"research/dev","data_class":"Internal","summary":"run complete"}' \
  | blut-notify --boundary local
```

With `--config`, the sidecar durably tails every job's `status.jsonl` (including
the rotated `.1` generation), `sla.jsonl` and the experiment ledger, matches
declarative rules, and routes them to Slack, Discord, ntfy, SMTP, or `exec`.
Cursors are crash-safe and
single-writer locked; delivery is at-least-once. Network credentials are
`SecretRef` names resolved only at send time, never plaintext config fields.

```toml
[[sink]]
name = "ops"
kind = "slack"
webhook = { name = "BLUT_SLACK_WEBHOOK" }

# A program that only writes on this machine. Without `boundary = "local"`
# an exec sink is off-box: it is handed only typed notices.
[[sink]]
name = "journal"
kind = "exec"
program = "/usr/bin/systemd-cat"
boundary = "local"

[[rule]]
name = "stage-failed"
source = "status"
field = "kind"
equals = "stage_failed"
sinks = ["ops"]
```

`field` is a dotted path into one `status.jsonl` line. Stage lifecycle lines
carry `kind` = `stage_begin`, `stage_step`, `stage_end`, `stage_skipped`,
`stage_failed`, and so on; there is no `kind = "failed"` line, so a rule
matching `"failed"` never fires.

```bash
blut-notify --config ~/.blut/notify.toml
blut-notify --config ~/.blut/notify.toml --once   # smoke/CI
```

Without `--jobs-dir`, `--sla`, `--cursor` and `--data-dir` the daemon reads
where the engine writes (`blut::paths`): jobs from `$BLUT_TRAIN_JOBS_DIR`, else
`$BLUT_TRAIN_DATA_DIR/train-jobs`, else `~/.local/share/blut/train-jobs`; the
data directory, which holds the experiment ledger and
`custody-validated.json`, from `$BLUT_TRAIN_DATA_DIR`, else
`~/.local/share/blut/train-data` (each `BLUT_*` falls back to its pre-0.4
`LAMU_*` name, and each default to the `lamu` directory while only that
exists); the SLA log from `$BLUT_SLA_PATH`, else `sla.jsonl` in the data
directory or `~/.blut`, where the cursors live too.

A status line of an admitted job leaves as an `ExportLine`: the rule's name
when it is a rule name, the job, the event kind, the node, the stage when it
is a stage some rule names, and numbers. For example
`{"rule":"stage-failed","event":{"status":{"job":"20261030-…","kind":"stage_failed","node":2,"stage":"train","attempt":3}}}`.
No path, dependency, record name or error text leaves.

A local sink's summary names the job, the event kind and the stage. Error
text is free-form and can hold paths or credentials, so it is off by default.
With `--include-error-text`, a local sink's summary also carries the event's
error (or a pruned stage's reason) cut to 200 characters, for example
`rule 'stage-failed': status event for job 20261030-…: stage_failed in stage
'train' — CUDA out of memory`. It never reaches an off-box sink. For a held
job or a `restricted` line it stays out whatever the setting: the summary
ends `(error withheld: restricted data)`.

An SLA breach is judged by the engine's export boundary (`blut schedule sla
check`), which marks it `"admitted":true` when it admits the breach's job,
and the daemon admits the job by `of_record` again. An off-box sink gets
`{"rule":…,"event":{"sla":{"rule","kind","job","observed","limit"}}}`; the
breach's summary stays local. The engine writes every breach Restricted, so
blut-notify 0.4.0-alpha.1, which reads only the class, keeps it on the box.

## Experiment notifications

The daemon also tails the experiment ledger, `exp-ledger.jsonl`, for rules
with `source = "ledger"`. A rule's `field`/`equals` matches one ledger line as
JSON; `also` adds conditions, every one of which must hold as well (leave it
out rather than writing `also = []`, which is refused). Three presets:

```toml
# Every verdict, whatever it decided.
[[rule]]
name = "exp-verdict"
source = "ledger"
field = "kind"
equals = "verdict_recorded"
sinks = ["ops"]

# `@champion` moved: a promotion, a rollback, a re-pin or a move outside `blut exp`.
[[rule]]
name = "champion-moved"
source = "ledger"
field = "kind"
equals = "champion_changed"
sinks = ["ops"]

# A promote verdict that waits for a person to approve it.
[[rule]]
name = "awaiting-approval"
source = "ledger"
field = "kind"
equals = "verdict_recorded"
also = [
  { field = "verdict.decision", equals = "promote" },
  { field = "action", equals = "awaiting_approval" },
]
sinks = ["ops"]
```

A local sink's summary names the experiment, the arm, the decision and what
the promotion policy does with it, e.g. `rule 'awaiting-approval': verdict on
experiment 'lr-sweep' arm 'warmup': promote, awaiting approval`. A champion
move names the model, the cause, both checkpoints and the verdict behind it.
Other kinds, including kinds from a later BLUT, say `ledger event <kind> for
experiment '<name>'`. Why a verdict rejected or could not decide, and its
cautions, are reason text: local only, withheld unless
`--include-error-text`, and always withheld for restricted data.

An off-box sink gets `{"rule":…,"event":{"ledger":{"tenant","kind","arm"}}}`:
the line's tenant, the event kind and the arm when it is a `Name`. A trial's
job appears only when `of_record` admits it (as `"job"`), and a line about a
trial, scorecard or preflight whose job is not admitted is held. A verdict
leaves only when every job behind it is admitted: the evaluation job and
trained run of each scorecard it names, and every job of the trials of its
seeds; its champion must be a checkpoint its champion's scorecards scored.
A champion move leaves only with such a verdict behind it, between
checkpoints that verdict scored, so a rollback, a re-pin or a move outside
`blut exp` is held. An arm disposition that cites a verdict needs that
verdict too. The daemon reads the whole ledger to find what a line rests
on, and vouches only for lines it reads: a line that is not a kind this
build knows at schema `blut.exp-ledger/v1` (a newer shape or schema, a
later kind, a torn line) holds every verdict of the experiment it names, or
of every experiment when it names none, until the line is fixed or the
daemon upgraded. A seed whose outcome says a job ran needs a recorded job of
its trial, and a verdict missing from the ledger the daemon read is held.
No experiment name, model, checkpoint, hash or reason leaves.

The tenant is the line's own `tenant`. A `clinical`/`restricted` tenant, or a
line whose tenant is missing or does not parse, is restricted data: it reaches
local sinks and is held from every off-box sink.

Without `--ledger` the daemon reads the ledger in the data directory,
`exp-ledger.jsonl`. Its cursor sits in the
same cursor file as the others, so delivery is at least once: the cursor is
written after each poll's deliveries, a crash before that write replays what
that poll delivered, and a half-written last line waits until its newline
arrives.

Every sink implements `NotifySink` and therefore passes through the same
`deliver` chokepoint, which hands a local sink the envelope and an off-box
sink only the typed body (`OffBoxBody`, built by the export gatekeeper from a
`Notice`), or refuses it.
