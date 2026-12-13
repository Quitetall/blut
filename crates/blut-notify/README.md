# blut-notify

`blut-notify` is BLUT's out-of-process notification boundary. It owns the
load-bearing custody rule: a `clinical`/`restricted` tenant or a
`Restricted` envelope may be handled by a local sink, but it cannot reach an
off-box sink. The policy runs before the sink receives the envelope.

Notification envelopes arrive as JSON on stdin, never as command-line payloads:

```bash
printf '%s' '{"tenant":"research/dev","data_class":"Internal","summary":"run complete"}' \
  | blut-notify --boundary off-box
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

Without `--jobs-dir`, `--sla` and `--cursor` the daemon reads where the engine
writes (`blut::paths`): jobs from `$LAMU_TRAIN_JOBS_DIR`, else
`$LAMU_TRAIN_DATA_DIR/train-jobs`, else `$XDG_DATA_HOME/lamu/train-jobs`
(`~/.local/share/lamu/train-jobs`); the SLA log from `$BLUT_SLA_PATH`, else
`sla.jsonl` in `$LAMU_TRAIN_DATA_DIR` or `~/.blut`, where the cursors live too.

A status rule's summary names the job, the event kind and the stage. Error
text is free-form and can hold paths or credentials, so it is off by default.
With `--include-error-text`, the summary also
carries the event's error (or a pruned stage's reason) cut to 200 characters,
for example `rule 'stage-failed': status event for job 20261030-…: stage_failed
in stage 'train' — CUDA out of memory`. For a restricted tenant or a
`restricted` line it stays out whatever the setting: the summary ends `(error
withheld: restricted data)` on every sink, local ones included.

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

A verdict's summary names the experiment, the arm, the decision and what the
promotion policy does with it, e.g. `rule 'awaiting-approval': verdict on
experiment 'lr-sweep' arm 'warmup': promote, awaiting approval`. A champion
move names the model, the cause, both checkpoints and the verdict behind it.
Other kinds, including kinds from a later BLUT, say `ledger event <kind> for
experiment '<name>'`. Why a verdict rejected or could not decide, and its
cautions, are reason text: withheld unless `--include-error-text`, and always
withheld for restricted data.

The tenant is the line's own `tenant`. A `clinical`/`restricted` tenant, or a
line whose tenant is missing or does not parse, is restricted data: it reaches
local sinks and is refused before any off-box sink.

Without `--ledger` the daemon reads the ledger where the engine writes it
(`blut::paths::exp_ledger_path`): `$LAMU_TRAIN_DATA_DIR/exp-ledger.jsonl`,
else `$XDG_DATA_HOME/lamu/train-data/exp-ledger.jsonl`
(`~/.local/share/lamu/train-data/exp-ledger.jsonl`). Its cursor sits in the
same cursor file as the others, so delivery is at least once: the cursor is
written after each poll's deliveries, a crash before that write replays what
that poll delivered, and a half-written last line waits until its newline
arrives.

Every sink implements `NotifySink` and therefore passes through the same
`deliver` chokepoint. Restricted summaries may reach local sinks; they are
structurally refused before any off-box sink sees them. The legacy one-envelope
stdin mode remains available for process composition.
