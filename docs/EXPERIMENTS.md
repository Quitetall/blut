# Experiments: champion vs challenger (0.4)

BLUT keeps a current best model (the champion) for an experiment, makes a
variant of it (a challenger) in one command, trains and scores the challenger
on the champion's benchmark suite, and returns a statistical verdict. This file
is the decision record for that work. The federated ADR log is frozen
(docs/adr/README.md), so the charter amendments live here and no file under
docs/adr/ is edited.

Status: landed for 0.4.0-alpha.1, which is not yet released; the new commands
are visible in `blut --help` (D8). Nothing described in sections 2 to 9
is in a 0.3 release. The packages of section 8 have merged, apart from the
release itself; ROADMAP.md gives each one's status and what is still owed on a
real host. The charter amendments in section 1 are in force, and CI enforces
the HTTP part. [GLOSSARY.md](GLOSSARY.md) has short definitions of the terms.

## 1. Charter amendments

Owner decisions, 2026-12-09, verbatim:

> | Question | Decision |
> |---|---|
> | Who moves `@champion` | A policy in each experiment: `auto` or `approve`, default `approve`. Governed aliases such as `@prod` keep their gate. Amends ADR 0154. |
> | Trackers | W&B, MLflow and Trackio as mirrors, **plus a built-in tracker**. A clean-room copy is fine where needed. |
> | Release order | 0.4 is experiments. The GUI moves to 0.5. |
> | Location | The domain-neutral core lives in the engine (`blut exp …`), amending ADR 0034 as the general runner did. Cookbooks supply eval suites and metric definitions. |

Line numbers below cite the frozen files under docs/adr/.

### ADR 0034: the in-scope test (lines 227-233)

GENERAL_RUNNER.md §1 already extends this test. It is extended again:

- Clause (1) is also met by a feature that manipulates an experiment, arm,
  trial, scorecard, verdict or champion alias.
- Clause (2) is read as follows for experiments. Trackers own hosting and
  browsing runs. BLUT owns recording trials against a pinned suite, reaching
  verdicts and moving aliases. Per-step metrics stay in the existing lineage
  store (`lineage.db`; ADR 0156, lines 141-142). There is never a new metrics
  database.

Worked cases, in scope:

- statistics that decide a verdict;
- a metric series for a command node;
- an agent that loops over `blut exp arm new`.

Worked cases, out of scope:

- an HTTP server or client in `src/`;
- charts in `blut exp board`;
- a resident process that proposes arms (ADR 0109, lines 117-131);
- sizing a trial by parsing its arguments (ADR 0133). Needs are declared by the
  recipe or the experiment;
- metric names, suites, artifact kinds or model families in engine code. The
  node that produces the model is declared, by `model_stage` in
  `experiment.toml` or by a cookbook hint. It is never guessed from an artifact
  kind.

One HTTP client reaches the engine, and only transitively: the `s3` feature
turns on `object_store/aws` (Cargo.toml, `[features]`) for the cloud queue's
blob store (ADR 0082). That stays the one sanctioned exception.

`scripts/scope_guard.sh` refuses HTTP client and server code in `src/`, and
`tools/check_engine_deps.py` refuses a direct HTTP dependency in the root
Cargo.toml. Both run in CI.

### ADR 0034: the OWN and DELEGATE tables

| Row | Was | Now |
|---|---|---|
| OWN, experiment coordination (lines 83-85) | in cookbooks | split: the core is in the engine; suites, metric definitions and gate commands are in cookbooks |
| DELEGATE, metrics visualization and run comparison (line 94) | wandb, offline | recording and comparison are in BLUT; curves are in the sidecars; W&B, MLflow and Trackio are mirrors |
| Rejected alternative, a richer in-TUI metrics dashboard (lines 164-167) | rejected | rejected for `src/` only. `crates/blut-tui` and `crates/blut-web` may draw curves |

### ADR 0154: the run ledger

- Lines 134-136 rejected automatic promotion. Amended: an experiment whose
  policy is `auto` may move its own champion alias. Promotion to the
  `canonical` tier is still a person's decision, so no policy ever appends a
  `Promoted` record to the run ledger (D11).
- Lines 83-85 left metric curves and run comparison with wandb. Amended as in
  the DELEGATE row above.

### ADR 0090: registries

- Lines 54-62 made experiments lineage-only views with no additional store.
  Amended: an experiment also has a spec directory and records in
  `exp-ledger.jsonl` (D1).
- The rejection of MLflow as the backend (lines 83-87) stands. A tracker is a
  mirror, never the record.
- Governed aliases are unchanged: `@prod` still needs its gate.

### Other records

| ADR | Effect |
|---|---|
| 0109, 0110 | Stand. HPO samplers generate arms; nothing resident proposes them, and tuners still only propose. |
| 0111 | Widened by `blut_sdk.track` and `blut_sdk.Experiment`. The SDK keeps `dependencies = []`, opens no socket to the engine and keeps its parity gate. |
| 0083, 0093, 0112 | Stand. Tracker mirrors run in a sidecar that applies the custody rules. The experiment pages of `blut-web` are read-only. The `CookbookTui` trait stays frozen. |
| 0156 | Stands. A trial that finished with an advisory warning gives an indeterminate verdict, never a promotion. |

### ADR 0078 and cookbooks from a manifest

The owner, 2026-12-10:

> The idea is that cookbooks can be compiled rust, or python, or whatnot that can
> serve as libraries without BLUT, or work inside BLUT's scheduling stuff.

- ADR 0078 (lines 97-100 and 145-151) and ADR 0111 stand. A manifest node is data:
  the engine lowers it to its own compiled stages `node` and `node_gpu`, which
  start the program in a contained process as `command` does. No stage type is
  added at run time, and no cookbook code is loaded into the engine process.
- In scope: a user's script as an arm; a snapshot of its code; a check of it before
  a trial. Out of scope: building environments or images for the user, downloading
  cookbooks, and any sandbox claim.
- ADR 0133 stands. Needs are declared. A short measured run may fill in a VRAM
  number the user left out; nothing parses args to size a run.

Unchanged everywhere: no daemon, no dynamic plugins, no HTTP server in the
engine. A trial's driver is a transient systemd user unit, and the engine never
enables linger.

## 2. Vocabulary

| Term | Meaning |
|---|---|
| Experiment | A recipe, a model name, a benchmark suite, a metric policy and a promotion policy, declared in `experiment.toml`. |
| Suite | What every checkpoint is scored on: an eval recipe, its arguments and pinned `dataset://` inputs. |
| Metric policy | For each metric: its direction, its role (`target`, `guardrail`, `cost` or `info`) and its minimum effect or margin. |
| Champion | The model that `model://<name>@champion` points at, with its config and the suite it was scored on. |
| Arm, or challenger | A changed config with a stated hypothesis. Its parent is the champion unless stated otherwise. |
| Control arm | An arm that is scored and reported but never promoted. |
| Trial | One arm trained with one seed, then scored. |
| Scorecard | A measurement of one checkpoint on one suite. |
| Verdict | The comparison of an arm with the champion: promote, reject, indeterminate or not comparable. Control arms get a report only. |
| Look | One statistical test of an arm against a champion. Repeated looks cost confidence, so they are counted (D14). |
| Cookbook node | A program or Python function with declared arguments, inputs and outputs, named `<cookbook>.<node>`. |
| Preflight | Checks and a short capped run of an arm before its first trial. Never a score or a look. |
| Catalog | The cookbooks this binary loads and the stages and recipes they offer (`framework::Catalog`, `blut catalog export\|check`). Called the registry before 0.4. |
| Model registry | The `model://<name>@<alias>` pointers and their history (`blut model`). Not the catalog. |

Rules that keep these words unambiguous:

- An experiment has one name. The lineage marker, the run ledger's
  `experiment` field and the `run://` URI (`experiment://` before 0.4) all use
  it.
- An arm is identified by (experiment, config fingerprint). Its name is a label.
- A verdict is checkpoint-level or config-level (D6). "This checkpoint is
  better" and "this config is better" are different claims.
- A scorecard is a measurement of one checkpoint, not a record of a job (D13).

## 3. Decisions

These were settled in the design, within the owner decisions of section 1. D1
departs from the plan the owner approved, so it was reported to the owner on
2026-12-10. A later entry in this file can change any of them.

### D1. Experiment records live in `exp-ledger.jsonl`

They go in a file beside `run-ledger.jsonl`, not into it as new record kinds.

A reader of the run ledger counts a line whose `kind` it does not know as
malformed (`read_records`, src/run_ledger.rs). `blut exp ledger mark-canonical` and `gc`
refuse to write while any line is malformed (`append_promotion` and
`append_clear`, src/cli/ledger.rs). Binaries built on older engines share the
file with newer ones: on 2026-12-10 the LamQuant cookbook pinned 0.2.0-alpha.2
and the KnightLM cookbook 0.3.0-alpha.1. One new kind in the shared file would
stop both from promoting or collecting.

This departs from the approved plan, which said there would be no second store.
The alternative was a patch release of both older engines first.

### D2. `registry.db` is the commit point for champion moves

- A champion move is one compare-and-swap transaction in the model registry.
  The evidence (verdict, pins, actor, reason) is stored on the history row.
- `ChampionChanged` in `exp-ledger.jsonl` is a projection of that row, keyed by
  `registry_seq`. `blut exp reconcile` adds any that are missing.
- A champion row without evidence was written by an older binary. It is
  recorded with cause `External`, and `blut exp submit` refuses until the
  champion is rescored or rolled back.

### D3. Reserved aliases

- `champion` and `arm.<arm>[.s<seed>]` are reserved. Only `blut exp` moves them.
- An experiment claims its model name, one to one, at the first
  `blut exp champion set` or `blut exp submit`. `blut exp init` claims nothing.
- A model hash belongs to exactly one model name (`register`,
  src/model_registry.rs). One checkpoint therefore cannot be the champion of
  two model names.
- `arm.<arm>` points at the arm's first declared seed, the checkpoint that can
  be promoted. It never points at the best seed.
- Arm names starting with `champion-` are reserved for the engine. The replicate
  arm is `champion-r-<fp12>`, where `<fp12>` is the first 12 hex digits of the
  config fingerprint. There is one per champion config.

### D4. Shape of a trial

- A trial is a train job, then one eval job per subject. A detached driver unit
  runs it.
- The subjects are:
  - the arm's checkpoint;
  - the champion, when `rescore_champion = "per-trial"`. This is a global-cache
    hit when nothing changed;
  - for a config-level verdict, any champion-config or challenger seed that has
    no scorecard under the verdict's comparability digest (purpose
    `ConfigRescore`).
- An experiment's model is identified by the lineage `ArtifactContentId` of the
  node whose stage is `model_stage`.

### D5. Format compatibility

Older binaries share these files, so every change is additive:

- no new run-ledger kinds;
- no SQLite `SCHEMA_VERSION` or `user_version` bump;
- no new registry history kinds. An older binary replays a kind it does not know
  as a promotion (`MoveKind::from_column`, src/registry_db.rs);
- every new field is omitted when empty (`skip_serializing_if`);
- `RunEnded.metrics` omits non-finite values. JSON has no number for them, and a
  reader that meets anything but a number there counts the line as malformed.

One exception, 2026-12-23 (GPU release modes, docs/PARTICIPATION.md P12): the
`outcome` value `preempted`, a run that gave its GPU back at a checkpoint and will
resume. Without it a trainer that writes its own record (blut_core's `OUTCOMES`) has no
way to end a handed-off run. A binary at or before 0.4.0-alpha.1 counts such a line as
malformed, so it refuses `mark-canonical` and `gc` while the line is in the file:
upgrade every binary that shares the ledger before a trainer writes it.

### D6. Two levels of verdict

| Level | Test | Question it answers |
|---|---|---|
| Checkpoint | Paired, per item: the challenger's first-seed checkpoint against the champion's checkpoint | Is this checkpoint better? Promoting `@champion` needs this. |
| Config | Seed permutation: the challenger's per-seed values against those of champion-config seeds | Is this config better? |
| Auto | Config level when both sides have enough seeds for that test to reach a decision, else checkpoint level | The strongest of the two that the evidence allows |

- A config-level test uses one value per (config fingerprint, seed), all scored
  under one comparability digest. Counting a pair twice would be
  pseudo-replication.
- A claim about a config needs a config-level verdict. That covers blocking a
  fingerprint and drawing conclusions from a sweep.
- Arms generated by a sweep are tested at family size `[arms].max_generated`, so
  splitting one sweep into many small ones does not gain confidence.
- Families, looks and early stopping are specified in section 9, EX-stats.

### D7. Exit codes

0, 1, 2, 3, 75 and 130, as listed in section 6.

### D8. Hidden until the release package (done)

Every new command, flag and help change was hidden until the release package
unhid them together. Done on 2026-12-21 (owner decision): every 0.4 command
and flag is visible. Only internal plumbing stays hidden: `node-exec`,
`queue tick`, `queue install-tick` and `queue prune-jobs`. A test holds the
hidden surface to that list.

### D9. Actor and approval

The actor is `$BLUT_ACTOR`, else `$USER`. An approval is an audit record of who
said yes. It is not authentication.

### D10. Who writes run-ledger records

- `blut recipe run`, `blut plan run` and train-role trial jobs write
  `RunStarted` and `RunEnded`.
- Eval jobs, champion-eval jobs and command DAGs started by a bare `blut run` do
  not. They would otherwise look like seed replicates.

### D11. No policy promotes a run to canonical

No policy appends `Record::Promoted`. A policy moves one alias, `champion`, and
nothing else.

### D12. Identifiers

- A run's `run_uid` is its job id. `blut plan resume` attempt n adds `~a<n>`.
- A trial attempt is a new job, so its `run_uid` is that job's id. The trial
  attempt number is stored only in `trial.json` and `TrialStarted`.
- `BLUT_JOB_ID` does not change across resume attempts. Trackers and the SDK key
  on it.

### D13. Scorecard identity

- A scorecard measures one checkpoint (`model_id`) on one suite under one
  comparability digest. Its id leaves out the eval job and the trial.
- Its key is (experiment, tenant, `suite_hash`, `model_id`,
  `comparability_digest`).
- The first measurement for a key wins. An identical re-measurement changes
  nothing. A different one is linked to the existing scorecard and is not
  stored, so a noisy judge cannot be rerun until it gives a better score.

### D14. Looks

- A verdict uses a look only when a target or guardrail test ran on new
  evidence, or when it rejects an arm for an early-stopped or diverged seed.
- Looks are counted per (config fingerprint, champion `model_id`,
  `suite_hash`). Renaming an arm does not reset the count.
- Recording a verdict is idempotent on its evidence digest: the same evidence
  never uses a second look.
- `exp init --script` plans two looks, so each is tested at half of alpha.

### D15. A script is a one-node cookbook

Scripts, arms and cookbooks share one declaration, one validator and one stage.
Otherwise the same rules would be written twice and drift apart.

### D16. Nodes are data for two engine stages

They are not plugins and not new stage types. Plans stay self-contained, and ADR
0078 and 0111 stand. The cost is that graph views show the stage name `node` plus a
label, and that cookbook nodes and compiled stages do not mix in one plan in v0.1.

### D17. The arm loads, the suite scores

Each side runs its own code, in one process per model. Rejected:

- importing both models into one process, where the second `train.py` silently
  becomes the first;
- asking for a self-contained export, which many models cannot produce;
- asking for a separate predict program, which is more than a few lines. `predict`
  stays reserved for models whose environment cannot run the scorer.

### D18. Copy the code; identify the environment and the data

Code is small and changes hourly. An environment is gigabytes and changes rarely,
and a disk that is nearly full cannot hold one per arm. Detecting a change and
refusing is honest and cheap. Building an environment from the lock file can come
later.

### D19. The preflight measures, and never judges

It uses the real queue, the real containment and the real suite, so it finds real
problems. It records no score, so it cannot be used to peek at a result, and it
costs no look. Running out of time is not a failure.

### D20. Standalone is part of the format

This is the owner's decision quoted in section 1. It is checked by running the
program without BLUT, not by reading a promise in the file. A cookbook has no
"trusted" flag, and BLUT does not call itself a sandbox: nodes run as you, contained
in memory and process tree only.

### D21. One seed is an answer about a checkpoint

A plain WIN or LOSS needs several seeds on both sides. Short scripts get them by
default. Long ones get one seed first, a line that says what it means, and one
planned test to settle it. Two looks are paid for in advance, so following BLUT's
own advice never uses up the error budget.

## 4. Files

`<data>` is `$BLUT_TRAIN_DATA_DIR`, else `~/.local/share/blut/train-data`.

```text
<spec dir>/
  experiment.toml             the experiment (schema blut.experiment/v1)
  arms/<arm>.toml             one arm (blut.arm/v1), or arms/<arm>/arm.toml
  spaces/*.yaml               search spaces for `arm sweep`

<data>/
  run-ledger.jsonl            existing; only optional fields are added
  exp-ledger.jsonl            experiment records (D1)
  exp/                        $BLUT_EXP_STATE_DIR overrides it
    <exp>/trials/<trial>.lock   held by the trial's driver
    <exp>/trials/<trial>/       scratch for the trial, BLUT_TRIAL_DIR
    items/<tenant>/<sha256>.jsonl   per-item scores, written once

<job dir>/
  trial.json                  the job's experiment, arm, seed, role and subject
  track/metrics.jsonl         metric points, for jobs that print any
  track/params.jsonl          parameters
```

| Store | Change |
|---|---|
| `registry.db` (`$BLUT_REGISTRY_DB`, else `registry.db` under `$LAMU_TRAIN_DATA_DIR` when that is set, else `~/.local/share/blut/registry.db`) | New tables for model origins and for the experiment that owns a model name; nullable actor, reason and evidence on history rows |
| `lineage.db` | A new params table |
| `track.toml` (`$BLUT_TRACK_CONFIG`, else the XDG config directory) | Tracker mirrors and their routes. Never part of `broker.toml` |

A spec directory is found in this order:

1. `--dir`;
2. `$BLUT_EXP_DIR/<exp>`;
3. `experiments/<exp>/experiment.toml`, walking up from the current directory to
   the git root;
4. the directory recorded when the experiment was last declared;
5. `~/.config/blut/experiments/<exp>`.

## 5. CLI

Commands that print a result
take `--json`. The lineage views `blut exp compare` and `blut exp resolve` moved
to `blut compare --by recipe` and `blut lineage resolve` in 0.4, and their handle from
`experiment://` to `run://`; `exp` means champion/challenger experiments only.
The old verbs are refused with exit 2 and a message naming the new spelling,
and `experiment://` handles resolve on read forever.

```text
blut exp init <exp> --recipe R --model M (--suite NAME | --suite-recipe R --model-arg A)
blut exp init <exp> (--script FILE | -- PROGRAM ARGS...) --score FILE:FUNC --metric NAME:higher|lower:MIN
blut exp try FILE                     a script from file to verdict
blut exp list
blut exp board <exp> [--format text|md] [--follow]
blut exp watch <exp> [<arm>...]

blut exp champion set <exp> <model-ref | hash | job:ID> --reason WHY
blut exp champion set <exp> --train --reason WHY [--seeds N]
blut exp champion show|rescore <exp>
blut exp champion replicate <exp> --seeds N

blut exp arm new <exp> <arm> --hypothesis WHY [--from REF] [--set k=v]... [--dry-run]
blut exp arm new <exp> <arm> --hypothesis WHY (--script FILE | -- PROGRAM ARGS...)
blut exp arm list|show|diff|check|kill|park|revive|rebase
blut exp arm sweep <exp> --hypothesis WHY (--sweep k=a,b | --space FILE --algo ALGO)
blut exp arm import <exp> <arm> --hpo JOB[:TRIAL]

blut exp submit <exp> <arm>... [--seeds N] [--foreground] [--rerun --reason WHY]
blut exp approve|cancel|pause|unpause|resume

blut exp verdict <exp> <arm> [--md] [--recompute]
blut exp curves <exp> <arm> [--metric M]
blut exp score <exp> --job JOB
blut exp use <exp> <arm> [--seed N] [--path]
blut exp promote|reject|rollback <exp> [<arm>] [--reason WHY]
blut exp reconcile|card

blut cookbook check|add|update|list|show|run

blut model list|show
blut track run|status|sync|doctor      (the blut-track sidecar)
```

On a terminal, `exp submit` follows the trials as `exp watch` does; leaving it stops
no trial. `--seeds N` means N seeds on each side: the champion's missing ones are
trained too.

`blut exp trial plan|run` and `blut exp link` are called by the driver unit and
by `blut-track`, not by people.

`recipe run` and `plan run` gain `--intent smoke|probe|campaign` (default
`probe`), which is recorded in the run ledger.

## 6. Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | a failure; for `exp verdict --recompute`, the recomputed verdict differs from the recorded one |
| 2 | usage or spec error |
| 3 | not comparable: the suite or a comparability key differs |
| 75 | not admitted within `--wait`, as in the general runner |
| 130 | cancelled |

A trial's driver unit exits 0 once it has recorded any outcome, including a
failed one. It exits non-zero only when it could record nothing, so systemd
restarts it.

## 7. Open questions and recorded deviations

- **The Hugging Face trainer does not use `blut_sdk.track`.** The approved plan
  had it report through the SDK. The trainer prints the same CONTRACT wire lines
  itself (CB-eval-d), so its Python environment needs no extra package.
- **A second store.** `exp-ledger.jsonl` departs from the approved plan's "no
  second store". D1 gives the reason.
- **A champion set by bare hash cannot be replicated.** It has no origin job, so
  its config is unknown. `blut exp champion replicate` and arms whose parent is
  `@champion` refuse it and ask for `job:<id>`.
- **A rebuild re-measures champion-config seeds.** The default comparability key
  is `blut.eval_code`, the code identity of the eval job. After an engine or
  cookbook rebuild, config-level verdicts measure those seeds again. It is a
  cache hit when nothing the eval depends on changed.

## 8. Packages

Engine packages, in this repository:

| Package | What | After |
|---|---|---|
| GOLD | Goldens of today's behaviour that 0.4 must keep | |
| EX-ADR | This file, the ROADMAP sections, the HTTP guards | |
| EX-FND | Foundation: types, ledger, seams, hidden commands, version 0.4.0-alpha.1 | GOLD, EX-ADR |
| EX-stats | Comparison engine, crate `blut-stats` | EX-FND |
| EX-overlay | Strict overrides and schema path checks for arms | EX-FND |
| EX-spec | `experiment.toml` and arm files, `exp init` | EX-FND |
| EX-track-wire | Metric, parameter and summary lines a trainer prints | EX-FND |
| EX-runrec | Run-ledger records written by the engine | EX-FND, SCH-FND |
| EX-alias-core | Champion and arm aliases in the model registry | EX-FND |
| EX-view | One reader for the CLI, TUI, web pages and SDK; `exp board`, `list`, `curves` | EX-FND, SCH-FND |
| EX-launch | Launch seams and the detached driver unit | EX-FND, SCH-FND |
| EX-notify | Verdict and champion events in `blut-notify` | EX-FND |
| EX-budget | Budget projection, reservation and ceilings | EX-FND |
| EX-stop | Early stopping against the champion's curve | EX-FND |
| EX-score | Scorecards and verdicts; `exp verdict`, `score` | EX-stats, EX-alias-core, EX-view |
| EX-arms | `exp arm` and arm validation | EX-overlay, EX-spec, EX-alias-core |
| EX-track-store | The built-in tracker's store | EX-track-wire, EX-launch, S4-env |
| EX-model-cli | `model list`, `show`, `--json` | EX-alias-core |
| EX-champion-ops | Promotion policy, rollback, reconcile, cache protection | EX-alias-core |
| EX-trial | A trial's train and eval plans | EX-spec, EX-alias-core, SCH-FND |
| EX-tui | Experiments view in `blut-tui` | EX-view |
| EX-web | Read-only experiment pages in `blut-web` | EX-view |
| EX-sdk-track | `blut_sdk.track` | EX-track-wire |
| EX-driver | The trial driver | EX-trial, EX-score, EX-champion-ops, EX-budget, EX-stop, EX-launch, EX-runrec |
| EX-sweep | HPO samplers as an arm generator | EX-arms, EX-score |
| EX-sinks-core | The `blut-track` sidecar and its MLflow mirror | EX-track-store, EX-runrec |
| EX-submit | `exp submit`, approvals, `champion set`; the CPU end-to-end test | EX-driver, EX-arms, EX-view |
| EX-sinks-py | W&B and Trackio mirrors | EX-sinks-core |
| EX-sdk-exp | `blut_sdk.Experiment` | EX-sdk-track, EX-submit |
| CF-manifest | Parser, command-line rules and format document of `blut-cookbook.toml` | EX-FND |
| SA-snapshot | Code, environment and data snapshots; reading a script's text | EX-FND |
| SA-node | The stages `node` and `node_gpu`, their output, the recipe `node` | CF-manifest, SA-snapshot, S4-env |
| SA-script | Scripts as targets and arms | CF-manifest, SA-snapshot, EX-overlay |
| SA-score | The scoring helper and script suites | CF-manifest, SA-snapshot |
| SA-diagnose | Measurements, findings, `exp watch` | EX-view, EX-track-wire |
| SA-preflight | Checks, the smoke run, the record | SA-node, SA-script, SA-score, SA-diagnose, EX-arms, EX-trial, EX-launch, EX-track-store |
| CF-catalog | `blut cookbook`: install, list, plans, the standalone check | CF-manifest, SA-snapshot, SA-node, NS-ids, NS-kinds, EX-runrec |
| CF-examples | Example cookbooks, `exp try`, the script path from file to verdict as a test | CF-catalog, SA-preflight, EX-submit, EX-champion-ops, EX-driver, EX-score |
| REL | Release 0.4.0-alpha.1, together with the scheduling track | all of the above |

SCH-FND and S4-env belong to the scheduling track, NS-ids and NS-kinds to the
namespaces of cookbook names (issues #174 and #175).

Packages in other repositories:

| Package | Repository | What |
|---|---|---|
| CB-eval-a | blut-cookbooks | Evaluation with per-item scores |
| CB-eval-b | blut-cookbooks | A working judge evaluation |
| CB-eval-c | blut-cookbooks | Generic model registration, idempotent dataset registration |
| CB-eval-d | blut-cookbooks | Trainer metrics on the wire |
| CB-R4 | blut-cookbooks | Move to 0.4.0-alpha.1; suites, metric definitions and hints |
| KL-exp | KnightLM | KnightLM's arms loop on `blut exp` |
| LQ-R, LQ-exp | the LamQuant cookbook | Move to 0.4.0-alpha.1, then its campaign loop on `blut exp` |

## 9. Sections the packages fill in

Each package writes only its own section. GOLD, EX-ADR and REL add no behaviour
and have none; packages in other repositories document themselves there.

### EX-FND: foundation

The types, files and seams every other package builds on. Nothing a user sees has
changed: each new command is hidden and says it is not implemented, each new field
is left out when empty, and no file that older binaries share has a new record kind.

**What works now**

| Where | What |
|---|---|
| `blut_types::experiment` | The wire types of experiments: what is declared (`spec`), scorecards and verdicts (`score`), the champion, trials, preflights, the ledger's records (`record`), and `headline()`, the one sentence that states a verdict |
| `blut_types::cookbook` | The manifest of a cookbook, snapshots, and `NodeArgs`, the arguments of a pinned node |
| `exp::ledger` | `exp-ledger.jsonl`. `append_checked` and `update` read, decide and append under one lock |
| `exp::ids` | Content ids. Each has a versioned tag, and what an id covers never changes under the same tag |
| `exp::fingerprint` | `arm_fingerprint`, the only config fingerprint. The seed and the run name are not in it |
| `exp::marker` | `<job>/trial.json` |
| `run_facts` | What a launch knows about its run, `run_uid_for`, and the variables below |
| `cookbooks::install::read_installed`, `commands::node::output` | The list of installed cookbooks; where a node's output or a recipe's checkpoint holds the model |
| `framework::cache::lru_prune_protected` | A prune that keeps what experiments need, and says when that keeps the cache over its limit |
| `LineageDb::open_read_only_at`, `model_registry::open_read_only`, `SnapshotOptions::without_history_ingest` | Reads that create and change nothing |
| a command node's `checkpoint = true` | `BLUT_CHECKPOINT_DIR` and `BLUT_RESUME`, so a retry continues (CONTRACT.md §8) |

Everything else is a stub that names the package that writes it.

**Two attempt numbers (D12).** `BLUT_RUN_UID` is the job id, and `<job>~a<n>` for the
n-th attempt of a `plan resume`. A trial's attempt is a new job, so its number is in
`trial.json` and in `TrialStarted` and never in a run id.

**Variables.** Set last, so no plan can replace one:

| Variable | Value |
|---|---|
| `BLUT_RUN_UID` | the run in the run ledger |
| `BLUT_JOB_ID`, `BLUT_JOB_DIR` | the job; unchanged by a resume |
| `BLUT_EXPERIMENT`, `BLUT_ARM`, `BLUT_SEED`, `BLUT_TRIAL` | when the run belongs to one |
| `BLUT_TRIAL_DIR` | scratch that the trial's jobs share; each job is judged with the trial's jobs before it, so one that is not Open makes the later ones Restricted (docs/EXPORT_BOUNDARY.md §3.1) |
| `BLUT_SMOKE` | `1` in a preflight's smoke run, which belongs to no trial |

The launch sets them from EX-launch on.

**Paths.** `$BLUT_EXP_STATE_DIR`, `$BLUT_CODE_DIR` and `$BLUT_COOKBOOKS_FILE` move
`<data>/exp`, `<data>/code` and `<data>/cookbooks.json`. `$BLUT_ACTOR` names who acts
(D9).

**The trial ticket contract.** What a trial asks the host queue for. Both the
experiment and the scheduling track rely on it; `launch_trial_plan` in
src/cli/recipe.rs carries the same text.

- The class is always explicit: the experiment's, else batch. It is never taken from
  the terminal, because interactive work passes the limits that hold batch work back
  while a person uses the machine.
- Its project and priority are those of the experiment. It is never freezable, never
  superseded and never waits for another ticket with `--after`.
- It is always top-level. It never inherits the lease of a job it is started from: a
  nested launch takes only pool slots, so a GPU trial would run with no GPU lease.
- Its wait is unlimited, bounded by the trial's deadline. Time spent waiting costs no
  budget.

A preflight's smoke run differs in two ways: its class is the caller's or the usual
default, since a run capped at a minute or two may take an interactive place; and it
leaves nothing behind, no run record, no `trial.json` and no entry in the shared cache.

**Changing any of it.** The types, the seams and `exp/mod.rs` are frozen. A package
that needs another field or variant opens a small pull request of its own first. A
field is optional and left out when unset; a variant is always possible, since every
enum is `#[non_exhaustive]`.

### EX-stats: comparison engine

Crate `blut-stats`, `blut_stats::evaluate`. It compares an arm with the champion
under the metric policy and returns one verdict per metric, a decision, the level it
used and whether it used a look. It does no I/O and reads no clock and no
environment; EX-score gathers the evidence and records the verdict.

**Levels (D6).** `checkpoint` pairs the arm's first declared seed (the checkpoint
that can be promoted, never the best seed) with the champion's checkpoint, item by
item. It needs per-item scores with equal `ids_sha256` and a `mean` or
`weighted_mean` aggregate on both sides; without them the target is not tested and
the verdict is indeterminate, "no per-item scores: use level = config". With
`replication = "each_seed"` every declared seed's checkpoint is tested and must
win; seed 0 is still the one promoted. `config` compares the per-seed values of the
arm's seeds with those of the champion's config, at least 2 a side, one per
(config fingerprint, seed), all under one comparability digest. Two seeds of one
side with the same model count once, with a note: the program ignored its seed.
`auto` uses config level when both sides have 2 scored seeds and an exact test can
reach the level, `1 / C(n + m, n) <= alpha'_c` (4 seeds a side at 0.025), else
checkpoint level.

**Tests.** Improvements are signed so that better is positive.

- Paired: the unit is an item, or the weighted mean of a cluster's items with the
  cluster's total weight; a cluster on one side only is not comparable, and so are
  unequal item weights of a weighted mean. The statistic is `T = mean / se` of the
  units (weighted for weighted means and clusters), with `T = +inf, -inf, 0` for a
  positive, negative or zero mean when `se = 0`. Every sign assignment is counted
  up to 16 units, else `resamples` random ones with `p = (1 + #{T* >= T}) /
  (resamples + 1)`, which is never 0.
- Seeds: the difference of the seed means, every relabelling counted up to 200 000,
  else Monte Carlo the same way. The smallest p is 1/20 at 3 against 3 and 1/70 at
  4 against 4.
- A null shifted by `c` tests the improvement minus `c`. For the paired test that
  is approximate when differences are not symmetric (discrete scores), so tests
  against a shifted null need `min_units_shifted` units (30); below that the
  metric is indeterminate and says how many it needs.
- The streams are xoshiro256** seeded by SplitMix64 from `rng_seed ^
  fnv1a64(metric) ^ look`.
- Intervals are percentile bootstraps at level `1 - 2 alpha'` over units, and over
  seeds only with 8 or more a side (fewer is far too narrow).

**Outcomes.** Each target and look is tested at `alpha' = alpha / max_looks /
family_size`, guardrails at `gamma' = guardrail_alpha / max_looks /
family_size`. Under `target_rule = "any"` the p-values of the targets are adjusted
with Holm's method; under `"all"` every target must win, which needs none. With
`m = min_effect`:

| Outcome | When |
|---|---|
| Win | better (`H0: gain <= 0` rejected) and not shown smaller than `m` (`H0: gain >= m` not rejected) |
| Trivial | better, or worse, but shown within `m` |
| Loss | worse (`H0: gain >= 0` rejected) and not shown within `m` |
| Tie | shown within `m` both ways (two one-sided tests), neither direction significant |
| Pass, Fail | a guardrail: `H0: gain <= -margin` rejected, or `H0: gain >= -margin` rejected |
| Indeterminate | anything else, or the smallest p this many units can give is above the level |

A guardrail's verdict carries the pass test in `p_noninferior` and the fail test in
`p_worse_adj`. Cost and information metrics are reported with their difference and
interval; a requirement of theirs that differs marks only them not comparable.

**Decision**, the first that applies: not comparable (suite, tenant, a declared or
shared comparability key, mixed digests, a target or guardrail missing or not
finite, a `null` item score, other item ids, other weights); past `max_looks`,
indeterminate, "this config has used its looks against this champion and suite",
even for a win; a control arm is reported; the champion's checkpoint (checkpoint
level) or config (config level) is rejected as identical; a declared seed stopped
early or diverged rejects the arm (only seed 0 at checkpoint level with
`first_seed`), never computed over the seeds that survived; missing evidence is
indeterminate and names the seed to rerun; a lost target or failed guardrail
rejects; then promote (`any`: a win, no loss, every guardrail passed; `all`: every
target won, every guardrail passed); every target a tie or trivial rejects with no
meaningful improvement; otherwise indeterminate with what would settle it.

**Looks and families (D14).** A verdict uses a look when a target or guardrail test
ran, or when a seed that stopped early or diverged rejected the arm; never when not
comparable, past its looks, identical, a control arm or short of evidence, so a
failed seed never costs one. A sweep's generated arms are tested at family size
`[arms].max_generated` (EX-score sets it), so splitting a sweep gains nothing.

**What would settle it** (`Needs`). The components are the targets (one under
`any`, each under `all`) and the guardrails, times the tested seeds under
`each_seed`; each needs power `power^(1/c)` at Holm's first-step level (`alpha' /
k`) or `gamma'`. Items: `ceil(((z_{1-a} + z_p) * sd / effect)^2)` units, at least
the exact floor and `min_units_shifted`, in items at the current items per
cluster. Seeds a side, with the champion's `m_c` seeds fixed: `ceil(1 / (D^2/K^2 -
1/m_c)) + ceil(z^2/4)` for `D = effect / sigma_seed`; when no number is enough the
champion's config needs `ceil(2K^2/D^2) + ceil(z^2/4)` seeds too, "replicate the
champion".

**Determinism.** Every transcendental function comes from `libm` (a test fails on
any standard-library call in the crate's `src/`), sums run in a fixed order, and
`tests/goldens/evaluation_v1.json` (which records `ALGO`) is reproduced byte for
byte on Linux and Windows. A change to any number the crate returns bumps `ALGO` in
its own pull request (conflict rule 17).

**Calibration.** `src/calibration.rs` simulates item scores with item difficulty,
a checkpoint effect per trained seed, an arm-by-cluster effect and noise. Against
exact binomial bounds it checks the raw p-values, A/A promotions, five null
targets under Holm, guardrails at their margin (continuous and binary, 30 and 200
items), clustered and config-level A/A, three looks, a family of 16 generated arms,
`auto` at 5 seeds a side and the production 9999 resamples; that the sample sizes
`Needs` states give the power they claim; and that five wrong analyses are caught:
unadjusted targets, clusters ignored, full alpha at every look, full alpha for every
generated arm, and items pooled across seeds for a config claim.

### EX-overlay: overrides

An arm is its parent's arguments, a `[set]` table and a list of overrides.
`config::overlay::apply_arm` turns them into the arm's arguments, checked
against the recipe's argument schema at every depth. Its steps, in order:

1. Remove the trial keys (`trial.seed_arg`, `trial.run_arg`) from the parent's
   arguments.
2. Merge `[set]`. A table onto a table merges key by key. Anything else,
   including a list or a list of tables, replaces the value whole. This is
   Hydra's merge and KnightLM's `arms/` inheritance; three KnightLM arms, with
   their `scripts/arm.py` output, are the goldens
   (tests/fixtures/overlay/knightlm).
3. Apply the overrides in order:
   - `k=v` changes a key that is in the arguments or that the schema declares.
     Anything else is an error that names the closest declared key, at most two
     edits away.
   - `+k=v` adds a key that is not there and is an error when it is.
   - `~k` removes a key and is an error when it is not there; `~k=v` removes it
     only when its value is `v`.
   - A missing table on the way to the key is an error for every kind.
4. Refuse each touched trial, `trial.fixed` or `trial.locked` key, naming the
   key and its list. A table that holds one counts as the key. When the caller
   does not allow open paths, also refuse each path the schema cannot check.
5. Apply `trial.fixed` last.

Every error is collected, not only the first. The result holds the arguments,
the paths the schema could not check (`unchecked`), the touched paths, and one
delta per changed leaf. A delta comes from the run diff's own walk
(`lineage_db::diff_args_json`) and carries its origin: fixed, then override,
then set, else drift.

**Typing follows the schema.** A string argument keeps the text: `run=42` is
`"42"`, with one layer of matching quotes removed. An integer or a number must
parse, and `nan` and `inf` do not. An integral value of a `number` argument is
stored as a float, in the parent's arguments too, so `lr=1` and `lr=1.0` give
the same canonical bytes and the same fingerprint. A list takes `[a,b]`, each
item typed by the item type; a table takes a JSON object; an `Option` takes
`null`. Where the schema cannot say, the value is typed the Hydra way and its
path is listed as unchecked.

**Schema paths.** `recipes::recipe::schema_path_status(schema, path)` says
`Known` (with the type), `Unknown` (with the closest declared path and the keys
declared there) or `Open`. It follows `$ref`s into `definitions` and reads the
`allOf` that a documented or `#[serde(flatten)]` field produces, and the
`anyOf`/`oneOf` of an `Option` or an enum, as a union. A map
(`additionalProperties`) or an untyped value (`serde_json::Value`) is `Open`,
and so is everything under it. An object without `additionalProperties` lists
every key it takes, as the shallow check already assumes.
`validate_args_deep(schema, args)` applies the shallow check's rules (required
keys, declared types, no undeclared key in a closed object) at every depth and
returns every problem by dotted path, such as `snapshots.split_ledger` or
`band_weights[1]`.

**Where an override can be added.** `+k=v` exists for keys the schema cannot
vouch for: under a map or an untyped value. There `k=v` for a new key is an
error that says to write `+k=v`. Where the schema refuses the key, `+k=v` is
refused too, because serde would drop the key without a word.

**The lenient readers stay.** `recipe run --set`, partitions and the cookbook
prefill keep their own reading:

| | Arms (`apply_arm`) | `recipe run --set` (Hydra) | Partitions | Prefill |
|---|---|---|---|---|
| Unknown key | error, with did-you-mean | set; a top-level one fails when the recipe compiles | set; fails when the recipe compiles | set; fails when the recipe compiles |
| Missing table on the way | error | `k=v` skipped silently; `+k=v` creates it | top level only | top level only |
| `+k=v` on an existing key | error | overwrites | n/a | n/a |
| `~k` on a missing key | error | ignored | n/a | n/a |
| `run=42` on a string field | `"42"` | `42` | `42` | as written |
| Lists | replace | replace | scalars only | replace |
| Schema check | each touched path, at any depth | top-level keys, when the recipe compiles | the same | the same |

### EX-spec: experiment and arm files

`exp::spec` reads, checks and finds the files of an experiment, and `blut exp init`
writes the first one. Nothing here runs anything from the project.

**Reading.** Each file is read strictly: an unknown key is an error, with the
closest known key for a top-level one. Every table is read on its own and every
error is collected with its line, so one run lists them all. Only an error that
stops TOML itself, such as an integer too large for 64 bits, is reported alone.
`schema` is required and must be `blut.experiment/v1` or `blut.arm/v1` exactly.

`experiment.toml`:

| Key or table | Holds |
|---|---|
| `schema`, `name`, `tenant`, `description` | `name` is required; `tenant` defaults to the default tenant |
| `class`, `project`, `priority`, `comparability`, `max_parallel` | queue class (batch only), fair-share key, -8..=8, comparability keys, trials at once |
| `[target]` | `kind = "recipe"` with `recipe` and `model_stage`, or `kind = "script"` with the keys of a cookbook node: `run` or `call`, `args`, `python`, `lock`, `data`, `loader`, `saves`, `smoke`, `env_pass`, `include`, `exclude`, `root`. `model` for both; it defaults to the experiment's name |
| `[trial]` | `seed_arg`, `run_arg` (recipes only), `fixed`, `locked`, `needs` (a needs string), `timeout` (a duration) |
| `[preflight]` | `enabled`, `run_secs` (10 to 600), `smoke_steps` |
| `[seeds]` | `list`, `per_arm` |
| `[suite]` | exactly one of `name`; `recipe` with `model_arg`, `args` and `datasets`; or `score` (`file.py:function`) with `files`, `data`, `loader`, `python`, `args` and `needs`. `rescore_champion` for all |
| `[[metric]]` | `metric`, `source`, `direction` (`maximize` or `minimize`), `role`, `min_effect`, `margin`, `unit`, `requires` |
| `[stats]` | every field of the statistics policy |
| `[policy]` | `promotion`, `approval` |
| `[budget]` | `gpu_hours` (a number or `"unlimited"`), `wall` (a duration), `usd`, `timeout_factor` |
| `[arms]`, `[use]` | `max_generated`, `allow_open_paths`; `allow_unverified` |
| `[retry]` | `attempts`, `on`, `exit_codes`, `backoff` (a duration) |
| `[early_stop]` | `metric`, `rule` (`margin`, `percentile` or `asha`) and that rule's own keys (`margin` and `patience`; `p`; `min`, `max` and `eta`), `budget_key`, `grace`, `invariant_keys` |
| `[track]` | `project`, `group`, `tags`, `mirror` |

A duration is a number of seconds or text such as `"2h"` or `"1h 30m"`.

A script target trains as the recipe `node`, its model stage is
`exp-<experiment>.train` and its seed key is `seed`; writing `recipe`,
`model_stage`, `seed_arg` or `run_arg` for it is an error. Its declaration is node
`train` with one output, `model`, of kind `exp-<experiment>.model`: the whole output
folder, or the file `saves` names (an output's `from`), loaded by `loader`.
`[target.args]` is read by `cookbooks::manifest::parse_args_table` and the node is
checked by `validate_node`, so a script and a cookbook node obey the same rules.

Arm files, `arms/<arm>.toml` or `arms/<arm>/arm.toml` (both at once is an error):
`schema`, `name` (the file's stem or its folder's name; `champion` and
`champion-*` are refused), `hypothesis` (not empty, not `TODO`), `author`
(`kind`, `id`, `on_behalf_of`), `tags`, `created`, `control`, `[parent]`
(`reference`, default `@champion`), `[set]`, `overrides`, `[seeds]` (`count` or
`list`), `[generator]` and `[script]`. An arm's `[script]` changes a script, so it
needs its own `run` or `call`, or a script target.

**Checks** (`validate`), all collected: valid names; seeds unique and at most
`i64::MAX`, `per_arm` from 1 to the number of seeds; a recipe target's recipe
compiles with its default arguments or its cookbook's prefill, `model_stage` is a
stage of that plan, and the trial keys are arguments of the recipe; a script
target's node passes `validate_node`, and its project folder is known; each
target has a `min_effect` of 0 or more and each guardrail a `margin` above 0,
and neither has the other's key; metric names are unique and one is a target;
`alpha`, `guardrail_alpha` and `power` lie in (0, 1), `resamples` is at least 99,
`max_looks` at least 1 and `min_units_shifted` at least 10; the suite is one this
binary's cookbooks offer, or a recipe they have that compiles with its args;
`class` is not interactive or ci; `priority` is in -8..=8; `project` is not empty;
`max_generated` and `max_parallel` are at least 1; `timeout_factor` is at least
1.5; `run_secs` is in 10..=600.

**Finding a spec directory** (`find_spec_dir`): `--dir`; `$BLUT_EXP_DIR/<exp>`;
`experiments/<exp>/experiment.toml`, walking up from the current directory and
stopping at the first folder that holds `.git`; the folder of the latest
`experiment_declared` record of the tenant and experiment; then
`~/.config/blut/experiments/<exp>`. Each place but `--dir` counts only when it
holds `experiment.toml`. A script's project folder is `[target] root`, else the
folder that holds `experiments/`; a spec directory anywhere else needs `root`.

**Hashes.** `policy_hash` is `ids::policy_hash` of the metrics. `suite_hash` is
`ids::suite_hash` of `suite_canonical`, the only implementation:

- a recipe suite is its recipe, model argument, args, datasets and the schema
  version of each stage of its plan; a suite by name is the cookbook's suite;
- each `dataset://` handle, in the args or the datasets, is replaced by its
  manifest sha256. One that does not resolve is an error, unless `--offline`:
  then every handle becomes the sha256 of its text and `"offline": true` is
  recorded. A suite with no handles hashes the same either way;
- a `score` suite is the frozen pins of `script_suite::pins`, and nothing about
  any arm.

`declared` builds `experiment_declared`: the sha256 of the file's bytes, the
spec directory as an absolute path, both hashes, the policies, project and
priority, the pins of a `score` suite, and the acting user.

**`blut exp init`.** It writes `experiment.toml` with `create_new`, after checking
the text it would write; a check that fails writes nothing. It then appends one
`experiment_declared` and nothing else: the model name is claimed by the first
`exp champion set` (D3). A second run is refused, and so is an experiment the
ledger already declares.

- `--recipe R --model M` takes `model_stage`, `seed_arg`, `run_arg` and `locked`
  from the cookbook's `experiment_hints`. Without a stage hint it needs
  `--model-stage`, and the error lists the recipe's stages. Without a seed hint
  the seed key is `seed`, which the check then requires the recipe to have.
- `--script FILE` and `-- PROGRAM ARGS…` take `[target]` from SA-script's
  scaffold, which reads the file and runs nothing, and print what it read.
- The suite is `--suite NAME`, `--suite-recipe R --model-arg A` or
  `--score FILE:FUNC`; the scorer's data files come from the scaffold, and a file
  given to both training and scoring is a warning.
- `--metric NAME:higher|lower:MIN_EFFECT`, repeated, declares the targets.
- Every experiment gets `[seeds] list = [0, 1, 2, 3, 4]` and `promotion =
  "approve"`. A `--score` suite adds `level = "auto"`, `max_looks = 2` and
  `gpu_hours = "unlimited"`; with `--recipe` it also says that `[suite]` needs
  `python` and `loader`.
- `--dir` chooses the folder; else `$BLUT_EXP_DIR/<exp>`, else
  `experiments/<exp>` here. `--tenant`, `--offline` and `--json` work as
  elsewhere.

**Not yet.** Until CF-manifest lands, `[target.args]` and `[script] args` are
refused and every script target fails its check, because `parse_args_table` and
`validate_node` are still stubs. Until SA-script and SA-score land, `exp init
--script`, `-- PROGRAM` and `--score` stop at the scaffold, and a `score` suite
has no hash.

### EX-track-wire: trainer wire lines

CONTRACT.md revision 1.2 (§9 to §12) and `blut_types::track`: what a trainer
prints for the built-in tracker, and how the engine reads it. Before this only the
LamQuant cookbook's runner read `BLUT_METRIC`, and the standard cookbook dropped it.
Nothing in the engine calls it yet: EX-track-store feeds each output line through it,
and EX-sdk-track prints the lines from Python.

**Lines.** Besides §1's bare control lines, a trainer prints `BLUT_CONTRACT`,
`BLUT_STATUS`, `BLUT_METRIC`, `BLUT_PARAMS`, `BLUT_SUMMARY`, `BLUT_IDENTITY` and
`BLUT_ERROR`, each followed by one space and one JSON object. `classify_line` names
each line, in this order: a prefix; a JSON object whose `kind` is one of §1's six; a
tqdm bar (`<int>/<int>` then `[`); plain output. It never fails and never panics:

| Line | Classified as |
|---|---|
| a known prefix whose payload does not read | `Malformed`, never plain output and never progress |
| any other `BLUT_` word | `Plain`, so a later revision's lines pass an older reader |
| a JSON object without a prefix and with another `kind` | `Plain`: a program's own JSON logging is not a protocol error |
| `BLUT_ERROR`, whatever its text holds | `Error`, never progress |

**Values.** A value that is not finite is the string `"nan"`, `"inf"` or `"-inf"`.
Bare `NaN`, `Infinity` and `-Infinity` tokens, which Python's `json.dumps` writes by
default, are read as those strings (the LamQuant runner's repair, with its tests).
`step`, `epoch` and `total` are coordinates in every line and never metrics;
`kind` and `phase` are labels. Every other number becomes a metric value; booleans
and other strings do not.

**Records.** `TrainerLine::to_track` makes the record the tracker keeps, a
`TrackLine` tagged by `kind`: `metric` (numbered by `seq`, with the resume `attempt`),
`params` (flattened to dotted names), `summary`, `identity` or `gap`. A metric
point's own `kind` is stored as `event`, since `kind` tags the record. A control line
gives a point from its numbers, as `fold_metrics` reads them today; a bar, an error
report or a line with no values gives none. The function reads no clock: the caller
passes `at_ms` and the next `seq`.

**Environment.** §10 lists the variables a run gets (`BLUT_RUN_UID`, `BLUT_JOB_ID`,
`BLUT_NODE_IDX`, `BLUT_STAGE_NAME`, `BLUT_RUN_DIR`, `BLUT_TRACK`, and the experiment's),
what a cookbook node or script gets (`BLUT_OUT_DIR`, `BLUT_SEED`, `BLUT_SMOKE`) and
the standalone rule: a program also runs when no `BLUT_` variable is set.
`blut_types::track` names the four variables EX-FND did not.

**Goldens.** `tests/contract/track_stream_v1.golden.jsonl` is what §12's reference
call script prints, and `blut_sdk.track` must print the same bytes.
`track_stream_v1.expected.jsonl` holds the records made of it, and
tests/contract_golden.rs checks both golden streams, the repair, the prefixes,
tqdm bars and, by property, that no input panics. `fuzz_classify_line` fuzzes the
same function. `scripts/contract_lint.py --stream` accepts every 1.2 line and a
stream with no control lines, and fails an invented prefix, a bare token and a
value that is neither a number nor one of the three strings.

### EX-runrec: run records

The engine writes `RunStarted` and `RunEnded` itself (D10), in `src/run_record.rs`.
Nothing else in the run ledger changed: no new kind, and every new field is optional
(D5). GOLD's `run_ledger_v1.jsonl` and `help_plan_run.txt` are unchanged.

**Which launches write them**

| Launch | `RunStarted`, `RunEnded` | `trial.json` |
|---|---|---|
| `recipe run` (any launcher, sweep combos included), `plan run`, `hpo run` | yes | no |
| run facts with role `train` | yes | yes |
| run facts with role `eval` or `champion_eval` | no | yes, with the role |
| a preflight's smoke run (`run_facts.preflight`) | no | no |
| a bare `blut run`, `recipe declare --run` | no | no |
| `plan resume` | when the first launch wrote a `RunStarted` | kept |

A launch is a run when its run facts carry an intent (`recipe run` and `plan run` set
`--intent`, `probe` by default; `hpo run` sets `probe`) or the role `train`.
`--intent smoke|probe|campaign` is visible (D8).

**What a record holds**

| Field | From |
|---|---|
| `run_uid` | the job id; `<job>~a<n>` for the `n`th attempt of `plan resume`, with `parent_run_uid = <job>` and `attempt = n` |
| `experiment` | the run facts', else `--experiment`. A recipe's default label (its own name) is not recorded |
| `identity.config_fingerprint` | the run facts', else `arm_fingerprint(recipe, resolved args, keys)`, where the keys are the recipe's `seed_arg` and `run_arg` (`Catalog::experiment_hints`), else `seed`. Replicates of a plain run group in `ledger compare` |
| `seed` | the run facts', else the integer at the first key in the args |
| `identity.git_sha`, `code_identity`, `started_unix` | the job's launch provenance |
| `datasets` | the `dataset://` handles the recipe's args resolved (its `RecipeMarker`) |
| `host`, `arm`, `trial`, `track` | this host's name; the run facts |
| `outcome` | done is `completed`, cancelled `killed`; a failure is `oom` (`StageError::OutOfMemory`, or a failure code with `OOM` as a word, such as `E_OOM`), `diverged` (`StageError::Diverged`), `preempted` (`StageError::Preempted`: it gave its GPU back at a checkpoint, D5) or `failed` |
| `tier` | `run_ledger::classify(intent, duration, None)`: no recipe declares a bar yet |
| `metrics` | `framework::track::summary_values` (empty until EX-track-store), else the final value of each metric the nodes reported (`step = -1`, the largest across nodes; for an HPO search, the best trial's nodes). Non-finite values are left out |

**Ending a run once.** `run_record::finish_run(job, state, src)` is the only terminal
state write in `cli/recipe.rs`, `cli/mod.rs`, `cli/plan_resume_spec.rs`,
`cli/k8s_run.rs`, `cli/hpo.rs`, `jobs.rs` (`cancel_job`) and `broker/recover.rs`
(`fail_job`). It appends `RunEnded` before it writes the state, under the ledger's lock
and only when the run started and has not ended, so a launcher and a racing `blut
cancel` record one end. A ledger that cannot be written is reported on stderr and
never fails the job. The gate in `tests/run_record.rs` lexes those files (comments
and literals blanked, `#[cfg(test)]` items removed) and fails on any other terminal
`write_state`; its self-test plants drift on temp copies.

**Resume.** Once a resume holds its admission and lock, `run_record::resume_run` ends
the attempt before it if nothing did (its driver died with the machine: in the job's
terminal state, else `failed`), counts the attempt in `<job>/run_attempt`, writes the
attempt's `RunStarted` when the first launch was a run, and returns the variables
installed with `ExecCtx::with_run_env`: `BLUT_RUN_UID=<job>~a<n>`, `BLUT_JOB_ID=<job>`,
and the trial's from `trial.json`. Both resume paths do this, the recipe-marker one
and `plan_resume_spec::resume`. Who ends a run reads the attempt from the same file.

**Not yet.**

- `trial.json` of an eval job has no `subject`: `RunFacts` has no field for it, and
  `run_facts.rs` is frozen. An `FND-add` pull request that adds `subject` to
  `RunFacts` and passes it in `RunFacts::marker` is needed before EX-driver; the
  launch writes whatever `marker()` returns, so nothing here changes then.
- `plan run` does not resolve registry handles (only `recipe declare` calls
  `resolve_plan_spec_registry_args`), so a PlanSpec run records no datasets.
- The variables of a first launch come with EX-launch.

### EX-alias-core: aliases

The model registry (`model_registry`, in `registry.db`) holds the aliases of
experiments. Every change to it is additive (D5): three nullable columns and
two tables, no new history kind and no `user_version`. A 0.3.0-alpha.1 binary
still reads and writes a registry this one has opened.

**Alias classes.** `classify_alias(alias, governed)` gives `Open`, `Governed`,
`Champion` or `Arm {arm, seed}`. `champion`, `arm.<arm>` and
`arm.<arm>.s<seed>` are reserved: the arm name follows the arm grammar (the
engine's `champion-…` arms included), and the seed is a plain decimal of at most
`i64::MAX`. Any other alias under `arm.` is an error. `promote`,
`promote_governed` and `rollback` refuse a reserved alias, and the error says
that only `blut exp promote|rollback` moves it. Open aliases, `@candidate` among
them, behave as before.

**Tables.**

| Table | Holds |
|---|---|
| `model_pointer_history` | Gains nullable `actor`, `reason` and `evidence` (JSON). A plain move leaves them `NULL` |
| `model_origins` | Which job produced a hash: node, artifact kind, location, host, experiment, arm, seed, seed index, config fingerprint. Key `(model_hash, job_id)`: a deterministic retrain gives a second origin of one hash |
| `model_experiments` | Which experiment owns a model name, one to one: key `(tenant, name)`, unique `(tenant, experiment)` |

`add_column_if_missing` replaces the migration of the `kind` column. A registry
opened read-only (`open_read_only`) is never migrated; every reader below
treats a missing column as `NULL` and a missing table as empty.

**Arm aliases.** `register_arm_model(origin)` runs in one IMMEDIATE
transaction. It registers the hash under the experiment's model name (a hash of
another name is refused, as `register` refuses it), records the origin, points
`arm.<arm>.s<seed>` at the hash with the evidence
`{"status":"unverified","job_id":…}`, and points `arm.<arm>` at it only for seed
index 0. `arm.<arm>` is therefore always the checkpoint that can be promoted,
whichever seed finishes first. The experiment must own the model name. A second
call with the same origin changes nothing.

`exp::aliases::on_train_end(job)` reads `trial.json` and, for a train job,
registers the output of node `model_node`. A marker without `model_node` is an
error, never a guess. The hash is that node's `ArtifactContentId`. The
location is the node's stage directory, or the
`.artifact-import/<id>` directory inside it when the output came from the cache,
and the host is this one.

**The champion.** `champion_gate(evidence, policy, pinned)` is pure:

| Decider | Passes when |
|---|---|
| `Auto` | the policy is `auto`, the decision is `promote`, and the suite is the pinned one |
| `Approved` | the policy is `approve`, the decision is `promote`, and the suite is the pinned one |
| `Override` | the decision is `promote`, `reject` or `indeterminate`, never `not_comparable`, and the suite is the pinned one |
| `Bootstrap` | there is no pinned champion, and a reason is given |
| `Repin` | a reason is given; the checkpoint must be the champion |
| `Rollback` | never: a rollback is `rollback_champion` |

`policy_hash` is recorded and never compared, because scorecards carry no
policy. A champion without pins (external) cannot be the base of a verdict.

`promote_champion` moves `@champion` in one IMMEDIATE transaction. It checks, in
order, that the model name belongs to the evidence's experiment; that the hash
has an origin in the evidence's arm, so it is the checkpoint the verdict judged;
that the champion is still the one the caller expected (hash and pins digest),
else `ChampionMoveError::StaleVerdict`; that the gate passes, a bootstrap finds
no champion and a repin keeps the checkpoint; and, when an operator put
`champion` in `$BLUT_MODEL_GOVERNED_ALIASES`, that the operator's gate passed.
The history row then stores the decider's actor and reason and the whole
evidence. Of two moves made against one expectation, exactly one commits.

`rollback_champion` replays the champion's trail as an undo stack, as
`rollback` does. A same-hash repin is not a step, but the step takes the
repin's pins. The rollback row copies the evidence of the restored step. A
rollback at the first champion is refused.

`current_champion` reads the pointer and the last history row: hash, pins,
`generation` (that row's seq, which `ChampionChanged.registry_seq` cites),
`since`, actor, and `external`. `external` is true when the last row has no
evidence: an older binary or a plain promote moved it. `champion_stack_hashes`
lists every checkpoint a champion stack holds, which is the current champion and
every rollback target. Arm aliases are not in it.

**Status.** `exp::aliases::model_status(registry, ledger, hash)` derives
`Champion` (or `External` for an external champion), `Archived` (a former
champion), `Verdict(decision)` (the newest verdict that counted one of its
scorecards on the challenger's side), `Scored`, `Unverified` (an origin in an
experiment) or `External`.

**Resolution.** `registry_args` fills `ResolvedHandles.models` for every
`model://` and `model-path://` handle. A reserved alias also records the
status. An arm's checkpoint without a verdict is refused when the experiment
that owns the name sets `use_policy.allow_unverified = false`. The policy is read
from the `experiment.toml` of the experiment's newest declaration, and a file
that cannot be read fails closed. `model-path://<name>@<alias>` resolves to the
location of the pointed hash when that path exists on this host. Otherwise it
fails and names the host the checkpoint is on. `plan resume` compares the
re-resolved arguments with the recorded ones, as before, so it refuses once an
alias moved.

### EX-view: board and views

One reader and one cell formatter, as the queue view has them (#145):
`exp::view` reads, `exp::render` turns what it read into text, and the CLI, the
TUI, the web pages and the SDK show those values and compute none of their own.
The types are in `blut_types::experiment::view`. A value that is not known is
`None` in the JSON and `-` in text, never `0`.

**Sources, all read only.** `exp-ledger.jsonl`; the host queue
(`snapshot_with` without history ingest), joined to trials by
`TrialStarted.job_id` and read only when a trial has a job the ledger has not
seen end; `lineage.db` and a live job's `status.jsonl`, for curves;
`registry.db`, for the `@champion` and `@arm.<arm>` pointers; a train job's
`trial.json` and `plan.json`, for its train node. Nothing reads
`experiment.toml`, recomputes a statistic, creates a file or reconciles a record.
A read-only connection to a WAL database may create its `-wal` and `-shm` files;
SQLite does that by design.

| Function | Returns | Schema |
|---|---|---|
| `list(src, opts)` | every experiment the options show, with withheld, malformed and unknown counts | `blut.exp-list/v1` |
| `board(src, exp, opts)` | the experiment, its champion, policy, budget, arms and trials | `blut.exp-board/v1` |
| `curves(src, exp, arm, metric, opts)` | the arm's training curves beside the champion arm's | `blut.exp-curves/v1` |
| `scorecard_diff(src, exp, arm, opts)` | the arm's first-seed scorecard beside the champion's | `blut.exp-scorecard-diff/v1` |
| `verdicts(src, exp, opts)` | every verdict and every champion move | `blut.exp-verdicts/v1` |

`ViewOptions` has `for_tenant`, `export`, `at_unix_ms` (the time elapsed times are
measured to), `without_queue` and `all_revisions`. An export withholds an
experiment whose tenant is restricted or cannot be parsed
(`run_ledger::exportable`), and a withheld experiment reads as absent, the same
`None` as one that does not exist. A name declared in two shown tenants is an
error that names them.

Each function has an export form (`list_export`, `board_export`,
`curves_export`, `scorecard_diff_export`, `verdicts_export`) that also takes
the export boundary (docs/EXPORT_BOUNDARY.md §7.4) and returns the view's
typed cloud form (`blut_types::cloud::experiment`: `ExpList`, `ExpBoard`,
`CurveSet`, `ScorecardDiff`, `VerdictHistory`), built from admitted ids,
words and measures only and emitted through the Gatekeeper. An experiment
the boundary leaves out is not counted: the list has no withheld count. Within an
open experiment it leaves out, before anything is drawn, a trial any of whose
jobs the boundary withholds (no row, and no part of an arm's state, the
budget or the live count; another revision's trial of the same id is judged
by its own jobs), a scorecard whose checkpoint, eval job or training run it
withholds (the trial still reads as scored), a verdict whose champion it
withholds, that is computed from a scorecard left out, or that names a seed
of a trial left out, and a preflight any of whose jobs it withholds, with a
refusal for a failed preflight that may be drawn from it. A champion move
that rests on a verdict left out names no verdict.

**The champion** comes from the newest `ChampionChanged` of the experiment's
model: its checkpoint, arm, seed, time, suite and cause. `external` is true when
that cause is `External` (reconcile wrote it, D2). `consistent` is true when the
registry's `@champion` points at the same checkpoint. A move made outside
`blut exp` and not yet reconciled is therefore inconsistent, and the board says
to run `blut exp reconcile`; so is a registry pointer the ledger records no move
for.

**Verdicts.** An arm shows the newest verdict of its current revision, labelled
as its headline is: the word, with `1 seed` beside it for a checkpoint-level
verdict (`WIN, 1 seed`). A verdict is stale once the champion moved after it,
unless that move rests on the verdict itself.

**Arm states**, the first that holds:

1. `promoted`: the champion's newest move went to this arm;
2. `rejected`, `killed`, `parked` or `withdrawn`: its newest disposition, until
   one revives it;
3. `scored`: its current revision has a verdict;
4. `scoring`: a trial is being scored, or one was scored and the verdict is not
   in;
5. `running`: a trial trains, or has a job the queue cannot place;
6. `queued`: a trial waits to start or to be admitted, or is held or paused;
7. `awaiting_approval`;
8. `draft` when nothing was queued, else `ended`: every trial ended and none was
   scored.

Trials of an earlier revision are left out unless `all_revisions` asks for
them; the arm counts how many.

**Trial states.** While its newest job runs, from the queue:

| Job | Node that runs or waits | Trial |
|---|---|---|
| queued or running | held | `held` |
| queued or running | paused | `paused` |
| queued or running | pending or queued | `queued` |
| running | running, or none | `running` for a train job, `scoring` for an eval job |
| paused | any | `paused` |
| done, `TrialEnded` not recorded yet | | `scoring` |
| failed, cancelled | | `failed`, `cancelled` |

Once it ended, from its `TrialEnded`: `scored` when an eval job after the newest
train job has a scorecard; else `completed` gives `scoring` for a train or
champion-eval job and `failed` for an eval job; `early_stopped`, `preempted`,
`budget_exhausted` and `not_admitted` give `stopped`; `diverged`, `oom`,
`failed`, `lost` and `timed_out` give `failed`; `cancelled` and `refused` stay
themselves. Before a job: `refused`, `awaiting_approval` or `queued`. When the
queue cannot be read, the board carries `queue_error` and a running trial is
`unknown`; so is one whose job the live queue no longer lists.

A waiting trial shows its holds by name: `capacity`, `pool`, `paused`,
`presence.cpu|ram|gpu`, `fair.cap` and `dependency`. Any other hold, and a hold
kind a later version adds, shows its full text. Its priority and project come
from its ticket.

**Curves.** Only the train node of train jobs: `trial.json`'s `model_node`, else
the plan node whose stage or label is `model_stage`, else a plan's only node. An
ended job is read from the lineage index (`metric_series_node`), a live one, or
one the index lacks, from its log (`fold_metrics_at`); both give one point per
step, the later value of a repeated step, so they agree. The x axis is the
update's `step`, else its `epoch`, else its place. Points that are not finite are
dropped. A curve longer than 500 points keeps its first and last point and the
lowest and highest of each bucket between them. `metric` picks the metric, else
the experiment's `display_curves`, else every metric the node reports.

**Scorecard diff.** The scorecard of the arm's seed-index-0 trial (the checkpoint
that can be promoted) beside the champion's scorecard on the same suite, else its
newest. It is comparable when both exist with one suite and equal comparability
keys; every difference is listed.

**CLI** (every command takes `--json`):

```text
blut exp board <exp> [--tenant T] [--format text|md] [--follow [--interval 2s]] [--all-revisions]
blut exp list [--tenant T]
blut exp curves <exp> <arm> [--metric M] [--tenant T] [--all-revisions]
```

An experiment or arm that does not exist exits 2. `exp curves` without `--json`
prints one line per curve: its first, last and lowest point.

**Measured** on 2026-12-11 at commit 25052cd7, with `examples/blut_cli` built by
`cargo build --release --example blut_cli` with LTO off and 16 codegen units, on
this 32-thread host at load 32. The data was synthetic, because this host has no
experiment ledger yet: the fixture ledger repeated for 3,000 experiments (114,000
lines, 55 MB) and a live job whose `status.jsonl` is 64 MiB (410,000 steps).

| Command | Wall time, 3 runs | Peak memory |
|---|---|---|
| `blut exp board digits` | 2.57 to 2.82 s | 374 MiB |
| `blut exp curves digits conv --json` | 0.76 to 0.81 s | 436 MiB |
| `blut exp list` | 0.31 s | 240 MiB |

Most of the board's time is the host queue snapshot, which reads the live job's
log three times (the job summary, its display state and the node fold). The
ledger costs what `list` costs. Pull request #198 lists the generator, the
commands and every run. A timing against a real ledger is still owed.

### EX-launch: launch and driver unit

**Launch seams.** `prepare_compiled_plan_launch` (src/cli/recipe.rs) reads EX-FND's
launch options:

- a preset job id is used as it is. It must have the shape `jobs::new_job_id` makes
  (`YYYYMMDD-HHMMSS-NNNNNNNNN`) and name no existing job;
- a control policy runs under the NaN safety net (`KillOnNaN` first, as `hpo run`
  layers it);
- a deadline bounds the whole plan, waiting included;
- every launch sets `BLUT_RUN_UID`, `BLUT_JOB_ID` and `BLUT_JOB_DIR` for its
  processes. The trial variables come only with run facts that carry them, and a
  trial's run uid is its job id.

`launch_trial_plan` applies the trial ticket contract above. It keeps only the
project and priority of the ticket metadata it is given, and marks the launch
top-level and batch unless the trial names a class. Its wait is unlimited unless
the caller gave one. `launch_preflight_plan` files a top-level ticket in the same
way; its class and wait are what the caller gave, else the usual defaults.

**Busy is not failed.** On a host without `broker.toml` a launch takes the scheduler
lock and fails at once when another process holds it. The error still prints
`acquire_exclusive: …`, and its type is kept: `launch_preflight_plan` returns
`Busy` naming the holder, and `launch_trial_plan`'s error holds a
`PlanError::NotAdmitted` of node 0, so the trial driver records the trial as not
admitted. A node not admitted within its wait is `Busy` for a preflight too. Exit
codes of `recipe run`, `plan run` and `blut run` do not change.

**`--wait unlimited`** waits until the node is admitted, cancelled or the plan's
deadline passes. An explicit `--wait` is never replaced by the class default.
`launch.json` records it as `"wait_unlimited": true` without `wait_secs`; a launch
without it writes the record as before, and `plan resume` keeps it. The `--wait`
help text changes with REL.

**The driver unit.** `exp::unit::spawn_driver(exp, trial, attempts, class)` starts
`blut exp trial run <exp> <trial>` detached:

```text
systemd-run --user --collect --unit=blut-trial-<exp8>-<trial> --description=…
  [--slice=<S>] -p Restart=on-failure -p RestartSec=30 -p StartLimitIntervalSec=1h
  -p StartLimitBurst=<attempts+1> -p TimeoutStopSec=60 <env>
  [--expand-environment=no] --working-directory=<spec dir> -- <blut> exp trial run <exp> <trial>
```

- `<exp8>` is the first 8 hex digits of the SHA-256 of the experiment name. The
  trial id keeps letters, digits, `-` and `_` (anything else becomes `_`) and at most
  64 characters; a changed id gets 8 hex digits of its own hash, so two ids never
  share a unit. The name is deterministic: a second spawn of a live trial (active,
  or activating between restarts) returns `AlreadyLive` and starts nothing.
- `<S>` is the class's `[queue.slices]` entry (`pools::slice_for`). Without one the
  driver would land in `app.slice`, which the scheduler reads as desktop load, while
  it scores and bootstraps in-process.
- `<env>` is `PATH`, `HOME` and, when set in the caller, `LAMU_TRAIN_DATA_DIR`,
  `LAMU_TRAIN_JOBS_DIR`, `BLUT_REGISTRY_DB`, `BLUT_EXP_STATE_DIR`, `BLUT_EXP_DIR`,
  `BLUT_ADMISSION_DIR`, `BLUT_BROKER_CONFIG`, the four `XDG_*_HOME`, `BLUT_ACTOR`,
  `BLUT_MODEL_GOVERNED_ALIASES`, `BLUT_CODE_DIR`, `BLUT_COOKBOOKS_FILE` and every
  `LAMU_CACHE_*`. They go by name from systemd 250 and by value before it.
  `BLUT_PARENT_LEASE`, `BLUT_PARENT_JOB` and any name ending in `_TOKEN`, `_KEY` or
  `_SECRET` are never passed.
- From systemd 254 the command is passed with `--expand-environment=no`; before it
  every `$` of the program and its arguments is doubled.
- `<spec dir>` is the experiment's spec directory (the lookup `find_spec_dir`
  documents); an experiment without one starts nothing.
- `$BLUT_SYSTEMD_RUN` replaces `systemd-run`, as `$BLUT_SYSTEMCTL` does `systemctl`,
  and the version probe asks it.

`linger_enabled()` checks `/var/lib/systemd/linger/$USER`; `user_bus_available()`
asks `systemctl --user show-environment`. Nothing enables lingering.

**Tests**: `tests/exp_unit.rs` (argv goldens for systemd 256, 252 and 249 through
the shim `tests/fixtures/exp/systemd-run-shim.sh`), `tests/exp_launch_seams.rs`
(through `run_from`), and `src/exp/unit/launch_seam_tests.rs` for the `pub(crate)`
seams. Starting a real unit is host verification, still owed.

### EX-notify: notifications

To be written by EX-notify.

### EX-budget: budget

`exp::budget` projects, reserves and caps the GPU time of every job of a trial,
train and eval alike. Its functions are pure: they read an `ExpLedgerRead`, a job
directory or numbers the caller gives, so EX-submit and EX-driver call them inside
`ExpLedger::append_checked` or `update`.

**Units.** Budgets, reservations and `TrialEnded.gpu_ms` are GPU-milliseconds.
Duration estimates (`broker::history::estimate_node`) and node timeouts are
wall-clock. Every boundary converts: `gpu_ms = wall_ms × gpu_count` and
`wall_ms = gpu_ms / gpu_count`, rounded up for a reservation and down for a
ceiling. `gpu_count` is the node's GPU need after `[queue.default_needs]` for the
trial's class (EX-trial supplies it). Resource needs come from recipe declarations
(ADR 0133) and the experiment's `[trial]` needs, never from estimates.
`gpu_hours = "unlimited"` (or infinite) is no limit; a negative or NaN value allows
nothing.

**Projection.** `project(nodes, read, request, history)` takes, for the job's role,
the first that exists:

1. the p80 of this arm's completed jobs of the role (`TrialEnded.gpu_ms`);
2. for a train job, the newest preflight estimate of the arm's config fingerprint
   × 1.2 × the GPU count. It comes before the champion's time, because a changed
   script's own measurement is the better guess;
3. the p80 of the champion arm's completed jobs of the role;
4. per GPU node, `estimate_node`'s p80 × its GPU count, else its declared timeout
   × its GPU count, summed.

A plan with no GPU node projects 0 GPU-ms. With none of these, an unlimited budget
gives 0 GPU-ms from source `unknown`, so a script that prints no step line can still
become the first champion; a limited budget refuses with `TrialRefusal::Budget`
(`projected_gpu_ms` = `u64::MAX`) and a hint naming `blut exp arm check <exp>
<arm>`, which measures one. The workload key is the node's label, else its stage
name, as in `broker::history`.

**State.** `BudgetState::from_ledger` folds one experiment:

- spent = Σ `TrialEnded.gpu_ms` + Σ `PreflightRecorded.gpu_ms`;
- reserved = every `TrialStarted` of any role with no `TrialEnded` for its job. A
  `TrialEnded{not_admitted}` releases its reservation at 0 GPU-ms;
- queued = the projection of each queued trial until it starts, is refused or is
  cancelled (the experiment or its arm).

`check(spec, state, projection)` refuses once spent ≥ budget, and when the
projection is more than budget − spent − reserved − queued. `reserve(ledger,
started, spec)` checks and appends a `TrialStarted` under the ledger's one lock,
without the trial's own queued projection, so of two drivers racing for the last
of a budget exactly one wins.

**Ceilings** (GPU nodes only). The reservation is the node's p80 × its GPU count and
is used only for accounting. `node_ceiling` gives the hard ceiling in wall-ms:

- unlimited budget: the node's declared timeout;
- limited budget: `min(timeout_factor × p80_wall, (budget − spent − other live
  reservations) / gpu_count)`. A 4-GPU node therefore gets a quarter of the wall
  time a 1-GPU node gets from the same remainder. Without a p80 the declared timeout
  stands in for the first term;
- CPU-only nodes, such as CPU eval stages, get no budget ceiling, only their
  declared timeout: a host may run batch work at idle CPU weight, so a CPU node can
  legitimately run past `timeout_factor × p80`.

A script node has no declared timeout unless `[trial] timeout` sets one;
`script_timeout_ms` then gives the larger of 1 h and `timeout_factor` × the
preflight estimate, else 24 h (14 s estimated gives 1 h, 4 h gives 12 h). EX-submit
prints the value. So every trial has a hard timeout and a hung script cannot hold a
GPU for ever. `outcome_for_timeout` maps a job stopped at its ceiling to
`budget_exhausted` when the budget term bound it, else `timed_out`. The budget can
be overrun by at most the concurrent ceilings minus their reservations; `exp board`
shows the overrun, and no new job starts once spent ≥ budget.

**Clocks.**

- Node timeouts are pause-aware (`PauseClock`).
- The plan deadline (`wall_secs`) is an absolute instant. It keeps running while the
  trial is held by presence, fair-share or dependency holds.
- GPU time is charged from `StageAdmitted`, net of pauses. Queue holds cost no
  budget, but they do use up the deadline.

`gpu_ms_of_job(job_dir)` reads `status.jsonl`: for each node, `StageAdmitted` to its
end, less its paused intervals, × the GPU devices granted (the plan's declared GPU
count when the admission carried no grant). Every admitted attempt counts; a node
still open is charged up to the last line.

**Money.** Only when `[budget] usd` is set, `check_usd` prices GPU time at the
caller's GPU-hour rate (`cost::projected_micros`): committed plus projected must fit
the experiment's `usd`, and the projection must pass `cost::budget_guard` for the
tenant. `read_cap` fails closed, so a missing `budget.toml` refuses then, and only
then.

**Tests**: `tests/exp_budget.rs`, and the fold of status lines in
`src/exp/budget.rs`.

### EX-stop: early stopping

`exp::stop` stops a challenger's training when it is behind the champion's curve.
It is a pure `ControlPolicy` that the trial driver installs through
`LaunchOptions.control`, under the `KillOnNaN` safety net, so a NaN is a
divergence and never an early stop.

**Reference curve.** `ReferenceCurve::from_jobs(db, jobs, metric, budget_key)`
reads `metric` with `LineageDb::metric_series_node` for each train node of the
champion's config: the champion arm's seeds, control arms and replicate arms. The
store's x axis is a step's `step`, else its `epoch`, else a count of the node's
updates. For a `budget_key` that is neither `step` nor `epoch`, each point's budget
is the value of `budget_key` at the same step, which the store keeps as a metric.
At budget `b`, each seed's value is its last point at or before `b`. A seed with no
point there, or whose last point is more than one reporting interval behind `b`
(the median gap between its points), has no value. With no seed value there is
no decision.

**The policy.** `ChampionStop::new(spec, direction, curve, train_nodes)` judges
only the trial's train nodes. For each `StageStep` it reads the budget with
`budget_key` (a dotted path, `hpo::scheduler::dotted_u64`), else the store's step
coordinate. It reads the metric with `dotted_f64`. Gauge steps are skipped, as the
store skips them. It decides nothing before `grace`, on a missing or non-finite
value, or where the curve has no value. When `budget_key` is `epoch` and the
update also carries `step`, the store's axis is `step`, so the update is not
judged. "Worse" follows `direction`. `EarlyStopSpec` has no direction, so the
driver passes the direction the experiment or the cookbook declares for the
metric.

| Rule | Stops when |
|---|---|
| `margin` | worse than every champion seed at `b` by more than `margin`, for `patience` observations in a row (0 counts as 1); an observation with no reference neither extends nor breaks the run |
| `percentile` | worse than percentile `p` of the champion seeds at `b` (`hpo::median::MedianStop`); needs three seeds with a value at `b` |
| `asha` | at the first observation at or past an unjudged rung `min · eta^k ≤ max`, not in the top `1/eta` of the champion seeds there. Every rung up to `b` is judged at once. A rung with no reference is judged at the next point that has one. `StageStep` is lossy, so a rung need not be hit exactly |

A stopped node stays stopped. The policy writes nothing but its `DecisionCell`, a
`StopDecision {metric, step, score, reference, rule}` set once. The driver reads
it to classify the pruned job as `EarlyStopped` and puts it in `TrialEnded.stop`.

**Disabled.** `disabled_reason(trial_spec, arm_deltas, curve)` is `None` when the
trial asked for no early stopping or may use it. Otherwise it gives the reason the
driver records in `TrialStarted.early_stop_disabled`:

- the champion has no curve of the metric;
- the arm changes an `invariant_keys` path, or a path above or below one;
- the model stage is `command`, `command_gpu`, `node` or `node_gpu`. These report
  no `StageStep` until the built-in tracker (EX-track-store) reads their output
  lines, and that package removes the rule.

**Statistics.** A stopped declared seed makes the arm `Reject` (EX-stats precedence
rule 5), and that verdict consumes a look (D14). Stopping can only cause rejections,
never promotions, and verdicts are never computed over survivors.

**Tests**: `tests/exp_stop.rs`, and the curve and rung helpers in
`src/exp/stop.rs`.

### EX-score: scorecards and verdicts

An eval job becomes a scorecard (`exp::scorecard`), and an arm's scorecards
become a verdict (`exp::verdict`). Both read and append `exp-ledger.jsonl` only;
per-item scores are copied into a store of their own.

**What works now**

| Where | What |
|---|---|
| `exp::scorecard::from_eval_job(job)` | The scorecard of an eval job, with its item files checked and kept |
| `exp::scorecard::record(ledger, card)` | `Recorded {id}`, `Existing {id}` or `Conflict {existing_id}` (D13); `scorecard_id()` is what the eval job's `TrialEnded.scorecard_id` names in every case |
| `exp::items_store::{store, read, path}` | `<exp state dir>/items/<tenant>/<sha256>.jsonl`, written once, read-only, its digest checked on every read |
| `exp::verdict::{evaluate, missing, record_if_complete, recompute, latest_recorded}` | The verdict on an arm now, the scorecards it still needs, appending it once complete, and computing a recorded one again |
| `EvalReport::{new, scorecard_block}` | A report without a struct literal, and its `blut.scorecard` block |
| `blut exp verdict`, `blut exp score` | The CLI |

**A scorecard.** `from_eval_job` reads the job's `trial.json`: it must be an
`eval` or `champion_eval` job and name its subject (D4). The suite is that of
the trial's newest `TrialQueued` before the job started, else the newest
declaration's. Every `eval.report` output of the job (a stage directory whose
`output.metadata.json` says so) is searched, in node order, for its report: a
JSON file in the stage directory, or in `.artifact-import/<content id>/` after a
cache hit, whose top level holds `blut.scorecard`. A node with two such files is
refused. The evaluator of a report is the stage that wrote it.

- Metric names two reports share are prefixed `<evaluator>.`; the others keep
  their name. A name still taken after that is refused. The items file of a
  renamed metric is written again with the new column name, one canonical line
  per item, so a column always has the metric's name in the scorecard.
- Comparability maps are joined; one key with two values is refused.
  `blut.eval_code` is then set to the eval job's code identity (the digest of
  `LaunchProvenance.code_identity` in `provenance.json`); a job without one is
  refused, and so is a report that sets the key to anything else.
- Items: the file must be `blut.items/v1`, inside the report's folder, have the
  SHA-256, line count and id digest the block says, and pass
  `blut_stats::ItemTable::parse_jsonl` (sorted unique ids, finite numbers). For a
  measured `mean` or `weighted_mean` metric with a column, `|mean(items) - value|
  <= 1e-6 * max(1, |value|)`, which a sum in 32-bit floats meets. `null` scores do
  not count, and an item of a weighted mean needs a weight. An `opaque` metric
  with a column is refused. The file is then kept in the items store, and only
  measured means with a column carry its reference. A cache hit restores the
  files its artifact names, which may be the report alone; then the items come
  from the store, where an earlier scoring of the same output kept them.
- A job with no block anywhere gives each final value of its status stream
  (`fold_metrics_at`, step -1) as one opaque number over one item. Two nodes
  with different finals of one metric are refused.

`record` decides under the ledger's lock. The key is (experiment, tenant,
suite, checkpoint, comparability digest): the first scorecard under it counts,
the same measurement again changes nothing, and a different one is never stored.
The items file of a measurement that conflicts stays in the store (it is named
by its content), and no scorecard names it.

**A verdict.** Everything comes from the ledger, read up to a point:

- the metric policy and comparability list: the experiment's newest
  declaration. The arm: its newest revision, and its trials with that
  fingerprint (not `config_rescore` ones), by seed index;
- the suite `S`: that of the arm's newest `TrialQueued`;
- each seed's model: its newest train job that left one (completed, early
  stopped or diverged). A `--rerun` replaces it, and its new scorecard changes
  the evidence digest, so it costs a look (D14). The model id comes from a
  scorecard whose subject names that train job;
- the target digest `D`: the comparability digest of the newest scorecard on
  `S` of one of those models. Every scorecard is looked up by key under `S` and
  `D`, so one verdict never mixes suites or eval code;
- the champion: the newest `champion_changed` of the model name. Its checkpoint's
  evidence is the scorecard under that key, whichever subject recorded it: a
  champion eval, or its own trial scorecard from when it was a challenger. A
  champion pinned to a suite other than `S` is not comparable (`suite_hash`):
  no test runs, no look is used, and nothing is listed as missing;
- at level `config`, and at `auto` once the arm declares two seeds, one more
  checkpoint per (pinned config fingerprint, seed): the first train job that
  left a model among the champion's arm, the control arms and
  `champion-r-<fp12>`, the arm being judged left out. The champion's own seed
  is its checkpoint. A seed of that config that stopped early or diverged is
  not counted;
- the look: 1 + the verdicts before it that used one, for the same
  (fingerprint, champion, suite), whatever arm recorded them.

`blut_stats::evaluate` decides. The verdict then records the scorecard ids of
both sides, the seed rows with their scorecards, `evidence_digest` (the
scorecards of both sides and each seed's outcome), `looks_left` (`max_looks`
less the looks used, this one included), `arms_tried` (configs with a
look-using verdict against this champion and suite, this one included),
`changed` and `cautions` from `exp::target` against the champion's arm, and the
statistics' notes that `Needs` does not already say. `family_size` is
`[arms].max_generated` for an arm a sweep made under `generated_family = "cap"`.
`settle_seeds` is none with no look left or when the target ignores its seed;
after a checkpoint-level verdict under `auto`, the length of `[seeds].list`;
after an indeterminate config-level one, the larger of the seeds `Needs` asks for
on either side.

`[arms]` and `[seeds]` are not in the ledger, so they are read from
`experiment.toml` in the declared spec directory, and only when needed. The file
must have the declared SHA-256: a later edit is not declared yet, and the verdict
is refused until `exp submit` declares it again. `recompute` takes the two
values from the recorded verdict instead, and says so in its notes.

**What is missing.** `missing` lists each checkpoint without a scorecard under
`S` and `D`: arm seeds whose model completed, the champion's checkpoint and its
config's seeds. With no arm scorecard yet there is no `D`, and only arm seeds are
listed. Each `RescoreNeed` names the side, the seed, the subject for the eval
job's `trial.json`, and the model's location from the registry's origins (a
model no scorecard names is found through the trail of `@arm.<arm>.s<seed>`).

**Recording.** `record_if_complete` appends under the ledger's lock when:

- every arm seed's trial has ended: no job runs, something ended or refused it
  after its newest `TrialQueued`, and a completed train job was followed by an
  eval job;
- `missing` is empty;
- at level `auto` or `config`, no trial of the champion's config is queued or
  running.

It appends nothing when a verdict with the same evidence digest against the
same champion exists, in any arm, so the same evidence never uses two looks.
The action is `awaiting_approval` for a promote under `approve`, `auto` under
`auto`, else `none`. `recompute` computes the arm's newest recorded verdict from
the lines before it; it is the same when the verdict ids are equal, and
otherwise lists the JSON paths that differ.

**CLI.** `exp verdict <exp> <arm> [--tenant T] [--json|--md] [--recompute]
[--changed-only]` prints the newest recorded verdict, or, when none is recorded,
what the evidence says now (and says so on stderr). The text form is the
headline, its `next` commands, a table of metrics and one of seeds, and a line
with the level, look, family and digests. `--json` is the verdict with
`headline`. `--recompute` prints whether the bytes are the same;
`--changed-only`, which needs it, prints only the paths that differ. Exit 3 when
not comparable, 1 when a recomputation differs or was recorded by another
`ALGO`, 2 for a usage error or an experiment, arm or recorded verdict that does
not exist. `exp score <exp> --job J [--json]` records an eval job's scorecard
and says whether it was recorded, there already, or a conflict (exit 0 for all
three: linking is not a failure).

**`exp ledger compare`.** `run_ledger::compare` returns `Indeterminate` when a
value is not finite. A NaN compared false with everything, so no permutation
counted as extreme and the p-value came out 0. Finite input gives the same
result as before (GOLD `ledger_compare_v1.json`).

### EX-arms: arms

`exp::arms` resolves an arm, `exp::parent` finds what it starts from and
`exp::diff` says what differs. `blut exp arm new|list|show|diff|check|kill|park|
revive|rebase` are their verbs.

**Parents.** `[parent] reference` is one of:

| Reference | Arguments |
|---|---|
| `@champion`, `@<alias>` | The checkpoint's origin job (`model_registry::origins`): its `recipe.json` (`source_args`, else `args`). When the origin names an arm of this experiment, that arm's `ArmCreated.resolved`, which also holds a script's declaration and code. A script job without an arm record falls back to `[target]`, with a warning |
| `job:<id>` | The job's `recipe.json`. An HPO job (`hpo.json`) needs `job:<id>:<trial>`: the record holds the base arguments, and the trial's overlay is laid over them. `:<trial>` on a plain job is an error |
| `arm:<name>` | The arm's newest registration, else its file, resolved the same way. A loop is an error that names it (`x -> y -> x`) |
| `defaults` | The recipe's default arguments (`Catalog::prefill_args`), or the script target |

The trial keys are removed first. `champion_seq` records the champion's trail row
then. Resolution fails closed: no champion names `exp champion set <exp>
job:<id>`; a champion with no origin, set by bare hash, says `set the champion by
job:<id> so its config is known`; a champion moved outside `blut exp` (D2) names
`exp champion rescore` and `exp rollback`.

**Checks** (`arms::resolve`, shared by `arm new`, `arm check` and `exp submit`),
all collected:

1. a valid arm name that is not the engine's (`champion`, `champion-*`), and a
   hypothesis;
2. the parent resolves. When the file recorded a champion generation or a parent
   fingerprint that differs now, that is a warning naming `arm rebase`;
3. to 5. `config::overlay::apply_arm` with `allow_open_paths`: overrides parse,
   no trial, fixed or locked key is touched, unknown paths are errors with a
   did-you-mean, open paths are listed in `unchecked`. A script arm, or an arm of
   a script, goes through `target::resolve` instead (SA-script), with target id
   `node` and trial key `seed`;
6. the arguments a trial would get (the first seed, a run name) pass
   `validate_args_deep`, then `validate_args_against_schema`;
7. the recipe compiles with them; `--resolve` resolves `dataset://` and
   `model://` handles first;
8. identity, by config fingerprint:
   - the parent's own config is refused unless `--control` (or `control = true`).
     A parent without an arm record is fingerprinted as an arm that changes
     nothing, so `lr=0.01` on a champion trained with `lr=0.01` is its config;
   - the config of another open or parked arm is refused, naming it: looks are
     counted per config (D14), so a copy would not reset them;
   - a config whose arm was killed by hand, or rejected by a config-level verdict
     (the disposition's `reference`), is refused unless `--revive WHY`. A reject
     on one checkpoint only warns (D6). A parked config warns;
9. the experiment's recipe is in this binary, else a named error.

**The engine's arms.** `arms::resolve_replicate` builds `champion-r-<fp12>`
(`replicate_arm_name` of the champion's config fingerprint): parent `@champion`,
no changes, control. A script champion is resolved with `Freeze::Parent`. It
skips the identity checks, so it is never refused as the champion's own config
or as a copy of itself; a new champion config gets a new name. A champion without
an origin cannot be replicated. `arms::resolve_bootstrap` builds `champion-0`
(parent `defaults`, control) for `exp champion set --train`. Both return the arm
file they would have (`EngineArm {spec, resolved}`). No person can create a
`champion` name: `arm new`, `rebase --as` and the arm file reader refuse it.

**`arm new`** writes `arms/<arm>.toml` with `create_new`, so of two writers of
one name exactly one succeeds. `--set k=v` goes to `[set]`, typed by the
recipe's schema (a string argument keeps the text); `--set +k=v`, `--set ~k` and
`--override` go to `overrides`. `--seeds N` or `--seed-list A,B`, `--tag`,
`--control`, `--revive WHY`, `--from REF` (default `@champion`), `--resolve`,
`--dry-run` and `--json`. The author is `$BLUT_ACTOR`, else `$USER`; `--author
ID` names another person; `--agent ID` or `$BLUT_AGENT_ID` makes it an agent's,
on behalf of the user. The file records the parent as resolved (model, job,
fingerprint, champion generation), which is how staleness is noticed later, and
it is read back with `spec::parse_arm` before it is written. `--script FILE` or
`-- PROGRAM ARGS` add a `[script]` table from `scaffold::from_script` or
`from_command`; under a script parent only what differs is written. After
writing a script arm, `arm new` runs `preflight::run` (a GPU wait of 60 s;
`--no-gpu`, `--run-secs N`, `--no-preflight`). A failed preflight leaves the
file, ends with `then: blut exp arm check <exp> <arm>` and exits 1. `--dry-run
--json` prints `blut.arm-new/v1`: the file's path and text and the resolved arm.

**Lifecycle.** `arms::created_record` is what `exp submit` appends at the first
enqueue. A file is editable until one of its trials is queued or live, or has a
scorecard: before that a changed file is the next revision (`ArmCreated.revision`),
so a crashed script can be fixed under its name; after that it is refused with
`blut exp arm rebase <exp> <arm>`, which writes `<arm>-r2` (then `-r3`, …, or
`--as NAME`) from the same changes against the parent as it is now. `kill`, `park`
and `revive` need `--reason`; on an arm that has only a file they append its
`ArmCreated` first and then the `ArmDisposition`, under one ledger lock.
Reviving an open arm is refused.

**Views.** `arm list` shows every arm with a file or a registration: state
(`draft`, `open`, `killed`, `parked`, `rejected`, `withdrawn`), revision,
parent, config, and a `*` when the champion moved since the arm was written.
`arm show` adds the deltas, the rows that differ from `@champion` (drift where
nobody asked for them) and, for a submitted script arm whose script changed
since, `<file> changed since <arm> was submitted` with the command for a new arm.
`arm diff` lists the deltas, the champion rows, the code delta
(`snapshot::code::diff`) and the data and package changes (`target::changed`).
`arm check` exits 0 when the arm passes, 2 when a check refuses it and 1 when its
preflight fails.

**Not yet.** Until SA-script lands, `target::resolve` and the scaffold are stubs,
so every script arm and `--script` stop with their "not implemented" error; the
preflight call is tested with a resolver and a preflight of the test's own.

### EX-track-store: built-in tracker

The engine reads every line a command or node stage prints, on stdout and on
stderr, through `MetricSink::feed_line` (S4-env's pump calls it once per complete
line) and keeps what CONTRACT.md §9 says to keep.

**Where a line goes.** A control line or a `BLUT_METRIC` line still goes out as a
`StageStep`, as written, so `status.jsonl`, `blut logs`, the HPO reader, KillOnNaN
and the TUI see what they saw; it is also recorded as a metric point when it has
values. A progress bar (`42/100 [..`) goes out as `StageStep {step, total}`, at
most once a second per node, and is not recorded: it is progress, so a script
whose only output is a tqdm bar has progress and a time estimate and no track
file. `BLUT_PARAMS`, `BLUT_SUMMARY` and `BLUT_IDENTITY` lines are recorded;
`BLUT_ERROR` is returned to the stage; anything else is output.

**The store.** One writer per job, on a thread of its own, started beside the
status writer and joined with it before the launcher reads the job.
`track/metrics.jsonl` holds metric points, summaries and the gap line;
`track/params.jsonl` holds params and identity. Nothing exists until the first
record, so the shims' bare `blut run` builds get no `track/` directory. Lines
reach the thread through a bounded channel of 8192 records; a full channel
blocks the stage's output pump and so the trainer's stdout, and nothing is
dropped, while the status broadcast stays lossy. `seq` is assigned in file
order, continues from the file's last point on `plan resume`, and points carry
`attempt` from 2. A torn last line from a crash is ended before appending.
`BLUT_TRACK_MAX_MB` (2048) caps both files; the records past it are counted, and
one `gap` line with the count is written when the job ends.

**Variables.** Each node's processes get the launch's variables (EX-FND,
EX-runrec), then `BLUT_TRACK=1`, `BLUT_NODE_IDX`, `BLUT_STAGE_NAME` and
`BLUT_RUN_DIR` (the attempt directory). The engine's keys win over the node's
`env` and `env_pass`.

**Parameters.** When the store is created, the engine first writes one
`origin: engine` record per plan node, but only for a run: a job with a
`trial.json`, or whose `BLUT_RUN_UID` has a `RunStarted` (`recipe run`, `plan
run`, `hpo run`, a trial's train job). A bare `blut run` and a preflight
(`BLUT_SMOKE=1`) get none. Keys are `<stage>.<dotted>` plus `blut.recipe` and
`blut.class`. For `node` and `node_gpu` they are `node.args.*` (the program's own
arguments), `node.code` and `node.env` (the snapshot ids). Every other stage's
arguments are recorded without `env` and `env_pass`, so no variable's value is
ever stored.

**Index.** `fold_metrics_at` reads a node's points from the track file when it
has any, and only the other nodes from `status.jsonl`, whose early steps a long
run rotates away. `wall_unix` is `at_ms / 1000`. The x axis is `step`; a point
without one (an epoch's validation) goes at the node's latest step, else at its
epoch, else at a per-node counter, so epoch 3 is never plotted at step 3, and a
point's epoch is stored under its own metric, `epoch`, which is never a
headline. `ingest_job` adds the track file's params to the additive `params`
table and each node's stage to `node_stages`; `metric_series_stage` and
`final_metrics_stage` filter by stage. `SCHEMA_VERSION` and `user_version`
stay 5. `summary_values` (the last finite value per summary key) feeds
EX-runrec's `RunEnded.metrics`.

### EX-model-cli: model commands

`blut model` lives in `cli/model.rs`. It reads the registry through
EX-alias-core's API (`list_pointers`, `history_records`, `origins`,
`name_owner`, `classify_alias`) and the experiment ledger through
`exp::aliases::model_status`; it writes nothing new.

| Command | Prints |
|---|---|
| `model list [--tenant T] [--name N] [--experiment E] [--json]` | One row per pointer: name, alias, short hash, when it moved (UTC), class, status, origin. `--experiment` keeps the model name the experiment owns |
| `model show <hash\|model://…> [--tenant T] [--json]` | The registration, status, every origin, the pointers at the hash, the model card's `card_hash` (when the lineage index can build a card) and the verdicts that cite it |
| `model resolve … --json` | `{tenant, name, alias, model_hash, class, status}` |
| `model history … --json` | `{tenant, name, alias, moves: [{seq, at, at_unix, model_hash, kind, current, actor?, reason?, evidence?}]}` |

**Class** is `governed`, `champion`, `arm` or `open` (`classify_alias` with
`$BLUT_MODEL_GOVERNED_ALIASES`). An alias under `arm.` that is not a valid arm
alias still reads `arm`. **Status** is `model_status`: `unverified`,
`scored`, `verdict:<decision>`, `champion`, `archived` or `external`. A
champion whose last move has no evidence (a 0.3 binary, or a pointer its trail
does not explain) is `external`, under every alias that points at it.
**Origin** is the newest `model_origins` row: `<experiment>:<arm>.s<seed>`,
else `job:<id>`.

**Verdicts citing a hash**: every `VerdictRecorded` of the model's tenant whose
`champion_model_id` is the hash (role `champion`), or whose
`challenger_scorecards` include a scorecard of the hash (role `challenger`),
in ledger order.

**History evidence** is summarized: `experiment`, `arm`, `seed`, `verdict_id`,
`status` and `job_id` as stored, `decision` and `decided_by` as their variant
name, and `pins.suite_hash` as `suite_hash`. Evidence of any other shape is
printed whole. `actor` is the name the move recorded (`$BLUT_ACTOR` for a
`blut exp` move); a plain `blut model` move records none.

**Text is unchanged.** `resolve` and `history` print exactly what 0.3 printed
(GOLD's `model_resolve_history_v1.txt`); only resolving an arm alias at a
checkpoint no verdict has judged adds a warning on stderr.

**Reserved aliases.** `model promote` refuses `champion` and `arm.*` before
it checks the candidate or runs any governance gate, naming
`blut exp promote|rollback`; `model rollback` refuses them in the registry
with the same words.

### EX-champion-ops: champion policy

Who moves `@champion`, and when. Every move goes through the registry
(`promote_champion` or `rollback_champion`, EX-alias-core), which is the record
of truth (D2). Right after it, `exp::reconcile::record_moves` appends the
move's `ChampionChanged` under the ledger's lock, once per
`(tenant, model, registry_seq)`, together with any earlier row the ledger lacks,
so the ledger lists the moves in registry order. No path appends
`Record::Promoted` (D11).

**Moves** (`exp::champion`):

| Function | Decider | When |
|---|---|---|
| `apply_policy(verdict)` | `Auto` | policy `auto` and a promote verdict; `approve` gives `AwaitingApproval`; a control arm, or any other verdict, `NoAction` |
| `promote_manual(exp, arm, reason, actor, override)` | `Approved`, or `Override` | a promote verdict; `--override` for a reject or indeterminate one; never a verdict that is not comparable (exit 3), never a control arm |
| `bootstrap(exp, ref, scorecard, actor, reason)` | `Bootstrap` | no champion yet |
| `repin(exp, scorecard, actor, reason)` | `Repin` | the champion's own checkpoint, scored on the suite as it is now |
| `rollback(exp, actor, reason)` | `Rollback` | one step back; warns when the restored pins are on another suite than the one declared now |
| `reject(exp, arm, reason, actor)` | | appends `ArmDisposition{Rejected}` with the verdict as `reference`; the arm's aliases stay (D5) |

- A verdict promotes the arm's first declared seed (D3): the challenger
  scorecard whose subject has seed index 0, else `arm.<arm>`.
- The expectation is the champion the verdict was judged against: its
  `champion_model_id`, and the pins of the newest `ChampionChanged` to it
  before the verdict's line. A champion that moved since gives `StaleVerdict`,
  and `exp promote` says to recompute (`blut exp verdict <exp> <arm>
  --recompute`).
- `apply_policy` is idempotent: when the registry trail already holds a
  promotion with the verdict's id, it returns that move and writes nothing.
  `promote_manual` of the checkpoint that is champion already changes nothing.
- When an operator puts `champion` in `$BLUT_MODEL_GOVERNED_ALIASES`, every
  promotion runs `$BLUT_MODEL_GATE_CMD` first, for at most 300 s and before the
  registry is opened. Its change id is the verdict id, or the scorecard id for
  a bootstrap or repin.
- `reject` needs an `ArmCreated`; an arm that was never submitted, or one
  without a verdict, is refused with `use blut exp arm kill <exp> <arm>`.

**The first champion.** `resolve_model_ref` takes a bare hash, `job:<id>` (the
lineage output of the experiment's `model_stage`, else the job's last output)
or `model://<name>@<alias>`. A checkpoint belongs to one model name, so a
`model://other@x` of another name resolves through its origin job to that job's
lineage `ArtifactContentId`. When that is the same hash as `other`'s, it is
refused with `register under <model> by passing job:<id>`; without an origin
job it is refused too. `bootstrap` registers an unregistered hash under the
experiment's model name, records the job's origin, and claims the name when
the experiment has not (with its `ModelClaimed`). A champion set by bare hash
has no origin job, so `exp champion show` says it cannot be replicated.

**Reconcile** (`exp::reconcile::reconcile(exp | all)`), safe to run again:

- (a) a `ChampionChanged` for each champion trail row without one. The cause
  follows the evidence's decider (`Bootstrap` → `Set`, `Auto` and `Approved` →
  `Promote`, `Override`, `Repin`); a `rollback` row with an actor is `Rollback`;
  a row with no evidence otherwise was written by an older binary or a plain
  promote, and is `External` with decider `None` (D2). Evidence this binary
  cannot read is an error, never `External`.
- (b) the newest train job of each trial that ended `completed` and whose
  checkpoint has no origin is registered, as `exp::aliases::on_train_end`
  would have done. An older job never takes an alias back.

`exp reconcile` runs it; `exp promote`, `exp rollback` and `exp champion show`
run it first; EX-driver runs it at start. `exp board` does not: it only reads.
Without a `registry.db` it does nothing and creates nothing.

**Cache protection** (`exp::retention`). `blut cache prune` keeps:

- checkpoints: `champion_stack_hashes` and the `arm.<arm>` checkpoint of every
  open arm (no Killed, Parked, Rejected or Withdrawn disposition after its last
  Revived, and no Reject verdict since). Other seeds stay prunable until 0.5's
  `exp gc`, so a disk is not filled by protected arms;
- code snapshots: the arm code (`target.code`, the node's `code` and its
  model's `code`) behind every hash on a champion stack (through its origin's
  arm and config), of every open arm and of every queued or live trial; the
  suite's `suite_pins.code` of the newest declaration and of the declaration
  each queued or live trial was queued on; and every installed cookbook. A
  `cookbooks.json` that cannot be read stops the prune before anything is
  deleted.

The registry is opened read-only for this; without one nothing is protected.

**CLI** (each takes `--json` and `--tenant`):

```text
blut exp use <exp> [<arm>] [--seed N] [--path]
blut exp promote <exp> <arm> --reason WHY [--override]
blut exp reject <exp> <arm> --reason WHY
blut exp rollback <exp> --reason WHY
blut exp reconcile [<exp>]
blut exp card <exp> [<arm>] [--seed N]
blut exp champion show <exp>
```

`exp use` prints the `model://` and `model-path://` URIs, the hash, the status
(`exp::aliases::model_status`), the location and host of the checkpoint, and,
when it is on this host, its path (`commands::node::output::model_path`). For a
script's model, whose folder holds `blut-node.json`, it also prints the code
snapshot's tree, the interpreter and one shell line that loads the model with
its recorded loader and no BLUT. Until SA-snapshot lands, the tree and the
interpreter are reported as unavailable and the line holds `<code>`.

`exp card` is an export (`export::surfaces::CLI_COMMANDS`): the lineage
card's typed form of the checkpoint (`export::cloud::Card`, built of what the
export boundary admits by the lineage card's builder and hashed once, as it
is printed), through the job of its origin (`model_origins.job_id`) when the
boundary admits it, with `CardExperiment`: arm, seed, its scorecard on the
declared suite and the verdicts on its arm, less any the experiment's export
leaves out. The section changes `card_hash`; `pointers` (every alias on the
checkpoint) does not. A checkpoint with no arm and seed gets no section, an
experiment the boundary withholds reads as no experiment, and a checkpoint
it withholds as an alias that points at nothing. `blut lineage card` is
unchanged.

### EX-trial: trial plans

`exp::trial` builds the plans of a trial and launches nothing. Both builders are
deterministic: the same `TrialSpec` gives byte-identical node args.

**The trial.** `trial_spec(spec, arm, marker, pins)` takes the recipe, the model
stage, the trial keys and the needs from the arm's own target when it has one,
else from the experiment, and the timeout, class, project, priority, early stop
and tracker hints from the experiment. The recipe args are the arm's, then
`trial.fixed`, then the seed at `seed_arg` and the run name
`<arm>-s<seed>-<uid8>` at `run_arg` (`trial_args`). The trial keys go last, so
an arm cannot choose its seed, and a seed above `i64::MAX` is refused. The uid
is the first 8 hex digits of a SHA-256 over the tenant, the trial id and the
config fingerprint: a retry keeps the run name, another trial or a revised arm
gets another. A `node` target has no `run_arg`, so an equal trial is a cache
hit.

**The train plan.** `build_train_plan(reg, spec)` resolves registry handles in
the args as `recipe run` does, compiles the recipe and returns
`TrainPlan {plan, model_node, workloads}`:

- the model node is the one node whose stage is `model_stage`, or, for the
  stages `node` and `node_gpu`, whose `id` is; none or several is an error that
  lists the stages and ids. `model_node` is its topological index, the index
  of its stage directory, which `trial.json` records;
- that node alone gets the trial's needs, else its own. When nobody declared a
  GPU memory, the newest `Passed` or `Partial` preflight of the config fills it
  (`vram_mib_filled`); a stage that uses a GPU and declares no needs then gets
  its own GPU count with that memory. RAM is never added: a RAM need lowers the
  unit's MemoryMax. With `[queue.default_needs]` set and nothing declared, the
  launch's defaults apply and nothing is filled;
- its hard timeout is `[trial] timeout`, else the default the caller passes
  (EX-budget's);
- each workload is a node's label, else its stage name (the `broker::history`
  key), with its GPU count after `[queue.default_needs]` for the trial's class
  and its hard timeout.

What the host says (`broker.toml`, the experiment ledger) is read by
`TrainInputs::from_host`; `build_train_plan_with` takes it as an argument and
reads nothing.

**The eval plan.** `build_eval_plan(reg, spec, pins, subject, smoke)` scores
ONE subject per job. A `score` suite is compiled through the recipe `node` with
`script_suite::eval_args` and the frozen pins, never the files on disk. Any
other suite, named or inline, gets `model_path(subject.location)` at its
`model_arg`: the location itself for a recipe's checkpoint. When every stage of
the plan is a named stage of the binary, the plan is typechecked as `blut plan
check` does (`registry_db::typecheck`); any other plan was kind-checked by its
recipe. A subject's location is its oldest recorded origin with a location, on
this host when one is (`registry_subject`), so the champion scored beside two
trials, and a ConfigRescore of a seed, have the keys of the first eval of that
checkpoint (`invocation_keys`), and `launch_trial_plan`'s shared cache makes
them hits.

`blut exp trial plan <exp> <trial> [--role train|eval|champion-eval] [--json]`
prints a plan, reading the trial as a driver does: its newest
`trial_queued` line, the `arm_created` line of its config fingerprint and the
suite pins of the declaration of its suite hash. Exit 2 when the trial, the
arm or the checkpoint is not there.

### EX-tui: TUI

`blut-tui` has an Experiments view, opened with `E` from the console and from a
cookbook's cockpit. It is read only: it shows what `exp::view` returns, with the
cells `exp::render` prints for the CLI, and nothing in it promotes, rejects or
cancels. blut-tui does not link `blut-types`, so, as in the Queue view, each
view is taken in its JSON form and read back with its type fixed by the
`render` function that prints it.

Three levels, walked down with Enter and up with Esc or `b`:

1. **List**: the cells of `blut exp list`: name, tenant, model, champion (`!`
   when the registry's `@champion` is not the recorded champion, `ext` when it
   moved outside `blut exp`), arms, live trials, the last verdict (its label
   carries the level, `(stale)` once the champion moved) and the policy. Under
   the table, the selected experiment's last verdict in words and what `!` and
   `ext` mean.
2. **Board**: the lines `blut exp board` prints above its table, then its rows
   (`render::rows`), with a SEEDS column in front: an arm's trials as one glyph
   each, ● scored, ◐ running, ○ queued, ✕ failed, ■ stopped (`* o . x #` when
   the terminal is ASCII only), and a trial's own glyph on its row. The selected
   trial shows its holds by name (`presence.cpu`, `fair.cap`, …) and its job.
3. **Detail** of one arm: its rows of the verdict table (`render::verdict_rows`),
   a chart of its training curves beside the champion arm's (`exp::view::curves`;
   champion seeds dim, challenger seeds coloured, a legend naming each seed and
   whether it is live), and the commands that act on the arm (`render::FOOTER`
   with the names filled in). Braille points, or `.` for the champion and `*`
   for the challenger when the terminal is ASCII only. A window too small for a
   chart shows the curves as `blut exp curves` prints them.

| Key | Where | Does |
|---|---|---|
| `E` | console, cockpit, any view | open the Experiments view where it was left |
| Enter | list, board | open the experiment's board, the arm's detail |
| Esc, `b` | every level | detail to board, board to list, list to the view `E` came from |
| ↑↓, `j`, `k` | list, board; detail | select; the previous or next arm |
| `m` | detail | the next metric of the curves |
| `s` | detail | each side's mean over its seeds, or every seed |
| `r` | every level | read again now, curves and verdicts included |
| `Q` | board, detail | the Queue view with the selected trial's job selected (finished jobs shown when it ended) |
| `L`, `G`, `M` | board, detail | that job's log, DAG and metrics; Esc or `b` there come back |

On an arm row, `Q`, `L`, `G` and `M` take the arm's trial that runs or waits,
else its last trial with a job. The mean is drawn at every step any seed of the
side has, each seed read linearly between its points and only within its own
first and last step; it is a way to look at the curves, not a statistic.

**Refresh.** While the view is shown, every refresh tick (1.5 s) reads the list,
or the open board. Curves are read on opening an arm and on `r`; after that at
most every 5 s, only while a trial of the arm or of the champion's arm is live
(a live series, or a running or paused trial on the board), and only when a live
job's `status.jsonl` changed length or modification time since the last read.
Verdicts are read on opening an arm, on `r`, and when the arm's verdict cell on
the board changes. Nothing is read while another view is shown. A failed read
keeps what the last good one showed and says why.

`blut tui --check` draws every level from a sample built into the binary and
reads no ledger.

### EX-web: web pages

Read-only experiment pages in the `blut-web` sidecar (ADR 0093 v1), over
EX-view's reader: each route calls one `exp::view` function and serves what it
returns, as JSON or as an HTML fragment rendered on the server. The pages are
rendered on the server because `release.yml` does not build the Leptos UI, so a
Leptos page would not ship; the 0.5 GUI can read the same JSON.

| Route (`GET`, token-gated) | JSON | HTML fragment |
|---|---|---|
| `/api/exp` | `ExpList` | the experiments, each linked to its page |
| `/api/exp/{exp}` | `ExpBoard` | its summary (champion, policy, budget), then the runs table |
| `/api/exp/{exp}/runs` | the board's `arms` | the runs table |
| `/api/exp/{exp}/arms/{arm}/curves` | `CurveSet` | one SVG per metric |
| `/api/exp/{exp}/arms/{arm}/scorecard` | `ScorecardDiff` | the scorecard diff |
| `/api/exp/{exp}/verdicts` | `VerdictHistory` | the verdict history |

Every route takes `format=json` (the default) or `format=html`, and `tenant=T`
to keep one tenant; the curves route also takes `metric=M`.

**Custody.** Each route serves only its view's typed export form (above,
docs/EXPORT_BOUNDARY.md §7.4). Until the routes are wired to those forms,
every `/api/exp` route answers `503 export refused`, the one fixed text, in
JSON and HTML alike: nothing of an experiment leaves. Once wired, an
experiment whose tenant is restricted or does not parse, or that the
boundary leaves out, reads as absent, with the same 404 body as one that
does not exist, and the list does not count it. A `tenant=` that is
restricted or does not parse gets that 404 too. Experiment and arm names must pass
`is_valid_exp_name`, else 400; an unknown `format` or an empty, control-character
or over-long `metric` is a 400 as well. There is no write route: any other
method gets 405, and promote, reject and cancel stay `blut exp` verbs (a later
web action would go through the exec bridge, rbac and the audit log, ADR 0093
v2). With a token store every route needs a bearer token, else 401. Responses
carry `Cache-Control: no-store`, and a fragment carries
`Content-Security-Policy: default-src 'none'; frame-ancestors 'none'; sandbox`,
so one opened directly runs nothing.

**Fragments.** Their cells are `exp::render`'s, as `blut exp board` prints them
(`-` for a value that is not known).

- Runs table: the columns of `exp::render::COLUMNS` and one of tracker links.
  Each arm's row links to the arm's page. A held trial names its holds
  (`capacity`, `presence.cpu`, …), and a stale verdict is marked.
- Curves: one inline SVG per metric, `viewBox="0 0 720 300"` and
  `width="100%"`. The champion arm's trials are dashed gray, and each seed of the
  arm gets a colour of its own (eight, in turn). A legend holds up to nine
  entries, then `+N more`, and each curve has a `<title>` tooltip; a curve of one
  point is a dot. Coordinates are numbers to a tenth, computed from the view's
  points; no text from a view goes into an attribute of the drawing.
- Scorecard diff: target metrics first, then guardrail, cost, info and metrics
  outside the policy, with `—` for a missing value. A row is coloured by the sign
  of its delta in the metric's direction (`better`, `worse`, `same`); that is the
  recorded values only, and the verdict decides. When the two scorecards are not
  comparable, a NOT COMPARABLE banner lists each mismatch, or the scorecard that
  is missing.
- Verdict history: newest first, verdicts and champion moves interleaved; of a
  verdict and a move in the same second, the move shows above. Stale verdicts,
  external moves and rollbacks are marked.

Every string from a view goes through one `esc()` (`&`, `<`, `>`, `"`, `'`). A
tracker link becomes an `<a>` only for an `http` or `https` URL, with
`rel="noopener noreferrer"`; any other URL (`javascript:`, `data:`) is dropped
and its text shown.

**The page.** `GET /exp?e=<exp>&arm=<arm>[&tenant=T]` is served without a token,
like the dashboard shell and `/queue`: a static page with no data in it. Its
script reads which experiment and arm to show from the address, fetches the
fragments with the bearer token typed into it (held in the page's memory, never
stored), inserts them, and reads again 5 s after the last read finished. Without
`e` it shows the list; with `e`, the board and the verdicts; with `arm` as well,
the board, the arm's curves and its scorecard diff. Links between experiment
pages change the address without reloading, so the token stays. Its content
security policy allows only the page's own script and style, by hash, and
fetches to the same origin.

### EX-sdk-track: SDK tracking

`blut_sdk.track` is a clean-room subset of the wandb calls a training script
makes, standard library only (`dependencies = []`), so a script switches with
`import blut_sdk.track as wandb`. It opens no socket and starts no thread.

**Under BLUT** (`BLUT_TRACK=1`) each call prints one CONTRACT.md §9 line on the
process's real stdout (`sys.__stdout__`), in one write, flushed, and the engine
records it (EX-track-store). `init` prints `BLUT_CONTRACT 1` and the config as
`BLUT_PARAMS`; `Run.id` is `BLUT_JOB_ID`, which a resume does not change (D12), and
`Run.dir` is `BLUT_RUN_DIR`. What each call of §12's reference script prints is
pinned by that golden.

**Standalone** (D20) the SDK writes the records the engine would have made of
those lines (§11) to `<dir or ./blut-runs>/<uid>/track/metrics.jsonl` and
`params.jsonl`, with `source` and `origin` `sdk`, node 0 and stage `job_type`
(else `main`). `uid` is the nanosecond clock in hex and 8 random hex digits, so
two runs started in the same second differ. With `id` the run is `<dir>/<id>`
and continues its `seq` and step; `resume="must"` needs it to exist and
`"never"` needs it not to. A torn last line is ended before appending.

**Values.** Nested dicts are flattened with `/`. Booleans and `None` are dropped;
a value that is not finite becomes `"nan"`, `"inf"` or `"-inf"`; anything else
that is not a number (an image, a table, a string) is skipped with one
`TrackWarning` per key. `step`, `epoch` and `total` are integer coordinates,
`kind` and `phase` string labels. `log` without `step` goes at the run's next
step (from 0); `commit=False` holds values until the step is committed; an
explicit step at or below the last committed one is warned about and dropped.
Only rank 0 (`RANK` unset or `0`) records, and `mode="disabled"` records
nothing; both return a working run whose config and summary still hold values.

**Summary and identity.** `run.summary` is printed once, as `BLUT_SUMMARY`, at
`finish` or at exit. It holds what the program set, plus, for a `define_metric`
with `summary`, that aggregate of the matching metrics' finite values; the
program's own value wins. `identity(**f)` prints the run ledger's keys and drops
any other with a warning. `define_metric`'s `step_metric` and `goal` are kept on
the definition and change nothing recorded.

**Parity.** `sdk/src/blut_sdk/tests/fixtures/track_stream_v1.jsonl` is a verbatim
copy of `tests/contract/track_stream_v1.golden.jsonl`. `python -m
blut_sdk.tests.parity` (the sdk-parity job) checks, from a checkout, that the copy
equals the engine file and that its embedded reference script is §12's, then
runs the script under `BLUT_TRACK=1` and compares stdout byte for byte, and
checks that a planted non-monotonic step changes it. `sdk/tests/test_track.py`
also checks that a standalone run of the script writes
`track_stream_v1.expected.jsonl`'s records, field order included, with the
§11 SDK differences.

### EX-driver: trial driver

`blut exp trial run <exp> <trial>` is the body of a trial's systemd unit
(`exp::unit::spawn_driver`); `exp submit --foreground` calls the same code in
the terminal's process (`exp::driver::run_trial`) and starts no other driver.
There is no daemon: the driver reads the ledger, runs the next job the trial
needs, records how it ended and exits.

**Lock and startup.** A non-blocking `flock` on
`<exp state>/<exp>/trials/<trial>.lock`; a second driver of the same trial
exits 0 having done nothing. Then `exp::reconcile`, and every job of the trial
that was started and has no end: a job whose state is done is recorded from
its directory (a train job registers its checkpoint, an eval job is scored),
any other is stopped (`jobs::cancel_job`, which also stops its node units) and
recorded `lost`.

**Phases.** The driver resumes by phase from the ledger. The train phase is
done when a train job ended `completed`, `early_stopped` or `diverged`; only a
completed one is scored. The eval phase runs one job per subject: the trial's
own checkpoint (`arm.<arm>.s<seed>`), then `@champion` when the suite rescores
the champion per trial, and for a `config_rescore` trial what the arm's
verdict lacks (`verdict::missing`). A subject is done when an eval end of its
role carries a scorecard id. Which checkpoint an eval job scored is written to
`trials/<trial>.jobs.jsonl` before it launches and into its `trial.json` after
it ends, so a lost driver's eval job is scored by the next one. Attempts are
counted per role, and per subject for eval, up to `retry.attempts`; a job that
was not admitted, refused by the host's configuration, or lost before any node
was admitted (no `stage_admitted` or `stage_begin` line: without a host layer a
node that was not held reports only its begin) is not an attempt.

**Gates**, in order, before each launch; a refusal appends `trial_refused` and
exits 0:

1. paused or cancelled (the experiment or the arm): the driver exits 0 and
   records nothing, so a resume starts it again;
2. approval: `approval = "each_launch"` or a queued `pending` trial needs a
   `trial_approved` line before its first launch only; retries are not gated
   again. Waiting records nothing;
3. attempts: `attempts_exhausted`;
4. preflight, for a script arm's train job: the newest record of the arm's
   fingerprint, suite and host, else a preflight run here with an unlimited
   GPU wait on the arm as it was submitted (its `ResolvedArm` and the trial's
   suite pins). `failed` refuses `preflight` with its error codes, so every
   seed of the arm is refused with no train job and no attempt; `passed`,
   `partial` and `skipped` launch. Off with `[preflight] enabled = false` or a
   queued `preflight_skipped`;
5. champion-0: a `control` seed waits while the bootstrap trial is live, and
   is refused `champion_missing` when there is still no champion;
6. the wall budget: `deadline`;
7. a champion moved outside `blut exp`: `champion_external`;
8. the budget: the projection (`budget::project`), then the `trial_started`
   line appended under the ledger lock with `budget::reserve`; each GPU node's
   hard timeout is lowered to its ceiling (`budget::node_ceiling`).

**The ticket.** Every job is launched through `launch_trial_plan` with the
spec's class (else `batch`, never the terminal's), its project and priority,
an unlimited admission wait bounded by the deadline, not freezable, no
supersede, no `after`, top-level, and run facts: intent `campaign`, the
experiment, arm, trial, seed, seed index, role, purpose, attempt, config
fingerprint, model node and track. A challenger's train job carries the
early-stopping policy (`exp::stop::ChampionStop`) when the experiment declares
the metric's direction and the champion has a curve; otherwise its
`trial_started` says why it is off.

**The classifier.** How a job ended, first match wins:

| What | Outcome | Next |
|---|---|---|
| finished | `completed` | the eval phase; a train job registers its checkpoint (`aliases::on_train_end`) |
| exit 75, `NotAdmitted`, a held `scheduler.lock` | `not_admitted`, no GPU time | not an attempt; ask again, after 30 s when the launch did not wait |
| `HostConfigRefusal` | `trial_refused host_config` | exit 0 |
| cancelled | `cancelled` | none |
| the early-stopping decision is set | `early_stopped`, with the decision | none; its verdict is `reject (early_stopped)` |
| non-finite loss | `diverged` | none |
| an OOM of its own unit | `oom` | with `oom` in `retry.on` and a declared RAM need, again with RAM ×1.5; with no need, `failed` |
| killed (137) with no OOM of its own | `preempted` | with `preempted` listed, again with the same needs |
| checkpoint slot busy | `failed` | with `checkpoint_busy` listed, again |
| transport | `lost` | with `host_lost` listed, again |
| a node's hard timeout | `budget_exhausted` or `timed_out` (`budget::outcome_for_timeout`) | none |
| a listed exit code | `failed` | again |
| anything else | `failed` | none |

A later driver retries a `lost`, `not_admitted`, `oom` or `preempted` end by
the same rules; an exit-code or busy-checkpoint retry is decided by the driver
that saw the job end.

**Bookkeeping.** Each `trial_ended` carries GPU and wall time, the stop
decision, the scorecard id (`recorded`, `existing`, or the earlier
measurement a different one conflicts with), the findings of
`diagnose::findings` and what `diagnose::measured` read. When the trial's
phases are done:

- a `champion_bootstrap` trial sets the first champion from its train job and
  scorecard (`champion::bootstrap`); champion-0 gets no verdict. Before it
  trains the experiment claims its model name, so the checkpoint can be
  registered;
- a `champion_rescore` trial repins the champion (`champion::repin`);
- any other trial records its arm's verdict when the evidence is complete
  (`verdict::record_if_complete`). The arm's last trial scores what a
  config-level verdict lacks with `config_rescore` jobs, at most 2 rounds, and
  then records `indeterminate` needing a stable eval code. A recorded verdict
  goes to `champion::apply_policy`, and so does one on record already (a
  driver killed between recording it and applying the policy leaves that to
  the next; the policy moves the champion once per verdict). A `StaleVerdict`
  scores the new champion under the challenger's suite and records again, at
  most 3 rounds, then `indeterminate` "champion moved";
- a trial of the champion's own config records the verdicts other open arms
  were waiting for (the champion's fifth seed, for example).

**The chain.** A detached driver then starts the next approved queued trials
while fewer than `max_parallel` (default 1) trials have a live job, round-robin
across arms: lowest seed index first, arms in the order they were first
queued; champion-0's control seeds wait for its bootstrap.

**Exit.** 0 once an outcome or refusal is recorded, when another driver holds
the trial and when it waits; non-zero only when nothing could be recorded, so
systemd starts the unit again.

**Recovery.** `blut queue recover` relaunches a job of an earlier boot whose
directory holds `trial.json` as its trial's driver, in the trial's own unit,
instead of `plan resume`: the driver stops what is left, records it lost and
starts the next attempt.

### EX-sweep: sweeps

`exp::generate` turns the HPO samplers into a generator of arms; `blut exp arm
sweep` and `blut exp arm import` are its verbs. A sweep writes arm files
only: each arm is registered, trained and judged like any other, by `exp submit`
and `exp verdict`.

```text
blut exp arm sweep <exp> --hypothesis WHY
    (--sweep k=a,b ... | [--space FILE] [--param NAME=FN(...)] ... [--algo ALGO] [--levels N])
    [--n N] [--seed S] [--objective METRIC] [--prefix P] [--from REF] [--dry-run] [--json]
blut exp arm import <exp> <arm> --hpo JOB[:TRIAL] --hypothesis WHY [--from REF] [--dry-run] [--json]
```

**The space.** `--sweep` axes are Hydra's (`k=a,b`, `k=range(0,8,2)`) and every
combination is a point, in `config::hydra::expand_simple_sweeps` order. Values are
typed as `arm new --set` types them: text for a string argument, else read as an
override value. `--space` (a `dims:` YAML file, found here or in the spec
directory, conventionally `spaces/*.yaml`) and `--param` (later wins) give a
search space for a sampler: `random` (the default), `grid` (`--levels` points per
continuous dimension, default 3), `tpe`, `gp` or `mvtpe`. The schedulers `asha`,
`median`, `percentile`, `pbt` and `surrogate` stop trials of a running search and
propose nothing, so they are refused.

**Refusals before anything is drawn** (exit 2, nothing written):

- an experiment with a script target, or a script parent: sweeps over a
  script's arguments are not in 0.4;
- a dimension path the recipe's schema does not declare (with a did-you-mean),
  an open path unless `[arms] allow_open_paths`, and a path under a trial,
  `fixed` or `locked` key (`SearchSpace::dim_paths`, `schema_path_status`);
- `--objective` that is not a metric of the experiment (default: the first
  target; its direction tells the sampler which way is better);
- a sweep past the cap (below).

**Drawing.** Each draw becomes an arm whose `[set]` is the draw, resolved through
`config::overlay::apply_arm`, the strict overlay every arm uses (the HPO runner's
`apply_overlay` is lenient and is not used). Every candidate is resolved before
any file is written. A draw whose config is already an arm (registered or a
file), the parent's, or earlier in the batch is skipped as `duplicate`, like
`StudyLedger::propose`; one whose config was killed or rejected is skipped as
`killed`. A draw the recipe refuses makes no arm; when no draw resolves, the
sweep fails with every reason. A grid makes every new point (or `--n` of them);
a sampler makes `--n` (default 1), trying 64 draws per arm before it settles for
fewer and says so. So a grid run again makes nothing new.

**History.** Model-based samplers learn from `TrialResult { overlay, objective }`
of the registered arms generated from the same space (`space_sha`, SHA-256 of
the space's canonical JSON) on the same parent config (the parent fingerprint):
the overlay is the arm's resolved arguments at the space's paths, the objective
the mean of the metric over its scored seeds (the newest scorecard of each
seed). Arms without a scored seed are left out.

**Seeds, names and records.** The sampler's seed is SHA-256 of `--seed`, the
space and the number of generated arms before the sweep (masked to `i64::MAX`),
so a sweep is reproducible in a fresh process and the next sweep draws anew.
Names are `<prefix>-<n>` (`sweep-<n>` by default) and continue after the highest
`n` any arm or file has. Every arm records `[generator]`: `algo`, `space_sha`,
`seed`, `index`, `batch_id` (from the experiment, space, seed and arm count),
`batch_size` and `history_digest`. `batch_size` is for information only.

**The family and the cap.** A generated arm is tested at family size
`[arms].max_generated` under `generated_family = "cap"` (the default; EX-score
reads `ArmCreated.generator`), whether it came from one sweep of 16 or from 16
sweeps of one. The cap counts every generated arm of the experiment, registered
or a file, killed or not, and a sweep that would pass it is refused before
anything is drawn (`--n`) or before anything is written (a grid). The sweep
prints the effective alpha, `alpha / max_looks / max_generated`.

**Import.** `exp arm import` makes one arm from a trial of a `blut hpo run` job:
the trial's overlay (the best completed trial when `:TRIAL` is left out) as
`[set]` on `--from` (default `@champion`). The job must have searched the
experiment's recipe. It is an ordinary arm, checked like `arm new`'s, tagged
`hpo-<job>-<trial>`, with no `[generator]`: the job's trials are not part of the
experiment's family. `arm new --from job:<id>:<trial>` starts from the trial's
whole config instead.

### EX-sinks-core: tracker sidecar

`crates/blut-track` mirrors runs to trackers; user documentation is
docs/TRACKING.md. It is a standalone workspace like `blut-gha`: it links only
`blut-types`, its dependencies are `blut-notify`'s set, it is not published,
and the engine never links it. It is reached as `blut track` through the ADR
0083 dispatch.

**Sources.** `run-ledger.jsonl` (`run_started`, `run_ended`) through private
serde structs that ignore unknown fields; the `tracker_linked` lines of
`exp-ledger.jsonl`; each job's `track/params.jsonl` and `track/metrics.jsonl`,
read in whole lines from a byte cursor. Attempts fold under their root run:
`parent_run_uid`, else `run_uid`, which is the job id (D12).

**State.** `track-state.json` under `$XDG_STATE_HOME/blut-track`, mode 0600,
written atomically after every accepted batch, keyed by (root run, sink): the
tracker run id, whether the link is recorded, a byte cursor per track file, the
last `seq` delivered, the param keys sent, the attempt whose end closed it, and
a custody refusal. A new state mirrors only runs that start after it
(`since_unix`); `sync --run` and `sync --all` reach older ones. One poller at a
time (`track.lock`).

**A poll**, per (root run, sink):

1. route: `RunStarted.track.mirror` when it names sinks, else every matching
   `[[track.route]]`;
2. open idempotently: the state's id, else the `tracker_linked` record (a
   loopback sink only: an off-box sink is not sent a recorded id), else
   `runs/search` on the tag `blut.run_uid`, else `runs/create` with the run's
   tags. The first time a process touches an entry it reads the run back
   (`runs/get`): the latest step per key, the params set and the `blut.seq` tag;
3. record the link: `blut exp link --run-uid … --root-run-uid … --sink …
   --sink-kind … --external-id … --tenant … [--url …] [--experiment …] --json`.
   Nothing is sent until it succeeds;
4. a later attempt of a closed run sets it `RUNNING` again and tags
   `blut.attempt_run_uid`;
5. send params (each key once), then identity tags and metric values, in
   batches within the sink's limits (MLflow: 1000 metrics, 100 params, 100
   tags, 1000 in all). Each metric batch carries `blut.seq`, the last whole
   line in it. A line at or below the tracker's `blut.seq` is skipped, and so
   is a value at or below the tracker's latest step for its key;
6. move the cursor only after the sink accepted the batch;
7. once the latest attempt has `run_ended` and both files are read to the end,
   set the final status (`completed` is `FINISHED`, `killed` is `KILLED`,
   anything else `FAILED`).

**Custody.** The `sinks` module is the one chokepoint: every `Sink` method
takes a `Cleared` token that only its `deliver*` functions make. An off-box
sink is reached only for a run whose job `JobCustody::of_record` admits, and
gets only what docs/EXPORT_BOUNDARY.md §8 lets a tracker hold. A sink is
local only for a loopback address. A refused (run, sink) is neither opened
nor linked, and is judged again at the next poll (docs/TRACKING.md,
"Custody").

**`blut exp link`** (engine; the sidecar calls it): appends `TrackerLinked` under the ledger
lock (`ExpLedger::update`). The same (tenant, root run, sink, external id) is a
no-op, so a resumed attempt does not add a line; another external id for the
same (tenant, root run, sink) is refused (exit 1). Bad names are usage errors
(exit 2). `--json` prints `{"appended": bool, "link": {...}}`.

### EX-submit: submit

`blut exp submit <exp> <arm>...` queues trials and starts their drivers
(`exp::submit::submit`). A refusal of the whole submit exits 2 and writes
nothing; a trial the budget refuses is recorded and the command exits 1.

**Steps**, in order:

1. Read the experiment as its files are now (`spec::declared`) and refuse
   `class = "interactive"` or `"ci"`. The suite must be the one the champion
   was scored on: a changed score file or suite refuses with `blut exp
   champion rescore <exp>, then submit again`. A champion moved outside
   `blut exp` refuses too, and so does an experiment with no champion (the
   message names `champion set job:<id>` and `champion set --train`).
2. Resolve each arm. Names starting with `champion` are the engine's; a closed
   arm is refused with the `arm revive` hint. An arm with a trial queued,
   running or scored keeps its newest `arm_created` revision: its files are
   not read again, and a changed file only prints a note naming `arm rebase`.
   Otherwise the arm is resolved strictly (`arms::resolve_named`) and gets an
   `arm_created` line at its first enqueue, or a new revision for a new config.
3. Count seeds per side: `--seeds N`, else the arm's `[seeds]`, else the
   experiment's `per_arm`, else every listed seed when the preflight estimate
   × that count is at most an hour, else one (one too with no estimate). A
   program that does not use its seed refuses more than one. Seed `i` is the
   `i`-th listed seed, then on from the largest listed seed + 1. Under
   `level = "config"` or `"auto"` with more than one seed, the champion's
   config gets the seeds it lacks on its replicate arm (below).
4. Skip a trial that is live (`skipped_live`) or done (`skipped_done`: its
   newest queue line has this config and a scorecard of that config exists);
   `--rerun --reason WHY` queues a done one again with `rerun_reason`.
5. Gate a script arm on its newest preflight of this config, suite and host:
   a failed one refuses the arm's trials (`--no-preflight` queues them anyway
   with `preflight_skipped`).
6. Build each side's train plan dry (`trial::build_train_plan_with`, the
   first seed's) and project one train job (`budget::project`). A plan that
   does not build refuses the submit.
7. Append, under the ledger's one lock: the declaration when the spec or
   suite changed, `model_claimed` on first use (the name is claimed in the
   registry first), each new `arm_created`, then per trial `trial_queued`,
   followed by `trial_refused` when the budget (checked under the lock against
   what is spent, reserved and queued) refuses it.
8. Start drivers. Detached (the default): one `exp::unit::spawn_driver` unit
   per ready trial while fewer than `max_parallel` (default 4) run,
   round-robin across arms (each arm's lowest seed index first, arms in the
   order they were first queued), then a warning when lingering is off. With
   `--foreground`: `driver::run_trial` in this process, one trial at a time,
   printing the hold reasons of its job every few seconds. A trial waiting
   for an approval starts with neither.
9. On a terminal, follow the trials (`exp watch`); `--no-follow` returns.

Detached with no user systemd manager is refused with the `--foreground`
hint, and `--foreground` under a parent lease (inside a running node) is
refused with "submit detached": a nested launch would run with that node's
pools only. Both are checked before anything is written.

**The other verbs.** `exp approve <exp> <trial>...|--all` appends
`trial_approved` and starts only those trials. `exp cancel <exp> [arm]`
records the cancel, stops the trials' driver units (`systemctl --user stop`)
and cancels the jobs of foreground drivers. `exp pause` records the pause and
pauses the trials' running jobs; `exp unpause` records the resume and lets
them go on. `exp resume [<exp>|--all]` starts a driver for every live trial
without one, including one whose driver was lost mid-job.

**Champion.** `exp champion set <exp> <ref> --reason WHY` sets the first
champion; a second is refused (`promote` and `rollback` move it). With a
scorecard of the checkpoint on the current suite it is set at once. Else, for
`job:<id>` or a `model://` reference with an origin job, a bootstrap trial of
`champion-0` (purpose `champion_bootstrap`, config of the job, parent
`job:<id>`) adopts that job as its train job: its checkpoint is registered as
the arm's, the job is recorded started and completed, and the driver only
scores it and sets the champion. A bare hash with neither is refused.
`--train` trains `champion-0` from the target's defaults instead: its
preflight runs first, its first seed is the bootstrap trial and the others are
control seeds that wait for it. A failed `champion-0` with no scored trial can
be trained again after an edit, as revision 2. `exp champion rescore <exp>`
declares the new suite and queues a `champion_rescore` trial of the
champion's arm and seed; its driver repins the champion. `exp champion
replicate <exp> --seeds N` trains N more seeds of the champion's config on
`champion-r-<fp12>` (one arm per fingerprint), with seeds no trial of that
config used: unused listed seeds first, then up from the largest used + 1.
A champion set by bare hash has no config and cannot be replicated.

The test `tests/exp_e2e.rs` runs this loop on the CPU through the CLI and
prints its wall time.

### EX-sinks-py: W&B and Trackio

Both trackers are Python libraries, so `blut-track` drives them through a
Python bridge (`crates/blut-track/src/bridge/blut_track_bridge.py`, embedded
with `include_str!` and run as `python -u -c`). User documentation is
docs/TRACKING.md.

**One child per sink**, started at the sink's first request with the
interpreter the sink names (`python`, default `python3`). They speak JSON lines
over the child's stdin and a private copy of its stdout (library output goes to
`<state>/bridge/<sink>/bridge.log`): `hello` (kind, settings; imports the
library), `open`, `floor`, `send`, `status`. A child that exits, breaks the
pipe or does not answer within `timeout_secs` is killed and started again, and
the request is tried once more. An error reply names the operation and an
exception's class, never a request value or an exception message.

**Records.** The bridge keeps one record per run in `<state>/bridge/<sink>/`
(`<state>/bridge/<sink>/off-box/` while the sink is off-box, so nothing the
sink held while local, which had no off-box filter, reaches it once it moves
off the box; the sidecar then mirrors each run afresh, through the filter):
how it was opened, the `blut.seq` of the last whole line sent, the latest step
per key, the last `seq` logged per key and the param keys. It is rewritten
after each library `log` call and before each reply. `floor` answers from it,
so the sidecar's crash recovery (§EX-sinks-core) works as for MLflow, and a
child that dies in the middle of a `send` skips, when it gets the send again,
every (key, `seq`) it already logged.

**Credentials** reach the child only in its environment, resolved from the
sink's `SecretRef`s when it starts: `api_key` as `WANDB_API_KEY`, `token` as
`HF_TOKEN`, `write_token` as `BLUT_TRACKIO_WRITE_TOKEN` (the bridge appends it
to `server_url` itself). The child starts with an empty environment plus the
allowlist `BridgeSpec::inherited_env` applies (docs/TRACKING.md), so no
inherited variable (`TRACKIO_SPACE_ID`, `TRACKIO_SERVER_URL`, `WANDB_MODE`,
a token, `GRADIO_SHARE`) sends a sink anywhere or gathers anything;
`WANDB_MODE` is always `offline`. W&B runs are opened with
`WANDB_SETTINGS` and Trackio runs with `TRACKIO_QUIET`
(docs/EXPORT_BOUNDARY.md §9).

**W&B.** The run id is `blut-<root run uid>` (the job id), so a resumed attempt
continues the same run. `wandb.init(project, entity, id, name = root run uid,
group = experiment (else [track] group), job_type = arm, tags = [track] tags,
config = the blut.* tags, mode = "offline", dir, resume = "allow", reinit =
"create_new")`. Each metric line is one `log(values + {blut/step,
blut/epoch}, step = seq)`; `seq` is the engine's per-run line counter, so the
W&B step always increases. Params, and later tags, go to `config`; summary
values go to `run.summary`. Closing sets `summary["blut/outcome"]` and calls
`finish(exit_code = 0 or 1)`. The sink is local; with `sync = "on-finish"` the
bridge runs `python -m wandb sync <run folders>` after each `finish`, and the
sink is off-box. Each process that opens a run writes its own
`offline-run-<time>-<id>` folder, and the bridge records it in the run's
record, so `on-finish` syncs every folder the off-box bridge wrote for that
run (and only those: not a folder the same sink wrote while it was local).

**Trackio.** `trackio.init(project, name = root run uid, group, config,
resume = "allow")`, deferred to the first metric value so that params are in
`config`; `log(values + {blut/step, blut/epoch}, step = seq)` when the installed
Trackio's `log` takes `step` (the bridge checks the signature), else without
it; `finish` on close. `dir` is `TRACKIO_DIR`. A `server_url` or a `space_id`
makes the sink off-box.

**Custody** is the same check as every sink: a run whose job `of_record` does
not admit never opens a run in an off-box W&B or Trackio sink, and is not
linked to one.

### EX-sdk-exp: SDK experiments

`blut_sdk.Experiment(name, binary=None, dir=None, *, tenant=None, timeout=300)`
is a client of `blut exp`, standard library only (`dependencies = []`). Each
method runs one `<binary> exp … --json` command, with an argv list and a
timeout and never a shell, and returns the JSON it printed. It re-implements no
merge, statistics or ledger logic. The binary is the argument, else `$BLUT_BIN`,
else `blut`; a cookbook binary works the same way.

| Method | Command | Returns or raises |
|---|---|---|
| `arm_new(arm, *, hypothesis, from_, set, overrides, seeds, tags, author, agent, control, revive, script, command, resolve, dry_run, no_gpu, run_secs, no_preflight)` | `exp arm new` (`command` after `--`) | `blut.arm-new/v1`, whose `resolved` is `blut.arm-resolved/v1`; preflight lines printed after it under `_preflight_output` |
| `submit(arms, *, seeds, rerun, reason, no_preflight, foreground)` | `exp submit … --no-follow` | the `SubmitReport`; exit 1 with refused trials raises `SubmitRefused` carrying it |
| `board(*, all_revisions)` | `exp board` | `blut.exp-board/v1` |
| `wait(arms=None, *, timeout=3600, interval=5)` | `exp board`, repeated | the board once no watched trial is `awaiting_approval`, `queued`, `held`, `paused`, `running` or `scoring`; `WaitTimeout` (last board, unfinished trials) after `timeout`; an arm not on the board raises at once |
| `verdict(arm, *, recompute)` | `exp verdict` | `blut.exp-verdict/v1` with `headline`; exit 3 raises `NotComparable` carrying the verdict |
| `use(arm=None, *, seed)` | `exp use` | how to use the arm's or the champion's model |

Any other non-zero exit raises `ExperimentError` with the argv, exit code,
stdout, stderr and any JSON printed first. `dir` is passed as `--dir` to
`exp arm …`; the other verbs get `BLUT_EXP_DIR` set to its parent when the
folder is named after the experiment (§4). `tenant` is passed as `--tenant`.

**Parity.** `sdk/tests/test_experiment.py` runs every method against a fake
`blut` (`sdk/tests/fixtures/fake_blut`) whose answers are verbatim copies of
`tests/fixtures/exp_arms/new_dry_run_v1.json`, `tests/goldens/exp_submit_report_v1.json`,
`tests/goldens/exp_verdict_v1.json` and `tests/fixtures/exp/board.json`.
`tests/exp_sdk_goldens.rs` pins the submit report's JSON, and `python -m
blut_sdk.tests.parity` checks, from a checkout, that each copy equals its engine
golden byte for byte; a test plants a change in a copy of each golden and
requires the check to fail.

### CF-manifest: the manifest

`blut-cookbook.toml` v0.1 is specified in [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md):
its keys, the placeholders, what a program gets and gives, the standalone rule,
the known limits and the versioning rule. Three modules implement it, and each is
the only implementation of its rules:

- `cookbooks::manifest` reads the file and checks a node's declaration, for a
  cookbook, a `[target]` and a `[script]` alike (`validate_node` with
  `DeclSite::Cookbook` or `DeclSite::Experiment`; only the second accepts an
  absolute or `~/` data path). Every problem is reported at once, with its line.
  Reading runs nothing: no git, no interpreter, nothing from the folder.
- `cookbooks::argv` makes a node's command line. A value is always one argument
  and nothing passes through a shell. A bool that is false, defaults to true and
  has no `off` flag is an error naming the argument, never dropped. A program
  with a slash is made absolute inside the copy, so the line names one file
  whatever folder starts it (`systemd-run` resolves a relative program against
  its own folder, #180).
- `cookbooks::schema::args_schema` gives the declared arguments as an args
  schema in the `$ref` and `definitions` shape, so `--set`, `catalog export` and
  the args editor check them as they check a compiled recipe's.

### SA-snapshot: snapshots

`snapshot::*` is the one path that reads a project folder into the store
(`paths::code_store_dir()`, `$BLUT_CODE_DIR`, else `<data dir>/code`, mode
0700). The store is never under a cache folder, so a cache insert that writes
through to `BLUT_REMOTE_CACHE` can never carry source code off the machine.
Environments are recorded and checked, not frozen.

**Code.** `code::take(root, rules)` copies what git would show: tracked files,
uncommitted edits and new files, nothing ignored. Git runs as
`git -c core.fsmonitor=false -c core.hooksPath=/dev/null ls-files -z`, once with
`--cached` and once with `--others --exclude-standard`, with
`GIT_OPTIONAL_LOCKS=0`, no `GIT_*` variable of the caller, stdin closed and a
30 s limit, so a repository's fsmonitor program never runs and the index is
not written. Deleted files are skipped; a submodule is listed the same way
inside it; another repository inside the project is refused by name. Outside
git the folder is walked, skipping `.git`, `.venv`, `venv`, `node_modules`,
`__pycache__` and `*.pyc`.

- Left out by default: a folder holding `experiment.toml`, `*.md`, `*.ipynb`.
  Declared data is pinned, not copied: the caller passes its paths in
  `exclude`.
- `include` adds ignored files and exempts them from the excludes, the secret
  rule and the 16 MiB limit (up to 1 GiB). `only` takes exactly the matching
  files. Patterns: a name without `/` matches at any depth, `*` and `?` stay in
  one name, `**` crosses folders, a matched folder covers everything in it.
- Compiled modules (`*.so`, `*.pyd`, `*.dylib`) that Python can import from an
  `import_roots` folder are copied although git ignores them: those in the
  folder itself and in packages below it (folders with an `__init__.py`), so
  build outputs and environments are not.
- Limits: 16 MiB a file, 256 MiB in total; the error names the five largest
  files and the `exclude = [...]` line to add.
- Secrets: an untracked `.env*`, `*.pem`, `*.key`, `id_*` without an extension,
  `.netrc`, `credentials*.json`, or a file whose head has a PEM private-key line
  is refused; a tracked one is a warning.
- A link inside the root is stored as a link; one that leaves it is refused,
  with the hint to list the path in `data`.

Each file is hashed while it is copied into a temporary folder beside the
store, then its size and modification time are compared with the source: a
change is retried once, then refused, naming the file. The id is
`CodeSnapshot::content_id` of the files; modes are 0644 or 0755. The store holds
`<hex>/manifest.json` and a read-only `<hex>/tree/`; equal content reuses the
folder. `CodeSnapshot.origin` holds the commit, branch and dirty flag, for
display.

`open(id)` checks the manifest against the id. `materialize(id, dest)` writes
into an empty folder with `std::fs::copy` (which shares blocks where the
filesystem can), then reads each file back against its SHA-256. `diff(a, b)`
gives added, removed and changed files; a changed text file counts lines added
and removed, and for a file that is not UTF-8 text `plus` and `minus` are its
new and old sizes in bytes. `prune_unprotected(keep, older_than)` removes
snapshots outside `keep` whose manifest was not used (taken, opened or
materialized) for `older_than`, and leftovers of interrupted copies.

**Environment.** `env::probe(python, root, allow_editable)` runs
`python -I -c <probe_env.py>` once, with a clean environment, from an empty
folder, for at most 30 s. The probe uses only `importlib.metadata`, `sys`,
`sysconfig`, `json`, `re` and `ast`; it imports no package and does not call
pip. It reports the Python version, the platform tag, and each distribution's
name (PEP 503 form), version, `direct_url.json`, whether it is editable, and an
editable package's import folders, from its `.pth` lines or from the `MAPPING`
in setuptools' `__editable___*_finder.py` (read with `ast.literal_eval`).

- An editable package whose folders lie outside the project is refused unless
  `allow_editable` names it; then a digest of its files is its
  `PackageRef.source`.
- A package installed from a local path as a copy (`file://` and not editable,
  or editable without a `.pth` or finder) gets as `source` a digest of the
  sizes and SHA-256 values of its RECORD files, recomputed from the files, so a
  rebuild at the same version is another environment.
- Records go to `<store>/env/<hex>.json`. `python_paths` lists every interpreter
  probed with this id, as given (a venv's `bin/python` is not resolved through
  its link); `interpreter(id)` returns one that still exists. `lock_sha256` is
  the first of `uv.lock`, `pylock.toml`, `poetry.lock`, `pdm.lock` and
  `Pipfile.lock` in the root.

`import_roots(env, root)` is `.`, `src` when it exists, then the editable
folders inside the root, relative to it, in package order. They go on
PYTHONPATH in that order; with `.` and `src` alone, a nested editable package
still comes from the live tree.

`verify(id)` probes again. `changed` holds a package that has another version
(`torch 2.9.0 -> 2.10.0`), other files at the same version
(`eps 0.1.0 -> 0.1.0 (its files changed)`) or is gone
(`gamma 0.3.0 -> (removed)`), and a changed Python or platform; `added` holds new
packages. Callers refuse only for `changed`.

`lock_differences(env, lock)` reads `uv.lock` as TOML and lists installed
packages whose version is none of the locked versions of that name. Packages
missing from either side are ignored; other lock files give nothing. No `uv`
process runs. It is information, never an error.

The probe runs with BLUT's process limits (30 s, a clean environment) but not
inside the host's containment backend: it is one short interpreter start that
imports nothing.

**Data.** `data::pin(root, path)` takes a path relative to the root, absolute,
or starting with `~/` (kept expanded). A file's digest is its SHA-256; a
folder's is the SHA-256 of `<path>\t<sha256>\n` per file, sorted by path, links
to folders not followed. Digests are cached in `<store>/data.json` by path,
size, modification time in nanoseconds and inode, so an unchanged file is not
read again; hashing more than 1 GiB prints progress. `locate(root, pin)`
rehashes when the stat changed and fails as
`data/train.npz changed since this arm was submitted`.

**Reading a script.** `script::read(python, file)` runs `read_script.py` as
`python -I -c`, from an empty folder; it parses with `ast` and never imports or
runs the file.

- `args`: literal `add_argument` calls with name, type, default, choices and
  help. `store_true`, `store_false` and `BooleanOptionalAction` are `bool` (the
  last two with `off`); `nargs` `*`, `+` or a number is `list`. `--seed`, the
  output folder (`out`, `output`, `out_dir`, `output_dir`, `outdir`,
  `save_dir`) and arguments whose default names an existing path are not in
  `args`: the last are in `path_args`, and all are in `flags`, which lists every
  option as written.
- `unreadable`: positionals, `append`, `count` and other actions, computed
  defaults, a non-text default without `type=`, with the line.
- `functions` (top level), `main_guard`, `mentions_seed`, `path_literals`
  (other strings naming an existing path, docstrings aside) and `fetches`
  (`load_dataset`, `from_pretrained`, `hf_hub_download`, `snapshot_download`,
  `urlretrieve`, and any call with `download=True`). Relative paths are taken
  from the script's folder.

`script::import_closure(python, root, file, roots)` follows absolute and
relative imports at any depth of a file, through the import folders, to files
inside the project: each module, the `__init__.py` of its parent packages and
compiled modules. Imports under a top-level `__main__` guard are left out, so
the closure of DESIGN.md's `score.py` is `score.py` alone. `importlib` calls
are not followed.

The tests are unit tests beside the module (`src/snapshot/*/tests.rs`), since
`snapshot` is crate-private, and `tools/test_read_script.py`. The embedded
Python is Apache-2.0, stdlib-only, and runs on Python 3.10 or newer.

### SA-node: node stages

A node of a cookbook or a script runs as one of two stages, `node` (CPU) and
`node_gpu` (`gpus.max(1)` GPUs), whose args are the node's `NodeArgs` (D16).
Both call `commands::stage::run_command`, the function that starts a command
node's process: one way to start a process, one clean environment, one log
layout (`logs/<n>-<stage>/attempt-<k>/`). The module docs of
`commands::node::stage` list the steps of an attempt; in short:

- **Refused before anything runs.** A placeholder id (`unfrozen:`, from
  `plan check`), a code snapshot that is not on this machine, a data file whose
  digest changed (naming the file), an unknown scoring helper (naming its
  digest: "built by another build"), and, for a training node, an environment
  whose packages changed since it was recorded. For a scoring node a changed
  package is a warning; a new package is a warning for both.
- **The copy.** `work/` is a fresh copy of the code snapshot, so an edit after
  lowering changes nothing. Relative data is linked in at its own path from the
  project the node came from (the installed cookbook's source, or the
  experiment's folder); absolute data is only checked. A scoring node gets the
  helper at `work/.blut/blut_score.py` (`{helper}`) and the model's code in
  `model_code/` (`{model_code}`).
- **The command line** is `cookbooks::argv::render` with the node's declared
  arguments: those of `blut-cookbook.toml` in the copy, else those the
  experiment ledger recorded for the arm's script, else ones derived from the
  values (where a false bool under `{args}` is refused, because it has no
  `off` flag).
- **The environment** is a command node's, plus the interpreter's `bin` first
  on `PATH`, `VIRTUAL_ENV`, `PYTHONPATH` = the node's import folders inside the
  copy, `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1`, `BLUT_OUT_DIR`,
  `BLUT_SEED` and, in a smoke run, `BLUT_SMOKE=1`. These win over `env_pass`.
  The CPU stage sets `CUDA_VISIBLE_DEVICES=""`. A training node (no `smoke`,
  no `model`) gets the checkpoint slot, so a retry resumes.
- **A smoke run** of a Python node also gets `watch_opens.py` as the
  `sitecustomize` of a folder first on `PYTHONPATH`, with `BLUT_OPENS` =
  `<stage dir>/opens`: every file opened for reading, in any process, NUL
  separated. It then imports the next `sitecustomize` on the path. A real run
  never gets it, and a smoke run is never cached.
- **Outputs.** `from` outputs are moved into `out/`. Every declared output must
  exist and not be empty; a missing one is an input error (never retried)
  that lists up to five files the program wrote elsewhere. A link out of
  `out/` is refused. A process the kernel killed for memory is
  `OutOfMemory`; any other exit code is the command's, as `exit_code` reads it.

The output is a `NodeOutput` (kind `node.output`): the directory `out/`, its
outputs by name and `ContentHash::hash_dir(out)`. `out/blut-node.json`
(`NodeOutputFile`) says what made it. It names no job, attempt or log, so equal
bytes give one `ArtifactContentId` whichever job or attempt wrote them, and the
artifact store captures and restores it like any directory artifact. Its
placement is `Restricted`: a node never runs on another host, and an `ssh:`
launch is refused. The cache key covers the whole `NodeArgs`
(`tests/goldens/node_cache_keys_v1.txt`: seed, code, environment, data,
import folders and each argument move it) and the `env_pass` variables.

`node_to_eval_report` turns a node's `blut.items` output into an `eval.report`
with a scorecard block, and is the only place that does. Each line is
`{"id", "scores", "cluster"?, "weight"?}`; a line without `id` holds whole-set
numbers (`opaque` metrics) and may name the weighted metrics (`"weighted"`) and
the cluster field (`"cluster_field"`). Items are sorted by id and written as
canonical `blut.items/v1` lines; a duplicate id fails. Python's `NaN` is
`null` (attempted, not scorable); an infinite item score is refused. A metric's
value is the mean of its items, or the weighted mean when the items carry
weights. The recipe `node` runs one node, followed by `node_to_eval_report`
when its only output is of kind `blut.items`.

### SA-script: script arms

A script is the target of an experiment (`[target] kind = "script"`) and an
arm (`[script]`) through one declaration, the cookbook's `NodeDecl` (D15), and
one function, `exp::target::resolve`, which `exp arm new`, `arm check` and
`submit` reach through EX-arms.

**Scaffold.** `exp init --script F` and `exp arm new --script F` read the
script with `snapshot::script::read` (it is parsed, never imported or run) and
write what they found for the person to check:

- `--seed` and `--out` (or its usual spellings) become `--seed {seed}` and
  `--out {out}` in `run`; every other literal argument is declared with its
  default in `[target.args]`;
- an argument whose default names an existing path becomes a `data` entry,
  absolute paths included;
- `steps`, `max_steps` or `epochs` gives `smoke = { steps = 50 }`,
  `{ max_steps = 50 }` or `{ epochs = 1 }`;
- a `load_model` function gives `loader = "F:load_model"`;
- a relative literal default of `--out` goes into `exclude`, so the folder a
  plain `python train.py` run wrote is never copied;
- without `--out`, the one literal path given to a save call (`torch.save`,
  `save_pretrained`, `save_model`, `save_weights`, `save_file`, `dump`) is
  proposed as `saves`; with none or several it asks for it;
- the project's `.venv/bin/python` and `uv.lock`, when they are there, give
  `python` and `lock`.

It prints what it found and, with line numbers, what it could not read. For
DESIGN.md's `train.py` and `score.py` the result is §1.2's `[target]` and
`[suite] data`. `-- PROGRAM ARGS…` takes the words as `run` unchanged and
reads nothing. `suite_data` lists the path literals of the scoring file that
exist in the project, relative to it.

**Resolve.** The project is `[target] root`, else the folder that holds
`experiments/`.

1. *Declaration and code.* A replicate (`Freeze::Parent`) is its parent's
   `NodeArgs` with another seed; nothing is read, so its fingerprint is the
   parent's whatever changed on disk. An arm with `[script]` lays it over its
   parent's declaration (or `[target]` for `champion-0` and for a recipe
   parent): `run`, `call`, `loader`, `saves`, `python`, `needs` and `smoke`
   replace, `args` merges by name, `data`, `include` and `exclude` add. Its code
   is copied now. An arm without `[script]` keeps its parent's declaration and
   code snapshot: after `train_v2.py` is promoted, `--set width=256` trains
   `train_v2.py` again. When that file changed on disk since, the arm says
   `train_v2.py changed since conv; … To try the edit: --script train_v2.py`.
   The declaration is checked by `cookbooks::manifest::validate_node` as an
   experiment's.
2. *Arguments before `[set]`.* The parent's values, restricted to the declared
   names (each dropped name is a warning), plus declared defaults for new
   names. Then every argument whose literal default in the arm's script differs
   from its literal default in the parent's script, read from the parent's own
   copy, takes the new default, with a warning `lr 0.001 -> 0.0003 (the default
   in train_lr.py)` and a delta row; editing it again before submit changes it
   again. A recipe parent's arguments do not apply: the script's own defaults
   are used, with the note `parent @champion is a recipe; its arguments do not
   apply to a script`. For `champion-0`, `[target.args]` is used, and a script
   default that differs from it is a warning naming both values.
3. *The overlay* (`config::overlay::apply_arm`) with the declared arguments as
   the schema: `--set widht=64` fails with a suggestion and `--set seed=3` is
   refused as the trial key. A bool whose default is true and that has no `off`
   flag cannot be set to false: that is an error naming the flag to add.
4. *Freeze.* `Freeze::Snapshot` probes the environment (`snapshot::env`), copies
   the code (`snapshot::code`, declared data excluded, the environment's import
   folders as `pythonpath`) and pins the data, so a difference from the parent
   shows even when the code is the parent's. `Freeze::Offline` runs nothing: it
   keeps the parent's ids, writes `unfrozen:` placeholders where there are none
   (the node stage refuses them), and leaves `ResolvedTarget.code` and `env`
   unset, which marks the arm unfrozen; a trial must never be queued from it.
5. *Node.* `NodeArgs` with id `exp-<experiment>.train`, `gpus` from the needs
   and the model output's `saves` as its `from`. The fingerprint is the hash of
   `node` and these arguments without the seed: equal across seeds and `needs`
   other than the GPU count, different for one byte of code, a package, a data
   file or an argument. `uses_seed` is true when `{seed}` is in `run`, an
   argument named `seed` is declared (it takes the trial's seed), or the script
   mentions a seed without taking `--seed`.

**Deltas.** Rows from the overlay and from step 2 (a `[set]` over an edited
default starts from the parent's value); against a script parent, one row
`code` listing the files added, removed and changed, one row per data file
whose digest differs, and one row `env` listing the packages that changed.

**Against the champion.** `changed(arm, champion)` lists the data files whose
path or digest differs and the packages that changed (`torch 2.9.0 ->
2.10.0`); arguments and code are the point of an arm and are not listed.
`cautions(arm, suite)` gives `data/test.npz was given to training and to
scoring` for a suite file whose digest is also in the arm's training data.

The reader (`snapshot::script`) reports, for this, the output argument's
literal default and the literal paths of save calls. The tests are unit tests
beside `exp::target` and `exp::scaffold`, which are crate-private, and
`tests/exp_target.rs`, which runs `exp init` and `exp::arms::draft` on
DESIGN.md's project (`tests/fixtures/exp_target/`).

### SA-score: script suites

`[suite] score = "score.py:score"` makes a function in the project the suite.
The arm supplies the loader and the suite supplies the scoring, so one suite
compares a script arm with a recipe champion (`exp::script_suite`).

**What is frozen (`pins`).** The code snapshot holds exactly `score.py`, every
project file it imports (at any depth of the file, inside functions too, but
not under the `__main__` guard: the line that lets you run `score.py` alone
must not make `train.py` part of the suite), the files of `[suite] files`, and
the file of `[suite] loader` with what it imports. Not the whole project: an
edit of a train script would otherwise change the suite hash and make the
champion's score stale. The imports are read by `snapshot::script` with the
suite's interpreter (`[suite] python`, else `[target] python`, else the
project's `.venv`, else `python3`) under `-I`; nothing runs. The import folders
are `.` and, when it exists, `src`; `pythonpath` is those that hold the frozen
files. `[suite] data` is pinned by digest, absolute paths included. `helper` is
the SHA-256 of the scoring helper. `script_suite::files_of` lists the frozen
files for the preflight to print. The suite hash covers exactly these pins and
`[suite] args`, never an arm's loader, code or environment, or no two models
could be compared.

**The node that scores a checkpoint (`eval_args`).** Id
`exp-<experiment>.score`, code = the suite's snapshot, the checkpoint the input
`model` pinned by digest (`model_path` of its location), one output `items`
(`items.jsonl`, kind `blut.items`), the suite's data, and `model` = the code
that rebuilds it:

- the loader of the checkpoint's own `blut-node.json` with that node's code
  and import folders, else `[suite] loader` with the suite's. Neither is one
  error that names both fixes;
- the environment the checkpoint's `blut-node.json` records. A checkpoint
  without one, as a recipe writes, is scored with `[suite] python`, else
  `[target] python`, whose environment is recorded when the plan is made;
  neither is an error that names the key;
- GPUs from `[suite] needs`, else the experiment's or the target's needs;
- with a smoke run, its `max_items` as `--max-items`.

Cookbook and recipe suites (`name`, `recipe`) are unchanged.

**The scoring helper** (`src/exp/blut_score.py`, stdlib only, Python 3.10 or
newer, Apache-2.0) is embedded in the binary and written into the node's copy
as `.blut/blut_score.py`; it is never installed, and the person's code never
imports it. `helper_source(sha)` gives it only for this binary's own digest; a
plan made by another build is refused before it runs. It runs in the model's
interpreter:

```text
python .blut/blut_score.py --score score.py:score --suite . --suite-path . \
    --loader train_v2.py:load_model --code {model_code} --code-path . \
    --model {in.model} --out {out.items} [--max-items N] [--args JSON]
```

1. The suite's folders go first on `sys.path`, and `score.py` is loaded by its
   path under a private module name. The arm's folders go next, and the
   loader's file is loaded by its path under another, so two arms that both
   have a `train.py` never meet.
2. `builtins.__import__` and `importlib.import_module` are wrapped before
   anything is loaded. An import made by a suite file that resolves into the
   arm's code stops the run, whenever it happens (inside `score()` too):
   `score.py imports metrics, which is not part of the suite. Add it: [suite]
   files = ["metrics.py"]`. An import made by an arm file that gets a suite
   file of the same relative path as one of the arm's own, with other bytes,
   stops it too: `the suite and the arm both have util.py with different
   contents; rename one`. The arm may import its own files at any time,
   `forward()` included. A crossing is recorded, so a `try`/`except` in user
   code cannot hide it.
3. `model = load_model(path)`. When torch is loaded and sees a CUDA device the
   model is moved there; then `score(model, device)`, or
   `score(model, device, **args)` with `[suite] args`. `load_model` returns
   something that accepts the suite's inputs as they are, so scaling belongs
   inside the model.
4. `score()` yields `(item id, {metric: number})`, one raw `blut.items` line
   each, or returns a dictionary of whole-set numbers, one line without an id.
   `--max-items` stops the iteration; `BLUT_SMOKE=1` tells a `score()` that
   computes everything first that it may stop early. Means, digests and sorting
   are `node_to_eval_report`'s.
5. At the end every module loaded while scoring must come from the suite's
   copy, the arm's copy, the interpreter's own folders or a folder `--allow`
   names; anything else is a live file nobody hashed, and the run fails naming
   it. Modules loaded before the helper started (such as a smoke run's
   `sitecustomize`) are the interpreter's.

Failures name the side, with that file's traceback frames: `your load_model()
in train_v2.py failed` (exit 3), `score() in score.py failed` (exit 4), scores
that cannot be used, such as a duplicate id, a value that is not a number or an
infinite one (exit 5), an import across the boundary or a live file (exit 6).
Exit 2 is a command line the helper cannot read.

### SA-diagnose: findings and watch

`exp::diagnose` explains a run from the files its job already has, and
`blut exp watch` prints it while the run goes on. Nothing here
changes a run: `KillOnNaN`, the early-stopping rules and retries stay where they
are, and the watch only reads.

**The sampler** (`framework::gpu_sampler`). A node granted devices is sampled on
those (`nvidia-smi -i 0,2`), not on the first row `nvidia-smi` prints; the
`gpu_util`, `gpu_mem_mib`, `gpu_temp_c` and `gpu_power_w` of a `gpu_gauge` are the
first granted device's, as they were the first listed device's. A new field,
`run_mem_mib`, is the GPU memory of the run itself: at the start the sampler reads
the processes on its devices (`--query-compute-apps=pid,used_memory`), and a later
sample adds up the memory of the processes that were not there. When one of them
reports `[N/A]`, or the list cannot be read, it is the devices' memory now minus
at the start. The first 30 s are sampled every 500 ms, then every 2 s, so a short
preflight shows its peak. The `gpu_starved` sentinel still needs five low samples
spanning 10 s. The `gauges` columns do not change.

**Reading a job** (pure functions over `status.jsonl`, the newest attempt's
`usage.json` and `stderr.log`, `blut-node.json` and `trial.json`):

| Function | Gives |
|---|---|
| `progress(job_dir, node)` | step, total, `epoch_bar` and epoch, `step_ms_p50`, `first_step_ms`, `eta_ms`, the last `loss` |
| `measured(job_dir, node)` | `Measured`: peak run VRAM (`run_mem_mib`), peak RAM (`usage.json`), first step, median step time, steps seen, mean GPU use, wall time |
| `findings(job_dir)`, `findings_with(job_dir, limits)` | the §7 `run.*` findings, each with one sentence and one fix |

Steps are the `StageStep` updates with a `step`: CONTRACT §1 `step` lines,
`BLUT_METRIC` lines and tqdm counts (an update of exactly `step` and `total`).
Lines of kind `eval`, `saved`, `done`, `failed` and `heartbeat` are not steps; a
repeated step counts once. A line that gives `step` and `total` itself wins over a
bar. When a bar's count goes back it starts an epoch: `epoch 3, 120/469`, with no
time left. `step_ms_p50` is the median of time over steps between consecutive
reports, over the newest 50, leaving out the first two reports; `eta_ms` is
`(total - step) x step_ms_p50`. A `stage_begin` starts a node's reading again, so a
retry is read from its own start.

The findings, by node (a failure first, then those of the node that trains:
`trial.json`'s `model_node`, else a node with steps or samples):

| Code | When | Fix |
|---|---|---|
| `run.nan` | a step update with a non-finite value (`StepMetrics::has_non_finite`, `KillOnNaN`'s own test) | the learning rate and the data before that step |
| `run.ram_oom` | `usage.json` `oom_kills > 0`, or `MemoryError` / `std::bad_alloc` in stderr | a larger `ram` need |
| `run.no_output` | the node's error says it exited 0 without an output, or it exited 0, failed and left no `blut-node.json` | write to `--out`, or `from` |
| `run.cuda_oom` | a CUDA, cuBLAS, JAX or HIP out-of-memory line in stderr; says the peak run VRAM and the GPU's size | a smaller batch, or a larger `vram` need |
| `run.exception` | any other failure: the last exception line and the last frame outside `site-packages`, `dist-packages` and Python's own `lib`, shown relative to the code snapshot's `tree/`; without a traceback the last stderr line | `fix train_v2.py` |
| `run.no_steps` | the node that trains ended, or ran 5 min, without a step | print a `BLUT_METRIC` line |
| `run.gpu_idle` | the `gpu_starved` sentinel, or a mean below 25% over 5 or more samples | the data loader |
| `run.stalled` | live, and no step for 20 times the median step time and at least 30 s | read stderr.log |
| `run.slow` | live, and the time left passes the trial's `ceiling_ms` or the budget's wall time left | fewer steps, or more time |

The stderr patterns are one table, `STDERR_PATTERNS`. `env.changed`, `env.added`,
`data.changed`, `data.undeclared`, `code.live` and `seed.unused` come from what a
job's files do not hold (snapshots, the smoke run's opens, the script's text):
SA-snapshot and SA-preflight record them with the arm's preflight.

**Watching** (`exp::diagnose::Watch`, drawn by `cli::exp::watch`). Each look reads
`exp::view::board`, the jobs of the watched trials, and once per arm the champion's
`loss` curve (`exp::view::curves`). With no arm named it watches the arms with a
trial or a verdict to come. It prints one line per live trial (redrawn every
`--interval` on a terminal, every 30 s otherwise), a finished seed once with its
score beside the champion's seed at the same place, each finding once per job and
code with `then: blut exp submit <exp> <arm>` after the fix of a failure, and the
headline (`blut_types::experiment::headline`, through `ArmRow.headline`) when the
verdict lands. An arm that already had a verdict while a trial ran waits for a new
one. It exits 0 once every watched arm has its verdict, 1 when a trial failed
(`failed`, `diverged`, `oom`, `lost`, `timed_out`), and 2 for an experiment or arm
that does not exist. Ctrl-C stops watching; the trials go on. `follow(reg, exp,
arms)` is the same loop for `exp submit`.

Tests: tests/exp_diagnose.rs over tests/fixtures/exp_diagnose (one job per code,
a clean one, four progress logs, and a watch job that grows in three steps, each
look checked to leave every file's bytes and modification time as they were); the
sampler against an `nvidia-smi` shim. The run-VRAM figure is not yet compared with
`torch.cuda.max_memory_reserved` on a GPU.

### SA-preflight: preflight

`exp::preflight::run` checks an arm before it can waste a trial (D19). `exp arm
new` (for a script arm) and `exp arm check` call it; EX-submit and EX-driver call
it with the submitted arm. It measures and never judges: no trial record, no
scorecard, no verdict, no run record, no cache entry, and no score anywhere.

**What is checked.** The commands resolve the arm from its file, with snapshots
(`Freeze::Snapshot`), and use the suite pins of the newest `experiment_declared`.
The driver passes `PreflightRequest.frozen`: that arm and those pins, and nothing
read from the project's files, so a file edited while the trial waited is neither
checked in its place nor a reason to refuse it.

**Step 1**, seconds on the CPU. No user code runs: files are read by
`snapshot::script` from a copy of the arm's snapshot, never from the live tree.

| Code | Level | When |
|---|---|---|
| `script.parse`, `suite.parse` | error | the script, its loader's file or `score.py` does not parse |
| `script.main_guard`, `suite.main_guard` | error | no `if __name__ == "__main__":`; the fix shows the two lines |
| `script.no_loader` | error | the loader's function is not in its file, or nothing loads the model |
| `suite.no_scorer` | error | the scorer's function is not in `score.py` |
| `script.no_output` | error | neither `{out}` in `run` nor `saves` |
| `data.missing` | error | a data pin of the arm or the suite no longer matches its file |
| `data.undeclared` | warn | a path default or literal of the script names an existing file that is neither data nor in the copy (from the live file; not for a frozen arm) |
| `script.fetches` | warn | one warning for the calls that download by name |
| `env.lock`, `env.changed` | warn | the environment differs from the lock file; for a frozen arm, from its snapshot |
| `import.live_tree` | error | `importlib.util.find_spec`, in the run's interpreter with the copy's import folders first, finds a top-level module of the copy or of the project outside the copy (an editable install) |
| `seed.unused` | error | more than one seed for a script that does not use its seed |
| `suite.changed` | error | the suite hash is not the current champion's pin; the fix is `blut exp champion rescore` |
| `champion.no_loader` | error | a `score` suite and nothing loads the champion's model |
| `disk.full` | error | under 1 GiB free where jobs write |
| `stage.preflight` | error | a stage's own `preflight` hook refuses its arguments; called for every node of the train plan, recipes included |
| `suite.files` | note | the suite's files |

**Step 2**, the smoke run, for a script arm with no error in step 1. It is the
trial's two jobs in small, built by `exp::trial`: `build_train_plan_with` with the
`smoke` arguments and `NodeArgs.smoke`, then `build_eval_plan` of that model with
`max_items` 64. Each is one `launch_preflight_plan`, so it waits in the normal
queue and takes its own GPU lease. The needs are the declared ones and nothing
else, so a declared RAM need gives the unit the same `MemoryMax` as a trial.

- The cap is `--run-secs`, else `[preflight] run_secs` (default 120, held to 10
  to 600), split 3:1 into hard stage timeouts. Waiting is not counted, and nothing
  extends it. Reaching it is `Partial`, never a failure: `unchecked` names
  `saving, loading and scoring` or `the rest of scoring`, and a note gives the
  remedy (a steps argument in `smoke`, stopping early when `BLUT_SMOKE` is set,
  or `--run-secs`).
- Without `smoke` arguments the real ones run and a control policy ends training
  after `[preflight] smoke_steps` reported steps: `Partial` too.
- A suite given by `name` or `recipe` has no short form: scoring is `unchecked`.
- The wait for a host is `GpuWait`: `exp arm new` and `arm check` give 60 s
  (`--no-gpu` skips step 2), the driver `Unlimited`. A busy host (a held lease,
  or on a host without `broker.toml` a held `scheduler.lock`) is asked again every
  2 s; when the wait is over the outcome is `Skipped` with `gpu_busy:` and what
  holds it. With `approval = "each_launch"` the commands do step 1 only; the
  driver runs step 2 after the approval.
- A failed run gives `run.no_output` (exit 0 and no model), else `run.failed`
  with SA-diagnose's findings of the job. `<stage dir>/opens` of the training
  job is read: a `.py` or `.pyc` outside the copy, the interpreter's folders and
  the system's is `code.live` (error); any other file outside declared data is
  one `data.undeclared` warning per folder, with the `data` line to add.
- The items are read only to check that the target metric is present and finite
  (`score.no_target_metric`, `score.non_finite`, `score.no_items`) and that ids
  are unique (`score.duplicate_ids`). The values are not printed, stored or
  returned.
- Afterwards the jobs' `stages/` folders are removed; their logs stay.

**What it measures** (`PreflightRecord.measured`, from `exp::diagnose`). With no
declared `vram`, `vram_mib_filled` is the peak × 1.15 rounded up to 256 MiB, which
EX-trial adds to the train node's needs; a declared one is never changed, and a
peak above it is `needs.vram` (error). The RAM peak is a note with the `ram=` line
to add; it is never filled in. The estimate is first step + steps × median step
time, with steps the reported total, scaled by real / smoke when `smoke` changes
exactly one number (`basis` says so); two changes or an epoch bar give none. None
of these numbers enters the fingerprint or a cache key.

**Outcome.** An error gives `Failed`, else anything unchecked gives `Partial`,
else `Passed`; a busy host gives `Skipped`. Only `Failed` blocks. A failed report
ends with `then: blut exp arm check <exp> <arm>`. Each run appends one
`preflight_recorded`. `latest(read, exp, fingerprint, suite_hash, host)` finds
the newest record; `run` returns a `Passed` or `Partial` one again instead of
running, unless `force` (a skipped or failed one always runs again). An arm that
does not resolve gives a `Failed` record that is not written.

Tests: unit tests in `src/exp/preflight.rs` (the cap split, the VRAM fill, the
estimate, the items, the opens, `latest`, the step policy, the module check);
tests/exp_script_arm.rs (from `exp init --script` to a pass, the leak checks, the
pinned scorer, a `saves` script) and tests/exp_preflight.rs (one case per failing
check and the three caps) over tests/fixtures/exp_preflight, stdlib scripts in an
empty virtual environment, run for real on the CPU without containment.

### CF-catalog: installed cookbooks

`blut cookbook` installs cookbooks, shows them beside
the compiled ones, checks that they work without BLUT, and runs their nodes.

- **Installing pins a copy.** `blut cookbook add <dir> [--python P]` reads the
  manifest, copies the folder into the snapshot store (`snapshot::code::take`:
  git lists the files, with hooks and fsmonitor off) and writes an entry to
  `cookbooks.json` (`blut.cookbooks-installed/v1`: name, source folder, code id,
  manifest SHA-256, `--python`, time). The file is written whole and renamed
  into place while `cookbooks.json.lock` is held. Nothing from the folder runs,
  not even its `.venv` interpreter: the environment is probed at the first
  launch. A name that a compiled cookbook or another entry has is refused.
  `update <name>` pins the folder again and prints which nodes, arguments and
  kinds changed; `remove <name>` drops the entry and keeps the copy, which the
  jobs that ran it need.
- **Loading.** At startup every entry is read from its pinned copy, never from
  the folder, so editing the folder changes nothing until `update`. A broken
  entry is named in a warning and skipped; a plan that names it fails with the
  reason. Installed cookbooks add nothing to the code identity: a node's own
  args carry its code id, so installing one moves no other cache key.
- **Names.** A node is `<cookbook>.<node>`, or its short name when only one
  installed cookbook has it. A compiled stage's name always wins, so installing
  a cookbook never makes a compiled name ambiguous. `recipes/*.json` in the copy
  are PlanSpecs named `<cookbook>.<file stem>`; their relative paths are inside
  the copy, and they take no arguments in 0.4.
- **Lowering** (`cookbooks::lower`). A cookbook node's `args` hold its declared
  arguments and `in`, which binds each input to `{"node": INDEX, "port": NAME?}`
  or `{"path": P}`. The plan's edges are made from `in`; an ordinary edge into or
  out of a cookbook node is refused with the `in` line to write. Kinds compare by
  equality, and cookbook nodes connect only to cookbook nodes. Each node becomes
  `node`, or `node_gpu` when its needs ask for a GPU, with `NodeArgs` holding
  every declared argument (defaults filled in). `PlanSpec::compile` (and so
  `plan check` and the TUI) lowers for a check: the pinned code id and
  `unfrozen:` placeholders for the environment and data, nothing started. A
  launch probes the environment and pins every input by its digest. A node
  `launch` of `ssh:` or `p2p` is refused before anything is probed or submitted;
  `auto` becomes `local`.
- **One launch path.** `blut plan run`, `blut recipe run <cookbook>.<recipe>`
  and `blut cookbook run <cookbook>.<node> [--in port=path]… [--set k=v]…` all
  lower for the launch, check the result with `plan check`'s gate and launch it
  with it as the resume spec. The job's `planspec.json` therefore holds only
  `node` stages, and `plan resume` needs neither `cookbooks.json` nor the
  folder. `recipe declare --run`, `.star` files and deploy pointers do not take
  this path: a cookbook node there stops in the stage with "launch this with
  `blut plan run`".
- **`blut cookbook check <dir> [--run] [--json]`** exits 1 on any error. It reads
  the manifest, copies the folder by the snapshot rules, refuses a
  `pyproject.toml`, `requirements*.txt` or `Cargo.toml` that makes the library
  depend on `blut`, `blut-types` or `blut-sdk`, and checks that each `run`
  program exists and each `call` names a module file with a top-level function
  of that name (parsed by `python3 -I` with `ast`, never imported). `--run` runs
  each node whose inputs all have samples in a fresh copy, as a plain command
  under `env -i` with its `smoke` arguments, a new HOME and a PATH without
  `blut`, contained and stopped after 60 s, and requires every declared output.
  A node without samples is reported "standalone not proven".
- **`blut cookbook list|show`** include the compiled cookbooks, marked
  `compiled in`. `show <cookbook>.<node> --shell` prints the plain shell command:
  `cd <folder> &&`, `PYTHONPATH=src` for a Python project with a `src` folder,
  then the command line (required arguments without a default take their smoke
  value).
- **`blut catalog export`** lists each installed node as `<cookbook>.<node>`
  with its args schema and the optional fields `source`, `inputs` and `outputs`;
  without installed cookbooks the export is as before.

Tests: tests/cookbook_catalog.rs, with the cookbooks in
tests/fixtures/cookbooks/catalog and the lowering golden `lowered.json` there.
A shim PATH logs every program started: `add`, `list`, `show`, `update` and
`remove` start only git, and neither a planted `.venv/bin/python` nor a git
fsmonitor hook runs.

### CF-examples: examples

Two example cookbooks, one command for a challenger, and the guide
[FIRST_EXPERIMENT.md](FIRST_EXPERIMENT.md).

- **`examples/cookbooks/tinyclf`**: a Python library with no dependencies
  (`src/tinyclf`, `pyproject.toml`, `samples/`, `recipes/fit_and_score.json`).
  Its two nodes, `train` and `score`, are two of its functions. It is the
  template of [COOKBOOK_FORMAT.md](COOKBOOK_FORMAT.md).
- **`examples/cookbooks/spikes`**: a Rust library and binary with no
  dependencies, its own `Cargo.lock` and an empty `[workspace]` table, so the
  engine's workspace leaves it out. `cargo-deny` checks its lock file like every
  other; its licence is in `Cargo.toml`. BLUT never builds it: `include` pins
  the binary you built.
- **`examples/script-arm`**: `train.py`, `train_v2.py` and `score.py` of the
  guide, in PyTorch, and `make_data.py`, which writes made-up images. The
  examples are Apache-2.0, each with its own `LICENSE`.
- **`blut exp try FILE [--exp E] [--name N] [--why TEXT] [--set k=v]…
  [--seeds N] [--foreground] [--no-follow] [--run-secs N]`**
  (src/cli/exp/try_arm.rs) is `exp arm new E N --script FILE`, then `exp
  submit E N` when the preflight did not fail; it parses those two command
  lines and runs them, with no logic of its own. The experiment is the only
  one in the nearest `experiments/` (walking up to the git root), then in
  `$BLUT_EXP_DIR`; with several, `--exp` is needed. The arm's name comes from
  the file: its stem in lower case, each other character `-` (`train_v2.py`
  gives `train-v2`). An arm of that name with a scorecard makes the first free
  `-2`, `-3`, …; one with no scorecard keeps its file and is checked again
  (`exp arm check`) and submitted, so `submit` registers the edited script as
  its next revision; one with a trial queued or running is refused, since the
  change would not reach that trial. `--set` and `--why` on an arm that is
  revised are refused, naming its file. `--why` is the hypothesis, else
  `tried FILE`; `--seeds` goes to `submit`.

Tests, all on the CPU with no network, GPU or torch, each printing its wall
time:

- tests/cookbook_examples.rs: `cookbook check --run` passes for both examples;
  the line `cookbook show <node> --shell` prints, run under `env -i
  PATH=/usr/bin:/bin HOME=… sh -c`, writes the declared outputs; the recipe and
  `cookbook run` give the same bytes as that line; spikes runs its pinned binary
  while the caller's folder and the source folder hold another build; a planted
  node that reads `BLUT_OUT_DIR` fails both standalone checks; and each example
  file equals the block of COOKBOOK_FORMAT.md that shows it.
- tests/exp_script_e2e.rs, in this process with `--foreground` and the
  standard-library twin in tests/fixtures/script_arm (its accuracy is `GAIN`
  plus `SPREAD` of seed noise, so arms are made by editing those lines): `exp
  init --script`, a five-seed champion, arms that end in WIN, LOSS, NO GAIN and
  CAN'T TELL YET at five seeds and WIN at one, with the headlines as the golden
  tests/goldens/exp/script_e2e_headlines.txt; the printed command after CAN'T
  TELL YET; an edited argparse default in the delta row and the program's argv;
  an identical copy over three seed sets fixed in the test, never WIN or LOSS;
  arm, submit, a config-level verdict, promote and `exp use`, whose load line
  runs in a plain shell; an arm with only `--set` and a replicate after the
  promote, both on the champion's code although the project's files were
  edited; a script edited while its trial is queued; a package added while a
  trial waits (it runs with the warning); `exp try` against `arm new` plus
  `submit`; a late crash fixed under the same name, for `champion-0` and for
  an arm through `exp try`; and a script arm against a champion that a
  compiled toy recipe trained, the champion scored through `[suite] loader`
  and `[suite] python`. The command blocks of FIRST_EXPERIMENT.md are
  the output of a run of the same twin, and the test fails when a new run
  differs (job ids, hex ids and durations aside). `BLUT_EXP_E2E_REGENERATE=1`
  rewrites both goldens.
