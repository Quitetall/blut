# The export boundary

Restricted (clinical) data never leaves the machine through an export or a
cloud-surfaced view (ADR 0061, ADR 0096). This page is the rule every such
view follows, the authorities the rule asks, and the registry of surfaces
that holds new code to it. The code is `blut::export`.

## One predicate

Every export asks one question about each thing it would name:
`ExportBoundary::allows(Subject)`. A boundary is built for one command or one
request (`ExportBoundary::open(&lineage, &Stores::from_env()?)`), reads the
registries once, read-only, and memoizes its answers. The memo caches
answers; it never skips a question. Any store error refuses the whole view
with one fixed text, `export refused`; details go to local tracing only.

Each export view exists once, on the boundary, and the CLI, the web sidecar
and the experiment views share it: `resolve`, `graph`, `card` (with
licences), `trace`, `diff`, `catalog`. A view answers `Found::NotFound` for
what is unknown and for what is withheld alike; an ambiguous prefix lists the
16-character prefixes of the exportable matches only. No view counts what it
withholds. `redact` (JSON) and `scrub` (text) replace any withheld identifier
a view still carries: a backstop, not the defence. They scrub every string
the same way, a JSON value, a key or running text: a string that is wholly a
withheld identifier is replaced; inside a longer string these are replaced
where they stand:

- the path, name or id of a withheld registry record, spaces and delimiters
  included (`--data=[withheld]`, `trained on [withheld]`);
- a path inside a withheld record's directory, and any other absolute path
  in a withheld record or job directory, to the end of its argument: a file
  name may hold spaces and brackets, so the path runs to a quote (`'` only
  when one opened it), a line end, a markup bracket, a closing bracket it
  did not open, or white space or a list separator before another argument
  (a flag `-x` or `--x`, a path, a URL), less a sentence's end
  (`--data=[withheld] --epochs 3` for `--data=<dir>/Jane Doe 1999.edf
  --epochs 3`);
- a withheld job id, also glued into a longer token (`after:[withheld]`,
  `waits for job [withheld]`, a Slurm name `blut-<job>-0`, a lease
  `l-<job>`);
- a withheld hash, and its first 8 or more characters, wherever they stand
  in a run of hex (`<hash>00`, `00<hash>`, `<prefix>00`), 12 or more (a
  rendered prefix) after other hex (`00<prefix>`): the hashes judged are
  those an authority knows whose first 8 characters occur in the run, one
  index look-up per run whatever its length;
- a restricted tenant label with its domain (`clinical/icu`), also after an
  `@` (`alice@clinical/icu`).

A path is matched however it is written: percent-encoded (`EEG%20Exports`),
shell-escaped (`EEG\ Exports`), as a `file://` URL, with `//`, `/./` or
`/x/..` in it, read as the registry's lexical form reads it; what is
replaced is the text as written. An object member whose key names something
withheld is dropped; JSON keeps its key order.

A record's name before `@` and the source ids it declares may be shared by
other records: such a string is withheld only when no record an export may
show shares it, so an open `tuh@v3` keeps `tuh` and its source beside a
withheld `tuh@v1`. The bare words `clinical` and `restricted` are a tenant
label where they stand whole as data, a value or a map's key (a cost
rollup's `by_tenant`); inside text they are words (a licence named
`Restricted ...`). A view with a type is redacted as its type serializes it
(`redact_typed`, `export_json`; every `--json` export, every web JSON route,
the experiment views), and its type's own words name nothing whatever a
record is called, so they are kept: its field and variant names (a trial's
role `train`, a catalog entry's `clinical` field), and the words serde
writes through the calls data takes, a flattened struct's field names (a
model card's fields, every key of a `--json` envelope) and an internally
tagged enum's tag (a queue estimate's `kind`). serde writes those as a `str`
literal, and derived data never reaches the serializer so; a `Serialize`
impl a view uses must not write data as a borrowed `str` field value, map
key or map value. An untyped value (a `serde_json::Value` or JSON text: run
arguments, ledger lines, an object a route builds with `json!`) has no such
words: every key is data. A typed view is refused (`export refused`) only
when data the backstop replaced no longer reads as its field's type. Views
drawn as text from a value (the experiment fragments, the queue page, the
text of `lineage card` and `exp card`) render the value redacted and scrub
the rendering, keeping the words the value's type spells
(`export_rendered`): the redacted value holds no data that spells such a
word and names something withheld. A model card is redacted before its
hashes are taken, in the shape it is printed, so an exported card verifies
and its hash depends on nothing withheld. A restricted record whose name is
an ordinary word is withheld wherever that word stands alone as data: name
restricted records distinctly.

`Visibility::Export(&boundary)` is how a lineage view (`graph_upstream`,
`model_card`, `trace`, `run_diff`, `catalog::build_index`) is put behind the
boundary; there is no closure form, so no caller can pass a judge that
withholds nothing. `Visibility::All` is the local view of the box owner.

## Authorities

| Authority | Source | Rule |
|---|---|---|
| Producers of the bytes | every artifact row (cache hits included) and every edge writer | each must be a clean run |
| Run tenant | `runs.tenant` | J1 |
| Job directory tenant marker | `<job>/tenant` | J1: must agree; missing after the cutover withholds (D5) |
| Run ledger tenant | `RunStarted.tenant`, by `blut_job_id` | J1: must agree |
| Argument markers | `runs.args_json`, `args.json`, `recipe.json` args | J2 |
| What the run read | `run_reads` (pins, models, runs, paths, 64-hex values, whole or inside a longer argument or a key), scanned at ingest or from the job directory; for a run indexed before the cutover whose directory is gone, its recorded arguments | J4, J5 |
| Launch custody | `<job>/custody`, written at launch from `launch_custody` | the sidecars (notify, track, metrics) and the remote stage cache |
| Edge inputs | `lineage_edges` the run recorded | J6 |
| File digests (the hash bridge) | sidecar `files`, `artifact_digests` | joins the registry to lineage |
| Registry metadata | `datasets.metadata` | restricted content |
| Registry bindings | `dataset_refs` tenant and clinical bit | withheld by name (D3) |
| Registry presence | the registry file | D6 |
| Model registry | `models.tenant` | withheld by name |

A tenant label may leave the box when it is empty (the flat default) or
parses, is canonical (`Tenant::parse(l).to_string() == l`) and is not
restricted (`clinical`, `restricted`, any case). Anything else is restricted.

## The rule

A hash has two judgements: whether it may be **named**, and whether its
**content** is restricted data, which taints any run that reads it. They
differ for bytes an open run and a clinical run both produced: withheld by
name, but reproducible from open data, so they taint nothing downstream.

The bytes of a hash `H` are `H` itself, the SHA-256 of each of its files,
and the registry records at its artifact paths.

- **Content restricted** when a registry record of its bytes has restricted
  metadata (fail closed: metadata that cannot be read or classified counts),
  or when `H` has producers and none of them is clean.
- **Withheld** when its content is restricted, when any producer is not
  clean, when a binding of its bytes is restricted (a pin into a restricted
  or unparseable tenant, or the clinical bit), when the model registry holds
  it under a restricted tenant, or when its files are unknown while the
  registry withholds a record no artifact with known files accounts for (D2).
  A cycle withholds. A hash no authority knows is allowed (D9); views still
  find nothing for it.

A run is **clean** when:

- **J1** every tenant source that exists parses, is canonical, is not
  restricted, and all agree; with no source at all it is not clean;
- **J2** no argument carries a marker (`restricted: true`, or a
  `classification`, `data_class`, `security_class` or `access_class` of
  `restricted`, `clinical` or `phi`);
- **J4** its reads are known: scanned at ingest, or scanned now from its job
  directory; a run minted before `TENANT_MARKER_CUTOVER` whose directory is
  gone and which was never scanned is judged by the arguments the index
  recorded (a `dataset://` or `model://` handle among them resolved to bytes
  only its lost `recipe.json` named: not clean); any other unscanned run
  with no directory is not clean;
- **J5** no read is restricted data: a pin by its registry metadata only
  (D3), a model or 64-hex leaf by its content, a run by whether it is clean,
  a path by the registry records at, inside or around it and by the run whose
  job directory holds it;
- **J6** no edge input it recorded is restricted content (D1).

A **dataset record** may be named when its metadata is not restricted, no
other record of its bytes is, no binding of its bytes is restricted, every
artifact holding its bytes may be named, and it is not in the job directory
of a run that is not clean. A **model** may be named in tenant `t` when `t`
may, the model registry holds it under exactly `t`, and its hash may be
named. An **experiment** or a bare **tenant** label follows the tenant rule.

## The hash bridge

Lineage names an artifact by its content id; the registry names a file by its
plain SHA-256. The executor now records each persisted output's files in its
sidecar (`ArtifactMetadata::files`, from the store's capture, which hashed
them already), and ingest copies them into `artifact_digests`; `lineage
reindex` hashes the files still on disk for a sidecar written before. Ingest
also records what each run read (`run_reads`) from its `recipe.json`
(resolved dataset pins and models, source and compiled args) and `args.json`.
The tables are additive (`CREATE TABLE IF NOT EXISTS`, no schema version
bump), so an older binary still opens the index.

## Owner decisions in force

- **D1** content restriction propagates through each run's reads and inputs.
- **D2** an artifact with unknown files is withheld by name while the
  registry withholds a record nothing accounts for.
- **D3** a pin into a restricted tenant withholds the bytes by name only.
- **D5** a job minted from `TENANT_MARKER_CUTOVER` on must carry a tenant
  marker; an older job without one falls back to the index and the run
  ledger, and reads as `default` (ADR 0096) only when neither names a tenant.
- **D6** a missing registry refuses every export when an indexed run read a
  pin, and judging any pin read with no registry (a run scanned from its
  directory, an index without the bridge tables) refuses the view;
  otherwise it counts as empty.
- **D7** no export carries a count of what it withholds: a queue position
  ranks the waiting nodes the export shows, and a queue hold reads `behind
  higher-priority work`. Pool usage stays (an aggregate of capacity, an
  owner decision).
- **D8** the web card is the CLI's: one builder, licences included.
- **D9** a hash no authority knows is not withheld.

## Launch custody

A recipe launch computes its custody with `export::launch_custody`: the
boundary over this host's stores judges the launch's arguments as it judges
a run's reads (a marker, a path, a hash, a job), and the tenant. A Restricted
launch attaches no remote stage-cache tier, and its job directory records
`custody` beside `tenant`. blut-notify (status lines), blut-track (the MLflow
mirror) and blut-metrics (the scrape) obey it as well as the tenant marker;
they link only blut-types, so the marker is the verdict they read. Exports
judge again at read time.

## Surfaces

`blut::export::surfaces` classifies every CLI command (`CLI_COMMANDS`), every
web route (`WEB_ROUTES`) and every other sidecar's route (`SIDECAR_ROUTES`),
every program run by name (`PROGRAMS`) and every off-box primitive (`EGRESS`)
as an export (`Class::Export(surface)`), a local view, a surface with no
tenant data, or a dispatch gated by custody. Tests hold each table to the
code in both directions, and the export matrix drives every
`ExportSurface`:

- `src/cli/export_surface_tests.rs` walks the whole command tree;
- `crates/blut-web/tests/export_matrix.rs` scans the sidecars for routes
  (`.route("…")`; a route whose path is not a literal, and a router
  combinator such as `.nest` or `.fallback`, fails until classified), checks
  that every route and command classified as an export is one its driver
  asks, scans the engine and the sidecars for off-box calls (network
  clients, sink deliveries, the remote cache, p2p, and each program
  `PROGRAMS` classifies as sending work off the box), and scans the
  functions behind every export command for calls that bypass the boundary;
- the matrix runs every surface against every leak shape (a restricted
  producer, a second producer, an edge-only producer, produced bytes the
  registry restricts, a registry pin, an unparseable tenant, a missing run,
  legacy capitals unmigrated and migrated, ambiguous prefixes, an argument
  marker, a tainted reader, a restricted input, a missing marker, a marker
  the index contradicts, a model registry tenant, a missing registry, a run
  ledger that contradicts the index, a restricted record inside an artifact
  directory, a job held on a withheld job, a restricted path inside an
  argument or a key; and, downstream of each hash withheld by name only, an
  open artifact whose graph crosses it) in two worlds that differ only in
  their restricted overlay, B always holding more of everything (a job, a
  record, a pin, a model, an experiment, a trial's curve). Every world has
  an open experiment whose champion is a hash the shape withholds and one of
  whose trials ran in a restricted job. It requires no restricted
  identifier in either world, byte-identical answers, a refused launch
  where the launch reads restricted data, a refusal on every surface where
  the stores refuse, the open world shown, and no store changed by any
  export.

The local views (`lineage show`, `catalog show`, `model show`, the TUI, the
CLI experiment views, ...) are for the box owner, who is trusted with every
tenant; each names `Visibility::All` or no boundary, and no sidecar relays
its output.

## Not yet covered

- **Dispatch off the box** (cloud, p2p, ssh, k8s, slurm, ray, connectors) is
  gated by tenant and stage placement, not yet by the launch custody; each
  such call is listed in `EGRESS` as owed. Only recipe launches write the
  custody marker (hpo, k8s, the experiment driver and smoke runs write the
  tenant marker only, which the sidecars still obey).
- **The experiment-ledger notifier** (blut-notify) judges a line by its
  experiment's tenant; a champion hash in a line of an open experiment that
  the boundary withholds is not yet marked.
- **Experiment views on the web** redact every identifier they withhold; a
  trial row of a withheld job in an open experiment still shows its state.
- **A launch refusal** (`POST /api/jobs`) tells the launcher that its
  arguments read restricted data; that is its purpose, and its text names
  nothing.
- **The SSE stream** builds a boundary for each batch of new lines, on a
  blocking thread; it does not keep one across batches.
- **The GUI's run status** (`GET /api/plan/runs/{launch}`, docs/GUI.md §4)
  answers the job id and log tail of a run the GUI started without asking
  the boundary about that job; the job's own routes (`/api/jobs/{id}/...`)
  do ask it.
- Unregistered clinical files read by a relative path, free-form trainer
  output in status lines, and timing side channels are not judged.
- **The backstop's reading of free text** ends a withheld path at the end of
  its argument as above: a file name that holds white space followed by a
  flag, a path or a URL (`Jane -i.edf`, `a /b.edf`), or a `'` inside a path
  a `'` opened, is cut there, and the rest of the name passes. A path
  spelled with `+` for a space (form encoding) or with HTML entities is not
  read as the path.
