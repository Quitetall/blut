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
withheld identifier is replaced; inside a longer string a withheld absolute
path (or one in a withheld job's directory), a withheld hash, job id or
12-character hash prefix, a restricted tenant label and the name of a
withheld registry record are replaced where they stand (`after:[withheld]`,
`waits for job [withheld]`, `--data=[withheld]`); an object member whose key
names something withheld is dropped; JSON keeps its key order. Views whose
HTML is drawn from a value (the experiment fragments) redact the value
first (`redact_typed`) and render the redacted value.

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
| Argument markers | `runs.args_json`, `args.json`, `recipe.json` args, `launch-args.json` | J2 |
| What the run read | `run_reads` (pins, models, runs, paths, 64-hex values, whole or inside a longer argument or a key), scanned at ingest by the current scan or from the job directory (`args.json`, `recipe.json`, `launch-args.json`); for a run indexed before the cutover whose directory is gone, its recorded arguments | J4, J5 |
| The launch folder | `<job>/provenance.json` `cwd` and `home`, recorded at launch | what a relative or `~/` path in the arguments names |
| Launch custody | `<job>/custody` and `<job>/launch-args.json`, written at launch from `LaunchCustody` | J3; the sidecars (notify, track, metrics) and the remote stage cache |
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
- **J2** no argument carries a marker, at any depth, by the one marker rule
  a registry record's metadata is judged by too, and so whether its bytes
  may be pinned into a tenant or resolved off the node
  (`export::args_marked`; keys in any case): `restricted` or `clinical` set
  to anything but `false` (`null` cannot say "not restricted"); a `tenant`
  that is not a string (`null` included), does not parse or is restricted;
  a `data_class`, `security_class` or `access_class` of `restricted`,
  `clinical` or `phi`, or one that is not a word (a list is marked when an
  entry is; `null` is no class); a `classification` that is such a word or a
  list holding one (a `classification` that is not a word is an ML setting,
  a model head's config: its members are judged like any object's);
- **J3** the launch custody its job directory records, when it records one,
  is not Restricted, and can be read;
- **J4** its reads are known: scanned at ingest by the current scan
  (`bridge::SCAN_VERSION`; a row an older scan wrote may be short and is not
  trusted), or scanned now from its job directory; a run minted before
  `TENANT_MARKER_CUTOVER` whose directory is gone is judged by the arguments
  the index recorded, with an older scan's reads besides (none recorded: not
  clean; a `dataset://`, `model://` or `model-path://` handle among them
  resolved to bytes only its lost `recipe.json` named: not clean); any other
  run with no current scan and no directory is not clean; a scan past its
  bound (262,144 distinct reads or 32 MiB of them) is unknown;
- **J5** no read is restricted data: a pin by its registry metadata only
  (D3), a model or 64-hex leaf by its content, a run by whether it is clean,
  a path by the registry records at, inside or around it and by the run whose
  job directory holds it, a relative path of two or more components also by
  the records that hold it as whole components wherever they are;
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
The tables are additive (`CREATE TABLE IF NOT EXISTS`, an added column, no
schema version bump), so an older binary still opens the index. Each run's
reads and each artifact's file list record the scan that wrote them
(`bridge::SCAN_VERSION`): an index an older scan wrote is judged as if it
recorded nothing (each run is scanned again from its job directory, each
file list is unknown, D2) until `blut lineage reindex` records it again;
an index only an older binary has written is read without its bridge
tables until a writer migrates it.

A stage directory's file list is complete or unknown, never short: a
symlink is hashed as the regular file it names, one to a folder of the stage
directory (`latest -> ckpt-3/`) adds nothing (its files are listed under
their own names), and one to a folder elsewhere or to nothing, a FIFO, a
socket or a device leaves the list unknown. A cache
hit's stage directory, and that of an output a job minted from the cutover
on did not persist (its sidecar records no files), is not its artifact: its
files stay unknown (D2).

## Reading the arguments

Arguments write paths in many ways, and the scan reads each as a path:
absolute, whole or inside a longer string (`--data=/srv/x`, `in:/srv/x`),
after `file://` or `file://localhost` (also percent-decoded), `@`, a glued
short flag (`-i/srv/x`) or a run of slashes (`//srv/x`); `~/x` and `~`
against the launch's home; and a relative path (`./x`, `../x`, `ward/x.edf`,
a file name with an extension, and, as a whole value or a flag's value,
anything else: `.`, `..`, `ward`) against the folder the run was launched
from, which the launch records in `provenance.json` (a launch judges against
the folder it runs in: its own, or the GUI launcher's for a web launch), and
against the folder an args object names for its own (a command node's
`cwd`). A path may hold a space or a delimiter, so each is read cut at its
first delimiter and also with the rest of its text up to where the next path
starts, and the registry decides where it ends: a record whose path the text
starts with, followed by a delimiter or `/`, is read (`/srv/EEG
Exports/rec.edf --epochs 3`). A stage may run in a folder the scan does not
know (a cookbook trainer runs in its own), so a relative path of two or more
components is also judged by the records that hold it as whole components
wherever they are (`site/ward` reads `/srv/site/ward/rec.edf`; an open run
that names `data/train` relative to its own folder is withheld while a
restricted record lies under some `…/data/train/`: name it absolutely). A
read named twice counts once against the scan's bound. A launch also judges
what each registry handle (`dataset://`, `model://`, `model-path://`)
resolves to in its tenant; one that resolves to nothing is unknown, so
restricted.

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

Every path that mints a job (a recipe, plan or GUI plan launch, an
experiment trial, a smoke run, `hpo`, `k8s`) judges its custody
(`export::LaunchCustody`, which only judging builds) and writes it with its
tenant and everything it judged (`jobs::write_launch_markers`) before the
run ledger records its start; a test lists every minting path, and a launch
of each (recipe, `hpo`, `k8s` against a fake kubectl) is driven. The
boundary over this host's stores judges the tenant and every argument the
launch gives a stage, as it judges a run's reads (a marker, a path, a hash,
a job, a registry handle): the recipe args, each compiled node's and each
map template's, the marker's resolved and source args and what each handle
resolved to, an HPO search space, a cluster launch's file. The job
directory records `custody` beside `tenant`, and the judged arguments in
`launch-args.json`, which an export reads as the run's (J2, J4), with the
custody itself (J3). A Restricted launch attaches no remote stage-cache
tier. blut-notify (status lines), blut-track (the MLflow mirror) and
blut-metrics (the scrape) obey it as well as the tenant marker; they link
only blut-types, so the marker is the verdict they read. Exports judge again
at read time.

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
  directory, a job held on a withheld job, a restricted path, with a space and
  delimiters in it, inside an argument or a key, launched relative to the
  CLI's folder, the record or a folder holding it; and, downstream of each hash withheld by name only, an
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
  such call is listed in `EGRESS` as owed.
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
- Unregistered clinical files, a bare name relative to a folder the scan
  does not know (a launch folder that was not recorded, a cookbook stage's
  own folder), a relative path with spaces inside a longer argument,
  free-form trainer output in status lines, and timing side channels are
  not judged.
