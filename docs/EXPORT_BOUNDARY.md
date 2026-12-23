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
- a path inside a withheld record's directory that covers what lies inside
  it, and any other absolute path an export withholds (below), to the end
  of its argument: a file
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
  rendered prefix) after other hex (`00<prefix>`): a run that is a whole
  hash an authority holds is judged by itself, by indexed look-ups of it;
  any other run is judged against the hashes an authority knows whose first
  8 characters occur in it, the index's found through its indexes but an
  edge's input, found by one scan of the edges per run;
- a restricted tenant label with its domain (`clinical/icu`), also after an
  `@` (`alice@clinical/icu`).

A path is matched however it is written: percent-encoded (`EEG%20Exports`),
shell-escaped (`EEG\ Exports`), as a `file://` URL, with `//`, `/./` or
`/x/..` in it, read as the registry's lexical form reads it; what is
replaced is the text as written. The text as written is read too, so a
later `..` does not fold a withheld path or job id out of what is read
(`--data=<dir> && cd ../..`), and a withheld directory's path stays
withheld when the path written after it steps out of it (`<dir>/../x`). An object member whose key names something
withheld is dropped; JSON keeps its key order.

A path is withheld when it is a withheld record's path, lies inside a record
whose bytes are restricted data whole (the path rule below) or inside a
withheld record that covers what lies inside it, or lies in a withheld job's
directory. A directory withheld only for the restricted records it holds
covers nothing else inside it, unless a binding of its bytes is restricted:
an open file beside a clinical directory is shown whole, its holder's path
and name included where they are that path's own start or component (the
name standing anywhere else is replaced).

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
| Argument markers | `runs.args_json`, `args.json`, `recipe.json` args, `launch-args.json` | J2 |
| What the run read | `run_reads` (pins, models, runs, paths, 64-hex values, whole or inside a longer argument or a key), scanned at ingest by the current scan or from the job directory (`args.json`, `recipe.json`, `launch-args.json`); for a run indexed before the cutover whose directory is gone, its recorded arguments | J4, J5 |
| The launch folder | `<job>/provenance.json` `cwd` and `home`, recorded at launch | what a relative or `~/` path in the arguments names |
| Launch custody | `<job>/custody` and `<job>/launch-args.json`, written with `<job>/tenant` by every path that mints a job, from `LaunchCustody` | J3; the sidecars (notify, track, metrics), every dispatch off the box and the remote stage cache |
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

A registry record's bytes are **restricted data whole** when its metadata is
restricted (fail closed: metadata that cannot be read or classified counts),
when it lies inside a record whose bytes are, when it is a directory at such
a record's path (the same directory holds the same files), or when a record
whose bytes are has its SHA-256 (the same bytes under another name or path:
the registry takes them). Its bytes **hold restricted data** when they are
restricted data whole, when it lies around (holds inside it) a record whose
bytes hold restricted data, when it is a directory at such a record's path,
or when such a record has its SHA-256. A file at a clinical file's path is
another version of what is there: its own bytes, which a pin checks against
the live file. Only bytes that are restricted data whole make what lies
inside them restricted, so an open file beside a clinical directory, in an
open directory that holds both, stays open.

**The path rule**: reading a path reads restricted data when a record whose
bytes hold restricted data lies at or inside it, or one whose bytes are
restricted data whole lies around it.

- **Content restricted** when a registry record of its bytes holds
  restricted data; when an artifact directory of `H` reads restricted data
  by the path rule; or when `H` has producers and none of them is clean.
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
- **J5** no read is restricted data: a pin by its registry records only
  (D3: whether they hold restricted data), a model or 64-hex leaf by its
  content, a run by whether it is clean, a path by the path rule and by the
  job directories at, inside or around it: each must be a clean run's (the
  reader's own is judged by its other reads), and a path around the job
  directories (the directory that holds them, the data directory) reads
  every one of them, each judged apart from its own reads of them, which
  read the same directories; a path is judged as written and with the
  symlinks of its longest existing ancestor resolved, and, when it runs on
  into the rest of its argument, by each prefix that ends before a
  delimiter; a relative path of two or more components also by the records
  that hold it as whole components wherever they are, by the path rule (it
  names such a record, or a folder one lies in, whose bytes hold restricted
  data, or lies inside one whose bytes are restricted data whole);
- **J6** no edge input it recorded is restricted content (D1).

A **dataset record** may be named when its bytes hold no restricted data
(above: an open directory that holds a clinical record is clinical data, and
so is an open record inside a clinical directory, a directory at its path
and the same bytes under another name; a record the registry does not hold
is judged by its path alike), no binding of its bytes is restricted, every
artifact holding its bytes may be named, and no job directory at, inside or
around its path is that of a run that is not clean (as J5 judges a read). A
**model** may be named in tenant `t` when `t` may, the model registry holds
it under exactly `t`, and its hash may be named. An **experiment** or a bare
**tenant** label follows the tenant rule.

Within an experiment the boundary allows, its export (`exp::view::*_export`,
the web's experiment routes) leaves out, before any row, state, count or
sum is drawn, a **trial** any of whose jobs it withholds (one revision's
trial, judged by its own jobs; with its refusals and the scorecards of what
its jobs trained: no row, no part of its arm's state, the budget or the
count of live trials), a **scorecard** whose checkpoint, eval job or (for a
trial's checkpoint) training run it withholds (a trial it scored still
reads as scored, naming no scorecard or score; a scorecard diff shows no
value or row of that side, names a withheld champion for the redaction and
no withheld challenger), a **verdict** whose champion it withholds, that is
computed from a scorecard left out, or that names a seed of a trial left
out (its sentence is drawn from them; one that rejects an arm for a seed
that diverged lists no scorecard of it), and a **preflight** any of whose
jobs it withholds, with a refusal for a failed preflight that may be drawn
from it. Champion moves stay, their checkpoints redacted, naming no verdict
left out. The model card (`exp card`) keeps a verdict whose champion
alone it withholds (its id and decision, the champion `[withheld]`), and
leaves out, as the export does, a scorecard or verdict drawn from a job
it withholds.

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
(`export::LaunchCustody`, which only judging builds, by
`export::launch_custody`): the boundary over this host's stores judges the
tenant and every argument the launch gives a stage as it judges a run's
reads (a marker, a path, a hash, a job, a registry handle). A recipe launch
judges the recipe args, each compiled node's and each map template's, and
what its marker records (the resolved and source args, and what each handle
resolved to); an hpo study also every initial trial's args and its search
space; a k8s launch the recipe args or the file it submits (its text and
what it compiles to here); and a resume (`plan resume`) the plan it
resumes, every node's and map template's arguments included. Where the
stores cannot be read or judged (D6, an unmigrated index, no data
directory), the launch is Restricted, and a warning names why: such a run
gets no notification, mirror, scrape or remote cache, and no part of it is
placed off this machine, whatever it reads. Every path that mints a job
writes both job markers, `tenant` and `custody`, with the judged arguments
in `launch-args.json`, through one function (`jobs::write_launch_markers`)
before its run starts; an export reads `launch-args.json` as the run's
arguments (J2, J4), with the custody itself (J3). Tests list every minting
path, and a launch of each (recipe, `hpo`, `k8s` against a fake kubectl) is
driven. A resume runs under the stricter of what its job recorded and what
it judges now, and records it (`export::resume_custody`): a marker is only
ever made stricter (`jobs::record_custody_at`).

The custody gates what leaves by dispatch, by the one rule
`custody_allows_off_box(tenant, custody)`:

- a Restricted launch attaches no remote stage-cache tier;
- a launcher that runs the whole plan off the box (slurm, ray, k8s, cloud:
  `LaunchTarget::runs_plan_off_box`) refuses a Restricted launch before
  anything ran (`export::require_placeable`), at launch and again in the
  executor for every path into it;
- the executor carries it (`ExecCtx::with_custody`) and keeps every node of
  a Restricted launch on this machine: p2p and cloud placement, and SSH
  hosts (`NodeEnv::may_leave_box`). A host that runs another host's node
  (`blut node-exec`) refuses one whose custody is restricted, and records
  the submitting job's tenant and custody in the node's directory;
- `connector_store` refuses to `put` the bytes of a Restricted launch
  (`StageContext::may_leave_box`).

A run whose launcher gave no custody (a library caller of `execute_plan`)
has the boundary judge its plan's arguments, every node's included, the
first time a dispatch, a cluster launch target or a stage asks
(`LaunchCustody`); a request that runs here only reports what is known.

blut-notify (status lines and SLA breaches), blut-track (the MLflow mirror)
and blut-metrics (the scrape) read the job markers by one rule,
`blut_types::trust::JobCustody::of_markers`; they link only blut-types, so
the markers are the verdict they read. A missing custody marker, a marker
that cannot be read, an empty or non-canonical tenant and an unknown custody
word are Restricted; a job minted before `MARKER_CUTOVER` (the D5 cutover)
reads a missing tenant marker as `default`. A job launched before the
cutover recorded no custody, so it stays on the box until the engine judges
it as an export of its job (`ExportBoundary::record_legacy_custody`) and
writes its marker: `blut lineage reindex` judges every such job, and `plan
resume` the one it resumes. A job's lines still reach local sinks.
blut-track also requires the job's tenant marker to name the run ledger's
tenant.

An SLA breach names its job id and tenant, and notify may post it off the
box. `blut schedule sla check` evaluates the rules first and then judges
each job in breach, once, as an export of its job: a breach is Restricted
unless the boundary allows the job and its recorded custody may leave
(`sla::judge_breaches`), and when the stores cannot be judged every breach
is Restricted. No other run is judged, so a pass does not grow with the
history. Notify makes a breach stricter still by its job's markers, and
keeps one whose tenant is not canonical on the box. Exports judge again at
read time.

A launch from the web is refused (403, a text that names nothing) when the
boundary judges it to read restricted data: the exec bridge's `POST
/api/jobs` judges its arguments, and the GUI's `POST /api/plan/run` the
whole PlanSpec it would run, every node's and every expansion template's
args included (a file that is not JSON is refused). The GUI's run status
(`GET /api/plan/runs/{launch}`, and a dry run's answer) is an export: a
launch whose plan the boundary would refuse, or whose job it withholds,
reads as one that does not exist; the log's lines pass the scrub, and none
is shown before the CLI names its job unless it already exited.

The Computer page's view (`GET /api/host/presence`, docs/GUI.md §8) is an
export too: it serves `blut host presence show --json`, whose GPU jobs name
jobs. A job the boundary withholds is left out, uncounted, and the rest of
the view passes the boundary's redaction; when the stores refuse, the view
is refused whatever the CLI said. Its changes (`POST`) carry no tenant data
back; they are audited as `host_presence`.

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
  asks, holds every web route classified as reading no tenant data to code
  that reaches no store (its handler, or all of a module every route of
  which is so classified, and every function of the crate either calls or
  names, followed by its file's own functions, imports and paths; a name
  imported from a store counts as reaching it), and requires every route
  classified as an export to fail that check if classified otherwise,
  scans the engine and the sidecars for off-box
  calls (network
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
  directory, a job held on a withheld job, a restricted path, with a space
  and delimiters in it, inside an argument or a key, launched relative to
  the CLI's folder, the record or a folder holding it, an open record that
  holds a restricted one (and an open record inside a restricted one, a
  directory version of it, and a run that pins it), an open record of a
  restricted record's bytes and a run that read its path, runs that read the
  job directories and the data directory around a restricted run's; and,
  downstream of each hash withheld by name only, an open artifact whose
  graph crosses it) in two worlds that differ only in their restricted
  overlay, B always holding more of everything (a job, a record, a pin, a
  model, an experiment, a trial's curve). Every world has
  an open experiment whose champion is a hash the shape withholds and one of
  whose trials ran in a restricted job (in B, that job also measured the
  champion, which a verdict lists, a verdict rejects the arm for that
  trial's seed, and it ran a failed preflight a trial was refused for), and
  GUI launches whose job, plan
  (a marker or a restricted path in an expansion template) or not-yet-named
  job the boundary must keep out of their status. It requires no restricted
  identifier in either world, byte-identical answers, a refused launch
  where the launch reads restricted data, a refusal on every surface where
  the stores refuse, the open world shown, and no store changed by any
  export.

The local views (`lineage show`, `catalog show`, `model show`, the TUI, the
CLI experiment views, ...) are for the box owner, who is trusted with every
tenant; each names `Visibility::All` or no boundary, and no sidecar relays
its output. A local view that shows something an export computes (`model
show`'s card hash, `export::exported_card_hash`) leaves it out where the
boundary withholds it or refuses to judge it; it does not fail.

## Not yet covered

- **The custody marker is written at launch**, and made stricter only by a
  resume. The sidecars do not see a later judgement of the boundary, such as
  a registry record marked clinical after the launch of a job nothing
  resumes; exports and SLA breaches judge again when they are made.
- **A job launched before the marker cutover** stays on the box for the
  sidecars until `blut lineage reindex` (or a resume) judges it; nothing
  judges it unasked.
- **A file list an older scan recorded** stays unknown (D2) until `blut
  lineage reindex` records it again, and reindex walks only the job
  directories that exist. The list of an artifact whose producing job
  directory is gone (pruned under `--retain`), and that no later cache hit
  records again, stays unknown, so D2 withholds that open artifact while
  the registry withholds a record no known list accounts for (the usual
  state of a clinical install). Its files are still each held by it. The
  content store's manifests are not yet read to record such a list again.
- **The experiment-ledger notifier** (blut-notify) judges a line by its
  experiment's tenant; a champion hash in a line of an open experiment that
  the boundary withholds is not yet marked.
- **A launch refusal** (`POST /api/jobs`, `POST /api/plan/run`) tells the
  launcher that what it would run reads restricted data; that is its
  purpose, and its text names nothing.
- **The SSE stream** builds a boundary for each batch of new lines, on a
  blocking thread; it does not keep one across batches.
- Unregistered clinical files, a bare name relative to a folder the scan
  does not know (a launch folder that was not recorded, a cookbook stage's
  own folder), a relative path with spaces inside a longer argument,
  free-form trainer output in status lines, and timing side channels are
  not judged.
- **The backstop's reading of free text** ends a withheld path at the end of
  its argument as above: a file name that holds white space followed by a
  flag, a path or a URL (`Jane -i.edf`, `a /b.edf`), or a `'` inside a path
  a `'` opened, or a `"`, `|`, `<`, `>` or backtick, or a closing bracket
  it did not open, is cut there, and the rest of the name passes. A
  withheld file's path with more after it (`rec.edf.gz`, a sidecar
  `rec.edf.json`) is not that file's path, and passes unless it lies inside
  a withheld directory. A path the reading cut short runs on to the end of
  its argument, prose after it included (`failed reading [withheld]` for
  `failed reading <dir>/x.edf: permission denied`). A path spelled with `+`
  for a space (form encoding) or with HTML entities is not read as the
  path.
