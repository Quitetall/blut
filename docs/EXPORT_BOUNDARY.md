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
a view still carries: a backstop, not the defence.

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
| What the run read | `run_reads` (pins, models, runs, paths, 64-hex leaves), scanned at ingest or from the job directory | J4, J5 |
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
  directory; an unscanned run with no directory is not clean;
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
  pin; otherwise it counts as empty.
- **D7** no export carries a count of what it withholds.
- **D8** the web card is the CLI's: one builder, licences included.
- **D9** a hash no authority knows is not withheld.

## Surfaces

`blut::export::surfaces` classifies every CLI command (`CLI_COMMANDS`), every
web route (`WEB_ROUTES`) and every off-box primitive (`EGRESS`) as an export
(`Class::Export(surface)`), a local view, a surface with no tenant data, or a
dispatch gated by custody. Tests hold each table to the code in both
directions, and the export matrix drives every `ExportSurface`:

- `src/cli/export_surface_tests.rs` walks the whole command tree;
- `crates/blut-web/tests/export_matrix.rs` scans the web sources for
  `.route("…")`, scans the engine and the sidecars for off-box calls, and
  scans export code for calls that bypass the boundary;
- the matrix runs every surface against every leak shape (a restricted
  producer, a second producer, an edge-only producer, produced bytes the
  registry restricts, a registry pin, an unparseable tenant, a missing run,
  legacy capitals, ambiguous prefixes, an argument marker, a tainted reader,
  a restricted input, a missing marker, a marker the index contradicts, a
  model registry tenant, a missing registry) in two worlds that differ only
  in their restricted overlay, and requires no restricted identifier in
  either and byte-identical answers.

The local views (`lineage show`, `catalog show`, `model show`, the TUI, the
CLI experiment views, ...) are for the box owner, who is trusted with every
tenant; each names `Visibility::All` or no boundary, and no sidecar relays
its output.

## Not yet covered

- **Launch custody.** Dispatch off the box (cloud, p2p, ssh, k8s, slurm,
  ray, the remote stage cache, connectors) is gated by tenant and stage
  placement, not yet by a custody the boundary computes at launch; each such
  call is listed in `EGRESS` as owed. The web launch is checked by
  `ExportBoundary::launch_restricted`.
- **Sidecars that cannot link the engine** (notify, track, metrics, SLA)
  still judge by tenant labels.
- **Experiment views on the web** filter curves by job and redact
  identifiers; a trial row of a withheld job in an open experiment still
  shows its state.
- Unregistered clinical files read by a relative path, free-form trainer
  output in status lines, and timing side channels are not judged.
