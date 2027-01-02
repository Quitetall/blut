// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The surface registry (docs/EXPORT_BOUNDARY.md §8): every CLI command,
//! every web route and every off-box primitive, each classified. A test
//! holds each table to the code in both directions (a new command, route or
//! primitive fails until it is classified; an entry that names nothing
//! fails too), and every [`ExportSurface`] has a driver in the export
//! matrix (`crates/blut-web/tests/export_matrix.rs`), which matches the enum
//! without a wildcard, so a new surface does not compile until it is tested.
//!
//! Not a public API: hidden from the docs and from the semver gate.

/// A view that leaves the machine. Each passes
/// [`super::ExportBoundary`] and is driven by the export matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportSurface {
    CliLineageGraph,
    CliLineageCard,
    CliLineageTrace,
    CliCatalogSearchCloud,
    CliExpCard,
    WebLineageGraph,
    WebLineageCard,
    WebLineageDiff,
    WebModelPointer,
    WebExp,
    WebJobs,
    WebJobStatus,
    WebJobEvents,
    WebQueue,
    WebCancel,
    WebRun,
    WebCost,
    WebPlanRun,
    WebHostPresence,
    WebHostOutside,
}

/// Every [`ExportSurface`], once.
pub const EXPORT_SURFACES: &[ExportSurface] = &[
    ExportSurface::CliLineageGraph,
    ExportSurface::CliLineageCard,
    ExportSurface::CliLineageTrace,
    ExportSurface::CliCatalogSearchCloud,
    ExportSurface::CliExpCard,
    ExportSurface::WebLineageGraph,
    ExportSurface::WebLineageCard,
    ExportSurface::WebLineageDiff,
    ExportSurface::WebModelPointer,
    ExportSurface::WebExp,
    ExportSurface::WebJobs,
    ExportSurface::WebJobStatus,
    ExportSurface::WebJobEvents,
    ExportSurface::WebQueue,
    ExportSurface::WebCancel,
    ExportSurface::WebRun,
    ExportSurface::WebCost,
    ExportSurface::WebPlanRun,
    ExportSurface::WebHostPresence,
    ExportSurface::WebHostOutside,
];

/// How a command, route or primitive is classified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// It leaves the machine: it passes the boundary and the matrix drives it.
    Export(ExportSurface),
    /// A local view for the box owner, trusted with every tenant (why).
    Local(&'static str),
    /// It reads no tenant data (why). A web route so classified is held to
    /// it: the export matrix requires that its handler, and the whole of a
    /// module every route of which is so classified, reaches no store.
    NoTenantData(&'static str),
    /// The GUI's workspace files (O9): no store, held to that as
    /// [`NoTenantData`](Class::NoTenantData) is (why). Served on a loopback
    /// bind; with `--allow-remote-gui`, each answer is judged by the launch
    /// judge over the file, its name and content, the workspace as base,
    /// and refused unless Open (docs/EXPORT_BOUNDARY.md §8).
    Workspace(&'static str),
    /// Bytes leave the box by dispatch, not by a view: gated by the job's
    /// effective custody (docs/EXPORT_BOUNDARY.md §10), not by this
    /// predicate (what gates it).
    Custody(&'static str),
}

use Class::{Custody, Export, Local, NoTenantData, Workspace};
use ExportSurface as S;

const LOCAL: Class = Local("a local view of this box, for its owner");
const WRITE: Class = Local("a local write or control verb; prints only what it was given");
const DISPATCH: Class =
    Custody("dispatch: bytes leave by the job's effective custody (EGRESS), not by a view");
/// `p2p node --dispatch-stage` has no job: it judges its `--input` file.
const P2P_NODE: Class = Custody(
    "dispatch: `--dispatch-stage` has no job; it judges its --input file by this host's stores, \
     sends it only when Open, and asks again before the publish and before the task is sent \
     (§4.2)",
);
const ENGINE: Class = NoTenantData("engine, host or cookbook state; no tenant data");
const EXPORT_NAMES: Class = Local(
    "which of the names it was given an export may show, for the box owner and the track \
     sidecar; names nothing withheld",
);

/// Every leaf command of `blut`, by the words after `blut`, plus the flags
/// that turn a local view into an export (`dataset catalog search --cloud`).
pub const CLI_COMMANDS: &[(&str, Class)] = &[
    ("run", WRITE),
    ("jobs", LOCAL),
    ("logs", LOCAL),
    ("cancel", WRITE),
    ("pause", WRITE),
    ("resume", WRITE),
    ("status", LOCAL),
    ("tui", LOCAL),
    ("recipe list", ENGINE),
    ("recipe show", ENGINE),
    ("recipe declare", WRITE),
    ("recipe run", WRITE),
    ("recipe partition define", WRITE),
    ("recipe partition list", LOCAL),
    ("recipe partition status", LOCAL),
    ("recipe partition backfill", WRITE),
    ("plan resume", WRITE),
    ("plan inspect", LOCAL),
    ("plan check", ENGINE),
    ("plan run", WRITE),
    ("plan publish", WRITE),
    ("plan promote", WRITE),
    ("plan rollback", WRITE),
    ("plan history", LOCAL),
    ("exp ledger list", LOCAL),
    ("exp ledger show", LOCAL),
    ("exp ledger mark-canonical", WRITE),
    ("exp ledger gc", WRITE),
    ("exp ledger compare", LOCAL),
    ("exp ledger verify", LOCAL),
    ("exp init", WRITE),
    ("exp arm new", WRITE),
    ("exp arm list", LOCAL),
    ("exp arm show", LOCAL),
    ("exp arm diff", LOCAL),
    ("exp arm check", LOCAL),
    ("exp arm kill", WRITE),
    ("exp arm park", WRITE),
    ("exp arm revive", WRITE),
    ("exp arm rebase", WRITE),
    ("exp arm sweep", WRITE),
    ("exp arm import", WRITE),
    ("exp submit", WRITE),
    ("exp approve", WRITE),
    ("exp cancel", WRITE),
    ("exp pause", WRITE),
    ("exp unpause", WRITE),
    ("exp resume", WRITE),
    ("exp trial plan", LOCAL),
    ("exp trial run", WRITE),
    ("exp champion set", WRITE),
    ("exp champion rescore", WRITE),
    ("exp champion replicate", WRITE),
    ("exp champion show", LOCAL),
    ("exp use", LOCAL),
    ("exp promote", WRITE),
    ("exp reject", WRITE),
    ("exp rollback", WRITE),
    ("exp reconcile", WRITE),
    ("exp card", Export(S::CliExpCard)),
    ("exp verdict", WRITE),
    ("exp score", WRITE),
    ("exp board", LOCAL),
    ("exp list", LOCAL),
    ("exp curves", LOCAL),
    ("exp link", DISPATCH),
    ("exp watch", LOCAL),
    ("exp try", WRITE),
    ("hpo run", WRITE),
    ("hpo show", LOCAL),
    ("hpo best", LOCAL),
    ("study run", WRITE),
    ("study report", LOCAL),
    ("cookbook add", WRITE),
    ("cookbook update", WRITE),
    ("cookbook remove", WRITE),
    ("cookbook list", ENGINE),
    ("cookbook show", ENGINE),
    ("cookbook check", ENGINE),
    ("cookbook run", WRITE),
    ("catalog export", ENGINE),
    ("catalog check", ENGINE),
    ("catalog errors", ENGINE),
    ("catalog connectors", ENGINE),
    ("compare", LOCAL),
    ("results", LOCAL),
    ("dag", LOCAL),
    ("lineage show", LOCAL),
    ("lineage trace", Export(S::CliLineageTrace)),
    ("lineage graph", Export(S::CliLineageGraph)),
    ("lineage card", Export(S::CliLineageCard)),
    ("lineage resolve", LOCAL),
    (
        "export why",
        Local("a job's, hash's or record's reason codes, for the box owner"),
    ),
    (
        "export audit",
        Local("everything the allowlist withholds, with reason codes, for the box owner"),
    ),
    ("export names", EXPORT_NAMES),
    ("export rejudge", WRITE),
    ("export attest", WRITE),
    ("export sweep", WRITE),
    ("export migrate", WRITE),
    ("export open-root add", WRITE),
    ("export open-root rm", WRITE),
    ("export open-root list", LOCAL),
    ("lineage reindex", WRITE),
    ("lineage freshness", LOCAL),
    ("model register", WRITE),
    ("model promote", WRITE),
    ("model rollback", WRITE),
    ("model resolve", LOCAL),
    ("model history", LOCAL),
    ("model list", LOCAL),
    ("model show", LOCAL),
    ("artifact ls", LOCAL),
    ("artifact inspect", LOCAL),
    ("dataset ingest list", LOCAL),
    ("dataset ingest add", WRITE),
    ("dataset ingest rm", WRITE),
    ("dataset ingest show", LOCAL),
    ("dataset pin", WRITE),
    ("dataset resolve", LOCAL),
    ("dataset catalog rebuild", LOCAL),
    ("dataset catalog search", LOCAL),
    (
        "dataset catalog search --cloud",
        Export(S::CliCatalogSearchCloud),
    ),
    ("dataset catalog show", LOCAL),
    ("dataset catalog tag", WRITE),
    ("dataset licences", LOCAL),
    ("queue status", LOCAL),
    ("queue view", LOCAL),
    ("queue estimate", LOCAL),
    ("queue history", LOCAL),
    ("queue pools", LOCAL),
    ("queue gc", WRITE),
    ("queue rules", ENGINE),
    ("queue hosts", LOCAL),
    ("queue recover", WRITE),
    ("queue install-recovery", WRITE),
    ("queue footprint list", LOCAL),
    ("queue footprint forget", WRITE),
    ("queue tick", WRITE),
    ("queue install-tick", WRITE),
    ("queue simulate", LOCAL),
    ("queue trace export", LOCAL),
    ("queue prune-jobs", WRITE),
    ("queue outside wait", WRITE),
    ("queue outside run", WRITE),
    ("queue outside end", WRITE),
    (
        "queue outside list",
        Local("the slot wrappers' outside jobs on this box: command lines and folders, local only"),
    ),
    ("node show", ENGINE),
    ("node calibrate", WRITE),
    ("node-exec", DISPATCH),
    ("cluster join", DISPATCH),
    ("cluster leave", DISPATCH),
    ("cluster status", LOCAL),
    ("host show", ENGINE),
    ("host setup", WRITE),
    ("host presence show", ENGINE),
    ("host presence set", WRITE),
    ("host presence clear", WRITE),
    ("host presence mode", WRITE),
    ("p2p keys generate", WRITE),
    ("p2p keys show", ENGINE),
    ("p2p keys rotate", WRITE),
    ("p2p serve", DISPATCH),
    ("p2p connect", DISPATCH),
    ("p2p node", P2P_NODE),
    ("p2p peers list", ENGINE),
    ("p2p peers trust", WRITE),
    ("p2p peers remove", WRITE),
    ("p2p peers rotate", WRITE),
    ("cloud smoke", DISPATCH),
    ("cloud worker", DISPATCH),
    ("cloud queue", DISPATCH),
    ("schedule list", LOCAL),
    ("schedule install", WRITE),
    ("schedule uninstall", WRITE),
    ("schedule policy show", LOCAL),
    ("schedule policy enable", WRITE),
    ("schedule policy disable", WRITE),
    ("schedule sensor list", LOCAL),
    ("schedule sensor eval", LOCAL),
    ("schedule sla check", LOCAL),
    ("schedule daemon", DISPATCH),
    ("doctor", ENGINE),
    ("config path", ENGINE),
    ("config show", ENGINE),
    ("completions", ENGINE),
    ("man", ENGINE),
    ("init", WRITE),
    ("update", ENGINE),
    ("cache show", LOCAL),
    ("cache prune", WRITE),
    ("cache stats", LOCAL),
];

/// Every `blut export` command, the owner's tools for the allowlist
/// (docs/EXPORT_BOUNDARY.md §5.5, §12), classified ahead of the commands:
/// [`CLI_COMMANDS`] takes each in once it exists, since its stale check
/// refuses a command that does not. All are local; none is a web route.
pub const EXPORT_COMMANDS: &[(&str, Class)] = &[
    (
        "export why",
        Local("a job's, hash's or record's reason codes, for the box owner"),
    ),
    (
        "export audit",
        Local("everything the allowlist withholds, with reason codes, for the box owner"),
    ),
    ("export names", EXPORT_NAMES),
    ("export rejudge", WRITE),
    ("export attest", WRITE),
    ("export sweep", WRITE),
    ("export migrate", WRITE),
    ("export open-root add", WRITE),
    ("export open-root rm", WRITE),
    ("export open-root list", LOCAL),
];

/// Every route of the web sidecar (`crates/blut-web/src`), by its path.
pub const WEB_ROUTES: &[(&str, Class)] = &[
    ("/api/jobs", Export(S::WebJobs)),
    ("/api/jobs/{id}/status", Export(S::WebJobStatus)),
    ("/api/jobs/{id}/events", Export(S::WebJobEvents)),
    ("/api/jobs/{id}/cancel", Export(S::WebCancel)),
    (
        "/api/events/{trigger}",
        NoTenantData("webhook ingress: spools a signed event, names no tenant data"),
    ),
    (
        "/events/{trigger}",
        NoTenantData("webhook ingress: spools a signed event, names no tenant data"),
    ),
    ("/api/cost", Export(S::WebCost)),
    ("/api/lineage/graph/{hash}", Export(S::WebLineageGraph)),
    ("/api/lineage/card/{hash}", Export(S::WebLineageCard)),
    ("/api/lineage/diff/{a}/{b}", Export(S::WebLineageDiff)),
    ("/api/models/{name}/{alias}", Export(S::WebModelPointer)),
    ("/api/queue", Export(S::WebQueue)),
    ("/api/exp", Export(S::WebExp)),
    ("/api/exp/{exp}", Export(S::WebExp)),
    ("/api/exp/{exp}/runs", Export(S::WebExp)),
    ("/api/exp/{exp}/arms/{arm}/curves", Export(S::WebExp)),
    ("/api/exp/{exp}/arms/{arm}/scorecard", Export(S::WebExp)),
    ("/api/exp/{exp}/verdicts", Export(S::WebExp)),
    ("/healthz", NoTenantData("liveness")),
    ("/", NoTenantData("the static dashboard shell")),
    (
        "/queue",
        NoTenantData("a static page; its data is /api/queue"),
    ),
    ("/exp", NoTenantData("a static page; its data is /api/exp")),
    ("/plan", NoTenantData("the static plan editor page")),
    ("/{*path}", NoTenantData("embedded static assets")),
    (
        "/api/gui/session",
        NoTenantData("the GUI's per-launch session token"),
    ),
    (
        "/api/plan/files",
        Workspace("the editor workspace's plan files; gui/editor reads no store"),
    ),
    (
        "/api/plan/file",
        Workspace("the editor workspace's plan files; gui/editor reads no store"),
    ),
    (
        "/api/plan/apply",
        Workspace("edits the buffer it is sent; gui/editor reads no store"),
    ),
    (
        "/api/plan/check",
        Workspace("relays `plan check` (ENGINE) on the buffer it is sent"),
    ),
    (
        "/api/plan/catalog",
        Workspace("relays `catalog export` (ENGINE): the stage catalog"),
    ),
    (
        "/api/plan/star",
        Workspace("evaluates a workspace `.star` file out of process; reads no store"),
    ),
    ("/api/plan/run", Export(S::WebPlanRun)),
    ("/api/plan/runs/{launch}", Export(S::WebPlanRun)),
    (
        "/api/comfy/import",
        Workspace(
            "answers the workspace workflow file it is named, converted; gui/comfy reads no store",
        ),
    ),
    (
        "/api/comfy/export",
        NoTenantData("converts the PlanSpec it is sent; gui/comfy reads no store and no file"),
    ),
    (
        "/host",
        NoTenantData("a static page; its data is /api/host/presence"),
    ),
    (
        "/api/host/session",
        NoTenantData("who the Computer page's token is; reads no store"),
    ),
    // A GPU job names a job: the view is an export, and a change (POST) is
    // classified with it. To the launch token on a server no other machine
    // can reach (a loopback bind without --allow-remote-gui) both are a
    // local view instead, as O9 makes the workspace routes (O18,
    // EXPORT_BOUNDARY §11).
    ("/api/host/presence", Export(S::WebHostPresence)),
    // The slot wrappers' outside jobs (command lines, folders): to the
    // launch token on a server no other machine can reach, a local view
    // (O18, EXPORT_BOUNDARY §11); to anyone else a fixed refusal, with
    // nothing read. They have no typed form: nothing of them leaves.
    ("/api/host/outside", Export(S::WebHostOutside)),
    (
        "/api/host/{*rest}",
        NoTenantData("the Computer page's controls are off"),
    ),
    ("/api/gui/{*rest}", NoTenantData("the GUI is off")),
    ("/api/plan/{*rest}", NoTenantData("the GUI is off")),
    ("/api/comfy/{*rest}", NoTenantData("the GUI is off")),
];

/// Every route of a sidecar other than the web sidecar (`crates/<crate>/src`),
/// by its crate directory and path.
pub const SIDECAR_ROUTES: &[(&str, &str, Class)] = &[
    (
        "crates/blut-metrics",
        "/metrics",
        Custody(
            "OpenMetrics of the status files the operator names: only a job \
             JobCustody::of_record admits is scraped, labelled by job, stage Label and metric \
             Name (§8, §9)",
        ),
    ),
    ("crates/blut-metrics", "/healthz", NoTenantData("liveness")),
];

/// Every program the engine and the sidecars run by a literal name
/// (`Command::new("…")`). A program classified `Custody` sends work or
/// identifiers off the box, and each call of it is an [`EGRESS`] entry.
pub const PROGRAMS: &[(&str, Class)] = &[
    (
        "sbatch",
        Custody(
            "slurm submits the job to a cluster, refused before minting unless its custody is \
             Open",
        ),
    ),
    (
        "kubectl",
        Custody(
            "k8s applies the job to a cluster, refused before minting unless its custody is Open",
        ),
    ),
    (
        "ray",
        Custody(
            "ray submits the job to a cluster, refused before minting unless its custody is \
             Open",
        ),
    ),
    (
        "squeue",
        Custody("slurm control: names a job already dispatched to the cluster"),
    ),
    (
        "scancel",
        Custody("slurm control: names a job already dispatched to the cluster"),
    ),
    (
        "scontrol",
        Custody("slurm control: names a job already dispatched to the cluster"),
    ),
    (
        "sacct",
        Custody("slurm control: names a job already dispatched to the cluster"),
    ),
    ("systemctl", Local("this host's service manager")),
    ("systemd-run", Local("this host's service manager")),
    ("systemd-analyze", Local("this host's service manager")),
    ("git", Local("the local repository")),
    (
        "tar",
        Local("unpacks a tree this host received into its own directory"),
    ),
    ("nvidia-smi", Local("this host's GPUs")),
    ("rocm-smi", Local("this host's GPUs")),
    ("df", Local("this host's disks")),
    (
        "xdg-open",
        Local("`blut-web open`: this box's own blut-web page, in this desktop's browser"),
    ),
];

/// Every off-box primitive, by the file that calls it and the call, and
/// what gates it. Held to the source by a scan for the primitives: a new
/// call site fails until it is listed. A dispatch obeys the job's effective
/// custody (docs/EXPORT_BOUNDARY.md §10); an entry that says something is
/// owed names what is not yet gated.
pub const EGRESS: &[(&str, &str, Class)] = &[
    (
        "crates/blut-web/src/host/open.rs",
        "TcpStream::connect",
        Local(
            "`blut-web open` asks the loopback address it was given (refused unless loopback) \
             whether this box's own blut-web is up and takes its token; never another host",
        ),
    ),
    (
        "crates/blut-web/src/lib.rs",
        "Command::new(&state.cli)",
        Custody(
            "the exec bridge: a launch runs as `recipe run` or `plan run` with --require-open, \
             after the launch judge (§4.1); a cancel names only an admitted job; no CLI output \
             is relayed",
        ),
    ),
    (
        "src/cli/cloud.rs",
        "CloudSubmitter",
        Custody(
            "a cloud launch is refused before minting unless its custody is Open \
             (custody::gate::require_placeable), and each stage leaves only when the job's effective \
             custody allows it (NodeEnv::may_leave_box)",
        ),
    ),
    (
        "src/cloud/submitter.rs",
        "CloudSubmitter",
        Custody(
            "reached only through a stage the executor lets leave: the job's effective custody \
             allows it (NodeEnv::may_leave_box)",
        ),
    ),
    (
        "src/framework/cache.rs",
        ".put_if_absent(",
        Custody(
            "remote stage-cache write-through: attached only to an Open launch, under the key \
             prefix custody-v2/open/ (§10)",
        ),
    ),
    (
        "src/framework/store_backend.rs",
        ".put_if_absent(",
        Custody(
            "the object store the remote stage cache writes through, attached only to an Open \
             launch (§10)",
        ),
    ),
    (
        "src/p2p/peer_exec.rs",
        "send_blob(",
        Custody(
            "p2p dispatch: a stage leaves only when the job's effective custody allows it \
             (NodeEnv::may_leave_box) and it is not Remote{Restricted}",
        ),
    ),
    (
        "src/p2p/peer_exec.rs",
        "send_task(",
        Custody(
            "p2p dispatch: a stage leaves only when the job's effective custody allows it \
             (NodeEnv::may_leave_box) and it is not Remote{Restricted}",
        ),
    ),
    (
        "src/cli/recipe/launch.rs",
        "with_remote_tier(",
        Custody("attached only to an Open launch, under the key prefix custody-v2/open/ (§10)"),
    ),
    (
        "src/framework/store_backend.rs",
        "with_remote_tier(",
        NoTenantData("the store conformance probe writes its own synthetic bytes"),
    ),
    (
        "src/p2p/transport/client.rs",
        "Endpoint::client",
        Custody(
            "the p2p QUIC client; a stage reaches it only when the job's effective custody \
             allows it",
        ),
    ),
    (
        "src/config/k8s.rs",
        "Command::new(\"kubectl\")",
        Custody("a k8s launch is refused before minting unless its custody is Open (§4.1)"),
    ),
    (
        "src/connectors/mod.rs",
        "Command::new(&args.tool)",
        Custody(
            "connector_store's `put` runs only when the job's effective custody allows it \
             (StageContext::may_leave_box); connector_fetch's `get` sends the URI its args name, \
             a read judged at launch (§3.3)",
        ),
    ),
    (
        "src/config/launcher/slurm.rs",
        "Command::new(\"sbatch\")",
        Custody(
            "reached only by a launch whose custody is Open (custody::gate::require_placeable, refused \
             before minting) and a stage the executor lets leave",
        ),
    ),
    (
        "src/config/launcher/slurm.rs",
        "Command::new(\"squeue\")",
        Custody("slurm control of a job already dispatched"),
    ),
    (
        "src/config/launcher/slurm.rs",
        "Command::new(\"scancel\")",
        Custody("slurm control of a job already dispatched"),
    ),
    (
        "src/config/launcher/slurm.rs",
        "Command::new(\"scontrol\")",
        Custody("slurm control of a job already dispatched"),
    ),
    (
        "src/config/launcher/slurm.rs",
        "Command::new(\"sacct\")",
        Custody("slurm control of a job already dispatched"),
    ),
    (
        "src/config/launcher/ray.rs",
        "Command::new(\"ray\")",
        Custody(
            "reached only by a launch whose custody is Open (custody::gate::require_placeable, refused \
             before minting) and a stage the executor lets leave",
        ),
    ),
    (
        "crates/blut-notify/src/lib.rs",
        "deliver(",
        Custody(
            "notify sinks: a job's lines leave only for a SidecarJob of an Open, validated v2 \
             record (JobCustody::of_record), as ExportLine (§9)",
        ),
    ),
    (
        "crates/blut-notify/src/main.rs",
        "deliver(",
        Custody("`blut-notify test`: a fixed test envelope of the default tenant"),
    ),
    (
        "crates/blut-notify/src/tailer.rs",
        "deliver(",
        Custody(
            "status lines as ExportLine of a job JobCustody::of_record admits (a v2 record, \
             Open, its tenant the marker's, validated by the sweep; §9); SLA breaches by \
             sla::judge_breaches, then of_record; experiment-ledger lines by their tenant, the \
             event kind and the arm Name, a trial's job only as a SidecarJob",
        ),
    ),
    (
        "crates/blut-notify/src/sinks.rs",
        "reqwest::",
        Custody("the Slack and ntfy posts, reached only through `deliver`"),
    ),
    (
        "crates/blut-track/src/tail.rs",
        "deliver(",
        Custody(
            "MLflow mirror: a job JobCustody::of_record admits, whose tenants agree; parameters \
             by the Name grammar, metrics as a Name and a number (§8)",
        ),
    ),
    (
        "crates/blut-track/src/sinks/mlflow.rs",
        "reqwest::",
        Custody("the MLflow REST client, reached only through `deliver`"),
    ),
    (
        "crates/blut-gha/src/github.rs",
        "reqwest::",
        Custody(
            "the GitHub Actions runner: workflow code runs as this user (residual risk, needs OS \
             isolation)",
        ),
    ),
    (
        "src/broker/probe.rs",
        "Command::new(&program)",
        Local("a host probe's reading program on this host"),
    ),
    (
        "src/broker/rules/command.rs",
        "Command::new(program)",
        Local("a resource rule's reading command on this host"),
    ),
    (
        "src/cli/doctor.rs",
        "Command::new(program)",
        Local("`blut doctor` asks a local tool its version"),
    ),
    (
        "src/cli/external.rs",
        "Command::new(program)",
        Local(
            "a sidecar binary on this host (`blut <cmd>` runs `blut-<cmd>`); each sidecar's own egress is listed here",
        ),
    ),
    (
        "src/cli/recipe/compile.rs",
        "Command::new(&bin)",
        Local("blut-dsl compiling a Starlark recipe on this host"),
    ),
    (
        "src/cli/stale.rs",
        "Command::new(&cmd[0])",
        Local("the rebuild of a stale binary on this host"),
    ),
    (
        "src/cli/stale.rs",
        "Command::new(&exe)",
        Local("this binary, run again after its rebuild"),
    ),
    (
        "src/commands/cache.rs",
        "Command::new(&program)",
        Local("a cache probe command on this host"),
    ),
    (
        "src/containment/bare.rs",
        "Command::new(program)",
        Local("a stage's own process on this host"),
    ),
    (
        "src/containment/cgroup2.rs",
        "Command::new(program)",
        Local("a stage's own process on this host, in its cgroup"),
    ),
    (
        "src/containment/contained.rs",
        "Command::new(std_stop.get_program())",
        Local("the stop command of a contained process on this host"),
    ),
    (
        "src/containment/rlimit.rs",
        "Command::new(program)",
        Local("a stage's own process on this host, under rlimits"),
    ),
    (
        "src/containment/windows.rs",
        "Command::new(program)",
        Local("a stage's own process on this host, in its job object"),
    ),
    (
        "src/exp/preflight/checks.rs",
        "Command::new(python)",
        Local("a preflight asks the stage's interpreter on this host"),
    ),
    (
        "src/exp/unit.rs",
        "Command::new(&program)",
        Local("systemd-run starting an experiment unit on this host"),
    ),
    (
        "src/exp/unit.rs",
        "Command::new(program)",
        Local("systemd-run asked its version"),
    ),
    (
        "src/framework/gpu_sampler.rs",
        "Command::new(program)",
        Local("this host's GPU tools"),
    ),
    (
        "src/host_setup/apply.rs",
        "Command::new(systemctl)",
        Local("this host's service manager"),
    ),
    (
        "src/jobs/systemd.rs",
        "Command::new(program)",
        Local("this host's service manager"),
    ),
    (
        "src/model_registry/governance.rs",
        "Command::new(&gate.program)",
        Local("a promotion gate's command on this host"),
    ),
    (
        "src/python_kill.rs",
        "Command::new(program)",
        Local("a bounded local helper (its output capped)"),
    ),
    (
        "src/sensord.rs",
        "Command::new(cli)",
        Local(
            "this binary, launching as `recipe run` or `plan run`, which judge the launch (§4.1)",
        ),
    ),
    (
        "src/snapshot/env.rs",
        "Command::new(python)",
        Local("the stage's interpreter, probing its environment on this host"),
    ),
    (
        "src/snapshot/script.rs",
        "Command::new(python)",
        Local("the stage's interpreter, reading a script on this host"),
    ),
    (
        "crates/blut-gha/src/main.rs",
        "Command::new(program)",
        Local("a workflow step on this host, as this user (the runner's residual risk, github.rs)"),
    ),
    (
        "crates/blut-gha/src/runner.rs",
        "Command::new(&run_sh)",
        Local(
            "a workflow's run script on this host, as this user (the runner's residual risk, github.rs)",
        ),
    ),
    (
        "crates/blut-metrics/src/lib.rs",
        "Command::new(cli)",
        Local("this host's CLI, running the custody sweep"),
    ),
    (
        "crates/blut-notify/src/lib.rs",
        "Command::new(cli)",
        Local("this host's CLI, running the custody sweep"),
    ),
    (
        "crates/blut-track/src/sinks/mod.rs",
        "Command::new(cli)",
        Local("this host's CLI, running the custody sweep"),
    ),
    (
        "crates/blut-track/src/tail.rs",
        "Command::new(blut)",
        Local("this host's CLI, recording a run's link (`blut exp link`)"),
    ),
    (
        "crates/blut-tui/src/lib.rs",
        "Command::new(exe)",
        Local("this binary, running a recipe the cockpit starts, which judges the launch (§4.1)"),
    ),
    (
        "crates/blut-tui/src/gpu.rs",
        "Command::new(program)",
        Local(
            "this host's CLI, reading and changing the GPU handoff (`host presence show|set|clear`) \
             for the cockpit on this box",
        ),
    ),
    (
        "crates/blut-tray/src/cli.rs",
        "Command::new(&self.program)",
        Local(
            "this host's CLI, reading and changing the GPU handoff (`host presence show|set|clear`) \
             for the tray on this desktop",
        ),
    ),
    (
        "crates/blut-tray/src/launch.rs",
        "Command::new(program)",
        Local(
            "the tray's \"Open BLUT\": `blut-web open`, or `blut tui` in a terminal, on this box",
        ),
    ),
    (
        "crates/blut-web/src/host/open.rs",
        "Command::new(exe)",
        Local("`blut-web open` starting this binary as `blut-web --computer` on loopback"),
    ),
    (
        "crates/blut-web/src/host/mod.rs",
        "Command::new(&self.app.cli)",
        Local(
            "the Computer page's own CLI (`host presence show|set|clear`, a fixed argv); its answer \
             leaves only as the typed view of `/api/host/presence` (WebHostPresence)",
        ),
    ),
    (
        "crates/blut-web/src/program.rs",
        "Command::new(program)",
        Local(
            "the GUI's programs on this host (the CLI, blut-dsl), in the environment of docs/GUI.md §2",
        ),
    ),
    (
        "src/config/launcher.rs",
        "Command::new(&w.program)",
        Custody(
            "a launcher's wrapped command: systemd-run here, or sbatch or ray, reached only by a launch whose custody is Open (custody::gate::require_placeable, refused before minting)",
        ),
    ),
    (
        "src/config/k8s_cluster.rs",
        "Command::new(&self.bin)",
        Custody(
            "kubectl for `--launcher k8s`: a submission is refused before minting unless its custody is Open (custody::gate::require_placeable); status and cancel name a job already submitted",
        ),
    ),
    (
        "src/ssh/transport.rs",
        "Command::new(&self.program)",
        Custody(
            "ssh to the host a node is placed on: a node leaves only when the job's effective custody allows it (NodeEnv::may_leave_box)",
        ),
    ),
    (
        "src/framework/object_store.rs",
        "object_store::aws::",
        Custody(
            "the S3 store of a cloud queue or a remote cache tier (feature s3), reached only through the cloud submitter and a remote tier attached to an Open launch (§10)",
        ),
    ),
    (
        "src/p2p/transport/server.rs",
        "Endpoint::server",
        Custody(
            "the p2p QUIC listener: it answers only peers the trust registry admits, with what their own tasks produced",
        ),
    ),
    (
        "crates/blut-notify/src/lib.rs",
        "Command::new(&self.program)",
        Custody(
            "the exec sink: its program gets an envelope only through `deliver`, under the boundary the sink declares",
        ),
    ),
    (
        "crates/blut-notify/src/sinks.rs",
        "lettre::",
        Custody("the SMTP sink, reached only through `deliver`"),
    ),
    (
        "crates/blut-track/src/sinks/bridge.rs",
        "Command::new(&self.spec.python)",
        Custody(
            "the W&B and Trackio bridge, reached only through `deliver`: it gets what a tracker may hold (§8)",
        ),
    ),
    (
        "crates/blut-store-s3/src/lib.rs",
        "object_store::aws::",
        Custody(
            "the S3 store backend of the remote cache tier, attached only to an Open launch (§10)",
        ),
    ),
    (
        "crates/blut-web/src/gui/comfy/client.rs",
        "hyper_util::client::",
        Custody(
            "the ComfyUI client of `blut-web comfy run` and `object-info`; no web route calls it. `run` is the program of the `comfy.prompt` cookbook node, so inside a job it sends that job's prompt: to a server on another machine only when the engine set BLUT_MAY_LEAVE_BOX=1 on the node (commands::stage::ENV_MAY_LEAVE_BOX, from StageContext::may_leave_box), else only to a loopback address or `localhost` at its loopback addresses, refusing any other before a connection opens; from a shell, where it is unset, the same. `object-info` sends no job's data (docs/GUI.md §5)",
        ),
    ),
    (
        "crates/blut-operator/src/main.rs",
        "kube::",
        Custody(
            "the in-cluster operator: it turns the BlutPlan and BlutWorkerPool resources the cluster holds into Jobs and StatefulSets there, and reads no store of this host; a plan reaches the cluster only by a k8s launch whose custody is Open",
        ),
    ),
    (
        "crates/blut-operator/src/lib.rs",
        "kube::",
        Custody("the operator's controllers, over the cluster client main.rs makes"),
    ),
    (
        "crates/blut-operator/src/crds.rs",
        "kube::",
        Custody("the operator's resource types (`CustomResource`), which open nothing"),
    ),
    (
        "crates/blut-operator/src/reconcile.rs",
        "kube::",
        Custody("the operator's reconcilers, over the cluster client main.rs makes"),
    ),
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// [`EXPORT_COMMANDS`] is every `blut export` command the governing doc
    /// names, and no other, each once. None leaves the box: `why`, `audit`,
    /// `names` and `open-root list` are the owner's views, the rest local
    /// writes.
    /// A command that exists already is classified alike in
    /// [`CLI_COMMANDS`].
    #[test]
    fn export_commands_are_the_docs_and_stay_local() {
        let doc = include_str!("../../docs/EXPORT_BOUNDARY.md");
        let word = |text: &str| -> String {
            text.chars()
                .take_while(|c| c.is_ascii_lowercase() || matches!(c, '-' | '|'))
                .collect()
        };
        let mut named = BTreeSet::new();
        for (at, _) in doc.match_indices("blut export ") {
            let rest = &doc[at + "blut export ".len()..];
            let verbs = word(rest);
            for verb in verbs.split('|').filter(|verb| !verb.is_empty()) {
                if verb == "open-root" {
                    let after = rest[verbs.len()..].trim_start();
                    for sub in word(after).split('|') {
                        named.insert(format!("export open-root {sub}"));
                    }
                } else {
                    named.insert(format!("export {verb}"));
                }
            }
        }
        let table: BTreeSet<String> = EXPORT_COMMANDS
            .iter()
            .map(|(command, _)| command.to_string())
            .collect();
        assert_eq!(table.len(), EXPORT_COMMANDS.len(), "a command twice");
        assert_eq!(
            table, named,
            "the doc and EXPORT_COMMANDS name other commands"
        );
        let views = [
            "export why",
            "export audit",
            "export names",
            "export open-root list",
        ];
        for (command, class) in EXPORT_COMMANDS {
            let Local(why) = class else {
                panic!("{command} must be local: {class:?}");
            };
            assert_eq!(
                views.contains(command),
                !why.starts_with("a local write"),
                "{command}: {why}"
            );
            if let Some((_, cli)) = CLI_COMMANDS.iter().find(|(c, _)| c == command) {
                assert_eq!(cli, class, "{command}");
            }
        }
    }
}
