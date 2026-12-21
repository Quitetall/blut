// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `blut` CLI — clap surface (`Cli` / `Command` + subcommand enums),
//! the `run()` dispatcher, and the small shared helpers (`json_out::emit`,
//! `truncate_for_col`, tracing/cancel setup). Subcommand implementations
//! live in the per-subsystem submodules declared at the bottom of this
//! file (recipe, hpo, lineage, runs, errors, partition, p2p, stale, gate).
//!
//! Training runs acquire the cross-process scheduler lock for their
//! duration; inference paths (lamu-mcp, lamu-api) refuse during that
//! window.

use std::path::PathBuf;
use std::time::Duration;

use crate::{
    jobs::{self, JobState},
    paths,
};
use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};

/// Top-level `about` line. The commands, grouped by task, are rendered by
/// [`discover::grouped_commands`] in place of clap's flat list. The console
/// lives in the `blut-tui` sidecar crate: a cookbook binary that links it
/// opens it on bare invocation; the bare engine reaches it via `blut tui`.
const CLI_ABOUT: &str =
    "Local-first job runner and ML experiment engine; any machine can join a cluster";

/// The top-level help layout: the grouped commands stand in for clap's flat
/// `Commands:` list (`{before-help}`), then every option, then the exit table.
const TOP_HELP_TEMPLATE: &str =
    "{about-with-newline}\n{usage-heading} {usage}\n\n{before-help}Options:\n{options}{after-help}";

#[derive(Parser, Debug)]
#[command(
    name = "blut",
    // Stamp the build-time commit into `--version` (e.g. `0.1.0+a1b2c3d4e5f6`,
    // or `…-dirty` for an uncommitted build) so the running binary's provenance
    // is visible at a glance; build.rs composes BLUT_VERSION. Complements the
    // runtime `warn_if_stale_binary` check.
    version = env!("BLUT_VERSION"),
    about = CLI_ABOUT,
    help_template = TOP_HELP_TEMPLATE,
    before_help = discover::grouped_commands(),
    after_help = top_after_help(),
)]
struct Cli {
    #[command(flatten)]
    shared: shared::SharedFlags,
    #[command(subcommand)]
    command: Option<Command>,
}

/// What `blut compare` lines up.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompareBy {
    /// Two job ids: arguments, outcomes, final metrics and GPU use.
    Job,
    /// One recipe: its two newest runs.
    Recipe,
    /// Two job ids: recorded inputs, config, arguments and gate outcomes.
    Lineage,
}

#[derive(Subcommand, Debug)]
enum Command {
    // ── Daily ──────────────────────────────────────────────────────────
    /// Run a command or a command DAG file as a queued job.
    Run(run_cmd::RunArgs),
    /// List jobs, running and finished.
    Jobs {
        /// Only this job (id or unique prefix).
        #[arg(long, value_name = "ID")]
        id: Option<String>,
        /// Print the jobs as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print a job's output, or follow it as it grows.
    ///
    /// Without `--stage`, prints the trainer's progress lines. With
    /// `--stage`, prints what that stage wrote to stdout and stderr.
    Logs {
        /// Job id (or unique prefix).
        id: String,
        /// How many lines to print from the end (of each stage log). 0 = all.
        #[arg(long, default_value_t = 0)]
        tail: usize,
        /// Print JSON lines: the progress stream, or one object per line of
        /// stage output.
        #[arg(long)]
        json: bool,
        /// Show this stage's stdout and stderr: its node index, stage name,
        /// label or node id.
        #[arg(long, value_name = "STAGE")]
        stage: Option<String>,
        /// Keep printing the stage logs as they grow, until the job ends.
        #[arg(long, short = 'f')]
        follow: bool,
    },
    /// Stop a running job: SIGTERM, then SIGKILL after a grace period.
    Cancel {
        /// Job id (or unique prefix).
        id: String,
        /// How long to wait after SIGTERM before sending SIGKILL.
        #[arg(long, default_value = "10s", value_parser = parse_duration)]
        grace: Duration,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Pause a job, or one node of it.
    Pause(pause::PauseArgs),
    /// Resume a paused job, or one node of it.
    Resume(pause::ResumeArgs),
    /// Show the queue, presence, this node, the cluster and running jobs.
    Status(status::StatusArgs),
    /// Open the terminal UI: jobs, logs, queue, experiments, node and runs.
    ///
    /// The terminal UI lives in the `blut-tui` program: a cookbook binary
    /// that links it opens it directly; otherwise `blut tui` runs `blut-tui`
    /// from PATH. Press ? in it for every key.
    Tui {
        /// Draw every view once off-screen and exit 0 if all of them render.
        #[arg(long, default_value_t = false)]
        check: bool,
    },

    // ── Work ───────────────────────────────────────────────────────────
    /// List, show, declare and run recipes.
    Recipe {
        #[command(subcommand)]
        cmd: RecipeCommand,
    },
    /// Check, run, publish and resume plans.
    Plan {
        #[command(subcommand)]
        cmd: PlanCommand,
    },
    /// Run champion/challenger experiments and keep the run ledger.
    #[command(name = "exp", visible_alias = "experiment")]
    Experiment {
        #[command(subcommand)]
        cmd: exp::ExpCommand,
    },
    /// Search a recipe's hyperparameters.
    Hpo {
        #[command(subcommand)]
        cmd: HpoCommand,
    },
    /// Search several objectives at once and report the Pareto front.
    Study {
        #[command(subcommand)]
        cmd: study::StudyCommand,
    },
    /// Install, list and update cookbooks from a manifest.
    Cookbook(cookbook::CookbookArgs),
    /// Show what the loaded cookbooks offer: stages, recipes, errors, connectors.
    Catalog {
        #[command(subcommand)]
        cmd: catalog_export::CatalogExportCommand,
    },

    // ── Results ────────────────────────────────────────────────────────
    /// Compare two runs: arguments, outcomes and final metrics.
    ///
    /// By job (the default), name two job ids. By recipe, name one recipe:
    /// its two newest runs are compared. By lineage, name two job ids: the
    /// difference of their recorded inputs, config, arguments and gate
    /// outcomes. To judge an experiment's arm against its champion, use
    /// `blut exp verdict`.
    Compare {
        /// Two job ids (prefixes work), or one recipe name with `--by recipe`.
        #[arg(value_name = "RUN", num_args = 1..=2, required = true)]
        runs: Vec<String>,
        /// What to compare.
        #[arg(long, value_enum, default_value_t = CompareBy::Job)]
        by: CompareBy,
        /// Tenant whose runs `--by recipe` reads.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Show identical arguments too (by default they are left out).
        #[arg(long)]
        all: bool,
        /// Print the comparison as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show one run's metrics, its failure, or its data-quality findings.
    ///
    /// By default, the best value and trajectory of one metric: `--metric`,
    /// or else the primary metric the recipe's cookbook declares. `--errors`
    /// shows why the run failed; `--checks` shows its data-quality breaches.
    Results {
        /// Job id (prefix ok).
        job: String,
        /// Print JSON.
        #[arg(long)]
        json: bool,
        /// The metric to report. Defaults to the recipe's primary metric.
        #[arg(long, conflicts_with_all = ["errors", "checks"])]
        metric: Option<String>,
        /// Treat the largest value as best (overrides the cookbook).
        #[arg(long, conflicts_with_all = ["minimize", "errors", "checks"])]
        maximize: bool,
        /// Treat the smallest value as best (overrides the cookbook).
        #[arg(long, conflicts_with_all = ["errors", "checks"])]
        minimize: bool,
        /// Show the run's failure: where it came from and which stage failed.
        #[arg(long, conflicts_with = "checks")]
        errors: bool,
        /// Show the data-quality breaches (blocked and advisory) of the run.
        #[arg(long)]
        checks: bool,
    },
    /// Show a job's graph: each node's state and its edges.
    Dag {
        /// Job id (defaults to the most recent job).
        job: Option<String>,
        /// Print the full graph snapshot as JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Trace where a run's outputs came from, and resolve run handles.
    Lineage {
        #[command(subcommand)]
        cmd: LineageCommand,
    },
    /// Name checkpoints and move their aliases, with an audit trail.
    Model {
        #[command(subcommand)]
        cmd: ModelCommand,
    },
    /// List and inspect the artifacts a job produced.
    Artifact {
        #[command(subcommand)]
        cmd: ArtifactCommand,
    },
    /// Register, pin, resolve and search datasets.
    Dataset {
        #[command(subcommand)]
        cmd: DatasetCommand,
    },

    // ── Queue ──────────────────────────────────────────────────────────
    /// Show and manage this host's job queue.
    Queue {
        #[command(subcommand)]
        cmd: queue::QueueCommand,
    },
    /// Show and calibrate this machine as a node.
    Node {
        #[command(subcommand)]
        cmd: node::NodeCommand,
    },
    /// Join, leave and inspect a cluster of machines.
    #[cfg(feature = "p2p")]
    Cluster {
        #[command(subcommand)]
        cmd: cluster::ClusterCommand,
    },
    /// Set this host up for the queue, and track whether its owner is present.
    Host {
        #[command(subcommand)]
        cmd: host::HostCommand,
    },
    /// Run peer-to-peer workers and send stages to them.
    #[cfg(feature = "p2p")]
    P2p {
        #[command(subcommand)]
        cmd: P2pCommand,
    },
    /// Submit jobs to a cloud compute queue and fetch their results.
    #[cfg(feature = "cloud")]
    Cloud {
        #[command(subcommand)]
        cmd: CloudCommand,
    },

    // ── Triggers ───────────────────────────────────────────────────────
    /// Run recipes on timers, sensors, triggers and deadline rules.
    Schedule {
        #[command(subcommand)]
        cmd: ScheduleCommand,
    },

    // ── Setup ──────────────────────────────────────────────────────────
    /// Set up blut on this machine: config, node speed and host plan.
    Init(init::InitArgs),
    /// Check for a newer blut, and install it with `--yes`.
    Update {
        /// Only report; never offer to install.
        #[arg(long, conflicts_with = "yes")]
        check: bool,
        /// Print what was found (and done) as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Check this install and print the command that fixes each problem.
    ///
    /// Reads only: the config, the systemd user manager and slices, the
    /// presence timer, the node identity and calibration, the binary on
    /// PATH, the stores and free disk space. Exits 1 when a check fails.
    Doctor(doctor::DoctorArgs),
    /// Show where the config file (broker.toml) is, and what it holds.
    #[command(after_help = lifecycle::CONFIG_PRECEDENCE)]
    Config {
        #[command(subcommand)]
        cmd: lifecycle::ConfigCommand,
    },
    /// Print a shell completion script on stdout.
    Completions {
        /// The shell.
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
    /// Write a man page for blut and each of its commands into a directory.
    Man {
        /// The directory (created if missing).
        dir: PathBuf,
    },
    /// Show, prune and count the stage cache.
    Cache {
        #[command(subcommand)]
        cmd: CacheCommand,
    },

    /// Run one plan node sent from another host. Internal: invoked over SSH.
    #[command(hide = true)]
    NodeExec(node_exec::NodeExecArgs),
    // A cargo-style EXTERNAL subcommand: `blut <cmd> …` with no built-in
    // match execs `blut-<cmd>` from PATH with the remaining args — the seam
    // by which `blut web`/`blut notify` route to their sidecar binaries.
    #[command(external_subcommand)]
    External(Vec<String>),
}

#[derive(Subcommand, Debug)]
enum CatalogCommand {
    /// Rebuild the dataset catalog from the dataset records and lineage.
    ///
    /// Checks each entry's schema against its source and prints the count.
    Rebuild {
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Search the dataset catalog with `key:value` terms (all must match).
    ///
    /// Keys: `modality`, `fs`, `kind`, `tag`, `hash`.
    Search {
        /// Terms such as `"fs:256 tag:sleep"`.
        query: String,
        /// Leave out entries of restricted tenants, as a shared view would.
        #[arg(long)]
        cloud: bool,
        /// Print the matches as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show a dataset's schema, producer, consumers and tags.
    ///
    /// Fails if the entry's schema no longer matches its source.
    Show {
        /// Dataset `name` or `name@version`.
        name: String,
        /// Print the entry as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Add a tag to a dataset (kept across a rebuild).
    Tag {
        /// Dataset `name` or `name@version`.
        name: String,
        /// The tag to add.
        tag: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum PlanCommand {
    /// Re-run a job's plan, starting from the stage that failed or stopped.
    ///
    /// Stages whose outputs are cached in the job's directory finish at
    /// once, so the run picks up where it left off.
    Resume {
        /// Job id (or unique prefix).
        id: String,
        /// Also read the shared cache.
        #[arg(long, default_value_t = false)]
        shared_cache: bool,
        /// Run every asynchronous input/output lane synchronously.
        #[arg(long, default_value_t = false)]
        sync_io: bool,
        /// Print how the run ended as JSON, on the last line of stdout.
        #[arg(long)]
        json: bool,
    },
    /// Compile a recipe into a plan and draw its graph, without running it.
    Inspect {
        /// Recipe name (as listed by `recipe list`).
        name: String,
        /// Recipe args as inline JSON. Defaults to `{}`, as for `recipe run`.
        #[arg(long, default_value = "{}")]
        args: String,
        /// Print the plan graph as JSON instead of drawing it.
        #[arg(long)]
        json: bool,
    },
    /// Check a `.json` plan spec against the loaded stages, without running it.
    ///
    /// Runs the same checks as `plan publish`: the schema, that every stage
    /// exists in this binary, and that the graph's kinds fit. Writes nothing,
    /// so it is safe in CI or from a tool that generates specs. Exit 0 means
    /// the spec would be accepted.
    Check {
        /// Path to a `.json` plan spec.
        spec: std::path::PathBuf,
        /// Print the verdict as JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Check a `.json` plan spec, then run it as a job on this machine.
    ///
    /// Runs through the same executor as `recipe run` and prints the job id,
    /// so `blut lineage`, `blut logs` and `blut dag` work on the result. Local
    /// launches only. A spec can only name stages built into this binary, but
    /// it chooses their arguments, so running one is as privileged as
    /// `recipe run --args`.
    //
    // It runs with no `RecipeMarker` (there is no registry recipe to
    // re-compile from, the case `launch_compiled_plan` documents). No
    // `--launcher`: none of those paths has been exercised from a PlanSpec,
    // and offering an untested flag is worse than not offering one.
    Run {
        /// Path to a `.json` plan spec.
        spec: std::path::PathBuf,
        /// Store outputs in the shared cache for later runs.
        #[arg(long, default_value_t = false)]
        shared_cache: bool,
        /// Ignore cached outputs, so every stage runs.
        #[arg(long = "no-cache", alias = "force", default_value_t = false)]
        no_cache: bool,
        /// Run every asynchronous input/output lane synchronously.
        #[arg(long, default_value_t = false)]
        sync_io: bool,
        /// Tenant that owns the job.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Check, admit and compile the plan, then stop without running it.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// General-runner launch options.
        #[command(flatten)]
        launch: launch_options::LaunchFlags,
        /// Why the run is launched, as the run ledger records it: `smoke`,
        /// `probe` or `campaign`.
        #[arg(
            long,
            hide = true,
            default_value = "probe",
            value_parser = crate::run_record::parse_intent
        )]
        intent: crate::run_ledger::Intent,
        /// Print the job id and its final state as JSON on the last line of
        /// stdout. Not with `--dry-run`.
        #[arg(long)]
        json: bool,
    },
    /// Store a checked `.json` plan spec in the plan registry, under its hash.
    Publish {
        /// Path to a `.json` plan spec.
        spec: std::path::PathBuf,
        /// Tenant that owns the published plan.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Point a named alias (`registry://plan@NAME`) at a published plan.
    Promote {
        /// The published plan's fingerprint, or an unambiguous prefix.
        fingerprint: String,
        /// The alias to move, e.g. `registry://plan@prod`.
        pointer: String,
        /// Acting tenant; must match the plan's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Move an alias back one step through its history.
    ///
    /// Promote A, B, C, then roll back twice, and the alias is on A again.
    /// Refused at the alias's first promotion.
    Rollback {
        /// The alias, e.g. `registry://plan@prod`.
        pointer: String,
        /// Acting tenant; must match the plan's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print where an alias has pointed, oldest first.
    History {
        /// The alias, e.g. `registry://plan@prod`.
        pointer: String,
        /// The alias's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the history as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum ModelCommand {
    /// Register a checkpoint hash under a model name.
    Register {
        /// The checkpoint's sha256 (64 lowercase hex characters).
        hash: String,
        /// Model name, e.g. `encoder-v1`.
        name: String,
        /// Tenant that owns the model. A restricted tenant's models never leave
        /// this machine.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Free-form note on where the checkpoint came from.
        #[arg(long)]
        source: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Point `model://NAME@ALIAS` at a registered checkpoint.
    ///
    /// Moving a governed alias (default `prod`, or those in
    /// `$BLUT_MODEL_GOVERNED_ALIASES`) runs a gate command first
    /// (`--gate-cmd` or `$BLUT_MODEL_GATE_CMD`) with a `--change-id`, and is
    /// refused unless the gate passes.
    Promote {
        /// The checkpoint hash.
        hash: String,
        /// The alias to move, e.g. `model://encoder-v1@prod`.
        pointer: String,
        /// Acting tenant; must match the model's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Change-request id, passed to the gate of a governed alias.
        #[arg(long)]
        change_id: Option<String>,
        /// Gate command for a governed alias, split on whitespace and run
        /// without a shell. `{hash}`, `{name}`, `{alias}` and `{change_id}`
        /// are substituted. Falls back to `$BLUT_MODEL_GATE_CMD`.
        #[arg(long)]
        gate_cmd: Option<String>,
        /// How long the gate command may run.
        #[arg(long, default_value = "5m", value_parser = parse_duration)]
        gate_timeout: Duration,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Move an alias back one step through its history.
    ///
    /// Promote A, B, C, then roll back twice, and the alias is on A again.
    /// Refused at the alias's first promotion.
    Rollback {
        /// The alias, e.g. `model://encoder-v1@prod`.
        pointer: String,
        /// Acting tenant; must match the model's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print the checkpoint hash an alias points at.
    Resolve {
        /// The alias, e.g. `model://encoder-v1@prod`.
        pointer: String,
        /// The alias's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the hash, the alias class and the checkpoint's status as JSON.
        #[arg(long, hide = true)]
        json: bool,
    },
    /// Print where an alias has pointed, oldest first.
    History {
        /// The alias, e.g. `model://encoder-v1@prod`.
        pointer: String,
        /// The alias's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the history as JSON, with each move's actor, reason and
        /// evidence.
        #[arg(long, hide = true)]
        json: bool,
    },
    /// List every alias: model, alias, checkpoint, when it moved and its class.
    List {
        /// Only this tenant's aliases.
        #[arg(long)]
        tenant: Option<String>,
        /// Only this model name's aliases.
        #[arg(long)]
        name: Option<String>,
        /// Only the aliases of the model this experiment owns.
        #[arg(long)]
        experiment: Option<String>,
        /// Print the rows as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show one checkpoint: its record, status, aliases and verdicts.
    Show {
        /// A checkpoint hash, or an alias such as `model://encoder-v1@champion`.
        model: String,
        /// The alias's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum CacheCommand {
    /// Show where the shared cache is and how big it is.
    Show {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Shrink the shared cache to its cap, oldest-used first.
    ///
    /// The cap is `--max-gb`, else `$BLUT_CACHE_MAX_GB`, else 50 GiB. Also
    /// deletes saved stage checkpoints nothing has used for
    /// `--checkpoint-max-age-hours`; one whose stage may still run is kept.
    Prune {
        /// Cap in GiB. Overrides `BLUT_CACHE_MAX_GB`.
        #[arg(long)]
        max_gb: Option<f64>,
        /// Delete stage checkpoints unused for this many hours (default one
        /// week).
        #[arg(long, default_value_t = 168)]
        checkpoint_max_age_hours: u64,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Count a job's cache hits and misses, stage by stage.
    Stats {
        /// Job id (or unique prefix).
        id: String,
        /// Print the counts as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum SensorCommand {
    /// List the sensors and what each reports now.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Check one sensor: exit 0 when it reports READY, 1 for SKIP or WAIT.
    Eval {
        /// Sensor name (see `blut schedule sensor list`).
        name: String,
        /// Print the outcome as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum SlaCommand {
    /// Check recorded runs against the deadline rules and record any breach.
    ///
    /// Exit 0 when no breach is active; 1 while any breach is active,
    /// including one recorded earlier.
    Check {
        /// Rule file (TOML `[[rule]]`). Default: `$BLUT_SLA_RULES`, else
        /// `sla.toml` in BLUT's config directory.
        #[arg(long)]
        rules: Option<std::path::PathBuf>,
        /// Where to append breaches. Default: `$BLUT_SLA_PATH`, else
        /// `sla.jsonl` in BLUT's state directory.
        #[arg(long)]
        out: Option<std::path::PathBuf>,
        /// Also print the breaches as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub(crate) enum FootprintCommand {
    /// List the memory each recipe step was measured to need.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Forget a measured memory need, so admission uses the default again.
    ///
    /// For a need recorded after an out-of-memory kill that no longer holds,
    /// say after a fix. Pass one exact key, or `--recipe` for every key of a
    /// recipe.
    Forget {
        /// Exact key to remove (omit with `--recipe`).
        key: Option<String>,
        /// Remove every key of this recipe instead.
        #[arg(long)]
        recipe: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum ScheduleCommand {
    /// List the installed recipe timers.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Install (or replace) a timer that runs a recipe on a schedule.
    ///
    /// The timer runs `recipe run` with these flags, from the current
    /// directory, with this shell's location, interpreter and device
    /// variables, so a firing matches the launch you would run by hand.
    /// Nothing else from the environment is copied: credentials never go in
    /// a unit file.
    Install {
        /// Recipe name (as listed by `recipe list`).
        recipe: String,
        /// systemd `OnCalendar` expression, e.g. "daily", "Mon *-*-* 02:00:00".
        /// Omit to use the recipe's own schedule, if it declares one.
        #[arg(long)]
        calendar: Option<String>,
        /// Recipe args as inline JSON. Defaults to `{}`.
        #[arg(long, default_value = "{}")]
        args: String,
        /// Tenant the scheduled runs are admitted under.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Scheduled runs read and write the shared cache.
        #[arg(long)]
        shared_cache: bool,
        /// Scheduled runs ignore cached outputs.
        #[arg(long)]
        no_cache: bool,
        /// Scheduled runs use synchronous input/output.
        #[arg(long)]
        sync_io: bool,
        /// Experiment the scheduled runs are grouped under.
        #[arg(long)]
        experiment: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove a recipe's timer and its service.
    Uninstall {
        /// Recipe name.
        recipe: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show, enable or disable the auto-run policy.
    Policy {
        #[command(subcommand)]
        cmd: PolicyCommand,
    },
    /// List and check sensors: named readiness checks for scheduled runs.
    Sensor {
        #[command(subcommand)]
        cmd: SensorCommand,
    },
    /// Check recorded runs against runtime, deadline and freshness rules.
    Sla {
        #[command(subcommand)]
        cmd: SlaCommand,
    },
    /// Watch for file, spool and timer events and launch the bound plans.
    ///
    /// Each launch goes through the queue's admission. `--once` polls once
    /// and exits.
    Daemon {
        /// Trigger bindings file (TOML `[[trigger]]` entries). Default:
        /// `$BLUT_TRIGGERS`, else `triggers.toml` in BLUT's config directory.
        #[arg(long)]
        triggers: Option<std::path::PathBuf>,
        /// Poll once and exit instead of looping.
        #[arg(long, default_value_t = false)]
        once: bool,
        /// Seconds between polls.
        #[arg(long, default_value_t = 15)]
        interval: u64,
        /// The program a fired trigger launches (`<cli> recipe run <plan>`).
        #[arg(long, default_value = "blut")]
        cli: std::path::PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum ArtifactCommand {
    /// List a job's output artifacts: kind, hash and stage.
    Ls {
        /// Job id (or unique prefix).
        id: String,
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print an artifact's full record, found by hash prefix in any job.
    Inspect {
        /// Content-hash prefix (6 or more hex characters is safest).
        hash: String,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum DatasetIngestCommand {
    /// List registered datasets, newest first.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Register a source file under a name.
    Add {
        /// Name (letters, digits, `_`, `.` and `-`).
        name: String,
        /// Path to the source file.
        path: PathBuf,
        /// Free-form kind tag stored in the record.
        #[arg(long, default_value = "jsonl")]
        kind: String,
        /// Example count for a source that is not JSONL. Omit to count lines.
        #[arg(long)]
        n_examples: Option<i64>,
        /// JSON object stored on the record. Its `restricted` and `tenant`
        /// keys classify the source; a restricted source cannot be pinned
        /// without them. A `sources` list declares sources and licences.
        #[arg(long)]
        metadata: Option<String>,
        /// A source of the dataset and its licence, as ID=LICENCE (an SPDX
        /// identifier where one exists). Repeat for each source.
        #[arg(long = "source", value_name = "ID=LICENCE")]
        sources: Vec<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove a registered dataset's record (the file on disk is kept).
    Rm {
        /// Registered name.
        name: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print one dataset's record as JSON.
    Show {
        /// Registered name.
        name: String,
        /// Print it under its schema.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum DatasetCommand {
    /// List, add, remove or show registered dataset sources.
    Ingest {
        #[command(subcommand)]
        cmd: DatasetIngestCommand,
    },
    /// Pin a registered source to an immutable `dataset://NAME@VERSION`.
    Pin {
        /// Registered source name.
        source: String,
        /// Immutable target, e.g. `dataset://corpus@v3`.
        uri: String,
        /// Tenant that owns the version.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Resolve a pinned version to its local path, checking its hash.
    Resolve {
        /// The version, e.g. `dataset://corpus@v3`.
        uri: String,
        /// The version's tenant.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Where the data will be used. A restricted dataset resolves only
        /// for `local`.
        #[arg(long, default_value = "local")]
        launcher: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Search and inspect the dataset catalog.
    Catalog {
        #[command(subcommand)]
        cmd: CatalogCommand,
    },
    /// Show a dataset's sources and licences; `--allow` fails on any other.
    ///
    /// A dataset with no declared sources always fails `--allow`, since its
    /// licence is unknown.
    #[command(alias = "licenses")]
    Licences {
        /// Registered name, or a pinned `dataset://NAME@VERSION`.
        dataset: String,
        /// An allowed licence (exact match). Repeat for each.
        #[arg(long = "allow", value_name = "LICENCE")]
        allow: Vec<String>,
        /// Tenant a `dataset://` handle resolves under.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum PolicyCommand {
    /// Print the auto-run policy.
    Show {
        /// Print it as JSON, with the file it was loaded from.
        #[arg(long)]
        json: bool,
    },
    /// Turn the auto-run policy on, and print a cron line that uses it.
    Enable {
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Turn the auto-run policy off; its thresholds are kept.
    Disable {
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
}

/// What `blut schedule policy enable` tells the operator to put in cron. It used to
/// print `<exe> auto`, a verb `blut` does not have, so the advertised cron
/// line failed every 30 minutes into a log nobody reads. The policy is read
/// by the `auto-train-policy` sensor; `sensor eval` exits 0 only when every
/// gate passes, so it chains in front of the recipe the operator picks.
fn policy_cron_hint(exe: &str, log_path: &str, policy_override: Option<&str>) -> String {
    let exe = update::shell_join(&[exe.to_string()]);
    let log = update::shell_join(&[log_path.to_string()]);
    // cron starts with a minimal environment: a policy chosen through
    // `$BLUT_TRAIN_POLICY` must be named on the line, or the sensor reads the
    // default policy file instead of the one just enabled.
    let env = policy_override
        .map(|p| {
            format!(
                "BLUT_TRAIN_POLICY={} ",
                update::shell_join(&[p.to_string()])
            )
        })
        .unwrap_or_default();
    format!(
        "# The policy gates the `auto-train-policy` sensor (exit 0 = run now).\n\
         # To act on it every 30 min, add to crontab with your recipe and args:\n\
         */30 * * * * {env}{exe} schedule sensor eval auto-train-policy >> {log} 2>&1 && \
         {exe} recipe run <RECIPE> --args '<JSON>' >> {log} 2>&1\n"
    )
}

/// The `cache prune` cap in GiB: `--max-gb`, else `$BLUT_CACHE_MAX_GB` (or
/// `$LAMU_CACHE_MAX_GB`; `env` is the variable that was set and its value),
/// else 50. A negative or non-finite cap is refused: cast to bytes it was 0,
/// so `--max-gb=-1` or `--max-gb NaN` deleted the whole shared cache and then
/// reported the cap it had been given. An unparseable variable is refused
/// too, instead of quietly meaning 50.
fn resolve_prune_cap_gb(
    flag: Option<f64>,
    env: Option<(String, std::ffi::OsString)>,
) -> Result<f64> {
    let (cap, source) = match (flag, env) {
        (Some(cap), _) => (cap, "--max-gb".to_string()),
        (None, Some((name, raw))) => {
            let text = raw.to_str().unwrap_or("").trim().to_string();
            let cap = text.parse::<f64>().map_err(|_| {
                anyhow!(
                    "{name}={raw:?} is not a number of GiB; set it to e.g. 50, \
                     or unset it for the 50 GiB default"
                )
            })?;
            (cap, name)
        }
        (None, None) => (50.0, String::new()),
    };
    if !cap.is_finite() || cap < 0.0 {
        return Err(anyhow!(
            "{source} {cap} is not a usable cache cap: give a size in GiB, 0 or more \
             (0 empties the cache)"
        ));
    }
    Ok(cap)
}

/// A byte count in the largest binary unit that keeps it at or above 1.
/// `cache prune` printed "pruned 0.00 GiB" after deleting a whole small cache.
fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

fn parse_duration(s: &str) -> Result<Duration, String> {
    crate::human_duration::parse(s)
}

/// `blut catalog connectors [--check]` (ADR 0112) — enumerate connector stages +
/// their typed I/O kinds; `--check` validates the registry (non-zero on a
/// non-connector kind leaking into an integration graph).
/// Cargo-style external-subcommand dispatch (ADR 0083): `blut <cmd> <args…>`
/// with no built-in match execs `blut-<cmd>` from `PATH`, forwarding the
/// remaining args and propagating its exit status. This is the seam by which
/// the SIDECAR binaries the engine deliberately never links — `blut-web`
/// (Leptos+WASM dashboard), `blut-notify`, and eventually `blut-tui` — are
/// reachable as first-class `blut` subcommands without the engine growing an
/// in-process server or a dylib-plugin loader (ADR 0034 charter).
///
/// As cargo does, a name with no `blut-<name>` on PATH is an unknown command
/// (exit 2) that names the nearest built-in, so a typo is never reported as a
/// missing sidecar.
fn run_external(argv: Vec<String>) -> Result<()> {
    run_external_in(argv, std::env::var_os("PATH"))
}

/// [`run_external`] over an explicit `PATH` value, so tests need not touch the
/// process environment.
fn run_external_in(argv: Vec<String>, path: Option<std::ffi::OsString>) -> Result<()> {
    let (name, rest) = argv
        .split_first()
        .ok_or_else(|| anyhow!("empty external subcommand"))?;
    // ALLOWLIST the name (cargo's own convention for `cargo-<cmd>`): only
    // `[A-Za-z0-9_-]`. Strictly safer than blocklisting separators — no path
    // component, escape, or platform-specific separator can survive, so the child
    // is always a plain `blut-<name>` resolved on PATH, never a path.
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(CliExit::new(
            exit::EXIT_USAGE,
            format!("unknown subcommand `{name}`"),
        ));
    }
    let bin = format!("blut-{name}");
    let Some(program) = discover::find_on_path(&bin, path) else {
        // A known companion program that is not installed is not a typo.
        let code = if discover::companion_crate(name).is_some() {
            exit::EXIT_NOT_INSTALLED
        } else {
            exit::EXIT_USAGE
        };
        return Err(CliExit::new(code, discover::unknown_command_message(name)));
    };
    run_sidecar(name, &bin, &program, rest)
}

/// `blut tui` without an attached cockpit: run `blut-tui` from PATH, or say
/// which crate installs it.
fn run_tui_program(check: bool) -> Result<()> {
    let bin = "blut-tui";
    let Some(program) = discover::find_on_path(bin, std::env::var_os("PATH")) else {
        return Err(CliExit::new(
            exit::EXIT_NOT_INSTALLED,
            format!(
                "`blut tui` opens the cockpit from the `{bin}` program, which is not on \
                 PATH; install it with `cargo install {bin}`, or use a cookbook binary, \
                 which opens it directly"
            ),
        ));
    };
    let args = if check {
        vec!["--check".to_string()]
    } else {
        Vec::new()
    };
    run_sidecar("tui", bin, &program, &args)
}

/// Run the sidecar `program` (found on PATH as `bin`) for `blut <name>`, and
/// exit with its exit code when it fails.
fn run_sidecar(name: &str, bin: &str, program: &std::path::Path, rest: &[String]) -> Result<()> {
    // Inherits the parent's stdio (no capture) — a sidecar's own output reaches
    // the terminal directly; diagnostics that must survive a pipe go to stderr.
    let status = std::process::Command::new(program)
        .args(rest)
        .status()
        .map_err(|e| {
            anyhow!(
                "`{bin}` ({}) could not be executed — `blut {name}` runs the `{bin}` \
                 sidecar: {e}",
                program.display()
            )
        })?;
    // Pass the sidecar's own exit code through, as cargo does for
    // `cargo-<cmd>`. It used to be collapsed to 1 behind an extra "exited with
    // status N" line, so a script could not tell a usage error (2) from a
    // failure, and the sidecar's own message was followed by a second one.
    if let Some(code) = external_exit_code(&status) {
        if status.code().is_none() {
            eprintln!("`{bin}` exited with {}", exit_status_reason(&status));
        }
        std::process::exit(code);
    }
    Ok(())
}

/// The exit code `blut <cmd>` should exit with after the sidecar `blut-<cmd>`
/// finished: `None` on success, `Some(code)` for a non-zero exit code, and for
/// a signal death the conventional `128 + signal` (Unix) or 1.
fn external_exit_code(status: &std::process::ExitStatus) -> Option<i32> {
    if status.success() {
        return None;
    }
    if let Some(code) = status.code() {
        return Some(code);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return Some(128 + sig);
        }
    }
    Some(1)
}

/// Human-readable failure reason for a child `ExitStatus` — the code when it
/// exited normally, or the terminating signal (Unix) so an OOM-killed sidecar
/// reports e.g. `signal 9` rather than an opaque "signal".
fn exit_status_reason(status: &std::process::ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("status {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return format!("signal {sig}");
        }
    }
    "an unknown status".to_string()
}

/// `blut catalog connectors [--check]`: the connector stages and their
/// typed input and output kinds; `--check` fails on a non-connector kind.
pub(super) fn run_connectors_list(check: bool, json: bool) -> Result<()> {
    let list = crate::connectors::list();
    if json {
        json_out::emit_list("blut.connectors/v1", "connectors", &list)?;
    } else {
        for d in &list {
            println!("{:<20} {:<24} → {}", d.name, d.input_kind, d.output_kind);
        }
    }
    if check {
        let problems = crate::connectors::check();
        if !problems.is_empty() {
            for p in &problems {
                eprintln!("connector check FAILED: {p}");
            }
            return Err(anyhow!(
                "{} connector(s) declare a non-connector kind",
                problems.len()
            ));
        }
        eprintln!("connectors: registry healthy ({} connectors)", list.len());
    }
    Ok(())
}

/// `blut dataset catalog {rebuild,search,show,tag}` (ADRs 0100 and 0170) — a
/// read-only projection over the datasets registry + lineage, with persisted
/// tags.
fn run_catalog_cmd(cmd: CatalogCommand) -> Result<()> {
    use crate::catalog;
    let datasets = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
    let lineage = crate::lineage_db::LineageDb::open().map_err(|e| anyhow!("{e}"))?;
    let tags = catalog::open_tags(&catalog::catalog_db_path().map_err(|e| anyhow!("{e}"))?)
        .map_err(|e| anyhow!("{e}"))?;

    match cmd {
        CatalogCommand::Rebuild { json } => {
            // Re-project + verify each entry against its source manifest.
            let records = crate::datasets_db::list(&datasets).map_err(|e| anyhow!("{e}"))?;
            let mut n = 0usize;
            for r in &records {
                let entry = catalog::project(r, &lineage).map_err(|e| anyhow!("{e}"))?;
                catalog::verify_consistency(&entry, r).map_err(|e| anyhow!("{e}"))?;
                n += 1;
            }
            if json {
                return json_out::emit(
                    "blut.catalog-rebuild-result/v1",
                    serde_json::json!({ "entries": n }),
                );
            }
            println!(
                "catalog: {n} entr{} projected + verified",
                if n == 1 { "y" } else { "ies" }
            );
            Ok(())
        }
        CatalogCommand::Search { query, cloud, json } => {
            let q = catalog::CatalogQuery::parse(&query).map_err(|e| anyhow!("{e}"))?;
            let entries = catalog::build_index(&datasets, &lineage).map_err(|e| anyhow!("{e}"))?;
            let tags_of = |n: &str| catalog::tags_for(&tags, n).unwrap_or_default();
            let hits = catalog::search(&entries, tags_of, &q, cloud);
            if json {
                json_out::emit_list("blut.catalog-search/v1", "hits", &hits)?;
            } else if hits.is_empty() {
                println!("no catalog entries match {query:?}");
            } else {
                for e in hits {
                    let fs = e
                        .schema
                        .fs
                        .map(|f| f.to_string())
                        .unwrap_or_else(|| "-".into());
                    println!(
                        "{:<24} {:<8} modality={} fs={} kind={}",
                        e.version
                            .as_ref()
                            .map(|v| format!("{}@{v}", e.name))
                            .unwrap_or_else(|| e.name.clone()),
                        e.hash.get(..8).unwrap_or(&e.hash),
                        e.schema.modality.as_deref().unwrap_or("-"),
                        fs,
                        e.kind,
                    );
                }
            }
            Ok(())
        }
        CatalogCommand::Show { name, json } => {
            let record = resolve_catalog_record(&datasets, &name)?;
            let entry = catalog::project(&record, &lineage).map_err(|e| anyhow!("{e}"))?;
            // Fail-closed consistency: a drifted schema is an error, not a serve.
            catalog::verify_consistency(&entry, &record).map_err(|e| anyhow!("{e}"))?;
            let entry_tags = catalog::tags_for(&tags, &entry.name).map_err(|e| anyhow!("{e}"))?;
            let licences = crate::dataset_sources::from_metadata(record.metadata.as_deref())
                .map_err(|e| anyhow!("{e}"))?
                .map(|s| crate::dataset_sources::licences_of(&s));
            if json {
                json_out::emit(
                    "blut.catalog-entry/v1",
                    serde_json::json!({
                        "entry": entry,
                        "tags": entry_tags,
                        "licences": licences,
                    }),
                )?;
            } else {
                println!(
                    "name       : {}{}",
                    entry.name,
                    entry
                        .version
                        .as_ref()
                        .map(|v| format!("@{v}"))
                        .unwrap_or_default()
                );
                println!("kind       : {}", entry.kind);
                println!("hash       : {}", entry.hash);
                println!(
                    "modality   : {}",
                    entry.schema.modality.as_deref().unwrap_or("-")
                );
                println!(
                    "fs         : {}",
                    entry
                        .schema
                        .fs
                        .map(|f| f.to_string())
                        .unwrap_or_else(|| "-".into())
                );
                println!(
                    "channels   : {}",
                    entry
                        .schema
                        .channels
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "-".into())
                );
                println!("clinical   : {}", entry.clinical);
                println!(
                    "licences   : {}",
                    licences
                        .as_ref()
                        .map(|l| l.join(", "))
                        .unwrap_or_else(|| "undeclared".into())
                );
                println!(
                    "produced_by: {}",
                    entry.produced_by.as_deref().unwrap_or("-")
                );
                println!("consumers  : {}", entry.consumers.len());
                println!("tags       : {}", entry_tags.join(", "));
            }
            Ok(())
        }
        CatalogCommand::Tag { name, tag, json } => {
            // Tag a dataset that exists: a typo used to create a tag on a name
            // nothing would ever match, and print success.
            let record = resolve_catalog_record(&datasets, &name)?;
            catalog::add_tag(&tags, &record.name, &tag).map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.catalog-tag-result/v1",
                    serde_json::json!({ "name": record.name, "tag": tag }),
                );
            }
            println!("tagged {} += {tag}", record.name);
            Ok(())
        }
    }
}

/// `blut results <job> --checks`: replay a run's `status.jsonl` for its
/// data-quality breaches (blocked and advisory). `--json` prints the array.
fn run_checks_report(job: &str, json: bool) -> Result<()> {
    let breaches = crate::checks::report_job(job)?;
    if json {
        json_out::emit_list("blut.results-checks/v1", "breaches", &breaches)?;
    } else {
        print!("{}", crate::checks::render_report(&breaches));
    }
    Ok(())
}

/// The cockpit seam (ADR 0083 M2): the engine carries NO terminal-UI code, so
/// a binary that wants the in-process cockpit (a cookbook binary linking the
/// `blut-tui` sidecar crate) hands its entry points here —
/// `blut::cli::run_with_tui(reg, Some(blut_tui::hook()))`. Plain `fn` pointers
/// keep this a data seam, not a widget API: the trait-shaped cookbook-TUI
/// contract stays [`crate::framework::CookbookTui`] (owner-locked 2026-07-12).
pub struct TuiHook {
    /// Run the interactive console to completion (owns the terminal).
    pub console: ConsoleFn,
    /// Headless self-check: render every view to a test backend (CI / smoke).
    pub check: fn(crate::framework::Catalog) -> Result<()>,
}

/// The console entry a [`TuiHook`] carries: registry in, boxed future out
/// (a plain `fn` pointer — the sidecar's `run_console_loop` wrapped in a pin).
pub type ConsoleFn = fn(
    std::sync::Arc<crate::framework::Catalog>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>>>>;

/// Fix the code identity every stage cache key folds
/// ([`crate::framework::code_identity`]) from the registered cookbooks, before
/// anything computes a key. A cookbook without an identity is named, because
/// the cache cannot tell its builds apart.
fn install_code_identity(reg: &crate::framework::Catalog) {
    let identity = reg.code_identity();
    for name in &identity.unidentified {
        tracing::warn!(
            "cookbook '{name}' supplies no build identity (Cookbook::identity), so cached \
             stage outputs survive changes to its code; rebuilds of it can reuse stale results"
        );
    }
    if let Err(in_force) = crate::framework::code_identity::install(identity) {
        tracing::warn!("cache code identity was already fixed as {in_force}; keeping it");
    }
}

/// The text under the top-level help: the exit codes.
fn top_after_help() -> String {
    exit::exit_table_help().trim_end().to_string()
}

/// BLUT CLI entrypoint. The recipe catalog is supplied by the caller as
/// a composed [`crate::framework::cookbook::Catalog`] (the binary — in a cookbook crate — registers
/// the cookbooks it ships and passes them here). This is the library seam that
/// keeps the engine domain-agnostic; the engine crate itself has no binary.
/// No cockpit attached — `blut tui` execs the `blut-tui` sidecar from PATH.
///
/// An error is printed here (docs/CLI_STANDARD.md, "Errors") and the process
/// exits with its code: `blut: error: <what>` and any `hint:` on stderr, and
/// under `--json` also a `blut.error/v1` object on stdout. Only success
/// returns.
pub async fn run(reg: crate::framework::Catalog) -> Result<()> {
    run_with_tui(reg, None).await
}

/// [`run`] with an optional in-process cockpit (see [`TuiHook`]).
pub async fn run_with_tui(reg: crate::framework::Catalog, tui: Option<TuiHook>) -> Result<()> {
    let result = run_parsed(reg, tui, None).await;
    // run_parsed has returned, so every drop inside it has run.
    if let Err(err) = &result {
        let report = error_report::render(err, shared::current().json || error_report::json_argv());
        if let Some(stdout) = &report.stdout {
            println!("{stdout}");
        }
        if let Some(stderr) = &report.stderr {
            match stderr.strip_prefix("blut: error:") {
                Some(rest) if shared::color_stderr() => {
                    eprint!("blut: \x1b[1;31merror:\x1b[0m{rest}")
                }
                _ => eprint!("{stderr}"),
            }
        }
        std::process::exit(exit_code_of(err));
    }
    result
}

/// [`run`] with an explicit argument list instead of the process's own
/// (`args[0]` is the program name, as in `std::env::args`). For binaries that
/// rewrite their arguments, and for tests that drive the CLI in a child
/// process. It never exits the process: a usage error, or any error carrying
/// an exit code, is returned; read the code with [`exit_code_of`].
pub async fn run_from<I, T>(reg: crate::framework::Catalog, args: I) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    // Boxed: the CLI's future is several hundred KiB in a debug build, and a
    // caller that polls it on a thread's stack (a test's `block_on`) would
    // hold all of it there.
    Box::pin(run_parsed(
        reg,
        None,
        Some(args.into_iter().map(Into::into).collect()),
    ))
    .await
}

/// The whole command tree as `blut` parses it: [`Cli`] with every leaf's
/// `Examples:` block attached from one table (`examples.rs`).
pub(crate) fn command() -> clap::Command {
    use clap::CommandFactory;
    examples::attach(Cli::command())
}

/// Parse `args` (`args[0]` is the program): `Ok(None)` when clap printed
/// help or the version. A parse error is a usage error, and `--json` given to
/// a command without JSON output is refused.
fn parse_cli(args: &[std::ffi::OsString]) -> Result<Option<Cli>> {
    use clap::FromArgMatches;
    use clap::error::ErrorKind;
    let mut command = command().color(shared::color_in_argv(args).clap());
    let matches = match command.try_get_matches_from_mut(args) {
        Ok(matches) => matches,
        Err(error) => {
            return match error.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
                    error.print().ok();
                    Ok(None)
                }
                _ => Err(error_report::usage(&error)),
            };
        }
    };
    let cli = Cli::from_arg_matches(&matches).map_err(|e| error_report::usage(&e))?;
    if cli.shared.json
        && let Some(path) = without_json(&command, &matches)
    {
        let shown = if path.is_empty() {
            "blut".to_string()
        } else {
            format!("blut {path}")
        };
        return Err(CliExit::coded(
            exit::ErrorCode::JsonUnsupported,
            format!("`{shown}` has no --json output"),
            Some(format!("{shown} --help")),
            None,
        ));
    }
    Ok(Some(cli))
}

/// The command path of `matches` when no command on it declares its own
/// `--json` (the shared flag alone is not JSON output), else `None`.
/// `command` must be built, as parsing leaves it.
fn without_json(command: &clap::Command, matches: &clap::ArgMatches) -> Option<String> {
    let own_json = |cmd: &clap::Command| {
        cmd.get_arguments()
            .any(|a| a.get_id() == "json" && !a.is_global_set())
    };
    let mut path = Vec::new();
    let (mut cmd, mut m) = (command, matches);
    loop {
        if own_json(cmd) {
            return None;
        }
        let Some((name, sub_matches)) = m.subcommand() else {
            break;
        };
        path.push(name.to_string());
        match cmd.find_subcommand(name) {
            Some(sub) => (cmd, m) = (sub, sub_matches),
            // An external program: its own flags come after its name.
            None => break,
        }
    }
    Some(path.join(" "))
}

async fn run_parsed(
    reg: crate::framework::Catalog,
    tui: Option<TuiHook>,
    args: Option<Vec<std::ffi::OsString>>,
) -> Result<()> {
    init_tracing();
    let args: Vec<std::ffi::OsString> = args.unwrap_or_else(|| std::env::args_os().collect());
    error_report::set_json_argv(shared::json_in_argv(&args));
    if let Some(refusal) = moved::refusal(moved::MOVED, &args) {
        return Err(refusal);
    }
    // The engine owns the built-in `checks` cookbook (ADR 0091): augment the
    // caller's registry so `check_jsonl`/`assert` + the `checks` error domain are
    // available to every binary (like `p2p-smoke` for the p2p path).
    let mut reg = reg;
    crate::checks::register(&mut reg);
    // ADR 0112: the built-in `connectors` cookbook so an integration graph
    // (`blut recipe declare s3_roundtrip.json`) resolves + kind-checks.
    crate::connectors::register(&mut reg);
    crate::commands::register(&mut reg);
    // Installed cookbooks, from their pinned copies. A broken entry is a
    // warning here and an error only where a plan names it. They add nothing
    // to the code identity below: each node's args carry its code id.
    crate::cookbooks::install::load_into(&mut reg);
    // A stage or recipe name must never resolve to the wrong cookbook (#174):
    // refuse a registry whose cookbooks name things ambiguously.
    if let Err(error) = reg.validate() {
        return Err(CliExit::new(
            exit::EXIT_USAGE,
            format!("invalid cookbook catalog: {error}"),
        ));
    }
    install_code_identity(&reg);
    let cli = match parse_cli(&args) {
        Ok(Some(cli)) => cli,
        // --help or --version, printed.
        Ok(None) => return Ok(()),
        Err(error) => return Err(error),
    };
    let shared = cli.shared.clone();
    shared::set_current(&shared);
    if shared.verbose {
        verbose_tracing();
    }
    if !shared.quiet {
        warn_if_stale_binary();
        if !shared.json && !error_report::json_argv() {
            crate::paths::note_old_locations();
        }
    }
    let result = match cli.command {
        Some(Command::Jobs { id, json }) => run_jobs(id.as_deref(), json),
        Some(Command::Cancel { id, grace, json }) => run_cancel(&id, grace, json).await,
        Some(Command::Logs {
            id,
            tail,
            json,
            stage,
            follow,
        }) => run_log(&id, tail, json, stage.as_deref(), follow).await,
        Some(Command::Status(args)) => status::run(&reg, args).await,
        Some(Command::Init(args)) => init::run(&reg, args, &shared).await,
        Some(Command::Lineage { cmd }) => run_lineage_cmd(cmd),
        Some(Command::Hpo { cmd }) => {
            // `hpo run --json` reports its job as the other run commands do.
            let json = matches!(cmd, hpo::HpoCommand::Run { json: true, .. });
            let result = run_hpo(&reg, cmd).await;
            json_out::finish(json, result)
        }
        Some(Command::Study { cmd }) => study::run_study(&reg, cmd).await,
        Some(Command::Catalog { cmd }) => catalog_export::run_catalog(&reg, cmd),
        Some(Command::Dag { job, json }) => run_dag(job, json),
        Some(Command::Compare {
            runs,
            by,
            tenant,
            all,
            json,
        }) => run_compare_by(by, &runs, &tenant, all, json),
        Some(Command::Results {
            job,
            json,
            metric,
            maximize,
            minimize,
            errors,
            checks,
        }) => {
            if errors {
                run_errors_show(&job, json)
            } else if checks {
                run_checks_report(&job, json)
            } else {
                // Explicit flags override the cookbook; clap's conflicts_with
                // guarantees at most one is set.
                let force = if maximize {
                    Some(true)
                } else if minimize {
                    Some(false)
                } else {
                    None
                };
                run_results(&reg, &job, json, metric.as_deref(), force)
            }
        }
        Some(Command::Artifact { cmd }) => run_artifact_cmd(cmd),
        Some(Command::Schedule { cmd }) => run_schedule_cmd(&reg, cmd).await,
        Some(Command::Dataset { cmd }) => run_dataset_cmd(cmd),
        Some(Command::Recipe { cmd }) => {
            let result = run_recipe(&reg, cmd).await;
            if let Err(error) = &result {
                write_failed_run_summary_once(error);
            }
            result
        }
        Some(Command::Plan { cmd }) => run_plan_cmd(&reg, cmd).await,
        Some(Command::Model { cmd }) => model::run_model_cmd(cmd).await,
        Some(Command::Experiment { cmd }) => exp::run(&reg, cmd).await,
        Some(Command::Cookbook(args)) => cookbook::run(&reg, args).await,
        Some(Command::Cache { cmd }) => run_cache_cmd(cmd),
        #[cfg(feature = "p2p")]
        Some(Command::P2p { cmd }) => run_p2p_cmd(reg, cmd).await,
        #[cfg(feature = "cloud")]
        Some(Command::Cloud { cmd }) => run_cloud_cmd(reg, cmd).await,
        Some(Command::Tui { check }) => match &tui {
            Some(hook) => {
                if check {
                    (hook.check)(reg)
                } else {
                    (hook.console)(std::sync::Arc::new(reg)).await
                }
            }
            // No in-process console: exec the `blut-tui` sidecar from PATH
            // (the same seam as any external subcommand).
            None => run_tui_program(check),
        },
        Some(Command::Update { check, json }) => run_update(check, shared.yes, json),
        Some(Command::Doctor(args)) => doctor::run(args).await,
        Some(Command::Config { cmd }) => lifecycle::config(cmd),
        Some(Command::Completions { shell }) => lifecycle::completions(shell),
        Some(Command::Man { dir }) => lifecycle::man(&dir, shared.quiet),
        Some(Command::Run(args)) => run_cmd::run(&reg, args).await,
        Some(Command::Queue { cmd }) => queue::run(&reg, cmd).await,
        Some(Command::Host { cmd }) => host::run(&reg, cmd).await,
        Some(Command::Node { cmd }) => node::run(&reg, cmd).await,
        #[cfg(feature = "p2p")]
        Some(Command::Cluster { cmd }) => cluster::run(reg, cmd).await,
        Some(Command::Pause(args)) => pause::pause(args),
        Some(Command::Resume(args)) => pause::resume(args),
        Some(Command::NodeExec(args)) => node_exec::run(&reg, args).await,
        Some(Command::External(argv)) => run_external(argv),
        // Bare invocation: a binary with an attached cockpit opens it (the
        // cookbook binaries); the bare engine prints help — interactive mode
        // is one `blut tui` away, not a silent exec of another binary.
        None => match &tui {
            Some(hook) => (hook.console)(std::sync::Arc::new(reg)).await,
            None => {
                command().print_help().ok();
                println!(
                    "\n(the interactive cockpit lives in the `blut-tui` sidecar — run \
                     `blut tui`, or use a cookbook binary, which opens it directly.)"
                );
                Ok(())
            }
        },
    };
    // ADR 0072 A2: the command dispatch above is the CLI's single top-level
    // error boundary — every subcommand's Result funnels through here before
    // the caller's own `main()` formats it for the user. A `StageFailure`
    // (ADR 0072) buried in the chain carries fields (`origin`/`course`/
    // `recipe`/`ingredient`) that its own `Display` impl does NOT print (only
    // severity/code/stage/context/message do) — surface them here so they're
    // never silently lost. No-op (and silent) when the chain carries no
    // `StageFailure`, e.g. a plain arg-parse error.
    if let Err(ref e) = result {
        print_stage_failure_detail(e);
    }
    result
}

/// See the call in [`run`]. Mirrors the terseness of the ADR-0156
/// advisory-warning print (`⚠ training OK — completed with N advisory
/// warning(s)...` below `run_recipe`): a short header line, then one
/// `    · field: value` bullet per populated field. Fields left `None`
/// (e.g. a `StageFailure` with no `ingredient` set) are simply omitted, not
/// printed as empty.
fn print_stage_failure_detail(err: &anyhow::Error) {
    let Some(sf) = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::framework::StageFailure>())
    else {
        return;
    };
    eprintln!("  [{}] {}:", sf.severity, sf.code);
    eprintln!("    · origin: {:?}", sf.origin);
    if let Some(course) = &sf.course {
        eprintln!("    · course: {course}");
    }
    if let Some(recipe) = &sf.recipe {
        eprintln!("    · recipe: {recipe}");
    }
    if let Some(stage) = &sf.stage {
        eprintln!("    · stage: {stage}");
    }
    if let Some(ingredient) = &sf.ingredient {
        eprintln!("    · ingredient: {ingredient}");
    }
}

#[cfg(test)]
mod external_subcommand_tests {
    //! ADR 0083 — the cargo-style external-subcommand seam. `blut <cmd>` with no
    //! built-in match execs `blut-<cmd>` from PATH. These pin the two
    //! fail-closed guards without needing a real sidecar on PATH.
    use super::run_external;

    #[test]
    fn rejects_path_traversal_names() {
        for bad in ["../evil", "a/b", "..", "sub\\dir"] {
            let err = run_external(vec![bad.to_string()])
                .expect_err("a name with a path separator or `..` must be rejected");
            assert!(
                err.to_string().contains("unknown subcommand"),
                "expected traversal rejection for {bad:?}, got: {err}"
            );
        }
    }

    #[test]
    fn empty_argv_is_an_error() {
        let err = run_external(vec![]).expect_err("empty external subcommand must error");
        assert!(err.to_string().contains("empty external subcommand"));
    }

    #[test]
    fn a_name_with_no_program_is_an_unknown_command() {
        // No `blut-<name>` on PATH: an unknown command (POL-discover), never a
        // silent no-op and never a "sidecar could not be executed".
        let err = run_external(vec!["nonexistent-program-xyz".to_string()])
            .expect_err("a missing program must be a hard error, never a silent no-op");
        let msg = err.to_string();
        assert!(
            msg.contains("unknown subcommand `nonexistent-program-xyz`")
                && !msg.contains("could not be executed")
                && !msg.contains("sidecar"),
            "{msg}"
        );
    }
}

#[cfg(test)]
mod policy_cron_hint_tests {
    use super::{Cli, policy_cron_hint};
    use clap::Parser;

    /// The suggested cron line must call verbs that exist: it used to run
    /// `blut auto`, which is not a subcommand.
    #[test]
    fn the_cron_line_names_real_verbs_and_quotes_paths() {
        let hint = policy_cron_hint("/opt/my tools/blut", "/var/log/a b.log", None);
        assert!(!hint.contains(" auto "), "{hint}");
        assert!(
            hint.contains("'/opt/my tools/blut' schedule sensor eval auto-train-policy"),
            "{hint}"
        );
        assert!(hint.contains("'/var/log/a b.log'"), "{hint}");
        assert!(
            Cli::try_parse_from(["blut", "schedule", "sensor", "eval", "auto-train-policy"])
                .is_ok()
        );
        assert!(
            crate::sensor::registry()
                .iter()
                .any(|s| s.name() == "auto-train-policy")
        );
    }

    /// E2E regression: with `$BLUT_TRAIN_POLICY` set, the printed cron line
    /// evaluated the DEFAULT policy, because cron does not inherit the variable.
    #[test]
    fn the_cron_line_carries_a_policy_override() {
        let hint = policy_cron_hint("blut", "/l.log", Some("/srv/my policy.toml"));
        assert!(
            hint.contains("BLUT_TRAIN_POLICY='/srv/my policy.toml' blut schedule sensor eval"),
            "{hint}"
        );
    }
}

#[cfg(test)]
mod resume_marker_tests {
    use super::RecipeMarker;

    /// Resuming a job launched from a plan file failed with a bare
    /// "No such file or directory".
    #[test]
    fn resuming_a_plan_file_job_says_why_it_cannot() {
        let td = tempfile::tempdir().unwrap();
        let err = RecipeMarker::read_from(td.path())
            .err()
            .expect("no marker")
            .to_string();
        assert!(err.contains("launched from a plan file"), "{err}");
    }
}

#[cfg(test)]
mod artifact_inspect_tests {
    use super::{InspectTarget, inspect_target};
    use crate::framework::lineage::ArtifactRecord;

    fn rec(job: &str, byte: u8) -> ArtifactRecord {
        let meta = serde_json::from_value(serde_json::json!({
            "kind": "k",
            "schema": 1,
            "content_id": format!("{byte:02x}").repeat(32),
            "identity_scheme": "abir-content-id-v1",
            "produced_by_stage": "s",
            "produced_at_unix_secs": 0,
        }))
        .unwrap();
        ArtifactRecord {
            meta,
            sidecar_path: std::path::PathBuf::from(format!(
                "/j/{job}/stages/0-s/output.metadata.json"
            )),
            job_id: job.into(),
        }
    }

    /// An artifact reused by later cache-hit jobs has one sidecar per job;
    /// `inspect` refused it as ambiguous even when given the full hash.
    #[test]
    fn the_same_content_in_several_jobs_is_one_artifact() {
        let recs = [
            rec("20261023-000001-0", 7),
            rec("20261023-000003-0", 7),
            rec("20261023-000002-0", 7),
        ];
        match inspect_target(&recs) {
            InspectTarget::One { record, also_in } => {
                assert_eq!(record.job_id, "20261023-000003-0", "newest job");
                assert_eq!(also_in, ["20261023-000001-0", "20261023-000002-0"]);
            }
            _ => panic!("same hash must resolve to one artifact"),
        }
        let mixed = [rec("a", 7), rec("b", 8)];
        assert!(matches!(
            inspect_target(&mixed),
            InspectTarget::Ambiguous(_)
        ));
        assert!(matches!(inspect_target(&[]), InspectTarget::None));
    }
}

#[cfg(test)]
mod small_cli_fix_tests {
    use super::{Cli, Command, PlanCommand, human_bytes};
    use clap::Parser;

    /// `cache prune` reported "pruned 0.00 GiB" after deleting 2778 bytes.
    #[test]
    fn small_sizes_are_not_rounded_to_zero() {
        assert_eq!(human_bytes(2778), "2.71 KiB");
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(3 << 30), "3.00 GiB");
    }

    /// `plan inspect <recipe>` demanded `--args` where `recipe run` defaults
    /// it to `{}`.
    #[test]
    fn plan_inspect_args_default_to_an_empty_object() {
        let cli = Cli::try_parse_from(["blut", "plan", "inspect", "r"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Plan { cmd: PlanCommand::Inspect { args, .. } }) if args == "{}"
        ));
    }
}

#[cfg(test)]
mod default_tenant_tests {
    use super::{Cli, Command, PlanCommand, RecipeCommand};
    use clap::Parser;

    fn plan_tenant(argv: &[&str]) -> String {
        match Cli::try_parse_from(argv).unwrap().command {
            Some(Command::Plan {
                cmd:
                    PlanCommand::Publish { tenant, .. }
                    | PlanCommand::Promote { tenant, .. }
                    | PlanCommand::Rollback { tenant, .. }
                    | PlanCommand::History { tenant, .. }
                    | PlanCommand::Run { tenant, .. },
            }) => tenant,
            other => panic!("unexpected {other:?}"),
        }
    }

    /// `plan publish`/`promote` defaulted to `shared` while `recipe declare`
    /// resolved and ran under `default`, so the documented publish → promote →
    /// `recipe declare registry://plan@prod --run` path found no pointer.
    #[test]
    fn every_plan_verb_defaults_to_the_tenant_recipe_declare_uses() {
        let declare = match Cli::try_parse_from(["blut", "recipe", "declare", "x.json"])
            .unwrap()
            .command
        {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { tenant, .. },
            }) => tenant,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(declare, "default");
        let p = "registry://plan@prod";
        for argv in [
            &["blut", "plan", "publish", "x.json"][..],
            &["blut", "plan", "promote", "abc", p],
            &["blut", "plan", "rollback", p],
            &["blut", "plan", "history", p],
            &["blut", "plan", "run", "x.json"],
        ] {
            assert_eq!(plan_tenant(argv), declare, "{argv:?}");
        }
    }
}

#[cfg(test)]
mod plan_registry_input_tests {
    use super::{PlanCommand, run_plan_cmd, toy_plan};

    struct RegistryDbEnv(Option<std::ffi::OsString>);
    impl RegistryDbEnv {
        fn set(path: &std::path::Path) -> Self {
            let previous = std::env::var_os("BLUT_REGISTRY_DB");
            // SAFETY: the caller holds TEST_ENV_LOCK for this guard's lifetime.
            unsafe { std::env::set_var("BLUT_REGISTRY_DB", path) };
            Self(previous)
        }
    }
    impl Drop for RegistryDbEnv {
        fn drop(&mut self) {
            // SAFETY: TEST_ENV_LOCK is still held by the caller.
            unsafe {
                match self.0.take() {
                    Some(value) => std::env::set_var("BLUT_REGISTRY_DB", value),
                    None => std::env::remove_var("BLUT_REGISTRY_DB"),
                }
            }
        }
    }

    fn write_spec(dir: &std::path::Path, n: u32) -> std::path::PathBuf {
        let path = dir.join(format!("spec-{n}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(&toy_plan::spec_with("toy", n)).unwrap(),
        )
        .unwrap();
        path
    }

    /// `plan publish --tenant` stored any string; a deployment published
    /// under `a b` could never be resolved by a run. It is validated like
    /// every other tenant input, and stored in canonical form.
    // The env lock spans the awaited command: it reads BLUT_REGISTRY_DB.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn plan_publish_refuses_an_invalid_tenant() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let db = td.path().join("registry.db");
        let _env = RegistryDbEnv::set(&db);
        let reg = toy_plan::registry();
        let spec = write_spec(td.path(), 1);
        for bad in ["a b", "../x", "a/b/c", "x/", ".hidden"] {
            let err = run_plan_cmd(
                &reg,
                PlanCommand::Publish {
                    spec: spec.clone(),
                    tenant: bad.into(),
                    json: false,
                },
            )
            .await
            .expect_err(bad);
            assert!(
                err.to_string().contains("invalid --tenant"),
                "{bad:?}: {err}"
            );
        }
        let conn = crate::registry_db::open_at(&db).unwrap();
        let fp = crate::registry_db::fingerprint(&toy_plan::spec_with("toy", 1));
        assert_eq!(
            crate::registry_db::get_deployment(&conn, &fp).unwrap(),
            None
        );
        run_plan_cmd(
            &reg,
            PlanCommand::Publish {
                spec,
                tenant: " lab/vision ".into(),
                json: false,
            },
        )
        .await
        .unwrap();
        let stored = crate::registry_db::get_deployment(&conn, &fp)
            .unwrap()
            .unwrap();
        assert_eq!(stored.tenant, "lab/vision");
    }

    /// `plan promote` needed the full fingerprint while other commands take
    /// prefixes. A unique prefix resolves; an ambiguous one is refused.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn plan_promote_takes_an_unambiguous_fingerprint_prefix() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let db = td.path().join("registry.db");
        let _env = RegistryDbEnv::set(&db);
        let reg = toy_plan::registry();
        // 17 distinct deployments: at least two share a first hex digit.
        let mut fps = Vec::new();
        for n in 0..17 {
            run_plan_cmd(
                &reg,
                PlanCommand::Publish {
                    spec: write_spec(td.path(), n),
                    tenant: "default".into(),
                    json: false,
                },
            )
            .await
            .unwrap();
            fps.push(crate::registry_db::fingerprint(&toy_plan::spec_with(
                "toy", n,
            )));
        }
        let shortest_unique = |fp: &str| {
            (1..=fp.len())
                .map(|len| &fp[..len])
                .find(|prefix| fps.iter().filter(|o| o.starts_with(prefix)).count() == 1)
                .unwrap()
                .to_string()
        };
        let promote = |fingerprint: String| {
            run_plan_cmd(
                &reg,
                PlanCommand::Promote {
                    fingerprint,
                    pointer: "registry://plan@prod".into(),
                    tenant: "default".into(),
                    json: false,
                },
            )
        };
        let pointer = || {
            let conn = crate::registry_db::open_at(&db).unwrap();
            crate::registry_db::resolve_pointer(&conn, "default", "prod")
                .unwrap()
                .expect("pointer")
        };

        let target = fps[3].clone();
        promote(shortest_unique(&target)).await.unwrap();
        assert_eq!(pointer(), target);
        promote(shortest_unique(&fps[5]).to_ascii_uppercase())
            .await
            .unwrap();
        assert_eq!(pointer(), fps[5]);
        promote(fps[7].clone()).await.unwrap();
        assert_eq!(pointer(), fps[7]);

        let shared = fps
            .iter()
            .find_map(|fp| {
                let first = &fp[..1];
                (fps.iter().filter(|o| o.starts_with(first)).count() > 1).then(|| first.to_string())
            })
            .expect("pigeonhole: 17 fingerprints over 16 hex digits");
        let err = promote(shared).await.expect_err("an ambiguous prefix");
        assert!(err.to_string().contains("ambiguous"), "{err}");
        for bad in ["", "zz", "%", "ab_"] {
            assert!(promote(bad.into()).await.is_err(), "{bad:?}");
        }
        assert_eq!(pointer(), fps[7], "a refused promote moves nothing");
    }
}

#[cfg(test)]
mod cache_prune_cap_tests {
    use super::resolve_prune_cap_gb;

    /// `--max-gb=-1` and `--max-gb NaN` cast to a 0-byte cap and emptied the
    /// whole shared cache.
    #[test]
    fn a_negative_or_non_finite_cap_is_refused() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let err = resolve_prune_cap_gb(Some(bad), None).expect_err("must refuse");
            assert!(err.to_string().contains("--max-gb"), "{err}");
        }
        assert_eq!(resolve_prune_cap_gb(Some(0.0), None).unwrap(), 0.0);
        assert_eq!(resolve_prune_cap_gb(Some(12.5), None).unwrap(), 12.5);
    }

    /// A garbage `$BLUT_CACHE_MAX_GB` quietly meant 50 GiB; the flag still
    /// wins over the variable, and no setting at all is the 50 GiB default.
    #[test]
    fn the_env_cap_is_validated_and_the_flag_wins() {
        let var = |name: &str, v: &str| Some((name.to_string(), std::ffi::OsString::from(v)));
        let err =
            resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", "fifty")).expect_err("must refuse");
        assert!(err.to_string().contains("BLUT_CACHE_MAX_GB"), "{err}");
        let err =
            resolve_prune_cap_gb(None, var("LAMU_CACHE_MAX_GB", "fifty")).expect_err("must refuse");
        assert!(err.to_string().contains("LAMU_CACHE_MAX_GB"), "{err}");
        assert!(resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", "-3")).is_err());
        assert_eq!(
            resolve_prune_cap_gb(None, var("BLUT_CACHE_MAX_GB", " 7 ")).unwrap(),
            7.0
        );
        assert_eq!(
            resolve_prune_cap_gb(Some(1.0), var("BLUT_CACHE_MAX_GB", "fifty")).unwrap(),
            1.0
        );
        assert_eq!(resolve_prune_cap_gb(None, None).unwrap(), 50.0);
    }
}

#[cfg(test)]
mod registry_completion_cli_tests {
    use super::{
        CatalogCommand, Cli, Command, DatasetCommand, DatasetIngestCommand, ModelCommand,
        PlanCommand, RecipeCommand, RecipeMarker, ensure_resume_registry_snapshot,
    };
    use crate::exp::actor::governed_aliases;
    use clap::Parser;
    use std::time::Duration;

    #[test]
    fn dataset_namespace_and_compare_parse_as_builtins() {
        let ingest = Cli::try_parse_from(["blut", "dataset", "ingest", "list"]).unwrap();
        assert!(matches!(
            ingest.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Ingest {
                    cmd: DatasetIngestCommand::List { json: false }
                }
            })
        ));

        let dataset = Cli::try_parse_from([
            "blut",
            "dataset",
            "pin",
            "raw",
            "dataset://corpus@v3",
            "--tenant",
            "research/dev",
        ])
        .unwrap();
        assert!(matches!(
            dataset.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Pin { source, uri, tenant, json: false }
            }) if source == "raw" && uri == "dataset://corpus@v3" && tenant == "research/dev"
        ));

        let catalog =
            Cli::try_parse_from(["blut", "dataset", "catalog", "search", "fs:256", "--json"])
                .unwrap();
        assert!(matches!(
            catalog.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Catalog {
                    cmd: CatalogCommand::Search {
                        query,
                        cloud: false,
                        json: true
                    }
                }
            }) if query == "fs:256"
        ));

        let licences = Cli::try_parse_from([
            "blut", "dataset", "licences", "corpus", "--allow", "CC0-1.0", "--allow", "MIT",
        ])
        .unwrap();
        assert!(matches!(
            licences.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Licences { dataset, allow, tenant, json: false }
            }) if dataset == "corpus" && allow == ["CC0-1.0", "MIT"] && tenant == "default"
        ));
        let spelled = Cli::try_parse_from(["blut", "dataset", "licenses", "corpus"]).unwrap();
        assert!(matches!(
            spelled.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Licences { .. }
            })
        ));

        let added = Cli::try_parse_from([
            "blut",
            "dataset",
            "ingest",
            "add",
            "corpus",
            "corpus.jsonl",
            "--source",
            "lichess=CC0-1.0",
            "--source",
            "book=LicenseRef-pd",
        ])
        .unwrap();
        assert!(matches!(
            added.command,
            Some(Command::Dataset {
                cmd: DatasetCommand::Ingest {
                    cmd: DatasetIngestCommand::Add { sources, .. }
                }
            }) if sources == ["lichess=CC0-1.0", "book=LicenseRef-pd"]
        ));

        let compare = Cli::try_parse_from([
            "blut",
            "compare",
            "--by",
            "recipe",
            "train",
            "--tenant",
            "research/dev",
        ])
        .unwrap();
        assert!(matches!(
            compare.command,
            Some(Command::Compare { runs, by: super::CompareBy::Recipe, tenant, json: false, .. })
                if runs == ["train"] && tenant == "research/dev"
        ));

        let recipe = Cli::try_parse_from([
            "blut",
            "recipe",
            "run",
            "codec-train",
            "--experiment",
            "campaign-a",
        ])
        .unwrap();
        assert!(matches!(
            recipe.command,
            Some(Command::Recipe {
                cmd: RecipeCommand::Run {
                    experiment: Some(name),
                    ..
                }
            }) if name == "campaign-a"
        ));
    }

    #[test]
    fn every_dataset_verb_parses_below_the_canonical_namespace() {
        let cases: &[&[&str]] = &[
            &["blut", "dataset", "ingest", "list"],
            &[
                "blut",
                "dataset",
                "ingest",
                "add",
                "raw",
                "recording.edf",
                "--kind",
                "edf",
                "--n-examples",
                "1",
                "--metadata",
                "{}",
            ],
            &["blut", "dataset", "ingest", "rm", "raw"],
            &["blut", "dataset", "ingest", "show", "raw"],
            &["blut", "dataset", "pin", "raw", "dataset://tuh@v3"],
            &["blut", "dataset", "resolve", "dataset://tuh@v3", "--json"],
            &["blut", "dataset", "catalog", "rebuild"],
            &[
                "blut",
                "dataset",
                "catalog",
                "search",
                "modality:eeg",
                "--cloud",
                "--json",
            ],
            &["blut", "dataset", "catalog", "show", "tuh@v3", "--json"],
            &["blut", "dataset", "catalog", "tag", "tuh@v3", "verified"],
        ];
        for args in cases {
            Cli::try_parse_from(*args)
                .unwrap_or_else(|error| panic!("canonical dataset route {args:?}: {error}"));
        }
    }

    #[test]
    fn governed_model_promotion_has_a_finite_default_timeout() {
        let cli = Cli::try_parse_from([
            "blut",
            "model",
            "promote",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "model://encoder@prod",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Model {
                cmd: ModelCommand::Promote { gate_timeout, tenant, .. }
            }) if gate_timeout == Duration::from_secs(300) && tenant == "default"
        ));
    }

    #[test]
    fn plan_resume_sync_io_is_explicit_and_defaults_false() {
        let default = Cli::try_parse_from(["blut", "plan", "resume", "job-1"]).unwrap();
        assert!(matches!(
            default.command,
            Some(Command::Plan {
                cmd: PlanCommand::Resume { sync_io: false, .. }
            })
        ));
        let forced = Cli::try_parse_from(["blut", "plan", "resume", "job-1", "--sync-io"]).unwrap();
        assert!(matches!(
            forced.command,
            Some(Command::Plan {
                cmd: PlanCommand::Resume { sync_io: true, .. }
            })
        ));
    }

    /// `plan run` must expose the same execution switches `recipe run` does.
    /// A verb that can only run one way is a verb people work around.
    #[test]
    fn plan_run_parses_its_execution_switches() {
        let cli = Cli::try_parse_from([
            "blut",
            "plan",
            "run",
            "/tmp/spec.json",
            "--no-cache",
            "--sync-io",
            "--shared-cache",
            "--tenant",
            "restricted",
        ])
        .unwrap();
        let Some(Command::Plan {
            cmd:
                PlanCommand::Run {
                    spec,
                    shared_cache,
                    no_cache,
                    sync_io,
                    tenant,
                    dry_run,
                    ..
                },
        }) = cli.command
        else {
            panic!("plan run did not parse");
        };
        assert_eq!(spec, std::path::PathBuf::from("/tmp/spec.json"));
        assert!(shared_cache && no_cache && sync_io);
        assert_eq!(tenant, "restricted");
        assert!(
            !dry_run,
            "dry_run must be opt-in — a run that silently did not run is worse than one that failed"
        );
    }

    /// `--force` is the alias `recipe run` accepts, and someone who learned it
    /// there will type it here.
    #[test]
    fn plan_run_accepts_the_force_alias_for_no_cache() {
        let cli = Cli::try_parse_from(["blut", "plan", "run", "s.json", "--force"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Plan {
                cmd: PlanCommand::Run { no_cache: true, .. }
            })
        ));
    }

    /// The default tenant must be one the quota policy actually admits, and
    /// must never be a clinical namespace: a run that silently defaulted to
    /// `restricted` would put ordinary work under the ADR 0061 boundary.
    #[test]
    fn plan_run_defaults_to_the_quota_policy_tenant_not_the_registry_one() {
        let cli = Cli::try_parse_from(["blut", "plan", "run", "s.json"]).unwrap();
        let Some(Command::Plan {
            cmd: PlanCommand::Run { tenant, .. },
        }) = cli.command
        else {
            panic!("plan run did not parse");
        };
        // `default`, the quota-policy tenant — deliberately NOT
        // `registry_db::SHARED_TENANT`. This assertion used to name the latter,
        // and agreed with a default that made every run fail admission: the
        // test encoded the bug rather than catching it.
        assert_eq!(tenant, "default");
    }

    #[test]
    fn governed_alias_override_can_only_widen_prod_boundary() {
        assert_eq!(governed_aliases(None), vec!["prod"]);
        assert_eq!(governed_aliases(Some("")), vec!["prod"]);
        assert_eq!(governed_aliases(Some("staging")), vec!["prod", "staging"]);
        assert_eq!(
            governed_aliases(Some("staging,prod,canary,staging")),
            vec!["prod", "staging", "canary"]
        );
    }

    #[test]
    fn recipe_marker_preserves_source_handles_and_reads_legacy_markers() {
        let marker = RecipeMarker {
            name: "train".into(),
            args: serde_json::json!({"data":"/verified/data.jsonl"}),
            source_args: Some(serde_json::json!({"data":"dataset://train@v1"})),
            resolved_handles: crate::registry_args::ResolvedHandles {
                models: vec![],
                datasets: vec![crate::dataset_registry::DatasetResolution {
                    tenant: "research/dev".into(),
                    name: "train".into(),
                    version: "v1".into(),
                    dataset_id: "ds-1".into(),
                    source_name: "train-source".into(),
                    source_path: std::path::PathBuf::from("/verified/data.jsonl"),
                    manifest_sha256: "c".repeat(64),
                    kind: "dataset.jsonl".into(),
                    clinical: false,
                    pinned_at: 1,
                }],
            },
            launcher: Some("slurm".into()),
        };
        let encoded = serde_json::to_value(&marker).unwrap();
        assert_eq!(encoded["source_args"]["data"], "dataset://train@v1");
        // The digest the path cannot carry must survive a round-trip.
        assert_eq!(
            encoded["resolved_handles"]["datasets"][0]["manifest_sha256"],
            "c".repeat(64)
        );
        let round_tripped: RecipeMarker = serde_json::from_value(encoded).unwrap();
        assert_eq!(round_tripped.resolved_handles, marker.resolved_handles);
        // Resume must place stages where the run did.
        assert_eq!(round_tripped.launcher.as_deref(), Some("slurm"));
        assert!(ensure_resume_registry_snapshot(&marker, &marker.args).is_ok());
        assert!(
            ensure_resume_registry_snapshot(
                &marker,
                &serde_json::json!({"data":"/verified/other.jsonl"}),
            )
            .is_err(),
            "a moved mutable registry pointer must not change a resumed run"
        );

        let legacy: RecipeMarker = serde_json::from_value(serde_json::json!({
            "name":"train",
            "args":{"data":"/legacy/data.jsonl"}
        }))
        .unwrap();
        assert!(legacy.source_args.is_none());
        assert!(
            legacy.resolved_handles.is_empty(),
            "a marker written before resolved_handles existed must still load"
        );
        assert!(
            legacy.launcher.is_none(),
            "a marker written before the launcher was recorded resumes locally"
        );

        // A URI-free run serialises no empty scaffolding.
        let plain = RecipeMarker {
            name: "train".into(),
            args: serde_json::json!({"epochs": 3}),
            source_args: Some(serde_json::json!({"epochs": 3})),
            resolved_handles: crate::registry_args::ResolvedHandles::default(),
            launcher: None,
        };
        let encoded_plain = serde_json::to_value(&plain).unwrap();
        assert!(encoded_plain.get("resolved_handles").is_none());
        assert!(encoded_plain.get("launcher").is_none());
    }
}

#[cfg(test)]
mod chain_preservation_tests {
    //! ADR 0072 A2 regression pin. The three `run_plan_cmd`/`run_hpo`/
    //! `launch_compiled_plan` sites used to do
    //! `Err(anyhow!("plan execution failed: {e}"))` — Display-interpolating
    //! `e` into a FRESH `anyhow!()` erases `e` as the
    //! new error's `source()`, so nothing downstream can downcast back to the
    //! `StageFailure` a cookbook stage attached. The fix wraps with
    //! `anyhow::Error::from(e).context(...)` instead, which preserves `e` as
    //! the source. Reconstruct the exact chain the real code produces —
    //! `StageFailure::into_error` → `StageError::Backend` →
    //! `PlanError::StageFailed` → the cli.rs `.context()` wrap — and assert
    //! the `StageFailure`, with every field, survives to the top.
    use crate::framework::error::{PlanError, StageError};
    use crate::framework::{FaultOrigin, Severity, StageFailure};

    fn sample_stage_failure() -> StageFailure {
        StageFailure {
            course: Some("train".to_string()),
            recipe: Some("train_joint".to_string()),
            ingredient: Some("encoder".to_string()),
            ..StageFailure::new("E_ROUNDTRIP", "eagle")
                .severity(Severity::Critical)
                .origin(FaultOrigin::External)
                .stage("eagle_decode")
                .context("ch", "4")
        }
    }

    /// Build the exact chain `run_plan_cmd`/`run_recipe` produce on a stage
    /// failure, ending with the (now-fixed) cli.rs wrap.
    fn wrapped_chain(sf: StageFailure) -> anyhow::Error {
        let backend_err = sf.into_error("decode(encode(x)) != x: first diff at sample 1847");
        let stage_err = StageError::Backend(backend_err);
        let plan_err = PlanError::StageFailed {
            idx: 2,
            stage: "eagle_decode".to_string(),
            source: stage_err,
        };
        // The cli.rs fix (was: `anyhow!("plan execution failed: {e}")`).
        anyhow::Error::from(plan_err).context("plan execution failed")
    }

    #[test]
    fn stage_failure_survives_the_cli_context_wrap() {
        let original = sample_stage_failure();
        let final_err = wrapped_chain(original.clone());

        // Top-level message still reads as before (context wrap didn't
        // regress the user-facing text).
        assert_eq!(final_err.to_string(), "plan execution failed");

        // The regression pin: `e` must still be downcastable out of the
        // chain — this is exactly what `print_stage_failure_detail` and
        // any future `blut results --errors`-style tooling rely on.
        let found = final_err
            .chain()
            .find_map(|cause| cause.downcast_ref::<StageFailure>())
            .expect("StageFailure must survive the .context() wrap — chain-preservation regressed");

        assert_eq!(found.code, original.code);
        assert_eq!(found.domain, original.domain);
        assert_eq!(found.severity, original.severity);
        assert_eq!(found.origin, original.origin);
        assert_eq!(found.course, original.course);
        assert_eq!(found.recipe, original.recipe);
        assert_eq!(found.ingredient, original.ingredient);
        assert_eq!(found.stage, original.stage);
        assert_eq!(found.context, original.context);
    }

    #[test]
    fn print_stage_failure_detail_finds_it_via_the_same_chain_walk() {
        // Exercises the actual production helper (not a reimplementation) —
        // it must not panic, and its internal `.chain().find_map(...)` must
        // resolve to `Some` for this chain (verified indirectly: calling it
        // is safe and it's a pure eprintln sink with no other observable
        // side effect to assert on here).
        let final_err = wrapped_chain(sample_stage_failure());
        super::print_stage_failure_detail(&final_err);
    }
}

/// Marker file written next to `args.json` so `plan resume` can
/// look up which recipe to re-compile. Kept distinct from
/// `args.json` (which holds the recipe-args payload only) so the
/// shape stays simple: one record per concern.
#[derive(serde::Serialize, serde::Deserialize)]
struct RecipeMarker {
    name: String,
    /// Resolved args used to compile this exact run. Kept for backward
    /// compatibility and for an auditable launch snapshot.
    args: serde_json::Value,
    /// Original user args, including immutable registry handles. New markers
    /// always carry this so resume can re-resolve/revalidate live dataset bytes
    /// before recompiling. Older markers deserialize with `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_args: Option<serde_json::Value>,
    /// What each `dataset://` handle resolved to, captured at resolution time.
    ///
    /// `source_args` records which handle was asked for and `args` records the
    /// path that came back; only this records **at which bytes**, which is the
    /// part an audit actually needs — a path is not evidence. Resolution had
    /// already re-hashed those bytes and refused on drift; without this the
    /// proof was discarded at the moment of substitution. Empty for URI-free
    /// runs and for markers written before this field existed.
    #[serde(
        default,
        skip_serializing_if = "crate::registry_args::ResolvedHandles::is_empty"
    )]
    resolved_handles: crate::registry_args::ResolvedHandles,
    /// The `--launcher` the run used, so `plan resume` places stages where the
    /// run did. Markers written before this field existed resume locally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    launcher: Option<String>,
}

impl RecipeMarker {
    fn write_to(&self, job_dir: &std::path::Path) -> Result<()> {
        let path = job_dir.join("recipe.json");
        let body = serde_json::to_vec_pretty(self).context("serialize recipe marker")?;
        std::fs::write(&path, body)
            .with_context(|| format!("write recipe marker {}", path.display()))?;
        Ok(())
    }
    fn read_from(job_dir: &std::path::Path) -> Result<Self> {
        let path = job_dir.join("recipe.json");
        // A plan launched from a file (`recipe declare --run`, `plan run`)
        // writes no marker on purpose: there is no registry recipe to
        // re-compile. The bare ENOENT this produced did not say that.
        if !path.exists() {
            return Err(anyhow!(
                "job {} cannot be resumed: it was launched from a plan file \
                 (`recipe declare --run` or `plan run`), not a registry recipe, so \
                 there is nothing to re-compile. Launch the file again.",
                job_dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            ));
        }
        let body = std::fs::read(&path)
            .with_context(|| format!("read recipe marker {}", path.display()))?;
        serde_json::from_slice(&body).context("parse recipe marker")
    }
}

async fn run_plan_cmd(reg: &crate::framework::Catalog, cmd: PlanCommand) -> Result<()> {
    use crate::framework::{CacheHandle, ExecCtx};
    // Recipes resolve via the caller-supplied cookbook catalog.
    match cmd {
        PlanCommand::Resume {
            id,
            shared_cache,
            sync_io,
            json: true,
        } => {
            let job = crate::jobs::resolve_job_id(&id).ok();
            let result = Box::pin(run_plan_cmd(
                reg,
                PlanCommand::Resume {
                    id,
                    shared_cache,
                    sync_io,
                    json: false,
                },
            ))
            .await;
            // The job existed before the resume: name it even when the
            // resume was refused.
            let state = job.as_deref().and_then(|j| crate::jobs::read_state(j).ok());
            json_out::RunResult {
                state: match (&result, state) {
                    (_, Some(state)) => state.as_str(),
                    (Ok(()), None) => crate::jobs::JobState::Done.as_str(),
                    (Err(_), None) => "not_started",
                },
                job_id: job,
                error: result.as_ref().err().map(|e| format!("{e:#}")),
            }
            .emit()?;
            result
        }
        PlanCommand::Resume {
            id,
            shared_cache,
            sync_io,
            json: false,
        } => {
            let job_id = crate::jobs::resolve_job_id(&id).with_context(|| {
                format!("resolve job id '{id}' (ambiguous prefix or missing job)")
            })?;
            // Resuming a job that is still executing would run a second
            // executor in the same job dir, and the old code then marked the
            // live job `failed` when the scheduler lock refused. A Slurm job
            // or a systemd unit its stage started survives the BLUT process
            // that started it; resuming next to it would put two trainers on
            // one job's work.
            if let Some(why) = crate::jobs::resume_blocker(&job_id) {
                return Err(anyhow!(why));
            }
            let job_dir =
                paths::job_dir(&job_id).with_context(|| format!("resolve job dir for {job_id}"))?;
            let marker = match RecipeMarker::read_from(&job_dir) {
                Ok(marker) => marker,
                // A `plan run` or `blut run` job records its PlanSpec instead.
                Err(err) if job_dir.join("planspec.json").is_file() => {
                    return plan_resume_spec::resume(reg, &job_id, &job_dir, err).await;
                }
                Err(err) => return Err(err),
            };
            let launch = launch_options::LaunchOptions::from_persisted(&job_dir)?
                .unwrap_or_default()
                .resolve()?;
            let tenant = crate::jobs::read_tenant(&job_id)
                .with_context(|| format!("read tenant for {job_id}"))?;
            let source_args = marker.source_args.as_ref().unwrap_or(&marker.args).clone();
            // Resume where the run ran: a multi-node Slurm job resumed locally
            // would fail at the first distributed stage, after re-running
            // nothing useful.
            let launch_target: crate::config::launcher::LaunchTarget = marker
                .launcher
                .as_deref()
                .unwrap_or("local")
                .parse()
                .map_err(|e| anyhow!("job {job_id} records an unknown launcher: {e}"))?;
            crate::config::launcher::check_launcher_env(launch_target)
                .map_err(|e| anyhow!("--launcher {}: {e}", launch_target.as_str()))?;
            if launch_target == crate::config::launcher::LaunchTarget::K8s {
                return Err(anyhow!(crate::config::k8s_cluster::refuse_surface(
                    "`plan resume` of a k8s job"
                )));
            }
            if launch_target == crate::config::launcher::LaunchTarget::Cloud {
                // A cloud job resumes on the cloud queue: its finished stages
                // are cache hits, the rest are submitted again. Not while a
                // stage it submitted is still queued or running.
                crate::config::launcher::check_cloud_launch(&format!("`plan resume` of {job_id}"))
                    .map_err(|e| anyhow!("{e}"))?;
                #[cfg(feature = "cloud")]
                if let Some(why) = crate::cloud::records::resume_blocker(&job_id, &job_dir).await {
                    return Err(anyhow!(why));
                }
            } else {
                // A job recorded with p2p ran here before that was refused;
                // resuming it "as it was run" would repeat the claim.
                crate::config::launcher::check_launcher_placeable(
                    launch_target,
                    &format!(
                        "`plan resume` of {job_id}, which recorded it but ran on this machine \
                         (start it again with `recipe run {}`)",
                        marker.name
                    ),
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
            if launch_target != crate::config::launcher::LaunchTarget::Local {
                eprintln!(
                    "resuming {job_id} with --launcher {} (as it was run)",
                    launch_target.as_str()
                );
            }
            let args =
                crate::registry_args::resolve_recipe_args(source_args, &tenant, launch_target)
                    .map_err(|e| anyhow!("registry arg revalidation: {e}"))?;
            ensure_resume_registry_snapshot(&marker, &args)?;
            let r = recipe::lookup_recipe(reg, &marker.name)?;
            let plan = (r.compile_fn)(args.clone()).map_err(|e| anyhow!("recipe compile: {e}"))?;
            let tenant_admission =
                crate::broker::tenant_quota::TenantAdmission::prepare(tenant.clone())
                    .map_err(|e| anyhow!("tenant admission: {e}"))?;
            let snapshot = tenant_admission.snapshot();
            let declared = plan.max_declared_envelope();
            let admitted_workers =
                admitted_workers_for(&marker.name, &args, declared.as_ref(), snapshot);
            let admitted_batch_size = admitted_workers.and_then(|workers| {
                admitted_batch_size_for(&marker.name, &args, declared.as_ref(), workers, snapshot)
            });
            let warm = warm_context(&args);
            let tuned = admitted_workers.map(|w| (w, admitted_batch_size));
            let mut footprint = footprint_or_floor(
                plan_footprint_declared(declared.as_ref(), &marker.name, tuned, warm),
                &marker.name,
            )?;

            let mut ctx = launch.apply(ExecCtx::new(job_dir.clone()));
            ctx = ctx
                .with_tenant(tenant.clone())
                .with_sync_io(sync_io)
                .with_launch_target(launch_target);
            if let Some(budget) = tenant_admission
                .executor_budget_gib(crate::broker::admission::DEFAULT_FLOOR_GIB)
                .map_err(|e| anyhow!("tenant admission: {e}"))?
            {
                ctx = ctx.with_memory_budget(budget);
            }
            if let Some(workers) = admitted_workers {
                ctx = ctx.with_admitted_workers(workers);
            }
            if let Some(batch) = admitted_batch_size {
                ctx = ctx.with_admitted_batch_size(batch);
            }
            let (plan, prepared_footprint) = configure_training_io_admission(
                &format!("resume '{}'", marker.name),
                plan,
                &mut ctx,
                &args,
                admitted_workers,
                admitted_batch_size,
                footprint,
                snapshot,
                launch_target,
            )?;
            footprint = prepared_footprint;
            #[cfg(feature = "cloud")]
            let cloud = if launch_target == crate::config::launcher::LaunchTarget::Cloud {
                let (with_cloud, cloud) = cloud::install_cloud_launch(
                    reg,
                    ctx,
                    &job_dir,
                    &tenant,
                    &format!("`plan resume` of {job_id}"),
                )?;
                ctx = with_cloud;
                cloud.check_same_queue(&job_id, &job_dir)?;
                cloud.probe().await?;
                Some(cloud)
            } else {
                None
            };
            if shared_cache {
                match CacheHandle::default_global_path() {
                    Some(global) => {
                        std::fs::create_dir_all(&global).with_context(|| {
                            format!("create global cache dir {}", global.display())
                        })?;
                        let cache_handle = (*ctx.cache)
                            .clone()
                            .with_global(global)
                            .with_tenant(&tenant);
                        ctx.cache = std::sync::Arc::new(cache_handle);
                    }
                    None => eprintln!(
                        "warning: --shared-cache requested but no global cache \
                         path; falling back to job-local."
                    ),
                }
            }

            // Admission and the scheduler lock come BEFORE the job is marked
            // running: a resume refused here never started, so the job keeps
            // the state it had (a refused resume of a `done` job used to
            // rewrite it as `failed`).
            // A cloud job takes neither: its stages run on the workers.
            #[cfg(feature = "cloud")]
            let runs_here = cloud.is_none();
            #[cfg(not(feature = "cloud"))]
            let runs_here = true;
            // GPU lock — same arbitration as initial runs. Without
            // this, two resumes (or a resume + a fresh recipe run)
            // on the same machine could both touch the GPU.
            let launch_admission::LaunchGuards {
                reservation: _tenant_reservation,
                lock,
                ticker: _presence_ticker,
                supersede: _supersede,
            } = launch_admission::reserve_and_lock(launch_admission::LaunchLockRequest {
                runs_here,
                tenant_admission: &tenant_admission,
                footprint: &footprint,
                device_index: None,
                holder: format!("blut-resume:{job_id}"),
                job_id: &job_id,
                launch: &launch,
            })
            .map_err(|error| match error {
                launch_admission::LaunchLockError::Admission(reason) => {
                    anyhow!("resume '{}' admission refused: {reason}", marker.name)
                }
                launch_admission::LaunchLockError::Lock(e) => anyhow!("acquire_exclusive: {e}"),
            })?;

            // This attempt is `<job>~a<n>` (D12): its processes see that run,
            // and the ledger records it when the first launch was a run.
            let run_env = crate::run_record::resume_run(&job_id, &job_dir)
                .with_context(|| format!("record the resume of {job_id}"))?;
            ctx = ctx.with_run_env(run_env);
            crate::jobs::write_state(&job_id, JobState::Running)
                .with_context(|| format!("write Running state for {job_id}"))?;
            let _driver = crate::jobs::record_driver(&job_id);
            #[cfg(feature = "cloud")]
            if let Some(cloud) = &cloud {
                cloud.record(&job_dir)?;
            }
            // The same signal discipline as `recipe run`: Ctrl-C / SIGTERM
            // cancels the executor and kills the trainer groups, instead of
            // the default action killing blut and orphaning a setsid trainer.
            crate::python_kill::bind_current_job(job_id.clone());
            install_cancel_handler(ctx.cancel.clone());

            eprintln!("resuming {} ({})", marker.name, job_id);
            eprintln!("dir      {}", job_dir.display());
            if let Some(lock) = &lock {
                tracing::debug!("lock     {}", lock.path().display());
            }
            persist_plan_graph(&plan, &job_dir);
            let result = crate::framework::execute_plan(plan, ctx).await;
            #[cfg(feature = "cloud")]
            if let Some(cloud) = &cloud {
                cloud.sweep(&job_dir).await;
            }
            drop(lock);
            crate::python_kill::unbind_current_job();
            match result {
                Ok(r) => {
                    crate::run_record::finish_run(
                        &job_id,
                        JobState::Done,
                        &crate::run_record::OutcomeSrc::State,
                    )
                    .with_context(|| format!("write Done state for {job_id}"))?;
                    eprintln!(
                        "done — {} ingredients, {} cache hits, {} misses, elapsed {:?}",
                        r.n_stages, r.n_cache_hits, r.n_cache_misses, r.elapsed
                    );
                    if let Err(e) = crate::lineage_db::ingest_job(&job_id, &marker.name, "done") {
                        tracing::warn!("lineage index {job_id}: {e}");
                    }
                    Ok(())
                }
                Err(e) => {
                    let (state, outcome) = recipe::terminal_for_error(&e);
                    if let Err(se) = crate::run_record::finish_run(
                        &job_id,
                        state,
                        &crate::run_record::OutcomeSrc::Plan(&e),
                    ) {
                        tracing::warn!("write {outcome} state for {job_id}: {se}");
                    }
                    if let Err(ie) = crate::lineage_db::ingest_job(&job_id, &marker.name, outcome) {
                        tracing::warn!("lineage index {job_id}: {ie}");
                    }
                    // `.context()` (not `anyhow!("...: {e}")`) — preserves `e` as the
                    // source() of the new error, so a StageFailure buried in the
                    // PlanError→StageError chain survives to the top-level printer
                    // in `run()` (ADR 0072 A2).
                    Err(anyhow::Error::from(e).context("plan execution failed"))
                }
            }
        }
        PlanCommand::Inspect { name, args, json } => {
            let r = recipe::lookup_recipe(reg, &name)?;
            let raw: serde_json::Value = serde_json::from_str(&args)
                .with_context(|| format!("parse --args as JSON: {args}"))?;
            let plan = (r.compile_fn)(raw).map_err(|e| anyhow!("recipe compile: {e}"))?;
            if json {
                let graph = plan
                    .graph_structure()
                    .map_err(|e| anyhow!("plan graph: {e}"))?;
                return json_out::emit(
                    "blut.plan-graph/v1",
                    serde_json::json!({ "recipe": name, "graph": graph }),
                );
            }
            let rendered = plan
                .render_ascii()
                .map_err(|e| anyhow!("render plan: {e}"))?;
            print!("{rendered}");
            Ok(())
        }
        PlanCommand::Check { spec, json } => {
            let text = std::fs::read_to_string(&spec)
                .with_context(|| format!("read PlanSpec {}", spec.display()))?;
            // `recipes_registered` is reported on BOTH paths on purpose: a
            // refusal from a binary with an empty registry means "this build
            // has no cookbooks", not "your spec is wrong", and the caller
            // cannot tell those apart from the message alone.
            let recipes = reg.all().count();
            match plan_check::check(reg, &text) {
                Ok(ok) => {
                    if json {
                        json_out::emit(
                            PLAN_CHECK_SCHEMA,
                            serde_json::json!({
                                "accepted": true,
                                "spec": spec.to_string_lossy(),
                                "name": ok.spec.name,
                                "nodes": ok.spec.nodes.len(),
                                "edges": ok.spec.edges.len(),
                                "fingerprint": ok.fingerprint,
                                "recipes_registered": recipes,
                            }),
                        )?;
                    } else {
                        println!(
                            "accepted  {}  ({} nodes, {} edges)  fingerprint={}",
                            ok.spec.name,
                            ok.spec.nodes.len(),
                            ok.spec.edges.len(),
                            ok.fingerprint
                        );
                    }
                    Ok(())
                }
                Err(why) => {
                    // Machine verdict on stdout, human diagnostic on stderr
                    // via the returned error. A `--json` caller that only
                    // reads stdout still gets a parseable refusal instead of
                    // an empty stream plus a non-zero exit.
                    if json {
                        json_out::emit(
                            PLAN_CHECK_SCHEMA,
                            serde_json::json!({
                                "accepted": false,
                                "spec": spec.to_string_lossy(),
                                "error": why,
                                "recipes_registered": recipes,
                            }),
                        )?;
                    }
                    Err(anyhow!("{why}"))
                }
            }
        }
        PlanCommand::Run {
            spec,
            shared_cache,
            no_cache,
            sync_io,
            tenant,
            dry_run,
            launch,
            intent,
            json,
        } => {
            let launched = async {
                let text = std::fs::read_to_string(&spec)
                    .with_context(|| format!("read PlanSpec {}", spec.display()))?;
                // Cookbook nodes are lowered for the launch first, so the lowered
                // plan is what is checked, launched and kept for `plan resume`.
                cookbook::launch_plan_text(
                    reg,
                    text,
                    cookbook::SpecLaunch {
                        shared_cache,
                        no_cache,
                        sync_io,
                        tenant,
                        dry_run,
                        launch,
                        intent,
                        json,
                    },
                )
                .await
            }
            .await;
            json_out::finish(json, launched)
        }
        PlanCommand::Publish { spec, tenant, json } => {
            let tenant = parse_plan_tenant(&tenant)?;
            let text = std::fs::read_to_string(&spec)
                .with_context(|| format!("read PlanSpec {}", spec.display()))?;
            let plan_spec: crate::framework::plan_spec::PlanSpec =
                serde_json::from_str(&text).with_context(|| "parse PlanSpec JSON")?;
            let conn = crate::registry_db::open().map_err(|e| anyhow!("{e}"))?;
            let fp = crate::registry_db::publish(
                &conn,
                reg,
                &plan_spec,
                &acting_user(),
                &tenant,
                spec.to_str(),
                now_unix(),
            )
            .map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.plan-publish-result/v1",
                    serde_json::json!({ "fingerprint": fp, "tenant": tenant.to_string() }),
                );
            }
            println!("published {fp}  (tenant={tenant})");
            Ok(())
        }
        PlanCommand::Promote {
            fingerprint,
            pointer,
            tenant,
            json,
        } => {
            let tenant = parse_plan_tenant(&tenant)?;
            let name = crate::registry_db::parse_pointer_uri(&pointer)
                .ok_or_else(|| anyhow!("not a `registry://plan@<name>` URI: {pointer}"))?;
            let mut conn = crate::registry_db::open().map_err(|e| anyhow!("{e}"))?;
            // A prefix, as `plan check`/`publish` print and other commands
            // accept; it used to need the full 64-character fingerprint.
            let fingerprint = crate::registry_db::resolve_fingerprint(&conn, &fingerprint)
                .map_err(|e| anyhow!("{e}"))?;
            crate::registry_db::promote(&mut conn, &fingerprint, &tenant, name, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.plan-promote-result/v1",
                    serde_json::json!({
                        "pointer": format!("registry://plan@{name}"),
                        "fingerprint": fingerprint,
                        "tenant": tenant.to_string(),
                    }),
                );
            }
            println!("promoted {fingerprint} → registry://plan@{name}");
            Ok(())
        }
        PlanCommand::Rollback {
            pointer,
            tenant,
            json,
        } => {
            let tenant = parse_plan_tenant(&tenant)?;
            let name = crate::registry_db::parse_pointer_uri(&pointer)
                .ok_or_else(|| anyhow!("not a `registry://plan@<name>` URI: {pointer}"))?;
            let mut conn = crate::registry_db::open().map_err(|e| anyhow!("{e}"))?;
            let prev = crate::registry_db::rollback(&mut conn, &tenant, name, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.plan-rollback-result/v1",
                    serde_json::json!({
                        "pointer": format!("registry://plan@{name}"),
                        "fingerprint": prev,
                        "tenant": tenant.to_string(),
                    }),
                );
            }
            println!("rolled back registry://plan@{name} → {prev}");
            Ok(())
        }
        PlanCommand::History {
            pointer,
            tenant,
            json,
        } => {
            let tenant = parse_plan_tenant(&tenant)?;
            let name = crate::registry_db::parse_pointer_uri(&pointer)
                .ok_or_else(|| anyhow!("not a `registry://plan@<name>` URI: {pointer}"))?;
            let conn = crate::registry_db::open().map_err(|e| anyhow!("{e}"))?;
            let hist = crate::registry_db::history_moves(&conn, &tenant, name)
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                let moves: Vec<_> = hist
                    .iter()
                    .map(|(h, kind)| {
                        serde_json::json!({
                            "moved_at": h.moved_at,
                            "plan_fingerprint": h.plan_fingerprint,
                            "kind": kind.as_str(),
                        })
                    })
                    .collect();
                return json_out::emit(
                    "blut.plan-history/v1",
                    serde_json::json!({
                        "pointer": format!("registry://plan@{name}"),
                        "tenant": tenant.to_string(),
                        "moves": moves,
                    }),
                );
            }
            if hist.is_empty() {
                println!("no history for registry://plan@{name} (tenant {tenant})");
            }
            for (h, kind) in &hist {
                println!("{}  {}  {}", h.moved_at, h.plan_fingerprint, kind.as_str());
            }
            Ok(())
        }
    }
}

fn ensure_resume_registry_snapshot(
    marker: &RecipeMarker,
    revalidated_args: &serde_json::Value,
) -> Result<()> {
    if marker.source_args.is_some() && revalidated_args != &marker.args {
        return Err(anyhow!(
            "registry arg revalidation refused: one or more handles resolve to a different immutable identity than the original launch"
        ));
    }
    Ok(())
}

fn run_dataset_cmd(cmd: DatasetCommand) -> Result<()> {
    match cmd {
        DatasetCommand::Ingest { cmd } => run_dataset_ingest(cmd),
        DatasetCommand::Pin {
            source,
            uri,
            tenant,
            json,
        } => {
            let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            let binding = crate::dataset_registry::pin(&conn, &source, &uri, &tenant, now_unix())
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit("blut.dataset-pin-result/v1", &binding);
            }
            println!(
                "pinned dataset://{}@{} -> {} ({})",
                binding.name,
                binding.version,
                binding.manifest_sha256,
                binding.source_path.display()
            );
            Ok(())
        }
        DatasetCommand::Resolve {
            uri,
            tenant,
            launcher,
            json,
        } => {
            let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            let target: crate::config::launcher::LaunchTarget = launcher
                .parse()
                .map_err(|e| anyhow!("invalid --launcher {launcher:?}: {e}"))?;
            let binding = crate::dataset_registry::resolve_uri(&conn, &uri, &tenant, target)
                .map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit("blut.dataset-binding/v1", &binding)?;
            } else {
                println!("{}", binding.source_path.display());
            }
            Ok(())
        }
        DatasetCommand::Catalog { cmd } => run_catalog_cmd(cmd),
        DatasetCommand::Licences {
            dataset,
            allow,
            tenant,
            json,
        } => run_dataset_licences(&dataset, &allow, &tenant, json),
    }
}

/// `blut dataset licences`: print the declaration, then apply `--allow`.
fn run_dataset_licences(dataset: &str, allow: &[String], tenant: &str, json: bool) -> Result<()> {
    let conn = crate::datasets_db::open().map_err(|e| anyhow!("{e}"))?;
    dataset_licences(&conn, dataset, allow, tenant, json)
}

fn dataset_licences(
    conn: &rusqlite::Connection,
    dataset: &str,
    allow: &[String],
    tenant: &str,
    json: bool,
) -> Result<()> {
    use crate::dataset_sources;
    let record = if dataset.starts_with("dataset://") {
        let tenant = crate::tenant::Tenant::parse(tenant)
            .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
        let binding = crate::dataset_registry::resolve_uri(
            conn,
            dataset,
            &tenant,
            crate::config::launcher::LaunchTarget::Local,
        )
        .map_err(|e| anyhow!("{e}"))?;
        crate::datasets_db::get_by_name(conn, &binding.source_name)?.ok_or_else(|| {
            anyhow!(
                "{dataset} resolves to '{}', which is not registered",
                binding.source_name
            )
        })?
    } else {
        crate::datasets_db::get_by_name(conn, dataset)?
            .ok_or_else(|| anyhow!("no dataset named '{dataset}'"))?
    };
    let sources =
        dataset_sources::from_metadata(record.metadata.as_deref()).map_err(|e| anyhow!("{e}"))?;
    let verdict = if allow.is_empty() {
        None
    } else {
        Some(dataset_sources::check(dataset, sources.as_deref(), allow))
    };
    if json {
        json_out::emit(
            "blut.dataset-licences/v1",
            serde_json::json!({
                "dataset": dataset,
                "name": record.name,
                "sha256": record.sha256,
                "sources": sources,
                "licences": sources.as_deref().map(dataset_sources::licences_of),
                "allowed": verdict.as_ref().map(|v| v.is_ok()),
            }),
        )?;
    } else {
        match &sources {
            None => println!("{}: no sources declared (licence unknown)", record.name),
            Some(list) => {
                println!("{:<32} {:<24} {:>10}", "source", "licence", "rows");
                for s in list {
                    println!(
                        "{:<32} {:<24} {:>10}",
                        truncate_for_col(&s.id, 32),
                        truncate_for_col(&s.licence, 24),
                        s.rows.map(|r| r.to_string()).unwrap_or_else(|| "-".into())
                    );
                }
            }
        }
    }
    match verdict {
        Some(Err(e)) => Err(anyhow!("{e}")),
        Some(Ok(())) => {
            if !json {
                println!("allowed: every source is under {}", allow.join(", "));
            }
            Ok(())
        }
        None => Ok(()),
    }
}

/// A plan registry `--tenant`, parsed as every other tenant input is and
/// returned in canonical form (the form `recipe declare` resolves pointers
/// under). `plan publish --tenant` stored any string, so a deployment could be
/// published under a tenant no run can ever resolve, such as `a b`.
fn parse_plan_tenant(raw: &str) -> Result<String> {
    crate::tenant::Tenant::parse(raw)
        .map(|tenant| tenant.to_string())
        .ok_or_else(|| anyhow!("invalid --tenant '{raw}'"))
}

/// The acting user recorded as a deployment's publisher.
fn acting_user() -> String {
    crate::exp::actor::acting_user()
}

/// UNIX seconds now (CLI-side; the registry fns take the timestamp explicitly so
/// they stay pure/deterministic for tests).
fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn run_sensor_cmd(cmd: SensorCommand) -> Result<()> {
    use crate::sensor;
    match cmd {
        SensorCommand::List { json } => {
            let sensors = sensor::registry();
            if json {
                let arr: Vec<serde_json::Value> = sensors
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "name": s.name(),
                            "description": s.description(),
                            "outcome": s.evaluate(),
                        })
                    })
                    .collect();
                json_out::emit_list("blut.sensors/v1", "sensors", &arr)?;
                return Ok(());
            }
            let (hname, hstatus, hdetail) = ("sensor", "status", "detail");
            println!("{hname:<20} {hstatus:<6} {hdetail}");
            for s in &sensors {
                let o = s.evaluate();
                let detail = if o.reason().is_empty() {
                    s.description()
                } else {
                    o.reason()
                };
                let (name, tag) = (s.name(), o.tag());
                println!("{name:<20} {tag:<6} {detail}");
            }
            Ok(())
        }
        SensorCommand::Eval { name, json } => {
            let s = sensor::find(&name).ok_or_else(|| {
                anyhow!("unknown sensor '{name}' — see `blut schedule sensor list`")
            })?;
            let o = s.evaluate();
            if json {
                json_out::emit(
                    "blut.sensor-eval/v1",
                    serde_json::json!({ "name": s.name(), "outcome": o }),
                )?;
            } else {
                println!("{}: {} {}", s.name(), o.tag(), o.reason());
            }
            // Exit code is the contract: 0 = READY, 1 = SKIP/WAIT — so a
            // cron/daemon can gate a launch on `blut schedule sensor eval <name>`.
            // The outcome is already printed, so the error is silent.
            if matches!(o, crate::sensor::SensorOutcome::Ready) {
                Ok(())
            } else {
                Err(CliExit::silent(exit::EXIT_FAILED))
            }
        }
    }
}

/// `blut schedule sla check` (ADR 0094) — evaluate the rule file over every recorded run
/// and append new breaches to `sla.jsonl`. Exit 1 while any breach is active (a
/// cron/CI alert gate), even when its durable row already exists.
fn run_sla_cmd(cmd: SlaCommand) -> Result<()> {
    match cmd {
        SlaCommand::Check { rules, out, json } => {
            let from_env = std::env::var_os("BLUT_SLA_RULES").map(std::path::PathBuf::from);
            let explicit = rules.is_some() || from_env.is_some();
            let rules_path = rules.or(from_env).unwrap_or_else(|| {
                crate::paths::store_path(crate::paths::Store::SlaRules)
                    .unwrap_or_else(|| "sla.toml".into())
            });
            // A rule file you named that is not there is a typo, not "no
            // rules": it used to report 0 breaches and exit 0.
            if explicit && !rules_path.is_file() {
                return Err(anyhow!(
                    "SLA rule file {} does not exist (from --rules or $BLUT_SLA_RULES)",
                    rules_path.display()
                ));
            }
            let out_path = out.unwrap_or_else(crate::sla::default_sla_path);
            let report = crate::sla::check_paths(&rules_path, &out_path)
                .with_context(|| format!("check SLA rules {}", rules_path.display()))?;
            if json {
                json_out::emit_list("blut.sla-check/v1", "breaches", &report.breaches)?;
            } else {
                println!(
                    "sla check: {} rule(s) × {} run(s) → {} active breach(es), {} new row(s) in {}",
                    report.rule_count,
                    report.run_count,
                    report.breaches.len(),
                    report.new_rows,
                    out_path.display()
                );
            }
            if !report.breaches.is_empty() {
                // The breaches are already printed.
                return Err(CliExit::silent(exit::EXIT_FAILED));
            }
            Ok(())
        }
    }
}

pub(crate) fn run_footprint_cmd(cmd: FootprintCommand) -> Result<()> {
    let store = crate::broker::FootprintStore::load();
    let path = crate::config::footprint_store_path();
    match cmd {
        FootprintCommand::List { json } => {
            let entries = store.entries_snapshot();
            if json {
                // {key: {ram_gb, source, n_samples}} — greppable for tooling.
                let obj: serde_json::Map<String, serde_json::Value> = entries
                    .into_iter()
                    .map(|(k, e)| {
                        (
                            k,
                            serde_json::json!({
                                "ram_gb": e.ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                                "source": format!("{:?}", e.source),
                                "n_samples": e.n_samples,
                            }),
                        )
                    })
                    .collect();
                json_out::emit(
                    "blut.footprints/v1",
                    serde_json::json!({ "path": path, "footprints": obj }),
                )?;
                return Ok(());
            }
            println!("footprint store: {}", path.display());
            if entries.is_empty() {
                println!("(empty)");
                return Ok(());
            }
            println!("{:<40} {:>8}  {:<13} n", "key", "ram", "source");
            for (k, e) in entries {
                println!(
                    "{:<40} {:>6.1}G  {:<13} {}",
                    k,
                    e.ram_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    format!("{:?}", e.source),
                    e.n_samples
                );
            }
            Ok(())
        }
        FootprintCommand::Forget { key, recipe, json } => {
            let mut store = store;
            let forgot = |n: usize| {
                json_out::emit(
                    "blut.footprint-forget-result/v1",
                    serde_json::json!({ "forgot": n }),
                )
            };
            match (key, recipe) {
                (Some(_), Some(_)) => Err(anyhow!("pass EITHER a <key> OR --recipe, not both")),
                (Some(k), None) => {
                    let removed = store.forget(&k)?;
                    if json {
                        return forgot(usize::from(removed));
                    }
                    if removed {
                        println!("forgot calibration entry: {k}");
                    } else {
                        println!("no entry for key: {k} (nothing to forget)");
                    }
                    Ok(())
                }
                (None, Some(r)) => {
                    let n = store.forget_recipe(&r)?;
                    if json {
                        return forgot(n);
                    }
                    println!(
                        "forgot {n} calibration entr{} for recipe '{r}'",
                        if n == 1 { "y" } else { "ies" }
                    );
                    Ok(())
                }
                (None, None) => Err(anyhow!("specify a <key> or --recipe <name> to forget")),
            }
        }
    }
}

/// How long `blut cache prune` keeps a code snapshot that nothing uses.
const CODE_SNAPSHOT_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 3600);

fn run_cache_cmd(cmd: CacheCommand) -> Result<()> {
    use crate::framework::CacheHandle;
    let global = CacheHandle::default_global_path()
        .ok_or_else(|| anyhow!("could not determine global cache path"))?;
    match cmd {
        CacheCommand::Show { json: true } => {
            let size = if global.exists() {
                Some(dir_size_bytes(&global)?)
            } else {
                None
            };
            json_out::emit(
                "blut.cache/v1",
                json_out::without_nulls(serde_json::json!({
                    "path": global,
                    "exists": size.is_some(),
                    "size_bytes": size,
                })),
            )
        }
        CacheCommand::Show { json: false } => {
            println!("global cache: {}", global.display());
            if !global.exists() {
                println!("(not created yet)");
                return Ok(());
            }
            let size = dir_size_bytes(&global)?;
            println!("size: {}", human_bytes(size));
            Ok(())
        }
        CacheCommand::Prune {
            max_gb,
            checkpoint_max_age_hours,
            json,
        } => {
            // Resolution order: --max-gb flag → $BLUT_CACHE_MAX_GB (or
            // $LAMU_CACHE_MAX_GB) → 50 GiB default.
            let cap_gb =
                resolve_prune_cap_gb(max_gb, crate::paths::env_source("BLUT_CACHE_MAX_GB"))?;
            let cap_bytes = (cap_gb * 1024.0 * 1024.0 * 1024.0) as u64;
            let protected = crate::exp::retention::protected_content_ids()
                .context("find the checkpoints experiments still need")?;
            let snapshots = crate::exp::retention::protected_snapshot_ids()
                .context("find the code snapshots experiments still need")?;
            let report =
                crate::framework::cache::lru_prune_protected(&global, cap_bytes, &protected)
                    .with_context(|| format!("lru_prune {}", global.display()))?;
            if !json {
                println!(
                    "pruned {} from {} (cap {cap_gb:.2} GiB)",
                    human_bytes(report.freed_bytes),
                    global.display(),
                );
            }
            if !json && !report.cap_met && report.kept_protected > 0 {
                println!(
                    "kept {} protected checkpoints ({}); cap not met",
                    report.kept_protected,
                    human_bytes(report.kept_protected_bytes),
                );
            }
            let freed =
                crate::snapshot::code::prune_unprotected(&snapshots, CODE_SNAPSHOT_MAX_AGE)?;
            if freed > 0 && !json {
                println!("removed {} of unused code snapshots", human_bytes(freed));
            }
            let root =
                crate::framework::stage_checkpoint::checkpoints_root_for_jobs(&paths::jobs_dir()?);
            let slots = crate::framework::stage_checkpoint::collect_slots(
                &root,
                std::time::Duration::from_secs(checkpoint_max_age_hours.saturating_mul(3600)),
            )
            .with_context(|| format!("collect checkpoint slots under {}", root.display()))?;
            if json {
                return json_out::emit(
                    "blut.cache-prune-result/v1",
                    serde_json::json!({
                        "cache": global,
                        "cap_gb": cap_gb,
                        "freed_bytes": report.freed_bytes,
                        "cap_met": report.cap_met,
                        "kept_protected": report.kept_protected,
                        "kept_protected_bytes": report.kept_protected_bytes,
                        "code_snapshot_bytes_freed": freed,
                        "checkpoints": {
                            "root": root,
                            "removed": slots.removed.len(),
                            "bytes_freed": slots.bytes_freed,
                            "kept_in_use": slots.kept_locked.len(),
                            "kept_live": slots.kept_live.len(),
                            "kept_recent": slots.kept_recent.len(),
                        },
                    }),
                );
            }
            println!(
                "checkpoint slots: removed {} ({}) from {}; kept {} in use, {} with a live \
                 trainer, {} used in the last {checkpoint_max_age_hours} h",
                slots.removed.len(),
                human_bytes(slots.bytes_freed),
                root.display(),
                slots.kept_locked.len(),
                slots.kept_live.len(),
                slots.kept_recent.len(),
            );
            Ok(())
        }
        CacheCommand::Stats { id, json } => {
            let stats = crate::framework::lineage::cache_stats(&id).map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit("blut.cache-stats/v1", &stats)?;
                return Ok(());
            }
            let (th, tm) = stats.totals();
            println!(
                "{:<32} {:>6} {:>6} {:>7}",
                "ingredient", "hits", "miss", "hit%"
            );
            for (stage, (h, m)) in &stats.per_stage {
                let pct = if h + m == 0 {
                    0.0
                } else {
                    *h as f64 * 100.0 / (*h + *m) as f64
                };
                println!("{stage:<32} {h:>6} {m:>6} {pct:>6.1}%");
            }
            let tpct = if th + tm == 0 {
                0.0
            } else {
                th as f64 * 100.0 / (th + tm) as f64
            };
            println!("{:<32} {th:>6} {tm:>6} {tpct:>6.1}%", "TOTAL");
            Ok(())
        }
    }
}

fn run_artifact_cmd(cmd: ArtifactCommand) -> Result<()> {
    use crate::framework::lineage;
    match cmd {
        ArtifactCommand::Ls { id, json } => {
            let recs = lineage::scan_artifacts(&id).map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit_list("blut.artifacts/v1", "artifacts", &recs)?;
                return Ok(());
            }
            if recs.is_empty() {
                println!("no artifacts (job has no materialized ingredient outputs).");
                return Ok(());
            }
            println!("{:<24} {:<14} {:<10} ingredient", "kind", "hash", "schema");
            for r in &recs {
                let hash = r
                    .meta
                    .content_id()
                    .map(|id| id.to_hex().chars().take(12).collect())
                    .or_else(|| {
                        r.meta.legacy_content_hash.map(|hash| {
                            format!(
                                "legacy:{}",
                                hash.to_hex().chars().take(12).collect::<String>()
                            )
                        })
                    })
                    .unwrap_or_else(|| "unknown".into());
                let stage = r.meta.produced_by_stage.as_deref().unwrap_or("-");
                println!(
                    "{:<24} {:<14} v{:<9} {stage}",
                    r.meta.kind, hash, r.meta.schema
                );
            }
            Ok(())
        }
        ArtifactCommand::Inspect { hash, json } => {
            if hash.len() < 4 {
                return Err(anyhow!("hash prefix too short — give at least 4 hex chars"));
            }
            let recs = lineage::find_by_hash_prefix(&hash).map_err(|e| anyhow!("{e}"))?;
            match inspect_target(&recs) {
                InspectTarget::None => {
                    Err(anyhow!("no artifact with content hash prefix '{hash}'"))
                }
                InspectTarget::One { record: r, also_in } => {
                    if json {
                        json_out::emit("blut.artifact/v1", r)?;
                        return Ok(());
                    }
                    println!("sidecar: {}", r.sidecar_path.display());
                    println!("job:     {}", r.job_id);
                    if !also_in.is_empty() {
                        println!(
                            "also in: {} other job(s) (the same content, e.g. a cache hit): {}",
                            also_in.len(),
                            also_in.join(", ")
                        );
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&r.meta)
                            .map_err(|e| anyhow!("serialize the artifact's metadata: {e}"))?
                    );
                    Ok(())
                }
                InspectTarget::Ambiguous(many) => {
                    eprintln!("ambiguous prefix '{hash}' — {} matches:", many.len());
                    for r in many {
                        let hash = r
                            .meta
                            .content_id()
                            .map(|id| id.to_hex())
                            .or_else(|| {
                                r.meta
                                    .legacy_content_hash
                                    .map(|hash| format!("legacy:{}", hash.to_hex()))
                            })
                            .unwrap_or_else(|| "unknown".into());
                        eprintln!("  {hash} ({})", r.job_id);
                    }
                    Err(anyhow!("give a longer prefix"))
                }
            }
        }
    }
}

/// What `artifact inspect <prefix>` resolved to.
enum InspectTarget<'a> {
    None,
    /// One artifact. A content-addressed artifact reused by a cache hit has a
    /// sidecar in every job that used it; `also_in` names the other jobs.
    One {
        record: &'a crate::framework::lineage::ArtifactRecord,
        also_in: Vec<&'a str>,
    },
    /// The prefix matches more than one distinct content hash.
    Ambiguous(&'a [crate::framework::lineage::ArtifactRecord]),
}

/// Resolve `artifact inspect` matches. Matches that all carry the SAME hash
/// are one artifact, not an ambiguity: it used to demand "a longer prefix"
/// even for the full 64-hex hash of any artifact a later run had reused.
/// Shows the newest job's sidecar.
fn inspect_target(recs: &[crate::framework::lineage::ArtifactRecord]) -> InspectTarget<'_> {
    let hash_of = |r: &crate::framework::lineage::ArtifactRecord| r.meta.display_hash();
    match recs {
        [] => InspectTarget::None,
        [first, rest @ ..] if rest.iter().all(|r| hash_of(r) == hash_of(first)) => {
            let newest = recs
                .iter()
                .max_by(|a, b| a.job_id.cmp(&b.job_id))
                .unwrap_or(first);
            let mut also_in: Vec<&str> = recs
                .iter()
                .filter(|r| r.job_id != newest.job_id)
                .map(|r| r.job_id.as_str())
                .collect();
            also_in.sort_unstable();
            InspectTarget::One {
                record: newest,
                also_in,
            }
        }
        many => InspectTarget::Ambiguous(many),
    }
}

async fn run_schedule_cmd(reg: &crate::framework::Catalog, cmd: ScheduleCommand) -> Result<()> {
    use crate::schedule;
    match cmd {
        ScheduleCommand::List { json } => {
            let recipes = schedule::list().map_err(|e| anyhow!("{e}"))?;
            if json {
                return json_out::emit(
                    "blut.schedules/v1",
                    serde_json::json!({ "recipes": recipes }),
                );
            }
            if recipes.is_empty() {
                println!("no blut schedules installed.");
            } else {
                println!("installed recipe timers:");
                for r in recipes {
                    println!("  {r}");
                }
            }
            Ok(())
        }
        ScheduleCommand::Install {
            recipe,
            calendar,
            args,
            tenant,
            shared_cache,
            no_cache,
            sync_io,
            experiment,
            json,
        } => {
            // Validate the recipe exists + the args parse before touching
            // systemd, so a typo doesn't leave a broken unit behind.
            let def = recipe::lookup_recipe(reg, &recipe)?;
            // `--calendar` wins; otherwise fall back to the recipe's built-in
            // SCHEDULE (E1↔E5). Neither present → hard error (no silent default).
            let calendar = calendar
                .or_else(|| def.schedule.map(str::to_string))
                .ok_or_else(|| {
                    anyhow!(
                        "recipe '{recipe}' has no built-in SCHEDULE; pass --calendar <OnCalendar>"
                    )
                })?;
            let parsed: serde_json::Value = serde_json::from_str(&args)
                .with_context(|| format!("parse --args as JSON: {args}"))?;
            // Compile now, as `recipe run` will when the timer fires: args
            // that only parsed as JSON used to install a timer that failed
            // every time it ran, visible only in the journal.
            (def.compile_fn)(parsed)
                .map_err(|e| anyhow!("recipe '{recipe}' rejects these --args: {e}"))?;
            // The same up-front tenant checks as `recipe run`: a tenant the
            // quota policy does not know would refuse every firing.
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            crate::config::tenants::TenantQuotaPolicy::load()?
                .fraction_for(&tenant)
                .map_err(|e| anyhow!("{e}"))?;
            let options = schedule::ScheduleOptions {
                tenant: Some(tenant.to_string()),
                shared_cache,
                no_cache,
                sync_io,
                experiment,
            };
            let carried = schedule::install_with(&recipe, &calendar, &args, &options)
                .map_err(|e| anyhow!("{e}"))?;
            eprintln!("installed timer blut-{recipe}.timer (OnCalendar={calendar})");
            eprintln!("runs as: recipe run {recipe} --tenant {tenant} (and the flags given)");
            if carried.is_empty() {
                eprintln!("environment: none of the carried variables is set here");
            } else {
                eprintln!("environment: {}", carried.join(", "));
            }
            eprintln!("inspect: systemctl --user list-timers | grep {recipe}");
            if json {
                return json_out::emit(
                    "blut.schedule-install-result/v1",
                    serde_json::json!({
                        "recipe": recipe,
                        "timer": format!("blut-{recipe}.timer"),
                        "calendar": calendar,
                        "tenant": tenant.to_string(),
                        "environment": carried,
                    }),
                );
            }
            Ok(())
        }
        ScheduleCommand::Uninstall { recipe, json } => {
            schedule::uninstall(&recipe).map_err(|e| anyhow!("{e}"))?;
            eprintln!("removed timer for {recipe}");
            if json {
                return json_out::emit(
                    "blut.schedule-uninstall-result/v1",
                    serde_json::json!({ "recipe": recipe, "removed": true }),
                );
            }
            Ok(())
        }
        ScheduleCommand::Policy { cmd } => run_policy(cmd),
        ScheduleCommand::Sensor { cmd } => run_sensor_cmd(cmd),
        ScheduleCommand::Sla { cmd } => run_sla_cmd(cmd),
        ScheduleCommand::Daemon {
            triggers,
            once,
            interval,
            cli,
        } => crate::sensord::run(triggers, once, interval, cli).await,
    }
}

/// Iterative dir-size walk with a bounded depth limit. Replaces
/// the prior recursive impl per Brian's Programming Bible Rule 19
/// (bound or eliminate recursion). The cache root has shallow
/// structure (`<cache_root>/<hex>/output.bin`); depth 16 is two
/// orders of magnitude beyond what any sane cache layout produces.
/// Anything deeper is corruption or a symlink loop and gets
/// surfaced as an error rather than stack-overflowed.
fn dir_size_bytes(path: &std::path::Path) -> Result<u64> {
    const MAX_DEPTH: u32 = 16;
    let mut total: u64 = 0;
    let mut stack: Vec<(std::path::PathBuf, u32)> = vec![(path.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        debug_assert!(depth <= MAX_DEPTH, "dir_size_bytes depth invariant");
        if depth > MAX_DEPTH {
            return Err(anyhow!(
                "dir_size_bytes: depth {depth} exceeds MAX_DEPTH {MAX_DEPTH} at {}",
                dir.display()
            ));
        }
        for entry in
            std::fs::read_dir(&dir).with_context(|| format!("read_dir {}", dir.display()))?
        {
            let entry = entry?;
            let m = entry.metadata()?;
            if m.is_dir() {
                stack.push((entry.path(), depth + 1));
            } else {
                total = total.saturating_add(m.len());
            }
        }
    }
    Ok(total)
}

/// Persist the plan STRUCTURE for the DAG backend (`blut dag`). Best-effort: a
/// snapshot write must NEVER fail or delay the actual run, so errors only warn.
/// Call with `&plan` BEFORE `execute_plan` moves it.
/// A one-stage cookbook for CLI tests that launch, publish or promote a real
/// (tiny) plan: one in-process stage producing an inline artifact.
#[cfg(test)]
mod toy_plan {
    use crate::backends::LamuTrainerBackend;
    use crate::framework::Compatible;
    use crate::framework::artifact::{Artifact, ContentHash};
    use crate::framework::cookbook::Cookbook;
    use crate::framework::error::StageError;
    use crate::framework::resource::Resource;
    use crate::framework::stage::{ErasedStageCtor, Stage, StageContext};
    use crate::recipes::recipe::RecipeDef;
    use async_trait::async_trait;
    use serde::{Deserialize, Serialize};
    use std::path::Path;
    use std::sync::Arc;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Unit;
    impl Artifact for Unit {
        const KIND: &'static str = "cli_toy.unit";
        const SCHEMA: u32 = 1;
        const INLINE: bool = true;
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(b"cli_toy.unit")
        }
        fn primary_path(&self) -> &Path {
            Path::new(".")
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    struct ToyArgs {
        #[serde(default)]
        n: u32,
    }

    struct MakeUnit;
    impl Compatible<LamuTrainerBackend> for MakeUnit {}
    #[async_trait]
    impl Stage for MakeUnit {
        const NAME: &'static str = "cli_toy_make_unit";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = Unit;
        type Args = ToyArgs;
        async fn run(&self, _c: &StageContext, _i: (), _a: &ToyArgs) -> Result<Unit, StageError> {
            Ok(Unit)
        }
    }

    static ERASED: &[(&str, ErasedStageCtor)] = &[("cli_toy_make_unit", || Arc::new(MakeUnit))];
    static NO_RECIPES: &[&RecipeDef] = &[];
    struct ToyCookbook;
    impl Cookbook for ToyCookbook {
        fn name(&self) -> &'static str {
            "cli_toy"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            NO_RECIPES
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            ERASED
        }
    }

    /// A registry holding only the toy cookbook.
    pub(super) fn registry() -> crate::framework::Catalog {
        let mut reg = crate::framework::Catalog::new();
        reg.register(Box::new(ToyCookbook));
        reg
    }

    /// A one-node spec named `name`.
    pub(super) fn spec(name: &str) -> crate::framework::plan_spec::PlanSpec {
        spec_with(name, 0)
    }

    /// A one-node spec whose stage arg `n` makes its fingerprint distinct.
    pub(super) fn spec_with(name: &str, n: u32) -> crate::framework::plan_spec::PlanSpec {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "version": 1,
            "edges": [],
            "nodes": [{"stage": "cli_toy_make_unit", "args": {"n": n}}],
        }))
        .expect("toy spec")
    }
}

fn persist_plan_graph(plan: &crate::framework::CompiledPlan, job_dir: &std::path::Path) {
    persist_plan_graph_named(plan, job_dir, None);
}

/// [`persist_plan_graph`], with the graph named `name` (the name the run is
/// recorded under in the lineage index) instead of the plan's own name.
fn persist_plan_graph_as(
    plan: &crate::framework::CompiledPlan,
    job_dir: &std::path::Path,
    name: &str,
) {
    persist_plan_graph_named(plan, job_dir, Some(name));
}

fn persist_plan_graph_named(
    plan: &crate::framework::CompiledPlan,
    job_dir: &std::path::Path,
    name: Option<&str>,
) {
    match plan.graph_structure() {
        Ok(mut g) => {
            if let Some(name) = name {
                g.name = name.to_string();
            }
            if let Err(e) = g.write_to(job_dir) {
                eprintln!("warning: could not write plan.json (blut dag unavailable): {e}");
            }
        }
        Err(e) => eprintln!("warning: plan graph unavailable, not persisted: {e}"),
    }
}

fn run_policy(cmd: PolicyCommand) -> Result<()> {
    use crate::policy;
    let path = policy::policy_path()?;
    let unknown = policy::unknown_keys_at(&path);
    if !unknown.is_empty() {
        eprintln!(
            "warning: {} has key(s) BLUT does not recognise: {}. They are ignored \
             (check for typos), and `policy enable`/`disable` rewrite the file without them.",
            path.display(),
            unknown.join(", ")
        );
    }
    match cmd {
        PolicyCommand::Show { json: true } => {
            let p = policy::load().context("load policy")?;
            json_out::emit(
                "blut.policy/v1",
                serde_json::json!({ "path": path, "policy": p }),
            )?;
        }
        PolicyCommand::Show { json: false } => {
            let p = policy::load().context("load policy")?;
            print!(
                "{}",
                toml::to_string_pretty(&p).map_err(|e| anyhow!("serialize policy: {e}"))?
            );
            let path = policy::policy_path()?;
            eprintln!("# loaded from: {}", path.display());
        }
        PolicyCommand::Enable { json } => {
            let mut p = policy::load().context("load policy")?;
            p.enabled = true;
            policy::validate(&p).context("validate policy")?;
            policy::save(&p).context("save policy")?;
            let path = policy::policy_path()?;
            if !json {
                println!("auto-trigger enabled (policy: {})", path.display());
                println!();
            }
            let exe = std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "blut".into());
            // cron doesn't run through a shell that expands ~ , so
            // resolve the log path to an absolute string before
            // printing. Falls back to /tmp if XDG resolution fails.
            let log_path = crate::paths::under_state_root("train-auto.log").unwrap_or_else(|| {
                crate::paths::Bases::from_env()
                    .state
                    .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
                    .join("blut")
                    .join("train-auto.log")
            });
            // cron's `>>` does not create the directory.
            if let Some(dir) = log_path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let cron = policy_cron_hint(
                &exe,
                &log_path.display().to_string(),
                crate::paths::env_var("BLUT_TRAIN_POLICY").as_deref(),
            );
            if json {
                return json_out::emit(
                    POLICY_RESULT_SCHEMA,
                    serde_json::json!({ "enabled": true, "policy": path, "cron_hint": cron }),
                );
            }
            print!("{cron}");
        }
        PolicyCommand::Disable { json } => {
            let mut p = policy::load().context("load policy")?;
            p.enabled = false;
            policy::save(&p).context("save policy")?;
            if json {
                return json_out::emit(
                    POLICY_RESULT_SCHEMA,
                    serde_json::json!({ "enabled": false, "policy": policy::policy_path()? }),
                );
            }
            println!("auto-trigger disabled");
        }
    }
    Ok(())
}

/// `blut plan check --json`: the verdict, accepted or not.
const PLAN_CHECK_SCHEMA: &str = "blut.plan-check/v1";

/// `blut schedule policy enable|disable --json`.
const POLICY_RESULT_SCHEMA: &str = "blut.policy-result/v1";

fn run_dataset_ingest(cmd: DatasetIngestCommand) -> Result<()> {
    use crate::datasets_db;
    let conn = datasets_db::open()?;
    match cmd {
        DatasetIngestCommand::List { json } => {
            let rows = datasets_db::list(&conn)?;
            if json {
                return json_out::emit("blut.datasets/v1", serde_json::json!({ "datasets": rows }));
            }
            if rows.is_empty() {
                println!("no datasets registered.");
                return Ok(());
            }
            println!(
                "{:<24} {:<12} {:>10} {:<16} path",
                "name", "kind", "examples", "sha256[:8]"
            );
            for r in rows {
                println!(
                    "{:<24} {:<12} {:>10} {:<16} {}",
                    truncate_for_col(&r.name, 24),
                    truncate_for_col(&r.kind, 12),
                    r.n_examples,
                    truncate_for_col(&r.sha256, 16),
                    r.source_path.display()
                );
            }
        }
        DatasetIngestCommand::Add {
            name,
            path,
            kind,
            n_examples,
            metadata,
            sources,
            json,
        } => {
            let path = absolute_source_path(&path)?;
            let metadata = crate::dataset_sources::with_cli_sources(metadata, &sources)?;
            let rec = match n_examples {
                Some(count) => datasets_db::record_from_file(&name, &path, &kind, count, metadata)?,
                None => datasets_db::record_from_jsonl(&name, &path, &kind, metadata)?,
            };
            datasets_db::add(&conn, &rec)?;
            if json {
                return json_out::emit(
                    "blut.dataset-add-result/v1",
                    serde_json::json!({
                        "name": name,
                        "n_examples": rec.n_examples,
                        "sha256": rec.sha256,
                    }),
                );
            }
            println!(
                "registered '{name}' ({} examples, sha256={})",
                rec.n_examples, rec.sha256
            );
        }
        DatasetIngestCommand::Rm { name, json } => {
            refuse_if_pinned(&conn, &name)?;
            let removed = datasets_db::remove(&conn, &name)?;
            if !removed {
                return Err(anyhow!("no dataset named '{name}'"));
            }
            if json {
                return json_out::emit(
                    "blut.dataset-rm-result/v1",
                    serde_json::json!({ "name": name, "removed": true }),
                );
            }
            println!("removed '{name}'");
        }
        DatasetIngestCommand::Show { name, json } => {
            match datasets_db::get_by_name(&conn, &name)? {
                Some(rec) if json => return json_out::emit("blut.dataset/v1", &rec),
                Some(rec) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rec)
                            .unwrap_or_else(|e| format!("serialize error: {e}"))
                    );
                }
                None => return Err(anyhow!("no dataset named '{name}'")),
            }
        }
    }
    Ok(())
}

/// `blut dataset ingest rm` must not delete a source record that an immutable
/// `dataset://` version points at: the version would stop resolving and could
/// never be pinned again (its manifest stays claimed by the dead binding).
fn refuse_if_pinned(conn: &rusqlite::Connection, name: &str) -> Result<()> {
    let Some(rec) = crate::datasets_db::get_by_name(conn, name)? else {
        return Ok(());
    };
    let pins = crate::dataset_registry::pins_of_source(conn, &rec.id)?;
    if pins.is_empty() {
        return Ok(());
    }
    Err(anyhow!(
        "refusing to remove '{name}': it backs the immutable version(s) {}. \
         Removing the source record would leave them unresolvable and impossible \
         to pin again.",
        pins.join(", ")
    ))
}

/// The source path a dataset record stores. A relative path was stored as
/// typed, so the record (and every version pinned from it) silently depended
/// on the directory the command happened to run in.
fn absolute_source_path(path: &std::path::Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| format!("resolve dataset path {}", path.display()))
}

/// Resolve a `dataset catalog show|tag` argument to its raw source record:
/// `name` is a source name; `name@version` must be a pinned
/// `dataset://name@version` and resolves to the source behind it. The version
/// used to be cut off and ignored, so `show ds@v99` printed `ds` as if v99
/// existed.
fn resolve_catalog_record(
    datasets: &rusqlite::Connection,
    name: &str,
) -> Result<crate::datasets_db::DatasetRecord> {
    let source_name = match name.split_once('@') {
        None => name.to_string(),
        Some((bare, version)) => {
            crate::dataset_registry::source_name_for_version(datasets, bare, version)
                .map_err(|e| anyhow!("{e}"))?
                .ok_or_else(|| {
                    anyhow!("no pinned version dataset://{bare}@{version} (see `blut dataset pin`)")
                })?
        }
    };
    crate::datasets_db::get_by_name(datasets, &source_name)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| anyhow!("no dataset '{name}' in the registry"))
}

fn truncate_for_col(s: &str, max: usize) -> String {
    // `max` is a CHAR budget — compare char count, not byte length, so a
    // multibyte string that fits the column isn't truncated early.
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

/// The filter of the CLI's log without `RUST_LOG`: BLUT's own notices at
/// info and up. Its internal notices (where a command was placed, which lock
/// a launch holds) are debug, shown with `--verbose`.
const DEFAULT_LOG_FILTER: &str = "info,blut=info,hyper=warn,reqwest=warn";

/// [`DEFAULT_LOG_FILTER`] with BLUT's debug notices (`--verbose`).
const VERBOSE_LOG_FILTER: &str = "info,blut=debug,hyper=warn,reqwest=warn";

/// The installed log filter, which `--verbose` swaps once the arguments are
/// parsed. Unset when this process already had a subscriber (an embedding
/// binary's, or a test's).
static LOG_FILTER: std::sync::OnceLock<
    tracing_subscriber::reload::Handle<tracing_subscriber::EnvFilter, tracing_subscriber::Registry>,
> = std::sync::OnceLock::new();

fn init_tracing() {
    use tracing_subscriber::layer::SubscriberExt as _;
    use tracing_subscriber::util::SubscriberInitExt as _;
    use tracing_subscriber::{EnvFilter, fmt, reload};
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let (filter, handle) = reload::Layer::new(filter);
    let installed = tracing_subscriber::registry()
        .with(filter)
        .with(fmt::layer().with_target(false).with_writer(std::io::stderr))
        .try_init();
    if installed.is_ok() {
        let _ = LOG_FILTER.set(handle);
    }
}

/// `--verbose`: BLUT's debug notices too, unless `RUST_LOG` chose a filter.
fn verbose_tracing() {
    if std::env::var_os("RUST_LOG").is_some() {
        return;
    }
    if let Some(handle) = LOG_FILTER.get() {
        let _ = handle.reload(tracing_subscriber::EnvFilter::new(VERBOSE_LOG_FILTER));
    }
}

/// Install a one-shot SIGTERM + ctrl-c handler for an in-process
/// training run (KILL-3). On either signal it:
///   1. cancels the executor's `CancellationToken` so the running
///      stage's `tokio::select!` sees the cancel and returns,
///   2. `killpg`s the live python child group (the trainer tree),
///   3. drops the guard so RAII unlocks the scheduler lock cleanly.
///
/// Spawned as a detached task; it observes the *first* signal, kills,
/// and exits. The main task continues — `execute()` returns
/// `Cancelled`, the lock Drops, the process exits via the normal
/// `Err` path. We deliberately do NOT `process::exit()` so Drop glue
/// (lock unlink) runs.
fn install_cancel_handler(cancel: tokio_util::sync::CancellationToken) {
    tokio::spawn(async move {
        let term = async {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{SignalKind, signal};
                if let Ok(mut s) = signal(SignalKind::terminate()) {
                    s.recv().await;
                }
            }
            #[cfg(not(unix))]
            {
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term => {}
        }
        eprintln!("\nsignal received — cancelling job + killing trainer group(s)...");
        cancel.cancel();
        // Kill EVERY registered child group — the parallel executor may
        // have more than one subprocess stage live at once.
        for id in crate::python_kill::active_children() {
            crate::python_kill::graceful_kill_group(id.pgid, Some(id), Duration::from_secs(10))
                .await;
        }
    });
}

// Subcommand implementations, split per subsystem (formerly inline in
// this file). Each is glob-imported so the Command enum and run()
// dispatcher reference their enums/handlers unchanged.
mod errors;
use errors::*;

mod gate;
use gate::*;

mod hpo;
use hpo::*;

mod ledger;
mod lineage;
use ledger::*;
use lineage::*;

// Not glob-imported: `check` is a name several of these modules would like,
// so the `plan check` arm calls it path-qualified.
mod plan_check;
mod update;
use update::*;

#[cfg(feature = "p2p")]
mod p2p;
#[cfg(feature = "p2p")]
use p2p::*;
#[cfg(feature = "p2p")]
mod cluster;

#[cfg(feature = "cloud")]
mod cloud;
#[cfg(feature = "cloud")]
use cloud::*;

mod partition;
use partition::*;

mod mesh_launch;

mod recipe;
use recipe::*;

mod run_summary;
use run_summary::*;

mod k8s_run;
use k8s_run::*;

mod runs;
use runs::*;

mod catalog_export;
#[allow(deprecated)]
pub use catalog_export::check_registry;
pub use catalog_export::{CheckLine, CheckReport, check_catalog};
mod stale;
mod study;
use stale::*;
mod cookbook;
mod error_report;
pub(crate) mod exit;
mod exp;
mod json_out;
mod model;
mod moved;
mod shared;
pub use exit::{CliExit, exit_code_of};
#[allow(unused_imports)] // read by EX-driver, SA-preflight
pub(crate) use recipe::{PreflightLaunchError, launch_preflight_plan, launch_trial_plan};
mod doctor;
mod host;
mod init;
mod launch_admission;
pub(crate) mod launch_options;
mod lifecycle;
mod node;
mod node_exec;
mod pause;
mod plan_resume_spec;
mod queue;
mod run_cmd;
mod stage_logs;
mod status;

#[cfg(test)]
mod launcher_refusal_tests;

#[cfg(test)]
mod dataset_cli_tests {
    use super::{absolute_source_path, dataset_licences, refuse_if_pinned, resolve_catalog_record};

    #[test]
    fn the_licence_gate_passes_allowed_sources_and_refuses_the_rest() {
        let td = tempfile::tempdir().unwrap();
        let conn = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let path = td.path().join("corpus.jsonl");
        std::fs::write(&path, "{\"x\":1}\n").unwrap();
        let metadata =
            crate::dataset_sources::with_cli_sources(None, &["lichess=CC0-1.0".into()]).unwrap();
        let rec =
            crate::datasets_db::record_from_jsonl("corpus", &path, "jsonl", metadata).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        let plain = td.path().join("plain.jsonl");
        std::fs::write(&plain, "{\"y\":1}\n").unwrap();
        let rec = crate::datasets_db::record_from_jsonl("plain", &plain, "jsonl", None).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        crate::dataset_registry::pin(
            &conn,
            "corpus",
            "dataset://corpus@v1",
            &crate::tenant::Tenant::default(),
            1,
        )
        .unwrap();

        let cc0 = ["CC0-1.0".to_string()];
        dataset_licences(&conn, "corpus", &[], "default", false).unwrap();
        dataset_licences(&conn, "corpus", &cc0, "default", true).unwrap();
        dataset_licences(&conn, "dataset://corpus@v1", &cc0, "default", false).unwrap();
        let err = dataset_licences(&conn, "corpus", &["MIT".into()], "default", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lichess (CC0-1.0)"), "{err}");
        let err = dataset_licences(&conn, "plain", &cc0, "default", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("licence is unknown"), "{err}");
        assert!(dataset_licences(&conn, "nope", &[], "default", false).is_err());
    }

    #[test]
    fn a_relative_source_path_is_stored_absolute() {
        // E2E regression: `blut dataset ingest add ds src/a.jsonl` stored
        // `src/a.jsonl`, so the record broke from any other directory.
        let abs = absolute_source_path(std::path::Path::new("src/a.jsonl")).unwrap();
        assert!(abs.is_absolute(), "{}", abs.display());
        assert!(abs.ends_with("src/a.jsonl"));
    }

    #[test]
    fn catalog_names_resolve_through_pins_and_unknown_versions_are_refused() {
        // E2E regression: `catalog show ds@v99` printed `ds`, and `catalog tag
        // nope x` tagged a dataset that does not exist.
        let td = tempfile::tempdir().unwrap();
        let conn = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let path = td.path().join("raw.jsonl");
        std::fs::write(&path, "{\"x\":1}\n").unwrap();
        let rec = crate::datasets_db::record_from_jsonl("raw", &path, "jsonl", None).unwrap();
        crate::datasets_db::add(&conn, &rec).unwrap();
        crate::dataset_registry::pin(
            &conn,
            "raw",
            "dataset://corpus@v1",
            &crate::tenant::Tenant::default(),
            1,
        )
        .unwrap();

        assert_eq!(resolve_catalog_record(&conn, "raw").unwrap().name, "raw");
        assert_eq!(
            resolve_catalog_record(&conn, "corpus@v1").unwrap().name,
            "raw"
        );
        assert!(
            resolve_catalog_record(&conn, "corpus@v99")
                .unwrap_err()
                .to_string()
                .contains("no pinned version dataset://corpus@v99")
        );
        assert!(resolve_catalog_record(&conn, "nope").is_err());

        // ...and the pinned source cannot be removed out from under v1.
        let err = refuse_if_pinned(&conn, "raw").unwrap_err().to_string();
        assert!(err.contains("dataset://corpus@v1"), "{err}");
        refuse_if_pinned(&conn, "unpinned-or-absent").expect("nothing to protect");
    }
}

#[cfg(all(test, unix))]
mod external_exit_code_tests {
    use super::external_exit_code;
    use std::os::unix::process::ExitStatusExt;

    #[test]
    fn a_sidecar_exit_code_is_passed_through() {
        // E2E regression: a sidecar exiting 3 made `blut <cmd>` exit 1.
        let from_raw = |raw| std::process::ExitStatus::from_raw(raw);
        assert_eq!(external_exit_code(&from_raw(0)), None);
        assert_eq!(external_exit_code(&from_raw(3 << 8)), Some(3));
        assert_eq!(external_exit_code(&from_raw(2 << 8)), Some(2));
        assert_eq!(external_exit_code(&from_raw(9)), Some(128 + 9), "SIGKILL");
    }
}

mod examples;
#[cfg(test)]
mod help_golden_tests;
#[cfg(test)]
mod help_lint_tests;
#[cfg(test)]
mod pol_compare_tests;
#[cfg(test)]
mod pol_discover_tests;

mod discover;
#[cfg(test)]
mod json_schema_tests;
#[cfg(test)]
mod pol_json_tests;
