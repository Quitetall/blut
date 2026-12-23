// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The clap subcommand enums under `Command`, and the value parsers
//! they name. The top-level `Cli` stays in `mod.rs`.

use super::*;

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
pub(super) enum Command {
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
    /// Explain and manage what the export boundary withholds (local only)
    Export {
        #[command(subcommand)]
        cmd: ExportCommand,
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
pub(super) enum CatalogCommand {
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
        /// Leave out restricted entries, and every hash a lineage export
        /// withholds, as a shared view would.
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
pub(super) enum PlanCommand {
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
pub(super) enum ModelCommand {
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
        #[arg(long)]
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
        #[arg(long)]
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
pub(super) enum CacheCommand {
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
pub(super) enum SensorCommand {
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
pub(super) enum SlaCommand {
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
pub(super) enum ScheduleCommand {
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
pub(super) enum ArtifactCommand {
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
pub(super) enum DatasetIngestCommand {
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
pub(super) enum DatasetCommand {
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
pub(super) enum PolicyCommand {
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

pub(super) fn parse_duration(s: &str) -> Result<Duration, String> {
    crate::human_duration::parse(s)
}
