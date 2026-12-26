// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `blut` CLI — the top-level `Cli`, the `run()` dispatcher, `blut plan`,
//! and the small shared helpers (`truncate_for_col`, `persist_plan_graph`).
//! The `Command` enum and the subcommand enums live in `args`; process
//! setup (tracing, Ctrl-C) in `setup`. Subcommand implementations live in
//! the per-subsystem submodules declared at the bottom of this file
//! (recipe, hpo, dataset_cmd, schedule_cmd, cache_cmd, p2p, …).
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
        Some(Command::Export { cmd }) => run_export_cmd(cmd, shared.yes),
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
            let tenant_admission = recipe::launch_tenant_admission(
                &marker.name,
                &plan,
                launch_target,
                &launch,
                tenant.clone(),
            )
            .await?;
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
            // The resume, judged over what its plan gives its stages now
            // and recorded in its job directory: its custody is the
            // stricter of that and its record, and every dispatch off the
            // box, every sidecar and the shared cache tiers obey it.
            let run = recipe::judge_resume(
                &job_id,
                &job_dir,
                &tenant,
                &plan,
                launch_target,
                &format!("`plan resume` of {job_id}"),
            )?;
            ctx = ctx.with_run_custody(run.clone());
            ctx.cache = std::sync::Arc::new((*ctx.cache).clone().with_custody(run.clone()));
            #[cfg(feature = "cloud")]
            let cloud = if launch_target == crate::config::launcher::LaunchTarget::Cloud {
                let (with_cloud, cloud) = cloud::install_cloud_launch(
                    reg,
                    ctx,
                    &job_dir,
                    &tenant,
                    run.class(),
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

/// A one-stage cookbook for CLI tests that launch, publish or promote a real
/// (tiny) plan: one in-process stage producing an inline artifact.
#[cfg(test)]
mod toy_plan;

/// Persist the plan STRUCTURE for the DAG backend (`blut dag`). Best-effort: a
/// snapshot write must NEVER fail or delay the actual run, so errors only warn.
/// Call with `&plan` BEFORE `execute_plan` moves it.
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

/// `blut plan check --json`: the verdict, accepted or not.
const PLAN_CHECK_SCHEMA: &str = "blut.plan-check/v1";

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

// Subcommand implementations, split per subsystem (formerly inline in
// this file). Each is glob-imported so the Command enum and run()
// dispatcher reference their enums/handlers unchanged.
mod args;
use args::*;
pub(crate) use args::{CompareBy, FootprintCommand};
mod artifact_cmd;
use artifact_cmd::*;
mod cache_cmd;
use cache_cmd::*;
mod dataset_cmd;
use dataset_cmd::*;
mod export_cmd;
use export_cmd::*;
mod external;
use external::*;
mod footprint_cmd;
pub(crate) use footprint_cmd::run_footprint_cmd;
mod schedule_cmd;
use schedule_cmd::*;
mod setup;
use setup::*;
#[cfg(test)]
mod tests;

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
pub(crate) mod json_out;
mod model;
mod moved;
mod shared;
pub use exit::{CliExit, exit_code_of};
// The one exit-code table (docs/CLI_STANDARD.md, "Exit codes"), public for
// the sidecar binaries, which exit by it too.
pub use exit::{
    EXIT_FAILED, EXIT_INTERRUPTED, EXIT_NOT_ADMITTED, EXIT_NOT_COMPARABLE, EXIT_NOT_INSTALLED,
    EXIT_NOT_OPEN, EXIT_OK, EXIT_TABLE, EXIT_USAGE,
};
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
mod launch_custody_tests;
#[cfg(test)]
mod launcher_refusal_tests;

mod examples;
#[cfg(test)]
mod export_surface_tests;
#[cfg(test)]
mod help_golden_tests;
#[cfg(test)]
mod help_lint_tests;
#[cfg(test)]
mod pol_compare_tests;
#[cfg(test)]
mod pol_discover_tests;
#[cfg(test)]
mod reference_tests;

mod discover;
#[cfg(test)]
mod json_schema_tests;
#[cfg(test)]
mod pol_json_tests;
