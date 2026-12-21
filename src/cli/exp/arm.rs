// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp arm …`. The verbs are here; what `sweep` and `import` do is in
//! [`super::arm_sweep`]. Written by package EX-arms.
//!
//! The checks are [`crate::exp::arms`]'s; this file reads flags and prints.
//! Exit codes (D7): 0 done, 1 a failure (a failed preflight), 2 a usage or
//! spec error, which includes an arm that does not pass its checks.

use std::path::PathBuf;

use anyhow::{Context as _, Result, anyhow};
use blut_types::experiment::{
    ArmState, Author, AuthorKind, PreflightOutcome, PreflightRecord, ResolvedArm, SeedSpec,
    is_valid_seed,
};
use serde_json::json;

use super::arm_sweep;
use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::arms::{self, ArmContext, ArmErrors, NewRequest, ResolveOptions, ScriptSource};
use crate::exp::champion::Sources;
use crate::exp::preflight::{self, GpuWait, PreflightRequest};
use crate::exp::spec::SpecSearch;
use crate::framework::Catalog;

/// The verbs of `exp arm`.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ArmCommand {
    /// Make an arm.
    New(NewArgs),
    /// List the arms of an experiment.
    List(ListArgs),
    /// Show one arm.
    Show(ShowArgs),
    /// Show what an arm changes.
    Diff(DiffArgs),
    /// Check an arm before it is submitted.
    Check(CheckArgs),
    /// Close an arm for good.
    Kill(KillArgs),
    /// Set an arm aside.
    Park(ParkArgs),
    /// Open a closed arm again.
    Revive(ReviveArgs),
    /// Make the arm again from the current champion.
    Rebase(RebaseArgs),
    /// Make arms with an HPO sampler.
    Sweep(arm_sweep::SweepArgs),
    /// Make an arm from a trial of an HPO job.
    Import(arm_sweep::ImportArgs),
}

pub(crate) async fn run(reg: &Catalog, cmd: ArmCommand) -> Result<()> {
    /// Parse a verb's flags, then run it; `--help` only prints. Each verb's
    /// future is boxed: inline, they would all sit in the future of
    /// `cli::run_from`, which tests poll on a 2 MiB thread stack.
    macro_rules! verb {
        ($args:expr, $run:ident) => {
            match $args.flags()? {
                Some(flags) => Box::pin($run(reg, flags)).await,
                None => Ok(()),
            }
        };
    }
    match cmd {
        ArmCommand::New(args) => verb!(args, run_new),
        ArmCommand::List(args) => verb!(args, run_list),
        ArmCommand::Show(args) => verb!(args, run_show),
        ArmCommand::Diff(args) => verb!(args, run_diff),
        ArmCommand::Check(args) => verb!(args, run_check),
        ArmCommand::Kill(args) => verb!(args, run_kill),
        ArmCommand::Park(args) => verb!(args, run_park),
        ArmCommand::Revive(args) => verb!(args, run_revive),
        ArmCommand::Rebase(args) => verb!(args, run_rebase),
        ArmCommand::Sweep(args) => arm_sweep::run_sweep(reg, args).await,
        ArmCommand::Import(args) => arm_sweep::run_import(reg, args).await,
    }
}

/// Defines the argument type of an arm verb in `ArmCommand`: the raw words
/// after the verb, parsed into `$flags` only when the verb runs.
///
/// clap's derive builds every subcommand's arguments whenever any `blut`
/// command line is parsed, and a debug build gives each argument its own
/// stack slots: the twenty-odd flags of `arm new` alone overflowed a 2 MiB
/// test thread parsing `blut plan run`. Deferred, they cost nothing until
/// `blut exp arm <verb>` runs.
macro_rules! deferred_args {
    ($($args:ident => $flags:ident, $verb:literal;)*) => {$(
        #[doc = concat!("The words after `blut exp arm ", $verb, "`, parsed as [`", stringify!($flags), "`] when it runs.")]
        #[derive(clap::Args, Debug)]
        #[command(disable_help_flag = true)]
        pub(crate) struct $args {
            /// The verb's arguments; `--help` lists them.
            #[arg(
                num_args = 0..,
                trailing_var_arg = true,
                allow_hyphen_values = true,
                value_name = "ARGS"
            )]
            raw: Vec<std::ffi::OsString>,
        }

        impl $args {
            /// The flags, or `None` when `--help` was printed.
            fn flags(self) -> Result<Option<$flags>> {
                parse_flags($verb, self.raw)
            }
        }
    )*};
}

deferred_args! {
    NewArgs => NewFlags, "new";
    ListArgs => ListFlags, "list";
    ShowArgs => ShowFlags, "show";
    DiffArgs => DiffFlags, "diff";
    CheckArgs => CheckFlags, "check";
    KillArgs => KillFlags, "kill";
    ParkArgs => ParkFlags, "park";
    ReviveArgs => ReviveFlags, "revive";
    RebaseArgs => RebaseFlags, "rebase";
}

/// The commands of the verbs whose flags parse only when they run, as
/// `blut exp arm <verb>` parses them, for tests that walk every command.
// Only the Unix-only json_schema_tests walk uses it.
#[cfg(all(test, unix))]
pub(super) fn deferred_commands() -> Vec<clap::Command> {
    use clap::Args as _;
    vec![
        NewFlags::augment_args(clap::Command::new("new")),
        ListFlags::augment_args(clap::Command::new("list")),
        ShowFlags::augment_args(clap::Command::new("show")),
        DiffFlags::augment_args(clap::Command::new("diff")),
        CheckFlags::augment_args(clap::Command::new("check")),
        KillFlags::augment_args(clap::Command::new("kill")),
        ParkFlags::augment_args(clap::Command::new("park")),
        ReviveFlags::augment_args(clap::Command::new("revive")),
        RebaseFlags::augment_args(clap::Command::new("rebase")),
    ]
}

/// Parse `raw` as the flags of `blut exp arm <verb>`. Help is printed and
/// gives `None`; any other clap error is a usage error (exit 2).
fn parse_flags<T: clap::Args + clap::FromArgMatches>(
    verb: &'static str,
    raw: Vec<std::ffi::OsString>,
) -> Result<Option<T>> {
    use clap::error::ErrorKind;
    let command = T::augment_args(
        clap::Command::new(verb)
            .bin_name(format!("blut exp arm {verb}"))
            .no_binary_name(true),
    );
    let matches = match command.try_get_matches_from(raw) {
        Ok(matches) => matches,
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) =>
        {
            error.print().ok();
            return Ok(None);
        }
        Err(error) => return Err(CliExit::new(EXIT_USAGE, error.render())),
    };
    T::from_arg_matches(&matches)
        .map(Some)
        .map_err(|error| CliExit::new(EXIT_USAGE, error.render()))
}

// ── shared ──────────────────────────────────────────────────────────

/// Which experiment, found where.
#[derive(clap::Args, Debug, Clone)]
pub(crate) struct ExpRef {
    /// The experiment.
    exp: String,
    /// Its spec directory. Default: found as docs/EXPERIMENTS.md describes.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// The owning tenant.
    #[arg(long, default_value = "default")]
    tenant: String,
}

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

/// An arm that does not pass its checks is a spec error (exit 2).
fn refused(errors: ArmErrors) -> anyhow::Error {
    for warning in &errors.warnings {
        eprintln!("warning: {warning}");
    }
    CliExit::wrap(EXIT_USAGE, anyhow!(errors))
}

fn context(target: &ExpRef) -> Result<ArmContext> {
    if !blut_types::experiment::is_valid_exp_name(&target.exp) {
        return Err(usage(format!(
            "`{}` cannot name an experiment: 1 to 64 of A-Z, a-z, 0-9, _ and -",
            target.exp
        )));
    }
    let search = SpecSearch::from_env(target.dir.clone())?;
    ArmContext::load(Sources::from_env()?, &target.exp, &target.tenant, &search)
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))
}

fn now_unix() -> i64 {
    crate::exp::champion::now_unix()
}

fn print_warnings(warnings: &[String]) {
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
}

/// How `arm new` and `arm check` run the preflight. Tests pass their own.
#[async_trait::async_trait(?Send)]
pub(crate) trait Preflighter {
    async fn preflight(
        &mut self,
        reg: &Catalog,
        exp: &str,
        arm: &str,
        req: PreflightRequest,
    ) -> Result<PreflightRecord>;
}

/// [`preflight::run`].
struct RealPreflight;

#[async_trait::async_trait(?Send)]
impl Preflighter for RealPreflight {
    async fn preflight(
        &mut self,
        reg: &Catalog,
        exp: &str,
        arm: &str,
        req: PreflightRequest,
    ) -> Result<PreflightRecord> {
        preflight::run(reg, exp, arm, req).await
    }
}

/// How the preflight runs.
#[derive(clap::Args, Debug, Clone, Default)]
pub(crate) struct PreflightFlags {
    /// Check without a smoke run, which needs a GPU.
    #[arg(long)]
    no_gpu: bool,
    /// Seconds the smoke run may take, instead of the experiment's.
    #[arg(long, value_name = "N")]
    run_secs: Option<u32>,
    /// Do not run the preflight.
    #[arg(long)]
    no_preflight: bool,
}

impl PreflightFlags {
    fn request(&self) -> PreflightRequest {
        PreflightRequest {
            wait: if self.no_gpu {
                GpuWait::NoGpu
            } else {
                GpuWait::Secs(60)
            },
            force: false,
            run_secs: self.run_secs,
            frozen: None,
        }
    }
}

/// Print a preflight's report. `true` when it failed.
/// Print a preflight record: on stdout, or on stderr beside `--json`, whose
/// object is all of stdout.
fn print_preflight(record: &PreflightRecord, json: bool) -> bool {
    let say = |line: String| {
        if json {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    };
    let outcome = match &record.outcome {
        PreflightOutcome::Passed => "passed".to_string(),
        PreflightOutcome::Partial { unchecked } => {
            format!("passed in part; not reached: {}", unchecked.join(", "))
        }
        PreflightOutcome::Failed => "FAILED".to_string(),
        PreflightOutcome::Skipped { reason } => format!("skipped: {reason}"),
        _ => "ended".to_string(),
    };
    say(format!("preflight of {}: {outcome}", record.arm));
    for finding in &record.findings {
        let fix = finding
            .fix
            .as_deref()
            .map(|fix| format!(" ({fix})"))
            .unwrap_or_default();
        say(format!("  {:?}: {}{fix}", finding.level, finding.title));
    }
    matches!(record.outcome, PreflightOutcome::Failed)
}

// ── new ─────────────────────────────────────────────────────────────

/// The flags of `exp arm new`.
#[derive(clap::Args, Debug)]
pub(crate) struct NewFlags {
    #[command(flatten)]
    target: ExpRef,
    /// The arm's name.
    arm: String,
    /// Why it should beat what it starts from.
    #[arg(long)]
    hypothesis: String,
    #[command(flatten)]
    change: ChangeFlags,
    #[command(flatten)]
    who: WhoFlags,
    /// A script in the project; it is read, not run.
    #[arg(long, value_name = "FILE")]
    script: Option<String>,
    /// Resolve dataset:// and model:// handles before the compile check.
    #[arg(long)]
    resolve: bool,
    /// Check and print the file; write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    preflight: PreflightFlags,
    /// The training program and its arguments, after `--`.
    #[arg(last = true, value_name = "PROGRAM ARGS")]
    command: Vec<String>,
}

/// What a new arm changes, and its seeds and tags. A group of its own, so no
/// one clap builder frame holds every flag of `arm new` (debug builds parse on
/// test threads with a 2 MiB stack).
#[derive(clap::Args, Debug)]
pub(crate) struct ChangeFlags {
    /// What it starts from: @champion, @<alias>, job:<id>[:<trial>],
    /// arm:<name> or defaults.
    #[arg(long, value_name = "REF")]
    from: Option<String>,
    /// k=v sets an argument; +k=v adds one, ~k removes one. Repeat it.
    #[arg(long = "set", value_name = "K=V")]
    set: Vec<String>,
    /// An override, +k=v or ~k. Repeat it.
    #[arg(long = "override", value_name = "OVERRIDE")]
    overrides: Vec<String>,
    /// How many of the experiment's seeds it uses.
    #[arg(long, value_name = "N", conflicts_with = "seed_list")]
    seeds: Option<u32>,
    /// Its own seeds, comma-separated.
    #[arg(long, value_name = "A,B,…", value_delimiter = ',')]
    seed_list: Vec<u64>,
    /// A free label. Repeat it.
    #[arg(long = "tag", value_name = "TAG")]
    tags: Vec<String>,
}

/// Who makes a new arm, and whether it may repeat a config.
#[derive(clap::Args, Debug)]
pub(crate) struct WhoFlags {
    /// Who makes it. Default: $USER.
    #[arg(long, value_name = "ID", conflicts_with = "agent")]
    author: Option<String>,
    /// An agent makes it, for the user. Default: $BLUT_AGENT_ID.
    #[arg(long, value_name = "ID")]
    agent: Option<String>,
    /// A control: it may train its parent's config, to measure noise.
    #[arg(long)]
    control: bool,
    /// Try a config that was killed or rejected again, and say why.
    #[arg(long, value_name = "WHY")]
    revive: Option<String>,
}

impl NewFlags {
    fn request(&self) -> Result<NewRequest> {
        let script = match (&self.script, self.command.as_slice()) {
            (Some(_), [_, ..]) => {
                return Err(usage("--script and -- PROGRAM ARGS exclude each other"));
            }
            (Some(file), []) => Some(ScriptSource::File(file.clone())),
            (None, [_, ..]) => Some(ScriptSource::Command(self.command.clone())),
            (None, []) => None,
        };
        if let Some(bad) = self.change.seed_list.iter().find(|s| !is_valid_seed(**s)) {
            return Err(usage(format!("seed {bad} is above {}", i64::MAX)));
        }
        let seeds = match (self.change.seeds, self.change.seed_list.is_empty()) {
            (Some(0), _) => return Err(usage("--seeds 0 trains nothing")),
            (Some(n), _) => Some(SeedSpec::Count(n)),
            (None, false) => Some(SeedSpec::List(self.change.seed_list.clone())),
            (None, true) => None,
        };
        for o in &self.change.overrides {
            if !(o.starts_with('+') || o.starts_with('~')) {
                return Err(usage(format!(
                    "--override {o}: an override is +k=v or ~k; set a value with --set k=v"
                )));
            }
        }
        let user = crate::exp::actor::acting_user();
        let author = match (&self.who.author, &self.who.agent) {
            (_, Some(agent)) => {
                Some(Author::new(AuthorKind::Agent, agent.clone()).with_on_behalf_of(Some(user)))
            }
            (Some(id), None) => Some(Author::new(AuthorKind::User, id.clone())),
            (None, None) => None,
        };
        Ok(NewRequest::new(&self.arm, &self.hypothesis)
            .with_from(self.change.from.clone())
            .with_set(self.change.set.clone())
            .with_overrides(self.change.overrides.clone())
            .with_seeds(seeds)
            .with_tags(self.change.tags.clone())
            .with_author(author)
            .with_control(self.who.control)
            .with_revive(self.who.revive.clone())
            .with_script(script)
            .with_resolve_uris(self.resolve))
    }
}

pub(crate) async fn run_new(reg: &Catalog, args: NewFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    new_with(
        reg,
        &ctx,
        &args,
        &mut RealPreflight,
        crate::exp::target::resolve,
    )
    .await
}

/// `exp arm new` against `ctx`, with the preflight and the script resolver
/// given. After writing a script arm it runs the preflight once, unless
/// `--no-preflight`.
pub(crate) async fn new_with(
    reg: &Catalog,
    ctx: &ArmContext,
    args: &NewFlags,
    preflighter: &mut dyn Preflighter,
    target_fn: arms::TargetFn,
) -> Result<()> {
    let req = args.request()?;
    let draft =
        arms::draft_with(reg, ctx, &req, now_unix(), args.dry_run, target_fn).map_err(refused)?;
    if args.dry_run {
        if args.json {
            crate::cli::json_out::emit_tagged(&draft.report(&ctx.dir, false))?;
        } else {
            print_warnings(&draft.resolved.warnings);
            println!("would write {}:\n{}", draft.file.display(), draft.text);
            print!(
                "{}",
                crate::exp::diff::render_deltas(&draft.resolved.deltas)
            );
        }
        return Ok(());
    }
    let file = arms::write(&draft)?;
    if args.json {
        crate::cli::json_out::emit_tagged(&draft.report(&ctx.dir, true))?;
    } else {
        print_warnings(&draft.resolved.warnings);
        println!(
            "wrote {} ({})",
            file.display(),
            crate::exp::parent::short(&draft.resolved.fingerprint)
        );
        print!(
            "{}",
            crate::exp::diff::render_deltas(&draft.resolved.deltas)
        );
    }
    let script = draft.resolved.target.is_some();
    if script && !args.preflight.no_preflight {
        let record = preflighter
            .preflight(reg, &ctx.spec.name, &args.arm, args.preflight.request())
            .await?;
        if print_preflight(&record, args.json) {
            return Err(anyhow!(
                "the preflight of arm `{}` failed; its file stays. then: blut exp arm check {} {}",
                args.arm,
                ctx.spec.name,
                args.arm
            ));
        }
    }
    Ok(())
}

// ── list, show, diff ────────────────────────────────────────────────

/// Arguments of `exp arm list`.
#[derive(clap::Args, Debug)]
pub(crate) struct ListFlags {
    #[command(flatten)]
    target: ExpRef,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run_list(_reg: &Catalog, args: ListFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    let files = crate::exp::spec::arm_paths(&ctx.dir)?;
    let registered = arms::registered(&ctx);
    let seq = crate::exp::parent::champion_seq(&ctx).map_err(|e| anyhow!(e))?;
    let mut names: Vec<&String> = files.keys().chain(registered.keys()).collect();
    names.sort();
    names.dedup();
    let mut rows = Vec::new();
    for name in names {
        let record = registered.get(name);
        let file = files
            .contains_key(name)
            .then(|| crate::exp::spec::load_arm(&ctx.dir, name, &ctx.spec).ok())
            .flatten();
        let parent = record
            .map(|r| r.parent.clone())
            .or_else(|| file.as_ref().map(|f| f.parent.clone()));
        let stale = parent.as_ref().is_some_and(|p| {
            p.reference.starts_with('@')
                && p.champion_seq.is_some()
                && seq.is_some()
                && p.champion_seq != seq
        });
        rows.push(json!({
            "arm": name,
            "state": arms::state_name(&ctx, name),
            "revision": record.map(|r| r.revision),
            "control": record.map(|r| r.control).or(file.as_ref().map(|f| f.control)),
            "parent": parent.as_ref().map(|p| p.reference.clone()),
            "fingerprint": record.map(|r| r.config_fingerprint.clone()),
            "stale": stale,
            "file": files.contains_key(name),
            "hypothesis": record.map(|r| r.hypothesis.clone())
                .or(file.as_ref().map(|f| f.hypothesis.clone())),
        }));
    }
    if args.json {
        return crate::cli::json_out::emit_list("blut.arm-list/v1", "arms", &rows);
    }
    if rows.is_empty() {
        println!("experiment {} has no arms yet", ctx.spec.name);
        return Ok(());
    }
    println!(
        "{:<24} {:<10} {:>3} {:<16} {:<12} HYPOTHESIS",
        "ARM", "STATE", "REV", "PARENT", "CONFIG"
    );
    for row in rows {
        let text = |key: &str| row[key].as_str().unwrap_or("-").to_string();
        let mut state = text("state");
        if row["stale"] == json!(true) {
            state.push('*');
        }
        let config = row["fingerprint"]
            .as_str()
            .map_or("-", crate::exp::parent::short)
            .to_string();
        let revision = row["revision"]
            .as_u64()
            .map_or("-".to_string(), |r| r.to_string());
        let mut hypothesis = text("hypothesis");
        if hypothesis.chars().count() > 50 {
            hypothesis = hypothesis.chars().take(49).collect::<String>() + "…";
        }
        println!(
            "{:<24} {:<10} {:>3} {:<16} {:<12} {hypothesis}",
            text("arm"),
            state,
            revision,
            text("parent"),
            config
        );
    }
    println!("(* the champion moved since the arm was written: `blut exp arm rebase`)");
    Ok(())
}

/// Arguments of `exp arm show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowFlags {
    #[command(flatten)]
    target: ExpRef,
    /// The arm.
    arm: String,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run_show(reg: &Catalog, args: ShowFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    let arm = args.arm.as_str();
    let record = arms::revision(&ctx, arm, None);
    let file = crate::exp::spec::arm_path(&ctx.dir, arm).ok();
    let (resolved, mut notes) = match record {
        Some(record) => (record.resolved.clone(), Vec::new()),
        None => {
            if file.is_none() {
                return Err(usage(format!(
                    "experiment {} has no arm `{arm}`; `blut exp arm list {}` shows them",
                    ctx.spec.name, ctx.spec.name
                )));
            }
            let opts = ResolveOptions::new().with_offline(true);
            let (_, resolved) = arms::resolve_named(reg, &ctx, arm, &opts).map_err(refused)?;
            (
                resolved,
                vec!["not submitted yet: resolved from its file".to_string()],
            )
        }
    };
    if let Some(note) = script_changed(reg, &ctx, arm, &resolved) {
        notes.push(note);
    }
    let diff = crate::exp::diff::diff(reg, &ctx, &resolved);
    if args.json {
        return crate::cli::json_out::emit(
            "blut.arm-show/v1",
            json!({
                "arm": arm,
                "state": arms::state_name(&ctx, arm),
                "file": file,
                "revision": record.map(|r| r.revision),
                "hypothesis": record.map(|r| r.hypothesis.clone()),
                "disposition": arms::disposition(&ctx, arm),
                "resolved": resolved,
                "against_champion": diff.against_champion,
                "notes": notes,
            }),
        );
    }
    println!(
        "arm {} of {}: {}",
        arm,
        ctx.spec.name,
        arms::state_name(&ctx, arm)
    );
    if let Some(file) = &file {
        println!("  file: {}", file.display());
    }
    if let Some(record) = record {
        println!(
            "  revision {}, by {}{}",
            record.revision,
            record.author.id,
            if record.control { ", control" } else { "" }
        );
        println!("  hypothesis: {}", record.hypothesis);
    }
    if let Some(d) = arms::disposition(&ctx, arm) {
        println!("  {:?} by {}: {}", d.state, d.by, d.reason);
    }
    println!(
        "  parent: {}  config: {}",
        resolved.parent.reference,
        crate::exp::parent::short(&resolved.fingerprint)
    );
    println!("changes:");
    print!("{}", crate::exp::diff::render_deltas(&resolved.deltas));
    if !diff.against_champion.is_empty() {
        println!("against @champion:");
        print!(
            "{}",
            crate::exp::diff::render_deltas(&diff.against_champion)
        );
    }
    for note in notes.iter().chain(&diff.notes).chain(&resolved.warnings) {
        println!("note: {note}");
    }
    Ok(())
}

/// For a submitted script arm whose script changed since: what changed and
/// the command for a new arm.
fn script_changed(
    reg: &Catalog,
    ctx: &ArmContext,
    arm: &str,
    submitted: &ResolvedArm,
) -> Option<String> {
    let code = submitted.target.as_ref()?.code.as_deref()?;
    let decl = submitted.target.as_ref()?.decl.as_ref()?;
    let (_, now) =
        arms::resolve_named(reg, ctx, arm, &ResolveOptions::new().with_control(true)).ok()?;
    let now_code = now.target.as_ref()?.code.as_deref()?;
    (now_code != code).then(|| {
        let file = arms::script_file(decl).unwrap_or_else(|| "the script".to_string());
        format!(
            "{file} changed since {arm} was submitted; its trials keep the submitted code. To \
             try the change: blut exp arm new {} {} --from arm:{arm} --script {file} \
             --hypothesis …",
            ctx.spec.name,
            arms::next_name(ctx, arm)
        )
    })
}

/// Arguments of `exp arm diff`.
#[derive(clap::Args, Debug)]
pub(crate) struct DiffFlags {
    #[command(flatten)]
    target: ExpRef,
    /// The arm.
    arm: String,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run_diff(reg: &Catalog, args: DiffFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    let resolved = match arms::revision(&ctx, &args.arm, None) {
        Some(record) => record.resolved.clone(),
        None => {
            let opts = ResolveOptions::new().with_offline(true).with_control(true);
            arms::resolve_named(reg, &ctx, &args.arm, &opts)
                .map_err(refused)?
                .1
        }
    };
    let diff = crate::exp::diff::diff(reg, &ctx, &resolved);
    if args.json {
        return crate::cli::json_out::emit("blut.arm-diff/v1", &diff);
    }
    println!("{} against its parent {}:", diff.arm, diff.parent.reference);
    print!("{}", crate::exp::diff::render_deltas(&diff.deltas));
    if let Some(champion) = &diff.champion {
        println!(
            "against @champion ({}):",
            crate::exp::parent::short(champion)
        );
        print!(
            "{}",
            crate::exp::diff::render_deltas(&diff.against_champion)
        );
    }
    if !diff.code.is_empty() {
        println!("code:");
        for change in &diff.code {
            println!("  {}: {}", change.path, change.change);
        }
    }
    for input in &diff.inputs {
        println!("input: {input}");
    }
    for note in &diff.notes {
        println!("note: {note}");
    }
    Ok(())
}

// ── check ───────────────────────────────────────────────────────────

/// Arguments of `exp arm check`.
#[derive(clap::Args, Debug)]
pub(crate) struct CheckFlags {
    #[command(flatten)]
    target: ExpRef,
    /// The arm.
    arm: String,
    /// It may train its parent's config.
    #[arg(long)]
    control: bool,
    /// Try a config that was killed or rejected again, and say why.
    #[arg(long, value_name = "WHY")]
    revive: Option<String>,
    /// Resolve dataset:// and model:// handles before the compile check.
    #[arg(long)]
    resolve: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    preflight: PreflightFlags,
}

/// `exp arm check`: exit 0 when the arm passes, 2 when a check refuses it,
/// 1 when its preflight fails.
pub(crate) async fn run_check(reg: &Catalog, args: CheckFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    check_with(reg, &ctx, &args, &mut RealPreflight).await
}

pub(crate) async fn check_with(
    reg: &Catalog,
    ctx: &ArmContext,
    args: &CheckFlags,
    preflighter: &mut dyn Preflighter,
) -> Result<()> {
    let opts = ResolveOptions::new()
        .with_control(args.control)
        .with_revive(args.revive.clone())
        .with_resolve_uris(args.resolve);
    let (_, resolved) = arms::resolve_named(reg, ctx, &args.arm, &opts).map_err(refused)?;
    if args.json {
        crate::cli::json_out::emit_tagged(&resolved)?;
    } else {
        print_warnings(&resolved.warnings);
        println!(
            "arm {} passes its checks ({})",
            args.arm,
            crate::exp::parent::short(&resolved.fingerprint)
        );
    }
    if args.preflight.no_preflight {
        return Ok(());
    }
    let record = preflighter
        .preflight(reg, &ctx.spec.name, &args.arm, args.preflight.request())
        .await?;
    if print_preflight(&record, args.json) {
        return Err(anyhow!("the preflight of arm `{}` failed", args.arm));
    }
    Ok(())
}

// ── kill, park, revive ──────────────────────────────────────────────

macro_rules! disposition_verb {
    ($args:ident, $run:ident, $state:expr, $doc:literal) => {
        #[doc = $doc]
        #[derive(clap::Args, Debug)]
        pub(crate) struct $args {
            #[command(flatten)]
            target: ExpRef,
            /// The arm.
            arm: String,
            /// Why.
            #[arg(long)]
            reason: String,
            /// Print JSON.
            #[arg(long)]
            json: bool,
        }

        pub(crate) async fn $run(reg: &Catalog, args: $args) -> Result<()> {
            let ctx = context(&args.target)?;
            set_state(reg, &ctx, &args.arm, $state, &args.reason, args.json)
        }
    };
}

disposition_verb!(
    KillFlags,
    run_kill,
    ArmState::Killed,
    "Arguments of `exp arm kill`."
);
disposition_verb!(
    ParkFlags,
    run_park,
    ArmState::Parked,
    "Arguments of `exp arm park`."
);
disposition_verb!(
    ReviveFlags,
    run_revive,
    ArmState::Revived,
    "Arguments of `exp arm revive`."
);

fn set_state(
    reg: &Catalog,
    ctx: &ArmContext,
    arm: &str,
    state: ArmState,
    reason: &str,
    json: bool,
) -> Result<()> {
    let by = crate::exp::actor::acting_user();
    let change = arms::set_state(reg, ctx, arm, state, reason, &by, now_unix())
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    if json {
        crate::cli::json_out::emit("blut.arm-state-result/v1", &change)?;
    } else {
        let registered = if change.registered {
            " (registered first)"
        } else {
            ""
        };
        println!("arm {arm}: {:?}{registered}", change.state);
    }
    Ok(())
}

// ── rebase ──────────────────────────────────────────────────────────

/// Arguments of `exp arm rebase`.
#[derive(clap::Args, Debug)]
pub(crate) struct RebaseFlags {
    #[command(flatten)]
    target: ExpRef,
    /// The arm.
    arm: String,
    /// The new arm's name. Default: <arm>-r2, or the next free -rN.
    #[arg(long = "as", value_name = "NAME")]
    new_name: Option<String>,
    /// Check and print the file; write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run_rebase(reg: &Catalog, args: RebaseFlags) -> Result<()> {
    let ctx = context(&args.target)?;
    let draft = arms::rebase(
        reg,
        &ctx,
        &args.arm,
        args.new_name.as_deref(),
        now_unix(),
        args.dry_run,
    )
    .map_err(refused)?;
    let written = if args.dry_run {
        false
    } else {
        arms::write(&draft).context("write the rebased arm")?;
        true
    };
    if args.json {
        crate::cli::json_out::emit_tagged(&draft.report(&ctx.dir, written))?;
    } else {
        print_warnings(&draft.resolved.warnings);
        let verb = if written { "wrote" } else { "would write" };
        println!(
            "{verb} {} from {}, against the parent as it is now",
            draft.file.display(),
            args.arm
        );
        print!(
            "{}",
            crate::exp::diff::render_deltas(&draft.resolved.deltas)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exp::target::{TargetInput, TargetOutput};
    use blut_types::cookbook::NodeDecl;
    use blut_types::experiment::{
        Direction, ExperimentSpec, MetricPolicy, MetricRole, MetricSet, ResolvedTarget,
        ScriptTarget, SuiteSpec, TrialKeys,
    };
    use clap::Parser as _;
    use serde_json::Value;

    /// Counts its calls and returns `outcome`.
    struct Counting {
        calls: usize,
        outcome: PreflightOutcome,
    }

    #[async_trait::async_trait(?Send)]
    impl Preflighter for Counting {
        async fn preflight(
            &mut self,
            _reg: &Catalog,
            _exp: &str,
            arm: &str,
            _req: PreflightRequest,
        ) -> Result<PreflightRecord> {
            self.calls += 1;
            Ok(PreflightRecord::new(
                arm,
                "",
                "",
                "host",
                self.outcome.clone(),
            ))
        }
    }

    /// A script resolver that lays `[set]` over `{width: 1}`.
    fn fake_target(_reg: &Catalog, input: &TargetInput<'_>) -> Result<TargetOutput, Vec<String>> {
        let mut args = serde_json::json!({"width": 1});
        if let Some(Value::Object(set)) = input.arm.map(|a| &a.set) {
            for (k, v) in set {
                args[k] = v.clone();
            }
        }
        let target = ResolvedTarget::new("node", "exp-toy.train", TrialKeys::new("seed"))
            .with_code(Some("code-1".to_string()));
        Ok(TargetOutput {
            target,
            args,
            deltas: Vec::new(),
            unchecked: Vec::new(),
            warnings: Vec::new(),
        })
    }

    fn script_context(dir: &std::path::Path) -> ArmContext {
        let spec = ExperimentSpec::new(
            "toy",
            "node",
            "toy",
            "exp-toy.train",
            TrialKeys::new("seed"),
            SuiteSpec::from_score("score.py:score"),
            MetricSet::new(vec![MetricPolicy::new(
                "acc",
                Direction::Maximize,
                MetricRole::Target,
            )]),
        )
        .with_target(ScriptTarget::new(NodeDecl::running(
            "train",
            vec!["python".into(), "train.py".into()],
        )));
        let sources = Sources::new(
            dir.join("exp-ledger.jsonl"),
            dir.join("registry.db"),
            dir.join("lineage.db"),
            dir.join("jobs"),
        );
        ArmContext::new(
            spec,
            dir.join("experiments/toy"),
            Default::default(),
            sources,
        )
    }

    #[derive(clap::Parser)]
    struct Cli {
        #[command(subcommand)]
        cmd: ArmCommand,
    }

    fn new_args(extra: &[&str]) -> NewFlags {
        let argv = [
            "arm",
            "new",
            "toy",
            "wide",
            "--hypothesis",
            "wider is better",
        ]
        .into_iter()
        .chain(["--from", "defaults", "--set", "width=4"])
        .chain(extra.iter().copied());
        match Cli::parse_from(argv).cmd {
            ArmCommand::New(args) => args.flags().unwrap().unwrap(),
            other => panic!("{other:?}"),
        }
    }

    /// `arm new` runs the preflight once after writing a script arm, and not
    /// at all with `--no-preflight`. A failed preflight leaves the file and
    /// exits 1.
    #[tokio::test]
    async fn a_new_script_arm_is_preflighted_once() {
        let reg = Catalog::new();
        for (extra, calls) in [(&[][..], 1), (&["--no-preflight"][..], 0)] {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = script_context(tmp.path());
            let mut counting = Counting {
                calls: 0,
                outcome: PreflightOutcome::Passed,
            };
            new_with(&reg, &ctx, &new_args(extra), &mut counting, fake_target)
                .await
                .unwrap();
            assert_eq!(counting.calls, calls, "{extra:?}");
            let text = std::fs::read_to_string(ctx.dir.join("arms/wide.toml")).unwrap();
            assert!(text.contains("width = 4"), "{text}");
        }

        let tmp = tempfile::tempdir().unwrap();
        let ctx = script_context(tmp.path());
        let mut failing = Counting {
            calls: 0,
            outcome: PreflightOutcome::Failed,
        };
        let error = new_with(&reg, &ctx, &new_args(&[]), &mut failing, fake_target)
            .await
            .unwrap_err();
        assert_eq!(crate::cli::exit_code_of(&error), 1);
        assert!(
            error
                .to_string()
                .contains("then: blut exp arm check toy wide"),
            "{error}"
        );
        assert!(ctx.dir.join("arms/wide.toml").is_file());
        assert_eq!(failing.calls, 1);

        // A dry run writes nothing and runs no preflight.
        let tmp = tempfile::tempdir().unwrap();
        let ctx = script_context(tmp.path());
        let mut counting = Counting {
            calls: 0,
            outcome: PreflightOutcome::Passed,
        };
        new_with(
            &reg,
            &ctx,
            &new_args(&["--dry-run"]),
            &mut counting,
            fake_target,
        )
        .await
        .unwrap();
        assert_eq!(counting.calls, 0);
        assert!(!ctx.dir.join("arms/wide.toml").exists());
    }
}
