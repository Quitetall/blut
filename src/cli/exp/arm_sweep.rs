// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp arm sweep` and `import`: arms from the HPO samplers. Written by
//! package EX-sweep.
//!
//! What a sweep does is [`crate::exp::generate`]'s; this file reads flags and
//! prints. Exit codes (D7): 0 done, 2 a usage or spec error, which includes
//! a space the recipe refuses and a sweep past `[arms].max_generated`.

use std::path::PathBuf;

use anyhow::{Context as _, Result, anyhow};

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::arms::{self, ArmContext, ArmErrors};
use crate::exp::champion::Sources;
use crate::exp::generate::{self, Algo, ImportRequest, SweepRequest, SweepSource};
use crate::exp::spec::SpecSearch;
use crate::framework::Catalog;
use crate::hpo::space::SearchSpace;

/// Defines a verb's argument type: the raw words after it, parsed into
/// `$flags` only when it runs, as `exp arm`'s other verbs are (a debug
/// build gives every clap argument its own stack slots).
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
    SweepArgs => SweepFlags, "sweep";
    ImportArgs => ImportFlags, "import";
}

/// The commands of `exp arm sweep` and `exp arm import`, as they parse when
/// they run, for tests that walk every command.
// Only the Unix-only json_schema_tests walk uses it.
#[cfg(all(test, unix))]
pub(super) fn deferred_commands() -> Vec<clap::Command> {
    use clap::Args as _;
    vec![
        SweepFlags::augment_args(clap::Command::new("sweep")),
        ImportFlags::augment_args(clap::Command::new("import")),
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

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

/// Arms that do not pass their checks are a spec error (exit 2).
fn refused(errors: ArmErrors) -> anyhow::Error {
    for warning in &errors.warnings {
        eprintln!("warning: {warning}");
    }
    CliExit::wrap(EXIT_USAGE, anyhow!(errors))
}

/// Which experiment, found where.
#[derive(clap::Args, Debug, Clone)]
pub(crate) struct Target {
    /// The experiment.
    exp: String,
    /// Its spec directory. Default: found as docs/EXPERIMENTS.md describes.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// The owning tenant.
    #[arg(long, default_value = "default")]
    tenant: String,
}

fn context(target: &Target) -> Result<ArmContext> {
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

// ── sweep ───────────────────────────────────────────────────────────

/// The flags of `exp arm sweep`.
#[derive(clap::Args, Debug)]
pub(crate) struct SweepFlags {
    #[command(flatten)]
    target: Target,
    /// Why the arms should beat what they start from.
    #[arg(long)]
    hypothesis: String,
    #[command(flatten)]
    space: SpaceFlags,
    #[command(flatten)]
    draw: DrawFlags,
    /// What the arms start from: @champion, @<alias>, job:<id>[:<trial>],
    /// arm:<name> or defaults.
    #[arg(long, value_name = "REF")]
    from: Option<String>,
    /// Check and print the arms; write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// Where the configs come from.
#[derive(clap::Args, Debug)]
pub(crate) struct SpaceFlags {
    /// A grid axis, k=a,b or k=range(start,stop[,step]). Repeat it; every
    /// combination is an arm.
    #[arg(long = "sweep", value_name = "K=A,B", conflicts_with_all = ["space", "param"])]
    sweep: Vec<String>,
    /// A search-space YAML file: a `dims:` map of argument path to
    /// distribution. Relative to the spec directory when not found here.
    #[arg(long, value_name = "FILE")]
    space: Option<PathBuf>,
    /// An inline dimension, `lr=loguniform(1e-5,1e-2)`. Repeat it; it wins
    /// over --space.
    #[arg(long = "param", value_name = "NAME=FN(...)")]
    param: Vec<String>,
    /// The sampler over a space: random, grid, tpe, gp or mvtpe.
    #[arg(long, value_name = "ALGO", default_value = "random")]
    algo: String,
    /// Points per continuous dimension of a grid over a space.
    #[arg(long, value_name = "N", default_value_t = generate::DEFAULT_GRID_LEVELS)]
    levels: usize,
}

/// How many arms, drawn how, named how.
#[derive(clap::Args, Debug)]
pub(crate) struct DrawFlags {
    /// How many arms. Default: 1 from a sampler, every new point of a grid.
    #[arg(long, value_name = "N")]
    n: Option<u32>,
    /// The seed the sampler's seed is derived from.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// The metric the sampler learns from. Default: the first target.
    #[arg(long, value_name = "METRIC")]
    objective: Option<String>,
    /// Arm names are <prefix>-<n>, continuing across sweeps.
    #[arg(long, value_name = "PREFIX")]
    prefix: Option<String>,
}

impl SweepFlags {
    fn request(&self, ctx: &ArmContext) -> Result<SweepRequest> {
        let s = &self.space;
        let source = if !s.sweep.is_empty() {
            if s.algo != "random" && s.algo != "grid" {
                return Err(usage(format!(
                    "--sweep is a grid; --algo {} needs --space or --param",
                    s.algo
                )));
            }
            SweepSource::Axes(s.sweep.clone())
        } else {
            let algo = Algo::parse(&s.algo).map_err(usage)?;
            let mut space = match &s.space {
                Some(file) => {
                    let path = if file.exists() || file.is_absolute() {
                        file.clone()
                    } else {
                        ctx.dir.join(file)
                    };
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("read {}", path.display()))
                        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
                    SearchSpace::from_yaml(&text)
                        .map_err(|e| usage(format!("{}: {e}", path.display())))?
                }
                None => SearchSpace::default(),
            };
            for param in &s.param {
                let (name, dist) = SearchSpace::parse_param(param).map_err(usage)?;
                space.dims.insert(name, dist);
            }
            if space.dims.is_empty() {
                return Err(usage(
                    "a sweep needs --sweep k=a,b, or --space FILE or --param NAME=FN(...)",
                ));
            }
            SweepSource::Space {
                space,
                algo,
                levels: s.levels.max(1),
            }
        };
        Ok(SweepRequest::new(&self.hypothesis, source)
            .with_n(self.draw.n)
            .with_seed(self.draw.seed)
            .with_objective(self.draw.objective.clone())
            .with_prefix(self.draw.prefix.clone())
            .with_from(self.from.clone()))
    }
}

pub(crate) async fn run_sweep(reg: &Catalog, args: SweepArgs) -> Result<()> {
    let Some(flags) = args.flags()? else {
        return Ok(());
    };
    let ctx = context(&flags.target)?;
    let req = flags.request(&ctx)?;
    let sweep = generate::plan(
        reg,
        &ctx,
        &req,
        crate::exp::champion::now_unix(),
        flags.dry_run,
    )
    .map_err(refused)?;
    if !flags.dry_run {
        generate::write(&sweep)?;
    }
    let written = !flags.dry_run;
    if flags.json {
        return crate::cli::json_out::emit_tagged(&sweep.report(&ctx.dir, written));
    }
    for warning in &sweep.warnings {
        eprintln!("warning: {warning}");
    }
    let verb = if written { "wrote" } else { "would write" };
    for draft in &sweep.drafts {
        println!(
            "{verb} {} ({}) {}",
            draft
                .file
                .strip_prefix(&ctx.dir)
                .unwrap_or(&draft.file)
                .display(),
            crate::exp::parent::short(&draft.resolved.fingerprint),
            compact(&draft.arm.set)
        );
    }
    for skip in &sweep.skipped {
        println!(
            "skipped {} ({}): {} of {}",
            compact(&skip.set),
            crate::exp::parent::short(&skip.fingerprint),
            skip.reason,
            skip.of
        );
    }
    if sweep.drafts.is_empty() {
        println!("no new arms: every config drawn was tried already");
    }
    let made = sweep.generated_before + sweep.drafts.len() as u32;
    println!(
        "{} {} from {} arm(s) of history; {made} of {} generated arms",
        sweep.algo,
        if written { "made" } else { "would make" },
        sweep.history.len(),
        sweep.max_generated,
    );
    println!(
        "each generated arm is tested at family size {}: effective alpha {:.6} \
         (alpha / max_looks / {})",
        sweep.family_size, sweep.effective_alpha, sweep.family_size
    );
    Ok(())
}

/// `{"a": {"b": 1}}` as `a.b=1`.
fn compact(set: &serde_json::Value) -> String {
    fn walk(prefix: &str, value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    let path = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    walk(&path, v, out);
                }
            }
            other => out.push(format!("{prefix}={other}")),
        }
    }
    let mut out = Vec::new();
    walk("", set, &mut out);
    out.join(" ")
}

// ── import ──────────────────────────────────────────────────────────

/// The flags of `exp arm import`.
#[derive(clap::Args, Debug)]
pub(crate) struct ImportFlags {
    #[command(flatten)]
    target: Target,
    /// The arm's name.
    arm: String,
    /// The HPO job, and its trial; the best completed trial by default.
    #[arg(long, value_name = "JOB[:TRIAL]")]
    hpo: String,
    /// Why it should beat what it starts from.
    #[arg(long)]
    hypothesis: String,
    /// What it starts from: @champion, @<alias>, job:<id>[:<trial>],
    /// arm:<name> or defaults.
    #[arg(long, value_name = "REF")]
    from: Option<String>,
    /// Check and print the file; write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// `JOB[:TRIAL]`.
fn job_and_trial(text: &str) -> Result<(String, Option<u32>)> {
    match text.rsplit_once(':') {
        Some((job, trial)) if !job.is_empty() => {
            let trial = trial
                .parse::<u32>()
                .map_err(|_| usage(format!("--hpo {text}: the trial is a number, JOB:TRIAL")))?;
            Ok((job.to_string(), Some(trial)))
        }
        _ if !text.is_empty() => Ok((text.to_string(), None)),
        _ => Err(usage("--hpo needs a job")),
    }
}

pub(crate) async fn run_import(reg: &Catalog, args: ImportArgs) -> Result<()> {
    let Some(flags) = args.flags()? else {
        return Ok(());
    };
    let ctx = context(&flags.target)?;
    let (job, trial) = job_and_trial(&flags.hpo)?;
    let (job, manifest) =
        crate::cli::hpo::resolve_hpo_job(Some(job)).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    let lines = crate::jobs::read_status_lines(&job).map_err(|e| anyhow!("read status: {e}"))?;
    let board = crate::hpo::leaderboard(&manifest, &lines);
    let req = ImportRequest::new(&flags.arm, &flags.hypothesis, &job)
        .with_trial(trial)
        .with_from(flags.from.clone());
    let draft = generate::import(
        reg,
        &ctx,
        &req,
        &manifest,
        &board,
        crate::exp::champion::now_unix(),
        flags.dry_run,
    )
    .map_err(refused)?;
    if !flags.dry_run {
        arms::write(&draft)?;
    }
    if flags.json {
        return crate::cli::json_out::emit_tagged(&draft.report(&ctx.dir, !flags.dry_run));
    }
    for warning in &draft.resolved.warnings {
        eprintln!("warning: {warning}");
    }
    if flags.dry_run {
        println!("would write {}:\n{}", draft.file.display(), draft.text);
    } else {
        println!(
            "wrote {} ({})",
            draft.file.display(),
            crate::exp::parent::short(&draft.resolved.fingerprint)
        );
    }
    print!(
        "{}",
        crate::exp::diff::render_deltas(&draft.resolved.deltas)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpo_references_split_at_the_last_colon() {
        assert_eq!(job_and_trial("j-1").unwrap(), ("j-1".to_string(), None));
        assert_eq!(
            job_and_trial("j-1:3").unwrap(),
            ("j-1".to_string(), Some(3))
        );
        assert!(job_and_trial("j-1:x").is_err());
        assert!(job_and_trial("").is_err());
    }

    #[test]
    fn the_set_prints_as_dotted_paths() {
        let set = serde_json::json!({"lr": 0.1, "opt": {"name": "adam"}});
        assert_eq!(compact(&set), "lr=0.1 opt.name=\"adam\"");
    }
}
