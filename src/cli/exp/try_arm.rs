// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp try`: a script from file to verdict in one command. Written by
//! package CF-examples.
//!
//! It is `blut exp arm new EXP ARM --script FILE`, then `blut exp submit EXP
//! ARM` when the preflight did not fail. It has no logic of its own beyond
//! choosing the names:
//!
//! - the experiment is the only one in `experiments/`, else `--exp` is needed;
//! - the arm is named after the file (`train_v2.py` gives `train-v2`). When
//!   that arm has a scorecard already, the first free `-2`, `-3`, … is used.
//!   When it has none, its file stays and `submit` makes the next revision of
//!   it from the edited script, so a script that crashed is fixed under its
//!   name;
//! - `--why` is the hypothesis, else `tried FILE`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use blut_types::experiment::is_valid_arm_name;
use clap::Parser as _;

use super::ExpCommand;
use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::arms::{self, ArmContext};
use crate::exp::champion::Sources;
use crate::exp::spec::{self, EXPERIMENTS_DIR, SpecSearch};
use crate::framework::Registry;

/// Arguments of `exp try`. Boxed, so the frozen `ExpCommand` stays small.
#[derive(clap::Args, Debug)]
pub(crate) struct TryArgs {
    #[command(flatten)]
    flags: Box<TryFlags>,
}

/// The flags of `exp try`.
#[derive(clap::Args, Debug)]
struct TryFlags {
    /// The training script, in the project.
    file: String,
    /// The experiment. Default: the only one in experiments/.
    #[arg(long)]
    exp: Option<String>,
    /// The arm's name. Default: from the file name.
    #[arg(long)]
    name: Option<String>,
    /// Why it should beat the champion. Default: `tried FILE`.
    #[arg(long)]
    why: Option<String>,
    /// k=v sets an argument of the script. Repeat it.
    #[arg(long = "set", value_name = "K=V")]
    set: Vec<String>,
    /// Seeds on each side, as `exp submit --seeds`.
    #[arg(long, value_name = "N")]
    seeds: Option<u32>,
    /// Drive the trials in this process, one at a time, and start no unit.
    #[arg(long)]
    foreground: bool,
    /// Do not follow the trials after starting them.
    #[arg(long)]
    no_follow: bool,
    /// Seconds the smoke run may take, instead of the experiment's.
    #[arg(long, value_name = "N")]
    run_secs: Option<u32>,
    /// The experiment's tenant.
    #[arg(long, default_value = "default")]
    tenant: String,
}

/// Parses the words after `blut exp` into an [`ExpCommand`].
#[derive(clap::Parser, Debug)]
#[command(no_binary_name = true)]
struct ExpWords {
    #[command(subcommand)]
    cmd: ExpCommand,
}

pub(crate) async fn run(reg: &Registry, args: TryArgs) -> Result<()> {
    let f = *args.flags;
    let cwd = std::env::current_dir()?;
    let exp = match &f.exp {
        Some(exp) => exp.clone(),
        None => only_experiment(&cwd)?,
    };
    let search = SpecSearch::from_env(None)?;
    let ctx = ArmContext::load(Sources::from_env()?, &exp, &f.tenant, &search)
        .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    let base = match &f.name {
        Some(name) => name.clone(),
        None => arm_name_of(&f.file)?,
    };
    let (arm, existing) = choose_arm(&ctx, &base)?;
    if existing && (!f.set.is_empty() || f.why.is_some()) {
        let file = spec::arm_path(&ctx.dir, &arm)
            .map_or_else(|_| format!("arm `{arm}`"), |p| p.display().to_string());
        return Err(usage(format!(
            "arm `{arm}` exists and has no score yet, so this revises it from its file, and \
             --set and --why would not reach it. Edit {file}, or pass --name for a new arm"
        )));
    }
    let tenant = ["--tenant", f.tenant.as_str()];
    let run_secs = f.run_secs.map(|n| n.to_string());
    let mut preflight: Vec<&str> = Vec::new();
    if let Some(n) = &run_secs {
        preflight.extend(["--run-secs", n.as_str()]);
    }

    if existing {
        println!("arm `{arm}` has no score yet: checking it again, then submitting");
        let mut words = vec!["arm", "check", exp.as_str(), arm.as_str()];
        words.extend(tenant);
        words.extend(&preflight);
        exp_command(reg, &words).await?;
    } else {
        let hypothesis = f.why.clone().unwrap_or_else(|| format!("tried {}", f.file));
        let mut words = vec![
            "arm",
            "new",
            exp.as_str(),
            arm.as_str(),
            "--hypothesis",
            hypothesis.as_str(),
            "--script",
            f.file.as_str(),
        ];
        for set in &f.set {
            words.extend(["--set", set.as_str()]);
        }
        words.extend(tenant);
        words.extend(&preflight);
        exp_command(reg, &words).await?;
    }

    let seeds = f.seeds.map(|n| n.to_string());
    let mut words = vec!["submit", exp.as_str(), arm.as_str()];
    if let Some(n) = &seeds {
        words.extend(["--seeds", n.as_str()]);
    }
    if f.foreground {
        words.push("--foreground");
    }
    if f.no_follow {
        words.push("--no-follow");
    }
    words.extend(tenant);
    exp_command(reg, &words).await
}

/// Run `blut exp WORDS…`.
async fn exp_command(reg: &Registry, words: &[&str]) -> Result<()> {
    let parsed = ExpWords::try_parse_from(words.iter().map(OsString::from))
        .map_err(|e| CliExit::new(EXIT_USAGE, e.render()))?;
    Box::pin(super::run(reg, parsed.cmd)).await
}

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

/// The arm name a file gives: its stem in lower case, each character an arm
/// name cannot hold as `-`. `train_v2.py` gives `train-v2`.
fn arm_name_from_file(file: &str) -> Option<String> {
    let stem = Path::new(file).file_stem()?.to_str()?;
    let name: String = stem
        .chars()
        .map(|c| match c.to_ascii_lowercase() {
            c @ ('a'..='z' | '0'..='9') => c,
            _ => '-',
        })
        .collect();
    let name = name.trim_matches('-').to_string();
    is_valid_arm_name(&name).then_some(name)
}

fn arm_name_of(file: &str) -> Result<String> {
    arm_name_from_file(file).ok_or_else(|| {
        usage(format!(
            "{file} gives no arm name (a lower-case letter or digit, then a-z, 0-9 and -); \
             pass --name"
        ))
    })
}

/// The arm `exp try` uses for `base`, and whether it exists already.
///
/// - No such arm: `base`, new.
/// - It has a scorecard: the first of `base-2`, `base-3`, … that has neither
///   a file nor a registration, new.
/// - A trial of it is queued or running: refused, since a revision would not
///   reach that trial.
/// - Otherwise: `base`, existing; `submit` revises it.
fn choose_arm(ctx: &ArmContext, base: &str) -> Result<(String, bool)> {
    let taken = |name: &str| {
        spec::arm_path(&ctx.dir, name).is_ok() || !arms::revisions(ctx, name).is_empty()
    };
    if !taken(base) {
        return Ok((base.to_string(), false));
    }
    let (live, scored) = arms::trial_status(ctx, base);
    if scored {
        let free = (2u32..)
            .map(|n| format!("{base}-{n}"))
            .find(|name| !taken(name))
            .ok_or_else(|| anyhow!("no free name after {base}"))?;
        println!("arm `{base}` has a score already: this is arm `{free}`");
        return Ok((free, false));
    }
    if live {
        return Err(usage(format!(
            "a trial of arm `{base}` is queued or running, and would not see this change. Wait \
             for it (`blut exp watch {} {base}`), or pass --name",
            ctx.spec.name
        )));
    }
    Ok((base.to_string(), true))
}

/// The one experiment in the nearest `experiments/` folder, walking up from
/// `cwd` to the git root, then in `$BLUT_EXP_DIR`.
fn only_experiment(cwd: &Path) -> Result<String> {
    let mut folders: Vec<PathBuf> = Vec::new();
    for folder in cwd.ancestors() {
        folders.push(folder.join(EXPERIMENTS_DIR));
        if folder.join(".git").exists() {
            break;
        }
    }
    if let Some(dir) = std::env::var_os(spec::EXP_DIR_ENV).filter(|v| !v.is_empty()) {
        folders.push(PathBuf::from(dir));
    }
    for folder in folders {
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter(|e| e.path().join(spec::EXPERIMENT_FILE).is_file())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        match names.as_slice() {
            [] => {}
            [one] => return Ok(one.clone()),
            many => {
                return Err(usage(format!(
                    "{} holds {} experiments ({}); pass --exp",
                    folder.display(),
                    many.len(),
                    many.join(", ")
                )));
            }
        }
    }
    Err(usage(
        "no experiments/ folder with an experiment.toml here or above; pass --exp, or run \
         `blut exp init NAME --script FILE --score FILE:FUNC --metric NAME:higher:MIN`",
    ))
}

#[cfg(test)]
mod tests {
    use super::arm_name_from_file;

    #[test]
    fn a_file_name_gives_an_arm_name() {
        assert_eq!(
            arm_name_from_file("train_v2.py").as_deref(),
            Some("train-v2")
        );
        assert_eq!(
            arm_name_from_file("src/Train LR.py").as_deref(),
            Some("train-lr")
        );
        assert_eq!(arm_name_from_file("_x_.py").as_deref(), Some("x"));
        assert_eq!(arm_name_from_file("___.py"), None);
        // Names starting with `champion` are the engine's.
        assert_eq!(arm_name_from_file("champion.py"), None);
    }
}
