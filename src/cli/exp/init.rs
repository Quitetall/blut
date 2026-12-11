// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp init`. Written by package EX-spec.
//!
//! Writes `experiment.toml` for a recipe, a script or a command, checks it,
//! and declares the experiment in the experiment ledger. It writes nothing
//! when the check fails, and it never claims the model name (D3): the first
//! `exp champion set` does.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, anyhow, bail};
use blut_types::cookbook::{ArgDecl, NodeDecl};
use blut_types::experiment::{EXPERIMENT_SCHEMA, ExpRecord, ExperimentDeclared};
use serde_json::{Value, json};

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::ledger::ExpLedger;
use crate::exp::scaffold::{self, Scaffold};
use crate::exp::spec::{self, EXPERIMENT_FILE, EXPERIMENTS_DIR};
use crate::framework::Registry;
use crate::tenant::Tenant;

/// The seeds a new experiment lists.
const FIRST_SEEDS: &str = "[0, 1, 2, 3, 4]";

/// Arguments of `exp init`. Boxed, so the frozen `ExpCommand` stays small.
#[derive(clap::Args, Debug)]
pub(crate) struct InitArgs {
    #[command(flatten)]
    flags: Box<InitFlags>,
}

/// The flags of `exp init`.
#[derive(clap::Args, Debug)]
struct InitFlags {
    /// The experiment's name: 1 to 64 of A-Z, a-z, 0-9, _ and -.
    exp: String,
    /// The recipe that trains.
    #[arg(long, requires = "model", conflicts_with = "script")]
    recipe: Option<String>,
    /// The model name whose @champion the experiment moves. Default for a
    /// script: the experiment's name.
    #[arg(long)]
    model: Option<String>,
    /// The stage whose output is the model, when the recipe's cookbook does
    /// not say.
    #[arg(long, requires = "recipe")]
    model_stage: Option<String>,
    /// A suite one of this binary's cookbooks offers.
    #[arg(long, conflicts_with_all = ["suite_recipe", "score"])]
    suite: Option<String>,
    /// An eval recipe as the suite.
    #[arg(long, requires = "model_arg", conflicts_with = "score")]
    suite_recipe: Option<String>,
    /// The argument of the eval recipe that takes the model's path.
    #[arg(long, requires = "suite_recipe")]
    model_arg: Option<String>,
    /// A training script in the project; it is read, not run.
    #[arg(long)]
    script: Option<String>,
    /// A scoring function in the project, FILE:FUNC; it is read, not run.
    #[arg(long, value_name = "FILE:FUNC")]
    score: Option<String>,
    /// A target metric: its name, which way is better and the smallest gain
    /// worth having. Repeat it for several.
    #[arg(long = "metric", value_name = "NAME:higher|lower:MIN_EFFECT")]
    metrics: Vec<String>,
    /// Where to write experiment.toml. Default: $BLUT_EXP_DIR/<exp>, else
    /// experiments/<exp> in the current directory.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// The owning tenant.
    #[arg(long, default_value = "default")]
    tenant: String,
    /// Hash the suite's dataset:// handles instead of resolving them.
    #[arg(long)]
    offline: bool,
    /// Print the declaration as JSON.
    #[arg(long)]
    json: bool,
    /// The training program and its arguments, after `--`.
    #[arg(last = true, value_name = "PROGRAM ARGS")]
    command: Vec<String>,
}

/// What trains.
#[derive(Clone, Copy)]
enum TargetForm<'a> {
    Recipe(&'a str),
    Script(&'a str),
    Command(&'a [String]),
}

/// What scores.
#[derive(Clone, Copy)]
enum SuiteForm<'a> {
    Named(&'a str),
    Recipe(&'a str, &'a str),
    Score(&'a str),
}

fn usage(message: impl std::fmt::Display) -> anyhow::Error {
    CliExit::new(EXIT_USAGE, message)
}

pub(crate) async fn run(reg: &Registry, args: InitArgs) -> Result<()> {
    let cwd = std::env::current_dir().context("read the current directory")?;
    let exp_dir = std::env::var_os(spec::EXP_DIR_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let ledger = ExpLedger::at(ExpLedger::default_path()?);
    let args = &*args.flags;
    let report = init(reg, args, &cwd, exp_dir.as_deref(), &ledger)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report.to_json())?);
    } else {
        print!("{}", report.text(&cwd));
    }
    Ok(())
}

/// What `exp init` did.
struct Report {
    file: PathBuf,
    declared: ExperimentDeclared,
    read: Vec<String>,
    notes: Vec<String>,
    warnings: Vec<String>,
    check_target: bool,
}

impl Report {
    fn to_json(&self) -> Value {
        json!({
            "file": self.file.display().to_string(),
            "declared": self.declared,
            "read": self.read,
            "notes": self.notes,
            "warnings": self.warnings,
        })
    }

    fn text(&self, cwd: &Path) -> String {
        let shown = self.file.strip_prefix(cwd).unwrap_or(&self.file);
        let exp = &self.declared.experiment;
        let mut out = String::new();
        for line in &self.read {
            let _ = writeln!(out, "{line}");
        }
        for warning in &self.warnings {
            let _ = writeln!(out, "warning: {warning}");
        }
        for note in &self.notes {
            let _ = writeln!(out, "note: {note}");
        }
        if self.check_target {
            let _ = writeln!(
                out,
                "wrote {}. Check its [target] table, then:",
                shown.display()
            );
        } else {
            let _ = writeln!(out, "wrote {}", shown.display());
            let _ = writeln!(
                out,
                "declared {exp} in tenant {}: suite {}, policy {}",
                self.declared.tenant,
                short(&self.declared.suite_hash),
                short(&self.declared.policy_hash)
            );
            let _ = writeln!(out, "next:");
        }
        let _ = writeln!(
            out,
            "  blut exp champion set {exp} --train --reason \"first baseline\""
        );
        out
    }
}

fn short(hash: &str) -> &str {
    hash.get(..12).unwrap_or(hash)
}

fn init(
    reg: &Registry,
    args: &InitFlags,
    cwd: &Path,
    exp_dir: Option<&Path>,
    ledger: &ExpLedger,
) -> Result<Report> {
    let exp = args.exp.as_str();
    if !blut_types::experiment::is_valid_exp_name(exp) {
        return Err(usage(format!(
            "`{exp}` cannot name an experiment: 1 to 64 of A-Z, a-z, 0-9, _ and -"
        )));
    }
    let tenant = Tenant::parse(&args.tenant)
        .ok_or_else(|| usage(format!("--tenant {} is not a tenant", args.tenant)))?;
    let target = match (&args.recipe, &args.script, args.command.as_slice()) {
        (Some(recipe), None, []) => TargetForm::Recipe(recipe),
        (None, Some(script), []) => TargetForm::Script(script),
        (None, None, [_, ..]) => TargetForm::Command(&args.command),
        (None, None, []) => {
            return Err(usage(
                "say what trains: --recipe R --model M, --script FILE, or -- PROGRAM ARGS",
            ));
        }
        _ => {
            return Err(usage(
                "say what trains once: --recipe, --script and -- PROGRAM ARGS exclude each other",
            ));
        }
    };
    let suite = match (&args.suite, &args.suite_recipe, &args.score) {
        (Some(name), None, None) => SuiteForm::Named(name),
        (None, Some(recipe), None) => {
            SuiteForm::Recipe(recipe, args.model_arg.as_deref().unwrap_or_default())
        }
        (None, None, Some(score)) => SuiteForm::Score(score),
        _ => {
            return Err(usage(
                "say what scores: --suite NAME, --suite-recipe R --model-arg A, or --score \
                 FILE:FUNC",
            ));
        }
    };
    if args.metrics.is_empty() {
        return Err(usage(
            "name at least one target metric: --metric NAME:higher|lower:MIN_EFFECT",
        ));
    }
    let metrics = args
        .metrics
        .iter()
        .map(|metric| metric_table(metric))
        .collect::<Result<Vec<_>>>()?;

    let dir = match (&args.dir, exp_dir) {
        (Some(dir), _) => cwd.join(dir),
        (None, Some(root)) => cwd.join(root).join(exp),
        (None, None) => cwd.join(EXPERIMENTS_DIR).join(exp),
    };
    let file = dir.join(EXPERIMENT_FILE);
    if file.exists() {
        bail!(
            "{} exists already; edit it, or remove it to start again",
            file.display()
        );
    }
    let tenant_key = tenant.to_string();
    if let Some(earlier) = spec::latest_declared(ledger, &tenant_key, exp)? {
        bail!(
            "experiment `{exp}` is declared already in tenant {tenant_key} (spec dir {}); `exp \
             init` declares a new experiment",
            earlier.spec_dir
        );
    }

    let mut text = String::new();
    let _ = writeln!(text, "schema = {}", quote(EXPERIMENT_SCHEMA));
    let _ = writeln!(text, "name = {}", quote(exp));
    if !tenant.is_default() {
        let _ = writeln!(text, "tenant = {}", quote(&tenant_key));
    }
    let mut read = Vec::new();
    let mut notes = Vec::new();
    let mut warnings = Vec::new();
    let model = args.model.as_deref().unwrap_or(exp);
    let scripted = match target {
        TargetForm::Recipe(recipe) => {
            let (section, note) = recipe_target(reg, recipe, model, args.model_stage.as_deref())?;
            text.push_str(&section);
            notes.extend(note);
            None
        }
        TargetForm::Script(script) => {
            let project = project_root(&dir, cwd);
            let script = in_project(&project, cwd, script)?;
            let scaffold = scaffold::from_script(&project, None, &script)?;
            Some((project, scaffold, script))
        }
        TargetForm::Command(argv) => {
            let project = project_root(&dir, cwd);
            let scaffold = scaffold::from_command(&project, argv)?;
            Some((project, scaffold, argv.join(" ")))
        }
    };
    let mut root = None;
    let mut train_data = Vec::new();
    if let Some((project, scaffold, what)) = scripted {
        read.push(format!(
            "{what}   (read, not run)   {}",
            scaffold.notes.join("; ")
        ));
        let written_root = (project != default_root(&dir)).then_some(project.as_path());
        text.push_str(&script_target(&scaffold, model, written_root)?);
        train_data.clone_from(&scaffold.decl.data);
        root = Some((project, scaffold.python));
    }
    let _ = writeln!(text, "\n[seeds]\nlist = {FIRST_SEEDS}");
    match suite {
        SuiteForm::Named(name) => {
            let _ = writeln!(text, "\n[suite]\nname = {}", quote(name));
        }
        SuiteForm::Recipe(recipe, model_arg) => {
            let _ = writeln!(
                text,
                "\n[suite]\nrecipe = {}\nmodel_arg = {}",
                quote(recipe),
                quote(model_arg)
            );
        }
        SuiteForm::Score(score) => {
            let (project, python) = match root {
                Some((project, python)) => (project, python),
                None => (project_root(&dir, cwd), None),
            };
            let data = scaffold::suite_data(&project, python.as_deref(), score)?;
            let file = score.rsplit_once(':').map_or(score, |(file, _)| file);
            read.push(format!(
                "{file}   (read, not run)   {}{}",
                score.rsplit_once(':').map_or("", |(_, function)| function),
                if data.is_empty() {
                    String::new()
                } else {
                    format!("; {}", data.join(", "))
                }
            ));
            for shared in data.iter().filter(|path| train_data.contains(path)) {
                warnings.push(format!(
                    "{shared} is given to training and to scoring; a model scored on what it \
                     was trained on looks better than it is"
                ));
            }
            let _ = writeln!(text, "\n[suite]\nscore = {}", quote(score));
            if !data.is_empty() {
                let _ = writeln!(text, "data = {}", list(&data));
            }
            if args.recipe.is_some() {
                notes.push(
                    "a recipe's checkpoint names no loader, so [suite] needs `python`, the \
                     interpreter that scores it, and `loader`, a function in your project that \
                     loads it (file.py:function); add both before `exp champion set`"
                        .to_string(),
                );
            }
        }
    }
    for metric in &metrics {
        text.push_str(metric);
    }
    if matches!(suite, SuiteForm::Score(_)) {
        let _ = writeln!(
            text,
            "\n[stats]\nlevel = \"auto\"\nmax_looks = 2\n\n[budget]\ngpu_hours = \"unlimited\""
        );
    }
    let _ = writeln!(text, "\n[policy]\npromotion = \"approve\"");

    let parsed = spec::parse_experiment(&text).map_err(|errors| {
        CliExit::wrap(EXIT_USAGE, anyhow!(errors.to_string())).context(format!(
            "the experiment.toml `exp init` would write for `{exp}`"
        ))
    })?;
    let checked = spec::validate(&parsed, &dir, reg);
    if !checked.is_ok() {
        let errors = spec::SpecErrors::new(&file, checked.errors);
        return Err(CliExit::wrap(
            EXIT_USAGE,
            anyhow!("{errors}\nnothing was written"),
        ));
    }
    warnings.extend(checked.warnings);

    let new_dir = !dir.exists();
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    write_new(&file, &text)?;
    let declared = match declare(reg, &parsed, &dir, args.offline, ledger) {
        Ok(declared) => declared,
        Err(error) => {
            // The file was ours from create_new: leave nothing half done.
            let _ = std::fs::remove_file(&file);
            if new_dir {
                let _ = std::fs::remove_dir(&dir);
            }
            return Err(error.context("nothing was written"));
        }
    };
    Ok(Report {
        file,
        declared,
        read,
        notes,
        warnings,
        check_target: parsed.target.is_some(),
    })
}

/// Build the declaration of `spec` and append it, unless an earlier one of
/// the same experiment got there first.
fn declare(
    reg: &Registry,
    spec: &blut_types::experiment::ExperimentSpec,
    dir: &Path,
    offline: bool,
    ledger: &ExpLedger,
) -> Result<ExperimentDeclared> {
    let declared = spec::declared(spec, dir, reg, offline)?;
    let record: ExpRecord = declared.clone().into();
    ledger
        .append_checked(&record, |read| {
            let taken = read.records.iter().any(|record| {
                matches!(record, ExpRecord::ExperimentDeclared(earlier)
                    if earlier.experiment == declared.experiment
                        && earlier.tenant == declared.tenant)
            });
            if taken {
                return Err(crate::error::TrainError::other(format!(
                    "experiment `{}` was declared by another process just now",
                    declared.experiment
                )));
            }
            Ok(())
        })
        .with_context(|| format!("append to {}", ledger.path().display()))?;
    Ok(declared)
}

/// Write `text` to `file`, which must not exist yet.
fn write_new(file: &Path, text: &str) -> Result<()> {
    use std::io::Write as _;
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(file)
        .with_context(|| format!("create {}", file.display()))?;
    out.write_all(text.as_bytes())
        .with_context(|| format!("write {}", file.display()))
}

/// The folder that holds `experiments/` when `dir` is
/// `<project>/experiments/<exp>`.
fn default_root(dir: &Path) -> PathBuf {
    let experiments = dir.parent();
    match experiments.and_then(Path::file_name) {
        Some(name) if name == EXPERIMENTS_DIR => experiments
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default(),
        _ => PathBuf::new(),
    }
}

/// The project a script belongs to: the folder that holds `experiments/`,
/// else the current directory.
fn project_root(dir: &Path, cwd: &Path) -> PathBuf {
    let root = default_root(dir);
    if root.as_os_str().is_empty() {
        cwd.to_path_buf()
    } else {
        root
    }
}

/// `script`, as the person typed it, relative to `project`.
fn in_project(project: &Path, cwd: &Path, script: &str) -> Result<String> {
    let path = cwd.join(script);
    let relative = path.strip_prefix(project).map_err(|_| {
        usage(format!(
            "{script} is outside the project folder {}",
            project.display()
        ))
    })?;
    Ok(relative.to_string_lossy().replace('\\', "/"))
}

/// `[target]` of a recipe, and a note when the cookbook did not say how the
/// seed reaches it.
fn recipe_target(
    reg: &Registry,
    recipe: &str,
    model: &str,
    model_stage: Option<&str>,
) -> Result<(String, Option<String>)> {
    if reg.find(recipe).is_none() {
        return Err(usage(format!(
            "recipe `{recipe}` is not in this binary's cookbooks; `blut recipe list` shows them"
        )));
    }
    let hints = reg.experiment_hints(recipe).unwrap_or_default();
    let model_stage = match model_stage.map(str::to_string).or(hints.model_stage) {
        Some(stage) => stage,
        None => {
            let stages = spec::recipe_stages(recipe, reg)?;
            return Err(usage(format!(
                "recipe `{recipe}`'s cookbook does not say which stage makes the model; pass \
                 --model-stage, one of: {}",
                stages.join(", ")
            )));
        }
    };
    let mut text = String::new();
    let _ = writeln!(
        text,
        "\n[target]\nkind = \"recipe\"\nrecipe = {}\nmodel = {}\nmodel_stage = {}",
        quote(recipe),
        quote(model),
        quote(&model_stage)
    );
    let note = hints.seed_arg.is_none().then(|| {
        format!(
            "recipe `{recipe}`'s cookbook does not say which argument takes the seed; [trial] \
             seed_arg is `seed`"
        )
    });
    let seed_arg = hints.seed_arg.unwrap_or_else(|| "seed".to_string());
    let _ = writeln!(text, "\n[trial]\nseed_arg = {}", quote(&seed_arg));
    if let Some(run_arg) = &hints.run_arg {
        let _ = writeln!(text, "run_arg = {}", quote(run_arg));
    }
    if !hints.locked.is_empty() {
        let _ = writeln!(text, "locked = {}", list(&hints.locked));
    }
    Ok((text, note))
}

/// `[target]` of a script, from what the scaffold read. `root` is written when
/// it is not the folder that holds `experiments/`.
fn script_target(scaffold: &Scaffold, model: &str, root: Option<&Path>) -> Result<String> {
    let decl: &NodeDecl = &scaffold.decl;
    let mut text = String::new();
    let _ = writeln!(
        text,
        "\n[target]\nkind = \"script\"\nmodel = {}",
        quote(model)
    );
    if let Some(root) = root {
        let _ = writeln!(text, "root = {}", quote(&root.display().to_string()));
    }
    match &decl.call {
        Some(call) => {
            let _ = writeln!(text, "call = {}", quote(call));
        }
        None => {
            let _ = writeln!(text, "run = {}", list(&decl.run));
        }
    }
    if let Some(python) = &scaffold.python {
        let _ = writeln!(text, "python = {}", quote(python));
    }
    if let Some(lock) = &scaffold.lock {
        let _ = writeln!(text, "lock = {}", quote(lock));
    }
    if !decl.data.is_empty() {
        let _ = writeln!(text, "data = {}", list(&decl.data));
    }
    if !scaffold.exclude.is_empty() {
        let _ = writeln!(text, "exclude = {}", list(&scaffold.exclude));
    }
    if !decl.env_pass.is_empty() {
        let _ = writeln!(text, "env_pass = {}", list(&decl.env_pass));
    }
    if let Some((_, output)) = decl.model_output() {
        if let Some(loader) = &output.loader {
            let _ = writeln!(text, "loader = {}", quote(loader));
        }
        if let Some(from) = &output.from {
            let _ = writeln!(text, "saves = {}", quote(from));
        }
    }
    if !decl.smoke.is_empty() {
        let smoke: serde_json::Map<String, Value> = decl.smoke.clone().into_iter().collect();
        let _ = writeln!(text, "smoke = {}", literal(&Value::Object(smoke))?);
    }
    if !decl.args.is_empty() {
        text.push_str("\n[target.args]\n");
        for (name, arg) in &decl.args {
            let _ = writeln!(text, "{} = {}", key(name), arg_literal(arg)?);
        }
    }
    Ok(text)
}

/// An argument as `[target.args]` writes it: its default alone when that says
/// everything, else the full declaration.
fn arg_literal(arg: &ArgDecl) -> Result<String> {
    if let Some(default) = &arg.default
        && ArgDecl::from_scalar(default.clone()) == *arg
    {
        return literal(default);
    }
    let mut table = serde_json::to_value(arg).context("serialize an argument")?;
    if let Some(fields) = table.as_object_mut() {
        fields.retain(|_, value| !value.is_null());
    }
    literal(&table)
}

/// `NAME:higher|lower:MIN_EFFECT` as a `[[metric]]` table.
fn metric_table(text: &str) -> Result<String> {
    let parts: Vec<&str> = text.split(':').collect();
    let [name, direction, min_effect] = parts.as_slice() else {
        return Err(usage(format!(
            "--metric {text}: write NAME:higher|lower:MIN_EFFECT, such as accuracy:higher:0.002"
        )));
    };
    let direction = match direction.trim().to_ascii_lowercase().as_str() {
        "higher" | "max" | "maximize" => "maximize",
        "lower" | "min" | "minimize" => "minimize",
        other => {
            return Err(usage(format!(
                "--metric {text}: `{other}` is not a direction; write higher or lower"
            )));
        }
    };
    let min_effect: f64 = min_effect
        .trim()
        .parse()
        .ok()
        .filter(|effect: &f64| effect.is_finite() && *effect >= 0.0)
        .ok_or_else(|| {
            usage(format!(
                "--metric {text}: `{min_effect}` is not a smallest gain of 0 or more"
            ))
        })?;
    Ok(format!(
        "\n[[metric]]\nmetric = {}\nrole = \"target\"\ndirection = \"{direction}\"\nmin_effect = \
         {}\n",
        quote(name.trim()),
        toml::Value::Float(min_effect)
    ))
}

fn quote(text: &str) -> String {
    toml::Value::String(text.to_string()).to_string()
}

fn list(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|item| quote(item)).collect();
    format!("[{}]", quoted.join(", "))
}

/// A TOML key: bare when it can be.
fn key(name: &str) -> String {
    let bare = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if bare { name.to_string() } else { quote(name) }
}

/// `value` as a TOML value on one line.
fn literal(value: &Value) -> Result<String> {
    Ok(match value {
        Value::Null => bail!("null has no TOML form"),
        Value::Bool(flag) => flag.to_string(),
        Value::Number(number) => match (number.as_i64(), number.as_u64(), number.as_f64()) {
            (Some(n), _, _) => n.to_string(),
            (None, Some(n), _) => n.to_string(),
            (None, None, Some(x)) => toml::Value::Float(x).to_string(),
            _ => bail!("{number} has no TOML form"),
        },
        Value::String(text) => quote(text),
        Value::Array(items) => {
            let items = items.iter().map(literal).collect::<Result<Vec<_>>>()?;
            format!("[{}]", items.join(", "))
        }
        Value::Object(fields) if fields.is_empty() => "{}".to_string(),
        Value::Object(fields) => {
            let fields = fields
                .iter()
                .map(|(name, item)| Ok(format!("{} = {}", key(name), literal(item)?)))
                .collect::<Result<Vec<_>>>()?;
            format!("{{ {} }}", fields.join(", "))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::cookbook::OutputDecl;
    use std::collections::BTreeMap;

    /// What the script reader would find in the design's train.py.
    fn digits_scaffold() -> Scaffold {
        let args = BTreeMap::from([
            ("lr".to_string(), ArgDecl::from_scalar(json!(0.001))),
            ("steps".to_string(), ArgDecl::from_scalar(json!(3000))),
            ("width".to_string(), ArgDecl::from_scalar(json!(128))),
        ]);
        let model = OutputDecl::new("exp-digits.model")
            .with_path(".".to_string())
            .with_loader("train.py:load_model".to_string());
        let run = [
            "python", "train.py", "{args}", "--seed", "{seed}", "--out", "{out}",
        ];
        let decl = NodeDecl::running("train", run.map(String::from).to_vec())
            .with_args(args)
            .with_outputs(BTreeMap::from([("model".to_string(), model)]))
            .with_data(vec!["data/train.npz".to_string()])
            .with_smoke(BTreeMap::from([("steps".to_string(), json!(50))]));
        Scaffold {
            decl,
            python: Some(".venv/bin/python".to_string()),
            lock: Some("uv.lock".to_string()),
            exclude: vec!["out".to_string()],
            notes: Vec::new(),
        }
    }

    /// The `[target]` table matches the design's experiment.toml (§1.2).
    #[test]
    fn the_script_target_is_written_as_the_design_shows() {
        let text = script_target(&digits_scaffold(), "digits", None).unwrap();
        assert_eq!(
            text,
            r#"
[target]
kind = "script"
model = "digits"
run = ["python", "train.py", "{args}", "--seed", "{seed}", "--out", "{out}"]
python = ".venv/bin/python"
lock = "uv.lock"
data = ["data/train.npz"]
exclude = ["out"]
loader = "train.py:load_model"
smoke = { steps = 50 }

[target.args]
lr = 0.001
steps = 3000
width = 128
"#
        );
    }

    #[test]
    fn a_full_argument_is_written_as_a_table() {
        let arg = ArgDecl::new(blut_types::cookbook::ArgType::Int)
            .with_default(json!(3))
            .with_min(1.0);
        assert_eq!(
            arg_literal(&arg).unwrap(),
            "{ default = 3, min = 1.0, type = \"int\" }"
        );
    }

    #[test]
    fn metrics_read_name_direction_and_effect() {
        assert_eq!(
            metric_table("accuracy:higher:0.002").unwrap(),
            "\n[[metric]]\nmetric = \"accuracy\"\nrole = \"target\"\ndirection = \
             \"maximize\"\nmin_effect = 0.002\n"
        );
        assert!(
            metric_table("loss:lower:0")
                .unwrap()
                .contains("\"minimize\"")
        );
        for bad in [
            "accuracy",
            "accuracy:up:0.1",
            "accuracy:higher:-1",
            "a:higher:x",
        ] {
            let error = metric_table(bad).unwrap_err();
            assert_eq!(crate::cli::exit_code_of(&error), EXIT_USAGE, "{bad}");
        }
    }

    #[test]
    fn keys_are_bare_when_they_can_be() {
        assert_eq!(key("lr"), "lr");
        assert_eq!(key("a.b"), "\"a.b\"");
    }

    #[test]
    fn the_default_root_holds_experiments() {
        let dir = Path::new("/p/experiments/digits");
        assert_eq!(default_root(dir), PathBuf::from("/p"));
        assert_eq!(default_root(Path::new("/elsewhere/digits")), PathBuf::new());
        assert_eq!(
            project_root(Path::new("/elsewhere/digits"), Path::new("/cwd")),
            PathBuf::from("/cwd")
        );
    }
}
