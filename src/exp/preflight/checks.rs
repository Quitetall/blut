// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Step 1: the static checks of an arm.

use super::*;

pub(super) async fn check(
    reg: &Catalog,
    ctx: &ArmContext,
    subject: &Subject,
    report: &mut Report,
) -> Option<Script> {
    stage_hooks(reg, ctx, subject, report).await;
    let target = subject.script_target()?.clone();
    let node: NodeArgs = match serde_json::from_value(subject.resolved.args.clone()) {
        Ok(node) => node,
        Err(e) => {
            report.error(
                "arm.args",
                format!("the arm's node arguments do not read back: {e}"),
                None,
            );
            return None;
        }
    };
    let decl = target.decl.clone().unwrap_or_default();
    script_checks(ctx, subject, &target, &node, &decl, report).await;
    suite_checks(ctx, subject, &target, report);
    Some(Script { node, decl, target })
}

/// Call each stage's own `preflight` hook on the train plan. It starts no
/// process.
async fn stage_hooks(reg: &Catalog, ctx: &ArmContext, subject: &Subject, report: &mut Report) {
    let tspec = trial_spec(ctx, subject, &subject.resolved);
    let plan = match super::trial::build_train_plan_with(reg, &tspec, &TrainInputs::new()) {
        Ok(built) => built.plan,
        Err(e) => {
            report.error(
                "plan.compile",
                format!(
                    "the train plan of arm `{}` does not compile: {e:#}",
                    subject.arm()
                ),
                None,
            );
            return;
        }
    };
    for node in &plan.nodes {
        if let Err(e) = node.stage.preflight_erased(&node.args).await {
            report.error(
                "stage.preflight",
                format!("stage `{}` refuses its arguments: {e}", node.stage.name()),
                None,
            );
        }
    }
}

/// The trial spec of a preflight: the first seed, as its first trial would
/// have, with the arm's config fingerprint.
pub(super) fn trial_spec(ctx: &ArmContext, subject: &Subject, arm: &ResolvedArm) -> TrialSpec {
    let seed = ctx.spec.seeds.list.first().copied().unwrap_or(0);
    let marker = TrialMarker::new(
        &ctx.spec.name,
        &ctx.tenant,
        subject.arm(),
        seed,
        0,
        TrialRole::Train,
        TrialPurpose::Challenger,
    )
    .with_config_fingerprint(subject.resolved.fingerprint.clone());
    super::trial::trial_spec(&ctx.spec, arm, &marker, subject.pins.clone())
}

/// A copy of a code snapshot in a temporary folder.
fn copy_of(id: &str) -> anyhow::Result<(tempfile::TempDir, PathBuf)> {
    let dir = tempfile::tempdir().context("create a folder for the copy")?;
    let tree = dir.path().join("copy");
    crate::snapshot::code::materialize(id, &tree)?;
    let tree = tree.canonicalize().unwrap_or(tree);
    Ok((dir, tree))
}

/// `file.py:function` as its two parts.
fn split_ref(text: &str) -> Option<(&str, &str)> {
    text.rsplit_once(':')
        .filter(|(file, func)| file.ends_with(".py") && !func.is_empty())
}

/// The checks of a script arm's own files, in its copy.
async fn script_checks(
    ctx: &ArmContext,
    subject: &Subject,
    target: &ResolvedTarget,
    node: &NodeArgs,
    decl: &NodeDecl,
    report: &mut Report,
) {
    let frozen = subject.frozen.is_some();
    let root = spec::project_root(&ctx.spec, &ctx.dir).ok();

    // Where it writes.
    let writes = decl.run.iter().any(|word| word.contains("{out"))
        || decl.outputs.values().any(|out| out.from.is_some());
    if !writes && decl.call.is_none() {
        report.error(
            "script.no_output",
            "the program has no place to write that BLUT collects",
            Some(
                "add \"--out\", \"{out}\" to `run`, or say where it saves the model with \
                 `saves = \"<path>\"`"
                    .to_string(),
            ),
        );
    }

    // The data.
    if let Some(root) = &root {
        for pin in &node.data {
            if let Err(e) = crate::snapshot::data::locate(root, pin) {
                report.error(
                    "data.missing",
                    format!("data `{}` is not there as it was pinned: {e:#}", pin.path),
                    Some("put the file back, or make a new arm with the new data".to_string()),
                );
            }
        }
    }

    // Room to write.
    if let Ok(jobs) = crate::paths::jobs_dir()
        && let crate::broker::rules::Reading::Value(gib) =
            crate::broker::probe::disk_free_gib(nearest_existing(&jobs))
        && gib < MIN_FREE_GIB
    {
        report.error(
            "disk.full",
            format!(
                "{} has {gib:.2} GiB free, less than the {MIN_FREE_GIB} GiB a run needs",
                jobs.display()
            ),
            Some("free some space there, or set LAMU_TRAIN_JOBS_DIR to a larger disk".to_string()),
        );
    }

    // Seeds.
    if subject.seeds > 1 && !target.uses_seed {
        report.error(
            "seed.unused",
            format!(
                "{} seeds of a script that does not use its seed would be copies of one run",
                subject.seeds
            ),
            Some(
                "add a `--seed` argument and pass it to the random generators, or give the arm \
                 one seed (--seeds 1)"
                    .to_string(),
            ),
        );
    }

    // The interpreter and the copy.
    let Some(env) = &node.env else {
        report.note(
            "script.no_env",
            "not a Python environment: the files were not read",
        );
        return;
    };
    let python = match crate::snapshot::env::interpreter(env) {
        Ok(python) => python,
        Err(e) => {
            report.error("env.missing", format!("{e:#}"), None);
            return;
        }
    };
    let (_keep, copy) = match copy_of(&node.code) {
        Ok(copy) => copy,
        Err(e) => {
            report.error(
                "code.missing",
                format!("the arm's code snapshot cannot be read: {e:#}"),
                Some(format!(
                    "make the arm again: blut exp arm new {} {} --script FILE",
                    ctx.spec.name,
                    subject.arm()
                )),
            );
            return;
        }
    };

    // The program's file, its guard and its loader, from the copy.
    let file = arms::script_file(decl).filter(|f| f.ends_with(".py"));
    let mut facts: BTreeMap<String, ScriptFacts> = BTreeMap::new();
    if let Some(file) = &file
        && let Some(found) = read_facts(&python, &copy, file, &mut facts, report)
        && !decl.run.is_empty()
        && !found.main_guard
    {
        report.error(
            "script.main_guard",
            format!(
                "{file} has no `if __name__ == \"__main__\":` guard; scoring imports the file \
                 and would train again"
            ),
            Some(guard_fix(file)),
        );
    }
    match target.loader.as_deref() {
        Some(loader) => {
            if let Some((loader_file, func)) = split_ref(loader)
                && let Some(found) = read_facts(&python, &copy, loader_file, &mut facts, report)
                && !found.functions.iter().any(|f| f == func)
            {
                report.error(
                    "script.no_loader",
                    format!("{loader_file} has no function `{func}`, the loader {loader}"),
                    Some(format!(
                        "add `def {func}(path):` to {loader_file}: it rebuilds the model from \
                         the folder the program saved"
                    )),
                );
            }
        }
        None if subject.pins.is_some() && ctx.spec.suite.loader.is_none() => report.error(
            "script.no_loader",
            "nothing loads the model this script saves, so it cannot be scored",
            Some(
                "add `def load_model(path):` to the script and `loader = \
                 \"train.py:load_model\"` to its [target] or [script]"
                    .to_string(),
            ),
        ),
        None => {}
    }

    // Paths and downloads, from the live file: its defaults name the files a
    // person has. A frozen arm reads nothing there.
    if !frozen && let (Some(root), Some(file)) = (&root, &file) {
        match crate::snapshot::script::read(&python, &root.join(file)) {
            Ok(live) => {
                path_checks(root, file, &live, node, &copy, report);
                if let Some(first) = live.fetches.first() {
                    report.warn(
                        "script.fetches",
                        format!(
                            "{file} downloads by name ({first}{}): what it fetches is not pinned",
                            if live.fetches.len() > 1 { ", …" } else { "" }
                        ),
                        Some(
                            "download it once into the project and declare it in `data`"
                                .to_string(),
                        ),
                    );
                }
            }
            Err(e) => report.warn(
                "script.live",
                format!(
                    "{file} in the project could not be read: {}",
                    last_line(&format!("{e:#}"))
                ),
                None,
            ),
        }
    }

    // The environment.
    if frozen {
        if let Ok(check) = crate::snapshot::env::verify(env)
            && !check.changed.is_empty()
        {
            report.warn(
                "env.changed",
                format!(
                    "the environment changed since the arm was submitted: {}",
                    check.changed.join(", ")
                ),
                None,
            );
        }
    } else if let (Some(root), Some(lock)) = (
        &root,
        ctx.spec.target.as_ref().and_then(|t| t.lock.as_deref()),
    ) && let Ok(snapshot) = crate::snapshot::env::probe(&python, root, &[])
        && let Ok(diffs) = crate::snapshot::env::lock_differences(&snapshot, &root.join(lock))
        && !diffs.is_empty()
    {
        report.warn(
            "env.lock",
            format!("the environment differs from {lock}: {}", diffs.join("; ")),
            Some(format!("`uv sync` makes it match {lock}")),
        );
    }

    // Project modules resolve to the copy.
    let live = if frozen { None } else { root.as_deref() };
    match module_origins(&python, &copy, &node.pythonpath, live).await {
        Ok(origins) => {
            for (module, places) in origins {
                if let Some(outside) = places.iter().find(|p| !Path::new(p).starts_with(&copy)) {
                    report.error(
                        "import.live_tree",
                        format!(
                            "module `{module}` resolves to {outside}, not to the arm's copy: the \
                             run would import files nobody hashed"
                        ),
                        Some(format!(
                            "put `{module}` into the copy (`include` in [target]), or remove the \
                             editable install that points at the project"
                        )),
                    );
                }
            }
        }
        Err(e) => report.warn(
            "import.unchecked",
            format!("could not check where project modules resolve: {e:#}"),
            None,
        ),
    }
}

/// The facts of `rel` in the copy, read once. A file that does not parse is
/// an error.
fn read_facts<'a>(
    python: &Path,
    copy: &Path,
    rel: &str,
    facts: &'a mut BTreeMap<String, ScriptFacts>,
    report: &mut Report,
) -> Option<&'a ScriptFacts> {
    if !facts.contains_key(rel) {
        match crate::snapshot::script::read(python, &copy.join(rel)) {
            Ok(found) => {
                facts.insert(rel.to_string(), found);
            }
            Err(e) => {
                report.error(
                    "script.parse",
                    format!("{rel} does not parse: {}", last_line(&format!("{e:#}"))),
                    Some(format!("fix {rel}, then check again")),
                );
                return None;
            }
        }
    }
    facts.get(rel)
}

/// The two lines a file without a `__main__` guard needs.
fn guard_fix(file: &str) -> String {
    format!(
        "put its top-level work under these two lines at the end of {file}:\n    if __name__ == \
         \"__main__\":\n        main()"
    )
}

/// `path`, else its nearest ancestor that exists.
fn nearest_existing(path: &Path) -> &Path {
    path.ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| Path::new("/"))
}

/// The last line of `text`: a traceback's message.
pub(super) fn last_line(text: &str) -> &str {
    text.lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or(text)
        .trim()
}

/// Every existing path a default or a literal of `file` names must be
/// declared data or in the copy.
fn path_checks(
    root: &Path,
    file: &str,
    facts: &ScriptFacts,
    node: &NodeArgs,
    copy: &Path,
    report: &mut Report,
) {
    let script = root.join(file);
    let base = script.parent().unwrap_or(root);
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut seen = BTreeSet::new();
    for named in facts.path_args.values().chain(facts.path_literals.iter()) {
        let Ok(full) = expand(base, named).canonicalize() else {
            continue;
        };
        let shown = match full.strip_prefix(&root) {
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => full.display().to_string(),
        };
        if !seen.insert(shown.clone()) {
            continue;
        }
        let declared = node.data.iter().any(|pin| {
            let pinned = expand(&root, &pin.path);
            full.starts_with(pinned.canonicalize().unwrap_or(pinned))
        });
        let copied = full.starts_with(&root) && copy.join(&shown).exists();
        if !declared && !copied {
            report.warn(
                "data.undeclared",
                format!("{file} names {shown}, which is neither declared data nor in the copy"),
                Some(format!("data = [\"{shown}\"]")),
            );
        }
    }
}

/// `named` as a path: `~/` expanded, relative to `base`.
pub(super) fn expand(base: &Path, named: &str) -> PathBuf {
    let path = match named.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(named),
    };
    if path.is_absolute() {
        path
    } else {
        base.join(path)
    }
}

/// Where each project module resolves in `python`, with the copy's import
/// folders first, as in the run.
pub(super) async fn module_origins(
    python: &Path,
    copy: &Path,
    pythonpath: &[String],
    live: Option<&Path>,
) -> anyhow::Result<BTreeMap<String, Vec<String>>> {
    let roots: Vec<String> = if pythonpath.is_empty() {
        vec![".".to_string()]
    } else {
        pythonpath.to_vec()
    };
    let cwd = tempfile::tempdir().context("create an empty folder for the module check")?;
    let mut cmd = tokio::process::Command::new(python);
    cmd.arg("-I")
        .arg("-c")
        .arg(MODULE_CHECK)
        .arg(copy)
        .arg(serde_json::to_string(&roots)?)
        .arg(live.map(Path::as_os_str).unwrap_or_default())
        .env_clear()
        .current_dir(cwd.path())
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null());
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    let out = tokio::time::timeout(MODULE_CHECK_TIMEOUT, cmd.output())
        .await
        .map_err(|_| anyhow!("{} did not answer within 30 s", python.display()))??;
    if !out.status.success() {
        anyhow::bail!(
            "{} failed: {}",
            python.display(),
            last_line(&String::from_utf8_lossy(&out.stderr))
        );
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

/// The suite's own checks: its scorer and guard, the champion's suite and
/// loader.
fn suite_checks(ctx: &ArmContext, subject: &Subject, target: &ResolvedTarget, report: &mut Report) {
    let exp = &ctx.spec.name;
    if let Some(pins) = &subject.pins {
        score_file_checks(ctx, pins, target, report);
    }
    let Some(champion) = champion_pins(ctx) else {
        report.note(
            "suite.no_champion",
            "no champion yet: the suite is not compared with one",
        );
        return;
    };
    if !subject.suite_hash.is_empty() && champion.suite_hash != subject.suite_hash {
        report.error(
            "suite.changed",
            format!(
                "the suite ({}) is not the one the champion was scored with ({})",
                super::parent::short(&subject.suite_hash),
                super::parent::short(&champion.suite_hash)
            ),
            Some(format!(
                "score the champion with this suite first: blut exp champion rescore {exp}"
            )),
        );
    }
    let loader = champion
        .arm
        .as_deref()
        .and_then(|arm| arm_record(ctx, arm))
        .and_then(|resolved| resolved.target.as_ref()?.loader.clone());
    if subject.pins.is_some() && loader.is_none() && ctx.spec.suite.loader.is_none() {
        report.error(
            "champion.no_loader",
            "nothing loads the champion's model, so the suite cannot score it",
            Some(
                "set `[suite] loader = \"score.py:load_checkpoint\"`, a function that loads the \
                 champion's checkpoint"
                    .to_string(),
            ),
        );
    }
}

/// `score.py` from the suite's copy: the scorer exists and the file has a
/// guard. The suite's file list is shown.
fn score_file_checks(
    ctx: &ArmContext,
    pins: &SuitePins,
    target: &ResolvedTarget,
    report: &mut Report,
) {
    let Some(code) = &pins.code else {
        report.error(
            "suite.unfrozen",
            "the suite was frozen without its code",
            Some(format!("declare it again: blut exp init {}", ctx.spec.name)),
        );
        return;
    };
    if let Ok(files) = super::script_suite::files_of(code) {
        report.note("suite.files", format!("suite files: {}", files.join(", ")));
    }
    if let Ok(root) = spec::project_root(&ctx.spec, &ctx.dir) {
        for pin in &pins.data {
            if let Err(e) = crate::snapshot::data::locate(&root, pin) {
                report.error(
                    "data.missing",
                    format!(
                        "the suite's data `{}` is not there as it was frozen: {e:#}",
                        pin.path
                    ),
                    Some(format!(
                        "put the file back, or declare the new data with `blut exp champion \
                         rescore {}`",
                        ctx.spec.name
                    )),
                );
            }
        }
    }
    let Some((file, func)) = split_ref(&pins.entry) else {
        return;
    };
    let Some(python) = target
        .env
        .as_deref()
        .and_then(|env| crate::snapshot::env::interpreter(env).ok())
    else {
        return;
    };
    let read = copy_of(code)
        .and_then(|(_keep, copy)| crate::snapshot::script::read(&python, &copy.join(file)));
    match read {
        Ok(facts) => {
            if !facts.functions.iter().any(|f| f == func) {
                report.error(
                    "suite.no_scorer",
                    format!("{file} has no function `{func}`, the scorer {}", pins.entry),
                    Some(format!(
                        "add `def {func}(model, device):` to {file}, yielding (item id, \
                         {{metric: value}})"
                    )),
                );
            }
            if !facts.main_guard {
                report.error(
                    "suite.main_guard",
                    format!("{file} has no `if __name__ == \"__main__\":` guard"),
                    Some(guard_fix(file)),
                );
            }
        }
        Err(e) => report.error(
            "suite.parse",
            format!("{file} does not parse: {}", last_line(&format!("{e:#}"))),
            Some(format!(
                "fix {file}, then: blut exp champion rescore {}",
                ctx.spec.name
            )),
        ),
    }
}

/// The pins of the experiment's current champion.
fn champion_pins(ctx: &ArmContext) -> Option<ChampionPins> {
    ctx.read
        .records
        .iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ChampionChanged(c)
                if c.model == ctx.spec.model
                    && c.alias == CHAMPION_ALIAS
                    && spec::tenant_key(&c.tenant) == ctx.tenant =>
            {
                Some(c.pins.clone())
            }
            _ => None,
        })
        .flatten()
}

/// The newest registration of arm `arm`.
fn arm_record<'a>(ctx: &'a ArmContext, arm: &str) -> Option<&'a ResolvedArm> {
    arms::revisions(ctx, arm).last().map(|a| &a.resolved)
}
