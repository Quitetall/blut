// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the smoke run left behind: the files it opened, its resource needs
//! and the items it scored.

use super::*;

/// What the program opened, from `<stage_dir>/opens`: a `.py` or `.pyc`
/// outside the copy and the interpreter's folders is code from the live tree;
/// other files give one warning per folder, with the `data` line to add.
pub(super) fn opens_checks(
    job_dir: &Path,
    idx: u32,
    node: &NodeArgs,
    ctx: &ArmContext,
    report: &mut Report,
) {
    let Some(dir) = stage_dir(job_dir, idx) else {
        return;
    };
    let Ok(bytes) = std::fs::read(dir.join(crate::commands::node::stage::OPENS_FILE)) else {
        return;
    };
    let root = spec::project_root(&ctx.spec, &ctx.dir)
        .ok()
        .map(|r| r.canonicalize().unwrap_or(r));
    let mut skip: Vec<PathBuf> = vec![job_dir.canonicalize().unwrap_or(job_dir.to_path_buf())];
    if let Some(env) = &node.env
        && let Ok(python) = crate::snapshot::env::interpreter(env)
    {
        // The environment, and the installation it was made from.
        let real = python.canonicalize().unwrap_or_else(|_| python.clone());
        for p in [python, real] {
            if let Some(prefix) = p.parent().and_then(Path::parent) {
                skip.push(prefix.to_path_buf());
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        skip.push(home.join(".local/lib"));
    }
    let base = root.clone().unwrap_or_default();
    for pin in &node.data {
        let full = expand(&base, &pin.path);
        skip.push(full.canonicalize().unwrap_or(full));
    }
    let opened = classify_opens(&bytes, &skip, root.as_deref());
    for path in &opened.code {
        report.error(
            "code.live",
            format!("the run read {path}, code outside the arm's copy"),
            Some(
                "put the file into the copy (`include` in [target]), or remove what imports it \
                 from the live tree"
                    .to_string(),
            ),
        );
    }
    for folder in &opened.folders {
        report.warn(
            "data.undeclared",
            format!("the run read files in {folder}, which is not declared data"),
            Some(format!("data = [\"{folder}\"]")),
        );
    }
}

/// Opened files, after the skipped and the system's folders are dropped.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Opened {
    /// Python files.
    pub(super) code: Vec<String>,
    /// Folders of other files, relative to the project when inside it.
    pub(super) folders: Vec<String>,
}

/// Folders a program reads that are never data.
const SYSTEM_DIRS: [&str; 9] = [
    "/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev", "/opt", "/nix",
];

pub(super) fn classify_opens(bytes: &[u8], skip: &[PathBuf], root: Option<&Path>) -> Opened {
    let mut code = BTreeSet::new();
    let mut folders = BTreeSet::new();
    let shown = |p: &Path| match root.and_then(|r| p.strip_prefix(r).ok()) {
        Some(rel) => rel.to_string_lossy().into_owned(),
        None => p.display().to_string(),
    };
    for raw in bytes.split(|b| *b == 0) {
        let Ok(text) = std::str::from_utf8(raw) else {
            continue;
        };
        let path = Path::new(text);
        if text.is_empty()
            || skip.iter().any(|s| path.starts_with(s))
            || SYSTEM_DIRS.iter().any(|s| path.starts_with(s))
            || path.is_dir()
        {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("py" | "pyc")) {
            code.insert(shown(path));
        } else if let Some(parent) = path.parent() {
            folders.insert(shown(parent));
        }
    }
    Opened {
        code: code.into_iter().collect(),
        folders: folders.into_iter().collect(),
    }
}

/// The GPU memory need to fill in, the RAM line to show, and the time
/// estimate.
pub(super) fn needs_and_estimate(
    smoke: &mut Smoke,
    target: &ResolvedTarget,
    decl: &NodeDecl,
    node: &NodeArgs,
    progress: Option<Progress>,
    report: &mut Report,
) {
    let Some(measured) = &smoke.measured else {
        return;
    };
    let declared = target
        .needs
        .as_ref()
        .map(|n| n.gpu.min_vram_mib)
        .filter(|v| *v > 0);
    match (measured.vram_peak_mib, declared) {
        (Some(peak), Some(declared)) if peak > declared => report.error(
            "needs.vram",
            format!(
                "the smoke run used {peak} MiB of GPU memory, more than the {declared} MiB \
                 declared"
            ),
            Some(format!("declare vram={}M in `needs`", fill_vram(peak))),
        ),
        (Some(peak), None) if peak > 0 => {
            let filled = fill_vram(peak);
            smoke.vram_mib_filled = Some(filled);
            report.note(
                "needs.vram_filled",
                format!("found {peak} MiB of GPU memory at the peak; trials ask for {filled} MiB"),
            );
        }
        _ => {}
    }
    if let Some(ram) = measured.ram_peak_mib {
        report.note(
            "needs.ram",
            format!(
                "found {ram} MiB of RAM at the peak; to reserve it, add ram={ram}M to `needs`. \
                 It is never filled in: a RAM need is also the run's memory limit"
            ),
        );
    }
    let progress = progress.filter(|p| !p.epoch_bar);
    if let Some(estimate) = estimate(measured, progress.as_ref(), decl, node) {
        report.note(
            "estimate",
            format!(
                "{} steps take about {} ({})",
                estimate.steps,
                super::diagnose::duration(estimate.wall_ms),
                estimate.basis
            ),
        );
        smoke.estimate = Some(estimate);
    }
}

/// `peak` × 1.15, rounded up to 256 MiB.
pub(super) fn fill_vram(peak: u64) -> u64 {
    let raised = (peak as f64 * VRAM_HEADROOM).ceil() as u64;
    raised.div_ceil(VRAM_STEP_MIB) * VRAM_STEP_MIB
}

/// `first step + steps × step time`, for the real run's step count: the
/// reported total, scaled when `smoke` changes exactly one number. Two or
/// more changes, an epoch bar or no total give none.
pub(super) fn estimate(
    measured: &Measured,
    progress: Option<&Progress>,
    decl: &NodeDecl,
    node: &NodeArgs,
) -> Option<TrainEstimate> {
    let progress = progress?;
    let step_ms = measured.step_ms_p50.or(progress.step_ms_p50)?;
    let first = measured
        .first_step_ms
        .or(progress.first_step_ms)
        .unwrap_or(0);
    let total = u64::try_from(progress.total?).ok()?;
    let (steps, basis) = match decl.smoke.len() {
        0 => (total, "the steps the run reported".to_string()),
        1 => {
            let (name, small) = decl.smoke.iter().next()?;
            let small = small.as_f64().filter(|v| *v > 0.0)?;
            let real = node.args.get(name).and_then(Value::as_f64)?;
            let factor = real / small;
            (
                (total as f64 * factor).round() as u64,
                format!("{total} smoke steps × {factor}: {name} is {real}, not {small}"),
            )
        }
        _ => return None,
    };
    let wall = first as f64 + steps as f64 * step_ms;
    Some(TrainEstimate::new(wall.round() as u64, steps, basis))
}

/// The scores of the eval job: the target metric is present and finite and
/// the ids are unique. The values go nowhere.
pub(super) fn items_checks(eval_dir: &Path, spec: &ExperimentSpec, report: &mut Report) {
    let text = stage_dir(eval_dir, 0)
        .map(|dir| dir.join("out").join(super::script_suite::ITEMS_FILE))
        .and_then(|file| std::fs::read_to_string(file).ok())
        .unwrap_or_default();
    let target = spec
        .metrics
        .metrics
        .iter()
        .find(|m| m.role == MetricRole::Target)
        .map(|m| m.metric.as_str());
    for (code, title, fix) in item_problems(&text, target) {
        report.error(code, title, fix);
    }
}

/// What is wrong with the items in `text`, as (code, title, fix).
pub(super) fn item_problems(
    text: &str,
    target: Option<&str>,
) -> Vec<(&'static str, String, Option<String>)> {
    let mut problems = Vec::new();
    let mut ids = BTreeSet::new();
    let (mut lines, mut missing, mut non_finite, mut duplicates) = (0, 0, 0, 0);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        lines += 1;
        let Ok(item) = serde_json::from_str::<Map<String, Value>>(line) else {
            // NaN is not JSON.
            non_finite += 1;
            continue;
        };
        if let Some(id) = item.get("id")
            && !ids.insert(id.to_string())
        {
            duplicates += 1;
        }
        if let Some(target) = target {
            match item
                .get("scores")
                .and_then(Value::as_object)
                .and_then(|s| s.get(target))
            {
                Some(value) if value.as_f64().is_some_and(f64::is_finite) => {}
                Some(_) => non_finite += 1,
                None => missing += 1,
            }
        }
    }
    let metric = target.unwrap_or("the target metric");
    if lines == 0 {
        problems.push((
            "score.no_items",
            "score() gave no items".to_string(),
            Some("yield (item id, {metric: value}) for each item".to_string()),
        ));
    }
    if missing > 0 {
        problems.push((
            "score.no_target_metric",
            format!("{missing} of {lines} items have no `{metric}`, the target metric"),
            Some(format!("give `{metric}` for every item in score()")),
        ));
    }
    if non_finite > 0 {
        problems.push((
            "score.non_finite",
            format!("{non_finite} of {lines} items have a `{metric}` that is not a finite number"),
            None,
        ));
    }
    if duplicates > 0 {
        problems.push((
            "score.duplicate_ids",
            format!("{duplicates} item ids occur more than once"),
            Some("give each item its own id".to_string()),
        ));
    }
    problems
}
