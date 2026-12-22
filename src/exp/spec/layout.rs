// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Where the files of a spec directory are, and finding a spec directory.

use super::*;

// ── the layout of a spec directory ──────────────────────────────────

/// The file of arm `arm` in the spec directory `dir`: `arms/<arm>.toml` or
/// `arms/<arm>/arm.toml`. Both at once is an error, and so is neither.
pub fn arm_path(dir: &Path, arm: &str) -> anyhow::Result<PathBuf> {
    let flat = dir.join(ARMS_DIR).join(format!("{arm}.toml"));
    let nested = dir.join(ARMS_DIR).join(arm).join(ARM_FILE);
    match (flat.is_file(), nested.is_file()) {
        (true, false) => Ok(flat),
        (false, true) => Ok(nested),
        (true, true) => bail!(
            "arm `{arm}` has two files, {} and {}; keep one",
            flat.display(),
            nested.display()
        ),
        (false, false) => bail!(
            "arm `{arm}` has no file: neither {} nor {} exists",
            flat.display(),
            nested.display()
        ),
    }
}

/// Every arm file in the spec directory `dir`, by arm name. The error names
/// every arm that has two files.
pub fn arm_paths(dir: &Path) -> anyhow::Result<BTreeMap<String, PathBuf>> {
    let arms = dir.join(ARMS_DIR);
    let entries = match std::fs::read_dir(&arms) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(error).with_context(|| format!("read {}", arms.display())),
    };
    let mut found: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for entry in entries {
        let path = entry
            .with_context(|| format!("read {}", arms.display()))?
            .path();
        let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if path.is_dir() {
            let file = path.join(ARM_FILE);
            if file.is_file() {
                found.entry(file_name.to_string()).or_default().push(file);
            }
        } else if let Some(stem) = file_name.strip_suffix(".toml") {
            found
                .entry(stem.to_string())
                .or_default()
                .push(path.clone());
        }
    }
    let doubled: Vec<String> = found
        .iter()
        .filter(|(_, paths)| paths.len() > 1)
        .map(|(arm, _)| {
            format!("arm `{arm}` has two files, arms/{arm}.toml and arms/{arm}/{ARM_FILE}")
        })
        .collect();
    if !doubled.is_empty() {
        bail!("{}; keep one of each", doubled.join("; "));
    }
    Ok(found
        .into_iter()
        .filter_map(|(arm, mut paths)| paths.pop().map(|path| (arm, path)))
        .collect())
}

/// The search spaces of the spec directory `dir`: `spaces/*.yaml`, sorted.
pub fn space_paths(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let spaces = dir.join(SPACES_DIR);
    let entries = match std::fs::read_dir(&spaces) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error).with_context(|| format!("read {}", spaces.display())),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .with_context(|| format!("read {}", spaces.display()))?
            .path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "yaml") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Read and parse `<dir>/experiment.toml`.
pub fn load_experiment(dir: &Path) -> Result<ExperimentSpec, SpecErrors> {
    let file = dir.join(EXPERIMENT_FILE);
    let text = std::fs::read_to_string(&file)
        .map_err(|error| SpecErrors::new(&file, vec![format!("cannot read it: {error}")]))?;
    parse_experiment(&text).map_err(|errors| errors.at(&file))
}

/// Read and parse arm `arm` of the spec directory `dir`, and check it against
/// its experiment `spec`.
pub fn load_arm(dir: &Path, arm: &str, spec: &ExperimentSpec) -> anyhow::Result<ArmSpec> {
    let file = arm_path(dir, arm)?;
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
    let parsed = parse_arm(&text, arm).map_err(|errors| errors.at(&file))?;
    let errors = check_arm(&parsed, spec);
    if !errors.is_empty() {
        return Err(SpecErrors::new(&file, errors).into());
    }
    Ok(parsed)
}

// ── finding a spec directory ────────────────────────────────────────

/// Where a spec directory was found.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSource {
    /// `--dir`.
    Flag,
    /// `$BLUT_EXP_DIR/<exp>`.
    ExpDirEnv,
    /// `experiments/<exp>`, walking up from the current directory.
    WalkUp,
    /// The directory of the experiment's last declaration.
    Ledger,
    /// `~/.config/blut/experiments/<exp>`.
    UserConfig,
}

/// The spec directory of an experiment, and how it was found.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoundSpec {
    /// The directory that holds `experiment.toml`.
    pub dir: PathBuf,
    /// Which rule found it.
    pub source: SpecSource,
}

/// Where to look for a spec directory. [`SpecSearch::from_env`] reads the
/// process; a test sets each place itself.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecSearch {
    /// `--dir`: used as it is, never searched past.
    pub dir: Option<PathBuf>,
    /// `$BLUT_EXP_DIR`.
    pub exp_dir: Option<PathBuf>,
    /// Where the walk up starts.
    pub cwd: PathBuf,
    /// The experiment ledger, for the directory of the last declaration.
    pub ledger: Option<PathBuf>,
    /// The user's configuration folder, whose `blut/experiments` is the last
    /// place looked.
    pub config_dir: Option<PathBuf>,
}

impl SpecSearch {
    /// Search from `cwd`, and nowhere else.
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            dir: None,
            exp_dir: None,
            cwd: cwd.into(),
            ledger: None,
            config_dir: None,
        }
    }

    /// The places this process uses: `dir`, `$BLUT_EXP_DIR`, the current
    /// directory, the experiment ledger and `$XDG_CONFIG_HOME`, else
    /// `~/.config`.
    pub fn from_env(dir: Option<PathBuf>) -> anyhow::Result<Self> {
        let cwd = std::env::current_dir().context("read the current directory")?;
        let exp_dir = std::env::var_os(EXP_DIR_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let config_dir = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")));
        Ok(Self::new(cwd)
            .with_dir(dir)
            .with_exp_dir(exp_dir)
            .with_ledger(ExpLedger::default_path().ok())
            .with_config_dir(config_dir))
    }

    /// `--dir`.
    pub fn with_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.dir = dir;
        self
    }

    /// `$BLUT_EXP_DIR`.
    pub fn with_exp_dir(mut self, exp_dir: Option<PathBuf>) -> Self {
        self.exp_dir = exp_dir;
        self
    }

    /// The experiment ledger.
    pub fn with_ledger(mut self, ledger: Option<PathBuf>) -> Self {
        self.ledger = ledger;
        self
    }

    /// The user's configuration folder.
    pub fn with_config_dir(mut self, config_dir: Option<PathBuf>) -> Self {
        self.config_dir = config_dir;
        self
    }
}

/// The spec directory of experiment `exp` in `tenant`, the first of:
///
/// 1. `--dir`;
/// 2. `$BLUT_EXP_DIR/<exp>`;
/// 3. `experiments/<exp>/experiment.toml`, walking up from the current
///    directory and stopping at the git root (the first folder with a `.git`),
///    else at the root of the file system;
/// 4. the directory of the latest `experiment_declared` record of (tenant,
///    exp);
/// 5. `~/.config/blut/experiments/<exp>`.
///
/// Except for `--dir`, a place counts only when it holds `experiment.toml`.
pub fn find_spec_dir(exp: &str, tenant: &str, search: &SpecSearch) -> anyhow::Result<FoundSpec> {
    let found = |dir: PathBuf, source| Ok(FoundSpec { dir, source });
    if let Some(dir) = &search.dir {
        return found(dir.clone(), SpecSource::Flag);
    }
    let holds = |dir: &Path| dir.join(EXPERIMENT_FILE).is_file();
    let mut looked = Vec::new();
    if let Some(root) = &search.exp_dir {
        let dir = root.join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::ExpDirEnv);
        }
        looked.push(format!("${EXP_DIR_ENV}/{exp} ({})", dir.display()));
    }
    for folder in search.cwd.ancestors() {
        let dir = folder.join(EXPERIMENTS_DIR).join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::WalkUp);
        }
        if folder.join(".git").exists() {
            break;
        }
    }
    looked.push(format!(
        "{EXPERIMENTS_DIR}/{exp} from {} up to the git root",
        search.cwd.display()
    ));
    if let Some(ledger) = &search.ledger
        && let Some(declared) = latest_declared(&ExpLedger::at(ledger), &tenant_key(tenant), exp)?
    {
        let dir = PathBuf::from(&declared.spec_dir);
        if holds(&dir) {
            return found(dir, SpecSource::Ledger);
        }
        looked.push(format!(
            "{} (where it was last declared)",
            declared.spec_dir
        ));
    }
    if let Some(config) = &search.config_dir {
        let dir = config.join("blut").join(EXPERIMENTS_DIR).join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::UserConfig);
        }
        looked.push(dir.display().to_string());
    }
    bail!(
        "experiment `{exp}` has no {EXPERIMENT_FILE}; looked in {}. Pass --dir, or run `blut exp \
         init {exp}`",
        looked.join(", ")
    )
}

/// `tenant` as records hold it: `default` for empty.
pub fn tenant_key(tenant: &str) -> String {
    Tenant::parse(tenant).map_or_else(|| tenant.to_string(), |tenant| tenant.to_string())
}

/// The latest `experiment_declared` record of `exp` in `tenant` (as records
/// hold it, see [`tenant_key`]).
pub fn latest_declared(
    ledger: &ExpLedger,
    tenant: &str,
    exp: &str,
) -> anyhow::Result<Option<ExperimentDeclared>> {
    let read = ledger
        .read()
        .with_context(|| format!("read {}", ledger.path().display()))?;
    Ok(read
        .records
        .into_iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ExperimentDeclared(declared)
                if declared.experiment == exp && declared.tenant == tenant =>
            {
                Some(declared)
            }
            _ => None,
        }))
}

/// The project folder of a script target: `[target] root`, relative to the
/// spec directory `dir`, else the folder that holds `experiments/` when `dir`
/// is `<project>/experiments/<exp>`. Anywhere else, `root` must be written.
pub fn project_root(spec: &ExperimentSpec, dir: &Path) -> Result<PathBuf, String> {
    let dir = std::path::absolute(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    if let Some(root) = spec
        .target
        .as_ref()
        .and_then(|target| target.root.as_deref())
    {
        return Ok(dir.join(root));
    }
    let experiments = dir.parent();
    match experiments.and_then(Path::file_name) {
        Some(name) if name == EXPERIMENTS_DIR => Ok(experiments
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default()),
        _ => Err(format!(
            "[target] root is missing: {} is not in an `{EXPERIMENTS_DIR}/` folder, so write \
             root = \"<the project folder>\"",
            dir.display()
        )),
    }
}
