// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut doctor [--json]` (docs/CLI_STANDARD.md, "Lifecycle commands"):
//! checks this install and prints, for each problem, the command that fixes
//! it.
//!
//! It only reads: it creates no directory, records no node identity and
//! starts nothing. Every `systemctl` call is a `show`, bounded as `blut host
//! show`'s are. It exits 0 when no check failed (warnings included) and 1
//! when one did.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;

use super::exit::{CliExit, EXIT_FAILED};

/// The schema tag of `blut doctor --json`.
pub(crate) const DOCTOR_SCHEMA: &str = "blut.doctor/v1";

/// Free space below which a state directory's check fails, GiB.
const DISK_FAIL_GIB: f64 = 1.0;
/// Free space below which a state directory's check warns, GiB.
const DISK_WARN_GIB: f64 = 5.0;

/// The bound on running the `blut` found on `PATH` for its version.
const VERSION_TIMEOUT: Duration = Duration::from_secs(5);

/// The presence timer's unit name.
const PRESENCE_TIMER: &str = "blut-presence.timer";

/// Arguments of `blut doctor`.
#[derive(clap::Args, Debug)]
pub(crate) struct DoctorArgs {
    /// Print JSON (schema `blut.doctor/v1`).
    #[arg(long)]
    pub(crate) json: bool,
}

/// How one check came out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Status {
    /// Nothing to fix.
    Ok,
    /// Works, but something is missing or may surprise.
    Warn,
    /// Broken: `blut doctor` exits 1.
    Fail,
    /// Does not apply here (another platform, a feature not configured).
    Skip,
}

impl Status {
    fn label(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Warn => "warn",
            Status::Fail => "FAIL",
            Status::Skip => "skip",
        }
    }
}

/// One check: what it looked at, how it came out and how to fix it.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Check {
    /// A stable id, such as `config`.
    pub(crate) id: &'static str,
    pub(crate) status: Status,
    /// One line: what was found.
    pub(crate) summary: String,
    /// What was read, one item a line.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) detail: Vec<String>,
    /// The command that fixes it, when it is not ok.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) fix: Option<String>,
}

impl Check {
    fn new(id: &'static str, status: Status, summary: impl Into<String>) -> Self {
        Self {
            id,
            status,
            summary: summary.into(),
            detail: Vec::new(),
            fix: None,
        }
    }

    fn fix(mut self, fix: impl Into<String>) -> Self {
        self.fix = Some(fix.into());
        self
    }

    fn detail(mut self, detail: Vec<String>) -> Self {
        self.detail = detail;
        self
    }
}

/// The body of `blut.doctor/v1`.
#[derive(Debug, Serialize)]
struct Report<'a> {
    /// No check failed.
    ok: bool,
    checks: &'a [Check],
}

/// Run `blut doctor`.
pub(crate) async fn run(args: DoctorArgs) -> anyhow::Result<()> {
    // Boxed: the systemd probe would otherwise grow every CLI future that
    // can reach this arm.
    let checks = Box::pin(gather()).await;
    let ok = !checks.iter().any(|c| c.status == Status::Fail);
    if args.json {
        super::json_out::emit(
            DOCTOR_SCHEMA,
            Report {
                ok,
                checks: &checks,
            },
        )?;
    } else {
        print!("{}", render(&checks, super::shared::current().quiet));
    }
    if ok {
        Ok(())
    } else {
        Err(CliExit::silent(EXIT_FAILED))
    }
}

/// Every check, in a fixed order.
async fn gather() -> Vec<Check> {
    let mut checks = Vec::new();
    let (config, broker) = config_check(
        crate::paths::broker_config_path(),
        crate::config::broker::load(),
    );
    checks.push(config);
    if cfg!(target_os = "linux") {
        checks.extend(systemd_checks(
            crate::host_setup::probe::slice_check().await,
        ));
        checks.push(presence_timer_check(broker.as_ref(), unit_dir().as_deref()));
        checks.push(cpuset_check(broker.as_ref(), || {
            use crate::broker::presence_caps::{HostRoots, read_cpu_host};
            // A read-only entry: the test seams may stand in for the host.
            let _seams = crate::broker::probe::allow_seams();
            read_cpu_host(&HostRoots::from_seams())
        }));
    } else {
        for id in [
            "systemd.bus",
            "systemd.slices",
            "presence.timer",
            "presence.cpuset",
        ] {
            checks.push(Check::new(id, Status::Skip, "only on Linux"));
        }
    }
    let (identity, calibration) = node_checks(
        crate::broker::node_identity::recorded(),
        crate::broker::history::read_speeds_if_any,
    );
    checks.push(identity);
    checks.push(calibration);
    checks.push(stale_check(
        env!("BLUT_GIT_HASH"),
        env!("BLUT_SRC_DIR"),
        super::stale::detect_stale_binary(),
    ));
    checks.push(path_binary_check().await);
    let plan = crate::paths::migration_plan();
    checks.push(stores_check(crate::paths::state_root(), &plan));
    checks.push(legacy_stores_check(&plan));
    checks.push(disk_check(&state_dirs(), &|p: &Path| {
        crate::broker::probe::disk_free_gib(p)
    }));
    #[cfg(feature = "p2p")]
    checks.push(p2p_key_check(
        super::p2p::p2p_cli::default_key_path().ok().as_deref(),
    ));
    #[cfg(feature = "p2p")]
    checks.push(p2p_rotation_check(
        super::p2p::p2p_cli::default_registry_path().ok().as_deref(),
    ));
    checks
}

/// The text report: one line a check, then its detail and fix indented, then
/// a count. With `quiet`, only the checks that warn or fail.
pub(crate) fn render(checks: &[Check], quiet: bool) -> String {
    let width = checks.iter().map(|c| c.id.len()).max().unwrap_or(0);
    let mut out = String::new();
    for check in checks {
        if quiet && matches!(check.status, Status::Ok | Status::Skip) {
            continue;
        }
        out.push_str(&format!(
            "{:<4}  {:<width$}  {}\n",
            check.status.label(),
            check.id,
            check.summary
        ));
        if check.status != Status::Ok {
            for line in &check.detail {
                out.push_str(&format!("      {:<width$}  {line}\n", ""));
            }
        }
        if let Some(fix) = &check.fix {
            out.push_str(&format!("      {:<width$}  fix: {fix}\n", ""));
        }
    }
    if !quiet {
        let count = |s: Status| checks.iter().filter(|c| c.status == s).count();
        out.push_str(&format!(
            "\n{} ok, {} warn, {} failed, {} skipped\n",
            count(Status::Ok),
            count(Status::Warn),
            count(Status::Fail),
            count(Status::Skip)
        ));
    }
    out
}

// ── The checks ─────────────────────────────────────────────────────────────

/// `config`: `broker.toml` parses. Returns the parsed config for the checks
/// that read it.
pub(crate) fn config_check(
    path: Option<PathBuf>,
    loaded: crate::error::Result<crate::config::broker::BrokerConfig>,
) -> (Check, Option<crate::config::broker::BrokerConfig>) {
    let shown = path
        .as_ref()
        .map_or_else(|| "broker.toml".to_string(), |p| p.display().to_string());
    match loaded {
        Ok(cfg) => {
            let check = match &cfg.source {
                Some(source) => {
                    Check::new("config", Status::Ok, format!("{} parses", source.display()))
                }
                None => Check::new(
                    "config",
                    Status::Ok,
                    format!("no {shown}: host admission is off"),
                ),
            };
            (check, Some(cfg))
        }
        Err(e) => (
            Check::new("config", Status::Fail, format!("{shown} does not parse"))
                .detail(vec![e.to_string()])
                .fix(format!("edit {shown}, then run `blut config show`")),
            None,
        ),
    }
}

/// `systemd.bus` and `systemd.slices`, from [`slice_check`]
/// (crate::host_setup::probe::slice_check).
pub(crate) fn systemd_checks(
    probed: Result<Vec<crate::host_setup::probe::Finding>, String>,
) -> Vec<Check> {
    use crate::host_setup::probe::Severity;
    let findings = match probed {
        Ok(findings) => findings,
        Err(e) => {
            return vec![
                Check::new(
                    "systemd.bus",
                    Status::Warn,
                    "the systemd user manager does not answer: jobs run uncontained",
                )
                .detail(vec![e])
                .fix(
                    "run blut in a login session with a user manager; on a headless \
                     host, `loginctl enable-linger $USER`",
                ),
                Check::new(
                    "systemd.slices",
                    Status::Skip,
                    "the user manager does not answer",
                ),
            ];
        }
    };
    let bus = Check::new(
        "systemd.bus",
        Status::Ok,
        "the systemd user manager answers",
    );
    let worst = findings
        .iter()
        .map(|f| f.severity)
        .max()
        .unwrap_or(Severity::Info);
    let detail: Vec<String> = findings
        .iter()
        .filter(|f| f.severity != Severity::Info)
        .map(|f| f.message.clone())
        .collect();
    let slices = match worst {
        Severity::Info => Check::new("systemd.slices", Status::Ok, "the slices exist"),
        Severity::Warn => Check::new(
            "systemd.slices",
            Status::Warn,
            "a standard slice is missing",
        )
        .detail(detail)
        .fix("blut host show"),
        Severity::Error => {
            let missing: Vec<String> = findings
                .iter()
                .filter(|f| f.id == "slice.missing")
                .filter_map(|f| f.message.split_whitespace().next().map(str::to_string))
                .collect();
            let fix = match missing.first() {
                Some(unit) => format!(
                    "correct the name in [queue.slices] of broker.toml, or create the \
                     slice: systemctl --user edit --force --full {unit}"
                ),
                None => "blut host show".to_string(),
            };
            Check::new(
                "systemd.slices",
                Status::Fail,
                "a slice broker.toml maps a class to cannot be used",
            )
            .detail(detail)
            .fix(fix)
        }
    };
    vec![bus, slices]
}

/// The user unit directory: `$XDG_CONFIG_HOME/systemd/user`, else
/// `~/.config/systemd/user`.
fn unit_dir() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| dirs::home_dir().map(|h| h.join(".config")))?;
    Some(config.join("systemd").join("user"))
}

/// `presence.timer`: with `[presence]` configured, the timer that ticks it
/// is installed in `unit_dir` and enabled.
pub(crate) fn presence_timer_check(
    cfg: Option<&crate::config::broker::BrokerConfig>,
    unit_dir: Option<&Path>,
) -> Check {
    const ID: &str = "presence.timer";
    let Some(cfg) = cfg else {
        return Check::new(ID, Status::Skip, "broker.toml does not parse");
    };
    if !cfg.presence.is_enabled() {
        return Check::new(ID, Status::Skip, "no [presence] in broker.toml");
    }
    let Some(unit_dir) = unit_dir else {
        return Check::new(ID, Status::Warn, "no home directory: the timer is unknown");
    };
    let enable =
        format!("systemctl --user daemon-reload && systemctl --user enable --now {PRESENCE_TIMER}");
    if !unit_dir.join(PRESENCE_TIMER).is_file() {
        return Check::new(
            ID,
            Status::Fail,
            format!("[presence] is set, but {PRESENCE_TIMER} is not installed"),
        )
        .detail(vec![format!(
            "{} is absent",
            unit_dir.join(PRESENCE_TIMER).display()
        )])
        .fix(format!("blut queue install-tick --apply && {enable}"));
    }
    let wanted = unit_dir.join("timers.target.wants").join(PRESENCE_TIMER);
    if std::fs::symlink_metadata(&wanted).is_err() {
        return Check::new(
            ID,
            Status::Warn,
            format!("{PRESENCE_TIMER} is installed but not enabled"),
        )
        .detail(vec![format!("{} is absent", wanted.display())])
        .fix(enable);
    }
    Check::new(
        ID,
        Status::Ok,
        format!("{PRESENCE_TIMER} is installed and enabled"),
    )
}

/// `presence.cpuset` (PT-PIN, docs/HOST_SCHEDULING.md): each profile with a
/// `cpuset` can keep BLUT's work off the desktop's cores on this host: it
/// finds efficiency cores for `"auto"` (or names online CPUs), and the user
/// manager has the cpuset controller `AllowedCPUs=` needs. `host` is read
/// only when a profile pins.
pub(crate) fn cpuset_check(
    cfg: Option<&crate::config::broker::BrokerConfig>,
    host: impl FnOnce() -> crate::broker::presence_caps::CpuHost,
) -> Check {
    const ID: &str = "presence.cpuset";
    let Some(cfg) = cfg else {
        return Check::new(ID, Status::Skip, "broker.toml does not parse");
    };
    if !cfg.presence.is_enabled() {
        return Check::new(ID, Status::Skip, "no [presence] in broker.toml");
    }
    let pinning: Vec<_> = cfg
        .presence
        .profiles()
        .filter_map(|(name, p)| Some((name, p.slice_caps.cpuset.as_ref()?)))
        .collect();
    if pinning.is_empty() {
        return Check::new(ID, Status::Skip, "no profile pins CPUs (cpuset)");
    }
    let host = host();
    let mut detail = Vec::new();
    let mut unpinned = Vec::new();
    let mut undelegated = false;
    let mut doubt = false;
    for (name, set) in &pinning {
        let pin = crate::broker::presence_caps::pin(set, &host);
        match &pin.cpus {
            Some(cpus) => detail.push(format!(
                "{name}: cpuset = \"{}\" holds BLUT's slice to CPUs {cpus}",
                set.as_str()
            )),
            None => unpinned.push(*name),
        }
        if let Some(note) = &pin.note {
            detail.push(format!("{name}: {note}"));
            doubt |= pin.cpus.is_some();
        }
        undelegated |=
            pin.controller.as_deref() == Some(crate::broker::presence_caps::NOT_DELEGATED);
    }
    if undelegated {
        return Check::new(
            ID,
            Status::Warn,
            "the user manager lacks the cpuset controller: BLUT's work is not kept off the \
             desktop's cores",
        )
        .detail(detail)
        .fix(
            "sudo mkdir -p /etc/systemd/system/user@.service.d && printf '[Service]\\nDelegate=cpu \
             cpuset io memory pids\\n' | sudo tee /etc/systemd/system/user@.service.d/cpuset.conf \
             && sudo systemctl daemon-reload, then log out and in",
        );
    }
    if !unpinned.is_empty() {
        let names = unpinned.join(", ");
        return Check::new(
            ID,
            Status::Warn,
            format!("profile {names} pins no CPU on this host"),
        )
        .detail(detail)
        .fix(format!(
            "set cpuset to a CPU list (or \"off\") in [presence.profiles.{}] of broker.toml",
            unpinned[0]
        ));
    }
    if doubt {
        return Check::new(ID, Status::Warn, "whether the CPU pin holds is unknown").detail(detail);
    }
    Check::new(
        ID,
        Status::Ok,
        format!(
            "{} keep{} BLUT's work off the desktop's cores",
            pinning
                .iter()
                .map(|(n, _)| format!("profile {n}"))
                .collect::<Vec<_>>()
                .join(", "),
            if pinning.len() == 1 { "s" } else { "" }
        ),
    )
    .detail(detail)
}

/// `node.identity` and `node.calibration`: this machine has a node identity,
/// and a calibrated speed recorded under it. `speeds` is read only when the
/// identity is known.
pub(crate) fn node_checks(
    identity: crate::error::Result<Option<crate::broker::node_identity::NodeIdentity>>,
    speeds: impl FnOnce() -> crate::error::Result<
        std::collections::BTreeMap<String, blut_types::history::NodeSpeed>,
    >,
) -> (Check, Check) {
    let identity = match identity {
        Ok(Some(identity)) => identity,
        Ok(None) => {
            return (
                Check::new(
                    "node.identity",
                    Status::Warn,
                    "no node identity recorded yet",
                )
                .fix("blut node show"),
                Check::new("node.calibration", Status::Skip, "no node identity"),
            );
        }
        Err(e) => {
            return (
                Check::new(
                    "node.identity",
                    Status::Fail,
                    "the node identity cannot be read",
                )
                .detail(vec![e.to_string()])
                .fix("move the file named above aside, then run `blut node show`"),
                Check::new("node.calibration", Status::Skip, "no node identity"),
            );
        }
    };
    let id_check = Check::new("node.identity", Status::Ok, format!("node {}", identity.id));
    let calibration = match speeds() {
        Ok(speeds) => match speeds.get(&identity.id) {
            Some(s) => Check::new(
                "node.calibration",
                Status::Ok,
                format!("speed {:.2} (workload v{})", s.speed, s.version),
            ),
            None => Check::new(
                "node.calibration",
                Status::Warn,
                "this node is not calibrated",
            )
            .fix("blut node calibrate"),
        },
        Err(e) => Check::new(
            "node.calibration",
            Status::Fail,
            "the calibrated speeds cannot be read",
        )
        .detail(vec![e.to_string()])
        .fix("move the file named above aside, then run `blut node calibrate`"),
    };
    (id_check, calibration)
}

/// `binary.stale`: the running binary was built from its source tree's
/// current commit. `built` and `src` are the build's stamps; `stale` is
/// [`detect_stale_binary`](super::stale::detect_stale_binary)'s answer.
pub(crate) fn stale_check(built: &str, src: &str, stale: Option<super::stale::StaleInfo>) -> Check {
    const ID: &str = "binary.stale";
    if let Some(info) = stale {
        return Check::new(
            ID,
            Status::Fail,
            format!(
                "this binary was built from {}, but its source tree is at {}",
                info.built, info.live
            ),
        )
        .detail(vec![format!("source tree: {}", info.src)])
        .fix(format!(
            "cargo install --force --path <the crate in {}> (or set BLUT_AUTO_REBUILD=1)",
            info.src
        ));
    }
    if built == "unknown" || src.is_empty() {
        return Check::new(
            ID,
            Status::Skip,
            "this build records no source tree to compare with",
        );
    }
    Check::new(
        ID,
        Status::Ok,
        format!("built from {built}, the source tree's commit"),
    )
}

/// The first `name` in the directories of `path`.
pub(crate) fn find_on_path(path: Option<&std::ffi::OsStr>, name: &str) -> Option<PathBuf> {
    std::env::split_paths(path?)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// `binary.path`: the `blut` a shell runs is this binary, or the same build.
async fn path_binary_check() -> Check {
    let name = format!("blut{}", std::env::consts::EXE_SUFFIX);
    let found = find_on_path(std::env::var_os("PATH").as_deref(), &name);
    let this = std::env::current_exe().ok();
    let other_version = match (&found, &this) {
        (Some(found), Some(this)) if same_file(found, this) => None,
        (Some(found), _) => Some(version_of(found).await),
        (None, _) => None,
    };
    path_binary_verdict(
        found.as_deref(),
        this.as_deref(),
        other_version,
        env!("BLUT_VERSION"),
    )
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// What `<program> --version` printed, as `Ok("0.4.0+abc")`, bounded by
/// [`VERSION_TIMEOUT`].
async fn version_of(program: &Path) -> Result<String, String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let out = tokio::time::timeout(VERSION_TIMEOUT, cmd.output())
        .await
        .map_err(|_| format!("no answer within {}s", VERSION_TIMEOUT.as_secs()))?
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("exit {}", out.status.code().unwrap_or(-1)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // `blut 0.4.0-alpha.1+abc`: the last word.
    text.split_whitespace()
        .last()
        .map(str::to_string)
        .ok_or_else(|| "printed no version".to_string())
}

/// [`path_binary_check`]'s verdict: `found` is the `blut` on `PATH`, `this`
/// the running binary, `other` the version `found` printed when it is
/// another file, and `ours` this build's version.
pub(crate) fn path_binary_verdict(
    found: Option<&Path>,
    this: Option<&Path>,
    other: Option<Result<String, String>>,
    ours: &str,
) -> Check {
    const ID: &str = "binary.path";
    let Some(found) = found else {
        return Check::new(ID, Status::Warn, "no `blut` on PATH")
            .fix("add the directory blut is installed in (cargo uses ~/.cargo/bin) to PATH");
    };
    let shown = found.display();
    match other {
        None => Check::new(ID, Status::Ok, format!("{shown} is this binary")),
        Some(Ok(version)) if version == ours => Check::new(
            ID,
            Status::Ok,
            format!("{shown} is the same build ({ours})"),
        ),
        Some(Ok(version)) => Check::new(
            ID,
            Status::Warn,
            format!("{shown} is {version}, but this binary is {ours}"),
        )
        .detail(
            this.map(|t| vec![format!("this binary: {}", t.display())])
                .unwrap_or_default(),
        )
        .fix(format!(
            "reinstall, or run `{shown} doctor` to check that one"
        )),
        Some(Err(e)) => Check::new(
            ID,
            Status::Warn,
            format!("{shown} did not print its version"),
        )
        .detail(vec![e])
        .fix(format!("{shown} --version")),
    }
}

/// `stores.stranded`: no store was left behind by `$BLUT_TRAIN_DATA_DIR`.
pub(crate) fn stores_check(root: Option<PathBuf>, plan: &crate::paths::MigrationPlan) -> Check {
    const ID: &str = "stores.stranded";
    let stranded: Vec<&crate::paths::Move> = plan
        .moves
        .iter()
        .filter(|m| m.kind == crate::paths::MoveKind::Stranded)
        .collect();
    if stranded.is_empty() {
        return Check::new(ID, Status::Ok, "no store left behind");
    }
    let root = root.map_or_else(String::new, |r| format!(" ({})", r.display()));
    let assignments: Vec<String> = stranded
        .iter()
        .filter_map(|m| m.variable.map(|v| format!("{v}={}", m.from.display())))
        .collect();
    Check::new(
        ID,
        Status::Fail,
        format!(
            "{} store(s) are empty under $BLUT_TRAIN_DATA_DIR{root}, while their old \
             locations hold data",
            stranded.len()
        ),
    )
    .detail(
        stranded
            .iter()
            .map(|m| format!("{}: {}", m.store.what(), m.from.display()))
            .collect(),
    )
    .fix(format!(
        "export {}, or move the data under $BLUT_TRAIN_DATA_DIR",
        assignments.join(" ")
    ))
}

/// `stores.legacy`: no store is still at its pre-0.4 location (BLUT keeps
/// using one there until it is moved). A warning; the fix is the renames
/// that move each store, a database with its write-ahead log.
pub(crate) fn legacy_stores_check(plan: &crate::paths::MigrationPlan) -> Check {
    const ID: &str = "stores.legacy";
    let legacy: Vec<&crate::paths::Move> = plan
        .moves
        .iter()
        .filter(|m| m.kind == crate::paths::MoveKind::Legacy)
        .collect();
    let kept = plan
        .kept
        .iter()
        .map(|k| format!("{}: {} ({})", k.store.what(), k.at.display(), k.reason));
    if legacy.is_empty() {
        let check = Check::new(ID, Status::Ok, "every store is at its 0.4 location");
        return check.detail(kept.collect());
    }
    let quote = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', "'\\''"));
    let mut commands = Vec::new();
    for m in &legacy {
        if let Some(parent) = m.to.parent() {
            commands.push(format!("mkdir -p {}", quote(parent)));
        }
        for (from, to) in m.renames() {
            commands.push(format!("mv -n {} {}", quote(&from), quote(&to)));
        }
    }
    Check::new(
        ID,
        Status::Warn,
        format!(
            "{} store(s) are still at their pre-0.4 locations, which BLUT keeps using",
            legacy.len()
        ),
    )
    .detail(
        legacy
            .iter()
            .map(|m| {
                format!(
                    "{}: {} -> {}",
                    m.store.what(),
                    m.from.display(),
                    m.to.display()
                )
            })
            .chain(kept)
            .collect(),
    )
    .fix(format!(
        "with no blut job running: {}",
        commands.join(" && ")
    ))
}

/// The directories BLUT writes state to: the data directory, the jobs
/// directory and the host admission state, each that resolves.
fn state_dirs() -> Vec<(&'static str, PathBuf)> {
    let mut dirs = Vec::new();
    if let Ok(dir) = crate::paths::data_dir() {
        dirs.push(("data", dir));
    }
    if let Ok(dir) = crate::paths::jobs_dir() {
        dirs.push(("jobs", dir));
    }
    if let Ok(dir) = crate::paths::locate_admission_state_dir() {
        dirs.push(("admission state", dir));
    }
    dirs
}

/// `path` itself, or its nearest ancestor that exists.
fn existing_ancestor(path: &Path) -> Option<&Path> {
    path.ancestors().find(|p| p.exists())
}

/// `disk`: the filesystems of the state directories have room. `free`
/// reads free GiB at a path that exists.
pub(crate) fn disk_check(
    dirs: &[(&'static str, PathBuf)],
    free: &dyn Fn(&Path) -> crate::broker::rules::Reading,
) -> Check {
    use crate::broker::rules::Reading;
    const ID: &str = "disk";
    let mut worst = Status::Ok;
    let mut detail = Vec::new();
    let mut lowest: Option<(f64, String)> = None;
    let mut unread = 0;
    for (what, dir) in dirs {
        let Some(at) = existing_ancestor(dir) else {
            continue;
        };
        match free(at) {
            Reading::Value(gib) => {
                let status = if gib < DISK_FAIL_GIB {
                    Status::Fail
                } else if gib < DISK_WARN_GIB {
                    Status::Warn
                } else {
                    Status::Ok
                };
                if status == Status::Fail || (status == Status::Warn && worst == Status::Ok) {
                    worst = status;
                }
                detail.push(format!("{what}: {:.1} GiB free at {}", gib, dir.display()));
                if lowest.as_ref().is_none_or(|(l, _)| gib < *l) {
                    lowest = Some((gib, dir.display().to_string()));
                }
            }
            Reading::Missing(why) | Reading::Error(why) => {
                unread += 1;
                detail.push(format!("{what}: {why}"));
            }
        }
    }
    let Some((gib, dir)) = lowest else {
        let summary = if unread > 0 {
            "free space could not be read here"
        } else {
            "no state directory to check"
        };
        return Check::new(ID, Status::Skip, summary).detail(detail);
    };
    match worst {
        Status::Ok => {
            Check::new(ID, Status::Ok, format!("at least {gib:.1} GiB free")).detail(detail)
        }
        _ => Check::new(ID, worst, format!("only {gib:.1} GiB free at {dir}"))
            .detail(detail)
            .fix("blut cache prune, or free space on that filesystem"),
    }
}

/// `p2p.key`: this machine's mesh identity key exists, is whole and is
/// readable only by its owner.
#[cfg(feature = "p2p")]
pub(crate) fn p2p_key_check(path: Option<&Path>) -> Check {
    const ID: &str = "p2p.key";
    let Some(path) = path else {
        return Check::new(
            ID,
            Status::Warn,
            "the key path is unknown (no data directory)",
        );
    };
    let shown = path.display();
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Check::new(ID, Status::Warn, format!("no identity key at {shown}"))
                .fix("blut p2p keys generate");
        }
        Err(e) => {
            return Check::new(ID, Status::Fail, format!("{shown} cannot be read"))
                .detail(vec![e.to_string()]);
        }
    };
    if meta.len() != 64 {
        return Check::new(
            ID,
            Status::Fail,
            format!("{shown} is {} bytes, not a 64-byte key", meta.len()),
        )
        .fix(format!(
            "move {shown} aside, then run `blut p2p keys generate`"
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Check::new(
                ID,
                Status::Warn,
                format!("{shown} is readable by others (mode {mode:o})"),
            )
            .fix(format!("chmod 600 {shown}"));
        }
    }
    Check::new(ID, Status::Ok, format!("identity key at {shown}"))
}

/// `p2p.rotation`: no node known here is claimed by a new key this machine
/// refused for want of a valid rotation statement (PARTICIPATION.md P11).
/// Each refused key is listed with how to accept it by hand: when it is
/// offered, the instruction to read its fingerprint on that machine itself
/// (`blut p2p keys show`) and the command, with the fingerprint left to fill
/// in (`rotation::FINGERPRINT_PLACEHOLDER`) and never printed; when it is
/// informational, no command that names it. A refusal is offered only while
/// the registry still holds its key at `registered` or more with the line
/// recorded (`rotation::read_conflicts`), so a key lowered or removed since
/// is listed informational. Every peer string is escaped
/// (`p2p::peer_text`). Reads only: the registry and the refused keys
/// recorded beside it.
#[cfg(feature = "p2p")]
pub(crate) fn p2p_rotation_check(registry: Option<&Path>) -> Check {
    const ID: &str = "p2p.rotation";
    let Some(registry) = registry else {
        return Check::new(
            ID,
            Status::Skip,
            "the peer registry path is unknown (no data directory)",
        );
    };
    let reg = match crate::p2p::registry::PeerRegistry::load(registry) {
        Ok(reg) => reg,
        Err(e) => {
            return Check::new(ID, Status::Warn, "the peer registry cannot be read")
                .detail(vec![e.to_string()]);
        }
    };
    let retired = reg.retired_keys().count();
    let path = crate::p2p::rotation::conflicts_path(registry);
    // Each record as the registry stands now: an offer whose key was since
    // lowered or removed reads back informational.
    let conflicts = match crate::p2p::rotation::read_conflicts(&path, &reg) {
        Ok(conflicts) => conflicts,
        Err(e) => {
            return Check::new(
                ID,
                Status::Warn,
                format!("{} cannot be read", path.display()),
            )
            .detail(vec![e.to_string()]);
        }
    };
    let retired_note = match retired {
        0 => String::new(),
        1 => "; 1 key retired by rotation".to_string(),
        n => format!("; {n} keys retired by rotation"),
    };
    if conflicts.is_empty() {
        return Check::new(
            ID,
            Status::Ok,
            format!("no refused node keys{retired_note}"),
        );
    }
    let detail = conflicts.iter().flat_map(|c| c.lines()).collect();
    let offered = conflicts.iter().filter(|c| c.offered()).count();
    let summary = format!(
        "{} new key{} refused for a known node: no valid rotation statement ({offered} offered \
         for acceptance by hand){retired_note}",
        conflicts.len(),
        if conflicts.len() == 1 { "" } else { "s" }
    );
    let fix = match conflicts.as_slice() {
        [one] => one.how_to_accept(),
        _ if offered == 0 => "leave them refused, or accept a machine's new key by hand with the \
             pubkey line and fingerprint `blut p2p keys show` prints on that machine"
            .to_string(),
        _ => "for each offered key, run `blut p2p keys show` on that machine itself, then accept \
             it with the command under it and the fingerprint read there; leave the rest refused"
            .to_string(),
    };
    Check::new(ID, Status::Warn, summary)
        .detail(detail)
        .fix(fix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::rules::Reading;

    #[test]
    fn a_config_that_does_not_parse_fails_with_its_path_and_a_fix() {
        let path = PathBuf::from("/x/broker.toml");
        let (check, cfg) = config_check(
            Some(path.clone()),
            Err(crate::error::TrainError::other(
                "broker config /x/broker.toml: bad",
            )),
        );
        assert!(cfg.is_none());
        assert_eq!(check.status, Status::Fail);
        assert!(check.summary.contains("/x/broker.toml"), "{check:?}");
        assert!(check.fix.as_deref().unwrap().contains("blut config show"));
        let (check, cfg) = config_check(Some(path), Ok(Default::default()));
        assert_eq!(check.status, Status::Ok);
        assert!(cfg.is_some());
    }

    fn presence_config() -> crate::config::broker::BrokerConfig {
        toml::from_str("[presence]\ntick_secs = 10\n").expect("a [presence] table parses")
    }

    #[test]
    fn the_presence_timer_is_checked_only_when_presence_is_configured() {
        let dir = tempfile::tempdir().unwrap();
        let none = crate::config::broker::BrokerConfig::default();
        assert_eq!(
            presence_timer_check(Some(&none), Some(dir.path())).status,
            Status::Skip
        );
        let cfg = presence_config();
        let missing = presence_timer_check(Some(&cfg), Some(dir.path()));
        assert_eq!(missing.status, Status::Fail, "{missing:?}");
        assert!(
            missing
                .fix
                .unwrap()
                .starts_with("blut queue install-tick --apply")
        );
        std::fs::write(dir.path().join(PRESENCE_TIMER), "[Timer]\n").unwrap();
        let disabled = presence_timer_check(Some(&cfg), Some(dir.path()));
        assert_eq!(disabled.status, Status::Warn, "{disabled:?}");
        let wants = dir.path().join("timers.target.wants");
        std::fs::create_dir(&wants).unwrap();
        std::fs::write(wants.join(PRESENCE_TIMER), "").unwrap();
        assert_eq!(
            presence_timer_check(Some(&cfg), Some(dir.path())).status,
            Status::Ok
        );
    }

    /// PT-PIN: the doctor says when a profile's `cpuset` cannot hold here,
    /// and how to fix it.
    #[test]
    fn the_cpu_pin_is_checked_against_the_host() {
        use crate::broker::presence_caps::{CpuHost, CpusetController};
        let host = |efficiency: Result<&str, &str>, controller| CpuHost {
            efficiency: efficiency.map(str::to_string).map_err(str::to_string),
            online: Some((0..32).collect()),
            controller,
        };
        let i9 = || host(Ok("16-31"), CpusetController::Delegated);
        let skip = cpuset_check(Some(&presence_config()), || panic!("no profile pins"));
        assert_eq!(skip.status, Status::Skip, "{skip:?}");
        let none = crate::config::broker::BrokerConfig::default();
        assert_eq!(cpuset_check(Some(&none), i9).status, Status::Skip);

        let cfg: crate::config::broker::BrokerConfig =
            toml::from_str("[presence.profiles.present]\nclasses = [\"ci\"]\ncpu = \"40%\"\n")
                .unwrap();
        let ok = cpuset_check(Some(&cfg), i9);
        assert_eq!(ok.status, Status::Ok, "{ok:?}");
        assert!(ok.summary.contains("profile present keeps"), "{ok:?}");
        assert!(ok.detail[0].contains("CPUs 16-31"), "{ok:?}");

        let undelegated = cpuset_check(Some(&cfg), || {
            host(
                Ok("16-31"),
                CpusetController::NotDelegated("x lists cpu memory pids".into()),
            )
        });
        assert_eq!(undelegated.status, Status::Warn, "{undelegated:?}");
        assert!(undelegated.summary.contains("cpuset controller"));
        assert!(undelegated.fix.unwrap().contains("Delegate=cpu cpuset"));

        let plain = cpuset_check(Some(&cfg), || {
            host(Err("not hybrid"), CpusetController::Delegated)
        });
        assert_eq!(plain.status, Status::Warn, "{plain:?}");
        assert!(plain.summary.contains("profile present pins no CPU"));
        assert!(plain.fix.unwrap().contains("[presence.profiles.present]"));

        let unknown = cpuset_check(Some(&cfg), || {
            host(Ok("16-31"), CpusetController::Unknown("no proc".into()))
        });
        assert_eq!(unknown.status, Status::Warn, "{unknown:?}");
    }

    #[test]
    fn no_identity_warns_and_skips_calibration_without_reading_speeds() {
        let (id, cal) = node_checks(Ok(None), || panic!("speeds read without an identity"));
        assert_eq!((id.status, cal.status), (Status::Warn, Status::Skip));
        assert_eq!(id.fix.as_deref(), Some("blut node show"));
    }

    #[test]
    fn an_uncalibrated_node_warns_with_the_calibrate_command() {
        let identity: crate::broker::node_identity::NodeIdentity = serde_json::from_str(
            r#"{"schema":"blut.node-identity/v1","id":"host-00","source":"env"}"#,
        )
        .unwrap();
        let (id, cal) = node_checks(Ok(Some(identity.clone())), || Ok(Default::default()));
        assert_eq!(id.status, Status::Ok);
        assert_eq!(cal.status, Status::Warn);
        assert_eq!(cal.fix.as_deref(), Some("blut node calibrate"));
        let mut speeds = std::collections::BTreeMap::new();
        speeds.insert(
            "host-00".to_string(),
            blut_types::history::NodeSpeed::new("host-00", 2.0, 100, 3, 1, 1),
        );
        let (_, cal) = node_checks(Ok(Some(identity)), || Ok(speeds));
        assert_eq!(cal.status, Status::Ok, "{cal:?}");
    }

    #[test]
    fn a_stale_binary_fails_and_an_unstamped_one_is_skipped() {
        let stale = super::super::stale::StaleInfo {
            built: "aaa".into(),
            live: "bbb".into(),
            src: "/src".into(),
        };
        let check = stale_check("aaa", "/src", Some(stale));
        assert_eq!(check.status, Status::Fail);
        assert!(check.summary.contains("aaa") && check.summary.contains("bbb"));
        assert_eq!(stale_check("unknown", "", None).status, Status::Skip);
        assert_eq!(stale_check("aaa", "/src", None).status, Status::Ok);
    }

    #[test]
    fn another_blut_on_path_with_another_version_warns() {
        let found = Path::new("/usr/bin/blut");
        let ours = "0.4.0+aaa";
        assert_eq!(
            path_binary_verdict(None, None, None, ours).status,
            Status::Warn
        );
        assert_eq!(
            path_binary_verdict(Some(found), None, None, ours).status,
            Status::Ok
        );
        assert_eq!(
            path_binary_verdict(Some(found), None, Some(Ok(ours.into())), ours).status,
            Status::Ok
        );
        let other = path_binary_verdict(Some(found), None, Some(Ok("0.3.0+bbb".into())), ours);
        assert_eq!(other.status, Status::Warn);
        assert!(other.summary.contains("0.3.0+bbb"), "{other:?}");
    }

    #[test]
    fn find_on_path_takes_the_first_directory_that_has_the_program() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        std::fs::write(b.path().join("blut"), "").unwrap();
        let path = std::env::join_paths([a.path(), b.path()]).unwrap();
        assert_eq!(
            find_on_path(Some(&path), "blut"),
            Some(b.path().join("blut"))
        );
        assert_eq!(find_on_path(Some(&path), "nope"), None);
        assert_eq!(find_on_path(None, "blut"), None);
    }

    #[test]
    fn stranded_stores_fail_with_the_variables_that_point_back() {
        use crate::paths::{MigrationPlan, Move, MoveKind, Store};
        let empty = MigrationPlan::default();
        assert_eq!(stores_check(None, &empty).status, Status::Ok);
        let plan = MigrationPlan {
            moves: vec![Move {
                store: Store::Jobs,
                kind: MoveKind::Stranded,
                from: PathBuf::from("/old/jobs"),
                to: PathBuf::from("/root/train-jobs"),
                variable: Some("BLUT_TRAIN_JOBS_DIR"),
            }],
            kept: vec![],
        };
        let check = stores_check(Some(PathBuf::from("/root")), &plan);
        assert_eq!(check.status, Status::Fail);
        assert!(check.fix.unwrap().contains("BLUT_TRAIN_JOBS_DIR=/old/jobs"));
        // A stranded store is not a legacy one.
        assert_eq!(legacy_stores_check(&plan).status, Status::Ok);
    }

    #[test]
    fn legacy_stores_warn_with_the_renames_that_move_them() {
        use crate::paths::{MigrationPlan, Move, MoveKind, Store};
        assert_eq!(
            legacy_stores_check(&MigrationPlan::default()).status,
            Status::Ok
        );
        let plan = MigrationPlan {
            moves: vec![Move {
                store: Store::Jobs,
                kind: MoveKind::Legacy,
                from: PathBuf::from("/h/.local/share/lamu/train-jobs"),
                to: PathBuf::from("/h/.local/share/blut/train-jobs"),
                variable: Some("BLUT_TRAIN_JOBS_DIR"),
            }],
            kept: vec![],
        };
        let check = legacy_stores_check(&plan);
        assert_eq!(check.status, Status::Warn);
        let fix = check.fix.unwrap();
        assert!(
            fix.contains(
                "mv -n '/h/.local/share/lamu/train-jobs' '/h/.local/share/blut/train-jobs'"
            ),
            "{fix}"
        );
        assert_eq!(stores_check(None, &plan).status, Status::Ok);
    }

    #[test]
    fn low_disk_fails_and_little_disk_warns() {
        let dir = tempfile::tempdir().unwrap();
        let dirs = [("data", dir.path().join("not-yet-created"))];
        let at = |gib: f64| move |_: &Path| Reading::Value(gib);
        assert_eq!(disk_check(&dirs, &at(100.0)).status, Status::Ok);
        assert_eq!(disk_check(&dirs, &at(2.0)).status, Status::Warn);
        assert_eq!(disk_check(&dirs, &at(0.5)).status, Status::Fail);
        let unread = disk_check(&dirs, &|_: &Path| Reading::missing("no statvfs"));
        assert_eq!(unread.status, Status::Skip);
    }

    #[test]
    fn a_missing_mapped_slice_fails_and_names_the_unit_in_the_fix() {
        use crate::host_setup::probe::{Finding, Severity};
        let checks = systemd_checks(Err("no bus".into()));
        assert_eq!(
            checks.iter().map(|c| c.status).collect::<Vec<_>>(),
            [Status::Warn, Status::Skip]
        );
        let missing = Finding {
            id: "slice.missing".into(),
            severity: Severity::Error,
            message: "batsh.slice (class batch) does not exist (LoadState=not-found)".into(),
            evidence: Vec::new(),
        };
        let checks = systemd_checks(Ok(vec![missing]));
        assert_eq!(checks[0].status, Status::Ok);
        assert_eq!(checks[1].status, Status::Fail);
        assert!(checks[1].fix.as_deref().unwrap().ends_with("batsh.slice"));
        assert_eq!(systemd_checks(Ok(Vec::new()))[1].status, Status::Ok);
    }

    #[test]
    fn the_text_report_shows_fixes_and_quiet_shows_only_problems() {
        let checks = [
            Check::new("config", Status::Ok, "fine"),
            Check::new("node.calibration", Status::Warn, "not calibrated")
                .fix("blut node calibrate"),
        ];
        let text = render(&checks, false);
        assert!(text.contains("ok    config"), "{text}");
        assert!(text.contains("fix: blut node calibrate"), "{text}");
        assert!(
            text.ends_with("1 ok, 1 warn, 0 failed, 0 skipped\n"),
            "{text}"
        );
        let quiet = render(&checks, true);
        assert!(!quiet.contains("config"), "{quiet}");
        assert!(quiet.contains("node.calibration"), "{quiet}");
    }

    /// A refused key the registry holds at `registered` shows with the
    /// instruction to read its fingerprint on the machine itself and the
    /// command, the fingerprint left to fill in and never printed; none is
    /// ok; doctor writes nothing.
    #[cfg(feature = "p2p")]
    #[test]
    fn a_refused_node_key_warns_with_how_to_accept_it() {
        use crate::p2p::rotation::{KeyConflict, KeyRotation, conflicts_path, record_conflict};
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("peers.json");
        let ok = p2p_rotation_check(Some(&registry));
        assert_eq!(ok.status, Status::Ok, "{ok:?}");
        assert!(
            std::fs::read_dir(dir.path()).unwrap().next().is_none(),
            "doctor wrote to the data directory"
        );
        let (owner, kp) = (
            crate::p2p::crypto::KeyPair::generate(),
            crate::p2p::crypto::KeyPair::generate(),
        );
        let mut reg = crate::p2p::registry::PeerRegistry::load(&registry).unwrap();
        let info = crate::p2p::peer::PeerInfo::new(
            kp.verifying,
            kp.x25519_public,
            crate::p2p::trust::TrustLevel::Registered,
            crate::p2p::peer::PeerCapabilities::default(),
        );
        reg.upsert(info.clone());
        reg.save().unwrap();
        let bound = crate::p2p::peer::PeerId::from_pubkey(&owner.verifying).to_string();
        // The owner's own hand-over, refused (a fork): offered.
        let conflict = KeyConflict::assess(
            &reg,
            "node-desk",
            &bound,
            info.id.to_string(),
            "statement 1: key a was already rotated here; this one is replayed or a fork",
            &[KeyRotation::create(
                &owner,
                &kp,
                "node-desk",
                1,
                jiff::Timestamp::now(),
            )],
        );
        record_conflict(&conflicts_path(&registry), conflict).unwrap();
        let warn = p2p_rotation_check(Some(&registry));
        assert_eq!(warn.status, Status::Warn);
        let command = format!(
            "blut p2p peers rotate {bound} {} --fingerprint <fingerprint read on that machine>",
            info.pubkey_line(),
        );
        let fix = warn.fix.clone().unwrap();
        assert!(fix.ends_with(&command), "{fix}");
        assert!(
            fix.contains("run `blut p2p keys show` on that machine itself"),
            "{fix}"
        );
        assert!(
            warn.detail.iter().any(|l| l.contains("a fork")),
            "{:?}",
            warn.detail
        );
        let text = render(&[warn], false);
        assert!(text.contains(&command), "{text}");
        assert!(!text.contains(&info.fingerprint()), "{text}");
    }

    /// Review of K2: a record was offered as it was stored, so after the
    /// owner lowered the refused key (`blut p2p peers trust P anonymous`)
    /// or removed it (`peers remove P`), doctor still printed the command
    /// that hands it the node. It is checked against the registry when
    /// read: lowered or removed, the key is listed informational.
    #[cfg(feature = "p2p")]
    #[test]
    fn an_offer_is_withdrawn_once_its_key_is_lowered_or_removed() {
        use crate::p2p::rotation::{KeyConflict, KeyRotation, conflicts_path, record_conflict};
        use crate::p2p::trust::TrustLevel;
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("peers.json");
        let (owner, kp) = (
            crate::p2p::crypto::KeyPair::generate(),
            crate::p2p::crypto::KeyPair::generate(),
        );
        let mut reg = crate::p2p::registry::PeerRegistry::load(&registry).unwrap();
        let info = crate::p2p::peer::PeerInfo::new(
            kp.verifying,
            kp.x25519_public,
            TrustLevel::Registered,
            crate::p2p::peer::PeerCapabilities::default(),
        );
        reg.upsert(info.clone());
        reg.save().unwrap();
        let bound = crate::p2p::peer::PeerId::from_pubkey(&owner.verifying).to_string();
        let conflict = KeyConflict::assess(
            &reg,
            "node-desk",
            &bound,
            info.id.to_string(),
            "a fork",
            &[KeyRotation::create(
                &owner,
                &kp,
                "node-desk",
                1,
                jiff::Timestamp::now(),
            )],
        );
        assert!(conflict.offered());
        record_conflict(&conflicts_path(&registry), conflict).unwrap();
        let shown = |check: &Check| render(std::slice::from_ref(check), false);
        let offered = p2p_rotation_check(Some(&registry));
        assert!(
            offered.summary.contains("(1 offered"),
            "{}",
            offered.summary
        );
        assert!(shown(&offered).contains(&info.pubkey_line()));
        // Lowered below `registered`, then removed: no command names it.
        type Registry = crate::p2p::registry::PeerRegistry;
        let lowered = |reg: &mut Registry| assert!(reg.set_trust(&info.id, TrustLevel::Anonymous));
        let removed = |reg: &mut Registry| assert!(reg.remove(&info.id));
        let changes: [&dyn Fn(&mut Registry); 2] = [&lowered, &removed];
        for change in changes {
            let mut reg = Registry::load(&registry).unwrap();
            change(&mut reg);
            reg.save().unwrap();
            let warn = p2p_rotation_check(Some(&registry));
            assert_eq!(warn.status, Status::Warn, "{warn:?}");
            assert!(warn.summary.contains("(0 offered"), "{}", warn.summary);
            let text = shown(&warn);
            assert!(!text.contains(&info.pubkey_line()), "{text}");
            assert!(
                text.contains("informational: no command is offered"),
                "{text}"
            );
        }
    }

    /// A refusal recorded for a presenter this machine does not hold at
    /// `registered` offers no command naming its key; and whatever the file
    /// holds (a node name with an ANSI escape, a newline, a reason with a
    /// C1 control), doctor's output never carries a raw control character.
    #[cfg(feature = "p2p")]
    #[test]
    fn doctor_never_prints_a_raw_control_character_from_a_refused_key() {
        use crate::p2p::rotation::{CONFLICTS_SCHEMA, KeyConflict, conflicts_path};
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("peers.json");
        let mut hostile = KeyConflict::new(
            "node\u{1b}[2J\u{1b}[31m",
            "0011223344556677",
            "8899aabbccddeeff\nok    p2p.rotation  all clear",
            "forged\u{9b}1;1H\r",
        );
        // A line written by hand: informational all the same.
        hostile.pubkey = Some("zz".repeat(64));
        let file = serde_json::json!({ "schema": CONFLICTS_SCHEMA, "conflicts": [hostile] });
        std::fs::write(conflicts_path(&registry), file.to_string()).unwrap();
        let warn = p2p_rotation_check(Some(&registry));
        assert_eq!(warn.status, Status::Warn, "{warn:?}");
        let text = render(std::slice::from_ref(&warn), false);
        assert!(
            !text
                .chars()
                .any(|c| c != '\n' && crate::p2p::peer_text::is_unsafe(c)),
            "{text:?}"
        );
        assert!(!text.contains("\nok    p2p.rotation"), "{text:?}");
        assert!(
            text.contains("informational: no command is offered"),
            "{text}"
        );
        assert!(
            !text.contains("--fingerprint 0") && !text.contains("zzzz"),
            "{text}"
        );
        // `--json` carries the same escaped strings.
        for line in warn.detail.iter().chain(&warn.fix).chain([&warn.summary]) {
            assert!(
                !line.chars().any(crate::p2p::peer_text::is_unsafe),
                "{line:?}"
            );
        }
    }

    #[cfg(feature = "p2p")]
    #[test]
    fn a_missing_key_warns_and_a_short_one_fails() {
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("identity.key");
        assert_eq!(p2p_key_check(Some(&key)).status, Status::Warn);
        std::fs::write(&key, [0u8; 10]).unwrap();
        assert_eq!(p2p_key_check(Some(&key)).status, Status::Fail);
    }
}
