// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The local launcher: a job on this host, in a systemd user unit when containment is available.

use super::*;

/// The contained-launch helper, embedded into the engine so a published /
/// `cargo install`ed binary carries it with NO dependency on a surrounding
/// repo layout (the old `meta_repo_root()` walk assumed blut lived inside its
/// meta-repo). It is materialized to a cache dir at first contained launch.
const RUN_CONTAINED_SH: &str = include_str!("../../../scripts/run_contained.sh");

/// Whether the memory-admission cgroup containment can be applied: it needs Linux +
/// systemd `--user`, and the user must not have opted out. Off-systemd hosts
/// (macOS / a container without systemd) and `BLUT_NO_CONTAIN` degrade to a
/// bare spawn — see [`LocalSystemd::wrap`].
pub(super) fn containment_available() -> bool {
    if crate::config::env_flag("BLUT_NO_CONTAIN") {
        return false;
    }
    which::which("systemd-run").is_ok()
}

/// Materialize the embedded `run_contained.sh` to a stable, absolute path and
/// return it (systemd-run's `--user` cwd is minimal, so the path must be
/// absolute). Resolution order:
///   1. `$BLUT_RUN_CONTAINED` — explicit path override (a patched script).
///   2. `<base>/blut/run_contained.sh`, written from the embedded copy and
///      refreshed when content-stale, where `<base>` is `$BLUT_HOME` or the
///      XDG cache dir.
fn resolve_run_contained_script() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("BLUT_RUN_CONTAINED") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
        return Err(TrainError::other(format!(
            "$BLUT_RUN_CONTAINED={} is not a file",
            p.display()
        )));
    }
    let base = match std::env::var_os("BLUT_HOME") {
        Some(h) => PathBuf::from(h),
        None => dirs::cache_dir().ok_or_else(|| {
            TrainError::other("cache_dir() unavailable; set $BLUT_HOME or $BLUT_RUN_CONTAINED")
        })?,
    };
    let dir = base.join("blut");
    std::fs::create_dir_all(&dir).map_err(|e| TrainError::Io {
        path: dir.clone(),
        source: e,
    })?;
    let script = dir.join("run_contained.sh");
    // Rewrite when missing or content-stale (e.g. after an engine upgrade).
    let stale = std::fs::read_to_string(&script)
        .map(|cur| cur != RUN_CONTAINED_SH)
        .unwrap_or(true);
    if stale {
        std::fs::write(&script, RUN_CONTAINED_SH).map_err(|e| TrainError::Io {
            path: script.clone(),
            source: e,
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&script)
                .map_err(|e| TrainError::Io {
                    path: script.clone(),
                    source: e,
                })?
                .permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&script, perms).map_err(|e| TrainError::Io {
                path: script.clone(),
                source: e,
            })?;
        }
    }
    Ok(script)
}

/// Run work in a memory-capped, session-detached transient systemd `--user`
/// service by shelling the embedded `run_contained.sh`. The script reads
/// `UNIT`/`MEMMAX`/`MEMHIGH`/`SWAPMAX` from the environment and execs
/// `systemd-run --user --unit=$UNIT ... -- "$@"`.
///
/// [`wrap`](Launcher::wrap) and [`launch`](Launcher::launch) contain only
/// where a wrapper command can: with systemd `--user`. To contain a local
/// stage on any host, Windows included, spawn it with
/// [`spawn_contained`](Self::spawn_contained).
#[derive(Clone, Debug)]
pub struct LocalSystemd {
    /// Hard memory cap (cgroup-OOM if hit). `MEMMAX`.
    pub mem_max: String,
    /// Soft memory cap (reclaim pressure). `MEMHIGH`.
    pub mem_high: String,
    /// Swap ceiling (avoid thrash). `SWAPMAX`.
    pub swap_max: String,
}

impl Default for LocalSystemd {
    fn default() -> Self {
        // Matches run_contained.sh defaults.
        Self {
            mem_max: "44G".to_string(),
            mem_high: "40G".to_string(),
            swap_max: "12G".to_string(),
        }
    }
}

impl LocalSystemd {
    /// This launcher's memory knobs as a [`CapSpec`] in bytes. An empty knob
    /// is left unset; a knob that is not a memory size (`44G`, `512M`, bytes)
    /// is an error rather than silently uncapped.
    pub fn cap_spec(&self) -> Result<CapSpec> {
        let knob = |name: &str, value: &str| -> Result<Option<u64>> {
            let value = value.trim();
            if value.is_empty() {
                return Ok(None);
            }
            match crate::containment::memsize::parse_memsize(value) {
                Some(bytes) if bytes > 0 => Ok(Some(bytes)),
                _ => Err(TrainError::other(format!(
                    "LocalSystemd {name}={value:?} is not a memory size (e.g. 44G, 512M)"
                ))),
            }
        };
        Ok(CapSpec {
            mem_max: knob("mem_max", &self.mem_max)?,
            mem_high: knob("mem_high", &self.mem_high)?,
            swap_max: knob("swap_max", &self.swap_max)?,
            ..Default::default()
        })
    }

    /// Spawn `inner` (program, then its arguments) as a local stage process
    /// under this host's containment backend
    /// ([`containment_for`](crate::containment::containment_for)), capped by
    /// this launcher's [`cap_spec`](Self::cap_spec).
    ///
    /// This is the contained counterpart of [`Launcher::launch`]. What each
    /// backend does with the stage:
    ///
    /// | Backend | Where | Cap | Peak | Tree kill |
    /// |---|---|---|---|---|
    /// | `systemd` | a transient `systemd-run --user` service | `MemoryMax`/`MemoryHigh`/`MemorySwapMax` | `Memory peak:` on stderr, when it is pumped ([`ContainedChild::pump_stderr`]) | `systemctl --user stop` |
    /// | `cgroup2` | a leaf in a delegated cgroup-v2 subtree | `memory.max` | `memory.peak` | `cgroup.kill` |
    /// | `windows-job-object` | a Job Object | tree-wide commit | `PeakJobMemoryUsed` | `TerminateJobObject` |
    /// | `rlimit` | the child itself | none (see below) | none | the caller's process group |
    /// | `bare` | the child itself | none | none | the caller's process group |
    ///
    /// The stage sees the caller's environment plus `env` under every
    /// backend; for `systemd`, whose services otherwise start from the user
    /// manager's environment, it is forwarded variable by variable, and each
    /// variable of the manager's that the caller does not have is unset.
    /// That needs systemd 250 or later, which imports a value by name and so
    /// keeps values off the world-readable `systemd-run` command line; with an
    /// older systemd the stage runs under the next backend instead (an
    /// explicit `BLUT_CONTAINMENT=systemd` is refused there). Under `rlimit`
    /// no cap is applied: its cap is on virtual address space, and the
    /// launcher's default would refuse the reservations a CUDA process makes.
    ///
    /// One log line names the backend and what it applies. The unit name is
    /// `unit` (sanitized to `[A-Za-z0-9_-]`) plus this process's pid and a
    /// sequence number, so concurrent and repeated stages never collide.
    /// `configure` sets pipes, `kill_on_drop` and similar before the spawn.
    ///
    /// A `systemd` unit is stopped with SIGTERM and, 10 s later, SIGKILL
    /// (`TimeoutStopSec=10s`). A `systemd` unit and a `cgroup2` leaf outlive
    /// this process when it is SIGKILLed, so when called inside a job
    /// ([`jobs::in_job`](crate::jobs::in_job), which the executor sets up for
    /// every stage), each is recorded in the job directory before the stage's
    /// process starts ([`jobs::record_systemd_unit`](crate::jobs::record_systemd_unit),
    /// [`jobs::record_cgroup_leaf`](crate::jobs::record_cgroup_leaf)), and a
    /// unit is described as `blut job <job id>`: `blut cancel` stops either,
    /// and `plan resume` refuses while either runs, also after this process
    /// died.
    pub async fn spawn_contained(
        &self,
        unit: &str,
        inner: &[String],
        cwd: &Path,
        env: &[(String, String)],
        configure: impl FnOnce(&mut tokio::process::Command),
    ) -> Result<ContainedChild> {
        self.spawn_contained_with(SpawnRequest::new(unit, inner, cwd).with_env(env), configure)
            .await
    }

    /// [`spawn_contained`](Self::spawn_contained) with the general runner's
    /// options ([`SpawnRequest`]): explicit caps instead of
    /// [`cap_spec`](Self::cap_spec), and [`EnvMode::Clean`] to keep the
    /// caller's environment from the process.
    ///
    /// Inside a plan node ([`jobs::in_node`](crate::jobs::in_node)) it also
    /// - waits while the node is paused (`pause::wait_until_unpaused`);
    /// - applies the node's caps (`containment::node_caps::apply_node_scope`),
    ///   refusing a node whose scope carries a slice on any backend that cannot
    ///   honour it, so nothing runs silently outside its slice;
    /// - records a `systemd` unit for the node
    ///   ([`jobs::record_systemd_unit_for_node`](crate::jobs::record_systemd_unit_for_node))
    ///   next to the job-wide record.
    pub async fn spawn_contained_with(
        &self,
        req: SpawnRequest<'_>,
        configure: impl FnOnce(&mut tokio::process::Command),
    ) -> Result<ContainedChild> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some((program, args)) = req.inner.split_first() else {
            return Err(TrainError::other("spawn_contained: empty inner command"));
        };
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let unit = format!("{}-{}-{seq}", sanitize_unit(req.unit), std::process::id());
        let (backend, note) = local_stage_backend()?;
        let mut caps = match req.caps_override {
            Some(caps) => caps,
            None => self.cap_spec()?,
        };
        let kind = backend.kind();
        if kind == "rlimit" {
            caps = CapSpec::default();
        }
        let node_scope = crate::jobs::current_node_scope();
        crate::pause::wait_until_unpaused(
            crate::jobs::current_job_id().as_deref(),
            node_scope.as_ref(),
        )
        .await?;
        let caps =
            crate::containment::node_caps::apply_node_scope(caps, node_scope.as_ref(), kind)?;
        let applied = match kind {
            "bare" => "no memory cap, no tree teardown".to_string(),
            "rlimit" => {
                "no memory cap (an address-space cap would refuse CUDA's reservations)".to_string()
            }
            _ => format!(
                "memory cap {}",
                caps.mem_max
                    .map_or_else(|| "none".to_string(), |b| format!("{b} bytes"))
            ),
        };
        let clean = req.env_mode == EnvMode::Clean;
        #[cfg(target_os = "linux")]
        let env = if kind == "systemd" && !clean {
            crate::containment::systemd::inherited_env(req.env)
        } else {
            req.env.to_vec()
        };
        #[cfg(not(target_os = "linux"))]
        let env = req.env.to_vec();
        // Clean outside systemd: the child gets exactly `req.env`. The backend
        // has already put `env` on the command; ContainedChild::spawn runs
        // `configure` after that, so clear and re-add here, then let the
        // caller's configure run.
        let clean_child_env = (clean && kind != "systemd").then(|| req.env.to_vec());
        let configure = move |command: &mut tokio::process::Command| {
            if let Some(explicit) = &clean_child_env {
                command.env_clear();
                command.envs(explicit.iter().map(|(k, v)| (k.as_str(), v.as_str())));
            }
            configure(command);
        };
        // A systemd unit outlives this process when it is SIGKILLed. Inside a
        // job the unit is recorded before it starts, so `blut cancel` and
        // `plan resume` find it, and its description names the job, so they
        // never take a later unit of the same name for it.
        #[cfg(target_os = "linux")]
        let run = match crate::jobs::current_job_dir().filter(|_| kind == "systemd") {
            Some(job_dir) => {
                if let Err(e) = crate::jobs::record_systemd_unit(&job_dir, &unit) {
                    tracing::warn!(
                        "containment: record {unit} with job {}: {e}",
                        job_dir.display()
                    );
                }
                if let Some(scope) = &node_scope
                    && let Err(e) =
                        crate::jobs::record_systemd_unit_for_node(&job_dir, scope.node_idx, &unit)
                {
                    tracing::warn!(
                        "containment: record {unit} for node {} of job {}: {e}",
                        scope.node_idx,
                        job_dir.display()
                    );
                }
                crate::containment::systemd::SystemdCgroup.wrap_described(
                    Path::new(program),
                    args,
                    req.cwd,
                    &env,
                    &unit,
                    &caps,
                    Some(&crate::jobs::systemd_unit_description(&job_dir)),
                )?
            }
            None => backend.wrap_command(Path::new(program), args, req.cwd, &env, &unit, &caps)?,
        };
        #[cfg(not(target_os = "linux"))]
        let run = backend.wrap_command(Path::new(program), args, req.cwd, &env, &unit, &caps)?;
        let line =
            format!("containment: {unit} placed by LocalSystemd under {kind}, {applied}{note}");
        // Where a command runs is a debug notice (`--verbose`). One that runs
        // without a memory cap or tree teardown the user did not ask for
        // (no systemd and no cgroup to fall back on) is a warning.
        if matches!(kind, "bare" | "rlimit") && !containment_chosen_by_user() {
            tracing::warn!("{line}");
        } else {
            tracing::debug!("{line}");
        }
        // The cap the unit's memory is held to, for its `usage.json` (P14:
        // an OOM bound is never billed past it).
        let mem_max = match kind {
            "systemd" | "cgroup2" | "windows-job-object" => caps.mem_max,
            _ => None,
        };
        Ok(ContainedChild::spawn(backend, run, unit, configure)
            .await?
            .with_mem_max(mem_max))
    }
}

/// Whether a contained process sees the caller's environment.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnvMode {
    /// The caller's environment plus the request's `env` (today's behaviour).
    /// Under the `systemd` backend the unit gets no variable of the user
    /// manager's environment that the caller does not have.
    #[default]
    Inherit,
    /// Only the request's `env`, not the caller's environment. Under the
    /// `systemd` backend `PATH` and `HOME` are forwarded too, and every
    /// other variable of the user manager's environment is unset, except
    /// those systemd sets to describe the unit (`INVOCATION_ID`,
    /// `JOURNAL_STREAM`, …).
    Clean,
}

/// One process to spawn with
/// [`LocalSystemd::spawn_contained_with`]. Build it with [`SpawnRequest::new`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SpawnRequest<'a> {
    /// Unit name stem (sanitized; pid and a sequence number are appended).
    pub unit: &'a str,
    /// Program, then its arguments.
    pub inner: &'a [String],
    /// Working directory.
    pub cwd: &'a Path,
    /// Extra environment.
    pub env: &'a [(String, String)],
    /// Whether the caller's environment is forwarded too.
    pub env_mode: EnvMode,
    /// Caps to use instead of the launcher's [`LocalSystemd::cap_spec`].
    pub caps_override: Option<CapSpec>,
}

impl<'a> SpawnRequest<'a> {
    /// Run `inner` in `cwd` as unit `unit`, with no extra environment, the
    /// caller's environment inherited and the launcher's caps.
    pub fn new(unit: &'a str, inner: &'a [String], cwd: &'a Path) -> Self {
        Self {
            unit,
            inner,
            cwd,
            env: &[],
            env_mode: EnvMode::Inherit,
            caps_override: None,
        }
    }

    /// Set the extra environment.
    pub fn with_env(mut self, env: &'a [(String, String)]) -> Self {
        self.env = env;
        self
    }

    /// Set the environment mode.
    pub fn with_env_mode(mut self, mode: EnvMode) -> Self {
        self.env_mode = mode;
        self
    }

    /// Use these caps instead of the launcher's.
    pub fn with_caps_override(mut self, caps: CapSpec) -> Self {
        self.caps_override = Some(caps);
        self
    }
}

/// The backend for a local stage, and a note for the placement log line
/// saying why it is not the one [`containment_for`](crate::containment::containment_for)
/// would pick, when that is so. Refuses an explicitly named backend that is
/// not usable here, rather than running the stage under a different one.
fn local_stage_backend() -> Result<(Box<dyn crate::containment::Containment>, String)> {
    use crate::containment::Availability;
    let explicit = std::env::var("BLUT_CONTAINMENT")
        .ok()
        .filter(|v| !v.is_empty() && v != "auto");
    let backend = crate::containment::containment_for();
    if backend.available() != Availability::Present {
        return Err(TrainError::other(format!(
            "BLUT_CONTAINMENT={} names a containment backend that is not usable on this host \
             ({:?}); unset it to let BLUT pick one",
            explicit.as_deref().unwrap_or(backend.kind()),
            backend.available()
        )));
    }
    #[cfg(target_os = "linux")]
    if backend.kind() == "systemd" && !crate::containment::systemd::imports_env_by_name() {
        let version = crate::containment::systemd::systemd_run_version()
            .map_or_else(|| "unknown".to_string(), |v| v.to_string());
        if explicit.is_some() {
            return Err(TrainError::other(format!(
                "BLUT_CONTAINMENT=systemd: systemd-run {version} cannot pass a stage its \
                 environment without putting every value on its command line (needs systemd \
                 {} or later); unset BLUT_CONTAINMENT to use the next backend",
                crate::containment::systemd::SETENV_BY_NAME_SINCE
            )));
        }
        return Ok((
            crate::containment::containment_for_without_systemd(),
            format!(
                " (systemd-run {version} is older than {}, which a stage's environment needs)",
                crate::containment::systemd::SETENV_BY_NAME_SINCE
            ),
        ));
    }
    let note = if crate::config::env_flag("BLUT_NO_CONTAIN") {
        " (BLUT_NO_CONTAIN is set)".to_string()
    } else if let Some(name) = &explicit {
        format!(" (BLUT_CONTAINMENT={name})")
    } else {
        match backend.kind() {
            "bare" | "rlimit" => {
                " (no systemd user bus, no cgroup-v2 subtree with the memory controller)"
            }
            "cgroup2" => " (no systemd user bus)",
            _ => "",
        }
        .to_string()
    };
    Ok((backend, note))
}

/// Whether the user chose the containment backend: `BLUT_NO_CONTAIN`, or a
/// `BLUT_CONTAINMENT` other than `auto`.
fn containment_chosen_by_user() -> bool {
    crate::config::env_flag("BLUT_NO_CONTAIN")
        || std::env::var("BLUT_CONTAINMENT").is_ok_and(|v| !v.is_empty() && v != "auto")
}

/// A unit name every backend accepts: `[A-Za-z0-9_-]`, anything else `-`.
pub(super) fn sanitize_unit(unit: &str) -> String {
    let s: String = unit
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if s.is_empty() { "blut".to_string() } else { s }
}

impl Launcher for LocalSystemd {
    fn capacity(&self) -> usize {
        local_gpu_count()
    }

    fn device_set(&self) -> Vec<usize> {
        sched_device_set(self.capacity())
    }

    fn wrap(&self, unit: &str, inner: &[String]) -> Result<WrappedCommand> {
        // Containment needs Linux + systemd `--user`. Off-systemd (macOS / a
        // container without systemd) or with `BLUT_NO_CONTAIN` set, degrade to a
        // BARE spawn with a warning — the memory-admission cgroup cap is then NOT
        // enforced (admission's box-fit refusal still gates, and the kernel OOM
        // killer is the only hard backstop).
        if !containment_available() {
            let Some((program, rest)) = inner.split_first() else {
                return Err(TrainError::other("wrap: empty inner command"));
            };
            if crate::config::env_flag("BLUT_NO_CONTAIN") {
                // Opted out: say nothing.
            } else if cfg!(windows) {
                tracing::warn!(
                    "LocalSystemd::wrap builds a bare command for unit '{unit}' on Windows: a \
                     Job Object cannot be expressed as a wrapper command, so whoever spawns it \
                     runs it UNCONTAINED (no memory cap, no tree kill). Spawn through \
                     LocalSystemd::spawn_contained instead. Set BLUT_NO_CONTAIN=1 to silence."
                );
            } else {
                tracing::warn!(
                    "systemd-run unavailable — running unit '{unit}' UNCONTAINED (no memory cap). \
                     Containment requires Linux + systemd --user. Set BLUT_NO_CONTAIN=1 to silence."
                );
            }
            return Ok(WrappedCommand {
                program: program.clone(),
                args: rest.to_vec(),
                env: Vec::new(),
                kind: LauncherKind::Local,
            });
        }
        // run_contained.sh runs under systemd-run's MINIMAL cwd, so the script
        // path MUST be absolute. It is embedded + materialized to a cache dir,
        // so containment works from a clean install (no repo-layout assumption).
        let script = resolve_run_contained_script()?;
        let mut args = vec![script.display().to_string()];
        args.extend(inner.iter().cloned());
        Ok(WrappedCommand {
            program: "bash".to_string(),
            args,
            env: vec![
                ("UNIT".into(), unit.to_string()),
                ("MEMMAX".into(), self.mem_max.clone()),
                ("MEMHIGH".into(), self.mem_high.clone()),
                ("SWAPMAX".into(), self.swap_max.clone()),
            ],
            kind: LauncherKind::Local,
        })
    }
}
