// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Choosing a launcher (`--launcher`) and checking the host can use it.

use super::*;

/// Where to place a unit of work, selected by `--launcher`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LaunchTarget {
    /// This box, broker-gated + cgroup-contained (the memory-admission path).
    #[default]
    Local,
    /// A Slurm allocation (`srun`).
    Slurm,
    /// A Ray job (`ray job submit`).
    Ray,
    /// P2P distributed compute over the `p2p node` mesh. There is no
    /// [`Launcher`] for it: a stage reaches a peer only through an
    /// `ExecutionAdapter` installed with `ExecCtx::with_execution_adapter`
    /// (feature `p2p`). `recipe run` and `recipe declare --run` install the
    /// mesh adapter (`p2p::mesh_exec`); every other command refuses
    /// `--launcher p2p`, and the executor refuses this target when no adapter
    /// is installed. A stage that declares it may leave the machine runs on a
    /// peer with the same code identity, or the run fails; the others run here.
    P2P,
    /// A Kubernetes cluster via a generated `BlutPlan` (`kubectl apply -f -`).
    /// K8s is an adapter (ADR 0037): the engine emits the manifest textually
    /// and shells `kubectl` — zero kube deps in the engine; the operator crate
    /// owns the reconcile loop.
    K8s,
    /// Cloud compute queue (object-store dispatch, billed on compute — ADR 0082).
    /// Like [`P2P`](Self::P2P) it has no [`Launcher`]: stages reach workers
    /// through an `ExecutionAdapter` (`cloud::submitter::CloudSubmitter` over
    /// the durable `cloud::object_queue::ObjectQueue`). `recipe run`, `recipe
    /// declare --run` and `plan resume` install it (feature `cloud`, queue in
    /// `BLUT_CLOUD_QUEUE`; see [`check_cloud_launch`]); every other command
    /// refuses `--launcher cloud`, and the executor refuses it without an
    /// adapter.
    Cloud,
}

impl LaunchTarget {
    /// The `--launcher` value that selects this target; `parse` round-trips it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Slurm => "slurm",
            Self::Ray => "ray",
            Self::P2P => "p2p",
            Self::K8s => "k8s",
            Self::Cloud => "cloud",
        }
    }

    /// Whether this target runs the whole plan off this machine: a slurm or
    /// ray cluster, a k8s cluster, or the cloud workers. A launch whose
    /// tenant or launch custody keeps it here is refused before anything
    /// runs (`crate::custody::gate::require_placeable`). `local` runs here, and
    /// `p2p` places each stage by itself, keeping on this machine every
    /// stage that may not leave it.
    pub fn runs_plan_off_box(self) -> bool {
        matches!(self, Self::Slurm | Self::Ray | Self::K8s | Self::Cloud)
    }
}

impl std::str::FromStr for LaunchTarget {
    type Err = TrainError;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_lowercase().as_str() {
            "local" | "" => Ok(Self::Local),
            "slurm" => Ok(Self::Slurm),
            "ray" => Ok(Self::Ray),
            "p2p" => Ok(Self::P2P),
            "k8s" | "kubernetes" => Ok(Self::K8s),
            "cloud" => Ok(Self::Cloud),
            other => Err(TrainError::other(format!(
                "unknown launcher '{other}' (expected local|slurm|ray|p2p|k8s|kubernetes|cloud)"
            ))),
        }
    }
}

/// The numeric launcher env vars [`launcher_for`] reads for `target`.
fn numeric_launcher_env(target: LaunchTarget) -> &'static [&'static str] {
    match target {
        LaunchTarget::Slurm => &[
            "BLUT_SLURM_CPUS",
            "BLUT_SLURM_GPUS",
            "BLUT_SLURM_NODES",
            "BLUT_SLURM_NTASKS_PER_NODE",
        ],
        LaunchTarget::Ray => &["BLUT_RAY_NUM_GPUS"],
        _ => &[],
    }
}

/// Reject launcher env vars [`launcher_for`] would otherwise drop: a numeric
/// setting that is not a positive integer (`BLUT_SLURM_NODES=two`,
/// `BLUT_SLURM_GPUS=4x`) would silently fall back to the default allocation.
/// A Ray runtime environment that [`check_ray_runtime_env`] refuses is
/// refused here too. Call it before any work starts.
pub fn check_launcher_env(target: LaunchTarget) -> Result<()> {
    if target == LaunchTarget::Ray
        && let Some(text) = launcher_setting("BLUT_RAY_RUNTIME_ENV")
    {
        check_ray_runtime_env(&text)?;
    }
    for key in numeric_launcher_env(target) {
        // Empty is unset, as in `launcher_for`.
        if let Ok(value) = std::env::var(key).map(|v| v.trim().to_string())
            && !value.is_empty()
        {
            match value.parse::<u32>() {
                Ok(n) if n > 0 => {}
                _ => {
                    return Err(TrainError::other(format!(
                        "{key}={value:?} is not a positive integer; fix or unset it"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Refuse a launcher whose client commands are not installed. `recipe run
/// --launcher slurm` on a host with no Slurm client used to run every stage on
/// the local machine and report success, because only launcher-aware stages
/// ever reach `sbatch`. `docs/SLURM.md` lists the client commands as a
/// requirement of the submit host.
pub(crate) fn check_launcher_tools(target: LaunchTarget) -> Result<()> {
    let required: &[&str] = match target {
        LaunchTarget::Slurm => &["sbatch", "scontrol"],
        _ => &[],
    };
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(tool).is_file()))
    };
    let missing: Vec<&str> = required.iter().copied().filter(|t| !on_path(t)).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(TrainError::other(format!(
            "--launcher {} needs {} on PATH, and this host has no {}; run on a submit host \
             with the client installed (see docs/SLURM.md), or use --launcher local",
            target.as_str(),
            required.join(", "),
            missing.join(", ")
        )))
    }
}

/// Refuse a target that no `blut` command can place work on. `p2p` and
/// `cloud` parse, because a recorded job or `dataset resolve` may name them,
/// but nothing hands a run's stages to their execution adapters: `recipe run
/// --launcher p2p` used to run every stage on this machine and record `p2p`
/// as the job's placement. `surface` names what was asked for, as in
/// `refuse_surface` for k8s. Call it before any work starts.
pub(crate) fn check_launcher_placeable(target: LaunchTarget, surface: &str) -> Result<()> {
    let detail = match target {
        LaunchTarget::P2P => {
            "only `recipe run` and `recipe declare --run` place a run's stages on mesh \
             peers, in a build with the `p2p` feature: `blut recipe run <name> --launcher \
             p2p --p2p-seed <addr@pubkey>` joins the mesh and fails if no peer can take an \
             eligible stage. A library caller installs `ExecCtx::with_execution_adapter`"
        }
        LaunchTarget::Cloud => {
            "only `recipe run`, `recipe declare --run` and `plan resume` submit a run's \
             stages to the cloud queue (a build with the `cloud` feature, the queue in \
             BLUT_CLOUD_QUEUE, workers started with `blut cloud worker`)"
        }
        LaunchTarget::Local | LaunchTarget::Slurm | LaunchTarget::Ray | LaunchTarget::K8s => {
            return Ok(());
        }
    };
    Err(TrainError::other(format!(
        "--launcher {} cannot place {surface}: {detail}. Nothing ran. Use --launcher local \
         to run on this machine",
        target.as_str()
    )))
}

/// Environment variable naming the cloud queue `--launcher cloud` submits to:
/// `s3://bucket[/prefix]` (a build with the `s3` feature; credentials from the
/// `AWS_*` variables only), `file:///dir`, or a directory. Workers poll the
/// same location (`blut cloud worker --queue`).
pub const CLOUD_QUEUE_ENV: &str = "BLUT_CLOUD_QUEUE";

/// Environment variable bounding how long a submitted stage may wait for a
/// worker to claim it, in seconds ([`DEFAULT_CLOUD_PICKUP_SECS`] when unset).
pub const CLOUD_PICKUP_ENV: &str = "BLUT_CLOUD_PICKUP_SECS";

/// Pickup window when [`CLOUD_PICKUP_ENV`] is unset.
pub const DEFAULT_CLOUD_PICKUP_SECS: u64 = 300;

/// The pickup window `--launcher cloud` uses: [`CLOUD_PICKUP_ENV`], or the
/// default. A value that is not a positive whole number is an error, never
/// silently the default.
pub fn cloud_pickup_window() -> Result<std::time::Duration> {
    match std::env::var(CLOUD_PICKUP_ENV)
        .map(|v| v.trim().to_string())
        .ok()
        .filter(|v| !v.is_empty())
    {
        None => Ok(std::time::Duration::from_secs(DEFAULT_CLOUD_PICKUP_SECS)),
        Some(value) => match value.parse::<u64>() {
            Ok(secs) if secs > 0 => Ok(std::time::Duration::from_secs(secs)),
            _ => Err(TrainError::other(format!(
                "{CLOUD_PICKUP_ENV}={value:?} is not a positive whole number of seconds; fix \
                 or unset it"
            ))),
        },
    }
}

/// Whether `--launcher cloud` can place `surface` (`recipe run`, `recipe
/// declare --run`, `plan resume`): this binary has the `cloud` feature, and
/// [`CLOUD_QUEUE_ENV`] names a queue. Says what is missing and that nothing
/// ran. Call it before any work starts; the queue itself is opened and probed
/// when the run starts.
pub fn check_cloud_launch(surface: &str) -> Result<()> {
    if !cfg!(feature = "cloud") {
        return Err(TrainError::other(format!(
            "--launcher cloud cannot place {surface}: this binary was built without the \
             `cloud` feature (`s3` for an s3:// queue). Nothing ran. Use --launcher local \
             to run on this machine"
        )));
    }
    let queue = std::env::var(CLOUD_QUEUE_ENV).unwrap_or_default();
    if queue.trim().is_empty() {
        return Err(TrainError::other(format!(
            "--launcher cloud cannot place {surface}: set {CLOUD_QUEUE_ENV} to the queue the \
             workers poll (s3://bucket[/prefix] or a directory, the value given to \
             `blut cloud worker --queue`). Nothing ran"
        )));
    }
    cloud_pickup_window().map(|_| ())
}

/// A launcher setting from the environment, as [`launcher_for`] reads it:
/// an empty value is unset.
fn launcher_setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The text settings a launcher that runs the plan on a Slurm or Ray
/// cluster hands the cluster from this process's environment, for the
/// launch judge to judge with the launch (docs/EXPORT_BOUNDARY.md §3.1 and
/// §4.4, origin `Cluster`): Slurm's partition, memory and time strings
/// (`BLUT_SLURM_PARTITION`, `BLUT_SLURM_MEM`, `BLUT_SLURM_TIME`), and Ray's
/// runtime environment (`BLUT_RAY_RUNTIME_ENV`, parsed and checked by
/// [`check_ray_runtime_env`]: what it would upload is a read the launch
/// judges). `None` when there are none, or for another target. A launch
/// that is not Open is refused, as for any off-box launcher. `Err` for a
/// runtime environment that cannot be judged.
///
/// Numbers are inert. Where the job goes (`RAY_ADDRESS`, the Slurm
/// controller) is not sent as data and is not judged.
pub fn cluster_launch_inputs(target: LaunchTarget) -> Result<Option<serde_json::Value>> {
    match target {
        LaunchTarget::Slurm => {
            let texts: Vec<serde_json::Value> =
                ["BLUT_SLURM_PARTITION", "BLUT_SLURM_MEM", "BLUT_SLURM_TIME"]
                    .iter()
                    .filter_map(|name| launcher_setting(name))
                    .map(serde_json::Value::String)
                    .collect();
            Ok((!texts.is_empty()).then_some(serde_json::Value::Array(texts)))
        }
        LaunchTarget::Ray => launcher_setting("BLUT_RAY_RUNTIME_ENV")
            .map(|text| check_ray_runtime_env(&text))
            .transpose(),
        LaunchTarget::Local | LaunchTarget::P2P | LaunchTarget::K8s | LaunchTarget::Cloud => {
            Ok(None)
        }
    }
}

/// The configured [`Launcher`] for a target. Slurm/Ray read their cluster
/// config from env (`BLUT_SLURM_*` / `RAY_ADDRESS` / `BLUT_RAY_RUNTIME_ENV`) so
/// the DAG itself stays portable — the same recipe runs locally or on a cluster
/// by flipping `--launcher`, no recipe edit.
pub fn launcher_for(target: LaunchTarget) -> Box<dyn Launcher> {
    // An empty value is unset: `RAY_ADDRESS=` used to submit `--address=`.
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    let env_u32 = |k: &str| env_count(k, env(k));
    match target {
        LaunchTarget::Local => Box::new(LocalSystemd::default()),
        LaunchTarget::Slurm => Box::new(SlurmLauncher {
            partition: env("BLUT_SLURM_PARTITION"),
            mem: env("BLUT_SLURM_MEM"),
            cpus: env_u32("BLUT_SLURM_CPUS"),
            gpus: env_u32("BLUT_SLURM_GPUS"),
            time: env("BLUT_SLURM_TIME"),
            nodes: env_u32("BLUT_SLURM_NODES"),
            ntasks_per_node: env_u32("BLUT_SLURM_NTASKS_PER_NODE"),
            extra: Vec::new(),
        }),
        LaunchTarget::Ray => Box::new(RayLauncher {
            address: env("RAY_ADDRESS"),
            runtime_env: env("BLUT_RAY_RUNTIME_ENV"),
            num_gpus: env_u32("BLUT_RAY_NUM_GPUS"),
            extra: Vec::new(),
        }),
        // P2P, k8s and cloud have no Launcher, and LocalSystemd here is not a
        // placement: this signature has no error path, so it returns the local
        // launcher. A k8s run is a BlutPlan submitted by `recipe run` (see
        // `k8s_cluster`); p2p and cloud need an ExecutionAdapter
        // (`ExecCtx::with_execution_adapter`). The cloud launch of `recipe run`,
        // `recipe declare --run` and `plan resume` and the p2p launch of `recipe
        // run` and `recipe declare --run` install one. Under p2p the stages that
        // run here are the ones that declare they must stay, contained like any
        // local stage. Every other command refuses these targets before a stage
        // could reach this (`check_launcher_placeable`,
        // `k8s_cluster::refuse_surface`), and the executor refuses them without
        // an adapter.
        LaunchTarget::P2P | LaunchTarget::K8s | LaunchTarget::Cloud => {
            Box::new(LocalSystemd::default())
        }
    }
}

/// A whole-number launcher setting (`BLUT_RAY_NUM_GPUS`, `BLUT_SLURM_GPUS`, ...).
/// An unparseable value used to vanish, so `BLUT_RAY_NUM_GPUS=two` submitted
/// the job with no GPU request at all. It is still treated as unset (the
/// signature of [`launcher_for`] has no error path), but loudly.
pub(super) fn env_count(name: &str, value: Option<String>) -> Option<u32> {
    let value = value?;
    match value.trim().parse::<u32>() {
        Ok(n) => Some(n),
        Err(_) => {
            tracing::warn!(
                "{name}={value:?} is not a whole number; IGNORING it, so the job is \
                 submitted without that request. Fix or unset {name}."
            );
            eprintln!(
                "warning: {name}={value:?} is not a whole number; the job is submitted \
                 without it"
            );
            None
        }
    }
}
