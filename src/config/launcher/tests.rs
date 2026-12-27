// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the launchers.

use super::*;

fn argv(c: &Command) -> Vec<String> {
    c.get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

#[test]
fn capacity_reflects_cuda_visible_devices() {
    // `CUDA_VISIBLE_DEVICES` is process-global → serialize the env mutation.
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prior = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    // SAFETY: serialized by TEST_ENV_LOCK; restored below.
    unsafe { std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1,2") };
    assert_eq!(LocalSystemd::default().capacity(), 3, "3 visible devices");
    unsafe { std::env::set_var("CUDA_VISIBLE_DEVICES", "") };
    assert_eq!(
        LocalSystemd::default().capacity(),
        1,
        "no GPUs ⇒ still ≥1 (run one cell)"
    );
    match prior {
        Some(v) => unsafe { std::env::set_var("CUDA_VISIBLE_DEVICES", v) },
        None => unsafe { std::env::remove_var("CUDA_VISIBLE_DEVICES") },
    }
    // Slurm's capacity = its per-job --gpus allocation.
    assert_eq!(
        SlurmLauncher {
            gpus: Some(4),
            ..Default::default()
        }
        .capacity(),
        4
    );
    assert_eq!(SlurmLauncher::default().capacity(), 1, "unset --gpus ⇒ 1");
}

#[test]
fn parse_sched_devices_dedups_and_validates() {
    assert_eq!(parse_sched_devices("0,1,2").unwrap(), vec![0, 1, 2]);
    // Order preserved, dupes removed (round-robin stays stable).
    assert_eq!(parse_sched_devices("2, 0, 2, 1, 0").unwrap(), vec![2, 0, 1]);
    // Reserve a subset (fewer than capacity) is legal.
    assert_eq!(parse_sched_devices("3").unwrap(), vec![3]);
    // Non-numeric / all-blank → error.
    assert!(parse_sched_devices("0,x,1").is_err());
    assert!(parse_sched_devices("  ,  ").is_err());
    assert!(parse_sched_devices("").is_err());
}

#[test]
fn device_set_default_and_env_override() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prior = std::env::var("BLUT_SCHED_DEVICES").ok();
    unsafe { std::env::remove_var("BLUT_SCHED_DEVICES") };
    // Default = 0..capacity.
    assert_eq!(sched_device_set(3), vec![0, 1, 2]);
    assert_eq!(
        sched_device_set(0),
        vec![0],
        "≥1 entry so a scheduler progresses"
    );
    // Override targets a subset (e.g. reserve GPU 1 on a 3-GPU box).
    unsafe { std::env::set_var("BLUT_SCHED_DEVICES", "0,2") };
    assert_eq!(sched_device_set(3), vec![0, 2]);
    // Malformed override → warn + fall back to 0..capacity (never panics).
    unsafe { std::env::set_var("BLUT_SCHED_DEVICES", "0,bad") };
    assert_eq!(sched_device_set(2), vec![0, 1]);
    match prior {
        Some(v) => unsafe { std::env::set_var("BLUT_SCHED_DEVICES", v) },
        None => unsafe { std::env::remove_var("BLUT_SCHED_DEVICES") },
    }
}

#[test]
fn slurm_build_command_maps_resources_to_flags() {
    let l = SlurmLauncher {
        partition: Some("gpu".into()),
        mem: Some("44G".into()),
        cpus: Some(8),
        gpus: Some(1),
        time: Some("08:00:00".into()),
        nodes: None,
        ntasks_per_node: None,
        extra: vec!["--exclusive".into()],
    };
    let c = l
        .build_command("job-x", &["python".into(), "train.py".into()])
        .unwrap();
    assert_eq!(c.get_program(), "srun");
    let a = argv(&c);
    assert!(a.contains(&"--job-name=job-x".to_string()));
    assert!(a.contains(&"--partition=gpu".to_string()));
    assert!(a.contains(&"--mem=44G".to_string()));
    assert!(a.contains(&"--cpus-per-task=8".to_string()));
    assert!(a.contains(&"--gpus=1".to_string()));
    assert!(a.contains(&"--time=08:00:00".to_string()));
    assert!(a.contains(&"--exclusive".to_string()));
    // The inner command follows the `--` separator, verbatim + last.
    let sep = a.iter().position(|x| x == "--").unwrap();
    assert_eq!(&a[sep + 1..], &["python", "train.py"]);
}

#[test]
fn slurm_omits_unset_flags_and_rejects_empty() {
    let c = SlurmLauncher::default()
        .build_command("u", &["echo".into()])
        .unwrap();
    let a = argv(&c);
    assert!(!a.iter().any(|x| x.starts_with("--mem")), "unset → no flag");
    assert!(!a.iter().any(|x| x.starts_with("--partition")));
    assert!(SlurmLauncher::default().build_command("u", &[]).is_err());
}

#[test]
fn launch_target_parses_and_resolves() {
    use std::str::FromStr;
    assert_eq!(
        LaunchTarget::from_str("slurm").unwrap(),
        LaunchTarget::Slurm
    );
    assert_eq!(LaunchTarget::from_str("RAY").unwrap(), LaunchTarget::Ray);
    assert_eq!(LaunchTarget::from_str("").unwrap(), LaunchTarget::Local);
    assert_eq!(LaunchTarget::from_str("k8s").unwrap(), LaunchTarget::K8s);
    assert!(LaunchTarget::from_str("mesos").is_err());
    // The factory maps target → the matching launcher kind.
    assert_eq!(
        launcher_for(LaunchTarget::Slurm)
            .wrap("u", &["x".into()])
            .unwrap()
            .kind,
        LauncherKind::Slurm
    );
    assert_eq!(
        launcher_for(LaunchTarget::Ray)
            .wrap("u", &["x".into()])
            .unwrap()
            .kind,
        LauncherKind::Ray
    );
}

#[test]
fn wrap_carries_kind_and_splits_env_from_argv() {
    // Slurm: all knobs are argv, env empty, kind Slurm.
    let s = SlurmLauncher {
        mem: Some("8G".into()),
        ..Default::default()
    }
    .wrap("u", &["echo".into()])
    .unwrap();
    assert_eq!(s.kind, LauncherKind::Slurm);
    assert_eq!(s.program, "srun");
    assert!(s.env.is_empty());
    assert!(s.args.contains(&"--mem=8G".to_string()));
    // Ray: kind Ray.
    let r = RayLauncher::default().wrap("u", &["echo".into()]).unwrap();
    assert_eq!(r.kind, LauncherKind::Ray);
    assert_eq!(r.program, "ray");
}

#[test]
fn ray_build_command_submits_with_id() {
    let l = RayLauncher {
        address: Some("http://h:8265".into()),
        runtime_env: Some(r#"{"pip":["torch"]}"#.into()),
        num_gpus: None,
        extra: vec![],
    };
    let c = l
        .build_command("job-y", &["python".into(), "-m".into(), "t".into()])
        .unwrap();
    assert_eq!(c.get_program(), "ray");
    let a = argv(&c);
    assert_eq!(&a[..2], &["job", "submit"]);
    assert!(a.contains(&"--submission-id=job-y".to_string()));
    assert!(a.contains(&"--address=http://h:8265".to_string()));
    assert!(a.contains(&"--runtime-env-json".to_string()));
    let sep = a.iter().position(|x| x == "--").unwrap();
    assert_eq!(&a[sep + 1..], &["python", "-m", "t"]);
    // num_gpus None ⇒ no GPU flag (byte-identical to the pre-ADR path).
    assert!(!a.iter().any(|x| x.starts_with("--entrypoint-num-gpus")));
    assert!(RayLauncher::default().build_command("u", &[]).is_err());
}

#[test]
fn ray_emits_entrypoint_num_gpus_when_set() {
    // ADR 0087: a GPU-bearing unit reserves `count` GPUs, and the flag lands
    // BEFORE the `--` separator (it's a `ray job submit` flag, not a job arg).
    let l = RayLauncher {
        num_gpus: Some(2),
        ..Default::default()
    };
    let c = l.build_command("job-g", &["python".into()]).unwrap();
    let a = argv(&c);
    let gpu = a
        .iter()
        .position(|x| x == "--entrypoint-num-gpus=2")
        .expect("the GPU flag is emitted");
    let sep = a.iter().position(|x| x == "--").unwrap();
    assert!(gpu < sep, "the flag precedes the `--` separator");
}

#[test]
fn build_command_argv_is_inspectable() {
    // Materializes the EMBEDDED run_contained.sh to a cache dir (no repo
    // layout / meta_repo_root needed); does not spawn systemd. On a host
    // without systemd-run (or with BLUT_NO_CONTAIN) the launcher degrades to
    // a bare spawn — assert whichever path THIS host takes. Hold the env lock
    // so a concurrent BLUT_NO_CONTAIN-mutating test can't flip the branch
    // between the probe and the assertions.
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let inner = [
        "python".to_string(),
        "-u".to_string(),
        "train.py".to_string(),
    ];
    let cmd = LocalSystemd::default()
        .build_command("unit-x", &inner)
        .expect("build_command should resolve");
    let args: Vec<String> = cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

    if containment_available() {
        assert_eq!(cmd.get_program(), "bash");
        assert!(
            args[0].ends_with("run_contained.sh") && args[0].starts_with('/'),
            "first arg must be the absolute materialized script path, got {:?}",
            args[0]
        );
        assert_eq!(&args[1..], &["python", "-u", "train.py"]);

        // UNIT/MEMMAX/MEMHIGH/SWAPMAX are passed via env (not argv).
        let envs: std::collections::HashMap<String, Option<String>> = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|s| s.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert_eq!(envs.get("UNIT"), Some(&Some("unit-x".to_string())));
        assert_eq!(envs.get("MEMMAX"), Some(&Some("44G".to_string())));
        assert_eq!(envs.get("MEMHIGH"), Some(&Some("40G".to_string())));
        assert_eq!(envs.get("SWAPMAX"), Some(&Some("12G".to_string())));
    } else {
        // Degraded (off-systemd) path: bare spawn of the inner command.
        assert_eq!(cmd.get_program(), "python");
        assert_eq!(&args[..], &["-u", "train.py"]);
    }
}

#[test]
fn local_systemd_caps_parse_to_bytes() {
    const G: u64 = 1024 * 1024 * 1024;
    let caps = LocalSystemd::default().cap_spec().unwrap();
    assert_eq!(caps.mem_max, Some(44 * G));
    assert_eq!(caps.mem_high, Some(40 * G));
    assert_eq!(caps.swap_max, Some(12 * G));

    let unset = LocalSystemd {
        mem_high: String::new(),
        ..LocalSystemd::default()
    };
    assert_eq!(unset.cap_spec().unwrap().mem_high, None, "empty is unset");

    for bad in ["lots", "0", "-1G"] {
        let l = LocalSystemd {
            mem_max: bad.to_string(),
            ..LocalSystemd::default()
        };
        let err = l.cap_spec().expect_err(bad).to_string();
        assert!(err.contains("mem_max"), "{bad}: {err}");
    }
}

#[test]
fn unit_names_are_sanitized_for_every_backend() {
    assert_eq!(sanitize_unit("blut-job_1"), "blut-job_1");
    assert_eq!(sanitize_unit("job 7/train.model"), "job-7-train-model");
    assert_eq!(sanitize_unit(""), "blut");
}

#[tokio::test]
async fn spawn_contained_refuses_an_empty_command() {
    let err = LocalSystemd::default()
        .spawn_contained("u", &[], std::path::Path::new("."), &[], |_| {})
        .await
        .expect_err("empty inner");
    assert!(err.to_string().contains("empty inner command"), "{err}");
}

#[test]
fn no_contain_env_degrades_to_bare_spawn() {
    // BLUT_NO_CONTAIN forces the uncontained bare-spawn path regardless of
    // systemd availability. Serialized on the shared env lock.
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prev = std::env::var("BLUT_NO_CONTAIN").ok();
    // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
    unsafe {
        std::env::set_var("BLUT_NO_CONTAIN", "1");
    }
    let cmd = LocalSystemd::default()
        .build_command("u", &["python".to_string(), "x.py".to_string()])
        .expect("bare spawn builds");
    let args: Vec<String> = cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!(cmd.get_program(), "python");
    assert_eq!(&args[..], &["x.py"]);
    unsafe {
        match prev {
            Some(v) => std::env::set_var("BLUT_NO_CONTAIN", v),
            None => std::env::remove_var("BLUT_NO_CONTAIN"),
        }
    }
}

// --- RemoteJob: Slurm state parsing ---
//
// Every input string below was captured from Slurm 21.08 (Ubuntu 22.04
// packages) on a two-node test cluster, not written from the docs.

#[test]
fn slurm_scontrol_state_is_read_from_the_one_line_record() {
    // `scontrol show job -o <id>` (abridged; the real line is ~1.5 KB).
    let line = "JobId=2 JobName=wrap UserId=root(0) GroupId=root(0) Priority=1 \
                    JobState=FAILED Reason=NonZeroExitCode Dependency=(null) ExitCode=3:0";
    assert_eq!(
        SlurmJob::parse_scontrol_state(line).as_deref(),
        Some("FAILED")
    );
    assert_eq!(SlurmJob::parse_scontrol_state(""), None);
}

#[test]
fn slurm_states_classify_as_terminal_or_waiting() {
    let cases = [
        ("COMPLETED", JobState::Succeeded),
        ("PENDING", JobState::Running),
        ("RUNNING", JobState::Running),
        // Epilog still running: not finished, exit status not final.
        ("COMPLETING", JobState::Running),
        ("REQUEUED", JobState::Running),
        ("CANCELLED", JobState::Cancelled),
        ("FAILED", JobState::Failed("FAILED".into())),
        ("TIMEOUT", JobState::Failed("TIMEOUT".into())),
        ("OUT_OF_MEMORY", JobState::Failed("OutOfMemory".into())),
        ("NODE_FAIL", JobState::Failed("NODE_FAIL".into())),
        ("PREEMPTED", JobState::Failed("PREEMPTED".into())),
    ];
    for (raw, want) in cases {
        assert_eq!(SlurmJob::classify_state(raw), want, "{raw}");
    }
}

#[test]
fn slurm_sacct_decorations_do_not_hide_the_state() {
    // `sacct -X -P -o State` for a job cancelled by uid 0.
    assert_eq!(
        SlurmJob::classify_state("CANCELLED by 0"),
        JobState::Cancelled
    );
    // Default fixed-width `sacct` truncates that to "CANCELLED+".
    assert_eq!(SlurmJob::classify_state("CANCELLED+"), JobState::Cancelled);
    assert_eq!(SlurmJob::classify_state(" COMPLETED "), JobState::Succeeded);
}

#[test]
fn slurm_stream_notes_a_requeue_but_not_ordinary_queueing() {
    let s = |state: &str, reason: &str| (state.to_string(), Some(reason.to_string()));
    // Waiting its turn, then running: nothing to add to the job's own log.
    assert_eq!(
        SlurmJob::status_note(&s("PENDING", "Priority"), None, false),
        None
    );
    assert_eq!(
        SlurmJob::status_note(
            &s("RUNNING", "None"),
            Some(&s("PENDING", "Resources")),
            false
        ),
        None
    );
    // Node failure: scontrol showed exactly this after a node was killed.
    let requeued = s(
        "PENDING",
        "Nodes_required_for_job_are_DOWN,_DRAINED_or_reserved_for_jobs_in_higher_priority_partitions",
    );
    let note = SlurmJob::status_note(&requeued, Some(&s("RUNNING", "None")), true).unwrap();
    assert!(
        note.starts_with("requeued, now PENDING (Nodes required for job are DOWN"),
        "{note}"
    );
    // Said once, not every poll.
    assert_eq!(
        SlurmJob::status_note(&requeued, Some(&requeued), true),
        None
    );
    assert_eq!(
        SlurmJob::status_note(&s("RUNNING", "None"), Some(&requeued), true).as_deref(),
        Some("running again")
    );
    // Never ran, but stuck on something other than its turn.
    let held = s("PENDING", "JobHeldUser");
    assert_eq!(
        SlurmJob::status_note(&held, None, false).as_deref(),
        Some("PENDING (JobHeldUser)")
    );
    assert_eq!(
        SlurmJob::status_note(&s("SUSPENDED", "None"), Some(&s("RUNNING", "None")), true)
            .as_deref(),
        Some("SUSPENDED")
    );
}

#[test]
fn slurm_unrecognised_state_is_reported_verbatim() {
    assert_eq!(
        SlurmJob::classify_state("BRAND_NEW_STATE"),
        JobState::Unknown("BRAND_NEW_STATE".into())
    );
}

// --- sbatch output path ---

#[test]
fn slurm_log_path_is_absolute_against_the_submit_dir() {
    let dir = std::path::Path::new("/work/run");
    let p = SlurmJob::resolve_log_path(&SlurmLauncher::default(), "u", "42", dir);
    assert_eq!(p, Some(PathBuf::from("/work/run/slurm-42.out")));
}

#[test]
fn slurm_log_path_follows_an_output_override_and_chdir() {
    let launcher = SlurmLauncher {
        extra: vec!["--chdir=sub".into(), "--output=logs/%x-%j.log".into()],
        ..Default::default()
    };
    let p = SlurmJob::resolve_log_path(&launcher, "train", "7", std::path::Path::new("/w"));
    assert_eq!(p, Some(PathBuf::from("/w/sub/logs/train-7.log")));
    let abs = SlurmLauncher {
        extra: vec!["--output=/abs/%j.out".into()],
        ..Default::default()
    };
    let p = SlurmJob::resolve_log_path(&abs, "u", "9", std::path::Path::new("/w"));
    assert_eq!(p, Some(PathBuf::from("/abs/9.out")));
}

#[test]
fn slurm_log_path_per_node_pattern_has_no_single_file() {
    let launcher = SlurmLauncher {
        extra: vec!["--output=out-%N.log".into()],
        ..Default::default()
    };
    let p = SlurmJob::resolve_log_path(&launcher, "u", "1", std::path::Path::new("/w"));
    assert_eq!(p, None);
}

// --- launcher env validation ---

#[test]
fn launch_target_as_str_round_trips_through_parse() {
    for t in [
        LaunchTarget::Local,
        LaunchTarget::Slurm,
        LaunchTarget::Ray,
        LaunchTarget::P2P,
        LaunchTarget::K8s,
        LaunchTarget::Cloud,
    ] {
        assert_eq!(t.as_str().parse::<LaunchTarget>().unwrap(), t);
    }
}

/// `p2p` and `cloud` used to fall through `launcher_for` to the local
/// launcher and run every stage here. They parse, but cannot be placed.
#[test]
fn p2p_and_cloud_are_refused_naming_what_does_dispatch() {
    for t in [
        LaunchTarget::Local,
        LaunchTarget::Slurm,
        LaunchTarget::Ray,
        LaunchTarget::K8s,
    ] {
        check_launcher_placeable(t, "`recipe run`").unwrap();
    }
    let p2p = check_launcher_placeable(LaunchTarget::P2P, "`recipe run`")
        .unwrap_err()
        .to_string();
    assert!(
        p2p.starts_with("--launcher p2p cannot place `recipe run`"),
        "{p2p}"
    );
    assert!(p2p.contains("--launcher p2p --p2p-seed"), "{p2p}");
    assert!(p2p.contains("Nothing ran"), "{p2p}");
    let cloud = check_launcher_placeable(LaunchTarget::Cloud, "`hpo` trials")
        .unwrap_err()
        .to_string();
    assert!(
        cloud.starts_with("--launcher cloud cannot place `hpo` trials"),
        "{cloud}"
    );
    assert!(cloud.contains("only `recipe run`"), "{cloud}");
    assert!(cloud.contains("Nothing ran"), "{cloud}");
}

/// The surfaces that do place cloud work say exactly what is missing.
#[test]
fn a_cloud_launch_needs_the_feature_and_a_queue() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // SAFETY: serialized by TEST_ENV_LOCK; restored below.
    unsafe { std::env::remove_var(CLOUD_QUEUE_ENV) };
    unsafe { std::env::remove_var(CLOUD_PICKUP_ENV) };
    let err = check_cloud_launch("`recipe run`").unwrap_err().to_string();
    assert!(err.contains("Nothing ran"), "{err}");
    if cfg!(feature = "cloud") {
        assert!(err.contains(CLOUD_QUEUE_ENV), "{err}");
        unsafe { std::env::set_var(CLOUD_QUEUE_ENV, "/tmp/q") };
        check_cloud_launch("`recipe run`").unwrap();
        unsafe { std::env::set_var(CLOUD_PICKUP_ENV, "soon") };
        let err = check_cloud_launch("`recipe run`").unwrap_err().to_string();
        assert!(err.contains(CLOUD_PICKUP_ENV), "{err}");
        unsafe { std::env::set_var(CLOUD_PICKUP_ENV, "7") };
        assert_eq!(cloud_pickup_window().unwrap().as_secs(), 7);
    } else {
        assert!(err.contains("`cloud` feature"), "{err}");
    }
    unsafe { std::env::remove_var(CLOUD_QUEUE_ENV) };
    unsafe { std::env::remove_var(CLOUD_PICKUP_ENV) };
}

#[test]
fn launcher_env_typo_is_an_error_not_a_default() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // SAFETY: serialized by TEST_ENV_LOCK; removed below.
    unsafe { std::env::set_var("BLUT_SLURM_NODES", "two") };
    let err = check_launcher_env(LaunchTarget::Slurm)
        .unwrap_err()
        .to_string();
    assert!(err.contains("BLUT_SLURM_NODES"), "{err}");
    unsafe { std::env::set_var("BLUT_SLURM_NODES", "0") };
    assert!(check_launcher_env(LaunchTarget::Slurm).is_err());
    unsafe { std::env::set_var("BLUT_SLURM_NODES", "2") };
    assert!(check_launcher_env(LaunchTarget::Slurm).is_ok());
    // Empty means unset, as `launcher_for` reads it.
    unsafe { std::env::set_var("BLUT_SLURM_NODES", "") };
    assert!(check_launcher_env(LaunchTarget::Slurm).is_ok());
    // Local runs never read it.
    unsafe { std::env::set_var("BLUT_SLURM_NODES", "two") };
    assert!(check_launcher_env(LaunchTarget::Local).is_ok());
    unsafe { std::env::remove_var("BLUT_SLURM_NODES") };
}

// --- RemoteJob: ray job status parsing ---
//
// Every fixture below is REAL `ray job status` output, captured from a live
// two-node Ray 2.x cluster on 2026-09-19 (ANSI colour stripped, timestamps
// kept). The tests these replaced asserted on `"Status: SUCCEEDED\n"`, a
// string Ray does not emit for a terminal job. Parser and tests shared one
// invented format, so they agreed with each other and with nothing else,
// and `poll()` returned Unknown for every finished job.

#[test]
fn ray_parse_status_succeeded() {
    let real = "2026-09-19 09:11:33,856\tSUCC cli.py:63 -- --------------------------------\n\
                    2026-09-19 09:11:33,856\tSUCC cli.py:64 -- Job 'blut-ray-proof-1' succeeded\n\
                    2026-09-19 09:11:33,856\tSUCC cli.py:65 -- --------------------------------\n";
    assert_eq!(RayJob::parse_ray_status(real), JobState::Succeeded);
}

#[test]
fn ray_parse_status_failed() {
    let real = "2026-09-19 09:11:32,014\tERR cli.py:72 -- Job 'blut-fail-1' failed\n\
                    2026-09-19 09:11:32,014\tINFO cli.py:86 -- Status message: Job entrypoint \
                    command failed with exit code 3, last available logs (truncated to 20,000 chars):\n";
    assert_eq!(
        RayJob::parse_ray_status(real),
        JobState::Failed("FAILED".to_string())
    );
}

#[test]
fn ray_parse_status_running() {
    let real = "2026-09-19 09:11:43,680\tINFO cli.py:89 -- Status for job 'blut-run-2': RUNNING\n\
                    2026-09-19 09:11:43,680\tINFO cli.py:91 -- Status message: Job is currently running.\n";
    assert_eq!(RayJob::parse_ray_status(real), JobState::Running);
}

#[test]
fn ray_parse_status_stopped() {
    let real = "2026-09-19 09:11:32,922\tWARN cli.py:82 -- Job 'blut-run-1' was stopped\n";
    assert_eq!(RayJob::parse_ray_status(real), JobState::Cancelled);
}

#[test]
fn ray_parse_status_pending_is_running() {
    let real = "2026-09-19 09:11:43,680\tINFO cli.py:89 -- Status for job 'x': PENDING\n";
    assert_eq!(RayJob::parse_ray_status(real), JobState::Running);
}

#[test]
fn a_failure_log_that_contains_the_word_succeeded_is_still_a_failure() {
    // `Status message:` for a failed job embeds the tail of the job's own
    // output, which can say anything. Scanning the whole blob for
    // "succeeded" would report a failed job as successful.
    let real = "2026-09-19 09:11:32,014\tERR cli.py:72 -- Job 'j' failed\n\
                    2026-09-19 09:11:32,014\tINFO cli.py:86 -- Status message: Job entrypoint \
                    command failed with exit code 1, last available logs:\n\
                    step 3 succeeded\n\
                    Traceback (most recent call last): ...\n";
    assert_eq!(
        RayJob::parse_ray_status(real),
        JobState::Failed("FAILED".to_string())
    );
}

#[test]
fn a_failure_log_that_quotes_another_jobs_status_is_still_a_failure() {
    // A job that submits or polls child Ray jobs prints their status lines;
    // after a failure those lines sit in the `Status message:` log tail.
    for child in ["SUCCEEDED", "RUNNING"] {
        let real = format!(
            "2026-09-19 09:11:32,014\tERR cli.py:72 -- Job 'j' failed\n\
                 2026-09-19 09:11:32,014\tINFO cli.py:86 -- Status message: Job entrypoint \
                 command failed with exit code 1, last available logs:\n\
                 INFO cli.py:89 -- Status for job 'child': {child}\n"
        );
        assert_eq!(
            RayJob::parse_ray_status(&real),
            JobState::Failed("FAILED".to_string()),
            "child status {child} leaked through the log tail"
        );
    }
}

#[test]
fn ray_parse_status_unknown() {
    assert!(matches!(
        RayJob::parse_ray_status("something weird"),
        JobState::Unknown(_)
    ));
}

#[test]
fn squeue_ids_are_one_per_line_and_steps_fold_into_their_job() {
    assert_eq!(
        parse_squeue_ids("  41\n42.0\n\n41\n42\n"),
        vec!["41".to_string(), "42".to_string()]
    );
    assert!(parse_squeue_ids("").is_empty());
}

// --- sbatch script generation ---

#[test]
fn sbatch_script_has_all_flags() {
    let launcher = SlurmLauncher {
        partition: Some("gpu".into()),
        mem: Some("48G".into()),
        cpus: Some(16),
        gpus: Some(2),
        time: Some("12:00:00".into()),
        nodes: None,
        ntasks_per_node: None,
        extra: vec!["--exclusive".to_string(), "--".to_string()],
    };
    let script = SlurmJob::build_sbatch_script(
        "train-run1",
        &launcher,
        &["python".into(), "train.py".into()],
        &base_export(),
    );
    assert!(script.contains("#!/bin/bash"));
    assert!(script.contains("#SBATCH --job-name=train-run1"));
    assert!(script.contains("#SBATCH --partition=gpu"));
    assert!(script.contains("#SBATCH --mem=48G"));
    assert!(script.contains("#SBATCH --cpus-per-task=16"));
    assert!(script.contains("#SBATCH --gpus=2"));
    assert!(script.contains("#SBATCH --time=12:00:00"));
    assert!(script.contains("#SBATCH --exclusive"));
    assert!(script.contains("#SBATCH --output=slurm-%j.out"));
    // Bare "--" in extra should be filtered out.
    let count = script.matches("#SBATCH --\n").count();
    assert_eq!(count, 0, "bare '--' should not appear as a flag");
    // Inner command appears at the end.
    assert!(script.contains("python train.py"));
}

#[test]
fn sbatch_script_multinode_has_master_addr_preamble() {
    let launcher = SlurmLauncher {
        nodes: Some(4),
        ntasks_per_node: Some(2),
        gpus: Some(2),
        ..Default::default()
    };
    let script = SlurmJob::build_sbatch_script(
        "ddp-job",
        &launcher,
        &["python".into(), "train.py".into()],
        &base_export(),
    );
    assert!(script.contains("#SBATCH --nodes=4"));
    assert!(script.contains("#SBATCH --ntasks-per-node=2"));
    assert!(script.contains("#SBATCH --gpus=2"));
    // Multi-node preamble exports rendezvous env vars.
    assert!(script.contains("MASTER_ADDR"));
    assert!(script.contains("scontrol show hostnames"));
    // The batch script runs once; the work must be a step on every node,
    // and NODE_RANK must be read inside the task, not in the batch shell.
    assert!(script.contains(
            "srun --kill-on-bad-exit=1 --export=PATH,HOME,MASTER_ADDR,MASTER_PORT bash -c 'export NODE_RANK=\"$SLURM_NODEID\"; exec \"$@\"' blut-task python train.py"
        ));
    assert!(!script.contains("export NODE_RANK=${SLURM_NODEID"));
}

#[test]
fn sbatch_script_single_node_omits_master_addr() {
    let launcher = SlurmLauncher {
        nodes: Some(1),
        gpus: Some(2),
        ..Default::default()
    };
    let script =
        SlurmJob::build_sbatch_script("single", &launcher, &["echo".into()], &base_export());
    assert!(!script.contains("MASTER_ADDR"));
    assert!(!script.contains("scontrol"));
    assert!(!script.contains("srun"), "one task needs no job step");
}

#[test]
fn sbatch_script_minimal() {
    let script = SlurmJob::build_sbatch_script(
        "unit",
        &SlurmLauncher::default(),
        &["echo".into(), "hello".into()],
        &base_export(),
    );
    assert!(script.contains("#!/bin/bash"));
    assert!(script.contains("#SBATCH --job-name=unit"));
    assert!(script.contains("#SBATCH --output=slurm-%j.out"));
    assert!(!script.contains("--partition"));
    assert!(!script.contains("--mem"));
    assert!(script.contains("echo hello"));
}

/// What a job handed no variables is exported.
fn base_export() -> Vec<String> {
    SlurmLauncher::export_names(&[]).unwrap()
}

// --- submit_async argument shape (non-exec tests) ---

#[test]
fn slurm_submit_async_rejects_empty_inner() {
    let l = SlurmLauncher::default();
    assert!(l.submit_async("unit", &[]).is_err());
}

/// `submit_async` built its own argv and left out the GPU reservation the
/// blocking path emits.
#[test]
fn ray_async_submit_reserves_the_same_gpus_as_wrap() {
    let l = RayLauncher {
        num_gpus: Some(2),
        address: Some("http://h:8265".into()),
        ..Default::default()
    };
    let inner = ["python".to_string()];
    let async_args = l.job_submit_args("u", &inner, true);
    assert!(async_args.contains(&"--entrypoint-num-gpus=2".to_string()));
    assert!(async_args.contains(&"--no-wait".to_string()));
    let mut blocking = l.wrap("u", &inner).unwrap().args;
    blocking.retain(|a| a != "--no-wait");
    let mut async_args = async_args;
    async_args.retain(|a| a != "--no-wait");
    assert_eq!(async_args, blocking);
}

#[test]
fn launcher_counts_are_parsed_and_empty_settings_are_unset() {
    assert_eq!(env_count("X", Some(" 2 ".into())), Some(2));
    assert_eq!(env_count("X", Some("two".into())), None);
    assert_eq!(env_count("X", None), None);
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prev = std::env::var_os("RAY_ADDRESS");
    // SAFETY: serialized by TEST_ENV_LOCK; restored below.
    unsafe { std::env::set_var("RAY_ADDRESS", "") };
    let cmd = launcher_for(LaunchTarget::Ray).build_command("u", &["echo".into()]);
    unsafe {
        match prev {
            Some(v) => std::env::set_var("RAY_ADDRESS", v),
            None => std::env::remove_var("RAY_ADDRESS"),
        }
    }
    assert!(
        !argv(&cmd.unwrap())
            .iter()
            .any(|a| a.starts_with("--address"))
    );
}

#[test]
fn ray_submit_async_rejects_empty_inner() {
    let l = RayLauncher::default();
    assert!(l.submit_async("unit", &[]).is_err());
}

// --- what a cluster job is handed (docs/EXPORT_BOUNDARY.md §4.4) ---

/// SLURM-1: `srun` and `sbatch` forward the submitting process's whole
/// environment by default (`--export=ALL`) to the controller, the node
/// daemons and the tasks, so a `TUH_ROOT=…`, or an `OLDPWD` inside a
/// restricted folder, reached the cluster though nothing judged it. A job
/// is handed `PATH`, `HOME` and the variables its caller hands, named on the
/// command line (where an inherited `SLURM_EXPORT_ENV` cannot override
/// them), and no other; a job step of a multi-task batch job the same, with
/// its rendezvous. An `--export` of `extra`, and a name `--export` cannot
/// carry, are refused.
#[test]
fn a_slurm_job_is_handed_only_path_home_and_the_variables_named() {
    let env = vec![
        ("PYTHONPATH".to_string(), "/code".to_string()),
        ("BLUT_JOB_DIR".to_string(), "/jobs/j1".to_string()),
    ];
    let exports = |args: &[String]| -> Vec<String> {
        let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
        args[..end]
            .iter()
            .filter(|a| a.starts_with("--export"))
            .cloned()
            .collect()
    };
    let wrapped = SlurmLauncher::default()
        .wrap_env("u", &["python".into(), "t.py".into()], &env)
        .unwrap();
    assert_eq!(
        exports(&wrapped.args),
        vec!["--export=PATH,HOME,PYTHONPATH,BLUT_JOB_DIR"]
    );
    assert_eq!(wrapped.env, env, "the caller sets what it hands on srun");
    let plain = SlurmLauncher::default()
        .wrap("u", &["python".into()])
        .unwrap();
    assert_eq!(exports(&plain.args), vec!["--export=PATH,HOME"]);
    let cmd = SlurmLauncher::default()
        .build_command_env("u", &["python".into()], &env)
        .unwrap();
    assert!(
        argv(&cmd).contains(&"--export=PATH,HOME,PYTHONPATH,BLUT_JOB_DIR".to_string()),
        "{:?}",
        argv(&cmd)
    );
    // sbatch: on its command line, not in the script.
    let sbatch = SlurmLauncher::default().sbatch_args(&env).unwrap();
    assert_eq!(
        exports(&sbatch),
        vec!["--export=PATH,HOME,PYTHONPATH,BLUT_JOB_DIR"]
    );
    let ddp = SlurmLauncher {
        nodes: Some(2),
        ..Default::default()
    };
    let script = SlurmJob::build_sbatch_script(
        "ddp",
        &ddp,
        &["python".into()],
        &SlurmLauncher::export_names(&env).unwrap(),
    );
    assert!(
        script.contains(
            "srun --kill-on-bad-exit=1 --export=PATH,HOME,PYTHONPATH,BLUT_JOB_DIR,MASTER_ADDR,MASTER_PORT bash"
        ),
        "{script}"
    );
    assert!(!script.contains("#SBATCH --export"), "{script}");
    // What would hand the job more is refused.
    let widened = SlurmLauncher {
        extra: vec!["--export=ALL".into()],
        ..Default::default()
    };
    assert!(widened.wrap("u", &["x".into()]).is_err());
    assert!(widened.sbatch_args(&[]).is_err());
    for name in ["A,B", "A=B", "BASH_FUNC_f%%", "", "1X"] {
        assert!(
            SlurmLauncher::default()
                .wrap_env("u", &["x".into()], &[(name.to_string(), "v".to_string())])
                .is_err(),
            "{name:?}"
        );
    }
}

/// SLURM-3: a Slurm job started in the working directory of the process
/// that submitted it, which is no folder the launch was judged with (the
/// LamQuant trainer submits from its Python folder), and its path went to
/// the controller. It starts in the BLUT job's directory it is handed
/// (`BLUT_JOB_DIR`), else in its `HOME`, named on the command line; a
/// `--chdir` of `extra` is honoured. A batch job's log is written there.
#[test]
fn a_slurm_job_starts_in_its_blut_job_directory() {
    let chdirs = |args: &[String]| -> Vec<String> {
        let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
        args[..end]
            .iter()
            .filter(|a| a.starts_with("--chdir"))
            .cloned()
            .collect()
    };
    let job = vec![
        ("HOME".to_string(), "/home/u".to_string()),
        ("BLUT_JOB_DIR".to_string(), "/jobs/j1".to_string()),
    ];
    let wrapped = SlurmLauncher::default()
        .wrap_env("u", &["python".into()], &job)
        .unwrap();
    assert_eq!(chdirs(&wrapped.args), vec!["--chdir=/jobs/j1"]);
    let sbatch = SlurmLauncher::default().sbatch_args(&job).unwrap();
    assert_eq!(chdirs(&sbatch), vec!["--chdir=/jobs/j1"]);
    // No job directory (or a relative one): the HOME it is handed.
    let home = vec![
        ("HOME".to_string(), "/home/u".to_string()),
        ("BLUT_JOB_DIR".to_string(), "rel/j1".to_string()),
    ];
    let wrapped = SlurmLauncher::default()
        .wrap_env("u", &["python".into()], &home)
        .unwrap();
    assert_eq!(chdirs(&wrapped.args), vec!["--chdir=/home/u"]);
    // The caller's own --chdir, verbatim, and no other.
    let own = SlurmLauncher {
        extra: vec!["--chdir=/scratch/x".into()],
        ..Default::default()
    };
    let wrapped = own.wrap_env("u", &["python".into()], &job).unwrap();
    assert_eq!(chdirs(&wrapped.args), vec!["--chdir=/scratch/x"]);
    assert!(chdirs(&own.sbatch_args(&job).unwrap()).is_empty());
    // The log of a batch job is where it starts.
    assert_eq!(
        SlurmJob::resolve_log_path(
            &SlurmLauncher::default(),
            "u",
            "5",
            &SlurmLauncher::start_dir(&job).unwrap()
        ),
        Some(PathBuf::from("/jobs/j1/slurm-5.out"))
    );
}

/// L5: only `--chdir=DIR` and `-D=DIR` (not Slurm syntax) were read from
/// `extra`. A caller's `-D DIR`, `-DDIR` or `--chdir DIR` got a second
/// `--chdir` (the job's directory) beside its own, and the batch log was
/// looked for where the job did not start. Every spelling Slurm takes is
/// read: the caller's directory wins, no other is added, and the log is
/// looked for there.
#[test]
fn every_slurm_spelling_of_chdir_in_extra_is_read() {
    let job = vec![
        ("HOME".to_string(), "/home/u".to_string()),
        ("BLUT_JOB_DIR".to_string(), "/jobs/j1".to_string()),
    ];
    let chdirs = |args: &[String]| -> Vec<String> {
        let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
        args[..end]
            .iter()
            .filter(|a| a.starts_with("--chdir"))
            .cloned()
            .collect()
    };
    for extra in [
        vec!["-D".to_string(), "/scratch/x".to_string()],
        vec!["-D/scratch/x".to_string()],
        vec!["--chdir".to_string(), "/scratch/x".to_string()],
        vec!["--chdir=/scratch/x".to_string()],
        vec![
            "--chdir=/elsewhere".to_string(),
            "-D".to_string(),
            "/scratch/x".to_string(),
        ],
    ] {
        let own = SlurmLauncher {
            extra: extra.clone(),
            ..Default::default()
        };
        let wrapped = own.wrap_env("u", &["python".into()], &job).unwrap();
        assert!(
            !chdirs(&wrapped.args).contains(&"--chdir=/jobs/j1".to_string()),
            "{extra:?}: {:?}",
            wrapped.args
        );
        assert!(
            !chdirs(&own.sbatch_args(&job).unwrap()).contains(&"--chdir=/jobs/j1".to_string()),
            "{extra:?}"
        );
        assert_eq!(
            SlurmJob::resolve_log_path(&own, "u", "5", std::path::Path::new("/w")),
            Some(PathBuf::from("/scratch/x/slurm-5.out")),
            "{extra:?}"
        );
        // A batch script carries a flag and its value on one line.
        let script = SlurmJob::build_sbatch_script("u", &own, &["python".into()], &[]);
        assert!(
            !script.lines().any(|line| line == "#SBATCH /scratch/x"),
            "{script}"
        );
    }
    // `-o FILE` and `-oFILE` name the log too.
    for extra in [
        vec!["-o".to_string(), "logs/%j.log".to_string()],
        vec!["-ologs/%j.log".to_string()],
        vec!["--output".to_string(), "logs/%j.log".to_string()],
    ] {
        let own = SlurmLauncher {
            extra: extra.clone(),
            ..Default::default()
        };
        assert_eq!(
            SlurmJob::resolve_log_path(&own, "u", "5", std::path::Path::new("/w")),
            Some(PathBuf::from("/w/logs/5.log")),
            "{extra:?}"
        );
        let script = SlurmJob::build_sbatch_script("u", &own, &["python".into()], &[]);
        assert!(!script.contains("--output=slurm-%j.out"), "{script}");
    }
}

/// SLURM-2: `BLUT_RAY_RUNTIME_ENV` went to `ray job submit
/// --runtime-env-json` as it was. Ray uploads what its `working_dir`,
/// `py_modules` and `java_jars` name, and a relative one names a folder of
/// whatever directory the stage submits from, which the launch was not
/// judged with. A runtime environment must be a JSON object whose uploads
/// are absolute or remote; anything else is refused before submission, by
/// the launcher and by the launch's env check. What passes is judged with
/// the launch (`cluster_launch_inputs`).
#[test]
fn a_ray_runtime_environment_must_be_judgeable() {
    for bad in [
        r#"{"working_dir": "."}"#,
        r#"{"working_dir": "src"}"#,
        r#"{"py_modules": ["/abs/m", "rel/m"]}"#,
        r#"{"java_jars": "lib/x.jar"}"#,
        r#"{"working_dir": 3}"#,
        "[1]",
        "not json",
    ] {
        assert!(check_ray_runtime_env(bad).is_err(), "{bad}");
        let launcher = RayLauncher {
            runtime_env: Some(bad.into()),
            ..Default::default()
        };
        assert!(launcher.wrap("u", &["x".into()]).is_err(), "{bad}");
        assert!(launcher.submit_async("u", &["x".into()]).is_err(), "{bad}");
    }
    let good =
        r#"{"working_dir": "/srv/code", "py_modules": ["s3://b/m.zip"], "env_vars": {"A": "1"}}"#;
    assert_eq!(
        check_ray_runtime_env(good).unwrap(),
        serde_json::from_str::<serde_json::Value>(good).unwrap()
    );
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let names = [
        "BLUT_RAY_RUNTIME_ENV",
        "BLUT_SLURM_PARTITION",
        "BLUT_SLURM_MEM",
        "BLUT_SLURM_TIME",
    ];
    let saved: Vec<_> = names.iter().map(|n| (*n, std::env::var_os(n))).collect();
    // SAFETY: serialized by TEST_ENV_LOCK; restored below.
    unsafe {
        std::env::set_var("BLUT_RAY_RUNTIME_ENV", r#"{"working_dir": "."}"#);
        std::env::set_var("BLUT_SLURM_PARTITION", "gpu");
        std::env::set_var("BLUT_SLURM_MEM", "");
        std::env::set_var("BLUT_SLURM_TIME", "08:00:00");
    }
    let refused = check_launcher_env(LaunchTarget::Ray).is_err();
    let ray_refused = cluster_launch_inputs(LaunchTarget::Ray).is_err();
    let slurm = cluster_launch_inputs(LaunchTarget::Slurm).unwrap();
    unsafe { std::env::set_var("BLUT_RAY_RUNTIME_ENV", good) };
    let ray = cluster_launch_inputs(LaunchTarget::Ray).unwrap();
    let local = cluster_launch_inputs(LaunchTarget::Local).unwrap();
    for (name, value) in saved {
        // SAFETY: as above.
        unsafe {
            match value {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }
    assert!(refused, "the launch's env check refuses it");
    assert!(ray_refused);
    assert_eq!(slurm, Some(serde_json::json!(["gpu", "08:00:00"])));
    assert_eq!(ray, Some(serde_json::from_str(good).unwrap()));
    assert_eq!(local, None);
}
