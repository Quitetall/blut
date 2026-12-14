// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! SA-diagnose: progress, measurements and findings over a job's files, the
//! GPU sampler against an `nvidia-smi` shim, and the watch over a growing job
//! (docs/EXPERIMENTS.md §9 "SA-diagnose").
//!
//! The job directories under tests/fixtures/exp_diagnose were written by a
//! scratch generator, not kept; every job starts at
//! [`T`] = 1796119260000 ms. `watch/` reuses lines of tests/fixtures/exp's
//! ledger: experiment `digits`, arm `conv`, seed 0, job [`JOB`].

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use blut::exp::diagnose::{self, Limits, Looked, Watch, WatchFrame};
use blut::exp::view::{Sources, ViewOptions};

const FIXTURES: &str = "tests/fixtures/exp_diagnose";
const T: u64 = 1_796_119_260_000;
const JOB: &str = "20261201-100100-000000001";

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES)
}

fn job(kind: &str, name: &str) -> PathBuf {
    fixtures().join(kind).join(name)
}

fn codes(dir: &Path, limits: &Limits) -> Vec<String> {
    diagnose::findings_with(dir, limits)
        .into_iter()
        .map(|f| f.code)
        .collect()
}

// ── progress ───────────────────────────────────────────────────────

#[test]
fn progress_gives_step_total_rate_and_time_left() {
    let p = diagnose::progress(&job("progress", "total"), 0).unwrap();
    assert_eq!((p.step, p.total), (1200, Some(3000)));
    assert!(!p.epoch_bar);
    assert_eq!(p.epoch, None);
    // Reports every 10 steps, 33 ms apart: 3.3 ms a step.
    let p50 = p.step_ms_p50.unwrap();
    assert!((p50 - 3.3).abs() < 1e-9, "{p50}");
    assert_eq!(p.eta_ms, Some(5940));
    assert_eq!(p.first_step_ms, Some(4000));
    assert_eq!(p.text(), "1200/3000");
    assert!(diagnose::progress(&job("progress", "total"), 1).is_none());
}

#[test]
fn no_total_gives_no_time_left() {
    let p = diagnose::progress(&job("progress", "no_total"), 0).unwrap();
    assert_eq!((p.step, p.total), (1200, None));
    assert!(p.step_ms_p50.is_some());
    assert_eq!(p.eta_ms, None);
    assert_eq!(p.text(), "step 1200");
}

#[test]
fn a_bar_that_restarts_twice_is_epoch_three() {
    let p = diagnose::progress(&job("progress", "bar"), 0).unwrap();
    assert!(p.epoch_bar);
    assert_eq!(p.epoch, Some(3));
    assert_eq!((p.step, p.total), (120, Some(469)));
    assert_eq!(p.eta_ms, None);
    assert_eq!(p.text(), "epoch 3, 120/469");
}

#[test]
fn a_line_with_step_and_total_wins_over_a_bar() {
    let p = diagnose::progress(&job("progress", "metric_wins"), 0).unwrap();
    assert!(!p.epoch_bar);
    assert_eq!(p.epoch, None);
    assert_eq!((p.step, p.total), (900, Some(1407)));
    assert_eq!(p.text(), "900/1407");
}

#[test]
fn measured_reads_peaks_first_step_rate_and_gpu_use() {
    let m = diagnose::measured(&job("findings", "clean"), 0).unwrap();
    assert_eq!(m.vram_peak_mib, Some(704));
    assert_eq!(m.ram_peak_mib, Some(700));
    assert_eq!(m.first_step_ms, Some(4000));
    assert!((m.step_ms_p50.unwrap() - 3.3).abs() < 1e-9);
    assert_eq!(m.steps_seen, Some(300));
    assert_eq!(m.gpu_util_mean, Some(82.0));
    assert_eq!(m.wall_ms, 40_000);
    assert!(diagnose::measured(&job("findings", "clean"), 7).is_none());
}

// ── findings ───────────────────────────────────────────────────────

#[test]
fn a_clean_run_has_no_findings() {
    let dir = job("findings", "clean");
    assert_eq!(codes(&dir, &Limits::at(T + 200_000)), Vec::<String>::new());
    assert!(diagnose::findings(&dir).is_empty());
}

#[test]
fn each_fixture_gives_exactly_its_code() {
    let cases: &[(&str, &str, Limits)] = &[
        ("exception", "run.exception", Limits::at(T + 200_000)),
        ("cuda_oom", "run.cuda_oom", Limits::at(T + 200_000)),
        ("ram_oom", "run.ram_oom", Limits::at(T + 200_000)),
        ("nan", "run.nan", Limits::at(T + 200_000)),
        ("no_steps", "run.no_steps", Limits::at(T + 200_000)),
        ("gpu_idle", "run.gpu_idle", Limits::at(T + 200_000)),
        // The last step came at T + 9950; a step takes 5 ms.
        ("stalled", "run.stalled", Limits::at(T + 9_950 + 60_000)),
        // 8 s in, 6 s left, stopped after 10 s.
        (
            "slow",
            "run.slow",
            Limits::at(T + 8_000).with_ceiling_ms(Some(10_000)),
        ),
        ("no_output", "run.no_output", Limits::at(T + 200_000)),
    ];
    for (name, code, limits) in cases {
        let dir = job("findings", name);
        let found = diagnose::findings_with(&dir, limits);
        let got: Vec<&str> = found.iter().map(|f| f.code.as_str()).collect();
        assert_eq!(got, vec![*code], "{name}: {found:#?}");
        let f = &found[0];
        assert!(!f.title.is_empty() && f.fix.is_some(), "{name}: {f:#?}");
    }
    // Without the limit, or soon after the last step, they are not slow or
    // stalled.
    assert!(codes(&job("findings", "slow"), &Limits::at(T + 8_000)).is_empty());
    assert!(codes(&job("findings", "stalled"), &Limits::at(T + 8_000)).is_empty());
    // A budget can make it slow too.
    assert_eq!(
        codes(
            &job("findings", "slow"),
            &Limits::at(T + 8_000).with_budget_left_ms(Some(1_000))
        ),
        vec!["run.slow"]
    );
}

#[test]
fn the_sentences_say_what_happened() {
    let title = |name: &str| {
        diagnose::findings_with(&job("findings", name), &Limits::at(T + 200_000))[0]
            .title
            .clone()
    };
    assert_eq!(
        title("cuda_oom"),
        "ran out of GPU memory: peak 6120 MiB, the GPU has 7.66 GiB (train_v2.py, line 54, in \
         main)"
    );
    assert_eq!(
        title("ram_oom"),
        "the kernel killed it at its RAM limit (peak 4096 MiB)"
    );
    assert_eq!(
        title("nan"),
        "loss was not finite at step 120; the run was stopped there"
    );
    assert!(title("no_output").contains("It wrote runs/last.pt"));
}

#[test]
fn a_traceback_through_site_packages_reports_the_projects_own_frame() {
    let found = diagnose::findings_with(&job("findings", "exception"), &Limits::at(T + 200_000));
    let f = &found[0];
    assert_eq!(
        f.title,
        "failed at step 2900: RuntimeError: Expected 3D (unbatched) or 4D (batched) input to \
         conv2d, but got input of size: [64, 784] (train_v2.py, line 54, in main)"
    );
    assert_eq!(f.fix.as_deref(), Some("fix train_v2.py"));
    // By component, so that a Windows separator compares equal.
    let detail = Path::new(f.detail.as_deref().unwrap());
    assert!(
        detail.ends_with(Path::new("logs/0-node_gpu/attempt-1/stderr.log")),
        "{}",
        detail.display()
    );
}

#[test]
fn reading_changes_nothing() {
    let before = snapshot(&fixtures());
    for name in ["clean", "exception", "cuda_oom", "nan", "stalled"] {
        let dir = job("findings", name);
        let _ = diagnose::findings(&dir);
        let _ = diagnose::measured(&dir, 0);
        let _ = diagnose::progress(&dir, 0);
    }
    assert_eq!(snapshot(&fixtures()), before);
}

// ── the sampler ────────────────────────────────────────────────────

#[cfg(unix)]
mod sampler {
    use std::ffi::OsStr;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::Path;
    use std::time::Duration;

    use blut::framework::gpu_sampler::{self, ComputeApp};
    use blut::framework::status::{StageEvent, StatusHub};
    use serde_json::Value;

    /// An `nvidia-smi` that reads its answers from files in `dir`: device 0
    /// is idle, device 1 is the one granted.
    fn shim(dir: &Path) -> std::path::PathBuf {
        let script = format!(
            "#!/bin/sh\nd='{}'\ncase \"$*\" in\n  *query-compute-apps*) cat \"$d/apps\" ;;\n  \
             *query-gpu*)\n    case \"$*\" in\n      *'-i 1'*) echo \"77, $(cat \"$d/mem1\"), 61, \
             210.5\" ;;\n      *'-i 0'*) echo '11, 100, 40, 50.0' ;;\n      *) echo '11, 100, 40, \
             50.0'; echo \"77, $(cat \"$d/mem1\"), 61, 210.5\" ;;\n    esac ;;\n  *) exit 2 ;;\n\
             esac\n",
            dir.display()
        );
        let path = dir.join("nvidia-smi");
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        put(dir, "mem1", "3000");
        put(dir, "apps", "100, 500\n");
        path
    }

    /// Replace `dir/name` in one step, so the shim never reads half of it.
    fn put(dir: &Path, name: &str, text: &str) {
        let tmp = dir.join(format!(".{name}.tmp"));
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, dir.join(name)).unwrap();
    }

    #[test]
    fn the_granted_device_is_sampled() {
        let dir = tempfile::tempdir().unwrap();
        let smi = shim(dir.path());
        let one = gpu_sampler::sample_devices(smi.as_os_str(), &[1]).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].util, one[0].mem_mib), (77.0, 3000.0));
        // Without a device list it is every device, the first one first.
        let all = gpu_sampler::sample_devices(smi.as_os_str(), &[]).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].util, 11.0);
        let apps = gpu_sampler::compute_apps(smi.as_os_str(), &[1]).unwrap();
        assert_eq!(
            apps,
            vec![ComputeApp {
                pid: 100,
                used_mib: Some(500)
            }]
        );
        assert!(gpu_sampler::sample_devices(OsStr::new("/nonexistent/nvidia-smi"), &[1]).is_none());
    }

    /// The next `gpu_gauge` whose `run_mem_mib` is `want`, within 10 s.
    async fn gauge_with(rx: &mut tokio::sync::broadcast::Receiver<StageEvent>, want: f64) -> Value {
        let wait = async {
            loop {
                if let Ok(StageEvent::StageStep { update, .. }) = rx.recv().await
                    && update["kind"] == "gpu_gauge"
                    && update["run_mem_mib"].as_f64() == Some(want)
                {
                    return update;
                }
            }
        };
        tokio::time::timeout(Duration::from_secs(10), wait)
            .await
            .unwrap_or_else(|_| panic!("no gpu_gauge with run_mem_mib {want}"))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn run_memory_counts_new_processes_and_falls_back_to_the_difference() {
        let dir = tempfile::tempdir().unwrap();
        let smi = shim(dir.path());
        let (hub, _lifecycle) = StatusHub::new();
        let mut rx = hub.subscribe();
        let sampler = gpu_sampler::spawn_gpu_sampler_with(
            hub.clone(),
            3,
            "node_gpu".to_string(),
            vec![1],
            smi.into_os_string(),
        );
        // Pid 100 was there before the run; the first sample (after 500 ms)
        // sees nothing of the run's.
        let first = gauge_with(&mut rx, 0.0).await;
        assert_eq!(first["gpu_util"], 77.0);
        assert_eq!(first["gpu_mem_mib"], 3000.0);

        put(dir.path(), "apps", "100, 500\n200, 704\n");
        let counted = gauge_with(&mut rx, 704.0).await;
        assert_eq!(counted["gpu_util"], 77.0, "device 1, not the first row");

        put(dir.path(), "mem1", "3900");
        put(dir.path(), "apps", "100, 500\n200, [N/A]\n");
        gauge_with(&mut rx, 900.0).await;
        sampler.stop().await;
    }
}

// ── the watch ──────────────────────────────────────────────────────

/// A scratch home for one test: the environment points into it.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for sub in ["data", "jobs", "admission"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let vars: Vec<(&'static str, OsString)> = vec![
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises the tests that touch the environment.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn sources(&self) -> Sources {
        Sources::new(
            self.root().join("data").join("exp-ledger.jsonl"),
            self.root().join("data").join("lineage.db"),
            self.root().join("registry.db"),
            self.root().join("jobs"),
        )
    }

    fn job(&self) -> PathBuf {
        self.root().join("jobs").join(JOB)
    }

    /// Append fixture file `name` (under watch/) to `to`.
    fn append(&self, name: &str, to: &Path) {
        use std::io::Write as _;
        let text = std::fs::read(fixtures().join("watch").join(name)).unwrap();
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(to)
            .unwrap();
        file.write_all(&text).unwrap();
    }

    fn ledger(&self) -> PathBuf {
        self.sources().exp_ledger
    }

    /// One look, checking that it changed no file.
    fn look(&self, watch: &mut Watch, now_ms: u64) -> WatchFrame {
        let before = snapshot(self.root());
        let opts = ViewOptions::new().without_queue().at_unix_ms(now_ms);
        let looked = watch.look(&self.sources(), &opts, now_ms).unwrap();
        assert_eq!(snapshot(self.root()), before, "a look changed a file");
        match looked {
            Looked::Frame(frame) => frame,
            other => panic!("{other:?}"),
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in &self.saved {
            // SAFETY: still under TEST_LOCK.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// Every file under `root`: its bytes and modification time.
fn snapshot(root: &Path) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let meta = entry.metadata().unwrap();
            if meta.is_dir() {
                stack.push(path);
            } else {
                out.insert(
                    path.clone(),
                    (std::fs::read(&path).unwrap(), meta.modified().unwrap()),
                );
            }
        }
    }
    out
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn watch_prints_each_finding_once_and_ends_with_the_headline() {
    let sb = Sandbox::new();
    sb.append("ledger-1.jsonl", &sb.ledger());
    std::fs::create_dir_all(sb.job()).unwrap();
    std::fs::copy(
        fixtures().join("watch/job/trial.json"),
        sb.job().join("trial.json"),
    )
    .unwrap();
    sb.append("job/status-1.jsonl", &sb.job().join("status.jsonl"));
    let mut watch = Watch::new("digits", Vec::new());

    // Step 600 of 3000, three samples of an idle GPU: not a finding yet.
    let first = sb.look(&mut watch, T + 6_000);
    assert_eq!(first.once, Vec::<String>::new());
    assert_eq!(first.exit, None);
    assert_eq!(
        first.live,
        vec!["conv.s0  train  600/3000  loss 0.2857  3.3 ms/step  7 s left  gpu 9%  704 MiB"]
    );

    // Three more idle samples and steps to 1200.
    sb.append("job/status-2.jsonl", &sb.job().join("status.jsonl"));
    let second = sb.look(&mut watch, T + 8_000);
    assert_eq!(
        second.once,
        vec![
            "conv.s0  GPU use stayed under 25% (mean 9%)",
            "     the data loader is the usual cause: more workers, or the data in memory",
        ]
    );
    assert_eq!(second.live.len(), 1);
    assert!(second.live[0].contains("1200/3000"), "{:?}", second.live);

    // Nothing new: nothing printed again.
    let third = sb.look(&mut watch, T + 9_000);
    assert_eq!(third.once, Vec::<String>::new());
    assert_eq!(third.exit, None);

    // Training ends, the seed is scored, the verdict lands.
    sb.append("job/status-3.jsonl", &sb.job().join("status.jsonl"));
    sb.append("ledger-2.jsonl", &sb.ledger());
    let last = sb.look(&mut watch, T + 1_000_000);
    assert_eq!(last.exit, Some(0));
    assert!(last.live.is_empty(), "{:?}", last.live);
    assert!(
        last.once[0].starts_with("conv.s0  ") && last.once[0].contains("accuracy "),
        "{:?}",
        last.once
    );
    let headline = last.once.iter().find(|l| l.starts_with("WIN")).cloned();
    assert!(headline.is_some(), "{:?}", last.once);
    assert!(
        !last.once.iter().any(|l| l.contains("GPU use")),
        "a finding was printed twice: {:?}",
        last.once
    );
}

#[test]
fn watch_exits_one_when_a_trial_failed() {
    let sb = Sandbox::new();
    sb.append("ledger-1.jsonl", &sb.ledger());
    sb.append("ledger-failed.jsonl", &sb.ledger());
    copy_tree(&job("findings", "exception"), &sb.job());
    // The ledger's trial, not the fixture's seed.
    std::fs::copy(
        fixtures().join("watch/job/trial.json"),
        sb.job().join("trial.json"),
    )
    .unwrap();

    let mut unknown = Watch::new("digits", vec!["nope".to_string()]);
    let opts = ViewOptions::new().without_queue();
    assert_eq!(
        unknown.look(&sb.sources(), &opts, T).unwrap(),
        Looked::NoArm("nope".to_string())
    );
    let mut absent = Watch::new("nothing", Vec::new());
    assert_eq!(
        absent.look(&sb.sources(), &opts, T).unwrap(),
        Looked::NoExperiment
    );

    let mut watch = Watch::new("digits", vec!["conv".to_string()]);
    let frame = sb.look(&mut watch, T + 1_000_000);
    assert_eq!(
        frame.once,
        vec![
            "conv.s0  failed at step 2900: RuntimeError: Expected 3D (unbatched) or 4D (batched) \
             input to conv2d, but got input of size: [64, 784] (train_v2.py, line 54, in main)",
            "     fix train_v2.py, then: blut exp submit digits conv",
        ]
    );
    assert_eq!(frame.exit, Some(1));
}
