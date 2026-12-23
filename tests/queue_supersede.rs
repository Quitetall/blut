// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Supersede (S3-supersede, docs/HOST_SCHEDULING.md) across real processes.
//!
//! Each launch is this test binary run again as a child process
//! ([`launcher`]), which runs `blut run ...` in-process with every state
//! directory pinned into the test's temp dir, containment off and
//! `systemctl` replaced by tests/fixtures/supersede/systemctl-shim.sh. A
//! separate process per launch is what supersede cancels: `cancel_job`
//! signals the victim's driver, which must never be the test itself.
//!
//! Linux only: flock(1), `/bin/sh`, signals and the systemctl shim.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use blut::framework::cookbook::Catalog;
use blut_types::sched::CANCEL_ORIGIN_FILE;

/// Set in a launcher child's environment: the `blut` arguments, as JSON.
const ARGV_ENV: &str = "BLUT_SUPERSEDE_TEST_ARGV";
const BOOT: &str = "queue-supersede-boot";

/// A launch: `blut <argv>` in-process. Does nothing unless run by a test
/// below. Exits 3 when the launch fails.
#[test]
#[ignore = "helper: run as a child process by the tests in this file"]
fn launcher() {
    let Ok(argv) = std::env::var(ARGV_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&argv).expect("argv JSON");
    let mut full = vec!["blut".to_string()];
    full.extend(args);
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Catalog::new(), full));
    if let Err(e) = result {
        eprintln!("launcher: {e:#}");
        std::process::exit(3);
    }
}

fn broker(mode: &str, cpu: u32) -> String {
    format!(
        "[queue]\nlegacy_gpu_lock = false\n\n\
         [queue.capacity]\ncpu = {cpu}\nram = \"8G\"\ngpu = 0\n\n\
         [queue.default_needs]\nci = \"cpu=1\"\n\n\
         [queue.supersede]\nmode = \"{mode}\"\nprotect = [\"refs/heads/main\"]\n"
    )
}

/// One test's state directories, shim and child processes.
struct Sandbox {
    dir: tempfile::TempDir,
    env: Vec<(&'static str, OsString)>,
    children: Vec<Child>,
}

/// A launched child and its output file.
struct Launch {
    idx: usize,
    log: PathBuf,
}

impl Sandbox {
    fn new(broker: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work", "jobs", "admission", "shim"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), with_admission(broker)).unwrap();
        let shim = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/supersede/systemctl-shim.sh");
        let mut env: Vec<(&'static str, OsString)> = Vec::new();
        for (key, sub) in [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_ADMISSION_READINGS", "readings.json"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SHIM_DIR", "shim"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ] {
            env.push((key, root.join(sub).into()));
        }
        env.push(("BLUT_SYSTEMCTL", shim.into()));
        env.push(("BLUT_BOOT_ID", BOOT.into()));
        env.push(("BLUT_NO_CONTAIN", "1".into()));
        env.push(("CUDA_VISIBLE_DEVICES", "".into()));
        Self {
            dir,
            env,
            children: Vec::new(),
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn jobs_dir(&self) -> PathBuf {
        self.path().join("jobs")
    }

    fn admission(&self) -> PathBuf {
        self.path().join("admission")
    }

    /// `blut run` of `script` in class ci, tagged `key`@`ref_name` at
    /// `generation`.
    fn launch(
        &mut self,
        name: &str,
        key: &str,
        ref_name: &str,
        generation: u64,
        script: &str,
    ) -> Launch {
        let argv = serde_json::to_string(&[
            "run",
            "--class",
            "ci",
            "--supersede",
            key,
            "--supersede-ref",
            ref_name,
            "--generation",
            &generation.to_string(),
            "--wait",
            "120s",
            "--",
            "/bin/sh",
            "-c",
            script,
        ])
        .unwrap();
        let log = self.path().join(format!("{name}.log"));
        let out = std::fs::File::create(&log).unwrap();
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "launcher",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(ARGV_ENV, argv)
        .env_remove("BLUT_REMOTE_CACHE")
        .stdin(Stdio::null())
        .stdout(out.try_clone().unwrap())
        .stderr(out);
        for (key, value) in &self.env {
            cmd.env(key, value);
        }
        self.children.push(cmd.spawn().expect("spawn a launcher"));
        Launch {
            idx: self.children.len() - 1,
            log,
        }
    }

    /// A script that touches `<work>/<name>.started`, then waits (at most
    /// 300 s) until `<work>/<name>.release` or `<work>/all.release` exists.
    fn hold_script(&self, name: &str) -> String {
        let work = self.path().join("work");
        format!(
            "touch '{w}/{name}.started'; i=0; \
             while [ $i -lt 3000 ] && [ ! -e '{w}/{name}.release' ] && [ ! -e '{w}/all.release' ]; \
             do sleep 0.1; i=$((i+1)); done",
            w = work.display()
        )
    }

    fn started(&self, name: &str) -> bool {
        self.path().join(format!("work/{name}.started")).exists()
    }

    fn release(&self, name: &str) {
        std::fs::write(self.path().join(format!("work/{name}.release")), "").unwrap();
    }

    fn wait_exit(&mut self, launch: &Launch, within: Duration) -> ExitStatus {
        let deadline = Instant::now() + within;
        loop {
            if let Some(status) = self.children[launch.idx].try_wait().unwrap() {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "{} did not exit:\n{}",
                launch.log.display(),
                tail(&launch.log)
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn exited(&mut self, launch: &Launch) -> bool {
        self.children[launch.idx].try_wait().unwrap().is_some()
    }

    /// Every job id, sorted.
    fn jobs(&self) -> Vec<String> {
        let Ok(read) = std::fs::read_dir(self.jobs_dir()) else {
            return Vec::new();
        };
        let mut out: Vec<String> = read
            .flatten()
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        out.sort();
        out
    }

    /// The parsed `*.json` under `admission/<sub>`.
    fn entries(&self, sub: &str) -> Vec<serde_json::Value> {
        let Ok(read) = std::fs::read_dir(self.admission().join(sub)) else {
            return Vec::new();
        };
        read.flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "json")
                    && !p.file_name().unwrap().to_string_lossy().starts_with('.')
            })
            .filter_map(|p| serde_json::from_slice(&std::fs::read(p).ok()?).ok())
            .collect()
    }

    fn entry_jobs(&self, sub: &str) -> Vec<String> {
        self.entries(sub)
            .iter()
            .filter_map(|e| e["job_id"].as_str().map(String::from))
            .collect()
    }

    fn origin(&self, job: &str) -> Option<serde_json::Value> {
        let path = self.jobs_dir().join(job).join(CANCEL_ORIGIN_FILE);
        serde_json::from_slice(&std::fs::read(path).ok()?).ok()
    }

    fn state(&self, job: &str) -> String {
        std::fs::read_to_string(self.jobs_dir().join(job).join("state"))
            .unwrap_or_default()
            .trim()
            .to_string()
    }

    fn events(&self, kind: &str) -> Vec<serde_json::Value> {
        std::fs::read_to_string(self.admission().join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|e| e["event"] == kind)
            .collect()
    }

    fn shim_calls(&self) -> String {
        std::fs::read_to_string(self.path().join("shim/calls.log")).unwrap_or_default()
    }

    /// The one job that is new since `before`.
    fn new_job(&self, before: &[String]) -> Option<String> {
        let new: Vec<String> = self
            .jobs()
            .into_iter()
            .filter(|j| !before.contains(j))
            .collect();
        (new.len() == 1).then(|| new[0].clone())
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        // Every hold script ends, then every launcher, however the test
        // ended.
        let _ = std::fs::write(self.path().join("work/all.release"), "");
        let deadline = Instant::now() + Duration::from_secs(20);
        for child in &mut self.children {
            while child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait_for(what: &str, within: Duration, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + within;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn tail(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let start = text.len().saturating_sub(4000);
    let start = (start..text.len())
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(text.len());
    text[start..].to_string()
}

const LONG: Duration = Duration::from_secs(90);

/// Generation 2 cancels generation 1's running job and its waiting one.
/// Each victim records `origin = supersede`, the running victim's unit is
/// stopped through the shim, and every stop happens with `ledger.lock`
/// free. Equal generations (the two generation-1 jobs) leave each other
/// alone.
#[test]
fn a_later_generation_cancels_the_waiting_and_running_earlier_ones() {
    let mut s = Sandbox::new(&broker("enforce", 1));
    let key = "github.com/o/r:ci.yml@refs/heads/x";
    let r = "refs/heads/x";

    let script = s.hold_script("a");
    let a = s.launch("a", key, r, 1, &script);
    wait_for("a to start", LONG, || s.started("a"));
    let a_job = s.new_job(&[]).expect("a's job");
    // A unit the running victim's stage started.
    std::fs::write(s.path().join("shim/job"), &a_job).unwrap();
    blut::jobs::record_systemd_unit(&s.jobs_dir().join(&a_job), "blut-supersede-test-a").unwrap();

    let script = s.hold_script("b");
    let b = s.launch("b", key, r, 1, &script);
    wait_for("b's ticket", LONG, || {
        s.entry_jobs("tickets").iter().any(|j| j != &a_job)
    });
    let b_job = s.new_job(std::slice::from_ref(&a_job)).expect("b's job");
    assert!(!s.started("b"), "b must wait: capacity is one cpu");
    assert!(
        s.origin(&a_job).is_none(),
        "an equal generation cancels nothing"
    );

    let c = s.launch("c", key, r, 2, "exit 0");
    let status = s.wait_exit(&c, LONG);
    assert!(status.success(), "c failed:\n{}", tail(&c.log));
    s.wait_exit(&a, LONG);
    s.wait_exit(&b, LONG);
    let c_job = s.new_job(&[a_job.clone(), b_job.clone()]).expect("c's job");

    for victim in [&a_job, &b_job] {
        let origin = s
            .origin(victim)
            .unwrap_or_else(|| panic!("{victim} has no origin"));
        assert_eq!(origin["origin"], "supersede", "{origin}");
        assert_eq!(origin["by_job"], c_job.as_str(), "{origin}");
        assert!(
            s.admission()
                .join(format!("superseded/{victim}.json"))
                .is_file(),
            "{victim} has no marker"
        );
        assert_ne!(s.state(victim), "running", "{victim}");
        assert_ne!(s.state(victim), "done", "{victim}");
    }
    assert!(!s.started("b"), "the waiting victim never ran");
    assert_eq!(s.state(&c_job), "done");
    assert!(s.origin(&c_job).is_none());

    let events = s.events("supersede");
    let mut named: Vec<&str> = events.iter().filter_map(|e| e["job_id"].as_str()).collect();
    named.sort();
    let mut want = vec![a_job.as_str(), b_job.as_str()];
    want.sort();
    assert_eq!(named, want, "{events:?}");

    let calls = s.shim_calls();
    let stops: Vec<&str> = calls.lines().filter(|l| l.contains(" stop ")).collect();
    assert!(
        stops.iter().any(|l| l.contains("blut-supersede-test-a")),
        "the running victim's unit was stopped:\n{calls}"
    );
    assert!(
        stops.iter().all(|l| l.starts_with("lock=free")),
        "every stop ran outside ledger.lock:\n{calls}"
    );
    assert!(s.entries("leases").is_empty(), "{:?}", s.entries("leases"));
    assert!(
        s.entries("tickets").is_empty(),
        "{:?}",
        s.entries("tickets")
    );
}

/// A superseding launch waits for the cancel of its victims before it ends.
/// Its job here ends at once (capacity is two cpus, so it never waits),
/// while stopping the running victim's unit takes 2 s (the shim's
/// `stop-delay`). The cancel used to run on the launch's runtime and died
/// with it: the victim's unit was never stopped (CI saw this as the first
/// test in this file failing with no `systemctl` call at all).
#[test]
fn a_launch_that_ends_first_still_finishes_cancelling_its_victims() {
    let mut s = Sandbox::new(&broker("enforce", 2));
    let key = "k";
    let r = "refs/heads/x";
    std::fs::write(s.path().join("shim/stop-delay"), "2").unwrap();
    let script = s.hold_script("old");
    let old = s.launch("old", key, r, 1, &script);
    wait_for("old to start", LONG, || s.started("old"));
    let old_job = s.new_job(&[]).expect("old's job");
    std::fs::write(s.path().join("shim/job"), &old_job).unwrap();
    blut::jobs::record_systemd_unit(&s.jobs_dir().join(&old_job), "blut-supersede-test-old")
        .unwrap();

    let new = s.launch("new", key, r, 2, "exit 0");
    assert!(s.wait_exit(&new, LONG).success(), "{}", tail(&new.log));
    // Read as the new launch exits: by then its cancel has finished.
    let calls = s.shim_calls();
    assert!(
        calls
            .lines()
            .any(|l| l.contains(" stop ") && l.contains("blut-supersede-test-old")),
        "the victim's unit was not stopped before the launch ended:\n{calls}"
    );
    assert_ne!(s.state(&old_job), "running", "{}", tail(&old.log));
    assert_eq!(s.origin(&old_job).unwrap()["origin"], "supersede");
    s.wait_exit(&old, LONG);
}

/// Keys carry the ref, and the ref is compared too: generation 6 on branch
/// b supersedes nothing on branch a, and a later generation 7 on a
/// supersedes a's generation 5 only.
#[test]
fn branches_never_supersede_each_other() {
    let mut s = Sandbox::new(&broker("enforce", 2));
    let ra = "refs/heads/a";
    let rb = "refs/heads/b";
    let key_a = blut_types::sched::supersede_key("github.com/o/r", "ci.yml", Some(ra));
    let key_b = blut_types::sched::supersede_key("github.com/o/r", "ci.yml", Some(rb));

    let script = s.hold_script("a5");
    let a5 = s.launch("a5", &key_a, ra, 5, &script);
    wait_for("a5 to start", LONG, || s.started("a5"));
    let a5_job = s.new_job(&[]).expect("a5's job");

    let script = s.hold_script("b6");
    let b6 = s.launch("b6", &key_b, rb, 6, &script);
    wait_for("b6 to start", LONG, || s.started("b6"));
    let b6_job = s.new_job(std::slice::from_ref(&a5_job)).expect("b6's job");
    assert!(s.origin(&a5_job).is_none());
    assert!(s.events("supersede").is_empty());

    // Capacity is full: a7 waits until a5 is gone.
    let a7 = s.launch("a7", &key_a, ra, 7, "exit 0");
    let status = s.wait_exit(&a7, LONG);
    assert!(status.success(), "a7 failed:\n{}", tail(&a7.log));
    s.wait_exit(&a5, LONG);
    assert_eq!(s.origin(&a5_job).unwrap()["origin"], "supersede");
    assert!(s.origin(&b6_job).is_none(), "b is another branch");
    assert!(!s.exited(&b6), "b6 still runs");
    assert_eq!(s.state(&b6_job), "running");

    s.release("b6");
    assert!(s.wait_exit(&b6, LONG).success(), "{}", tail(&b6.log));
    assert!(s.entries("leases").is_empty());
}

/// Report mode writes the event and cancels nothing.
#[test]
fn report_mode_cancels_nothing() {
    let mut s = Sandbox::new(&broker("report", 2));
    let key = "k";
    let r = "refs/heads/x";
    let script = s.hold_script("old");
    let old = s.launch("old", key, r, 1, &script);
    wait_for("old to start", LONG, || s.started("old"));
    let old_job = s.new_job(&[]).expect("old's job");

    let new = s.launch("new", key, r, 2, "exit 0");
    assert!(s.wait_exit(&new, LONG).success(), "{}", tail(&new.log));
    let events = s.events("supersede");
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["mode"], "report");
    assert_eq!(events[0]["job_id"], old_job.as_str());
    assert_eq!(events[0]["cancelled"], false);
    assert!(s.origin(&old_job).is_none());
    assert!(!s.admission().join("superseded").exists());
    assert!(!s.exited(&old));

    s.release("old");
    assert!(s.wait_exit(&old, LONG).success(), "{}", tail(&old.log));
}

/// A protected ref is never superseded, even in enforce mode.
#[test]
fn a_protected_ref_is_never_superseded() {
    let mut s = Sandbox::new(&broker("enforce", 2));
    let r = "refs/heads/main";
    let key = blut_types::sched::supersede_key("github.com/o/r", "ci.yml", Some(r));
    let script = s.hold_script("old");
    let old = s.launch("old", &key, r, 1, &script);
    wait_for("old to start", LONG, || s.started("old"));
    let old_job = s.new_job(&[]).expect("old's job");

    let new = s.launch("new", &key, r, 2, "exit 0");
    assert!(s.wait_exit(&new, LONG).success(), "{}", tail(&new.log));
    assert!(s.events("supersede").is_empty());
    assert!(s.origin(&old_job).is_none());
    s.release("old");
    assert!(s.wait_exit(&old, LONG).success(), "{}", tail(&old.log));
}

/// A job whose driver was SIGKILLed reads as running and leaves its unit
/// behind. A later generation records the origin and stops that unit.
#[test]
fn the_orphaned_unit_of_a_killed_driver_is_stopped() {
    let mut s = Sandbox::new(&broker("enforce", 2));
    let key = "k";
    let r = "refs/heads/x";
    let orphan = "20261212-120000-000000001";
    let dir = s.jobs_dir().join(orphan);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("state"), "running").unwrap();
    std::fs::write(
        dir.join("launch.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema": "blut.launch/v1",
            "class": "ci",
            "code_identity": "00",
            "host": "h",
            "boot_id": BOOT,
            "ticket": {"supersede": {"key": key, "generation": 1, "ref_name": r}},
        }))
        .unwrap(),
    )
    .unwrap();
    blut::jobs::record_systemd_unit(&dir, "blut-supersede-test-orphan").unwrap();
    std::fs::write(s.path().join("shim/job"), orphan).unwrap();

    // A job that ends at once: the launch still waits for its cancel.
    let new = s.launch("new", key, r, 2, "exit 0");
    assert!(s.wait_exit(&new, LONG).success(), "{}", tail(&new.log));
    // `systemctl stop` names it with `.service`.
    assert!(
        s.path()
            .join("shim/stopped/blut-supersede-test-orphan.service")
            .exists()
    );
    let origin = s.origin(orphan).expect("a record");
    assert_eq!(origin["origin"], "supersede", "{origin}");
    assert_eq!(s.state(orphan), "cancelled");
    let calls = s.shim_calls();
    assert!(
        calls
            .lines()
            .any(|l| l.starts_with("lock=free") && l.contains("stop") && l.contains("orphan")),
        "{calls}"
    );
}

/// `mode = "enforce"` without `protect` is refused at parse time.
#[test]
fn enforce_without_protect_is_refused() {
    let err = toml::from_str::<blut::config::broker::BrokerConfig>(
        "[queue.supersede]\nmode = \"enforce\"\n",
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("protect"), "{err}");
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
